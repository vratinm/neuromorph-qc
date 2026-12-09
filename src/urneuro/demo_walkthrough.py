"""Demo walkthrough: check and summarise FreeSurfer ``aparc.stats`` files opened in the app (research use).

Everything works on text in memory: nothing is written to the outputs folder. Used by ``pages/demo.py``.
The built-in examples are a public OpenNeuro ds000174 participant (when that cohort is configured) and a
SYNTHETIC subject with a known injected change.
"""

from __future__ import annotations

import functools
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import freesurfer_io as fsio
from . import longitudinal, synthetic
from .asymmetry import hemispheric_asymmetry
from .regions import DK_REGIONS

# Public example: a ds000174 control whose longitudinal outlines were checked by eye on 2026-12-02 (looked normal).
PUBLIC_EXAMPLE = "DS174_202"
PLAUSIBLE_MM = (0.5, 5.0)          # screening range for regional mean thickness; not a normative limit
SYNTHETIC_CHANGE = {"all": -0.05, "superiortemporal": -0.10}   # injected visit-2 change (mm), known in advance

CHECK_COLUMNS = ["check", "result", "detail"]


@dataclass
class CheckedFile:
    name: str
    hemi: str | None
    stats: fsio.StatsFile | None
    checks: pd.DataFrame

    @property
    def ok(self) -> bool:
        return self.stats is not None and bool((self.checks["result"] == "Pass").all())


def _hemi(name: str, header: dict[str, str]) -> str | None:
    h = header.get("hemi", "").strip()
    if h in ("lh", "rh"):
        return h
    base = Path(name).name
    return base[:2] if base.startswith(("lh.", "rh.")) else None


def check_file(name: str, text: str) -> CheckedFile:
    """Read one stats file and list each check with Pass/Fail and the reason. Nothing is guessed or filled in."""
    rows: list[dict] = []

    def add(check: str, passed: bool, detail: str) -> None:
        rows.append({"check": check, "result": "Pass" if passed else "Fail", "detail": detail})

    def done(stats, hemi=None) -> CheckedFile:
        return CheckedFile(name, hemi, stats, pd.DataFrame(rows, columns=CHECK_COLUMNS))

    try:
        st = fsio.parse_stats_text(text, name)
    except ValueError as e:
        add("Readable FreeSurfer statistics table", False, str(e))
        return done(None)
    add("Readable FreeSurfer statistics table", True, f"{len(st.table)} table rows")
    add("Identifying header lines left out", True,
        "user, computer name, folders and command line are dropped when the file is read and never shown")
    try:
        fsio.validate_aparc_stats(st)
    except ValueError as e:
        add("Cortical-region columns, no duplicates, no negative values", False, str(e))
        return done(None)
    add("Cortical-region columns, no duplicates, no negative values", True,
        ", ".join(fsio.APARC_REQUIRED[1:]) + " present")
    hemi = _hemi(name, st.header)
    add("Hemisphere identified", hemi is not None,
        hemi or "no 'hemi' header line, and the file name does not start with lh. or rh.")
    names = set(st.table["StructName"])
    unknown = sorted(names - set(DK_REGIONS))
    add("Regions are Desikan–Killiany (aparc)", not unknown,
        f"{len(names & set(DK_REGIONS))} of {len(DK_REGIONS)} regions found"
        + (f"; not Desikan–Killiany: {', '.join(unknown[:5])}" if unknown else ""))
    t = st.table["ThickAvg"].astype(float)
    lo, hi = PLAUSIBLE_MM
    add(f"Region averages within a screening range ({lo}–{hi} mm)", bool(((t >= lo) & (t <= hi)).all()),
        f"{t.min():.2f}–{t.max():.2f} mm (a screen for broken files, not a normal range)")
    return done(st, hemi)


def visit_table(files: list[CheckedFile]) -> tuple[pd.DataFrame, list[str]]:
    """Regional table for one scan from its checked files, plus problems that block it (e.g. two lh files)."""
    good = [f for f in files if f.ok]
    problems = [f"{f.name}: failed a check" for f in files if not f.ok]
    hemis = [f.hemi for f in good]
    problems += [f"two files for {h}" for h in sorted({h for h in hemis if hemis.count(h) > 1})]
    if problems or not good:
        return pd.DataFrame(), problems or ["no files"]
    rows = []
    for f in good:
        for r in f.stats.table.itertuples(index=False):
            rows.append({"subject": "this scan", "hemisphere": f.hemi, "region": r.StructName,
                         "lobe": DK_REGIONS.get(r.StructName, ("",))[0],
                         "mean_thickness_mm": float(r.ThickAvg), "thickness_sd_mm": float(r.ThickStd),
                         "surface_area_mm2": float(r.SurfArea), "vertex_count": int(r.NumVert)})
    return pd.DataFrame(rows), []


def hemisphere_means(files: list[CheckedFile]) -> dict[str, float]:
    """FreeSurfer's whole-hemisphere MeanThickness from each file's header (absent → not reported)."""
    out = {}
    for f in files:
        if f.ok and "MeanThickness" in f.stats.measures:
            out[f.hemi] = float(f.stats.measures["MeanThickness"]["value"])
    return out


def asymmetry(table: pd.DataFrame) -> pd.DataFrame:
    """Left–right asymmetry per region (urneuro.asymmetry; LI = (L − R)/(L + R))."""
    return hemispheric_asymmetry(table)


def change_table(scan1: pd.DataFrame, scan2: pd.DataFrame, years: float | None) -> pd.DataFrame:
    """Per-region change from scan 1 to scan 2. Regions missing at either scan are dropped (listed in attrs)."""
    key = ["hemisphere", "region"]
    a = scan1.set_index(key)["mean_thickness_mm"].rename("scan1_mm")
    b = scan2.set_index(key)["mean_thickness_mm"].rename("scan2_mm")
    d = pd.concat([a, b], axis=1)
    missing = d[d.isna().any(axis=1)].index.tolist()
    d = d.dropna().reset_index()
    d["lobe"] = [DK_REGIONS.get(r, ("",))[0] for r in d["region"]]
    d["change_mm"] = d["scan2_mm"] - d["scan1_mm"]
    d["percent_change"] = 100 * d["change_mm"] / d["scan1_mm"]
    d["change_mm_per_year"] = d["change_mm"] / years if years and years > 0 else np.nan
    d.attrs["missing_at_one_scan"] = [f"{h} {r}" for h, r in missing]
    return d


@dataclass
class Example:
    key: str
    label: str
    about: str
    files: dict[str, dict[str, Path]]   # visit -> hemi -> aparc.stats path
    years: float | None
    synthetic: bool
    surface_dir: Path | None = None   # recon whose pial surface and aparc labels the regional values are drawn on


def public_example(cfg: dict) -> Example | None:
    """The configured ds000174 participant's longitudinal aparc.stats, if every file is on this computer."""
    subj = PUBLIC_EXAMPLE
    tps = longitudinal.timepoints_from_config(cfg, subj)
    base = (cfg.get("subjects") or {}).get(subj, {}).get("longitudinal_base")
    sd = longitudinal._subjects_dir(cfg, subj)
    if len(tps) < 2 or not base or sd is None:
        return None
    files = {}
    for visit, tp in zip(("Scan 1", "Scan 2"), tps[:2]):
        files[visit] = {h: sd / f"{tp['id']}.long.{base}" / "stats" / f"{h}.aparc.stats" for h in ("lh", "rh")}
    if not all(p.is_file() for v in files.values() for p in v.values()):
        return None
    d1, d2 = (longitudinal._parse_date(tp.get("acquisition_date")) for tp in tps[:2])
    years = (d2 - d1).days / 365.25 if d1 and d2 and d2 > d1 else None
    return Example(
        "public", "Public example: OpenNeuro ds000174, participant 202",
        "Public, de-identified research data (a cannabis study), not a patient. Participant 202 is in the control "
        "group and had two MRI scans about 3 years apart (the dataset gives nominal dates). FreeSurfer 7.3.2's "
        "longitudinal stream processed both. Chosen because its brain outlines were checked by eye and looked "
        "normal. The scan settings changed between visits, so its change partly reflects the scanner.",
        files, years, False, sd / base)


def example_surface(surface_dir: Path, hemi: str):
    """(vertices, faces, labels, region names, surface name) for a recon's Desikan–Killiany labels on its pial
    surface, or on its white (grey–white boundary) surface when the pial file is not on this computer; else None."""
    return _surface(str(surface_dir), hemi)


@functools.lru_cache(maxsize=4)
def _surface(surface_dir: str, hemi: str):
    r = Path(surface_dir)
    annot = r / "label" / f"{hemi}.aparc.annot"
    pial, _ = fsio.resolve_surface(r, hemi, "pial")
    white = r / "surf" / f"{hemi}.white"
    path, name = (pial, "pial") if pial is not None else (white, "white") if white.is_file() else (None, "")
    if path is None or not annot.is_file():
        return None
    s, a = fsio.read_surface(path), fsio.read_annot(annot)
    if a.labels.shape[0] != s.n_vertices:
        return None
    return s.vertices, s.faces, a.labels, list(a.names), name


# Display names for the 34 Desikan–Killiany regions (interface only; tables keep FreeSurfer's names).
REGION_NAMES = {
    "bankssts": "Banks of STS", "caudalanteriorcingulate": "Caudal anterior cingulate",
    "caudalmiddlefrontal": "Caudal middle frontal", "cuneus": "Cuneus", "entorhinal": "Entorhinal",
    "frontalpole": "Frontal pole", "fusiform": "Fusiform", "inferiorparietal": "Inferior parietal",
    "inferiortemporal": "Inferior temporal", "insula": "Insula", "isthmuscingulate": "Isthmus cingulate",
    "lateraloccipital": "Lateral occipital", "lateralorbitofrontal": "Lateral orbitofrontal", "lingual": "Lingual",
    "medialorbitofrontal": "Medial orbitofrontal", "middletemporal": "Middle temporal",
    "paracentral": "Paracentral", "parahippocampal": "Parahippocampal", "parsopercularis": "Pars opercularis",
    "parsorbitalis": "Pars orbitalis", "parstriangularis": "Pars triangularis", "pericalcarine": "Pericalcarine",
    "postcentral": "Postcentral", "posteriorcingulate": "Posterior cingulate", "precentral": "Precentral",
    "precuneus": "Precuneus", "rostralanteriorcingulate": "Rostral anterior cingulate",
    "rostralmiddlefrontal": "Rostral middle frontal", "superiorfrontal": "Superior frontal",
    "superiorparietal": "Superior parietal", "superiortemporal": "Superior temporal",
    "supramarginal": "Supramarginal", "temporalpole": "Temporal pole", "transversetemporal": "Transverse temporal",
}


def region_name(region: str) -> str:
    return REGION_NAMES.get(region, region)


@functools.lru_cache(maxsize=1)
def _synthetic_dir() -> Path:
    d = Path(tempfile.mkdtemp(prefix="urneuro_demo_synthetic_"))
    synthetic.write_subject(d, "SYNTHDEMO1", level=3)
    synthetic.write_subject(d, "SYNTHDEMO2", level=3, stats_offset=SYNTHETIC_CHANGE["all"],
                            region_offsets={k: v for k, v in SYNTHETIC_CHANGE.items() if k != "all"})
    return d


def synthetic_example() -> Example:
    """A SYNTHETIC two-scan example (8 test regions) with a known injected change; always available."""
    d = _synthetic_dir()
    files = {v: {h: d / s / "stats" / f"{h}.aparc.stats" for h in ("lh", "rh")}
             for v, s in (("Scan 1", "SYNTHDEMO1"), ("Scan 2", "SYNTHDEMO2"))}
    return Example(
        "synthetic", "SYNTHETIC example (generated test data)",
        f"Generated test data, not a person: an 8-region test 'brain' scanned twice, 2 years apart. Scan 2 is "
        f"made {SYNTHETIC_CHANGE['all']:+.2f} mm thinner everywhere and a further "
        f"{SYNTHETIC_CHANGE['superiortemporal']:+.2f} mm in superior temporal, so the right answer is known.",
        files, 2.0, True)
