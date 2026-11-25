"""Module A: cortical thickness extraction.

Two kinds of numbers are produced and never mixed:

* ``native_*``: read verbatim from FreeSurfer's ``?h.aparc.stats`` (mris_anatomical_stats). These are the
  primary regional reference.
* ``computed_*``: independent summaries of the per-vertex ``?h.thickness`` map, computed here. They are
  diagnostics; they are not expected to equal the native values exactly (FreeSurfer restricts to the cortex
  label and uses its own weighting).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import freesurfer_io as fsio
from .provenance import now_iso

log = logging.getLogger(__name__)

# Per-vertex validity codes (stored in the NPZ as uint8)
VALIDITY_CODES = {
    0: "valid",
    1: "nonfinite",
    2: "zero_or_negative",
    3: "above_max",
    4: "invalid_label",       # e.g. unknown / corpuscallosum (medial wall)
    5: "unassigned_label",    # no annotation label (-1)
}


@dataclass
class HemiData:
    hemi: str
    white: fsio.Surface
    pial: fsio.Surface
    thickness: np.ndarray
    annot: fsio.Annotation
    area: np.ndarray | None = None          # ?h.area (white-surface vertex area, mm^2), if present
    inflated: fsio.Surface | None = None
    validity: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    consistency: list[dict[str, Any]] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)

    @property
    def n_vertices(self) -> int:
        return self.white.n_vertices

    @property
    def valid(self) -> np.ndarray:
        return self.validity == 0

    @property
    def midthickness(self) -> np.ndarray:
        """Vertex-wise mean of white and pial (same topology); surface RAS mm."""
        return (self.white.vertices + self.pial.vertices) / 2.0

    def label_names(self) -> np.ndarray:
        return self.annot.vertex_names()


class ReconstructionError(RuntimeError):
    """A definite defect that prevents reading a hemisphere (missing/unreadable/inconsistent files)."""


def vertex_validity(thickness: np.ndarray, annot: fsio.Annotation, cfg: dict) -> np.ndarray:
    tcfg = cfg.get("thickness", {})
    lo, hi = tcfg.get("valid_range_mm", [0.0, 5.0])
    invalid = set(tcfg.get("invalid_labels", ["unknown", "corpuscallosum"]))
    code = np.zeros(thickness.shape[0], dtype=np.uint8)
    names = annot.vertex_names()
    code[np.isin(names, list(invalid))] = 4
    code[annot.labels < 0] = 5
    # numeric problems take precedence over label problems
    code[thickness > hi] = 3
    code[thickness <= lo] = 2
    code[~np.isfinite(thickness)] = 1
    return code


def load_hemisphere(recon_dir: str | Path, hemi: str, cfg: dict, with_inflated: bool = False) -> HemiData:
    """Load and cross-check one hemisphere. Raises ReconstructionError on definite defects."""
    r = Path(recon_dir)
    pial_path, pial_note = fsio.resolve_surface(r, hemi, "pial")
    if pial_path is None:
        raise ReconstructionError(f"{hemi}: {pial_note}")
    paths = {
        "white": r / "surf" / f"{hemi}.white",
        "pial": pial_path,
        "thickness": r / "surf" / f"{hemi}.thickness",
        "annot": r / "label" / f"{hemi}.aparc.annot",
    }
    for k, p in paths.items():
        if not p.exists():
            raise ReconstructionError(f"{hemi}: missing {p.relative_to(r)}")
    try:
        white = fsio.read_surface(paths["white"])
        pial = fsio.read_surface(paths["pial"])
        th = fsio.read_morph(paths["thickness"])
        annot = fsio.read_annot(paths["annot"])
    except Exception as e:  # noqa: BLE001
        raise ReconstructionError(f"{hemi}: unreadable file ({type(e).__name__}: {e})") from e

    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: str, severity: str = "error") -> None:
        checks.append({"hemi": hemi, "check": name, "passed": bool(ok), "severity": severity, "detail": detail})

    n = white.n_vertices
    if pial_note:
        check("pial_file_canonical", False, pial_note, "warning")
    check("white_pial_vertex_count", pial.n_vertices == n, f"white={n}, pial={pial.n_vertices}")
    same_faces = white.faces.shape == pial.faces.shape and np.array_equal(white.faces, pial.faces)
    check("white_pial_same_topology", same_faces, "face arrays identical" if same_faces else "face arrays differ")
    check("thickness_vertex_count", th.shape[0] == n, f"thickness={th.shape[0]}, white={n}")
    check("annot_vertex_count", annot.labels.shape[0] == n, f"annot={annot.labels.shape[0]}, white={n}")
    area = None
    ap = r / "surf" / f"{hemi}.area"
    if ap.exists():
        area = fsio.read_morph(ap)
        check("area_vertex_count", area.shape[0] == n, f"area={area.shape[0]}, white={n}")
        paths["area"] = ap
    if any(not c["passed"] for c in checks if c["severity"] == "error"):
        bad = [c["check"] + " (" + c["detail"] + ")" for c in checks if not c["passed"]]
        raise ReconstructionError(f"{hemi}: inconsistent files: {'; '.join(bad)}")
    inflated = None
    ip = r / "surf" / f"{hemi}.inflated"
    if with_inflated and ip.exists():
        inflated = fsio.read_surface(ip)
        paths["inflated"] = ip
        check("inflated_vertex_count", inflated.n_vertices == n, f"inflated={inflated.n_vertices}", "warning")
    hd = HemiData(hemi, white, pial, th, annot, area, inflated, consistency=checks,
                  files={k: str(v) for k, v in paths.items()})
    hd.validity = vertex_validity(th, annot, cfg)
    return hd


def load_subject(recon_dir: str | Path, cfg: dict, with_inflated: bool = False) -> dict[str, HemiData]:
    return {h: load_hemisphere(recon_dir, h, cfg, with_inflated) for h in fsio.HEMIS}


# ------------------------------------------------------------------------------------------- A1 regional

NATIVE_COLS = {
    "NumVert": "vertex_count",
    "SurfArea": "surface_area_mm2",
    "GrayVol": "gray_volume_mm3",
    "ThickAvg": "mean_thickness_mm",
    "ThickStd": "thickness_sd_mm",
}


def regional_thickness(subject: str, recon_dir: str | Path, cfg: dict,
                       hemis: dict[str, HemiData] | None = None) -> pd.DataFrame:
    """Desikan–Killiany regional thickness per hemisphere.

    ``mean_thickness_mm``, ``thickness_sd_mm``, ``surface_area_mm2`` and ``vertex_count`` are FreeSurfer's
    native aparc.stats values (``measurement_source = freesurfer_native``). ``computed_*`` columns are
    independent vertex-map summaries over valid vertices with that label.
    """
    r = Path(recon_dir)
    rows = []
    for h in fsio.HEMIS:
        sp = r / "stats" / f"{h}.{cfg.get('thickness', {}).get('atlas', 'aparc')}.stats"
        hd = hemis.get(h) if hemis else None
        status = "ok"
        native = None
        if not sp.exists():
            status = "native stats missing"
        else:
            try:
                native = fsio.validate_aparc_stats(fsio.parse_stats(sp))
            except Exception as e:  # noqa: BLE001
                status = f"native stats unreadable: {e}"
        if hd is None:
            try:
                hd = load_hemisphere(r, h, cfg)
            except ReconstructionError as e:
                hd = None
                status = (status + "; " if status != "ok" else "") + f"vertex data unavailable: {e}"
        comp = _computed_by_label(hd) if hd is not None else pd.DataFrame()
        regions = list(native.table["StructName"]) if native is not None else list(comp.index)
        if not regions:
            rows.append({"subject": subject, "hemisphere": h, "region": None,
                         "measurement_source": "unavailable", "source_file": None, "processing_status": status})
        for reg in regions:
            row: dict[str, Any] = {"subject": subject, "hemisphere": h, "region": reg}
            if native is not None:
                nr = native.table[native.table["StructName"] == reg].iloc[0]
                for src, dst in NATIVE_COLS.items():
                    row[dst] = float(nr[src]) if src in nr else np.nan
                row["measurement_source"] = "freesurfer_native"
                row["source_file"] = str(sp)
                row["stats_creation_time"] = native.header.get("CreationTime")
                row["stats_freesurfer_version"] = native.header.get("cvs_version")
            else:
                for dst in NATIVE_COLS.values():
                    row[dst] = np.nan
                row["measurement_source"] = "unavailable"
                row["source_file"] = None
            if reg in comp.index:
                for c in comp.columns:
                    row[c] = comp.loc[reg, c]
            row["processing_status"] = status
            rows.append(row)
    df = pd.DataFrame(rows)
    if len(df) and "computed_mean_uniform_mm" in df:
        # FreeSurfer 7.3.2 ThickAvg equals the uniform mean of vertex thickness within the cortex label
        # (verified on 7 local subjects: |diff| <= 0.0012 mm, i.e. 3-decimal rounding), so that is the
        # like-for-like comparison. The area-weighted mean is a different statistic.
        df["computed_minus_native_mm"] = df["computed_mean_uniform_mm"] - df["mean_thickness_mm"]
        df["computed_vertex_count_minus_native"] = df["computed_vertex_count"] - df["vertex_count"]
    df["extracted_at"] = now_iso()
    return df


def _computed_by_label(hd: HemiData) -> pd.DataFrame:
    names = hd.label_names()
    v = hd.valid
    out = {}
    for reg in pd.unique(names[v]):
        m = v & (names == reg)
        t = hd.thickness[m]
        rec = {
            "computed_vertex_count": int(m.sum()),
            "computed_mean_uniform_mm": float(t.mean()),
            "computed_sd_mm": float(t.std(ddof=1)) if t.size > 1 else np.nan,
            "computed_median_mm": float(np.median(t)),
        }
        if hd.area is not None:
            a = hd.area[m]
            rec["computed_mean_area_weighted_mm"] = float((a * t).sum() / a.sum()) if a.sum() > 0 else np.nan
            rec["computed_area_mm2"] = float(a.sum())
        else:
            rec["computed_mean_area_weighted_mm"] = np.nan
            rec["computed_area_mm2"] = np.nan
        out[reg] = rec
    return pd.DataFrame.from_dict(out, orient="index")


# ------------------------------------------------------------------------------------------- A2 vertex level

def vertex_arrays(subject: str, hemis: dict[str, HemiData]) -> dict[str, np.ndarray]:
    """Arrays for ``vertex_thickness.npz``. Vertex order is FreeSurfer's (index i = vertex i)."""
    out: dict[str, np.ndarray] = {"subject": np.array(subject)}
    for h, hd in hemis.items():
        out[f"{h}_vertex_index"] = np.arange(hd.n_vertices, dtype=np.int32)
        out[f"{h}_thickness_mm"] = hd.thickness.astype(np.float32)
        out[f"{h}_label_index"] = hd.annot.labels.astype(np.int16)
        out[f"{h}_label_names"] = np.array(hd.annot.names, dtype="U64")
        out[f"{h}_white_xyz_tkr"] = hd.white.vertices.astype(np.float32)
        out[f"{h}_pial_xyz_tkr"] = hd.pial.vertices.astype(np.float32)
        out[f"{h}_validity_code"] = hd.validity
    out["validity_code_meaning"] = np.array([f"{k}={v}" for k, v in VALIDITY_CODES.items()])
    out["coordinate_space"] = np.array("FreeSurfer surface RAS (tkrRAS), mm")
    return out


def vertex_dataframe(subject: str, hemis: dict[str, HemiData], valid_only: bool = False) -> pd.DataFrame:
    frames = []
    for h, hd in hemis.items():
        names = hd.label_names()
        d = pd.DataFrame({
            "subject": subject, "hemisphere": h, "vertex": np.arange(hd.n_vertices),
            "thickness_mm": hd.thickness, "label": names,
            "x_white": hd.white.vertices[:, 0], "y_white": hd.white.vertices[:, 1], "z_white": hd.white.vertices[:, 2],
            "valid": hd.valid, "validity": [VALIDITY_CODES[int(c)] for c in hd.validity],
        })
        frames.append(d[d["valid"]] if valid_only else d)
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------------------------------------- A4 summary

def patient_summary(subject: str, recon_dir: str | Path, hemis: dict[str, HemiData] | None,
                    regional: pd.DataFrame) -> pd.DataFrame:
    """Per-hemisphere and whole-cortex summary.

    Whole-cortex native mean = (lh_MeanThickness·lh_WhiteSurfArea + rh_…)/(lh_area + rh_area), the
    area-weighted combination of FreeSurfer's hemisphere means (ENIGMA convention).
    """
    r = Path(recon_dir)
    rows = []
    for h in fsio.HEMIS:
        sp = r / "stats" / f"{h}.aparc.stats"
        row: dict[str, Any] = {"subject": subject, "hemisphere": h}
        st = None
        if sp.exists():
            try:
                st = fsio.validate_aparc_stats(fsio.parse_stats(sp))
            except ValueError as e:
                row["native_error"] = str(e)
        if st is not None:
            m = st.measures
            row["native_mean_thickness_mm"] = m.get("MeanThickness", {}).get("value")
            row["native_white_surface_area_mm2"] = m.get("WhiteSurfArea", {}).get("value")
            row["native_cortex_vertices"] = m.get("NumVert", {}).get("value")
            row["native_source_file"] = str(sp)
            row["recon_freesurfer_version"] = st.header.get("cvs_version")
        hd = (hemis or {}).get(h)
        if hd is not None:
            row["n_vertices_total"] = hd.n_vertices
            row["n_vertices_valid"] = int(hd.valid.sum())
            for code, name in VALIDITY_CODES.items():
                if code:
                    row[f"n_{name}"] = int((hd.validity == code).sum())
            row["computed_mean_valid_mm"] = float(hd.thickness[hd.valid].mean()) if hd.valid.any() else np.nan
            row["computed_median_valid_mm"] = float(np.median(hd.thickness[hd.valid])) if hd.valid.any() else np.nan
        sub = regional[regional["hemisphere"] == h]
        row["n_regions_native"] = int(sub["measurement_source"].eq("freesurfer_native").sum())
        rows.append(row)
    df = pd.DataFrame(rows)
    if {"native_mean_thickness_mm", "native_white_surface_area_mm2"} <= set(df.columns) and df[
            ["native_mean_thickness_mm", "native_white_surface_area_mm2"]].notna().all().all():
        a = df["native_white_surface_area_mm2"].astype(float)
        t = df["native_mean_thickness_mm"].astype(float)
        whole = {"subject": subject, "hemisphere": "both",
                 "native_mean_thickness_mm": float((a * t).sum() / a.sum()),
                 "native_white_surface_area_mm2": float(a.sum()),
                 "native_source_file": "area-weighted combination of lh/rh aparc.stats MeanThickness"}
        df = pd.concat([df, pd.DataFrame([whole])], ignore_index=True)
    df["extracted_at"] = now_iso()
    return df
