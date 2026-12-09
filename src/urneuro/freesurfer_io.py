"""Read-only access to FreeSurfer subject directories.

Nothing in this module writes into a FreeSurfer subject directory.

Coordinate convention: FreeSurfer surface files (``?h.white``, ``?h.pial`` …) store vertex coordinates in
*surface RAS* ("tkregister RAS", tkrRAS) of the conformed volume (``orig.mgz``), NOT scanner RAS. The two
differ by a translation (c_ras) for conformed volumes. See :mod:`urneuro.electrodes.coordinates`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

HEMIS = ("lh", "rh")

# Files the application reads, grouped by role. "required" = needed for a usable thickness reconstruction.
CORE_FILES: dict[str, list[str]] = {
    "surfaces": ["surf/{h}.white", "surf/{h}.pial"],
    "thickness": ["surf/{h}.thickness"],
    "parcellation": ["label/{h}.aparc.annot"],
    "stats": ["stats/{h}.aparc.stats"],
    "volumes": ["mri/orig.mgz", "mri/brain.mgz", "mri/aseg.mgz"],
}
OPTIONAL_FILES: list[str] = [
    "surf/{h}.inflated", "surf/{h}.area", "surf/{h}.sulc", "mri/T1.mgz", "mri/ribbon.mgz",
    "mri/aparc+aseg.mgz", "mri/wmparc.mgz", "scripts/recon-all.log", "scripts/recon-all-status.log",
    "scripts/build-stamp.txt",
]

# Header keys in .stats files that identify people/machines; never exported.
_PRIVATE_STATS_KEYS = {"user", "hostname", "sysname", "machine", "SUBJECTS_DIR", "cmdline"}


def resolve_surface(recon_dir: str | Path, hemi: str, name: str) -> tuple[Path | None, str]:
    """Path of ``surf/<hemi>.<name>`` with a documented fallback for the pial surface.

    FreeSurfer 7 writes ``?h.pial.T1`` and makes ``?h.pial`` a symlink to it. Copies that drop symlinks lose
    ``?h.pial``. If ``?h.pial`` is absent, ``?h.pial.T1`` is used *only* when no T2/FLAIR-refined pial exists
    (then the intended pial would be ambiguous). Returns (path or None, note); the note is empty when the
    canonical file was used.
    """
    surf = Path(recon_dir) / "surf"
    p = surf / f"{hemi}.{name}"
    if p.exists():
        return p, ""
    if name == "pial":
        alt = surf / f"{hemi}.pial.T1"
        refined = [q.name for q in (surf / f"{hemi}.pial.T2", surf / f"{hemi}.pial.FLAIR") if q.exists()]
        if alt.exists() and not refined:
            return alt, (f"surf/{hemi}.pial missing (symlink lost?); using surf/{hemi}.pial.T1, which recon-all "
                         "links ?h.pial to when no T2/FLAIR refinement is run")
        if refined:
            return None, f"surf/{hemi}.pial missing and refined pial surfaces exist ({', '.join(refined)}): ambiguous"
    return None, f"surf/{hemi}.{name} missing"


def expand_files(templates: list[str]) -> list[str]:
    out: list[str] = []
    for t in templates:
        if "{h}" in t:
            out.extend(t.format(h=h) for h in HEMIS)
        else:
            out.append(t)
    return out


def required_files() -> list[str]:
    return expand_files([f for group in CORE_FILES.values() for f in group])


@dataclass
class Surface:
    vertices: np.ndarray          # (N, 3) float64, surface RAS (tkrRAS) mm
    faces: np.ndarray             # (F, 3) int64, 0-based
    path: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])


def read_surface(path: str | Path) -> Surface:
    """Read a FreeSurfer triangular surface (coordinates are surface RAS / tkrRAS)."""
    p = Path(path)
    coords, faces, meta = nib.freesurfer.read_geometry(str(p), read_metadata=True)
    meta = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in (meta or {}).items()}
    return Surface(np.asarray(coords, dtype=np.float64), np.asarray(faces, dtype=np.int64), str(p), meta)


def read_morph(path: str | Path) -> np.ndarray:
    """Read a per-vertex morphometry file (thickness, area, sulc, curv)."""
    return np.asarray(nib.freesurfer.read_morph_data(str(path)), dtype=np.float64)


@dataclass
class Annotation:
    labels: np.ndarray            # (N,) int, index into ``names``; -1 = no label assigned
    names: list[str]
    ctab: np.ndarray
    path: str

    def vertex_names(self) -> np.ndarray:
        names = np.array(self.names + ["<unassigned>"], dtype=object)
        idx = np.where(self.labels >= 0, self.labels, len(self.names))
        return names[idx]


def read_annot(path: str | Path) -> Annotation:
    labels, ctab, names = nib.freesurfer.read_annot(str(path))
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in names]
    return Annotation(np.asarray(labels, dtype=np.int64), names, np.asarray(ctab), str(path))


@dataclass
class StatsFile:
    table: pd.DataFrame
    measures: dict[str, dict[str, Any]]   # e.g. {"MeanThickness": {"value": 2.33, "units": "mm", ...}}
    header: dict[str, str]                # non-identifying header fields only
    path: str


def parse_stats(path: str | Path) -> StatsFile:
    """Parse a FreeSurfer ``.stats`` file (aparc.stats, aseg.stats …).

    The table columns come from the ``# ColHeaders`` line. Identifying header fields (user, hostname,
    SUBJECTS_DIR, cmdline …) are dropped.
    """
    p = Path(path)
    return parse_stats_text(p.read_text(errors="replace"), str(p))


def parse_stats_text(text: str, source: str = "<text>") -> StatsFile:
    """``parse_stats`` for text already in memory (a file opened in the app); ``source`` names it in errors."""
    p = source
    header: dict[str, str] = {}
    measures: dict[str, dict[str, Any]] = {}
    cols: list[str] | None = None
    rows: list[list[str]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            if body.startswith("ColHeaders"):
                cols = body.split()[1:]
            elif body.startswith("Measure "):
                parts = [x.strip() for x in body[len("Measure "):].split(",")]
                if len(parts) >= 5:
                    try:
                        val: Any = float(parts[3])
                    except ValueError:
                        val = parts[3]
                    measures[parts[1]] = {"structure": parts[0], "description": parts[2], "value": val,
                                          "units": parts[4]}
            else:
                m = re.match(r"^(\S+)\s+(.*)$", body)
                if m and not body.startswith(("TableCol", "NTableCols", "Table of")):
                    k, v = m.group(1), m.group(2).strip()
                    if k not in _PRIVATE_STATS_KEYS:
                        header[k] = v
            continue
        rows.append(line.split())
    if cols is None:
        raise ValueError(f"No '# ColHeaders' line in {p}")
    bad = [r for r in rows if len(r) != len(cols)]
    if bad:
        raise ValueError(f"{p}: {len(bad)} table rows do not match {len(cols)} columns")
    df = pd.DataFrame(rows, columns=cols)
    for c in df.columns:
        if c == "StructName":
            continue
        num = pd.to_numeric(df[c], errors="coerce")
        bad = df.loc[num.isna() | ~np.isfinite(num.astype(float)), "StructName" if "StructName" in df else c]
        if len(bad):
            raise ValueError(f"{p}: column {c} has non-numeric or non-finite values (rows: {list(bad)[:5]})")
        df[c] = num
    return StatsFile(df, measures, header, p)


APARC_REQUIRED = ("StructName", "NumVert", "SurfArea", "GrayVol", "ThickAvg", "ThickStd")


def validate_aparc_stats(st: StatsFile) -> StatsFile:
    """Schema check for cortical-parcellation statistics: required columns, unique regions, plausible values.

    Raises ValueError; callers record the file as unreadable instead of using partial native values.
    """
    t = st.table
    missing = [c for c in APARC_REQUIRED if c not in t.columns]
    if missing:
        raise ValueError(f"{st.path}: missing required columns {missing}")
    dup = t.loc[t["StructName"].duplicated(), "StructName"].tolist()
    if dup:
        raise ValueError(f"{st.path}: duplicate regions {dup}")
    if (t["NumVert"] < 0).any() or (t["SurfArea"] < 0).any() or (t["ThickAvg"] < 0).any() or (t["ThickStd"] < 0).any():
        raise ValueError(f"{st.path}: negative counts, areas or thickness values")
    return st


@dataclass
class VolumeGeometry:
    shape: tuple[int, ...]
    vox2ras: np.ndarray          # scanner RAS, 0-based voxel indices
    vox2ras_tkr: np.ndarray      # surface RAS (tkrRAS), 0-based voxel indices
    zooms: tuple[float, ...]
    axcodes: tuple[str, ...]
    path: str


def read_volume_geometry(path: str | Path) -> VolumeGeometry:
    """Header-only read of an MGH/MGZ (or NIfTI) volume.

    For MGH, ``vox2ras_tkr`` comes from nibabel's ``MGHHeader.get_vox2ras_tkr`` (same definition as
    ``mri_info --vox2ras-tkr``). For NIfTI it is computed with the same FreeSurfer definition
    (:func:`tkr_from_affine`).
    """
    img = nib.load(str(path))
    aff = np.asarray(img.affine, dtype=np.float64)
    shape = tuple(int(s) for s in img.shape[:3])
    if isinstance(img, nib.MGHImage):
        tkr = np.asarray(img.header.get_vox2ras_tkr(), dtype=np.float64)
    else:
        tkr = tkr_from_affine(aff, shape)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    return VolumeGeometry(shape, aff, tkr, zooms, tuple(nib.aff2axcodes(aff)), str(path))


def tkr_from_affine(aff: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """FreeSurfer tkregister vox2ras for a volume of this shape and voxel size.

    Same definition as ``MGHHeader.get_vox2ras_tkr`` / ``mri_info --vox2ras-tkr``: a fixed LIA-style axis
    convention (column → −x, row → +z, slice → −y... i.e. [[-dx,0,0],[0,0,dz],[0,-dy,0]]) scaled by the voxel
    sizes, with the volume centre (dim/2) at 0. It does NOT depend on the scanner rotation of ``aff``.
    Note: this defines a volume's own surface-RAS frame. Overlaying surfaces from orig.mgz on another volume
    needs orig's frame, not this one.
    """
    zooms = np.sqrt((np.asarray(aff, dtype=np.float64)[:3, :3] ** 2).sum(axis=0))
    ds = zooms
    ns = np.asarray(shape[:3], dtype=np.float64) / 2.0
    return np.array([[-ds[0], 0, 0, ds[0] * ns[0]],
                     [0, 0, ds[2], -ds[2] * ns[2]],
                     [0, -ds[1], 0, ds[1] * ns[1]],
                     [0, 0, 0, 1]], dtype=np.float64)


def load_volume(path: str | Path) -> tuple[np.ndarray, VolumeGeometry]:
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    return data, read_volume_geometry(path)


# ----------------------------------------------------------------------------------------------- recon logs

def recon_build_stamp(subject_dir: Path) -> str | None:
    """FreeSurfer build that produced the reconstruction (scripts/build-stamp.txt), if recorded."""
    for name in ("scripts/build-stamp.txt", "scripts/lastcall.build-stamp.txt"):
        p = subject_dir / name
        if p.exists():
            txt = p.read_text(errors="replace").strip()
            if txt:
                return txt.splitlines()[0]
    return None


def recon_version_from_stamp(stamp: str | None) -> str | None:
    if not stamp:
        return None
    m = re.search(r"-(\d+\.\d+\.\d+)-", stamp)
    return m.group(1) if m else None


@dataclass
class ReconLogInfo:
    finished_without_error: bool = False
    finish_line: str | None = None
    lines_after_finish: list[str] = field(default_factory=list)   # status-log lines after the last "finished"
    error_file: bool = False
    done_file: bool = False
    is_running_files: list[str] = field(default_factory=list)
    euler: dict[str, int] = field(default_factory=dict)            # orig.nofix Euler numbers
    defects: dict[str, int] = field(default_factory=dict)
    run_time_hours: float | None = None


def parse_recon_logs(subject_dir: Path) -> ReconLogInfo:
    """Summarise recon-all status files. Read-only."""
    info = ReconLogInfo()
    sdir = subject_dir / "scripts"
    status = sdir / "recon-all-status.log"
    if status.exists():
        lines = [ln.rstrip() for ln in status.read_text(errors="replace").splitlines() if ln.strip()]
        fin_idx = [i for i, ln in enumerate(lines) if "finished without error" in ln]
        if fin_idx:
            info.finished_without_error = True
            info.finish_line = lines[fin_idx[-1]]
            info.lines_after_finish = [ln for ln in lines[fin_idx[-1] + 1:] if ln.startswith("#@#")]
    info.error_file = (sdir / "recon-all.error").exists()
    info.done_file = (sdir / "recon-all.done").exists()
    info.is_running_files = sorted(p.name for p in sdir.glob("IsRunning*")) if sdir.exists() else []
    rlog = sdir / "recon-all.log"
    if rlog.exists():
        txt = rlog.read_text(errors="replace")
        for m in re.finditer(r"orig\.nofix lheno\s*=\s*(-?\d+),\s*rheno\s*=\s*(-?\d+)", txt):
            info.euler = {"lh": int(m.group(1)), "rh": int(m.group(2))}
        # "N defects found" appears once per hemisphere, lh first
        found = re.findall(r"^(\d+) defects found", txt, flags=re.M)
        if len(found) >= 2:
            info.defects = {"lh": int(found[-2]), "rh": int(found[-1])}
        rt = re.findall(r"recon-all-run-time-hours\s+([\d.]+)", txt)
        if rt:
            info.run_time_hours = float(rt[-1])
    return info


@dataclass(frozen=True)
class InputGeometry:
    """Geometry of the scan a cross-sectional run started from, as FreeSurfer's mri_info reported it."""
    dims: tuple[int, ...]
    voxel_mm: tuple[float, ...]
    orientation: str | None          # e.g. "LAS": axis i points Left, j Anterior, k Superior
    source: str

    def voxel_by_axis(self) -> dict[str, float] | None:
        """Voxel size along the left-right ("LR"), anterior-posterior ("AP") and inferior-superior ("IS") axes.

        None when the orientation string does not name one axis of each kind (e.g. oblique or missing).
        """
        if not self.orientation or len(self.orientation) != 3 or len(self.voxel_mm) != 3:
            return None
        axis = {"L": "LR", "R": "LR", "A": "AP", "P": "AP", "S": "IS", "I": "IS"}
        names = [axis.get(c) for c in self.orientation.upper()]
        if None in names or len(set(names)) != 3:
            return None
        return dict(zip(names, self.voxel_mm))

    def label(self) -> str:
        vox = "x".join(f"{v:g}" for v in self.voxel_mm)
        dims = "x".join(str(d) for d in self.dims)
        return f"{vox} mm voxels, {dims}, {self.orientation or 'orientation unknown'}"


def recon_input_geometry(subject_dir: Path) -> InputGeometry | None:
    """Input-scan geometry recorded in scripts/recon-all.log (the mri_info block for mri/rawavg.mgz).

    rawavg.mgz is the input T1 (or the average of several inputs, in the first input's space) before
    FreeSurfer conforms it to 1 mm. Returns None when the log or that block is absent. Read-only.
    """
    rlog = subject_dir / "scripts" / "recon-all.log"
    if not rlog.exists():
        return None
    lines = rlog.read_text(errors="replace").splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("Volume information for") and ln.rstrip().endswith("mri/rawavg.mgz"):
            dims = vox = ori = None
            for ln2 in lines[i + 1:i + 60]:
                if ln2.startswith("Volume information for") or ln2.startswith("#@#"):
                    break
                if (m := re.match(r"\s*dimensions:\s*(\d+(?:\s*x\s*\d+)*)", ln2)):
                    dims = tuple(int(x) for x in re.findall(r"\d+", m.group(1)))
                elif (m := re.match(r"\s*voxel sizes:\s*(.+)", ln2)):
                    vox = tuple(float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1)))
                elif (m := re.match(r"Orientation\s*:\s*([A-Z]+)", ln2)):
                    ori = m.group(1)
            if dims and vox:
                return InputGeometry(dims, vox, ori, f"{rlog.name}: mri_info of mri/rawavg.mgz")
    return None


def read_lut(fs_home: str | None) -> dict[int, str]:
    """FreeSurferColorLUT index → name. Empty dict if FreeSurfer is not available."""
    if not fs_home:
        return {}
    p = Path(fs_home).expanduser() / "FreeSurferColorLUT.txt"
    if not p.exists():
        return {}
    lut: dict[int, str] = {}
    for line in p.read_text(errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit():
            lut[int(parts[0])] = parts[1]
    return lut
