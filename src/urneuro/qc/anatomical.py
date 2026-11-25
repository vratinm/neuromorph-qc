"""Module B2/B4: anatomical views with surface and segmentation overlays, and standardized screenshots.

Display space: every volume is resampled-free reoriented to the closest RAS-canonical voxel grid
(``nibabel.as_closest_canonical``, a pure axis permutation/flip, no interpolation). Surfaces (surface RAS)
are mapped into that grid with the explicit chain

    canonical voxel  ←  inv(A_canon) · M_scanner · inv(M_tkr)  ←  surface RAS

where ``M_scanner``/``M_tkr`` are the source volume's vox2ras and vox2ras-tkr. The chain is tested in
``tests/test_phase2_qc.py`` (surface intersections land on the segmentation boundary).
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .. import freesurfer_io as fsio  # noqa: E402
from ..config import output_dir  # noqa: E402
from ..provenance import file_record, now_iso, sha256  # noqa: E402

log = logging.getLogger(__name__)

PLANES = {"sagittal": 0, "coronal": 1, "axial": 2}
# canonical RAS axis → (negative-end letter, positive-end letter)
AXIS_LETTERS = {0: ("L", "R"), 1: ("P", "A"), 2: ("I", "S")}
# in-plane (horizontal axis, vertical axis) for each plane
IN_PLANE = {0: (1, 2), 1: (0, 2), 2: (0, 1)}


@dataclass
class CanonicalVolume:
    data: np.ndarray
    affine: np.ndarray            # canonical voxel → scanner RAS
    src_vox2ras: np.ndarray
    src_tkr: np.ndarray
    path: str

    @property
    def tkr_to_vox(self) -> np.ndarray:
        """4×4: surface RAS (tkr) → canonical voxel (0-based)."""
        return np.linalg.inv(self.affine) @ self.src_vox2ras @ np.linalg.inv(self.src_tkr)

    @property
    def scanner_to_vox(self) -> np.ndarray:
        return np.linalg.inv(self.affine)


def load_canonical(path: str | Path, img: nib.spatialimages.SpatialImage | None = None) -> CanonicalVolume:
    """Canonical (RAS) view of a volume file, or of an in-memory image ``img`` (``path`` is then a label)."""
    if img is None:
        img = nib.load(str(path))
        geo = fsio.read_volume_geometry(path)
        src_aff, src_tkr = geo.vox2ras, geo.vox2ras_tkr
    else:
        src_aff = np.asarray(img.affine, float)
        src_tkr = fsio.tkr_from_affine(src_aff, img.shape[:3])
    geo = type("G", (), {"vox2ras": src_aff, "vox2ras_tkr": src_tkr})
    can = nib.as_closest_canonical(img)
    data = np.asanyarray(can.dataobj)
    if data.ndim == 4:
        data = data[..., 0]
    return CanonicalVolume(data, np.asarray(can.affine, float), geo.vox2ras, geo.vox2ras_tkr, str(path))


def apply(M: np.ndarray, P: np.ndarray) -> np.ndarray:
    P = np.atleast_2d(np.asarray(P, float))
    return (M @ np.c_[P, np.ones(len(P))].T).T[:, :3]


def mesh_plane_segments(V: np.ndarray, F: np.ndarray, axis: int, k: float) -> np.ndarray:
    """Intersection of a triangle mesh (vertex coords in voxel space) with the plane ``V[:, axis] == k``.

    Returns (M, 2, 3) segment endpoints. Vectorised; vertices exactly on the plane are nudged by 1e-9 voxel.
    """
    d = V[:, axis] - k
    d = np.where(d == 0, 1e-9, d)        # vertices exactly on the plane: treat as just above it
    dF = d[F]
    s = np.sign(dF)
    cross = (s.min(axis=1) < 0) & (s.max(axis=1) > 0)
    if not cross.any():
        return np.zeros((0, 2, 3))
    Fc, dc = F[cross], dF[cross]
    pts = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        da, db = dc[:, a], dc[:, b]
        m = (da * db) < 0
        t = np.where(m, da / np.where(m, da - db, 1), np.nan)
        P = V[Fc[:, a]] + t[:, None] * (V[Fc[:, b]] - V[Fc[:, a]])
        P[~m] = np.nan
        pts.append(P)
    P = np.stack(pts, axis=1)            # (M, 3 edges, 3)
    order = np.argsort(np.isnan(P[:, :, 0]), axis=1, kind="stable")   # crossing edges first
    seg = np.take_along_axis(P, order[:, :2, None], axis=1)
    return seg[~np.isnan(seg[:, :, 0]).any(axis=1)]


def render_slice(ax, vol: CanonicalVolume, plane: str, index: int, surfaces: dict[str, Any] | None = None,
                 seg: np.ndarray | None = None, seg_mode: str = "outline", contacts: np.ndarray | None = None,
                 contact_labels: list[str] | None = None, convention: str = "neurological",
                 title: str = "", vmax_pct: float = 99.5, contact_space: str = "tkr",
                 overlay: np.ndarray | None = None, overlay_alpha: float = 0.45) -> None:
    """Draw one slice with optional surface outlines, segmentation and contacts on ``ax``.

    ``surfaces``: {name: (vertices_tkr, faces, color)}; ``contacts``: N×3 in surface RAS (``contact_space='tkr'``)
    or scanner RAS (``'scanner'``). ``overlay``: second volume on the same canonical grid (e.g. CT).
    """
    a = PLANES[plane]
    h_ax, v_ax = IN_PLANE[a]
    img = np.take(vol.data, index, axis=a).astype(float)       # dims: remaining axes in order (h, v)
    vmax = np.percentile(img[img > 0], vmax_pct) if (img > 0).any() else 1
    ax.imshow(img.T, origin="lower", cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
    if overlay is not None:
        ov = np.take(overlay, index, axis=a).astype(float)
        ov = np.ma.masked_less_equal(ov, np.percentile(ov, 99.0) if ov.size else 0)
        ax.imshow(ov.T, origin="lower", cmap="autumn", alpha=overlay_alpha, interpolation="nearest")
    if seg is not None:
        s = np.take(seg, index, axis=a)
        if seg_mode == "outline":
            labels = [x for x in np.unique(s) if x != 0]
            for lab in labels:
                ax.contour((s == lab).T.astype(float), levels=[0.5], colors=[_label_color(lab)], linewidths=0.5,
                           origin="lower")
        else:
            m = np.ma.masked_equal(s, 0)
            ax.imshow(m.T, origin="lower", cmap="tab20", alpha=0.35, interpolation="nearest")
    for name, (V, F, color) in (surfaces or {}).items():
        Vv = apply(vol.tkr_to_vox, V)
        segs = mesh_plane_segments(Vv, F, a, index)
        if len(segs):
            from matplotlib.collections import LineCollection
            ax.add_collection(LineCollection(segs[:, :, [h_ax, v_ax]], colors=color, linewidths=0.7, label=name))
    if contacts is not None and len(contacts):
        M = vol.tkr_to_vox if contact_space == "tkr" else vol.scanner_to_vox
        C = apply(M, contacts)
        near = np.abs(C[:, a] - index) <= 1.5
        ax.scatter(C[near, h_ax], C[near, v_ax], s=18, facecolors="none", edgecolors="cyan", linewidths=1.0)
        if contact_labels is not None:
            for i in np.flatnonzero(near):
                ax.text(C[i, h_ax] + 2, C[i, v_ax] + 2, contact_labels[i], color="cyan", fontsize=6)
    W, H = img.shape
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(-0.5, H - 0.5)
    if convention == "radiological" and h_ax == 0:
        ax.invert_xaxis()
    lo, hi = AXIS_LETTERS[h_ax]
    left, right = (hi, lo) if (convention == "radiological" and h_ax == 0) else (lo, hi)
    vlo, vhi = AXIS_LETTERS[v_ax]
    kw = dict(color="yellow", fontsize=11, fontweight="bold", transform=ax.transAxes, ha="center", va="center")
    ax.text(0.03, 0.5, left, **kw)
    ax.text(0.97, 0.5, right, **kw)
    ax.text(0.5, 0.03, vlo, **kw)
    ax.text(0.5, 0.97, vhi, **kw)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8)


def _label_color(lab: int) -> tuple:
    rng = np.random.default_rng(int(lab))
    return tuple(rng.uniform(0.3, 1.0, 3))


SCREENSHOT_VIEWS = {
    "surfaces": "white (yellow) and pial (red) surfaces on brain.mgz",
    "ribbon": "cortical ribbon (ribbon.mgz) outlines on T1/brain",
    "aseg": "aseg.mgz segmentation outlines on T1",
    "skullstrip": "brainmask.mgz/brain.mgz extent on orig.mgz",
}


def _subject_surfaces(recon: Path) -> dict[str, Any]:
    surfs = {}
    for h in fsio.HEMIS:
        for name, color in (("white", "yellow"), ("pial", "red")):
            p, _ = fsio.resolve_surface(recon, h, name)
            if p is not None and p.exists():
                s = fsio.read_surface(p)
                surfs[f"{h}.{name}"] = (s.vertices, s.faces, color)
    return surfs


def standard_screenshots(cfg: dict, rec, views: list[str] | None = None, session: str = "") -> pd.DataFrame:
    """Reproducible screenshot set: each view × plane × configured slice fractions.

    Files: outputs/<subject>/qc/qc_screenshots/<view>_<plane>_<slice>.png plus ``manifest.csv``. Screenshots
    are labelled *automated, not manually reviewed*; review is recorded separately in the manual QC log.
    """
    recon = Path(rec.recon_dir)
    out = output_dir(cfg, rec.subject, "qc", "qc_screenshots")
    q = cfg.get("qc", {})
    fracs = q.get("screenshot_slices", [0.35, 0.5, 0.65])
    conv = q.get("display_convention", "neurological")
    views = views or list(SCREENSHOT_VIEWS)
    base_p = recon / "mri" / ("brain.mgz" if (recon / "mri" / "brain.mgz").exists() else "T1.mgz")
    t1_p = recon / "mri" / ("T1.mgz" if (recon / "mri" / "T1.mgz").exists() else "orig.mgz")
    cache: dict[str, CanonicalVolume] = {}

    def vol(p: Path) -> CanonicalVolume:
        if str(p) not in cache:
            cache[str(p)] = load_canonical(p)
        return cache[str(p)]

    surfs = _subject_surfaces(recon) if "surfaces" in views else {}
    rows = []
    for view in views:
        if view == "surfaces":
            if not base_p.exists():
                continue
            V, seg, sm, srcs = vol(base_p), None, "outline", [base_p]
        elif view == "ribbon":
            rp = recon / "mri" / "ribbon.mgz"
            if not rp.exists() or not t1_p.exists():
                continue
            V, seg, sm, srcs = vol(t1_p), vol(rp).data, "outline", [t1_p, rp]
        elif view == "aseg":
            ap = recon / "mri" / "aseg.mgz"
            if not ap.exists() or not t1_p.exists():
                continue
            V, seg, sm, srcs = vol(t1_p), vol(ap).data, "outline", [t1_p, ap]
        elif view == "skullstrip":
            op = recon / "mri" / "orig.mgz"
            bp = recon / "mri" / ("brainmask.mgz" if (recon / "mri" / "brainmask.mgz").exists() else "brain.mgz")
            if not op.exists() or not bp.exists():
                continue
            V, seg, sm, srcs = vol(op), (vol(bp).data > 0).astype(np.int16), "outline", [op, bp]
        else:
            raise ValueError(view)
        for plane, axis in PLANES.items():
            for fr in fracs:
                idx = int(round(fr * (V.data.shape[axis] - 1)))
                fig, ax = plt.subplots(figsize=(5.2, 5.6), dpi=130)
                fig.patch.set_facecolor("black")
                render_slice(ax, V, plane, idx, surfaces=surfs if view == "surfaces" else None, seg=seg,
                             seg_mode=sm, convention=conv)
                ax.set_title(f"{rec.subject}{' ses-' + session if session else ''} | {view} | {plane} "
                             f"slice {idx} ({conv})", color="white", fontsize=8)
                fig.text(0.5, 0.012, "AUTOMATED SCREENSHOT: NOT MANUALLY REVIEWED", color="orange",
                         ha="center", fontsize=7)
                name = f"{view}_{plane}_{idx:03d}.png"
                fig.savefig(out / name, facecolor="black", bbox_inches="tight")
                plt.close(fig)
                rows.append({"subject": rec.subject, "session": session, "view": view, "plane": plane,
                             "slice_index_canonical": idx, "slice_fraction": fr, "file": name,
                             "description": SCREENSHOT_VIEWS[view], "display_convention": conv,
                             "sources": "; ".join(str(s) for s in srcs), "generated_at": now_iso(),
                             "manually_reviewed": False, "sha256": sha256(out / name)})
    cols = ["subject", "session", "view", "plane", "slice_index_canonical", "slice_fraction", "file",
            "description", "display_convention", "sources", "generated_at", "manually_reviewed", "sha256"]
    man = pd.DataFrame(rows, columns=cols)
    man.to_csv(out / "manifest.csv", index=False)
    return man


def freeview_command(cfg: dict, rec, plane: str = "coronal", out_png: str | None = None) -> list[str] | None:
    """Freeview command for a standard view (white yellow / pial red on brain.mgz). None if unavailable."""
    home = cfg.get("freesurfer", {}).get("home")
    fv = None
    if home:
        cand = Path(home).expanduser() / "bin" / "freeview"
        fv = str(cand) if cand.exists() else None
    fv = fv or shutil.which("freeview")
    if not fv:
        return None
    recon = Path(rec.recon_dir)
    cmd = [fv, "-v", str(recon / "mri" / "brain.mgz"), "-viewport", plane]
    for h in fsio.HEMIS:
        for name, col in (("white", "yellow"), ("pial", "red")):
            p, _ = fsio.resolve_surface(recon, h, name)
            if p is not None:
                cmd += ["-f", f"{p}:edgecolor={col}"]
    if out_png:
        cmd += ["-ss", out_png, "-quit"]
    return cmd


def run_freeview(cfg: dict, cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    """Run Freeview (only on explicit user request). Freeview reads, never writes, the subject directory."""
    import os
    env = dict(os.environ)
    home = cfg.get("freesurfer", {}).get("home")
    if home:
        env["FREESURFER_HOME"] = str(Path(home).expanduser())
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)


def source_records(rec, do_hash: bool = False) -> list[dict]:
    recon = Path(rec.recon_dir)
    return [file_record(recon / "mri" / v, do_hash) for v in ("orig.mgz", "brain.mgz", "aseg.mgz", "ribbon.mgz")]
