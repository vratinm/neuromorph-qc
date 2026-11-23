"""Coordinate spaces and transforms (Module C2).

Spaces (all mm unless voxel):

``scanner_ras``  Scanner/world RAS of the pre-implant T1 (NIfTI/MGH ``vox2ras``; BIDS "ScanRAS").
``fs_tkr_ras``   FreeSurfer *surface RAS* ("tkregister RAS") of the conformed ``orig.mgz``; the space of
                 ``?h.white``/``?h.pial`` vertices. Differs from scanner RAS by the c_ras translation.
``voxel_orig``   0-based voxel indices (column, row, slice) of ``orig.mgz``.
``mni152``       Template space. NOT convertible to native space here: no inverse warp is assumed.

Matrix convention: 4×4 homogeneous, column vectors, ``p_target = M @ [x, y, z, 1]ᵀ``.

    scanner → tkr :  M_tkr · M_scanner⁻¹      (M_* are orig.mgz vox2ras / vox2ras-tkr)
    voxel   → tkr :  M_tkr
    voxel   → scanner : M_scanner

The space of an input is always declared by its importer/format or by the user, never inferred from the
numeric range of the coordinates.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .. import freesurfer_io as fsio
from ..provenance import sha256

SPACES = {
    "scanner_ras": "Scanner RAS of the pre-implant T1 (mm)",
    "fs_tkr_ras": "FreeSurfer surface RAS / tkregister RAS of orig.mgz (mm)",
    "voxel_orig": "0-based voxel index of orig.mgz",
    "mni152": "MNI152 template space (mm); no native inverse available",
}
NATIVE = "fs_tkr_ras"
CONVENTION = "4x4 homogeneous, column vectors: p_target = M @ [x, y, z, 1]^T; voxel indices 0-based"


class UnsupportedTransform(ValueError):
    """Requested transform is undefined, ambiguous or not available for this subject."""


@dataclass
class Transform:
    source: str
    target: str
    matrix: list[list[float]]
    derived_from: str
    method: str
    inverse_residual_mm: float | None = None

    def apply(self, P: np.ndarray) -> np.ndarray:
        return apply(np.asarray(self.matrix), P)


def apply(M: np.ndarray, P: np.ndarray) -> np.ndarray:
    P = np.atleast_2d(np.asarray(P, dtype=float))
    return (np.asarray(M) @ np.c_[P, np.ones(len(P))].T).T[:, :3]


@dataclass
class SubjectFrame:
    """Coordinate frame of one FreeSurfer subject, derived from orig.mgz."""

    orig_path: str
    vox2ras: np.ndarray
    vox2ras_tkr: np.ndarray
    shape: tuple[int, ...]
    orig_sha256: str | None = None
    mri_info_check: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_recon(cls, recon_dir: str | Path, fs_home: str | None = None, do_hash: bool = True) -> "SubjectFrame":
        p = Path(recon_dir) / "mri" / "orig.mgz"
        if not p.exists():
            raise UnsupportedTransform(f"{p} missing: native coordinate frame undefined")
        g = fsio.read_volume_geometry(p)
        fr = cls(str(p), g.vox2ras, g.vox2ras_tkr, g.shape, sha256(p) if do_hash else None)
        fr.mri_info_check = mri_info_crosscheck(p, g, fs_home)
        return fr

    def matrix(self, source: str, target: str) -> np.ndarray:
        S, T = self.vox2ras, self.vox2ras_tkr
        table = {
            ("scanner_ras", "fs_tkr_ras"): T @ np.linalg.inv(S),
            ("fs_tkr_ras", "scanner_ras"): S @ np.linalg.inv(T),
            ("voxel_orig", "fs_tkr_ras"): T,
            ("fs_tkr_ras", "voxel_orig"): np.linalg.inv(T),
            ("voxel_orig", "scanner_ras"): S,
            ("scanner_ras", "voxel_orig"): np.linalg.inv(S),
        }
        if source == target:
            return np.eye(4)
        if (source, target) not in table:
            raise UnsupportedTransform(
                f"no validated transform {source} → {target}" +
                (" (template→native requires an inverse warp, which is not available)" if "mni152" in (source, target)
                 else ""))
        return table[(source, target)]

    def transform(self, source: str, target: str) -> Transform:
        for s in (source, target):
            if s not in SPACES:
                raise UnsupportedTransform(f"unknown coordinate space {s!r}; known: {sorted(SPACES)}")
        M = self.matrix(source, target)
        Minv = self.matrix(target, source)
        # inverse consistency on a box of test points spanning the volume
        corners = np.array([[i, j, k] for i in (0, 255) for j in (0, 255) for k in (0, 255)], float) - 128
        resid = float(np.max(np.linalg.norm(apply(Minv, apply(M, corners)) - corners, axis=1)))
        return Transform(source, target, M.tolist(), f"orig.mgz header ({self.orig_path})",
                         "FreeSurfer vox2ras / vox2ras-tkr (nibabel MGHHeader)", resid)

    def c_ras(self) -> np.ndarray:
        """Translation between scanner and surface RAS (scanner = tkr + c_ras for conformed volumes)."""
        return apply(self.matrix("fs_tkr_ras", "scanner_ras"), np.zeros((1, 3)))[0]

    def record(self) -> dict[str, Any]:
        return {"orig_path": self.orig_path, "orig_sha256": self.orig_sha256, "shape": list(self.shape),
                "vox2ras": self.vox2ras.tolist(), "vox2ras_tkr": self.vox2ras_tkr.tolist(),
                "c_ras": self.c_ras().tolist(), "convention": CONVENTION, "mri_info_check": self.mri_info_check}


def mri_info_crosscheck(path: Path, g: fsio.VolumeGeometry, fs_home: str | None) -> dict[str, Any]:
    """Compare nibabel's matrices with FreeSurfer's ``mri_info`` when FreeSurfer is installed."""
    exe = None
    if fs_home:
        cand = Path(os.path.expanduser(fs_home)) / "bin" / "mri_info"
        exe = str(cand) if cand.exists() else None
    exe = exe or shutil.which("mri_info")
    if not exe:
        return {"performed": False, "reason": "mri_info not available"}
    env = dict(os.environ)
    if fs_home:
        env["FREESURFER_HOME"] = os.path.expanduser(fs_home)
    out: dict[str, Any] = {"performed": True, "tool": exe}
    for flag, M in (("--vox2ras", g.vox2ras), ("--vox2ras-tkr", g.vox2ras_tkr)):
        try:
            r = subprocess.run([exe, flag, str(path)], capture_output=True, text=True, timeout=60, env=env)
            vals = [float(x) for x in r.stdout.split()][-16:]
            A = np.array(vals).reshape(4, 4)
            out[flag] = {"max_abs_diff": float(np.max(np.abs(A - M))), "ok": bool(np.allclose(A, M, atol=1e-3))}
        except Exception as e:  # noqa: BLE001
            out[flag] = {"ok": None, "error": f"{type(e).__name__}: {e}"}
    out["ok"] = all(v.get("ok") for k, v in out.items() if k.startswith("--"))
    return out


def to_native(P: np.ndarray, space: str, frame: SubjectFrame) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Transform N×3 coordinates in ``space`` to surface RAS. Returns (coords, transform chain)."""
    if space not in SPACES:
        raise UnsupportedTransform(f"unknown coordinate space {space!r}")
    if space == NATIVE:
        return np.asarray(P, float), [{"source": NATIVE, "target": NATIVE, "matrix": np.eye(4).tolist(),
                                       "method": "identity"}]
    t = frame.transform(space, NATIVE)
    return t.apply(P), [asdict(t)]


def landmark_check(primary: np.ndarray, primary_space: str, alternate: np.ndarray, alternate_space: str,
                   frame: SubjectFrame, tolerance_mm: float) -> dict[str, Any]:
    """Validate the transform chain with independently stored coordinates of the same contacts.

    Both coordinate sets are mapped to surface RAS; the per-contact disagreement must be below tolerance.
    Also reports the disagreement if the spaces were (wrongly) treated as identical, to show the stakes.
    """
    a, _ = to_native(primary, primary_space, frame)
    b, _ = to_native(alternate, alternate_space, frame)
    ok_rows = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    err = np.linalg.norm(a[ok_rows] - b[ok_rows], axis=1)
    naive = np.linalg.norm(np.asarray(primary)[ok_rows] - np.asarray(alternate)[ok_rows], axis=1)
    return {
        "primary_space": primary_space, "alternate_space": alternate_space, "n": int(ok_rows.sum()),
        "max_error_mm": float(err.max()) if err.size else None,
        "median_error_mm": float(np.median(err)) if err.size else None,
        "tolerance_mm": tolerance_mm, "passed": bool(err.size and err.max() <= tolerance_mm),
        "error_if_spaces_treated_as_identical_mm": float(np.median(naive)) if naive.size else None,
    }
