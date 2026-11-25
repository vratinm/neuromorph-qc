"""CT access for automatic contact placement.

The CT stays on its own grid. Points are given in T1 scanner RAS and sampled through the registration matrix
``CT_IJK_to_MR_RAS`` (0-based CT voxel → T1 scanner RAS, as written by RAVE/YAEL). FreeSurfer surface RAS
(tkrRAS, what YAEL shows as Coord_x/y/z) comes from orig.mgz through :class:`SubjectFrame`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

from ..config import expand
from ..electrodes.coordinates import SubjectFrame, apply


@dataclass
class CTVolume:
    data: np.ndarray                 # CT intensities (HU-like), CT voxel grid
    ijk_to_ras: np.ndarray           # 4x4, 0-based CT voxel -> T1 scanner RAS
    scanner_to_tkr: np.ndarray       # 4x4, scanner RAS -> FreeSurfer tkrRAS
    brain_mask: np.ndarray | None = None      # boolean, on mask_affine's grid (optional)
    mask_affine: np.ndarray | None = None
    labels: np.ndarray | None = None          # aparc+aseg on labels_affine's grid (optional)
    labels_affine: np.ndarray | None = None
    lut: dict[int, str] = field(default_factory=dict)
    top: float = 0.0                 # brightest metal level (99.5th percentile of metal inside the brain)
    sources: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.ras_to_ijk = np.linalg.inv(self.ijk_to_ras)
        sizes = np.linalg.norm(self.ijk_to_ras[:3, :3], axis=0)
        k = int(np.argmax(sizes)) if sizes.max() - sizes.min() > 0.05 else 2
        self.slice_dir = self.ijk_to_ras[:3, k] / sizes[k]
        self.slice_mm = float(sizes[k])
        self.voxel_mm = sizes
        if not self.top:
            self.top = self._metal_top()

    # -- sampling -------------------------------------------------------------------------------------
    def sample(self, ras: np.ndarray, order: int = 1) -> np.ndarray:
        ijk = apply(self.ras_to_ijk, np.atleast_2d(ras)).T
        return map_coordinates(self.data, ijk, order=order, cval=-1000.0)

    def to_tkr(self, ras: np.ndarray) -> np.ndarray:
        return apply(self.scanner_to_tkr, np.atleast_2d(ras))

    def to_scanner(self, tkr: np.ndarray) -> np.ndarray:
        return apply(np.linalg.inv(self.scanner_to_tkr), np.atleast_2d(tkr))

    def in_brain(self, ras: np.ndarray, dilate_vox: int = 0) -> np.ndarray:
        if self.brain_mask is None:
            return np.ones(len(np.atleast_2d(ras)), bool)
        v = np.rint(apply(np.linalg.inv(self.mask_affine), np.atleast_2d(ras))).astype(int)
        ok = np.all((v >= 0) & (v < self.brain_mask.shape), axis=1)
        out = np.zeros(len(v), bool)
        out[ok] = self.brain_mask[tuple(v[ok].T)]
        return out

    def region(self, ras: np.ndarray) -> list[str]:
        if self.labels is None:
            return ["?"] * len(np.atleast_2d(ras))
        v = np.rint(apply(np.linalg.inv(self.labels_affine), np.atleast_2d(ras))).astype(int)
        v = np.clip(v, 0, np.array(self.labels.shape) - 1)
        return [self.lut.get(int(self.labels[tuple(x)]), str(int(self.labels[tuple(x)]))) for x in v]

    def _metal_top(self) -> float:
        if self.brain_mask is not None:
            ijk = np.argwhere(self.brain_mask[::3, ::3, ::3]) * 3
            v = self.sample(apply(self.mask_affine, ijk))
        else:
            v = self.data[::3, ::3, ::3].ravel()
        metal = v[v > 2000]
        return float(np.percentile(metal, 99.5)) if len(metal) > 50 else float(self.data.max())


def coregistration_paths(cfg: dict, subject: str) -> dict[str, Path]:
    coreg = (cfg.get("electrodes", {}) or {}).get("coregistration", {}) or {}
    out = {}
    for k in ("ct_raw", "ct_ijk_to_mr_ras"):
        p = expand(coreg.get(k), subject)
        if p and p.exists():
            out[k] = p
    return out


def load_ct(cfg: dict, subject: str, recon_dir: str | Path, lut: dict[int, str] | None = None) -> CTVolume:
    """Raw CT + registration matrix from the configured coregistration paths; mask and labels from the recon."""
    paths = coregistration_paths(cfg, subject)
    missing = {"ct_raw", "ct_ijk_to_mr_ras"} - set(paths)
    if missing:
        raise FileNotFoundError(f"{subject}: missing {sorted(missing)} (electrodes.coregistration in the config)")
    ct = nib.load(str(paths["ct_raw"]))
    data = np.asanyarray(ct.dataobj).astype(np.float32)
    if np.nanpercentile(data, 1) >= 0:            # stored without the HU offset
        data -= 1024
    M = np.loadtxt(paths["ct_ijk_to_mr_ras"])
    if M.shape != (4, 4):
        raise ValueError(f"{paths['ct_ijk_to_mr_ras']}: expected a 4x4 matrix")
    recon = Path(recon_dir)
    frame = SubjectFrame.from_recon(recon, None, do_hash=False)
    kw: dict = {}
    bm = recon / "mri" / "brainmask.mgz"
    if bm.exists():
        img = nib.load(str(bm)); kw.update(brain_mask=np.asanyarray(img.dataobj) > 0, mask_affine=img.affine)
    aa = recon / "mri" / "aparc+aseg.mgz"
    if aa.exists():
        img = nib.load(str(aa)); kw.update(labels=np.asanyarray(img.dataobj), labels_affine=img.affine)
    return CTVolume(data, M, frame.matrix("scanner_ras", "fs_tkr_ras"), lut=lut or {},
                    sources={k: str(v) for k, v in paths.items()} | {"recon": str(recon)}, **kw)
