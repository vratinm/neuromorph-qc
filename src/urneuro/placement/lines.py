"""Find sEEG shafts in the CT as straight lines of metal inside the brain.

Sequential RANSAC on metal voxels (above an intensity threshold, inside a slightly dilated brain mask): take the
best-supported straight segment, remove everything within 2.5 mm of it (CT blooming makes shafts wider than the
fit tube), repeat. Each line runs from its deep end (nearest the brain centre) to where it leaves the brain.
Extended-range CTs (contacts at 30,000+) get a threshold scaled to the scan.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from ..electrodes.coordinates import apply
from .ct import CTVolume


@dataclass
class ShaftLine:
    index: int
    deep: np.ndarray          # scanner RAS
    entry: np.ndarray         # scanner RAS (where the metal leaves the brain)
    n_voxels: int
    deep_region: str = "?"
    entry_region: str = "?"

    @property
    def length_mm(self) -> float:
        return float(np.linalg.norm(self.entry - self.deep))

    @property
    def direction(self) -> np.ndarray:
        return (self.entry - self.deep) / max(self.length_mm, 1e-9)


def _metal_points(ct: CTVolume, thr: float, dilate: int = 2) -> np.ndarray:
    ijk = np.argwhere(ct.data > thr)
    ras = apply(ct.ijk_to_ras, ijk)
    if ct.brain_mask is None:
        return ras
    mask = ndi.binary_dilation(ct.brain_mask, iterations=dilate)
    v = np.rint(apply(np.linalg.inv(ct.mask_affine), ras)).astype(int)
    ok = np.all((v >= 0) & (v < mask.shape), axis=1)
    keep = np.zeros(len(ras), bool)
    keep[ok] = mask[tuple(v[ok].T)]
    return ras[keep]


def merge_collinear(lines: list[ShaftLine], centre: np.ndarray, max_angle_deg: float = 5.0, max_offset_mm: float = 1.5,
                    max_gap_mm: float = 16.0) -> list[ShaftLine]:
    """Join pieces of one shaft split at a long gap (grouped shafts leave ~10 mm between contact groups)."""
    lines = list(lines)
    merged = True
    while merged:
        merged = False
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                a, b = lines[i], lines[j]
                if abs(float(a.direction @ b.direction)) < np.cos(np.radians(max_angle_deg)):
                    continue
                pts = np.vstack([a.deep, a.entry, b.deep, b.entry])
                c = pts.mean(0); u = np.linalg.svd(pts - c)[2][0]
                off = np.linalg.norm((pts - c) - np.outer((pts - c) @ u, u), axis=1)
                ta, tb = sorted([(a.deep - c) @ u, (a.entry - c) @ u]), sorted([(b.deep - c) @ u, (b.entry - c) @ u])
                gap = max(tb[0] - ta[1], ta[0] - tb[1])
                if off.max() > max_offset_mm or gap > max_gap_mm:
                    continue
                t = (pts - c) @ u
                e0, e1 = c + u * t.min(), c + u * t.max()
                deep, entry = (e0, e1) if np.linalg.norm(e0 - centre) <= np.linalg.norm(e1 - centre) else (e1, e0)
                lines[i] = ShaftLine(0, deep, entry, a.n_voxels + b.n_voxels)
                del lines[j]
                merged = True
                break
            if merged:
                break
    return lines


def find_shaft_lines(ct: CTVolume, threshold: float = 2500.0, seed: int = 0, min_length_mm: float = 15.0,
                     max_lines: int = 40) -> list[ShaftLine]:
    rng = np.random.default_rng(seed)
    P = _metal_points(ct, threshold)
    if len(P) and ct.top > 4000:                  # extended-range CT: 2500 catches blooming, scale to the scan
        threshold = 0.12 * ct.top
        P = _metal_points(ct, threshold)
    if ct.brain_mask is not None:
        centre = apply(ct.mask_affine, (np.array(ct.brain_mask.shape) / 2)[None])[0]
    else:
        centre = P.mean(0) if len(P) else np.zeros(3)
    alive = np.ones(len(P), bool)
    lines: list[ShaftLine] = []
    while alive.sum() > 40 and len(lines) < max_lines:
        idx = np.flatnonzero(alive); Q = P[idx]; best = None
        for _ in range(3000):
            a, b = Q[rng.choice(len(Q), 2, replace=False)]
            u = b - a; L = np.linalg.norm(u)
            if L < 8:
                continue
            u /= L; r = Q - a
            n = int((np.linalg.norm(r - np.outer(r @ u, u), axis=1) < 1.0).sum())
            if best is None or n > best[0]:
                best = (n, a, u)
        if best is None:
            break
        _, a, u = best
        r = Q - a
        inl = np.linalg.norm(r - np.outer(r @ u, u), axis=1) < 1.2
        X = Q[inl]; c = X.mean(0); u = np.linalg.svd(X - c)[2][0]
        t = (Q - c) @ u
        inl = np.linalg.norm((Q - c) - np.outer(t, u), axis=1) < 1.2
        ts = np.sort(t[inl])
        seg = max(np.split(ts, np.flatnonzero(np.diff(ts) > 6) + 1), key=len)
        sel = inl & (t >= seg[0]) & (t <= seg[-1])
        if sel.sum() < 40:
            break
        gone = (np.linalg.norm((Q - c) - np.outer(t, u), axis=1) < 2.5) & (t >= seg[0] - 2) & (t <= seg[-1] + 2)
        alive[idx[gone | sel]] = False
        deep, ent = c + u * t[sel].max(), c + u * t[sel].min()
        if np.linalg.norm(deep - centre) > np.linalg.norm(ent - centre):
            deep, ent = ent, deep
        if seg[-1] - seg[0] > 8.0:                # short pieces are kept for merging, dropped below
            lines.append(ShaftLine(0, deep, ent, int(sel.sum())))
    lines = [ln for ln in merge_collinear(lines, centre) if ln.length_mm > min_length_mm]
    lines.sort(key=lambda s: -s.entry[1])         # front to back by entry point
    for i, s in enumerate(lines):
        s.index = i
        s.deep_region, s.entry_region = ct.region(np.vstack([s.deep, s.entry]))
    return lines
