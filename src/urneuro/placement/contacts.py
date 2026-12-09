"""Place the contacts of one shaft along its CT line.

1. Follow the metal: re-centre the line every 1 mm on the local metal centroid (handles slight bending).
2. Sample CT brightness along that path (maximum in a 1.2 mm tube), scaled to this shaft's own brightest point.
3. Find where the metal starts at the deep end.
4. Fit the contact pattern to the brightness peaks: even spacing (pitch 3.2 to 3.9 mm), or for 10/12/15/16/18
   contacts equal groups separated by a larger gap. The pattern that explains the peaks best wins.
5. Nudge each contact onto the brightness centre of its own blob (at most 1.2 mm).
6. When the profile has no contrast (CT saturated: the contacts merge into one rod) the contacts are placed from
   the tip with a calibrated offset and 3.5 mm spacing, and flagged as estimated.

Validation against hand placements (NM27 to NM32, 76 shafts, 934 contacts, given the correct shaft line, letter and
contact count): contacts visible in the CT median 0.09 mm, 99% within 1 mm; saturated estimates median 0.87 mm,
max 2.7 mm. Shaft naming is a separate step (``naming.py``) and was not part of that test.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .ct import CTVolume

# metal onset -> centre of contact 1 on saturated shafts: 0.96 mm + blur along the CT slice direction
# (fit on 76 hand-placed shafts: offset = 0.96 + 1.36 * |cos(shaft, slice axis)| * slice thickness)
TIP_OFFSET_BASE_MM, TIP_OFFSET_SLICE_GAIN = 0.96, 1.36
SAT_PITCH_MM = 3.5
MIN_CONTRAST = 0.10
GROUPINGS = {10: [(2, 5)], 12: [(2, 6), (3, 4)], 15: [(3, 5)], 16: [(2, 8)], 18: [(3, 6)]}
# shaft types the lab's hand placements show as grouped, used only when the CT is saturated:
# (groups, contacts per group, centre-to-centre gap mm)
KNOWN_PATTERNS = {("Y", 15): (3, 5, 13.1)}


@dataclass
class Adjust:
    """Manual corrections from the review step (all optional)."""
    tip_shift_mm: float = 0.0        # move the whole shaft along its axis (+ = towards the surface)
    pitch_mm: float | None = None    # force a spacing
    pattern: tuple[int, int, float] | None = None   # force (groups, per group, gap mm); (1, n, 0) = even
    refine: bool = True
    nudge_mm: tuple[float, ...] | None = None   # per-contact move along the shaft (+ = towards the surface), contact 1 first


@dataclass
class Placement:
    shaft: str
    n: int
    scanner: np.ndarray              # (n, 3) T1 scanner RAS, contact 1 = deepest
    method: str
    onset_mm: float
    tip_offset_mm: float
    pitch_mm: float
    groups: str
    gap_mm: float | None
    contrast: float
    profile_t: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    profile: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    path: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 3)))
    contact_t: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))

    @property
    def estimated(self) -> bool:
        return self.method.startswith("estimated")


def _perp(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e1 = np.cross(u, [1.0, 0, 0])
    if np.linalg.norm(e1) < 0.2:
        e1 = np.cross(u, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def follow_path(ct: CTVolume, deep: np.ndarray, entry: np.ndarray, length: float):
    u = (entry - deep) / np.linalg.norm(entry - deep)
    e1, e2 = _perp(u)
    g = np.linspace(-2.5, 2.5, 11)
    disc = np.array([(a, b) for a in g for b in g if a * a + b * b <= 6.3])
    thr = 0.4 * ct.top
    tc = np.arange(-8.0, length, 1.0)
    cen = []
    for t in tc:
        x = deep + t * u + disc[:, :1] * e1 + disc[:, 1:] * e2
        w = np.clip(ct.sample(x) - thr, 0, None)
        cen.append((x * w[:, None]).sum(0) / w.sum() if w.sum() > 0 else deep + t * u)
    cen = np.array([gaussian_filter1d(np.array(cen)[:, k], 1.5, mode="nearest") for k in range(3)]).T
    t = np.arange(tc[0], tc[-1], 0.1)
    P = np.array([np.interp(t, tc, cen[:, k]) for k in range(3)]).T
    prof = np.full(len(t), -1e9)
    for rad in (0.0, 0.6, 1.2):
        for th in (np.linspace(0, 2 * np.pi, 8, endpoint=False) if rad else [0.0]):
            prof = np.maximum(prof, ct.sample(P + rad * (np.cos(th) * e1 + np.sin(th) * e2)))
    return t, P, prof


def metal_onset(t: np.ndarray, p: np.ndarray) -> float:
    """Start of the metal run nearest the line's deep end (t = 0). Single contacts count (runs from 0.8 mm)."""
    above = gaussian_filter1d(p, 2) > 0.5
    runs, start = [], None
    for i, a in enumerate(above):
        if a and start is None:
            start = i
        if (not a or i == len(above) - 1) and start is not None:
            runs.append((start, i)); start = None
    runs = [(a, b) for a, b in runs if t[b] - t[a] >= 0.8]
    if not runs:
        return 0.0
    near = [(abs(t[a]), a) for a, b in runs if -6.0 <= t[a] <= 6.0]
    if near:
        return float(t[min(near)[1]])
    later = [a for a, b in runs if t[a] > 0]
    return float(t[later[0]]) if later else float(t[runs[-1][0]])


def offsets(n: int, pitch: float, groups: tuple[int, int] | None = None, gap: float | None = None) -> np.ndarray:
    if not groups or groups[0] <= 1:
        return pitch * np.arange(n)
    g, m = groups
    return np.array([gi * ((m - 1) * pitch + gap) + k * pitch for gi in range(g) for k in range(m)])


def fit_comb(t, p, n, onset, pitch_fixed=None, groups_fixed=None):
    ps = gaussian_filter1d(p, 2)
    f = lambda x: np.interp(x, t, ps, left=0, right=0)
    best = None
    models = [groups_fixed[:2]] if groups_fixed else [None] + GROUPINGS.get(n, [])
    pitches = [pitch_fixed] if pitch_fixed else np.arange(3.2, 3.91, 0.02)
    for groups in models:
        if groups and groups[0] <= 1:
            groups = None
        gaps = [None] if groups is None else ([groups_fixed[2]] if groups_fixed else np.arange(6.0, 16.01, 0.25))
        for gap in gaps:
            for pitch in pitches:
                off = offsets(n, pitch, groups, gap)
                mids = np.array([o + pitch / 2 for i, o in enumerate(off[:-1]) if off[i + 1] - o < pitch + 0.01])
                gl = np.array([off[i] + (off[i + 1] - off[i]) / 2 for i in range(n - 1) if off[i + 1] - off[i] > pitch + 0.01])
                t0s = np.arange(onset - 0.5, onset + 3.0, 0.05)
                pk = f(t0s[:, None] + off[None]).mean(1)
                tr = f(t0s[:, None] + mids[None]).mean(1) if len(mids) else np.zeros(len(t0s))
                score = pk - tr
                if groups is not None:
                    score = score - 0.5 * np.clip(f(t0s[:, None] + gl[None]).mean(1) - tr, 0, None) - 0.02
                i = int(np.argmax(score))
                if best is None or score[i] > best[0]:
                    best = (float(score[i]), float(t0s[i]), float(pitch), groups, gap, float(pk[i] - tr[i]))
    return best


def refine_contacts(ct: CTVolume, X: np.ndarray, u: np.ndarray, along: bool = True, max_move: float = 1.2) -> np.ndarray:
    g = np.arange(-1.75, 1.76, 0.25)
    grid = np.array([(a, b, c) for a in g for b in g for c in g if a * a + b * b + c * c <= 1.75 ** 2])
    Y = X.copy()
    for _ in range(2):
        for i in range(len(Y)):
            pts = Y[i] + grid; v = ct.sample(pts); w = np.clip(v - 0.6 * v.max(), 0, None)
            if w.sum() <= 0:
                continue
            d = (pts * w[:, None]).sum(0) / w.sum() - Y[i]
            if not along:
                d -= (d @ u) * u
            Y[i] = Y[i] + d
        mv = np.linalg.norm(Y - X, axis=1)
        Y[mv > max_move] = X[mv > max_move]
    return Y


def place_shaft(ct: CTVolume, deep: np.ndarray, entry: np.ndarray, n: int, shaft: str = "",
                adjust: Adjust | None = None) -> Placement:
    adjust = adjust or Adjust()
    u = (entry - deep) / np.linalg.norm(entry - deep)
    length = max(np.linalg.norm(entry - deep), n * 4.0) + 20
    t, P, prof = follow_path(ct, deep, entry, length)
    window = prof[(t >= -2) & (t <= n * 3.6 + 5)]
    local_top = float(np.percentile(window, 98)) if len(window) else ct.top
    top = min(ct.top, local_top) if local_top > 0.15 * ct.top else ct.top
    p = np.clip(prof / top, -0.5, 1.2)
    onset = metal_onset(t, p)
    score, t0, pitch, groups, gap, contrast = fit_comb(t, p, n, onset, adjust.pitch_mm, adjust.pattern)
    saturated = contrast < MIN_CONTRAST
    if saturated:
        off = TIP_OFFSET_BASE_MM + TIP_OFFSET_SLICE_GAIN * abs(float(u @ ct.slice_dir)) * ct.slice_mm
        pat = adjust.pattern or KNOWN_PATTERNS.get((shaft, n))
        groups, gap = ((pat[0], pat[1]), pat[2]) if pat and pat[0] > 1 else (None, None)
        t0, pitch = onset + off, adjust.pitch_mm or SAT_PITCH_MM
        method = "estimated: CT saturated, " + (f"{groups[0]} groups of {groups[1]}" if groups else "even spacing") + " from the tip"
    else:
        method = "fitted to CT peaks" + (f", {groups[0]} groups of {groups[1]}, gap {gap:.2f} mm" if groups else "")
    t0 += adjust.tip_shift_mm
    nudged = bool(adjust.nudge_mm) and any(adjust.nudge_mm)
    if nudged and len(adjust.nudge_mm) != n:
        raise ValueError(f"{shaft}: {len(adjust.nudge_mm)} contact moves given for {n} contacts")
    if adjust.tip_shift_mm or adjust.pitch_mm or adjust.pattern or nudged:
        method += " (adjusted in review)"
    tk = t0 + offsets(n, pitch, groups, gap)
    if nudged:
        tk = tk + np.asarray(adjust.nudge_mm, float)
    X = np.array([np.interp(tk, t, P[:, k]) for k in range(3)]).T
    if adjust.refine:     # a hand-moved shaft is only re-centred sideways, so the moves are kept
        X = refine_contacts(ct, X, u, along=not saturated and not adjust.tip_shift_mm and not nudged)
    return Placement(shaft, n, X, method, round(onset, 2), round(t0 - onset, 2), round(pitch, 3),
                     "" if not groups else f"{groups[0]}x{groups[1]}", None if gap is None else round(gap, 2),
                     round(contrast, 3), t, prof / top, P, tk)
