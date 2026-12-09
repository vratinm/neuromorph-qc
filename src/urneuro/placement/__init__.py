"""Automatic sEEG contact placement (prototype).

Steps: load the registered CT (:mod:`.ct`) → find shafts as straight lines of metal (:mod:`.lines`) → match each
planned shaft from the EDF channel list to a CT line (:mod:`.naming`, suggestions to confirm) → place every contact
along its line (:mod:`.contacts`) → review → export a placement table, fill YAEL's plan, and after YAEL saves, fix
its channel numbers (:mod:`.export`).
"""

from __future__ import annotations

import numpy as np

from .contacts import Adjust, Placement, place_shaft
from .ct import VIEWS, CTVolume, coregistration_paths, load_ct, projections
from .lines import ShaftLine, find_shaft_lines
from .naming import PlanShaft, assign_from_reference, read_plan, suggest

__all__ = ["Adjust", "Placement", "place_shaft", "CTVolume", "coregistration_paths", "load_ct", "projections", "VIEWS", "ShaftLine",
           "find_shaft_lines", "PlanShaft", "read_plan", "suggest", "assign_from_reference", "shaft_slice"]


def shaft_slice(ct: CTVolume, pl: Placement, half_width_mm: float = 8.0, slab_mm: float = 3.0, step: float = 0.25):
    """CT cut along the shaft's own (re-centred) path: rows = sideways offset, columns = distance along the shaft.
    Maximum over a slab of ``slab_mm``. Returns (image, t_mm, s_mm, contact_t)."""
    t_all, P = pl.profile_t, pl.path
    keep = (t_all >= pl.contact_t.min() - 8) & (t_all <= pl.contact_t.max() + 12)
    t, P = t_all[keep][::int(round(step / 0.1))], P[keep][::int(round(step / 0.1))]
    u = P[-1] - P[0]; u /= np.linalg.norm(u)
    e1 = np.cross(u, [0, 0, 1.0])
    if np.linalg.norm(e1) < 0.2:
        e1 = np.cross(u, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    s = np.arange(-half_width_mm, half_width_mm + 1e-9, step)
    img = np.full((len(s), len(t)), -1e9, np.float32)
    for d in np.arange(-slab_mm / 2, slab_mm / 2 + 1e-9, 0.5):
        pts = P[None, :, :] + s[:, None, None] * e1 + d * e2
        img = np.maximum(img, ct.sample(pts.reshape(-1, 3)).reshape(len(s), len(t)))
    # where each (refined) contact falls in this image: along-path position and sideways offset
    near = np.array([int(np.argmin(np.linalg.norm(P - x, axis=1))) for x in pl.scanner])
    ck = np.c_[t[near], [(x - P[i]) @ e1 for x, i in zip(pl.scanner, near)]]
    return img, t, s, ck
