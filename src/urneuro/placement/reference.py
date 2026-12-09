"""Validated contact positions for a subject, used to match shaft letters to CT lines (read-only).

Preferred: the deliverable ``<data_dir>/<project>/<subject>/deliverables/<subject>_electrodes_MNI.csv``, whose
``native_x/y/z`` are T1 scanner RAS. Otherwise YAEL's saved ``rave/meta/electrodes.csv`` (FreeSurfer tkrRAS,
converted to scanner RAS). Nothing here writes anywhere.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .ct import CTVolume


def load_reference(subject: str, yael_meta: str | Path | None, ct: CTVolume) -> tuple[dict[str, np.ndarray], str]:
    """({shaft: (n, 3) scanner RAS, contact 1 first}, source description); ({}, "") when there is none."""
    if yael_meta is None:
        return {}, ""
    meta = Path(yael_meta)
    deliv = meta.parents[1] / "deliverables" / f"{subject}_electrodes_MNI.csv" if len(meta.parents) > 1 else None
    if deliv is not None and deliv.exists():
        d = pd.read_csv(deliv)
        if {"shaft", "contact", "native_x", "native_y", "native_z"} <= set(d.columns):
            return ({str(s): g.sort_values("contact")[["native_x", "native_y", "native_z"]].to_numpy(float)
                     for s, g in d.groupby("shaft")}, f"validated deliverable {deliv.name}")
    saved = meta / "electrodes.csv"
    if saved.exists():
        d = pd.read_csv(saved)
        if {"LabelPrefix", "ContactOrder", "Coord_x", "Coord_y", "Coord_z"} <= set(d.columns):
            return ({str(s): ct.to_scanner(g.sort_values("ContactOrder")[["Coord_x", "Coord_y", "Coord_z"]]
                                           .to_numpy(float)) for s, g in d.groupby("LabelPrefix")},
                    "saved YAEL localization electrodes.csv")
    return {}, ""
