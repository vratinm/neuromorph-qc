"""Module A3: hemispheric asymmetry of regional thickness.

Convention (documented in every output):

    LI = (L − R) / (L + R)

LI > 0: left thicker; LI < 0: right thicker; range (−1, 1) for positive thickness.
``percent_difference = 100 · (L − R) / ((L + R) / 2)`` (difference relative to the bilateral mean).
``absolute_difference_mm = |L − R|``.
Undefined values (a side missing, or L + R = 0) are NaN with a reason, never 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LI_CONVENTION = "LI = (Left - Right) / (Left + Right); positive = left thicker"


def laterality_index(left: float, right: float) -> tuple[float, str]:
    if left is None or right is None or not np.isfinite(left) or not np.isfinite(right):
        return np.nan, "missing hemisphere value"
    s = left + right
    if s == 0:
        return np.nan, "zero denominator (L + R = 0)"
    return (left - right) / s, ""


def hemispheric_asymmetry(regional: pd.DataFrame, value_col: str = "mean_thickness_mm") -> pd.DataFrame:
    """Matched left/right regions from a regional table (default: FreeSurfer native ThickAvg)."""
    rows = []
    if regional.empty or value_col not in regional:
        return pd.DataFrame(columns=["subject", "region", "left_thickness_mm", "right_thickness_mm",
                                     "absolute_difference_mm", "percent_difference", "laterality_index",
                                     "undefined_reason", "value_source", "li_convention"])
    regional = regional[regional["region"].notna()]
    for (subj,), g in regional.groupby(["subject"]):
        lh = g[g["hemisphere"] == "lh"].set_index("region")[value_col]
        rh = g[g["hemisphere"] == "rh"].set_index("region")[value_col]
        for reg in sorted(set(lh.index) | set(rh.index)):
            L = float(lh[reg]) if reg in lh.index else np.nan
            R = float(rh[reg]) if reg in rh.index else np.nan
            li, why = laterality_index(L, R)
            mean = (L + R) / 2 if np.isfinite(L) and np.isfinite(R) else np.nan
            rows.append({
                "subject": subj, "region": reg, "left_thickness_mm": L, "right_thickness_mm": R,
                "absolute_difference_mm": abs(L - R) if np.isfinite(mean) else np.nan,
                "percent_difference": 100 * (L - R) / mean if np.isfinite(mean) and mean != 0 else np.nan,
                "laterality_index": li, "undefined_reason": why,
                "value_source": f"{value_col} (freesurfer_native)" if value_col == "mean_thickness_mm" else value_col,
                "li_convention": LI_CONVENTION,
            })
    return pd.DataFrame(rows)
