"""Shaft geometry QC (Module D2).

Per localized shaft: principal-axis fit (SVD), perpendicular residuals, inter-contact spacing, ordering
along the axis, bends between consecutive segments, duplicates and outliers. Thresholds are configurable
(``geometry`` in config.yaml). Provisional (unlocalized) trajectories are never used to create contacts.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def fit_axis(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares line through P: (centroid, unit direction, projection t, perpendicular residual)."""
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c)
    u = vt[0]
    t = (P - c) @ u
    resid = np.linalg.norm((P - c) - np.outer(t, u), axis=1)
    return c, u, t, resid


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def shaft_geometry(contacts: pd.DataFrame, gcfg: dict, xyz: tuple[str, str, str] = ("x_native", "y_native", "z_native")
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-shaft table, per-contact table). ``contacts`` needs shaft, contact_number and xyz columns."""
    dup_tol = float(gcfg.get("duplicate_tol_mm", 0.5))
    lo, hi = gcfg.get("spacing_plausible_mm", [1.5, 12.0])
    rel_tol = float(gcfg.get("spacing_rel_tol", 0.25))
    max_res = float(gcfg.get("max_residual_mm", 2.0))
    max_bend = float(gcfg.get("max_bend_deg", 25.0))
    shafts, per_contact = [], []
    ok_all = contacts[np.isfinite(contacts[list(xyz)].to_numpy(float)).all(axis=1)]
    # global duplicates (also across shafts)
    gdup: dict[str, list[str]] = {}
    if len(ok_all) > 1:
        tree = cKDTree(ok_all[list(xyz)].to_numpy(float))
        for i, j in tree.query_pairs(dup_tol):
            a, b = ok_all["contact_id"].iloc[i], ok_all["contact_id"].iloc[j]
            gdup.setdefault(a, []).append(b)
            gdup.setdefault(b, []).append(a)
    for shaft, g in contacts.groupby("shaft", sort=True):
        g = g.sort_values("contact_number")
        have = np.isfinite(g[list(xyz)].to_numpy(float)).all(axis=1)
        gl = g[have]
        rec: dict[str, Any] = {"shaft": shaft, "n_contacts": int(len(g)), "n_localized": int(have.sum())}
        flags: list[str] = []
        nums = g["contact_number"].dropna().astype(int).to_numpy()
        if nums.size:
            expected = set(range(int(nums.min()), int(nums.max()) + 1))
            missing = sorted(expected - set(nums))
            rec["contact_numbers"] = f"{nums.min()}–{nums.max()}"
            rec["missing_contact_numbers"] = ",".join(map(str, missing))
            if missing:
                flags.append(f"contact numbers missing: {missing}")
            dupn = sorted(set(nums[pd.Series(nums).duplicated()]))
            if dupn:
                flags.append(f"duplicate contact numbers: {dupn}")
        if len(gl) < 2:
            rec["status"] = "insufficient contacts"
            rec["qc_flags"] = "; ".join(flags + ["fewer than 2 localized contacts"])
            shafts.append(rec)
            continue
        P = gl[list(xyz)].to_numpy(float)
        c, u, t, resid = fit_axis(P)
        num = gl["contact_number"].to_numpy(float)
        rho = _rank_corr(num, t)
        if rho < 0:                     # orient axis so contact numbers increase along +u
            u, t, rho = -u, -t, -rho
        steps = np.diff(P, axis=0)
        spacing = np.linalg.norm(steps, axis=1)
        dn = np.diff(num)
        per_step = spacing / np.where(dn > 0, dn, np.nan)   # spacing per contact-number step
        med = float(np.nanmedian(per_step)) if per_step.size else np.nan
        bends = []
        for k in range(len(steps) - 1):
            a, b = steps[k], steps[k + 1]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            bends.append(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1, 1))) if na > 0 and nb > 0 else np.nan)
        bends = np.array(bends)
        inversions = int(np.sum(np.diff(t) <= 0))
        rec.update({
            "axis_x": u[0], "axis_y": u[1], "axis_z": u[2], "length_mm": float(t.max() - t.min()),
            "median_spacing_mm": med, "min_spacing_mm": float(np.nanmin(spacing)), "max_spacing_mm": float(np.nanmax(spacing)),
            "max_residual_mm": float(resid.max()), "rms_residual_mm": float(np.sqrt((resid ** 2).mean())),
            "max_bend_deg": float(np.nanmax(bends)) if bends.size else 0.0,
            "order_rank_corr": rho, "order_inversions": inversions,
            "contact1_more_medial": bool(abs(P[0, 0]) < abs(P[-1, 0])),
        })
        if inversions:
            flags.append(f"{inversions} ordering inversion(s) along the fitted axis")
        if not (lo <= med <= hi):
            flags.append(f"median spacing {med:.2f} mm outside plausible [{lo}, {hi}]")
        if rec["max_residual_mm"] > max_res:
            flags.append(f"max residual {rec['max_residual_mm']:.2f} mm > {max_res}")
        if rec["max_bend_deg"] > max_bend:
            flags.append(f"bend {rec['max_bend_deg']:.1f}° > {max_bend}°")
        # per-contact rows
        prev_sp = np.r_[np.nan, per_step]
        next_sp = np.r_[per_step, np.nan]
        bend_at = np.r_[np.nan, bends, np.nan]
        for k, (_, r) in enumerate(gl.iterrows()):
            cf = []
            for name, s in (("previous", prev_sp[k]), ("next", next_sp[k])):
                if np.isfinite(s) and np.isfinite(med) and med > 0 and abs(s - med) / med > rel_tol:
                    cf.append(f"spacing to {name} {s:.2f} mm vs shaft median {med:.2f}")
                if np.isfinite(s) and not (lo <= s <= hi):
                    cf.append(f"spacing to {name} {s:.2f} mm implausible")
            if resid[k] > max_res:
                cf.append(f"residual {resid[k]:.2f} mm from shaft axis")
            if np.isfinite(bend_at[k]) and bend_at[k] > max_bend:
                cf.append(f"direction change {bend_at[k]:.1f}°")
            if r["contact_id"] in gdup:
                cf.append(f"duplicate position with {', '.join(gdup[r['contact_id']])}")
            per_contact.append({"contact_id": r["contact_id"], "shaft": shaft, "contact_number": r["contact_number"],
                                "axis_position_mm": float(t[k]), "residual_mm": float(resid[k]),
                                "spacing_prev_mm": prev_sp[k], "spacing_next_mm": next_sp[k],
                                "bend_deg": bend_at[k], "geometry_flags": "; ".join(cf),
                                "geometry_outlier": bool(resid[k] > max_res or r["contact_id"] in gdup)})
        n_flag = sum(1 for pc in per_contact if pc["shaft"] == shaft and pc["geometry_flags"])
        if n_flag:
            flags.append(f"{n_flag} contact(s) with geometry flags")
        dups_here = sorted({cid for cid in gl["contact_id"] if cid in gdup})
        if dups_here:
            flags.append(f"duplicate coordinates: {dups_here}")
        rec["status"] = "warning" if flags else "ok"
        rec["qc_flags"] = "; ".join(flags)
        shafts.append(rec)
    return pd.DataFrame(shafts), pd.DataFrame(per_contact)


def point_to_segment(P: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(P - (a + np.outer(t, ab)), axis=1)


def match_provisional(traj: pd.DataFrame, contacts: pd.DataFrame, tol_mm: float,
                      xyz: tuple[str, str, str] = ("x_native", "y_native", "z_native")) -> pd.DataFrame:
    """Is a provisional trajectory already represented by a localized shaft?

    A trajectory is *superseded* by shaft S if the median distance from S's contacts to the trajectory segment
    is below ``tol_mm`` and at least half of S's contacts are within ``tol_mm``. Only unmatched trajectories
    should still be displayed as provisional.
    """
    rows = []
    loc = contacts[np.isfinite(contacts[list(xyz)].to_numpy(float)).all(axis=1)]
    for _, tr in traj.iterrows():
        a = tr[["deep_x", "deep_y", "deep_z"]].to_numpy(float)
        b = tr[["outer_x", "outer_y", "outer_z"]].to_numpy(float)
        best = (None, np.inf, 0.0)
        for shaft, g in loc.groupby("shaft"):
            d = point_to_segment(g[list(xyz)].to_numpy(float), a, b)
            med, frac = float(np.median(d)), float(np.mean(d <= tol_mm))
            if med < best[1]:
                best = (shaft, med, frac)
        matched = best[0] is not None and best[1] <= tol_mm and best[2] >= 0.5
        rows.append({"trajectory_id": tr["trajectory_id"], "closest_localized_shaft": best[0],
                     "median_distance_mm": best[1], "fraction_within_tol": best[2], "superseded": bool(matched),
                     "status": "superseded by localized shaft" if matched else "provisional (not localized)",
                     "length_mm": float(np.linalg.norm(b - a))})
    return pd.DataFrame(rows)
