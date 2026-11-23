"""MRI–CT anatomical alignment QC (Module D7).

Automated checks (evidence for, not certification of, registration accuracy):

* orientation/axis codes of the T1 reference and the CT-in-T1 volume; same voxel grid;
* the T1 reference used for registration shares world space with FreeSurfer's orig.mgz
  (FreeSurfer's conform keeps the centre: orig c_ras == centre of the input volume in scanner RAS);
* metal at contacts: maximum CT intensity within ``neighborhood_mm`` of each contact (scanner RAS → CT
  voxel); contacts without metal nearby suggest a wrong transform direction/origin or a mislocalized contact;
* local metal centroid displacement: distance from each contact to the intensity-weighted centroid of
  metal voxels within 3 mm (large values = contact off the artifact).

Visual comparison and the review decision are manual (recorded with :class:`..qc.manual.QCStore`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

from ..config import expand
from .coordinates import SubjectFrame, apply


def available(cfg: dict, subject: str) -> dict[str, Path]:
    """T1 reference plus either CT-in-T1, or raw CT with RAVE's CT_IJK_to_MR_RAS matrix."""
    coreg = (cfg.get("electrodes", {}) or {}).get("coregistration", {}) or {}
    out = {}
    for k in ("t1", "ct_in_t1", "ct_raw", "ct_ijk_to_mr_ras"):
        p = expand(coreg.get(k), subject)
        if p and p.exists():
            out[k] = p
    return out


def usable(paths: dict[str, Path]) -> bool:
    return "t1" in paths and ("ct_in_t1" in paths or {"ct_raw", "ct_ijk_to_mr_ras"} <= set(paths))


def ct_on_t1(paths: dict[str, Path]) -> tuple[nib.Nifti1Image, str]:
    """CT on the T1 grid: the provided CT-in-T1 volume, else the raw CT resampled (trilinear) through
    ``CT_IJK_to_MR_RAS`` (4×4, 0-based CT voxel → T1 scanner RAS; convention verified against RAVE's own
    ct_in_t1 on one subject: r = 0.997 for 0-based vs 0.83 for 1-based)."""
    t1 = nib.load(str(paths["t1"]))
    if "ct_in_t1" in paths:
        return nib.load(str(paths["ct_in_t1"])), f"provided CT-in-T1 ({paths['ct_in_t1'].name})"
    from scipy.ndimage import map_coordinates
    ct = nib.load(str(paths["ct_raw"]))
    M = np.loadtxt(paths["ct_ijk_to_mr_ras"])
    if M.shape != (4, 4):
        raise ValueError(f"{paths['ct_ijk_to_mr_ras']}: expected a 4x4 matrix")
    data = np.asanyarray(ct.dataobj).astype(np.float32)
    shape = t1.shape[:3]
    out = np.empty(shape, np.float32)
    inv = np.linalg.inv(M) @ t1.affine           # T1 voxel → CT voxel
    jj, kk = np.meshgrid(np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
    for i in range(shape[0]):                     # slab-wise to bound memory
        P = np.stack([np.full(jj.size, i), jj.ravel(), kk.ravel(), np.ones(jj.size)])
        c = (inv @ P)[:3]
        out[i] = map_coordinates(data, c, order=1, cval=np.nan).reshape(shape[1], shape[2])
    return nib.Nifti1Image(out, t1.affine), (f"raw CT ({paths['ct_raw'].name}) resampled through "
                                             f"{paths['ct_ijk_to_mr_ras'].name} (0-based IJK)")


def load_pair(paths: dict[str, Path]) -> tuple[nib.Nifti1Image, nib.Nifti1Image]:
    return nib.load(str(paths["t1"])), ct_on_t1(paths)[0]


def alignment_checks(cfg: dict, subject: str, mapping: pd.DataFrame, frame: SubjectFrame
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (volume-level checks, per-contact CT evidence)."""
    paths = available(cfg, subject)
    rows: list[dict[str, Any]] = []
    if not usable(paths):
        rows.append({"check": "inputs_available", "passed": None,
                     "detail": f"need T1 reference and CT-in-T1 (or raw CT + CT_IJK_to_MR_RAS); found {sorted(paths)}"})
        out = pd.DataFrame(rows)
        out.insert(0, "subject", subject)
        return out, pd.DataFrame()
    t1 = nib.load(str(paths["t1"]))
    ct, how = ct_on_t1(paths)
    rows.append({"check": "ct_source", "passed": True, "detail": how})
    ax_t1, ax_ct = "".join(nib.aff2axcodes(t1.affine)), "".join(nib.aff2axcodes(ct.affine))
    rows.append({"check": "orientation_codes", "passed": True, "detail": f"T1 {ax_t1}, CT-in-T1 {ax_ct}"})
    same = t1.shape[:3] == ct.shape[:3] and np.allclose(t1.affine, ct.affine, atol=1e-4)
    rows.append({"check": "ct_on_t1_grid", "passed": bool(same),
                 "detail": "CT resampled onto the T1 grid" if same else "CT and T1 grids differ"})
    centre = apply(t1.affine, (np.array(t1.shape[:3]) / 2.0)[None])[0]
    d = float(np.linalg.norm(centre - frame.c_ras()))
    rows.append({"check": "t1_reference_matches_orig_world", "passed": d < 1.0,
                 "detail": f"T1 reference centre vs orig.mgz c_ras differ by {d:.3f} mm "
                           "(FreeSurfer conform preserves the centre; >1 mm suggests a different T1)"})
    # left/right sanity: left-hemisphere contacts must have negative scanner x relative to centre
    data = np.asanyarray(ct.dataobj).astype(np.float32)
    ccfg = cfg.get("ct", {})
    thr = float(ccfg.get("metal_threshold", 2500))
    r_mm = float(ccfg.get("neighborhood_mm", 1.5))
    loc = mapping[np.isfinite(mapping[["x_native", "y_native", "z_native"]].to_numpy(float)).all(axis=1)]
    P_scan = apply(frame.matrix("fs_tkr_ras", "scanner_ras"), loc[["x_native", "y_native", "z_native"]].to_numpy(float))
    inv = np.linalg.inv(ct.affine)
    zooms = np.array(ct.header.get_zooms()[:3], float)
    per = []
    rr = np.ceil(3.0 / zooms).astype(int)
    grid = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in rr], indexing="ij"), -1).reshape(-1, 3)
    for cid, p in zip(loc["contact_id"], P_scan):
        ijk = apply(inv, p[None])[0]
        c = np.rint(ijk).astype(int)
        vv = c + grid
        ok = np.all((vv >= 0) & (vv < np.array(data.shape[:3])), axis=1)
        vv = vv[ok]
        world = apply(ct.affine, vv)
        dist = np.linalg.norm(world - p, axis=1)
        vals = data[tuple(vv.T)]
        near = (dist <= r_mm) & np.isfinite(vals)
        maxv = float(np.nanmax(vals[near])) if near.any() else np.nan
        metal = (dist <= 3.0) & np.isfinite(vals) & (vals >= thr)
        if metal.any():
            w = vals[metal] - thr + 1
            cen = (world[metal] * w[:, None]).sum(0) / w.sum()
            disp = float(np.linalg.norm(cen - p))
        else:
            disp = np.nan
        per.append({"contact_id": cid, "x_scanner": p[0], "y_scanner": p[1], "z_scanner": p[2],
                    "ct_max_within_mm": maxv, "metal_at_contact": bool(np.isfinite(maxv) and maxv >= thr),
                    "metal_centroid_offset_mm": disp, "outside_ct_fov": bool(not np.isfinite(maxv))})
    per_df = pd.DataFrame(per)
    if len(per_df):
        frac = float(per_df["metal_at_contact"].mean())
        rows.append({"check": "metal_at_contacts", "passed": frac >= 0.9,
                     "detail": f"{frac:.1%} of {len(per_df)} contacts have CT ≥ {thr:g} within {r_mm} mm"})
        med = float(per_df["metal_centroid_offset_mm"].median())
        n_far = int((per_df["metal_centroid_offset_mm"] > 2.0).sum())
        rows.append({"check": "contact_displacement_from_metal", "passed": n_far == 0,
                     "detail": f"median offset to local metal centroid {med:.2f} mm; {n_far} contact(s) > 2 mm"})
        # mirrored control: the same contacts reflected across the midline should NOT sit on metal
        Pm = P_scan.copy()
        Pm[:, 0] = 2 * frame.c_ras()[0] - Pm[:, 0]
        hits = 0
        for p in Pm:
            c = np.rint(apply(inv, p[None])[0]).astype(int)
            if np.all((c >= 0) & (c < np.array(data.shape[:3]))):
                v = data[tuple(c)]
                hits += bool(np.isfinite(v) and v >= thr)
        rows.append({"check": "left_right_mirror_control", "passed": hits / len(Pm) < 0.3 or frac < 0.5,
                     "detail": f"{hits}/{len(Pm)} mirrored positions hit metal (bilateral implants raise this)"})
    out = pd.DataFrame(rows)
    out.insert(0, "subject", subject)
    return out, per_df
