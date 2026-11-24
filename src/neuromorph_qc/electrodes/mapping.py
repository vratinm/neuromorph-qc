"""Contact-to-cortex mapping (Module C3) and contact-level thickness with missingness (D3/D4).

For each contact (in surface RAS):

1. nearest midthickness vertex (anchor, either hemisphere) → hemisphere, DK label;
2. Euclidean distance to the midthickness, pial and white surfaces (nearest vertex and nearest point on
   the triangles around it);
3. tissue class from ribbon.mgz/aseg.mgz at the nearest voxel;
4. eligibility; ineligible contacts are kept with an explicit missingness category and reason;
5. 5 mm geodesic-disc thickness for eligible contacts (see :mod:`.geodesic`).

Missingness categories (never replaced by 0 or by a nearby value):
``too_far_from_cortex``, ``deep_or_white_matter``, ``missing_surface_data``, ``invalid_thickness_values``,
``insufficient_geodesic_coverage``, ``coordinate_transformation_unresolved``, ``manual_exclusion``, ``other``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .. import freesurfer_io as fsio
from .. import thickness as thk
from . import geodesic

log = logging.getLogger(__name__)

MISSINGNESS = {
    "too_far_from_cortex": "Too far from cortex",
    "deep_or_white_matter": "Deep or white-matter contact",
    "missing_surface_data": "Missing surface data",
    "invalid_thickness_values": "Invalid thickness values",
    "insufficient_geodesic_coverage": "Insufficient geodesic coverage",
    "coordinate_transformation_unresolved": "Coordinate transformation unresolved",
    "manual_exclusion": "Manual exclusion",
    "other": "Other documented reason",
}
HIPP_AMYG = (17, 18, 53, 54)
VENT_CSF = (4, 5, 14, 15, 24, 31, 43, 44, 63, 72)


@dataclass
class SubjectSurfaces:
    hemis: dict[str, thk.HemiData]
    graphs: dict[str, geodesic.MeshGraph]
    anchor_coords: dict[str, np.ndarray]
    ribbon: np.ndarray | None
    aseg: np.ndarray | None
    tkr_to_vox: np.ndarray | None
    lut: dict[int, str]
    surface_for_anchor: str
    notes: list[str] = field(default_factory=list)
    trees: dict[str, cKDTree] = field(default_factory=dict)
    index: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    @classmethod
    def load(cls, recon_dir: str | Path, cfg: dict) -> "SubjectSurfaces":
        recon = Path(recon_dir)
        mcfg, gcfg = cfg.get("mapping", {}), cfg.get("geodesic", {})
        hemis, notes = {}, []
        for h in fsio.HEMIS:
            try:
                hemis[h] = thk.load_hemisphere(recon, h, cfg)
            except thk.ReconstructionError as e:
                notes.append(str(e))
        if not hemis:
            raise thk.ReconstructionError("no hemisphere could be loaded: " + "; ".join(notes))
        which = mcfg.get("surface_for_anchor", "midthickness")
        graphs, coords = {}, {}
        for h, hd in hemis.items():
            V = {"midthickness": hd.midthickness, "pial": hd.pial.vertices, "white": hd.white.vertices}[which]
            coords[h] = V
            blocked = None if gcfg.get("traverse_invalid_vertices", True) else ~hd.valid
            labels = hd.annot.labels if gcfg.get("restrict_to_anchor_label", False) else None
            graphs[h] = geodesic.MeshGraph.build(V, hd.white.faces, float(gcfg.get("edge_scale", 1.0)), blocked, labels)
        ribbon = aseg = tkr_to_vox = None
        rp, ap, op = recon / "mri" / "ribbon.mgz", recon / "mri" / "aseg.mgz", recon / "mri" / "orig.mgz"
        if not (rp.exists() and ap.exists() and op.exists()):
            notes.append("tissue class unavailable: ribbon.mgz, aseg.mgz or orig.mgz missing")
        else:
            oi, ri, ai = nib.load(str(op)), nib.load(str(rp)), nib.load(str(ap))
            # Surfaces live in orig.mgz's surface RAS. Segmentations must be on orig's voxel grid in the same
            # world space; anything else means they do not belong to these surfaces.
            off = [n for n, im in (("ribbon", ri), ("aseg", ai))
                   if im.shape[:3] != oi.shape[:3] or not np.allclose(im.affine, oi.affine, atol=1e-4)]
            if off:
                notes.append(f"tissue class unavailable: {', '.join(off)}.mgz not on the orig.mgz grid/world space")
            else:
                ribbon, aseg = np.asanyarray(ri.dataobj), np.asanyarray(ai.dataobj)
                # surface RAS -> orig scanner RAS -> segmentation voxel (identity grids, written out explicitly)
                tkr_to_vox = (np.linalg.inv(np.asarray(ri.affine)) @ np.asarray(oi.affine)
                              @ np.linalg.inv(np.asarray(oi.header.get_vox2ras_tkr())))
        ss = cls(hemis, graphs, coords, ribbon, aseg, tkr_to_vox, fsio.read_lut(cfg.get("freesurfer", {}).get("home")),
                 which, notes)
        for kind in ("anchor", "pial", "white"):
            P, H, I = [], [], []
            for h, hd in hemis.items():
                X = coords[h] if kind == "anchor" else (hd.pial.vertices if kind == "pial" else hd.white.vertices)
                P.append(X)
                H.append(np.full(len(X), h))
                I.append(np.arange(len(X)))
            ss.trees[kind] = cKDTree(np.vstack(P))
            ss.index[kind] = (np.concatenate(H), np.concatenate(I))
        return ss

    def nearest(self, kind: str, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d, i = self.trees[kind].query(P)
        H, I = self.index[kind]
        return d, H[i], I[i]


def point_triangle_distance(p: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Exact distance from point ``p`` to each triangle (A[i], B[i], C[i]) (Ericson, Real-Time Collision Det.)."""
    ab, ac, ap = B - A, C - A, p - A
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - B
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - C
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    with np.errstate(divide="ignore", invalid="ignore"):
        v = vb / denom
        w = vc / denom
    Q = A + ab * v[:, None] + ac * w[:, None]             # interior projection
    # regions (vectorised fall-backs)
    reg = [
        ((d1 <= 0) & (d2 <= 0), A),
        ((d3 >= 0) & (d4 <= d3), B),
        ((d6 >= 0) & (d5 <= d6), C),
    ]
    with np.errstate(divide="ignore", invalid="ignore"):
        vab = d1 / (d1 - d3)
        vac = d2 / (d2 - d6)
        wbc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
    edge = [
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), A + ab * vab[:, None]),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), A + ac * vac[:, None]),
        ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), B + (C - B) * wbc[:, None]),
    ]
    done = np.zeros(len(A), bool)
    for m, X in reg + edge:
        m = m & ~done
        Q[m] = X[m]
        done |= m
    return np.linalg.norm(p - Q, axis=1)


def surface_distance(ss: SubjectSurfaces, kind: str, p: np.ndarray, k: int = 12) -> float:
    """Distance from ``p`` to the nearest point on triangles incident to its k nearest vertices."""
    _, ii = ss.trees[kind].query(p, k=k)
    H, I = ss.index[kind]
    best = np.inf
    for h in np.unique(H[ii]):
        hd = ss.hemis[h]
        V = ss.anchor_coords[h] if kind == "anchor" else (hd.pial.vertices if kind == "pial" else hd.white.vertices)
        verts = I[ii][H[ii] == h]
        F = hd.white.faces
        tri = F[np.isin(F, verts).any(axis=1)]
        if len(tri):
            best = min(best, float(point_triangle_distance(p, V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]).min()))
    return best


def gm_fraction_column(radius_mm: float) -> str:
    return f"gm_fraction_{radius_mm:g}mm"


def tissue_class(ss: SubjectSurfaces, P: np.ndarray, gm_radius_mm: float = 2.0) -> pd.DataFrame:
    """Tissue class at the nearest voxel, and the grey-matter fraction of voxels whose *centres* lie within
    ``gm_radius_mm`` (physical distance, using the volume's voxel size) of the unrounded contact position."""
    n = len(P)
    gcol = gm_fraction_column(gm_radius_mm)
    if ss.ribbon is None:
        return pd.DataFrame({"tissue_class": ["unknown"] * n, "tissue_label": [""] * n, "aseg_code": np.nan,
                             "ribbon_code": np.nan, gcol: np.nan})
    Pv = (ss.tkr_to_vox @ np.c_[P, np.ones(n)].T).T[:, :3]
    ijk = np.rint(Pv).astype(int)
    shape = np.array(ss.ribbon.shape[:3])
    inside = np.all((ijk >= 0) & (ijk < shape), axis=1)
    rb = np.zeros(n, int)
    asg = np.zeros(n, int)
    rb[inside] = ss.ribbon[tuple(ijk[inside].T)]
    asg[inside] = ss.aseg[tuple(ijk[inside].T)]
    cls = np.array(["subcortical"] * n, dtype=object)
    hipp = np.isin(asg, HIPP_AMYG)
    cls[np.isin(rb, [3, 42]) & ~hipp] = "cortical_gm"
    cls[np.isin(rb, [2, 41]) & ~hipp] = "white_matter"
    cls[np.isin(asg, VENT_CSF) & ~np.isin(rb, [2, 3, 41, 42])] = "ventricle_csf"
    cls[(rb == 0) & (asg == 0) & ~hipp] = "out_of_brain"
    cls[hipp] = "hippocampus_amygdala"
    cls[~inside] = "outside_volume"
    vox2tkr = np.linalg.inv(ss.tkr_to_vox)
    spacing = np.linalg.norm(vox2tkr[:3, :3], axis=0)
    reach = np.ceil(gm_radius_mm / spacing).astype(int) + 1
    grid = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in reach], indexing="ij"), -1).reshape(-1, 3)
    gm = np.full(n, np.nan)
    for i in np.flatnonzero(inside):
        vv = ijk[i] + grid
        vv = vv[np.all((vv >= 0) & (vv < shape), axis=1)]
        centres = (vox2tkr @ np.c_[vv, np.ones(len(vv))].T).T[:, :3]
        vv = vv[np.linalg.norm(centres - P[i], axis=1) <= gm_radius_mm + 1e-9]
        if len(vv):
            gm[i] = np.isin(ss.ribbon[tuple(vv.T)], [3, 42]).mean()
    label = [ss.lut.get(int(c), f"aseg_{int(c)}") for c in asg]
    return pd.DataFrame({"tissue_class": cls, "tissue_label": label, "aseg_code": asg, "ribbon_code": rb, gcol: gm})


def map_contacts(ss: SubjectSurfaces, contacts: pd.DataFrame, P_native: np.ndarray, cfg: dict,
                 manual_exclusions: dict[str, str] | None = None) -> pd.DataFrame:
    """Map contacts (rows of ``contacts``; coordinates already in surface RAS) and sample thickness."""
    mcfg, gcfg = cfg.get("mapping", {}), cfg.get("geodesic", {})
    manual_exclusions = manual_exclusions or {}
    n = len(contacts)
    have = np.isfinite(P_native).all(axis=1)
    rows: list[dict[str, Any]] = []
    Pn = np.where(have[:, None], P_native, 0.0)
    d_anchor, h_anchor, v_anchor = ss.nearest("anchor", Pn)
    d_pial, h_pial, v_pial = ss.nearest("pial", Pn)
    d_white, _, _ = ss.nearest("white", Pn)
    tis = tissue_class(ss, Pn, float(mcfg.get("gm_fraction_radius_mm", 2.0)))
    tissue_ok = ss.ribbon is not None
    max_mid = float(mcfg.get("max_dist_mid_mm", 4.0))
    max_wm = float(mcfg.get("max_white_dist_for_wm_mm", 2.0))
    excluded_tissue = set(mcfg.get("excluded_tissue", ["subcortical", "ventricle_csf"]))
    trees = {h: cKDTree(ss.anchor_coords[h]) for h in ss.hemis}
    for i in range(n):
        c = contacts.iloc[i]
        row: dict[str, Any] = {"contact_id": c["contact_id"]}
        flags: list[str] = []
        if not have[i]:
            row.update(missingness="coordinate_transformation_unresolved",
                       missingness_reason="no native coordinates (not localized or transform unavailable)",
                       eligible=False)
            rows.append(row)
            continue
        h = str(h_anchor[i])
        hd = ss.hemis[h]
        a = int(v_anchor[i])
        names = hd.label_names()
        row.update({
            "hemisphere": h, "nearest_vertex": a, "nearest_vertex_surface": ss.surface_for_anchor,
            "anatomical_region": names[a], "dist_mid_vertex_mm": float(d_anchor[i]),
            "dist_mid_surface_mm": surface_distance(ss, "anchor", Pn[i]),
            "dist_pial_mm": float(d_pial[i]), "dist_white_mm": float(d_white[i]),
            "pial_nearest_hemisphere": str(h_pial[i]), "pial_nearest_vertex": int(v_pial[i]),
            "nearest_vertex_thickness_mm": float(hd.thickness[a]) if hd.valid[a] else np.nan,
            "anchor_vertex_valid": bool(hd.valid[a]),
        })
        row.update(tis.iloc[i].to_dict())
        decl = str(c.get("hemisphere_declared", "")).lower()
        if decl in ("left", "right") and {"left": "lh", "right": "rh"}[decl] != h:
            flags.append(f"declared hemisphere {decl} but nearest cortex is {h}")
        if str(h_pial[i]) != h:
            flags.append("nearest pial and nearest midthickness vertices are in different hemispheres")
        # ---- eligibility (priority order: most fundamental reason wins)
        reason = None
        tc = row["tissue_class"]
        flags += ss.notes
        if c["contact_id"] in manual_exclusions:
            reason = ("manual_exclusion", manual_exclusions[c["contact_id"]])
        elif not tissue_ok:
            reason = ("other", "tissue classification unavailable (" + "; ".join(ss.notes) + "): cortical "
                      "eligibility cannot be established, so no thickness is assigned")
        elif tc == "hippocampus_amygdala" and mcfg.get("exclude_hippocampus_amygdala", True):
            reason = ("deep_or_white_matter", "hippocampus/amygdala (no pial–white thickness)")
        elif tc in excluded_tissue:
            reason = ("deep_or_white_matter", f"tissue class {tc} ({row['tissue_label']})")
        elif row["dist_mid_vertex_mm"] > max_mid:
            reason = ("too_far_from_cortex", f"{row['dist_mid_vertex_mm']:.2f} mm from midthickness > {max_mid} mm")
        elif tc == "white_matter" and row["dist_white_mm"] > max_wm:
            reason = ("deep_or_white_matter", f"white matter, {row['dist_white_mm']:.2f} mm from white surface > {max_wm} mm")
        elif not hd.valid[a]:
            reason = ("invalid_thickness_values", f"anchor vertex on medial wall / invalid thickness ({names[a]})")
        if reason is None:
            g = geodesic.sample_disc(ss.graphs[h], a, hd.thickness, hd.valid, gcfg, hd.annot.labels)
            row.update(g)
            disc_idx, _ = ss.graphs[h].disc(a, g["geodesic_radius_mm"])
            row.update(geodesic.euclidean_ball(trees[h], ss.anchor_coords[h], ss.anchor_coords[h][a],
                                               g["geodesic_radius_mm"], hd.thickness, hd.valid, disc_idx))
            if not g["coverage_ok"]:
                reason = ("insufficient_geodesic_coverage", g["coverage_failures"])
                row["local_thickness_mm"] = np.nan
            if g.get("disc_n_labels", 1) > 1:
                flags.append(f"disc spans {g['disc_n_labels']} DK labels "
                             f"(anchor label fraction {g.get('disc_anchor_label_fraction', 1):.2f})")
            if row.get("euclid_ball_not_in_disc", 0) > 0.25 * max(g["disc_n_valid"], 1):
                flags.append(f"Euclidean ball adds {row['euclid_ball_not_in_disc']} vertices outside the geodesic "
                             "disc (opposite sulcal bank nearby)")
        if row["dist_mid_vertex_mm"] > 2.5 and reason is None:
            flags.append(f"{row['dist_mid_vertex_mm']:.2f} mm from midthickness (near eligibility limit)")
        row["eligible"] = reason is None
        row["missingness"] = reason[0] if reason else ""
        row["missingness_reason"] = reason[1] if reason else ""
        if reason:
            row["local_thickness_mm"] = np.nan
        row["qc_flags"] = "; ".join(flags)
        rows.append(row)
    out = pd.DataFrame(rows)
    defaults = {"hemisphere": None, "nearest_vertex": np.nan, "anatomical_region": None, "dist_mid_vertex_mm": np.nan,
                "dist_pial_mm": np.nan, "dist_white_mm": np.nan, "tissue_class": None, "local_thickness_mm": np.nan,
                "coverage_ok": np.nan, "qc_flags": "", "eligible": False, "missingness": "", "missingness_reason": ""}
    for k, v in defaults.items():
        if k not in out:
            out[k] = v
    out["qc_flags"] = out["qc_flags"].fillna("")
    out["missingness"] = out["missingness"].fillna("")
    out["missingness_label"] = out["missingness"].map(lambda m: MISSINGNESS.get(m, "") if m else "")
    return out
