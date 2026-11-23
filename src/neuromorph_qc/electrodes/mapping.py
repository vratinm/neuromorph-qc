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
        rp, ap = recon / "mri" / "ribbon.mgz", recon / "mri" / "aseg.mgz"
        if rp.exists() and ap.exists():
            ri, ai = nib.load(str(rp)), nib.load(str(ap))
            if ri.shape != ai.shape or not np.allclose(ri.affine, ai.affine, atol=1e-4):
                notes.append("ribbon.mgz and aseg.mgz grids differ: tissue class unavailable")
            else:
                ribbon, aseg = np.asanyarray(ri.dataobj), np.asanyarray(ai.dataobj)
                tkr_to_vox = np.linalg.inv(np.asarray(ri.header.get_vox2ras_tkr()))
        else:
            notes.append("ribbon.mgz/aseg.mgz missing: tissue class unavailable")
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


def tissue_class(ss: SubjectSurfaces, P: np.ndarray, gm_radius_mm: float = 2.0) -> pd.DataFrame:
    n = len(P)
    if ss.ribbon is None:
        return pd.DataFrame({"tissue_class": ["unknown"] * n, "tissue_label": [""] * n, "aseg_code": np.nan,
                             "ribbon_code": np.nan, "gm_fraction_2mm": np.nan})
    ijk = np.rint((ss.tkr_to_vox @ np.c_[P, np.ones(n)].T).T[:, :3]).astype(int)
    inside = np.all((ijk >= 0) & (ijk < np.array(ss.ribbon.shape[:3])), axis=1)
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
    r = int(np.ceil(gm_radius_mm))
    off = np.array([[i, j, k] for i in range(-r, r + 1) for j in range(-r, r + 1) for k in range(-r, r + 1)
                    if i * i + j * j + k * k <= gm_radius_mm ** 2 + 1e-9])
    gm = np.full(n, np.nan)
    for i in np.flatnonzero(inside):
        vv = ijk[i] + off
        vv = vv[np.all((vv >= 0) & (vv < np.array(ss.ribbon.shape[:3])), axis=1)]
        gm[i] = np.isin(ss.ribbon[tuple(vv.T)], [3, 42]).mean()
    label = [ss.lut.get(int(c), f"aseg_{int(c)}") for c in asg]
    return pd.DataFrame({"tissue_class": cls, "tissue_label": label, "aseg_code": asg, "ribbon_code": rb,
                         "gm_fraction_2mm": gm})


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
    tis = tissue_class(ss, Pn)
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
        if c["contact_id"] in manual_exclusions:
            reason = ("manual_exclusion", manual_exclusions[c["contact_id"]])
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
                reason = ("insufficient_geodesic_coverage",
                          f"{g['disc_n_valid']} valid vertices, valid fraction {g['disc_valid_fraction']:.2f}")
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
