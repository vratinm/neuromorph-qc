"""Geodesic-disc cortical thickness sampling (Module D3).

Method
------
1. The mesh (default: midthickness = (white + pial)/2, same topology) becomes a sparse graph whose edge
   weights are Euclidean edge lengths divided by ``edge_scale``.
2. Shortest-path (Dijkstra) distances from the anchor vertex are computed with ``limit = radius``; the disc
   is every vertex with distance ≤ radius. Paths stay inside one hemisphere's connected component.
3. Valid vertices (finite thickness in (0, max], cortical label) inside the disc are summarized with the
   configured statistic: ``uniform_mean`` (each vertex weight 1), ``area_weighted_mean`` (weight = vertex
   area on the sampling mesh, one third of incident triangle areas) or ``median``.

Why ``edge_scale``: shortest paths restricted to mesh edges zig-zag and overestimate the true surface
geodesic. Dividing edge lengths by the median overestimate makes a "5 mm" disc approximately a true 5 mm
geodesic disc. The factor is measured on synthetic meshes with known geodesics by
:func:`synthetic_validation`; 1.06 is the value used by the lab's MATLAB pipeline.

Bound of the approximation: along directions where mesh edges are straight, Dijkstra is exact, so the scaled
disc can include vertices up to radius × edge_scale (5.3 mm for 5 mm, 1.06) of true geodesic distance.

Coverage: a disc counts as adequately sampled only if it has enough valid vertices, a high enough valid
fraction, valid area ≥ ``min_area_coverage``·πr², reaches min(``min_extent_fraction``·r, r − one mean edge) along the mesh, and does not
exhaust its connected component before the radius.

A geodesic disc is not a Euclidean ball: a ball can include the opposite bank of a sulcus. The Euclidean
ball statistic is reported only as a diagnostic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

SUMMARIES = ("uniform_mean", "area_weighted_mean", "median")


def mesh_edges(faces: np.ndarray) -> np.ndarray:
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e.sort(axis=1)
    return np.unique(e, axis=0)


def vertex_areas(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    tri = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    a = np.zeros(len(v))
    for k in range(3):
        np.add.at(a, f[:, k], tri / 3)
    return a


@dataclass
class MeshGraph:
    vertices: np.ndarray
    faces: np.ndarray
    graph: csr_matrix
    edge_scale: float
    areas: np.ndarray
    component: np.ndarray
    mean_edge_mm: float
    removed_vertices: int = 0
    cut_label_edges: int = 0

    @classmethod
    def build(cls, vertices: np.ndarray, faces: np.ndarray, edge_scale: float = 1.0,
              blocked: np.ndarray | None = None, labels: np.ndarray | None = None) -> "MeshGraph":
        """``blocked``: vertices that paths may not enter (if traversal of invalid vertices is disabled).
        ``labels``: if given, edges joining different labels are removed (restrict disc to anchor's region)."""
        if edge_scale <= 0:
            raise ValueError("edge_scale must be positive")
        e = mesh_edges(faces)
        L = np.linalg.norm(vertices[e[:, 0]] - vertices[e[:, 1]], axis=1)
        keep = np.ones(len(e), bool)
        if blocked is not None:
            keep &= ~(blocked[e[:, 0]] | blocked[e[:, 1]])
        cut = 0
        if labels is not None:
            same = labels[e[:, 0]] == labels[e[:, 1]]
            cut = int((~same & keep).sum())
            keep &= same
        e2, w = e[keep], L[keep] / edge_scale
        n = len(vertices)
        G = coo_matrix((np.r_[w, w], (np.r_[e2[:, 0], e2[:, 1]], np.r_[e2[:, 1], e2[:, 0]])), shape=(n, n)).tocsr()
        _, comp = connected_components(G, directed=False)
        return cls(vertices, faces, G, edge_scale, vertex_areas(vertices, faces), comp, float(L.mean()),
                   int(blocked.sum()) if blocked is not None else 0, cut)

    def distances(self, anchor: int, radius: float) -> np.ndarray:
        """Graph geodesic distance (scaled) from ``anchor``; inf beyond ``radius`` or another component."""
        return dijkstra(self.graph, directed=False, indices=int(anchor), limit=float(radius))

    def disc(self, anchor: int, radius: float) -> tuple[np.ndarray, np.ndarray]:
        d = self.distances(anchor, radius)
        idx = np.flatnonzero(d <= radius)
        return idx, d[idx]


def summarize(values: np.ndarray, weights: np.ndarray | None, method: str) -> float:
    if values.size == 0:
        return np.nan
    if method == "uniform_mean":
        return float(values.mean())
    if method == "area_weighted_mean":
        if weights is None or weights.sum() <= 0:
            return np.nan
        return float((values * weights).sum() / weights.sum())
    if method == "median":
        return float(np.median(values))
    raise ValueError(f"unknown summary {method!r}; choose from {SUMMARIES}")


def sample_disc(mg: MeshGraph, anchor: int, thickness: np.ndarray, valid: np.ndarray, gcfg: dict,
                labels: np.ndarray | None = None) -> dict[str, Any]:
    """Geodesic-disc thickness at one anchor vertex, with coverage diagnostics."""
    r = float(gcfg.get("radius_mm", 5.0))
    method = gcfg.get("summary", "uniform_mean")
    idx, dist = mg.disc(anchor, r)
    ok = valid[idx]
    vi = idx[ok]
    vals = thickness[vi]
    nominal_area = np.pi * r ** 2
    out: dict[str, Any] = {
        "geodesic_radius_mm": r, "geodesic_edge_scale": mg.edge_scale, "thickness_summary_method": method,
        "disc_n_vertices": int(idx.size), "disc_n_valid": int(vi.size),
        "disc_valid_fraction": float(ok.mean()) if idx.size else 0.0,
        "disc_valid_area_mm2": float(mg.areas[vi].sum()), "disc_total_area_mm2": float(mg.areas[idx].sum()),
        "disc_area_coverage": float(mg.areas[vi].sum() / nominal_area),
        "disc_max_distance_mm": float(dist.max()) if dist.size else 0.0,
        "thickness_uniform_mean_mm": summarize(vals, None, "uniform_mean"),
        "thickness_area_weighted_mm": summarize(vals, mg.areas[vi], "area_weighted_mean"),
        "thickness_median_mm": summarize(vals, None, "median"),
        "thickness_sd_mm": float(vals.std(ddof=1)) if vals.size > 1 else np.nan,
    }
    out["local_thickness_mm"] = summarize(vals, mg.areas[vi], method)
    if labels is not None and idx.size:
        labs = labels[idx]
        out["disc_n_labels"] = int(len(np.unique(labs)))
        out["disc_anchor_label_fraction"] = float(np.mean(labs == labels[anchor]))
    n_min = int(gcfg.get("min_valid_vertices", 10))
    f_min = float(gcfg.get("min_valid_fraction", 0.5))
    a_min = float(gcfg.get("min_area_coverage", 0.5))
    e_min = float(gcfg.get("min_extent_fraction", 0.9))
    comp_size = int(np.sum(mg.component == mg.component[anchor]))
    out["disc_component_exhausted"] = bool(idx.size == comp_size and out["disc_max_distance_mm"] < r)
    # reach within one (scaled) mean edge of the radius; vertices cannot land closer than that on a coarse mesh
    need = min(e_min * r, r - mg.mean_edge_mm / mg.edge_scale)
    out["disc_reaches_radius"] = bool(out["disc_max_distance_mm"] >= need)
    failed = []
    if vi.size < n_min:
        failed.append(f"{vi.size} valid vertices < {n_min}")
    if out["disc_valid_fraction"] < f_min:
        failed.append(f"valid fraction {out['disc_valid_fraction']:.2f} < {f_min}")
    if out["disc_area_coverage"] < a_min:
        failed.append(f"valid area {out['disc_area_coverage']:.3f}·πr² < {a_min}·πr²")
    if not out["disc_reaches_radius"]:
        failed.append(f"disc extends only {out['disc_max_distance_mm']:.2f} mm along the mesh (< {need:.2f} mm)")
    if out["disc_component_exhausted"]:
        failed.append("mesh component exhausted before the radius")
    out["coverage_ok"] = not failed
    out["coverage_failures"] = "; ".join(failed)
    return out


def euclidean_ball(tree: cKDTree, coords: np.ndarray, center: np.ndarray, radius: float, thickness: np.ndarray,
                   valid: np.ndarray, disc_idx: np.ndarray | None = None) -> dict[str, Any]:
    """Diagnostic only: vertices within a straight-line radius (can mix sulcal banks)."""
    idx = np.asarray(tree.query_ball_point(center, radius), dtype=int)
    idx = idx[valid[idx]] if idx.size else idx
    out = {"euclid_ball_n_valid": int(idx.size),
           "euclid_ball_mean_mm": float(thickness[idx].mean()) if idx.size else np.nan}
    if disc_idx is not None:
        out["euclid_ball_not_in_disc"] = int(np.setdiff1d(idx, disc_idx).size)
    return out


# ------------------------------------------------------------------------------------------ validation

def _true_flat(P: np.ndarray, a: int) -> np.ndarray:
    return np.linalg.norm(P[:, :2] - P[a, :2], axis=1)


def _true_sphere(P: np.ndarray, a: int, R: float) -> np.ndarray:
    u = P / np.linalg.norm(P, axis=1, keepdims=True)
    return R * np.arccos(np.clip(u @ u[a], -1, 1))


def measure_edge_scale(P: np.ndarray, F: np.ndarray, true_fn, anchors: list[int], radius: float = 5.0,
                       band: tuple[float, float] = (3.5, 6.5)) -> dict[str, float]:
    """Median ratio (unscaled Dijkstra path / true geodesic) for vertices at true distance in ``band``,
    and disc agreement (Jaccard) between graph discs and true discs, unscaled and with the median ratio."""
    mg1 = MeshGraph.build(P, F, 1.0)
    ratios = []
    for a in anchors:
        d = mg1.distances(a, 3 * radius)
        t = true_fn(P, a)
        m = (t >= band[0]) & (t <= band[1]) & np.isfinite(d)
        ratios.extend((d[m] / t[m]).tolist())
    ratio = float(np.median(ratios))
    res = {"median_path_over_true": ratio, "p90_path_over_true": float(np.percentile(ratios, 90)),
           "n_pairs": len(ratios)}
    for name, s in (("jaccard_unscaled", 1.0), ("jaccard_scaled_by_ratio", ratio)):
        mg = MeshGraph.build(P, F, s)
        js = []
        for a in anchors:
            got = set(mg.disc(a, radius)[0])
            true = set(np.flatnonzero(true_fn(P, a) <= radius))
            js.append(len(got & true) / len(got | true))
        res[name] = float(np.mean(js))
    return res


def synthetic_validation(cfg: dict | None = None, seed: int = 0) -> pd.DataFrame:
    """Re-measure the Dijkstra overestimate on meshes with analytically known geodesics."""
    from ..synthetic import flat_mesh, icosphere

    radius = float(((cfg or {}).get("geodesic") or {}).get("radius_mm", 5.0))
    configured = float(((cfg or {}).get("geodesic") or {}).get("edge_scale", 1.06))
    rows = []
    rng = np.random.default_rng(seed)
    for name, (P, F, fn) in {
        "flat_regular_1mm": (*flat_mesh(41, 1.0), _true_flat),
        "flat_jittered_1mm": (*flat_mesh(41, 1.0, jitter=0.3, seed=seed), _true_flat),
        "flat_regular_0.8mm": (*flat_mesh(51, 0.8), _true_flat),
    }.items():
        centre = np.flatnonzero(np.linalg.norm(P[:, :2], axis=1) < 4)
        anchors = rng.choice(centre, min(15, centre.size), replace=False).tolist()
        rows.append({"mesh": name, "mean_edge_mm": MeshGraph.build(P, F).mean_edge_mm,
                     **measure_edge_scale(P, F, fn, anchors, radius)})
    for level, R in ((5, 40.0), (6, 60.0)):
        U, F = icosphere(level)
        P = U * R
        anchors = rng.choice(len(P), 15, replace=False).tolist()
        rows.append({"mesh": f"icosphere_L{level}_R{R:g}", "mean_edge_mm": MeshGraph.build(P, F).mean_edge_mm,
                     **measure_edge_scale(P, F, lambda P_, a: _true_sphere(P_, a, R), anchors, radius)})
    df = pd.DataFrame(rows)
    df["configured_edge_scale"] = configured
    df["radius_mm"] = radius
    return df
