"""Electrode reconstruction figure: a structured spec, an interactive Plotly renderer and a static export.

All renderers consume a :class:`FigureSpec` built from the mapping table, the same structured data the
validator (:mod:`.consistency`) checks. Display style (solid/dashed, colour) is derived from the stored
localization status, never the other way round.

Conventions (from the NM27 reference figure, configurable): translucent pial surfaces; localized shafts as
solid grey lines, provisional CT-detected trajectories as orange dashed lines; contacts coloured by local
geodesic-disc thickness with a colorbar in mm; open circles for contacts without a usable thickness;
shaft numbers 1..N ordered anterior → posterior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402

XYZ = ("x_native", "y_native", "z_native")


@dataclass
class FigureSpec:
    subject: str
    contacts: pd.DataFrame          # one row per localized contact (displayed or hidden)
    shafts: pd.DataFrame            # one row per displayed shaft/trajectory
    colorbar: dict[str, Any]
    title: str
    caption: str
    mode: str = "presentation"
    counts: dict[str, int] = field(default_factory=dict)
    space: str = "fs_tkr_ras"


def thickness_color(values: np.ndarray, cmap: str, vmin: float, vmax: float) -> list[str | None]:
    """Hex colour per value (clipped to [vmin, vmax]); None for missing."""
    cm = plt.get_cmap(cmap)
    out: list[str | None] = []
    for v in np.asarray(values, float):
        if not np.isfinite(v):
            out.append(None)
        else:
            out.append(mcolors.to_hex(cm((np.clip(v, vmin, vmax) - vmin) / (vmax - vmin))))
    return out


def plotly_colorscale(cmap: str, n: int = 11) -> list[list]:
    cm = plt.get_cmap(cmap)
    return [[i / (n - 1), mcolors.to_hex(cm(i / (n - 1)))] for i in range(n)]


LABEL_RULES = ("map_letter", "anterior_to_posterior")


def number_shafts(shafts: pd.DataFrame, rule: str = "anterior_to_posterior") -> pd.Series:
    """Shaft order 1..N by descending mean y (RAS: +y anterior). Used for ordering under every label rule."""
    if rule not in LABEL_RULES:
        raise ValueError(f"unknown shaft label rule {rule!r}; use one of {LABEL_RULES}")
    order = shafts.sort_values("mean_y", ascending=False, kind="stable").index
    num = pd.Series(0, index=shafts.index)
    num.loc[order] = np.arange(1, len(order) + 1)
    return num


def build_spec(subject: str, mapping: pd.DataFrame, cfg: dict, trajectories: pd.DataFrame | None = None,
               trajectory_match: pd.DataFrame | None = None, mode: str = "presentation",
               hidden: dict[str, str] | None = None, title: str | None = None) -> FigureSpec:
    """Structured figure description from the contact mapping table.

    ``trajectories``: provisional (unlocalized) trajectories; those marked superseded in ``trajectory_match``
    are not drawn (they duplicate a localized shaft). ``hidden``: contact_id → reason for contacts deliberately
    not drawn.
    """
    fcfg = cfg.get("figure", {})
    vmin, vmax = fcfg.get("thickness_range_mm", [1.9, 3.6])
    cmap = fcfg.get("colormap", "viridis")
    hidden = hidden or {}
    loc = mapping[np.isfinite(mapping[list(XYZ)].to_numpy(float)).all(axis=1)].copy()
    loc["visible"] = ~loc["contact_id"].isin(hidden)
    loc["hidden_reason"] = loc["contact_id"].map(hidden).fillna("")
    loc["thickness_mm"] = loc["local_thickness_mm"].astype(float)
    loc["has_thickness"] = np.isfinite(loc["thickness_mm"])
    loc["marker"] = np.where(loc["has_thickness"], "filled", "open")
    loc["color"] = thickness_color(loc["thickness_mm"].to_numpy(), cmap, vmin, vmax)
    loc["clipped"] = loc["has_thickness"] & ((loc["thickness_mm"] < vmin) | (loc["thickness_mm"] > vmax))

    rows = []
    for shaft, g in loc.groupby("shaft", sort=False):
        g = g.sort_values("contact_number")
        P = g[list(XYZ)].to_numpy(float)
        lat = int(np.argmax(np.abs(P[:, 0])))
        rows.append({"shaft_id": str(shaft), "status": "localized", "n_contacts": int(len(g)),
                     "mean_y": float(P[:, 1].mean()), "points": P.tolist(),
                     "label_pos": (P[lat] + np.sign(P[lat, 0] or -1) * np.array([7.0, 0, 0])).tolist()})
    n_prov = 0
    if trajectories is not None and len(trajectories):
        sup = set()
        if trajectory_match is not None and len(trajectory_match):
            sup = set(trajectory_match.loc[trajectory_match["superseded"], "trajectory_id"])
        for _, t in trajectories.iterrows():
            if t["trajectory_id"] in sup:
                continue
            a = t[["deep_x", "deep_y", "deep_z"]].to_numpy(float)
            b = t[["outer_x", "outer_y", "outer_z"]].to_numpy(float)
            out_end = a if abs(a[0]) > abs(b[0]) else b
            rows.append({"shaft_id": str(t["trajectory_id"]), "status": "provisional", "n_contacts": 0,
                         "mean_y": float((a[1] + b[1]) / 2), "points": [a.tolist(), b.tolist()],
                         "label_pos": (out_end + np.sign(out_end[0] or -1) * np.array([7.0, 0, 0])).tolist()})
            n_prov += 1
    shafts = pd.DataFrame(rows)
    if len(shafts):
        rule = fcfg.get("number_shafts_by", "map_letter")
        shafts["shaft_number"] = number_shafts(shafts, rule)
        # map_letter: the implant map's letter (A, B, RA ...); provisional CT-only lines keep their CT id
        shafts["shaft_label"] = (shafts["shaft_id"] if rule == "map_letter" else shafts["shaft_number"]).astype(str)
        style = {"localized": fcfg.get("localized_line", {"color": "#404040", "dash": "solid", "width": 4}),
                 "provisional": fcfg.get("provisional_line", {"color": "#EB6834", "dash": "dash", "width": 5})}
        shafts["line_dash"] = shafts["status"].map(lambda s: style[s]["dash"])
        shafts["line_color"] = shafts["status"].map(lambda s: style[s]["color"])
        shafts["line_width"] = shafts["status"].map(lambda s: style[s]["width"])
        loc["shaft_number"] = loc["shaft"].astype(str).map(dict(zip(shafts["shaft_id"], shafts["shaft_number"])))
    n_loc_shafts = int((shafts["status"] == "localized").sum()) if len(shafts) else 0
    counts = {"total_shafts": int(len(shafts)), "localized_shafts": n_loc_shafts, "provisional_shafts": n_prov,
              "localized_contacts": int(len(loc)), "displayed_contacts": int(loc["visible"].sum()),
              "contacts_with_thickness": int((loc["visible"] & loc["has_thickness"]).sum()),
              "contacts_without_thickness": int((loc["visible"] & ~loc["has_thickness"]).sum()),
              "hidden_contacts": int((~loc["visible"]).sum()), "clipped_colors": int(loc["clipped"].sum())}
    hemis = sorted(set(loc["hemisphere"].dropna()))
    side = {"lh": "left", "rh": "right"}
    side_txt = " and ".join(side[h] for h in hemis) if hemis else ""
    radius = mapping["geodesic_radius_mm"].dropna().iloc[0] if "geodesic_radius_mm" in mapping and mapping[
        "geodesic_radius_mm"].notna().any() else cfg.get("geodesic", {}).get("radius_mm", 5)
    method = cfg.get("geodesic", {}).get("summary", "uniform_mean").replace("_", " ")
    by_letter = fcfg.get("number_shafts_by", "map_letter") == "map_letter"
    ttl = title or (f"{subject}: {counts['total_shafts']} {side_txt} depth shafts "
                    + ("(labelled with the implant-map letters)" if by_letter else
                       f"(numbered 1–{counts['total_shafts']} anterior to posterior)"))
    caption = (f"{counts['localized_shafts']} localized shafts with {counts['localized_contacts']} contacts (solid grey)"
               + (f"; {n_prov} provisional CT-detected shafts, not localized (orange dashed)" if n_prov else "")
               + f". Contact colour = {radius:g} mm geodesic-disc cortical thickness ({method}, mm); "
               f"open circles = no usable thickness ({counts['contacts_without_thickness']} contacts).")
    cb = {"colormap": cmap, "vmin": float(vmin), "vmax": float(vmax), "units": "mm",
          "title": f"{radius:g} mm geodesic-disc thickness (mm)"}
    return FigureSpec(subject, loc, shafts, cb, ttl, caption, mode, counts)


# --------------------------------------------------------------------------------------- surfaces

def decimate_cluster(V: np.ndarray, F: np.ndarray, cell_mm: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """Display-only mesh simplification by vertex clustering on a regular grid (no measurement uses it)."""
    key = np.floor(V / cell_mm).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = inv.max() + 1
    Vc = np.zeros((n, 3))
    np.add.at(Vc, inv, V)
    Vc /= np.bincount(inv, minlength=n)[:, None]
    Fc = inv[F]
    keep = (Fc[:, 0] != Fc[:, 1]) & (Fc[:, 1] != Fc[:, 2]) & (Fc[:, 0] != Fc[:, 2])
    Fc = np.unique(np.sort(Fc[keep], axis=1), axis=0)
    return Vc, Fc


def cluster_index(V: np.ndarray, cell_mm: float = 2.0) -> np.ndarray:
    """Display-only grid clustering: for each vertex, the index of its cell_mm cube (same order as
    decimate_cluster_values' output vertices)."""
    key = np.floor(V / cell_mm).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.ravel()


def cluster_majority_label(inv: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Display-only: the most common label among each cluster's vertices (-1 = unlabelled). Ties go to the
    lower label index, so the result is deterministic."""
    unl = int(max(labels.max(), -1)) + 1          # an extra column that counts unlabelled vertices
    lab = np.where(labels >= 0, labels, unl)
    counts = np.zeros((inv.max() + 1, unl + 1), dtype=np.int64)
    np.add.at(counts, (inv, lab), 1)
    best = counts.argmax(axis=1)
    return np.where(best == unl, -1, best)


def surface_parts(F: np.ndarray, vertex_group: np.ndarray, n_groups: int, highlight: np.ndarray | None = None,
                  opacity: list[float] | None = None, hide_rest: bool = False) -> list[dict]:
    """Display only: split mesh faces into drawable parts by group (e.g. lobe) and by highlighted or not.

    A face belongs to the group of at least two of its vertices (else its second vertex's). With ``highlight``
    (a per-vertex mask), faces with two or more highlighted vertices are coloured and the rest are grey, or left
    out with ``hide_rest``. Groups with opacity 0 are left out. Returns dicts: group, coloured, faces, opacity.
    """
    a, b, c = vertex_group[F[:, 0]], vertex_group[F[:, 1]], vertex_group[F[:, 2]]
    fg = np.where((a == b) | (a == c), a, b)
    hi = highlight[F].sum(axis=1) >= 2 if highlight is not None else np.ones(len(F), bool)
    parts = []
    for g in range(n_groups):
        o = 1.0 if opacity is None else float(opacity[g])
        if o <= 0:
            continue
        for coloured, mask in ((True, (fg == g) & hi), (False, (fg == g) & ~hi)):
            if mask.any() and (coloured or not hide_rest):
                parts.append({"group": g, "coloured": coloured, "faces": F[mask], "opacity": o})
    return parts


def compact_faces(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Display only: the vertices a set of faces uses, and the faces renumbered to index into that subset."""
    used, inv = np.unique(F, return_inverse=True)
    return used, inv.reshape(F.shape)


def decimate_cluster_values(V: np.ndarray, F: np.ndarray, values: np.ndarray, valid: np.ndarray,
                            cell_mm: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Display-only decimation that also averages a per-vertex value over valid members of each cluster
    (NaN if a cluster has no valid vertex). Never used for measurement."""
    inv = cluster_index(V, cell_mm)
    n = inv.max() + 1
    Vc = np.zeros((n, 3))
    np.add.at(Vc, inv, V)
    Vc /= np.bincount(inv, minlength=n)[:, None]
    s = np.bincount(inv[valid], weights=values[valid], minlength=n)
    c = np.bincount(inv[valid], minlength=n)
    vals = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    Fc = inv[F]
    keep = (Fc[:, 0] != Fc[:, 1]) & (Fc[:, 1] != Fc[:, 2]) & (Fc[:, 0] != Fc[:, 2])
    return Vc, np.unique(np.sort(Fc[keep], axis=1), axis=0), vals


def hover_text(r: pd.Series, subject: str) -> str:
    import html as _html

    def f(v, nd=2):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "n/a"
        return f"{v:.{nd}f}" if isinstance(v, float) else _html.escape(str(v))
    r = r.copy()
    for k in ("contact_id", "shaft", "space", "hemisphere", "anatomical_region", "tissue_class", "missingness_label",
              "missingness_reason", "qc_status", "qc_flags", "geometry_flags"):
        if k in r.index and isinstance(r[k], str):
            r[k] = _html.escape(r[k])
    subject = _html.escape(str(subject))
    lines = [f"<b>{r['contact_id']}</b>, shaft {r.get('shaft')}, {subject}",
             f"original ({r.get('space')}): {f(r.get('x'))}, {f(r.get('y'))}, {f(r.get('z'))}",
             f"surface RAS: {f(r['x_native'])}, {f(r['y_native'])}, {f(r['z_native'])}",
             f"nearest vertex: {r.get('hemisphere')} #{f(r.get('nearest_vertex'), 0)} ({r.get('anatomical_region')})",
             f"distance to midthickness: {f(r.get('dist_mid_vertex_mm'))} mm, tissue: {r.get('tissue_class')}",
             f"geodesic radius: {f(r.get('geodesic_radius_mm'), 1)} mm, vertices: {f(r.get('disc_n_vertices'), 0)}"
             f", valid fraction: {f(r.get('disc_valid_fraction'))}",
             f"local thickness: {f(r.get('local_thickness_mm'))} mm",
             f"missingness: {r.get('missingness_label') or 'none'} {('(' + str(r.get('missingness_reason')) + ')') if r.get('missingness_reason') else ''}",
             f"QC: {r.get('qc_status')} {r.get('qc_flags') or ''} {r.get('geometry_flags') or ''}"]
    return "<br>".join(str(x) for x in lines)


CAMERAS = {
    "left": dict(eye=dict(x=-1.35, y=0, z=0.08), up=dict(x=0, y=0, z=1)),
    "right": dict(eye=dict(x=1.35, y=0, z=0.08), up=dict(x=0, y=0, z=1)),
    "top": dict(eye=dict(x=0, y=0, z=1.5), up=dict(x=0, y=1, z=0)),
    "front": dict(eye=dict(x=0, y=1.5, z=0.08), up=dict(x=0, y=0, z=1)),
    "back": dict(eye=dict(x=0, y=-1.5, z=0.08), up=dict(x=0, y=0, z=1)),
    "bottom": dict(eye=dict(x=0, y=0, z=-1.5), up=dict(x=0, y=1, z=0)),
}


def render_plotly(spec: FigureSpec, surfaces: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
                  opacity: float = 0.12, contact_size: float = 6.0, show_hemis: tuple[str, ...] = ("lh", "rh"),
                  show_contact_labels: bool = False, show_shaft_labels: bool = True, camera: str = "left",
                  mode: str | None = None) -> go.Figure:
    """Interactive 3D figure. Each trace carries ``meta`` so the validator can read it back."""
    mode = mode or spec.mode
    fig = go.Figure()
    for h, (V, F) in (surfaces or {}).items():
        if h not in show_hemis:
            continue
        fig.add_trace(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=F[:, 0], j=F[:, 1], k=F[:, 2],
                                color="#c8c8c8", opacity=opacity, hoverinfo="skip", name=f"{h} pial",
                                lighting=dict(ambient=0.6, diffuse=0.5, specular=0.05), flatshading=False,
                                meta={"role": "surface", "hemi": h}))
    for _, s in spec.shafts.iterrows():
        P = np.asarray(s["points"])
        fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="lines",
                                   line=dict(color=s["line_color"], width=s["line_width"], dash=s["line_dash"]),
                                   name=f"shaft {s['shaft_label']} ({s['status']})", hoverinfo="skip",
                                   showlegend=False,
                                   meta={"role": "shaft_line", "shaft_id": s["shaft_id"], "status": s["status"],
                                         "shaft_number": int(s["shaft_number"])}))
    if show_shaft_labels and len(spec.shafts):
        L = np.array(spec.shafts["label_pos"].tolist())
        fig.add_trace(go.Scatter3d(x=L[:, 0], y=L[:, 1], z=L[:, 2], mode="text",
                                   text=[str(n) for n in spec.shafts["shaft_label"]],
                                   textfont=dict(size=18, color="#111111"), hoverinfo="skip", showlegend=False,
                                   meta={"role": "shaft_labels", "shaft_ids": spec.shafts["shaft_id"].tolist()}))
    c = spec.contacts[spec.contacts["visible"]]
    cb = spec.colorbar
    filled, opn = c[c["has_thickness"]], c[~c["has_thickness"]]
    if len(filled):
        fig.add_trace(go.Scatter3d(
            x=filled["x_native"], y=filled["y_native"], z=filled["z_native"],
            mode="markers+text" if show_contact_labels else "markers",
            text=filled["contact_id"] if show_contact_labels else None, textposition="top center",
            marker=dict(size=contact_size, color=filled["thickness_mm"], cmin=cb["vmin"], cmax=cb["vmax"],
                        colorscale=plotly_colorscale(cb["colormap"]), line=dict(color="#333333", width=1),
                        colorbar=dict(title=dict(text=cb["title"], side="right"), thickness=14, len=0.6),
                        symbol="circle", showscale=True),
            customdata=filled["contact_id"], hovertext=[hover_text(r, spec.subject) for _, r in filled.iterrows()],
            hoverinfo="text", name="contacts with thickness", showlegend=False,
            meta={"role": "contacts_filled", "contact_ids": filled["contact_id"].tolist()}))
    if len(opn):
        fig.add_trace(go.Scatter3d(
            x=opn["x_native"], y=opn["y_native"], z=opn["z_native"],
            mode="markers+text" if show_contact_labels else "markers",
            text=opn["contact_id"] if show_contact_labels else None,
            marker=dict(size=contact_size, symbol="circle-open", color="#444444", line=dict(width=2)),
            customdata=opn["contact_id"], hovertext=[hover_text(r, spec.subject) for _, r in opn.iterrows()],
            hoverinfo="text", name="no usable thickness", showlegend=False,
            meta={"role": "contacts_open", "contact_ids": opn["contact_id"].tolist()}))
    if mode == "diagnostic":
        flag = c[(c["qc_status"].isin(["warning", "excluded"]))]
        if len(flag):
            fig.add_trace(go.Scatter3d(
                x=flag["x_native"], y=flag["y_native"], z=flag["z_native"], mode="markers+text",
                text=flag["contact_id"], textposition="bottom center", textfont=dict(size=9, color="#b00020"),
                marker=dict(size=contact_size * 2.2, symbol="diamond-open", color="#d62728", line=dict(width=2)),
                hovertext=[hover_text(r, spec.subject) for _, r in flag.iterrows()], hoverinfo="text",
                name="QC flags / exclusions", showlegend=True,
                meta={"role": "diagnostic_overlay", "contact_ids": flag["contact_id"].tolist()}))
    fig.update_layout(
        title=dict(text=f"{spec.title}<br><sup>{spec.caption}</sup>", x=0.5, font=dict(size=15)),
        scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                   aspectmode="data", camera=CAMERAS.get(camera, CAMERAS["left"]), bgcolor="white"),
        paper_bgcolor="white", margin=dict(l=0, r=0, t=80, b=0), height=720,
        meta={"subject": spec.subject, "mode": mode, "counts": spec.counts, "colorbar": spec.colorbar,
              "space": spec.space},
    )
    return fig


def render_static(spec: FigureSpec, surfaces: dict[str, tuple[np.ndarray, np.ndarray]] | None, path_base: str,
                  views: tuple[str, ...] = ("left", "top"), dpi: int = 220) -> list[str]:
    """Publication export (PNG + SVG per view) with matplotlib; same spec, same conventions."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    angles = {"left": (5, 180), "right": (5, 0), "top": (90, -90), "front": (5, 90), "back": (5, -90)}
    out = []
    cb = spec.colorbar
    cm = plt.get_cmap(cb["colormap"])
    for v in views:
        fig = plt.figure(figsize=(9, 7.6))
        ax = fig.add_subplot(111, projection="3d")
        for h, (V, F) in (surfaces or {}).items():
            pc = Poly3DCollection(V[F], facecolor=(0.78, 0.78, 0.78, 0.06), edgecolor="none")
            ax.add_collection3d(pc)
        for _, s in spec.shafts.iterrows():
            P = np.asarray(s["points"])
            ax.plot(P[:, 0], P[:, 1], P[:, 2], color=s["line_color"],
                    linestyle="-" if s["line_dash"] == "solid" else "--", linewidth=1.6 if s["status"] == "localized" else 2.2)
            lp = s["label_pos"]
            ax.text(lp[0], lp[1], lp[2], str(s["shaft_label"]), fontsize=13, fontweight="bold", color="#111111")
        c = spec.contacts[spec.contacts["visible"]]
        f_, o_ = c[c["has_thickness"]], c[~c["has_thickness"]]
        sc = ax.scatter(f_["x_native"], f_["y_native"], f_["z_native"], c=f_["thickness_mm"], cmap=cm,
                        vmin=cb["vmin"], vmax=cb["vmax"], s=28, edgecolors="#333333", linewidths=0.4, depthshade=False)
        ax.scatter(o_["x_native"], o_["y_native"], o_["z_native"], facecolors="none", edgecolors="#333333", s=28,
                   linewidths=0.9, depthshade=False)
        allP = np.vstack([V for V, _ in (surfaces or {}).values()] + [c[list(XYZ)].to_numpy(float)])
        mid, rng = allP.mean(0), (allP.max(0) - allP.min(0)).max() / 2
        ax.set_xlim(mid[0] - rng, mid[0] + rng)
        ax.set_ylim(mid[1] - rng, mid[1] + rng)
        ax.set_zlim(mid[2] - rng, mid[2] + rng)
        ax.set_box_aspect((1, 1, 1), zoom=1.45)
        ax.view_init(*angles[v])
        ax.set_axis_off()
        cbar = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02)
        cbar.set_label(cb["title"] + ";  open circle = no usable thickness")
        fig.suptitle(spec.title, fontsize=11)
        fig.text(0.5, 0.02, spec.caption, ha="center", fontsize=7.5, wrap=True)
        for ext in ("png", "svg"):
            p = f"{path_base}_{v}.{ext}"
            fig.savefig(p, dpi=dpi if ext == "png" else None, bbox_inches="tight", facecolor="white")
            out.append(p)
        plt.close(fig)
    return out


def _is_dark(colour: str) -> bool:
    """True for a hex colour darker than mid grey (used to lift dark greys on a dark screen)."""
    c = str(colour).lstrip("#")
    if len(c) != 6:
        return False
    r, g, b = (int(c[k:k + 2], 16) for k in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b < 110


# The app's own light and dark colours (.streamlit/config.toml), so the embedded viewer matches the page.
VIEWER_THEMES = {
    "light": dict(scheme="light", bg="#ffffff", text="#0b0d10", muted="#555555", panel="#f5f5f3", line="#e3e3e0",
                  accent="#4e2a84"),
    "dark": dict(scheme="dark", bg="#141415", text="#ededed", muted="#a8a8ad", panel="#1c1c1e", line="#2c2c2f",
                 accent="#b6acd1"),
}

VIEWER_TEMPLATE = """<!doctype html><html><head><meta charset="utf-8"><style>
:root{color-scheme:__SCHEME__}
body{margin:0;font:14px 'Inter Tight',-apple-system,Helvetica,Arial,sans-serif;color:__TEXT__;background:__BG__}
#ctl input{accent-color:__ACCENT__}
#ctl select,#ctl button{color:__TEXT__;background:__PANEL__;border:1px solid __LINE__;border-radius:8px}
#ctl{display:flex;flex-wrap:wrap;gap:22px;align-items:flex-end;padding:6px 2px 10px}
#ctl label{display:flex;flex-direction:column;gap:4px}
#ctl .row{flex-direction:row;align-items:center;gap:6px}
#ctl output{font-variant-numeric:tabular-nums;color:__MUTED__;margin-left:4px}
#ctl input[type=range]{width:150px}
#ctl select,#ctl button{font:inherit;padding:3px 8px;cursor:pointer}
</style></head><body>
<div id="ctl">
  <div><div>Hemispheres</div><div style="display:flex;gap:10px;margin-top:4px">__HEMIS__</div></div>
  <label>Surface opacity <span><input id="op" type="range" min="0" max="1" step="0.01" value="__OP__"><output id="opv">__OP__</output></span></label>
  <label>Contact size <span><input id="cs" type="range" min="1" max="16" step="0.5" value="__CS__"><output id="csv">__CS__</output></span></label>
  <label>Camera <select id="cam">__CAMS__</select></label>
  <label class="row"><input id="lab" type="checkbox"> Contact labels</label>
  <button id="png">Save PNG</button>
</div>
<div id="plot" style="height:__H__px"></div>
<script>__PLOTLYJS__</script>
<script>
const fig = __FIG__;
const cams = __CAMJSON__;
const gd = document.getElementById('plot');
Plotly.newPlot(gd, fig.data, fig.layout, {responsive:true, displaylogo:false,
  toImageButtonOptions:{format:'png', scale:3, filename:__NAMEJS__}});
const idx = role => gd.data.map((t,i)=>[t,i]).filter(([t])=>t.meta && t.meta.role===role).map(([,i])=>i);
const surf = gd.data.map((t,i)=>[t,i]).filter(([t])=>t.meta && t.meta.role==='surface');
const pts = [...idx('contacts_filled'), ...idx('contacts_open')], diag = idx('diagnostic_overlay');
const pending = {};   // one slot per control: at most one restyle per control per animation frame
function later(key, fn){
  const first = !(key in pending); pending[key] = fn;
  if (first) requestAnimationFrame(()=>{ const f = pending[key]; delete pending[key]; f(); });
}
function hemis(){
  for (const [t,i] of surf){
    const on = document.getElementById('h_'+t.meta.hemi).checked;
    Plotly.restyle(gd, {visible:on}, [i]);
  }
}
document.querySelectorAll('.hemi').forEach(el=>el.addEventListener('change', hemis));
const op = document.getElementById('op'), cs = document.getElementById('cs');
op.addEventListener('input', ()=>{ document.getElementById('opv').value = op.value;
  later('op', ()=>Plotly.restyle(gd, {opacity:+op.value}, surf.map(([,i])=>i))); });
cs.addEventListener('input', ()=>{ document.getElementById('csv').value = cs.value;
  later('cs', ()=>{ Plotly.restyle(gd, {'marker.size':+cs.value}, pts);
              if (diag.length) Plotly.restyle(gd, {'marker.size':+cs.value*2.2}, diag); }); });
document.getElementById('cam').addEventListener('change', e=>Plotly.relayout(gd, {'scene.camera': cams[e.target.value]}));
document.getElementById('lab').addEventListener('change', e=>Plotly.restyle(gd, {mode: e.target.checked ? 'markers+text' : 'markers'}, pts));
const paper = __PAPER__;   // exports are always on white paper with dark text
document.getElementById('png').addEventListener('click', async ()=>{
  const keep = {paper_bgcolor: gd.layout.paper_bgcolor, 'scene.bgcolor': gd.layout.scene.bgcolor,
                'font.color': (gd.layout.font||{}).color, 'title.font.color': ((gd.layout.title||{}).font||{}).color};
  await Plotly.relayout(gd, paper.layout);
  if (paper.labels.length) await Plotly.restyle(gd, {'textfont.color': '#111111'}, paper.labels);
  for (const l of paper.lifted) await Plotly.restyle(gd, {[l.key]: l.paper}, [l.i]);
  await Plotly.downloadImage(gd, {format:'png', scale:3, filename:__NAMEJS__});
  await Plotly.relayout(gd, keep);
  if (paper.labels.length) await Plotly.restyle(gd, {'textfont.color': __TEXTJS__}, paper.labels);
  for (const l of paper.lifted) await Plotly.restyle(gd, {[l.key]: paper.screen}, [l.i]);
});
</script></body></html>"""


def script_json(obj: Any) -> str:
    """JSON safe to embed inside an HTML <script> element: '<', '>', '&' and line separators are escaped as
    \\uXXXX, so data (e.g. a contact ID containing '</script>') can never terminate the script or inject markup."""
    import json

    from plotly.utils import PlotlyJSONEncoder
    txt = json.dumps(obj, cls=PlotlyJSONEncoder)
    for a, b in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"), ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        txt = txt.replace(a, b)
    return txt


def live_viewer_html(spec: FigureSpec, surfaces: dict[str, tuple[np.ndarray, np.ndarray]] | None,
                     opacity: float = 0.12, contact_size: float = 6.0, camera: str = "left", mode: str | None = None,
                     height: int = 720, theme: str = "light") -> str:
    """Self-contained HTML viewer whose controls act in the browser (Plotly.restyle/relayout), so sliders update
    the scene immediately without a server round trip. plotly.js is inlined from the installed package (no CDN).

    ``theme`` ("light" or "dark") matches the app's colours on screen; Save PNG always exports on white paper."""
    import json

    import plotly.offline
    from plotly.utils import PlotlyJSONEncoder

    fig = render_plotly(spec, surfaces, opacity, contact_size, tuple((surfaces or {}).keys()), True, True, camera, mode)
    for t in fig.data:
        if isinstance(t.meta, dict) and t.meta.get("role") in ("contacts_filled", "contacts_open"):
            t.mode = "markers"                       # labels toggled client-side; text is already attached
    pal = VIEWER_THEMES.get(theme, VIEWER_THEMES["light"])
    fig.update_layout(height=height, uirevision="keep", paper_bgcolor=pal["bg"], font=dict(color=pal["text"]),
                      title_font_color=pal["text"], scene_bgcolor=pal["bg"])
    label_idx, lifted = [], []          # lifted: dark greys raised for a dark screen, restored for the PNG
    for i, t in enumerate(fig.data):
        role = t.meta.get("role") if isinstance(t.meta, dict) else None
        if role == "shaft_labels":
            t.textfont.color = pal["text"]
            label_idx.append(i)
        elif theme == "dark" and role == "shaft_line" and t.line.color and _is_dark(t.line.color):
            lifted.append({"i": i, "key": "line.color", "paper": t.line.color})
            t.line.color = pal["muted"]
        elif theme == "dark" and role == "contacts_open" and t.marker.color and _is_dark(t.marker.color):
            lifted.append({"i": i, "key": "marker.color", "paper": t.marker.color})
            t.marker.color = pal["muted"]
    paper = {"layout": {"paper_bgcolor": "white", "scene.bgcolor": "white", "font.color": "#111111",
                        "title.font.color": "#111111"}, "labels": label_idx, "lifted": lifted, "screen": pal["muted"]}
    hemi_boxes = "".join(f'<label class="row"><input class="hemi" id="h_{h}" type="checkbox" checked> {h}</label>'
                         for h in (surfaces or {}) if h in ("lh", "rh"))
    cams = "".join(f'<option value="{k}"{" selected" if k == camera else ""}>{k}</option>' for k in CAMERAS)
    name = f"{spec.subject}_electrodes"
    html = VIEWER_TEMPLATE
    for k, v in {"__HEMIS__": hemi_boxes or "<span>none</span>", "__OP__": f"{float(opacity):g}",
                 "__CS__": f"{float(contact_size):g}", "__CAMS__": cams, "__H__": str(int(height)),
                 "__NAMEJS__": script_json(name), "__CAMJSON__": script_json(CAMERAS),
                 "__FIG__": script_json(fig.to_plotly_json()), "__PAPER__": script_json(paper),
                 "__TEXTJS__": script_json(pal["text"]), "__SCHEME__": pal["scheme"], "__TEXT__": pal["text"],
                 "__BG__": pal["bg"], "__MUTED__": pal["muted"], "__PANEL__": pal["panel"], "__LINE__": pal["line"],
                 "__ACCENT__": pal["accent"]}.items():
        html = html.replace(k, v)
    return html.replace("__PLOTLYJS__", plotly.offline.get_plotlyjs())
