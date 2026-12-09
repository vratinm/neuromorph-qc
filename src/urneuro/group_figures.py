"""Figures for the Group differences page (Plotly; display only, every value comes from group_stats).

Conventions, the same on every figure:
* The comparison group (e.g. cannabis) is purple, the reference group (e.g. control) is teal.
* Signed differences are blue when the comparison group is thinner (or thins faster) and red when it is thicker,
  on a scale symmetric around zero; grey means no value for that region.
* Text colour and grid are left to the app's theme, so figures read in light and dark mode. Text is at least 13px.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import group_stats as gs

COMP, REF = "#6a4c9c", "#3d8c84"            # comparison (purple), reference (teal)
THIN, THICK, ZERO = "#2f6db0", "#c0504d", "#e6e6e6"
NOVALUE = "#8c8c8c"
FONT = dict(size=14)
LINE = "rgba(128,128,128,.35)"


def group_colours(groups: gs.Groups) -> dict[str, str]:
    return {groups.comparison: COMP, groups.reference: REF}


def _layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    fig.update_layout(height=height, font=FONT, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=40, b=10), **kw)
    return fig


def _n_label(groups: gs.Groups, counts: dict[str, int], g: str) -> str:
    return f"{g} (n = {counts.get(g, 0)})"


# --------------------------------------------------------------------------------------------- cohort

def age_figure(covs: pd.DataFrame, groups: gs.Groups, column: str) -> go.Figure:
    """Each person as a dot along the variable, one row per group, with the group mean and ±1 SD."""
    d = covs.assign(_g=covs["subject"].astype(str).map(groups.of)).dropna(subset=["_g"])
    d[column] = pd.to_numeric(d[column], errors="coerce")
    fig = go.Figure()
    rng = np.random.default_rng(0)
    for g in (groups.reference, groups.comparison):
        v = d.loc[d["_g"] == g, column].dropna().to_numpy(float)
        y = np.full(len(v), _n_label(groups, {g: len(v)}, g))
        fig.add_trace(go.Box(x=v, y=y, orientation="h", name=g, boxpoints="all", jitter=0.5, pointpos=0,
                             fillcolor="rgba(0,0,0,0)", line=dict(color="rgba(0,0,0,0)"),
                             marker=dict(color=group_colours(groups)[g], size=9, opacity=.85),
                             hoveron="points", hovertemplate=f"{column}: %{{x:.1f}}<extra>{g}</extra>"))
        if len(v):
            m, s = v.mean(), v.std(ddof=1) if len(v) > 1 else 0
            fig.add_trace(go.Scatter(x=[m - s, m + s], y=[y[0]] * 2, mode="lines", showlegend=False,
                                     line=dict(color=group_colours(groups)[g], width=3), hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[m], y=[y[0]], mode="markers", showlegend=False,
                                     marker=dict(symbol="line-ns-open", size=26, color=group_colours(groups)[g],
                                                 line=dict(width=3)),
                                     hovertemplate=f"mean {m:.1f}, SD {s:.1f}<extra>{g}</extra>"))
    _ = rng
    fig.update_xaxes(title=column.replace("_", " "), gridcolor=LINE)
    return _layout(fig, 230, showlegend=False)


def category_figure(covs: pd.DataFrame, groups: gs.Groups, column: str) -> go.Figure:
    """Share of each category within each group, as one 100% bar per group."""
    d = covs.assign(_g=covs["subject"].astype(str).map(groups.of)).dropna(subset=["_g", column])
    levels = sorted(d[column].astype(str).unique())
    fig = go.Figure()
    shades = ["#c9c9c9", "#e6e6e6", "#b0b0b0", "#f2f2f2"]          # light bars with dark text: readable in both themes
    for i, lv in enumerate(levels):
        ys, xs, txt = [], [], []
        for g in (groups.reference, groups.comparison):
            sub = d[d["_g"] == g]
            k = int((sub[column].astype(str) == lv).sum())
            ys.append(_n_label(groups, {g: len(sub)}, g))
            xs.append(100 * k / max(len(sub), 1))
            txt.append(f"{lv} {k}")
        fig.add_trace(go.Bar(x=xs, y=ys, orientation="h", name=lv, text=txt, textposition="inside",
                             insidetextfont=dict(color="#1a1a1a", size=14),
                             marker=dict(color=shades[i % len(shades)], line=dict(width=0)),
                             hovertemplate="%{x:.0f}%<extra>" + lv + "</extra>"))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title=f"% of the group ({column.replace('_', ' ')})", range=[0, 100], gridcolor=LINE)
    return _layout(fig, 200, showlegend=False)


def balance_figure(bal: pd.DataFrame, groups: gs.Groups) -> go.Figure:
    """Love plot: the standardized difference of each background variable, with the 0.1 and 0.25 guides."""
    b = bal.dropna(subset=["smd"]).copy()
    b["name"] = [f"{v.replace('_', ' ')}{': ' + lv if lv else ''}" for v, lv in zip(b["variable"], b["level"])]
    fig = go.Figure()
    for x0, x1, a in ((-0.1, 0.1, .18), (-0.25, 0.25, .08)):
        fig.add_vrect(x0=x0, x1=x1, fillcolor="rgba(120,120,120,1)", opacity=a, line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=b["smd"], y=b["name"], mode="markers", marker=dict(size=13, color=COMP),
                             text=b["verdict"], hovertemplate="%{y}: SMD %{x:+.2f} (%{text})<extra></extra>"))
    lim = max(0.5, float(b["smd"].abs().max()) * 1.15) if len(b) else 0.5
    fig.update_xaxes(range=[-lim, lim], zeroline=True, zerolinecolor="rgba(128,128,128,.9)", gridcolor=LINE,
                     title=f"standardized difference ({groups.comparison} minus {groups.reference}); shading marks ±0.1 and ±0.25")
    return _layout(fig, 90 + 42 * max(len(b), 1), showlegend=False)


# ------------------------------------------------------------------------------------------ brain map

@lru_cache(maxsize=4)
def _template(template_dir: str, hemi: str, surface: str, cell_mm: float) -> dict:
    """Decimated template surface split by region: {region name: (vertices, faces)} (display only)."""
    from . import freesurfer_io as fsio
    from .figure_qc.visualization import cluster_index, cluster_majority_label, compact_faces, decimate_cluster
    t = Path(template_dir).expanduser()
    s = fsio.read_surface(t / "surf" / f"{hemi}.{surface}")
    a = fsio.read_annot(t / "label" / f"{hemi}.aparc.annot")
    lab = cluster_majority_label(cluster_index(s.vertices, cell_mm), a.labels)
    Vc, Fc = decimate_cluster(s.vertices, s.faces, cell_mm)
    names = np.array(list(a.names) + ["unknown"], dtype=object)[np.where(lab >= 0, lab, len(a.names))]
    face_region = names[Fc[:, 0]]
    parts = {}
    for r in np.unique(face_region):
        used, f = compact_faces(Fc[face_region == r])
        parts[str(r)] = (Vc[used], f)
    return parts


def _diverging(v: float, lim: float, faded: bool) -> str:
    if not np.isfinite(v):
        return NOVALUE
    t = float(np.clip(v / lim, -1, 1))
    end = np.array([47, 109, 176]) if t < 0 else np.array([192, 80, 77])
    mid = np.array([230, 230, 230])
    c = mid + abs(t) * (end - mid)
    if faded:
        c = mid + 0.35 * (c - mid)
    return f"rgb({int(c[0])},{int(c[1])},{int(c[2])})"


def brain_figure(table: pd.DataFrame, groups: gs.Groups, template_dir: str, value: str = "hedges_g",
                 only_significant: bool = False, surface: str = "inflated", cell_mm: float = 2.5,
                 height: int = 560) -> go.Figure:
    """Four views (left and right, outer and inner side), each region one colour.

    ``value`` is a column of :func:`group_stats.compare_regions` (``hedges_g`` or ``difference``). With
    ``only_significant``, regions that do not survive correction are drawn faded (their colour kept, at 35%).
    Grey: no value (the medial wall, or a region with no data).
    """
    lim = float(np.nanmax(np.abs(table[value]))) if len(table) else 1.0
    lim = max(lim, 0.5 if value == "hedges_g" else 1e-3)
    fig = make_subplots(rows=2, cols=2, specs=[[{"type": "scene"}] * 2] * 2, horizontal_spacing=0.01,
                        vertical_spacing=0.04,
                        subplot_titles=("left, outer side", "right, outer side", "left, inner side", "right, inner side"))
    views = {("lh", "lateral"): (1, 1, (-1.55, 0, 0.1)), ("rh", "lateral"): (1, 2, (1.55, 0, 0.1)),
             ("lh", "medial"): (2, 1, (1.55, 0, 0.1)), ("rh", "medial"): (2, 2, (-1.55, 0, 0.1))}
    light = dict(ambient=0.95, diffuse=0.12, specular=0.0, roughness=1, fresnel=0)
    for (h, _view), (r, c, eye) in views.items():
        parts = _template(template_dir, h, surface, cell_mm)
        row = table[table["hemisphere"] == h].set_index("region")
        for name, (V, F) in parts.items():
            if name in row.index:
                rr = row.loc[name]
                tested = np.isfinite(rr["p_adjusted"])
                faded = only_significant and not bool(rr.get("significant", False))
                colour = _diverging(rr[value], lim, faded)
                text = (f"{gs.region_label(h, name)}<br>g {rr['hedges_g']:+.2f}, difference {rr['difference']:+.3f}"
                        f"<br>adjusted p {rr['p_adjusted']:.3f}" if tested else f"{gs.region_label(h, name)}<br>not tested")
            else:
                colour = NOVALUE
                text = f"{HEMI(h)} {'medial wall' if name == 'unknown' else name}<br>no value"
            fig.add_trace(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=F[:, 0], j=F[:, 1], k=F[:, 2], color=colour,
                                    hovertemplate=text + "<extra></extra>", lighting=light, flatshading=False,
                                    showscale=False), row=r, col=c)
        scene = dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
                     bgcolor="rgba(0,0,0,0)", camera=dict(eye=dict(x=eye[0], y=eye[1], z=eye[2]), up=dict(x=0, y=0, z=1)))
        fig.update_layout({f"scene{'' if (r, c) == (1, 1) else (r - 1) * 2 + c}": scene})
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(colorscale=[[0, "rgb(47,109,176)"], [0.5, "rgb(230,230,230)"],
                                                     [1, "rgb(192,80,77)"]], cmin=-lim, cmax=lim, color=[0],
                                         colorbar=dict(title=("Hedges' g" if value == "hedges_g" else "mm"),
                                                       thickness=14, len=0.6))))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig, height, showlegend=False)


def HEMI(h: str) -> str:
    return gs.HEMI_NAME.get(h, h)


# ----------------------------------------------------------------------------------------------- forest

def forest_figure(table: pd.DataFrame, groups: gs.Groups, top_n: int = 20) -> go.Figure:
    """Effect size and 95% interval for each region, largest first. Filled = survives correction."""
    t = table[table["tested"]].copy()
    t = t.reindex(t["hedges_g"].abs().sort_values(ascending=False).index)
    if top_n:
        t = t.head(top_n)
    t = t.iloc[::-1]
    t["name"] = [gs.region_label(h, r) for h, r in zip(t["hemisphere"], t["region"])]
    colour = np.where(t["hedges_g"] < 0, THIN, THICK)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t["hedges_g"], y=t["name"], mode="markers",
        error_x=dict(type="data", symmetric=False, array=t["g_high"] - t["hedges_g"],
                     arrayminus=t["hedges_g"] - t["g_low"], color="rgba(128,128,128,.7)", thickness=1.5, width=0),
        marker=dict(size=11, color=[c if s else "rgba(0,0,0,0)" for c, s in zip(colour, t["significant"])],
                    line=dict(color=colour, width=2)),
        customdata=np.c_[t["difference"], t["p"], t["p_adjusted"], t["n_comparison"], t["n_reference"]],
        hovertemplate=("%{y}<br>g %{x:+.2f}, difference %{customdata[0]:+.3f}<br>p %{customdata[1]:.3f}, "
                       "adjusted p %{customdata[2]:.3f}<br>n %{customdata[3]} vs %{customdata[4]}<extra></extra>")))
    lim = max(1.0, float(np.nanmax(np.abs(t[["g_low", "g_high"]].to_numpy()))) * 1.05) if len(t) else 1.0
    fig.add_vline(x=0, line=dict(color="rgba(128,128,128,.9)", width=1))
    fig.update_xaxes(range=[-lim, lim], gridcolor=LINE,
                     title=f"Hedges' g:  ←  {groups.comparison} thinner      {groups.comparison} thicker  →")
    return _layout(fig, 120 + 26 * len(t), showlegend=False)


# ------------------------------------------------------------------------------------------- one region

def raincloud_figure(values: pd.DataFrame, groups: gs.Groups, hemisphere: str, region: str, units: str) -> go.Figure:
    """For one region: each person as a dot, the spread of each group as a half violin, and a box (median, IQR)."""
    d = values[(values["hemisphere"] == hemisphere) & (values["region"] == region)]
    d = d.assign(group=d["subject"].astype(str).map(groups.of)).dropna(subset=["group", "value"])
    counts = d["group"].value_counts().to_dict()
    fig = go.Figure()
    for g in (groups.reference, groups.comparison):
        v = d[d["group"] == g]
        fig.add_trace(go.Violin(
            x=v["value"], y=[_n_label(groups, counts, g)] * len(v), orientation="h", side="positive", width=0.85,
            points="all", pointpos=-0.6, jitter=0.25, box_visible=True, meanline_visible=False,
            line_color=group_colours(groups)[g], fillcolor=group_colours(groups)[g], opacity=0.55,
            marker=dict(size=8, opacity=0.9, color=group_colours(groups)[g]), name=g, text=v["subject"],
            hovertemplate="%{text}: %{x:.3f} " + units + "<extra>" + g + "</extra>", spanmode="hard"))
    fig.update_xaxes(title=f"{gs.region_label(hemisphere, region)} ({units})", gridcolor=LINE)
    return _layout(fig, 330, showlegend=False, violingap=0.15)


def time_figure(change: pd.DataFrame, groups: gs.Groups, hemisphere: str, region: str) -> go.Figure:
    """Group-by-time picture: each person's line from first to last scan (faint), and each group's mean with a
    95% interval (bold). Parallel bold lines mean both groups changed alike; diverging lines mean they did not."""
    c = change[(change["hemisphere"] == hemisphere) & (change["region"] == region)]
    c = c.assign(group=c["subject"].astype(str).map(groups.of)).dropna(subset=["group"])
    tm = gs.time_means(change, groups, hemisphere, region)
    fig = go.Figure()
    offset = {groups.reference: -0.06, groups.comparison: 0.06}
    for g in (groups.reference, groups.comparison):
        col = group_colours(groups)[g]
        for _, r in c[c["group"] == g].iterrows():
            fig.add_trace(go.Scatter(x=[0 + offset[g], 1 + offset[g]], y=[r["baseline_mm"], r["followup_mm"]],
                                     mode="lines", line=dict(color=col, width=1), opacity=0.25, showlegend=False,
                                     hoverinfo="skip"))
        m = tm[tm["group"] == g]
        fig.add_trace(go.Scatter(x=np.array([0, 1]) + offset[g], y=m["mean"], mode="lines+markers",
                                 name=f"{g} (n = {int(m['n'].iloc[0])})", line=dict(color=col, width=4),
                                 marker=dict(size=11),
                                 error_y=dict(type="data", symmetric=False, array=m["high"] - m["mean"],
                                              arrayminus=m["mean"] - m["low"], color=col, thickness=2, width=6),
                                 hovertemplate="%{y:.3f} mm<extra>" + g + "</extra>"))
    fig.update_xaxes(tickvals=[0, 1], ticktext=["first scan", "last scan"], range=[-0.3, 1.3], gridcolor=LINE)
    fig.update_yaxes(title=f"{gs.region_label(hemisphere, region)} (mm)", gridcolor=LINE)
    return _layout(fig, 380, legend=dict(orientation="h", y=1.08, x=0))


def correlation_figure(x: np.ndarray, y: np.ndarray, who: np.ndarray, groups: gs.Groups, xlabel: str,
                       ylabel: str, res: dict) -> go.Figure:
    """Each person as a dot; the least-squares line with its 95% band over the people included."""
    fig = go.Figure()
    ok = np.isfinite(x) & np.isfinite(y)
    if res["n"] >= 4 and np.isfinite(res["slope"]):
        grid = np.linspace(np.nanmin(x[ok]), np.nanmax(x[ok]), 60)
        fit, lo, hi = gs.line_band(x[ok], y[ok], grid)
        fig.add_trace(go.Scatter(x=np.r_[grid, grid[::-1]], y=np.r_[hi, lo[::-1]], fill="toself", mode="lines",
                                 line=dict(width=0), fillcolor="rgba(128,128,128,.18)", hoverinfo="skip",
                                 showlegend=False))
        fig.add_trace(go.Scatter(x=grid, y=fit, mode="lines", line=dict(color="rgba(128,128,128,.9)", width=2),
                                 hoverinfo="skip", showlegend=False))
    for g in (groups.reference, groups.comparison):
        m = ok & (who == g)
        if m.any():
            fig.add_trace(go.Scatter(x=x[m], y=y[m], mode="markers", name=g,
                                     marker=dict(size=10, color=group_colours(groups)[g], opacity=0.9),
                                     hovertemplate=f"{xlabel}: %{{x}}<br>{ylabel}: %{{y:.3f}}<extra>{g}</extra>"))
    fig.update_xaxes(title=xlabel, gridcolor=LINE)
    fig.update_yaxes(title=ylabel, gridcolor=LINE)
    return _layout(fig, 380, legend=dict(orientation="h", y=1.08, x=0))
