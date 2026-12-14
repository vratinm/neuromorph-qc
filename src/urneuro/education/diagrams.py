"""2D diagrams for the education pages (plotly): synapse targets, population risk bars, illustrative trajectories,
journey flow. Nothing here computes a prediction for a person."""
from __future__ import annotations

import re

import numpy as np
import plotly.graph_objects as go

INDIGO, GREY, AMBER, RED = "#3f3d9e", "#9a958a", "#c8873a", "#b3362f"
FONT = dict(family="Montserrat, Lexend, sans-serif", size=13)


def _layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    kw.setdefault("margin", dict(l=10, r=10, t=30, b=10))
    fig.update_layout(height=height, font=FONT, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      showlegend=False, **kw)
    return fig


def synapse_targets() -> go.Figure:
    """Schematic excitatory terminal and inhibitory synapse with where common antiseizure medicines act
    (after Sills and Rogawski 2020). Not to scale."""
    fig = go.Figure()
    shapes = [
        dict(type="rect", x0=0.5, x1=3.0, y0=4.6, y1=5.4, line=dict(color=GREY), fillcolor="rgba(154,149,138,.15)"),  # axon
        dict(type="circle", x0=3.0, x1=6.0, y0=3.2, y1=6.8, line=dict(color=GREY), fillcolor="rgba(154,149,138,.15)"),  # terminal
        dict(type="rect", x0=6.6, x1=10.0, y0=2.6, y1=7.4, line=dict(color=GREY), fillcolor="rgba(154,149,138,.10)"),  # post
    ]
    for cx, cy in [(4.2, 5.8), (4.7, 4.9), (4.1, 4.2), (5.2, 5.7), (5.3, 4.4)]:
        shapes.append(dict(type="circle", x0=cx - .25, x1=cx + .25, y0=cy - .25, y1=cy + .25, line=dict(color=INDIGO),
                           fillcolor="rgba(63,61,158,.18)"))
    fig.update_layout(shapes=shapes)
    labels = [
        (1.7, 5.9, "Sodium channels<br><b>blocked</b> by carbamazepine,<br>lamotrigine, phenytoin;<br>lacosamide (slow inactivation)", INDIGO),
        (4.6, 7.35, "SV2A vesicle protein<br><b>bound</b> by levetiracetam,<br>brivaracetam", INDIGO),
        (4.6, 2.55, "Calcium channels<br>(gabapentin, pregabalin;<br>ethosuximide acts on<br>thalamic T-type channels)", INDIGO),
        (8.3, 7.95, "GABA-A receptors<br><b>enhanced</b> by benzodiazepines,<br>phenobarbital", "#2f8f6f"),
        (8.3, 2.0, "Glutamate (AMPA) receptors<br><b>blocked</b> by perampanel", RED),
        (8.3, 5.0, "Receiving neuron", GREY),
        (1.7, 4.2, "Axon", GREY), (4.6, 3.7, "Nerve ending<br>(vesicles hold<br>glutamate)", GREY),
    ]
    for x, y, t, c in labels:
        fig.add_annotation(x=x, y=y, text=t, showarrow=False, font=dict(size=12, color=c), align="center")
    fig.add_annotation(x=8.3, y=0.9, text="Several medicines act on more than one target (for example valproate, topiramate).",
                       showarrow=False, font=dict(size=11, color=GREY))
    fig.update_xaxes(visible=False, range=[0, 10.5])
    fig.update_yaxes(visible=False, range=[0.5, 8.6], scaleanchor="x")
    return _layout(fig, 470)


def _num(s: str) -> float:
    m = re.match(r"\s*([\d.]+)", str(s))
    return float(m.group(1)) if m else float("nan")


def interstroke_par(factors: list[dict], flags: dict[str, dict[str, bool]]) -> go.Figure:
    """Population attributable risk for stroke from INTERSTROKE (abstract figures), one bar per factor.
    ``flags``: profile name -> {factor id: True if marked 'not managed'} used only to mark the bars."""
    rows = [(f["name"], _num(f["interstroke"]["par"]), f["id"]) for f in factors if f.get("interstroke")]
    rows.sort(key=lambda r: r[1])
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    marks = []
    for _, _, fid in rows:
        who = [p for p, fl in flags.items() if fl.get(fid)]
        marks.append("not managed in " + " and ".join(who) if who else "")
    colours = [AMBER if m else GREY for m in marks]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=colours, text=[f"{v:.1f}%" for v in vals],
                           textposition="outside", customdata=marks,
                           hovertemplate="%{y}: %{x:.1f}% of stroke risk in the population<br>%{customdata}<extra></extra>"))
    fig.update_xaxes(title="Population attributable risk for stroke (%), INTERSTROKE", range=[0, 60],
                     gridcolor="rgba(128,128,128,.2)")
    return _layout(fig, 60 + 34 * len(rows))


def illustrative_trajectories(profiles: dict[str, int], n_factors: int) -> go.Figure:
    """EDUCATIONAL SIMULATION, not a model: brain-health 'reserve' drawn as gently declining curves whose slope
    increases with the number of factors marked 'not managed'. Shapes, spacing and units are arbitrary and wide
    bands show uncertainty; no axis values are shown so it cannot be read as a prediction."""
    age = np.linspace(0, 1, 60)
    fig = go.Figure()
    colours = [INDIGO, AMBER, GREY]
    for i, (name, unmanaged) in enumerate(profiles.items()):
        steep = 0.25 + 0.5 * (unmanaged / max(n_factors, 1))
        y = 1 - steep * age ** 1.6
        band = 0.08 + 0.12 * age
        c = colours[i % len(colours)]
        rgb = tuple(int(c[k:k + 2], 16) for k in (1, 3, 5))
        fig.add_trace(go.Scatter(x=np.r_[age, age[::-1]], y=np.r_[y + band, (y - band)[::-1]], fill="toself",
                                 fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},.14)", line=dict(width=0), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=age, y=y, mode="lines", line=dict(color=c, width=3), name=name,
                                 hovertemplate=f"{name}: {unmanaged} factor(s) marked not managed<extra></extra>"))
        fig.add_annotation(x=1.0, y=y[-1], text=name, showarrow=False, xanchor="left", font=dict(color=c))
    fig.update_xaxes(title="Time (years; no scale)", showticklabels=False, range=[0, 1.18])
    fig.update_yaxes(title="Brain and vascular health (concept; no units)", showticklabels=False, range=[0, 1.15])
    return _layout(fig, 380)


def journey_flow(steps: list[dict], active: int) -> go.Figure:
    n = len(steps)
    x = np.arange(n)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=np.zeros(n), mode="lines", line=dict(color=GREY, width=2), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=np.zeros(n), mode="markers",
                             marker=dict(size=[26 if i == active else 18 for i in range(n)],
                                         color=[INDIGO if i <= active else "rgba(154,149,138,.35)" for i in range(n)],
                                         line=dict(color=INDIGO, width=2)),
                             text=[s["title"] for s in steps], hovertemplate="%{text}<extra></extra>"))
    for i, s in enumerate(steps):
        fig.add_annotation(x=i, y=-0.5 if i % 2 else 0.5, text=f"<b>{i + 1}</b> {s['title']}", showarrow=False,
                           font=dict(size=11, color=INDIGO if i == active else None), textangle=0)
    fig.update_xaxes(visible=False, range=[-0.6, n - 0.4])
    fig.update_yaxes(visible=False, range=[-0.9, 0.9])
    return _layout(fig, 170, margin=dict(l=10, r=10, t=10, b=10))
