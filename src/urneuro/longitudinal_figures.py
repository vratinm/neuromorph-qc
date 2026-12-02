"""Publication figures for longitudinal thickness change and its relation to baseline electrophysiology.

Every function returns a :class:`FigureBundle`: a matplotlib figure, the exact data it plots and the settings that
produced it. :func:`export` writes SVG, PDF and 300 dpi PNG plus ``<name>_data.csv`` and ``<name>_settings.json``.
The same figure object is shown in the app, so what is exported is what was looked at.

Conventions (from the Urneuro style): black text (#0b0d10), navy (#1e3a5f) as the analytic accent, pine green
(#2d6a4f) as the secondary colour, white background, no gradients or shadows. Signed change uses ColorBrewer
RdBu reversed (colour-blind safe, perceptually ordered, centred at 0; blue = thinning), always with symmetric
limits. Thickness itself uses viridis, as on the Cortical Thickness page. Every panel states units, interval and
n. Figures built from SYNTHETIC inputs carry a watermark and a title prefix; each figure carries its analysis
label (EXPLORATORY / PRESPECIFIED).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from .config import PROJECT_ROOT  # noqa: E402
from .longitudinal_stats import (CATEGORY_ORDER, MEASURES, SYNTHETIC_LABEL, StatResult,  # noqa: E402
                                 results_frame)

INK, NAVY, GREEN, NAVY2, LINE = "#0b0d10", "#1e3a5f", "#2d6a4f", "#8aa3c4", "#d5d9df"
DIVERGING, SEQUENTIAL = "RdBu_r", "viridis"
CAT_STYLE = {"soz": dict(color=NAVY, marker="s", label="SOZ"),
             "irritative": dict(color=GREEN, marker="^", label="irritative (spiking, non-SOZ)"),
             "non_spiking": dict(color=NAVY2, marker="o", label="non-spiking"),
             "unlabelled": dict(color="#ffffff", marker="o", label="unlabelled")}
PNG_DPI = 300


@dataclass
class FigureBundle:
    name: str
    fig: Any
    data: pd.DataFrame
    settings: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- styling

def _font() -> str:
    f = PROJECT_ROOT / "static" / "fonts" / "Lexend-wght.ttf"
    try:
        if f.exists():
            font_manager.fontManager.addfont(str(f))
            return font_manager.FontProperties(fname=str(f)).get_name()
    except Exception:   # a font problem must never stop a figure
        pass
    return "DejaVu Sans"


_RC = {"font.size": 8.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
       "text.color": INK, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
       "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
       "svg.fonttype": "path", "pdf.fonttype": 42, "legend.frameon": False}


def _new(figsize: tuple[float, float], **kw):
    plt.rcParams.update({**_RC, "font.family": _font()})
    return plt.subplots(figsize=figsize, **kw)


def _finish(fig, title: str, subtitle: str, synthetic: bool, label: str, footer: str = "") -> None:
    """Title block (wrapped to the figure width), footer with the analysis label, watermark, then layout."""
    import textwrap
    w_in, h_in = fig.get_figwidth(), fig.get_figheight()

    def wrap(text: str, pt: float) -> str:
        return "\n".join(textwrap.fill(p, max(30, int(w_in * 72 / (pt * 0.56)))) for p in text.split("\n"))
    top = wrap((f"{SYNTHETIC_LABEL}\n" if synthetic else "") + title, 10.5)
    sub = wrap(subtitle, 7.5) if subtitle else ""
    foot = wrap(f"{label} analysis. {footer}".strip(), 6.8)
    lh = lambda txt, pt: (txt.count("\n") + 1) * pt * 1.3 / 72 if txt else 0.0   # noqa: E731 (inches)
    y = 1 - 0.08 / h_in
    fig.text(0.01, y, top, fontsize=10.5, ha="left", va="top", color=INK)
    y -= (lh(top, 10.5) + 0.05) / h_in
    if sub:
        fig.text(0.01, y, sub, fontsize=7.5, ha="left", va="top", color=INK)
        y -= (lh(sub, 7.5) + 0.05) / h_in
    fig.text(0.01, 0.01, foot, fontsize=6.8, ha="left", va="bottom", color=INK)
    if synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC — not research data", fontsize=30, color=NAVY, alpha=0.10, ha="center",
                 va="center", rotation=28, transform=fig.transFigure, zorder=100)
    bottom = (lh(foot, 6.8) + 0.12) / h_in
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.tight_layout(rect=(0, min(bottom, 0.3), 1, max(y - 0.02, 0.5)))


def _interval_text(change: pd.DataFrame) -> str:
    if change.empty or "interval_years" not in change:
        return ""
    iv = change.drop_duplicates("subject")["interval_years"]
    return f"interval {iv.median():.2f} y (median; range {iv.min():.2f}–{iv.max():.2f})"


def _sym(values: Any, q: float = 0.98) -> float:
    v = np.abs(np.asarray(values, float))
    v = v[np.isfinite(v)]
    return float(np.quantile(v, q)) if len(v) and np.quantile(v, q) > 0 else 1.0


def _noun(settings: dict | None, plural: bool = True) -> str:
    """'patients' by default; settings['unit_noun'] (e.g. 'subject') for cohorts that are not patients."""
    n = (settings or {}).get("unit_noun", "patient")
    return n + "s" if plural else n


def _foot(settings: dict | None, text: str = "") -> str:
    """Footer text plus settings['caveat'] (shown on the figure, not only in the settings JSON)."""
    cav = (settings or {}).get("caveat", "")
    return " ".join(x for x in (text, f"Caveat: {cav}" if cav else "") if x)


def _groups(settings: dict | None) -> dict[str, str]:
    return dict((settings or {}).get("groups") or {})


GROUP_COLOURS = (NAVY, GREEN, "#7a5c99", "#b5651d")


def _region_title(region: str) -> str:
    h, _, r = str(region).partition(".")
    side = {"lh": "left hemisphere", "rh": "right hemisphere"}.get(h, h)
    return f"{side} mean thickness" if r == "__hemisphere_mean__" else str(region)


# ---------------------------------------------------------------------------------- regional change figures

def heatmap_change(change: pd.DataFrame, measure: str = "annualized", synthetic: bool = False,
                   label: str = "EXPLORATORY", settings: dict | None = None) -> FigureBundle:
    """Patient × region heatmap of change; missing cells hatched (never filled); colour scale symmetric about 0."""
    col, units = MEASURES[measure]
    d = change.assign(unit=change["hemisphere"] + "." + change["region"])
    order = d.groupby("unit")[col].mean().sort_values().index.tolist()
    m = d.pivot(index="subject", columns="unit", values=col).reindex(columns=order)
    grp = _groups(settings)
    if grp:
        m = m.loc[sorted(m.index, key=lambda s: (grp.get(s, "~"), s))]
    lim = _sym(m.to_numpy())
    fig, ax = _new((max(5.5, 0.32 * m.shape[1] + 2.5), max(3.0, 0.28 * m.shape[0] + 2.2)))
    ax.add_patch(plt.Rectangle((-0.5, -0.5), m.shape[1], m.shape[0], fill=False, hatch="////", edgecolor=LINE,
                               lw=0, zorder=0))
    im = ax.imshow(np.ma.masked_invalid(m.to_numpy(float)), cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto",
                   interpolation="nearest", zorder=1)
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(m.shape[0]), [f"{s} ({grp[s]})" if s in grp else s for s in m.index], fontsize=7)
    if grp:
        rows = [grp.get(s) for s in m.index]
        for i in range(1, len(rows)):
            if rows[i] != rows[i - 1]:
                ax.axhline(i - 0.5, color=INK, lw=1.2)
    ax.set_xlabel("hemisphere.region (ordered by cohort mean change)")
    ax.set_ylabel(_noun(settings, False))
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label(f"{measure} change ({units}); scale ±{lim:.3g}, centred at 0")
    _finish(fig, f"Thickness change by {_noun(settings, False)} and region ({measure})",
            f"{m.shape[0]} {_noun(settings)} × {m.shape[1]} hemisphere-regions; {_interval_text(change)}; "
            f"hatched = not measured at both time points (not filled). Blue = thinning.", synthetic, label,
            _foot(settings, "FreeSurfer longitudinal stream, aparc ThickAvg."))
    return FigureBundle("heatmap_change", fig, m.reset_index(), {**(settings or {}), "measure": measure,
                                                                  "colour_limit": lim, "colormap": DIVERGING})


def forest_regional(results: list[StatResult], synthetic: bool = False, label: str = "EXPLORATORY",
                    settings: dict | None = None, title: str = "Regional thickness change",
                    top_n: int | None = None) -> FigureBundle:
    """Ranked estimates with CIs. Filled marker = survives the stated correction; open = does not; × = not tested.

    ``top_n`` shows only the n regions with the largest |estimate| (for slides); the subtitle says how many of how
    many are shown, and correction is still across all tested regions.
    """
    df = results_frame(results)
    df = df[np.isfinite(df["estimate"].astype(float))]
    n_all = len(df)
    if top_n and len(df) > top_n:
        df = df.loc[df["estimate"].astype(float).abs().sort_values(ascending=False).index[:top_n]]
    df = df.sort_values("estimate")
    fig, ax = _new((6.4, max(2.6, 0.22 * len(df) + 1.8)))
    y = np.arange(len(df))
    for i, (_, r) in enumerate(df.iterrows()):
        if np.isfinite(r["ci_low"]):
            ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=NAVY, lw=1.1)
        surv = r["survives_correction"]
        if surv is None or (isinstance(surv, float) and np.isnan(surv)):
            ax.plot(r["estimate"], i, marker="x", color=INK, ms=5)
        else:
            ax.plot(r["estimate"], i, marker="o", ms=5, color=NAVY, mfc=NAVY if surv else "white")
        ax.text(1.01, i, f"n={r['n_patients']}", transform=ax.get_yaxis_transform(), fontsize=6.5, va="center")
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(y, df["region"], fontsize=7)
    units = df["estimate_units"].iloc[0] if len(df) else ""
    ax.set_xlabel(f"mean change ({units}) with {int(df['ci_level'].iloc[0] * 100) if len(df) else 95}% CI")
    corr = df["correction"].iloc[0] if len(df) else "none"
    cim = df["ci_method"].iloc[0] if len(df) else ""
    shown = (f"Showing the {len(df)} of {n_all} regions with the largest |change|; correction across all {n_all}. "
             if len(df) < n_all else "")
    sub = (f"{shown}{df['n_patients'].max() if len(df) else 0} {_noun(settings)}; one value per "
           f"{_noun(settings, False)} per region; CI: {cim}. "
           f"Filled = adjusted p < {df['alpha'].iloc[0] if len(df) else 0.05} ({corr}); open = not; × = not tested.")
    _finish(fig, title, sub, synthetic, label,
            _foot(settings, f"{_noun(settings).capitalize()} are the independent units."))
    return FigureBundle("forest_regional" if len(df) == n_all else f"forest_regional_top{len(df)}", fig, df,
                        {**(settings or {}), "top_n": top_n, "n_regions_total": n_all})


def change_distribution(change: pd.DataFrame, measure: str = "annualized", synthetic: bool = False,
                        label: str = "EXPLORATORY", settings: dict | None = None) -> FigureBundle:
    col, units = MEASURES[measure]
    fig, ax = _new((5.6, 3.4))
    vals = change[col].to_numpy(float)
    bins = np.histogram_bin_edges(vals[np.isfinite(vals)], bins="fd") if np.isfinite(vals).sum() > 1 else 10
    for h, c in (("lh", NAVY), ("rh", GREEN)):
        v = change.loc[change["hemisphere"] == h, col].dropna()
        if len(v):
            ax.hist(v, bins=bins, histtype="step", lw=1.4, color=c, label=f"{h} (n={len(v)}, median {v.median():+.4f})")
            ax.axvline(v.median(), color=c, lw=0.9, ls="--")
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_xlabel(f"{measure} change ({units}), one value per {_noun(settings, False)}-region")
    ax.set_ylabel(f"{_noun(settings, False)}-regions")
    ax.legend(fontsize=7)
    _finish(fig, f"Distribution of regional change ({measure})",
            f"{change['subject'].nunique()} {_noun(settings)}, {len(change)} {_noun(settings, False)}-regions (not "
            f"independent: regions are nested in {_noun(settings)}); {_interval_text(change)}.", synthetic, label,
            _foot(settings))
    return FigureBundle("change_distribution", fig, change[["subject", "hemisphere", "region", col]],
                        {**(settings or {}), "measure": measure})


def trajectories(result: StatResult, synthetic: bool = False, label: str = "EXPLORATORY",
                 settings: dict | None = None) -> FigureBundle:
    """Individual trajectories (thin) and the mixed-model cohort line with its 95% CI band."""
    fig, ax = _new((5.6, 3.6))
    d = result.extra.get("data", pd.DataFrame())
    grp = _groups(settings)
    gcol = {g: GROUP_COLOURS[i % len(GROUP_COLOURS)] for i, g in enumerate(sorted(set(grp.values())))}
    seen = set()
    for s, g in d.groupby("subject"):
        g = g.sort_values("years")
        gname = grp.get(s)
        lab = f"{gname} (n={sum(1 for v in grp.values() if v == gname)})" if gname and gname not in seen else None
        seen.add(gname)
        ax.plot(g["years"], g["mean_thickness_mm"], color=gcol.get(gname, NAVY2), lw=0.8, marker="o", ms=2.5,
                alpha=0.75 if gname else 1, label=lab)
    band = pd.DataFrame()
    if result.estimated:
        t = np.linspace(0, result.extra["years_max"], 50)
        X = np.c_[np.ones_like(t), t]
        C = np.asarray(result.extra["cov"])
        mu = result.extra["intercept"] + result.extra["slope"] * t
        se = np.sqrt(np.einsum("ij,jk,ik->i", X, C, X))
        z = 1.959963984540054
        ax.fill_between(t, mu - z * se, mu + z * se, color=INK if grp else NAVY, alpha=0.12, lw=0)
        ax.plot(t, mu, color=INK if grp else NAVY, lw=2, label="all (mixed model, 95% CI)" if grp else None)
        band = pd.DataFrame({"years": t, "fitted_mm": mu, "ci_low": mu - z * se, "ci_high": mu + z * se})
    nominal = (settings or {}).get("dates_nominal")
    ax.set_xlabel(f"years since the {_noun(settings, False)}'s baseline "
                  f"({'NOMINAL dates: the dataset gives none' if nominal else 'actual scan dates'})")
    ax.set_ylabel("ThickAvg (mm)")
    if grp:
        ax.legend(fontsize=7, loc="best")
    est = (f"slope {result.estimate:+.4f} mm/year (95% CI {result.ci_low:+.4f} to {result.ci_high:+.4f})"
           if result.estimated else "slope not estimated: " + "; ".join(result.warnings))
    _finish(fig, f"Thickness trajectories, {_region_title(result.region)}",
            f"{result.n_patients} {_noun(settings)}, {result.n_sessions} sessions. "
            f"{result.model.replace('patient', _noun(settings, False))}. {est}. Line and band: "
            "cohort fixed effect (centred covariates).", synthetic, label, _foot(settings))
    data = d.assign(kind="observed")
    if len(band):
        data = pd.concat([data, band.assign(kind="model")], ignore_index=True)
    return FigureBundle("trajectories", fig, data, {**(settings or {}), "region": result.region})


# --------------------------------------------------------------------------------------- surface figures

def region_values_to_vertices(labels: np.ndarray, names: list[str], values: dict[str, float]) -> np.ndarray:
    """Per-vertex value from per-region values (NaN where a region has no value). Display only."""
    lut = np.array([values.get(n, np.nan) for n in names] + [np.nan])
    return lut[np.where(labels >= 0, labels, len(names))]


VIEWS = {"lh": {"lateral": (0, 180), "medial": (0, 0), "dorsal": (90, -90), "ventral": (-90, -90)},
         "rh": {"lateral": (0, 0), "medial": (0, 180), "dorsal": (90, -90), "ventral": (-90, -90)}}


def _view_dir(elev: float, azim: float) -> np.ndarray:
    e, a = np.radians(elev), np.radians(azim)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def _draw_surface(ax, V, F, vals, cmap, vmin, vmax, elev, azim):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    vf = vals[F]
    cnt = np.isfinite(vf).sum(axis=1)
    fv = np.where(cnt > 0, np.nansum(np.where(np.isfinite(vf), vf, 0.0), axis=1) / np.maximum(cnt, 1), np.nan)
    cm = plt.get_cmap(cmap)
    rgba = cm(mcolors.Normalize(vmin, vmax, clip=True)(np.nan_to_num(fv, nan=vmin)))
    rgba[~np.isfinite(fv)] = mcolors.to_rgba("#e9ebee")
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    shade = 0.75 + 0.25 * np.abs(n @ _view_dir(elev, azim))          # mild Lambert shading, no gradients
    rgba[:, :3] *= shade[:, None]
    ax.add_collection3d(Poly3DCollection(V[F], facecolors=rgba, edgecolor="none"))
    mid, rng = V.mean(0), (V.max(0) - V.min(0)).max() / 2
    for setlim, k in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
        setlim(mid[k] - rng, mid[k] + rng)
    ax.set_box_aspect((1, 1, 1), zoom=1.35)
    ax.view_init(elev, azim)
    ax.set_axis_off()


def surface_maps(V: np.ndarray, F: np.ndarray, labels: np.ndarray, names: list[str], hemi: str,
                 baseline: dict[str, float], followup: dict[str, float], difference: dict[str, float],
                 surface_name: str, n_patients: int, interval: str, diff_units: str = "mm/year",
                 contacts: pd.DataFrame | None = None, cell_mm: float = 2.0, synthetic: bool = False,
                 label: str = "EXPLORATORY", settings: dict | None = None) -> FigureBundle:
    """Baseline / follow-up / difference maps in four views (lateral, medial, dorsal, ventral).

    Baseline and follow-up share one sequential colour scale; difference uses a symmetric diverging scale. All
    panels use the same cameras. Regional values are painted on ``surface_name`` (display only: a region's value
    fills the region). ``contacts`` (x/y/z_native, category) are drawn on the difference row only where they lie
    on the side facing the camera; they must be in the same space as V.
    """
    from .figure_qc.visualization import decimate_cluster_values
    rows = [("baseline", baseline), ("follow-up", followup), ("difference", difference)]
    vv = {k: region_values_to_vertices(labels, names, v) for k, v in rows}
    seq = np.concatenate([vv["baseline"], vv["follow-up"]])
    seq = seq[np.isfinite(seq)]
    s_lo, s_hi = (float(np.min(seq)), float(np.max(seq))) if len(seq) else (0.0, 1.0)
    lim = _sym(vv["difference"], 1.0)
    plt.rcParams.update({**_RC, "font.family": _font()})
    fig = plt.figure(figsize=(9.2, 7.4))
    views = VIEWS[hemi]
    gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, 0.08])
    for i, (k, _) in enumerate(rows):
        valid = np.isfinite(vv[k])
        Vc, Fc, cv = decimate_cluster_values(V, F, np.nan_to_num(vv[k]), valid, cell_mm)
        cmap, lo, hi = (DIVERGING, -lim, lim) if k == "difference" else (SEQUENTIAL, s_lo, s_hi)
        for j, (vname, (el, az)) in enumerate(views.items()):
            ax = fig.add_subplot(gs[i, j], projection="3d")
            _draw_surface(ax, Vc, Fc, cv, cmap, lo, hi, el, az)
            if i == 0:
                ax.set_title(vname, fontsize=8)
            if k == "difference" and contacts is not None and len(contacts):
                P = contacts[["x_native", "y_native", "z_native"]].to_numpy(float)
                facing = (P - V.mean(0)) @ _view_dir(el, az) > 0
                for cat, st in CAT_STYLE.items():
                    sel = facing & (contacts["category"].to_numpy() == cat)
                    if sel.any():
                        ax.scatter(*P[sel].T, marker=st["marker"], s=14, c=st["color"], edgecolors=INK,
                                   linewidths=0.5, depthshade=False)
        cax = fig.add_subplot(gs[i, 4])
        sm = plt.cm.ScalarMappable(norm=mcolors.Normalize(lo, hi), cmap=cmap)
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label(f"{k} ThickAvg (mm)" if k != "difference" else f"change ({diff_units}), ±{lim:.3g}", fontsize=7)
        cb.ax.tick_params(labelsize=6.5)
    if contacts is not None and len(contacts):
        hs = [plt.Line2D([], [], ls="", marker=st["marker"], mfc=st["color"], mec=INK, label=st["label"])
              for c, st in CAT_STYLE.items() if (contacts["category"] == c).any()]
        fig.legend(handles=hs, loc="lower right", fontsize=7, ncol=len(hs))
    _finish(fig, f"Cohort regional thickness, {hemi}: baseline, follow-up and change",
            f"{n_patients} {_noun(settings)}; {interval}. Regional cohort means painted on {surface_name} (display "
            "only; grey = no value). Baseline and follow-up share one scale; change uses a symmetric scale centred "
            "at 0.", synthetic, label, _foot(settings, "Identical cameras for every row."))
    data = pd.DataFrame({"region": sorted(set(baseline) | set(followup) | set(difference))})
    for k, v in rows:
        data[k] = data["region"].map(v)
    return FigureBundle(f"surface_maps_{hemi}", fig, data,
                        {**(settings or {}), "hemisphere": hemi, "surface": surface_name, "colour_limit_change": lim,
                         "thickness_range": [s_lo, s_hi], "views": views})


def surface_plotly(V: np.ndarray, F: np.ndarray, labels: np.ndarray, names: list[str], values: dict[str, float],
                   hemi: str, view: str = "lateral", diverging: bool = True, vmin: float | None = None,
                   vmax: float | None = None, units: str = "mm/year", contacts: pd.DataFrame | None = None,
                   cell_mm: float = 2.0, title: str = ""):
    """Interactive version of one surface panel, built with the same display helpers as the thickness page."""
    import plotly.graph_objects as go

    from .figure_qc.visualization import (cluster_index, cluster_majority_label, compact_faces,
                                          decimate_cluster_values, plotly_colorscale)
    vals = region_values_to_vertices(labels, names, values)
    valid = np.isfinite(vals)
    Vc, Fc, cv = decimate_cluster_values(V, F, np.nan_to_num(vals), valid, cell_mm)
    lab = cluster_majority_label(cluster_index(V, cell_mm), labels)
    nm = np.array(list(names) + ["unlabelled"], dtype=object)[np.where(lab >= 0, lab, len(names))]
    used, f = compact_faces(Fc)
    if diverging:
        lim = _sym(cv, 1.0)
        vmin, vmax, cs = -lim, lim, plotly_colorscale(DIVERGING)
    else:
        cs = plotly_colorscale(SEQUENTIAL)
        vmin = np.nanmin(cv) if vmin is None else vmin
        vmax = np.nanmax(cv) if vmax is None else vmax
    hover = [f"{n}<br>{v:+.4f} {units}" if np.isfinite(v) else f"{n}<br>no value" for n, v in zip(nm[used], cv[used])]
    traces = [go.Mesh3d(x=Vc[used, 0], y=Vc[used, 1], z=Vc[used, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                        intensity=np.nan_to_num(cv[used], nan=vmin), cmin=vmin, cmax=vmax, colorscale=cs,
                        colorbar=dict(title=units), text=hover, hovertemplate="%{text}<extra></extra>",
                        lighting=dict(ambient=0.75, diffuse=0.35, specular=0.0))]
    if contacts is not None and len(contacts):
        for cat, st in CAT_STYLE.items():
            c = contacts[contacts["category"] == cat]
            if len(c):
                sym = {"s": "square", "^": "diamond", "o": "circle"}[st["marker"]]
                traces.append(go.Scatter3d(x=c["x_native"], y=c["y_native"], z=c["z_native"], mode="markers",
                                           name=st["label"], marker=dict(size=5, color=st["color"], symbol=sym,
                                                                         line=dict(color=INK, width=1)),
                                           text=c["contact_id"], hovertemplate="%{text}<extra>" + st["label"] +
                                           "</extra>"))
    el, az = VIEWS[hemi][view]
    eye = 1.8 * _view_dir(el, az)
    fig = go.Figure(traces)
    fig.update_layout(title=title, height=520, margin=dict(l=0, r=0, t=40, b=0), paper_bgcolor="white",
                      scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
                                 camera=dict(eye=dict(x=eye[0], y=eye[1], z=eye[2] + 1e-3),
                                             up=dict(x=0, y=1, z=0) if abs(el) == 90 else dict(x=0, y=0, z=1))))
    return fig


# ------------------------------------------------------------------------------ electrophysiology figures

def change_vs_spikes_figure(results: dict[str, StatResult], measure: str = "annualized", synthetic: bool = False,
                            label: str = "EXPLORATORY", settings: dict | None = None) -> FigureBundle:
    """(a) Within-patient view: change deviation vs spike-rate deviation from each patient's own mean, with the
    fitted within-patient slope; (b) within vs between coefficients with CIs."""
    col, units = MEASURES[measure]
    w, b = results["within"], results["between"]
    fig, (a1, a2) = _new((8.4, 3.6), ncols=2, gridspec_kw={"width_ratios": [1.6, 1]})
    d = w.extra.get("data", pd.DataFrame())
    if len(d):
        dy = d[col] - d.groupby("subject")[col].transform("mean")
        for cat, st in CAT_STYLE.items():
            s = d["category"] == cat
            if s.any():
                a1.scatter(d.loc[s, "x_within"], dy[s], marker=st["marker"], s=18, c=st["color"], edgecolors=INK,
                           linewidths=0.4, label=st["label"])
        if w.estimated:
            xs = np.linspace(d["x_within"].min(), d["x_within"].max(), 20)
            a1.plot(xs, w.estimate * xs, color=NAVY, lw=1.6)
        a1.axhline(0, color=INK, lw=0.5)
        a1.axvline(0, color=INK, lw=0.5)
        a1.legend(fontsize=6.5, loc="best")
    a1.set_xlabel(f"{w.iv.split(',')[0]} minus patient mean")
    a1.set_ylabel(f"change − patient mean ({units})")
    a1.set_title("a  within-patient association", loc="left", fontsize=8.5)
    for i, r in enumerate((w, b)):
        if r.estimated:
            a2.plot([r.ci_low, r.ci_high], [i, i], color=NAVY, lw=1.2)
            a2.plot(r.estimate, i, "o", color=NAVY, mfc=NAVY if r.ci_excludes_zero else "white")
    a2.axvline(0, color=INK, lw=0.7)
    a2.set_yticks([0, 1], ["within-patient", "between-patient"])
    a2.set_ylim(-0.7, 1.7)
    a2.set_xlabel(f"slope ({w.estimate_units})")
    a2.set_title("b  coefficients, 95% CI (Wald)", loc="left", fontsize=8.5)
    _finish(fig, "Thickness change vs baseline interictal spike rate",
            f"{w.n_patients} patients, {w.n_observations} patient-regions, {w.n_contacts or 0} contacts. {w.model}. "
            "Spike rate measured once at baseline: an association with later change, not longitudinal "
            "electrophysiology.", synthetic, label,
            "Panel a removes each patient's mean so between-patient differences do not drive the slope.")
    data = d[["subject", "hemisphere", "region", "category", "spike_rate", "x_within", "x_between", col]] \
        if len(d) else pd.DataFrame()
    return FigureBundle("change_vs_spikes", fig, data, {**(settings or {}), "measure": measure,
                                                        "within": w.to_dict(), "between": b.to_dict()})


def category_figure(results: list[StatResult], measure: str = "annualized", synthetic: bool = False,
                    label: str = "EXPLORATORY", settings: dict | None = None) -> FigureBundle:
    """(a) Patient-paired category means; (b) mixed-model contrasts vs the reference category with CIs."""
    col, units = MEASURES[measure]
    fig, (a1, a2) = _new((8.4, 3.6), ncols=2, gridspec_kw={"width_ratios": [1.4, 1]})
    d = next((r.extra["data"] for r in results if "data" in r.extra), pd.DataFrame())
    means = pd.DataFrame()
    if len(d):
        cats = [c for c in CATEGORY_ORDER if c in set(d["category"].astype(str))]
        means = d.groupby(["subject", "category"], observed=True)[col].mean().unstack().reindex(columns=cats)
        for _, row in means.iterrows():
            xs = [i for i, c in enumerate(cats) if np.isfinite(row[c])]
            a1.plot(xs, [row[cats[i]] for i in xs], color=NAVY2, lw=0.7, marker="o", ms=3)
        for i, c in enumerate(cats):
            v = means[c].dropna()
            a1.plot([i - 0.18, i + 0.18], [v.mean()] * 2, color=CAT_STYLE[c]["color"] if c != "unlabelled" else INK,
                    lw=2.4)
            a1.text(i, a1.get_ylim()[0], f"n={len(v)}", ha="center", va="bottom", fontsize=6.5)
        a1.set_xticks(range(len(cats)), [CAT_STYLE[c]["label"] for c in cats], fontsize=7)
        a1.axhline(0, color=INK, lw=0.5)
    a1.set_ylabel(f"patient mean {measure} change ({units})")
    a1.set_title("a  per-patient category means (lines join one patient)", loc="left", fontsize=8.5)
    est = [r for r in results if r.estimated]
    for i, r in enumerate(est):
        a2.plot([r.ci_low, r.ci_high], [i, i], color=NAVY, lw=1.2)
        a2.plot(r.estimate, i, "o", color=NAVY, mfc=NAVY if r.survives_correction else "white")
    a2.axvline(0, color=INK, lw=0.7)
    a2.set_yticks(range(len(est)), [r.iv for r in est], fontsize=7)
    a2.set_xlabel(f"difference in change ({units}), 95% CI")
    corr = results[0].correction if results else "none"
    a2.set_title(f"b  contrasts (filled: {corr}-adjusted p < 0.05)", loc="left", fontsize=8.5)
    r0 = results[0] if results else None
    _finish(fig, "Thickness change by electrophysiological category",
            (f"{r0.n_patients} patients, {r0.n_observations} patient-regions. {r0.model}." if r0 else "") +
            " Categories from baseline electrophysiology.", synthetic, label,
            "'Unlabelled' (clinical labels only) is not the same as uninvolved.")
    return FigureBundle("category_comparison", fig, means.reset_index() if len(means) else pd.DataFrame(),
                        {**(settings or {}), "contrasts": [r.to_dict() for r in results]})


def robustness_figure(table: pd.DataFrame, title: str, units: str, synthetic: bool = False,
                      label: str = "EXPLORATORY", settings: dict | None = None) -> FigureBundle:
    """One estimate under every perturbation (main first, then QC/outliers/assignment, then leave-one-out)."""
    t = table.reset_index(drop=True)
    fig, ax = _new((6.4, max(3.0, 0.2 * len(t) + 1.8)))
    for i, r in t.iterrows():
        y = len(t) - 1 - i
        main = r["kind"] == "main"
        c = NAVY if r["kind"] != "leave-one-patient-out" else NAVY2
        if np.isfinite(r["ci_low"]):
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=c, lw=1.6 if main else 1)
        if np.isfinite(r["estimate"]):
            ax.plot(r["estimate"], y, marker="D" if main else "o", color=c, ms=5 if main else 3.5)
        else:
            ax.text(0, y, "not estimated", fontsize=6.5, va="center")
    ax.axvline(0, color=INK, lw=0.7)
    main_est = t.loc[t["kind"] == "main", "estimate"]
    if len(main_est) and np.isfinite(main_est.iloc[0]):
        ax.axvline(main_est.iloc[0], color=NAVY, lw=0.6, ls="--")
    ax.set_yticks(range(len(t)), t["variant"][::-1], fontsize=6.5)
    ax.set_xlabel(f"estimate ({units}), 95% CI")
    lo = t.loc[t["kind"] == "leave-one-patient-out", "estimate"]
    flips = int((np.sign(lo) != np.sign(main_est.iloc[0])).sum()) if len(lo) and len(main_est) else 0
    _finish(fig, title, f"Leave-one-patient-out range {lo.min():+.4g} to {lo.max():+.4g} ({flips} sign change(s)). "
            "Descriptive: these refits are not additional tests." if len(lo) else "", synthetic, label)
    return FigureBundle("robustness", fig, t, {**(settings or {})})


# -------------------------------------------------------------------------------------------------- export

def export(bundle: FigureBundle, out_dir: str | Path) -> list[Path]:
    """Write SVG, PDF and 300 dpi PNG, the plotted data (CSV) and the settings (JSON)."""
    from .provenance import git_commit, now_iso, package_versions
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("svg", "pdf", "png"):
        p = out / f"{bundle.name}.{ext}"
        bundle.fig.savefig(p, dpi=PNG_DPI if ext == "png" else None, bbox_inches="tight")
        paths.append(p)
    p = out / f"{bundle.name}_data.csv"
    bundle.data.to_csv(p, index=False)
    paths.append(p)
    meta = {"figure": bundle.name, "generated_at": now_iso(), "png_dpi": PNG_DPI, "settings": bundle.settings,
            "files": [x.name for x in paths], "git_commit": git_commit(PROJECT_ROOT), "packages": package_versions()}
    p = out / f"{bundle.name}_settings.json"
    from .exports import write_json
    write_json(meta, p)
    paths.append(p)
    return paths
