"""Publication figures for thickness vs interictal spiking (matplotlib, same styling as the longitudinal figures).

Three figures, each a :class:`SFBundle` (figure, plotted data, settings and a statistics table):

* :func:`thickness_vs_spikes` (registry rank 1): a within-patient scatter, b per-patient forest plot with the
  pooled estimate, c three ways to estimate it (and the count model), d sensitivity to the thickness measure.
* :func:`methods_qc` (rank 3): sample accounting, distances, disc coverage, thickness before/after QC, geodesic vs
  Euclidean sampling, radius sensitivity, localization accuracy and spike-detector validation (empty states where
  the data do not exist yet).
* :func:`overview` (rank 2): one patient, one camera: A surface and contacts, B thickness map, C spike burden,
  D clinical class, E thickness vs spike rate.

Palette: indigo and neutral grey. Clinical classes also differ by marker shape, so they stay apart in greyscale and
for colour-blind readers. Patients are shown as "Patient 1..n" by default. Every caption gives the number of
patients and contacts, what the figure shows and what it cannot establish (from the registry). Figures built from
SYNTHETIC inputs carry a watermark and a title prefix. :func:`export` writes SVG, PDF, 600 dpi PNG, the plotted
data, the statistics and the settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .. import longitudinal_figures as lf  # noqa: E402
from .inputs import CLASS_LABEL, CLASS_ORDER, THICKNESS_VARIANTS, spike_summary  # noqa: E402
from .registry import BY_KEY  # noqa: E402

INK = lf.INK
INDIGO, INDIGO_LIGHT = "#2b2a77", "#6f73e6"
GREY, GREY_DARK, GREY_LIGHT = "#a2a6ad", "#5f6670", "#e3e5e9"
CLASS_STYLE = {"onset": dict(color=INDIGO, marker="s", facecolor=INDIGO),
               "propagation": dict(color=INDIGO_LIGHT, marker="^", facecolor=INDIGO_LIGHT),
               "non_involved": dict(color=GREY, marker="o", facecolor=GREY),
               "not_labelled": dict(color=GREY, marker="o", facecolor="none")}
SEQ = mcolors.LinearSegmentedColormap.from_list("grey_indigo", ["#eceef3", "#a9abe9", INDIGO])
PNG_DPI = 600
LABEL = "EXPLORATORY"
MISSING_ORDER = [("", "kept (thickness measured)"), ("too_far_from_cortex", "too far from cortex"),
                 ("deep_or_white_matter", "deep or white matter"),
                 ("insufficient_geodesic_coverage", "disc coverage too low"),
                 ("invalid_thickness_values", "medial wall / invalid"),
                 ("coordinate_transformation_unresolved", "not localized"),
                 ("manual_exclusion", "manual exclusion"), ("missing_surface_data", "missing surface"),
                 ("other", "other")]
MISSING_COLOURS = [INDIGO, "#4a5059", "#7a8089", "#a2a6ad", "#c4c8ce", "#dde0e4", "#eef0f2", "#f6f7f8", "#ffffff"]
SHORT = {"thickness_mm": "5 mm disc, mean", "thickness_median_mm": "5 mm disc, median",
         "thickness_area_weighted_mm": "5 mm disc, area-weighted", "euclid_ball_mean_mm": "5 mm Euclidean ball",
         "nearest_vertex_thickness_mm": "nearest vertex",
         "thickness_mm|patient_only": "no region centring"}


@dataclass
class SFBundle(lf.FigureBundle):
    stats: pd.DataFrame = field(default_factory=pd.DataFrame)


# ------------------------------------------------------------------------------------------------ helpers

def patient_names(subjects: Any, anonymise: bool = True) -> dict[str, str]:
    """{subject: label}; "Patient 1..n" in sorted subject order when anonymised."""
    subs = sorted({str(s) for s in subjects})
    return {s: (f"Patient {i + 1}" if anonymise else s) for i, s in enumerate(subs)}


def caption(key: str, n_patients: int, n_contacts: int) -> tuple[str, str]:
    """(subtitle, footer) from the registry: counts and what the figure shows; what it cannot establish."""
    f = BY_KEY[key]
    sub = f"{n_patients} patient{'s' if n_patients != 1 else ''}, {n_contacts} contacts. {f.shows}"
    return sub, f"Cannot establish: {f.cannot[0].lower() + f.cannot[1:]}"


def _letter(ax, s: str) -> None:
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=11, ha="right", va="bottom",
            color=INK)


def _empty(ax, text: str, title: str = "") -> None:
    ax.set_axis_off()
    ax.add_patch(plt.Rectangle((0.02, 0.05), 0.96, 0.85, transform=ax.transAxes, fill=False, ls=(0, (3, 3)),
                               lw=0.8, edgecolor=GREY))
    if title:
        ax.text(0.5, 0.97, title, transform=ax.transAxes, ha="center", va="top", fontsize=8)
    ax.text(0.5, 0.48, text, transform=ax.transAxes, ha="center", va="center", fontsize=7, color=GREY_DARK, wrap=True)


def _title(ax, text: str) -> None:
    ax.set_title(text, fontsize=8, loc="left", color=INK)


def _fmt(v: float, nd: int = 2) -> str:
    return f"{v:.{nd}f}".replace("-", "−") if v is not None and np.isfinite(v) else "n/a"


def _ci(lo: float, hi: float, nd: int = 2) -> str:
    return f"95% CI {_fmt(lo, nd)} to {_fmt(hi, nd)}"


def _anon_text(text: str, names: dict[str, str]) -> str:
    for s, n in sorted(names.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(s, n)
    return text


# --------------------------------------------------------------------------------- rank 1: main result

def thickness_vs_spikes(res: dict[str, Any], synthetic: bool = False, anonymise: bool = True,
                        settings: dict | None = None) -> SFBundle:
    """Four panels from :func:`stats.analyse`. Patient is the unit of inference throughout."""
    d, pp = res["data"], res["per_patient"]
    names = patient_names(d["subject"] if len(d) else [], anonymise)
    n_p, n_c = res["n_patients"], res["n_contacts"]
    meas = THICKNESS_VARIANTS.get(res["measure"], res["measure"])
    fig, axes = lf._new((7.2, 7.4), nrows=2, ncols=2)
    a, b, c, s = axes.flat
    for ax, k in zip(axes.flat, "abcd"):
        _letter(ax, k)
    pooled, mixed, between, gee = res["pooled"], res["mixed"], res["between"], res["gee"]
    if n_p == 0:
        for ax in axes.flat:
            _empty(ax, "No patient has both thickness values and spike counts.")
    else:
        # a: within-patient scatter
        a.scatter(d["x_z"], d["y_z"], s=6, color=GREY, alpha=0.6, lw=0, zorder=1)
        for _, r in pp.iterrows():
            g = d[d["subject"] == r["subject"]]
            xs = np.array([g["x_z"].min(), g["x_z"].max()])
            a.plot(xs, r["r"] * xs, color=INDIGO_LIGHT, lw=0.8, alpha=0.85, zorder=2)
        xs = np.linspace(d["x_z"].min(), d["x_z"].max(), 50)
        a.fill_between(xs, pooled["ci_low"] * xs, pooled["ci_high"] * xs, color=INDIGO, alpha=0.12, lw=0, zorder=2)
        a.plot(xs, pooled["r"] * xs, color=INDIGO, lw=2, zorder=3)
        a.axhline(0, color=LINE_C, lw=0.6, zorder=0)
        a.axvline(0, color=LINE_C, lw=0.6, zorder=0)
        cen = "patient and region" if res.get("within", "patient_region") == "patient_region" else "patient"
        a.set_xlabel("thickness (SD units)")
        a.set_ylabel("log10 spike rate (SD units)")
        _title(a, f"Within each patient, centred within {cen}")
        a.legend([Line2D([], [], ls="", marker="o", ms=3.5, color=GREY), Line2D([], [], color=INDIGO_LIGHT, lw=0.8),
                  Line2D([], [], color=INDIGO, lw=2)], ["contact", "one patient's line", "pooled (95% CI band)"],
                 fontsize=6.3, loc="lower left", handlelength=1.6, frameon=True, framealpha=0.85, edgecolor="none")
        a.text(0.98, 0.98, f"pooled r = {_fmt(pooled['r'])}\n{_ci(pooled['ci_low'], pooled['ci_high'])}",
               transform=a.transAxes, ha="right", va="top", fontsize=7)
        # b: forest plot of per-patient r
        order = pp.assign(name=pp["subject"].map(names)).sort_values("name", key=lambda x: x.str.extract(
            r"(\d+)$")[0].astype(float) if anonymise else x)
        y = np.arange(len(order))[::-1] + 2
        w = 1 / (order["var_z"] + (pooled["tau2"] if np.isfinite(pooled["tau2"]) else 0))
        size = 14 + 40 * (w / w.max())
        b.hlines(y, order["ci_low"], order["ci_high"], color=INDIGO_LIGHT, lw=1.1)
        b.scatter(order["r"], y, marker="s", s=size, color=INDIGO_LIGHT, edgecolor="white", lw=0.5, zorder=3)
        for yi, (_, r) in zip(y, order.iterrows()):
            b.text(1.03, yi, f"{int(r['n_contacts'])} contacts, {int(r['n_shafts'])} shafts",
                   transform=b.get_yaxis_transform(), fontsize=6, va="center", color=GREY_DARK)
        lo, hi, m = pooled["ci_low"], pooled["ci_high"], pooled["r"]
        if np.isfinite(m):
            b.fill([lo, m, hi, m], [0.5, 0.82, 0.5, 0.18], color=INDIGO, zorder=3)
        b.axvline(0, color=INK, lw=0.7)
        b.set_yticks(list(y) + [0.5], list(order["name"]) + ["Pooled"], fontsize=7)
        b.set_xlim(-1, 1)
        b.set_ylim(-0.3, y.max() + 0.8 if len(y) else 2)
        b.set_xlabel("r with 95% CI (shaft-cluster bootstrap)")
        _title(b, "Per-patient correlation")
        b.text(1.03, 0.5, f"tau² {_fmt(pooled['tau2'], 3)}, I² {_fmt(100 * pooled['i2'], 0)}%", transform=b.get_yaxis_transform(), fontsize=6, color=GREY_DARK, va="center")
        # c: three approaches
        rows = [("Mixed model\n(slope, SD per SD)", mixed["estimate"], mixed["ci_low"], mixed["ci_high"], INDIGO,
                 f"{mixed['n_patients']} patients"),
                ("Pooled within-\npatient r", pooled["r"], pooled["ci_low"], pooled["ci_high"], INDIGO,
                 f"{pooled['n_patients']} patients"),
                ("Between-patient r\n(patient means)", between["r"], between["ci_low"], between["ci_high"], GREY_DARK,
                 f"n = {between['n_patients']} patients")]
        for i, (lab, est, l_, h_, col, note) in enumerate(rows[::-1]):
            if np.isfinite(est):
                c.plot([l_, h_], [i, i], color=col, lw=1.3)
                c.plot(est, i, marker="o", color=col, ms=5.5, mec="white", mew=0.6)
            else:
                c.text(0, i, "not estimable", fontsize=6.5, va="center", ha="center", color=GREY_DARK)
            c.text(1.03, i, note, transform=c.get_yaxis_transform(), fontsize=6, va="center", color=GREY_DARK)
        loo = res["loo"]
        if len(loo):
            c.axvspan(loo["r"].min(), loo["r"].max(), ymin=(0.7 + 2.6) / 5.2, ymax=(1.3 + 2.6) / 5.2, color=INDIGO,
                      alpha=0.12, lw=0)
        c.axvline(0, color=INK, lw=0.7)
        c.set_yticks(range(3), [r[0] for r in rows[::-1]], fontsize=6.8)
        c.set_ylim(-2.6, 2.6)
        c.set_xlim(-1, 1)
        c.set_xlabel("standardized estimate with 95% CI")
        _title(c, "Three ways to estimate it")
        loo_t = (f"\nLeave one patient out: r {_fmt(loo['r'].min())} to {_fmt(loo['r'].max())} (shaded)"
                 if len(loo) else "")
        c.text(0.02, 0.03, f"Counts (negative binomial GEE): rate ratio\n{_fmt(gee['rate_ratio'])} per SD thicker "
                           f"({_ci(gee['ci_low'], gee['ci_high'])}){loo_t}", transform=c.transAxes,
               fontsize=6.2, color=INK, va="bottom",
               bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5))
        # d: sensitivity
        sens = res["sensitivity"]
        _sensitivity_panel(s, sens, pooled)
    sub, foot = caption("thickness_vs_spikes", n_p, n_c)
    warn = sorted({w[0].upper() + w[1:] + "." for w in mixed["warnings"] + gee["warnings"] if w.startswith("only")})
    lf._finish(fig, BY_KEY["thickness_vs_spikes"].title, sub, synthetic, LABEL,
               f"{foot} Thickness is {meas}. " + " ".join(warn))
    data = d.assign(patient=d["subject"].map(names))[["patient", "contact_id", "shaft", "region", "clinical_class",
                                                       "x", "y", "x_z", "y_z"]] if len(d) else pd.DataFrame()
    stats = res["stats"].copy()
    stats["analysis"] = stats["analysis"].map(lambda t: _anon_text(t, names))
    return SFBundle("sf_thickness_vs_spikes", fig, data,
                    {**(settings or {}), "measure": res["measure"], "n_boot": res.get("n_boot"),
                     "seed": res.get("seed"), "synthetic": synthetic, "anonymised": anonymise, "png_dpi": PNG_DPI,
                     "dropped_patients": len(res.get("dropped", {}))}, stats)


LINE_C = lf.LINE


def _sensitivity_panel(ax, sens: pd.DataFrame, pooled: dict) -> None:
    if sens is None or sens.empty:
        _empty(ax, "No sensitivity analysis.")
        return
    variants = list(dict.fromkeys(sens["variant"]))
    labels = [SHORT.get(v, v.replace("thickness_r", "").replace("mm", " mm disc, mean")) for v in variants]
    labels = [lab + " (primary)" if v == "thickness_mm" else lab for lab, v in zip(labels, variants)]
    y = np.arange(len(variants))[::-1]
    for yi, v in zip(y, variants):
        sub = sens[sens["variant"] == v]
        if not np.isfinite(sub["r"].astype(float)).any():
            ax.text(0, yi, "not available", fontsize=6, ha="center", va="center", color=GREY_DARK)
            continue
        for _, r in sub.iterrows():
            if not np.isfinite(r["r"]):
                continue
            only = r["within"] == "patient" and r["scale"] == "region-relative"
            off = 0.0 if only else (0.17 if r["scale"] == "raw" else -0.17)
            col = GREY_DARK if r["scale"] == "raw" else INDIGO
            mfc = "white" if (r["scale"] == "raw" or only) else INDIGO
            ax.plot([r["ci_low"], r["ci_high"]], [yi + off] * 2, color=col, lw=1.0, ls=":" if only else "-")
            ax.plot(r["r"], yi + off, marker="D" if only else "o", ms=4.2, color=col, mfc=mfc, mew=1.0)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(y, labels, fontsize=6.8)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("pooled within-patient r with 95% CI")
    _title(ax, "Sensitivity to the thickness measure")
    ax.legend([Line2D([], [], marker="o", ls="", color=INDIGO, ms=4.5),
               Line2D([], [], marker="o", ls="", color=GREY_DARK, mfc="white", ms=4.5),
               Line2D([], [], marker="D", ls="", color=INDIGO, mfc="white", ms=4.2)],
              ["region-relative, centred within region", "raw mm, region ignored",
               "region-relative, spike rate not centred within region"], fontsize=6,
              loc="upper left", bbox_to_anchor=(-0.55, -0.24), ncol=1, handletextpad=0.3, frameon=False)


# ------------------------------------------------------------------------------ rank 3: methods and QC

def newest_validation(root: str | Path) -> Path | None:
    """Newest ``outputs/validation/placement_vs_deliverables_*.csv`` under ``root``, or None."""
    files = sorted(Path(root).glob("validation/placement_vs_deliverables_*.csv"))
    return files[-1] if files else None


def methods_qc(contacts: pd.DataFrame, radii: pd.DataFrame | None = None, validation: pd.DataFrame | None = None,
               max_dist_mid_mm: float = 4.0, min_area_coverage: float = 0.5, spike_review: pd.DataFrame | None = None,
               synthetic: bool = False, anonymise: bool = True, settings: dict | None = None) -> SFBundle:
    c = contacts.copy()
    names = patient_names(c["subject"] if len(c) else [], anonymise)
    c["patient"] = c["subject"].map(names)
    kept = c[c["eligible"] & c["thickness_mm"].notna()] if len(c) else c
    fig, axes = lf._new((7.2, 10.2), nrows=4, ncols=2)
    for ax, k in zip(axes.flat, "abcdefgh"):
        _letter(ax, k)
    A, B, C, D, E, F, G, H = axes.flat
    stats_rows: list[dict] = []
    # a: contacts kept per patient by missingness
    if len(c):
        cat = c["missingness"].fillna("").where(c["eligible"] | c["missingness"].fillna("").ne(""), "other")
        cat = cat.where(~(c["eligible"] & c["thickness_mm"].isna()), "other")
        tab = pd.crosstab(c["patient"], cat)
        known = [k for k, _ in MISSING_ORDER]
        tab = tab.reindex(columns=[k for k in known if k in tab.columns])
        pats = sorted(tab.index, key=lambda p: (int(p.split()[-1]) if anonymise else p), reverse=True)
        tab = tab.loc[pats]
        left = np.zeros(len(tab))
        for k, lab in MISSING_ORDER:
            if k not in tab:
                continue
            col = MISSING_COLOURS[known.index(k)]
            A.barh(range(len(tab)), tab[k], left=left, color=col, edgecolor="white", lw=0.6, label=lab, height=0.72)
            left += tab[k].to_numpy()
        for i, n in enumerate(left):
            A.text(n + left.max() * 0.01, i, f"{int(tab.iloc[i].get('', 0))}/{int(n)}", va="center", fontsize=6)
        A.set_yticks(range(len(tab)), tab.index, fontsize=6.8)
        A.set_xlabel("contacts")
        A.set_xlim(0, left.max() * 1.18)
        A.legend(fontsize=5.8, loc="upper left", bbox_to_anchor=(0, -0.28), ncol=2, handlelength=1, frameon=False)
        _title(A, "Contacts kept, and why the rest were not")
        for p, r in tab.iterrows():
            stats_rows.append({"panel": "a", "item": f"{p}: kept", "value": int(r.get("", 0)),
                               "n": int(r.sum()), "note": "; ".join(f"{k}={int(v)}" for k, v in r.items() if k)})
    else:
        _empty(A, "No contacts mapped yet.")
    # b: distance to mid-thickness
    dist = c["dist_mid_vertex_mm"].astype(float) if len(c) else pd.Series(dtype=float)
    if np.isfinite(dist).any():
        hi = float(np.nanpercentile(dist, 99))
        bins = np.linspace(0, max(hi, max_dist_mid_mm + 1), 30)
        B.hist([dist[c["eligible"]].dropna(), dist[~c["eligible"]].dropna()], bins=bins, stacked=True,
               color=[INDIGO, GREY], edgecolor="white", lw=0.4, label=["kept", "not kept"])
        B.axvline(max_dist_mid_mm, color=INK, lw=0.9, ls="--")
        B.text(max_dist_mid_mm, B.get_ylim()[1] * 0.95, f" limit {max_dist_mid_mm:g} mm\n (mapping.max_dist_mid_mm)",
               fontsize=6, va="top")
        B.set_xlabel("distance from contact to mid-thickness surface (mm)")
        B.set_ylabel("contacts")
        B.legend(fontsize=6.3, loc="center right")
        stats_rows.append({"panel": "b", "item": "contacts within limit", "value": int((dist <= max_dist_mid_mm).sum()),
                           "n": int(np.isfinite(dist).sum()), "note": f"limit {max_dist_mid_mm} mm"})
    else:
        _empty(B, "No distances available.")
    _title(B, "Distance to the cortex")
    # c: disc coverage
    cov = c["disc_area_coverage"].astype(float).dropna() if len(c) else pd.Series(dtype=float)
    if len(cov):
        C.hist(cov, bins=25, color=INDIGO_LIGHT, edgecolor="white", lw=0.4)
        C.axvline(min_area_coverage, color=INK, lw=0.9, ls="--")
        C.text(min_area_coverage, C.get_ylim()[1] * 0.95, f" minimum {min_area_coverage:g}·πr²", fontsize=6, va="top")
        C.set_xlabel("valid disc area / πr² (5 mm disc)")
        C.set_ylabel("contacts with a disc")
        stats_rows.append({"panel": "c", "item": "median disc area coverage", "value": float(cov.median()),
                           "n": len(cov), "note": f"below minimum: {int((cov < min_area_coverage).sum())}"})
    else:
        _empty(C, "No sampling discs yet.")
    _title(C, "Sampling coverage")
    # d: thickness before and after QC
    before = c["nearest_vertex_thickness_mm"].astype(float).dropna() if len(c) else pd.Series(dtype=float)
    after = kept["thickness_mm"].astype(float).dropna() if len(kept) else pd.Series(dtype=float)
    if len(before) or len(after):
        allv = pd.concat([before, after])
        bins = np.linspace(allv.min(), allv.max(), 28)
        for v, col, lab, lw in ((before, GREY_DARK, "before QC: nearest vertex, all contacts", 1.2),
                                (after, INDIGO, "after QC: 5 mm disc, kept contacts", 1.6)):
            if len(v):
                D.hist(v, bins=bins, histtype="step", color=col, lw=lw, label=f"{lab} (n={len(v)})")
                D.axvline(v.median(), color=col, lw=0.8, ls=":")
        D.set_xlabel("thickness (mm)")
        D.set_ylabel("contacts")
        D.legend(fontsize=6, loc="upper left", bbox_to_anchor=(0, 1.0))
        D.set_ylim(0, D.get_ylim()[1] * 1.35)
        stats_rows += [{"panel": "d", "item": "median thickness before QC (mm)", "value": float(before.median())
                        if len(before) else np.nan, "n": len(before), "note": "nearest vertex"},
                       {"panel": "d", "item": "median thickness after QC (mm)", "value": float(after.median())
                        if len(after) else np.nan, "n": len(after), "note": "5 mm geodesic disc"}]
    else:
        _empty(D, "No thickness values yet.")
    _title(D, "Thickness before and after QC")
    # e: geodesic vs Euclidean
    ge = kept[["thickness_mm", "euclid_ball_mean_mm"]].astype(float).dropna() if len(kept) else pd.DataFrame()
    if len(ge) > 2:
        E.scatter(ge["thickness_mm"], ge["euclid_ball_mean_mm"], s=6, color=INDIGO, alpha=0.5, lw=0)
        lim = [ge.min().min() - 0.1, ge.max().max() + 0.1]
        E.plot(lim, lim, color=INK, lw=0.7, ls="--")
        diff = ge["euclid_ball_mean_mm"] - ge["thickness_mm"]
        r = float(np.corrcoef(ge["thickness_mm"], ge["euclid_ball_mean_mm"])[0, 1])
        E.text(0.03, 0.97, f"r = {_fmt(r)}\nEuclidean − geodesic: {_fmt(diff.mean(), 3)} ± {_fmt(diff.std(), 3)} mm"
                           f"\nn = {len(ge)} contacts", transform=E.transAxes, fontsize=6.3, va="top")
        E.set_xlabel("5 mm geodesic disc (mm)")
        E.set_ylabel("5 mm Euclidean ball (mm)")
        stats_rows.append({"panel": "e", "item": "geodesic vs Euclidean r", "value": r, "n": len(ge),
                           "note": f"mean difference {diff.mean():.4f} mm, SD {diff.std():.4f}"})
    else:
        _empty(E, "Too few contacts with both values.")
    _title(E, "Geodesic vs Euclidean sampling")
    # f: radius sensitivity
    rc = [x for x in (radii.columns if radii is not None else []) if x.startswith("thickness_r") and x.endswith("mm")]
    if radii is not None and len(radii) and "thickness_r5mm" in rc and len(rc) > 1:
        for col, mk, face in (("thickness_r3mm", "o", "white"), ("thickness_r10mm", "o", INDIGO)):
            if col not in radii:
                continue
            q = radii[["thickness_r5mm", col]].dropna()
            F.scatter(q["thickness_r5mm"], q[col], s=7, marker=mk, facecolor=face,
                      edgecolor=GREY_DARK if face == "white" else INDIGO, lw=0.6, alpha=0.75,
                      label=f"{col[len('thickness_r'):-2]} mm (n={len(q)})")
            if len(q) > 2:
                stats_rows.append({"panel": "f", "item": f"{col} vs 5 mm r",
                                   "value": float(np.corrcoef(q.iloc[:, 0], q.iloc[:, 1])[0, 1]), "n": len(q),
                                   "note": f"mean difference {(q[col] - q['thickness_r5mm']).mean():.4f} mm"})
        v = radii[rc].to_numpy(float)
        lim = [np.nanmin(v) - 0.1, np.nanmax(v) + 0.1]
        F.plot(lim, lim, color=INK, lw=0.7, ls="--")
        F.set_xlabel("5 mm disc (mm)")
        F.set_ylabel("other radius (mm)")
        F.legend(fontsize=6.3, loc="upper left")
        _title(F, "Disc radius: 3 and 10 mm vs 5 mm")
    else:
        _empty(F, "Not computed yet. Run the radius check on the\nStructure and function page (needs the "
                  "patient's\nFreeSurfer surfaces).", "Disc radius")
    # g: localization accuracy
    if validation is not None and len(validation) and "correct_median_mm" in validation:
        v = validation.dropna(subset=["correct_median_mm"]).copy()
        vn = patient_names(v["subject"], anonymise)
        v["patient"] = v["subject"].map(vn)
        order = sorted(v["patient"].unique(), key=lambda p: (int(p.split()[-1]) if anonymise else p))
        for i, p in enumerate(order):
            q = v[v["patient"] == p]["correct_median_mm"]
            G.scatter(np.full(len(q), i) + np.linspace(-0.2, 0.2, len(q)), q, s=9, color=INDIGO, alpha=0.7, lw=0)
        G.axhline(1.0, color=INK, lw=0.8, ls="--")
        G.set_xticks(range(len(order)), order, rotation=45, ha="right", fontsize=6.5)
        G.set_ylabel("median distance per shaft (mm)")
        within = v.get("correct_within1mm")
        tot = v.get("contacts_hand")
        if within is not None and tot is not None:
            G.text(0.98, 0.97, f"{int(within.sum())}/{int(tot.sum())} contacts within 1 mm\n(automatic vs hand "
                               "placement)", transform=G.transAxes, fontsize=6.3, ha="right", va="top")
            stats_rows.append({"panel": "g", "item": "contacts within 1 mm of hand placement",
                               "value": int(within.sum()), "n": int(tot.sum()), "note": "correct line"})
        _title(G, "Localization accuracy")
    else:
        _empty(G, "No placement validation file found\n(outputs/validation/placement_vs_deliverables_*.csv;\n"
                  "made by scripts/validate_placement.py).", "Localization accuracy")
    # h: spike detector validation
    if spike_review is not None and len(spike_review) and {"n_reviewed", "n_detected", "n_agreed"} <= set(
            spike_review.columns):
        sr = spike_review
        prec = sr["n_agreed"].sum() / max(sr["n_detected"].sum(), 1)
        rec = sr["n_agreed"].sum() / max(sr["n_reviewed"].sum(), 1)
        H.bar([0, 1], [prec, rec], color=[INDIGO, INDIGO_LIGHT], width=0.55)
        H.set_xticks([0, 1], ["detections confirmed\n(precision)", "reviewed spikes found\n(sensitivity)"],
                     fontsize=6.5)
        H.set_ylim(0, 1)
        _title(H, "Spike detector validation")
        stats_rows += [{"panel": "h", "item": "precision", "value": float(prec), "n": int(sr["n_detected"].sum()),
                        "note": ""}, {"panel": "h", "item": "sensitivity", "value": float(rec),
                                      "n": int(sr["n_reviewed"].sum()), "note": ""}]
    else:
        _empty(H, "No manually reviewed spikes yet. This panel will\ncompare the detector with a reviewer's marks.",
               "Spike detector validation")
    n_p = int(c["subject"].nunique()) if len(c) else 0
    sub, foot = caption("methods_qc", n_p, len(c))
    lf._finish(fig, BY_KEY["methods_qc"].title, sub + f" {len(kept)} contacts kept with a thickness value.",
               synthetic, LABEL, foot)
    cols = ["patient", "contact_id", "shaft", "region", "eligible", "missingness", "dist_mid_vertex_mm",
            "disc_area_coverage", "nearest_vertex_thickness_mm", "thickness_mm", "euclid_ball_mean_mm"]
    data = c[[x for x in cols if x in c]] if len(c) else pd.DataFrame(columns=cols)
    st = pd.DataFrame(stats_rows, columns=["panel", "item", "value", "n", "note"])
    st["synthetic"] = synthetic
    return SFBundle("sf_methods_qc", fig, data, {**(settings or {}), "max_dist_mid_mm": max_dist_mid_mm,
                                                 "min_area_coverage": min_area_coverage, "synthetic": synthetic,
                                                 "anonymised": anonymise, "png_dpi": PNG_DPI,
                                                 "radius_check": bool(rc), "placement_validation": validation is not None
                                                 and len(validation) > 0}, st)


# -------------------------------------------------------------------------------- rank 2: overview

def _camera(points: np.ndarray, centre: np.ndarray) -> tuple[float, float]:
    v = points.mean(0) - centre if len(points) else np.array([-1.0, 0, 0])
    v = v / max(np.linalg.norm(v), 1e-9)
    return float(np.degrees(np.arcsin(np.clip(v[2], -1, 1)))), float(np.degrees(np.arctan2(v[1], v[0])))


def _surface(ax, parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]], mode: str, elev: float, azim: float,
             vmin: float = 0, vmax: float = 1) -> None:
    """Draw decimated surfaces: mode 'glass' (pale, translucent) or 'thickness' (opaque colour map)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    allV = np.vstack([p[0] for p in parts])
    view = lf._view_dir(elev, azim)
    for V, F, vals in parts:
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        shade = 0.7 + 0.3 * np.abs(n @ view)
        if mode == "glass":
            rgba = np.tile(mcolors.to_rgba("#c9ccd3", 0.10), (len(F), 1))
            rgba[:, :3] *= shade[:, None]
        else:
            fv = np.nanmean(vals[F], axis=1)
            rgba = SEQ(mcolors.Normalize(vmin, vmax, clip=True)(np.nan_to_num(fv, nan=vmin)))
            rgba[~np.isfinite(fv)] = mcolors.to_rgba(GREY_LIGHT)
            rgba[:, :3] *= shade[:, None]
        pc = Poly3DCollection(V[F], facecolors=rgba, edgecolor="none")
        pc.set_zorder(1)
        ax.add_collection3d(pc)
    mid, rng = (allV.max(0) + allV.min(0)) / 2, (allV.max(0) - allV.min(0)).max() / 2
    for setlim, k in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
        setlim(mid[k] - rng, mid[k] + rng)
    ax.set_box_aspect((1, 1, 1), zoom=1.3)
    ax.view_init(elev, azim)
    ax.set_axis_off()
    ax.computed_zorder = False


def _shaft_letters(ax, ct: pd.DataFrame, centre: np.ndarray) -> None:
    for s, g in ct.groupby("shaft"):
        top = g.loc[g["contact_number"].idxmax()]
        p = top[["x_mm", "y_mm", "z_mm"]].to_numpy(float)
        out = (p - centre) / max(np.linalg.norm(p - centre), 1e-9)
        q = p + 5 * out
        ax.text(q[0], q[1], q[2], str(s), fontsize=7, color=INK, ha="center", va="center",
                zorder=10)


def _relayout(fig, gs, legend) -> None:
    """Place the grid between the title block and the footer (tight_layout cannot handle 3D axes), with the
    legend just above the footer."""
    r = fig.canvas.get_renderer()
    H = fig.get_figheight() * fig.dpi
    head = [t for t in fig.texts if t.get_va() == "top"]
    foot = [t for t in fig.texts if t.get_va() == "bottom"]
    top = min(t.get_window_extent(r).y0 for t in head) / H - 0.035 if head else 0.9
    bottom = max(t.get_window_extent(r).y1 for t in foot) / H + 0.01 if foot else 0.02
    legend.set_bbox_to_anchor((0.5, bottom), transform=fig.transFigure)
    lh = legend.get_window_extent(r).height / H
    gs.update(left=0.01, right=0.985, top=top, bottom=bottom + lh + 0.05)


def overview(contacts: pd.DataFrame, surfaces: dict[str, dict], counts: pd.DataFrame | None = None,
             label: str = "Patient 1", synthetic: bool = False, cell_mm: float = 2.5,
             settings: dict | None = None) -> SFBundle:
    """One patient. ``surfaces``: {hemi: {"vertices": pial vertices, "faces", "thickness", "valid"}} in the same
    space as the contact coordinates (surface RAS). Display only: the surface is decimated for drawing."""
    from ..figure_qc.visualization import decimate_cluster_values
    ct = contacts.copy()
    summ = spike_summary(counts) if counts is not None and len(counts) else None
    if summ is not None:
        ct = ct.merge(summ[["subject", "contact_id", "spike_rate_per_min", "log10_rate"]],
                      on=["subject", "contact_id"], how="left")
    else:
        ct["spike_rate_per_min"], ct["log10_rate"] = np.nan, np.nan
    has_spikes = bool(np.isfinite(ct["log10_rate"].astype(float)).any())
    parts, th_all = [], []
    for h, s in surfaces.items():
        V, F = np.asarray(s["vertices"], float), np.asarray(s["faces"], int)
        th, valid = np.asarray(s["thickness"], float), np.asarray(s["valid"], bool)
        Vc, Fc, vals = decimate_cluster_values(V, F, th, valid, cell_mm)
        parts.append((Vc, Fc, vals))
        th_all.append(th[valid])
    th_all = np.concatenate(th_all) if th_all else np.array([2.0, 3.0])
    vmin, vmax = (float(np.percentile(th_all, 2)), float(np.percentile(th_all, 98))) if len(th_all) else (1.5, 3.5)
    centre = np.vstack([p[0] for p in parts]).mean(0)
    P = ct[["x_mm", "y_mm", "z_mm"]].to_numpy(float)
    ok = np.isfinite(P).all(1)
    elev, azim = _camera(P[ok], centre)
    fig, ax0 = lf._new((7.2, 6.4))
    ax0.remove()
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.1], wspace=0.22, hspace=0.32)
    axA = fig.add_subplot(gs[0, 0], projection="3d")
    axB = fig.add_subplot(gs[0, 1], projection="3d")
    axC = fig.add_subplot(gs[1, 0], projection="3d")
    axD = fig.add_subplot(gs[1, 1], projection="3d")
    axE = fig.add_subplot(gs[:, 2])
    titles = {axA: "A  Surface and contacts", axB: "B  Thickness map", axC: "C  Spike burden",
              axD: "D  Clinical class"}
    for ax in (axA, axB, axC, axD):
        _surface(ax, parts, "thickness" if ax is axB else "glass", elev, azim, vmin, vmax)
        ax.set_title(titles[ax], fontsize=8, loc="left", color=INK, pad=-2)
        ax.text2D(0.0, 1.0, "", transform=ax.transAxes)
    q = ct[ok]
    Q = P[ok]
    # A: contacts and shaft letters
    axA.scatter(Q[:, 0], Q[:, 1], Q[:, 2], s=5, color=INK, depthshade=False, zorder=5, lw=0)
    _shaft_letters(axA, q, centre)
    # B: same contacts, small, over the thickness map
    axB.scatter(Q[:, 0], Q[:, 1], Q[:, 2], s=3, color="white", edgecolor=INK, lw=0.3, depthshade=False, zorder=5)
    _shaft_letters(axB, q, centre)
    sm = plt.cm.ScalarMappable(norm=mcolors.Normalize(vmin, vmax), cmap=SEQ)
    cb = fig.colorbar(sm, cax=axB.inset_axes((0.15, -0.02, 0.7, 0.035)), orientation="horizontal")
    cb.set_label("thickness (mm)", fontsize=6)
    cb.ax.tick_params(labelsize=6)
    # C: spike burden
    if has_spikes:
        lr = q["log10_rate"].astype(float).to_numpy()
        lo, hi = np.nanpercentile(lr, 2), np.nanpercentile(lr, 98)
        norm = mcolors.Normalize(lo, hi, clip=True)
        sizes = 4 + 40 * norm(np.nan_to_num(lr, nan=lo))
        axC.scatter(Q[:, 0], Q[:, 1], Q[:, 2], s=sizes, c=np.nan_to_num(lr, nan=lo), cmap=SEQ, norm=norm,
                    edgecolor=INK, lw=0.25, depthshade=False, zorder=5)
        cb2 = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEQ), cax=axC.inset_axes((0.15, -0.02, 0.7, 0.035)),
                           orientation="horizontal")
        cb2.set_label("log10 spikes per minute (size, colour)", fontsize=6)
        cb2.ax.tick_params(labelsize=6)
    else:
        axC.scatter(Q[:, 0], Q[:, 1], Q[:, 2], s=4, color=GREY, depthshade=False, zorder=5, lw=0)
        axC.text2D(0.5, 0.08, "No spike counts for this patient yet", transform=axC.transAxes, ha="center",
                   fontsize=6.5, color=GREY_DARK)
    _shaft_letters(axC, q, centre)
    # D: clinical classes
    handles = []
    for k in CLASS_ORDER:
        m = (q["clinical_class"] == k).to_numpy()
        st_ = CLASS_STYLE[k]
        if m.any():
            axD.scatter(Q[m, 0], Q[m, 1], Q[m, 2], s=12, marker=st_["marker"], facecolor=st_["facecolor"],
                        edgecolor=st_["color"], lw=0.7, depthshade=False, zorder=5)
        handles.append(Line2D([], [], ls="", marker=st_["marker"], mfc=st_["facecolor"], mec=st_["color"], ms=5,
                              label=f"{CLASS_LABEL[k]} ({int(m.sum())})"))
    _shaft_letters(axD, q, centre)
    leg = fig.legend(handles=handles, fontsize=6.5, loc="lower center", ncol=4, frameon=False, handletextpad=0.2,
                     columnspacing=1.2, title="Clinical class (panels D and E)", title_fontsize=6.5)
    # E: thickness vs spike rate by class
    e = q[q["eligible"] & np.isfinite(q["thickness_region_z"].astype(float)) &
          np.isfinite(q["spike_rate_per_min"].astype(float))] if has_spikes else q.iloc[0:0]
    if len(e):
        for k in CLASS_ORDER:
            g = e[e["clinical_class"] == k]
            st_ = CLASS_STYLE[k]
            if len(g):
                axE.scatter(g["thickness_region_z"], g["spike_rate_per_min"], marker=st_["marker"], s=22,
                            facecolor=st_["facecolor"], edgecolor=st_["color"], lw=0.8,
                            label=f"{CLASS_LABEL[k]} ({len(g)})")
        axE.set_yscale("log")
        axE.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axE.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axE.axvline(0, color=LINE_C, lw=0.6, zorder=0)
        axE.set_xlabel("thickness relative to own region (z)")
        axE.set_ylabel("spikes per minute (log scale)")

        axE.text(0.02, 0.02, f"{len(e)} contacts with thickness and spikes;\nno line or test: one patient, "
                             "illustration only", transform=axE.transAxes, fontsize=6, color=GREY_DARK)
        _title(axE, "E  Thickness vs spike rate")
    else:
        _empty(axE, "Needs spike counts and contacts with a\nthickness value for this patient.",
               "E  Thickness vs spike rate")
    n_el = int((ct["eligible"] & ct["thickness_mm"].notna()).sum())
    sub, foot = caption("overview", 1, len(ct))
    lf._finish(fig, f"{BY_KEY['overview'].title}: {label}",
               f"{sub} Same camera, contacts and shaft letters in every brain panel; contacts are drawn through "
               f"the surface. {n_el} contacts with a thickness value"
               + (f", {int(np.isfinite(ct['log10_rate']).sum())} with spike counts." if has_spikes else "."),
               synthetic, LABEL, foot + " Surface decimated for display only.")
    _relayout(fig, gs, leg)
    data = ct.assign(patient=label)[["patient", "contact_id", "shaft", "contact_number", "x_mm", "y_mm", "z_mm",
                                     "region", "clinical_class", "eligible", "thickness_mm", "thickness_region_z",
                                     "spike_rate_per_min"]]
    st = (ct.groupby("clinical_class").agg(n_contacts=("contact_id", "size"),
                                           n_with_thickness=("thickness_mm", lambda s: int(s.notna().sum())),
                                           median_rate_per_min=("spike_rate_per_min", "median"))
          .reindex(CLASS_ORDER).dropna(how="all").reset_index())
    st.insert(0, "patient", label)
    st["synthetic"] = synthetic
    return SFBundle("sf_overview", fig, data, {**(settings or {}), "camera_elev": elev, "camera_azim": azim,
                                               "display_cell_mm": cell_mm, "synthetic": synthetic,
                                               "png_dpi": PNG_DPI, "thickness_limits_mm": [vmin, vmax]}, st)


# ----------------------------------------------------------------------------------------------- export

def export(bundle: SFBundle, out_dir: str | Path, png_dpi: int = PNG_DPI) -> list[Path]:
    """SVG, PDF, PNG (600 dpi), plotted data, settings, and ``<name>_statistics.csv``."""
    paths = lf.export(bundle, out_dir, png_dpi=png_dpi)
    p = Path(out_dir) / f"{bundle.name}_statistics.csv"
    bundle.stats.to_csv(p, index=False)
    return paths + [p]
