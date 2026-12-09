"""Group differences in cortical thickness: the statistics behind the Group differences page.

Everything here is computed from the cohort's own measurements (one value per person per region); nothing is
looked up or hard-coded. People are the independent units: each test uses one value per person.

* :func:`values_for` picks the measurement to compare: thickness at the first or last scan, or change per year.
* :func:`balance` describes who is in each group and how similar the groups are (standardized mean differences,
  never "matched because p > 0.05").
* :func:`compare_regions` compares the two groups region by region (Welch t-test, Hedges' g with a 95% interval,
  correction across regions), and :func:`whole_cortex` does the same for the mean of the whole cortex.
* :func:`time_means` gives each group's mean at the first and last scan (for the group-by-time picture), and
  :func:`correlate` relates a measurement to a clinical score (Pearson or Spearman, Fisher-z interval).

Missing values are never filled in: a person without a value for a region is simply not counted for it, and the
number of people behind every result is reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from . import longitudinal_stats as ls

HEMI_MEAN = ls.HEMI_MEAN
HEMI_NAME = {"lh": "left", "rh": "right"}

# measurement name -> (label, units, column of ls.paired_change)
MEASURES: dict[str, tuple[str, str, str]] = {
    "first": ("thickness at the first scan", "mm", "baseline_mm"),
    "last": ("thickness at the last scan", "mm", "followup_mm"),
    "change": ("change per year", "mm/year", "annualized_change_mm_per_year"),
}
CORRECTIONS = {"bh": "false discovery rate (Benjamini–Hochberg)", "holm": "Holm", "bonferroni": "Bonferroni",
               "none": "no correction"}


@dataclass
class Groups:
    """Two groups to compare: ``comparison − reference`` throughout (e.g. cannabis − control)."""
    of: dict[str, str]          # subject -> group
    comparison: str
    reference: str

    @classmethod
    def from_covariates(cls, covs: pd.DataFrame, column: str = "group", reference: str | None = None) -> "Groups":
        if covs.empty or column not in covs:
            raise ValueError(f"no '{column}' column in the subjects' covariates")
        of = {str(s): str(g) for s, g in zip(covs["subject"], covs[column]) if pd.notna(g)}
        comp, ref = ls.group_levels(of, reference)
        return cls(of, comp, ref)

    def members(self, group: str) -> list[str]:
        return sorted(s for s, g in self.of.items() if g == group)


def values_for(change: pd.DataFrame, measure: str) -> pd.DataFrame:
    """One value per person × hemisphere × region from :func:`ls.paired_change` output.

    Columns: subject, hemisphere, region, value. Rows include the hemisphere means (region ``HEMI_MEAN``).
    """
    if measure not in MEASURES:
        raise ValueError(f"unknown measure {measure!r}; use one of {list(MEASURES)}")
    col = MEASURES[measure][2]
    if change.empty:
        return pd.DataFrame(columns=["subject", "hemisphere", "region", "value"])
    return change[["subject", "hemisphere", "region", col]].rename(columns={col: "value"})


# ------------------------------------------------------------------------------------------------ balance

def smd_numeric(x: np.ndarray, y: np.ndarray) -> float:
    """Standardized mean difference (x − y) / pooled SD, with the pooled SD as sqrt((sx² + sy²) / 2)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return np.nan
    s = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return float((x.mean() - y.mean()) / s) if s > 0 else np.nan


def smd_proportion(p1: float, p0: float) -> float:
    """Standardized difference between two proportions."""
    s = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
    return float((p1 - p0) / s) if s > 0 else 0.0


def balance_words(smd: float) -> str:
    if not np.isfinite(smd):
        return "not enough data"
    a = abs(smd)
    return "well balanced" if a < 0.1 else ("small difference" if a < 0.25 else "notable difference")


def balance(covs: pd.DataFrame, groups: Groups, variables: list[str] | None = None) -> pd.DataFrame:
    """How similar the two groups are on each background variable.

    Numbers: mean (SD) per group and the standardized mean difference (SMD). Categories (e.g. sex): the share of
    each category per group and its SMD. |SMD| < 0.1 is well balanced; 0.1–0.25 a small difference; above 0.25 a
    notable one. A non-significant test is not evidence of balance, so no p-values are given here.
    """
    d = covs.assign(_g=covs["subject"].astype(str).map(groups.of)).dropna(subset=["_g"])
    variables = variables or [c for c in d.columns if c not in ("subject", "_g") and c != "group"]
    rows = []
    for v in variables:
        a, b = d.loc[d["_g"] == groups.comparison, v], d.loc[d["_g"] == groups.reference, v]
        num = pd.to_numeric(d[v], errors="coerce")
        if num.notna().sum() >= max(2, int(0.8 * d[v].notna().sum())):
            x, y = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
            s = smd_numeric(x.to_numpy(), y.to_numpy())
            rows.append(dict(variable=v, level="", kind="number",
                             comparison=f"{x.mean():.1f} ({x.std(ddof=1):.1f})", reference=f"{y.mean():.1f} ({y.std(ddof=1):.1f})",
                             n_comparison=int(x.notna().sum()), n_reference=int(y.notna().sum()),
                             missing=int(x.isna().sum() + y.isna().sum()), smd=s, verdict=balance_words(s)))
        else:
            levels = sorted(d[v].dropna().astype(str).unique())
            for lv in (levels[:1] if len(levels) == 2 else levels):
                pa = (a.astype(str) == lv).sum() / max(a.notna().sum(), 1)
                pb = (b.astype(str) == lv).sum() / max(b.notna().sum(), 1)
                s = smd_proportion(pa, pb)
                rows.append(dict(variable=v, level=lv, kind="category",
                                 comparison=f"{(a.astype(str) == lv).sum()} of {a.notna().sum()} ({100 * pa:.0f}%)",
                                 reference=f"{(b.astype(str) == lv).sum()} of {b.notna().sum()} ({100 * pb:.0f}%)",
                                 n_comparison=int(a.notna().sum()), n_reference=int(b.notna().sum()),
                                 missing=int(a.isna().sum() + b.isna().sum()), smd=s, verdict=balance_words(s)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------- comparisons

def hedges_g_interval(g: float, n1: int, n2: int, ci_level: float = 0.95) -> tuple[float, float]:
    """Approximate interval for Hedges' g (normal approximation, Hedges & Olkin variance)."""
    if not np.isfinite(g) or n1 < 2 or n2 < 2:
        return np.nan, np.nan
    se = np.sqrt((n1 + n2) / (n1 * n2) + g ** 2 / (2 * (n1 + n2)))
    z = stats.norm.ppf(0.5 + ci_level / 2)
    return float(g - z * se), float(g + z * se)


def adjust(p: np.ndarray, method: str) -> np.ndarray:
    """Adjusted p-values: 'bh', 'holm', 'bonferroni' or 'none'. NaN stays NaN and is not counted."""
    p = np.asarray(p, float)
    if method == "bonferroni":
        out = np.full_like(p, np.nan)
        ok = np.isfinite(p)
        out[ok] = np.minimum(p[ok] * ok.sum(), 1.0)
        return out
    return ls.adjust_pvalues(p, method)


def _compare(x: np.ndarray, y: np.ndarray, ci_level: float) -> dict:
    w = ls._welch(x, y, ci_level)
    lo, hi = hedges_g_interval(w["hedges_g"], w["n_x"], w["n_y"], ci_level)
    return dict(n_comparison=w["n_x"], n_reference=w["n_y"], mean_comparison=w["mean_x"], mean_reference=w["mean_y"],
                sd_comparison=w["sd_x"], sd_reference=w["sd_y"], difference=w["diff"], difference_low=w["low"],
                difference_high=w["high"], t=w["t"], df=w["df"], p=w["p"], hedges_g=w["hedges_g"], g_low=lo,
                g_high=hi)


def compare_regions(values: pd.DataFrame, groups: Groups, correction: str = "bh", ci_level: float = 0.95,
                    min_per_group: int = 3, alpha: float = 0.05) -> pd.DataFrame:
    """Region-by-region comparison of the two groups (hemisphere means left out; see :func:`whole_cortex`).

    Per region: Welch two-sample t-test on one value per person (comparison − reference), its 95% interval in the
    measurement's units, Hedges' g with an approximate 95% interval, and the p-value adjusted across every tested
    region. Regions with fewer than ``min_per_group`` people in either group are described but not tested.
    """
    d = values[values["region"] != HEMI_MEAN].assign(group=lambda f: f["subject"].astype(str).map(groups.of))
    d = d.dropna(subset=["group", "value"])
    rows = []
    for (h, r), g in d.groupby(["hemisphere", "region"], sort=True):
        x = g.loc[g["group"] == groups.comparison, "value"].to_numpy(float)
        y = g.loc[g["group"] == groups.reference, "value"].to_numpy(float)
        res = _compare(x, y, ci_level)
        tested = min(len(x), len(y)) >= min_per_group
        if not tested:
            res.update(p=np.nan, t=np.nan)
        rows.append(dict(hemisphere=h, region=r, tested=tested, **res))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_adjusted"] = adjust(out["p"].to_numpy(), correction)
    out["significant"] = out["p_adjusted"] < alpha
    out.attrs.update(correction=correction, alpha=alpha, ci_level=ci_level, n_tested=int(out["tested"].sum()))
    return out


def whole_cortex(values: pd.DataFrame, groups: Groups, ci_level: float = 0.95) -> dict:
    """The two groups compared on each person's mean over both hemispheres (one value per person)."""
    h = values[values["region"] == HEMI_MEAN].dropna(subset=["value"])
    per = h.groupby("subject")["value"].mean()
    g = per.index.astype(str).map(groups.of)
    x = per[g == groups.comparison].to_numpy(float)
    y = per[g == groups.reference].to_numpy(float)
    res = _compare(x, y, ci_level)
    res["values"] = pd.DataFrame({"subject": per.index, "value": per.to_numpy(), "group": g}).dropna()
    return res


def time_means(change: pd.DataFrame, groups: Groups, hemisphere: str, region: str,
               ci_level: float = 0.95) -> pd.DataFrame:
    """Each group's mean thickness (with a t-interval) at the first and the last scan, for one region."""
    c = change[(change["hemisphere"] == hemisphere) & (change["region"] == region)]
    c = c.assign(group=c["subject"].astype(str).map(groups.of)).dropna(subset=["group"])
    rows = []
    for grp in (groups.comparison, groups.reference):
        for when, col in (("first scan", "baseline_mm"), ("last scan", "followup_mm")):
            v = c.loc[c["group"] == grp, col].dropna().to_numpy(float)
            n = len(v)
            m = float(v.mean()) if n else np.nan
            half = float(stats.t.ppf(0.5 + ci_level / 2, n - 1) * v.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
            rows.append(dict(group=grp, when=when, n=n, mean=m, low=m - half, high=m + half))
    return pd.DataFrame(rows)


def correlate(x: np.ndarray, y: np.ndarray, method: str = "pearson", ci_level: float = 0.95) -> dict:
    """Correlation of x with y over people with both values (Pearson r or Spearman rho, Fisher-z interval),
    plus the least-squares line (on the raw values) for drawing."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    out = dict(n=n, method=method, r=np.nan, low=np.nan, high=np.nan, p=np.nan, slope=np.nan, intercept=np.nan)
    if n < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return out
    r, p = (stats.pearsonr(x, y) if method == "pearson" else stats.spearmanr(x, y))
    r, p = float(r), float(p)
    z, se = np.arctanh(np.clip(r, -0.999999, 0.999999)), 1 / np.sqrt(n - 3)
    zc = stats.norm.ppf(0.5 + ci_level / 2)
    slope, intercept = np.polyfit(x, y, 1)
    out.update(r=r, p=p, low=float(np.tanh(z - zc * se)), high=float(np.tanh(z + zc * se)), slope=float(slope),
               intercept=float(intercept))
    return out


def line_band(x: np.ndarray, y: np.ndarray, grid: np.ndarray, ci_level: float = 0.95) -> tuple[np.ndarray, ...]:
    """Least-squares line over ``grid`` with the 95% confidence band of the mean (for drawing only)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    b1, b0 = np.polyfit(x, y, 1)
    fit = b0 + b1 * grid
    resid = y - (b0 + b1 * x)
    s = np.sqrt((resid ** 2).sum() / (n - 2))
    se = s * np.sqrt(1 / n + (grid - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    tc = stats.t.ppf(0.5 + ci_level / 2, n - 2)
    return fit, fit - tc * se, fit + tc * se


# --------------------------------------------------------------------------------------- plain language

def region_label(hemisphere: str, region: str) -> str:
    from .demo_walkthrough import region_name
    return f"{HEMI_NAME.get(hemisphere, hemisphere)} {region_name(region)}"


def size_words(g: float) -> str:
    """Conventional words for an effect size (Cohen's rough guide)."""
    if not np.isfinite(g):
        return "unknown size"
    a = abs(g)
    return "negligible" if a < 0.2 else "small" if a < 0.5 else "medium" if a < 0.8 else "large"


def headline(table: pd.DataFrame, groups: Groups, measure: str) -> str:
    """One paragraph a non-statistician can read: how many regions differ after correction, and the largest."""
    label, units, _ = MEASURES[measure]
    t = table[table["tested"]]
    if t.empty:
        return "No region had enough people in both groups to test."
    corr = CORRECTIONS.get(table.attrs.get("correction", "bh"), "correction")
    n_sig = int(t["significant"].sum())
    top = t.loc[t["hedges_g"].abs().idxmax()]
    direction = "thinner" if top["difference"] < 0 else "thicker"
    if measure == "change":
        direction = "thinned faster" if top["difference"] < 0 else "thinned less (or thickened)"
    lead = (f"After correcting for {len(t)} regions ({corr}), **{n_sig} region{'s' if n_sig != 1 else ''} "
            f"differ{'s' if n_sig == 1 else ''}** between {groups.comparison} and {groups.reference} in {label}. ")
    big = (f"The largest difference is in the **{region_label(top['hemisphere'], top['region'])}**: "
           f"{groups.comparison} {direction} by {abs(top['difference']):.3f} {units} on average "
           f"(Hedges' g {top['hedges_g']:+.2f}, a {size_words(top['hedges_g'])} effect; 95% interval "
           f"{top['g_low']:+.2f} to {top['g_high']:+.2f}; p = {top['p']:.3f}, adjusted p = {top['p_adjusted']:.3f}).")
    return lead + big
