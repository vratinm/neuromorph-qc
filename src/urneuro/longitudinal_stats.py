"""Longitudinal research statistics: cortical thickness change and its relation to baseline electrophysiology.

Pure functions (no interface code). Inputs are the long thickness table written by :mod:`urneuro.longitudinal`
(one row per subject × time point × hemisphere × region) and, for the electrophysiology analyses, a contact table
(subject, contact_id, hemisphere, anatomical_region, dist_mid_vertex_mm and optional spike_rate_per_min,
ictal_contact, spike_maximal).

Rules followed everywhere:

* The patient is the unit of independence. Regions and contacts are nested in patients; models either use one
  value per patient or carry a patient random intercept. Contacts are never treated as independent patients.
* Missing values are never filled. A region missing at a chosen time point is left out for that patient and the
  number of patients actually used is reported.
* Every analysis returns a :class:`StatResult` with the research question, model, variables, sample sizes,
  estimate, CI, p, adjusted p, diagnostics, warnings and a generated plain-language summary. Results computed on
  SYNTHETIC inputs are labelled as such in the record and in the summary.
* Associations only. Nothing here supports a causal reading, and baseline spiking associated with later change is
  not longitudinal electrophysiology.

See docs/LONGITUDINAL_ANALYTICS_AUDIT.md §6 for the assumptions and limitations of each analysis.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats

from .config import subject_cfg

EXPLORATORY, PRESPECIFIED = "EXPLORATORY", "PRESPECIFIED"
HEMI_MEAN = "__hemisphere_mean__"
SYNTHETIC_LABEL = "SYNTHETIC DEMONSTRATION — not research data"
CATEGORY_ORDER = ["soz", "irritative", "non_spiking", "unlabelled"]
CATEGORY_TEXT = {"soz": "seizure-onset (SOZ) region", "irritative": "spiking, non-SOZ (irritative) region",
                 "non_spiking": "sampled, non-spiking region", "unlabelled": "sampled, no clinical label"}
MEASURES = {
    "absolute": ("absolute_change_mm", "mm"),
    "annualized": ("annualized_change_mm_per_year", "mm/year"),
    "percent": ("percent_change", "%"),
    "annualized_percent": ("annualized_percent_change", "%/year"),
}
COMMON_CONFOUNDERS = ["age", "disease duration", "lesion type (e.g. hippocampal sclerosis, FCD)",
                      "seizure burden between scans", "antiseizure medication changes", "surgery or ablation between "
                      "scans", "scanner, sequence or voxel-size change between scans"]


# --------------------------------------------------------------------------------------------- result record

@dataclass
class StatResult:
    """One estimate with everything needed to report it."""
    analysis: str
    research_question: str
    model: str
    dv: str
    iv: str
    unit_of_analysis: str
    estimate: float
    estimate_units: str
    ci_low: float = np.nan
    ci_high: float = np.nan
    ci_level: float = 0.95
    ci_method: str = ""
    p: float = np.nan
    p_adjusted: float = np.nan
    correction: str = "none"
    alpha: float = 0.05
    n_patients: int = 0
    n_sessions: int = 0
    n_observations: int = 0
    n_contacts: int | None = None
    covariates: list[str] = field(default_factory=list)
    term: str = ""
    region: str = ""
    label: str = EXPLORATORY
    synthetic: bool = False
    diagnostics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    confounders: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    strengthen: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def estimated(self) -> bool:
        return bool(np.isfinite(self.estimate))

    @property
    def ci_excludes_zero(self) -> bool | None:
        if not (np.isfinite(self.ci_low) and np.isfinite(self.ci_high)):
            return None
        return bool(self.ci_low > 0 or self.ci_high < 0)

    @property
    def survives_correction(self) -> bool | None:
        p = self.p_adjusted if self.correction != "none" else self.p
        return None if not np.isfinite(p) else bool(p < self.alpha)

    def summary(self) -> str:
        return plain_language(self)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("extra")
        d["ci_excludes_zero"] = self.ci_excludes_zero
        d["survives_correction"] = self.survives_correction
        d["summary"] = self.summary()
        for k in ("covariates", "warnings", "confounders", "alternatives", "limitations", "strengthen"):
            d[k] = "; ".join(map(str, d[k]))
        d["diagnostics"] = "; ".join(f"{k}={_fmt(v)}" for k, v in self.diagnostics.items())
        return d


def _fmt(v: Any) -> str:
    if isinstance(v, (float, np.floating)):
        return "nan" if not np.isfinite(v) else f"{v:.4g}"
    return str(v)


def _num(v: float, units: str) -> str:
    return f"{v:+.4f} {units}" if abs(v) < 100 else f"{v:+.1f} {units}"


def plain_language(r: StatResult) -> str:
    """Generated description of one result: what was measured and tested, the estimate, and how to read it."""
    head = (f"[{SYNTHETIC_LABEL}] " if r.synthetic else "") + f"{r.label} analysis. "
    what = (f"Measured: {r.dv} ({r.unit_of_analysis}; {r.n_patients} patients, {r.n_sessions} MRI sessions, "
            f"{r.n_observations} observations" + (f", {r.n_contacts} contacts" if r.n_contacts else "") + "). "
            f"Tested: {r.research_question} Model: {r.model}.")
    if not r.estimated:
        why = "; ".join(r.warnings) or "not enough data"
        return f"{head}{what} Not estimated: {why}. No result is reported rather than a guessed one."
    ci = (f"{int(r.ci_level * 100)}% CI {_num(r.ci_low, r.estimate_units)} to {_num(r.ci_high, r.estimate_units)}"
          f" ({r.ci_method})" if np.isfinite(r.ci_low) else "no CI (too few patients)")
    pt = f"p = {r.p:.3g}" if np.isfinite(r.p) else "no test"
    if r.correction != "none" and np.isfinite(r.p_adjusted):
        pt += f", {r.correction}-adjusted p = {r.p_adjusted:.3g}"
    est = f"Estimate ({r.iv}): {_num(r.estimate, r.estimate_units)}; {ci}; {pt}."
    surv = r.survives_correction
    if surv is None:
        verdict = "No hypothesis test was possible."
    elif surv:
        verdict = (f"It is below α = {r.alpha}" + (" after correction" if r.correction != "none" else "") +
                   ": the data are not easily explained by chance alone in this sample.")
    else:
        verdict = (f"It does not reach α = {r.alpha}" + (" after correction" if r.correction != "none" else "") +
                   ". The data are compatible with no effect" +
                   (f" and with effects as large as {_num(r.ci_low if abs(r.ci_low) > abs(r.ci_high) else r.ci_high, r.estimate_units)}"
                    if np.isfinite(r.ci_low) else "") + "; absence of evidence is not evidence of absence.")
    parts = [head + what, est, verdict, "This is an association, not evidence of cause."]
    if r.warnings:
        parts.append("Warnings: " + "; ".join(r.warnings) + ".")
    if r.confounders:
        parts.append("Possible confounders: " + ", ".join(r.confounders) + ".")
    if r.alternatives:
        parts.append("Alternative explanations: " + "; ".join(r.alternatives) + ".")
    if r.strengthen:
        parts.append("Would strengthen it: " + "; ".join(r.strengthen) + ".")
    return " ".join(parts)


def results_frame(results: list[StatResult]) -> pd.DataFrame:
    return pd.DataFrame([r.to_dict() for r in results])


# ------------------------------------------------------------------------------------- multiple comparisons

def adjust_pvalues(p: Any, method: str = "bh") -> np.ndarray:
    """Benjamini–Hochberg ('bh') or Holm ('holm') adjusted p-values. NaN entries stay NaN and are not counted."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if method == "none" or not ok.any():
        out[ok] = p[ok]
        return out
    q = p[ok]
    m = len(q)
    order = np.argsort(q, kind="mergesort")
    s = q[order]
    if method == "bh":
        adj = s * m / np.arange(1, m + 1)
        adj = np.minimum.accumulate(adj[::-1])[::-1]
    elif method == "holm":
        adj = s * (m - np.arange(m))
        adj = np.maximum.accumulate(adj)
    else:
        raise ValueError(f"unknown correction {method!r} (bh, holm or none)")
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


# ------------------------------------------------------------------------------------------ cohort assembly

def cohort_from_config(cfg: dict, subjects: list[str] | None = None) -> dict[str, Any]:
    """Thickness of every configured longitudinal subject, with a per-subject QC summary.

    Subjects with a blocking (error) QC check are excluded from the thickness table and listed with the reason.
    Warnings (e.g. ``acquisition_settings_match``) are carried in ``qc`` for sensitivity analyses. Read-only:
    nothing is written. Optional covariates come from ``subjects.<S>.covariates`` (e.g. age_at_baseline, sex).
    """
    from . import longitudinal
    subs = subjects or [s for s in (cfg.get("subjects") or {}) if longitudinal.timepoints_from_config(cfg, s)]
    frames, qrows, crows = [], [], []
    for s in subs:
        th = longitudinal.thickness_table(cfg, s, "longitudinal")
        q = longitudinal.qc(cfg, s, th)
        blocking = q[(~q["passed"]) & (q["severity"] == "error")]["check"].tolist()
        acq = q.loc[q["check"] == "acquisition_settings_match", "passed"]
        qrows.append({"subject": s, "acquisition_settings_match": bool(acq.iloc[0]) if len(acq) else None,
                      "acquisition_detail": q.loc[q["check"] == "acquisition_settings_match", "detail"].iloc[0]
                      if len(acq) else "", "blocking_checks": "; ".join(blocking),
                      "n_timepoints": len(longitudinal.timepoints_from_config(cfg, s)), "synthetic": False})
        if not blocking and len(th):
            frames.append(th)
        cv = subject_cfg(cfg, s).get("covariates") or {}
        if cv:
            crows.append({"subject": s, **cv})
    thick = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    synth = bool(cfg.get("_synthetic_demo")) or (len(thick) > 0 and thick["build"].astype(str)
                                                 .str.contains("SYNTHETIC").any())
    return {"thickness": thick, "qc": pd.DataFrame(qrows), "covariates": pd.DataFrame(crows), "synthetic": synth}


def timepoint_choices(thick: pd.DataFrame) -> int:
    """Smallest number of time points any subject has (the valid range for baseline/follow-up indices)."""
    if thick.empty:
        return 0
    return int(thick.groupby("subject")["timepoint"].nunique().min())


def paired_change(thick: pd.DataFrame, baseline: int = 0, followup: int = -1) -> pd.DataFrame:
    """Per subject × hemisphere × region: change between the chosen time points (ordered by acquisition date).

    ``baseline``/``followup`` are positions in each subject's date-ordered time points (0 = first, -1 = last).
    A subject is skipped (reason in ``.attrs['skipped']``) when the dates are invalid, the positions do not exist,
    they select the same scan, or the subject mixes processing streams/bases/builds. A region missing at either
    chosen time point is left out for that subject (``.attrs['missing']``): nothing is filled.
    """
    rows, skipped, missing = [], {}, []
    if thick.empty:
        out = pd.DataFrame()
        out.attrs.update(skipped=skipped, missing=missing)
        return out
    for subj, g in thick.groupby("subject", sort=True):
        g = g.assign(_d=pd.to_datetime(g["acquisition_date"], errors="coerce"))
        if g["_d"].isna().any():
            skipped[subj] = "invalid acquisition date"
            continue
        if g["stream"].nunique() != 1 or g["base"].nunique() != 1 or g["build"].nunique() != 1:
            skipped[subj] = "mixed processing streams/bases/builds"
            continue
        tps = g.drop_duplicates("timepoint").sort_values("_d")
        try:
            b, f = tps.iloc[baseline], tps.iloc[followup]
        except IndexError:
            skipped[subj] = f"only {len(tps)} time points"
            continue
        if b["timepoint"] == f["timepoint"] or f["_d"] <= b["_d"]:
            skipped[subj] = "baseline and follow-up are not distinct, ordered scans"
            continue
        years = (f["_d"] - b["_d"]).days / 365.25
        sel = g[g["timepoint"].isin([b["timepoint"], f["timepoint"]])]
        if sel.duplicated(["timepoint", "hemisphere", "region"]).any():
            skipped[subj] = "duplicate (time point, hemisphere, region) rows"
            continue
        piv = sel.pivot(index=["hemisphere", "region"], columns="timepoint", values="mean_thickness_mm")
        for (h, r), row in piv.iterrows():
            v0, v1 = row.get(b["timepoint"], np.nan), row.get(f["timepoint"], np.nan)
            if not (np.isfinite(v0) and np.isfinite(v1)):
                missing.append(f"{subj}:{h}.{r}")
                continue
            d = float(v1 - v0)
            rows.append({"subject": subj, "hemisphere": h, "region": r, "baseline_tp": b["timepoint"],
                         "followup_tp": f["timepoint"], "baseline_date": str(b["_d"].date()),
                         "followup_date": str(f["_d"].date()), "interval_years": years,
                         "baseline_mm": float(v0), "followup_mm": float(v1), "absolute_change_mm": d,
                         "annualized_change_mm_per_year": d / years, "percent_change": 100 * d / v0,
                         "annualized_percent_change": 100 * d / v0 / years})
    out = pd.DataFrame(rows)
    out.attrs.update(skipped=skipped, missing=missing)
    return out


def apply_qc_exclusion(df: pd.DataFrame, qc: pd.DataFrame, exclude_acquisition_mismatch: bool) -> pd.DataFrame:
    """Drop subjects whose time points were acquired at different voxel sizes (or could not be checked)."""
    if not exclude_acquisition_mismatch or qc is None or qc.empty or df.empty:
        return df
    ok = set(qc.loc[qc["acquisition_settings_match"] == True, "subject"])   # noqa: E712 (None = unverified)
    return df[df["subject"].isin(ok)]


# --------------------------------------------------------------------------------- analysis A: paired change

def _one_sample(x: np.ndarray, ci_level: float, n_boot: int, seed: int) -> dict[str, float]:
    x = np.asarray(x, float)
    n = len(x)
    out = {"n": n, "mean": float(x.mean()) if n else np.nan, "sd": float(x.std(ddof=1)) if n > 1 else np.nan}
    out.update(se=np.nan, t=np.nan, df=n - 1, p=np.nan, t_low=np.nan, t_high=np.nan, boot_low=np.nan,
               boot_high=np.nan, dz=np.nan, shapiro_p=np.nan)
    if n < 2:
        return out
    se = out["sd"] / np.sqrt(n)
    tcrit = stats.t.ppf(0.5 + ci_level / 2, n - 1)
    out.update(se=se, t_low=out["mean"] - tcrit * se, t_high=out["mean"] + tcrit * se)
    if se > 0:
        out["t"] = out["mean"] / se
        out["p"] = float(2 * stats.t.sf(abs(out["t"]), n - 1))
        out["dz"] = out["mean"] / out["sd"]
    if n >= 3 and out["sd"] > 0:
        out["shapiro_p"] = float(stats.shapiro(x).pvalue)
    if n_boot and n >= 3:
        rng = np.random.default_rng(seed)
        bm = x[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
        a = (1 - ci_level) / 2
        out["boot_low"], out["boot_high"] = (float(v) for v in np.quantile(bm, [a, 1 - a]))
    return out


def regional_change(change: pd.DataFrame, measure: str = "annualized", correction: str = "bh",
                    ci_method: str = "t", ci_level: float = 0.95, n_boot: int = 2000, seed: int = 0,
                    min_patients: int = 3, label: str = EXPLORATORY, synthetic: bool = False,
                    alpha: float = 0.05) -> list[StatResult]:
    """Analysis A: per hemisphere × region, is the mean per-patient change different from 0?

    One value per patient per region (from :func:`paired_change`), so patients are the independent units.
    CI: t-based (``ci_method='t'``) or percentile bootstrap over patients (``'bootstrap'``); both are always
    computed and kept in ``diagnostics``. p: one-sample t-test. Regions with fewer than ``min_patients`` are
    described but not tested. ``correction`` (bh/holm/none) is applied across all tested regions.
    """
    col, units = MEASURES[measure]
    results = []
    if change.empty:
        return results
    for (h, r), g in change.groupby(["hemisphere", "region"], sort=True):
        x = g[col].to_numpy(float)
        s = _one_sample(x, ci_level, n_boot, seed)
        test = s["n"] >= min_patients
        lo, hi = ((s["boot_low"], s["boot_high"]) if ci_method == "bootstrap" else (s["t_low"], s["t_high"]))
        warn = []
        if not test:
            warn.append(f"only {s['n']} patients (< {min_patients}): described, not tested")
        if np.isfinite(s["shapiro_p"]) and s["shapiro_p"] < 0.05:
            warn.append(f"per-patient change departs from normality (Shapiro–Wilk p = {s['shapiro_p']:.3g}); "
                        "prefer the bootstrap CI")
        mad = mad_outliers(x)
        if mad.any():
            warn.append(f"{int(mad.sum())} patient(s) with |robust z| > 3.5: {sorted(g.loc[mad, 'subject'])}")
        results.append(StatResult(
            analysis="A_regional_paired_change", region=f"{h}.{r}", term="intercept",
            research_question=f"is the mean {measure} thickness change in {h}.{r} different from zero?",
            model="one-sample t-test on one change value per patient", dv=f"{col} ({units})",
            iv="baseline → follow-up (intercept only)", unit_of_analysis="one value per patient",
            estimate=s["mean"] if s["n"] else np.nan, estimate_units=units,
            ci_low=lo if test else np.nan, ci_high=hi if test else np.nan, ci_level=ci_level,
            ci_method="t distribution" if ci_method == "t" else f"patient bootstrap, {n_boot} resamples",
            p=s["p"] if test else np.nan, correction=correction, alpha=alpha, n_patients=s["n"],
            n_sessions=2 * s["n"], n_observations=s["n"], label=label, synthetic=synthetic,
            diagnostics={"sd": s["sd"], "se": s["se"], "t": s["t"], "df": s["df"], "cohens_dz": s["dz"],
                         "t_ci": f"[{s['t_low']:.4g}, {s['t_high']:.4g}]",
                         "bootstrap_ci": f"[{s['boot_low']:.4g}, {s['boot_high']:.4g}]",
                         "shapiro_p": s["shapiro_p"],
                         "mean_interval_years": float(g["interval_years"].mean())},
            warnings=warn,
            confounders=COMMON_CONFOUNDERS,
            alternatives=["acquisition or scanner change between scans", "FreeSurfer surface errors at one time "
                          "point", "normal ageing (no control group in this analysis)"],
            limitations=["no control group: change is not compared with an age-expected rate",
                         "t-CI assumes approximately normal per-patient change"],
            strengthen=["age-matched controls processed identically", "more patients", "identical acquisition "
                        "protocol at each time point", "a third time point"]))
    p = adjust_pvalues([r.p for r in results], correction)
    for r, q in zip(results, p):
        r.p_adjusted = float(q)
    return results


def mad_outliers(x: Any, z: float = 3.5) -> np.ndarray:
    """|robust z| > z, with robust z = 0.6745·(x − median)/MAD (Iglewicz & Hoaglin). MAD = 0 → no outliers."""
    x = np.asarray(x, float)
    if len(x) < 3:
        return np.zeros(len(x), bool)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    if mad == 0:
        return np.zeros(len(x), bool)
    return np.abs(0.6745 * (x - med) / mad) > z


# ------------------------------------------------------------------------------------- mixed-model helpers

def _fit_mixedlm(formula: str, data: pd.DataFrame, group: str = "subject"):
    """REML random-intercept fit. Returns (fit or None, list of warning texts)."""
    import statsmodels.formula.api as smf
    msgs: list[str] = []
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fit, err = None, None
        for method in (None, "powell", "nm"):          # statsmodels' default optimizers first
            try:
                kw = {"method": method} if method else {}
                fit = smf.mixedlm(formula, data, groups=data[group]).fit(reml=True, **kw)
                break
            except Exception as e:   # singular design, too few groups, …
                err = e
        if fit is None:
            return None, [f"model could not be fitted: {type(err).__name__}: {err}"]
    for x in w:
        m = str(x.message).split("\n")[0]
        if m not in msgs:
            msgs.append(m)
    return fit, msgs


def _mixed_diag(fit, data: pd.DataFrame, group: str = "subject") -> tuple[dict, list[str]]:
    re_var = float(fit.cov_re.iloc[0, 0]) if fit.cov_re.size else np.nan
    resid = np.asarray(fit.resid, float)
    d = {"converged": bool(fit.converged), "random_intercept_variance": re_var, "residual_variance": float(fit.scale),
         "icc": re_var / (re_var + fit.scale) if np.isfinite(re_var) and re_var + fit.scale > 0 else np.nan,
         "n_groups": int(data[group].nunique()),
         "residual_shapiro_p": float(stats.shapiro(resid).pvalue) if 3 <= len(resid) <= 5000 else np.nan}
    warn = []
    if not fit.converged:
        warn.append("the mixed model did not converge")
    if np.isfinite(re_var) and re_var < 1e-10:
        warn.append("random-intercept variance estimated at 0 (boundary): equivalent to ordinary regression")
    if d["n_groups"] < 10:
        warn.append(f"only {d['n_groups']} patients: Wald CIs from mixed models are anti-conservative with few "
                    "patients; check against the leave-one-patient-out range")
    return d, warn


def decompose_within_between(df: pd.DataFrame, col: str, group: str = "subject") -> pd.DataFrame:
    """Split ``col`` into a patient-mean part (``<col>_between``, grand-mean centred over patients) and a
    within-patient deviation (``<col>_within``). Means use only the rows present in ``df``."""
    pm = df.groupby(group)[col].transform("mean")
    pmeans = df.groupby(group)[col].mean()
    out = df.copy()
    out[f"{col}_within"] = df[col] - pm
    out[f"{col}_between"] = pm - pmeans.mean()
    return out


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name)


# ----------------------------------------------------------------------------------- analysis B: trajectory

def trajectory_model(thick: pd.DataFrame, hemisphere: str, region: str, covariates: pd.DataFrame | None = None,
                     covariate_cols: list[str] | tuple[str, ...] = (), label: str = EXPLORATORY,
                     synthetic: bool = False, ci_level: float = 0.95) -> StatResult:
    """Analysis B: thickness ~ years since each patient's baseline [+ covariates] + (1 | patient), REML.

    Uses every time point and the actual acquisition dates. Numeric covariates are centred, so the intercept is
    the expected thickness at baseline for an average patient. Fixed effects and their covariance are kept in
    ``extra`` for plotting the cohort line with its CI.
    """
    d = thick[(thick["hemisphere"] == hemisphere) & (thick["region"] == region)].copy()
    d["date"] = pd.to_datetime(d["acquisition_date"], errors="coerce")
    d = d.dropna(subset=["date", "mean_thickness_mm"])
    d["years"] = (d["date"] - d.groupby("subject")["date"].transform("min")).dt.days / 365.25
    covs, dropped = [], 0
    if covariates is not None and len(covariates) and covariate_cols:
        d = d.merge(covariates[["subject", *covariate_cols]], on="subject", how="left")
        n0 = d["subject"].nunique()
        d = d.dropna(subset=list(covariate_cols))
        dropped = n0 - d["subject"].nunique()
        for c in covariate_cols:
            if pd.api.types.is_numeric_dtype(d[c]):
                d[f"{_safe(c)}_c"] = d[c] - d[c].mean()
                covs.append(f"{_safe(c)}_c")
            else:
                d[f"{_safe(c)}_cat"] = d[c].astype(str)
                covs.append(f"C({_safe(c)}_cat)")
    np_, ns = int(d["subject"].nunique()), int(len(d.drop_duplicates(["subject", "timepoint"])))
    base = dict(analysis="B_thickness_trajectory", region=f"{hemisphere}.{region}", term="years",
                research_question=f"what is the rate of thickness change in {hemisphere}.{region} over actual time?",
                model="linear mixed model, thickness ~ years" + "".join(f" + {c}" for c in covs) +
                      " + (1 | patient), REML", dv="mean_thickness_mm (mm)", iv="years since the patient's baseline",
                unit_of_analysis="one value per patient per MRI session", estimate_units="mm/year",
                ci_level=ci_level, ci_method="Wald (normal approximation)", n_patients=np_, n_sessions=ns,
                n_observations=int(len(d)), covariates=list(covariate_cols), label=label, synthetic=synthetic,
                confounders=COMMON_CONFOUNDERS,
                alternatives=["acquisition change between sessions", "practice-free but processing-dependent drift"],
                limitations=["random slopes are not identifiable with two time points per patient",
                             "Wald CIs ignore uncertainty in the variance components"],
                strengthen=["≥3 time points per patient (allows random slopes)", "controls on the same protocol"])
    warn = [f"{dropped} patient(s) dropped for missing covariates"] if dropped else []
    obs = d[["subject", "timepoint", "years", "mean_thickness_mm"]]
    if np_ < 3 or ns <= np_:
        return StatResult(estimate=np.nan, warnings=warn + [f"{np_} patients and {ns} sessions: need ≥3 patients "
                                                            "with repeat scans"], extra={"data": obs}, **base)
    formula = "mean_thickness_mm ~ years" + "".join(f" + {c}" for c in covs)
    fit, msgs = _fit_mixedlm(formula, d)
    if fit is None:
        return StatResult(estimate=np.nan, warnings=warn + msgs, extra={"data": obs}, **base)
    diag, w2 = _mixed_diag(fit, d)
    ci = fit.conf_int(alpha=1 - ci_level).loc["years"]
    fe = fit.fe_params[["Intercept", "years"]]
    cov = fit.cov_params().loc[["Intercept", "years"], ["Intercept", "years"]]
    return StatResult(estimate=float(fit.fe_params["years"]), ci_low=float(ci.iloc[0]), ci_high=float(ci.iloc[1]),
                      p=float(fit.pvalues["years"]), diagnostics=diag, warnings=warn + w2 + msgs,
                      extra={"intercept": float(fe["Intercept"]), "slope": float(fe["years"]),
                             "cov": cov.to_numpy().tolist(), "years_max": float(d["years"].max()),
                             "data": obs}, **base)


# ----------------------------------------------------------------------- contacts → regions (electrophysiology)

def aggregate_contacts(contacts: pd.DataFrame, distance_threshold_mm: float = 3.0, spike_threshold: float = 1.0,
                       agg: str = "mean", rate_col: str = "spike_rate_per_min") -> pd.DataFrame:
    """Per subject × hemisphere × region sampled by contacts within ``distance_threshold_mm`` of mid-thickness.

    ``spike_rate`` is the mean (or max) contact rate in the region. Category (one per region, by priority):
    ``soz`` if any contact is labelled seizure onset (``ictal_contact == 'onset'``); ``irritative`` if any contact's
    rate ≥ ``spike_threshold`` or it is a labelled spike-maximal contact; ``non_spiking`` if rates exist and all are
    below threshold; otherwise ``unlabelled`` (clinical labels only: an unmentioned contact is not known to be
    uninvolved). Contacts beyond the distance threshold are counted but not used.
    """
    if contacts is None or contacts.empty:
        return pd.DataFrame(columns=["subject", "hemisphere", "region", "n_contacts", "n_contacts_too_far",
                                     "spike_rate", "category"])
    c = contacts.copy()
    c["near"] = pd.to_numeric(c["dist_mid_vertex_mm"], errors="coerce") <= distance_threshold_mm
    c = c[c["anatomical_region"].notna() & c["hemisphere"].notna()]
    has_rate = rate_col in c.columns and c[rate_col].notna().any()
    rows = []
    for (s, h, r), g in c.groupby(["subject", "hemisphere", "anatomical_region"], sort=True):
        n = g[g["near"]]
        if n.empty:
            rows.append({"subject": s, "hemisphere": h, "region": r, "n_contacts": 0,
                         "n_contacts_too_far": int(len(g)), "spike_rate": np.nan, "category": None})
            continue
        rate = n[rate_col].astype(float) if has_rate else pd.Series(dtype=float)
        rv = (rate.max() if agg == "max" else rate.mean()) if has_rate and rate.notna().any() else np.nan
        onset = "ictal_contact" in n and (n["ictal_contact"].astype(str) == "onset").any()
        labelled_spike = "spike_maximal" in n and (n["spike_maximal"].fillna("").astype(str) != "").any()
        if onset:
            cat = "soz"
        elif (has_rate and (rate >= spike_threshold).any()) or labelled_spike:
            cat = "irritative"
        elif has_rate and rate.notna().all():
            cat = "non_spiking"
        else:
            cat = "unlabelled"
        rows.append({"subject": s, "hemisphere": h, "region": r, "n_contacts": int(len(n)),
                     "n_contacts_too_far": int(len(g) - len(n)), "spike_rate": rv, "category": cat})
    return pd.DataFrame(rows)


def contacts_from_clinical(mapping: pd.DataFrame, labels: pd.DataFrame, subject: str) -> pd.DataFrame:
    """Contact table from Urneuro's real outputs (electrode_mapping.csv + contact_labels.csv): categorical labels
    only, no spike rates (Urneuro has none). Region categories from it are soz / irritative / unlabelled."""
    m = mapping[["contact_id", "hemisphere", "anatomical_region", "dist_mid_vertex_mm"]].merge(
        labels[["contact_id", "spike_maximal", "ictal_contact"]], on="contact_id", how="left", validate="one_to_one")
    return m.assign(subject=subject)


def structure_function_table(change: pd.DataFrame, regions: pd.DataFrame) -> pd.DataFrame:
    """Patient-regions with both a change value and at least one contact within the distance threshold."""
    if change.empty or regions.empty:
        return pd.DataFrame()
    r = regions[regions["n_contacts"] > 0]
    return change.merge(r, on=["subject", "hemisphere", "region"], how="inner", validate="one_to_one")


# ---------------------------------------------------------------------- analysis C: change vs spike measure

def change_vs_spikes(table: pd.DataFrame, measure: str = "annualized", log_rate: bool = False,
                     adjust_baseline: bool = True, label: str = EXPLORATORY, synthetic: bool = False,
                     ci_level: float = 0.95) -> dict[str, StatResult]:
    """Analysis C: change ~ spike_within + spike_between [+ baseline thickness] + (1 | patient).

    ``spike_within`` = a region's rate minus its patient's mean rate (is cortex that spikes *more than elsewhere
    in the same patient* changing differently?); ``spike_between`` = the patient's mean rate, grand-mean centred
    (do *patients who spike more* change differently?). These are different questions and are reported
    separately. The naive pooled regression (patient-regions treated as independent) is kept in diagnostics only
    to show how much the nesting matters; it is not a result.
    """
    col, units = MEASURES[measure]
    d = table.dropna(subset=[col, "spike_rate"]).copy()
    xname = "log1p(spike rate)" if log_rate else "spike rate (spikes/min)"
    d["x"] = np.log1p(d["spike_rate"]) if log_rate else d["spike_rate"]
    d = decompose_within_between(d, "x")
    covs = []
    if adjust_baseline:
        d["baseline_c"] = d["baseline_mm"] - d["baseline_mm"].mean()
        covs.append("baseline_c")
    np_ = int(d["subject"].nunique())
    rate_units = "log1p(spikes/min)" if log_rate else "spikes/min"
    common = dict(model="linear mixed model, change ~ spike_within + spike_between" +
                        (" + baseline thickness" if adjust_baseline else "") + " + (1 | patient), REML",
                  dv=f"{col} ({units})", unit_of_analysis="patient-region sampled by ≥1 contact (contacts "
                  "aggregated within region; regions nested in patients)", estimate_units=f"{units} per {rate_units}",
                  ci_level=ci_level, ci_method="Wald (normal approximation)", n_patients=np_, n_sessions=2 * np_,
                  n_observations=int(len(d)), n_contacts=int(d["n_contacts"].sum()) if "n_contacts" in d else None,
                  covariates=["baseline thickness"] if adjust_baseline else [], label=label, synthetic=synthetic,
                  confounders=COMMON_CONFOUNDERS + ["electrode sampling (placed where disease was suspected)",
                                                    "recording state and medication taper during SEEG"],
                  alternatives=["spiking and thinning may share a cause (e.g. an underlying lesion)",
                                "thinner cortex may change spike detectability", "regression to the mean when "
                                "baseline thickness is related to both"],
                  limitations=["spike rate measured once at baseline: this is not longitudinal electrophysiology",
                               "region-level aggregation loses within-region position", "few patients"],
                  strengthen=["spike rates from standardized epochs (same sleep stage, before medication taper)",
                              "vertex-level change at each contact's geodesic disc", "more patients",
                              "repeat electrophysiology"])
    out = {}
    within_sd = float(d["x_within"].std()) if len(d) > 1 else 0.0
    if np_ < 3 or len(d) < np_ + 3 or within_sd == 0:
        msg = f"{np_} patients, {len(d)} patient-regions: need ≥3 patients with ≥2 sampled regions"
        for term in ("within", "between"):
            out[term] = StatResult(analysis=f"C_change_vs_spikes_{term}", term=f"spike_{term}",
                                   research_question=_C_Q[term], iv=f"{xname}, {term}-patient", estimate=np.nan,
                                   warnings=[msg], **common)
        return out
    fit, msgs = _fit_mixedlm("y ~ x_within + x_between" + "".join(f" + {c}" for c in covs), d.assign(y=d[col]))
    naive = stats.linregress(d["x"], d[col]) if d["x"].nunique() > 1 else None
    for term in ("within", "between"):
        name = f"x_{term}"
        if fit is None:
            out[term] = StatResult(analysis=f"C_change_vs_spikes_{term}", term=f"spike_{term}",
                                   research_question=_C_Q[term], iv=f"{xname}, {term}-patient", estimate=np.nan,
                                   warnings=msgs, **common)
            continue
        diag, w2 = _mixed_diag(fit, d)
        if naive is not None:
            diag["naive_pooled_slope_NOT_A_RESULT"] = float(naive.slope)
            diag["naive_pooled_p_NOT_A_RESULT"] = float(naive.pvalue)
        ci = fit.conf_int(alpha=1 - ci_level).loc[name]
        extra_w = []
        if term == "between" and np_ < 8:
            extra_w.append(f"the between-patient slope rests on {np_} patient means")
        out[term] = StatResult(analysis=f"C_change_vs_spikes_{term}", term=f"spike_{term}",
                               research_question=_C_Q[term], iv=f"{xname}, {term}-patient",
                               estimate=float(fit.fe_params[name]), ci_low=float(ci.iloc[0]), ci_high=float(ci.iloc[1]),
                               p=float(fit.pvalues[name]), diagnostics=diag, warnings=w2 + extra_w + msgs,
                               extra={"fe": fit.fe_params.to_dict(), "data": d}, **common)
    return out


_C_Q = {"within": "within patients, do regions with higher baseline spike rate than the patient's other sampled "
                  "regions show different thickness change?",
        "between": "across patients, do patients with higher mean baseline spike rate show different thickness "
                   "change in sampled regions?"}


# ----------------------------------------------------------------------- analysis D: category comparison

def category_contrasts(table: pd.DataFrame, measure: str = "annualized", reference: str | None = None,
                       adjust_baseline: bool = True, correction: str = "holm", label: str = EXPLORATORY,
                       synthetic: bool = False, ci_level: float = 0.95, alpha: float = 0.05) -> list[StatResult]:
    """Analysis D: change ~ C(category) [+ baseline thickness] + (1 | patient), one contrast per non-reference
    category. Reference: ``non_spiking`` when present, else ``unlabelled``. Holm across the contrasts."""
    col, units = MEASURES[measure]
    d = table.dropna(subset=[col, "category"]).copy()
    cats = [c for c in CATEGORY_ORDER if c in set(d["category"])]
    ref = reference or ("non_spiking" if "non_spiking" in cats else "unlabelled" if "unlabelled" in cats else None)
    np_ = int(d["subject"].nunique())
    if adjust_baseline and len(d):
        d["baseline_c"] = d["baseline_mm"] - d["baseline_mm"].mean()
    common = dict(model=f"linear mixed model, change ~ category (reference: {ref})" +
                        (" + baseline thickness" if adjust_baseline else "") + " + (1 | patient), REML",
                  dv=f"{col} ({units})", unit_of_analysis="patient-region sampled by ≥1 contact",
                  estimate_units=units, ci_level=ci_level, ci_method="Wald (normal approximation)",
                  n_patients=np_, n_sessions=2 * np_, n_observations=int(len(d)),
                  n_contacts=int(d["n_contacts"].sum()) if "n_contacts" in d else None,
                  covariates=["baseline thickness"] if adjust_baseline else [], correction=correction, alpha=alpha,
                  label=label, synthetic=synthetic, confounders=COMMON_CONFOUNDERS,
                  alternatives=["category depends on the distance threshold used to assign contacts to regions",
                                "SOZ regions may differ in lesion type from other regions"],
                  limitations=["'unlabelled' is not 'uninvolved': reports name only the maximal contacts",
                               "few SOZ regions per patient", "categories come from baseline electrophysiology"],
                  strengthen=["quantitative spike rates for every contact", "more patients", "surgical outcome to "
                              "confirm the SOZ"])
    res = []
    if ref is None or len(cats) < 2 or np_ < 3:
        return [StatResult(analysis="D_category_contrast", research_question="do region categories differ in change?",
                           iv="category", estimate=np.nan,
                           warnings=[f"{np_} patients, categories present {cats}: need ≥3 patients and ≥2 categories"],
                           **common)]
    d["category"] = pd.Categorical(d["category"], categories=[ref] + [c for c in cats if c != ref])
    fit, msgs = _fit_mixedlm(f"y ~ C(category, Treatment('{ref}'))" + (" + baseline_c" if adjust_baseline else ""),
                             d.assign(y=d[col]))
    for c in cats:
        if c == ref:
            continue
        name = f"C(category, Treatment('{ref}'))[T.{c}]"
        q = f"do {CATEGORY_TEXT[c]}s change differently from {CATEGORY_TEXT[ref]}s in the same patients?"
        npc = int(d.loc[d["category"] == c, "subject"].nunique())
        if fit is None or name not in fit.fe_params:
            res.append(StatResult(analysis="D_category_contrast", term=c, research_question=q,
                                  iv=f"{c} vs {ref}", estimate=np.nan, warnings=msgs or ["term not estimable"],
                                  **common))
            continue
        diag, w2 = _mixed_diag(fit, d)
        diag[f"patients_with_{c}"] = npc
        diag["n_per_category"] = d["category"].value_counts().to_dict()
        ci = fit.conf_int(alpha=1 - ci_level).loc[name]
        res.append(StatResult(analysis="D_category_contrast", term=c, research_question=q, iv=f"{c} vs {ref}",
                              estimate=float(fit.fe_params[name]), ci_low=float(ci.iloc[0]),
                              ci_high=float(ci.iloc[1]), p=float(fit.pvalues[name]), diagnostics=diag,
                              warnings=w2 + msgs + ([f"only {npc} patients contribute a {c} region"] if npc < 5 else []),
                              extra={"data": d}, **common))
    for r, q in zip(res, adjust_pvalues([r.p for r in res], correction)):
        r.p_adjusted = float(q)
    return res


# --------------------------------------------------------------------------------- analysis E: robustness

def leave_one_patient_out(data: pd.DataFrame, fit: Callable[[pd.DataFrame], StatResult],
                          group: str = "subject") -> pd.DataFrame:
    """Refit with each patient left out. Returns one row per left-out patient (estimate, CI, p, n)."""
    rows = []
    for s in sorted(data[group].unique()):
        r = fit(data[data[group] != s])
        rows.append({"variant": f"without {s}", "kind": "leave-one-patient-out", "left_out": s,
                     "estimate": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high, "p": r.p,
                     "n_patients": r.n_patients, "n_observations": r.n_observations})
    return pd.DataFrame(rows)


def robustness(change: pd.DataFrame, contacts: pd.DataFrame | None, qc: pd.DataFrame | None,
               fit_change: Callable[[pd.DataFrame], StatResult] | None = None,
               fit_table: Callable[[pd.DataFrame], StatResult] | None = None, measure: str = "annualized",
               distance_threshold_mm: float = 3.0, spike_threshold: float = 1.0, agg: str = "mean",
               distance_grid: tuple[float, ...] = (2.0, 3.0, 5.0)) -> pd.DataFrame:
    """Analysis E: one estimate under every perturbation. Descriptive: these rows are not extra tests.

    Pass ``fit_change`` (takes a change table, e.g. one region's analysis A) or ``fit_table`` (takes a
    structure-function table, analyses C/D; needs ``contacts``). Variants: all data; acquisition-QC failures
    excluded; outliers of the DV excluded (|robust z| > 3.5, per region); electrode distance thresholds
    (``fit_table`` only); leave-one-patient-out.
    """
    col = MEASURES[measure][0]

    def table(ch: pd.DataFrame, dist: float = distance_threshold_mm) -> pd.DataFrame:
        sub = contacts[contacts["subject"].isin(ch["subject"].unique())]
        return structure_function_table(ch, aggregate_contacts(sub, dist, spike_threshold, agg))

    def run(ch: pd.DataFrame, dist: float = distance_threshold_mm) -> StatResult:
        return fit_table(table(ch, dist)) if fit_table else fit_change(ch)

    rows = []

    def add(variant, kind, r: StatResult, note=""):
        rows.append({"variant": variant, "kind": kind, "left_out": "", "estimate": r.estimate, "ci_low": r.ci_low,
                     "ci_high": r.ci_high, "p": r.p, "n_patients": r.n_patients, "n_observations": r.n_observations,
                     "note": note or "; ".join(r.warnings[:1])})
    add("all included", "main", run(change))
    if qc is not None and len(qc) and "acquisition_settings_match" in qc:
        ex = apply_qc_exclusion(change, qc, True)
        n_ex = change["subject"].nunique() - ex["subject"].nunique()
        add("exclude acquisition-QC failures", "QC", run(ex), f"{n_ex} patient(s) excluded")
    out_mask = pd.Series(False, index=change.index)
    for _, g in change.groupby(["hemisphere", "region"]):
        out_mask[g.index] = mad_outliers(g[col].to_numpy(float))
    add("exclude outliers (|robust z| > 3.5)", "outliers", run(change[~out_mask]),
        f"{int(out_mask.sum())} patient-region value(s) excluded")
    if fit_table is not None:
        for dist in distance_grid:
            if dist != distance_threshold_mm:
                add(f"contacts within {dist:g} mm", "electrode assignment", run(change, dist))
    base = table(change) if fit_table else change
    lopo = leave_one_patient_out(base, fit_table or fit_change)
    lopo["note"] = ""
    return pd.concat([pd.DataFrame(rows), lopo], ignore_index=True)
