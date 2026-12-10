"""Statistics for thickness vs interictal spiking. The patient is the unit of inference.

Contacts are nested in shafts, and shafts in patients. Every estimate below either works inside each patient first
and then combines patients, or models the nesting explicitly:

* :func:`prepare`: contacts with a usable thickness and a spike rate; within-patient z-scores of the thickness
  measure (``x_z``) and of log10 spike rate (``y_z``). By default both are first centred within each region of
  each patient. Region-relative thickness alone is not enough: a 5 mm disc near a region border takes in the
  neighbouring region, so contacts at the edge of a thick region read thinner than that region's mean; if thick
  regions also spike more, this leaks a spurious negative association into the estimate. Centring spike rate
  within region removes it (shown on the SYNTHETIC null cohort, which has exactly this structure).
* :func:`per_patient_r`: one correlation per patient, with an interval from a bootstrap that resamples whole
  shafts (contacts on one shaft are not independent). Seeded, so results repeat exactly.
* :func:`random_effects`: DerSimonian–Laird random-effects pooling of Fisher z, with tau² (between-patient
  variance of the true effect) and I² (share of variation that is not sampling noise).
* :func:`mixed_model`: ``y_z ~ x_z`` with a random slope per patient and a shaft variance component; falls back
  to simpler models when the data cannot support it, and says so.
* :func:`between_patient`: patient means against patient means (n = patients). This answers a different question
  (do patients with thinner cortex spike more?) and is shown only for contrast.
* :func:`gee_nb`: negative binomial GEE on the raw window counts with offset log(minutes), exchangeable working
  correlation within patient, patient fixed effects; rate ratio per within-patient SD of thickness.
* :func:`sensitivity`: the pooled correlation for every thickness measure, raw and region-relative, and for
  other disc radii when available. :func:`leave_one_out`: the pooled estimate leaving each patient out.

With fewer than about 10 patients, intervals from mixed models and GEE sandwich estimators are too narrow; every
result carries the patient count and a warning when it is small. None of these numbers can show cause or
direction.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .inputs import THICKNESS_VARIANTS, analysis_table

PRIMARY = "thickness_region_z"
WITHIN = "patient_region"
WITHIN_LABEL = {"patient_region": "within patient and region", "patient": "within patient only"}
MIN_CONTACTS = 5
FEW_PATIENTS = 10
RADII = (3.0, 5.0, 10.0)


def _few(n: int) -> list[str]:
    return ([f"only {n} patients: intervals from this model are too narrow with few patients; compare with the "
             "leave-one-patient-out range"] if n < FEW_PATIENTS else [])


# ------------------------------------------------------------------------------------------- preparation

def zscore_within(d: pd.DataFrame, col: str, group: str = "subject") -> pd.Series:
    """(value − patient mean) / patient SD; NaN for a patient whose values do not vary."""
    g = d.groupby(group)[col]
    sd = g.transform(lambda s: s.std(ddof=1))
    return (d[col] - g.transform("mean")) / sd.where(sd > 0)


def region_relative(d: pd.DataFrame, col: str) -> pd.Series:
    """Thickness relative to the patient's own region: (value − region mean) / region SD."""
    sd = d["region_sd_mm"].where(d["region_sd_mm"] > 0)
    return (d[col] - d["region_mean_mm"]) / sd


def prepare(contacts: pd.DataFrame, counts: pd.DataFrame, measure: str = PRIMARY,
            min_contacts: int = MIN_CONTACTS, within: str = WITHIN) -> pd.DataFrame:
    """Analysis rows: eligible contacts with a finite ``measure`` and a spike rate. Patients with fewer than
    ``min_contacts`` such contacts are dropped (listed in ``attrs['dropped']``).

    ``within="patient_region"`` (default): thickness and log rate are first centred within each region of each
    patient (regions with one contact drop out), then scaled by the patient's SD. This removes everything that is
    constant within a region, including the region's own spike propensity, which a 5 mm disc near a region border
    would otherwise leak into region-relative thickness. ``within="patient"``: centred within patient only.
    """
    d = analysis_table(contacts, counts)
    if d.empty or measure not in d:
        out = pd.DataFrame(columns=list(d.columns) + ["x", "y", "x_z", "y_z", "shaft_key"])
        out.attrs.update(measure=measure, dropped={})
        return out
    d = d[np.isfinite(d[measure].astype(float)) & np.isfinite(d["log10_rate"].astype(float))].copy()
    d["x"], d["y"] = d[measure].astype(float), d["log10_rate"].astype(float)
    single = 0
    if within == "patient_region":
        key = [d["subject"], d["region"].fillna("?")]
        k = d.groupby(key)["x"].transform("size")
        single = int((k < 2).sum())
        d = d[k >= 2].copy()
        key = [d["subject"], d["region"].fillna("?")]
        d["xc"] = d["x"] - d.groupby(key)["x"].transform("mean")
        d["yc"] = d["y"] - d.groupby(key)["y"].transform("mean")
    elif within == "patient":
        d["xc"], d["yc"] = d["x"], d["y"]
    else:
        raise ValueError(f"within must be 'patient' or 'patient_region', not {within!r}")
    n = d.groupby("subject").size()
    small = n[n < min_contacts]
    d = d[~d.subject.isin(small.index)].copy()
    d["x_z"], d["y_z"] = zscore_within(d, "xc"), zscore_within(d, "yc")
    d = d.dropna(subset=["x_z", "y_z"])
    d["shaft_key"] = d["subject"].astype(str) + ":" + d["shaft"].astype(str)
    d.attrs.update(measure=measure, within=within, single_region_contacts=single,
                   dropped={s: f"{int(k)} usable contacts < {min_contacts}" for s, k in small.items()})
    return d.reset_index(drop=True)


# ------------------------------------------------------------------------------------- per-patient effects

def _r_from_sums(n, sx, sy, sxx, syy, sxy):
    num = n * sxy - sx * sy
    den = np.sqrt(np.maximum(n * sxx - sx ** 2, 0) * np.maximum(n * syy - sy ** 2, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def per_patient_r(d: pd.DataFrame, n_boot: int = 2000, seed: int = 0, ci: float = 0.95) -> pd.DataFrame:
    """One Pearson correlation per patient (thickness measure vs log10 spike rate) with a shaft-cluster bootstrap
    interval. ``var_z`` (used for pooling) is the bootstrap variance of Fisher z, never below 1/(n − 3)."""
    rows = []
    a = (1 - ci) / 2
    for i, (s, g) in enumerate(d.groupby("subject", sort=True)):
        x, y = g["x_z"].to_numpy(float), g["y_z"].to_numpy(float)
        n = len(x)
        r = float(np.corrcoef(x, y)[0, 1]) if n > 2 else np.nan
        sh = g.groupby("shaft_key", sort=False)
        sums = np.c_[sh.size(), sh["x_z"].sum(), sh["y_z"].sum(), sh.apply(lambda q: (q.x_z ** 2).sum()),
                     sh.apply(lambda q: (q.y_z ** 2).sum()), sh.apply(lambda q: (q.x_z * q.y_z).sum())]
        k = len(sums)
        note = ""
        z = np.arctanh(np.clip(r, -0.999999, 0.999999)) if np.isfinite(r) else np.nan
        v_naive = 1 / (n - 3) if n > 3 else np.nan
        if k >= 3 and n_boot > 0:
            rng = np.random.default_rng([seed, i])
            w = rng.multinomial(k, np.full(k, 1 / k), size=n_boot).astype(float)
            S = w @ sums
            rb = _r_from_sums(*S.T)
            rb = rb[np.isfinite(rb)]
            lo, hi = np.quantile(rb, [a, 1 - a])
            vz = float(np.var(np.arctanh(np.clip(rb, -0.999999, 0.999999)), ddof=1))
            var_z = max(vz, v_naive) if np.isfinite(v_naive) else vz
            method = f"shaft-cluster bootstrap ({n_boot} resamples of {k} shafts)"
        else:
            se = np.sqrt(v_naive) if np.isfinite(v_naive) else np.nan
            q = stats.norm.ppf(1 - a)
            lo, hi = np.tanh(z - q * se), np.tanh(z + q * se)
            var_z = v_naive
            method = "Fisher z (fewer than 3 shafts: the interval ignores clustering)"
            note = "fewer than 3 shafts"
        rows.append({"subject": s, "n_contacts": n, "n_shafts": k, "r": r, "ci_low": float(lo), "ci_high": float(hi),
                     "fisher_z": z, "var_z": var_z, "ci_method": method, "note": note})
    return pd.DataFrame(rows)


def random_effects(y: Any, v: Any, ci: float = 0.95) -> dict[str, float]:
    """DerSimonian–Laird random-effects pooling of estimates ``y`` with sampling variances ``v``."""
    y, v = np.asarray(y, float), np.asarray(v, float)
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[ok], v[ok]
    k = len(y)
    nan = {"estimate": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan, "tau2": np.nan,
           "i2": np.nan, "q": np.nan, "k": k}
    if k == 0:
        return nan
    w = 1 / v
    fe = float((w * y).sum() / w.sum())
    q = float((w * (y - fe) ** 2).sum())
    c = float(w.sum() - (w ** 2).sum() / w.sum())
    tau2 = max(0.0, (q - (k - 1)) / c) if k > 1 and c > 0 else 0.0
    ws = 1 / (v + tau2)
    mu = float((ws * y).sum() / ws.sum())
    se = float(np.sqrt(1 / ws.sum()))
    zq = stats.norm.ppf(1 - (1 - ci) / 2)
    return {"estimate": mu, "se": se, "ci_low": mu - zq * se, "ci_high": mu + zq * se,
            "p": float(2 * stats.norm.sf(abs(mu / se))), "tau2": tau2,
            "i2": max(0.0, (q - (k - 1)) / q) if q > 0 and k > 1 else 0.0, "q": q, "k": k}


def pooled_r(per_patient: pd.DataFrame, ci: float = 0.95) -> dict[str, float]:
    """Random-effects pooled correlation (pooled on Fisher z, reported back as r)."""
    m = random_effects(per_patient["fisher_z"], per_patient["var_z"], ci)
    used = per_patient[np.isfinite(per_patient["fisher_z"]) & np.isfinite(per_patient["var_z"])]
    return {"r": float(np.tanh(m["estimate"])), "ci_low": float(np.tanh(m["ci_low"])),
            "ci_high": float(np.tanh(m["ci_high"])), "p": m["p"], "tau2": m["tau2"], "i2": m["i2"], "q": m["q"],
            "n_patients": m["k"], "n_contacts": int(used["n_contacts"].sum()),
            "method": "DerSimonian–Laird random effects on Fisher z"}


# ---------------------------------------------------------------------------------------- mixed model

def mixed_model(d: pd.DataFrame, ci: float = 0.95) -> dict[str, Any]:
    """``y_z ~ x_z`` with patient-specific slopes and a shaft variance component (REML).

    Both variables are centred within each patient, so patient intercepts are zero by construction and only the
    slope varies by patient. Tries, in order: random slope + shaft component; random slope only; random intercept
    only. The model used and every fitting warning are returned.
    """
    import statsmodels.formula.api as smf
    n_p, n_c = int(d["subject"].nunique()), len(d)
    out: dict[str, Any] = {"estimate": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan,
                           "model": "not fitted", "slope_sd": np.nan, "shaft_var": np.nan, "converged": False,
                           "n_patients": n_p, "n_contacts": n_c, "n_shafts": int(d["shaft_key"].nunique()) if n_c else 0,
                           "warnings": []}
    if n_p < 2 or n_c < 10:
        out["warnings"] = ["too few patients or contacts for a mixed model"]
        return out
    specs = [("random slope per patient + shaft variance component", dict(re_formula="0 + x_z",
                                                                         vc_formula={"shaft": "0 + C(shaft_key)"})),
             ("random slope per patient", dict(re_formula="0 + x_z")),
             ("random intercept per patient", dict())]
    tried = []
    for name, kw in specs:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fit = None
            for method in (None, "powell", "nm"):
                try:
                    f = smf.mixedlm("y_z ~ x_z", d, groups=d["subject"], **kw).fit(
                        reml=True, **({"method": method} if method else {}))
                    if np.isfinite(f.params.get("x_z", np.nan)) and np.isfinite(f.bse.get("x_z", np.nan)):
                        fit = f
                        break
                except Exception as e:  # noqa: BLE001 - singular designs etc.: try the next optimizer/model
                    tried.append(f"{name}: {type(e).__name__}")
        msgs = list(dict.fromkeys(str(x.message).split("\n")[0] for x in w))
        if fit is None or not fit.converged:
            tried.append(f"{name}: did not converge")
            continue
        b, se = float(fit.params["x_z"]), float(fit.bse["x_z"])
        q = stats.norm.ppf(1 - (1 - ci) / 2)
        cov = fit.cov_re
        slope_var = float(cov.loc["x_z", "x_z"]) if "x_z" in getattr(cov, "index", []) else np.nan
        # messages from optimizers that were retried before this converged fit are not about the final model
        warn = [x for x in msgs if not any(k in x.lower() for k in ("converge", "retrying", "optimization"))]
        if tried:
            warn.append("simpler model used; not fitted: " + "; ".join(tried))
        if np.isfinite(slope_var) and slope_var < 1e-8:
            warn.append("patient slope variance at 0 (boundary)")
        warn += _few(n_p)
        out.update(estimate=b, se=se, ci_low=b - q * se, ci_high=b + q * se, p=float(fit.pvalues["x_z"]),
                   model=name, slope_sd=float(np.sqrt(slope_var)) if np.isfinite(slope_var) else np.nan,
                   shaft_var=float(fit.vcomp[0]) if len(getattr(fit, "vcomp", [])) else np.nan,
                   converged=True, warnings=warn)
        return out
    out["warnings"] = ["no mixed model could be fitted: " + "; ".join(tried)]
    return out


# ------------------------------------------------------------------------------------- between patients

def between_patient(d: pd.DataFrame, ci: float = 0.95) -> dict[str, Any]:
    """Correlation of patient means (thickness measure vs log10 spike rate); n = patients."""
    m = d.groupby("subject").agg(x=("x", "mean"), y=("y", "mean"))
    n = len(m)
    out = {"r": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan, "n_patients": n,
           "n_contacts": len(d), "method": "Pearson r of patient means, Fisher z interval (n = patients)",
           "warnings": [], "means": m.reset_index()}
    if n < 4 or m.x.std() == 0 or m.y.std() == 0:
        out["warnings"] = [f"{n} patients: too few for a between-patient correlation"]
        return out
    r = float(np.corrcoef(m.x, m.y)[0, 1])
    z, se, q = np.arctanh(np.clip(r, -0.999999, 0.999999)), 1 / np.sqrt(n - 3), stats.norm.ppf(1 - (1 - ci) / 2)
    out.update(r=r, ci_low=float(np.tanh(z - q * se)), ci_high=float(np.tanh(z + q * se)),
               p=float(2 * stats.norm.sf(abs(z / se))),
               warnings=["between-patient differences mix thickness with everything else that differs between "
                         "patients (age, disease, medication, sampling)"] + _few(n))
    return out


# --------------------------------------------------------------------------------------------- count model

def _nb_alpha(y: np.ndarray, mu: np.ndarray) -> float:
    """Negative binomial dispersion by the Cameron–Trivedi auxiliary regression: ((y−μ)² − y)/μ = α·μ."""
    t = ((y - mu) ** 2 - y) / mu
    return float(max((mu * t).sum() / (mu ** 2).sum(), 1e-6))


def gee_nb(d: pd.DataFrame, counts: pd.DataFrame, ci: float = 0.95) -> dict[str, Any]:
    """Negative binomial GEE on window counts: ``n_spikes ~ x_z + patient``, offset log(minutes), exchangeable
    working correlation within patient. Returns the rate ratio per within-patient SD of the thickness measure."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    w = counts.merge(d[["subject", "contact_id", "x_z"]], on=["subject", "contact_id"], how="inner")
    w = w[w["minutes"] > 0].reset_index(drop=True)
    n_p = int(w["subject"].nunique()) if len(w) else 0
    out: dict[str, Any] = {"rate_ratio": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan, "beta": np.nan,
                           "se": np.nan, "alpha": np.nan, "n_patients": n_p,
                           "n_contacts": int(w[["subject", "contact_id"]].drop_duplicates().shape[0]) if len(w) else 0,
                           "n_windows": len(w), "cov_type": "", "warnings": []}
    if n_p < 2:
        out["warnings"] = ["fewer than 2 patients with spike counts"]
        return out
    form = "n_spikes ~ x_z + C(subject)"
    off = np.log(w["minutes"].to_numpy(float))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            pois = smf.glm(form, w, family=sm.families.Poisson(), offset=off).fit()
            alpha = _nb_alpha(w["n_spikes"].to_numpy(float), pois.fittedvalues.to_numpy(float))
            model = smf.gee(form, "subject", w, family=sm.families.NegativeBinomial(alpha=alpha),
                            cov_struct=sm.cov_struct.Exchangeable(), offset=off)
            fit, cov_type = None, ""
            for ct in ("bias_reduced", "robust"):
                try:
                    fit, cov_type = model.fit(cov_type=ct), ct
                    break
                except Exception:  # noqa: BLE001 - fall back to the ordinary sandwich
                    continue
        except Exception as e:  # noqa: BLE001
            out["warnings"] = [f"model could not be fitted: {type(e).__name__}: {e}"]
            return out
    if fit is None:
        out["warnings"] = ["model could not be fitted"]
        return out
    b, se = float(fit.params["x_z"]), float(fit.bse["x_z"])
    q = stats.norm.ppf(1 - (1 - ci) / 2)
    msgs = list(dict.fromkeys(str(x.message).split("\n")[0] for x in caught))
    out.update(rate_ratio=float(np.exp(b)), ci_low=float(np.exp(b - q * se)), ci_high=float(np.exp(b + q * se)),
               p=float(fit.pvalues["x_z"]), beta=b, se=se, alpha=alpha,
               cov_type={"bias_reduced": "sandwich with Mancl–DeRouen small-sample correction",
                         "robust": "sandwich (robust)"}[cov_type],
               warnings=msgs[:3] + _few(n_p))
    return out


# ------------------------------------------------------------------------------ sensitivity, leave-one-out

def _pooled_for(contacts: pd.DataFrame, counts: pd.DataFrame, measure: str, n_boot: int, seed: int,
                within: str = WITHIN) -> dict:
    d = prepare(contacts, counts, measure, within=within)
    if d.empty or d["subject"].nunique() < 2:
        return {"r": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_patients": int(d["subject"].nunique()),
                "n_contacts": len(d), "tau2": np.nan, "i2": np.nan}
    return pooled_r(per_patient_r(d, n_boot, seed))


def sensitivity(contacts: pd.DataFrame, counts: pd.DataFrame, radii: pd.DataFrame | None = None,
                n_boot: int = 1000, seed: int = 0, within: str = WITHIN) -> pd.DataFrame:
    """Pooled within-patient correlation for each thickness measure, two ways:

    * ``region-relative``: (value − region mean) / region SD, analysed as the primary (``within``);
    * ``raw``: thickness in mm, centred within patient only, i.e. with region ignored (shows the region confound).

    One further row repeats the primary measure centred within patient only (``within="patient"``), which shows
    how much region still leaks in when spike rate is not centred within region. ``radii``: optional table
    (subject, contact_id, ``thickness_r<r>mm``) from :func:`radius_sensitivity` or the SYNTHETIC cohort.
    """
    c = contacts.copy()
    variants = {k: v for k, v in THICKNESS_VARIANTS.items() if k != PRIMARY}
    if radii is not None and len(radii):
        rc = [x for x in radii.columns if x.startswith("thickness_r") and x.endswith("mm")]
        c = c.merge(radii[["subject", "contact_id"] + rc], on=["subject", "contact_id"], how="left")
        for x in rc:
            r = float(x[len("thickness_r"):-2])
            if r != 5.0:
                variants[x] = f"{r:g} mm geodesic disc, mean"
    rows = []
    keys = ("r", "ci_low", "ci_high", "n_patients", "n_contacts", "tau2", "i2")
    for col, label in variants.items():
        if col not in c or not np.isfinite(c[col].astype(float)).any():
            rows += [{"variant": col, "label": label, "scale": s, "within": w, "r": np.nan, "ci_low": np.nan,
                      "ci_high": np.nan, "n_patients": 0, "n_contacts": 0, "tau2": np.nan, "i2": np.nan,
                      "note": "not available"} for s, w in (("raw", "patient"), ("region-relative", within))]
            continue
        c[f"{col}__rel"] = region_relative(c, col)
        for scale, m, w in (("raw", col, "patient"), ("region-relative", f"{col}__rel", within)):
            res = _pooled_for(c, counts, m, n_boot, seed, w)
            rows.append({"variant": col, "label": label, "scale": scale, "within": w,
                         **{k: res.get(k) for k in keys},
                         "note": "primary" if (col == "thickness_mm" and scale == "region-relative") else ""})
    if within != "patient":
        res = _pooled_for(c.assign(**{PRIMARY: region_relative(c, "thickness_mm")}), counts, PRIMARY, n_boot, seed,
                          "patient")
        rows.append({"variant": "thickness_mm|patient_only", "label": "5 mm geodesic disc, mean; spike rate not "
                     "centred within region", "scale": "region-relative", "within": "patient",
                     **{k: res.get(k) for k in keys}, "note": "region not centred"})
    return pd.DataFrame(rows)


def leave_one_out(per_patient: pd.DataFrame) -> pd.DataFrame:
    """Pooled correlation recomputed with each patient left out in turn."""
    rows = []
    for s in per_patient["subject"]:
        m = pooled_r(per_patient[per_patient["subject"] != s])
        rows.append({"left_out": s, "r": m["r"], "ci_low": m["ci_low"], "ci_high": m["ci_high"],
                     "n_patients": m["n_patients"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------- full analysis

def analyse(contacts: pd.DataFrame, counts: pd.DataFrame, measure: str = PRIMARY,
            radii: pd.DataFrame | None = None, n_boot: int = 2000, seed: int = 0,
            synthetic: bool = False, within: str = WITHIN) -> dict[str, Any]:
    """Every estimate for the thickness-vs-spikes figure, plus a tidy statistics table."""
    d = prepare(contacts, counts, measure, within=within)
    pp = per_patient_r(d, n_boot, seed) if len(d) else pd.DataFrame(
        columns=["subject", "n_contacts", "n_shafts", "r", "ci_low", "ci_high", "fisher_z", "var_z"])
    res = {"measure": measure, "data": d, "per_patient": pp, "synthetic": synthetic,
           "pooled": pooled_r(pp) if len(pp) else pooled_r(pp.assign(fisher_z=[], var_z=[])),
           "mixed": mixed_model(d), "between": between_patient(d), "gee": gee_nb(d, counts),
           "sensitivity": sensitivity(contacts, counts, radii, max(200, n_boot // 2), seed, within),
           "within": within, "single_region_contacts": d.attrs.get("single_region_contacts", 0),
           "loo": leave_one_out(pp) if len(pp) > 2 else pd.DataFrame(columns=["left_out", "r", "ci_low",
                                                                             "ci_high", "n_patients"]),
           "n_patients": int(d["subject"].nunique()), "n_contacts": len(d), "dropped": d.attrs.get("dropped", {}),
           "seed": seed, "n_boot": n_boot}
    res["stats"] = statistics_table(res)
    return res


def statistics_table(res: dict[str, Any]) -> pd.DataFrame:
    """One row per estimate: what was estimated, on which scale, with interval, counts and warnings."""
    m, p, b, g = res["mixed"], res["pooled"], res["between"], res["gee"]
    syn = bool(res.get("synthetic"))
    lab = THICKNESS_VARIANTS.get(res["measure"], res["measure"])
    loo = res["loo"]
    rows = [
        {"analysis": "pooled within-patient correlation", "estimate": p["r"], "ci_low": p["ci_low"],
         "ci_high": p["ci_high"], "p": p["p"], "scale": "Pearson r", "n_patients": p["n_patients"],
         "n_contacts": p["n_contacts"], "tau2": p["tau2"], "i2": p["i2"],
         "method": p["method"] + "; per-patient intervals from a shaft-cluster bootstrap",
         "warnings": "; ".join(_few(p["n_patients"]))},
        {"analysis": "linear mixed model", "estimate": m["estimate"], "ci_low": m["ci_low"], "ci_high": m["ci_high"],
         "p": m["p"], "scale": "SD of log10 rate per within-patient SD of thickness", "n_patients": m["n_patients"],
         "n_contacts": m["n_contacts"], "tau2": m["slope_sd"] ** 2 if np.isfinite(m["slope_sd"]) else np.nan,
         "i2": np.nan, "method": f"REML; {m['model']}", "warnings": "; ".join(m["warnings"])},
        {"analysis": "between-patient correlation", "estimate": b["r"], "ci_low": b["ci_low"], "ci_high": b["ci_high"],
         "p": b["p"], "scale": "Pearson r of patient means", "n_patients": b["n_patients"],
         "n_contacts": b["n_contacts"], "tau2": np.nan, "i2": np.nan, "method": b["method"],
         "warnings": "; ".join(b["warnings"])},
        {"analysis": "negative binomial GEE on counts", "estimate": g["rate_ratio"], "ci_low": g["ci_low"],
         "ci_high": g["ci_high"], "p": g["p"], "scale": "rate ratio per within-patient SD of thickness",
         "n_patients": g["n_patients"], "n_contacts": g["n_contacts"], "tau2": np.nan, "i2": np.nan,
         "method": f"offset log(minutes); exchangeable within patient; patient fixed effects; alpha "
                   f"{g['alpha']:.3g}; {g['cov_type']}; {g['n_windows']} windows",
         "warnings": "; ".join(g["warnings"])},
    ]
    if len(loo):
        rows.append({"analysis": "leave-one-patient-out range (pooled r)", "estimate": np.nan,
                     "ci_low": float(loo["r"].min()), "ci_high": float(loo["r"].max()), "p": np.nan,
                     "scale": "Pearson r (lowest and highest)", "n_patients": p["n_patients"],
                     "n_contacts": p["n_contacts"], "tau2": np.nan, "i2": np.nan,
                     "method": "pooled correlation recomputed without each patient", "warnings": ""})
    for _, s in res["sensitivity"].iterrows():
        rows.append({"analysis": f"sensitivity: {s['label']}, {s['scale']}, {WITHIN_LABEL[s['within']]}",
                     "estimate": s["r"],
                     "ci_low": s["ci_low"], "ci_high": s["ci_high"], "p": np.nan, "scale": "Pearson r (pooled)",
                     "n_patients": s["n_patients"], "n_contacts": s["n_contacts"], "tau2": s["tau2"], "i2": s["i2"],
                     "method": "as the pooled within-patient correlation", "warnings": s.get("note", "")})
    for _, r in res["per_patient"].iterrows():
        rows.append({"analysis": f"per-patient correlation: {r['subject']}", "estimate": r["r"],
                     "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p": np.nan, "scale": "Pearson r",
                     "n_patients": 1, "n_contacts": r["n_contacts"], "tau2": np.nan, "i2": np.nan,
                     "method": r["ci_method"], "warnings": r.get("note", "")})
    t = pd.DataFrame(rows)
    t.insert(1, "thickness_measure", lab)
    t.insert(2, "centred", WITHIN_LABEL.get(res.get("within", WITHIN), ""))
    t["synthetic"] = syn
    return t


# ------------------------------------------------------------------------------------- radius sensitivity

def disc_radius_table(mg, thickness: np.ndarray, valid: np.ndarray, labels: np.ndarray | None,
                      vertices: Any, radii: tuple[float, ...] = RADII, gcfg: dict | None = None) -> pd.DataFrame:
    """Geodesic-disc thickness at each radius for the given anchor vertices (NaN where coverage fails)."""
    from ..electrodes import geodesic
    g = dict(gcfg or {})
    rows = []
    for v in np.asarray(vertices, int):
        row = {"nearest_vertex": int(v)}
        for r in radii:
            s = geodesic.sample_disc(mg, int(v), thickness, valid, {**g, "radius_mm": float(r)}, labels)
            row[f"thickness_r{r:g}mm"] = s["local_thickness_mm"] if s["coverage_ok"] else np.nan
            row[f"coverage_ok_r{r:g}mm"] = bool(s["coverage_ok"])
        rows.append(row)
    return pd.DataFrame(rows)


def radius_sensitivity(cfg: dict, rec, radii: tuple[float, ...] = RADII) -> pd.DataFrame:
    """Re-sample the geodesic disc at several radii for one patient's eligible contacts (real data).

    Reads ``electrodes/electrode_mapping.csv`` (anchor vertex and hemisphere) and the patient's surfaces through
    the same cached loader as the mapping pipeline, so the 5 mm column reproduces the mapped thickness.
    """
    from ..config import output_dir
    from ..electrodes import pipeline
    p = output_dir(cfg, rec.subject, create=False) / "electrodes" / "electrode_mapping.csv"
    if not p.exists():
        raise FileNotFoundError(f"{rec.subject}: no electrode_mapping.csv (map the electrodes first)")
    mp = pd.read_csv(p)
    el = mp[mp["eligible"].astype(str).str.lower().eq("true")]
    ss = pipeline.surfaces(cfg, rec.recon_dir)
    parts = []
    for h, g in el.groupby("hemisphere"):
        hd = ss.hemis[h]
        t = disc_radius_table(ss.graphs[h], hd.thickness, hd.valid, hd.annot.labels,
                              g["nearest_vertex"].astype(int).to_numpy(), radii, cfg.get("geodesic", {}))
        t.insert(0, "contact_id", g["contact_id"].to_numpy())
        parts.append(t)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["contact_id"])
    out.insert(0, "subject", rec.subject)
    return out


def radius_file(cfg: dict, subject: str) -> Path:
    from ..config import output_dir
    return output_dir(cfg, subject, create=False) / "structure_function" / "radius_sensitivity.csv"


def load_radius_sensitivity(cfg: dict, subjects: list[str]) -> pd.DataFrame:
    parts = [pd.read_csv(p) for s in subjects if (p := radius_file(cfg, s)).exists()]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
