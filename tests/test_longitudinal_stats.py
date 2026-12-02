"""Longitudinal research statistics: checked against hand-computed values, independent implementations and
SYNTHETIC data with known injected effects. All data here are SYNTHETIC."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from urneuro import longitudinal_stats as ls
from urneuro import synthetic

warnings.filterwarnings("ignore", module="statsmodels")


def _thick(rows):
    """Long thickness table from (subject, tp, date, hemi, region, value) tuples."""
    return pd.DataFrame([{"subject": s, "timepoint": t, "acquisition_date": d, "stream": "longitudinal",
                          "base": f"{s}_base", "hemisphere": h, "region": r, "mean_thickness_mm": v,
                          "build": "freesurfer-SYNTHETIC"} for s, t, d, h, r, v in rows])


# ------------------------------------------------------------------------------------------ corrections

def test_bh_and_holm_hand_computed():
    p = [0.01, 0.04, 0.03, 0.005]
    # BH: sorted 0.005,0.01,0.03,0.04 → ×4/rank = 0.02,0.02,0.04,0.04 (monotone from the top)
    assert ls.adjust_pvalues(p, "bh") == pytest.approx([0.02, 0.04, 0.04, 0.02])
    # Holm: 0.005×4=0.02, 0.01×3=0.03, 0.03×2=0.06, 0.04×1=0.04 → running max 0.02,0.03,0.06,0.06
    assert ls.adjust_pvalues(p, "holm") == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_corrections_match_statsmodels_and_ignore_nan():
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(0)
    p = np.r_[rng.uniform(0, 1, 40) ** 3, np.nan, np.nan]
    for ours, theirs in (("bh", "fdr_bh"), ("holm", "holm")):
        adj = ls.adjust_pvalues(p, ours)
        ref = multipletests(p[:40], method=theirs)[1]
        assert adj[:40] == pytest.approx(ref, abs=1e-12)
        assert np.isnan(adj[40:]).all()                   # missing p stays missing and is not counted


# ------------------------------------------------------------------------------------------ paired change

def test_paired_change_hand_computed_and_nothing_filled():
    th = _thick([("SYNTHA", "a1", "2020-01-01", "lh", "insula", 3.00), ("SYNTHA", "a2", "2022-01-01", "lh", "insula", 2.90),
                 ("SYNTHA", "a1", "2020-01-01", "lh", "precentral", 2.50),           # missing at follow-up
                 ("SYNTHB", "b1", "2019-06-01", "lh", "insula", 2.80), ("SYNTHB", "b2", "2020-06-01", "lh", "insula", 2.83)])
    ch = ls.paired_change(th)
    a = ch.query("subject == 'SYNTHA'").iloc[0]
    yrs = 731 / 365.25                                       # 2020 is a leap year
    assert a["interval_years"] == pytest.approx(yrs)
    assert a["absolute_change_mm"] == pytest.approx(-0.10)
    assert a["annualized_change_mm_per_year"] == pytest.approx(-0.10 / yrs)
    assert a["percent_change"] == pytest.approx(100 * -0.10 / 3.0)
    assert "SYNTHA:lh.precentral" in ch.attrs["missing"]
    assert len(ch.query("region == 'precentral'")) == 0     # left out, not filled
    assert ch.query("subject == 'SYNTHB'").iloc[0]["absolute_change_mm"] == pytest.approx(0.03)


def test_paired_change_timepoint_choice_and_skips():
    th = _thick([("SYNTHA", t, d, "lh", "insula", v) for t, d, v in
                 (("a3", "2023-01-01", 2.7), ("a1", "2020-01-01", 3.0), ("a2", "2021-01-01", 2.9))])
    mid = ls.paired_change(th, 0, 1).iloc[0]                  # ordered by date, not by input order
    assert (mid["baseline_tp"], mid["followup_tp"]) == ("a1", "a2")
    assert ls.paired_change(th, 1, 2).iloc[0]["absolute_change_mm"] == pytest.approx(-0.2)
    mixed = th.assign(stream=["longitudinal", "cross-sectional", "longitudinal"])
    out = ls.paired_change(mixed)
    assert out.empty and "mixed" in out.attrs["skipped"]["SYNTHA"]
    assert "only 3" in ls.paired_change(th, 0, 5).attrs["skipped"]["SYNTHA"]


# --------------------------------------------------------------------------------------- analysis A

def _change(values, region="insula"):
    return pd.DataFrame({"subject": [f"SYNTH{i}" for i in range(len(values))], "hemisphere": "lh", "region": region,
                         "annualized_change_mm_per_year": values, "interval_years": 2.0})


def test_regional_t_ci_matches_hand_and_scipy():
    r = ls.regional_change(_change([-0.1, -0.2, -0.3]), n_boot=0)[0]
    # mean −0.2, sd 0.1, se 0.1/√3, t(0.975, 2) = 4.302653
    half = 4.302652729911275 * 0.1 / np.sqrt(3)
    assert r.estimate == pytest.approx(-0.2)
    assert (r.ci_low, r.ci_high) == pytest.approx((-0.2 - half, -0.2 + half))
    assert r.p == pytest.approx(stats.ttest_1samp([-0.1, -0.2, -0.3], 0).pvalue)
    assert r.diagnostics["cohens_dz"] == pytest.approx(-2.0)
    assert r.n_patients == 3 and r.n_observations == 3


def test_too_few_patients_described_not_tested():
    r = ls.regional_change(_change([-0.1, -0.2]), min_patients=3)[0]
    assert r.estimate == pytest.approx(-0.15) and np.isnan(r.p) and np.isnan(r.ci_low)
    assert r.survives_correction is None and "not tested" in r.warnings[0]


def test_t_ci_coverage_is_nominal():
    rng = np.random.default_rng(42)
    hits = 0
    for _ in range(400):
        r = ls.regional_change(_change(rng.normal(-0.02, 0.03, 8)), n_boot=0)[0]
        hits += r.ci_low <= -0.02 <= r.ci_high
    assert 0.92 <= hits / 400 <= 0.98                        # 95% ± ~3 binomial SE


def test_bootstrap_ci_close_to_t_ci_for_normal_data():
    x = np.random.default_rng(1).normal(-0.02, 0.03, 40)
    r = ls.regional_change(_change(x), ci_method="bootstrap", n_boot=4000)[0]
    t_lo = x.mean() - stats.t.ppf(0.975, 39) * x.std(ddof=1) / np.sqrt(40)
    assert r.ci_low == pytest.approx(t_lo, abs=0.15 * (x.mean() - t_lo))


def test_correction_applied_across_regions():
    ch = pd.concat([_change(np.random.default_rng(i).normal(m, 0.02, 10), f"r{i}")
                    for i, m in enumerate([-0.05, 0.0, 0.001])])
    res = ls.regional_change(ch, correction="holm", n_boot=0)
    ref = ls.adjust_pvalues([r.p for r in res], "holm")
    assert [r.p_adjusted for r in res] == pytest.approx(list(ref))
    assert all(r.p_adjusted >= r.p for r in res)


# --------------------------------------------------------------------------------------- mixed models

def _balanced(n=10, slope_sd=0.0, seed=3, intervals=None):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        a, dlt = rng.normal(2.5, 0.2), rng.normal(-0.05, 0.03)
        iv = 1.0 if intervals is None else intervals[i]
        rows += [("SYNTH%02d" % i, f"t{i}a", "2020-01-01", "lh", "insula", a),
                 ("SYNTH%02d" % i, f"t{i}b", str((pd.Timestamp("2020-01-01") + pd.Timedelta(days=iv * 365.25)).date()),
                  "lh", "insula", a + dlt * iv)]
    return _thick(rows)


def test_mixedlm_equals_paired_comparison_in_balanced_design():
    th = _balanced()
    b = ls.trajectory_model(th, "lh", "insula")
    ch = ls.paired_change(th)
    # dates round to whole days, so use the realised years for the paired estimate
    d = ch["absolute_change_mm"] / ch["interval_years"]
    a = ls.regional_change(ch, n_boot=0)[0]
    assert b.estimate == pytest.approx(d.mean(), abs=1e-8)
    assert b.estimate == pytest.approx(a.estimate, abs=1e-8)
    se_paired = d.std(ddof=1) / np.sqrt(len(d))
    se_mixed = (b.ci_high - b.ci_low) / (2 * 1.959963984540054)
    assert se_mixed == pytest.approx(se_paired, rel=1e-3)


def test_mixedlm_matches_ols_without_patient_variance():
    import statsmodels.formula.api as smf
    rng = np.random.default_rng(5)
    rows = []
    for i in range(15):                               # no patient-level variation at all: one common intercept
        for k, y in enumerate([0.0, rng.uniform(0.5, 3.0)]):
            rows.append(("SYNTH%02d" % i, f"t{i}{k}", str((pd.Timestamp("2020-01-01") + pd.Timedelta(days=y * 365.25)).date()),
                         "lh", "insula", 2.5 - 0.03 * y + rng.normal(0, 0.02)))
    th = _thick(rows)
    b = ls.trajectory_model(th, "lh", "insula")
    d = b.extra["data"]
    ols = smf.ols("mean_thickness_mm ~ years", d).fit()
    assert b.diagnostics["random_intercept_variance"] < 1e-8      # boundary: no patient variance
    assert b.estimate == pytest.approx(ols.params["years"], abs=1e-6)


def test_trajectory_needs_three_patients():
    th = _balanced(n=2)
    r = ls.trajectory_model(th, "lh", "insula")
    assert not r.estimated and "need ≥3 patients" in r.warnings[0]
    assert "Not estimated" in r.summary()


# --------------------------------------------------------------------------------- contacts and nesting

def test_decompose_within_between():
    df = pd.DataFrame({"subject": ["a", "a", "b", "b", "b"], "x": [1.0, 3.0, 10.0, 11.0, 12.0]})
    out = ls.decompose_within_between(df, "x")
    assert out.groupby("subject")["x_within"].sum().abs().max() < 1e-12
    assert list(out["x_within"]) == pytest.approx([-1, 1, -1, 0, 1])
    # patient means 2 and 11, centred on their mean 6.5 (each patient counts once)
    assert list(out["x_between"]) == pytest.approx([-4.5, -4.5, 4.5, 4.5, 4.5])


def test_aggregate_contacts_thresholds_and_categories():
    c = pd.DataFrame({"subject": "SYNTHA", "contact_id": list("ABCDEF"), "hemisphere": "lh",
                      "anatomical_region": ["insula", "insula", "precentral", "precentral", "cuneus", "cuneus"],
                      "dist_mid_vertex_mm": [1.0, 6.0, 0.5, 1.0, 1.0, 2.0],
                      "spike_rate_per_min": [0.2, 9.0, 2.0, 4.0, 0.1, 0.3],
                      "ictal_contact": ["", "onset", "", "", "", ""], "spike_maximal": ""})
    r = ls.aggregate_contacts(c, distance_threshold_mm=3.0, spike_threshold=1.0).set_index("region")
    assert r.loc["insula", "category"] == "non_spiking"       # the onset contact is 6 mm away: not used
    assert r.loc["insula", "n_contacts_too_far"] == 1
    assert r.loc["precentral", "category"] == "irritative" and r.loc["precentral", "spike_rate"] == pytest.approx(3.0)
    assert r.loc["cuneus", "category"] == "non_spiking"
    r7 = ls.aggregate_contacts(c, 7.0, 1.0, agg="max").set_index("region")
    assert r7.loc["insula", "category"] == "soz" and r7.loc["precentral", "spike_rate"] == pytest.approx(4.0)
    labels_only = c.drop(columns="spike_rate_per_min")
    r_lab = ls.aggregate_contacts(labels_only, 3.0).set_index("region")
    assert set(r_lab["category"]) == {"unlabelled"}         # unmentioned ≠ uninvolved


def test_mad_outliers_hand():
    x = np.array([1.0, 1.1, 0.9, 1.0, 5.0])
    assert ls.mad_outliers(x).tolist() == [False, False, False, False, True]
    assert not ls.mad_outliers(np.ones(5)).any()                 # MAD 0 → nothing flagged


# ------------------------------------------------------------------------- known synthetic effects recovered

@pytest.fixture(scope="module")
def cohort():
    return synthetic.research_cohort(n_patients=16, seed=11)


def _sf(c, dist=3.0):
    ch = ls.paired_change(c["thickness"])
    return ch, ls.structure_function_table(ch, ls.aggregate_contacts(c["contacts"], dist, 1.0))


def test_within_patient_spike_effect_recovered(cohort):
    _, sf = _sf(cohort)
    res = ls.change_vs_spikes(sf, synthetic=True)
    w, b = res["within"], res["between"]
    assert w.ci_low <= -0.004 <= w.ci_high and w.ci_excludes_zero
    assert b.ci_low <= 0.0 <= b.ci_high                      # no between-patient effect was injected
    assert w.n_patients == 16 and w.n_contacts == sf["n_contacts"].sum()
    assert "SYNTHETIC DEMONSTRATION" in w.summary() and "not evidence of cause" in w.summary()


def test_within_ci_coverage_over_seeds():
    hits = n = 0
    for seed in range(25):
        c = synthetic.research_cohort(n_patients=10, seed=100 + seed)
        w = ls.change_vs_spikes(_sf(c)[1])["within"]
        if w.estimated:
            n += 1
            hits += w.ci_low <= -0.004 <= w.ci_high
    assert n >= 23 and hits / n >= 0.8                       # Wald CIs with 10 patients: near, not above, nominal


def test_no_effect_is_not_manufactured():
    c = synthetic.research_cohort(n_patients=16, seed=11, spike_effect_within=0.0)
    w = ls.change_vs_spikes(_sf(c)[1])["within"]
    assert w.ci_low <= 0.0 <= w.ci_high


def test_category_contrasts_follow_injected_spiking(cohort):
    _, sf = _sf(cohort)
    res = {r.term: r for r in ls.category_contrasts(sf, synthetic=True)}
    assert set(res) == {"soz", "irritative"}
    assert res["soz"].estimate < res["irritative"].estimate < 0      # more spiking → more thinning (injected)
    assert all(r.p_adjusted >= r.p for r in res.values()) and res["soz"].correction == "holm"


def test_qc_exclusion_removes_acquisition_bias():
    c = synthetic.research_cohort(n_patients=12, seed=4, acquisition_bias=-0.2, slope_sd=0.0)
    ch = ls.paired_change(c["thickness"])
    bad = c["truth"]["acquisition_mismatch_subjects"]
    kept = ls.apply_qc_exclusion(ch, c["qc"], True)
    assert set(ch["subject"]) - set(kept["subject"]) == set(bad)
    # the measured excess change of the mismatched subjects is the injected bias per year of their interval
    tr = c["truth"]["regions"].set_index(["subject", "hemisphere", "region"])["true_annualized_change"]
    resid = ch.set_index(["subject", "hemisphere", "region"])["absolute_change_mm"] - \
        tr.reindex(ch.set_index(["subject", "hemisphere", "region"]).index) * ch["interval_years"].to_numpy()
    by = resid.groupby(level=0).mean()
    assert by[bad].mean() == pytest.approx(-0.2, abs=0.02)
    assert by.drop(bad).abs().max() < 0.02


def test_leave_one_patient_out_and_robustness(cohort):
    ch, sf = _sf(cohort)
    fit = lambda t: ls.change_vs_spikes(t)["within"]   # noqa: E731
    lopo = ls.leave_one_patient_out(sf, fit)
    assert len(lopo) == 16 and (lopo["n_patients"] == 15).all()
    rob = ls.robustness(ch, cohort["contacts"], cohort["qc"], fit_table=fit)
    kinds = set(rob["kind"])
    assert {"main", "QC", "outliers", "electrode assignment", "leave-one-patient-out"} <= kinds
    qc_row = rob[rob["kind"] == "QC"].iloc[0]
    assert qc_row["n_patients"] == 16 - len(cohort["truth"]["acquisition_mismatch_subjects"])
    assert np.sign(rob["estimate"]).eq(-1).all()             # strong injected effect: no sign flip


# --------------------------------------------------------------------------- end to end through FreeSurfer files

def test_end_to_end_from_freesurfer_like_outputs(cfg, tmp_path):
    from urneuro import longitudinal
    subjects = {}
    for i, drop in enumerate([-0.10, -0.12, -0.08]):
        s = f"SYNTHE{i}"
        block = synthetic.write_longitudinal_demo(tmp_path / s, s, level=2, offsets=(0.0, 0.0),
                                                  region_offsets=(None, {"precentral": drop}))
        subjects[s] = block
    cfg["subjects"] = subjects
    co = ls.cohort_from_config(cfg)
    assert set(co["qc"]["subject"]) == set(subjects) and co["synthetic"]
    ch = ls.paired_change(co["thickness"])
    pre = ch[(ch["region"] == "precentral") & (ch["hemisphere"] == "lh")].set_index("subject")
    assert pre["absolute_change_mm"].to_dict() == pytest.approx(
        {"SYNTHE0": -0.10, "SYNTHE1": -0.12, "SYNTHE2": -0.08}, abs=1.5e-3)   # stats rounded to 3 decimals
    res = {r.region: r for r in ls.regional_change(ch, "absolute", n_boot=0)}
    assert res["lh.precentral"].estimate == pytest.approx(-0.10, abs=1.5e-3)
    assert res["lh.insula"].estimate == pytest.approx(0.0, abs=1.5e-3)
    # an acquisition change at one subject's follow-up is carried into the QC table and can be excluded
    log = tmp_path / "SYNTHE1" / "SYNTHE1_tp2" / "scripts" / "recon-all.log"
    log.write_text("Volume information for /x/mri/rawavg.mgz\n    dimensions: 256 x 182 x 256\n"
                   "   voxel sizes: 0.880000, 1.200000, 0.880000\nOrientation   : LAS\n")
    co = ls.cohort_from_config(cfg)
    assert co["qc"].set_index("subject").loc["SYNTHE1", "acquisition_settings_match"] == False   # noqa: E712
    kept = ls.apply_qc_exclusion(ls.paired_change(co["thickness"]), co["qc"], True)
    assert set(kept["subject"]) == {"SYNTHE0", "SYNTHE2"}
    assert longitudinal.plan(cfg, "SYNTHE0")["base_status"] == "Complete"
