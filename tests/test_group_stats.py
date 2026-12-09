"""Group differences page statistics, on SYNTHETIC groups with known differences (no patient data)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from urneuro import group_stats as gs

RNG = np.random.default_rng(7)


def _cohort(n_a=40, n_b=40, shift_region="insula", shift=0.25, sd=0.10, n_regions=6, seed=7):
    """Two groups; one region thinner by ``shift`` mm in group 'case' at the last scan; others identical."""
    rng = np.random.default_rng(seed)
    regions = ["insula", "cuneus", "fusiform", "lingual", "precuneus", "superiorfrontal"][:n_regions]
    rows, covs = [], []
    for i in range(n_a + n_b):
        s, grp = f"S{i:03d}", ("case" if i < n_a else "control")
        covs.append(dict(subject=s, group=grp, age=rng.normal(25 if grp == "case" else 26, 2),
                         sex="female" if rng.random() < (0.3 if grp == "case" else 0.5) else "male"))
        for h in ("lh", "rh"):
            base = {r: 2.6 + rng.normal(0, sd) for r in regions}
            for r in regions:
                fu = base[r] - 0.03 + rng.normal(0, sd / 4) - (shift if (grp == "case" and r == shift_region and h == "lh") else 0)
                rows.append(dict(subject=s, hemisphere=h, region=r, baseline_mm=base[r], followup_mm=fu,
                                 annualized_change_mm_per_year=(fu - base[r]) / 3))
            hm = np.mean([x["followup_mm"] for x in rows[-len(regions):]])
            hb = np.mean([x["baseline_mm"] for x in rows[-len(regions):]])
            rows.append(dict(subject=s, hemisphere=h, region=gs.HEMI_MEAN, baseline_mm=hb, followup_mm=hm,
                             annualized_change_mm_per_year=(hm - hb) / 3))
    return pd.DataFrame(rows), pd.DataFrame(covs)


def test_groups_from_covariates_puts_control_as_reference():
    _, covs = _cohort()
    g = gs.Groups.from_covariates(covs)
    assert (g.comparison, g.reference) == ("case", "control")
    assert len(g.members("case")) == 40


def test_regional_comparison_finds_the_injected_difference_only():
    change, covs = _cohort()
    g = gs.Groups.from_covariates(covs)
    t = gs.compare_regions(gs.values_for(change, "last"), g, correction="bh")
    hit = t[(t.hemisphere == "lh") & (t.region == "insula")].iloc[0]
    assert hit["significant"] and hit["difference"] < 0
    assert abs(hit["difference"] - (-0.25)) < 0.08                       # true shift −0.25 mm
    assert hit["g_low"] < hit["hedges_g"] < hit["g_high"] < 0
    assert t["significant"].sum() <= 2                                   # nothing else (allowing chance)
    # first scan: no difference was injected
    t0 = gs.compare_regions(gs.values_for(change, "first"), g)
    assert not t0[(t0.hemisphere == "lh") & (t0.region == "insula")].iloc[0]["significant"]


def test_welch_matches_scipy_and_hedges_g_is_small_sample_corrected():
    change, covs = _cohort()
    g = gs.Groups.from_covariates(covs)
    v = gs.values_for(change, "last")
    t = gs.compare_regions(v, g)
    row = t[(t.hemisphere == "rh") & (t.region == "cuneus")].iloc[0]
    d = v[(v.hemisphere == "rh") & (v.region == "cuneus")].assign(grp=lambda f: f.subject.map(g.of))
    x, y = d[d.grp == "case"].value, d[d.grp == "control"].value
    ref = stats.ttest_ind(x, y, equal_var=False)
    assert row["p"] == pytest.approx(ref.pvalue, rel=1e-9) and row["t"] == pytest.approx(ref.statistic, rel=1e-9)
    sp = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    d_cohen = (x.mean() - y.mean()) / sp
    assert abs(row["hedges_g"]) < abs(d_cohen) and row["hedges_g"] == pytest.approx(d_cohen * (1 - 3 / (4 * 80 - 9)))


def test_corrections_and_untested_regions():
    change, covs = _cohort(n_a=2, n_b=40)
    g = gs.Groups.from_covariates(covs)
    t = gs.compare_regions(gs.values_for(change, "last"), g, min_per_group=3)
    assert not t["tested"].any() and t["p"].isna().all() and not t["significant"].any()
    p = np.array([0.01, 0.02, np.nan, 0.5])
    assert np.allclose(gs.adjust(p, "bonferroni")[[0, 1, 3]], [0.03, 0.06, 1.0]) and np.isnan(gs.adjust(p, "bonferroni")[2])


def test_missing_values_are_not_filled():
    change, covs = _cohort()
    g = gs.Groups.from_covariates(covs)
    v = gs.values_for(change, "last")
    v.loc[(v.region == "cuneus") & (v.hemisphere == "lh") & v.subject.isin(["S000", "S001"]), "value"] = np.nan
    row = gs.compare_regions(v, g).query("hemisphere == 'lh' and region == 'cuneus'").iloc[0]
    assert row["n_comparison"] == 38 and row["n_reference"] == 40


def test_balance_reports_smd_not_p_values():
    _, covs = _cohort()
    g = gs.Groups.from_covariates(covs)
    b = gs.balance(covs, g)
    age = b[b.variable == "age"].iloc[0]
    x, y = covs[covs.group == "case"].age, covs[covs.group == "control"].age
    assert age["smd"] == pytest.approx((x.mean() - y.mean()) / np.sqrt((x.var() + y.var()) / 2))
    assert "p" not in b.columns and set(b[b.variable == "sex"]["kind"]) == {"category"}
    assert gs.balance_words(0.05) == "well balanced" and gs.balance_words(-0.4) == "notable difference"


def test_whole_cortex_uses_one_value_per_person():
    change, covs = _cohort()
    g = gs.Groups.from_covariates(covs)
    w = gs.whole_cortex(gs.values_for(change, "last"), g)
    assert w["n_comparison"] == 40 and w["n_reference"] == 40 and len(w["values"]) == 80


def test_correlation_recovers_a_known_relationship_and_interval_covers_it():
    x = RNG.normal(0, 1, 200)
    y = 0.5 * x + RNG.normal(0, np.sqrt(1 - 0.25), 200)                 # true r = 0.5
    c = gs.correlate(x, y)
    assert c["low"] < 0.5 < c["high"] and c["n"] == 200 and c["p"] < 1e-6
    assert gs.correlate(x[:3], y[:3])["r"] != gs.correlate(x[:3], y[:3])["r"]   # too few people: NaN
    fit, lo, hi = gs.line_band(x, y, np.linspace(-2, 2, 5))
    assert np.all(lo < fit) and np.all(fit < hi)


def test_time_means_and_headline():
    change, covs = _cohort()
    g = gs.Groups.from_covariates(covs)
    tm = gs.time_means(change, g, "lh", "insula")
    case = tm[tm.group == "case"].set_index("when")
    assert case.loc["last scan", "mean"] < case.loc["first scan", "mean"] - 0.2
    t = gs.compare_regions(gs.values_for(change, "change"), g)
    text = gs.headline(t, g, "change")
    assert "left insula" in text.lower() and "thinned faster" in text


def test_every_figure_builds_from_synthetic_groups():
    from urneuro import group_figures as gf
    change, covs = _cohort()
    g = gs.Groups.from_covariates(covs)
    v = gs.values_for(change, "change")
    t = gs.compare_regions(v, g)
    figs = [gf.age_figure(covs, g, "age"), gf.category_figure(covs, g, "sex"),
            gf.balance_figure(gs.balance(covs, g), g), gf.forest_figure(t, g, 6),
            gf.raincloud_figure(v, g, "lh", "insula", "mm/year"), gf.time_figure(change, g, "lh", "insula")]
    x = covs.set_index("subject")["age"].to_numpy(float)
    y = v[(v.hemisphere == "lh") & (v.region == "insula")].set_index("subject")["value"].reindex(covs["subject"]).to_numpy()
    who = covs["group"].to_numpy()
    figs.append(gf.correlation_figure(x, y, who, g, "age", "change", gs.correlate(x, y)))
    assert all(len(f.data) for f in figs)
    # filled markers exactly for the regions that survive correction (in the plotted top 6)
    shown = t[t["tested"]].reindex(t[t["tested"]]["hedges_g"].abs().sort_values(ascending=False).index).head(6)
    fp = figs[3].data[0]
    assert sum(c != "rgba(0,0,0,0)" for c in fp.marker.color) == int(shown["significant"].sum())
