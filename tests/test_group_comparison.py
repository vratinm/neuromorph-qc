"""Group comparison of longitudinal change (analysis G) and its figure. All data are SYNTHETIC."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from urneuro import longitudinal_figures as lf
from urneuro import longitudinal_stats as ls

warnings.filterwarnings("ignore", module="statsmodels")
REGIONS = ["alpha", "beta", "gamma", ls.HEMI_MEAN]


def _thick(effect=-0.03, n=6, seed=1, years=3.0):
    """Two groups × n subjects × 2 time points × 2 hemispheres × regions; 'user' thins `effect` mm/yr faster."""
    rng = np.random.default_rng(seed)
    rows, groups = [], {}
    d1 = pd.Timestamp("2000-01-01") + pd.Timedelta(days=round(365.25 * years))
    for g in ("control", "user"):
        for i in range(n):
            s = f"{g}{i}"
            groups[s] = g
            base = 2.5 + rng.normal(0, 0.1)
            slope = -0.05 + (effect if g == "user" else 0) + rng.normal(0, 0.01)
            for tp, date, t in (("BL", "2000-01-01", 0.0), ("FU", str(d1.date()), years)):
                for h in ("lh", "rh"):
                    for k, r in enumerate(REGIONS):
                        rows.append(dict(subject=s, timepoint=f"{s}_{tp}", acquisition_date=date, stream="longitudinal",
                                         base=f"{s}_base", build="SYNTHETIC", hemisphere=h, region=r,
                                         mean_thickness_mm=base + 0.1 * k + slope * t + rng.normal(0, 0.003)))
    return pd.DataFrame(rows), groups


def test_reference_defaults_to_control_and_order_is_fixed():
    assert ls.group_levels({"a": "user", "b": "control"}) == ("user", "control")
    assert ls.group_levels({"a": "CB", "b": "HC"}) == ("CB", "HC")     # HC is recognised as the control group
    assert ls.group_levels({"a": "y", "b": "x"}) == ("y", "x")         # no control-like name: first is reference
    assert ls.group_levels({"a": "patient", "b": "Healthy Controls"}) == ("patient", "Healthy Controls")
    assert ls.group_levels({"a": "x", "b": "y"}, reference="y") == ("x", "y")
    with pytest.raises(ValueError):
        ls.group_levels({"a": "x", "b": "y", "c": "z"})


def test_welch_matches_scipy_and_hand_ci():
    rng = np.random.default_rng(3)
    x, y = rng.normal(-0.06, 0.02, 6), rng.normal(-0.05, 0.03, 7)
    w = ls._welch(x, y, 0.95)
    ref = stats.ttest_ind(x, y, equal_var=False)
    assert w["t"] == pytest.approx(ref.statistic) and w["p"] == pytest.approx(ref.pvalue)
    vx, vy = x.var(ddof=1) / 6, y.var(ddof=1) / 7
    df = (vx + vy) ** 2 / (vx ** 2 / 5 + vy ** 2 / 6)
    half = stats.t.ppf(0.975, df) * np.sqrt(vx + vy)
    assert w["low"] == pytest.approx(x.mean() - y.mean() - half) and w["df"] == pytest.approx(df)


def test_regional_group_differences_and_correction():
    th, groups = _thick()
    ch = ls.paired_change(th)
    ch = ch[ch["region"] != ls.HEMI_MEAN]
    res = ls.group_change(ch, groups, noun="subject")
    assert len(res) == 6 and all(r.term == "user − control" for r in res)
    for r in res:                                       # estimate = difference of group means of annualized change
        h, reg = r.region.split(".")
        g = ch[(ch.hemisphere == h) & (ch.region == reg)].assign(grp=lambda d: d.subject.map(groups))
        m = g.groupby("grp")["annualized_change_mm_per_year"].mean()
        assert r.estimate == pytest.approx(m["user"] - m["control"])
    assert np.allclose([r.p_adjusted for r in res], ls.adjust_pvalues([r.p for r in res], "bh"))
    assert all(r.ci_high < 0 for r in res)              # injected −0.03 mm/yr recovered everywhere


def test_overall_uses_one_value_per_subject_and_recovers_effect():
    th, groups = _thick(effect=-0.03)
    o = ls.group_change_overall(ls.paired_change(th), groups, noun="subject")
    assert o.n_patients == 12 and len(o.extra["values"]) == 12
    assert o.ci_low < -0.03 < o.ci_high and o.p < 0.05
    o0 = ls.group_change_overall(ls.paired_change(_thick(effect=0.0, seed=5)[0]), groups)
    assert o0.ci_low < 0 < o0.ci_high                   # no effect injected → interval includes 0


def test_group_by_time_model_equals_difference_in_annualized_change():
    th, groups = _thick()
    m = ls.group_time_model(th, groups, "lh", ls.HEMI_MEAN)
    ch = ls.paired_change(th)
    g = ch[(ch.hemisphere == "lh") & (ch.region == ls.HEMI_MEAN)].assign(grp=lambda d: d.subject.map(groups))
    means = g.groupby("grp")["annualized_change_mm_per_year"].mean()
    assert m.estimate == pytest.approx(means["user"] - means["control"], abs=1e-6)   # balanced, 2 time points
    assert m.ci_low < m.estimate < m.ci_high


def test_subjects_without_a_group_are_left_out_and_reported():
    th, groups = _thick()
    groups = {k: v for k, v in groups.items() if k != "user0"}
    ch = ls.paired_change(th)
    res = ls.group_change(ch[ch.region != ls.HEMI_MEAN], groups, noun="subject")
    assert all(r.n_patients == 11 for r in res) and "1 subject(s) without a group left out" in res[0].warnings


def test_group_figure_panels_colours_and_export(tmp_path):
    th, groups = _thick()
    ch = ls.paired_change(th)
    o = ls.group_change_overall(ch, groups, noun="subject", synthetic=True)
    reg = ls.group_change(ch[ch.region != ls.HEMI_MEAN], groups, noun="subject", synthetic=True)
    usage = pd.Series({s: (10.0 + i if g == "user" else 0.5) for i, (s, g) in enumerate(groups.items())})
    b = lf.group_comparison_figure(o, reg, usage=usage, usage_label="usage score", top_n=4, synthetic=True,
                                   settings={"unit_noun": "subject", "caveat": "test caveat"})
    titles = [a.get_title(loc="left") for a in b.fig.axes]
    assert titles[0].startswith("a") and titles[1].startswith("b  change vs usage score") and "largest 4 of 6" in titles[2]
    leg = {t.get_text() for t in b.fig.axes[1].get_legend().get_texts()}
    assert leg == {"user", "control"}
    text = " ".join(t.get_text() for t in b.fig.texts)
    assert "user vs control" in text and "Caveat: test caveat" in text and "SYNTHETIC" in text
    assert {p.name for p in lf.export(b, tmp_path)} >= {"group_comparison.png", "group_comparison_data.csv"}
    b2 = lf.group_comparison_figure(o, reg, synthetic=True)          # no usage → two panels
    assert len(b2.fig.axes) == 2


def test_group_figure_without_whole_cortex_values_says_so_instead_of_crashing():
    # A cohort with regions but no hemisphere-mean thickness (as in the SYNTHETIC research cohort) has no
    # whole-cortex value per subject; the figure used to fail with "Axis limits cannot be NaN or Inf".
    th, groups = _thick()
    ch = ls.paired_change(th[th.region != ls.HEMI_MEAN])
    o = ls.group_change_overall(ch, groups, noun="subject", synthetic=True)
    reg = ls.group_change(ch, groups, noun="subject", synthetic=True)
    assert o.extra["values"].empty
    b = lf.group_comparison_figure(o, reg, synthetic=True)
    texts = " ".join(t.get_text() for t in b.fig.axes[0].texts)
    assert "No whole-cortex value" in texts and "not tested" in texts
    usage = pd.Series({s: float(i) for i, s in enumerate(groups)})
    b2 = lf.group_comparison_figure(o, reg, usage=usage, usage_label="score", synthetic=True)
    assert "No whole-cortex value" in " ".join(t.get_text() for t in b2.fig.axes[1].texts)
