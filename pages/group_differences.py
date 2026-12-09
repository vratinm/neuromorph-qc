"""Page: Group differences. How two groups' cortical thickness differs, with every test explained in plain words.

Statistics: src/urneuro/group_stats.py. Figures: src/urneuro/group_figures.py. Read-only: nothing is written.
"""

import numpy as np
import pandas as pd
import streamlit as st

from urneuro import group_figures as gf
from urneuro import group_stats as gs
from urneuro import longitudinal_stats as ls
from urneuro import ui

st.title("Group differences")
ui.guide("group_differences")
cfg = ui.cfg()
lcfg = cfg.get("longitudinal", {}) or {}
PLOT = {"displaylogo": False}


@st.cache_data(show_spinner="Reading each person's FreeSurfer results…", ttl=600)
def _cohort(path_key: str | None) -> dict:
    return ls.cohort_from_config(cfg)


def tested_box(title: str, body: str) -> None:
    with st.expander(title):
        st.markdown(body)


data = _cohort(str(st.session_state.get("config_path")))
thick, qc, covs = data["thickness"], data["qc"], data["covariates"]
if thick.empty or covs.empty:
    st.info("This page needs a longitudinal cohort with a group for each person: set `subjects.<S>.covariates` "
            "(for example `group: control`) and the time points in the config.")
    st.stop()

# ------------------------------------------------------------------------------------------- settings
cands = [c for c in covs.columns if c != "subject" and covs[c].dropna().astype(str).nunique() == 2]
if not cands:
    st.info("No covariate splits the people into exactly two groups. Add one, such as `group`, to each subject's "
            "`covariates` in the config.")
    st.stop()
s1, s2, s3, s4 = st.columns([1, 1, 1.4, 1.2])
gcol = s1.selectbox("Compare people by", cands, key="gd_group", index=cands.index("group") if "group" in cands else 0,
                    help="A setting in each person's covariates with exactly two values.")
levels = sorted(covs[gcol].dropna().astype(str).unique())
default_ref = next((i for i, lv in enumerate(levels) if lv.lower() in ("control", "controls", "hc")), 0)
ref = s2.selectbox("Reference group", levels, key="gd_ref", index=default_ref,
                   help="Differences are always the other group minus this one.")
groups = gs.Groups({str(s): str(g) for s, g in zip(covs["subject"], covs[gcol]) if pd.notna(g)},
                   next(lv for lv in levels if lv != ref), ref)
measure = s3.radio("Measurement", ["change", "first", "last"], horizontal=True, key="gd_measure",
                   format_func={"change": "Change per year", "first": "First scan", "last": "Last scan"}.get,
                   help="Change per year: how fast thickness changed between the two scans. First or last scan: "
                        "thickness at one visit.")
correction = s4.selectbox("Correction for many regions", ["bh", "holm", "bonferroni", "none"], key="gd_corr",
                          format_func={"bh": "False discovery rate", "holm": "Holm", "bonferroni": "Bonferroni",
                                       "none": "None (exploratory only)"}.get,
                          help="68 regions are tested at once, so some will look different by chance. A correction "
                               "raises the bar for each one.")
label, units, _ = gs.MEASURES[measure]
C, R = groups.comparison, groups.reference

change = ls.paired_change(thick)
values = gs.values_for(change, measure)
table = gs.compare_regions(values, groups, correction)
if table.empty:
    st.warning("No region has values in both groups.")
    st.stop()

if data.get("synthetic"):
    st.warning("SYNTHETIC data: these results only show that the methods work.")
n_acq = int((qc["acquisition_settings_match"] == False).sum()) if "acquisition_settings_match" in qc else 0  # noqa: E712
if measure != "first" and n_acq:
    st.warning(f"**{n_acq} of {len(qc)} people were scanned with different settings at the two visits.** Change over "
               "time therefore includes the effect of the settings change. Comparing the two groups cancels a shift "
               "that both groups share, so the group comparison is the fairer reading; changes within one group "
               "are not.")
if lcfg.get("figure_caveat"):
    st.caption(f"Cohort: {lcfg['figure_caveat']}")

# ---------------------------------------------------------------------------------------- 1. who
st.header("1. Who is being compared")
nC, nR = len(groups.members(C)), len(groups.members(R))
in_data = set(thick["subject"])
blocked = qc.loc[qc["blocking_checks"].astype(str).str.len() > 0, "subject"].tolist() if len(qc) else []
st.markdown(f"**{nC} {C}** and **{nR} {R}** people, each with one value per region"
            + (f"; {len(blocked)} left out because their FreeSurfer results failed a check ({', '.join(blocked)})"
               if blocked else "") + ".")
num_cols = [c for c in covs.columns if c not in ("subject", gcol) and pd.to_numeric(covs[c], errors="coerce").notna().mean() > .8]
cat_cols = [c for c in covs.columns if c not in ("subject", gcol) and c not in num_cols]
defining = [c for c in (lcfg.get("group_defining_covariates") or []) if c in covs.columns]
w1, w2 = st.columns(2)
if num_cols:
    age_col = next((c for c in num_cols if "age" in c), num_cols[0])
    w1.plotly_chart(gf.age_figure(covs, groups, age_col), width="stretch", config=PLOT)
if cat_cols:
    w2.plotly_chart(gf.category_figure(covs, groups, cat_cols[0]), width="stretch", config=PLOT)
bal_vars = [c for c in num_cols + cat_cols if c not in defining]
bal = gs.balance(covs[covs["subject"].isin(in_data)], groups, bal_vars) if bal_vars else pd.DataFrame()
if len(bal):
    st.plotly_chart(gf.balance_figure(bal, groups), width="stretch", config=PLOT)
    worst = bal.loc[bal["smd"].abs().idxmax()]
    st.markdown(f"The biggest background difference is **{worst['variable'].replace('_', ' ')}"
                f"{' (' + worst['level'] + ')' if worst['level'] else ''}**: standardized difference "
                f"{worst['smd']:+.2f}, a {worst['verdict']}. "
                + ("Keep this in mind: it could explain part of any thickness difference below, because this page "
                   "does not adjust for it yet." if abs(worst["smd"]) >= 0.1 else "The groups are similar on it."))
if defining:
    st.caption(f"{', '.join(d.replace('_', ' ') for d in defining)}: differs between the groups by design (it "
               "defines them), so it is not counted as imbalance.")
tested_box("What this shows, and why there are no p-values here", f"""
- **Each dot is one person.** The vertical tick is the group's average and the bar spans one standard deviation
  either side.
- **Standardized difference** is the gap between the group averages measured in standard deviations, so different
  variables can be compared on one scale. Under 0.1 is well balanced, 0.1 to 0.25 a small difference, above 0.25
  notable.
- **No p-values, on purpose.** A test of "are the groups different in age?" mostly reflects how many people there
  are. With small groups it rarely reaches significance even when the groups differ noticeably, so "not
  significant" does not mean "matched".
""")

# ------------------------------------------------------------------------------------- 2. where
st.header("2. Where do the groups differ?")
st.markdown(gs.headline(table, groups, measure))
wc = gs.whole_cortex(values, groups)
st.markdown(f"Across the whole cortex, {C} differ from {R} by **{wc['difference']:+.3f} {units}** on average "
            f"(95% interval {wc['difference_low']:+.3f} to {wc['difference_high']:+.3f}; Hedges' g "
            f"{wc['hedges_g']:+.2f}; p = {wc['p']:.3f}).")
b1, b2 = st.columns([1, 1])
colour_by = b1.radio("Colour the brain by", ["hedges_g", "difference"], horizontal=True, key="gd_colour",
                     format_func={"hedges_g": "Effect size (Hedges' g)", "difference": f"Difference ({units})"}.get)
fade = b2.toggle("Fade regions that do not survive correction", value=False, key="gd_fade",
                 help="Keeps every region's colour but dims those whose adjusted p is 0.05 or more.")
tdir = lcfg.get("template_subject_dir")
if tdir:
    st.plotly_chart(gf.brain_figure(table, groups, tdir, colour_by, fade), width="stretch", config=PLOT)
    st.caption(f"Blue: {C} thinner{' (or thinning faster)' if measure == 'change' else ''} than {R}. Red: {C} "
               "thicker. Pale: little difference. Grey: no value (the inner wall between the hemispheres has no "
               "cortex to measure). Drag to turn a view; hover a region for its numbers.")
else:
    st.info("Set `longitudinal.template_subject_dir` (fsaverage's surf/ and label/) in the config to see the brain map.")
n_tested = int(table["tested"].sum())
top_n = st.slider("Regions in the chart below", key="gd_topn", min_value=min(10, n_tested), max_value=n_tested,
                  value=min(20, n_tested), step=2, help="Ordered by the size of the difference, largest first.")
st.plotly_chart(gf.forest_figure(table, groups, top_n), width="stretch", config=PLOT)
st.caption("Each row is one region: the dot is the effect size and the line its 95% interval. A filled dot "
           "survives the correction for many regions; an open dot does not. A line crossing zero means the data "
           "are compatible with no difference.")
corr_name = gs.CORRECTIONS[correction]
tested_box("What test was run?", f"""
**The question:** for each of the {int(table['tested'].sum())} regions, is the average {label} different between
{C} and {R}?

**The test: Welch's two-sample t-test**, one value per person per region. It compares the two group averages
relative to how much people vary, and does not assume the two groups vary equally. People are the units: every
person counts once per region.

**How to read the numbers**
- **Difference** ({units}): {C} average minus {R} average. Negative means {C} have thinner cortex
  {'(or lose thickness faster)' if measure == 'change' else ''}.
- **Hedges' g** (effect size): the difference in standard deviations, corrected for small groups. Roughly 0.2 is
  small, 0.5 medium and 0.8 large. It answers "how big?", which a p-value does not.
- **95% interval:** the range of true differences compatible with the data. If it crosses zero, no difference is
  also compatible.
- **p-value:** how surprising a difference this large would be if the groups truly did not differ.
- **Adjusted p** ({corr_name}): testing {int(table['tested'].sum())} regions at once means about 1 in 20 will pass
  p < 0.05 by chance alone. The correction raises the bar so that a "significant" region is much less likely to be a
  fluke. A region counts as different only if its adjusted p is below 0.05.

**What it does not do:** it does not adjust for age, sex or head size, and it cannot say *why* the groups differ.
""")

# -------------------------------------------------------------------------------------- 3. one region
st.header("3. Look closely at one region")
tested = table[table["tested"]]
order = tested.reindex(tested["hedges_g"].abs().sort_values(ascending=False).index)
keys = [f"{h}|{r}" for h, r in zip(order["hemisphere"], order["region"])]
pick = st.selectbox("Region", keys, key="gd_region", format_func=lambda k: gs.region_label(*k.split("|")),
                    help="Listed from the largest group difference to the smallest.")
h, r = pick.split("|")
row = table[(table["hemisphere"] == h) & (table["region"] == r)].iloc[0]
if pick == keys[0]:
    st.caption("This region is listed first because it shows the largest difference. Choosing a region because it "
               "looks different and then testing it again is circular, so treat what follows as a closer look, not "
               "as new evidence.")
st.plotly_chart(gf.raincloud_figure(values, groups, h, r, units), width="stretch", config=PLOT)
st.markdown(f"**{gs.region_label(h, r)}**, {label}: {C} average {row['mean_comparison']:.3f} {units} "
            f"(n = {row['n_comparison']}), {R} {row['mean_reference']:.3f} {units} (n = {row['n_reference']}). "
            f"Difference {row['difference']:+.3f} {units} (95% interval {row['difference_low']:+.3f} to "
            f"{row['difference_high']:+.3f}), Hedges' g {row['hedges_g']:+.2f} ({gs.size_words(row['hedges_g'])}), "
            f"p = {row['p']:.3f}, adjusted p = {row['p_adjusted']:.3f}.")
st.caption("Each dot is one person. The shaded shape shows where most people in the group lie; the box marks the "
           "middle half of the group, with the median as its centre line.")

if ls.timepoint_choices(thick) >= 2:
    st.subheader("Over time: did the groups change differently?")
    st.plotly_chart(gf.time_figure(change, groups, h, r), width="stretch", config=PLOT)
    ct = gs.compare_regions(gs.values_for(change, "change"), groups, correction)
    cr = ct[(ct["hemisphere"] == h) & (ct["region"] == r)].iloc[0]
    st.markdown(f"Change per year: {C} {cr['mean_comparison']:+.4f}, {R} {cr['mean_reference']:+.4f} mm/year. "
                f"The difference in change is **{cr['difference']:+.4f} mm/year** (95% interval "
                f"{cr['difference_low']:+.4f} to {cr['difference_high']:+.4f}; p = {cr['p']:.3f}, adjusted p = "
                f"{cr['p_adjusted']:.3f}).")
    tested_box("What test was run? (group by time)", f"""
**The question:** did thickness in this region change differently over time in {C} than in {R}? Statisticians call
this the **group-by-time interaction**.

**The picture:** each faint line is one person, from their first to their last scan. The bold lines are the group
averages with 95% intervals. If the bold lines run **parallel**, both groups changed alike. If they **diverge or
cross**, the groups changed differently.

**The test:** with two scans per person, the interaction is the same as comparing each person's change per year
between the groups (Welch's t-test on one change value per person). Change per year uses each person's real
interval between scans.

**Careful:** if everyone was scanned with different settings at the second visit, both bold lines can slope down
for that reason alone. The *difference* between the slopes is still a fair comparison, because both groups share
that shift.
""")

# ------------------------------------------------------------------------------------- 4. clinical
num_scores = [c for c in num_cols]
if num_scores:
    st.header("4. Does it follow a clinical score?")
    k1, k2, k3 = st.columns([1.2, 1.2, 1])
    score = k1.selectbox("Score", num_scores, key="gd_score", index=num_scores.index(defining[0]) if defining and defining[0] in num_scores else 0,
                         format_func=lambda c: c.replace("_", " "))
    who = k2.radio("People", ["comparison", "everyone"], horizontal=True, key="gd_who",
                   format_func={"comparison": f"{C} only", "everyone": "Everyone"}.get,
                   help=f"A score like cannabis use is near zero in {R}, so relating it to thickness across everyone "
                        "mostly repeats the group comparison. Within one group asks a different question.")
    method = k3.radio("Correlation", ["pearson", "spearman"], horizontal=True, key="gd_method",
                      format_func={"pearson": "Pearson", "spearman": "Spearman"}.get)
    v = values[(values["hemisphere"] == h) & (values["region"] == r)].set_index("subject")["value"]
    sc = pd.to_numeric(covs.set_index("subject")[score], errors="coerce").reindex(v.index)
    grp = np.array([groups.of.get(str(s), "") for s in v.index])
    m = (grp == C) if who == "comparison" else np.isin(grp, [C, R])
    res = gs.correlate(sc.to_numpy(float)[m], v.to_numpy(float)[m], method)
    st.plotly_chart(gf.correlation_figure(sc.to_numpy(float)[m], v.to_numpy(float)[m], grp[m], groups,
                                          score.replace("_", " "), f"{gs.region_label(h, r)} ({units})", res),
                    width="stretch", config=PLOT)
    sym = "r" if method == "pearson" else "rho"
    if np.isfinite(res["r"]):
        st.markdown(f"{sym} = **{res['r']:+.2f}** (95% interval {res['low']:+.2f} to {res['high']:+.2f}), "
                    f"p = {res['p']:.3f}, n = {res['n']}. "
                    + ("A positive value means higher scores go with thicker cortex (or less thinning); negative, "
                       "with thinner cortex."))
    else:
        st.markdown(f"Not enough people with both values (n = {res['n']}).")
    method_text = ("**Pearson correlation** measures how well a straight line fits the points" if method == "pearson"
                   else "**Spearman correlation** ranks both measures first, so it is less affected by unusual "
                        "values and only needs the relationship to go one way")
    tested_box("What test was run? (correlation)", f"""
**The question:** do people with a higher {score.replace('_', ' ')} tend to have a higher or lower {label} in this
region?

**The test:** {method_text}. It runs from −1 to +1; 0 means no relationship. The grey band is the 95% interval of
the fitted line.

**Careful**
- One region, chosen after looking at the group comparison: this is exploratory, and the p-value is not corrected for
  the other regions or for the choice of region.
- A correlation is not a cause. Age, other substances, or scan quality could link both measures.
""")

# --------------------------------------------------------------------------------------- 5. methods
st.header("5. Methods in plain words")
st.markdown(f"""
- **People:** {nC} {C} and {nR} {R}, one value per person per region. Values come from FreeSurfer's
  longitudinal processing (each person's scans processed together), averaged within the 34 Desikan–Killiany regions
  per hemisphere.
- **Measurement:** {label} ({units}).
- **Comparison:** Welch's t-test per region; effect size Hedges' g with an approximate 95% interval; {corr_name}
  across {int(table['tested'].sum())} regions; a region needs at least 3 people per group to be tested.
- **Over time:** with two scans, the group-by-time question is answered by comparing change per year between groups.
- **Not done here:** adjusting for age, sex or head size; point-by-point (vertex) maps (see Longitudinal Analytics);
  any claim about cause.
- **Missing values** are never filled in: a person without a value for a region is not counted for it, and every
  result reports how many people it used.
""")
st.download_button("Download the region results (CSV)", table.to_csv(index=False).encode(),
                   file_name=f"group_differences_{measure}.csv",
                   help=("One row per region: group averages and spreads, difference with its 95% interval, t, "
                         "degrees of freedom, p, adjusted p, Hedges' g with its interval, and whether it survives "
                         "correction.") if st.session_state.get("show_guide", True) else None)
