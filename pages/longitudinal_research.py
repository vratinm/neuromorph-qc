"""Page 9: Longitudinal analytics: cohort change statistics and publication figures (research use).

Interface only: every computation is in urneuro.longitudinal_stats and every figure in urneuro.longitudinal_figures.
"""

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from urneuro import longitudinal, synthetic, ui
from urneuro import longitudinal_figures as lf
from urneuro import longitudinal_stats as ls
from urneuro.config import output_dir

st.title("Longitudinal Analytics")
ui.guide("longitudinal_research")
cfg = ui.cfg()

REAL, SYNTH = "Configured longitudinal cohort (FreeSurfer outputs)", "SYNTHETIC demonstration cohort"


@st.cache_data(show_spinner="Building the SYNTHETIC cohort…")
def _synthetic(n: int, seed: int, effect: float) -> dict:
    return synthetic.research_cohort(n_patients=n, seed=seed, spike_effect_within=effect)


@st.cache_data(show_spinner="Reading longitudinal FreeSurfer outputs…", ttl=600)
def _real(path_key: str | None, subjects: tuple[str, ...]) -> dict:
    return ls.cohort_from_config(cfg, list(subjects))


for b in st.session_state.pop("lr_open_figures", []):     # figures from the previous run
    plt.close(b)
bundles: dict[str, lf.FigureBundle] = {}
results: list[ls.StatResult] = []


def show(bundle: lf.FigureBundle) -> None:
    st.pyplot(bundle.fig, clear_figure=False)
    bundles[bundle.name] = bundle
    st.session_state.setdefault("lr_open_figures", []).append(bundle.fig)


def report(rs) -> None:
    rs = list(rs.values()) if isinstance(rs, dict) else list(rs)
    results.extend(rs)
    for r in rs:
        (st.success if r.estimated and r.ci_excludes_zero else st.info)(r.summary())
    with st.expander("Full result records"):
        ui.df(ls.results_frame(rs))


# ------------------------------------------------------------------------------------------------ settings
configured = [s for s in (cfg.get("subjects") or {}) if longitudinal.timepoints_from_config(cfg, s)]
c0 = st.columns([2, 1.4, 2])
source = c0[0].radio("Data", [REAL, SYNTH], index=0 if configured else 1, key="lr_source")
label = c0[1].radio("Analysis label", [ls.EXPLORATORY, ls.PRESPECIFIED], key="lr_label",
                    help="PRESPECIFIED only for an analysis written down (protocol, preregistration) before the data "
                         "were seen. Everything else is EXPLORATORY.")
prespec_ref = ""
if label == ls.PRESPECIFIED:
    prespec_ref = c0[2].text_input("Where it was prespecified (protocol or preregistration reference)",
                                   key="lr_prespec")
    if not prespec_ref.strip():
        c0[2].warning("No reference given: this run is labelled EXPLORATORY.")
        label = ls.EXPLORATORY

if source == SYNTH:
    s1 = st.columns(3)
    n_pat = s1[0].slider("SYNTHETIC patients", 4, 30, 12, key="lr_n")
    seed = s1[1].number_input("Seed", 0, 10_000, 1, key="lr_seed")
    eff = s1[2].number_input("Injected within-patient effect (mm/year per spike/min)", -0.02, 0.02, -0.004,
                             0.001, format="%.3f", key="lr_eff")
    data = _synthetic(n_pat, int(seed), float(eff))
    st.warning(f"**{ls.SYNTHETIC_LABEL}.** Generated tables with known injected effects "
               f"(within-patient effect {eff:+.3f}; between-patient effect 0; acquisition bias in "
               f"{', '.join(data['truth']['acquisition_mismatch_subjects'])}). Used to check that the methods recover "
               "known values, never as results.")
    thick, qc, covs, contacts, is_synth = data["thickness"], data["qc"], data["covariates"], data["contacts"], True
else:
    if not ui.need(bool(configured), "No subject has ≥2 configured time points, so there is no cohort. Add "
                   "`subjects.<S>.timepoints` and `longitudinal_base` to config.local.yaml (see Longitudinal MRI), "
                   "or choose the SYNTHETIC demonstration cohort to see what the analyses produce."):
        st.stop()
    pick = st.multiselect("Subjects", configured, default=configured, key="lr_subjects")
    data = _real(st.session_state.get("config_path"), tuple(pick))
    thick, qc, covs, is_synth = data["thickness"], data["qc"], data["covariates"], data["synthetic"]
    contacts = None
    with st.expander(f"Per-subject QC ({len(qc)} subjects)"):
        ui.df(qc)
    blocked = qc[qc["blocking_checks"] != ""]["subject"].tolist() if len(qc) else []
    if blocked:
        st.error(f"Excluded (blocking QC errors): {', '.join(blocked)}")
    if len(qc) and (qc["acquisition_settings_match"] == False).any():   # noqa: E712
        bad = qc.loc[qc["acquisition_settings_match"] == False, "subject"].tolist()   # noqa: E712
        st.warning(f"**acquisition_settings_match failed for {len(bad)} of {len(qc)} subjects** ({', '.join(bad)}): "
                   "their scans were acquired at different voxel sizes, so measured change mixes brain change with "
                   "acquisition change." + (" Every subject fails: no cohort change here can be read as brain change."
                                            if len(bad) == len(qc) else ""))
    frames = []
    for s in thick["subject"].unique() if len(thick) else []:     # categorical clinical labels, if any exist
        mp = output_dir(cfg, s, "electrodes", create=False) / "electrode_mapping.csv"
        lb = output_dir(cfg, s, "clinical", create=False) / "contact_labels.csv"
        if mp.exists() and lb.exists():
            frames.append(ls.contacts_from_clinical(pd.read_csv(mp), pd.read_csv(lb, keep_default_na=False), s))
    contacts = pd.concat(frames, ignore_index=True) if frames else None

if not ui.need(len(thick) > 0, "No usable longitudinal thickness (every subject is blocked or has no stats)."):
    st.stop()

ntp = ls.timepoint_choices(thick)
s2 = st.columns(4)
tp_names = {i: ("first" if i == 0 else f"time point {i + 1}") for i in range(ntp)}
b_idx = s2[0].selectbox("Baseline", list(range(ntp - 1)), format_func=tp_names.get, key="lr_b")
f_opts = list(range(b_idx + 1, ntp))
f_idx = s2[1].selectbox("Follow-up", f_opts, index=len(f_opts) - 1,
                        format_func=lambda i: "last" if i == ntp - 1 else tp_names[i], key="lr_f")
measure = s2[2].selectbox("Change measure", list(ls.MEASURES), index=1, key="lr_measure",
                          help="absolute (mm), annualized (mm/year, actual dates), percent, annualized percent")
correction = s2[3].selectbox("Correction across regions", ["bh", "holm", "none"], key="lr_corr",
                             format_func={"bh": "Benjamini–Hochberg (FDR)", "holm": "Holm (FWER)",
                                          "none": "none"}.get)
s3 = st.columns(4)
excl_qc = s3[0].toggle("Exclude subjects failing acquisition_settings_match", key="lr_exqc")
ci_method = s3[1].selectbox("Regional CI", ["t", "bootstrap"], key="lr_ci",
                            format_func={"t": "t distribution", "bootstrap": "patient bootstrap"}.get)
cov_cols = [c for c in covs.columns if c != "subject"] if len(covs) else []
cov_pick = s3[2].multiselect("Covariates (trajectory model)", cov_cols, key="lr_covs",
                             help="From subjects.<S>.covariates in config (SYNTHETIC: age, sex). Keep models small: "
                                  "one or two covariates at most with few patients.")
min_p = s3[3].number_input("Minimum patients to test a region", 2, 20, 3, key="lr_minp")
e1 = st.columns(4)
dist = e1[0].slider("Contact-to-cortex distance (mm)", 0.5, 10.0, 3.0, 0.5, key="lr_dist",
                    help="Contacts farther than this from the mid-thickness surface are not assigned to a region.")
spike_thr = e1[1].number_input("Spike threshold (spikes/min)", 0.0, 50.0, 1.0, 0.5, key="lr_thr",
                               help="A region with a contact at or above this rate counts as spiking (irritative).")
agg = e1[2].selectbox("Region spike rate", ["mean", "max"], key="lr_agg")
log_rate = e1[3].toggle("log(1 + rate)", key="lr_log")

change_all = ls.paired_change(thick, b_idx, f_idx)
change_all = ls.apply_qc_exclusion(change_all, qc, excl_qc)
change = change_all[change_all["region"] != ls.HEMI_MEAN]
if change_all.attrs.get("skipped"):
    st.warning("Skipped: " + "; ".join(f"{k} ({v})" for k, v in change_all.attrs["skipped"].items()))
if change_all.attrs.get("missing"):
    st.caption(f"{len(change_all.attrs['missing'])} subject-region values missing at a chosen time point (left out, "
               "not filled).")
if not ui.need(len(change) > 0, "No subject has change between the chosen time points after QC exclusion."):
    st.stop()

settings = {"data_source": "SYNTHETIC research_cohort" if source == SYNTH else "configured longitudinal cohort",
            "synthetic": is_synth, "label": label, "prespecified_reference": prespec_ref,
            "subjects": sorted(change["subject"].unique()), "baseline_index": b_idx, "followup_index": f_idx,
            "measure": measure, "correction": correction, "ci_method": ci_method, "covariates": cov_pick,
            "exclude_acquisition_mismatch": excl_qc, "min_patients": int(min_p), "distance_threshold_mm": dist,
            "spike_threshold_per_min": spike_thr, "region_spike_aggregate": agg, "log_rate": log_rate,
            "generated_at": datetime.now().isoformat(timespec="seconds")}
if source == SYNTH:
    settings.update(synthetic_patients=n_pat, synthetic_seed=int(seed), injected_within_effect=float(eff))

# ------------------------------------------------------------------- figure labels (what the figures say)
lcfg = cfg.get("longitudinal") or {}
n_bad = int((qc["acquisition_settings_match"] == False).sum()) if len(qc) and not excl_qc else 0   # noqa: E712
auto_cav = (f"scan protocol differed between visits for {n_bad} of {change['subject'].nunique()} "
            f"{lcfg.get('figure_unit_noun', 'patient')}s (acquisition_settings_match), so change mixes brain and "
            "acquisition effects." if n_bad else "")
with st.expander("Figure labels (wording, caveat, grouping)", expanded=bool(n_bad)):
    f1 = st.columns(4)
    nouns = ["patient", "subject", "participant"]
    noun = f1[0].selectbox("Call each person a", nouns, key="lr_noun",
                           index=nouns.index(lcfg.get("figure_unit_noun", "patient"))
                           if lcfg.get("figure_unit_noun", "patient") in nouns else 0)
    nominal = f1[1].toggle("Dates are nominal", value=bool(lcfg.get("dates_nominal", False)), key="lr_nominal",
                           help="Say on the figures that acquisition dates are placeholders, not real scan dates.")
    grp_cols = [c for c in covs.columns if c != "subject" and covs[c].nunique() <= 6] if len(covs) else []
    colour_by = f1[2].selectbox("Colour / group by", ["(none)"] + grp_cols, key="lr_groupby")
    top_n = f1[3].number_input("Forest: show top N regions (0 = all)", 0, 200, 0, key="lr_topn",
                               help="For slides. Correction is still across all tested regions.")
    caveat = st.text_area("Caveat printed on every figure", value=" ".join(
        x for x in (lcfg.get("figure_caveat", ""), auto_cav) if x), key="lr_caveat", height=70)
groups = (dict(zip(covs["subject"], covs[colour_by].astype(str)))
          if colour_by != "(none)" and len(covs) else {})
settings.update(unit_noun=noun, dates_nominal=nominal, caveat=caveat.strip(),
                groups={s: g for s, g in groups.items() if s in set(change["subject"])}, forest_top_n=int(top_n))
kw = dict(synthetic=is_synth, label=label, settings=settings)
st.caption(f"{change['subject'].nunique()} {noun}s · {change.groupby(['hemisphere', 'region']).ngroups} "
           f"hemisphere-regions · {ls.MEASURES[measure][1]} · {label}" + (" · SYNTHETIC" if is_synth else ""))

regions = ls.aggregate_contacts(contacts, dist, spike_thr, agg) if contacts is not None else pd.DataFrame()
sf = ls.structure_function_table(change, regions) if len(regions) else pd.DataFrame()
has_rates = contacts is not None and "spike_rate_per_min" in contacts and contacts["spike_rate_per_min"].notna().any()

t_reg, t_traj, t_grp, t_surf, t_spk, t_cat, t_rob, t_exp = st.tabs(
    ["Regional change", "Trajectories", "Group comparison", "Surface maps", "Change vs spiking", "SOZ / irritative",
     "Robustness", "Export"])

with t_reg:
    A = ls.regional_change(change, measure, correction, ci_method, min_patients=int(min_p), label=label,
                           synthetic=is_synth)
    results.extend(A)
    show(lf.heatmap_change(change, measure, **kw))
    show(lf.forest_regional(A, **kw, title=f"Regional thickness change ({measure})", top_n=int(top_n) or None))
    show(lf.change_distribution(change, measure, **kw))
    tab = ls.results_frame(A)
    ui.df(tab[["region", "n_patients", "estimate", "ci_low", "ci_high", "p", "p_adjusted", "survives_correction",
               "warnings"]].round(5))
    sig = tab[tab["survives_correction"] == True]   # noqa: E712
    st.markdown(f"**{len(sig)} of {len(tab)} regions** have {correction}-adjusted p < 0.05. Expand a region below "
                "for its plain-language summary.")
    with st.expander("Plain-language summaries"):
        for r in A:
            st.markdown(f"- **{r.region}**: {r.summary()}")

with t_traj:
    units = sorted({(h, r) for h, r in thick[["hemisphere", "region"]].itertuples(index=False)})
    roi = st.selectbox("Region of interest", units, format_func=lambda x: f"{x[0]}.{x[1]}", key="lr_roi")
    B = ls.trajectory_model(thick[thick["subject"].isin(change["subject"].unique())], roi[0], roi[1], covs,
                            cov_pick, label=label, synthetic=is_synth)
    show(lf.trajectories(B, **kw))
    report([B])

with t_grp:
    two = [c for c in cov_cols if covs[c].nunique() == 2]
    if not ui.need(bool(two), "No covariate splits the subjects into exactly two groups. Add one under "
                   "`subjects.<S>.covariates` in the config (e.g. `group: control`)."):
        pass
    else:
        g1 = st.columns(3)
        gcol = g1[0].selectbox("Compare groups by", two, index=two.index(colour_by) if colour_by in two else 0,
                               key="lr_gcol")
        gmap = {s_: str(v_) for s_, v_ in zip(covs["subject"], covs[gcol]) if pd.notna(v_)}
        levels = sorted(set(gmap.values()))
        comp_d, ref_d = ls.group_levels(gmap)
        ref_g = g1[1].selectbox("Reference group", levels, index=levels.index(ref_d), key="lr_gref")
        num = [c for c in cov_cols if c != gcol and pd.api.types.is_numeric_dtype(covs[c])]
        use_c = g1[2].selectbox("Also plot change against (numeric)", ["(none)"] + num, key="lr_guse",
                                help="e.g. a cannabis-use questionnaire total. Points stay coloured by group.")
        G_all = ls.group_change_overall(change_all, gmap, measure, ref_g, label=label, synthetic=is_synth, noun=noun)
        G_reg = ls.group_change(change, gmap, measure, ref_g, correction, label=label, synthetic=is_synth, noun=noun,
                                min_per_group=int(min_p))
        usage = covs.set_index("subject")[use_c] if use_c != "(none)" else None
        show(lf.group_comparison_figure(G_all, G_reg, usage=usage, usage_label=use_c if usage is not None else "",
                                        top_n=int(top_n) or 12, **kw))
        G_mod = ls.group_time_model(thick[thick["subject"].isin(change["subject"].unique())], gmap, "lh", ls.HEMI_MEAN,
                                    ref_g, label=label, synthetic=is_synth, noun=noun)
        st.caption("Model check (left hemisphere mean thickness): thickness ~ years × group + (1 | subject). With two "
                   "time points per subject its interaction equals the difference in annualized change.")
        report([G_all, G_mod])
        results.extend(G_reg)

with t_surf:
    hemi = st.radio("Hemisphere", ["lh", "rh"], horizontal=True, key="lr_surf_h")
    V = F = labels = names = None
    if is_synth and source == SYNTH:
        g = synthetic.hemisphere_geometry(hemi, 4)
        V, F, labels, names, surf_name = g["pial"], g["faces"], g["labels"], list(synthetic.REGIONS), \
            "the synthetic icosphere (shared by every SYNTHETIC patient)"
    else:
        subj_surf = st.selectbox("Paint on the base template of", sorted(change["subject"].unique()), key="lr_surf_s")
        try:
            from urneuro import thickness as thk
            hd = thk.load_hemisphere(longitudinal.plan(cfg, subj_surf)["base_dir"], hemi, cfg)
            V, F, labels, names = hd.pial.vertices, hd.white.faces, hd.annot.labels, list(hd.annot.names)
            surf_name = f"{subj_surf}'s base template pial surface"
        except Exception as e:   # surfaces are optional for this page
            st.info(f"Base template surface not readable ({e}); surface maps need <base>/surf and "
                    "<base>/label/?h.aparc.annot.")
    sub = change[change["hemisphere"] == hemi].groupby("region")
    if V is not None and len(sub):
        col = ls.MEASURES[measure][0]
        overlay = None
        if source == SYNTH and len(regions):
            cats = regions.rename(columns={"region": "anatomical_region"})[
                ["subject", "hemisphere", "anatomical_region", "category"]]
            overlay = contacts[(contacts["hemisphere"] == hemi) & (contacts["dist_mid_vertex_mm"] <= dist) &
                               contacts["subject"].isin(change["subject"].unique())].merge(
                cats, on=["subject", "hemisphere", "anatomical_region"])
            ov_cats = st.multiselect("Electrode categories to overlay", ls.CATEGORY_ORDER[:3],
                                     default=ls.CATEGORY_ORDER[:3], key="lr_ovcat")
            overlay = overlay[overlay["category"].isin(ov_cats)]
        elif contacts is not None:
            st.info("Electrode overlay is off for real data: contacts are localized on a cross-sectional "
                    "reconstruction, while these surfaces are in the longitudinal base space. Overlaying them needs "
                    "<base>/mri/transforms/<tp>_to_<base>.lta, which Urneuro does not read yet.")
        iv = change.drop_duplicates("subject")["interval_years"]
        show(lf.surface_maps(V, F, labels, names, hemi, sub["baseline_mm"].mean().to_dict(),
                             sub["followup_mm"].mean().to_dict(), sub[col].mean().to_dict(), surf_name,
                             int(change["subject"].nunique()),
                             f"interval {iv.median():.2f} y (median; range {iv.min():.2f}–{iv.max():.2f})",
                             ls.MEASURES[measure][1], overlay, **kw))
        view = st.radio("Interactive view", list(lf.VIEWS[hemi]), horizontal=True, key="lr_view")
        st.plotly_chart(lf.surface_plotly(V, F, labels, names, sub[col].mean().to_dict(), hemi, view,
                                          units=ls.MEASURES[measure][1], contacts=overlay,
                                          title=("SYNTHETIC — " if is_synth else "") + f"cohort mean {measure} change"),
                        width="stretch")

    # ---- vertex-wise maps on a common template (needs resampled maps; see longitudinal.fsaverage_maps_dir)
    st.subheader("Vertex-wise maps (template space)")
    vdir, tdir = lcfg.get("fsaverage_maps_dir"), lcfg.get("template_subject_dir")
    if source == SYNTH or not vdir or not tdir:
        st.info("Vertex-wise maps need each longitudinal run's thickness resampled to a template (FreeSurfer "
                "mri_surf2surf or -qcache) and the template's surfaces. Set `longitudinal.fsaverage_maps_dir` and "
                "`longitudinal.template_subject_dir` in the config.")
    elif measure not in ("absolute", "annualized"):
        st.info("Vertex-wise maps are available for the absolute and annualized change measures.")
    else:
        import nibabel as nib
        from pathlib import Path
        tsub = Path(tdir).expanduser()
        v1 = st.columns(3)
        vkind = v1[0].radio("Test", ["change ≠ 0", "within one group", "group difference"], horizontal=True,
                            key="lr_vkind", help="change ≠ 0: everyone together. Within one group: the same test "
                                                 "inside one group only. Group difference: one group minus the other.")
        vthr = v1[1].radio("Threshold", ["fdr", "uncorrected"], horizontal=True, key="lr_vthr",
                           format_func={"fdr": "FDR q < 0.05", "uncorrected": "uncorrected p < 0.001"}.get)
        vsurf = v1[2].radio("Surface", ["pial", "inflated"], horizontal=True, key="lr_vsurf")
        vmaps, vmasks, vsurfs, vsulc, missing = {}, {}, {}, {}, set()
        for h in ("lh", "rh"):
            m = ls.fsaverage_change_maps(change_all, thick, str(Path(vdir).expanduser()), h, tsub.name,
                                         int(lcfg.get("fsaverage_fwhm", 10)), measure)
            missing |= set(m.pop("_missing"))
            vmaps[h] = m
            vsurfs[h] = nib.freesurfer.read_geometry(str(tsub / "surf" / f"{h}.{vsurf}"))
            vsulc[h] = nib.freesurfer.read_morph_data(str(tsub / "surf" / f"{h}.sulc"))
            cl = nib.freesurfer.read_label(str(tsub / "label" / f"{h}.cortex.label"))
            vmasks[h] = np.isin(np.arange(len(vsulc[h])), cl)
        if missing:
            st.warning(f"No resampled maps for {len(missing)} subject(s), left out: {', '.join(sorted(missing))}")
        gmap = {s_: str(v_) for s_, v_ in zip(covs["subject"], covs[colour_by])} if colour_by != "(none)" else None
        if vkind != "change ≠ 0" and not gmap:
            st.info("Choose a grouping under Figure labels → Colour / group by.")
        else:
            wgrp = None
            if vkind == "within one group":
                lv = sorted(set(gmap.values()))
                wgrp = st.radio("Group", lv, horizontal=True, key="lr_vwithin")
            vq = 0.05 if vthr == "fdr" else 0.001
            VS = ls.vertex_change_stats(vmaps, vmasks, gmap if vkind != "change ≠ 0" else None, threshold=vthr,
                                        q=vq, units=ls.MEASURES[measure][1], within=wgrp)
            tshared = None
            if wgrp is not None:          # one colour scale for both groups, so switching compares like with like
                both = [ls.vertex_change_stats(vmaps, vmasks, gmap, threshold=vthr, q=vq, within=w_)
                        for w_ in sorted(set(gmap.values()))]
                sig_t = np.concatenate([np.abs(v_.t[h_][v_.significant[h_]]) for v_ in both for h_ in v_.t])
                tshared = max(4.0, float(np.quantile(sig_t, 0.98))) if len(sig_t) else None
                st.caption("Both groups are drawn on one shared colour scale.")
            show(lf.vertex_map_figure(VS, vsurfs, vsulc, vsurf, tsub.name, int(lcfg.get("fsaverage_fwhm", 10)),
                                      synthetic=is_synth, label=label, settings=settings, t_max=tshared))

with t_spk:
    if not has_rates:
        st.info("No spike-rate input exists for this cohort. Urneuro has no spike detector and no EDF channel ↔ "
                "contact mapping yet, so the change-vs-spike-rate analysis is available only on the SYNTHETIC "
                "demonstration cohort. Nothing is shown rather than an estimate from invented data.")
    elif not ui.need(len(sf) > 0, "No patient-region has both a change value and a contact within the distance "
                     "threshold."):
        pass
    else:
        C = ls.change_vs_spikes(sf, measure, log_rate, label=label, synthetic=is_synth)
        show(lf.change_vs_spikes_figure(C, measure, **kw))
        report(C)
        st.caption("Spike rates are one baseline measurement (SEEG admission). This tests whether baseline spiking "
                   "is associated with later structural change; it is not longitudinal electrophysiology.")

with t_cat:
    if contacts is None or not len(sf):
        st.info("No electrode categories for this cohort. Category comparisons need contact mapping "
                "(electrode_mapping.csv) and clinical labels (contact_labels.csv) for subjects with repeat MRIs; no "
                "such subject exists yet. Available on the SYNTHETIC demonstration cohort.")
    else:
        if not has_rates:
            st.caption("Clinical labels only: the comparison group is 'unlabelled' (not mentioned in the report), "
                       "which is not the same as non-spiking.")
        D = ls.category_contrasts(sf, measure, label=label, synthetic=is_synth)
        show(lf.category_figure(D, measure, **kw))
        report(D)

with t_rob:
    opts = ["regional change (choose region)"] + (["within-patient spike slope"] if has_rates and len(sf) else [])
    target = st.radio("Estimate", opts, horizontal=True, key="lr_rob_t")
    if target.startswith("regional"):
        rr = st.selectbox("Region", sorted({f"{h}.{r}" for h, r in change[["hemisphere", "region"]].itertuples(
            index=False)}), key="lr_rob_r")
        h_, r_ = rr.split(".", 1)

        def fit_a(ch):
            out = ls.regional_change(ch[(ch["hemisphere"] == h_) & (ch["region"] == r_)], measure, "none",
                                     ci_method, n_boot=500, min_patients=int(min_p))
            return out[0] if out else ls.StatResult("A", "", "", "", "", "", np.nan, "")
        R = ls.robustness(change, contacts, qc, fit_change=fit_a, measure=measure)
        title, units = f"Robustness: {measure} change in {rr}", ls.MEASURES[measure][1]
    else:
        R = ls.robustness(change, contacts, qc, fit_table=lambda t: ls.change_vs_spikes(t, measure, log_rate)["within"],
                          measure=measure, distance_threshold_mm=dist, spike_threshold=spike_thr, agg=agg)
        title = "Robustness: within-patient spike slope"
        units = f"{ls.MEASURES[measure][1]} per {'log1p(spikes/min)' if log_rate else 'spikes/min'}"
    show(lf.robustness_figure(R, title, units, **kw))
    ui.df(R.round(5))

with t_exp:
    st.markdown(f"**{len(bundles)} figures** and **{len(results)} result records** from the current settings.")
    tag = "synthetic_research_cohort" if is_synth else "cohort"
    if st.button("Export figures, data and settings", type="primary"):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = output_dir(cfg, f"_{tag}", "longitudinal_figures", f"{stamp}_{label.lower()}")
        files = []
        for b in bundles.values():
            files += lf.export(b, out)
        ls.results_frame(results).to_csv(out / "results.csv", index=False)
        from urneuro.exports import write_json
        write_json(settings, out / "analysis_settings.json")
        st.success(f"Wrote {len(files) + 2} files to {out}")
    st.caption("Each figure is written as SVG, PDF and 300 dpi PNG with <name>_data.csv (the plotted values) and "
               "<name>_settings.json (the settings that produced it); results.csv holds every result record with "
               "its plain-language summary.")
