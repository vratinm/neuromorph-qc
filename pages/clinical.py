"""Page: clinical contact annotations, thickness by annotation group, and clinical concordance checks."""

import pandas as pd
import plotly.express as px
import streamlit as st

from urneuro import clinical, ui
from urneuro.config import expand

st.title("Clinical Annotations")
ui.guide("clinical")
cfg = ui.cfg()
rec = ui.current_record()
if rec is None:
    st.stop()
if not ui.need(bool(rec.n_contacts), "Needs localized electrode coordinates for this subject."):
    st.stop()

sheets = (cfg.get("electrodes", {}) or {}).get("implant_sheets", {}) or {}
status = {k: (expand(sheets.get(k), rec.subject) if sheets.get(k) else None) for k in
          ("contact_annotations", "clinical_grey_white", "targets")}
st.caption("Optional inputs (local files, never uploaded): "
           + " · ".join(f"{k}: {'found' if p and p.exists() else 'not available'}" for k, p in status.items()))


@st.cache_data(show_spinner="Running clinical checks…")
def run(subject, key):
    r = next(x for x in ui.registry() if x.subject == subject)
    out = clinical.run_subject(cfg, r)
    return {k: v for k, v in out.items() if k != "tables"}, out["tables"]


stamp = tuple((k, p.stat().st_mtime_ns) for k, p in status.items() if p and p.exists())
try:
    summary, tables = run(rec.subject, (stamp, str(st.session_state.get("config_path"))))
except clinical.AnnotationError as e:
    st.error(f"Annotation file rejected:\n\n{e}")
    st.stop()
if not tables:
    st.info("None of the optional clinical inputs exist for this subject. Add `contact_annotations.tsv` "
            "(scope, target, category, value, detail, source), a grey/white chart or a targets sheet.")
    st.stop()

tabs = st.tabs(["Thickness by annotation", "Contact labels", "Grey/white concordance", "Target concordance"])
with tabs[0]:
    tb = tables.get("thickness_by_annotation.csv")
    if ui.need(tb is not None and len(tb) > 0, "No contact annotations for this subject."):
        st.caption("Descriptive only. Labelled means the clinical source names the contact (or its shaft); "
                   "unlabelled is not the same as uninvolved. Contacts share shafts and one subject, so no test "
                   "statistic is given.")
        ui.df(tb.drop(columns=["note"]).round(3))
        labels = tables["contact_labels.csv"]
        from urneuro.electrodes import pipeline
        m = pipeline.run_subject(cfg, rec, write=False)["mapping"][["contact_id", "local_thickness_mm"]]
        d = labels.merge(m, on="contact_id")
        grouping = st.selectbox("Grouping", list(clinical.GROUPINGS),
                                format_func=lambda g: clinical.GROUPINGS[g][2])
        col, rule, desc = clinical.GROUPINGS[grouping]
        d["group"] = rule(d[col]).map({True: "labelled", False: "not labelled"})
        st.plotly_chart(px.strip(d.dropna(subset=["local_thickness_mm"]), x="group", y="local_thickness_mm",
                                 color="shaft", hover_data=["contact_id"],
                                 labels={"local_thickness_mm": "5 mm geodesic-disc thickness (mm)", "group": desc}),
                        width="stretch")
with tabs[1]:
    lab = tables.get("contact_labels.csv")
    if ui.need(lab is not None, "No contact annotations for this subject."):
        only = st.toggle("Only labelled contacts", value=True)
        v = lab
        if only:
            v = lab[(lab[["spike_maximal", "ictal_shaft", "stim_functional", "stim_seizure"]] != "").any(axis=1)
                    | lab[["hfo", "slowing", "stim_afterdischarge", "stim_cleared"]].any(axis=1)]
        ui.df(v)
with tabs[2]:
    tc = tables.get("tissue_concordance.csv")
    if ui.need(tc is not None, "No clinical grey/white chart for this subject."):
        a, b = st.columns(2)
        a.metric("Agreement with clinical reading", f"{summary.get('tissue_agreement_fraction', 0):.0%}")
        b.metric("Contacts flagged for review", summary.get("tissue_contacts_needing_review"))
        ui.df(pd.crosstab(tc["clinical_tissue"], tc["tissue_class"], margins=True).reset_index())
        st.caption("Grey includes deep grey matter (hippocampus/amygdala, subcortical). Review notes also flag "
                   "contacts read as white or outside that still receive thickness under the eligibility rules.")
        ui.df(tc[tc["needs_review"]].round(2))
with tabs[3]:
    tg = tables.get("target_concordance.csv")
    if ui.need(tg is not None, "No targets sheet for this subject."):
        st.caption(f"Planned target vs labels of the {cfg.get('clinical', {}).get('deep_contacts', 2)} deepest "
                   "contacts (FreeSurfer aseg / Desikan–Killiany). Keyword map: `clinical.target_keywords` in config.")
        ui.df(tg)
