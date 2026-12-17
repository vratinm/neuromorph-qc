"""Page 1: Overview: subject registry, processing and QC progress, filters."""

from hashlib import sha256

import streamlit as st

from urneuro import discovery, exports, ui
from urneuro.config import output_dir

st.html("""
<style>
.stApp [data-testid="stMain"] [data-testid="stElementContainer"]:has(h1){
  min-height:44px!important;overflow:visible!important;align-items:flex-start!important;background:none!important;border:0!important;padding:0!important;margin:0!important}
.stApp h1{font-size:32px!important;color:inherit!important}
.stApp h1::before{display:none!important}
.st-key-work_queue{container-type:inline-size}
.st-key-work_queue [role="radiogroup"]{display:grid!important;align-items:stretch!important;grid-template-columns:repeat(5,minmax(0,1fr));
  gap:0 22px!important;width:100%;border-bottom:1px solid var(--line-2)}
.st-key-work_queue [role="radiogroup"]>div{width:100%!important;min-width:0;max-width:none!important}
.st-key-work_queue label[data-testid="stRadioOption"]{width:100%!important;max-width:none!important;cursor:pointer;
  height:100%;padding:11px 0;border-top:1px solid var(--line-2);align-items:stretch!important;margin:0!important}
.st-key-work_queue label[data-testid="stRadioOption"]>div>div:first-child{display:none}
.st-key-work_queue label[data-testid="stRadioOption"]>div{width:100%;padding:0;gap:0}
.st-key-work_queue [role="radiogroup"] p{font-size:14px;line-height:1.3}
.st-key-work_queue [role="radiogroup"] strong{display:block;font-size:26px;font-weight:550;letter-spacing:-.03em;margin-bottom:2px}
.st-key-work_queue label:has(:checked){box-shadow:inset 0 3px var(--accent)}
.st-key-work_queue label:has(:checked) p{color:var(--accent);font-weight:650}
.st-key-work_queue label:hover p{color:var(--accent)}
.st-key-work_queue label:has(:focus-visible){outline:2px solid var(--accent)}
.st-key-dashboard [data-testid="stExpander"] details{border:0;border-radius:0}
.st-key-dashboard [data-testid="stExpander"] summary{padding-left:0}
.st-key-dashboard [data-testid="stExpanderDetails"]{padding-inline:0}
.st-key-dashboard [data-testid="stHorizontalBlock"]{align-items:center}
@container(max-width:765px){
  .st-key-work_queue [role="radiogroup"]{grid-template-columns:repeat(2,minmax(0,1fr));gap:0 20px!important}
  .st-key-work_queue [role="radiogroup"] p{display:flex;align-items:center;gap:10px}
  .st-key-work_queue [role="radiogroup"] strong{font-size:22px;min-width:42px}
  .st-key-work_queue label[data-testid="stRadioOption"]{padding:7px 0}
}
@container(max-width:540px){
  .st-key-work_queue [role="radiogroup"] p{display:block}
  .st-key-work_queue [role="radiogroup"]{grid-template-columns:repeat(2,minmax(0,1fr));gap:0 14px!important}
  .st-key-work_queue [role="radiogroup"] strong{font-size:22px}
  .st-key-work_queue [role="radiogroup"] p{font-size:13px}
  .st-key-work_queue label[data-testid="stRadioOption"]{padding:8px 0}
}
</style>
""")
st.title("Overview", anchor=False)
ui.guide("overview")
cfg = ui.cfg()
recs = ui.registry()
if not ui.need(bool(recs), "No subjects found. Configure `freesurfer.subjects_dirs` in config.local.yaml "
               "(path + layout, e.g. `{subject}` for a standard SUBJECTS_DIR)."):
    st.stop()

reg = discovery.registry_table(recs)
reg["electrode_mapping"] = [("Mapped" if (output_dir(cfg, s, "electrodes", create=False) / "electrode_mapping.csv").exists()
                             else ("Not run" if n else "No coordinates")) for s, n in zip(reg["subject"], reg["n_contacts"])]
reg["figure_qc"] = ["Generated" if (output_dir(cfg, s, "figure_qc", "current", create=False) / "figure_qc_summary.json").exists()
                    else "Not generated" for s in reg["subject"]]
reg["automated_qc"] = ["Run" if (output_dir(cfg, s, "qc", create=False) / "qc_automated_checks.csv").exists()
                       else "Not run" for s in reg["subject"]]

# Counts always refer to the whole registry. Additional filters refine the chosen set.
complete = reg.recon_status.eq("Complete")
pending = reg.qc_status.eq("Not reviewed")
queues = {
    "All subjects": reg.subject.notna(),
    "Awaiting manual review": complete & pending,
    "Reconstruction issues": ~complete,
    "Manual QC reviewed": ~pending,
    "Flagged by reviewer": reg.qc_status.isin(["Needs review", "Fail"]),
    "Complete reconstructions": complete,
    "Thickness extracted": reg.thickness_status.eq("Extracted"),
    "Electrodes mapped": reg.electrode_mapping.eq("Mapped"),
    "Figures generated": reg.figure_qc.eq("Generated"),
    "Longitudinal eligible": reg.longitudinal_eligible,
}
counts = {name: str(int(mask.sum())) for name, mask in queues.items()}
counts["Electrodes mapped"] += f"/{int(reg.electrodes_available.sum())}"


def clear_batch():
    st.session_state["batch_revision"] = st.session_state.get("batch_revision", 0) + 1


def reset_filters():
    clear_batch()
    for key in ("filter_recon", "filter_qc", "filter_missing"):
        st.session_state[key] = []
    st.session_state["filter_search"] = ""
    st.session_state["work_queue"] = "All subjects"


if st.session_state.get("dashboard_source") != st.session_state.get("config_path"):
    st.session_state["dashboard_source"] = st.session_state.get("config_path")
    reset_filters()

with st.container(key="dashboard"):
    queue = st.radio("Filter the registry", list(queues), horizontal=True, key="work_queue",
                     format_func=lambda name: f"**{counts[name]}** {name}",
                     label_visibility="collapsed", width="stretch")
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        q = st.text_input("Search subject", placeholder="Search subjects", label_visibility="collapsed",
                          key="filter_search", width=200)
        st.button("Reset filters", type="tertiary", on_click=reset_filters)
    with st.expander("More filters"):
        f1, f2, f3 = st.columns(3)
        rs = f1.multiselect("Reconstruction status", discovery.STATUSES, key="filter_recon")
        qs = f2.multiselect("Manual QC status", ["Pass", "Needs review", "Fail", "Not reviewed"], key="filter_qc")
        miss = f3.multiselect("Missing input", ["electrode coordinates", "MRI–CT registration", "implant sheet",
                                               "thickness outputs"], key="filter_missing")

view = reg.loc[queues[queue]]
if rs:
    view = view[view.recon_status.isin(rs)]
if qs:
    view = view[view.qc_status.isin(qs)]
if "electrode coordinates" in miss:
    view = view[~view.electrodes_available]
if "MRI–CT registration" in miss:
    view = view[~view.registration_available]
if "implant sheet" in miss:
    view = view[view.implant_sheets == ""]
if "thickness outputs" in miss:
    view = view[view.thickness_status != "Extracted"]
if q:
    view = view[view.subject.str.contains(q.strip(), case=False, regex=False)]

labels = {
    "subject": "Subject", "recon_status": "Reconstruction", "qc_status": "Manual review",
    "thickness_status": "Thickness", "automated_qc": "Automated QC", "electrode_mapping": "Electrodes",
    "figure_qc": "Figures", "longitudinal_eligible": "Longitudinal", "longitudinal_reason": "Eligibility details",
    "recon_warnings": "Warnings", "missing_files": "Missing files", "recon_fs_version": "FreeSurfer",
    "n_shafts": "Shafts", "n_contacts": "Contacts", "registration_available": "MRI–CT registration",
    "implant_sheets": "Implant sheets", "recon_dir": "Reconstruction folder",
}
if queue == "Reconstruction issues":
    labels = {k: labels[k] for k in ("subject", "recon_status", "missing_files", "recon_warnings")} | labels

# Include the subject order and source so a rescan or filter change cannot reuse stale row indices.
subjects = view.subject.tolist()
# Moving in the sidebar must not leave a different subject armed for processing.
if st.session_state.get("overview_subject") != st.session_state.get("subject"):
    clear_batch()
    st.session_state["overview_subject"] = st.session_state.get("subject")
scope = (st.session_state.get("config_path"), st.session_state.get("batch_revision"), subjects, queue, rs, qs, miss, q)
table_key = "overview_table_" + sha256(repr(scope).encode()).hexdigest()[:16]


def select_subject():
    # Selection callbacks run before the sidebar's Subject widget is instantiated.
    rows = st.session_state[table_key]["selection"]["rows"]
    if len(rows) == 1 and 0 <= rows[0] < len(subjects):
        st.session_state["subject"] = subjects[rows[0]]
        st.session_state["overview_subject"] = subjects[rows[0]]


st.markdown(f"**{queue}** — {len(view)} of {len(reg)} subjects")
if rs or qs or miss:
    st.caption("Additional filters — " + ", ".join(rs + qs + miss))
if queue == "Awaiting manual review":
    st.caption("Complete reconstructions with no manual review. Select a row to open its quality checks.")
elif queue == "Longitudinal eligible":
    st.caption("Longitudinal analysis requires at least two dated MRI sessions.")
    if not queues[queue].any():
        with st.expander("Why subjects are ineligible"):
            st.dataframe(reg[["subject", "longitudinal_reason"]].rename(columns=labels), hide_index=True)
if len(view):
    sel = st.dataframe(view[list(labels)], width="stretch", hide_index=True, on_select=select_subject,
                       selection_mode="multi-row", column_config={**labels, "subject": st.column_config.TextColumn(
                           "Subject", pinned=True)}, key=table_key)
    ticked = view.iloc[sel.selection.rows]["subject"].tolist()
else:
    st.caption("No matching subjects. Choose another count or reset the filters.")
    ticked = []
if len(ticked) == 1:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.write(f"Selected **{ticked[0]}**")
        st.page_link("pages/freesurfer_qc.py", label="Open manual review →")
        st.page_link("pages/electrode_mapping.py", label="Inspect mapping →")

with st.expander("Reconstruction status definitions"):
    st.write("Complete means all required files are present and non-empty and recon-all recorded a successful "
             "finish. Incomplete means files are missing. Unreadable means files are empty or unreadable. "
             "Failed means recon-all.error is present. Missing means there is no reconstruction. Unknown means "
             "the files are present without a completion record. Warnings do not change the status.")

st.subheader("Batch processing")
use_all = False
if len(view) and not ticked:
    scope_label = f"Use all {len(view)} filtered subjects" if len(view) > 1 else "Use the filtered subject"
    use_all = st.checkbox(scope_label, key="all_" + table_key)
targets, skipped = discovery.batch_targets(view, ticked) if ticked or use_all else ([], [])
if targets:
    st.write(f"**{len(targets)} to process** — " + ", ".join(targets))
elif not skipped:
    st.caption("Select rows or use all filtered subjects." if len(view) else "No subjects to process.")
if skipped:
    st.caption(f"Skipped, no reconstruction — {', '.join(skipped)}.")
b1, b2, b3 = st.columns(3)
if b1.button(f"Extract thickness ({len(targets)})", disabled=not targets):
    prog = st.progress(0.0)
    for i, s in enumerate(targets):
        r = discovery.find(recs, s)
        exports.run_thickness(cfg, s, r.recon_dir)
        prog.progress((i + 1) / len(targets), text=s)
    for name in ("regional_thickness.csv", "hemispheric_asymmetry.csv", "patient_thickness_summary.csv"):
        d = exports.cohort_table(cfg, [r.subject for r in recs], name)
        if len(d):
            exports.write_table(d, output_dir(cfg, "cohort") / name, cfg)
    ui.refresh_registry()
    st.rerun()
if b2.button(f"Run automated QC ({len(targets)})", disabled=not targets):
    from urneuro.qc import automated, reports
    prog = st.progress(0.0)
    for i, s in enumerate(targets):
        r = discovery.find(recs, s)
        reports.write_qc_outputs(cfg, r, automated.run_checks(cfg, r))
        prog.progress((i + 1) / len(targets), text=s)
    st.rerun()
p = output_dir(cfg, create=False) / "subject_registry.csv"
if b3.button("Save full registry"):
    exports.write_table(reg, output_dir(cfg) / "subject_registry.csv", cfg)
ui.download_file(p, "Download subject_registry.csv")
