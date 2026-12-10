"""Page 1: Overview: subject registry, processing and QC progress, filters."""

import pandas as pd
import streamlit as st

from urneuro import discovery, exports, ui
from urneuro.config import output_dir

st.title("Overview")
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

c = st.columns(8)
c[0].metric("Subjects", len(reg))
c[1].metric("Complete recons", int((reg.recon_status == "Complete").sum()))
c[2].metric("Not complete", int((reg.recon_status != "Complete").sum()))
c[3].metric("Thickness extracted", f"{int((reg.thickness_status == 'Extracted').sum())}/{len(reg)}")
c[4].metric("Manual QC reviewed", f"{int((reg.qc_status != 'Not reviewed').sum())}/{len(reg)}")
c[5].metric("Electrodes mapped", f"{int((reg.electrode_mapping == 'Mapped').sum())}/{int(reg.electrodes_available.sum())}")
c[6].metric("Figure QC", f"{int((reg.figure_qc == 'Generated').sum())}")
c[7].metric("Longitudinal eligible", int(reg.longitudinal_eligible.sum()))

with st.expander("Filters", expanded=True):
    f1, f2, f3, f4 = st.columns(4)
    rs = f1.multiselect("Reconstruction status", discovery.STATUSES, default=[])
    qs = f2.multiselect("Manual QC status", ["Pass", "Needs review", "Fail", "Not reviewed"], default=[])
    miss = f3.multiselect("Missing input", ["electrode coordinates", "MRI–CT registration", "implant sheet",
                                            "thickness outputs"], default=[])
    q = f4.text_input("Search subject")
view = reg.copy()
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
    view = view[view.subject.str.contains(q, case=False)]

cols = ["subject", "recon_status", "recon_fs_version", "recon_warnings", "missing_files", "thickness_status",
        "automated_qc", "qc_status", "n_shafts", "n_contacts", "electrode_mapping", "registration_available",
        "implant_sheets", "figure_qc", "longitudinal_eligible", "longitudinal_reason", "recon_dir"]
# The key follows the filters, so ticks clear when the rows change and can never point at the wrong subject.
table_key = "overview_table_" + "|".join([",".join(rs), ",".join(qs), ",".join(miss), q])
st.caption("Tick the patients you want for batch processing. To tick every row shown, hover over the "
           "header's first cell and click the box that appears. "
           "With nothing ticked, the batch buttons use every row the filters leave.")
sel = st.dataframe(view[cols], width="stretch", hide_index=True, on_select="rerun", selection_mode="multi-row",
                   key=table_key)
rows = sel.selection.rows if sel and sel.selection else []
ticked = view.iloc[rows]["subject"].tolist()
if len(ticked) == 1:
    st.session_state["subject"] = ticked[0]
    st.success(f"Selected {ticked[0]}. Open another page to work on it, or tick more rows for a batch run.")
elif ticked:
    st.info(f"{len(ticked)} ticked for batch processing: {', '.join(ticked)}.")

st.caption("Status definitions: Complete = all required files present and non-empty and recon-all recorded a "
           "successful finish. Incomplete = required files missing. Unreadable = empty/unreadable required files. "
           "Failed = recon-all.error present. Missing = no reconstruction directory. Unknown = files present but no "
           "completion record. Warnings (e.g. stale IsRunning locks, pial symlink fallback) do not change the status.")

st.subheader("Batch processing")
b1, b2, b3 = st.columns(3)
targets, skipped = discovery.batch_targets(view, ticked)
which = "ticked" if ticked else "filtered"
if skipped:
    st.caption(f"Skipped, no reconstruction: {', '.join(skipped)}.")
if b1.button(f"Extract thickness ({len(targets)} {which})", disabled=not targets):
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
if b2.button(f"Run automated QC ({len(targets)} {which})", disabled=not targets):
    from urneuro.qc import automated, reports
    prog = st.progress(0.0)
    for i, s in enumerate(targets):
        r = discovery.find(recs, s)
        reports.write_qc_outputs(cfg, r, automated.run_checks(cfg, r))
        prog.progress((i + 1) / len(targets), text=s)
    st.rerun()
p = output_dir(cfg, create=False) / "subject_registry.csv"
if b3.button("Save subject registry"):
    exports.write_table(reg, output_dir(cfg) / "subject_registry.csv", cfg)
ui.download_file(p, "Download subject_registry.csv")
