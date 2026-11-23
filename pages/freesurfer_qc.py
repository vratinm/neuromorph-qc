"""Page 3: FreeSurfer QC: automated checks, slice viewer with overlays, manual QC, screenshots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from neuromorph_qc import freesurfer_io as fsio
from neuromorph_qc import ui
from neuromorph_qc.config import output_dir
from neuromorph_qc.qc import anatomical, automated, manual, reports
from neuromorph_qc.qc.automated import DK_REGIONS

st.title("FreeSurfer Reconstruction QC")
cfg = ui.cfg()
rec = ui.current_record()
if rec is None:
    st.stop()
st.caption(f"{rec.subject} · {rec.recon_status} · FreeSurfer {rec.recon_fs_version} · {rec.recon_dir}")
if not ui.need(rec.recon_status != "Missing", "No reconstruction directory: nothing to inspect."):
    st.stop()
qc_out = output_dir(cfg, rec.subject, "qc", create=False)
store = manual.QCStore(cfg)
tabs = st.tabs(["Automated checks", "Anatomical viewer", "Manual QC", "Screenshots", "Report"])

with tabs[0]:
    p = qc_out / "qc_automated_checks.csv"
    if st.button("Run automated checks", type="primary" if not p.exists() else "secondary"):
        with st.spinner("Checking files, surfaces, statistics and alignment…"):
            res = automated.run_checks(cfg, rec)
            reports.write_qc_outputs(cfg, rec, res)
    if p.exists():
        res = pd.read_csv(p)
        s = automated.summarize(res)
        a, b, c = st.columns(3)
        a.metric("Checks", s["n_checks"])
        b.metric("Failed errors", s["n_errors"])
        c.metric("Warnings", s["n_warnings"])
        st.caption(s["note"])
        only = st.toggle("Show only checks needing attention", value=True)
        view = res[~res.passed] if only else res
        ui.df(view[["category", "check", "hemi", "passed", "severity", "value", "threshold", "detail"]])
    else:
        st.info("Automated checks have not been run.")

with tabs[1]:
    mri = Path(rec.recon_dir) / "mri"
    bases = [v for v in ("brain.mgz", "T1.mgz", "orig.mgz", "norm.mgz") if (mri / v).exists()]
    if ui.need(bool(bases), "No MRI volume (brain/T1/orig.mgz) available."):
        c1, c2, c3, c4 = st.columns(4)
        base = c1.selectbox("Volume", bases)
        plane = c2.radio("Plane", ["coronal", "axial", "sagittal"], horizontal=True)
        overlays = c3.multiselect("Overlays", ["white surface", "pial surface", "ribbon", "aseg", "brainmask"],
                                  default=["white surface", "pial surface"])
        conv = c4.radio("Convention", ["neurological", "radiological"], horizontal=True,
                        index=0 if cfg["qc"].get("display_convention") == "neurological" else 1)

        @st.cache_resource(show_spinner="Loading volume…")
        def vol(path):
            return anatomical.load_canonical(path)

        @st.cache_resource(show_spinner="Loading surfaces…")
        def surfs(recon):
            return anatomical._subject_surfaces(Path(recon))

        V = vol(str(mri / base))
        axis = anatomical.PLANES[plane]
        n = V.data.shape[axis]
        idx = st.slider("Slice (canonical RAS grid)", 0, n - 1, n // 2)
        S = {}
        if "white surface" in overlays or "pial surface" in overlays:
            allS = surfs(rec.recon_dir)
            S = {k: v for k, v in allS.items() if ("white surface" in overlays and k.endswith("white")) or
                 ("pial surface" in overlays and k.endswith("pial"))}
        seg = None
        for name, f in (("ribbon", "ribbon.mgz"), ("aseg", "aseg.mgz"), ("brainmask", "brainmask.mgz")):
            if name in overlays and (mri / f).exists():
                d = vol(str(mri / f)).data
                seg = (d > 0).astype(np.int16) if name == "brainmask" else d
        fig, ax = plt.subplots(figsize=(7, 7), dpi=110)
        fig.patch.set_facecolor("black")
        anatomical.render_slice(ax, V, plane, idx, surfaces=S, seg=seg, convention=conv)
        ax.set_title(f"{rec.subject} · {base} · {plane} {idx} · white=yellow, pial=red", color="white", fontsize=9)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Surfaces (surface RAS) are mapped to the display grid with canonical_vox = inv(A_canon)·M_scanner·"
                   "inv(M_tkr)·p, verified by the automated ribbon-alignment check and unit tests.")

with tabs[2]:
    reviewer = st.session_state.get("reviewer", "")
    st.markdown(f"**Current manual status:** {store.latest_status(rec.subject) or 'Not reviewed'} "
                "(automated warnings never change this)")
    with st.form("qc_status"):
        status = st.radio("Decision", manual.QC_STATUSES[:3], horizontal=True)
        notes = st.text_area("Notes")
        if st.form_submit_button("Record decision"):
            try:
                store.record_status(rec.subject, status, reviewer, notes)
                ui.refresh_registry()
                st.toast(f"Recorded {status} for {rec.subject}")
                st.rerun()
            except ValueError as e:
                st.error(str(e))
    with st.form("qc_finding"):
        st.markdown("**Add a finding** (multiple per subject allowed)")
        f1, f2, f3 = st.columns(3)
        hemi = f1.selectbox("Hemisphere", ["lh", "rh", "both", "n/a"])
        region = f2.selectbox("Region", ["whole hemisphere", "subcortical", "other"] + DK_REGIONS)
        cat = f3.selectbox("Problem category", manual.PROBLEM_CATEGORIES)
        g1, g2 = st.columns(2)
        sev = g1.selectbox("Severity", manual.SEVERITIES)
        action = g2.text_input("Recommended action", placeholder="e.g. brainmask edit, control points, rerun")
        fnotes = st.text_area("Finding notes")
        if st.form_submit_button("Add finding"):
            try:
                store.add_finding(manual.Finding(rec.subject, reviewer, hemi, region, cat, sev, fnotes, action))
                st.toast("Finding recorded")
                st.rerun()
            except ValueError as e:
                st.error(str(e))
    st.markdown("**Decision history**")
    ui.df(store.log(rec.subject))
    st.markdown("**Findings**")
    fd = store.findings(rec.subject, include_retracted=False)
    ui.df(fd)
    if len(fd):
        rid = st.selectbox("Retract finding", [""] + fd["finding_id"].tolist())
        if rid and st.button("Retract (kept in history)"):
            store.retract_finding(rid, reviewer or "unknown")
            st.rerun()

with tabs[3]:
    man_p = qc_out / "qc_screenshots" / "manifest.csv"
    c1, c2 = st.columns(2)
    views = c1.multiselect("Views", list(anatomical.SCREENSHOT_VIEWS), default=list(anatomical.SCREENSHOT_VIEWS))
    if c1.button("Generate standardized screenshots"):
        with st.spinner("Rendering…"):
            anatomical.standard_screenshots(cfg, rec, views)
    cmd = anatomical.freeview_command(cfg, rec, "coronal")
    if cmd:
        c2.code(" ".join(cmd), language="bash")
        if c2.button("Open in Freeview (local)"):
            import subprocess
            subprocess.Popen(cmd, start_new_session=True)
            c2.info("Freeview launched (reads the subject directory; nothing is written).")
    else:
        c2.info("Freeview not found (set freesurfer.home).")
    if man_p.exists():
        man = pd.read_csv(man_p)
        st.caption(f"{len(man)} screenshots · generated automatically · NOT manually reviewed")
        v = st.selectbox("View", sorted(man["view"].unique()))
        sub = man[man["view"] == v]
        cols = st.columns(3)
        for i, (_, r) in enumerate(sub.iterrows()):
            cols[i % 3].image(str(qc_out / "qc_screenshots" / r["file"]), caption=f"{r['plane']} {r['slice_index_canonical']}")

with tabs[4]:
    if st.button("Write QC report"):
        p = qc_out / "qc_automated_checks.csv"
        res = pd.read_csv(p) if p.exists() else automated.run_checks(cfg, rec)
        reports.write_qc_outputs(cfg, rec, res)
    for f in ("qc_report.html", "qc_summary.json", "qc_log.csv", "qc_findings.csv", "qc_automated_checks.csv"):
        ui.download_file(qc_out / f)
    if (qc_out / "qc_report.html").exists():
        st.caption(f"Open locally: {qc_out / 'qc_report.html'}")
