"""Page 5: Electrode figure QC: 3D reconstruction, inventory, geometry, geodesic diagnostics, validation,
checklist, MRI–CT alignment and exports."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from urneuro import ui
from urneuro.config import output_dir, subject_cfg
from urneuro.electrodes import ct_alignment
from urneuro.electrodes.coordinates import SubjectFrame, apply
from urneuro.figure_qc import consistency, reports, visualization
from urneuro.qc import anatomical, manual

st.title("Electrode Reconstruction Figure QC")
ui.guide("figure_qc")
cfg = ui.cfg()
rec = ui.current_record()
if rec is None:
    st.stop()
if not ui.need(bool(rec.n_contacts), "This page needs localized electrode coordinates for the subject "
               "(configure `electrodes.sources`). Structural pages remain available without them."):
    st.stop()

refs = ["current"] + list((subject_cfg(cfg, rec.subject).get("figure_references") or {}))
c1, c2, c3 = st.columns([2, 1, 1])
ref = c1.selectbox("Dataset", refs, format_func=lambda r: "Current localization" if r == "current" else
                   f"Figure reference: {r}")
mode = c2.radio("Mode", ["presentation", "diagnostic"], horizontal=True)
reference = None if ref == "current" else ref
if ref != "current":
    st.caption(subject_cfg(cfg, rec.subject)["figure_references"][ref].get("description", ""))


@st.cache_resource(show_spinner="Mapping contacts and building the figure…")
def build(subject, reference, cfg_key, nonce, fingerprint, settings, source_stamp):
    r = next(x for x in ui.registry() if x.subject == subject)
    return reports.run_figure_qc(cfg, r, reference=reference)


from urneuro.electrodes.pipeline import recon_fingerprint, settings_key  # noqa: E402
# cache key: changes when settings, reconstruction files or the electrode table change, or on explicit re-run
_src = None
try:
    from urneuro.electrodes.pipeline import primary_source
    _src = primary_source(cfg, rec.subject)
except Exception:  # noqa: BLE001
    pass
_src_stamp = (str(_src[0]), _src[0].stat().st_mtime_ns) if _src else None
key = (rec.subject, reference, str(st.session_state.get("config_path")), st.session_state.get("fig_nonce", 0),
       recon_fingerprint(rec.recon_dir), settings_key(cfg) + repr(cfg.get("figure")), _src_stamp)
if c3.button("Re-run figure QC"):
    st.session_state["fig_nonce"] = st.session_state.get("fig_nonce", 0) + 1
    st.rerun()
R = build(*key)
spec, ctx = R["spec"], R["context"]
m = ctx["mapping"]


@st.cache_resource(show_spinner="Loading surfaces…")
def surfaces(recon, cell):
    return reports.display_surfaces(type("R", (), {"recon_dir": recon})(), cell)


tabs = st.tabs(["3D reconstruction", "Inventory", "Geometry", "Geodesic sampling", "Figure-to-data validation",
                "Checklist", "MRI–CT alignment", "Exports"])

with tabs[0]:
    o = st.columns([1, 3])
    cell = o[0].select_slider("Mesh detail (mm)", [1.5, 2.0, 2.5, 3.0, 4.0], value=2.5,
                              help="Changes the surface geometry, so it re-renders. All other view controls below "
                                   "act directly in the browser and update live.")
    o[1].caption("Hemispheres, opacity, contact size, camera and labels update instantly in the viewer (no reload). "
                 "Drag to rotate, scroll to zoom, right-drag to pan.")

    @st.cache_data(show_spinner="Building 3D viewer…", max_entries=8)
    def viewer(subject, reference, mode_, cell_, key_, theme_):
        sp = visualization.build_spec(subject, m, cfg, ctx["trajectories"], ctx["match"], mode_)
        return visualization.live_viewer_html(sp, surfaces(rec.recon_dir, cell_), mode=mode_, theme=theme_)

    import streamlit.components.v1 as components
    theme = getattr(st.context.theme, "type", None) or "light"   # match the app's light or dark mode
    components.html(viewer(rec.subject, reference, mode, cell, key, theme), height=800, scrolling=False)
    st.caption("Hover a contact for its record. Save PNG exports the current view at 3x resolution, always on "
               "white for slides and papers. "
               "Solid grey = localized shaft; orange dashed = provisional CT-detected trajectory (not localized); "
               "open circle = no usable thickness.")
    cid = st.selectbox("Contact details", [""] + m["contact_id"].tolist())
    if cid:
        r = m.set_index("contact_id").loc[cid]
        fields = ["subject", "shaft", "contact_number", "x", "y", "z", "space", "x_native", "y_native", "z_native",
                  "native_space", "nearest_vertex", "hemisphere", "anatomical_region", "dist_mid_vertex_mm",
                  "dist_mid_surface_mm", "tissue_class", "geodesic_radius_mm", "disc_n_vertices", "disc_n_valid",
                  "disc_valid_fraction", "local_thickness_mm", "thickness_summary_method", "missingness_label",
                  "missingness_reason", "qc_status", "qc_flags", "geometry_flags"]
        st.json({k: (None if pd.isna(r.get(k)) else (r.get(k).item() if hasattr(r.get(k), "item") else r.get(k)))
                 for k in fields if k in r.index})

with tabs[1]:
    s = R["summary"]["counts"]
    cc = st.columns(5)
    for i, k in enumerate(["total_shafts", "localized_shafts", "provisional_shafts", "localized_contacts",
                           "contacts_without_thickness"]):
        cc[i].metric(k.replace("_", " "), s[k])
    ui.df(R["inventory"])
    if ctx["match"] is not None:
        st.markdown("**Provisional trajectories vs localized shafts**")
        ui.df(ctx["match"].round(2))

with tabs[2]:
    ui.df(ctx["result"]["shafts"].round(3))
    g = m.dropna(subset=["spacing_next_mm"]) if "spacing_next_mm" in m else pd.DataFrame()
    if len(g):
        st.plotly_chart(px.strip(g, x="shaft", y="spacing_next_mm", hover_data=["contact_id"],
                                 labels={"spacing_next_mm": "spacing to next contact (mm)"}), width="stretch")
    flagged = m[m.get("geometry_flags", pd.Series("", index=m.index)).fillna("") != ""]
    st.markdown(f"**Contacts with geometry flags ({len(flagged)})**")
    ui.df(flagged[["contact_id", "shaft", "contact_number", "residual_mm", "spacing_prev_mm", "spacing_next_mm",
                   "bend_deg", "geometry_flags"]].round(3) if len(flagged) else flagged)

with tabs[3]:
    e = m[m["eligible"].astype(bool)]
    if ui.need(len(e) > 0, "No eligible contacts."):
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(e, x="disc_n_valid", nbins=30, labels={"disc_n_valid": "valid vertices in 5 mm disc"}),
                       width="stretch")
        b.plotly_chart(px.histogram(e, x="disc_area_coverage", nbins=30,
                                    labels={"disc_area_coverage": "valid area / (π r²)"}), width="stretch")
        st.plotly_chart(px.scatter(e, x="local_thickness_mm", y="euclid_ball_mean_mm", color="shaft",
                                   hover_data=["contact_id", "euclid_ball_not_in_disc"],
                                   labels={"local_thickness_mm": "geodesic disc (mm)",
                                           "euclid_ball_mean_mm": "Euclidean ball, diagnostic only (mm)"}),
                        width="stretch")
        st.caption(f"Disc: Dijkstra on the {cfg['mapping']['surface_for_anchor']} mesh, edge lengths ÷ "
                   f"{cfg['geodesic']['edge_scale']}; summary = {cfg['geodesic']['summary']}; invalid (medial wall) "
                   "vertices never averaged. The Euclidean ball can include the opposite sulcal bank.")
        ui.df(e[["contact_id", "anatomical_region", "local_thickness_mm", "thickness_uniform_mean_mm",
                 "thickness_area_weighted_mm", "thickness_median_mm", "disc_n_vertices", "disc_n_valid",
                 "disc_valid_fraction", "disc_n_labels", "euclid_ball_mean_mm", "euclid_ball_not_in_disc"]].round(3))

with tabs[4]:
    v = pd.concat([R["validation"], R["evidence"]], ignore_index=True)
    a, b, c = st.columns(3)
    a.metric("Pass", int((v.status == "pass").sum()))
    b.metric("Fail", int((v.status == "fail").sum()))
    c.metric("Not applicable", int((v.status == "not_applicable").sum()))
    st.caption("Checks operate on the rendered Plotly figure object (coordinates, colour values, symbols, dashes, "
               "label text, colorbar, title) compared with the source tables, not on appearance.")
    ui.df(v[["section", "check", "status", "severity", "detail"]])

with tabs[5]:
    store = manual.QCStore(cfg)
    name = f"figure:{ref}"
    chk = consistency.checklist_table(pd.concat([R["validation"], R["evidence"]]), R["inventory"],
                                      store.checklist(rec.subject, name))
    ui.df(chk)
    with st.form("chk"):
        item = st.selectbox("Item", consistency.CHECKLIST, format_func=lambda t: f"{t[1]}: {t[2]}")
        status = st.radio("Status", manual.CHECKLIST_STATUSES, horizontal=True)
        notes = st.text_input("Notes")
        if st.form_submit_button("Record"):
            try:
                store.record_checklist(rec.subject, name, item[0], item[1], item[2], status,
                                       st.session_state.get("reviewer", ""), notes)
                st.rerun()
            except ValueError as e:
                st.error(str(e))

with tabs[6]:
    paths = ct_alignment.available(cfg, rec.subject)
    if ui.need(ct_alignment.usable(paths), "Needs the pre-operative T1 reference and either the CT resampled into "
               "T1 space or the raw CT with its CT_IJK_to_MR_RAS matrix (`electrodes.coregistration`)."):
        frame = SubjectFrame.from_recon(rec.recon_dir, None, do_hash=False)

        @st.cache_resource(show_spinner="Loading T1 and CT (resampling raw CT if needed)…")
        def pair(subject):
            img, how = ct_alignment.ct_on_t1(paths)
            return anatomical.load_canonical(paths["t1"]), anatomical.load_canonical(how, img=img)

        @st.cache_data(show_spinner="Checking metal at contacts…")
        def ctchecks(subject, ref_):
            return ct_alignment.alignment_checks(cfg, subject, m, frame)

        chk, per = ctchecks(rec.subject, ref)
        ui.df(chk)
        T1, CT = pair(rec.subject)
        loc = m[np.isfinite(m[["x_native", "y_native", "z_native"]].to_numpy(float)).all(axis=1)]
        cid = st.selectbox("Centre on contact", loc["contact_id"].tolist())
        p_scan = apply(frame.matrix("fs_tkr_ras", "scanner_ras"),
                       loc.set_index("contact_id").loc[[cid], ["x_native", "y_native", "z_native"]].to_numpy(float))
        ijk = np.rint(apply(T1.scanner_to_vox, p_scan)[0]).astype(int)
        P_all = apply(frame.matrix("fs_tkr_ras", "scanner_ras"), loc[["x_native", "y_native", "z_native"]].to_numpy(float))
        ctd = np.nan_to_num(CT.data.astype(np.float32), nan=-1000)
        fig, axes = plt.subplots(2, 3, figsize=(13, 9), dpi=100)
        fig.patch.set_facecolor("black")
        for j, plane in enumerate(["axial", "coronal", "sagittal"]):
            k = int(ijk[anatomical.PLANES[plane]])
            anatomical.render_slice(axes[0, j], T1, plane, k, contacts=P_all, contact_space="scanner",
                                    contact_labels=loc["contact_id"].tolist(), title=f"T1 {plane} {k}")
            ct_vol = anatomical.CanonicalVolume(np.clip(ctd, -200, 3000), CT.affine, CT.src_vox2ras, CT.src_tkr, CT.path)
            anatomical.render_slice(axes[1, j], ct_vol, plane, k, contacts=P_all, contact_space="scanner",
                                    title=f"CT-in-T1 {plane} {k}", vmax_pct=99.9)
            for ax in axes[:, j]:
                ax.title.set_color("white")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Cyan circles = contacts within ±1.5 voxels of the slice (scanner RAS → voxel). "
                   "A 3D rendering cannot certify registration; record a decision after slice review.")
        if len(per):
            ui.df(per.round(2))
        with st.form("reg"):
            st.markdown("**Registration review**")
            status = st.radio("Decision", manual.QC_STATUSES[:3], horizontal=True)
            reviewed = st.text_input("Contacts reviewed", value=cid)
            notes = st.text_area("Notes (orientation, transform direction, origin, displacement)")
            if st.form_submit_button("Record registration review"):
                try:
                    manual.QCStore(cfg).record_registration_review(rec.subject, status,
                                                                   st.session_state.get("reviewer", ""), notes, reviewed)
                    st.success("Recorded.")
                except ValueError as e:
                    st.error(str(e))
        ui.df(manual.QCStore(cfg).registration_review(rec.subject))

with tabs[7]:
    out = Path(R["output_dir"])
    st.json(json.loads((out / "figure_qc_summary.json").read_text()) if (out / "figure_qc_summary.json").exists() else {})
    for f in sorted(out.iterdir()):
        if f.suffix in (".csv", ".json", ".html", ".png", ".svg"):
            ui.download_file(f, key=f"dl_{f.name}")
    for f in sorted(out.glob("figure_*.png")):
        st.image(str(f), caption=f.name)
