"""Page 2: Cortical thickness: native regional statistics, vertex-level maps, asymmetry, exports."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from urneuro import exports, thickness, ui
from urneuro.config import output_dir
from urneuro.figure_qc.visualization import cluster_index, cluster_majority_label, decimate_cluster_values
from urneuro.regions import DK_REGIONS, LOBE_ORDER, LOBES, THICKNESS_NOTE

NONE = "(none)"

st.title("Cortical Thickness")
ui.guide("thickness")
cfg = ui.cfg()
rec = ui.current_record()
if rec is None:
    st.stop()
st.caption(f"{rec.subject} · reconstruction {rec.recon_status} (FreeSurfer {rec.recon_fs_version}) · {rec.recon_dir}")
if not ui.need(rec.recon_status != "Missing", "No FreeSurfer reconstruction for this subject. Required: "
               "surf/?h.thickness, surf/?h.white, surf/?h.pial, label/?h.aparc.annot, stats/?h.aparc.stats."):
    st.stop()
for w in rec.recon_warnings:
    st.warning(w)

out = output_dir(cfg, rec.subject, "thickness", create=False)
reg_p = out / "regional_thickness.csv"
c1, c2 = st.columns([1, 3])
if c1.button("Extract / re-extract thickness", type="primary" if not reg_p.exists() else "secondary"):
    with st.spinner("Reading FreeSurfer outputs…"):
        res = exports.run_thickness(cfg, rec.subject, rec.recon_dir)
    for e in res["errors"]:
        st.error(e)
    ui.refresh_registry()
if not reg_p.exists():
    st.info("Thickness has not been extracted for this subject yet.")
    st.stop()
c2.caption(f"Extracted {pd.Timestamp(reg_p.stat().st_mtime, unit='s').strftime('%Y-%m-%d %H:%M')} · "
           "native values = FreeSurfer aparc.stats; computed_* = independent vertex-map summaries.")

reg = pd.read_csv(reg_p)
asym = pd.read_csv(out / "hemispheric_asymmetry.csv")
summ = pd.read_csv(out / "patient_thickness_summary.csv")
t_reg, t_learn, t_lr, t_dist, t_map, t_sum = st.tabs(
    ["Regional", "Regions", "Left vs right", "Distributions", "Surface map", "Summary & exports"])

with t_reg:
    nat = reg[reg.measurement_source == "freesurfer_native"]
    if not ui.need(len(nat) > 0, "Native aparc.stats not available for this subject."):
        st.stop()
    hemi = st.radio("Hemisphere", ["lh", "rh"], horizontal=True, key="thk_hemi")
    d = nat[nat.hemisphere == hemi].sort_values("mean_thickness_mm")
    fig = px.bar(d, x="mean_thickness_mm", y="region", orientation="h", error_x="thickness_sd_mm",
                 labels={"mean_thickness_mm": "ThickAvg (mm, FreeSurfer native)", "region": ""}, height=760)
    sel = st.session_state.get("thk_region", NONE)
    lobe_now = st.session_state.get("thk_lobe", NONE)
    green = {sel} if sel != NONE else set(LOBES.get(lobe_now, []))
    fig.update_traces(marker_color=[ui.GREEN if r in green else ui.NAVY for r in d["region"]])
    ev = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key="thk_bars")
    pts = ev["selection"]["points"] if ev else []
    clicked = pts[0].get("y") if pts else None
    if clicked and clicked != st.session_state.get("thk_bar_last"):   # a new click: highlight that region
        st.session_state["thk_bar_last"] = clicked
        st.session_state["thk_region"] = clicked
        st.rerun()
    st.caption("Click a bar to highlight that region here (green) and on the Surface map tab.")
    st.markdown("**Native vs independently computed** (uniform vertex mean over valid vertices of the label)")
    ui.df(d[["region", "mean_thickness_mm", "thickness_sd_mm", "surface_area_mm2", "vertex_count",
             "computed_mean_uniform_mm", "computed_mean_area_weighted_mm", "computed_vertex_count",
             "computed_minus_native_mm", "processing_status", "source_file"]].round(4))

with t_learn:
    st.markdown(THICKNESS_NOTE)
    piv = reg[reg.measurement_source == "freesurfer_native"].pivot_table(
        index="region", columns="hemisphere", values="mean_thickness_mm")
    def _v(name, h):
        return float(piv.at[name, h]) if name in piv.index and h in piv.columns else np.nan
    rows = []
    for name, (lobe, where, role) in DK_REGIONS.items():
        left, right = _v(name, "lh"), _v(name, "rh")
        li = (left - right) / (left + right) if np.isfinite(left) and np.isfinite(right) and left + right > 0 else np.nan
        rows.append({"region": name, "lobe": lobe, "where": where, "involved in": role,
                     "left mm": left, "right mm": right, "LI": li})
    tbl = pd.DataFrame(rows).sort_values(["lobe", "region"])
    lobes = st.multiselect("Lobe", sorted(tbl["lobe"].unique()), key="thk_lobes")
    ui.df((tbl[tbl["lobe"].isin(lobes)] if lobes else tbl).round(3),
          column_config={"where": st.column_config.TextColumn(width="large"),
                         "involved in": st.column_config.TextColumn(width="large")})
    st.caption(f"{rec.subject}'s FreeSurfer ThickAvg per hemisphere. LI = (L - R)/(L + R), positive = left thicker. "
               "To see where a region is, click its bar on Regional or choose it under Highlight region on Surface map.")

with t_lr:
    a = asym.dropna(subset=["laterality_index"]).sort_values("laterality_index")
    st.caption("LI = (Left − Right) / (Left + Right); positive = left thicker. Values: FreeSurfer native ThickAvg.")
    fig = go.Figure()
    fig.add_bar(y=a.region, x=a.left_thickness_mm, name="Left", orientation="h", marker_color=ui.NAVY)
    fig.add_bar(y=a.region, x=a.right_thickness_mm, name="Right", orientation="h", marker_color=ui.GREEN)
    fig.update_layout(barmode="group", height=900, xaxis_title="ThickAvg (mm)")
    l, r = st.columns(2)
    l.plotly_chart(fig, width="stretch")
    fig2 = px.bar(a, x="laterality_index", y="region", orientation="h", height=900,
                  labels={"laterality_index": "Laterality index (L−R)/(L+R)", "region": ""})
    fig2.update_traces(marker_color=np.where(a.laterality_index > 0, ui.NAVY, ui.GREEN))
    r.plotly_chart(fig2, width="stretch")
    ui.df(asym.round(4))

with t_dist:
    z = np.load(out / "vertex_thickness.npz") if (out / "vertex_thickness.npz").exists() else None
    if ui.need(z is not None, "Vertex-level data unavailable (surfaces or thickness could not be read)."):
        rows = []
        for h in ("lh", "rh"):
            if f"{h}_thickness_mm" in z:
                t, v = z[f"{h}_thickness_mm"], z[f"{h}_validity_code"]
                rows.append(pd.DataFrame({"hemisphere": h, "thickness_mm": t[v == 0]}))
                st.caption(f"{h}: {int((v == 0).sum())} valid of {len(v)} vertices; invalid by code: "
                           f"{ {int(k): int((v == k).sum()) for k in np.unique(v) if k} } "
                           f"({', '.join(z['validity_code_meaning'])})")
        vd = pd.concat(rows)
        st.plotly_chart(px.histogram(vd, x="thickness_mm", color="hemisphere", nbins=120, barmode="overlay",
                                     opacity=0.6, labels={"thickness_mm": "vertex thickness (mm), valid vertices"}),
                        width="stretch")
        st.plotly_chart(px.box(reg[reg.measurement_source == "freesurfer_native"], x="hemisphere",
                               y="mean_thickness_mm", points="all", hover_data=["region"],
                               labels={"mean_thickness_mm": "regional ThickAvg (mm)"}), width="stretch")

with t_map:
    sc = st.columns(4)
    h = sc[0].radio("Hemisphere", ["lh", "rh"], horizontal=True, key="map_h")
    surf = sc[1].selectbox("Surface", ["pial", "white", "inflated"], key="map_s")
    cell = sc[2].slider("Display resolution (mm)", 1.0, 4.0, 2.0, 0.5,
                        help="Display-only vertex clustering; measurements always use full-resolution data.")
    rng = sc[3].slider("Colour range (mm)", 0.5, 5.0, (1.5, 3.5), 0.1)
    hc = st.columns([1, 2, 1])
    lobe_sel = hc[0].selectbox("Isolate lobe", [NONE] + LOBE_ORDER, key="thk_lobe",
                               help="FreeSurfer's strict lobe grouping of the 34 regions. Cingulate and insula are "
                                    "kept apart from the four lobes; paracentral counts as frontal.")
    sel = hc[1].selectbox("Highlight region", [NONE] + sorted(DK_REGIONS), key="thk_region",
                          help="One Desikan–Killiany region in colour. Takes precedence over the lobe.")
    hide = hc[2].toggle("Hide the rest", key="thk_hide", help="Show only the chosen region or lobe.")
    try:
        hd = thickness.load_hemisphere(rec.recon_dir, h, cfg, with_inflated=(surf == "inflated"))
        V = {"pial": hd.pial.vertices, "white": hd.white.vertices,
             "inflated": hd.inflated.vertices if hd.inflated is not None else None}[surf]
        if V is None:
            st.info("Inflated surface not available.")
        else:
            Vc, Fc, vals = decimate_cluster_values(V, hd.white.faces, hd.thickness, hd.valid, cell)
            lab = cluster_majority_label(cluster_index(V, cell), hd.annot.labels)   # display only
            names = np.array(hd.annot.names + ["unlabelled"], dtype=object)
            cname = names[np.where(lab >= 0, lab, len(hd.annot.names))]
            hover = [f"{n} ({DK_REGIONS[n][0].lower()})<br>{v:.2f} mm" if n in DK_REGIONS and np.isfinite(v)
                     else f"{n}<br>{v:.2f} mm" if np.isfinite(v) else f"{n}<br>no valid thickness"
                     for n, v in zip(cname, vals)]
            xyz = dict(x=Vc[:, 0], y=Vc[:, 1], z=Vc[:, 2], text=hover, hovertemplate="%{text}<extra></extra>")
            colour = dict(intensity=np.nan_to_num(vals, nan=rng[0] - 1), cmin=rng[0], cmax=rng[1],
                          colorscale="Viridis", colorbar=dict(title="thickness (mm)"))
            targets = [sel] if sel != NONE else (LOBES[lobe_sel] if lobe_sel != NONE else [])
            native = reg[(reg.measurement_source == "freesurfer_native") & (reg.hemisphere == h)].set_index("region")
            if targets and np.isin(cname, targets).any():
                vin = np.isin(cname, targets)
                inside = vin[Fc].sum(axis=1) >= 2                       # faces mostly in the region or lobe
                shown = [go.Mesh3d(**xyz, i=Fc[inside, 0], j=Fc[inside, 1], k=Fc[inside, 2], **colour)]
                if not hide:
                    shown.insert(0, go.Mesh3d(**xyz, i=Fc[~inside, 0], j=Fc[~inside, 1], k=Fc[~inside, 2],
                                              color="#d5d9df"))
                fig = go.Figure(shown)
                m = st.columns(3)
                if sel != NONE:
                    lobe, where, role = DK_REGIONS[sel]
                    order = native["mean_thickness_mm"].sort_values(ascending=False)
                    if sel in order.index:
                        m[0].metric(f"{sel}, {h} ThickAvg", f"{order[sel]:.2f} mm")
                        m[1].metric("Rank in this hemisphere", f"{list(order.index).index(sel) + 1} of {len(order)}",
                                    help="1 = thickest region")
                    m[2].metric("Lobe", lobe)
                    st.caption(f"{where}. Involved in: {role}.")
                else:
                    part = native.loc[native.index.intersection(targets)]
                    if len(part):
                        wmean = float((part.mean_thickness_mm * part.surface_area_mm2).sum() / part.surface_area_mm2.sum())
                        m[0].metric(f"{lobe_sel} lobe, {h}", f"{wmean:.2f} mm",
                                    help="Mean of the regions' ThickAvg, weighted by region surface area.")
                        thick, thin = part.mean_thickness_mm.idxmax(), part.mean_thickness_mm.idxmin()
                        m[1].metric(f"Thickest region: {thick}", f"{part.mean_thickness_mm[thick]:.2f} mm")
                        m[2].metric(f"Thinnest region: {thin}", f"{part.mean_thickness_mm[thin]:.2f} mm")
                    st.caption(f"{lobe_sel}: {', '.join(LOBES[lobe_sel])}.")
            else:
                fig = go.Figure(go.Mesh3d(**xyz, i=Fc[:, 0], j=Fc[:, 1], k=Fc[:, 2], **colour))
            eye = dict(x=-1.6 if h == "lh" else 1.6, y=0, z=0.2)
            if targets and np.isin(cname, targets).any():      # look at the highlighted part from outside it
                dv = Vc[np.isin(cname, targets)].mean(axis=0) - Vc.mean(axis=0)
                if np.linalg.norm(dv) > 1e-6:
                    dv = dv / np.linalg.norm(dv) * (1.4 if sel != NONE else 2.0)   # a lobe needs a wider view
                    eye = dict(x=float(dv[0]), y=float(dv[1]), z=float(dv[2]) + 0.2)
            fig.update_layout(scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False,
                                         zaxis_visible=False, camera=dict(eye=eye)), height=650,
                              margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")
            st.caption("Hover for the region name and thickness. Medial-wall / invalid clusters are drawn below the "
                       "colour range (dark). Region shown per display cluster = its most common label. Real measured values only.")
    except thickness.ReconstructionError as e:
        st.error(str(e))

with t_sum:
    ui.df(summ.round(4))
    for name in ("regional_thickness.csv", "hemispheric_asymmetry.csv", "patient_thickness_summary.csv",
                 "vertex_thickness.npz", "vertex_consistency_checks.csv"):
        ui.download_file(out / name)
        ui.download_file(out / (name + ".provenance.json"), f"provenance: {name}")
