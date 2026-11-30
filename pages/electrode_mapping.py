"""Page 4: Electrode mapping: coordinate import, space validation, contact-to-surface mapping, thickness."""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from urneuro import ui
from urneuro.config import output_dir
from urneuro.electrodes import coordinates, importers, pipeline
from urneuro.electrodes.mapping import MISSINGNESS

st.title("Electrode-to-Cortex Mapping")
ui.guide("electrode_mapping")
cfg = ui.cfg()
rec = ui.current_record()
if rec is None:
    st.stop()
st.caption(f"{rec.subject} · reconstruction {rec.recon_status}")
if not ui.need(rec.recon_status in ("Complete", "Unknown", "Incomplete") and rec.recon_status != "Missing",
               "A FreeSurfer reconstruction (orig.mgz, white/pial surfaces, thickness, aparc) is required."):
    st.stop()

src = pipeline.primary_source(cfg, rec.subject)
st.subheader("1 · Coordinate import")
mode = st.radio("Source", ["Configured source", "Local file (declare space explicitly)"], horizontal=True)
kw = {}
if mode == "Configured source":
    if not ui.need(src is not None, "No electrode coordinates configured for this subject. This module is optional: "
                   "add an `electrodes.sources` entry (RAVE electrodes.csv, BIDS electrodes.tsv + coordsystem.json, "
                   "or a generic CSV) or use a local file below."):
        st.stop()
    path, fmt = src
else:
    path = st.text_input("Path to coordinate file (read locally; nothing is uploaded)")
    fmt = st.selectbox("Format", ["generic_csv", "bids_electrodes_tsv", "rave_electrodes_csv"])
    if fmt == "generic_csv":
        c1, c2 = st.columns(2)
        kw["space"] = c1.selectbox("Declared coordinate space", list(coordinates.SPACES),
                                   format_func=lambda s: f"{s}: {coordinates.SPACES[s]}")
        kw["units"] = c2.selectbox("Units", ["mm", "cm", "m"])
        st.caption("The space is never inferred from coordinate values. MNI coordinates cannot be mapped to native "
                   "surfaces without a validated inverse transform and are rejected.")
    if not path:
        st.stop()
    path = Path(path).expanduser()
st.code(f"{fmt}: {path}")
try:
    cs = importers.load_contacts(path, fmt, subject=rec.subject, cfg=cfg, **kw)
except Exception as e:  # noqa: BLE001
    st.error(f"Import rejected: {type(e).__name__}: {e}")
    st.stop()
a, b, c, d = st.columns(4)
a.metric("Contacts", len(cs.table))
b.metric("Shafts", cs.table["shaft"].nunique())
c.metric("Declared space", cs.space)
d.metric("Unlocalized", int(cs.table["coordinate_missing"].sum()))
for n in cs.notes:
    st.caption(n)

st.subheader("2 · Coordinate-space validation and mapping")
tag = None if mode == "Configured source" else "manual_import"
if st.button("Validate transforms and map contacts", type="primary"):
    with st.spinner("Transforming, mapping and sampling 5 mm geodesic discs…"):
        st.session_state["map_result"] = (rec.subject, pipeline.run_subject(cfg, rec, path, fmt, tag=tag, **kw))
out_dir = output_dir(cfg, rec.subject, "electrodes", *([tag] if tag else []), create=False)
res = st.session_state.get("map_result")
if res and res[0] == rec.subject:
    m, tlog = res[1]["mapping"], res[1]["transform_log"]
elif (out_dir / "electrode_mapping.csv").exists():
    m = pd.read_csv(out_dir / "electrode_mapping.csv")
    tlog = json.loads((out_dir / "coordinate_transform_log.json").read_text())
    st.caption(f"Showing saved results from {out_dir}")
else:
    st.info("Not mapped yet.")
    st.stop()

ok = tlog["status"] == "resolved"
(st.success if ok else st.error)(f"Transform status: {tlog['status']}")
cols = st.columns(3)
for chk in tlog.get("landmark_checks", []):
    cols[0].metric(f"Landmark check {chk['primary_space']} ↔ {chk['alternate_space']}",
                   "pass" if chk["passed"] else "FAIL", f"max {chk['max_error_mm']:.1e} mm", delta_color="off")
    cols[1].metric("Error if spaces were treated as identical", f"{chk['error_if_spaces_treated_as_identical_mm']:.1f} mm")
mi = tlog["subject_frame"].get("mri_info_check", {})
cols[2].metric("FreeSurfer mri_info cross-check", "pass" if mi.get("ok") else ("n/a" if not mi.get("performed") else "FAIL"))
with st.expander("Transform chain and matrices"):
    st.json({"convention": tlog["convention"], "input": tlog["input"], "chain": tlog.get("transform_chain"),
             "subject_frame": tlog["subject_frame"], "inverse_roundtrip_max_mm": tlog.get("inverse_roundtrip_max_mm")})

st.subheader("3 · Contact mapping and local thickness")
e1, e2, e3, e4 = st.columns(4)
e1.metric("Eligible (thickness assigned)", int(m["eligible"].astype(bool).sum()))
e2.metric("Excluded / missing", int((~m["eligible"].astype(bool)).sum()))
e3.metric("Geodesic radius (mm)", cfg["geodesic"]["radius_mm"])
e4.metric("Summary statistic", cfg["geodesic"]["summary"])
miss = m["missingness"].fillna("").replace("", "has thickness").map(lambda k: MISSINGNESS.get(k, k)).value_counts()
st.plotly_chart(px.bar(miss, orientation="h", labels={"value": "contacts", "index": ""}, height=280), width="stretch")
shaft = st.multiselect("Filter shafts", sorted(m["shaft"].dropna().unique()))
view = m[m["shaft"].isin(shaft)] if shaft else m
ui.df(view, height=420)
st.plotly_chart(px.scatter(m, x="dist_mid_vertex_mm", y="local_thickness_mm", color="tissue_class",
                           hover_data=["contact_id", "anatomical_region", "missingness"],
                           labels={"dist_mid_vertex_mm": "distance to midthickness (mm)",
                                   "local_thickness_mm": "5 mm geodesic-disc thickness (mm)"}), width="stretch")
st.caption(f"Eligibility: ≤ {cfg['mapping']['max_dist_mid_mm']} mm from midthickness; white-matter contacts ≤ "
           f"{cfg['mapping']['max_white_dist_for_wm_mm']} mm from the white surface; hippocampus/amygdala, subcortical and "
           "ventricular contacts excluded; anchor must be a valid cortical vertex. Excluded contacts are retained with reasons.")
for f in ("electrode_mapping.csv", "electrode_mapping_qc.csv", "coordinate_transform_log.json", "contact_thickness_qc.csv",
          "shaft_geometry_qc.csv", "contact_geometry_qc.csv"):
    ui.download_file(out_dir / f)
