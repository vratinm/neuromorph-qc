"""Page: Electrode Placement (prototype): find shafts in the CT, name them, place every contact, review, export."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from neuromorph_qc import placement as pm
from neuromorph_qc import ui
from neuromorph_qc.config import expand, output_dir
from neuromorph_qc.freesurfer_io import read_lut
from neuromorph_qc.placement import export
from neuromorph_qc.placement.contacts import Adjust

st.title("Electrode Placement (prototype)")
st.caption("Automatic contact placement from the registered CT. Contact positions matched hand placements within 1 mm "
           "for 99% of contacts visible in the CT (NM27 to NM32, 901 contacts); saturated CTs give estimates (up to "
           "2.7 mm off). Shaft naming suggestions matched the hand-assigned letters for 54 of 76 shafts: confirm every one.")
cfg = ui.cfg()
rec = ui.current_record()
if rec is None:
    st.stop()
S = rec.subject
sheets = (cfg.get("electrodes", {}) or {}).get("implant_sheets", {}) or {}
plan_tsv = expand(sheets.get("edf_channels"), S)
targets_tsv = expand(sheets.get("targets"), S)
paths = pm.coregistration_paths(cfg, S)
yael_meta = None
for src in (cfg.get("electrodes", {}) or {}).get("sources", []) or []:
    if src.get("format") == "rave_electrodes_csv":
        p = expand(src["path"], S)
        yael_meta = p.parent if p else None

c1, c2, c3, c4 = st.columns(4)
c1.metric("Recon", rec.recon_status)
c2.metric("Registered CT", "yes" if {"ct_raw", "ct_ijk_to_mr_ras"} <= set(paths) else "missing")
c3.metric("EDF channel plan", "yes" if plan_tsv and plan_tsv.exists() else "missing")
c4.metric("YAEL plan", "yes" if yael_meta and (yael_meta / "electrodes_unsaved.csv").exists() else "missing")
if not ui.need(rec.recon_status != "Missing" and {"ct_raw", "ct_ijk_to_mr_ras"} <= set(paths),
               "Needs a FreeSurfer recon and the CT registered to the T1 (CT_RAW.nii.gz + CT_IJK_to_MR_RAS.txt from "
               "YAEL's preprocessing; electrodes.coregistration in the config)."):
    st.stop()
if not ui.need(plan_tsv is not None and plan_tsv.exists(),
               "Needs the EDF channel plan (electrodes.implant_sheets.edf_channels, made by edf_channels.py): it gives "
               "each shaft's letter, contact count and EDF channels."):
    st.stop()
plan = pm.read_plan(plan_tsv, targets_tsv)
out = output_dir(cfg, S, "placement", create=False)
state = st.session_state.setdefault("placement", {})
if state.get("subject") != S:
    state.clear(); state["subject"] = S


@st.cache_resource(show_spinner="Loading the CT…", max_entries=1)
def _ct(subject: str, recon_dir: str, cfg_key: str):
    return pm.load_ct(cfg, subject, recon_dir, read_lut(cfg.get("freesurfer", {}).get("home")))


ct = _ct(S, str(rec.recon_dir), str(st.session_state.get("config_path")))
st.caption(f"CT voxel {np.round(ct.voxel_mm, 2).tolist()} mm, brightest metal {ct.top:.0f}"
           + (" (low ceiling: shafts may saturate, their contacts are then estimated)" if ct.top < 4000 else ""))

# ---------------------------------------------------------------------------------------------------- 1
st.subheader("1 · Find shafts in the CT")
if st.button("Find shafts", type="primary"):
    with st.spinner("Fitting straight lines to the metal inside the brain…"):
        state["lines"] = pm.find_shaft_lines(ct)
        state.pop("placements", None)
lines = state.get("lines")
if not lines:
    st.info(f"{len(plan)} shafts planned from the EDF ({sum(p.n for p in plan)} contacts). Press **Find shafts**.")
    st.stop()
lt = pd.DataFrame([dict(line=l.index, length_mm=round(l.length_mm, 1), deep_end=l.deep_region, entry=l.entry_region)
                   for l in lines])
a, b = st.columns([1, 1.3])
with a:
    st.write(f"**{len(lines)} lines** found for **{len(plan)} planned shafts**"
             + ("" if len(lines) == len(plan) else ": counts differ, check for merged or split shafts"))
    ui.df(lt, height=320)
with b:
    fig = go.Figure()
    for l in lines:
        fig.add_trace(go.Scatter3d(x=[l.deep[0], l.entry[0]], y=[l.deep[1], l.entry[1]], z=[l.deep[2], l.entry[2]],
                                   mode="lines+markers+text", text=[str(l.index), ""], textposition="top center",
                                   marker=dict(size=[4, 1]), line=dict(width=5), name=f"line {l.index}"))
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      scene=dict(aspectmode="data", xaxis_title="R", yaxis_title="A", zaxis_title="S"))
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------------------------------- 2
st.subheader("2 · Name the shafts")
if "naming" not in state:
    state["naming"] = pd.DataFrame(pm.suggest(ct, lines, plan))
nm = state["naming"]
st.caption("Suggested from the NMH letter convention (deep-end and entry regions), line length and front-to-back "
           "order. Change **ct_line** where it is wrong; low confidence rows first.")
edited = st.data_editor(
    nm[["shaft", "contacts", "ct_line", "confidence", "reason"]], hide_index=True, width="stretch",
    disabled=["shaft", "contacts", "confidence", "reason"], key=f"naming_editor_{S}",
    column_config={"ct_line": st.column_config.SelectboxColumn("ct_line", options=[l.index for l in lines], required=False)})
dups = edited["ct_line"].dropna()[edited["ct_line"].dropna().duplicated()]
if len(dups):
    st.error(f"CT line(s) {sorted(set(int(x) for x in dups))} assigned to more than one shaft.")
assign = {r.shaft: int(r.ct_line) for r in edited.itertuples() if pd.notna(r.ct_line)}

# ---------------------------------------------------------------------------------------------------- 3
st.subheader("3 · Place every contact")
if st.button("Place contacts", type="primary", disabled=bool(len(dups)) or not assign):
    adj = state.setdefault("adjust", {})
    with st.spinner("Fitting each shaft's contact pattern to the CT…"):
        state["placements"] = {p.shaft: pm.place_shaft(ct, lines[assign[p.shaft]].deep, lines[assign[p.shaft]].entry,
                                                       p.n, p.shaft, adj.get(p.shaft)) for p in plan if p.shaft in assign}
    state["assign"] = dict(assign)
    state.setdefault("review", {})
pls = state.get("placements")
if not pls:
    st.stop()
if state.get("assign") != assign:
    st.warning("Shaft names changed since placing: press **Place contacts** again.")
summary = pd.DataFrame([dict(shaft=s, contacts=p.n, ct_line=state["assign"].get(s), method=p.method,
                             tip_offset_mm=p.tip_offset_mm, pitch_mm=p.pitch_mm, contrast=p.contrast,
                             review=state["review"].get(s, "not reviewed")) for s, p in pls.items()])
ui.df(summary)
n_est = int(sum(p.estimated for p in pls.values()))
if n_est:
    st.warning(f"{n_est} shaft(s) estimated because the CT is saturated along them: review those first.")

# ---------------------------------------------------------------------------------------------------- 4
st.subheader("4 · Review each shaft on the CT")
order = sorted(pls, key=lambda s: (not pls[s].estimated, list(pls).index(s)))
shaft = st.selectbox("Shaft", order, format_func=lambda s: f"{s} ({pls[s].n} contacts, {state['review'].get(s, 'not reviewed')}"
                     + (", estimated)" if pls[s].estimated else ")"))
pl = pls[shaft]
img, t, s_mm, ck = pm.shaft_slice(ct, pl)
hi = max(float(np.percentile(img, 99.5)), 1.0)
fig = go.Figure(go.Heatmap(z=np.clip(img, -200, hi), x=t, y=s_mm, colorscale="gray", showscale=False))
fig.add_trace(go.Scatter(x=ck[:, 0], y=ck[:, 1], mode="markers+text", text=[f"{shaft}{k + 1}" for k in range(pl.n)],
                         textposition="top center", textfont=dict(color="#ffcc00", size=10),
                         marker=dict(size=11, color="rgba(0,0,0,0)", line=dict(color="#ffcc00", width=2))))
fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="black",
                  xaxis=dict(title="mm along the shaft (deep → surface)", showgrid=False, zeroline=False),
                  yaxis=dict(scaleanchor="x", title="mm", showgrid=False, zeroline=False))
st.plotly_chart(fig, width="stretch")
st.caption(f"{pl.method}. Each circle should sit on its own bright contact. Profile contrast {pl.contrast:.2f}.")
with st.expander("Adjust this shaft"):
    a1, a2, a3 = st.columns(3)
    shift = a1.slider("Move whole shaft (mm, + = towards the surface)", -5.0, 5.0, 0.0, 0.1, key=f"shift_{shaft}")
    pitch = a2.number_input("Spacing (mm, 0 = fit)", 0.0, 6.0, 0.0, 0.05, key=f"pitch_{shaft}")
    pats = {"fit automatically": None, "even": (1, pl.n, 0.0)}
    for g, m in ((2, 5), (3, 5), (2, 6), (3, 6), (3, 4), (2, 8)):
        if g * m == pl.n:
            pats[f"{g} groups of {m}"] = (g, m, 13.1)
    pat_name = a3.selectbox("Contact pattern", list(pats), key=f"pat_{shaft}")
    gap = a3.number_input("Gap between groups (mm, centre to centre)", 5.0, 20.0, 13.1, 0.1, key=f"gap_{shaft}") \
        if pats[pat_name] and pats[pat_name][0] > 1 else None
    if st.button("Re-place this shaft"):
        pat = pats[pat_name]
        if pat and gap:
            pat = (pat[0], pat[1], gap)
        adj = Adjust(tip_shift_mm=shift, pitch_mm=pitch or None, pattern=pat)
        state.setdefault("adjust", {})[shaft] = adj
        ln = lines[state["assign"][shaft]]
        pls[shaft] = pm.place_shaft(ct, ln.deep, ln.entry, pl.n, shaft, adj)
        state["review"].pop(shaft, None)
        st.rerun()
r1, r2, _ = st.columns([1, 1, 3])
if r1.button("Accept shaft", disabled=not st.session_state.get("reviewer")):
    state["review"][shaft] = f"accepted by {st.session_state['reviewer']}"; st.rerun()
if r2.button("Needs work", disabled=not st.session_state.get("reviewer")):
    state["review"][shaft] = f"flagged by {st.session_state['reviewer']}"; st.rerun()
if not st.session_state.get("reviewer"):
    st.caption("Enter a reviewer name in the sidebar to record decisions.")

# ---------------------------------------------------------------------------------------------------- 5
st.subheader("5 · Export")
accepted = sum(v.startswith("accepted") for v in state["review"].values())
st.write(f"{accepted} of {len(pls)} shafts accepted.")
table = export.placement_table(S, pls, plan, ct, state["assign"], state["review"])
e1, e2, e3 = st.columns(3)
if e1.button("Save placement table"):
    p = export.write_placement(cfg, out, table, summary, [plan_tsv, Path(paths["ct_raw"]), Path(paths["ct_ijk_to_mr_ras"])],
                               {"assign": state["assign"], "adjust": {k: vars(v) for k, v in state.get("adjust", {}).items()}})
    st.success(f"Wrote {p} (contacts in FreeSurfer tkrRAS with their EDF channels).")
yplan = yael_meta / "electrodes_unsaved.csv" if yael_meta else None
if e2.button("Fill YAEL plan", disabled=not (yplan and yplan.exists()) or accepted < len(pls),
             help="Writes the positions into YAEL's electrodes_unsaved.csv (backup kept). Needs every shaft accepted."):
    b = export.write_yael_plan(yplan, table)
    st.success(f"YAEL plan filled; backup {b.name}. In YAEL: Refresh file list, Load subject, then per shaft "
               "Re-compute FreeSurfer labels, Stage, Save to subject. Then come back for the channel fix.")
if e3.button("Fix YAEL channel numbers after saving", disabled=not (yael_meta and (yael_meta / "electrodes.csv").exists()),
             help="YAEL numbers out-of-order shafts by sorted channel; this sets every saved contact to its EDF channel."):
    res = export.fix_yael_channels(yael_meta, plan)
    st.success("Nothing to fix: every saved contact already has its EDF channel." if not res["changed"] else
               f"Renumbered {res['changed']} contacts {res['mapping']}; backups {[Path(x).name for x in res['backups']]}")
ui.download_file(out / "placement.csv", "Download placement.csv")
