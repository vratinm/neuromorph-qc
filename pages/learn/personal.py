"""Clinician view: this patient's own anatomy for a consultation. Shows only reviewed findings, each labelled."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from urneuro import freesurfer_io as fsio
from urneuro import ui
from urneuro.education import view as V
from urneuro.figure_qc import visualization as viz
from urneuro.qc.manual import QCStore

V.page("This patient's anatomy", levels=False, clinician=True)
if st.session_state.get("edu_site"):
    st.error("Patient-specific views are not available on the public education site.")
    st.stop()

st.markdown("For the treating team to use during a consultation. Each layer says whether it was **measured for this "
            "patient**, **entered by a clinician**, or is **illustrative**. Layers that have not passed review are "
            "left out, never shown as findings.")
reviewer = (st.session_state.get("reviewer") or "").strip()
ok = st.checkbox("I am a member of the treating team and am using this view with the patient's agreement",
                 key="edu_personal_ack")
if not (ok and reviewer):
    st.info("Enter your name in the sidebar's Reviewer box and tick the box above to open patient-specific views. "
            "Urneuro runs only on this computer and has no logins, so access control is this machine and this step.")
    st.stop()

cfg = ui.cfg()
rec = ui.current_record()
if rec is None:
    st.info("No subjects found in the current data source.")
    st.stop()
if rec.recon_status != "Complete":
    st.warning(f"The MRI reconstruction for the selected subject is {rec.recon_status.lower()}, so no patient anatomy is shown.")
    st.stop()

store = QCStore(cfg)
fs_pass = (store.latest_status(rec.subject) or rec.qc_status) == "Pass"
chk = store.checklist(rec.subject, "figure:current")
fig_reviewed = (not chk.empty) and not chk["status"].astype(str).str.lower().isin(["fail", "failed"]).any()


@st.cache_data(show_spinner="Loading the reconstruction…")
def surfaces(recon_dir: str, cell: float = 2.0):
    out = {}
    for h in fsio.HEMIS:
        p, _ = fsio.resolve_surface(recon_dir, h, "pial")
        if p is None:
            continue
        s = fsio.read_surface(p)
        t = Path(recon_dir) / "surf" / f"{h}.thickness"
        if t.exists():
            th = fsio.read_morph(t)
            Vc, Fc, val = viz.decimate_cluster_values(s.vertices, s.faces, th, (th > 0) & (th <= 5), cell)
        else:
            Vc, Fc = viz.decimate_cluster(s.vertices, s.faces, cell)
            val = np.full(len(Vc), np.nan)
        out[h] = (Vc, Fc, val)
    return out


@st.cache_data(show_spinner="Loading electrode positions…")
def contacts(subject: str, _rec, _cfg):
    from urneuro import clinical
    from urneuro.electrodes import pipeline
    m = pipeline.run_subject(_cfg, _rec, write=False)["mapping"]
    onset = pd.Series(False, index=m.index)
    labelled = False
    try:
        lab = clinical.run_subject(_cfg, _rec, write=False)["tables"].get("contact_labels.csv")
        if lab is not None and len(lab):
            labelled = True
            on = lab[(lab.get("ictal_contact", "") == "onset") | (lab.get("ictal_shaft", "") == "onset")]["contact_id"]
            onset = m["contact_id"].isin(set(on))
    except Exception:
        pass
    return m[["contact_id", "shaft", "x_native", "y_native", "z_native"]].assign(onset=onset.values), labelled


layers = st.columns(3)
show_th = layers[0].toggle("Cortical thickness", value=fs_pass, disabled=not fs_pass, key="edu_p_th")
show_el = layers[1].toggle("Electrodes", value=fig_reviewed and bool(rec.n_contacts),
                           disabled=not (fig_reviewed and rec.n_contacts), key="edu_p_el")
show_on = layers[2].toggle("Clinician-marked seizure onset", value=False, disabled=not (fig_reviewed and rec.n_contacts),
                           key="edu_p_on")
if not fs_pass:
    layers[0].caption("Hidden: FreeSurfer QC has not been recorded as Pass for this subject.")
if not fig_reviewed:
    layers[1].caption("Hidden: electrode figure QC has not been reviewed.")

V.kind_badge("Measured for this patient")
surf = surfaces(rec.recon_dir)
fig = go.Figure()
for h, (Vc, Fc, val) in surf.items():
    if show_th and np.isfinite(val).any():
        fig.add_trace(go.Mesh3d(x=Vc[:, 0], y=Vc[:, 1], z=Vc[:, 2], i=Fc[:, 0], j=Fc[:, 1], k=Fc[:, 2], intensity=val,
                                colorscale="Viridis", cmin=1.0, cmax=4.0, showscale=h == "lh",
                                colorbar=dict(title="Thickness (mm)", len=0.6), opacity=0.9 if show_el else 1.0,
                                hovertemplate="%{intensity:.2f} mm<extra></extra>", name=h))
    else:
        fig.add_trace(go.Mesh3d(x=Vc[:, 0], y=Vc[:, 1], z=Vc[:, 2], i=Fc[:, 0], j=Fc[:, 1], k=Fc[:, 2], color="#d9d4c8",
                                opacity=0.35 if show_el else 1.0, hoverinfo="skip", name=h))
labelled = False
if show_el or show_on:
    c, labelled = contacts(rec.subject, rec, cfg)
    if show_el:
        fig.add_trace(go.Scatter3d(x=c["x_native"], y=c["y_native"], z=c["z_native"], mode="markers",
                                   marker=dict(size=3, color="#2a2a2a"), text=c["contact_id"],
                                   hovertemplate="%{text}<extra>measured contact</extra>"))
    if show_on and labelled:
        on = c[c["onset"]]
        fig.add_trace(go.Scatter3d(x=on["x_native"], y=on["y_native"], z=on["z_native"], mode="markers",
                                   marker=dict(size=7, color="#c4473a"), text=on["contact_id"],
                                   hovertemplate="%{text}<extra>clinician-marked onset</extra>"))
fig.update_layout(height=600, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
                  scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
                             camera=dict(eye=dict(x=-1.45, y=0, z=0.2))))
st.plotly_chart(fig, width="stretch", key="edu_personal_fig", config={"displaylogo": False})
notes = ["Surface: this patient's own MRI reconstruction (FreeSurfer pial surface)."]
if show_th:
    notes.append("Colour: cortical thickness measured by FreeSurfer for this patient; QC recorded as Pass.")
if show_el:
    notes.append("Dots: electrode contact positions from the localization, after figure QC review.")
if show_on:
    notes.append("Red: contacts a clinician marked as seizure onset in the annotation sheet." if labelled
                 else "No clinician annotation sheet was found, so no onset contacts are shown.")
st.caption(" ".join(notes))
if show_on and labelled:
    V.kind_badge("Clinician-entered")

with st.expander("What is not shown, and why"):
    st.markdown("- **Lesion locations, resection boundaries and segmentations**: Urneuro does not yet store "
                "clinician-verified lesion or resection outlines, so none are drawn.\n"
                "- **Longitudinal change**: see the Longitudinal pages; change maps are research outputs and are not "
                "shown here as clinical findings.\n"
                "- **Research analyses** (group comparisons, structure-function results) are never shown on this page.")
st.caption("Compare with the template anatomy on the Anatomy and pathways page, which is illustrative.")
V.disclaimer()
