"""Page 6: Longitudinal MRI: session inventory, FreeSurfer longitudinal stream status, trajectories, QC."""

import pandas as pd
import plotly.express as px
import streamlit as st

from urneuro import longitudinal, ui
from urneuro.config import output_dir

st.title("Longitudinal MRI (prototype)")
ui.guide("longitudinal")
cfg = ui.cfg()
recs = ui.registry()
inv = longitudinal.inventory(cfg, recs)
configured = [s for s in (cfg.get("subjects") or {}) if longitudinal.timepoints_from_config(cfg, s)]
st.markdown("**MRI session inventory**")
ui.df(inv)
if configured:
    extra = pd.DataFrame([{"subject": s, "n_timepoints_configured": len(longitudinal.timepoints_from_config(cfg, s))}
                          for s in configured if s not in set(inv["subject"])])
    if len(extra):
        st.caption("Configured longitudinal subjects (time points defined in config):")
        ui.df(extra)
if not ui.need(bool(configured), "No subject has ≥2 configured time points. Add `subjects.<S>.timepoints` "
               "(id, acquisition_date, t1) and `longitudinal_base` to config.local.yaml when repeat scans exist. "
               "The SYNTHETIC demo data source includes a three-time-point example."):
    st.stop()

subj = st.selectbox("Subject", configured)
p = longitudinal.plan(cfg, subj)
st.markdown(f"Base template **{p['base']}**: {p['base_status']} · SUBJECTS_DIR `{p['subjects_dir']}`")
ui.df(pd.DataFrame(p["timepoints"]))

st.subheader("Processing (FreeSurfer longitudinal stream)")
try:
    cmds = longitudinal.commands(cfg, subj)
except ValueError as e:
    cmds = []
    st.error(str(e))
if cmds:
    st.code("\n".join(" ".join(c) for c in cmds), language="bash")
    st.warning("Each stage takes hours. Nothing runs unless you approve below.")
    ok = st.checkbox("I approve launching recon-all for these stages on this machine")
    typed = st.text_input("Type the subject ID to confirm")
    if st.button("Write script"):
        st.success(f"Wrote {longitudinal.write_script(cfg, subj)}")
    if st.button("Launch", disabled=not (ok and typed == subj)):
        proc = longitudinal.launch(cfg, subj, approved=True)
        st.success(f"Started (pid {proc.pid}); log: {output_dir(cfg, subj, 'longitudinal') / 'run_longitudinal.log'}")
else:
    st.success("All stages complete for the configured time points; no processing needed.")

st.subheader("Measurements and QC")
res = longitudinal.run_subject(cfg, subj)
q = res["qc"]
ui.df(q)
if len(res["blocking"]):
    st.error("Change not computed: " + ", ".join(res["blocking"]["check"]))
for _, w in q[(~q["passed"]) & (q["severity"] == "warning")].iterrows():
    st.warning(f"**{w['check']}**: {w['detail']}")
th = res["thickness"]
if len(th):
    regs = sorted(r for r in th["region"].unique() if r != "__hemisphere_mean__")
    pick = st.multiselect("Regions", ["__hemisphere_mean__"] + regs, default=["__hemisphere_mean__"] + regs[:3])
    d = th[th.region.isin(pick)].assign(date=lambda x: pd.to_datetime(x.acquisition_date))
    st.plotly_chart(px.line(d, x="date", y="mean_thickness_mm", color="region", line_dash="hemisphere", markers=True,
                            labels={"mean_thickness_mm": "ThickAvg (mm), longitudinal stream"}), width="stretch")
ch = res["change"]
if len(ch):
    st.markdown("**Change (first → last time point, actual dates)**")
    st.plotly_chart(px.bar(ch[ch.region != "__hemisphere_mean__"].sort_values("annualized_change_mm_per_year"),
                           x="annualized_change_mm_per_year", y="region", color="hemisphere", barmode="group",
                           orientation="h", height=600), width="stretch")
    ui.df(ch.round(4))
out = output_dir(cfg, subj, "longitudinal", create=False)
for f in ("longitudinal_thickness.csv", "longitudinal_change.csv", "longitudinal_qc.csv"):
    ui.download_file(out / f)
if cfg.get("_synthetic_demo"):
    st.caption("SYNTHETIC demonstration data.")
