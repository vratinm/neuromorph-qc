"""Lifestyle and risk-factor explorer: compare two educational profiles. No individual prediction is made."""
import streamlit as st

from urneuro.education import diagrams as D, kb, view as V

V.page("Lifestyle and risk", levels=False)
st.markdown("Compare two example profiles. Short-term seizure triggers and long-term brain and vascular health are "
            "kept separate because they work on different time scales.")
st.info("This is not a personal prediction. It shows what published studies say about each factor at the population "
        "level. Managing a factor can lower future risk; it does not guarantee prevention, eliminate epilepsy, or "
        "reverse brain tissue that has already been lost.", icon=":material/info:")
factors = kb.risk_factors()
OPTS = {"managed": "Managed", "not": "Not managed", "unsure": "Not sure"}
profiles = {"Profile A": {}, "Profile B": {}}
defaults = {"Profile A": "managed", "Profile B": "not"}
with st.expander("Set up the two profiles", expanded=True):
    hdr = st.columns([3, 2, 2])
    hdr[0].markdown("**Factor**")
    hdr[1].markdown("**Profile A**")
    hdr[2].markdown("**Profile B**")
    for f in factors:
        row = st.columns([3, 2, 2])
        row[0].markdown(f["name"])
        for j, pname in enumerate(profiles, 1):
            profiles[pname][f["id"]] = row[j].selectbox(f"{pname}: {f['name']}", list(OPTS), format_func=OPTS.get,
                                                        index=list(OPTS).index(defaults[pname]),
                                                        key=f"rf_{pname}_{f['id']}", label_visibility="collapsed")
not_managed = {p: {k: v == "not" for k, v in sel.items()} for p, sel in profiles.items()}

t1, t2, t3 = st.tabs(["Short term: seizure triggers", "Long term: stroke and brain health", "Illustrative trajectories"])
with t1:
    st.markdown("For people who already have epilepsy, these can make a seizure more likely in the following hours or "
                "days. They are triggers, not causes of epilepsy.")
    for f in factors:
        if not (f.get("seizure_trigger") or f.get("seizure_note")):
            continue
        flagged = [p for p in profiles if not_managed[p][f["id"]]]
        with st.container(border=True):
            st.markdown(f"**{f['name']}**" + (f"  ·  not managed in {' and '.join(flagged)}" if flagged else ""))
            if f.get("seizure_trigger"):
                st.markdown(f["seizure_trigger"]["text"])
                V.sources(f["seizure_trigger"]["cite"])
            else:
                st.markdown(f["seizure_note"])
    V.emergency("seizure")
with t2:
    st.markdown("Long-term associations with stroke, vascular brain injury and dementia, built up over years.")
    st.plotly_chart(D.interstroke_par(factors, not_managed), width="stretch", key="par", config={"displaylogo": False})
    st.caption("Share of stroke in the INTERSTROKE population (32 countries) statistically attributable to each factor. "
               "Amber bars: factors marked \"not managed\" in a profile. Population figures from a case-control study; "
               "they do not add up to a personal risk and do not show what changing a factor would do for one person.")
    V.sources(["interstroke_2016"])
    for f in factors:
        with st.expander(f["name"]):
            st.markdown(f["long_term"]["text"])
            if f.get("interstroke"):
                st.markdown(f"INTERSTROKE: odds ratio {f['interstroke']['or']}; population attributable risk {f['interstroke']['par']}.")
            st.markdown(f"**Managed means:** {f['managed']}  \n**What it cannot promise:** {f['limits']}")
            V.sources(f["long_term"]["cite"])
with t3:
    V.kind_badge("Educational simulation, not a model")
    counts = {p: sum(not_managed[p].values()) for p in profiles}
    st.plotly_chart(D.illustrative_trajectories(counts, len(factors)), width="stretch", key="traj",
                    config={"displaylogo": False})
    st.caption("Drawn only to show direction: with more factors not managed, vascular and brain health tends to "
               "decline faster on average. The curve shapes, spacing and bands are arbitrary, axes have no scale, and "
               "no validated model is used. It cannot tell anyone how their own health will change.")
    V.sources(["interstroke_2016", "lancet_commission_2024"], "Evidence for the direction shown")
V.emergency("stroke")
V.disclaimer()
