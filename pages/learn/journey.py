"""Patient journeys through neurological care."""
import streamlit as st

from urneuro.education import diagrams as D, kb, view as V

V.page("Patient journeys", levels=False)
js = {j["id"]: j for j in kb.journeys()}
procs = {p["id"]: p for p in kb.procedures()}
jid = st.segmented_control("Journey", list(js), format_func=lambda k: js[k]["title"], default="epilepsy", key="jr") or "epilepsy"
j = js[jid]
steps = j["steps"]
idx = st.select_slider("Step", options=list(range(len(steps))), format_func=lambda i: f"{i + 1}. {steps[i]['title']}",
                       key=f"jr_step_{jid}")
st.plotly_chart(D.journey_flow(steps, idx), width="stretch", key=f"flow_{jid}", config={"displaylogo": False, "staticPlot": True})
s = steps[idx]
with st.container(border=True):
    st.subheader(f"{idx + 1}. {s['title']}")
    st.markdown(f"**Why.** {s['why']}")
    st.markdown(f"**Who.** {s['who']}")
    st.markdown(f"**How it shapes what happens next.** {s['decides']}")
    nxt = [b for b in (s.get("branch") or ([s["procedure"]] if s.get("procedure") else [])) if b in procs]
    if nxt:
        st.markdown("**Possible procedures at this step**")
        cols = st.columns(min(len(nxt), 3))
        for i, b in enumerate(nxt):
            def _open(b=b):
                st.session_state["proc_group"] = procs[b]["group"]
                st.session_state["proc_item"] = b
            if cols[i % len(cols)].button(procs[b]["title"], key=f"jb_{jid}_{s['id']}_{b}", on_click=_open):
                st.switch_page("pages/learn/procedures.py")
    V.sources(s["cite"])
st.caption("Typical steps; not every person goes through all of them, and the order can differ.")
if jid in ("stroke", "aneurysm"):
    V.emergency("stroke")
elif jid == "epilepsy":
    V.emergency("seizure")
V.disclaimer()
