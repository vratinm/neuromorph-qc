"""What the neurosurgeon and neurointerventionalist do: before, disease and after views."""
import streamlit as st

from urneuro.education import kb, scenes as S, view as V

V.page("Surgery and procedures", levels=False)
st.caption("For understanding what a procedure changes, not how it is performed.")
groups = {g["id"]: g["title"] for g in kb.procedure_groups()}
procs = {p["id"]: p for p in kb.procedures()}
gid = st.segmented_control("Area", list(groups), format_func=groups.get, default="epilepsy_surgery", key="proc_group") or "epilepsy_surgery"
in_group = [k for k, p in procs.items() if p["group"] == gid]
if st.session_state.get("proc_item") not in in_group:
    st.session_state["proc_item"] = in_group[0]
pid = st.pills("Procedure", in_group, format_func=lambda k: procs[k]["title"], key="proc_item") or in_group[0]
p = procs[pid]

STATES = {"normal": "Normal anatomy", "disease": "Disease", "after": "After treatment"}
left, right = st.columns([3, 2], gap="large")
with left:
    state = st.segmented_control("Compare", list(STATES), format_func=STATES.get, default="disease", key=f"proc_state_{pid}") or "disease"
    V.show_view(S.procedure_view(p["scene"], state), key=f"proc_{pid}_{state}")
with right:
    st.subheader(p["title"])
    if p.get("status") == "emerging":
        V.kind_badge("Emerging evidence")
    st.markdown(f"**The problem.** {p['pathology']}")
    st.markdown(f"**The target.** {p['target']}")
    st.markdown(f"**How it works.** {p['mechanism']}")
    ch = p["changed"]
    st.markdown("**What changes.** " + "; ".join(f"{k.capitalize()}: {v}" for k, v in ch.items()))
    st.markdown(f"**Possible benefits.** {p['benefits']}")
    st.markdown(f"**Important risks and trade-offs.** {p['risks']}")
    st.markdown(f"**Recovery and follow-up.** {p['recovery']}")
    V.word_origins("procedure", pid)
    V.sources(p["cite"])
V.disclaimer()
