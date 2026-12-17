"""Disease atlas: epilepsy, cerebrovascular disease, atrophy."""
import streamlit as st

from urneuro.education import kb, scenes as S, view as V

V.page("Disease atlas", levels=False)
conds = {c["id"]: c for c in kb.conditions()}
SHORT = {"epilepsy": "Epilepsy", "cerebrovascular": "Stroke and blood vessels", "atrophy": "Brain atrophy"}
names = {cid: SHORT.get(cid, c["title"]) for cid, c in conds.items()}
c1, c2 = st.columns([3, 2])
with c1:
    cid = st.segmented_control("Condition", list(names), format_func=names.get, default="epilepsy", key="atlas_cond") or "epilepsy"
with c2:
    lvl = V.level_picker(st)
c = conds[cid]

st.subheader(c["title"])
topics = {t["id"]: t for t in c["topics"]}
tid = st.pills("Topic", ["_overview"] + list(topics), format_func=lambda k: "Overview" if k == "_overview" else topics[k]["title"],
               default="_overview", key=f"atlas_topic_{cid}") or "_overview"
left, right = st.columns([3, 2], gap="large")
with left:
    if tid == "_overview":
        V.show_view(S.view(c["scene"]), key=f"{cid}_overview")
    else:
        t = topics[tid]
        V.show_view(S.view(t["scene"]), key=f"{cid}_{tid}")
with right:
    if tid == "_overview":
        V.text_block(c["intro"], lvl)
        V.word_origins("condition", cid)
    else:
        t = topics[tid]
        st.subheader(t["title"])
        V.text_block({"patient": t["patient"], "student": t["advanced"], "clinician": t["advanced"],
                      "cite": t["cite"], "status": t.get("status")}, lvl)

st.subheader("Five questions")
Q = [("anatomy", "What happens anatomically?"), ("physiology", "What happens physiologically?"),
     ("symptoms", "Why do symptoms occur?"), ("progression", "How might it progress?"),
     ("action", "What can patients and clinicians do?")]
tabs = st.tabs([q for _, q in Q])
for tab, (k, _) in zip(tabs, Q):
    with tab:
        V.text_block(c["questions"][k], lvl)

if c.get("emergency") and c["emergency"] != "none":
    V.emergency(c["emergency"])
V.disclaimer()
