"""Anatomy and pathways explorer on the template brain."""
import streamlit as st

from urneuro.education import kb, scenes as S, view as V
from urneuro.education import anatomy3d as a3

V.page("Anatomy and pathways", levels=False)
groups = {g["id"]: g["title"] for g in kb.structure_groups()}
items = {s["id"]: s for s in kb.structures()}
c1, c2 = st.columns([3, 2])
with c1:
    gid = st.segmented_control("System", list(groups), format_func=groups.get, default="memory", key="anat_group") or "memory"
with c2:
    lvl = V.level_picker(st)
in_group = [k for k, s in items.items() if s["group"] == gid]
st.session_state.setdefault("anat_item", in_group[0])
if st.session_state["anat_item"] not in items:
    st.session_state["anat_item"] = in_group[0]
if items[st.session_state["anat_item"]]["group"] != gid:
    st.session_state["anat_item"] = in_group[0]


def _go(k: str) -> None:
    st.session_state["anat_group"] = items[k]["group"]
    st.session_state["anat_item"] = k


sid = st.pills("Structure", in_group, format_func=lambda k: items[k]["name"], key="anat_item") or in_group[0]
s = items[sid]

left, right = st.columns([3, 2], gap="large")
with left:
    if V.template_available():
        sc = S.structure_scene(s["show"])
        schematic = bool(s["show"].get("pathways") or s["show"].get("arteries"))
        approx = bool(s["show"].get("territory") or s["show"].get("watershed"))
        V.kind_badge("Schematic pathway on template anatomy" if schematic else
                     "Approximate map on template anatomy" if approx else "Template anatomy")
        st.plotly_chart(a3.figure(sc), width="stretch", key=f"anat_fig_{sid}", config={"displaylogo": False})
        st.caption("Template brain (FreeSurfer fsaverage). Drag to rotate, scroll to zoom, hover to name a region."
                   + (" Lines show approximate courses, not tractography or angiography." if schematic else ""))
with right:
    st.subheader(s["name"])
    st.markdown(f"**What it does.** {s['function']}")
    st.markdown(s["patient"] if lvl == "patient" else s["advanced"])
    st.markdown(f"**If injured.** {s['injury']}")
    st.markdown("**Related conditions.** " + ", ".join(s["disorders"]))
    links = [k for k in s.get("connections", []) if k in items]
    if links:
        st.markdown("**Connected to**")
        for k in links:
            st.button(items[k]["name"], key=f"go_{sid}_{k}", on_click=_go, args=(k,), icon=":material/arrow_forward:")
    V.word_origins("structure", sid)
    st.caption("Anatomy shown is standard neuroanatomy; the sources below support the clinical and network statements.")
    V.sources(s["cite"])
V.disclaimer()
