"""What the neurologist does: tests and treatments."""
import streamlit as st

from urneuro.education import diagrams as D, kb, scenes as S, view as V

V.page("What the neurologist does", levels=False)
secs = {s["condition"]: s for s in kb.care_sections()}
names = {k: s["title"] for k, s in secs.items()}
cid = st.segmented_control("Condition", list(names), format_func=names.get, default="epilepsy", key="neuro_cond") or "epilepsy"
sec = secs[cid]
for it in sec["items"]:
    with st.expander(it["title"], expanded=it is sec["items"][0]):
        a, b = st.columns([3, 2], gap="large")
        with a:
            st.markdown(f"**What it is.** {it['what']}")
            st.markdown(f"**Why it is done.** {it['why']}")
            st.markdown(f"**Who does it.** {it['who']}")
            V.sources(it["cite"])
        with b:
            if it.get("scene") == "asm_targets":
                V.kind_badge("Schematic, not to scale")
                st.plotly_chart(D.synapse_targets(), width="stretch", key="synapse", config={"displaylogo": False})
                st.caption("Where common antiseizure medicines act at a synapse (after Sills and Rogawski 2020).")
            elif it.get("scene"):
                V.show_view(S.view(it["scene"]), key=f"neuro_{it['id']}", height=380)
if cid == "epilepsy":
    V.emergency("seizure")
elif cid == "cerebrovascular":
    V.emergency("stroke")
V.disclaimer()
