"""Evidence library: every source behind the education module."""
import pandas as pd
import streamlit as st

from urneuro.education import kb, view as V

V.page("Evidence library", levels=False)
st.markdown("Every medical statement in Urneuro Learn cites one or more of these sources. Each DOI was checked "
            "against Crossref; quoted numbers were checked against the published abstract.")
ev = kb.evidence()
used = kb.citations_in_use()
rows = []
for s in ev.values():
    rows.append({"Source": s["citation"], "Type": kb.TIER_LABEL.get(s["tier"], ""),
                 "Status": kb.STATUS_LABEL.get(s["status"], ""), "Body": s.get("body", ""),
                 "Applies to": s.get("population", ""), "Limits": s.get("limitations", ""),
                 "Checked": "Yes" if kb.verified(s["id"]) else "Link not yet confirmed",
                 "Link": f"https://doi.org/{s['doi']}" if s.get("doi") else s.get("url", ""),
                 "Used": "Yes" if s["id"] in used else "No"})
df = pd.DataFrame(rows)
c1, c2, c3 = st.columns(3)
st_f = c1.multiselect("Status", sorted(df["Status"].unique()))
ty_f = c2.multiselect("Type", sorted(df["Type"].unique()))
q = c3.text_input("Search")
d = df
if st_f:
    d = d[d["Status"].isin(st_f)]
if ty_f:
    d = d[d["Type"].isin(ty_f)]
if q:
    d = d[d.apply(lambda r: q.lower() in " ".join(map(str, r.values)).lower(), axis=1)]
st.dataframe(d, hide_index=True, width="stretch", column_config={"Link": st.column_config.LinkColumn("Link", display_text="open")})
n_ok = int((df["Checked"] == "Yes").sum())
st.caption(f"{len(df)} sources; {n_ok} confirmed automatically; last reviewed {kb.last_reviewed()}. "
           "Established: consistent, guideline-level knowledge. Emerging: supported by some studies but not settled. "
           "Unproven hypothesis: plausible but untested; always labelled where used.")
probs = kb.problems()
if probs:
    st.error("Content problems: " + "; ".join(probs))
V.disclaimer()
