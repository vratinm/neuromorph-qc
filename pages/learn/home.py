"""Urneuro Learn: landing page of the patient-education module."""
import streamlit as st

from urneuro.education import view as V

V.style()
st.title("Learn")
st.markdown("Interactive explanations of epilepsy, stroke and brain atrophy: what happens in the brain, why symptoms "
            "occur, and what patients and clinicians can do. Every medical statement links to its source.")

st.caption("Choose how detailed the explanations are with **Explain for** in the sidebar.")

SECTIONS = [
    ("pages/learn/atlas.py", "Disease atlas", "Epilepsy, stroke and atrophy: anatomy, mechanisms, symptoms, course and treatment."),
    ("pages/learn/anatomy.py", "Anatomy and pathways", "Memory, language, movement, vision and blood supply on a 3D brain."),
    ("pages/learn/lifestyle.py", "Lifestyle and risk", "How sleep, medicines, blood pressure and other habits relate to seizures and long-term brain health."),
    ("pages/learn/neurologist.py", "What the neurologist does", "Tests, medicines and where they act."),
    ("pages/learn/procedures.py", "Surgery and procedures", "Before, during and after: what each operation or procedure changes."),
    ("pages/learn/journey.py", "Patient journeys", "Step by step through epilepsy care, acute stroke, aneurysm and cognitive decline."),
    ("pages/learn/evidence.py", "Evidence library", "Every source, its strength and who it applies to."),
]
cols = st.columns(2)
for i, (path, title, blurb) in enumerate(SECTIONS):
    with cols[i % 2].container(border=True):
        st.page_link(path, label=title, icon=":material/arrow_forward:")
        st.caption(blurb)
if not st.session_state.get("edu_site"):
    with st.container(border=True):
        st.page_link("pages/learn/personal.py", label="Clinician view: this patient's anatomy", icon=":material/lock:")
        st.caption("For use by the treating team during a consultation. Shows only reviewed findings for the selected subject.")

st.subheader("In an emergency")
c1, c2 = st.columns(2)
with c1:
    V.emergency("seizure")
with c2:
    V.emergency("stroke")
V.disclaimer()
