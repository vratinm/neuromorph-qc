"""Urneuro: Streamlit entry point.

    streamlit run app.py                                         # site configuration
    URNEURO_CONFIG=demo_data/config.demo.yaml streamlit run app.py   # synthetic demo

The interface only calls functions in ``src/urneuro``; all scientific processing lives there.
"""

import streamlit as st

from urneuro import navigation, ui

from urneuro.config import PROJECT_ROOT

BRAND = PROJECT_ROOT / "static" / "brand"
st.set_page_config(page_title="Urneuro", page_icon=str(BRAND / "urneuro_favicon_v3.png"), layout="wide")
st.logo(str(BRAND / "urneuro_wordmark.png"), icon_image=str(BRAND / "urneuro_wordmark.png"), size="large")

ui.style()

# Two audiences, one horizontal bar: each heading opens a menu of its pages. Clinician pages work on the configured
# patient data; patient pages show only template anatomy and the evidence-linked education content.
CLINICIANS = [
    st.Page("pages/overview.py", title="Overview", default=True),
    st.Page("pages/demo.py", title="Demo"),
    st.Page("pages/thickness.py", title="Cortical Thickness"),
    st.Page("pages/freesurfer_qc.py", title="FreeSurfer QC"),
    st.Page("pages/electrode_placement.py", title="Electrode Placement"),
    st.Page("pages/electrode_mapping.py", title="Electrode Mapping"),
    st.Page("pages/figure_qc.py", title="Electrode Figure QC"),
    st.Page("pages/clinical.py", title="Clinical Annotations"),
    st.Page("pages/longitudinal.py", title="Longitudinal MRI"),
    st.Page("pages/longitudinal_research.py", title="Longitudinal Analytics"),
    st.Page("pages/group_differences.py", title="Group differences"),
    st.Page("pages/structure_function.py", title="Structure and function"),
    st.Page("pages/learn/personal.py", title="Patient anatomy for consultations", url_path="learn-patient"),
]
PATIENTS = [
    st.Page("pages/learn/home.py", title="Start here", url_path="learn"),
    st.Page("pages/learn/atlas.py", title="Disease atlas", url_path="learn-atlas"),
    st.Page("pages/learn/anatomy.py", title="Anatomy and pathways", url_path="learn-anatomy"),
    st.Page("pages/learn/lifestyle.py", title="Lifestyle and risk", url_path="learn-lifestyle"),
    st.Page("pages/learn/neurologist.py", title="What the neurologist does", url_path="learn-neurologist"),
    st.Page("pages/learn/procedures.py", title="Surgery and procedures", url_path="learn-procedures"),
    st.Page("pages/learn/journey.py", title="Patient journeys", url_path="learn-journeys"),
    st.Page("pages/learn/evidence.py", title="Evidence library", url_path="learn-evidence"),
]
page = st.navigation({"Urneuro for Clinicians": CLINICIANS, "Urneuro for Patients": PATIENTS}, position="hidden")
P = {pg.title: pg for pg in CLINICIANS + PATIENTS}
# Apple-style menus: the first column holds the main destinations in large type; the rest are grouped and smaller.
navigation.mega_menu([
    {"key": "clin", "label": "Urneuro for Clinicians", "columns": [
        {"heading": "Explore", "big": True, "pages": [P["Overview"], P["Cortical Thickness"], P["Electrode Mapping"],
                                                      P["Longitudinal Analytics"]]},
        {"heading": "One scan", "pages": [P["Cortical Thickness"], P["FreeSurfer QC"]]},
        {"heading": "Electrodes", "pages": [P["Electrode Placement"], P["Electrode Mapping"], P["Electrode Figure QC"],
                                            P["Clinical Annotations"]]},
        {"heading": "Over time", "pages": [P["Longitudinal MRI"], P["Longitudinal Analytics"], P["Group differences"],
                                           P["Structure and function"]]},
        {"heading": "Consultation", "pages": [P["Patient anatomy for consultations"], P["Demo"]]},
    ]},
    {"key": "pat", "label": "Urneuro for Patients", "columns": [
        {"heading": "Explore", "big": True, "pages": [P["Start here"], P["Disease atlas"], P["Anatomy and pathways"],
                                                      P["Surgery and procedures"]]},
        {"heading": "Understand", "pages": [P["Disease atlas"], P["Anatomy and pathways"], P["Lifestyle and risk"]]},
        {"heading": "Your care", "pages": [P["What the neurologist does"], P["Surgery and procedures"], P["Patient journeys"]]},
        {"heading": "Sources", "pages": [P["Evidence library"]]
                                        + ([(ui._cfg(None)["project"]["public_site_url"], "Public patient website")]
                                           if (ui._cfg(None).get("project") or {}).get("public_site_url") else [])},
    ]},
], current_page=page.url_path)
# Data controls (data source, subject, reviewer, guided tour) live in the sidebar, which appears only on clinician
# pages; patient pages have no sidebar at all.
if page.title in {p.title for p in CLINICIANS}:
    # Clinician pages hold patient data: Northwestern VPN + NetID sign-in (with Duo) when switched on in the config
    from urneuro import access
    _site = ui._cfg(None)            # site configuration (cached); access rules never come from a demo config
    if not access.gate(_site, PROJECT_ROOT / (_site.get("project", {}).get("review_state_dir") or "review_state")):
        st.stop()
    navigation.sidebar()
page.run()
