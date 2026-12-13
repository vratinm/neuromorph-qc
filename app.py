"""Urneuro: Streamlit entry point.

    streamlit run app.py                                         # site configuration
    URNEURO_CONFIG=demo_data/config.demo.yaml streamlit run app.py   # synthetic demo

The interface only calls functions in ``src/urneuro``; all scientific processing lives there.
"""

import streamlit as st

from urneuro import ui

from urneuro.config import PROJECT_ROOT

BRAND = PROJECT_ROOT / "static" / "brand"
st.set_page_config(page_title="Urneuro", page_icon=str(BRAND / "urneuro_favicon_v2.png"), layout="wide")
st.logo(str(BRAND / "urneuro_icon_v2.png"), size="medium")

ui.style()
ui.sidebar()

# Grouped by what the pages work on: one MRI, the SEEG contacts, or change between MRIs.
pages = {
    "Start": [st.Page("pages/overview.py", title="Overview", default=True),
              st.Page("pages/demo.py", title="Demo")],
    "One scan": [st.Page("pages/thickness.py", title="Cortical Thickness"),
                 st.Page("pages/freesurfer_qc.py", title="FreeSurfer QC")],
    "Electrodes": [st.Page("pages/electrode_placement.py", title="Electrode Placement"),
                   st.Page("pages/electrode_mapping.py", title="Electrode Mapping"),
                   st.Page("pages/figure_qc.py", title="Electrode Figure QC"),
                   st.Page("pages/clinical.py", title="Clinical Annotations")],
    "Over time": [st.Page("pages/longitudinal.py", title="Longitudinal MRI"),
                  st.Page("pages/longitudinal_research.py", title="Longitudinal Analytics"),
                  st.Page("pages/group_differences.py", title="Group differences"),
                  st.Page("pages/structure_function.py", title="Structure and function")],
    # Patient education (also served alone, without patient data, by education_site.py)
    "Learn": [st.Page("pages/learn/home.py", title="Learn", url_path="learn"),
              st.Page("pages/learn/atlas.py", title="Disease atlas", url_path="learn-atlas"),
              st.Page("pages/learn/anatomy.py", title="Anatomy and pathways", url_path="learn-anatomy"),
              st.Page("pages/learn/lifestyle.py", title="Lifestyle and risk", url_path="learn-lifestyle"),
              st.Page("pages/learn/neurologist.py", title="What the neurologist does", url_path="learn-neurologist"),
              st.Page("pages/learn/procedures.py", title="Surgery and procedures", url_path="learn-procedures"),
              st.Page("pages/learn/journey.py", title="Patient journeys", url_path="learn-journeys"),
              st.Page("pages/learn/evidence.py", title="Evidence library", url_path="learn-evidence"),
              st.Page("pages/learn/personal.py", title="This patient's anatomy", url_path="learn-patient")],
}
st.navigation(pages).run()
