"""Urneuro: Streamlit entry point.

    streamlit run app.py                                         # site configuration
    URNEURO_CONFIG=demo_data/config.demo.yaml streamlit run app.py   # synthetic demo

The interface only calls functions in ``src/urneuro``; all scientific processing lives there.
"""

import streamlit as st

from urneuro import ui

from urneuro.config import PROJECT_ROOT

BRAND = PROJECT_ROOT / "static" / "brand"
st.set_page_config(page_title="Urneuro", page_icon=str(BRAND / "urneuro_favicon.png"), layout="wide")
st.logo(str(BRAND / "urneuro_icon.png"), size="large")

ui.style()
ui.sidebar()

pages = [
    st.Page("pages/overview.py", title="Overview", default=True),
    st.Page("pages/thickness.py", title="Cortical Thickness"),
    st.Page("pages/freesurfer_qc.py", title="FreeSurfer QC"),
    st.Page("pages/electrode_placement.py", title="Electrode Placement"),
    st.Page("pages/electrode_mapping.py", title="Electrode Mapping"),
    st.Page("pages/figure_qc.py", title="Electrode Figure QC"),
    st.Page("pages/clinical.py", title="Clinical Annotations"),
    st.Page("pages/longitudinal.py", title="Longitudinal MRI"),
    st.Page("pages/longitudinal_research.py", title="Longitudinal Analytics"),
]
st.navigation(pages).run()
