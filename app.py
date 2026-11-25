"""NeuroMorph QC: Streamlit entry point.

    streamlit run app.py                                         # site configuration
    NEUROMORPH_CONFIG=demo_data/config.demo.yaml streamlit run app.py   # synthetic demo

The interface only calls functions in ``src/neuromorph_qc``; all scientific processing lives there.
"""

import streamlit as st

from neuromorph_qc import ui

st.set_page_config(page_title="NeuroMorph QC", layout="wide")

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
]
st.navigation(pages).run()
