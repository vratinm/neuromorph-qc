"""Urneuro Learn: the patient-education pages on their own, with no patient data and no research pages.

    streamlit run education_site.py --server.port 8502

Serves only template anatomy and the evidence-linked education content. The clinician view of a patient's own
anatomy is not included; it is available only inside the main Urneuro app.
"""
import streamlit as st

from urneuro import navigation, ui
from urneuro.config import PROJECT_ROOT

BRAND = PROJECT_ROOT / "static" / "brand"
st.set_page_config(page_title="Urneuro for Patients", page_icon=str(BRAND / "urneuro_favicon_v3.png"), layout="wide")
st.logo(str(BRAND / "urneuro_wordmark.png"), icon_image=str(BRAND / "urneuro_wordmark.png"), size="large")
st.session_state["edu_site"] = True
ui.style()

pages = {
    "Learn": [st.Page("pages/learn/home.py", title="Start here", url_path="learn", default=True),
              st.Page("pages/learn/atlas.py", title="Disease atlas", url_path="atlas"),
              st.Page("pages/learn/anatomy.py", title="Anatomy and pathways", url_path="anatomy"),
              st.Page("pages/learn/lifestyle.py", title="Lifestyle and risk", url_path="lifestyle")],
    "Care": [st.Page("pages/learn/neurologist.py", title="What the neurologist does", url_path="neurologist"),
             st.Page("pages/learn/procedures.py", title="Surgery and procedures", url_path="procedures"),
             st.Page("pages/learn/journey.py", title="Patient journeys", url_path="journeys")],
    "Sources": [st.Page("pages/learn/evidence.py", title="Evidence library", url_path="evidence")],
}
page = st.navigation(pages, position="hidden")
P = {pg.title: pg for grp in pages.values() for pg in grp}
navigation.mega_menu([
    {"key": "learn", "label": "Learn", "columns": [
        {"heading": "Explore", "big": True, "pages": [P["Start here"], P["Disease atlas"], P["Anatomy and pathways"]]},
        {"heading": "Everyday health", "pages": [P["Lifestyle and risk"]]}]},
    {"key": "care", "label": "Care", "columns": [
        {"heading": "Your care", "big": True, "pages": [P["What the neurologist does"], P["Surgery and procedures"],
                                                        P["Patient journeys"]]}]},
    {"key": "sources", "label": "Sources", "columns": [
        {"heading": "Evidence", "big": True, "pages": [P["Evidence library"]]}]},
], current_page=page.url_path)
page.run()
