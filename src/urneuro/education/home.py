"""Shared patient homepage copy and destinations for Streamlit and the static site."""
from typing import NamedTuple


class Topic(NamedTuple):
    page: str
    web: str
    question: str
    title: str
    summary: str
    action: str


TOPICS = (
    Topic("atlas", "atlas-epilepsy", "What does my diagnosis mean?", "Disease atlas",
          "See how epilepsy, stroke and brain atrophy affect the brain and why symptoms vary.",
          "Explore the disease atlas"),
    Topic("anatomy", "anatomy", "Which part of the brain does what?", "Anatomy and pathways",
          "Explore a 3D brain to see how different areas work together for memory, movement, language and vision.",
          "Explore the 3D brain"),
    Topic("lifestyle", "lifestyle", "What can I do day to day?", "Lifestyle and risk",
          "Learn how sleep, medicines and daily habits relate to seizures and long-term brain health.",
          "Explore daily habits"),
    Topic("neurologist", "neurologist", "What happens at my appointment?", "What the neurologist does",
          "Find out what your care team looks for and why they might suggest a test, a scan or a medicine.",
          "Learn about tests and medicines"),
    Topic("procedures", "procedures", "What will my procedure involve?", "Surgery and procedures",
          "See what happens before, during and after monitoring or surgery, with illustrations of the brain.",
          "Explore procedures"),
    Topic("journey", "journeys", "What happens next?", "Patient journeys",
          "Follow each stage of care for epilepsy, stroke, aneurysm or memory problems. Meet the people involved along the way.",
          "Follow a patient journey"),
    Topic("evidence", "evidence", "Where can I check the research?", "Evidence library",
          "Find the studies behind each explanation, who took part and what the results can tell us.",
          "Search the evidence library"),
)
