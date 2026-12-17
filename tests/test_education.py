"""Patient-education module: content integrity, evidence traceability, scenes and pages."""
import re

import pytest

from urneuro.education import diagrams, kb
from urneuro.education import anatomy3d as a3

# Web pages whose servers refuse scripted checks; the app labels them "link not yet confirmed" until a person
# confirms them and records `manual: true` in evidence_verification.yaml.
PENDING_MANUAL = {"cdc_seizure_first_aid", "asa_stroke_symptoms"}


def test_content_has_no_problems():
    assert kb.problems() == []


def test_every_source_was_checked_and_dois_match():
    ver = kb.verification()
    for eid, s in kb.evidence().items():
        assert eid in ver, f"{eid} never checked: run scripts/verify_evidence.py"
        if s.get("doi"):
            assert ver[eid]["match"], f"{eid}: DOI does not match Crossref ({ver[eid].get('crossref_title')})"
        elif eid not in PENDING_MANUAL:
            assert kb.verified(eid), f"{eid}: URL not confirmed"


def test_unverified_sources_are_only_the_known_web_pages():
    assert set(kb.unverified_in_use()) <= PENDING_MANUAL


def test_every_condition_has_five_questions_three_levels_and_topics():
    for c in kb.conditions():
        assert set(c["questions"]) == {"anatomy", "physiology", "symptoms", "progression", "action"}
        assert c["topics"], c["id"]
        for t in c["topics"]:
            assert t["patient"] and t["advanced"] and t["cite"]


def test_procedures_describe_all_required_aspects():
    for p in kb.procedures():
        for k in ("pathology", "target", "mechanism", "changed", "benefits", "risks", "recovery"):
            assert p[k], (p["id"], k)
        assert set(p["changed"]) <= {"preserved", "removed", "disconnected", "modulated"}


def test_lifestyle_keeps_short_term_and_long_term_apart_and_promises_nothing():
    for f in kb.risk_factors():
        assert "long_term" in f and f["long_term"]["cite"]
        assert f["limits"], f["id"]
        text = " ".join(str(v) for v in f.values()).lower()
        for word in ("guarantee", "will prevent", "reverses", "eliminates", "cures"):
            assert word not in text.replace("does not guarantee", "").replace("not guarantee", ""), (f["id"], word)


def test_quoted_interstroke_figures_match_the_abstract():
    expected = {"blood_pressure": ("2.98", "47.9%"), "activity": ("0.60", "35.8%"), "cholesterol": ("1.84", "26.8%"),
                "diet": ("0.60", "23.2%"), "stress": ("2.20", "17.4%"), "tobacco": ("1.67", "12.4%"),
                "alcohol": ("2.09", "5.8%"), "diabetes": ("1.16", "3.9%")}
    got = {f["id"]: f["interstroke"] for f in kb.risk_factors() if f.get("interstroke")}
    assert set(got) == set(expected)
    for k, (orr, par) in expected.items():
        assert got[k]["or"].startswith(orr) and got[k]["par"].startswith(par), k


def test_trajectory_chart_has_no_numbers_to_misread():
    fig = diagrams.illustrative_trajectories({"A": 0, "B": 5}, 11)
    assert fig.layout.xaxis.showticklabels is False and fig.layout.yaxis.showticklabels is False
    assert "no scale" in fig.layout.xaxis.title.text and "no units" in fig.layout.yaxis.title.text


def test_emergency_guidance_present_and_cited():
    for k in ("seizure", "stroke"):
        e = kb.emergency(k)
        assert e["call_if"] and e["do"] and e["cite"]
    assert any("5 minutes" in x for x in kb.emergency("seizure")["call_if"])


def _template():
    try:
        return a3.find_freesurfer_home()
    except a3.TemplateMissing:
        return None


needs_template = pytest.mark.skipif(_template() is None, reason="FreeSurfer fsaverage template not installed")


@needs_template
def test_every_scene_procedure_state_and_structure_renders():
    from urneuro.education import scenes as S
    for name in S.SCENES:
        v = S.view(name)
        S.figure_for(v)
        assert v.caption and v.kind
    for pid in S.PROCEDURE_SCENES:
        for st in ("normal", "disease", "after"):
            assert S.figure_for(S.procedure_view(pid, st)).data
    for s in kb.structures():
        assert a3.figure(S.structure_scene(s["show"])).data


@needs_template
def test_scenes_referenced_by_content_exist():
    from urneuro.education import scenes as S
    refs = [c["scene"] for c in kb.conditions()] + [t["scene"] for c in kb.conditions() for t in c["topics"]]
    refs += [i["scene"] for s in kb.care_sections() for i in s["items"] if i.get("scene") and i["scene"] != "asm_targets"]
    assert all(r in S.SCENES for r in refs)
    assert all(p["scene"] in S.PROCEDURE_SCENES for p in kb.procedures())


@needs_template
def test_animated_views_are_labelled_as_illustrations():
    from urneuro.education import scenes as S
    for name in S.SCENES:
        v = S.view(name)
        if v.animated:
            assert "illustration" in v.kind.lower()
            S.stage_figure(v)        # stages must share traces


@needs_template
def test_template_regions_all_named_and_assigned():
    h = a3.cortex("lh")
    for r in set(h.region) - {"unknown", "corpuscallosum"}:
        assert r in a3.REGION_NAMES and r in a3.TERRITORY


ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
SITE_PAGES = ["home", "atlas", "anatomy", "lifestyle", "neurologist", "procedures", "journey", "evidence"]


@needs_template
@pytest.mark.parametrize("page", SITE_PAGES)
def test_education_site_pages_run(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "education_site.py"), default_timeout=120)
    at.run()
    at.switch_page(f"pages/learn/{page}.py")
    at.run()
    assert not at.exception, [e.message for e in at.exception]


def test_personal_view_refuses_on_the_education_site():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "pages" / "learn" / "personal.py"), default_timeout=60)
    at.session_state["edu_site"] = True
    at.run()
    assert any("not available on the public education site" in e.value for e in at.error)


def test_no_patient_codes_in_education_content():
    from pathlib import Path
    root = Path(kb.CONTENT)
    for p in list(root.glob("*.yaml")) + list((ROOT / "pages" / "learn").glob("*.py")):
        text = p.read_text()
        assert not re.search(r"\b(NM|LC)\d{2}\b", text), p
        assert "/Users/" not in text, p


def test_personal_view_stays_locked_without_reviewer_and_acknowledgement():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "pages" / "learn" / "personal.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert any("Reviewer box" in i.value for i in at.info)
    assert len(at.get("plotly_chart")) == 0


# ---------------------------------------------------------------------------------------------- word origins

def test_every_word_origin_is_placed_and_sourced():
    words = kb.words()
    assert len(words) >= 40
    assert len({w["id"] for w in words}) == len(words)
    for w in words:
        assert w.get("appears"), f"{w['id']} is not shown anywhere"
        for u in [w["url"], *(w.get("extra_urls") or [])]:
            assert re.match(r"https://(en\.wiktionary\.org|en\.wikipedia\.org|doi\.org)/", u), (w["id"], u)
        assert all(kb.verified(c) for c in w["cite"]), w["id"]


def test_word_parts_were_not_cut_at_a_comma():
    # an unquoted comma inside a YAML flow mapping silently splits the value; the validator also guards this
    for w in kb.words():
        for p in w.get("parts") or []:
            assert set(p) <= {"part", "lang", "root", "meaning"}, (w["id"], p)
            assert p.get("meaning", "x").count("(") == p.get("meaning", "x").count(")"), (w["id"], p)


def test_eponyms_say_who_and_when():
    eponyms = {w["id"]: w["named_for"] for w in kb.words() if w.get("named_for")}
    assert {"papez", "broca", "wernicke", "willis", "meyer"} <= set(eponyms)
    for wid, nf in eponyms.items():
        assert re.fullmatch(r"\d{4}-\d{4}", nf["life"]), wid
        assert nf["person"] and nf["who"] and nf["what"], wid


def test_most_items_have_word_origins():
    for kind, items in [("structure", kb.structures()), ("condition", kb.conditions()), ("procedure", kb.procedures())]:
        missing = [x["id"] for x in items if not kb.words_on(kind, x["id"])]
        assert len(missing) <= 1, (kind, missing)   # plain-English names (e.g. "bypass") need none


def test_word_origin_text_reads_cleanly():
    from urneuro.education import view
    hip = view.word_md(next(w for w in kb.words() if w["id"] == "hippocampus"))
    assert "*hippo-* (Greek *hippos*, “horse”)" in hip and "Wiktionary: hippocampus" in hip
    ento = view.word_md(next(w for w in kb.words() if w["id"] == "entorhinal"))
    assert "*ento-*" in ento and "*rhin-*" in ento
    papez = view.word_md(next(w for w in kb.words() if w["id"] == "papez"))
    assert "named after **James Papez** (1883–1958)" in papez
    assert kb.word_source_label("https://doi.org/10.1093/brain/awz401").startswith("Schijns")
