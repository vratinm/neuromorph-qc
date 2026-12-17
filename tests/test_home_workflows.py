"""UI regression checks with template content and synthetic registry rows only."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from urneuro import discovery, ui
from urneuro.education.home import TOPICS

ROOT = Path(__file__).resolve().parents[1]


def test_patient_questions_open_the_matching_preview():
    app = AppTest.from_file(str(ROOT / "education_site.py"), default_timeout=30).run()
    assert not app.exception
    assert len(TOPICS) == len({topic.page for topic in TOPICS}) == 7
    for topic in TOPICS:
        app.radio(key="learn_question").set_value(topic).run()
        assert not app.exception
        assert (ROOT / "pages" / "learn" / f"{topic.page}.py").is_file()
        assert any(topic.action in link.proto.label for link in app.get("page_link"))
        assert any(topic.title in block.proto.body for block in app.get("html"))


def test_registry_filters_and_batch_scope(monkeypatch, tmp_path):
    records = [discovery.SubjectRecord("SYNTH-A", "", "", recon_status="Complete"),
               discovery.SubjectRecord("SYNTH-B", "", "", recon_status="Missing")]
    monkeypatch.setattr(ui, "_cfg", lambda path: {"project": {"output_dir": str(tmp_path)}})
    monkeypatch.setattr(ui, "registry", lambda: records)
    app = AppTest.from_file(str(ROOT / "pages" / "overview.py"), default_timeout=30).run()
    assert not app.exception

    def batch_disabled():
        return next(b.disabled for b in app.button if b.label.startswith("Extract thickness"))

    assert batch_disabled()
    app.checkbox[0].check().run()
    assert not batch_disabled()
    assert any("SYNTH-B" in c.value for c in app.caption)
    app.radio(key="work_queue").set_value("Reconstruction issues").run()
    assert batch_disabled()
    assert app.dataframe[0].value.subject.tolist() == ["SYNTH-B"]
    app.radio(key="work_queue").set_value("Awaiting manual review").run()
    assert app.dataframe[0].value.subject.tolist() == ["SYNTH-A"]
    app.checkbox[0].check().run()
    assert not batch_disabled()
    # Model a sidebar change without depending on Streamlit's sidebar rendering in AppTest.
    app.session_state["subject"] = "SYNTH-B"
    app.run()
    assert not app.exception
    assert batch_disabled()
    app.text_input(key="filter_search").set_value("[").run()
    assert not app.exception and not app.dataframe
    next(b for b in app.button if b.label == "Reset filters").click().run()
    assert len(app.dataframe[0].value) == 2 and batch_disabled()
