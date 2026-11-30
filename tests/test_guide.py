"""Guided tour: every app page has a panel, and every panel is complete."""

import re
from pathlib import Path

from urneuro.guide import GUIDE

PAGES = Path(__file__).resolve().parents[1] / "pages"


def test_every_page_calls_its_guide():
    for page in PAGES.glob("*.py"):
        assert f'ui.guide("{page.stem}")' in page.read_text(), f"{page.name} has no guided-tour panel"
        assert page.stem in GUIDE, f"no guide text for {page.name}"


def test_every_panel_is_complete():
    for key, g in GUIDE.items():
        assert g["title"] and g["what"], key
        assert 1 <= len(g["try"]) <= 4, key
        name, text = g["concept"]
        assert name and text, key
        q, a = g["check"]
        assert q.endswith("?") and a, key
        for title, url in g["videos"]:
            assert title and re.fullmatch(r"https://www\.youtube\.com/watch\?v=[\w-]{11}", url), (key, url)
