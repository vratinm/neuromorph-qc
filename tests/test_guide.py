"""Guided tour: every app page has a complete panel, in a tour that visits each page once."""

import re
from pathlib import Path

from urneuro.guide import AFTER_TOUR, GUIDE, TOUR

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "pages"
YOUTUBE = re.compile(r"https://www\.youtube\.com/watch\?v=[\w-]{11}")


def test_every_page_calls_its_guide_and_is_in_the_tour():
    stems = {p.stem for p in PAGES.glob("*.py")}
    assert set(TOUR) == stems == set(GUIDE)
    assert len(TOUR) == len(set(TOUR))
    for page in PAGES.glob("*.py"):
        assert f'ui.guide("{page.stem}")' in page.read_text(), f"{page.name} has no guided-tour panel"


def test_every_panel_is_complete():
    for key, g in GUIDE.items():
        assert g["title"] and g["what"], key
        assert 2 <= len(g["try"]) <= 4, key
        assert g["parts"] and g["read"] and g["distrust"] and g["code"], key
        assert 2 <= len(g["concepts"]) <= 3, key
        assert len(g["checks"]) == 3, key
        for q, a in g["checks"]:
            assert q.endswith("?") and a, (key, q)
        for path, what in g["code"]:
            assert (ROOT / path).exists() and what, (key, path)
        for title, url in g["videos"] + AFTER_TOUR[1]:
            assert title and YOUTUBE.fullmatch(url), (key, url)
