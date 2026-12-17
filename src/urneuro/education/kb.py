"""Education knowledge base: loads the YAML content and checks that every claim traces to verified evidence.

New disorders, structures, procedures or journeys are added by editing the YAML files in ``content/``; the
validator (``problems()``, run by the tests) refuses content that cites an unknown or unverified source.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

CONTENT = Path(__file__).resolve().parent / "content"
FILES = ("conditions", "structures", "risk_factors", "care", "procedures", "journeys", "emergency", "words")
STATUS_LABEL = {"established": "Established", "emerging": "Emerging evidence", "hypothesis": "Unproven hypothesis"}
TIER_LABEL = {1: "Guideline or formal classification", 2: "Systematic review or meta-analysis",
              3: "Randomised trial", 4: "Observational study", 5: "Review or reference atlas"}


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    return yaml.safe_load((CONTENT / f"{name}.yaml").read_text())


@lru_cache(maxsize=1)
def evidence() -> dict[str, dict]:
    return {s["id"]: s for s in load("evidence")["sources"]}


@lru_cache(maxsize=1)
def verification() -> dict[str, dict]:
    p = CONTENT / "evidence_verification.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def last_reviewed() -> str:
    return str(load("evidence").get("last_reviewed", ""))


def conditions() -> list[dict]:
    return load("conditions")["conditions"]


def condition(cid: str) -> dict:
    return next(c for c in conditions() if c["id"] == cid)


def structures() -> list[dict]:
    return load("structures")["structures"]


def structure_groups() -> list[dict]:
    return load("structures")["groups"]


def risk_factors() -> list[dict]:
    return load("risk_factors")["factors"]


def care_sections() -> list[dict]:
    return load("care")["sections"]


def procedures() -> list[dict]:
    return load("procedures")["procedures"]


def procedure(pid: str) -> dict:
    return next(p for p in procedures() if p["id"] == pid)


def procedure_groups() -> list[dict]:
    return load("procedures")["groups"]


def journeys() -> list[dict]:
    return load("journeys")["journeys"]


def words() -> list[dict]:
    """Word origins and eponyms (content/words.yaml)."""
    return load("words")["words"]


def words_on(kind: str, item_id: str) -> list[dict]:
    """Word entries placed next to one structure, condition or procedure, e.g. ``words_on("structure", "hippocampus")``."""
    tag = f"{kind}:{item_id}"
    return [w for w in words() if tag in (w.get("appears") or [])]


def word_source_label(url: str) -> str:
    """Readable name for a word-origin source link, e.g. 'Wiktionary: ento-'."""
    from urllib.parse import unquote
    tail = unquote(url.rstrip("/").rsplit("/", 1)[-1]).replace("_", " ")
    if "wiktionary.org" in url:
        return f"Wiktionary: {tail}"
    if "wikipedia.org" in url:
        return f"Wikipedia: {tail}"
    for s in evidence().values():
        if s.get("doi") and url.lower().endswith(str(s["doi"]).lower()):
            return f"{s['citation'].split('. ')[0]} ({s['year']})"
    return "Published article"


def verified(eid: str) -> bool:
    """A source counts as verified when its DOI matched Crossref, or (web pages) it was confirmed by hand and
    recorded with ``manual: true`` in evidence_verification.yaml."""
    v = verification().get(eid) or {}
    return bool(v.get("match") or v.get("manual"))


def _walk(obj, path=""):
    """Yield (path, dict) for every mapping that carries a ``cite`` list."""
    if isinstance(obj, dict):
        if "cite" in obj:
            yield path, obj
        for k, v in obj.items():
            yield from _walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            key = v.get("id", i) if isinstance(v, dict) else i
            yield from _walk(v, f"{path}[{key}]")


def citations_in_use() -> set[str]:
    used = set()
    for f in FILES:
        for _, d in _walk(load(f)):
            used.update(d.get("cite") or [])
    return used


def problems() -> list[str]:
    """Everything wrong with the content: unknown or unverified citations, missing fields, uncited claims."""
    ev, out = evidence(), []
    for s in ev.values():
        for k in ("citation", "tier", "status", "population", "limitations"):
            if not s.get(k):
                out.append(f"evidence {s['id']}: missing {k}")
        if not (s.get("doi") or s.get("url")):
            out.append(f"evidence {s['id']}: needs a DOI or URL")
        if s.get("status") not in STATUS_LABEL:
            out.append(f"evidence {s['id']}: unknown status {s.get('status')}")
    for f in FILES:
        for path, d in _walk(load(f)):
            cites = d.get("cite") or []
            if not cites:
                out.append(f"{f}:{path}: empty cite list")
            for c in cites:
                if c not in ev:
                    out.append(f"{f}:{path}: unknown source {c}")
    # condition questions and topics must each be cited and have all three levels
    for c in conditions():
        for q, block in c["questions"].items():
            for lvl in ("patient", "student", "clinician"):
                if not block.get(lvl):
                    out.append(f"conditions:{c['id']}.{q}: missing {lvl} text")
    for p in procedures():
        for k in ("pathology", "target", "mechanism", "changed", "benefits", "risks", "recovery", "scene", "cite"):
            if not p.get(k):
                out.append(f"procedures:{p['id']}: missing {k}")
    targets = {"structure": {x["id"] for x in structures()}, "condition": {x["id"] for x in conditions()},
               "procedure": {x["id"] for x in procedures()}}
    for w in words():
        if not w.get("term") or not str(w.get("url", "")).startswith("https://"):
            out.append(f"words:{w.get('id')}: needs a term and an https url")
        if not (w.get("parts") or w.get("named_for")):
            out.append(f"words:{w['id']}: needs parts or named_for")
        for part in w.get("parts") or []:
            if set(part) - {"part", "lang", "root", "meaning"}:   # an unquoted comma splits a flow mapping
                out.append(f"words:{w['id']}: stray keys in part {part} (quote values that contain commas)")
            if not all(part.get(k) for k in ("part", "lang", "root")):
                out.append(f"words:{w['id']}: incomplete part {part}")
        for tag in w.get("appears") or []:
            kind, _, iid = tag.partition(":")
            if iid not in targets.get(kind, ()):
                out.append(f"words:{w['id']}: unknown place {tag}")
    for r in risk_factors():
        if "seizure_trigger" in r and "cite" not in r["seizure_trigger"]:
            out.append(f"risk_factors:{r['id']}: seizure trigger without a citation")
    return out


def unverified_in_use() -> list[str]:
    return sorted(c for c in citations_in_use() if not verified(c))


def emergency(kind: str) -> dict | None:
    return load("emergency").get(kind)
