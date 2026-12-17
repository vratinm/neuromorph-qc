"""Build "Urneuro for Patients" as a static website (for Netlify or any static host).

    python scripts/build_patient_site.py [--out site] [--no-3d]

Reads only the education content (src/urneuro/education/content/*.yaml) and the template brain; no patient data,
no config.local.yaml, no outputs/. 3D views are written as separate JSON files that each page loads when the reader
opens that view. The Northwestern Medicine logo is NOT included (public use needs brand approval).
"""
from __future__ import annotations

import argparse
import html
from hashlib import sha256
import json
import re
import shutil
from pathlib import Path

import plotly.io as pio

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "src"))
from urneuro.education import anatomy3d as a3, diagrams as D, kb, scenes as S  # noqa: E402

from urneuro.education.home import TOPICS  # noqa: E402

E = html.escape
WEB_ZOOM_OUT = 1.5
LEVELS = [("patient", "Patient"), ("student", "Student"), ("clinician", "Clinician")]

# --------------------------------------------------------------------------------------------- 3D export

def _slim(fig) -> str:
    """Figure JSON for the web: coordinates rounded to 0.1 mm, per-vertex hover text dropped (smaller files)."""
    d = json.loads(pio.to_json(fig, validate=False, engine="json"))
    for t in d.get("data", []):
        for k in ("x", "y", "z"):
            v = t.get(k)
            if isinstance(v, list):
                t[k] = [round(float(x), 1) if x is not None else None for x in v]
            elif isinstance(v, dict) and "bdata" in v:
                pass
        if t.get("type") == "mesh3d" and isinstance(t.get("text"), list) and len(t["text"]) > 200:
            t.pop("text", None)
            t["hoverinfo"] = "skip"
            t.pop("hovertemplate", None)
        if isinstance(t.get("vertexcolor"), list):
            t["vertexcolor"] = [_hexcol(c) for c in t["vertexcolor"]]
    base = d.get("data", [])
    for fr in d.get("frames", []) or []:
        idx = fr.get("traces") or list(range(len(fr.get("data", []))))
        for ti, t in zip(idx, fr.get("data", [])):
            for k in ("x", "y", "z"):
                if isinstance(t.get(k), list):
                    t[k] = [round(float(x), 1) for x in t[k]]
            if isinstance(t.get("vertexcolor"), list):
                t["vertexcolor"] = [_hexcol(c) for c in t["vertexcolor"]]
            if t.get("type") == "mesh3d" and isinstance(t.get("text"), list):
                t.pop("text", None)
                t["hoverinfo"] = "skip"
                t.pop("hovertemplate", None)
            # a frame only needs what changes from the first drawing (usually colours): drop identical keys
            b = base[ti] if ti < len(base) else {}
            for k in list(t):
                if k != "type" and k in b and json.dumps(t[k], sort_keys=True) == json.dumps(b[k], sort_keys=True):
                    t.pop(k)
    d["layout"].pop("template", None)
    # the site's Plotly 4 frames 3D scenes tighter than the app's built-in Plotly: pull the camera back
    for k, v in d["layout"].items():
        if k.startswith("scene") and isinstance(v, dict) and "camera" in v:
            eye = v["camera"].get("eye", {})
            v["camera"]["eye"] = {a: round(float(eye.get(a, 0)) * WEB_ZOOM_OUT, 3) for a in ("x", "y", "z")}
    return json.dumps(d, separators=(",", ":"))


def _hexcol(c: str) -> str:
    m = re.match(r"rgb\((\d+),(\d+),(\d+)\)", c)
    return "#%02x%02x%02x" % tuple(int(x) for x in m.groups()) if m else c


class Figs:
    def __init__(self, out: Path, enabled: bool):
        self.dir = out / "fig"
        self.enabled = enabled
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n = 0

    def view(self, name: str, v: S.View, stage: int = 0) -> str:
        """Write one figure; return its relative URL."""
        path = self.dir / f"{name}.json"
        if self.enabled and not path.exists():
            path.write_text(_slim(S.figure_for(v, height=520, stage=stage)))
            self.n += 1
        return f"fig/{name}.json"

    def plain(self, name: str, fig) -> str:
        path = self.dir / f"{name}.json"
        if self.enabled:
            path.write_text(_slim(fig))
        return f"fig/{name}.json"


# ------------------------------------------------------------------------------------------- page shell

NAV = [
    ("Learn", [("Explore", True, [("index.html", "Start here"), ("atlas-epilepsy.html", "Disease atlas"),
                                  ("anatomy.html", "Anatomy and pathways")]),
               ("Everyday health", False, [("lifestyle.html", "Lifestyle and risk")]),
               ("Conditions", False, [("atlas-epilepsy.html", "Epilepsy"), ("atlas-cerebrovascular.html", "Stroke and blood vessels"),
                                      ("atlas-atrophy.html", "Brain atrophy")])]),
    ("Care", [("Your care", True, [("neurologist.html", "What the neurologist does"),
                                   ("procedures.html", "Surgery and procedures"), ("journeys.html", "Patient journeys")])]),
    ("Sources", [("Evidence", True, [("evidence.html", "Evidence library")])]),
    ("Clinicians", [("Urneuro for Clinicians", True, [("clinicians.html", "Sign in with your NetID")]),
                    ("About", False, [("clinicians.html#access", "How access works")])]),
]
# Where the clinician app lives (a Northwestern-managed server). Set URNEURO_CLINICIAN_URL when building; until then
# the Clinicians page explains access without a live link.
CLINICIAN_URL = __import__("os").environ.get("URNEURO_CLINICIAN_URL", "").strip()

CSS = (ROOT / "scripts" / "site_assets" / "site.css")
JS = (ROOT / "scripts" / "site_assets" / "site.js")


# Refresh cached navigation styles and behaviour when rebuilding the static site.
ASSET_VERSION = sha256(CSS.read_bytes() + JS.read_bytes()).hexdigest()[:10]


def nav_html() -> str:
    out = []
    for label, cols in NAV:
        colh = []
        for head, big, links in cols:
            items = "".join(f"<li><a href='{u}'>{E(t)}</a></li>" for u, t in links)
            colh.append(f"<div class='mm-col{' big' if big else ''}'><p class='mm-head'>{E(head)}</p><ul>{items}</ul></div>")
        out.append(f"<div class='mm-menu' tabindex='0'><span class='mm-trigger'>{E(label)}</span>"
                   f"<div class='mm-panel'><div class='mm-inner'>{''.join(colh)}</div></div></div>")
    return "".join(out)


def mobile_links() -> str:
    sections = []
    for label, cols in NAV:
        links = "".join(f"<a href='{E(url)}'>{E(text)}</a>" for _, _, items in cols for url, text in items)
        sections.append(f"<strong>{E(label)}</strong>{links}")
    return "<details class='mobile-menu'><summary>Menu</summary><nav aria-label='Site'>" + "".join(sections) + "</nav></details>"


def page(title: str, body: str, levels: bool = False, lede: str = "") -> str:
    lv = ""
    if levels:
        lv = ("<div class='levels' role='group' aria-label='Explain for'><span>Explain for</span>"
              + "".join(f"<button data-set-level='{k}'>{v}</button>" for k, v in LEVELS) + "</div>")
    home = title == "Urneuro for Patients"
    page_title = title if home else f"{title} · Urneuro for Patients"
    banner = (f"<div class='home-heading'><h1>{E(title)}</h1>{lv}</div>" if home else
              f"<section class='hero'><p class='eyebrow'>Urneuro for Patients</p><h1>{E(title)}</h1>"
              + (f"<p class='lede'>{E(lede)}</p>" if lede else "") + "</section>" + lv)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{E(page_title)}</title>
<meta name="description" content="Evidence-linked explanations of epilepsy, stroke and brain atrophy.">
<link rel="icon" href="assets/favicon.png"><link rel="stylesheet" href="assets/site.css?v={ASSET_VERSION}">
{'' if home else '<script src="assets/plotly.min.js" defer></script>'}<script src="assets/site.js?v={ASSET_VERSION}" defer></script>
</head><body>
<header class="bar"><a class="brand" href="index.html"><img src="assets/wordmark.png" alt="urneuro"></a>
<span class="brand-sub">for Patients</span><nav class="mm">{nav_html()}</nav>{mobile_links()}</header>
<main>{banner}{body}
<p class="disclaimer">For education only. This site does not replace evaluation by a clinician and gives no individual
predictions. The 3D brain is a standard template brain (FreeSurfer fsaverage), not any one person's. Evidence last
reviewed {E(kb.last_reviewed())}.</p></main></body></html>"""


# ----------------------------------------------------------------------------------------------- pieces

def sources(ids, label="Sources") -> str:
    ids = [i for i in (ids or []) if i]
    if not ids:
        return ""
    ev = kb.evidence()
    emerging = any(ev.get(i, {}).get("status") != "established" for i in ids)
    lis = []
    for i in ids:
        s = ev[i]
        link = f"https://doi.org/{s['doi']}" if s.get("doi") else s.get("url", "")
        flag = "" if kb.verified(i) else " · link not yet confirmed"
        lis.append(f"<li>{E(s['citation'])} <a href='{E(link)}' rel='noopener' target='_blank'>{'DOI' if s.get('doi') else 'Link'}</a>"
                   f"<br><small>{E(kb.TIER_LABEL.get(s['tier'], ''))}; {E(kb.STATUS_LABEL.get(s['status'], ''))}{flag}. "
                   f"Applies to: {E(s.get('population', ''))}. Limits: {E(s.get('limitations', ''))}</small></li>")
    return (f"<details class='sources'><summary>{E(label)} ({len(ids)}){' · includes emerging evidence' if emerging else ''}"
            f"</summary><ol>{''.join(lis)}</ol></details>")


def words_html(kind: str, item_id: str) -> str:
    """'Where the words come from' panel: word parts, literal sense, eponyms, and the pages each was checked against.
    Mirrors urneuro.education.view.word_md."""
    ws = kb.words_on(kind, item_id)
    if not ws:
        return ""
    lis = []
    for w in ws:
        h = f"<b>{E(w['term'])}</b>"
        if w.get("parts"):
            bits = [f"<i>{E(p['part'])}</i> ({E(p['lang'])} <i>{E(p['root'])}</i>"
                    + (f", \u201c{E(p['meaning'])}\u201d" if p.get("meaning") else "") + ")" for p in w["parts"]]
            h += ": " + " + ".join(bits) + (f". Literally \u201c{E(w['literal'])}\u201d" if w.get("literal") else "") + "."
        nf = w.get("named_for")
        if nf:
            h += (f"{':' if not w.get('parts') else ''} named after <b>{E(nf['person'])}</b> ({E(nf['life'].replace('-', chr(8211)))}), "
                  f"{E(nf['who'][0].lower() + nf['who'][1:])} {E(nf['what'].strip())}")
        if w.get("why"):
            h += f" {E(w['why'].strip())}"
        links = " · ".join(f"<a href='{E(u)}' rel='noopener' target='_blank'>{E(kb.word_source_label(u))}</a>"
                           for u in [w["url"], *(w.get("extra_urls") or [])])
        lis.append(f"<li>{h}<br><small>Checked against: {links}</small></li>")
    return (f"<details class='sources words'><summary>Where the words come from ({len(ws)})</summary><ul>{''.join(lis)}</ul>"
            "<p><small>Word origins from Wiktionary; people from Wikipedia and published histories. Word history explains "
            "a name; it is not medical evidence.</small></p></details>")


def leveled(block: dict) -> str:
    parts = []
    for k, _ in LEVELS:
        txt = block.get(k) or block.get("advanced") or block.get("patient") or ""
        parts.append(f"<div class='lv' data-level='{k}'><p>{E(txt)}</p></div>")
    badge = "<span class='badge emerging'>Emerging evidence</span>" if block.get("status") == "emerging" else ""
    return badge + "".join(parts) + sources(block.get("cite"))


def badge(kind: str) -> str:
    cls = "emerging" if "emerging" in kind.lower() else "illustrative"
    return f"<span class='badge {cls}'>{E(kind)}</span>"


def viewer(fig_url: str, v_kind: str, caption: str, animated: bool = False) -> str:
    return (f"<figure class='viewer'>{badge(v_kind)}<div class='plot' data-fig='{fig_url}'><button class='load'>"
            f"Show the 3D brain</button></div><figcaption>{E(caption)}"
            f"{' Press Play, or drag the slider, to step through.' if animated else ''} Drag to rotate, scroll to zoom."
            f"</figcaption></figure>")


def emergency(kind: str) -> str:
    e = kb.emergency(kind)
    if not e:
        return ""
    return (f"<aside class='emergency'><b>{E(e['title'])}: call 911 (or your local emergency number) if</b><ul>"
            + "".join(f"<li>{E(x)}</li>" for x in e["call_if"]) + "</ul><b>While waiting</b><ul>"
            + "".join(f"<li>{E(x)}</li>" for x in e["do"]) + f"</ul><small>{E(e['note'])}</small>"
            + sources(e["cite"], "Emergency guidance sources") + "</aside>")


# ---------------------------------------------------------------------------------------------- pages

def build_index() -> str:
    questions, answers = [], []
    for i, topic in enumerate(TOPICS):
        questions.append(f"<button type='button' aria-pressed='{str(i == 0).lower()}' "
                         f"aria-controls='answer-{i}'>{E(topic.question)}</button>")
        answers.append(f"<section id='answer-{i}'{'' if i == 0 else ' hidden'}>"
                       f"<h2>{E(topic.title)}</h2><p>{E(topic.summary)}</p>"
                       f"<a href='{topic.web}.html'>{E(topic.action)} →</a></section>")
    body = (f"<div class='home-topics'><div class='home-feature' aria-live='polite'>{''.join(answers)}</div>"
            f"<div class='home-questions'><h2>What would you like to know?</h2>{''.join(questions)}</div></div>"
            f"<h2>In an emergency</h2><div class='two'>{emergency('seizure')}{emergency('stroke')}</div>")
    return page("Urneuro for Patients", body, levels=True)


def build_atlas(c: dict, figs: Figs) -> str:
    tabs = [("overview", "Overview", c["scene"], None)] + [(t["id"], t["title"], t["scene"], t) for t in c["topics"]]
    btns, panes = [], []
    for i, (tid, title, scene, t) in enumerate(tabs):
        v = S.view(scene)
        if v.stages and not v.animated and len(v.stages) > 1:
            viewers = "".join(f"<div class='stage' data-stage='{k}'{' hidden' if k else ''}>"
                              + viewer(figs.view(f"{c['id']}-{tid}-{k}", v, k), v.kind, v.caption) + "</div>"
                              for k in range(len(v.stages)))
            switch = "<div class='seg'>" + "".join(f"<button data-show-stage='{k}'>{E(lbl)}</button>"
                                                    for k, (lbl, _) in enumerate(v.stages)) + "</div>"
            vis = switch + viewers
        else:
            vis = viewer(figs.view(f"{c['id']}-{tid}", v), v.kind, v.caption, v.animated)
        text = leveled(c["intro"]) + words_html("condition", c["id"]) if t is None else (f"<h3>{E(t['title'])}</h3>" + leveled(
            {"patient": t["patient"], "student": t["advanced"], "clinician": t["advanced"], "cite": t["cite"],
             "status": t.get("status")}))
        btns.append(f"<button data-tab='{tid}'>{E(title)}</button>")
        panes.append(f"<div class='pane' data-pane='{tid}'{' hidden' if i else ''}><div class='split'><div>{vis}</div>"
                     f"<div>{text}</div></div></div>")
    Q = [("anatomy", "What happens anatomically?"), ("physiology", "What happens physiologically?"),
         ("symptoms", "Why do symptoms occur?"), ("progression", "How might it progress?"),
         ("action", "What can patients and clinicians do?")]
    qs = "".join(f"<details class='q'{' open' if i == 0 else ''}><summary>{E(q)}</summary>{leveled(c['questions'][k])}</details>"
                 for i, (k, q) in enumerate(Q))
    others = " ".join(f"<a class='pill{' on' if o['id'] == c['id'] else ''}' href='atlas-{o['id']}.html'>{E(o['title'])}</a>"
                      for o in kb.conditions())
    em = emergency(c["emergency"]) if c.get("emergency") and c["emergency"] != "none" else ""
    body = (f"<div class='pills'>{others}</div><div class='tabs'>{''.join(btns)}</div>{''.join(panes)}"
            f"<h2>Five questions</h2>{qs}{em}")
    return page(f"Disease atlas: {c['title']}", body, levels=True)


def build_anatomy(figs: Figs) -> str:
    groups = kb.structure_groups()
    items = kb.structures()
    nav, panes = [], []
    for g in groups:
        links = "".join(f"<button data-tab='{s['id']}'>{E(s['name'])}</button>" for s in items if s["group"] == g["id"])
        nav.append(f"<div class='anat-group'><p class='mm-head'>{E(g['title'])}</p><div class='tabs v'>{links}</div></div>")
    for i, s in enumerate(items):
        sc = S.structure_scene(s["show"])
        v = S.View(caption="Template brain (FreeSurfer fsaverage)." + (
            " Lines show approximate courses, not tractography or angiography." if s["show"].get("pathways") or s["show"].get("arteries") else ""),
            scene=sc, kind="Schematic pathway on template anatomy" if s["show"].get("pathways") or s["show"].get("arteries")
            else "Approximate map on template anatomy" if s["show"].get("territory") or s["show"].get("watershed") else "Template anatomy")
        conn = " ".join(f"<button class='pill' data-tab-go='{k}'>{E(next(x['name'] for x in items if x['id'] == k))}</button>"
                        for k in s.get("connections", []) if any(x["id"] == k for x in items))
        text = (f"<h3>{E(s['name'])}</h3><p><b>What it does.</b> {E(s['function'])}</p>"
                f"<div class='lv' data-level='patient'><p>{E(s['patient'])}</p></div>"
                f"<div class='lv' data-level='student'><p>{E(s['advanced'])}</p></div>"
                f"<div class='lv' data-level='clinician'><p>{E(s['advanced'])}</p></div>"
                f"<p><b>If injured.</b> {E(s['injury'])}</p><p><b>Related conditions.</b> {E(', '.join(s['disorders']))}</p>"
                + (f"<p><b>Connected to</b></p><p>{conn}</p>" if conn else "")
                + words_html("structure", s["id"])
                + "<p class='muted'>Anatomy shown is standard neuroanatomy; the sources support the clinical and network statements.</p>"
                + sources(s["cite"]))
        panes.append(f"<div class='pane' data-pane='{s['id']}'{' hidden' if i else ''}><div class='split'>"
                     f"<div>{viewer(figs.view('anat-' + s['id'], v), v.kind, v.caption)}</div><div>{text}</div></div></div>")
    body = f"<div class='anat'><div class='anat-nav'>{''.join(nav)}</div><div>{''.join(panes)}</div></div>"
    return page("Anatomy and pathways", body, levels=True)


def build_lifestyle(figs: Figs) -> str:
    factors = kb.risk_factors()
    rows = "".join(f"<tr><td>{E(f['name'])}</td>" + "".join(
        f"<td><select data-profile='{p}' data-factor='{f['id']}'><option value='managed'{' selected' if p == 'A' else ''}>Managed</option>"
        f"<option value='not'{' selected' if p == 'B' else ''}>Not managed</option><option value='unsure'>Not sure</option></select></td>"
        for p in ("A", "B")) + "</tr>" for f in factors)
    trig = "".join(
        f"<div class='box' data-trigger='{f['id']}'><b>{E(f['name'])}</b><span class='flag'></span><p>"
        + (E(f['seizure_trigger']['text']) if f.get('seizure_trigger') else E(f.get('seizure_note', ''))) + "</p>"
        + (sources(f['seizure_trigger']['cite']) if f.get('seizure_trigger') else "") + "</div>"
        for f in factors if f.get("seizure_trigger") or f.get("seizure_note"))
    longt = "".join(
        f"<details class='q'><summary>{E(f['name'])}</summary><p>{E(f['long_term']['text'])}</p>"
        + (f"<p>INTERSTROKE: odds ratio {E(f['interstroke']['or'])}; population attributable risk {E(f['interstroke']['par'])}.</p>" if f.get('interstroke') else "")
        + f"<p><b>Managed means:</b> {E(f['managed'])}<br><b>What it cannot promise:</b> {E(f['limits'])}</p>"
        + sources(f['long_term']['cite']) + "</details>" for f in factors)
    par = [{"id": f["id"], "name": f["name"], "par": float(re.match(r"[\d.]+", f["interstroke"]["par"]).group())}
           for f in factors if f.get("interstroke")]
    body = f"""
<p class='note'>This is not a personal prediction. It shows what published studies say about each factor at the
population level. Managing a factor can lower future risk; it does not guarantee prevention, eliminate epilepsy, or
reverse brain tissue that has already been lost.</p>
<details class='q' open><summary>Set up the two example profiles</summary><table class='profiles'><tr><th>Factor</th><th>Profile A</th><th>Profile B</th></tr>{rows}</table></details>
<div class='tabs'><button data-tab='short'>Short term: seizure triggers</button><button data-tab='long'>Long term: stroke and brain health</button><button data-tab='traj'>Illustrative trajectories</button></div>
<div class='pane' data-pane='short'><p>For people who already have epilepsy, these can make a seizure more likely in the following hours or days. They are triggers, not causes of epilepsy.</p>{trig}{emergency('seizure')}</div>
<div class='pane' data-pane='long' hidden><p>Long-term associations with stroke, vascular brain injury and dementia, built up over years.</p>
<div id='parchart' data-par='{E(json.dumps(par))}'></div><p class='muted'>Share of stroke in the INTERSTROKE population (32 countries) statistically attributable to each factor. Amber bars: factors marked "not managed" in a profile. Population figures from a case-control study; they do not add up to a personal risk.</p>{sources(['interstroke_2016'])}{longt}</div>
<div class='pane' data-pane='traj' hidden>{badge('Educational simulation, not a model')}<div id='trajchart' data-n='{len(factors)}'></div>
<p class='muted'>Drawn only to show direction: with more factors not managed, vascular and brain health tends to decline faster on average. The curve shapes, spacing and bands are arbitrary, axes have no scale, and no validated model is used. It cannot tell anyone how their own health will change.</p>{sources(['interstroke_2016', 'lancet_commission_2024'], 'Evidence for the direction shown')}</div>
{emergency('stroke')}"""
    return page("Lifestyle and risk", body, lede="Compare two example profiles. Short-term seizure triggers and long-term "
                "brain and vascular health are kept separate because they work on different time scales.")


def build_neurologist() -> str:
    out = []
    for sec in kb.care_sections():
        items = []
        for it in sec["items"]:
            extra = ("<p class='muted'>Where common antiseizure medicines act at a synapse: see the diagram below (after Sills and Rogawski 2020).</p>"
                     "<div class='plot-static' data-fig='fig/synapse.json'></div>" if it.get("scene") == "asm_targets" else "")
            items.append(f"<details class='q'><summary>{E(it['title'])}</summary><p><b>What it is.</b> {E(it['what'])}</p>"
                         f"<p><b>Why it is done.</b> {E(it['why'])}</p><p><b>Who does it.</b> {E(it['who'])}</p>{extra}"
                         f"{sources(it['cite'])}</details>")
        out.append(f"<h2>{E(sec['title'])}</h2>{''.join(items)}")
    return page("What the neurologist does", "".join(out) + emergency("seizure") + emergency("stroke"))


def build_procedures(figs: Figs) -> str:
    procs = kb.procedures()
    groups = kb.procedure_groups()
    nav = "".join(f"<div class='anat-group'><p class='mm-head'>{E(g['title'])}</p><div class='tabs v'>"
                  + "".join(f"<button data-tab='{p['id']}'>{E(p['title'])}</button>" for p in procs if p["group"] == g["id"])
                  + "</div></div>" for g in groups)
    panes = []
    STATES = [("normal", "Normal anatomy"), ("disease", "Disease"), ("after", "After treatment")]
    for i, p in enumerate(procs):
        vs = []
        for k, (st, lbl) in enumerate(STATES):
            v = S.procedure_view(p["scene"], st)
            vs.append(f"<div class='stage' data-stage='{k}'{'' if st == 'disease' else ' hidden'}>"
                      + viewer(figs.view(f"proc-{p['id']}-{st}", v), v.kind, v.caption) + "</div>")
        switch = "<div class='seg'>" + "".join(f"<button data-show-stage='{k}'{' class=on' if st == 'disease' else ''}>{lbl}</button>"
                                                for k, (st, lbl) in enumerate(STATES)) + "</div>"
        ch = "; ".join(f"{k.capitalize()}: {v}" for k, v in p["changed"].items())
        text = (f"<h3>{E(p['title'])}</h3>" + (badge("Emerging evidence") if p.get("status") == "emerging" else "")
                + f"<p><b>The problem.</b> {E(p['pathology'])}</p><p><b>The target.</b> {E(p['target'])}</p>"
                f"<p><b>How it works.</b> {E(p['mechanism'])}</p><p><b>What changes.</b> {E(ch)}</p>"
                f"<p><b>Possible benefits.</b> {E(p['benefits'])}</p><p><b>Important risks and trade-offs.</b> {E(p['risks'])}</p>"
                f"<p><b>Recovery and follow-up.</b> {E(p['recovery'])}</p>{words_html('procedure', p['id'])}{sources(p['cite'])}")
        panes.append(f"<div class='pane' data-pane='{p['id']}'{' hidden' if i else ''}><div class='split'><div>{switch}{''.join(vs)}</div>"
                     f"<div>{text}</div></div></div>")
    body = f"<p class='muted'>For understanding what a procedure changes, not how it is performed.</p><div class='anat'><div class='anat-nav'>{nav}</div><div>{''.join(panes)}</div></div>"
    return page("Surgery and procedures", body)


def build_journeys() -> str:
    procs = {p["id"]: p for p in kb.procedures()}
    out = []
    links_nav = "".join(f"<a href='#journey-{j['id']}'>{E(j['title'])}</a>" for j in kb.journeys())
    out.append(f"<nav class='journey-links' aria-label='Go to a journey'>{links_nav}</nav>")
    for j in kb.journeys():
        steps = []
        for i, s in enumerate(j["steps"], 1):
            nxt = [b for b in (s.get("branch") or ([s["procedure"]] if s.get("procedure") else [])) if b in procs]
            links = (" ".join(f"<a class='pill' href='procedures.html#{b}'>{E(procs[b]['title'])}</a>" for b in nxt))
            steps.append(f"<li><h3>{i}. {E(s['title'])}</h3><p><b>Why.</b> {E(s['why'])}</p><p><b>Who.</b> {E(s['who'])}</p>"
                         f"<p><b>How it shapes what happens next.</b> {E(s['decides'])}</p>"
                         + (f"<p>{links}</p>" if links else "") + sources(s["cite"]) + "</li>")
        out.append(f"<h2 id='journey-{j['id']}'>{E(j['title'])}</h2><ol class='journey'>{''.join(steps)}</ol>")
    return page("Patient journeys", "".join(out) + "<p class='muted'>Typical steps; not every person goes through all of them, and the order can differ.</p>"
                + emergency("stroke") + emergency("seizure"))


def build_evidence() -> str:
    used = kb.citations_in_use()
    rows = []
    for s in kb.evidence().values():
        link = f"https://doi.org/{s['doi']}" if s.get("doi") else s.get("url", "")
        rows.append(f"<tr><td>{E(s['citation'])} <a href='{E(link)}' target='_blank' rel='noopener'>open</a></td>"
                    f"<td>{E(kb.TIER_LABEL.get(s['tier'], ''))}</td><td>{E(kb.STATUS_LABEL.get(s['status'], ''))}</td>"
                    f"<td>{E(s.get('population', ''))}</td><td>{E(s.get('limitations', ''))}</td>"
                    f"<td>{'Yes' if kb.verified(s['id']) else 'Link not yet confirmed'}</td><td>{'Yes' if s['id'] in used else 'No'}</td></tr>")
    body = ("<p>Every medical statement on this site cites one or more of these sources. Each DOI was checked against "
            "Crossref; quoted numbers were checked against the published abstract.</p><input class='filter' placeholder='Search sources'>"
            "<div class='tablewrap'><table class='evidence'><tr><th>Source</th><th>Type</th><th>Status</th><th>Applies to</th>"
            f"<th>Limits</th><th>Checked</th><th>Used</th></tr>{''.join(rows)}</table></div>")
    return page("Evidence library", body)


def build_clinicians() -> str:
    if CLINICIAN_URL:
        cta = (f"<p><a class='card' href='{E(CLINICIAN_URL)}' rel='noopener'><h3>Open Urneuro for Clinicians</h3>"
               "<p>Northwestern NetID sign-in with Duo. Connect to the Northwestern VPN first.</p></a></p>")
    else:
        cta = ("<p class='note'>The clinician app is being set up on a Northwestern-managed server. The sign-in link "
               "will appear here once Northwestern IT has approved it.</p>")
    body = f"""{cta}
<h2 id='access'>How access works</h2>
<ul>
<li><b>Patient data never leaves Northwestern systems.</b> The clinician app runs on a Northwestern-managed server, not on this public site.</li>
<li><b>Northwestern network.</b> Connect to the Northwestern VPN (GlobalProtect) first; other connections are refused.</li>
<li><b>NetID and Duo.</b> Sign in with your Northwestern NetID; Northwestern's sign-in includes Duo two-factor authentication.</li>
<li><b>Authorised users only.</b> Access is limited to the research team listed by the lab, and every sign-in is logged.</li>
</ul>
<p class='muted'>This public site shows only template anatomy and evidence-linked education. It contains no patient data.</p>"""
    return page("Urneuro for Clinicians", body,
                lede="Electrode localisation, cortical thickness and longitudinal analysis for the research team.")


# ---------------------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "site"))
    ap.add_argument("--no-3d", action="store_true", help="skip writing 3D figure files (fast rebuild of text)")
    a = ap.parse_args()
    out = Path(a.out)
    probs = kb.problems()
    if probs:
        raise SystemExit("Content problems, not building:\n" + "\n".join(probs))
    (out / "assets").mkdir(parents=True, exist_ok=True)
    figs = Figs(out, not a.no_3d)
    shutil.copy(CSS, out / "assets" / "site.css")
    shutil.copy(JS, out / "assets" / "site.js")
    import plotly
    shutil.copy(Path(plotly.__file__).parent / "package_data" / "plotly.min.js", out / "assets" / "plotly.min.js")  # same version the figures were made with
    brand = ROOT / "static" / "brand"
    shutil.copy(brand / "urneuro_wordmark.png", out / "assets" / "wordmark.png")
    shutil.copy(brand / "urneuro_favicon_v3.png", out / "assets" / "favicon.png")
    shutil.copy(brand / "hero_fsaverage.png", out / "assets" / "hero.png")
    for f in ("Montserrat-wght.ttf", "OFL-Montserrat.txt"):
        shutil.copy(ROOT / "static" / "fonts" / f, out / "assets" / f)
    figs.plain("synapse", D.synapse_targets())
    pages = {"index.html": build_index(), "clinicians.html": build_clinicians(), "anatomy.html": build_anatomy(figs), "lifestyle.html": build_lifestyle(figs),
             "neurologist.html": build_neurologist(), "procedures.html": build_procedures(figs),
             "journeys.html": build_journeys(), "evidence.html": build_evidence()}
    for c in kb.conditions():
        pages[f"atlas-{c['id']}.html"] = build_atlas(c, figs)
    for name, text in pages.items():
        (out / name).write_text(text)
    (out / "_headers").write_text("/*\n  X-Content-Type-Options: nosniff\n  Referrer-Policy: strict-origin-when-cross-origin\n"
                                  "  X-Frame-Options: DENY\n/fig/*\n  Cache-Control: public, max-age=604800\n")
    (out / "robots.txt").write_text("User-agent: *\nAllow: /\n")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{len(pages)} pages, {figs.n} new 3D files, {size / 1e6:.1f} MB in {out}")


if __name__ == "__main__":
    main()
