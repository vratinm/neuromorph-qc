"""Streamlit helpers shared by the education pages: look, reading level, citations, emergency boxes, 3D views."""
from __future__ import annotations

import html

import streamlit as st

from . import anatomy3d as a3
from . import kb
from . import scenes as S

LEVELS = {"patient": "Patient", "student": "Student", "clinician": "Clinician"}

# Education pages: a lightly tinted warm paper ground and restrained indigo, in both themes (mixed with the theme's
# own text colour, so dark mode stays dark). On the stand-alone education site the sidebar is light too.
_CSS = """
<style>
:root{--edu-indigo:color-mix(in srgb,#3f3d9e 78%,currentColor);--edu-paper:color-mix(in srgb,#c9a86a 6%,transparent);
  --edu-line:color-mix(in srgb,currentColor 12%,transparent)}
.stApp [data-testid="stMain"]{background:var(--edu-paper)}
.stApp h1::before{content:"Urneuro Learn"!important}
.edu-kind{display:inline-block;font-size:11px;font-weight:600;letter-spacing:.1em;text-transform:uppercase;
  border:1px solid var(--edu-line);border-radius:999px;padding:2px 10px;margin:0 6px 6px 0}
.edu-kind.measured{border-color:#2f8f6f;color:#2f8f6f}
.edu-kind.clinician{border-color:#b5651d;color:#b5651d}
.edu-kind.illustrative{color:var(--edu-indigo);border-color:color-mix(in srgb,#3f3d9e 40%,transparent)}
.edu-kind.emerging{border-color:#b5651d;color:#b5651d}
.edu-cite{font-size:12px;opacity:.75}
.edu-cite a{color:var(--edu-indigo)!important}
.edu-emergency{border:1px solid #b3362f;border-left:4px solid #b3362f;border-radius:12px;padding:14px 18px;margin:4px 0 16px}
.edu-emergency b{color:#b3362f}
.edu-step{border:1px solid var(--edu-line);border-radius:12px;padding:12px 16px;margin-bottom:8px}
.edu-step.active{border-color:var(--edu-indigo);box-shadow:inset 3px 0 0 var(--edu-indigo)}
.edu-muted{opacity:.7;font-size:13px}
</style>
"""

_SITE_CSS = """
<style>
[data-testid="stTopNav"]::before{content:"for Patients";color:#fff;opacity:.7;font-size:13px;letter-spacing:.12em;text-transform:uppercase;margin:0 20px 0 -8px;white-space:nowrap}
[data-testid="stSidebar"]{background:#f4efe6!important;color:#1d1c2a!important}
[data-testid="stSidebar"] *{color:#1d1c2a!important}
[data-testid="stSidebarNav"]::after{display:none!important}
[data-testid="stSidebarNav"]::before{content:"Urneuro Learn"!important;padding-top:20px!important;color:#1d1c2a!important}
[data-testid="stSidebarNav"] a[aria-current="page"]{background:rgba(63,61,158,.12)!important}
[data-testid="stSidebarNav"] a:not([aria-current="page"]):hover{background:rgba(63,61,158,.06)!important}
[data-testid="stSidebar"] button[role="radio"]{background:#fffdf8!important;border-color:rgba(29,28,42,.18)!important}
[data-testid="stSidebar"] button[role="radio"][aria-checked="true"]{background:rgba(63,61,158,.14)!important;
  border-color:#3f3d9e!important}
</style>
"""


def style() -> None:
    """Education look plus the shared reading-level control in the sidebar (rendered on every education page so
    the choice persists across pages)."""
    st.html(_CSS)
    if st.session_state.get("edu_site"):
        st.html(_SITE_CSS)


_NO_SIDEBAR = """<style>[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"]{display:none!important}</style>"""


def page(title: str, levels: bool = True, clinician: bool = False) -> str:
    """Start an education page: look, title band, and the reading-level control on the right just under it.
    Patient pages have no sidebar (Streamlit can leave an empty one behind after a clinician page)."""
    style()
    if not clinician:
        st.html(_NO_SIDEBAR)
    st.title(title)
    if levels:
        _, right = st.columns([3, 2])
        with right:
            level_picker(st)
    return level()


def level() -> str:
    return st.session_state.get("edu_level_saved") or "patient"


def level_picker(where=None) -> str:
    """Reading level. The value is copied to a plain session key so it survives pages that do not show the control."""
    where = where or st
    st.session_state.setdefault("edu_level_saved", "patient")
    st.session_state["_edu_level_w"] = st.session_state.get("edu_level_saved", "patient")
    where.segmented_control("Explain for", list(LEVELS), format_func=LEVELS.get, key="_edu_level_w",
                            on_change=lambda: st.session_state.update(edu_level_saved=st.session_state.get("_edu_level_w") or "patient"),
                            help="Patient: plain words. Student: anatomy and physiology terms. Clinician: concise and technical.")
    return level()


def disclaimer() -> None:
    st.caption("For education only. Urneuro Learn does not replace evaluation by a clinician and does not give "
               "individual predictions. The 3D brain is a standard template brain, not yours, unless a page says "
               f"\"Measured for this patient\". Evidence last reviewed {kb.last_reviewed()}.")


def kind_badge(text: str) -> None:
    t = text.lower()
    cls = ("measured" if "measured" in t else "clinician" if "clinician" in t else
           "emerging" if "emerging" in t else "illustrative")
    st.markdown(f"<span class='edu-kind {cls}'>{html.escape(text)}</span>", unsafe_allow_html=True)


def _source_line(eid: str, n: int | None = None) -> str:
    s = kb.evidence().get(eid)
    if not s:
        return f"Unknown source {eid}"
    link = f"https://doi.org/{s['doi']}" if s.get("doi") else s.get("url", "")
    status = kb.STATUS_LABEL.get(s.get("status"), "")
    tier = kb.TIER_LABEL.get(s.get("tier"), "")
    flag = "" if kb.verified(eid) else " · link not yet confirmed"
    num = f"[{n}] " if n is not None else ""
    return (f"{num}{s['citation']} [{'DOI' if s.get('doi') else 'Link'}]({link}). *{tier}; {status}{flag}.* "
            f"Applies to: {s.get('population', '')}. Limits: {s.get('limitations', '')}")


def sources(ids: list[str], label: str = "Sources") -> None:
    """Numbered source list in a collapsed expander; marks emerging evidence."""
    ids = [i for i in (ids or []) if i]
    if not ids:
        return
    emerging = any(kb.evidence().get(i, {}).get("status") != "established" for i in ids)
    title = f"{label} ({len(ids)})" + (" · includes emerging evidence" if emerging else "")
    with st.expander(title):
        for n, i in enumerate(ids, 1):
            st.markdown(_source_line(i, n))


def word_md(w: dict) -> str:
    """One word origin as markdown: its parts with language, root and meaning, the literal sense, then why it fits.
    Eponyms say who the person was."""
    out = f"**{w['term']}**"
    if w.get("parts"):
        bits = []
        for p in w["parts"]:
            gloss = f", \u201c{p['meaning']}\u201d" if p.get("meaning") else ""
            bits.append(f"*{p['part']}* ({p['lang']} *{p['root']}*{gloss})")
        out += ": " + " + ".join(bits)
        if w.get("literal"):
            out += f". Literally \u201c{w['literal']}\u201d"
        out += "."
    nf = w.get("named_for")
    if nf:
        who = nf["who"][0].lower() + nf["who"][1:]
        out += (f"{':' if not w.get('parts') else ''} named after **{nf['person']}** "
                f"({nf['life'].replace('-', '\u2013')}), {who} {nf['what'].strip()}")
    if w.get("why"):
        out += f" {w['why'].strip()}"
    links = " · ".join(f"[{kb.word_source_label(u)}]({u})" for u in [w["url"], *(w.get("extra_urls") or [])])
    return out + f" *Checked against:* {links}"



def word_origins(kind: str, item_id: str) -> None:
    """Collapsed 'Where the words come from' panel for one structure, condition or procedure."""
    ws = kb.words_on(kind, item_id)
    if not ws:
        return
    with st.expander(f"Where the words come from ({len(ws)})", icon=":material/translate:"):
        for w in ws:
            st.markdown(word_md(w))
        st.caption("Word origins from Wiktionary; people from Wikipedia and published histories. "
                   "Word history explains a name; it is not medical evidence.")


def text_block(block: dict, lvl: str | None = None, show_sources: bool = True) -> None:
    lvl = lvl or level()
    txt = block.get(lvl) or block.get("patient") or block.get("advanced") or ""
    if block.get("status") == "emerging":
        kind_badge("Emerging evidence")
    st.markdown(txt)
    if show_sources:
        sources(block.get("cite", []))


def emergency(kind: str) -> None:
    e = kb.emergency(kind)
    if not e:
        return
    items = "".join(f"<li>{html.escape(x)}</li>" for x in e["call_if"])
    todo = "".join(f"<li>{html.escape(x)}</li>" for x in e["do"])
    st.markdown(f"<div class='edu-emergency'><b>{html.escape(e['title'])}: call 911 (or your local emergency number) "
                f"if</b><ul>{items}</ul><b>While waiting</b><ul>{todo}</ul>"
                f"<span class='edu-muted'>{html.escape(e['note'])}</span></div>", unsafe_allow_html=True)
    sources(e.get("cite", []), "Emergency guidance sources")


@st.cache_resource(show_spinner=False)
def _template_ready() -> str | None:
    try:
        a3.find_freesurfer_home()
        return None
    except a3.TemplateMissing as e:
        return str(e)


def template_available() -> bool:
    msg = _template_ready()
    if msg:
        st.warning(msg + " The 3D views need FreeSurfer's template brain; the text and sources still work.")
    return msg is None


def show_view(v: S.View, key: str, height: int = 520) -> None:
    """Draw a View: badge with what kind of picture it is, the figure (with stage control), and its caption."""
    if not template_available():
        return
    kind_badge(v.kind)
    stage = 0
    if v.stages and not v.animated and len(v.stages) > 1:
        labels = [s[0] for s in v.stages]
        pick = st.segmented_control("Show", labels, default=labels[0], key=f"stage_{key}") or labels[0]
        stage = labels.index(pick)
    with st.spinner("Drawing the brain…"):
        fig = S.figure_for(v, height=height, stage=stage)
    st.plotly_chart(fig, width="stretch", key=f"fig_{key}", config={"displaylogo": False})
    st.caption(v.caption + (" Press Play, or drag the slider, to step through." if v.animated else ""))
