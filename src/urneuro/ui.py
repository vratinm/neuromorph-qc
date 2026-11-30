"""Shared Streamlit helpers (interface layer only; no scientific computation here)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from . import discovery
from .config import PROJECT_ROOT, load_config, output_dir

DEMO_CONFIG = PROJECT_ROOT / "demo_data" / "config.demo.yaml"


NAVY, GREEN = "#1e3a5f", "#2d6a4f"   # the only two accent colours (see .streamlit/config.toml)

# Battleplan style (~/Documents/Research Weekly Battleplan/battleplan-style-guide.md): text is black only, hierarchy
# comes from weight and size; section headings are small letter-spaced capitals; panels are white with 2px borders.
_CSS = """
<style>
:root{--ink:#0b0d10;--navy:#1e3a5f;--green:#2d6a4f;--navy-2:#8aa3c4;--line:#e6e8ec;--line-2:#d5d9df}
/* no grey text anywhere */
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] *{color:var(--ink)!important;opacity:1!important;font-weight:300}
.stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stWidgetLabel"] p{color:var(--ink)!important;opacity:1!important;font-weight:500}
.stApp [data-testid="stTooltipIcon"] svg, .stApp [data-testid="stTooltipHoverTarget"] svg{color:var(--ink)!important;stroke:var(--ink)}
.stApp [data-baseweb="tab"] p{color:var(--ink)!important;font-weight:300}
.stApp [data-baseweb="tab"][aria-selected="true"] p{font-weight:600}
.stApp [data-testid="stMarkdownContainer"] small{color:var(--ink)}
.stApp input::placeholder, .stApp textarea::placeholder{color:var(--ink);opacity:.45}
/* headings: page title like the wordmark; sections as small capitals over a hairline */
.stApp h1{font-weight:300!important;letter-spacing:.12em;text-transform:uppercase;font-size:1.75rem!important}
.stApp h2, .stApp h3{font-size:.8rem!important;font-weight:600!important;letter-spacing:.14em;text-transform:uppercase;
  border-top:1px solid var(--line);padding-top:1.1rem!important;margin-top:.9rem}
.stApp h4, .stApp h5, .stApp h6{font-size:.9rem!important;font-weight:600!important}
/* sidebar: wordmark above the page list; the current page is a filled navy pill */
[data-testid="stSidebarNav"]::before{content:"Urneuro";display:block;text-align:center;font-weight:300;font-size:24px;
  letter-spacing:.16em;text-transform:uppercase;color:var(--ink);padding:.2rem 0 1rem}
[data-testid="stSidebarNav"] a{border-radius:6px}
[data-testid="stSidebarNav"] a span{color:var(--ink)!important;font-weight:400}
[data-testid="stSidebarNav"] a[aria-current="page"]{background:var(--navy)!important}
[data-testid="stSidebarNav"] a[aria-current="page"] span{color:#ffffff!important;font-weight:500}
[data-testid="stSidebarNav"] a:not([aria-current="page"]):hover{background:#edf1f6}
/* panels: white, 2px light border, no fill, no shadow */
.stApp [data-testid="stExpander"] details{border:2px solid var(--line-2);border-radius:10px}
.stApp [data-testid="stExpander"] summary p{font-weight:500}
.stApp [data-testid="stAlertContainer"]{background:#ffffff!important;border:2px solid var(--line-2);border-radius:10px;color:var(--ink)}
.stApp [data-testid="stAlertContainer"] *{color:var(--ink)!important}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]){border-color:var(--navy);border-left-width:6px}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) p{font-weight:500}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]){border-color:var(--navy-2);border-left-width:6px}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]){border-color:var(--green);border-left-width:6px}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]){border-left-width:6px}
.stApp [data-testid="stAlertContainer"] svg{fill:var(--ink)!important;color:var(--ink)!important}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) svg{fill:var(--navy)!important;color:var(--navy)!important}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) svg{fill:var(--green)!important;color:var(--green)!important}
.stApp [data-testid="stVerticalBlockBorderWrapper"]{box-shadow:none}
/* guided tour: the one all-green element, so it is never mistaken for the page itself */
.stApp [class*="st-key-guide_"]{background:#eaf3ee;border:2px solid var(--green);border-radius:10px;padding:16px 18px;gap:.6rem}
.stApp [class*="st-key-guide_"] p, .stApp [class*="st-key-guide_"] li, .stApp [class*="st-key-guide_"] strong,
.stApp [class*="st-key-guide_"] span, .stApp [class*="st-key-guide_"] code{color:#1f4d39!important}
.stApp [class*="st-key-guide_"] code{background:#d7e9df}
.stApp [class*="st-key-guide_"] a, .stApp [class*="st-key-guide_"] a span{color:var(--green)!important;font-weight:500}
.stApp [class*="st-key-guide_"] [data-testid="stExpander"] details{border:1.5px solid #93bfa8;background:#f6faf7}
.stApp [class*="st-key-guide_"] [data-testid="stExpander"] summary svg{color:var(--green)!important;fill:var(--green)!important}
.stApp [class*="st-key-guide_"] [data-testid="stPageLink"] a{border:1.5px solid #93bfa8;background:#f6faf7;border-radius:6px}
.stApp [class*="st-key-guide_"] [data-testid="stPageLink"] svg{color:var(--green)!important;fill:var(--green)!important}
.stApp [class*="st-key-guide_"] span.guide-badge{display:inline-block;background:var(--green);color:#ffffff!important;
  padding:2px 10px;border-radius:6px;font-size:.75rem;font-weight:600;letter-spacing:.12em;text-transform:uppercase;
  margin-right:8px;vertical-align:2px}
.stApp [class*="st-key-guide_"] span.guide-title{font-weight:600;font-size:1.05rem}
/* the sidebar switch that controls the tour carries the same green */
.st-key-show_guide{background:#eaf3ee;border:1.5px solid var(--green);border-radius:8px;padding:6px 10px}
.st-key-show_guide p{color:#1f4d39!important;font-weight:600!important}
.st-key-show_guide input:checked + div, .st-key-show_guide [role="checkbox"][aria-checked="true"]{background:var(--green)!important}
</style>
"""


def style() -> None:
    """Apply the shared look (theme colours and fonts are in .streamlit/config.toml)."""
    st.html(_CSS)


def guide(page: str) -> None:
    """Guided-tour panel for one page (text in guide.py); shown when the sidebar's Guided tour switch is on."""
    from .guide import AFTER_TOUR, GUIDE, TOUR
    g = GUIDE.get(page)
    if not g or not st.session_state.get("show_guide", True):
        return
    step = TOUR.index(page) + 1
    with st.container(key=f"guide_{page}"):   # the key gives the panel a CSS class: styled green in _CSS
        st.markdown(f"<span class='guide-badge'>Guided tour · step {step} of {len(TOUR)}</span> "
                    f"<span class='guide-title'>{g['title']}</span>", unsafe_allow_html=True)
        st.markdown(g["what"])
        st.markdown("**Try this**\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(g["try"], 1)))
        if g.get("careful"):
            st.markdown(f"**Careful:** {g['careful']}")
        with st.expander("What each part of this page shows"):
            st.markdown("\n".join(f"- **{n}**: {d}" for n, d in g["parts"]))
        with st.expander("How to read the results"):
            st.markdown("\n".join(f"- `{n}`: {d}" if " " not in n or "," in n else f"- **{n}**: {d}"
                                  for n, d in g["read"]))
        with st.expander("Concepts"):
            st.markdown("\n\n".join(f"**{n}.** {t}" for n, t in g["concepts"]))
        with st.expander("When not to trust the output"):
            st.markdown("\n".join(f"- {t}" for t in g["distrust"]))
        with st.expander("Where this lives in the code"):
            st.markdown("\n".join(f"- `{p}`: {d}" for p, d in g["code"]))
        with st.expander(f"Check yourself ({len(g['checks'])} questions)"):
            st.markdown("\n".join(f"{i}. {q}" for i, (q, _) in enumerate(g["checks"], 1)))
            if st.toggle("Show answers", key=f"guide_answers_{page}"):
                st.markdown("\n".join(f"{i}. {a}" for i, (_, a) in enumerate(g["checks"], 1)))
        vids = list(g["videos"]) + (AFTER_TOUR[1] if step == len(TOUR) else [])
        if vids:
            st.markdown("**Watch:** " + " · ".join(f"[{t}]({u})" for t, u in vids))
        if step == len(TOUR):
            st.markdown(f"**End of the tour.** {AFTER_TOUR[0]}")
        prev_, next_ = st.columns(2)
        if step > 1:
            p = TOUR[step - 2]
            prev_.page_link(f"pages/{p}.py", label=f"Previous: {GUIDE[p]['title']}", icon=":material/arrow_back:")
        if step < len(TOUR):
            n = TOUR[step]
            next_.page_link(f"pages/{n}.py", label=f"Next: {GUIDE[n]['title']}", icon=":material/arrow_forward:")


def config_choice() -> str | None:
    env = os.environ.get("URNEURO_CONFIG") or os.environ.get("NEUROMORPH_CONFIG")   # old name still accepted
    opts = {"Site configuration (config.yaml + config.local.yaml)": None}
    if DEMO_CONFIG.exists():
        opts["SYNTHETIC demo data"] = str(DEMO_CONFIG)
    if env and env not in opts.values():
        opts[f"$URNEURO_CONFIG ({Path(env).name})"] = env
    labels = list(opts)
    default = labels.index(next(k for k, v in opts.items() if v == env)) if env in opts.values() else 0
    choice = st.sidebar.selectbox("Data source", labels, index=default, key="config_label")
    return opts[choice]


@st.cache_resource(show_spinner=False)
def _cfg(path: str | None) -> dict:
    """Site config (config.yaml + config.local.yaml) when ``path`` is None, else config.yaml + ``path`` only."""
    if path is None:
        os.environ.pop("URNEURO_CONFIG", None)   # the sidebar choice overrides the launch environment
        os.environ.pop("NEUROMORPH_CONFIG", None)
        return load_config(None, local=True)
    return load_config(path, local=False)


def cfg() -> dict:
    path = st.session_state.get("config_path")
    return _cfg(path)


@st.cache_data(show_spinner="Discovering subjects…", ttl=600)
def _registry(path: str | None, nonce: int) -> list:
    return discovery.discover(_cfg(path))


def registry() -> list:
    return _registry(st.session_state.get("config_path"), st.session_state.get("registry_nonce", 0))


def refresh_registry() -> None:
    st.session_state["registry_nonce"] = st.session_state.get("registry_nonce", 0) + 1


def sidebar() -> None:
    st.session_state.setdefault("show_guide", True)
    st.sidebar.toggle("Guided tour", key="show_guide",
                      help="Adds a panel to the top of each page: what it shows, what to try, the concept behind it.")
    st.session_state["config_path"] = config_choice()
    c = cfg()
    if c.get("_synthetic_demo"):
        st.sidebar.warning("SYNTHETIC demonstration data. Not patient data.")
    st.sidebar.text_input("Reviewer (for manual QC records)", key="reviewer",
                          help="Required for any manual decision. Stored locally in review_state/.")
    recs = registry()
    names = [r.subject for r in recs]
    if names:
        cur = st.session_state.get("subject")
        st.sidebar.selectbox("Subject", names, index=names.index(cur) if cur in names else 0, key="subject")
    if st.sidebar.button("Re-scan subjects"):
        refresh_registry()
        st.rerun()
    st.sidebar.caption(f"Outputs: {output_dir(c, create=False)}")
    st.sidebar.caption("All processing is local. No uploads, no external APIs, no telemetry.")


def current_record():
    recs = registry()
    name = st.session_state.get("subject")
    for r in recs:
        if r.subject == name:
            return r
    return recs[0] if recs else None


def need(condition: bool, message: str) -> bool:
    """Show why a feature is unavailable; return True if it is available."""
    if not condition:
        st.info(message)
    return condition


def download_file(path: Path, label: str | None = None, key: str | None = None) -> None:
    if path.exists():
        st.download_button(label or f"Download {path.name}", path.read_bytes(), file_name=path.name,
                           key=key or f"dl_{path}")


def df(data: pd.DataFrame, **kw) -> None:
    st.dataframe(data, width="stretch", hide_index=True, **kw)
