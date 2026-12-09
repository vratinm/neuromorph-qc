"""Shared Streamlit helpers (interface layer only; no scientific computation here)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from . import discovery
from .config import PROJECT_ROOT, load_config, output_dir

DEMO_CONFIG = PROJECT_ROOT / "demo_data" / "config.demo.yaml"


NAVY, GREEN = "#4e2a84", "#2d6a4f"   # Northwestern purple is the one accent; green only marks right-hemisphere data and passed checks
PURPLE = NAVY

# Precision-instrument style (2026-12-06, after an unslop review): a surgical-planning workstation, on white report
# paper (light theme) or a graphite viewer (dark theme). Text is the theme's one text colour (black on light);
# hierarchy comes from size and from IBM Plex Mono, which carries every measured value, unit and short marker. Navy is the single accent. Square-ish corners on a 4px grid (controls 8, cards 12), hairline
# rules, no blur, no glow. Signature: a millimetre tick ruler under each page title. Credit for the review method:
# unslop by Damir Sokolovsky (@heydamir), CC BY 4.0.
_CSS = """
<style>
/* Every colour below is derived from the theme's own text colour (currentColor), so one stylesheet serves the light
   and the dark theme (.streamlit/config.toml). The one accent is Northwestern purple (#4E2A84), mixed with the text
   colour so it is a deep purple on white and a lifted lavender on graphite. Labels are plain sentence case. */
:root{--ink:currentColor;--line:color-mix(in srgb,currentColor 9%,transparent);
  --line-2:color-mix(in srgb,currentColor 14%,transparent);--soft:color-mix(in srgb,currentColor 4%,transparent);
  --raised:color-mix(in srgb,currentColor 8%,transparent);--accent:color-mix(in srgb,#6a4c9c 80%,currentColor);
  --accent-soft:color-mix(in srgb,#6a4c9c 9%,transparent);--accent-line:color-mix(in srgb,#6a4c9c 35%,transparent);
  --navy:var(--accent);--navy-2:color-mix(in srgb,#6a4c9c 55%,currentColor);--green:#4f8a6c;
  --mono:'IBM Plex Mono',ui-monospace,SFMono-Regular,Menlo,monospace;--ease:cubic-bezier(.22,1,.36,1)}
.stApp{font-variant-numeric:tabular-nums}
/* page rhythm: no dead band above the title */
.stApp [data-testid="stMainBlockContainer"]{padding-top:64px!important;padding-bottom:96px!important}
/* text keeps the main text colour; captions are smaller, not fainter */
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] *{color:inherit!important;opacity:1!important;
  font-weight:400;font-size:13px;line-height:20px}
.stApp [data-testid="stTooltipIcon"] svg, .stApp [data-testid="stTooltipHoverTarget"] svg{color:inherit!important;stroke:currentColor}
.stApp input::placeholder, .stApp textarea::placeholder{color:inherit;opacity:.45}
/* field labels: mono, sentence case, never cut off */
.stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stWidgetLabel"] p{color:inherit!important;opacity:1!important;
  font-family:inherit!important;font-size:13px!important;font-weight:500!important;letter-spacing:0;text-transform:none;
  white-space:normal!important;overflow:visible!important}
/* tabs: plain text, the selected one underlined */
.stApp [data-baseweb="tab"] p{color:inherit!important;font-size:14px;font-weight:400;letter-spacing:0;text-transform:none}
.stApp [data-baseweb="tab"][aria-selected="true"] p{font-weight:500}
.stApp [data-baseweb="tab-highlight"]{background:currentColor!important;height:1px!important}
.stApp [data-baseweb="tab-border"]{background:var(--line)!important;height:1px!important}
/* metrics read like an instrument: mono label in sentence case, mono figure */
.stApp [data-testid="stMetricLabel"]{min-height:32px;align-items:flex-start}   /* two-line labels keep figures level */
.stApp [data-testid="stMetricLabel"] p{font-family:inherit;font-size:13px!important;font-weight:500;letter-spacing:0;text-transform:none;
  white-space:normal!important;overflow:visible!important}
.stApp [data-testid="stMetricLabel"] > div{overflow:visible!important}
.stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricValue"] *{font-family:var(--mono)!important;font-weight:400!important;
  font-size:30px!important;letter-spacing:-.01em;line-height:1.15}
/* switches and checkboxes keep normal text beside the control */
.stApp [data-testid="stCheckbox"] [data-testid="stWidgetLabel"], .stApp [data-testid="stCheckbox"] [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stToggle"] [data-testid="stWidgetLabel"], .stApp [data-testid="stToggle"] [data-testid="stWidgetLabel"] p{
  font-family:inherit!important;font-size:14px!important;font-weight:400!important;letter-spacing:0;text-transform:none}
.stApp [data-testid="stMultiSelectTagsContainer"] > span > span{background:var(--soft)!important;border:1px solid var(--line-2);color:inherit!important;
  border-radius:6px!important}
.stApp [data-testid="stMultiSelectTagsContainer"] > span > span *{color:inherit!important;fill:currentColor!important}
/* chip labels: Streamlit paints them white for its filled chips; ours are a soft tint, so they take the text colour */
.stApp [data-testid="stMultiSelectTagsContainer"] span{color:inherit!important}
/* page title, then the signature millimetre ruler: a minor tick every 8px, a major tick every 40px */
.stApp h1{font-weight:400!important;letter-spacing:-.025em;font-size:44px!important;line-height:1.1!important;padding-bottom:0!important}
.stApp h1::after{content:"";display:block;height:12px;margin-top:20px;margin-bottom:16px;border-bottom:1px solid var(--line-2);
  background-image:repeating-linear-gradient(90deg,currentColor 0 1px,transparent 1px 40px),
    repeating-linear-gradient(90deg,color-mix(in srgb,currentColor 35%,transparent) 0 1px,transparent 1px 8px);
  background-size:100% 10px,100% 5px;background-position:left bottom,left bottom;background-repeat:no-repeat}
/* section heads: plain sentence case over a hairline, the accent as a short rule */
.stApp h2, .stApp h3{font-size:19px!important;font-weight:500!important;letter-spacing:-.01em;text-transform:none;
  border-top:1px solid var(--line);padding-top:20px!important;margin-top:24px;position:relative}
.stApp h2::before, .stApp h3::before{content:"";position:absolute;top:-1px;left:0;width:32px;height:2px;background:var(--accent)}
.stApp h4, .stApp h5, .stApp h6{font-size:16px!important;font-weight:500!important;letter-spacing:-.01em}
/* header: the page colour with a hairline, no blur */
.stApp [data-testid="stHeader"]{backdrop-filter:none!important;-webkit-backdrop-filter:none!important;border-bottom:1px solid var(--line)}
/* sidebar: wordmark under the mark; grouped pages; the current page is a quiet surface step */
[data-testid="stSidebarNav"]::before{content:"Urneuro";display:block;font-weight:400;font-size:22px;letter-spacing:-.02em;
  color:inherit;padding:0 12px 16px}
[data-testid="stSidebarNav"] header, [data-testid="stNavSectionHeader"]{font-family:inherit!important;font-size:12px!important;
  font-weight:600!important;letter-spacing:0;text-transform:none;color:inherit!important;opacity:.6;margin:16px 0 4px;padding-left:12px}
[data-testid="stNavSectionHeader"] *{color:inherit!important}
[data-testid="stSidebarNav"] a{border-radius:8px;border:1px solid transparent;min-height:32px;
  transition:background-color 150ms var(--ease),border-color 150ms var(--ease)}
[data-testid="stSidebarNav"] a span{color:inherit!important;font-weight:400;font-size:14px;letter-spacing:0}
[data-testid="stSidebarNav"] a[aria-current="page"]{background:var(--accent-soft)!important;border-color:var(--accent-line);
  box-shadow:inset 3px 0 0 var(--accent)}
[data-testid="stSidebarNav"] a[aria-current="page"] span{font-weight:500}
[data-testid="stSidebarNav"] a:not([aria-current="page"]):hover{background:var(--soft)}
/* buttons: hairline secondary; primary has a full-strength outline and medium weight; hover is a surface step */
.stApp [data-testid^="stBaseButton"]{border:1px solid var(--line-2)!important;background:transparent!important;color:inherit!important;
  font-weight:400;letter-spacing:0;box-shadow:none!important;border-radius:8px!important;
  transition:background-color 150ms var(--ease),border-color 150ms var(--ease),transform 120ms var(--ease)}
.stApp [data-testid^="stBaseButton"] p{color:inherit!important}
.stApp [data-testid^="stBaseButton"]:hover{background:var(--soft)!important;border-color:currentColor!important}
.stApp [data-testid^="stBaseButton"]:active{transform:scale(.98)}
.stApp [data-testid^="stBaseButton"]:disabled{opacity:.38;cursor:not-allowed;border-style:dashed!important}
.stApp [data-testid^="stBaseButton"]:disabled:hover{background:transparent!important;border-color:var(--line-2)!important}
.stApp [data-testid^="stBaseButton"]:disabled:active{transform:none}
.stApp [data-testid^="stBaseButton"]:focus-visible{outline:2px solid var(--navy);outline-offset:2px}
.stApp [data-testid="stBaseButton-primary"]{border-color:var(--accent)!important;box-shadow:inset 0 0 0 1px var(--accent)!important}
.stApp [data-testid="stBaseButton-primary"] p{font-weight:500}
.stApp [data-testid="stPageLink"] a{border-radius:8px}
/* panels: hairlines, cards 12, expanders 10, no fill, no shadow */
.stApp [data-testid="stExpander"] details{border:1px solid var(--line-2);border-radius:10px}
.stApp [data-testid="stExpander"] summary p{font-weight:400;letter-spacing:0}
.stApp [data-testid="stVerticalBlockBorderWrapper"]{box-shadow:none;border-radius:12px}
.stApp [data-testid="stAlertContainer"]{background:transparent!important;border:1px solid var(--line-2);border-left:2px solid currentColor;
  border-radius:8px}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) p{font-weight:500}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]){border-left-color:var(--navy)}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]){border-left-color:var(--green)}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]){border-left-color:var(--navy-2)}
.stApp [data-testid="stAlertContainer"] svg{fill:currentColor!important;color:inherit!important}
.stApp code{font-family:var(--mono)}
/* small mono markers used by pages (step numbers, card status) */
.stApp .mk{font-size:13px;font-weight:600;color:var(--accent)}
.stApp .ttl{display:block;font-size:22px;font-weight:400;letter-spacing:-.015em;line-height:1.25;margin-top:4px}
.stApp .val{font-family:var(--mono)}
/* guided tour: a quiet reference panel, not the loudest thing on the page */
.stApp [class*="st-key-guide_"]{background:var(--accent-soft);border:1px solid var(--accent-line);border-radius:12px;padding:20px 24px;gap:8px}
.stApp [class*="st-key-guide_"] a, .stApp [class*="st-key-guide_"] a span{color:inherit!important;text-decoration:underline;
  text-underline-offset:2px}
.stApp [class*="st-key-guide_"] [data-testid="stPageLink"] a{border:1px solid var(--line-2);text-decoration:none}
.stApp [class*="st-key-guide_"] span.guide-badge{font-size:13px;font-weight:600;color:var(--accent);margin-right:12px}
.stApp [class*="st-key-guide_"] span.guide-title{font-weight:400;font-size:18px;letter-spacing:-.015em}
@media (prefers-reduced-motion:reduce){.stApp *{transition:none!important}}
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
    with st.container(key=f"guide_{page}"):   # the key gives the panel a CSS class: styled purple in _CSS
        st.markdown(f"<span class='guide-badge'>Step {step} of {len(TOUR)}</span> "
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
            st.markdown("**Watch:** " + ", ".join(f"[{t}]({u})" for t, u in vids))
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
    out = Path(output_dir(c, create=False))
    st.sidebar.caption(f"Outputs: {_short_path(out)}", help=f"Full path: {out}")
    st.sidebar.caption("All processing is local. No uploads, no external APIs, no telemetry.")


def _short_path(p: Path) -> str:
    """Path for display: relative to the project when inside it, else only its last two parts (no home folder on
    screen during a presentation; the full path is in the tooltip)."""
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT.resolve())) + "/"
    except ValueError:
        return "…/" + "/".join(p.parts[-2:]) + "/"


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
    """Download button; with the Guided tour on, hovering it explains what the file is for (output_help.py)."""
    from .output_help import help_for
    if path.exists():
        tip = help_for(path) if st.session_state.get("show_guide", True) else None
        st.download_button(label or f"Download {path.name}", path.read_bytes(), file_name=path.name,
                           key=key or f"dl_{path}", help=tip)


def df(data: pd.DataFrame, **kw) -> None:
    st.dataframe(data, width="stretch", hide_index=True, **kw)
