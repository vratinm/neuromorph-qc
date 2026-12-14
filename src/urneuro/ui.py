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

# Clinical lab-site style (2026-12-13, replacing the 2026-12-06 precision-instrument look at the user's request,
# modelled on a Feinberg lab website, then made sober): a black sidebar with the Northwestern Medicine logo, black page
# banners over a grey template brain, near-black semibold headings, small uppercase labels, pill-shaped buttons.
# Northwestern purple is the one accent (buttons, tabs, links); green only marks right-hemisphere data and passed checks. No blur, no glow.
_CSS = """
<style>
/* Colours are derived from the theme's own text colour (currentColor), so one stylesheet serves the light and the dark
   theme (.streamlit/config.toml). --h mixes a saturated purple with the text colour: deep Northwestern purple on white,
   a light lavender on graphite. */
:root{--ink:currentColor;--line:color-mix(in srgb,currentColor 10%,transparent);
  --line-2:color-mix(in srgb,currentColor 16%,transparent);--soft:color-mix(in srgb,currentColor 4%,transparent);
  --raised:color-mix(in srgb,currentColor 8%,transparent);--h:currentColor;
  --accent:color-mix(in srgb,#7d4fc0 62%,currentColor);--accent-soft:color-mix(in srgb,#7d4fc0 8%,transparent);
  --accent-line:color-mix(in srgb,#7d4fc0 30%,transparent);--navy:var(--accent);--navy-2:var(--accent);--green:#4f8a6c;
  --band:#0b0b0c;--mono:'IBM Plex Mono',ui-monospace,SFMono-Regular,Menlo,monospace;--ease:cubic-bezier(.22,1,.36,1)}
.stApp{font-variant-numeric:tabular-nums}
.stApp [data-testid="stMainBlockContainer"]{padding-top:88px!important;padding-bottom:96px!important}
.stApp p, .stApp li{line-height:1.65}
/* captions are smaller, not fainter */
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] *{color:inherit!important;opacity:1!important;
  font-weight:400;font-size:13px;line-height:20px}
.stApp [data-testid="stTooltipIcon"] svg, .stApp [data-testid="stTooltipHoverTarget"] svg{color:inherit!important;stroke:currentColor}
.stApp input::placeholder, .stApp textarea::placeholder{color:inherit;opacity:.45}
/* field labels: semibold sentence case, never cut off */
.stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stWidgetLabel"] p{color:inherit!important;opacity:1!important;
  font-family:inherit!important;font-size:13px!important;font-weight:600!important;letter-spacing:0;text-transform:none;
  white-space:normal!important;overflow:visible!important}
/* tabs: the selected one bold purple on a 3px purple underline */
.stApp [data-baseweb="tab"] p{color:inherit!important;font-size:14px;font-weight:500;letter-spacing:0;text-transform:none}
.stApp [data-baseweb="tab"][aria-selected="true"] p{font-weight:600;color:var(--accent)!important}
.stApp [data-baseweb="tab-highlight"]{background:var(--accent)!important;height:2px!important}
.stApp [data-baseweb="tab-border"]{background:var(--line)!important;height:1px!important}
/* metrics: small uppercase spaced label, bold figure */
.stApp [data-testid="stMetricLabel"]{min-height:32px;align-items:flex-start}   /* two-line labels keep figures level */
.stApp [data-testid="stMetricLabel"] p{font-family:inherit;font-size:11px!important;font-weight:600;letter-spacing:.08em;
  text-transform:uppercase;white-space:normal!important;overflow:visible!important;line-height:1.45;opacity:.72;
  word-break:normal!important;overflow-wrap:normal!important;hyphens:none}
.stApp [data-testid="stMetricLabel"] > div{overflow:visible!important}
.stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricValue"] *{font-family:inherit!important;font-weight:500!important;
  font-size:30px!important;letter-spacing:-.01em;line-height:1.15}
/* switches and checkboxes keep normal text beside the control */
.stApp [data-testid="stCheckbox"] [data-testid="stWidgetLabel"], .stApp [data-testid="stCheckbox"] [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stToggle"] [data-testid="stWidgetLabel"], .stApp [data-testid="stToggle"] [data-testid="stWidgetLabel"] p{
  font-family:inherit!important;font-size:14px!important;font-weight:400!important;letter-spacing:0;text-transform:none}
.stApp [data-testid="stMultiSelectTagsContainer"] > span > span{background:var(--accent-soft)!important;border:1px solid var(--accent-line);
  color:inherit!important;border-radius:999px!important}
.stApp [data-testid="stMultiSelectTagsContainer"] > span > span *{color:inherit!important;fill:currentColor!important}
.stApp [data-testid="stMultiSelectTagsContainer"] span{color:inherit!important}
/* page header: every page title sits in a black banner over a grey public template brain (fsaverage5, rendered by
   scripts/render_header_brain.py; no patient data), with a small uppercase label above it */
.stApp [data-testid="stElementContainer"]:has(> [data-testid="stHeading"] h1),
.stApp [data-testid="stElementContainer"]:has(h1){position:relative;border-radius:20px;overflow:hidden;min-height:220px;
  display:flex;align-items:flex-end;padding:0 40px 36px;margin-bottom:8px;
  background:linear-gradient(90deg,rgba(11,11,12,.97) 0%,rgba(11,11,12,.85) 38%,rgba(11,11,12,.15) 100%),
    url("app/static/brand/hero_fsaverage.png") right center/cover no-repeat,#0b0b0c;
  border:1px solid rgba(255,255,255,.06)}
.stApp h1{font-weight:600!important;letter-spacing:-.02em;font-size:42px!important;line-height:1.1!important;padding:0!important;
  color:#fff!important}
.stApp h1::before{content:"Urneuro";display:block;font-size:11px;font-weight:700;letter-spacing:.24em;text-transform:uppercase;
  color:#fff;opacity:.55;margin-bottom:12px}
.stApp h1 a, .stApp h1 [data-testid="stHeaderActionElements"]{display:none!important}
/* key-figure rows become a black band with white figures */
.stApp [data-testid="stHorizontalBlock"]:has(> div [data-testid="stMetric"]){background:#0b0b0c;border:1px solid rgba(255,255,255,.06);border-radius:16px;
  padding:24px 28px}
.stApp [data-testid="stHorizontalBlock"]:has(> div [data-testid="stMetric"]) [data-testid="stMetricLabel"] p{color:#fff!important;opacity:.7}
.stApp [data-testid="stHorizontalBlock"]:has(> div [data-testid="stMetric"]) [data-testid="stMetricValue"] *{color:#fff!important}
.stApp [data-testid="stHorizontalBlock"]:has(> div [data-testid="stMetric"]) [data-testid="stMetricDelta"] *{color:#fff!important}
/* section heads: semibold, over a hairline */
.stApp h2, .stApp h3{font-size:21px!important;font-weight:600!important;letter-spacing:-.01em;text-transform:none;
  border-top:1px solid var(--line);padding-top:24px!important;margin-top:24px}
/* small heads: uppercase, widely spaced, like a lab site's eyebrow labels */
.stApp h4, .stApp h5, .stApp h6{font-size:12px!important;font-weight:600!important;letter-spacing:.12em;text-transform:uppercase}
/* top bar (navigation sits here, position="top"): a black band like a lab site's header. Urneuro wordmark on the
   left, the two audience menus in white spaced capitals, the Northwestern Medicine logo on the right (local file,
   not in git). The sidebar, when a clinician page shows it, is the same black, so the two read as one frame. */
.stApp [data-testid="stHeader"]{backdrop-filter:none!important;-webkit-backdrop-filter:none!important;background:#0b0b0c!important;
  border-bottom:1px solid rgba(255,255,255,.08);height:64px}
.stApp [data-testid="stHeader"] [data-testid="stToolbar"]{height:64px;align-items:center}
.stApp [data-testid="stTopNav"]{align-items:center;gap:8px}
/* the logo (st.logo: brain mark + "urneuro" wordmark) sits at the left of the bar */
.stApp img.stLogo, img.stLogo{height:44px!important;max-height:44px!important;width:auto!important;max-width:none!important}
.stApp [data-testid="stTopNav"]{margin-left:20px}
.stApp [data-testid="stTopNavSection"], .stApp [data-testid="stTopNavLink"]{color:#fff!important;background:transparent!important;
  border-radius:999px;padding:6px 14px}
.stApp [data-testid="stTopNavSection"] *, .stApp [data-testid="stTopNavLink"] *{color:#fff!important}
/* labels only: the arrow is an icon-font ligature, which capitals would break */
.stApp [data-testid="stTopNavSection"] > span, .stApp [data-testid="stTopNavLink"] > span{font-size:13px!important;
  font-weight:500!important;letter-spacing:.12em;text-transform:uppercase}
.stApp [data-testid="stTopNavSection"]:hover, .stApp [data-testid="stTopNavLink"]:hover{background:rgba(255,255,255,.08)!important}
.stApp [data-testid="stToolbarActions"]::before{content:"";display:inline-block;width:150px;height:28px;margin-right:16px;
  background:url("app/static/brand/nm_logo_white.svg") right center/contain no-repeat;vertical-align:middle}
.stApp [data-testid="stMainMenuButton"] svg{color:#fff!important;fill:#fff!important}
.stApp [data-testid="stHeader"] [data-testid="stLogo"]{filter:none}
/* sidebar: the black band. Northwestern Medicine logo (static/brand, local only, not in git), white wordmark,
   uppercase section names, the current page a lighter step */
[data-testid="stSidebar"]{color:#fff}
[data-testid="stSidebarNav"]{position:relative}
[data-testid="stSidebarNav"]::before{content:"Urneuro";display:block;font-weight:600;font-size:24px;letter-spacing:-.015em;line-height:1.1;
  color:#fff;padding:52px 12px 8px}
[data-testid="stSidebarNav"]::after{content:"";position:absolute;top:4px;left:12px;width:176px;height:33px;
  background:url("app/static/brand/nm_logo_white.svg") left center/contain no-repeat}
[data-testid="stSidebarNav"] header, [data-testid="stNavSectionHeader"]{font-family:inherit!important;font-size:10.5px!important;
  font-weight:600!important;letter-spacing:.14em;text-transform:uppercase;color:#fff!important;opacity:.5;margin:20px 0 6px;padding-left:12px}
[data-testid="stNavSectionHeader"] *{color:#fff!important}
[data-testid="stSidebarNav"] a{border-radius:999px;min-height:34px;transition:background-color 150ms var(--ease)}
[data-testid="stSidebarNav"] a span{color:#fff!important;font-weight:400;font-size:14px;letter-spacing:0}
[data-testid="stSidebarNav"] a[aria-current="page"]{background:rgba(255,255,255,.1)!important}
[data-testid="stSidebarNav"] a[aria-current="page"] span{font-weight:600}
[data-testid="stSidebarNav"] a:not([aria-current="page"]):hover{background:rgba(255,255,255,.07)!important}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{opacity:.75!important}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.15)}
/* buttons: bold pills. Primary filled purple with white text; secondary a purple outline */
.stApp [data-testid^="stBaseButton"]{border-radius:999px!important;box-shadow:none!important;font-weight:600;padding-left:22px;padding-right:22px;
  transition:background-color 150ms var(--ease),border-color 150ms var(--ease),transform 120ms var(--ease)}
.stApp [data-testid^="stBaseButton"] p{font-weight:600;font-size:14px;letter-spacing:0;text-transform:none}   /* no uppercase: labels hold file names */
.stApp [data-testid="stBaseButton-secondary"]{border:1px solid var(--line-2)!important;background:transparent!important;color:inherit!important}
.stApp [data-testid="stBaseButton-secondary"] p{color:inherit!important}
.stApp [data-testid="stBaseButton-secondary"]:hover{background:var(--soft)!important;border-color:currentColor!important}
.stApp [data-testid="stBaseButton-primary"] p{color:#fff!important}
.stApp [data-testid="stBaseButton-primary"]:hover{filter:brightness(1.12)}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]{border-color:rgba(255,255,255,.45)!important;color:#fff!important}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p{color:#fff!important}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover{background:rgba(255,255,255,.08)!important;border-color:#fff!important}
.stApp [data-testid^="stBaseButton"]:active{transform:scale(.98)}
.stApp [data-testid^="stBaseButton"]:disabled{opacity:.38;cursor:not-allowed;border-style:dashed!important}
.stApp [data-testid^="stBaseButton"]:disabled:hover{background:transparent!important}
.stApp [data-testid^="stBaseButton"]:disabled:active{transform:none}
.stApp [data-testid^="stBaseButton"]:focus-visible{outline:2px solid var(--h);outline-offset:2px}
.stApp [data-testid="stPageLink"] a{border-radius:999px}
/* panels: hairlines, rounded 12, no shadow */
.stApp [data-testid="stExpander"] details{border:1px solid var(--line-2);border-radius:12px}
.stApp [data-testid="stExpander"] summary p{font-weight:600;letter-spacing:0}
.stApp [data-testid="stVerticalBlockBorderWrapper"]{box-shadow:none;border-radius:12px}
.stApp [data-testid="stAlertContainer"]{background:transparent!important;border:1px solid var(--line-2);border-left:3px solid currentColor;
  border-radius:10px}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) p{font-weight:600}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]){border-left-color:var(--h)}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]){border-left-color:var(--green)}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]){border-left-color:var(--h)}
.stApp [data-testid="stAlertContainer"] svg{fill:currentColor!important;color:inherit!important}
[data-testid="stSidebar"] [data-testid="stAlertContainer"]{border-color:rgba(255,255,255,.3);border-left-color:#fff;background:rgba(255,255,255,.06)!important}
[data-testid="stSidebar"] [data-testid="stAlertContainer"] *{color:#fff!important}
.stApp code{font-family:var(--mono)}
/* small markers used by pages (step numbers, card status) */
.stApp .mk{font-size:11px;font-weight:600;letter-spacing:.12em;text-transform:uppercase;color:var(--accent)}
.stApp .ttl{display:block;font-size:22px;font-weight:600;letter-spacing:-.01em;line-height:1.25;margin-top:4px}
.stApp .val{font-variant-numeric:tabular-nums}
/* guided tour: a quiet panel with an uppercase step label */
.stApp [class*="st-key-guide_"]{background:var(--soft);border:1px solid var(--line-2);border-radius:16px;padding:24px 28px;gap:8px}
.stApp [class*="st-key-guide_"] a, .stApp [class*="st-key-guide_"] a span{color:var(--accent)!important;text-decoration:underline;
  text-underline-offset:2px;font-weight:600}
.stApp [class*="st-key-guide_"] [data-testid="stPageLink"] a{border:1.5px solid var(--accent-line);text-decoration:none;padding:2px 12px}
.stApp [class*="st-key-guide_"] span.guide-badge{display:block;font-size:11px;font-weight:600;letter-spacing:.14em;text-transform:uppercase;
  color:var(--accent);margin-bottom:4px}
.stApp [class*="st-key-guide_"] span.guide-title{font-weight:600;font-size:22px;letter-spacing:-.01em}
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
    if not g or not st.session_state.get("show_guide", False):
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
    st.session_state.setdefault("show_guide", False)   # off by default: the page leads with its content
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
        tip = help_for(path) if st.session_state.get("show_guide", False) else None
        st.download_button(label or f"Download {path.name}", path.read_bytes(), file_name=path.name,
                           key=key or f"dl_{path}", help=tip)


def df(data: pd.DataFrame, **kw) -> None:
    st.dataframe(data, width="stretch", hide_index=True, **kw)


# --------------------------------------------------------------------------------------- top navigation menu
# An Apple-style bar: a few headings across the top; hovering (or tabbing to) one drops a full-width panel. In the
# panel the first column holds the main destinations in large type, the other columns smaller grouped links under
# small grey headings, so importance reads from size. Links are st.page_link, so the session (data source, subject,
# reviewer) is kept when changing page. Used with st.navigation(position="hidden").
_MENU_CSS = """
<style>
.st-key-urn_nav{position:fixed!important;top:0;left:0;right:0;height:64px;z-index:1000001;display:flex!important;
  flex-direction:row!important;justify-content:center;align-items:stretch;gap:4px!important;pointer-events:none;
  background:transparent}
.st-key-urn_nav > div{width:auto!important;flex:0 0 auto}
.st-key-urn_nav [class*="st-key-mm_"][class*="_menu"]{pointer-events:auto;height:64px;display:flex!important;align-items:center;
  justify-content:center;padding:0 18px!important;gap:0!important;width:auto!important}
.st-key-urn_nav .mm-trigger{color:#fff;font-size:13px;font-weight:500;letter-spacing:.12em;text-transform:uppercase;
  white-space:nowrap;cursor:default;opacity:.88;transition:opacity 150ms}
.st-key-urn_nav [class*="_menu"]:hover .mm-trigger, .st-key-urn_nav [class*="_menu"]:focus-within .mm-trigger{opacity:1}
/* the panel: hidden until its heading is hovered or focused, then it descends */
.st-key-urn_nav [class*="_panel"]{position:fixed!important;top:64px;left:0;right:0;background:#0b0b0c;
  padding:36px max(48px, calc((100vw - 1120px) / 2)) 52px!important;border-bottom:1px solid rgba(255,255,255,.08);
  visibility:hidden;opacity:0;transform:translateY(-10px);clip-path:inset(0 0 100% 0);
  transition:opacity 220ms ease, transform 280ms cubic-bezier(.22,1,.36,1), clip-path 320ms cubic-bezier(.22,1,.36,1), visibility 0s 320ms}
.st-key-urn_nav [class*="_menu"]:hover [class*="_panel"], .st-key-urn_nav [class*="_menu"]:focus-within [class*="_panel"]{
  visibility:visible;opacity:1;transform:none;clip-path:inset(0 0 0 0);transition-delay:0s}
/* dim and soften the page under an open panel */
.st-key-urn_nav [class*="_menu"]:hover::after, .st-key-urn_nav [class*="_menu"]:focus-within::after{content:"";position:fixed;
  inset:64px 0 0 0;background:rgba(0,0,0,.32);backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px);z-index:-1;pointer-events:none}
/* type scale: small grey headings, large primary links, small secondary links */
.st-key-urn_nav .mm-head{color:#86868b;font-size:12px;font-weight:500;letter-spacing:.02em;margin:0 0 14px;text-transform:none}
.st-key-urn_nav [data-testid="stPageLink"] a{padding:0!important;min-height:0!important;border:0!important;background:transparent!important;
  border-radius:4px!important}
.st-key-urn_nav [data-testid="stPageLink"] a p, .st-key-urn_nav [data-testid="stPageLink"] a span{color:#e8e8ed!important;
  font-size:13px!important;font-weight:500!important;letter-spacing:0!important;text-transform:none!important;line-height:1.45}
.st-key-urn_nav [data-testid="stPageLink"] a:hover p{color:#fff!important;text-decoration:underline;text-underline-offset:3px}
.st-key-urn_nav [data-testid="stPageLink"] a *{white-space:normal!important;overflow:visible!important;text-overflow:clip!important}
.st-key-urn_nav [class*="_big"] [data-testid="stPageLink"] a p{font-size:24px!important;font-weight:600!important;color:#f5f5f7!important;
  letter-spacing:-.01em!important;line-height:1.3}
.st-key-urn_nav [class*="_big"] [data-testid="stPageLink"] a:hover p{text-decoration:none;color:#fff!important;opacity:.85}
.st-key-urn_nav [class*="_panel"] [data-testid="stVerticalBlock"]{gap:8px!important}
.st-key-urn_nav [class*="_big"]{gap:10px!important}
.st-key-urn_nav [data-testid="stHorizontalBlock"]{gap:40px!important;flex-wrap:nowrap!important}
.st-key-urn_nav [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]{min-width:0!important}
/* the panel's current page */
.st-key-urn_nav [data-testid="stPageLink"] a[aria-current="page"] p{color:#fff!important}
@media (prefers-reduced-motion:reduce){.st-key-urn_nav [class*="_panel"]{transition:none!important}}
</style>
"""


def mega_menu(menus: list[dict]) -> None:
    """menus: [{"key", "label", "columns": [{"heading", "pages": [StreamlitPage | path], "big": bool}]}]."""
    st.html(_MENU_CSS)
    with st.container(key="urn_nav"):
        for m in menus:
            with st.container(key=f"mm_{m['key']}_menu"):
                st.markdown(f"<span class='mm-trigger' tabindex='0'>{m['label']}</span>", unsafe_allow_html=True)
                with st.container(key=f"mm_{m['key']}_panel"):
                    widths = [1.7 if c.get("big") else 1 for c in m["columns"]]
                    for col, c in zip(st.columns(widths), m["columns"]):
                        with col.container(key=f"mm_{m['key']}_{c['heading'].lower().replace(' ', '_')}" + ("_big" if c.get("big") else "")):
                            st.markdown(f"<p class='mm-head'>{c['heading']}</p>", unsafe_allow_html=True)
                            for pg in c["pages"]:
                                if isinstance(pg, tuple):          # (external URL, label)
                                    st.page_link(pg[0], label=pg[1])
                                else:
                                    st.page_link(pg)
