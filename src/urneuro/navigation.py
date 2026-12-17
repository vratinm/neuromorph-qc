"""Responsive navigation and subject controls shared by the Streamlit entry points."""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from .config import PROJECT_ROOT, output_dir
from .ui import cfg, refresh_registry, registry

DEMO_CONFIG = PROJECT_ROOT / "demo_data" / "config.demo.yaml"


def config_choice(where) -> str | None:
    env = os.environ.get("URNEURO_CONFIG") or os.environ.get("NEUROMORPH_CONFIG")   # old name still accepted
    opts = {"Site configuration (config.yaml + config.local.yaml)": None}
    if DEMO_CONFIG.exists():
        opts["SYNTHETIC demo data"] = str(DEMO_CONFIG)
    if env and env not in opts.values():
        opts[f"$URNEURO_CONFIG ({Path(env).name})"] = env
    labels = list(opts)
    default = labels.index(next(k for k, v in opts.items() if v == env)) if env in opts.values() else 0
    choice = where.selectbox("Data source", labels, index=default, key="config_label")
    return opts[choice]


def _move_subject(name: str) -> None:
    st.session_state["subject"] = name


def sidebar() -> None:
    st.session_state.setdefault("show_guide", False)   # off by default: the page leads with its content
    st.sidebar.toggle("Guided tour", key="show_guide",
                      help="Adds a panel to the top of each page: what it shows, what to try, the concept behind it.")
    settings = st.sidebar.expander("Settings")
    st.session_state["config_path"] = config_choice(settings)
    c = cfg()
    if c.get("_synthetic_demo"):
        st.sidebar.warning("SYNTHETIC demonstration data. Not patient data.")
    st.sidebar.text_input("Reviewer (for manual QC records)", key="reviewer",
                          help="Required for any manual decision. Stored locally in review_state/.")
    recs = registry()
    names = [r.subject for r in recs]
    if names:
        cur = st.session_state.get("subject")
        if cur not in names:
            st.session_state["subject"] = names[0]
        current = st.sidebar.selectbox("Subject", names, key="subject")
        index = names.index(current)
        back, forward = st.sidebar.columns(2)
        back.button("Previous", disabled=index == 0, on_click=_move_subject, args=(names[index - 1],), width="stretch")
        forward.button("Next", disabled=index == len(names) - 1, on_click=_move_subject,
                       args=(names[(index + 1) % len(names)],), width="stretch")
        pending = {r.subject for r in recs if r.qc_status == "Not reviewed" and r.recon_status == "Complete"}
        ordered = names[index + 1:] + names[:index]
        next_name = next((n for n in ordered if n in pending), None)
        st.sidebar.button("Next unreviewed", on_click=_move_subject, args=(next_name,), disabled=not next_name,
                          help="Next complete reconstruction without a manual review.", width="stretch")
    if settings.button("Re-scan subjects"):
        refresh_registry()
        st.rerun()
    out = Path(output_dir(c, create=False))
    settings.caption(f"Outputs: {_short_path(out)}", help=f"Full path: {out}")
    st.sidebar.caption("All processing is local. No uploads, no external APIs, no telemetry.")


def _short_path(p: Path) -> str:
    """Path for display: relative to the project when inside it, else only its last two parts (no home folder on
    screen during a presentation; the full path is in the tooltip)."""
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT.resolve())) + "/"
    except ValueError:
        return "…/" + "/".join(p.parts[-2:]) + "/"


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
.st-key-mobile_nav{display:none!important}
@media(max-width:980px),(hover:none){
  .st-key-urn_nav{display:none!important}
  .stApp [data-testid="stToolbarActions"]::before{display:none!important}
  .stApp img.stLogo{height:34px!important;max-height:34px!important}
  .stApp [data-testid="stExpandSidebarButton"] *, .stApp [data-testid="stSidebarCollapsedControl"] *{color:white!important}
  .stApp [data-testid="stSidebarCollapsedControl"]{background:#0b0b0c!important}
  .st-key-mobile_nav{display:block!important;position:fixed!important;top:9px;right:48px;z-index:1000001;width:auto!important}
  .stApp .st-key-mobile_nav button{background:transparent!important;border:0!important;color:#fff!important;
    min-height:46px;padding:0 6px!important}
  .st-key-mobile_nav button *{color:white!important}
  .st-key-mobile_links{gap:0!important}
  .st-key-mobile_links [data-testid="stPageLink"] a{min-height:44px!important;white-space:normal!important}
  .st-key-mobile_links [data-testid="stPageLink"] p{white-space:normal!important}
  .st-key-mobile_links [data-testid="stCaptionContainer"]{margin-top:10px;font-weight:600}
  .stApp [data-testid="stMainBlockContainer"]{padding:82px 16px 64px!important}
  .stApp [data-testid="stElementContainer"]:has(h1){min-height:135px;padding:18px 20px}
  .stApp h1{font-size:30px!important}
}
@media (prefers-reduced-motion:reduce){.st-key-urn_nav [class*="_panel"]{transition:none!important}}
</style>
"""


def mega_menu(menus: list[dict], current_page: str) -> None:
    """menus: [{"key", "label", "columns": [{"heading", "pages": [StreamlitPage | path], "big": bool}]}]."""
    st.html(_MENU_CSS)
    with st.container(key="mobile_nav", width="content"):
        with st.popover("Menu", icon=":material/menu:", type="tertiary", key=f"mobile_menu_{current_page}"):
            with st.container(key="mobile_links", width=234):
                # Put the current audience first. Changing page remounts the menu closed.
                def contains_current(menu):
                    return any(not isinstance(pg, tuple) and pg.url_path == current_page
                               for column in menu["columns"] for pg in column["pages"])

                for menu in sorted(menus, key=contains_current, reverse=True):
                    st.caption(menu["label"])
                    seen = set()
                    for column in menu["columns"]:
                        for pg in column["pages"]:
                            if isinstance(pg, tuple):
                                st.page_link(pg[0], label=pg[1])
                            elif pg.url_path not in seen:
                                st.page_link(pg)
                                seen.add(pg.url_path)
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
