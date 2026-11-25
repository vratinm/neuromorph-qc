"""Shared Streamlit helpers (interface layer only; no scientific computation here)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from . import discovery
from .config import PROJECT_ROOT, load_config, output_dir

DEMO_CONFIG = PROJECT_ROOT / "demo_data" / "config.demo.yaml"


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
