"""Configuration loading: config.yaml deep-merged with config.local.yaml (or $URNEURO_CONFIG)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict: ``override`` merged recursively into ``base`` (lists are replaced)."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | os.PathLike | None = None, local: bool = True) -> dict[str, Any]:
    """Load the default config and merge site overrides.

    Order: ``config.yaml`` → ``config.local.yaml`` (if present and ``local``) → ``path`` or
    ``$URNEURO_CONFIG`` (if given).
    """
    cfg: dict[str, Any] = {}
    default = PROJECT_ROOT / "config.yaml"
    if default.exists():
        cfg = yaml.safe_load(default.read_text()) or {}
    loc = PROJECT_ROOT / "config.local.yaml"
    if local and loc.exists():
        cfg = deep_merge(cfg, yaml.safe_load(loc.read_text()) or {})
    extra = path or os.environ.get("URNEURO_CONFIG") or os.environ.get("NEUROMORPH_CONFIG")   # old name still accepted
    if extra:
        cfg = deep_merge(cfg, yaml.safe_load(Path(extra).expanduser().read_text()) or {})
    cfg.setdefault("_meta", {})["project_root"] = str(PROJECT_ROOT)
    return cfg


def expand(path: str | os.PathLike | None, subject: str | None = None) -> Path | None:
    """Expand ``~`` and the ``{subject}`` placeholder. Returns None for None."""
    if path is None:
        return None
    s = str(path)
    if subject is not None:
        s = s.replace("{subject}", subject)
    return Path(os.path.expanduser(s))


class UnsafeOutputPath(ValueError):
    """An output path would leave the output root or overlap source data."""


def _check_part(part: str) -> str:
    s = str(part)
    if not s or s in (".", "..") or "/" in s or "\\" in s or "\x00" in s or Path(s).is_absolute():
        raise UnsafeOutputPath(f"invalid output path component {part!r}")
    return s


def output_root(cfg: dict) -> Path:
    root = Path(os.path.expanduser(cfg.get("project", {}).get("output_dir", "outputs")))
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    root = root.resolve()
    for entry in (cfg.get("freesurfer", {}) or {}).get("subjects_dirs") or []:
        src = Path(os.path.expanduser(str(entry.get("path", "")))).resolve()
        if src == root or src in root.parents or root in src.parents:
            raise UnsafeOutputPath(f"output root {root} overlaps source subjects directory {src}")
    return root


def output_dir(cfg: dict, *parts: str, create: bool = True) -> Path:
    """Output directory under the configured output root (created unless ``create=False``).

    Each component must be a single plain name (no separators, '..' or absolute paths); the resolved result,
    following symlinks, must stay inside the root, and the root may not overlap a source subjects directory.
    """
    root = output_root(cfg)
    p = root.joinpath(*[_check_part(x) for x in parts])
    if not p.resolve().is_relative_to(root):
        raise UnsafeOutputPath(f"{p} resolves outside the output root {root}")
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def review_dir(cfg: dict) -> Path:
    root = Path(os.path.expanduser(cfg.get("project", {}).get("review_state_dir", "review_state")))
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    root.mkdir(parents=True, exist_ok=True)
    return root


def subject_cfg(cfg: dict, subject: str) -> dict:
    return (cfg.get("subjects") or {}).get(subject, {}) or {}
