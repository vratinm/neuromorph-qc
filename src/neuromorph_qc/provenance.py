"""Provenance: software versions, file hashes, parameters and timestamps attached to every export."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from . import __version__

_HASH_CACHE: dict[tuple[str, int, float], str] = {}

PACKAGES = ["numpy", "pandas", "scipy", "nibabel", "nilearn", "plotly", "streamlit", "pyyaml", "matplotlib"]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256(path: str | os.PathLike, chunk: int = 1 << 20) -> str | None:
    """SHA-256 of a file, cached by (path, size, mtime). None if unreadable."""
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return None
    key = (str(p.resolve()), st.st_size, st.st_mtime)
    if key in _HASH_CACHE:
        return _HASH_CACHE[key]
    h = hashlib.sha256()
    try:
        with open(p, "rb") as f:
            while b := f.read(chunk):
                h.update(b)
    except OSError:
        return None
    _HASH_CACHE[key] = h.hexdigest()
    return _HASH_CACHE[key]


def file_record(path: str | os.PathLike, do_hash: bool = True) -> dict[str, Any]:
    p = Path(path)
    rec: dict[str, Any] = {"path": str(p), "exists": p.exists()}
    if p.exists():
        st = p.stat()
        rec["size_bytes"] = st.st_size
        rec["mtime"] = datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds")
        if do_hash and p.is_file():
            rec["sha256"] = sha256(p)
    return rec


def package_versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0], "neuromorph_qc": __version__}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def installed_freesurfer(fs_home: str | None) -> dict[str, Any]:
    """Version of the locally installed FreeSurfer (used for tools only, not for the reconstructions)."""
    if not fs_home:
        return {"home": None, "build_stamp": None}
    stamp = Path(os.path.expanduser(fs_home)) / "build-stamp.txt"
    return {"home": fs_home, "build_stamp": stamp.read_text().strip() if stamp.exists() else None}


def git_commit(root: Path) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def environment(cfg: dict) -> dict[str, Any]:
    root = Path(cfg.get("_meta", {}).get("project_root", "."))
    return {
        "generated_at": now_iso(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "packages": package_versions(),
        "installed_freesurfer": installed_freesurfer(cfg.get("freesurfer", {}).get("home")),
        "code_commit": git_commit(root),
    }


def write_sidecar(target: str | os.PathLike, cfg: dict, inputs: list[dict] | None = None,
                  parameters: dict | None = None, extra: dict | None = None) -> Path:
    """Write ``<target>.provenance.json`` next to an exported file."""
    t = Path(target)
    side = t.with_name(t.name + ".provenance.json")
    doc = {"output": t.name, **environment(cfg), "inputs": inputs or [], "parameters": parameters or {}}
    if extra:
        doc.update(extra)
    side.write_text(json.dumps(doc, indent=2, default=str))
    return side
