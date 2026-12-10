"""Subject discovery and the subject registry.

A reconstruction is never classified "complete" because its directory exists: every required file must
exist and be non-empty, and recon-all must have recorded a successful finish.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from . import freesurfer_io as fsio
from .config import expand, output_dir, subject_cfg

log = logging.getLogger(__name__)

STATUSES = ("Complete", "Incomplete", "Missing", "Unreadable", "Failed", "Unknown")


@dataclass
class SubjectRecord:
    subject: str
    subjects_dir: str
    recon_dir: str
    recon_status: str = "Unknown"
    recon_status_reasons: list[str] = field(default_factory=list)
    recon_warnings: list[str] = field(default_factory=list)
    recon_build_stamp: str | None = None
    recon_fs_version: str | None = None
    missing_files: list[str] = field(default_factory=list)
    empty_files: list[str] = field(default_factory=list)
    sessions: list[dict[str, Any]] = field(default_factory=list)
    longitudinal_eligible: bool = False
    longitudinal_reason: str = ""
    thickness_status: str = "Not extracted"
    thickness_extracted_at: str | None = None
    qc_status: str = "Not reviewed"
    electrode_sources: list[dict[str, Any]] = field(default_factory=list)
    n_contacts: int | None = None
    n_shafts: int | None = None
    shafts: list[str] = field(default_factory=list)
    registration: dict[str, Any] = field(default_factory=dict)
    implant_sheets: dict[str, str] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def row(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("recon_status_reasons", "recon_warnings", "missing_files", "empty_files", "shafts"):
            d[k] = "; ".join(d[k])
        d["sessions"] = len(self.sessions)
        d["electrode_sources"] = "; ".join(s["path"] for s in self.electrode_sources if s.get("exists"))
        d["electrodes_available"] = bool(self.n_contacts)
        d["registration_available"] = bool(self.registration.get("ct_in_t1"))
        d["implant_sheets"] = ", ".join(sorted(self.implant_sheets))
        d.pop("registration")
        d.pop("provenance")
        return d


def _layout_glob(base: Path, layout: str) -> list[tuple[str, Path, Path]]:
    """Return (subject, subject_root, recon_dir) for every subject folder under ``base``.

    ``layout`` is the recon directory relative to ``base`` with a ``{subject}`` placeholder in its first
    path component (e.g. ``{subject}`` or ``{subject}/rave-imaging/fs``). Subjects whose folder exists
    but whose recon directory does not are returned too (status Missing).
    """
    first, *rest = Path(layout).parts
    if "{subject}" not in first:
        raise ValueError(f"layout must start with a {{subject}} component: {layout!r}")
    pre, post = first.split("{subject}")
    out = []
    if not base.is_dir():
        return out
    for d in sorted(base.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        name = d.name
        if not (name.startswith(pre) and name.endswith(post)):
            continue
        subj = name[len(pre):len(name) - len(post) if post else None]
        recon = d.joinpath(*rest) if rest else d
        out.append((subj, d, recon))
    return out


def _looks_like_fs_subject(path: Path) -> bool:
    return any((path / s).is_dir() for s in ("surf", "mri", "label", "stats", "scripts"))


def assess_recon(rec: SubjectRecord) -> None:
    """Fill recon status fields from file existence and recon-all logs (fast; no surfaces read)."""
    rdir = Path(rec.recon_dir)
    if not rdir.is_dir():
        rec.recon_status = "Missing"
        rec.recon_status_reasons = ["reconstruction directory not found"]
        return
    if not _looks_like_fs_subject(rdir):
        rec.recon_status = "Missing"
        rec.recon_status_reasons = ["directory exists but has no FreeSurfer subfolders"]
        return
    req = fsio.required_files()
    for rel in req:
        p = rdir / rel
        if rel.startswith("surf/") and rel.endswith(".pial") and not p.exists():
            alt, note = fsio.resolve_surface(rdir, rel.split("/")[1][:2], "pial")
            if alt is not None:
                rec.recon_warnings.append(note)
                p = alt
        if not p.exists():
            rec.missing_files.append(rel)
        elif p.stat().st_size == 0:
            rec.empty_files.append(rel)
        elif not os.access(p, os.R_OK):
            rec.empty_files.append(rel + " (not readable)")
    rec.recon_build_stamp = fsio.recon_build_stamp(rdir)
    rec.recon_fs_version = fsio.recon_version_from_stamp(rec.recon_build_stamp)
    logs = fsio.parse_recon_logs(rdir)
    reasons: list[str] = []
    if logs.error_file:
        rec.recon_status = "Failed"
        reasons.append("scripts/recon-all.error present")
    elif rec.empty_files:
        rec.recon_status = "Unreadable"
        reasons.append(f"{len(rec.empty_files)} required file(s) empty or unreadable")
    elif rec.missing_files:
        rec.recon_status = "Incomplete"
        reasons.append(f"{len(rec.missing_files)} required file(s) missing")
    elif logs.finished_without_error or logs.done_file:
        rec.recon_status = "Complete"
        reasons.append(logs.finish_line or "scripts/recon-all.done present")
    else:
        rec.recon_status = "Unknown"
        reasons.append("all required files present but no recon-all completion record")
    rec.recon_status_reasons = reasons
    if logs.is_running_files:
        rec.recon_warnings.append(
            f"lock file(s) {', '.join(logs.is_running_files)} present: a recon-all run was started and did not "
            "clean up; check that outputs were not modified by that run")
    if logs.lines_after_finish:
        rec.recon_warnings.append(
            f"recon-all-status.log records {len(logs.lines_after_finish)} step(s) after the last successful "
            f"finish (first: '{logs.lines_after_finish[0]}'): a later run started on this directory")
    rec.provenance["recon_logs"] = asdict(logs)


def _sessions_bids(cfg: dict, subject: str) -> list[dict[str, Any]]:
    root = expand(cfg.get("bids", {}).get("root"))
    if not root:
        return []
    sdir = root / f"sub-{subject}"
    out = []
    for ses in sorted(sdir.glob("ses-*")):
        anat = sorted((ses / "anat").glob("*_T1w.nii*")) if (ses / "anat").exists() else []
        out.append({"session": ses.name[4:], "source": "bids", "t1w": [str(a) for a in anat],
                    "acquisition_date": _bids_session_date(root, subject, ses.name)})
    return out


def _bids_session_date(root: Path, subject: str, ses: str) -> str | None:
    tsv = root / f"sub-{subject}" / f"sub-{subject}_sessions.tsv"
    if not tsv.exists():
        return None
    df = pd.read_csv(tsv, sep="\t")
    if "session_id" in df and "acq_time" in df:
        m = df[df["session_id"] == ses]
        if len(m):
            return str(m["acq_time"].iloc[0])[:10]
    return None


def _sessions_from_recon_inputs(subject_root: Path) -> list[dict[str, Any]]:
    """Structural MRI sessions named in YAEL/RAVE input file names (``*_ses-<label>_*_T1w.nii*``)."""
    out: dict[str, dict] = {}
    for p in subject_root.glob("rave-imaging/inputs/anat/*"):
        m = re.search(r"_ses-([A-Za-z0-9]+)_", p.name)
        if m and re.search(r"_(T1w|T2w|FLAIR)\.nii", p.name):     # structural MRI only (not CT)
            out.setdefault(m.group(1), {"session": m.group(1), "source": "rave-imaging/inputs/anat", "files": [],
                                        "acquisition_date": None})["files"].append(p.name)
    return list(out.values())


def _electrodes(cfg: dict, rec: SubjectRecord) -> None:
    sources = (cfg.get("electrodes", {}) or {}).get("sources", []) or []
    if sources:
        from .electrodes.importers import load_contacts  # local import: optional module

    for src in sources:
        p = expand(src["path"], rec.subject)
        entry = {"format": src.get("format"), "path": str(p), "exists": bool(p and p.exists())}
        rec.electrode_sources.append(entry)
        if entry["exists"] and rec.n_contacts is None:
            try:
                ct = load_contacts(p, src.get("format"), subject=rec.subject, cfg=cfg)
                rec.n_contacts = int(len(ct.table))
                rec.shafts = sorted(ct.table["shaft"].dropna().unique().tolist())
                rec.n_shafts = len(rec.shafts)
            except Exception as e:  # noqa: BLE001 (reported, not hidden)
                entry["error"] = f"{type(e).__name__}: {e}"
    sheets = (cfg.get("electrodes", {}) or {}).get("implant_sheets", {}) or {}
    for kind, pat in sheets.items():
        p = expand(pat, rec.subject)
        if p and p.exists():
            rec.implant_sheets[kind] = str(p)
    coreg = (cfg.get("electrodes", {}) or {}).get("coregistration", {}) or {}
    for kind, pat in coreg.items():
        p = expand(pat, rec.subject)
        if p and p.exists():
            rec.registration[kind] = str(p)


def _outputs_status(cfg: dict, rec: SubjectRecord) -> None:
    reg = output_dir(cfg, rec.subject, "thickness", create=False) / "regional_thickness.csv"
    if reg.exists():
        try:
            n_native = int((pd.read_csv(reg, usecols=["measurement_source"])["measurement_source"]
                            == "freesurfer_native").sum())
        except (ValueError, KeyError):
            n_native = 0
        rec.thickness_status = "Extracted" if n_native else "Failed (no native statistics)"
        rec.thickness_extracted_at = datetime.fromtimestamp(reg.stat().st_mtime).isoformat(timespec="seconds")
    try:
        from .qc.manual import QCStore
        st = QCStore(cfg).latest_status(rec.subject)
        if st:
            rec.qc_status = st
    except Exception as e:  # noqa: BLE001
        log.warning("QC status unavailable for %s: %s", rec.subject, e)


def discover(cfg: dict, with_electrodes: bool = True) -> list[SubjectRecord]:
    """Discover subjects in every configured subjects directory (and FreeSurfer longitudinal dirs)."""
    fs = cfg.get("freesurfer", {}) or {}
    exclude = set(fs.get("exclude_subjects") or [])
    recs: list[SubjectRecord] = []
    for entry in fs.get("subjects_dirs") or []:
        base = expand(entry["path"])
        layout = entry.get("layout", "{subject}")
        for subj, root, recon in _layout_glob(base, layout):
            if subj in exclude or ".long." in subj:
                continue
            if layout == "{subject}" and not _looks_like_fs_subject(recon):
                continue  # in a plain SUBJECTS_DIR, non-FreeSurfer folders are not subjects
            rec = SubjectRecord(subject=subj, subjects_dir=str(base), recon_dir=str(recon))
            assess_recon(rec)
            rec.sessions = _sessions_bids(cfg, subj) or _sessions_from_recon_inputs(root)
            _longitudinal_eligibility(cfg, rec, base)
            if with_electrodes:
                _electrodes(cfg, rec)
            _outputs_status(cfg, rec)
            recs.append(rec)
    return recs


def _longitudinal_eligibility(cfg: dict, rec: SubjectRecord, base: Path) -> None:
    from .longitudinal import timepoints_from_config

    tps = timepoints_from_config(cfg, rec.subject)
    dated = [s for s in rec.sessions if s.get("acquisition_date")]
    if len(tps) >= 2:
        rec.longitudinal_eligible = True
        rec.longitudinal_reason = f"{len(tps)} time points configured"
    elif len(dated) >= 2:
        rec.longitudinal_eligible = True
        rec.longitudinal_reason = f"{len(dated)} dated MRI sessions"
    else:
        n = max(len(rec.sessions), 1 if rec.recon_status != "Missing" else 0)
        rec.longitudinal_reason = f"{n} structural MRI session(s) available; ≥2 dated sessions required"


def registry_table(recs: list[SubjectRecord]) -> pd.DataFrame:
    return pd.DataFrame([r.row() for r in recs])


def batch_targets(view: pd.DataFrame, ticked: list[str]) -> tuple[list[str], list[str]]:
    """Subjects a batch run should process: the ticked ones if any, otherwise every row in `view`.

    Returns (runnable, skipped); skipped are chosen subjects with no reconstruction (status Missing).
    """
    chosen = view[view.subject.isin(ticked)] if ticked else view
    missing = chosen.recon_status == "Missing"
    return chosen.loc[~missing, "subject"].tolist(), chosen.loc[missing, "subject"].tolist()


def find(recs: list[SubjectRecord], subject: str) -> SubjectRecord:
    for r in recs:
        if r.subject == subject:
            return r
    raise KeyError(subject)


def recon_subject_cfg(cfg: dict, subject: str) -> dict:
    return subject_cfg(cfg, subject)
