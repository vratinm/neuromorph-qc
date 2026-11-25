"""Module B3: manual QC persistence.

Decisions are stored in append-only CSV files under ``review_state/`` (git-ignored). The latest record for a
subject (or checklist item) wins; nothing is ever overwritten, so the full review history is retained.
Automated warnings are stored elsewhere and never set a manual status.
"""

from __future__ import annotations

import csv
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import review_dir
from ..provenance import now_iso

QC_STATUSES = ("Pass", "Needs review", "Fail", "Not reviewed")
SEVERITIES = ("minor", "moderate", "major", "critical")
PROBLEM_CATEGORIES = (
    "skull strip: residual dura/skull", "skull strip: brain removed", "white matter segmentation error",
    "pial surface too far out", "pial surface too far in", "white surface error", "topological defect",
    "lesion-associated failure", "intensity normalization", "motion/artifact", "registration (talairach)",
    "anatomical abnormality", "other",
)
CHECKLIST_STATUSES = ("Pass", "Fail", "Needs review", "Not applicable")

LOG_FIELDS = ["record_id", "subject", "session", "status", "reviewer", "review_date", "notes", "recorded_at"]
FINDING_FIELDS = ["finding_id", "subject", "session", "reviewer", "review_date", "hemisphere", "region",
                  "problem_category", "severity", "notes", "recommended_action", "recorded_at", "retracted"]
CHECKLIST_FIELDS = ["record_id", "subject", "checklist", "item_id", "section", "item", "status", "reviewer",
                    "review_date", "notes", "recorded_at"]


@dataclass
class Finding:
    subject: str
    reviewer: str
    hemisphere: str
    region: str
    problem_category: str
    severity: str
    notes: str = ""
    recommended_action: str = ""
    session: str = ""
    review_date: str = field(default_factory=lambda: now_iso()[:10])


def _append(path: Path, fields: list[str], row: dict[str, Any]) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


def _read(path: Path, fields: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=fields)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


class QCStore:
    def __init__(self, cfg: dict, root: Path | None = None):
        self.root = root or review_dir(cfg)
        self.log_path = self.root / "qc_log.csv"
        self.findings_path = self.root / "qc_findings.csv"
        self.checklist_path = self.root / "figure_qc_checklist.csv"
        self.registration_path = self.root / "registration_review.csv"

    # ---- subject-level decision
    def record_status(self, subject: str, status: str, reviewer: str, notes: str = "", session: str = "",
                      review_date: str | None = None) -> dict[str, Any]:
        if status not in QC_STATUSES:
            raise ValueError(f"status must be one of {QC_STATUSES}")
        if status != "Not reviewed" and not reviewer.strip():
            raise ValueError("reviewer is required for a manual QC decision")
        row = {"record_id": uuid.uuid4().hex[:12], "subject": subject, "session": session, "status": status,
               "reviewer": reviewer.strip(), "review_date": review_date or now_iso()[:10], "notes": notes,
               "recorded_at": now_iso()}
        _append(self.log_path, LOG_FIELDS, row)
        return row

    def log(self, subject: str | None = None) -> pd.DataFrame:
        df = _read(self.log_path, LOG_FIELDS)
        return df[df["subject"] == subject] if subject else df

    def latest_status(self, subject: str) -> str | None:
        df = self.log(subject)
        if df.empty:
            return None
        return str(df.sort_values("recorded_at").iloc[-1]["status"])

    # ---- findings (many per subject)
    def add_finding(self, f: Finding) -> dict[str, Any]:
        if not f.reviewer.strip():
            raise ValueError("reviewer is required")
        if f.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}")
        row = {**asdict(f), "finding_id": uuid.uuid4().hex[:12], "recorded_at": now_iso(), "retracted": ""}
        _append(self.findings_path, FINDING_FIELDS, row)
        return row

    def retract_finding(self, finding_id: str, reviewer: str) -> None:
        """Retraction is recorded as a new row; the original stays in the file."""
        df = self.findings()
        orig = df[df["finding_id"] == finding_id]
        if orig.empty:
            raise KeyError(finding_id)
        row = orig.iloc[-1].to_dict()
        row.update({"retracted": f"retracted by {reviewer} at {now_iso()}", "recorded_at": now_iso()})
        _append(self.findings_path, FINDING_FIELDS, row)

    def findings(self, subject: str | None = None, include_retracted: bool = True) -> pd.DataFrame:
        df = _read(self.findings_path, FINDING_FIELDS)
        if subject:
            df = df[df["subject"] == subject]
        if not include_retracted and not df.empty:
            gone = set(df.loc[df["retracted"] != "", "finding_id"])
            df = df[~df["finding_id"].isin(gone)]
        return df

    # ---- figure QC checklist
    def record_checklist(self, subject: str, checklist: str, item_id: str, section: str, item: str,
                         status: str, reviewer: str, notes: str = "") -> dict[str, Any]:
        if status not in CHECKLIST_STATUSES:
            raise ValueError(f"status must be one of {CHECKLIST_STATUSES}")
        if not reviewer.strip():
            raise ValueError("reviewer is required")
        row = {"record_id": uuid.uuid4().hex[:12], "subject": subject, "checklist": checklist,
               "item_id": item_id, "section": section, "item": item, "status": status,
               "reviewer": reviewer.strip(), "review_date": now_iso()[:10], "notes": notes,
               "recorded_at": now_iso()}
        _append(self.checklist_path, CHECKLIST_FIELDS, row)
        return row

    def checklist(self, subject: str, checklist: str) -> pd.DataFrame:
        df = _read(self.checklist_path, CHECKLIST_FIELDS)
        df = df[(df["subject"] == subject) & (df["checklist"] == checklist)]
        if df.empty:
            return df
        return df.sort_values("recorded_at").groupby("item_id", as_index=False).tail(1)

    # ---- MRI–CT registration review
    def record_registration_review(self, subject: str, status: str, reviewer: str, notes: str = "",
                                   contacts_reviewed: str = "") -> dict[str, Any]:
        if status not in QC_STATUSES:
            raise ValueError(f"status must be one of {QC_STATUSES}")
        if not reviewer.strip():
            raise ValueError("reviewer is required")
        fields = ["record_id", "subject", "status", "reviewer", "review_date", "contacts_reviewed", "notes",
                  "recorded_at"]
        row = {"record_id": uuid.uuid4().hex[:12], "subject": subject, "status": status, "reviewer": reviewer,
               "review_date": now_iso()[:10], "contacts_reviewed": contacts_reviewed, "notes": notes,
               "recorded_at": now_iso()}
        _append(self.registration_path, fields, row)
        return row

    def registration_review(self, subject: str) -> pd.DataFrame:
        df = _read(self.registration_path, [])
        return df[df["subject"] == subject] if not df.empty else df
