"""Module B5: QC outputs: qc_log.csv, qc_findings.csv, qc_summary.json, qc_report.html."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import output_dir
from ..exports import write_json, write_table
from ..provenance import environment, now_iso
from . import automated
from .manual import QCStore

CSS = """
body{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:24px;color:#1d1d1f;background:#fff;max-width:1200px}
h1{font-size:22px}h2{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}
table{border-collapse:collapse;font-size:12px;width:100%}td,th{border:1px solid #ddd;padding:3px 6px;text-align:left;vertical-align:top}
th{background:#f4f4f6}.error{background:#fde2e1}.warning{background:#fff3cd}.ok{background:#e6f4ea}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:12px;margin-right:6px}
.grid{display:flex;flex-wrap:wrap;gap:8px}.grid figure{margin:0;width:260px}.grid img{width:260px}
figcaption{font-size:11px;color:#555}.note{font-size:12px;color:#555}
"""


def _table_html(df: pd.DataFrame, sev_col: str | None = None, pass_col: str | None = None) -> str:
    if df is None or df.empty:
        return "<p class='note'>None.</p>"
    out = ["<table><tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns) + "</tr>"]
    for _, r in df.iterrows():
        cls = ""
        if sev_col and pass_col:
            cls = "ok" if r[pass_col] else ("error" if r[sev_col] == "error" else
                                            "warning" if r[sev_col] == "warning" else "")
        out.append(f"<tr class='{cls}'>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r.values) + "</tr>")
    out.append("</table>")
    return "".join(out)


def write_qc_outputs(cfg: dict, rec, checks: pd.DataFrame) -> dict[str, str]:
    out = output_dir(cfg, rec.subject, "qc")
    store = QCStore(cfg)
    log = store.log(rec.subject)
    findings = store.findings(rec.subject)
    p_checks = write_table(checks, out / "qc_automated_checks.csv", cfg,
                           parameters={"qc": cfg.get("qc", {}), "thickness": cfg.get("thickness", {})})
    p_log = write_table(log, out / "qc_log.csv", cfg, extra={"source": str(store.log_path)})
    p_find = write_table(findings, out / "qc_findings.csv", cfg, extra={"source": str(store.findings_path)})
    s = automated.summarize(checks)
    latest = store.latest_status(rec.subject)
    summary: dict[str, Any] = {
        "subject": rec.subject, "recon_dir": rec.recon_dir, "recon_status": rec.recon_status,
        "recon_freesurfer_version": rec.recon_fs_version, "automated": s,
        "manual": {"status": latest or "Not reviewed", "n_decisions": int(len(log)),
                   "n_findings": int(len(findings)),
                   "completed": bool(latest and latest != "Not reviewed")},
        "screenshots": _screenshot_manifest(out),
        "generated_at": now_iso(), "environment": environment(cfg),
    }
    p_sum = write_json(summary, out / "qc_summary.json")
    p_html = out / "qc_report.html"
    p_html.write_text(_report_html(rec, checks, log, findings, summary, out))
    return {"checks": str(p_checks), "log": str(p_log), "findings": str(p_find), "summary": str(p_sum),
            "html": str(p_html)}


def _screenshot_manifest(out: Path) -> dict[str, Any]:
    m = out / "qc_screenshots" / "manifest.csv"
    if not m.exists():
        return {"n": 0, "manually_reviewed": False}
    df = pd.read_csv(m)
    return {"n": int(len(df)), "manifest": str(m), "manually_reviewed": False,
            "note": "Screenshots are generated automatically; review status is in qc_log.csv."}


def _report_html(rec, checks, log, findings, summary, out: Path) -> str:
    a = summary["automated"]
    man = summary["manual"]
    failed = checks[~checks["passed"]] if not checks.empty else checks
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>QC {html.escape(rec.subject)}</title>"
             f"<style>{CSS}</style></head><body>",
             f"<h1>FreeSurfer reconstruction QC: {html.escape(rec.subject)}</h1>",
             f"<p class='note'>Generated {summary['generated_at']} by NeuroMorph QC. Reconstruction: "
             f"{html.escape(rec.recon_dir)} (FreeSurfer {html.escape(str(rec.recon_fs_version))}).</p>",
             "<h2>Status</h2>",
             f"<p><span class='badge {'error' if a.get('n_errors') else 'ok'}'>Automated errors: {a.get('n_errors', 0)}</span>"
             f"<span class='badge {'warning' if a.get('n_warnings') else 'ok'}'>Automated warnings: {a.get('n_warnings', 0)}</span>"
             f"<span class='badge {'ok' if man['completed'] else 'warning'}'>Manual QC: {html.escape(man['status'])}"
             f"{'' if man['completed'] else ' (pending)'}</span></p>",
             "<p class='note'>Automated checks are screening tools. They do not certify reconstruction quality; "
             "only the manual decision below reflects expert review.</p>",
             "<h2>Automated checks needing attention</h2>",
             _table_html(failed[["category", "check", "hemi", "severity", "detail"]] if not failed.empty else failed,
                         None, None),
             "<h2>Manual QC decisions</h2>", _table_html(log),
             "<h2>Manual QC findings</h2>", _table_html(findings),
             "<h2>Standardized screenshots (automated, not reviewed)</h2>"]
    m = out / "qc_screenshots" / "manifest.csv"
    if m.exists():
        df = pd.read_csv(m)
        parts.append("<div class='grid'>")
        for _, r in df.iterrows():
            parts.append(f"<figure><img src='qc_screenshots/{html.escape(r['file'])}'>"
                         f"<figcaption>{html.escape(r['view'])} · {r['plane']} · slice {r['slice_index_canonical']}"
                         "</figcaption></figure>")
        parts.append("</div>")
    else:
        parts.append("<p class='note'>No screenshots generated.</p>")
    parts.append("<h2>All automated checks</h2>")
    parts.append(_table_html(checks[["category", "check", "hemi", "passed", "severity", "value", "detail"]]
                             if not checks.empty else checks, "severity", "passed"))
    parts.append("</body></html>")
    return "".join(parts)
