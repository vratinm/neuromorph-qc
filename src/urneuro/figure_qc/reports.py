"""Module D9: electrode figure QC reports.

Outputs (``outputs/<subject>/figure_qc[/<reference>]/``): electrode_inventory_qc.csv, shaft_geometry_qc.csv,
contact_thickness_qc.csv, figure_validation.csv, figure_qc_checklist.csv, figure_qc_summary.json,
figure_qc_report.html, figure_<view>.png/.svg and an interactive figure_interactive.html.
"""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import expand, output_dir, subject_cfg
from ..exports import write_json, write_table
from ..provenance import environment, now_iso
from ..electrodes import ct_alignment, geometry, importers, pipeline
from ..electrodes.coordinates import SubjectFrame
from ..qc.manual import QCStore
from ..qc.reports import CSS, _table_html
from . import consistency, visualization


def display_surfaces(rec, cell_mm: float = 2.5) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    from .. import freesurfer_io as fsio
    out = {}
    for h in fsio.HEMIS:
        p, _ = fsio.resolve_surface(rec.recon_dir, h, "pial")
        if p is not None:
            s = fsio.read_surface(p)
            out[h] = visualization.decimate_cluster(s.vertices, s.faces, cell_mm)
    return out


def load_context(cfg: dict, rec, reference: str | None = None) -> dict[str, Any]:
    """Mapping, trajectories and inventory expectations for the current data or a configured figure reference."""
    scfg = subject_cfg(cfg, rec.subject)
    ref = (scfg.get("figure_references") or {}).get(reference) if reference else None
    if reference and ref is None:
        raise KeyError(f"{rec.subject}: no figure reference {reference!r} in config")
    if ref:
        res = pipeline.run_subject(cfg, rec, os.path.expanduser(ref["electrodes"]), ref.get("electrodes_format"),
                                   tag=f"ref_{reference}")
        expected = ref.get("expected_inventory")
    else:
        res = pipeline.run_subject(cfg, rec)
        expected = scfg.get("expected_inventory")
    traj = match = None
    pt = scfg.get("provisional_trajectories")
    if pt:
        traj = importers.load_provisional_trajectories(pt["path"], pt.get("format", "generic"), pt["space"])
        if pt["space"] != "fs_tkr_ras":
            raise ValueError("provisional trajectories must be in fs_tkr_ras (convert explicitly first)")
        match = geometry.match_provisional(traj, res["mapping"], float(cfg.get("geometry", {}).get("provisional_match_mm", 3.0)))
    implant = importers.load_implant_sheet({k: str(expand(v, rec.subject)) for k, v in
                                            ((cfg.get("electrodes", {}) or {}).get("implant_sheets") or {}).items()})
    return {"result": res, "mapping": res["mapping"], "trajectories": traj, "match": match, "expected": expected,
            "implant": implant, "reference": reference, "reference_cfg": ref}


def run_figure_qc(cfg: dict, rec, reference: str | None = None, mode: str = "presentation",
                  hidden: dict[str, str] | None = None) -> dict[str, Any]:
    ctx = load_context(cfg, rec, reference)
    m = ctx["mapping"]
    spec = visualization.build_spec(rec.subject, m, cfg, ctx["trajectories"], ctx["match"], mode, hidden)
    surfs = display_surfaces(rec)
    fig = visualization.render_plotly(spec, surfs)
    val = consistency.validate_figure(fig, spec, m, cfg, ctx["trajectories"], ctx["match"])
    inv = consistency.inventory_qc(rec.subject, m, ctx["expected"], ctx["match"], ctx["implant"])
    extra = _evidence_rows(cfg, rec, ctx)
    store = QCStore(cfg)
    checklist_name = f"figure:{reference or 'current'}"
    manual = store.checklist(rec.subject, checklist_name)
    chk = consistency.checklist_table(pd.concat([val, extra], ignore_index=True), inv, manual)
    out = output_dir(cfg, rec.subject, "figure_qc", reference or "current")
    params = {k: cfg.get(k) for k in ("figure", "geodesic", "mapping", "geometry")}
    write_table(inv, out / "electrode_inventory_qc.csv", cfg, parameters=params)
    write_table(ctx["result"]["shafts"], out / "shaft_geometry_qc.csv", cfg, parameters=params)
    th_cols = [c for c in m.columns if c.startswith(("disc_", "thickness_", "geodesic_"))] + [
        "contact_id", "shaft", "hemisphere", "nearest_vertex", "anatomical_region", "dist_mid_vertex_mm",
        "local_thickness_mm", "eligible", "missingness", "missingness_reason"]
    write_table(m[[c for c in dict.fromkeys(th_cols) if c in m.columns]], out / "contact_thickness_qc.csv", cfg,
                parameters=params)
    write_table(pd.concat([val, extra], ignore_index=True), out / "figure_validation.csv", cfg, parameters=params)
    write_table(chk, out / "figure_qc_checklist.csv", cfg)
    if ctx["match"] is not None:
        write_table(ctx["match"], out / "provisional_trajectory_match.csv", cfg, parameters=params)
    fig.write_html(out / "figure_interactive.html", include_plotlyjs=True, full_html=True)
    files = visualization.render_static(spec, surfs, str(out / "figure"))
    allv = pd.concat([val, extra, inv], ignore_index=True)
    summary = {
        "subject": rec.subject, "reference": reference, "mode": mode, "counts": spec.counts,
        "title": spec.title, "caption": spec.caption,
        "automated_checks_passed": int((allv["status"] == "pass").sum()),
        "automated_failures": int(((allv["status"] == "fail") & (allv["severity"] == "error")).sum()),
        "automated_warnings": int(((allv["status"] == "fail") & (allv["severity"] == "warning")).sum()),
        "not_applicable": int((allv["status"] == "not_applicable").sum()),
        "manual_qc_completed": int((chk["manual_status"] != "Not reviewed").sum()),
        "manual_qc_pending": int((chk["manual_status"] == "Not reviewed").sum()),
        "unresolved_data_requirements": _unresolved(ctx, allv),
        "failed_checks": allv.loc[allv["status"] == "fail", ["check", "severity", "detail"]].to_dict("records"),
        "figure_files": [Path(f).name for f in files], "generated_at": now_iso(), "environment": environment(cfg),
    }
    write_json(summary, out / "figure_qc_summary.json")
    (out / "figure_qc_report.html").write_text(_html(rec, spec, summary, inv, val, extra, chk, ctx, files))
    return {"summary": {k: summary[k] for k in ("counts", "automated_checks_passed", "automated_failures",
                                                "automated_warnings", "manual_qc_pending")},
            "spec": spec, "figure": fig, "validation": val, "inventory": inv, "checklist": chk, "context": ctx,
            "output_dir": str(out), "evidence": extra}


def _evidence_rows(cfg: dict, rec, ctx: dict) -> pd.DataFrame:
    """Automated evidence for checklist items that are not figure elements."""
    res = ctx["result"]
    tl = res["transform_log"]
    rows = []
    for c in tl.get("landmark_checks", []):
        rows.append(consistency._row("alignment", "landmark_check", c["passed"],
                                     f"{c['primary_space']} vs {c['alternate_space']}: max {c['max_error_mm']:.2e} mm "
                                     f"(treating them as identical would err by {c['error_if_spaces_treated_as_identical_mm']:.1f} mm)"))
    if not tl.get("landmark_checks"):
        rows.append(consistency._row("alignment", "landmark_check", None, "no independent coordinate set available"))
    mi = tl["subject_frame"].get("mri_info_check", {})
    rows.append(consistency._row("alignment", "mri_info_crosscheck", mi.get("ok") if mi.get("performed") else None,
                                 str(mi)))
    if "inverse_roundtrip_max_mm" in tl:
        rows.append(consistency._row("alignment", "inverse_roundtrip", tl["inverse_roundtrip_max_mm"] < 1e-6,
                                     f"max round-trip error {tl['inverse_roundtrip_max_mm']:.2e} mm"))
    store = QCStore(cfg)
    rr = store.registration_review(rec.subject)
    rows.append(consistency._row("alignment", "registration_review", (rr.iloc[-1]["status"] == "Pass") if len(rr) else False,
                                 f"latest manual registration review: {rr.iloc[-1]['status'] if len(rr) else 'not reviewed'}",
                                 severity="warning"))
    try:
        frame = SubjectFrame.from_recon(rec.recon_dir, None, do_hash=False)
        ct_chk, _ = ct_alignment.alignment_checks(cfg, rec.subject, ctx["mapping"], frame)
        for r in ct_chk.to_dict("records"):
            passed = r["passed"]
            passed = None if passed is None or (isinstance(passed, float) and np.isnan(passed)) else bool(passed)
            rows.append(consistency._row("alignment", f"ct_{r['check']}", passed, r["detail"], severity="warning"))
    except Exception as e:  # noqa: BLE001
        rows.append(consistency._row("alignment", "ct_alignment", None, f"not run: {e}"))
    m = ctx["mapping"]
    surf = cfg.get("mapping", {}).get("surface_for_anchor", "midthickness")
    rows.append(consistency._row("thickness", "sampling_surface", True,
                                 f"anchor and geodesic graph on the {surf} surface"))
    elig = m[m["eligible"].astype(bool)]
    poor = int((elig.get("coverage_ok") == False).sum()) if "coverage_ok" in elig else 0  # noqa: E712
    rows.append(consistency._row("thickness", "geodesic_coverage", poor == 0,
                                 f"{len(elig)} eligible contacts; {poor} with insufficient coverage", severity="warning"))
    sh = res["shafts"]
    for key, col in (("geometry_spacing", "spacing"), ("geometry_ordering", "inversion"),
                     ("geometry_duplicate", "duplicate"), ("geometry_residual", "residual"), ("geometry_bend", "bend")):
        flagged = [s for s, f in zip(sh["shaft"], sh["qc_flags"].fillna("")) if col in f]
        cg = res["mapping"]
        cflag = cg.loc[cg.get("geometry_flags", pd.Series("", index=cg.index)).fillna("").str.contains(col), "contact_id"].tolist()
        rows.append(consistency._row("geometry", key, not flagged and not cflag,
                                     f"shafts flagged: {flagged}; contacts flagged: {cflag[:12]}", severity="warning"))
    df = pd.DataFrame(rows)
    df.insert(0, "subject", rec.subject)
    return df


def _unresolved(ctx: dict, allv: pd.DataFrame) -> list[str]:
    out = []
    if ctx["expected"] is None:
        out.append("no expected inventory configured (implant sheet / figure reference)")
    if "edf_channels" not in ctx["implant"]:
        out.append("no implant/EDF channel sheet: contacts per shaft not verified")
    if ctx["trajectories"] is not None and ctx["match"] is not None and (~ctx["match"]["superseded"]).any():
        out.append(f"{int((~ctx['match']['superseded']).sum())} provisional shaft(s) not yet localized")
    na = allv.loc[allv["status"] == "not_applicable", "check"].tolist()
    if na:
        out.append(f"checks not applicable for lack of inputs: {na}")
    return out


def _html(rec, spec, summary, inv, val, extra, chk, ctx, files) -> str:
    imgs = "".join(f"<figure><img src='{Path(f).name}' style='width:520px'><figcaption>{Path(f).name}</figcaption></figure>"
                   for f in files if f.endswith(".png"))
    s = summary

    def sec(df):
        return _table_html(df[["section", "check", "status", "severity", "detail"]]) if len(df) else "<p>None</p>"
    return "".join([
        f"<!doctype html><html><head><meta charset='utf-8'><title>Figure QC {html.escape(rec.subject)}</title>"
        f"<style>{CSS} .fail{{background:#fde2e1}}</style></head><body>",
        f"<h1>Electrode reconstruction figure QC: {html.escape(rec.subject)}"
        f"{' (' + html.escape(ctx['reference']) + ')' if ctx['reference'] else ''}</h1>",
        f"<p class='note'>Generated {s['generated_at']}. Coordinates: FreeSurfer surface RAS. "
        "The validator reads the rendered Plotly figure object and compares each element to the source tables.</p>",
        "<h2>Status</h2><p>",
        f"<span class='badge ok'>Automated checks passed: {s['automated_checks_passed']}</span>",
        f"<span class='badge {'error' if s['automated_failures'] else 'ok'}'>Automated failures: {s['automated_failures']}</span>",
        f"<span class='badge {'warning' if s['automated_warnings'] else 'ok'}'>Automated warnings: {s['automated_warnings']}</span>",
        f"<span class='badge ok'>Manual QC completed: {s['manual_qc_completed']}</span>",
        f"<span class='badge warning'>Manual QC pending: {s['manual_qc_pending']}</span></p>",
        "<h3>Unresolved data requirements</h3><ul>" + "".join(f"<li>{html.escape(u)}</li>" for u in s["unresolved_data_requirements"]) + "</ul>",
        f"<h2>Figure</h2><p><b>{html.escape(spec.title)}</b><br>{html.escape(spec.caption)}</p>",
        f"<div class='grid'>{imgs}</div><p><a href='figure_interactive.html'>Interactive 3D figure</a></p>",
        "<h2>Electrode inventory (expected vs observed)</h2>",
        _table_html(inv[["section", "check", "status", "expected", "observed", "detail"]]),
        "<h2>Figure-to-data validation</h2>", sec(val),
        "<h2>Alignment, thickness sampling and geometry evidence</h2>", sec(extra),
        "<h2>Shaft geometry</h2>", _table_html(ctx["result"]["shafts"].drop(columns=["axis_x", "axis_y", "axis_z"], errors="ignore").round(3)),
        "<h2>Figure QC checklist (manual decisions are separate from automated evidence)</h2>", _table_html(chk),
        "</body></html>"])
