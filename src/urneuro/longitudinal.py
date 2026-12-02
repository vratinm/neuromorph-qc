"""Module E: longitudinal MRI workflow prototype.

FreeSurfer's longitudinal stream (Reuter et al., 2012), using its native commands and directory names:

1. cross-sectional ``recon-all -all -s <tp> -i <T1>`` for every time point;
2. within-subject template ``recon-all -base <base> -tp <tp1> -tp <tp2> … -all``;
3. longitudinal runs ``recon-all -long <tp> <base> -all`` → ``<tp>.long.<base>``;
4. thickness extraction from ``<tp>.long.<base>/stats/?h.aparc.stats``;
5. region-matched comparisons with actual acquisition dates.

Nothing here launches recon-all unless :func:`launch` is called with ``approved=True``. Change is computed
only from time points processed in the same stream (all ``.long.`` of one base, same FreeSurfer build);
cross-sectional and longitudinal outputs are never mixed.

Time points are configured per subject (``subjects.<S>.timepoints``) as
``{id, acquisition_date (YYYY-MM-DD), t1 (optional input path)}`` plus ``subjects.<S>.longitudinal_base``.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import freesurfer_io as fsio
from .config import expand, output_dir, subject_cfg
from .provenance import now_iso


def timepoints_from_config(cfg: dict, subject: str) -> list[dict]:
    return list((subject_cfg(cfg, subject).get("timepoints") or []))


def _subjects_dir(cfg: dict, subject: str) -> Path | None:
    s = subject_cfg(cfg, subject).get("longitudinal_subjects_dir")
    if s:
        return expand(s)
    for e in (cfg.get("freesurfer", {}) or {}).get("subjects_dirs") or []:
        if e.get("layout", "{subject}") == "{subject}":
            return expand(e["path"])
    return None


def _parse_date(s: Any) -> date | None:
    try:
        return date.fromisoformat(str(s)[:10])
    except (TypeError, ValueError):
        return None


def plan(cfg: dict, subject: str) -> dict[str, Any]:
    """Stage-by-stage status for one subject's configured time points."""
    tps = timepoints_from_config(cfg, subject)
    sd = _subjects_dir(cfg, subject)
    base = subject_cfg(cfg, subject).get("longitudinal_base") or f"{subject}_base"
    out: dict[str, Any] = {"subject": subject, "subjects_dir": str(sd) if sd else None, "base": base,
                           "timepoints": [], "issues": []}
    for tp in tps:
        tid = tp["id"]
        cross = sd / tid if sd else None
        long_ = sd / f"{tid}.long.{base}" if sd else None
        out["timepoints"].append({
            "tp": tid, "acquisition_date": tp.get("acquisition_date"), "t1": tp.get("t1"),
            "cross_dir": str(cross) if cross else None,
            "cross_status": _stage_status(cross), "long_dir": str(long_) if long_ else None,
            "long_status": _stage_status(long_),
            "cross_build": fsio.recon_build_stamp(cross) if cross and cross.exists() else None,
            "long_build": fsio.recon_build_stamp(long_) if long_ and long_.exists() else None,
        })
    bdir = sd / base if sd else None
    out["base_dir"] = str(bdir) if bdir else None
    out["base_status"] = _stage_status(bdir)
    btps = bdir / "base-tps" if bdir else None
    out["base_tps"] = btps.read_text().split() if btps and btps.exists() else None
    return out


def _stage_status(d: Path | None) -> str:
    if d is None or not d.exists():
        return "Missing"
    logs = fsio.parse_recon_logs(d)
    if logs.error_file:
        return "Failed"
    if logs.finished_without_error or logs.done_file:
        missing = [f for f in ("stats/lh.aparc.stats", "stats/rh.aparc.stats") if not (d / f).exists()]
        return "Complete" if not missing else "Incomplete"
    return "Incomplete" if any((d / s).exists() for s in ("surf", "mri")) else "Unknown"


def inventory(cfg: dict, recs) -> pd.DataFrame:
    rows = []
    for r in recs:
        tps = timepoints_from_config(cfg, r.subject)
        p = plan(cfg, r.subject) if tps else None
        dated = [t for t in tps if _parse_date(t.get("acquisition_date"))]
        rows.append({
            "subject": r.subject, "n_sessions_detected": len(r.sessions), "n_timepoints_configured": len(tps),
            "n_dated": len(dated), "cross_complete": sum(t["cross_status"] == "Complete" for t in p["timepoints"]) if p else 0,
            "base_status": p["base_status"] if p else "",
            "long_complete": sum(t["long_status"] == "Complete" for t in p["timepoints"]) if p else 0,
            "eligible": len(dated) >= 2,
            "reason": (f"{len(dated)} dated time points" if len(dated) >= 2 else
                       r.longitudinal_reason or "fewer than 2 dated time points"),
        })
    return pd.DataFrame(rows)


def commands(cfg: dict, subject: str) -> list[list[str]]:
    """recon-all commands still needed for the configured time points (none for completed stages)."""
    p = plan(cfg, subject)
    cmds = []
    for t in p["timepoints"]:
        if t["cross_status"] != "Complete":
            if not t["t1"]:
                raise ValueError(f"{subject}/{t['tp']}: cross-sectional recon needed but no T1 path configured")
            cmds.append(["recon-all", "-all", "-s", t["tp"], "-i", str(expand(t["t1"]))])
    rebuild_base = p["base_status"] != "Complete" or (
        p["base_tps"] is not None and sorted(p["base_tps"]) != sorted(t["tp"] for t in p["timepoints"]))
    if rebuild_base:
        c = ["recon-all", "-base", p["base"]]
        for t in p["timepoints"]:
            c += ["-tp", t["tp"]]
        cmds.append(c + ["-all"])
    for t in p["timepoints"]:
        # a new base invalidates every existing .long. run made against the old one
        if rebuild_base or t["long_status"] != "Complete":
            cmds.append(["recon-all", "-long", t["tp"], p["base"], "-all"])
    return cmds


def write_script(cfg: dict, subject: str) -> Path:
    p = plan(cfg, subject)
    fs_home = cfg.get("freesurfer", {}).get("home")
    if not p["subjects_dir"]:
        raise ValueError(f"{subject}: no longitudinal SUBJECTS_DIR configured")
    lines = ["#!/bin/bash", "# Generated by Urneuro. Review before running; recon-all takes hours per stage.",
             "set -euo pipefail"]
    if fs_home:
        lines.append(f"export FREESURFER_HOME={shlex.quote(os.path.expanduser(str(fs_home)))}")
    else:   # keep the caller's environment, but fail clearly if it is not set
        lines.append(': "${FREESURFER_HOME:?FREESURFER_HOME is not set and freesurfer.home is not configured}"')
    lines += ['[ -f "$FREESURFER_HOME/SetUpFreeSurfer.sh" ] || { echo "SetUpFreeSurfer.sh not found in '
              '$FREESURFER_HOME" >&2; exit 1; }',
              'source "$FREESURFER_HOME/SetUpFreeSurfer.sh"',
              f"export SUBJECTS_DIR={shlex.quote(os.path.expanduser(str(p['subjects_dir'])))}"]
    lines += [" ".join(shlex.quote(x) for x in c) for c in commands(cfg, subject)]
    out = output_dir(cfg, subject, "longitudinal") / "run_longitudinal.sh"
    out.write_text("\n".join(lines) + "\n")
    return out


def launch(cfg: dict, subject: str, approved: bool = False) -> subprocess.Popen:
    """Start the generated script in the background. Requires ``approved=True`` (explicit user approval)."""
    if not approved:
        raise PermissionError("longitudinal processing requires explicit approval (approved=True)")
    script = write_script(cfg, subject)
    log = script.with_suffix(".log")
    return subprocess.Popen(["bash", str(script)], stdout=open(log, "a"), stderr=subprocess.STDOUT,
                            env=dict(os.environ), start_new_session=True)


def thickness_table(cfg: dict, subject: str, stream: str = "longitudinal") -> pd.DataFrame:
    """Regional native thickness per time point from one stream ('longitudinal' or 'cross-sectional')."""
    p = plan(cfg, subject)
    rows = []
    for t in p["timepoints"]:
        d = Path(t["long_dir"] if stream == "longitudinal" else t["cross_dir"])
        for h in fsio.HEMIS:
            sp = d / "stats" / f"{h}.aparc.stats"
            if not sp.exists():
                continue
            try:
                st = fsio.validate_aparc_stats(fsio.parse_stats(sp))
            except ValueError:
                continue   # unreadable stats: the region-grid QC check reports the gap and blocks change
            for _, r in st.table.iterrows():
                rows.append({"subject": subject, "timepoint": t["tp"], "acquisition_date": t["acquisition_date"],
                             "stream": stream, "base": p["base"] if stream == "longitudinal" else "",
                             "hemisphere": h, "region": r["StructName"], "mean_thickness_mm": r["ThickAvg"],
                             "surface_area_mm2": r["SurfArea"], "source_file": str(sp),
                             "build": t["long_build"] if stream == "longitudinal" else t["cross_build"]})
            mt = st.measures.get("MeanThickness", {}).get("value")
            if mt is not None:
                rows.append({"subject": subject, "timepoint": t["tp"], "acquisition_date": t["acquisition_date"],
                             "stream": stream, "base": p["base"] if stream == "longitudinal" else "",
                             "hemisphere": h, "region": "__hemisphere_mean__", "mean_thickness_mm": mt,
                             "surface_area_mm2": st.measures.get("WhiteSurfArea", {}).get("value"),
                             "source_file": str(sp),
                             "build": t["long_build"] if stream == "longitudinal" else t["cross_build"]})
    return pd.DataFrame(rows)


def qc(cfg: dict, subject: str, thick: pd.DataFrame | None = None) -> pd.DataFrame:
    p = plan(cfg, subject)
    lcfg = cfg.get("longitudinal", {})
    rows = []

    def add(check, passed, detail, severity="error"):
        rows.append({"subject": subject, "check": check, "passed": bool(passed), "severity": severity if not passed else "",
                     "detail": detail})
    tps = p["timepoints"]
    add("timepoints_available", len(tps) >= 2, f"{len(tps)} configured time points")
    dates = [_parse_date(t["acquisition_date"]) for t in tps]
    add("acquisition_dates_valid", all(dates) and len(dates) >= 2, f"dates: {[str(d) for d in dates]}")
    if all(dates) and len(dates) >= 2:
        ds = sorted(dates)
        gaps = [(b - a).days for a, b in zip(ds, ds[1:])]
        add("scan_interval_valid", min(gaps) >= int(lcfg.get("min_interval_days", 30)),
            f"intervals (days): {gaps}; minimum {lcfg.get('min_interval_days', 30)}", "warning")
        add("unique_dates", len(set(ds)) == len(ds), "time points must have distinct acquisition dates")
    for t in tps:
        add(f"cross_complete:{t['tp']}", t["cross_status"] == "Complete", f"cross-sectional {t['cross_status']}")
        add(f"long_complete:{t['tp']}", t["long_status"] == "Complete", f"longitudinal {t['long_status']}")
    add("base_complete", p["base_status"] == "Complete", f"base template {p['base_status']}")
    if p["base_tps"] is None:
        add("base_includes_all_timepoints", False,
            "base-tps file missing: template membership cannot be verified")
    else:
        add("base_includes_all_timepoints", sorted(p["base_tps"]) == sorted(t["tp"] for t in tps),
            f"base-tps {p['base_tps']} vs configured {[t['tp'] for t in tps]}")
    _acquisition_check(p, lcfg, add)
    unknown = [t["tp"] for t in tps if not t["long_build"]]
    add("freesurfer_build_known", not unknown,
        f"no build stamp for longitudinal run(s): {unknown}" if unknown else "build stamp present for every run")
    builds = {t["long_build"] for t in tps if t["long_build"]}
    add("same_freesurfer_build", len(builds) == 1 and not unknown,
        f"builds: {sorted(builds)}" + (f"; unknown for {unknown}" if unknown else ""))
    if thick is not None and len(thick):
        streams = set(thick["stream"])
        add("single_processing_stream", len(streams) == 1, f"streams: {sorted(streams)}")
        keys = thick[["timepoint", "hemisphere", "region"]]
        dupk = keys[keys.duplicated()].drop_duplicates().to_records(index=False).tolist()
        add("unique_timepoint_region_rows", not dupk, f"duplicate (timepoint, hemisphere, region) rows: {dupk[:5]}")
        grid = set(map(tuple, thick[["hemisphere", "region"]].drop_duplicates().to_numpy()))
        gaps = []
        for t in tps:
            have = set(map(tuple, thick.loc[thick["timepoint"] == t["tp"], ["hemisphere", "region"]].to_numpy()))
            gaps += [f"{t['tp']}:{h}.{r}" for h, r in sorted(grid - have)]
        add("regions_match_across_timepoints", not gaps,
            f"missing (timepoint:hemisphere.region): {gaps[:8]}" + (f" (+{len(gaps) - 8} more)" if len(gaps) > 8 else "")
            if gaps else f"{len(grid)} hemisphere-region pairs present at all {len(tps)} time points")
    return pd.DataFrame(rows)


def _acquisition_check(p: dict, lcfg: dict, add) -> None:
    """Warn when the input scans of a subject's time points have different voxel sizes.

    Reads each cross-sectional run's recon-all.log (FreeSurfer's mri_info of the input). Voxel sizes are
    compared along anatomical axes (left-right, anterior-posterior, inferior-superior), so a scan stored in a
    different order is not flagged, but one acquired at a different resolution or slice direction is.
    A mismatch is a warning, not a blocking error: change is still computed, but part of it may come from the
    acquisition rather than the brain.
    """
    tps = p["timepoints"]
    if len(tps) < 2:
        return
    tol = float(lcfg.get("voxel_size_tolerance_mm", 0.05))
    geo = {t["tp"]: fsio.recon_input_geometry(Path(t["cross_dir"])) if t["cross_dir"] else None for t in tps}
    missing = [tp for tp, g in geo.items() if g is None]
    if missing:
        add("acquisition_settings_match", False,
            f"input scan settings not found in the cross-sectional recon-all.log for {missing}; "
            "cannot check whether the scans were acquired the same way", "warning")
        return
    desc = "; ".join(f"{tp}: {g.label()}" for tp, g in geo.items())
    by_axis = {tp: g.voxel_by_axis() for tp, g in geo.items()}
    if all(by_axis.values()):
        first = next(iter(by_axis.values()))
        diffs = sorted({ax for v in by_axis.values() for ax in v if abs(v[ax] - first[ax]) > tol})
        how = f"voxel size differs along {', '.join(diffs)}" if diffs else ""
    else:   # orientation missing or oblique: compare the sorted sizes only
        first = sorted(next(iter(geo.values())).voxel_mm)
        diffs = [tp for tp, g in geo.items() if len(g.voxel_mm) != len(first)
                 or any(abs(a - b) > tol for a, b in zip(sorted(g.voxel_mm), first))]
        how = "voxel sizes differ (orientation unavailable, compared without axis)" if diffs else ""
    if diffs:
        add("acquisition_settings_match", False,
            f"{how} (tolerance {tol} mm). {desc}. Thickness change between these scans mixes brain change with "
            "acquisition change; interpret with caution.", "warning")
    else:
        add("acquisition_settings_match", True, f"same voxel size along each axis (tolerance {tol} mm). {desc}")


def change_table(thick: pd.DataFrame) -> pd.DataFrame:
    """Per region: baseline→follow-up change, percent change, annualized change and (≥3 tps) OLS slope.

    Requires a single processing stream; raises otherwise.
    """
    if thick.empty:
        return pd.DataFrame()
    if (thick["stream"].nunique(dropna=False) != 1 or thick["base"].nunique(dropna=False) != 1
            or thick["build"].nunique(dropna=False) != 1 or thick["build"].isna().any()
            or (thick["build"].astype(str).str.strip() == "").any()):
        raise ValueError("incompatible or unknown processing streams/bases/builds: change not computed")
    all_tps = set(thick["timepoint"])
    rows = []
    for (subj, h, reg), g in thick.groupby(["subject", "hemisphere", "region"]):
        g = g.assign(d=pd.to_datetime(g["acquisition_date"])).sort_values("d")
        if set(g["timepoint"]) != all_tps or g["timepoint"].duplicated().any():
            raise ValueError(f"{h}.{reg}: not measured exactly once at every time point; change would use a "
                             "different baseline/follow-up than other regions")
        t0, t1 = g.iloc[0], g.iloc[-1]
        years = (t1["d"] - t0["d"]).days / 365.25
        if years <= 0:
            continue
        dlt = t1["mean_thickness_mm"] - t0["mean_thickness_mm"]
        yrs = ((g["d"] - t0["d"]).dt.days / 365.25).to_numpy()
        slope = float(np.polyfit(yrs, g["mean_thickness_mm"].to_numpy(float), 1)[0]) if len(g) >= 3 else np.nan
        rows.append({"subject": subj, "hemisphere": h, "region": reg, "stream": t0["stream"],
                     "baseline_tp": t0["timepoint"], "followup_tp": t1["timepoint"], "n_timepoints": len(g),
                     "baseline_date": t0["acquisition_date"], "followup_date": t1["acquisition_date"],
                     "interval_years": years, "baseline_mm": t0["mean_thickness_mm"], "followup_mm": t1["mean_thickness_mm"],
                     "absolute_change_mm": dlt, "percent_change": 100 * dlt / t0["mean_thickness_mm"],
                     "annualized_change_mm_per_year": dlt / years,
                     "annualized_percent_change": 100 * dlt / t0["mean_thickness_mm"] / years,
                     "ols_slope_mm_per_year": slope})
    return pd.DataFrame(rows)


def run_subject(cfg: dict, subject: str) -> dict[str, Any]:
    out = output_dir(cfg, subject, "longitudinal")
    from .exports import write_table
    th = thickness_table(cfg, subject, "longitudinal")
    q = qc(cfg, subject, th)
    ch = pd.DataFrame()
    blocking = q[(~q["passed"]) & (q["severity"] == "error")]
    if blocking.empty and len(th):
        ch = change_table(th)
    write_table(th, out / "longitudinal_thickness.csv", cfg, parameters=cfg.get("longitudinal"))
    write_table(ch, out / "longitudinal_change.csv", cfg, parameters=cfg.get("longitudinal"),
                extra={"computed": bool(len(ch)), "blocking_checks": blocking["check"].tolist()})
    write_table(q, out / "longitudinal_qc.csv", cfg)
    return {"thickness": th, "change": ch, "qc": q, "blocking": blocking, "generated_at": now_iso()}
