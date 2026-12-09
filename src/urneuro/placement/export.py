"""Write placement results: Urneuro table, YAEL plan, and the post-save EDF channel fix for YAEL.

YAEL hands each shaft's channels out in increasing order, so a shaft whose EDF channels are out of order
(NM32/NM36 shaft O: channels 11-13 carry O13-O15, channels 23-24 carry O11-O12) is saved with the wrong channel
numbers. :func:`fix_yael_channels` renumbers the saved files from the EDF plan (with a backup).
"""

from __future__ import annotations

import csv
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..provenance import file_record, write_sidecar
from .contacts import Placement
from .naming import PlanShaft


def placement_table(subject: str, placements: dict[str, Placement], plan: list[PlanShaft], ct, lines_used: dict[str, int],
                    reviewed: dict[str, str] | None = None) -> pd.DataFrame:
    rows = []
    ch = {p.shaft: p.channels for p in plan}
    for p in plan:
        pl = placements.get(p.shaft)
        if pl is None:
            continue
        tkr = ct.to_tkr(pl.scanner)
        for k in range(pl.n):
            rows.append(dict(subject=subject, contact_id=f"{p.shaft}{k + 1}", shaft=p.shaft, contact=k + 1,
                             edf_channel=ch[p.shaft][k], x=tkr[k, 0], y=tkr[k, 1], z=tkr[k, 2],
                             scanner_R=pl.scanner[k, 0], scanner_A=pl.scanner[k, 1], scanner_S=pl.scanner[k, 2],
                             space="fs_tkr_ras", method=pl.method, estimated=pl.estimated, ct_line=lines_used.get(p.shaft),
                             review=(reviewed or {}).get(p.shaft, "not reviewed")))
    return pd.DataFrame(rows)


def write_placement(cfg: dict, out_dir: Path, table: pd.DataFrame, shafts: pd.DataFrame, inputs: list[Path],
                    parameters: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "placement.csv"
    table.to_csv(p, index=False)
    shafts.to_csv(out_dir / "placement_shafts.csv", index=False)
    write_sidecar(p, cfg, inputs=[file_record(x, cfg.get("freesurfer", {}).get("hash_files", True)) for x in inputs if x and Path(x).exists()],
                  parameters=parameters, extra={"status": "AUTOMATIC PLACEMENT: review every shaft before use"})
    return p


def _backup(path: Path, tag: str) -> Path:
    b = path.with_name(f"{path.stem}_before_{tag}_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}")
    shutil.copy2(path, b)
    return b


SAVED_AGREE_MM = 3.0   # a shaft whose median contact is further than this from the saved localization disagrees


def compare_to_saved(table: pd.DataFrame, saved_csv: str | Path) -> pd.DataFrame:
    """Per shaft: median and largest distance (mm, tkrRAS) between the automatic contacts and YAEL's saved
    ``electrodes.csv``. A large median usually means the shaft was matched to another shaft's CT line."""
    saved = pd.read_csv(saved_csv)
    pos = {(str(r.LabelPrefix), int(r.ContactOrder)): np.array([r.Coord_x, r.Coord_y, r.Coord_z], float)
           for r in saved.itertuples()}
    rows = []
    for shaft, g in table.groupby("shaft", sort=False):
        d = [np.linalg.norm(np.array([r.x, r.y, r.z]) - pos[(shaft, int(r.contact))])
             for r in g.itertuples() if (shaft, int(r.contact)) in pos]
        rows.append(dict(shaft=shaft, matched=len(d), median_mm=round(float(np.median(d)), 2) if d else np.nan,
                         max_mm=round(float(np.max(d)), 2) if d else np.nan))
    out = pd.DataFrame(rows)
    out["agrees"] = out["median_mm"] <= SAVED_AGREE_MM
    return out


def write_yael_plan(plan_csv: str | Path, table: pd.DataFrame, allow_over_saved: bool = False) -> Path:
    """Fill Coord/OrigCoord (tkrRAS) of YAEL's electrodes_unsaved.csv; returns the backup path.

    Refuses when the subject already has a saved YAEL localization (``electrodes.csv`` beside the plan) unless
    ``allow_over_saved``: the plan is YAEL's working copy, and replacing it puts automatic positions over hand work.
    """
    plan_csv = Path(plan_csv)
    saved = plan_csv.with_name("electrodes.csv")
    if saved.exists() and not allow_over_saved:
        raise FileExistsError(f"{saved} exists: this subject already has a saved YAEL localization, so its working "
                              "plan is not overwritten")
    backup = _backup(plan_csv, "urneuro_placement")
    rows = list(csv.DictReader(open(plan_csv)))
    pos = {(r.shaft, int(r.contact)): r for r in table.itertuples()}
    missing = [f"{r['LabelPrefix']}{r['ContactOrder']}" for r in rows if (r["LabelPrefix"], int(r["ContactOrder"])) not in pos]
    if missing:
        raise ValueError(f"no placement for {missing[:8]}{'...' if len(missing) > 8 else ''}: place every planned shaft first")
    for r in rows:
        q = pos[(r["LabelPrefix"], int(r["ContactOrder"]))]
        for a, b in (("x", "Coord_x"), ("y", "Coord_y"), ("z", "Coord_z")):
            r[b] = repr(float(getattr(q, a)))
            if "Orig" + b in r:
                r["Orig" + b] = r[b]
    with open(plan_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return backup


def fix_yael_channels(meta_dir: str | Path, plan: list[PlanShaft]) -> dict:
    """After saving in YAEL: set each contact's Electrode number to its EDF channel (electrodes.csv and
    electrodes_in_ct.csv), keeping positions. Returns what changed; writes nothing if all are already right."""
    meta_dir = Path(meta_dir)
    e_path, c_path = meta_dir / "electrodes.csv", meta_dir / "electrodes_in_ct.csv"
    want = {(p.shaft, k + 1): ch for p in plan for k, ch in enumerate(p.channels)}
    # plain csv keeps every other cell exactly as YAEL wrote it (NA, TRUE/FALSE, numbers)
    e_rows = list(csv.DictReader(open(e_path)))
    new = [want.get((r["LabelPrefix"], int(r["ContactOrder"]))) for r in e_rows]
    if any(v is None for v in new):
        raise ValueError("saved contacts not in the EDF plan: " + ", ".join(
            f"{r['LabelPrefix']}{r['ContactOrder']}" for r, v in zip(e_rows, new) if v is None)[:200])
    mapping = {int(r["Electrode"]): int(v) for r, v in zip(e_rows, new) if int(r["Electrode"]) != int(v)}
    if not mapping:
        return {"changed": 0}

    def rewrite(path: Path, fix) -> None:
        rows = list(csv.DictReader(open(path)))
        for r in rows:
            r["Electrode"] = str(fix(int(r["Electrode"])))
        rows.sort(key=lambda r: int(r["Electrode"]))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    backups = [str(_backup(e_path, "channel_fix"))]
    rewrite(e_path, lambda v: mapping.get(v, v))
    if c_path.exists():
        backups.append(str(_backup(c_path, "channel_fix")))
        rewrite(c_path, lambda v: mapping.get(v, v))
    return {"changed": len(mapping), "mapping": mapping, "backups": backups}
