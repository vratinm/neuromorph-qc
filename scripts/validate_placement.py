"""End-to-end check of automatic placement against the validated deliverables (``<subject>_electrodes_MNI.csv``).

The reference is each subject's deliverable ``native_x/y/z`` (T1 scanner RAS). The script first confirms that
space by comparing it with YAEL's saved ``electrodes.csv`` converted to scanner RAS (``deliverable_vs_yael_mm``).

For each subject: find the CT lines, take the naming suggestion exactly as the page offers it, place every shaft,
and compare each contact with the hand placement of the same shaft and contact number. Also places each shaft on
its correct line (the line closest to the hand contacts) to separate naming errors from placement errors.

Read-only on subject data: writes only ``outputs/validation/``. Hand placements are the reference.

    .venv/bin/python scripts/validate_placement.py NM27 NM28 ...
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from urneuro import placement as pm
from urneuro.config import PROJECT_ROOT, expand, load_config
from urneuro.freesurfer_io import read_lut
from urneuro.placement.naming import PlanShaft, read_plan
import csv

DATA = Path("~/rave_data/data_dir/YAEL").expanduser()
RAW = Path("~/rave_data/raw_dir").expanduser()


def seg_dist(P: np.ndarray, a: np.ndarray, b: np.ndarray, ext: float = 10.0) -> np.ndarray:
    """Distance of points P to segment a-b extended by ``ext`` mm at both ends."""
    u = (b - a) / np.linalg.norm(b - a)
    L = np.linalg.norm(b - a)
    t = np.clip((P - a) @ u, -ext, L + ext)
    return np.linalg.norm(P - (a + t[:, None] * u), axis=1)


def plan_for(cfg: dict, subject: str, hand: pd.DataFrame) -> tuple[list[PlanShaft], str]:
    sheets = (cfg.get("electrodes", {}) or {}).get("implant_sheets", {}) or {}
    edf, tg = expand(sheets.get("edf_channels"), subject), expand(sheets.get("targets"), subject)
    if edf and edf.exists():
        return pm.read_plan(edf, tg if tg and tg.exists() else None), "edf_channels.tsv"
    tgt, ent = {}, {}
    if tg and tg.exists():                                   # the subject's own map, when there is one
        for r in csv.DictReader(open(tg), delimiter="\t"):
            tgt[r["shaft"].strip()] = (r.get("clinical_target") or "").strip()
            ent[r["shaft"].strip()] = (r.get("entry") or "").strip()
    plan = []
    for s, g in hand.groupby("LabelPrefix", sort=False):
        g = g.sort_values("ContactOrder")
        plan.append(PlanShaft(str(s), len(g), [int(x) for x in g["Electrode"]], tgt.get(str(s), ""), ent.get(str(s), "")))
    return plan, "deliverable letters and counts (no edf_channels.tsv)" + ("" if tgt else ", no targets.tsv")


def run(subject: str, cfg: dict, lut: dict) -> pd.DataFrame:
    yael = pd.read_csv(DATA / subject / "rave" / "meta" / "electrodes.csv")
    recon = RAW / subject / "rave-imaging" / "fs"
    ct = pm.load_ct(cfg, subject, recon, lut)
    dl = pd.read_csv(DATA / subject / "deliverables" / f"{subject}_electrodes_MNI.csv")
    # reference rows in YAEL's column names, coordinates from the deliverable (scanner RAS)
    hand = pd.DataFrame({"LabelPrefix": dl["shaft"].astype(str), "ContactOrder": dl["contact"].astype(int),
                         "Electrode": dl["edf_channel"], "R": dl["native_x"], "A": dl["native_y"], "S": dl["native_z"]})
    yk = yael.assign(label=yael["LabelPrefix"].astype(str) + yael["ContactOrder"].astype(str)).set_index("label")
    ys = ct.to_scanner(yk.loc[dl["label"], ["Coord_x", "Coord_y", "Coord_z"]].to_numpy(float))
    space_check = np.linalg.norm(ys - dl[["native_x", "native_y", "native_z"]].to_numpy(float), axis=1)
    plan, plan_src = plan_for(cfg, subject, hand)
    t0 = time.time()
    lines = pm.find_shaft_lines(ct)
    rows_s = {r["shaft"]: r for r in pm.suggest(ct, lines, plan)}       # blind: the subject's map only
    sugg = {k: r.get("ct_line") for k, r in rows_s.items()}
    ref = {str(s): g.sort_values("ContactOrder")[["R", "A", "S"]].to_numpy(float) for s, g in hand.groupby("LabelPrefix")}
    from_ref = {r["shaft"]: r for r in pm.assign_from_reference(lines, plan, ref, "deliverable")}
    rows = []
    for ps in plan:
        h = hand[hand["LabelPrefix"].astype(str) == ps.shaft].sort_values("ContactOrder")
        H = h[["R", "A", "S"]].to_numpy(float)
        d_line = [float(np.median(seg_dist(H, ln.deep, ln.entry))) for ln in lines] if len(H) else []
        true_j = int(np.argmin(d_line)) if d_line else None
        sj = sugg.get(ps.shaft)
        sj = None if sj is None or (isinstance(sj, float) and np.isnan(sj)) else int(sj)
        row = dict(subject=subject, reference="deliverables native (scanner RAS)",
                   deliverable_vs_yael_mm=round(float(space_check.max()), 3), shaft=ps.shaft, contacts_plan=ps.n, contacts_hand=len(h), plan_from=plan_src,
                   n_lines=len(lines), correct_line=true_j,
                   correct_line_offset_mm=round(min(d_line), 2) if d_line else np.nan,
                   suggested_line=sj, naming_ok=(sj == true_j) if sj is not None else False,
                   suggest_confidence=rows_s.get(ps.shaft, {}).get("confidence"),
                   suggest_reason=rows_s.get(ps.shaft, {}).get("reason"),
                   target=ps.target, reference_line=from_ref.get(ps.shaft, {}).get("ct_line"),
                   reference_ok=from_ref.get(ps.shaft, {}).get("ct_line") == true_j)
        for tag, j in (("suggested", sj), ("correct", true_j)):
            if j is None or len(h) != ps.n:
                continue
            pl = pm.place_shaft(ct, lines[j].deep, lines[j].entry, ps.n, ps.shaft)
            d = np.linalg.norm(pl.scanner - H, axis=1)
            row.update({f"{tag}_median_mm": round(float(np.median(d)), 2), f"{tag}_max_mm": round(float(d.max()), 2),
                        f"{tag}_within1mm": int((d <= 1.0).sum()), f"{tag}_estimated": pl.estimated})
        rows.append(row)
    print(f"{subject}: {len(lines)} lines, {len(plan)} shafts, {time.time() - t0:.0f} s", flush=True)
    return pd.DataFrame(rows)


def main(subjects: list[str]) -> None:
    cfg = load_config(None, local=True)
    lut = read_lut(cfg.get("freesurfer", {}).get("home"))
    out = PROJECT_ROOT / "outputs" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for s in subjects:
        try:
            res.append(run(s, cfg, lut))
        except Exception as e:  # noqa: BLE001 - one subject failing should not stop the rest
            print(f"{s}: FAILED {type(e).__name__}: {e}", flush=True)
    df = pd.concat(res, ignore_index=True)
    p = out / f"placement_vs_deliverables_{time.strftime('%Y%m%d_%H%M')}.csv"
    df.to_csv(p, index=False)
    print(f"wrote {p}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["NM27", "NM28", "NM29", "NM30", "NM31", "NM32", "NM36"])
