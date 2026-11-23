"""Export helpers: every table is written with a ``.provenance.json`` sidecar."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import asymmetry, thickness
from .config import output_dir
from .provenance import file_record, now_iso, write_sidecar

log = logging.getLogger(__name__)


def write_table(df: pd.DataFrame, path: Path, cfg: dict, inputs: list[dict] | None = None,
                parameters: dict | None = None, extra: dict | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    write_sidecar(path, cfg, inputs, parameters, {"n_rows": int(len(df)), **(extra or {})})
    return path


def write_json(obj: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default))
    return path


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def run_thickness(cfg: dict, subject: str, recon_dir: str | Path) -> dict[str, Any]:
    """Module A for one subject: write the four thickness outputs. Returns paths and summary info."""
    out = output_dir(cfg, subject, "thickness")
    recon = Path(recon_dir)
    hemis: dict[str, thickness.HemiData] = {}
    errors: list[str] = []
    for h in ("lh", "rh"):
        try:
            hemis[h] = thickness.load_hemisphere(recon, h, cfg)
        except thickness.ReconstructionError as e:
            errors.append(str(e))
    regional = thickness.regional_thickness(subject, recon, cfg, hemis)
    asym = asymmetry.hemispheric_asymmetry(regional)
    summary = thickness.patient_summary(subject, recon, hemis, regional)

    do_hash = cfg.get("freesurfer", {}).get("hash_files", True)
    inputs = []
    for h, hd in hemis.items():
        inputs += [file_record(p, do_hash) for p in hd.files.values()]
    for h in ("lh", "rh"):
        sp = recon / "stats" / f"{h}.aparc.stats"
        if sp.exists():
            inputs.append(file_record(sp, do_hash))
    params = {"thickness": cfg.get("thickness", {}), "atlas": "Desikan-Killiany (aparc)"}
    extra = {"subject": subject, "recon_dir": str(recon), "errors": errors,
             "notes": "mean_thickness_mm/thickness_sd_mm/surface_area_mm2/vertex_count are FreeSurfer native "
                      "aparc.stats values; computed_* columns are independent vertex-map summaries."}
    paths = {
        "regional": write_table(regional, out / "regional_thickness.csv", cfg, inputs, params, extra),
        "asymmetry": write_table(asym, out / "hemispheric_asymmetry.csv", cfg, inputs, params,
                                 {**extra, "li_convention": asymmetry.LI_CONVENTION}),
        "summary": write_table(summary, out / "patient_thickness_summary.csv", cfg, inputs, params, extra),
    }
    if hemis:
        npz = out / "vertex_thickness.npz"
        np.savez_compressed(npz, **thickness.vertex_arrays(subject, hemis))
        write_sidecar(npz, cfg, inputs, params, extra)
        paths["vertex"] = npz
        consistency = pd.DataFrame([c for hd in hemis.values() for c in hd.consistency])
        paths["consistency"] = write_table(consistency, out / "vertex_consistency_checks.csv", cfg, inputs, params,
                                           extra)
    return {"paths": {k: str(v) for k, v in paths.items()}, "errors": errors, "n_regions": int(len(regional)),
            "generated_at": now_iso()}


def cohort_table(cfg: dict, subjects: list[str], name: str, sub: str = "thickness") -> pd.DataFrame:
    """Concatenate a per-subject output table across subjects (those that exist)."""
    frames = []
    for s in subjects:
        p = output_dir(cfg, s, sub, create=False) / name
        if p.exists():
            frames.append(pd.read_csv(p))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
