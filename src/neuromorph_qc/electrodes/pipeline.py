"""Electrode workflow for one subject: import → validate transforms → map → geodesic thickness → geometry.

Outputs (``outputs/<subject>/electrodes[/<tag>]/``):
``electrode_mapping.csv``, ``electrode_mapping_qc.csv``, ``coordinate_transform_log.json``,
``contact_thickness_qc.csv``, ``shaft_geometry_qc.csv``, ``contact_geometry_qc.csv``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import expand, output_dir, subject_cfg
from ..exports import write_json, write_table
from ..provenance import file_record, now_iso
from . import coordinates, geometry, importers, mapping

log = logging.getLogger(__name__)

_SS_CACHE: dict[tuple, mapping.SubjectSurfaces] = {}
_SS_CACHE_MAX = 4

# Every file SubjectSurfaces.load can read; their size and modification time are part of the cache key.
FINGERPRINT_FILES = [f"surf/{h}.{n}" for h in ("lh", "rh") for n in ("white", "pial", "pial.T1", "pial.T2",
                                                                       "pial.FLAIR", "thickness", "area")] + \
    [f"label/{h}.aparc.annot" for h in ("lh", "rh")] + ["mri/orig.mgz", "mri/ribbon.mgz", "mri/aseg.mgz"]
SCIENTIFIC_SECTIONS = ("thickness", "mapping", "geodesic")


def recon_fingerprint(recon_dir: str | Path) -> tuple:
    """(resolved path, (file, size, mtime_ns) for every input) — changes whenever an input file changes."""
    r = Path(recon_dir).resolve()
    out = []
    for rel in FINGERPRINT_FILES:
        q = r / rel
        try:
            st = q.stat()
            out.append((rel, st.st_size, st.st_mtime_ns))
        except OSError:
            out.append((rel, None, None))
    return (str(r), tuple(out))


def settings_key(cfg: dict) -> str:
    import json
    return json.dumps({k: cfg.get(k) for k in SCIENTIFIC_SECTIONS + ("freesurfer",)}, sort_keys=True, default=str)


def surfaces(cfg: dict, recon_dir: str) -> mapping.SubjectSurfaces:
    """Loaded surfaces/graphs, cached by input-file fingerprints and every scientific setting."""
    key = (recon_fingerprint(recon_dir), settings_key(cfg))
    if key not in _SS_CACHE:
        while len(_SS_CACHE) >= _SS_CACHE_MAX:
            _SS_CACHE.pop(next(iter(_SS_CACHE)))
        _SS_CACHE[key] = mapping.SubjectSurfaces.load(recon_dir, cfg)
    return _SS_CACHE[key]


def primary_source(cfg: dict, subject: str) -> tuple[Path, str] | None:
    for src in (cfg.get("electrodes", {}) or {}).get("sources", []) or []:
        p = expand(src["path"], subject)
        if p and p.exists():
            return p, src.get("format")
    return None


def run_subject(cfg: dict, rec, contacts_path: str | Path | None = None, fmt: str | None = None,
                tag: str | None = None, write: bool = True, **import_kw) -> dict[str, Any]:
    if contacts_path is None:
        src = primary_source(cfg, rec.subject)
        if src is None:
            raise FileNotFoundError(f"{rec.subject}: no electrode coordinate source available")
        contacts_path, fmt = src
    cs = importers.load_contacts(contacts_path, fmt, subject=rec.subject, cfg=cfg, **import_kw)
    dups = sorted(set(cs.table.loc[cs.table["contact_id"].duplicated(keep=False), "contact_id"]))
    if dups:
        raise importers.DuplicateContacts(f"{contacts_path}: duplicate contact IDs {dups}; resolve them in the "
                                          "source table before mapping (contact identity would be ambiguous)")
    ecfg = cfg.get("electrodes", {})
    frame = coordinates.SubjectFrame.from_recon(rec.recon_dir, cfg.get("freesurfer", {}).get("home"),
                                                cfg.get("freesurfer", {}).get("hash_files", True))
    P = cs.table[["x", "y", "z"]].to_numpy(float)
    tlog: dict[str, Any] = {"subject": rec.subject, "generated_at": now_iso(), "convention": coordinates.CONVENTION,
                            "input": {"file": file_record(contacts_path), "format": cs.fmt, "declared_space": cs.space,
                                      "notes": cs.notes, **cs.metadata},
                            "subject_frame": frame.record(), "native_space": coordinates.NATIVE}
    try:
        Pn, chain = coordinates.to_native(P, cs.space, frame)
        tlog["transform_chain"] = chain
        tlog["status"] = "resolved"
    except coordinates.UnsupportedTransform as e:
        Pn = np.full_like(P, np.nan)
        tlog["transform_chain"] = []
        tlog["status"] = f"unresolved: {e}"
    # validation: inverse round trip and independent landmark coordinates
    if tlog["status"] == "resolved" and cs.space != coordinates.NATIVE:
        back = coordinates.apply(frame.matrix(coordinates.NATIVE, cs.space), Pn)
        ok = np.isfinite(P).all(1)
        tlog["inverse_roundtrip_max_mm"] = float(np.max(np.linalg.norm(back[ok] - P[ok], axis=1))) if ok.any() else None
    tlog["landmark_checks"] = []
    for alt_space, alt in cs.alternates.items():
        chk = coordinates.landmark_check(P, cs.space, alt[["x", "y", "z"]].to_numpy(float), alt_space, frame,
                                         float(ecfg.get("landmark_tolerance_mm", 0.05)))
        tlog["landmark_checks"].append(chk)
    transform_ok = tlog["status"] == "resolved" and all(c["passed"] for c in tlog["landmark_checks"])
    if not transform_ok and tlog["status"] == "resolved" and tlog["landmark_checks"]:
        tlog["status"] = "resolved but landmark check FAILED: contacts not used for thickness"
        Pn = np.full_like(P, np.nan)

    table = cs.table.copy()
    table["x_native"], table["y_native"], table["z_native"] = Pn[:, 0], Pn[:, 1], Pn[:, 2]
    table["native_space"] = coordinates.NATIVE
    ss = surfaces(cfg, rec.recon_dir)
    manual_excl = (subject_cfg(cfg, rec.subject).get("manual_exclusions") or {})
    mapped = mapping.map_contacts(ss, table, Pn, cfg, manual_excl)
    shafts, contact_geo = geometry.shaft_geometry(table, cfg.get("geometry", {}))
    full = table.merge(mapped, on="contact_id", how="left", validate="one_to_one")
    if len(contact_geo):
        full = full.merge(contact_geo.drop(columns=["shaft", "contact_number"]), on="contact_id", how="left",
                          validate="one_to_one")
    if len(full) != len(table):
        raise RuntimeError(f"row count changed during mapping ({len(table)} -> {len(full)})")
    full["applied_transform"] = (f"{cs.space}→{coordinates.NATIVE}" if tlog["status"] == "resolved"
                                 else tlog["status"])
    full["qc_status"] = np.select(
        [full["missingness"].eq("coordinate_transformation_unresolved"), ~full["eligible"].astype(bool),
         full["qc_flags"].fillna("").ne("") | full.get("geometry_flags", pd.Series("", index=full.index)).fillna("").ne("")],
        ["unresolved", "excluded", "warning"], "pass")
    qc = _mapping_qc(full, tlog)
    out_info = {"summary": _summary(full, shafts, tlog), "mapping": full, "qc": qc, "shafts": shafts,
                "transform_log": tlog, "contacts": cs}
    if write:
        out = output_dir(cfg, rec.subject, "electrodes", *( [tag] if tag else []))
        params = {k: cfg.get(k) for k in ("mapping", "geodesic", "geometry", "electrodes")}
        inputs = [file_record(contacts_path), file_record(frame.orig_path)]
        cols_main = [c for c in [
            "subject", "contact_id", "shaft", "contact_number", "x", "y", "z", "space", "units", "x_native",
            "y_native", "z_native", "native_space", "applied_transform", "hemisphere", "nearest_vertex",
            "nearest_vertex_surface", "anatomical_region", "dist_mid_vertex_mm", "dist_mid_surface_mm",
            "dist_pial_mm", "dist_white_mm", "tissue_class", "tissue_label",
            *[c for c in full.columns if c.startswith("gm_fraction_")], "eligible",
            "local_thickness_mm", "thickness_summary_method", "geodesic_radius_mm", "geodesic_edge_scale",
            "disc_n_vertices", "disc_n_valid", "disc_valid_fraction", "disc_area_coverage",
            "missingness", "missingness_label", "missingness_reason", "qc_status", "qc_flags", "source_file",
            "source_row"] if c in full.columns]
        write_table(full[cols_main], out / "electrode_mapping.csv", cfg, inputs, params,
                    {"subject": rec.subject, "transform_status": tlog["status"]})
        write_table(qc, out / "electrode_mapping_qc.csv", cfg, inputs, params)
        write_json(tlog, out / "coordinate_transform_log.json")
        th_cols = [c for c in full.columns if c.startswith(("disc_", "thickness_", "euclid_", "geodesic_"))] + [
            "contact_id", "shaft", "hemisphere", "nearest_vertex", "anatomical_region", "dist_mid_vertex_mm",
            "local_thickness_mm", "nearest_vertex_thickness_mm", "coverage_ok", "eligible", "missingness",
            "missingness_reason"]
        write_table(full[[c for c in dict.fromkeys(th_cols) if c in full.columns]], out / "contact_thickness_qc.csv",
                    cfg, inputs, params)
        write_table(shafts, out / "shaft_geometry_qc.csv", cfg, inputs, params)
        write_table(contact_geo, out / "contact_geometry_qc.csv", cfg, inputs, params)
        out_info["output_dir"] = str(out)
    return out_info


def _mapping_qc(full: pd.DataFrame, tlog: dict) -> pd.DataFrame:
    rows = []
    for _, r in full.iterrows():
        checks = {
            "coordinates_present": not bool(r.get("coordinate_missing", False)),
            "transform_resolved": tlog["status"] == "resolved",
            "landmarks_agree": all(c["passed"] for c in tlog.get("landmark_checks", [])) if tlog.get("landmark_checks") else None,
            "hemisphere_consistent": "hemisphere" not in str(r.get("qc_flags", "")),
            "within_cortical_distance": r.get("missingness") != "too_far_from_cortex",
            "cortical_tissue": r.get("missingness") != "deep_or_white_matter",
            "geodesic_coverage_ok": (bool(r.get("coverage_ok")) if pd.notna(r.get("coverage_ok")) else None),
            "geometry_ok": not bool(str(r.get("geometry_flags", "") or "").strip()),
        }
        rows.append({"contact_id": r["contact_id"], "shaft": r.get("shaft"), **checks,
                     "qc_status": r["qc_status"], "missingness": r.get("missingness"),
                     "flags": "; ".join(x for x in [str(r.get("qc_flags") or ""), str(r.get("geometry_flags") or "")]
                                        if x and x != "nan")})
    return pd.DataFrame(rows)


def _summary(full: pd.DataFrame, shafts: pd.DataFrame, tlog: dict) -> dict[str, Any]:
    lm = tlog.get("landmark_checks") or []
    return {
        "n_contacts": int(len(full)), "n_shafts": int(full["shaft"].nunique()),
        "n_localized": int((~full["coordinate_missing"]).sum()) if "coordinate_missing" in full else None,
        "n_eligible": int(full["eligible"].fillna(False).astype(bool).sum()),
        "n_with_thickness": int(full["local_thickness_mm"].notna().sum()) if "local_thickness_mm" in full else 0,
        "missingness": full["missingness"].replace("", np.nan).dropna().value_counts().to_dict(),
        "transform": tlog["status"],
        "landmark_max_error_mm": max((c["max_error_mm"] for c in lm if c["max_error_mm"] is not None), default=None),
        "shafts_with_geometry_flags": int((shafts["status"] != "ok").sum()) if len(shafts) else 0,
    }
