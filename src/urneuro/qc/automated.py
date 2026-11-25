"""Module B1: automated reconstruction checks.

Every check produces a row: ``passed`` (bool), ``severity`` (error | warning | info) and a detail string.
*Error* = a definite defect in the files (missing, unreadable, inconsistent, wrong space).
*Warning* = something an expert should look at; it does not mean the reconstruction failed.
Automated results never set the manual QC status.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

from .. import freesurfer_io as fsio
from .. import thickness as thk
from ..provenance import now_iso

log = logging.getLogger(__name__)

DK_REGIONS = [
    "bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "cuneus", "entorhinal", "fusiform",
    "inferiorparietal", "inferiortemporal", "isthmuscingulate", "lateraloccipital", "lateralorbitofrontal",
    "lingual", "medialorbitofrontal", "middletemporal", "parahippocampal", "paracentral", "parsopercularis",
    "parsorbitalis", "parstriangularis", "pericalcarine", "postcentral", "posteriorcingulate", "precentral",
    "precuneus", "rostralanteriorcingulate", "rostralmiddlefrontal", "superiorfrontal", "superiorparietal",
    "superiortemporal", "supramarginal", "frontalpole", "temporalpole", "transversetemporal", "insula",
]


class Checks:
    def __init__(self, subject: str):
        self.subject = subject
        self.rows: list[dict[str, Any]] = []

    def add(self, category: str, check: str, passed: bool, severity: str, detail: str = "",
            hemi: str = "", value: Any = None, threshold: Any = None) -> None:
        self.rows.append({"subject": self.subject, "category": category, "check": check, "hemi": hemi,
                          "passed": bool(passed), "severity": severity, "value": value, "threshold": threshold,
                          "detail": detail, "checked_at": now_iso()})

    def frame(self) -> pd.DataFrame:
        cols = ["subject", "category", "check", "hemi", "passed", "severity", "value", "threshold", "detail",
                "checked_at"]
        return pd.DataFrame(self.rows, columns=cols)


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def surface_volume_alignment(hd: thk.HemiData, ribbon: np.ndarray, tkr: np.ndarray, offset_mm: float = 1.0,
                             n_sample: int = 20000, seed: int = 0) -> dict[str, float]:
    """Independent check of the surface-RAS → voxel transform.

    Points ``offset_mm`` inside the white surface (against the outward normal) should be white matter in
    ``ribbon.mgz`` and points ``offset_mm`` outside should be cortex. With a wrong transform these fractions
    collapse towards chance. Only valid (cortical) vertices are sampled.
    """
    wm_code, gm_code = (2, 3) if hd.hemi == "lh" else (41, 42)
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(hd.valid)
    if idx.size > n_sample:
        idx = rng.choice(idx, n_sample, replace=False)
    nrm = vertex_normals(hd.white.vertices, hd.white.faces)[idx]
    # orientation: FreeSurfer faces are ordered so that normals point outward; verify against pial
    outward = np.sign(np.nanmedian(np.einsum("ij,ij->i", hd.pial.vertices[idx] - hd.white.vertices[idx], nrm)))
    nrm = nrm * (outward if outward != 0 else 1.0)
    inv = np.linalg.inv(tkr)

    def lab(P: np.ndarray) -> np.ndarray:
        ijk = np.rint((inv @ np.c_[P, np.ones(len(P))].T).T[:, :3]).astype(int)
        ok = np.all((ijk >= 0) & (ijk < np.array(ribbon.shape[:3])), axis=1)
        out = np.full(len(P), -1)
        out[ok] = ribbon[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        return out

    w = hd.white.vertices[idx]
    inside = lab(w - offset_mm * nrm)
    outside = lab(w + offset_mm * nrm)
    return {"frac_inside_is_wm": float(np.mean(inside == wm_code)),
            "frac_outside_is_cortex": float(np.mean(outside == gm_code)), "n": int(idx.size),
            "normals_flipped": bool(outward < 0)}


def _later_run_modified(recon: Path) -> tuple[str | None, list[str]]:
    """If an IsRunning lock exists, return its DATE and the required outputs modified after it."""
    locks = sorted((recon / "scripts").glob("IsRunning*"))
    if not locks:
        return None, []
    txt = locks[0].read_text(errors="replace")
    m = re.search(r"^DATE\s+(.+)$", txt, flags=re.M)
    if not m:
        return None, []
    raw = m.group(1).strip()
    when = None
    for fmt in ("%a %b %d %H:%M:%S %Z %Y", "%a %b %d %H:%M:%S %Y"):
        try:
            when = datetime.strptime(re.sub(r"\s+", " ", raw), fmt)
            break
        except ValueError:
            continue
    if when is None:
        try:
            parts = raw.split()
            when = datetime.strptime(" ".join(parts[:4] + parts[-1:]), "%a %b %d %H:%M:%S %Y")
        except (ValueError, IndexError):
            return raw, []
    modified = []
    for rel in fsio.required_files() + ["surf/lh.pial.T1", "surf/rh.pial.T1"]:
        p = recon / rel
        if p.exists() and datetime.fromtimestamp(p.stat().st_mtime) > when:
            modified.append(rel)
    return raw, modified


def run_checks(cfg: dict, rec) -> pd.DataFrame:
    """All automated checks for one discovered subject (``discovery.SubjectRecord``)."""
    q = cfg.get("qc", {})
    C = Checks(rec.subject)
    recon = Path(rec.recon_dir)

    # ---- 1. completeness (from discovery)
    sev = {"Complete": "info", "Unknown": "warning"}.get(rec.recon_status, "error")
    C.add("completeness", "recon_status", rec.recon_status == "Complete", sev,
          f"{rec.recon_status}: {'; '.join(rec.recon_status_reasons)}", value=rec.recon_status)
    for f in rec.missing_files:
        C.add("completeness", "required_file_present", False, "error", f"missing {f}")
    for f in rec.empty_files:
        C.add("completeness", "required_file_readable", False, "error", f"empty/unreadable {f}")
    for w in rec.recon_warnings:
        C.add("completeness", "recon_log_warning", False, "warning", w)
    if rec.recon_status == "Missing":
        return C.frame()
    C.add("provenance", "recon_freesurfer_version", rec.recon_fs_version is not None, "info",
          rec.recon_build_stamp or "no build stamp", value=rec.recon_fs_version)
    if any("IsRunning" in w for w in rec.recon_warnings):
        when, modified = _later_run_modified(recon)
        C.add("completeness", "outputs_unchanged_since_later_run", not modified, "warning",
              (f"later run started {when}; " + (f"{len(modified)} required output(s) modified after it: "
                                                f"{', '.join(modified[:6])}" if modified else
                                                "no required output has a modification time after it")),
              value=len(modified))

    # ---- 2. volumes on a common grid
    geos: dict[str, fsio.VolumeGeometry] = {}
    for v in ("orig", "brain", "aseg", "ribbon", "T1"):
        p = recon / "mri" / f"{v}.mgz"
        if not p.exists():
            continue
        try:
            geos[v] = fsio.read_volume_geometry(p)
        except Exception as e:  # noqa: BLE001
            C.add("readability", "volume_readable", False, "error", f"mri/{v}.mgz: {e}")
    if "orig" in geos:
        o = geos["orig"]
        conformed = o.shape == (256, 256, 256) and np.allclose(o.zooms, 1.0)
        C.add("volumes", "orig_conformed_256_1mm", conformed, "warning" if not conformed else "info",
              f"shape {o.shape}, voxel {o.zooms}, orientation {''.join(o.axcodes)}")
        for v, g in geos.items():
            if v == "orig":
                continue
            same = g.shape == o.shape and np.allclose(g.vox2ras, o.vox2ras, atol=1e-4)
            C.add("volumes", "same_grid_as_orig", same, "error", f"mri/{v}.mgz vs orig.mgz", hemi="", value=v)

    # ---- 3. per-hemisphere surfaces, thickness, labels
    hemis: dict[str, thk.HemiData] = {}
    for h in fsio.HEMIS:
        try:
            hd = thk.load_hemisphere(recon, h, cfg)
        except thk.ReconstructionError as e:
            C.add("readability", "hemisphere_loadable", False, "error", str(e), hemi=h)
            continue
        hemis[h] = hd
        C.add("readability", "hemisphere_loadable", True, "info", f"{hd.n_vertices} vertices", hemi=h)
        for c in hd.consistency:
            C.add("consistency", c["check"], c["passed"], c["severity"] if not c["passed"] else "info",
                  c["detail"], hemi=h)
        th = hd.thickness
        nonfinite = int((~np.isfinite(th)).sum())
        C.add("values", "thickness_finite", nonfinite == 0, "error", f"{nonfinite} nonfinite values", h, nonfinite, 0)
        # cortex mask: ?h.cortex.label when present, else vertices with an assigned, non-medial DK label
        cl = recon / "label" / f"{h}.cortex.label"
        if cl.exists():
            labelled = np.zeros(hd.n_vertices, bool)
            labelled[nib.freesurfer.read_label(str(cl))] = True
            mask_src = f"{h}.cortex.label"
        else:
            invalid = set(cfg.get("thickness", {}).get("invalid_labels", []))
            labelled = (hd.annot.labels >= 0) & ~np.isin(hd.label_names(), list(invalid))
            mask_src = "assigned aparc labels"
        lo, hi = q.get("vertex_thickness_plausible_mm", [0.5, 4.95])
        tl = th[labelled & np.isfinite(th)]
        frac_out = float(np.mean((tl < lo) | (tl > hi))) if tl.size else np.nan
        thr = q.get("max_frac_implausible_vertices", 0.02)
        C.add("values", "vertex_thickness_plausible", frac_out <= thr, "warning",
              f"{frac_out:.4f} of cortex vertices ({mask_src}) outside [{lo}, {hi}] mm", h, round(frac_out, 5), thr)
        zero = float(np.mean(tl <= 0)) if tl.size else np.nan
        zthr = q.get("max_frac_zero_thickness_in_cortex", 0.005)
        C.add("values", "zero_thickness_in_labelled_cortex", zero <= zthr, "warning",
              f"{zero:.4f} of cortex vertices ({mask_src}) have thickness ≤ 0", h, round(zero, 5), zthr)
        above = int((th > cfg.get("thickness", {}).get("valid_range_mm", [0, 5])[1]).sum())
        C.add("values", "thickness_above_cap", above == 0, "warning",
              f"{above} vertices above the configured maximum (FreeSurfer default cap 5 mm)", h, above, 0)
        # surfaces belong to this volume: bounding box inside orig grid and c_ras matches
        if "orig" in geos:
            o = geos["orig"]
            inv = np.linalg.inv(o.vox2ras_tkr)
            for sname, surf in (("white", hd.white), ("pial", hd.pial)):
                ijk = (inv @ np.c_[surf.vertices, np.ones(surf.n_vertices)].T).T[:, :3]
                inside = float(np.mean(np.all((ijk >= -0.5) & (ijk <= np.array(o.shape) - 0.5), axis=1)))
                C.add("space", f"{sname}_inside_volume", inside > 0.999, "error",
                      f"{inside:.4f} of {sname} vertices inside the orig.mgz grid (surface RAS)", h, round(inside, 4))
                cras = surf.meta.get("cras")
                if cras is not None:
                    o_img = nib.load(str(recon / "mri" / "orig.mgz"))
                    c_ras = np.asarray(o_img.header["Pxyz_c"], float)
                    dc = float(np.linalg.norm(np.asarray(cras, float) - c_ras))
                    C.add("space", f"{sname}_cras_matches_orig", dc < 1e-3, "error",
                          f"surface volume-geometry c_ras differs from orig.mgz c_ras by {dc:.4f} mm", h, round(dc, 5))
    if len(hemis) == 2:
        xl, xr = hemis["lh"].white.vertices[:, 0].mean(), hemis["rh"].white.vertices[:, 0].mean()
        C.add("space", "hemisphere_sides", xl < xr, "error",
              f"mean x: lh {xl:.1f} mm, rh {xr:.1f} mm (RAS: left is negative x)")

    # ---- 4. alignment of surfaces with the segmentation (independent transform check)
    rp = recon / "mri" / "ribbon.mgz"
    if rp.exists() and hemis:
        rib_img = nib.load(str(rp))
        rib = np.asanyarray(rib_img.dataobj)
        tkr = np.asarray(rib_img.header.get_vox2ras_tkr())
        for h, hd in hemis.items():
            a = surface_volume_alignment(hd, rib, tkr)
            ok = a["frac_inside_is_wm"] >= 0.85 and a["frac_outside_is_cortex"] >= 0.85
            bad = a["frac_inside_is_wm"] < 0.6 or a["frac_outside_is_cortex"] < 0.6
            C.add("space", "surface_ribbon_alignment", ok, "error" if bad else "warning",
                  f"1 mm inside white surface = WM in ribbon.mgz for {a['frac_inside_is_wm']:.3f}; 1 mm outside = "
                  f"cortex for {a['frac_outside_is_cortex']:.3f} (n={a['n']})", h,
                  round(min(a["frac_inside_is_wm"], a["frac_outside_is_cortex"]), 3), 0.85)

    # ---- 5. parcellation and native statistics
    lo_r, hi_r = q.get("regional_thickavg_plausible_mm", [1.2, 4.2])
    lo_h, hi_h = q.get("hemisphere_mean_thickness_mm", [1.8, 3.2])
    for h in fsio.HEMIS:
        sp = recon / "stats" / f"{h}.aparc.stats"
        if not sp.exists():
            continue
        try:
            st = fsio.validate_aparc_stats(fsio.parse_stats(sp))
        except Exception as e:  # noqa: BLE001
            C.add("readability", "stats_readable", False, "error", f"{sp.name}: {e}", h)
            continue
        regions = set(st.table["StructName"])
        missing = [r for r in DK_REGIONS if r not in regions]
        C.add("labels", "dk_regions_present", not missing, "warning",
              f"{len(regions & set(DK_REGIONS))}/34 Desikan–Killiany regions in {sp.name}" +
              (f"; missing: {', '.join(missing)}" if missing else ""), h, len(missing), 0)
        for _, r in st.table.iterrows():
            ta = r["ThickAvg"]
            if not (lo_r <= ta <= hi_r):
                C.add("values", "regional_thickavg_plausible", False, "warning",
                      f"{r['StructName']}: ThickAvg {ta:.3f} mm outside [{lo_r}, {hi_r}]", h, ta, [lo_r, hi_r])
        mt = st.measures.get("MeanThickness", {}).get("value")
        if isinstance(mt, float):
            C.add("values", "hemisphere_mean_thickness", lo_h <= mt <= hi_h, "warning",
                  f"MeanThickness {mt:.3f} mm (plausible [{lo_h}, {hi_h}])", h, mt, [lo_h, hi_h])
        if h in hemis:
            hd = hemis[h]
            names = hd.label_names()
            diffs = []
            for _, r in st.table.iterrows():
                m = hd.valid & (names == r["StructName"])
                if m.any():
                    diffs.append(abs(hd.thickness[m].mean() - r["ThickAvg"]))
            md = float(max(diffs)) if diffs else np.nan
            C.add("consistency", "stats_match_thickness_map", md <= 0.01, "warning",
                  f"max |uniform vertex mean − native ThickAvg| = {md:.4f} mm over {len(diffs)} regions "
                  "(>0.01 suggests stats and thickness map come from different runs)", h, round(md, 5), 0.01)

    # ---- 6. topology (Euler number of the uncorrected surface)
    logs = fsio.parse_recon_logs(recon)
    thr_e = q.get("euler_number_warn_below", -100)
    for h, e in logs.euler.items():
        C.add("topology", "euler_number_orig_nofix", e >= thr_e, "warning",
              f"Euler number {e} before topology correction ({logs.defects.get(h, '?')} defects found); "
              "very negative values indicate poor input quality", h, e, thr_e)
    if not logs.euler:
        C.add("topology", "euler_number_orig_nofix", False, "info", "not found in recon-all.log")
    return C.frame()


def summarize(checks: pd.DataFrame) -> dict[str, Any]:
    if checks.empty:
        return {"n_checks": 0}
    failed = checks[~checks["passed"]]
    return {
        "n_checks": int(len(checks)),
        "n_errors": int((failed["severity"] == "error").sum()),
        "n_warnings": int((failed["severity"] == "warning").sum()),
        "automated_status": ("errors" if (failed["severity"] == "error").any() else
                             "warnings" if (failed["severity"] == "warning").any() else "no automated issues"),
        "note": "Automated checks do not replace expert anatomical review; manual QC status is recorded separately.",
    }
