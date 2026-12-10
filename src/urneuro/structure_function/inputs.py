"""Inputs for the structure–function figures: one row per contact, and spike counts per recording window.

Contact table (:func:`contact_table`) combines, per patient, Urneuro's own outputs:

* ``electrodes/electrode_mapping.csv``: position, region, distances to the surfaces, eligibility and the 5 mm
  geodesic thickness;
* ``electrodes/contact_thickness_qc.csv``: alternative summaries of the same disc (median, area-weighted, the
  Euclidean ball and the nearest vertex) for sensitivity analyses;
* ``thickness/regional_thickness.csv``: the patient's own FreeSurfer mean and SD for each region, used for
  *region-relative* thickness (``thickness_region_z``);
* ``clinical/contact_labels.csv`` (optional): clinical class (onset, propagation, non-involved, not labelled).

Spike counts (:func:`load_spike_counts`), one file per patient, tab-separated:

==============  ==============================================================
contact_id      contact name as in the electrode table (e.g. A3)
start_h         window start, hours from the start of the recording
minutes         recorded minutes in the window (artifact-free time)
n_spikes        detected interictal spikes in the window
==============  ==============================================================
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import output_dir

SPIKE_COLUMNS = ["contact_id", "start_h", "minutes", "n_spikes"]
CLASS_ORDER = ["onset", "propagation", "non_involved", "not_labelled"]
CLASS_LABEL = {"onset": "seizure onset", "propagation": "propagation", "non_involved": "non-involved",
               "not_labelled": "not labelled"}
ICTAL_TO_CLASS = {"onset": "onset", "spread": "propagation", "late_spread": "propagation",
                  "involved": "propagation", "not_involved": "non_involved"}
THICKNESS_VARIANTS = {
    "thickness_mm": "5 mm geodesic disc, mean (primary)",
    "thickness_region_z": "region-relative (z within the patient's own region)",
    "thickness_median_mm": "5 mm geodesic disc, median",
    "thickness_area_weighted_mm": "5 mm geodesic disc, area-weighted mean",
    "euclid_ball_mean_mm": "5 mm Euclidean ball, mean",
    "nearest_vertex_thickness_mm": "nearest vertex only",
}

# Columns of the contact table (real patients and the SYNTHETIC cohort alike). x_mm, y_mm, z_mm are FreeSurfer
# surface RAS (tkrRAS), the space of the patient's own surfaces.
CONTACT_COLUMNS = ["subject", "contact_id", "shaft", "contact_number", "hemisphere", "region", "x_mm", "y_mm",
                   "z_mm", "tissue_class", "dist_mid_vertex_mm", "eligible", "missingness", "missingness_reason",
                   "disc_valid_fraction", "disc_area_coverage", "region_mean_mm", "region_sd_mm", "clinical_class",
                   "synthetic"] + list(THICKNESS_VARIANTS)


class SpikeInputError(ValueError):
    pass


def _read(p: Path) -> pd.DataFrame | None:
    return pd.read_csv(p) if p.exists() else None


def clinical_class(labels: pd.DataFrame | None, contact_ids: pd.Series) -> pd.Series:
    """Clinical class per contact from the ictal label. Unmentioned contacts are ``not_labelled`` (never assumed
    non-involved); ``non_involved`` needs an explicit ``not_involved`` ictal label."""
    if labels is None or "ictal_contact" not in labels:
        return pd.Series("not_labelled", index=contact_ids.index)
    m = labels.set_index("contact_id")["ictal_contact"].fillna("").astype(str).map(ICTAL_TO_CLASS)
    return contact_ids.map(m).fillna("not_labelled")


def subject_contacts(cfg: dict, subject: str) -> pd.DataFrame | None:
    """Contact table for one patient (None when the electrodes have not been mapped)."""
    out = output_dir(cfg, subject, create=False)
    mp = _read(out / "electrodes" / "electrode_mapping.csv")
    if mp is None or mp.empty:
        return None
    q = _read(out / "electrodes" / "contact_thickness_qc.csv")
    keep = ["thickness_median_mm", "thickness_area_weighted_mm", "euclid_ball_mean_mm", "disc_valid_fraction",
            "disc_area_coverage", "disc_reaches_radius"]
    if q is not None:
        q = q[["contact_id"] + [c for c in keep if c in q.columns and c not in mp.columns]]
        mp = mp.merge(q, on="contact_id", how="left")
    # positions in FreeSurfer surface RAS (the space of the patient's surfaces), so contacts can be drawn on them
    t = mp.drop(columns=[c for c in ("x", "y", "z") if c in mp.columns]).rename(
        columns={"local_thickness_mm": "thickness_mm", "anatomical_region": "region",
                 "x_native": "x_mm", "y_native": "y_mm", "z_native": "z_mm"})
    for c in keep + ["nearest_vertex_thickness_mm", "euclid_ball_mean_mm"]:
        if c not in t:
            t[c] = np.nan
    t["eligible"] = t["eligible"].astype(str).str.lower().eq("true")
    reg = _read(out / "thickness" / "regional_thickness.csv")
    if reg is not None:
        reg = reg[reg.measurement_source == "freesurfer_native"][["hemisphere", "region", "mean_thickness_mm",
                                                                    "thickness_sd_mm"]]
        t = t.merge(reg.rename(columns={"mean_thickness_mm": "region_mean_mm", "thickness_sd_mm": "region_sd_mm"}),
                    on=["hemisphere", "region"], how="left")
    else:
        t["region_mean_mm"], t["region_sd_mm"] = np.nan, np.nan
    t["thickness_region_z"] = (t["thickness_mm"] - t["region_mean_mm"]) / t["region_sd_mm"]
    t["clinical_class"] = clinical_class(_read(out / "clinical" / "contact_labels.csv"), t["contact_id"])
    t["synthetic"] = False
    return t[[c for c in CONTACT_COLUMNS if c in t.columns]]


def contact_table(cfg: dict, subjects: list[str]) -> pd.DataFrame:
    parts = [p for s in subjects if (p := subject_contacts(cfg, s)) is not None]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_spike_counts(path: str | Path, subject: str, contacts: pd.DataFrame | None = None) -> pd.DataFrame:
    """Read and validate one patient's spike counts. Raises :class:`SpikeInputError` with a plain reason."""
    p = Path(path)
    d = pd.read_csv(p, sep="\t")
    missing = [c for c in SPIKE_COLUMNS if c not in d.columns]
    if missing:
        raise SpikeInputError(f"{p.name}: missing column(s) {', '.join(missing)}; required: {', '.join(SPIKE_COLUMNS)}")
    for c in ("start_h", "minutes", "n_spikes"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    bad = d[["start_h", "minutes", "n_spikes"]].isna().any(axis=1) | (d.minutes <= 0) | (d.n_spikes < 0)
    if bad.any():
        raise SpikeInputError(f"{p.name}: {int(bad.sum())} row(s) with a missing, negative or zero value")
    if contacts is not None:
        unknown = sorted(set(d.contact_id) - set(contacts.contact_id))
        if unknown:
            raise SpikeInputError(f"{p.name}: contacts not in the electrode table: {', '.join(unknown[:10])}")
    d.insert(0, "subject", subject)
    return d


def spike_counts(cfg: dict, subjects: list[str], contacts: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Spike counts for every patient that has a file at ``structure_function.spike_counts`` (``{subject}``
    placeholder). Returns (counts, problems)."""
    pattern = (cfg.get("structure_function", {}) or {}).get("spike_counts")
    if not pattern:
        return pd.DataFrame(columns=["subject"] + SPIKE_COLUMNS), []
    parts, problems = [], []
    for s in subjects:
        p = Path(str(pattern).format(subject=s)).expanduser()
        if not p.exists():
            continue
        try:
            c = contacts[contacts.subject == s] if contacts is not None and len(contacts) else None
            parts.append(load_spike_counts(p, s, c))
        except (SpikeInputError, pd.errors.ParserError) as e:
            problems.append(f"{s}: {e}")
    if not parts:
        return pd.DataFrame(columns=["subject"] + SPIKE_COLUMNS), problems
    return pd.concat(parts, ignore_index=True), problems


def spike_summary(counts: pd.DataFrame) -> pd.DataFrame:
    """Per contact: total spikes, minutes, rate per minute and log10 rate. A contact with no spikes gets half a
    spike over its recording time before the log, so it stays in the analysis at a finite value."""
    if counts is None or counts.empty:
        return pd.DataFrame(columns=["subject", "contact_id", "n_spikes", "minutes", "spike_rate_per_min",
                                     "log10_rate", "n_windows"])
    g = counts.groupby(["subject", "contact_id"], sort=False).agg(n_spikes=("n_spikes", "sum"),
                                                                  minutes=("minutes", "sum"),
                                                                  n_windows=("minutes", "size")).reset_index()
    g["spike_rate_per_min"] = g.n_spikes / g.minutes
    g["log10_rate"] = np.log10(np.maximum(g.n_spikes, 0.5) / g.minutes)
    return g


def analysis_table(contacts: pd.DataFrame, counts: pd.DataFrame | None) -> pd.DataFrame:
    """Contacts with a usable thickness value joined with their spike summary (inner join on spikes if given)."""
    c = contacts[contacts.eligible & contacts.thickness_mm.notna()].copy()
    if counts is None or counts.empty:
        return c
    return c.merge(spike_summary(counts), on=["subject", "contact_id"], how="inner")
