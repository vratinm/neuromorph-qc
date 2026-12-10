"""Every planned structure–function figure, with what it asks, what it needs and whether it can be made.

The registry is the single source for the page's feasibility table, the figure captions and the guided-tour
text. ``built`` marks figures that exist in code today; the rest are planned (see
docs/STRUCTURE_FUNCTION_ROADMAP.md) and are shown as plans, never as results.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

INPUT_LABEL = {
    "contacts": "contacts mapped to the cortex with thickness",
    "spike_counts": "interictal spike counts per contact and window",
    "clinical_labels": "clinical classes (onset / propagation / non-involved)",
    "spike_events": "spike timestamps (millisecond precision)",
    "seizures": "seizure times",
    "ei": "epileptogenicity index",
    "spike_review": "manually reviewed spikes (detector validation)",
    "placement_validation": "electrode localization validation",
    "repeat_mri": "repeat MRI (two or more dated scans)",
}


@dataclass(frozen=True)
class FigureSpec:
    key: str
    rank: int
    title: str
    question: str
    method: str
    requires: tuple[str, ...]
    optional: tuple[str, ...] = ()
    min_patients: int = 1
    built: bool = False
    outputs: str = "SVG, PDF, 600 dpi PNG, plotted data CSV, statistics CSV, settings JSON"
    shows: str = ""
    cannot: str = ""
    rationale: str = ""
    panels: tuple[str, ...] = field(default_factory=tuple)


FIGURES: list[FigureSpec] = [
    FigureSpec(
        "thickness_vs_spikes", 1, "Cortical thickness vs interictal spike burden",
        "Within a patient, do contacts in thinner cortex show more (or fewer) interictal spikes?",
        "Region-relative thickness and log spike rate, both centred within each region of each patient and scaled "
        "by the patient's SD; per-patient correlations (shaft-cluster bootstrap intervals) pooled by a "
        "DerSimonian–Laird random-effects meta-analysis; linear mixed model with a random slope per patient and a "
        "shaft variance component; patient-level aggregation for contrast; negative binomial GEE on counts "
        "(offset: recorded minutes) as a check; sensitivity across thickness measures, disc radii and centring; "
        "leave-one-patient-out range.",
        ("contacts", "spike_counts"), min_patients=3, built=True,
        panels=("a  Within-patient scatter", "b  Per-patient effects (forest plot)", "c  Three ways to estimate it",
                "d  Sensitivity to the thickness measure"),
        shows="How strongly, and in which direction, thickness and spike rate go together inside each patient, and "
              "whether the answer depends on the statistical approach or the thickness measure.",
        cannot="Cause or direction: thin cortex could raise spiking, spiking could thin cortex, or both could "
               "share a cause. One MRI cannot separate these.",
        rationale="Contacts from one patient share that patient's brain, recording and medication, so they are not "
                  "independent. Comparing contacts within each patient first, then combining patients, stops one "
                  "patient with many contacts from deciding the result and keeps the sample size honest (the "
                  "number of patients, not contacts). Comparing within each region as well stops a region's own "
                  "tendency to spike, and its usual thickness, from posing as an association."),
    FigureSpec(
        "overview", 2, "Structural–functional overview (one patient)",
        "How do the reconstruction, thickness map, spike burden and clinical classes line up in one patient?",
        "Display only: the same camera, contacts and shaft letters in every panel; panel E is that patient's "
        "contact-level scatter without inference.",
        ("contacts",), optional=("spike_counts", "clinical_labels"), built=True,
        panels=("A  Surface and contacts", "B  Thickness map", "C  Spike burden", "D  Clinical class",
                "E  Thickness vs spike rate"),
        shows="How structural MRI and intracranial recordings are put in the same space.",
        cannot="Anything about patients in general: it is one patient, chosen for illustration.",
        rationale="Readers need to see that each dot in later figures is a real contact sitting on real cortex."),
    FigureSpec(
        "methods_qc", 3, "Methods, validation and sample accounting",
        "Are contacts placed accurately, sampled on cortex, and how many patients and contacts survive each step?",
        "Descriptive: counts, distributions and agreement between measurement choices (no inference).",
        ("contacts",), optional=("placement_validation", "spike_review"), built=True,
        panels=("a  Contacts kept at each step", "b  Distance to the cortex", "c  Sampling coverage",
                "d  Thickness before and after QC", "e  Geodesic vs Euclidean sampling", "f  Disc radius",
                "g  Localization accuracy", "h  Spike detector validation"),
        shows="Where data are lost and whether the thickness measurement depends on how it is sampled.",
        cannot="Whether FreeSurfer's thickness is itself correct at each contact (that needs visual QC).",
        rationale="A result is only as good as the measurements under it; reviewers ask for this first."),
    FigureSpec(
        "temporal_dynamics", 4, "Spiking over time against static thickness",
        "Is thickness associated with persistent rather than intermittent spiking, or with stable high-burden sites?",
        "Contact × window heatmaps sorted by thickness; persistence and variability per contact; mixed models "
        "with window and patient effects; post-seizure and medication windows marked, not averaged away.",
        ("contacts", "spike_counts"), optional=("seizures",), min_patients=3,
        shows="Longitudinal electrophysiology on one structural scan.",
        cannot="Any change in structure over time."),
    FigureSpec(
        "clinical_classes", 5, "Seizure onset vs propagation vs other contacts",
        "Does thickness differ between clinically defined regions, and does adding thickness to spike rate help "
        "tell onset contacts apart?",
        "Raincloud plots, patient-connected medians, within-patient AUC pooled across patients.",
        ("contacts", "clinical_labels"), optional=("spike_counts", "ei"), min_patients=5,
        cannot="Non-involved contacts are not healthy tissue; differences are associations."),
    FigureSpec(
        "anatomical_specificity", 6, "Anatomical specificity and distance from onset",
        "Are associations specific to some regions, and does thickness change with distance from the onset zone?",
        "Region-specific effects (regions sampled in enough patients); distance gradients; ipsilateral vs "
        "contralateral homologues.",
        ("contacts", "clinical_labels"), optional=("spike_counts",), min_patients=5,
        cannot="Normal regional differences in thickness are not thinning."),
    FigureSpec(
        "networks", 7, "Spike co-occurrence networks",
        "Is thickness related to a contact's role in networks of co-occurring spikes?",
        "Co-occurrence against a jittered chance model, controlling distance and each contact's rate.",
        ("contacts", "spike_events"), min_patients=5,
        cannot="Co-occurrence is not directed propagation or causation."),
    FigureSpec(
        "prediction", 8, "Exploratory prediction",
        "Do structural and spike features carry complementary information about onset contacts?",
        "Patient-level cross-validation only; deferred below the configured minimum number of patients.",
        ("contacts", "spike_counts", "clinical_labels"), min_patients=20,
        cannot="Performance from a small cohort; deferred rather than reported."),
    FigureSpec(
        "longitudinal_mri", 9, "Longitudinal MRI extension",
        "Does spike burden relate to later cortical thinning?",
        "Already built on the Longitudinal Analytics page; optional and independent of the figures above.",
        ("repeat_mri", "spike_counts"), min_patients=3),
]
BY_KEY = {f.key: f for f in FIGURES}


def feasibility(available: dict[str, set[str]]) -> pd.DataFrame:
    """One row per figure: can it be made, for how many patients, and what is missing.

    ``available`` maps an input name to the set of patients that have it.
    """
    rows = []
    for f in FIGURES:
        sets = [available.get(i, set()) for i in f.requires]
        patients = set.intersection(*sets) if sets else set()
        missing = [INPUT_LABEL[i] for i in f.requires if not available.get(i)]
        if not f.built:
            status = "planned"
        elif missing:
            status = "needs data"
        elif len(patients) < f.min_patients:
            status = f"needs ≥{f.min_patients} patients"
        else:
            status = "ready"
        rows.append({"rank": f.rank, "figure": f.title, "status": status, "patients": len(patients),
                     "min_patients": f.min_patients, "missing": "; ".join(missing),
                     "optional_present": "; ".join(INPUT_LABEL[i] for i in f.optional if available.get(i)),
                     "key": f.key})
    return pd.DataFrame(rows)
