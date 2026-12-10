"""Plain-language explanations of every file the app lets you download (interface content only).

Shown as the hover text of a download button while the Guided tour is on. Each entry says what is in the file and
what it is for, in two or three short sentences.
"""

from __future__ import annotations

from pathlib import Path

PROVENANCE = ("The record of how {base} was made: the input files with fingerprints (so a changed input shows), the "
              "settings, the software versions and the time it ran. Keep it with the table whenever you share or "
              "publish it.")

OUTPUT_HELP: dict[str, str] = {
    # Overview
    "subject_registry.csv": "Every reconstruction Urneuro found: its status and the reasons, warnings, FreeSurfer version, "
                            "missing files, and what has been run on it (thickness, QC, electrodes). The quickest view of "
                            "where each patient stands.",
    # Cortical Thickness
    "regional_thickness.csv": "The main thickness table: one row per region (34 per hemisphere). FreeSurfer's mean "
                              "thickness, spread, area and volume, beside Urneuro's own recalculation and the difference "
                              "between them. Use it for region-level analysis.",
    "hemispheric_asymmetry.csv": "Left and right thickness side by side for each region: difference, percent difference "
                                 "and laterality index (L − R)/(L + R). Use it to ask whether one side is thinner. Small "
                                 "differences are normal.",
    "patient_thickness_summary.csv": "One line per hemisphere and one for the whole brain: mean thickness, white-surface area "
                                     "and how many surface points were excluded and why. Use it to compare patients and as a "
                                     "quick sanity check.",
    "vertex_thickness.npz": "The raw point-level data (about 150,000 points per hemisphere): each point's thickness, region, "
                            "validity and position. For your own analyses in Python (numpy.load); Excel cannot open it.",
    "vertex_consistency_checks.csv": "Pass/fail checks on the point-level data: counts match the surface, values are finite "
                                     "and plausible, labels line up. If anything fails, don't trust this patient's thickness "
                                     "until it is explained.",
    # FreeSurfer QC
    "qc_report.html": "A readable QC report for this reconstruction: automated results, manual decisions, findings and "
                      "screenshots. Opens in a browser; good for sharing with a reviewer.",
    "qc_summary.json": "Machine-readable summary of QC: number of automated checks, errors and warnings, and the manual "
                       "status. Used by the Overview page.",
    "qc_log.csv": "Every manual QC decision (Pass, Needs review, Fail) with the reviewer, date and notes. Rows are only "
                  "added, never changed.",
    "qc_findings.csv": "The specific problems a reviewer recorded: hemisphere, region, category, severity and recommended "
                       "fix. Retracted findings stay in the history.",
    "qc_automated_checks.csv": "Every automated check on the reconstruction (about 50): whether it passed, its severity, "
                               "the measured value and the threshold. A starting list of what to look at, not a verdict.",
    # Electrode Mapping
    "electrode_mapping.csv": "One row per contact: coordinates, nearest cortex, hemisphere, region, tissue, distances to the "
                             "surfaces, and thickness at the contact (5 mm disc) or the reason it has none. The table for "
                             "thickness-vs-spike analyses.",
    "electrode_mapping_qc.csv": "Pass/fail checks per contact: coordinates present, conversions resolved, hemisphere "
                                "consistent, within reach of cortex, in cortical tissue, disc coverage. Use it to see why "
                                "a contact was left out.",
    "coordinate_transform_log.json": "How contact coordinates were converted into the brain's own space: the input space, "
                                     "each transform used and the checks that the conversions agree. Proof the contacts "
                                     "are in the right place relative to the surfaces.",
    "contact_thickness_qc.csv": "Details of the 5 mm disc behind each contact's thickness: how many surface points, how "
                                "much area was usable, how far it reached, and the mean, median and area-weighted values. "
                                "Use it to judge how solid each value is.",
    "shaft_geometry_qc.csv": "One row per shaft: contact count, length, spacing, how straight it is and whether contact 1 "
                             "is the deepest. Flags shafts whose numbering or positions look wrong.",
    "contact_geometry_qc.csv": "One row per contact: position along its shaft, distance off the shaft line, spacing to its "
                               "neighbours and bend. Flags single contacts that look misplaced.",
    # Electrode Figure QC
    "electrode_inventory_qc.csv": "Checks that the electrode data are complete before drawing: expected vs found contacts "
                                  "and shafts, numbering gaps, duplicates.",
    "figure_validation.csv": "The figure-to-data check: every point, colour, label and line drawn in the figure compared "
                             "with the table it came from. Any failure means the figure does not show the data faithfully.",
    "provisional_trajectory_match.csv": "Shafts seen in the CT but not localized by hand (drawn dashed), and whether each one "
                                        "turned out to be a shaft that was localized after all, so it is not drawn twice.",
    "figure_qc_checklist.csv": "The manual review checklist for the figure: each item with its automated evidence and your "
                               "recorded status, reviewer and date.",
    "figure_qc_summary.json": "Summary of the figure checks: counts shown, checks passed, failed and pending, and when it "
                              "was made.",
    "figure_qc_report.html": "A readable report of the figure checks and the checklist. Opens in a browser.",
    "figure_interactive.html": "The 3D electrode figure as a standalone page you can rotate and hover. Opens in any browser, "
                               "no app needed.",
    # Electrode Placement
    "placement.csv": "Automatically placed contact positions with their EDF channels, method and review status. A "
                     "prototype output: the hand placements in YAEL remain the reference.",
    # Longitudinal MRI
    "longitudinal_thickness.csv": "Regional thickness at each time point, from FreeSurfer's longitudinal runs.",
    "longitudinal_change.csv": "Change per region between the first and last scan, in mm and in mm per year, using the real "
                               "scan dates.",
    "longitudinal_qc.csv": "Checks on the repeat-MRI processing: runs finished, scan settings the same across visits, and "
                           "other warnings. Read it before trusting any change.",
}

# Structure and function (figures written by the Downloads tab)
SF_FIGURES = {"sf_thickness_vs_spikes": "the thickness-vs-spike-rate figure",
              "sf_methods_qc": "the methods, validation and sample accounting figure",
              "sf_overview": "the one-patient overview figure"}
SF_FILES = {".svg": "{fig} as SVG, for editing in Illustrator or Inkscape.",
            ".pdf": "{fig} as PDF, for journals that want vector figures.",
            ".png": "{fig} as a 600 dpi PNG, for slides and print.",
            "_data.csv": "The values plotted in {fig}, one row per point, so anyone can redraw or check it.",
            "_statistics.csv": "Every estimate behind {fig}: what was estimated, the value, its 95% interval, the "
                               "number of patients and contacts, the method and any warning. SYNTHETIC rows are "
                               "marked.",
            "_settings.json": "The settings, software versions and time that produced {fig}."}
OUTPUT_HELP["radius_sensitivity.csv"] = ("Thickness at each kept contact measured with discs of 3, 5 and 10 mm, and "
                                         "whether each disc had enough usable surface. Used by the methods figure.")

_FIGURE_IMAGE = "A saved still of the electrode figure ({view} view), for slides or papers. PNG for slides, SVG to edit."


def help_for(path: str | Path) -> str | None:
    """Explanation for a downloadable output file, or None when there is none."""
    name = Path(path).name
    if name.endswith(".provenance.json"):
        return PROVENANCE.format(base=name[: -len(".provenance.json")])
    if name in OUTPUT_HELP:
        return OUTPUT_HELP[name]
    for stem, fig in SF_FIGURES.items():
        for suffix, text in SF_FILES.items():
            if name == stem + suffix:
                return text.format(fig=fig[0].upper() + fig[1:] if text.startswith("{fig}") else fig)
    if name.startswith("figure_") and name.endswith((".png", ".svg")):
        return _FIGURE_IMAGE.format(view=name[len("figure_"):].rsplit(".", 1)[0])
    return None
