"""Text for the Demo page's Capabilities, Future applications and Talk track tabs (interface content only).

Rule for this file: a capability is listed only if it exists in this repository, and its evidence line says how it
was checked (docs/VALIDATION.md, the ds000174 run of 2026-12-02, or the automated tests). Future applications are
proposals: each says what already exists and what is missing, and none is described as working.
"""

from __future__ import annotations

# How each capability was checked. Shown as a label on its card.
REAL = "Checked on real data"
PUBLIC = "Ran on public data"
SYNTH = "Tested on synthetic data"

TESTS_PASSED = (188, "2026-12-05")   # `pytest` result and date; update when the suite changes

CAPABILITIES: list[dict[str, str]] = [
    {"name": "Find and grade FreeSurfer runs", "page": "pages/overview.py", "status": REAL,
     "what": "Finds every reconstruction in the configured folders and labels it Complete, Incomplete, Failed, "
             "Unreadable, Missing or Unknown, with warnings such as leftover lock files or missing surface links.",
     "evidence": "Ran on the lab's local reconstructions: flagged missing surface links in three and a later "
                 "run's leftover lock file in one.",
     "limit": "\"Complete\" means the files and the finish record exist. It does not mean the measurements are good."},
    {"name": "Cortical thickness by region", "page": "pages/thickness.py", "status": REAL,
     "what": "Reads FreeSurfer's thickness for the 34 regions per hemisphere and recalculates each one "
             "independently from the thickness map, side by side.",
     "evidence": "7 people × 68 regions: the two agree to a median 0.0002 mm (the rounding in FreeSurfer's file).",
     "limit": "Compare a region with itself (left vs right, over time, across people), not with other regions."},
    {"name": "Left–right asymmetry", "page": "pages/thickness.py", "status": SYNTH,
     "what": "Laterality index per region, LI = (L − R)/(L + R), with undefined cases marked instead of set to 0.",
     "evidence": "Formula checked on synthetic data with known values.",
     "limit": "Small asymmetries are normal; there is no reference range in the app."},
    {"name": "FreeSurfer quality checks", "page": "pages/freesurfer_qc.py", "status": REAL,
     "what": "Automated checks (alignment of surfaces to the scan, surface defects, missing outputs), a slice "
             "viewer with outlines, and manual decisions saved with the reviewer's name and never overwritten.",
     "evidence": "Surface-to-scan alignment on 14 hemispheres: 96–99% of test points land in the right tissue.",
     "limit": "Thresholds are starting values, not calibrated. No expert review has been recorded yet."},
    {"name": "Electrode coordinates", "page": "pages/electrode_mapping.py", "status": REAL,
     "what": "Imports SEEG contact positions with a declared coordinate system, checks the conversions, and "
             "maps each contact to the cortex.",
     "evidence": "798 contacts in 5 people: the two coordinate systems agree to under 0.00001 mm after "
                 "conversion. Mixing them up would put contacts about 34 mm off.",
     "limit": "Relies on the localization it is given; it does not localize contacts itself."},
    {"name": "Thickness at each contact", "page": "pages/electrode_mapping.py", "status": REAL,
     "what": "Average thickness in a 5 mm disc measured along the cortex around each eligible contact, with the "
             "reason recorded when a contact is not eligible.",
     "evidence": "Identical to the lab's MATLAB pipeline for all 32 eligible contacts in one person "
                 "(largest difference 0.000000 mm).",
     "limit": "Shows the two programs agree; it does not prove the shared method choices are the best ones."},
    {"name": "Electrode figure checks", "page": "pages/figure_qc.py", "status": REAL,
     "what": "3D electrode figure plus a check that every drawn contact and shaft matches the data behind it.",
     "evidence": "Catches all 10 kinds of deliberately tampered test figures; the 6 real figures pass.",
     "limit": "Checks the figure against its data, not whether the data are right."},
    {"name": "MRI–CT agreement", "page": "pages/figure_qc.py", "status": REAL,
     "what": "Checks that each contact sits on metal in the CT that was aligned to the MRI.",
     "evidence": "5 people: 90–100% of contacts are within 1.5 mm of bright metal on CT.",
     "limit": "Cut-offs (brightness, distance) are not yet calibrated against manual review."},
    {"name": "Clinical annotations", "page": "pages/clinical.py", "status": SYNTH,
     "what": "Contact labels from clinical sources (spiking, seizure involvement, stimulation) and thickness by "
             "label group.",
     "evidence": "Tested on synthetic data.",
     "limit": "Descriptive only: no statistical claims."},
    {"name": "Repeat MRI processing", "page": "pages/longitudinal.py", "status": PUBLIC,
     "what": "Lists each person's scans, builds FreeSurfer's longitudinal commands (run only after explicit "
             "approval) and reads the results.",
     "evidence": "42 people from a public cannabis study, 2 scans about 3 years apart; 39 usable.",
     "limit": "FreeSurfer itself ran on the Quest cluster, outside Urneuro. Two runs that \"finished without "
              "error\" had wrong outlines; the brain-size check that caught them was done by hand."},
    {"name": "Change statistics and figures", "page": "pages/longitudinal_research.py", "status": PUBLIC,
     "what": "Change per region and across the whole cortex, group comparisons, mixed models, false-discovery "
             "correction, whole-brain maps, and publication figures with their data.",
     "evidence": "On the 39-person public cohort, all 68 regional results matched a separate recalculation.",
     "limit": "Spike-rate analyses run only on labelled synthetic data: no patient yet has a repeat MRI and spike "
              "counts."},
    {"name": "Records of how each number was made", "page": "pages/overview.py", "status": REAL,
     "what": "Every saved table has a record beside it: input files with fingerprints, settings, software "
             "versions and time. Everything runs on this computer, with no uploads, outside services or tracking.",
     "evidence": "Written for every table the app saves.",
     "limit": "The demo walkthrough saves nothing, so it has no such record."},
]

KNOWN_GAPS = [
    "No expert has recorded quality-control decisions in the app yet.",
    "The brain-size check that caught two failed longitudinal runs is not built into the app yet.",
    "Nothing in the app corrects for a change in scanner or scan settings between visits; it only warns.",
    "No spike rates are linked yet, so no electrophysiology result exists.",
]

PROPOSED = "Proposed: not built"

FUTURE: list[dict[str, str]] = [
    {"name": "Do spiking regions thin faster?",
     "question": "Inside one patient, does cortex within the interictal spike network thin faster over time than "
                 "cortex outside it?",
     "exists": "Repeat-MRI processing and change statistics with within- and between-patient terms (tested on "
               "synthetic data); thickness at each contact.",
     "missing": "Patients with two or more MRIs before implant, spike rates per contact, and an analysis plan "
                "written down before looking at the data."},
    {"name": "Contact thickness vs spike rate",
     "question": "Across contacts, is cortex thinner where spikes are more frequent? (The simpler, single-scan "
                 "version of the question above.)",
     "exists": "Thickness at each contact, checked against the lab's MATLAB pipeline.",
     "missing": "A validated spike count per channel, linked to the contact list."},
    {"name": "Built-in brain-size check",
     "question": "Flag longitudinal runs whose brain volume disagrees with the single-scan run, automatically.",
     "exists": "The check done by hand on the public cohort, which caught 2 failed runs out of 42.",
     "missing": "Building it into the quality-control page, with a tested cut-off."},
    {"name": "Correcting for scanner changes",
     "question": "Separate real brain change from a change of scanner or scan settings.",
     "exists": "The app detects when settings differ between visits and labels the results.",
     "missing": "A correction method (for example harmonisation such as ComBat, or modelling the change) and a test "
                "on people scanned both ways."},
    {"name": "Exact distance along the cortex",
     "question": "Measure the 5 mm disc around each contact exactly instead of approximately.",
     "exists": "The current approximation and a measurement of its error (it overestimates by about 6–11% on "
               "test meshes).",
     "missing": "An exact geodesic method and a comparison on real brain surfaces."},
    {"name": "Second reviewer",
     "question": "Let two people rate the same reconstructions and report how often they agree.",
     "exists": "Manual decisions saved with the reviewer's name and never overwritten.",
     "missing": "A second-rater workflow and agreement statistics."},
    {"name": "Other cohorts",
     "question": "Run the same checks and statistics on other longitudinal datasets, public or from the lab.",
     "exists": "People are added through a settings file, without code changes (shown with the 42-person cohort).",
     "missing": "A second cohort, and someone to check its outlines."},
    {"name": "Link to surgical outcome",
     "question": "Does thickness or thinning in the treated area relate to seizure outcome after surgery?",
     "exists": "Nothing specific yet beyond regional and contact thickness.",
     "missing": "Outcome data, maps of the resected or ablated area, and the approvals to use them. Research only."},
]

TALK_TRACK: list[tuple[str, str]] = [
    ("What it is (20 s)",
     "\"Urneuro is an app I built that runs on this laptop. It checks FreeSurfer brain reconstructions, measures "
     "cortical thickness, links it to SEEG contacts, and tracks change between scans.\""),
    ("Open a file (30 s)",
     "Walkthrough tab, public example. \"This is a real public participant, not a patient. Before any number, "
     "the app checks the file.\" Point at the Pass column in step 2."),
    ("Thickness (30 s)",
     "Step 3. \"Thickness for every region in both hemispheres. The app also recalculates these itself; on 7 "
     "people the two agree to 0.0002 mm.\""),
    ("Change (40 s)",
     "Step 5. \"Same person three years later. Most regions are slightly thinner.\" Then the caveat: \"One "
     "person, and the scanner settings changed, so this is not a finding.\""),
    ("The cohort (40 s)",
     "Open Longitudinal Analytics. \"On 39 people, cannabis users and controls changed by the same amount, "
     "p = 0.52. The app also caught two runs that FreeSurfer called finished but were wrong.\""),
    ("How much to trust it (20 s)",
     "Capabilities tab. \"Every capability says how it was checked, and its limits.\""),
    ("Where it goes (30 s)",
     "Future applications tab. \"These are proposals, not features. The first one is our question, and it "
     "needs patients with repeat MRIs and spike rates.\" End with: which should come first?"),
]
