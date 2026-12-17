"""Guided-tour text for each app page (interface content only; no computation).

Shown when "Guided tour" is on in the sidebar. Pages are visited in pipeline order (TOUR). Each entry has:
what the page shows, the parts of the page, things to try, how to read its main table, concepts, when not to
trust the output, buttons to avoid while learning, where the code lives, three self-check questions with
answers, and videos whose titles were checked on YouTube (2026-11-30).
"""

from __future__ import annotations

V_RECON = ("FreeSurfer Lecture #1: Overview of FreeSurfer and recon-all", "https://www.youtube.com/watch?v=zeFPx0fMXRQ")
V_JARGON = ("Introduction To FreeSurfer Jargon", "https://www.youtube.com/watch?v=GywOKtfKZIU")
V_ROI = ("FreeSurfer #11: ROI Analysis", "https://www.youtube.com/watch?v=ho_cFxkXS5E")
V_SBM = ("Surface-based morphometry in MRI using FreeSurfer (ILAE)", "https://www.youtube.com/watch?v=i3gqVpv-AcA")
V_FAIL = ("FreeSurfer Lecture #2: Group Analyses and Failure Modes", "https://www.youtube.com/watch?v=qCC4IsLWWGE")
V_PIAL = ("FreeSurfer #13: SkullStripping and Pial Surface Errors", "https://www.youtube.com/watch?v=WaPtktm2EX4")
V_REG = ("Basics of Image Processing: Image Registration", "https://www.youtube.com/watch?v=ecu8kreTwYM")
V_ANTS = ("ANTs Tutorial by Brian Avants", "https://www.youtube.com/watch?v=-bUNW1Xha0Q")
V_YAEL = ("Yet Another Electrode Localization: a short demo", "https://www.youtube.com/watch?v=dSxJqBiw3sk")
V_MNE = ("MNE-Python Intracranial Electrode Location Tutorial", "https://www.youtube.com/watch?v=8JWDJhXq0VY")
V_LIN = ("3Blue1Brown: Linear transformations and matrices", "https://www.youtube.com/watch?v=kYB8IZa5AuE")
V_COMP = ("3Blue1Brown: Matrix multiplication as composition", "https://www.youtube.com/watch?v=XkY2DOUCWMU")
V_KD = ("K-NN Part 5: KD Trees", "https://www.youtube.com/watch?v=SnFqx3M28wQ")
V_DIJ = ("Computerphile: Dijkstra's Algorithm", "https://www.youtube.com/watch?v=GazC3A4OQTE")
V_PANDAS = ("Corey Schafer: Pandas Tutorial (Part 1)", "https://www.youtube.com/watch?v=ZyhVh-qRZPA")
V_TEST = ("Corey Schafer: Unit Testing Your Code", "https://www.youtube.com/watch?v=6tNS--WetLI")

# Tour order follows the pipeline, not the sidebar order.
TOUR = ["demo", "overview", "thickness", "freesurfer_qc", "electrode_mapping", "figure_qc", "clinical",
        "electrode_placement", "longitudinal", "longitudinal_research", "group_differences", "structure_function"]

GUIDE: dict[str, dict] = {
    "demo": {
        "title": "Demo",
        "what": "A walkthrough on one example (open a file, check it, measure it, compare two scans), then what the "
                "app does today and proposed future uses. Built for presenting Urneuro.",
        "parts": [
            ("Walkthrough", "Seven steps on a public participant, a SYNTHETIC example or your own aparc.stats files."),
            ("Capabilities", "Each working feature with how it was checked and where it stops."),
            ("Future applications", "Proposals only: what already exists for each and what is missing."),
            ("Talk track", "A suggested order and wording for a four-minute demo."),
        ],
        "try": [
            "Pick the public example and read every check in step 2 before looking at a number.",
            "Switch to the SYNTHETIC example: step 5 should show superior temporal thinning the most, because that "
            "change was put in on purpose.",
            "Open your own lh.aparc.stats and an unrelated text file: the second one fails step 2 and nothing is drawn.",
        ],
        "read": [
            ("result", "Pass or Fail for each check in step 2. One Fail stops the walkthrough."),
            ("change_mm_per_year", "Scan 2 minus scan 1, divided by the years between them; below 0 means thinner."),
            ("laterality_index", "(L − R)/(L + R); above 0 means the left side is thicker."),
        ],
        "concepts": [
            ("Check before measuring", "A file can be readable and still wrong. Every number here comes after "
             "the file passed the checks, and a failed check stops the walkthrough instead of being worked around."),
            ("One person is not a finding", "A single participant's change shows what the app measures, not what "
             "happens in a population, especially when the scan settings changed between visits."),
        ],
        "distrust": [
            "Change from two scans processed separately instead of with the longitudinal stream: it is noisier.",
            "Any SYNTHETIC result as a finding: it only shows the app recovers a change put in on purpose.",
            "Anything on the Future applications tab described as working: none of it is built.",
        ],
        "careful": "Opened files are read in memory and never saved; the download in step 6 is the only output.",
        "code": [("src/urneuro/demo_walkthrough.py", "file checks, tables and the built-in examples"),
                 ("src/urneuro/demo_content.py", "capabilities, proposals and the talk track, with their evidence"),
                 ("src/urneuro/freesurfer_io.py", "the stats-file reader that drops identifying header lines")],
        "checks": [
            ("Why does the walkthrough stop when one file fails a check, instead of using the files that passed?",
             "A partial result can look complete. Stopping makes the problem visible instead of hiding a missing "
             "hemisphere or a broken file."),
            ("Participant 202 is thinner at scan 2 in most regions. Why is that not evidence of brain thinning?",
             "It is one person, and the scan settings changed between visits, so part of the change comes from "
             "the scanner."),
            ("What separates a capability from a future application on this page?",
             "A capability exists in the code and says how it was checked; a future application is a proposal that "
             "lists what is still missing."),
        ],
        "videos": [V_RECON, V_ROI],
    },
    "overview": {
        "title": "Overview",
        "what": "Every reconstruction Urneuro found, with its status, what has been run on it and what is missing. "
                "A new subject appears here first.",
        "parts": [
            ("Registry counts", "Choose a count to filter subjects by reconstruction, thickness, manual QC, mapped "
                           "electrodes, figure QC or repeat MRIs."),
            ("Filters", "Narrow the table by reconstruction status, manual QC status, missing input or name."),
            ("Subject table", "One row per subject. Tick one row to make it the current subject for every page; "
                              "tick several (or the header box for all) to choose a batch."),
            ("Status definitions", "The exact rule behind each status word."),
            ("Batch processing", "Runs thickness extraction or automated QC on the ticked subjects, or on every "
                                 "filtered subject if you explicitly select all. Save full registry always includes all subjects."),
        ],
        "try": [
            "Click NM28's row, or pick NM28 in the sidebar's Subject box. Every other page then shows NM28.",
            "Read NM28's warnings column: it mentions the pial.T1 fallback (a lost symlink).",
            "Set Missing input to electrode coordinates to see which subjects have no contacts yet.",
        ],
        "read": [
            ("recon_status", "Complete, Incomplete, Unreadable, Failed, Missing or Unknown (see the definitions under the table)."),
            ("recon_fs_version", "The FreeSurfer build that made the reconstruction; 7.3.2 for these subjects."),
            ("recon_warnings", "Problems that do not change the status, such as a lock file or the pial fallback."),
            ("missing_files", "Required files that were not found."),
            ("thickness_status, qc_status, electrode_mapping", "What has been run for the subject so far."),
        ],
        "concepts": [
            ("Reconstruction status", "Complete needs every required file and recon-all's own \"finished without "
             "error\" record. Files alone are not enough: a run that crashed can leave files behind."),
            ("Provenance", "Every table Urneuro writes gets a .provenance.json beside it: input files with "
             "fingerprints, settings, software versions and the time. Anyone can later see exactly how a number was made."),
        ],
        "distrust": [
            "Status Unknown: the files exist but there is no completion record.",
            "A lock file or steps logged after the finish (NM27): a later run touched the folder.",
            "The pial fallback: the copy dropped symlinks, so check nothing else is missing.",
        ],
        "careful": "Batch buttons only write to outputs/, so they are safe; they can take a few minutes.",
        "code": [("src/urneuro/discovery.py", "finds subjects and assigns statuses"),
                 ("src/urneuro/exports.py", "writes tables with their provenance records"),
                 ("src/urneuro/provenance.py", "builds the provenance record")],
        "checks": [
            ("NM25 shows Missing. What does that mean, and does Urneuro fill anything in?",
             "No reconstruction folder was found. Urneuro never guesses values; the subject has no measurements "
             "until a reconstruction exists."),
            ("A subject's folder has every file, but recon-all never wrote \"finished without error\". What status does it get, and why?",
             "Unknown. Without the completion record there is no proof the run finished cleanly."),
            ("Why keep a SHA-256 fingerprint of each input file in the provenance record?",
             "If an input file changes later, its fingerprint changes too, so you can tell whether a result still "
             "matches the files it came from."),
        ],
        "videos": [V_RECON, V_JARGON],
    },
    "thickness": {
        "title": "Cortical Thickness",
        "what": "Regional cortical thickness for the current subject: FreeSurfer's own value for each region, next "
                "to Urneuro's independent recomputation of it.",
        "parts": [
            ("Regional", "Bar chart of FreeSurfer's ThickAvg per Desikan–Killiany region for one hemisphere, with "
                         "the comparison table below."),
            ("Regions", "What each of the 34 regions is: lobe, where it sits, what it is involved in, and this "
                        "subject's left and right values."),
            ("Left vs right", "Left and right thickness per region, and the laterality index LI = (L − R)/(L + R)."),
            ("Distributions", "Histogram of every vertex's thickness, and regional values by hemisphere."),
            ("Surface map", "Thickness at every vertex on the pial, white or inflated surface. Hover shows the "
                            "region and lobe; Isolate lobe or Highlight region shows one lobe or region in colour (or alone, with "
                            "Hide the rest). Advanced view sets each lobe's opacity."),
            ("Summary & exports", "Hemisphere and whole-cortex means, and download buttons with provenance."),
        ],
        "try": [
            "On Regional, choose lh and find the thickest and the thinnest region.",
            "In the table, compare mean_thickness_mm with computed_mean_uniform_mm: they should agree to about 0.001 mm.",
            "Click the thinnest bar, then open Surface map: that region is shown in colour, the rest in grey.",
            "On Regions, read what the thickest and thinnest regions do, and compare left with right.",
        ],
        "read": [
            ("mean_thickness_mm", "FreeSurfer's ThickAvg from aparc.stats: the primary value."),
            ("thickness_sd_mm, surface_area_mm2, vertex_count", "Also from aparc.stats."),
            ("computed_mean_uniform_mm", "Urneuro's plain average of the vertex map over the region's valid vertices."),
            ("computed_mean_area_weighted_mm", "Same, weighted by each vertex's area: a different statistic."),
            ("computed_minus_native_mm", "Recomputed minus FreeSurfer; above 0.01 mm triggers a warning."),
        ],
        "concepts": [
            ("Cortical thickness", "At each vertex, the distance between the white surface (grey–white boundary) "
             "and the pial surface (outer edge of cortex), capped at 5 mm."),
            ("Independent recomputation", "Recomputing ThickAvg from the vertex map and getting the same number "
             "shows the files were read and matched correctly, and that they come from the same run."),
            ("Valid vertex", "Finite thickness above 0 and at most 5 mm, with a cortical label (not the medial wall)."),
        ],
        "distrust": [
            "computed_minus_native_mm above 0.01 mm: the stats file and the thickness map may come from different runs.",
            "Regions on surfaces with a very negative Euler number (see FreeSurfer QC).",
            "Comparing subjects made with different FreeSurfer versions.",
        ],
        "careful": None,
        "code": [("src/urneuro/thickness.py", "reads stats and vertex maps; recomputes regional means"),
                 ("src/urneuro/asymmetry.py", "laterality index"),
                 ("src/urneuro/freesurfer_io.py", "reads FreeSurfer files with nibabel")],
        "checks": [
            ("Why do the uniform and area-weighted means differ, and which one matches ThickAvg?",
             "The area-weighted mean gives vertices with more surrounding area more weight. ThickAvg is the plain "
             "(uniform) average, so the uniform mean matches it: within 0.0012 mm across 476 regions."),
            ("If one side's value is missing, what does Urneuro put in the LI column?",
             "Nothing (NaN) with a reason, never 0. A 0 would falsely claim perfect symmetry."),
            ("Why is the medial wall left out of the averages?",
             "It is where FreeSurfer's surface closes over the midline; it is not cortex, and its thickness values are not meaningful."),
        ],
        "videos": [V_ROI, V_SBM],
    },
    "freesurfer_qc": {
        "title": "FreeSurfer QC",
        "what": "Whether the reconstruction can be trusted: automated checks, a slice viewer with the surfaces drawn "
                "on, and the decision a person records.",
        "parts": [
            ("Automated checks", "Every check with pass or fail, error or warning, the value and the threshold."),
            ("Anatomical viewer", "MRI slices with the white and pial surfaces and segmentation overlays."),
            ("Manual QC", "Your decision (Pass, Needs review, Fail), findings by region, and the full history."),
            ("Screenshots", "Standard views generated automatically, labelled as not manually reviewed."),
            ("Report", "Writes a QC report (HTML) for the subject."),
        ],
        "try": [
            "On Automated checks, turn off \"Show only checks needing attention\" to see every check, then turn it back on.",
            "Find the check euler_number_orig_nofix: a value below -100 means the first surface had many defects.",
            "On Anatomical viewer, move the slice slider: the white and pial lines should follow the grey matter.",
            "Before Manual QC, type your name in the sidebar's Reviewer box. A decision is only saved with a name.",
        ],
        "read": [
            ("category, check", "What kind of check and which one."),
            ("hemi", "Left (lh), right (rh) or both."),
            ("passed", "Whether the value is within the threshold."),
            ("severity", "error = a definite defect; warning = needs an expert look."),
            ("value, threshold, detail", "What was measured, the limit, and an explanation."),
        ],
        "concepts": [
            ("Euler number", "A count of holes and handles in the first, uncorrected surface; a surface shaped like "
             "a sphere has 2. Very negative values (NM29: -406 and -452) mean many defects were fixed, so those "
             "surfaces need a look by eye."),
            ("Ribbon alignment", "Points 1 mm inside the white surface should be white matter in the segmentation, "
             "and 1 mm outside should be cortex. This independently tests the surface-to-voxel conversion (96–99% on our data)."),
            ("Append-only record", "Manual decisions are only ever added, never overwritten. A retracted finding "
             "stays in the history, so the record shows who decided what and when."),
        ],
        "distrust": [
            "Every automated check passes, but the pial line cuts through cortex or reaches into dura on the slices.",
            "Lesions, resection cavities or hippocampal sclerosis near contacts: FreeSurfer often fails there.",
            "\"Not reviewed\": nobody has looked yet. That is currently true of every subject.",
        ],
        "careful": "Manual QC decisions are permanent history. Record only real decisions, under your own name.",
        "code": [("src/urneuro/qc/automated.py", "the automated checks"),
                 ("src/urneuro/qc/anatomical.py", "slices and surface overlays"),
                 ("src/urneuro/qc/manual.py", "decisions and findings"),
                 ("src/urneuro/qc/reports.py", "the HTML report")],
        "checks": [
            ("Why can an automated check never set the manual QC status?",
             "Automated checks only catch problems someone thought to define. A reconstruction can pass all of "
             "them and still be wrong; the manual status records that a person actually looked."),
            ("The ribbon check passes at 97%. What does that tell you, and what doesn't it tell you?",
             "The surfaces and volumes are in the same space and line up. It does not show the surfaces are "
             "anatomically right; a surface can be wrong in the same way as the segmentation."),
            ("Why is a retracted finding kept instead of deleted?",
             "So the record shows the full history of decisions, which matters when results are questioned later."),
        ],
        "videos": [V_FAIL, V_PIAL],
    },
    "electrode_mapping": {
        "title": "Electrode Mapping",
        "what": "The core measurement: each contact's coordinates are checked, converted to FreeSurfer's surface "
                "space, anchored to the cortex, and given a 5 mm disc thickness or a named reason why not.",
        "parts": [
            ("1. Coordinate import", "Reads the configured electrode file (RAVE for these subjects), or a local file "
                                      "whose space you must declare."),
            ("2. Validation and mapping", "Checks the subject name, duplicate contacts and the coordinate "
                                           "conversion, then maps every contact."),
            ("Transform chain and matrices", "The 4x4 matrices from scanner RAS to surface RAS and voxels."),
            ("3. Contact mapping and local thickness", "Counts, the reasons contacts were excluded, the contact table, "
                                                        "and distance to cortex against thickness."),
        ],
        "try": [
            "Keep Configured source and click Validate transforms and map contacts.",
            "Open Transform chain and matrices and find c_ras: the shift between scanner RAS and surface RAS.",
            "Read the exclusion bar chart: which reason removes the most contacts?",
            "Filter the table to shaft A and follow its contacts from deep to superficial.",
        ],
        "read": [
            ("x, y, z, space", "The coordinates as imported, and the space they were declared in."),
            ("x_native, y_native, z_native", "The same point in FreeSurfer surface RAS."),
            ("hemisphere, anatomical_region", "From the nearest midthickness vertex (the anchor)."),
            ("dist_mid_vertex_mm, dist_pial_mm, dist_white_mm", "Distance from the contact to each surface."),
            ("tissue_class, gm_fraction_2mm", "Tissue at the contact's voxel; share of grey matter within 2 mm."),
            ("eligible, local_thickness_mm", "Whether it gets a thickness, and the 5 mm disc value."),
            ("disc_n_valid, disc_area_coverage", "How many valid vertices the disc held, and its area as a share of a flat 5 mm disc."),
            ("missingness, missingness_reason", "Why an excluded contact has no thickness."),
        ],
        "concepts": [
            ("Coordinate spaces", "The same point has different numbers in scanner RAS (the scanner's frame) and "
             "surface RAS (FreeSurfer's frame, shifted by c_ras). Mixing them up would move contacts by about 34 mm here."),
            ("Anchor", "The nearest vertex on the midthickness surface (halfway between white and pial), found "
             "quickly with a KD-tree. It decides the contact's hemisphere, region and disc centre."),
            ("Eligibility, in order", "Manual exclusion; hippocampus, amygdala, subcortical or ventricle; more than "
             "4 mm from midthickness; white matter more than 2 mm from the white surface; medial-wall anchor; too "
             "little cortex in the disc. The first rule that applies is the reason recorded."),
        ],
        "distrust": [
            "The two RAVE coordinate columns disagree by more than 0.05 mm: no thickness is assigned, and rightly so.",
            "White-matter contacts with a thickness (about 45% of assigned values): they inherit the cortex above them by rule.",
            "Contacts more than 2 mm from CT metal (see Figure QC, MRI–CT alignment).",
            "A flag that the nearest pial and midthickness vertices are in different hemispheres.",
        ],
        "careful": "Mapping only writes to outputs/. A local file must have its space declared; MNI is refused.",
        "code": [("src/urneuro/electrodes/importers.py", "reads RAVE, BIDS and generic files; checks subject and duplicates"),
                 ("src/urneuro/electrodes/coordinates.py", "the 4x4 transforms and their checks"),
                 ("src/urneuro/electrodes/mapping.py", "anchors, distances, tissue, eligibility"),
                 ("src/urneuro/electrodes/geodesic.py", "the 5 mm disc")],
        "checks": [
            ("RAVE stores each contact in two spaces. Why is no thickness assigned if they disagree by more than 0.05 mm?",
             "Disagreement means a coordinate or a matrix is wrong, and there is no way to tell which. Refusing is safer than guessing."),
            ("Why are MNI coordinates refused for this step?",
             "MNI is a template brain. Getting back to this patient's own surfaces would need the inverse of a "
             "nonlinear warp, which is not available here, so the thickness would come from the wrong place."),
            ("A contact in the amygdala has no thickness. Which reason does it get, and why does the rule exist?",
             "deep_or_white_matter. The amygdala is not cortical sheet, so a cortical thickness value would be meaningless there."),
        ],
        "videos": [V_LIN, V_COMP, V_KD],
    },
    "figure_qc": {
        "title": "Electrode Figure QC",
        "what": "Builds the electrode figure, then proves it matches the data: a validator reads the finished figure "
                "back and checks every point, colour and label against the tables. Also checks contacts against the CT.",
        "parts": [
            ("3D reconstruction", "The brain with every contact, coloured by thickness. Rotate, zoom, change opacity live."),
            ("Inventory", "Expected vs observed contacts per shaft, from the implant sheets."),
            ("Geometry", "Per shaft: how straight it is, spacing between contacts, and flagged contacts."),
            ("Geodesic sampling", "Disc sizes and coverage, and disc thickness against the straight-line ball."),
            ("Figure-to-data validation", "Each figure check with its result."),
            ("Checklist", "Manual review items for the figure."),
            ("MRI–CT alignment", "CT metal under each contact, slices with contacts drawn, and a registration decision."),
            ("Exports", "PNG and SVG figures."),
        ],
        "try": [
            "On 3D reconstruction, rotate the brain: filled dots have a thickness, open circles do not.",
            "On Geometry, look for a shaft whose contact spacing jumps: it may be numbered wrongly.",
            "On Geodesic sampling, find contacts far from the diagonal: there the straight-line ball reached the opposite bank of a sulcus.",
            "On MRI–CT alignment, centre on a contact and check it sits on bright metal.",
        ],
        "read": [
            ("residual_mm", "How far a contact sits from its shaft's straight line."),
            ("spacing_prev_mm, spacing_next_mm", "Distance to neighbouring contacts (about 3.5 mm expected)."),
            ("disc_n_valid, disc_area_coverage", "Disc size and coverage, as on Electrode Mapping."),
            ("euclid_ball_mean_mm", "Thickness from a straight-line 5 mm ball: a diagnostic only."),
            ("section, check, status, severity", "One row per validator check."),
        ],
        "concepts": [
            ("Geodesic vs straight-line distance", "Geodesic distance is measured along the cortical sheet, like "
             "walking over hills; straight-line distance cuts straight through. Near a sulcus a 5 mm ball can "
             "reach the opposite bank; the geodesic disc cannot."),
            ("Dijkstra's algorithm", "Finds the shortest path along mesh edges from the anchor to every vertex, "
             "stopping at 5 mm. Edge lengths are divided by 1.06 because paths along edges overestimate true distance."),
            ("Testing the tester", "The validator is run on 10 deliberately broken figures; each must fail. A check "
             "that never fails proves nothing."),
        ],
        "distrust": [
            "Zero validator failures shows the picture matches the tables, not that the localization is right.",
            "Orange dashed lines are CT-detected trajectories that were never localized; they have no contacts.",
            "Spacing flags may mean the contact numbering is off; check against the implant sheet.",
        ],
        "careful": "Checklist and registration decisions are recorded permanently under the reviewer's name.",
        "code": [("src/urneuro/figure_qc/visualization.py", "the figure spec and both renderers"),
                 ("src/urneuro/figure_qc/consistency.py", "the figure-to-data validator"),
                 ("src/urneuro/electrodes/geometry.py", "per-shaft geometry"),
                 ("src/urneuro/electrodes/ct_alignment.py", "CT metal checks")],
        "checks": [
            ("Why is the validator tested with deliberately broken figures?",
             "A check that never fails proves nothing. The tampering tests show each check catches the error it is meant to."),
            ("A contact's disc thickness is 2.4 mm but its straight-line ball gives 2.9 mm. What might explain the difference?",
             "The ball likely reached cortex on the opposite bank of a sulcus, which the disc, walking along the sheet, did not."),
            ("Why does the CT check include a left–right mirror control?",
             "If mirrored positions also found metal, the metal test would be too loose. Finding none shows the test can tell contacts from empty brain."),
        ],
        "videos": [V_DIJ, V_KD],
    },
    "clinical": {
        "title": "Clinical Annotations",
        "what": "Clinical statements transcribed from the clinical deck (spike populations, seizure onset and "
                "spread, stimulation results), attached to contacts, plus two concordance checks.",
        "parts": [
            ("Thickness by annotation", "Disc thickness for labelled vs unlabelled contacts, grouped several ways."),
            ("Contact labels", "Every clinical statement per contact, with its source."),
            ("Grey/white concordance", "The clinician's grey/white chart against the segmentation, and contacts to review."),
            ("Target concordance", "Each shaft's planned target against the labels of its deepest contacts."),
        ],
        "try": [
            "On Contact labels, see which contacts the clinicians named, and the source of each statement.",
            "On Grey/white concordance, read the cross-table: off-diagonal cells are disagreements.",
            "On Target concordance, find a shaft whose deepest contacts are not in the planned target.",
            "On Thickness by annotation, change Grouping and see how the groups shift. It is descriptive only.",
        ],
        "read": [
            ("scope, target", "A contact, a bipolar pair or a whole shaft, and which one."),
            ("category, value", "For example interictal_spikes = major, or ictal = onset."),
            ("source", "Where the statement came from (the clinical deck, page or slide)."),
            ("clinical_tissue vs tissue_class", "Clinician's reading vs the segmentation."),
        ],
        "concepts": [
            ("Labelled vs unlabelled", "A contact the clinicians did not mention is not proven uninvolved; nothing "
             "was stated about it. Comparisons are \"labelled vs not labelled\", never \"involved vs uninvolved\"."),
            ("Concordance check", "Comparing two independent readings of the same thing. Disagreements are flagged "
             "for review; neither side is assumed right."),
            ("Why no p-values", "Contacts share shafts and a patient, so they are not independent samples. A proper "
             "test needs mixed-effects models across patients."),
        ],
        "distrust": [
            "Transcription errors: the annotation file was typed from slides.",
            "A target the keyword map cannot interpret is reported as not applicable, never guessed.",
            "Differences between groups in one patient: too few independent samples for any conclusion.",
        ],
        "careful": None,
        "code": [("src/urneuro/clinical.py", "reads annotations, builds labels and concordance tables")],
        "checks": [
            ("Why does this page report no statistical test?",
             "Contacts share shafts and a patient, so they are not independent samples. A test treating them as "
             "independent overstates certainty."),
            ("The segmentation says white matter but the clinician's chart says grey. Which is right?",
             "Neither is assumed right. The contact is flagged for review on the slices; partial-volume effects and "
             "1 mm voxels make boundary contacts genuinely ambiguous."),
            ("A contact has no annotation. Can you call it non-epileptic?",
             "No. The source simply says nothing about it; absence of a label is not evidence of no involvement."),
        ],
        "videos": [V_SBM],
    },
    "electrode_placement": {
        "title": "Electrode Placement (prototype)",
        "what": "A prototype that places every contact automatically from the CT, for a person to review. The lab's "
                "deliverables still use contacts placed by hand in YAEL.",
        "parts": [
            ("CT summary", "Voxel size and the brightest metal value (saturation shows as about 3070)."),
            ("1. Find shafts", "Straight lines of metal found in the CT, as a table and a 3D view."),
            ("2. Name the shafts", "Suggested shaft letters for each line; you confirm every row."),
            ("3. Place every contact", "Fits the contact pattern along each shaft; saturated shafts are estimated."),
            ("4. Review each shaft", "The CT cut along one shaft with its contacts drawn on, plus manual adjustments."),
            ("5. Export", "Saves the placement table; can also write into YAEL's files."),
        ],
        "try": [
            "Click Find shafts and compare the number of lines with the number of planned shafts.",
            "In step 2, compare the suggested letters with the implant map.",
            "In step 4, pick a shaft: each circle should sit on its own bright contact.",
            "Find a shaft marked estimated and see why its contacts are hard to see.",
        ],
        "read": [
            ("line, length_mm", "Each metal line found and its length."),
            ("deep_end, entry", "Brain region at the line's deep end and at its entry; these drive the naming suggestion."),
            ("estimated", "The CT is saturated along the shaft, so contacts were placed from the tip using the expected spacing."),
            ("Profile contrast", "How clearly the contacts stand out along the shaft; low values mean a harder shaft."),
        ],
        "concepts": [
            ("Registration", "The CT was moved into the T1's space by a rigid registration (rotation and shift, no "
             "stretching), done by ANTs through YAEL. Contacts placed in that space line up with the brain surfaces."),
            ("RANSAC line finding", "Repeatedly picks a few metal points, fits a line, and keeps the line most "
             "points agree with. It ignores stray bright voxels that do not fit."),
            ("Tuned vs blind validation", "Placement matched hand placement within 0.09 mm (median) on six "
             "subjects, but it was tuned on those same six. Only a blind test on new subjects shows real accuracy."),
        ],
        "distrust": [
            "Estimated shafts: contacts are inferred, not seen (median 0.89 mm, up to 2.7 mm from hand placement).",
            "Naming suggestions: they matched hand letters on 54 of 76 shafts only.",
            "Crossing or curved shafts, and spacing outside 3.2–3.9 mm: untested.",
        ],
        "careful": "Do not click Fill YAEL plan or Fix YAEL channel numbers while learning: they write into YAEL's "
                   "own files (a backup is kept). Save placement table only writes to outputs/.",
        "code": [("src/urneuro/placement/ct.py", "reads the CT and its registration"),
                 ("src/urneuro/placement/lines.py", "finds shafts"),
                 ("src/urneuro/placement/naming.py", "matches shaft letters to CT lines"),
                 ("src/urneuro/placement/reference.py", "reads validated contacts (deliverables)"),
                 ("src/urneuro/placement/contacts.py", "places contacts"),
                 ("src/urneuro/placement/export.py", "writes the table and YAEL files")],
        "checks": [
            ("Why are contacts on some shafts marked \"estimated\"?",
             "On some CTs the metal is saturated (too bright to tell contacts apart), so those contacts are placed "
             "from the tip using the expected spacing instead of being seen."),
            ("Placement agreed with hand placement to 0.09 mm. Why is that not proof it is accurate?",
             "The method was tuned on the same subjects, and the reference is one person's hand placement, not ground truth."),
            ("Why does a rigid registration suit CT to T1 in the same patient?",
             "It is the same head, so only position and orientation differ; stretching would distort real anatomy. "
             "Brain shift after implantation is the exception it cannot fix."),
        ],
        "videos": [V_REG, V_ANTS, V_YAEL, V_MNE],
    },
    "longitudinal": {
        "title": "Longitudinal MRI (prototype)",
        "what": "A prototype for repeat MRIs: it lists sessions, writes FreeSurfer's longitudinal commands (which "
                "need explicit approval to run) and computes change over time.",
        "parts": [
            ("MRI session inventory", "Every MRI session found per subject; a CT is not counted as an MRI."),
            ("Processing", "The base template's status, the commands to run, and an approval gate."),
            ("Measurements and QC", "Checks that block change if any time point or region is missing, a trajectory "
                                    "plot and change per year."),
        ],
        "try": [
            "Read the session inventory: the only real repeat MRIs are 12 public test subjects (DS174_*, from OpenNeuro "
            "ds000174), not patients.",
            "Note that Launch stays disabled until you tick the approval box and type the subject ID.",
            "Pick a DS174 subject and read the acquisition_settings_match warning under the QC table: its two scans were "
            "acquired at different voxel sizes.",
        ],
        "read": [
            ("base_status", "Whether the subject's within-subject template exists."),
            ("annualized_change_mm_per_year", "Change from first to last time point, per year of actual time."),
        ],
        "concepts": [
            ("Longitudinal stream", "FreeSurfer builds one template from all of a subject's time points, then "
             "re-processes each against it. That reduces noise compared with separate runs per scan."),
            ("Approval gate", "Commands that take hours and write into FreeSurfer folders run only after an explicit "
             "approval, never by accident."),
        ],
        "distrust": [
            "The change values: the pipeline has run end to end on 12 public test subjects, but nothing here has been "
            "validated against an independent measure.",
            "Change across different FreeSurfer builds or streams: Urneuro blocks it.",
            "Change between scans acquired at different voxel sizes: Urneuro warns (acquisition_settings_match) but "
            "still shows the values.",
        ],
        "careful": "Do not click Launch: it starts recon-all runs that take hours.",
        "code": [("src/urneuro/longitudinal.py", "inventory, commands, approval gate, change")],
        "checks": [
            ("Why can the ds000174 change values not be read as brain change?",
             "Every subject's baseline was 0.88 x 1.2 x 0.88 mm and the follow-up 1 mm, so part of the measured "
             "thinning may come from the acquisition; acquisition_settings_match flags this."),
            ("Why must change use actual scan dates rather than visit numbers?",
             "Visits are not evenly spaced. Change per year needs the real time between scans."),
            ("Why does one missing region at one time point block all change values?",
             "Otherwise averages would mix different sets of regions at different times, and the change would be an artefact."),
        ],
        "videos": [V_FAIL],
    },
    "longitudinal_research": {
        "title": "Longitudinal Analytics",
        "what": "Cohort statistics and publication figures for thickness change, and for how change relates to "
                "baseline interictal spiking. No patient has a repeat MRI or spike rates yet, so the "
                "electrophysiology analyses run only on a SYNTHETIC cohort with known effects, labelled on every "
                "figure.",
        "parts": [
            ("Settings", "Data source, analysis label (EXPLORATORY or PRESPECIFIED), time points, change measure, "
                         "correction, QC exclusion, covariates and the electrode thresholds."),
            ("Regional change", "Heatmap, ranked change with CIs and the distribution of change, one value per "
                                "patient per region."),
            ("Trajectories", "A mixed model of thickness against actual years for one region."),
            ("Surface maps", "Baseline, follow-up and change in four views on one colour scale."),
            ("Change vs spiking / SOZ / irritative", "Mixed models with patients as the grouping factor."),
            ("Robustness and Export", "Leave-one-patient-out and QC, outlier and distance sensitivity; export "
                                      "of SVG, PDF and PNG with the plotted data and settings."),
        ],
        "try": [
            "Choose the SYNTHETIC cohort and check that the within-patient spike slope on Change vs spiking is close "
            "to the injected effect shown in the banner.",
            "Turn on Exclude subjects failing acquisition_settings_match and watch the patient count and estimates "
            "change.",
            "Set the injected effect to 0 and see the within-patient interval include zero.",
        ],
        "read": [
            ("estimate, ci_low, ci_high", "The effect and its 95% interval in the stated units."),
            ("p_adjusted", "The p-value after Benjamini–Hochberg or Holm correction across the family."),
            ("survives_correction", "Whether the adjusted p is below 0.05; blank when no test was possible."),
        ],
        "concepts": [
            ("Patients are the unit", "Regions and contacts within one patient are not independent, so models "
                                      "carry a patient random intercept or use one value per patient."),
            ("Within vs between", "A region spiking more than the patient's other regions (within) is a different "
                                  "question from a patient spiking more than other patients (between)."),
            ("Baseline vs longitudinal electrophysiology", "One spike measurement at the SEEG admission can be "
                                                           "associated with later change; that is not repeated "
                                                           "electrophysiology, and neither shows cause."),
        ],
        "distrust": [
            "Any SYNTHETIC figure as a finding: it only shows that the methods recover known values.",
            "Cohort change when every subject fails acquisition_settings_match (all 12 ds000174 subjects do).",
            "Mixed-model intervals with fewer than about ten patients: check the leave-one-patient-out range.",
        ],
        "code": [("src/urneuro/longitudinal_stats.py", "statistics and result records"),
                 ("src/urneuro/longitudinal_figures.py", "figures and export"),
                 ("docs/LONGITUDINAL_ANALYTICS_AUDIT.md", "what exists, what is missing, the statistical plan")],
        "checks": [
            ("Why are contacts not treated as independent observations?",
             "Contacts in one patient share that patient's brain, disease and scans; treating them as independent "
             "patients inflates the sample size and gives intervals that are too narrow."),
            ("Why is the electrode overlay turned off for real longitudinal surfaces?",
             "Contacts are localized on a cross-sectional reconstruction, while the base template and .long. "
             "surfaces are in the base space; the tp-to-base transform is not applied yet."),
            ("What does a significant association between baseline spike rate and later thinning not show?",
             "That spiking causes thinning: lesion type, seizure burden, medication and electrode placement can "
             "drive both."),
        ],
        "videos": [V_SBM, V_FAIL],
    },
    "group_differences": {
        "title": "Group differences",
        "what": "How two groups of people differ in cortical thickness (for the public ds000174 cohort: cannabis "
                "users vs controls), shown as pictures first and numbers second. Every section says which test was "
                "run and how to read it. Nothing here is a finding about patients.",
        "parts": [
            ("Settings", "Which covariate splits the groups, which group is the reference, the measurement (change "
                         "per year, or thickness at the first or last scan) and the correction for testing many "
                         "regions at once."),
            ("1. Who is being compared", "Each person as a dot by age, the sex mix, and how similar the groups are "
                                         "(standardized differences)."),
            ("2. Where do the groups differ?", "A brain map coloured by the size of the difference, a ranked chart "
                                               "of every region with its 95% interval, and a one-paragraph "
                                               "summary."),
            ("3. One region", "Every person's value in both groups, and, with two scans, each person's change "
                              "from first to last scan with the group averages."),
            ("4. Clinical score", "Whether a score such as CUDIT goes with thickness in that region."),
            ("5. Methods", "Everything above in a few lines, and the results as a CSV."),
        ],
        "try": [
            "Read the summary under section 2, then find the same region at the top of the ranked chart and on the "
            "brain map.",
            "Switch the correction to None and watch how many regions look different; switch back and read why "
            "that view is only exploratory.",
            "Pick the left lateral orbitofrontal region in section 3 and compare the bold lines in the over-time "
            "picture: parallel or diverging?",
            "In section 4, compare the correlation for one group only with everyone together.",
        ],
        "read": [
            ("Hedges' g", "Size of the difference in standard deviations: about 0.2 small, 0.5 medium, 0.8 large."),
            ("95% interval", "The range of differences compatible with the data; crossing zero means no difference "
                             "is also compatible."),
            ("adjusted p", "The p-value after correcting for the number of regions tested; below 0.05 counts as "
                           "a difference."),
            ("standardized difference", "How far apart the groups are on a background variable, in standard "
                                        "deviations; under 0.1 is well balanced."),
        ],
        "concepts": [
            ("One value per person", "Each test uses one number per person per region, so people (not regions or "
                                     "surface points) are the independent units. With two scans each, asking whether "
                                     "the groups changed differently is the same as comparing each person's change "
                                     "per year between the groups."),
            ("Effect size before p-value", "A p-value says whether a difference could be chance, not how big it is. "
                                           "With small groups a medium effect can be 'not significant'; the same "
                                           "logic is why group balance is judged by standardized differences, not "
                                           "by a test."),
            ("Many tests", "Testing 68 regions at p < 0.05 gives about three false alarms on average. A correction "
                           "(false discovery rate, Holm or Bonferroni) raises the bar for each region."),
        ],
        "distrust": [
            "Absolute change over time in ds000174: every person's scan settings differed between the visits, so "
            "change within a group includes that. Compare groups instead.",
            "A region chosen because it looks most different, then tested again: that is circular.",
            "Background differences (here, age) that the page does not adjust for yet.",
            "Any correlation as a cause.",
        ],
        "code": [("src/urneuro/group_stats.py", "the tests and plain-language summaries"),
                 ("src/urneuro/group_figures.py", "the figures"),
                 ("tests/test_group_stats.py", "checks on synthetic groups with known differences")],
        "checks": [
            ("Why can a region have a large effect size but no significant difference?",
             "With few people, the 95% interval is wide and crosses zero, and the correction for 68 regions raises "
             "the bar further: the data cannot rule out no difference."),
            ("Why compare change between the groups rather than look at each group's change?",
             "A change of scanner settings between visits shifts everyone; it cancels when the groups are compared, "
             "but not within a group."),
            ("Why is there no p-value for age balance?",
             "With small groups a test rarely reaches significance even when the groups differ noticeably, so "
             "'not significant' would wrongly suggest they are matched."),
        ],
        "videos": [V_SBM, V_FAIL],
    },
    "structure_function": {
        "title": "Structure and function",
        "what": "Whether contacts in thinner or thicker cortex show more interictal spikes, inside each patient, "
                "from one MRI per patient. Until spike counts exist, the figures are made from a SYNTHETIC cohort "
                "with a known answer, so you can see what the analysis does. Nothing here shows cause.",
        "parts": [
            ("Data", "Your mapped patients, or the SYNTHETIC cohort with an effect you choose (0 = none)."),
            ("Which figures can be made now", "Each planned figure, whether it is ready, and what it still needs."),
            ("Thickness vs spikes", "The main figure: each patient's contacts, one correlation per patient, three "
                                    "ways to estimate the same thing, and how much the answer depends on the "
                                    "thickness measure."),
            ("Overview (one patient)", "One patient's surface, thickness map, spike burden and clinical classes, all "
                                       "from the same viewpoint."),
            ("Methods and QC", "How many contacts were kept and why the rest were not, and checks on how "
                               "thickness was measured."),
            ("Downloads", "Every figure as SVG, PDF and 600 dpi PNG, with the plotted data and the statistics."),
        ],
        "try": [
            "Choose the SYNTHETIC cohort with effect 0. In panel d, compare the grey circles (raw thickness) with "
            "the purple dots (region-relative): the grey ones show an association that is only region.",
            "Set the effect to −0.3 and check that the pooled diamond in panel b moves below zero.",
            "Change the seed a few times with effect 0 and watch how far the pooled estimate wanders by chance.",
        ],
        "read": [
            ("r", "Correlation inside a patient, from −1 to 1; 0 means no straight-line relation."),
            ("tau² and I²", "How much patients truly differ in their correlation; I² near 0% means the differences "
                            "between patients look like chance."),
            ("rate ratio per SD", "How many times higher the spike rate is for a contact one standard deviation "
                                  "thicker; 1 means no change."),
            ("not labelled", "The clinical report does not mention this contact. It is unknown, not healthy."),
        ],
        "concepts": [
            ("The patient is the unit", "Hundreds of contacts from eight people are still eight people. Contacts on "
                                        "one shaft or in one patient share a brain, a recording and medication, so "
                                        "each patient is analysed first and the patients are then combined."),
            ("Region is a confounder", "Some regions are thicker and also spike more (mesial temporal cortex, for "
                                       "example). Comparing raw thickness across regions would mix the two, so "
                                       "thickness is compared with its own region, and spike rate is compared "
                                       "within each region too."),
            ("Association, not cause", "Thin cortex could raise spiking, spiking could thin cortex, or both could "
                                       "come from something else. With one MRI per patient these cannot be told "
                                       "apart."),
        ],
        "distrust": [
            "Any SYNTHETIC result as a finding: it only shows the method recovers an effect put in on purpose.",
            "A narrow interval from the mixed model or the count model with fewer than about 10 patients.",
            "Raw thickness (grey in panel d) as evidence: it carries region differences.",
            "Contacts that are not labelled treated as healthy or non-involved tissue.",
        ],
        "careful": "The disc radius check reads each patient's FreeSurfer surfaces and writes one table per patient "
                   "to outputs/; it does not change any source file.",
        "code": [("src/urneuro/structure_function/stats.py", "per-patient correlations, pooling, mixed and count "
                                                              "models, sensitivity"),
                 ("src/urneuro/structure_function/figures.py", "the three figures and their export"),
                 ("src/urneuro/structure_function/synthetic.py", "the SYNTHETIC cohort with a known effect"),
                 ("tests/test_structure_function.py", "checks that the null cohort gives no effect and the "
                                                      "effect cohort recovers its sign")],
        "checks": [
            ("Why is the sample size the number of patients, not the number of contacts?",
             "Contacts from one patient are not independent: they share that patient's brain, recording and "
             "medication. Treating them as independent would make the result look far more certain than it is."),
            ("Raw thickness shows a strong positive association in the SYNTHETIC cohort with effect 0. Why?",
             "Thicker regions were made to spike more. Raw thickness mixes regions, so it picks up that region "
             "difference; region-relative thickness compared within region does not."),
            ("A contact is not mentioned in the clinical report. Can it be used as a healthy control?",
             "No. Not mentioned means unknown; only an explicit non-involved label says the clinicians judged it "
             "outside the seizure network, and even that is not healthy tissue."),
        ],
        "videos": [V_SBM, V_FAIL],
    },
}

# Shown on the last page of the tour.
AFTER_TOUR = ("To check your understanding of the code itself, read one test file in tests/ next to the module it "
              "tests.", [V_PANDAS, V_TEST])
