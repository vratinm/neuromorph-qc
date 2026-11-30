"""Guided-tour text for each app page (interface content only; no computation).

Shown when "Guided tour" is on in the sidebar. Each entry says what the page shows, three things to try, one
concept in plain words, a self-check question with its answer, and videos whose titles were checked on YouTube
(2026-11-30).
"""

from __future__ import annotations

V_RECON = ("FreeSurfer Lecture #1: Overview of FreeSurfer and recon-all", "https://www.youtube.com/watch?v=zeFPx0fMXRQ")
V_ROI = ("FreeSurfer #11: ROI Analysis", "https://www.youtube.com/watch?v=ho_cFxkXS5E")
V_SBM = ("Surface-based morphometry in MRI using FreeSurfer (ILAE)", "https://www.youtube.com/watch?v=i3gqVpv-AcA")
V_FAIL = ("FreeSurfer Lecture #2: Group Analyses and Failure Modes", "https://www.youtube.com/watch?v=qCC4IsLWWGE")
V_PIAL = ("FreeSurfer #13: SkullStripping and Pial Surface Errors", "https://www.youtube.com/watch?v=WaPtktm2EX4")
V_REG = ("Basics of Image Processing: Image Registration", "https://www.youtube.com/watch?v=ecu8kreTwYM")
V_YAEL = ("Yet Another Electrode Localization: a short demo", "https://www.youtube.com/watch?v=dSxJqBiw3sk")
V_LIN = ("3Blue1Brown: Linear transformations and matrices", "https://www.youtube.com/watch?v=kYB8IZa5AuE")
V_COMP = ("3Blue1Brown: Matrix multiplication as composition", "https://www.youtube.com/watch?v=XkY2DOUCWMU")
V_KD = ("K-NN Part 5: KD Trees", "https://www.youtube.com/watch?v=SnFqx3M28wQ")
V_DIJ = ("Computerphile: Dijkstra's Algorithm", "https://www.youtube.com/watch?v=GazC3A4OQTE")

GUIDE: dict[str, dict] = {
    "overview": {
        "title": "Overview",
        "what": "Every reconstruction Urneuro found, with its status and what is missing. A new subject appears here first.",
        "try": [
            "Pick NM28 in the sidebar's Subject box. Every other page then shows NM28.",
            "Find NM28's row: its status is Complete, and the warnings mention the pial.T1 fallback (a lost symlink).",
            "Use the Missing input filter to see which subjects have no electrodes or no CT.",
        ],
        "concept": ("Reconstruction status",
                    "Complete means every required file exists and recon-all recorded \"finished without error\". "
                    "Files alone are not enough: a run that crashed can leave files behind."),
        "check": ("NM25 shows Missing. What does that mean, and does Urneuro fill anything in?",
                  "No reconstruction folder was found for NM25. Urneuro never guesses or fills in values; the subject "
                  "simply has no measurements until a reconstruction exists."),
        "videos": [V_RECON],
    },
    "thickness": {
        "title": "Cortical Thickness",
        "what": "Regional cortical thickness for the selected subject: FreeSurfer's own value per region, next to "
                "Urneuro's independent recomputation of it.",
        "try": [
            "On Regional, choose lh and find the thickest and the thinnest region.",
            "In the table under the chart, compare mean_thickness_mm with computed_mean_uniform_mm. They should agree to about 0.001 mm.",
            "Open Surface map to see thickness at every vertex on the inflated brain.",
        ],
        "concept": ("ThickAvg and the recomputed mean",
                    "ThickAvg in aparc.stats is the plain average of vertex thickness over a region. Recomputing it "
                    "independently and getting the same number shows the files were read and matched correctly."),
        "check": ("Why do the uniform and area-weighted means differ, and which one matches ThickAvg?",
                  "The area-weighted mean gives vertices with larger surrounding area more weight. FreeSurfer's "
                  "ThickAvg is the plain (uniform) average, so the uniform mean matches it: within 0.0012 mm across "
                  "476 regions."),
        "videos": [V_ROI, V_SBM],
    },
    "freesurfer_qc": {
        "title": "FreeSurfer QC",
        "what": "Whether the reconstruction can be trusted: automated checks, a slice viewer with the surfaces drawn "
                "on, and the decision a person records.",
        "try": [
            "On Automated checks, read the warnings. An Euler number below -100 means the first surface had many defects.",
            "Open Anatomical viewer and step through coronal slices: the drawn lines are the white and pial surfaces, and they should follow the grey matter.",
            "Before Manual QC, type your name in the sidebar's Reviewer box. A decision is only saved with a name.",
        ],
        "concept": ("Euler number",
                    "A count of holes and handles in the first, uncorrected surface; a surface shaped like a sphere "
                    "has 2. Very negative values (NM29: -406 and -452) mean FreeSurfer had to fix many defects, so "
                    "those surfaces need a look by eye."),
        "check": ("Why can an automated check never set the manual QC status?",
                  "Automated checks only catch problems someone thought to define. A reconstruction can pass all of "
                  "them and still be wrong; the manual status records that a person actually looked."),
        "videos": [V_FAIL, V_PIAL],
    },
    "electrode_placement": {
        "title": "Electrode Placement (prototype)",
        "what": "A prototype that places every contact automatically from the CT, for a person to review. The lab's "
                "deliverables still use contacts placed by hand in YAEL.",
        "try": [
            "Click Find shafts: each line found is a straight run of bright metal in the CT.",
            "In step 2, compare the suggested shaft letters with the implant map.",
            "In step 4, pick a shaft: each circle should sit on its own bright contact in the CT cut along the shaft.",
        ],
        "concept": ("Registration",
                    "The CT was moved into the T1's space by a rigid registration (rotation and shift, no "
                    "stretching), done by ANTs through YAEL. Contacts are placed in that shared space, so they line "
                    "up with the brain surfaces."),
        "check": ("Why are contacts on some shafts marked \"estimated\"?",
                  "On some CTs the metal is saturated (too bright to tell contacts apart). Those contacts are placed "
                  "from the tip using the expected spacing instead of being seen directly."),
        "videos": [V_REG, V_YAEL],
    },
    "electrode_mapping": {
        "title": "Electrode Mapping",
        "what": "The core measurement: each contact's coordinates are checked, converted to FreeSurfer's surface "
                "space, anchored to the cortex, and given a 5 mm disc thickness or a named reason why not.",
        "try": [
            "Keep Configured source and click Validate transforms and map contacts.",
            "Open Transform chain and matrices: the 4x4 matrices that convert scanner RAS to surface RAS.",
            "In section 3, sort the table by missingness and read why contacts were excluded.",
        ],
        "concept": ("Coordinate spaces",
                    "The same point has different numbers in scanner RAS (the scanner's frame) and surface RAS "
                    "(FreeSurfer's frame, shifted by c_ras). Mixing them up would move contacts by about 34 mm on "
                    "these subjects."),
        "check": ("RAVE stores each contact in two spaces. Why is no thickness assigned if they disagree by more than 0.05 mm?",
                  "Disagreement means a coordinate or a matrix is wrong, and there is no way to tell which. "
                  "Refusing is safer than guessing."),
        "videos": [V_LIN, V_COMP, V_KD],
    },
    "figure_qc": {
        "title": "Electrode Figure QC",
        "what": "Builds the electrode figure, then proves it matches the data: a validator reads the finished figure "
                "back and checks every point, colour and label against the tables.",
        "try": [
            "On 3D reconstruction, rotate the brain: filled dots have a thickness, open dots do not.",
            "Open Geodesic sampling to see how many valid vertices each contact's disc contained.",
            "Open Figure-to-data validation: zero failures means the picture shows exactly what the tables say.",
        ],
        "concept": ("Geodesic vs straight-line distance",
                    "Geodesic distance is measured along the cortical sheet, like walking over hills; straight-line "
                    "distance cuts straight through. Near a sulcus a 5 mm straight-line ball can reach the opposite "
                    "bank; the geodesic disc cannot."),
        "check": ("Why is the validator tested with deliberately broken figures?",
                  "A check that never fails proves nothing. The 10 tampering tests show that each check catches the "
                  "error it is meant to."),
        "videos": [V_DIJ],
    },
    "clinical": {
        "title": "Clinical Annotations",
        "what": "Clinical statements transcribed from the clinical deck (spike populations, seizure onset and "
                "spread, stimulation results), attached to contacts, plus two concordance checks.",
        "try": [
            "Open Contact labels to see which contacts the clinicians named, and the source of each statement.",
            "Open Grey/white concordance: flagged rows are where the segmentation and the clinician's chart disagree.",
            "Open Thickness by annotation: it is descriptive only, with no p-values.",
        ],
        "concept": ("Labelled vs unlabelled",
                    "A contact the clinicians did not mention is not proven uninvolved; nothing was stated about it. "
                    "That is why comparisons are \"labelled vs not labelled\", never \"involved vs uninvolved\"."),
        "check": ("Why does this page report no statistical test?",
                  "Contacts share shafts and a patient, so they are not independent samples. A test that treats them "
                  "as independent overstates certainty; proper tests need mixed-effects models across patients."),
        "videos": [],
    },
    "longitudinal": {
        "title": "Longitudinal MRI (prototype)",
        "what": "A prototype for repeat MRIs: it lists sessions, writes FreeSurfer's longitudinal commands (which "
                "need explicit approval to run) and computes change over time.",
        "try": [
            "Read the session inventory: no subject has a real repeat MRI yet.",
            "Note that Launch stays disabled until you tick the approval box and type the subject ID.",
        ],
        "concept": ("Longitudinal stream",
                    "FreeSurfer builds one template from all of a subject's time points, then re-processes each time "
                    "point against it. That reduces noise compared with separate runs per scan."),
        "check": ("Why is this page a low priority right now?",
                  "There is no real repeat MRI to run it on; it has only been tested on synthetic data."),
        "videos": [],
    },
}
