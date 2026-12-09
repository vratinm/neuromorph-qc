# Electrode Placement (prototype)

Places every sEEG contact automatically from the CT registered to the T1, for review in the **Electrode Placement**
page. Code: `src/urneuro/placement/`; page: `pages/electrode_placement.py`; tests: `tests/test_placement.py`
(synthetic CT only).

## Inputs (site configuration)

| Input | Config key | Made by |
|---|---|---|
| Raw CT and `CT_IJK_to_MR_RAS.txt` | `electrodes.coregistration.ct_raw`, `ct_ijk_to_mr_ras` | YAEL preprocessing |
| FreeSurfer recon (orig, brainmask, aparc+aseg) | `freesurfer.subjects_dirs` | recon-all |
| EDF channel plan: shaft, contact, EDF channel | `electrodes.implant_sheets.edf_channels` | `edf_channels.py` |
| YAEL plan (optional, for export) | folder of the `rave_electrodes_csv` source | YAEL |

## Steps

1. **Find shafts** (`lines.py`): straight lines through the metal inside the brain (sequential RANSAC); pieces of one
   shaft split at a long gap (grouped contacts) are joined when collinear (within 5 degrees and 1.5 mm, gap under 16 mm).
2. **Name shafts** (`naming.py`): the letters are the subject's own. If the subject has validated contacts
   (`deliverables/<subject>_electrodes_MNI.csv`, else YAEL's saved `electrodes.csv`), each letter gets the CT line
   those contacts lie on (`reference.py`). Otherwise it is matched from the subject's own map (`targets.tsv`: target,
   entry, side; R-prefixed shafts stay right), line length and front-to-back order; the NMH letter table helps only
   where the map shows a letter keeps its usual meaning. Every row that is not validated or high confidence must
   be ticked as checked before contacts can be placed.
3. **Place contacts** (`contacts.py`): follow the metal, fit an even or grouped contact pattern to the CT brightness
   peaks, centre each contact on its blob. Saturated shafts are placed from the tip and flagged "estimated".
4. **Review**: the CT cut along each shaft with the contacts drawn on; move, re-space or re-pattern a shaft; accept.
5. **Export** (`export.py`): `outputs/<subject>/placement/placement.csv` (FreeSurfer tkrRAS, EDF channel per contact,
   with provenance); fill YAEL's `electrodes_unsaved.csv` (backup kept); after saving in YAEL, set every saved contact
   to its EDF channel (YAEL numbers out-of-order shafts by sorted channel).

## Validation (2026-11-25)

Against hand placements of NM27 to NM32 (76 shafts, 934 contacts), given each shaft's line, letter and count:

| Contacts | Count | Median | Within 1 mm | Max |
|---|---|---|---|---|
| Visible in the CT | 901 | 0.09 mm | 99.1% | 1.40 mm |
| CT saturated (estimated) | 33 | 0.89 mm | about half | 2.71 mm |

All 76 shafts were found as lines. Naming suggestions matched the hand-assigned letters for 54 of 76 shafts.

## Validation against the deliverables (2026-12-06)

`scripts/validate_placement.py` runs the whole automatic process on NM27 to NM32 and NM36 and compares it with each
subject's validated deliverable (88 shafts, 1101 contacts; deliverable and YAEL's saved file agree within 0.008 mm).

| Step | Result |
|---|---|
| Shaft found as a CT line | 88 of 88 (within 0.5 mm of the validated contacts) |
| Contacts within 1 mm, on the right line | 1041 of 1101; per-shaft median 0.11 mm; worst 2.71 mm (saturated shafts) |
| Naming from the deliverables | 88 of 88 |
| Naming from the subject's map only (as for a new subject) | 74 of 88; 12 of the 14 misses marked low confidence |
| Old naming (fixed NMH letter table) | 66 of 88 |

The map-based rules were written while looking at these same seven subjects, so a new subject may do worse.
A wrong name puts a shaft on another electrode (11 to 123 mm away), which looks plausible on the CT strip: the
confirmation step is there for that. Never fill YAEL's plan for a subject that already has a saved localization
(the page refuses since 2026-12-06, after it overwrote NM30's working file; restored from the backup).

## Limits

* Reference = hand placements, not ground truth; the method was tuned on the same six subjects (no blind test yet).
* Saturated CTs (brightest metal near 3070) leave contacts invisible on some shafts: those are estimates.
* Naming is a suggestion. Crossing shafts, curved shafts and contact spacing outside 3.2 to 3.9 mm are untested.
* MNI coordinates and region labels still come from YAEL after saving.
