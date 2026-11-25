# Electrode Placement (prototype)

Places every sEEG contact automatically from the CT registered to the T1, for review in the **Electrode Placement**
page. Code: `src/neuromorph_qc/placement/`; page: `pages/electrode_placement.py`; tests: `tests/test_placement.py`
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
2. **Name shafts** (`naming.py`): suggests which line is which planned shaft from the NMH letter convention
   (deep-end and entry regions), line length and front-to-back order. The reviewer confirms every row.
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

All 76 shafts were found as lines. Naming suggestions matched the hand-assigned letters for 54 of 76 shafts
(all 10 on NM27 and 11 on NM31; letters outside the NMH convention are matched by length only).

## Limits

* Reference = hand placements, not ground truth; the method was tuned on the same six subjects (no blind test yet).
* Saturated CTs (brightest metal near 3070) leave contacts invisible on some shafts: those are estimates.
* Naming is a suggestion. Crossing shafts, curved shafts and contact spacing outside 3.2 to 3.9 mm are untested.
* MNI coordinates and region labels still come from YAEL after saving.
