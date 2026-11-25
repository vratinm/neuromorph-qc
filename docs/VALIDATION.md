# Validation record

Results below were produced on 2026-11-23 on this Mac. "Real data" means the local YAEL/RAVE FreeSurfer
reconstructions. These were produced with **FreeSurfer 7.3.2** (build stamp), not 8.2.0; 8.2.0 is installed
locally and is used only for the `mri_info` cross-check.

## Automated tests (synthetic data only)

`pytest`: **107 passed** (67 original, 26 audit regressions, 14 clinical-annotation tests). Fixtures are synthetic icosphere "brains" with analytically known thickness, labels,
volumes and a non-zero c_ras, so scanner RAS ≠ surface RAS. No patient data are in the tests.

Coverage: stats parsing (including dropping identifying header fields), vertex loading, validity codes,
hemisphere/label mapping, vertex-count mismatch, missing files, pial fallback, discovery statuses (Complete,
Incomplete, Unknown, Failed, Unreadable, Missing), CT not counted as an MRI session, automated QC (including a
wrong-space surface caught by ribbon alignment), overlay transform landing on the segmentation boundary, manual
QC persistence/retraction, transforms and inverses, landmark failure blocking thickness, importers (RAVE
unlocalized rows, BIDS coordsystem/units, an undeclared generic space rejected), geodesic discs (flat analytic,
folded sheet where the Euclidean ball crosses banks but the disc does not, disconnected components, invalid
vertices, sparse meshes, sphere vs analytic geodesic), point-to-triangle distance, geometry (ordering,
outliers, duplicates, gaps), provisional-trajectory matching, figure spec conventions, the figure validator on an
untampered figure plus **10 tampering cases that must fail**, inventory expected-vs-observed, longitudinal
commands/approval gate, change/annualization, irregular intervals, and blocking on a missing time point or
mixed streams; MRI–CT checks with metal at known positions (a 6 mm matrix error must fail).

## Real-data checks

**1. Native ThickAvg vs vertex map** (7 subjects × 68 regions). FreeSurfer 7.3.2 `ThickAvg` equals the
**uniform** mean of `?h.thickness` over valid vertices of the label: median |diff| 0.0002 mm, max 0.0012 mm,
which is the 3-decimal rounding in the stats file. Valid-vertex counts equal `NumVert` (max difference 2). The
area-weighted mean differs (median 0.014 mm, max 0.16 mm), so it is kept as a separate statistic.

**2. Surface → voxel transform** (ribbon alignment, 14 hemispheres). Points 1 mm inside the white surface are WM
in 96.1–99.1 % of samples, and points 1 mm outside are cortex in 96.8–98.9 %.

**3. Coordinate spaces** (5 subjects with RAVE tables, 798 contacts). Tkr and scanner columns agree after
transformation to ≤ 8.8×10⁻⁶ mm. Treating the two spaces as identical would err by ≈34 mm. nibabel matrices
equal FreeSurfer 8.2.0 `mri_info` output (max diff 4.7×10⁻⁶).

**4. Independent re-implementation check (NM27, 46 contacts).** Compared with the lab's MATLAB pipeline
(`thk_sample/thk_contacts`, run 2026-10-04): coordinates identical, eligibility 46/46, anchor vertex 46/46, and
**5 mm geodesic-disc thickness identical for all 32 eligible contacts (max |diff| 0.000000 mm)**, with identical
disc vertex counts. Reproduce with `neuromorph-qc crossvalidate NM27`. This shows the two implementations agree;
it does not validate the shared method choices (midthickness, edge scale, eligibility rules).

**5. Figure reproduction.** The NM27 sanity figure's data state (9 shafts; 4 localized, 46 contacts; 5
provisional) is reproduced from the 2026-10-04 electrode snapshot. The 5 provisional CT rows are picked by
trajectory matching, the same rows the MATLAB script treated as unplaced. Figure-to-data validation: 0 failures.

**6. MRI–CT.** RAVE's `CT_IJK_to_MR_RAS.txt` maps **0-based** CT voxels to T1 scanner RAS: resampling the raw
CT through it reproduces RAVE's own `ct_in_t1` with r = 0.997 (1-based: r = 0.83). Contacts with CT ≥ 2500
within 1.5 mm: NM27 100 % (127), NM28 90.4 % (166), NM29 98.4 % (187), NM30 97.1 % (138), NM32 100 % (180).
Contacts > 2 mm from the local metal centroid: NM28 11, NM29 4, NM30 3, NM27 0, NM32 0. The left/right mirror
control is negative in all five. The T1 reference centre equals orig.mgz `c_ras` (0.000 mm) in all five.
NM27's 46-contact snapshot behind the reference figure sat farther from metal (median 1.16 mm, 3 contacts
> 2 mm) than the current localization (median 0.39 mm, 0 > 2 mm).

## Geodesic edge-scale measurement

`neuromorph-qc validate-geodesic` measures the Dijkstra path / true geodesic ratio for vertex pairs at 3.5–6.5 mm:

| Mesh | mean edge (mm) | median ratio | Jaccard (disc vs true), unscaled → scaled |
|---|---|---|---|
| flat, regular, 1 mm | 1.14 | 1.062 | 0.90 → 1.00 |
| flat, jittered, 1 mm | 1.16 | 1.061 | 0.88 → 0.94 |
| flat, regular, 0.8 mm | 0.91 | 1.062 | 0.93 → 1.00 |
| icosphere L5, R = 40 mm | 1.51 | 1.112 | 0.93 → 0.93 |
| icosphere L6, R = 60 mm | 1.13 | 1.108 | 0.89 → 0.94 |

The overestimate depends on the triangulation (≈6 % on these flat meshes, ≈11 % on icospheres). 1.06 is kept
for consistency with the lab pipeline. It has **not** been measured on real FreeSurfer meshes, which have no
analytic geodesic; an exact-geodesic method (e.g. MMP or a heat method) would remove this approximation.

## Findings in the current data (automated; need expert review)

* NM28, NM29, NM30: `?h.pial` symlink missing; `?h.pial.T1` used (warning).
* NM27: `IsRunning` lock and a status-log step from a later run (2026-10-15, FreeSurfer 8.2.0) after the
  successful 7.3.2 finish. No required output has a modification time after that run started.
* Euler number below −100: LC16 lh (−134), NM29 lh/rh (−406/−452).
* yael_demo_001: Incomplete (no aparc/stats/orig/brain).
* Geometry: alternating ~2.6/4.4 mm spacing on NM27 shafts C and T; a 36° bend on NM29 S (contacts 6–7);
  two ~13 mm gaps on NM32 Y (consistent with a grouped-contact design; check the implant sheet).
* MRI–CT: contacts > 2 mm from the local CT metal centroid (NM28 11, NM29 4, NM30 3) need slice review.
* NM27 current localization: all 9 CT-detected rows are now matched by localized shafts, so the reference
  figure's "5 provisional shafts" are now localized (B, C, D, O, T). Shaft Y has no CT row.

## External audit (2026-11-23)

An independent audit of commit 594d0dc reported 16 findings with synthetic reproducing probes. All 16 were
confirmed against the code and fixed; `tests/test_audit_regressions.py` asserts the corrected behaviour, and the
audit's own probes no longer reproduce any of them. Summary of the fixes:

| ID | Fix |
|---|---|
| F01 | Declared subject in a coordinate file must equal the reconstruction (or a configured alias); mixed files rejected |
| F02 | Tissue classes require ribbon/aseg on orig.mgz's grid and world space; otherwise no thickness is assigned and the reason is recorded |
| F03 | Surface cache keyed by input-file fingerprints and all scientific settings (UI cache too) |
| F04 | Duplicate contact IDs rejected before mapping; all joins validated one-to-one |
| F05 | Longitudinal QC checks every (time point, hemisphere, region); change requires every region at every time point |
| F06 | Unknown build stamps or a missing base-tps file fail QC and block change |
| F07 | Validator checks trace visibility/opacity, one drawing per contact, shaft polylines vs source, structured caption fields |
| F08 | Embedded viewer JSON and file name are script-safe; hover text is HTML-escaped |
| F09 | NIfTI tkregister matrix uses FreeSurfer's fixed axis convention (matches `MGHHeader.get_vox2ras_tkr`) |
| F10 | Grey-matter fraction uses physical voxel-centre distance; radius configurable and named in the column |
| F11 | Non-numeric/non-finite stats values, missing columns and duplicate regions are errors, not NaN |
| F12 | BIDS coordsystem sidecar must match sub/ses/acq/space exactly; contradictory space metadata rejected |
| F13 | Disc adequacy also needs valid area ≥ 0.5·πr², reach close to the radius, and no exhausted mesh component |
| F14 | Generated longitudinal script keeps the caller's FREESURFER_HOME (or fails clearly) instead of a literal string |
| F15 | Trajectory endpoints parsed strictly (exactly three finite numbers; exponent notation supported) |
| F16 | Output paths confined to the output root; root may not overlap a source subjects directory |

The 17th probe (scaled discs can include vertices up to radius × edge_scale = 5.3 mm of true distance along
straight edge directions) is a property of the edge-scale approximation, now stated in METHODS.

Real-data effect: after the fixes, eligible-contact counts are unchanged for all five electrode subjects
(93, 125, 112, 94, 124), the NM27 cross-check with the MATLAB pipeline is still exact (46/46 eligibility and anchors,
max thickness difference 0.000000 mm), and all six real figures pass the stricter figure validation. Before the change,
every real eligible disc already had valid area ≥ 0.62·πr² and reached ≥ 4.5 mm.

## Not validated

* No expert manual review has been recorded; all manual QC statuses are "Not reviewed".
* No real repeat MRI exists. The longitudinal module is tested only on synthetic data and has not run
  `recon-all -base/-long`.
* MRI–CT metal checks were run but their thresholds (2500 HU, 1.5 mm, 2 mm offset) are not calibrated against
  manual review.
* The plausibility thresholds in `config.yaml` are initial values, not normative limits.
