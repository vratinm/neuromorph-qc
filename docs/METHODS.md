# Methods and conventions

## Subject discovery and status

Subjects are folders under each configured `subjects_dirs` entry. `layout` gives where the recon lives relative
to that path. A reconstruction's status is:

| Status | Rule |
|---|---|
| Complete | every required file (white, pial, thickness, aparc.annot, aparc.stats for both hemispheres; orig, brain, aseg) exists and is non-empty, **and** recon-all recorded `finished without error` (or `recon-all.done`) |
| Incomplete | one or more required files missing |
| Unreadable | a required file is empty or not readable |
| Failed | `scripts/recon-all.error` present |
| Missing | no reconstruction directory, or no FreeSurfer subfolders |
| Unknown | files present but no completion record |

Warnings never change the status. Examples: an `IsRunning` lock, status-log steps after the last finish, or the pial fallback below.

**Pial fallback.** FreeSurfer 7 writes `?h.pial.T1` and makes `?h.pial` a symlink to it. Copies that drop
symlinks lose `?h.pial`. When `?h.pial` is missing and no `?h.pial.T2`/`.FLAIR` exists, `?h.pial.T1` is read
instead and a warning is recorded. Source files are never changed (the symlink is not recreated).

## Module A: thickness

* `mean_thickness_mm`, `thickness_sd_mm`, `surface_area_mm2`, `vertex_count` come straight from
  `?h.aparc.stats` (`measurement_source = freesurfer_native`). These are the primary regional values.
* `computed_*` columns are independent summaries of `?h.thickness` over **valid** vertices. Valid means a finite
  value in (0, 5] mm, an assigned label, and a label that is not `unknown`/`corpuscallosum`.
  `computed_mean_uniform_mm` is the like-for-like comparison with native ThickAvg (see VALIDATION).
  `computed_mean_area_weighted_mm` uses `?h.area` and is a different statistic.
* Hemisphere-wide native mean = `MeanThickness`. The whole-cortex mean is weighted by lh/rh `WhiteSurfArea` (ENIGMA convention).
* Asymmetry: `LI = (L − R)/(L + R)` (positive means left is thicker), `percent_difference = 100·(L − R)/((L + R)/2)`.
  A missing side or `L + R = 0` gives NaN with a reason, never 0.
* `vertex_thickness.npz` keeps FreeSurfer vertex order (index i is vertex i) and stores per-hemisphere thickness,
  label index/names, white and pial coordinates (surface RAS), and a validity code (0 valid, 1 nonfinite,
  2 ≤0, 3 >max, 4 invalid label, 5 unassigned).

## Module B: reconstruction QC

Automated checks are either **errors** (definite defects) or **warnings** (needs an expert look):

* completeness/readability; vertex counts and identical white/pial topology;
* all volumes on the orig.mgz grid; surfaces inside the volume; surface `cras` equals orig.mgz `c_ras`;
* finite thickness; share of cortex vertices (`?h.cortex.label`) outside the plausible range or at 0;
* 34 DK regions present; regional and hemispheric plausibility; native ThickAvg equals the vertex-map mean (≤0.01 mm);
* Euler number of the uncorrected surface (from recon-all.log);
* **surface–segmentation alignment**: points 1 mm inside the white surface should be WM in `ribbon.mgz`,
  and 1 mm outside should be cortex. This independently tests the surface-RAS → voxel transform.

Slice display: volumes are reoriented to the closest RAS-canonical grid (axis permutation/flip only, no
interpolation). Surfaces are mapped with `canonical_vox = inv(A_canon)·M_scanner·inv(M_tkr)·p_tkr`, and mesh/plane
intersections are drawn as line segments. Screenshots carry subject, view, slice, convention and orientation
letters, and are labelled *automated, not manually reviewed*.

Manual QC (Pass / Needs review / Fail / Not reviewed) needs a reviewer name. It is append-only, and findings
record hemisphere, region, category, severity, notes and recommended action. Automated results never set the
manual status.

## Module C: coordinates and mapping

| Space | Meaning |
|---|---|
| `scanner_ras` | scanner/world RAS of the pre-implant T1 (BIDS `ScanRAS`) |
| `fs_tkr_ras` | FreeSurfer surface RAS (tkregister) of orig.mgz, i.e. where surface vertices live |
| `voxel_orig` | 0-based voxel index of orig.mgz |
| `mni152` | template space. **Rejected** for native mapping (no inverse warp is assumed) |

Matrices are 4×4 and homogeneous, with column vectors: `p_target = M·[x y z 1]ᵀ`.
`scanner→tkr = M_tkr·M_scanner⁻¹`, from orig.mgz. The input space is declared by the importer or the user and is
never inferred from coordinate values. Validation:

* inverse round trip (residual < 1e-6 mm);
* `mri_info --vox2ras/--vox2ras-tkr` cross-check when FreeSurfer is installed;
* **landmarks**: when a file stores the same contacts in two spaces (RAVE `Coord_*` = tkr, `T1R/A/S` = scanner),
  both are mapped to surface RAS and must agree within 0.05 mm. If they don't, no thickness is assigned.

Identity checks: the subject declared in a coordinate file (RAVE `SubjectCode`, generic `subject` column) must
equal the reconstruction's subject or a configured `electrode_subject_aliases` entry; duplicate contact IDs are
rejected. BIDS `*_coordsystem.json` sidecars must match the electrodes file's sub/ses/acq/space entities exactly.

RAVE writes `(0,0,0)` for contacts that were not localized. Those are treated as missing, not as coordinates.

Mapping per contact: the nearest **midthickness** vertex (mean of white and pial; either hemisphere) gives the
anchor, hemisphere and DK label. Distances are to the midthickness, pial and white surfaces, both nearest-vertex
and exact point-to-triangle. Tissue class comes from the nearest `ribbon.mgz`/`aseg.mgz` voxel; both must be on orig.mgz's grid and world
space, otherwise tissue is unavailable and no thickness is assigned (`other`). The grey-matter fraction uses voxel
centres within a physical radius (default 2 mm). Eligibility,
applied in priority order:

1. manual exclusion → `manual_exclusion`
2. hippocampus/amygdala, subcortical, ventricle/CSF → `deep_or_white_matter`
3. > 4 mm from midthickness → `too_far_from_cortex`
4. white matter and > 2 mm from the white surface → `deep_or_white_matter`
5. anchor on medial wall / invalid vertex → `invalid_thickness_values`
6. geodesic disc with < 10 valid vertices, valid fraction < 0.5, valid area < 0.5·πr², not reaching within one
   mesh edge (at most 0.9·r) of the radius, or an exhausted mesh component → `insufficient_geodesic_coverage`
7. no native coordinates → `coordinate_transformation_unresolved`

Ineligible contacts stay in every table with a category and a reason. Missing thickness is never filled in.

## 5 mm geodesic disc

Graph = mesh edges of the anchor's hemisphere (midthickness). Edge weight = Euclidean edge length ÷ `edge_scale`.
Dijkstra from the anchor with `limit = 5 mm` (scipy `csgraph.dijkstra`) gives the disc. Paths cannot leave the
connected component (a hemisphere). By default paths may pass through medial-wall vertices
(`traverse_invalid_vertices`), but those vertices are never averaged. `restrict_to_anchor_label` optionally cuts
edges between DK labels. The summary is configurable: `uniform_mean` (default, the lab's MATLAB m2),
`area_weighted_mean` (midthickness vertex area), or `median`. All three, plus SD, are always reported along with
vertex count, valid fraction, valid area / πr² and the number of DK labels in the disc. A Euclidean 5 mm ball is
reported as a **diagnostic only**, with the number of ball vertices outside the disc (opposite sulcal bank).

`edge_scale = 1.06` corrects Dijkstra's median overestimate of the true geodesic (see VALIDATION for
measurements). Along directions where mesh edges are straight, Dijkstra is exact, so the scaled disc can then
include vertices up to radius × edge_scale (5.3 mm) of true distance.

## Module D: electrode figure QC

* **Inventory:** expected-vs-observed counts come only from config (`expected_inventory` or a figure reference)
  or implant sheets (`edf_channels.tsv`: contacts per shaft; `targets.tsv`: shaft names). With no expectation,
  the check is *not applicable*; names are never invented.
* **Geometry (per shaft):** SVD axis, perpendicular residuals, consecutive spacing (per contact-number step),
  ordering along the axis, bend angles, duplicates (< 0.5 mm, across all shafts), contact-number gaps.
* **Provisional trajectories** (e.g. CT metal rows, endpoints only) are drawn dashed only when no localized
  shaft lies along them (median distance ≤ 3 mm). No contacts or thickness are derived from them.
* **Figure spec → renderers:** one `FigureSpec` (contacts, shafts, colorbar, title, caption) feeds the
  interactive Plotly figure and the matplotlib PNG/SVG export. Line style comes from localization status.
  Shafts are numbered 1..N by descending mean y (anterior → posterior).
* **Validator:** reads the rendered Plotly figure object (trace coordinates, marker colour values, symbols, line
  dashes, label text, colorbar range/title, figure title) and recomputes each expectation from the source tables.
  Tamper tests prove each check can fail.
* **MRI–CT:** T1 and CT-in-T1 grids/orientation; the T1 reference centre matches orig.mgz `c_ras`; CT intensity
  ≥ 2500 HU within 1.5 mm of each contact; offset to the local metal centroid; a left/right mirror control;
  synchronized orthogonal slices with contacts; and a manual registration decision. A 3D rendering is never
  treated as registration certification.

## Clinical annotations (optional)

`contact_annotations.tsv` records what a clinical source states about contacts, one row per statement:
`scope` (`contact`, `pair` for a bipolar stimulation pair, `shaft`), `target`, `category`, `value`, `detail`,
`source`. Categories: `interictal_spikes` (`major`/`minor`, the maximal contacts of a population),
`interictal_hfo`, `interictal_slowing`, `ictal` (`onset`/`spread`/`late_spread`/`involved`), `stim_functional`,
`stim_afterdischarge`, `stim_cleared`, `stim_seizure` (`habitual`/`non_habitual`). Unknown categories, values,
contacts or shafts are rejected. Only what the source states is recorded: an unlabelled contact is not an
uninvolved contact, so comparisons are "labelled vs not labelled".

Thickness by annotation group reports n, median, IQR and mean of the 5 mm disc thickness for labelled and
unlabelled contacts, counting contacts without a usable thickness separately. It is descriptive: contacts share
shafts and a subject, so no test statistic is produced.

Concordance checks:

* **Grey/white:** the clinician's per-contact reading (`clinical_grey_white.tsv`) vs the segmentation tissue
  class (grey includes hippocampus/amygdala and subcortical grey matter). Contacts read as white or outside that
  still receive thickness, and contacts read as grey cortex that do not, are flagged for review.
* **Planned target:** each shaft's free-text target (`targets.tsv`) is mapped to aseg/DK label patterns via
  `clinical.target_keywords` (most specific key wins) and compared with the labels of the deepest contacts.
  Targets the map cannot interpret are reported as not applicable, never guessed.
* **Contacts per shaft:** when no EDF channel plan exists, the grey/white chart (one row per implanted contact)
  supplies the expected counts for the inventory check.

## Module E: longitudinal

Native FreeSurfer stream: cross-sectional `recon-all -all` → `recon-all -base <base> -tp …` →
`recon-all -long <tp> <base>`. Rebuilding the base re-queues every `.long.` run. Commands are generated, not run.
`launch()` requires `approved=True`, and the UI asks for a checkbox plus typing the subject ID. Change is
computed only within one stream, base and FreeSurfer build, using actual acquisition dates: absolute and percent
change, annualized change (per year from dates), and an OLS slope when there are ≥3 time points.
