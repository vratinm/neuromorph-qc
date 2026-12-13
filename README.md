# Urneuro

Local-first tool for cortical thickness extraction, FreeSurfer reconstruction QC and SEEG electrode-to-cortex
QC. It gets existing reconstructions ready for later structure–function analysis (thickness vs interictal
spike rates). Spike analysis is deliberately **not** included.

* **Scientific layer:** `src/urneuro/` (typed, tested, no UI code)
* **Interface:** `app.py` + `pages/` (Streamlit; calls the scientific layer only)
* **Everything runs locally.** No uploads, external APIs, telemetry or sync. Source data are never modified.
* **Guided tour:** the sidebar's *Guided tour* switch adds a plain-language panel to every page (what it shows, how
  to read it, what to distrust) and explains each download when you hover over it. Text: `src/urneuro/guide.py`,
  `src/urneuro/output_help.py`.

## Quick start

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/pytest                         # 211 tests on synthetic data
.venv/bin/urneuro make-demo        # SYNTHETIC demo dataset in demo_data/
.venv/bin/streamlit run app.py           # pick "Site configuration" or "SYNTHETIC demo data" in the sidebar
```

To point it at your data, copy the relevant parts of `config.yaml` into a git-ignored `config.local.yaml`:

```yaml
freesurfer:
  home: /Applications/freesurfer/8.2.0          # optional: mri_info cross-check, colour LUT, Freeview
  subjects_dirs:
    - {path: ~/freesurfer_subjects, layout: "{subject}"}                 # standard SUBJECTS_DIR
    - {path: ~/rave_data/raw_dir, layout: "{subject}/rave-imaging/fs"}   # YAEL/RAVE layout
electrodes:                                      # optional
  sources:
    - {format: rave_electrodes_csv, path: ~/rave_data/data_dir/YAEL/{subject}/rave/meta/electrodes.csv}
  number_shafts_by: map_letter                   # label shafts with the implant-map letters (or anterior_to_posterior)
```

Other optional local settings: `yael_browser` (the browser the *Open in YAEL* button uses) and
`group_defining_covariates` (covariates that define the groups on the Group differences page, so they are not
shown as a balance check). Both are commented examples in `config.yaml`, which lists every key with comments.


## Urneuro Learn (patient education)

Interactive explanations of epilepsy, stroke and cerebrovascular disease, and brain atrophy, for patients, students
and clinicians. The main app's top bar has two menus, **Urneuro for Clinicians** (the analysis pages) and
**Urneuro for Patients** (this module). The patient pages can also run on their own, with no patient data:

```bash
streamlit run education_site.py --server.port 8502
```

- **Pages:** disease atlas (five questions per condition, topic views, animations), anatomy and pathways, lifestyle
  and risk (short-term seizure triggers kept apart from long-term risk; population figures only, no individual
  prediction), what the neurologist does, surgery and procedures (normal / disease / after), patient journeys,
  evidence library. A clinician-only view of the selected patient's reviewed findings sits in the Clinicians menu.
- **Anatomy:** FreeSurfer's fsaverage template, read at run time from the local FreeSurfer install (not committed).
  Pathways and arteries are labelled schematic; vascular territories are approximate.
- **Evidence:** every statement cites `src/urneuro/education/content/evidence.yaml`. Run
  `python scripts/verify_evidence.py` to re-check every DOI against Crossref; `tests/test_education.py` fails on any
  unknown or unverified citation.
- **Adding content:** edit the YAML files in `src/urneuro/education/content/` (conditions, structures, risk factors,
  care, procedures, journeys) and, for new 3D views, add a function in `education/scenes.py`.

## Command line

| Command | What it does | Main outputs (`outputs/<subject>/…`) |
|---|---|---|
| `urneuro discover` | subject registry with status and provenance | `outputs/subject_registry.csv` |
| `urneuro thickness [S…]` | Module A | `thickness/regional_thickness.csv`, `hemispheric_asymmetry.csv`, `patient_thickness_summary.csv`, `vertex_thickness.npz` (+ cohort tables) |
| `urneuro qc [--screenshots] [S…]` | Module B (automated) | `qc/qc_automated_checks.csv`, `qc_log.csv`, `qc_findings.csv`, `qc_summary.json`, `qc_report.html`, `qc_screenshots/` |
| `urneuro electrodes [S…]` | Module C + geodesic thickness + geometry | `electrodes/electrode_mapping.csv`, `electrode_mapping_qc.csv`, `coordinate_transform_log.json`, `contact_thickness_qc.csv`, `shaft_geometry_qc.csv` |
| `urneuro figure-qc [S…] [--reference R]` | Module D | `figure_qc/<current or R>/electrode_inventory_qc.csv`, `shaft_geometry_qc.csv`, `contact_thickness_qc.csv`, `figure_qc_summary.json`, `figure_qc_report.html`, `figure_*.png/.svg`, `figure_interactive.html` |
| `urneuro clinical [S…]` | clinical annotations and concordance (optional inputs) | `clinical/contact_labels.csv`, `thickness_by_annotation.csv`, `tissue_concordance.csv`, `target_concordance.csv` |
| `urneuro longitudinal` | Module E inventory | `outputs/longitudinal/longitudinal_inventory.csv` |
| `urneuro validate-geodesic` | Dijkstra-vs-true geodesic on analytic meshes | `outputs/validation/geodesic_synthetic_validation.csv` |
| `urneuro crossvalidate [S]` | compare with an independent reference table | `outputs/validation/crossvalidation_*.csv` |

Every table gets a `.provenance.json` sidecar with package versions, the locally installed FreeSurfer build,
input paths and SHA-256 hashes, parameters and a timestamp. Manual QC decisions go to `review_state/` as
append-only CSVs, so the history is kept.

## Pages

The sidebar groups the pages as in the app.

**Start**

* **Overview:** registry, status counts and filters (status, QC, missing inputs). Tick patients in the table (or the
  header box for all) to choose who batch thickness extraction and automated QC run on; with nothing ticked they
  run on every filtered row.
* **Demo:** a step-by-step walkthrough on one example (a public participant, a SYNTHETIC example or your own
  `aparc.stats`), what the app does today with how each part was checked, and proposed uses (labelled as proposals).

**One scan**

* **Cortical Thickness:** native DK statistics next to independent vertex summaries, L/R and LI, distributions,
  interactive surface map, exports.
* **FreeSurfer QC:** automated checks, slice viewer with white/pial/ribbon/aseg/brainmask overlays, manual decisions
  and findings, standardized screenshots, Freeview command.

**Electrodes**

* **Electrode Placement (prototype):** finds the shafts in the CT (rotatable 3D view and CT projections), names them
  from the subject's validated contacts or implant map (every uncertain name must be confirmed), places every
  contact, lets a reviewer adjust shafts and contacts live, and exports a placement table or fills YAEL's plan
  (never over a saved localization; *Open in YAEL* for hand fixes). The lab's deliverables still use hand-placed
  contacts. Validation: [docs/PLACEMENT.md](docs/PLACEMENT.md).
* **Electrode Mapping:** import with a declared space, transform validation (landmarks, inverse, `mri_info`),
  mapping, 5 mm geodesic thickness with missingness reasons.
* **Electrode Figure QC:** interactive 3D reconstruction (presentation/diagnostic, shafts labelled with the
  implant-map letters, follows the app's light or dark mode, PNG export on white), inventory, geometry, geodesic
  diagnostics, figure-to-data validation, checklist, MRI–CT slice review, exports.
* **Clinical Annotations:** contact labels from clinical sources (interictal populations, seizure involvement,
  stimulation), thickness by label group (descriptive), grey/white and planned-target concordance.

**Over time**

* **Longitudinal MRI:** session inventory, `recon-all -base/-long` status and commands (launch needs explicit
  approval), trajectories, change, QC.
* **Longitudinal Analytics:** cohort change statistics (paired change with CIs, BH/Holm, mixed models with actual
  dates, change vs baseline spike rate with within/between-patient terms, SOZ/irritative contrasts,
  leave-one-patient-out and QC sensitivity) and publication figures (SVG/PDF/300 dpi PNG with plotted data and
  settings). Electrophysiology analyses run only on a labelled SYNTHETIC cohort until real repeat MRIs and spike
  rates exist; see [docs/LONGITUDINAL_ANALYTICS_AUDIT.md](docs/LONGITUDINAL_ANALYTICS_AUDIT.md).
* **Group differences:** how two groups differ in cortical thickness (built on the public ds000174 cohort:
  cannabis users vs controls), pictures first: who is compared and how similar the groups are (standardized
  differences), a brain map and ranked chart of effect sizes (Hedges' g with 95% intervals, Welch tests, BH/Holm/
  Bonferroni correction), one region in detail, and a clinical score against thickness. Each section says which
  test was run. Associations only, not adjusted for age or sex yet; read-only.

Pages that need optional inputs (electrodes, CT, repeat MRI) explain what is missing and stay usable without them.

## Documentation

* [docs/METHODS.md](docs/METHODS.md): methods and conventions.
* [docs/VALIDATION.md](docs/VALIDATION.md): what has and has not been validated.
* [docs/PLACEMENT.md](docs/PLACEMENT.md): how automatic electrode placement works and how it compares with hand
  placements.
* [docs/LONGITUDINAL_ANALYTICS_AUDIT.md](docs/LONGITUDINAL_ANALYTICS_AUDIT.md): what the longitudinal analytics
  built and how it was checked.
* [docs/PLATFORM_ASSESSMENT.md](docs/PLATFORM_ASSESSMENT.md): a critical review of what the platform can and cannot
  do yet (2026-11-30).
* `scripts/validate_placement.py`: reruns the placement check against the validated deliverables.
