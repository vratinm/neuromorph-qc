# Urneuro

Local-first tool for cortical thickness extraction, FreeSurfer reconstruction QC and SEEG electrode-to-cortex
QC. It gets existing reconstructions ready for later structure–function analysis (thickness vs interictal
spike rates). Spike analysis is deliberately **not** included.

* **Scientific layer:** `src/urneuro/` (typed, tested, no UI code)
* **Interface:** `app.py` + `pages/` (Streamlit; calls the scientific layer only)
* **Everything runs locally.** No uploads, external APIs, telemetry or sync. Source data are never modified.

## Quick start

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/pytest                         # 107 tests on synthetic data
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
```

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

1. **Overview:** registry, status counts, filters (status, QC, missing inputs), batch extraction and QC.
2. **Cortical Thickness:** native DK statistics next to independent vertex summaries, L/R and LI, distributions, interactive surface map, exports.
3. **FreeSurfer QC:** automated checks, slice viewer with white/pial/ribbon/aseg/brainmask overlays, manual decisions and findings, standardized screenshots, Freeview command.
4. **Electrode Mapping:** import with a declared space, transform validation (landmarks, inverse, `mri_info`), mapping, 5 mm geodesic thickness with missingness reasons.
5. **Electrode Figure QC:** interactive 3D reconstruction (presentation/diagnostic), inventory, geometry, geodesic diagnostics, figure-to-data validation, checklist, MRI–CT slice review, exports.
6. **Clinical Annotations:** contact labels from clinical sources (interictal populations, seizure involvement, stimulation), thickness by label group (descriptive), grey/white and planned-target concordance.
7. **Longitudinal MRI:** session inventory, `recon-all -base/-long` status and commands (launch needs explicit approval), trajectories, change, QC.
8. **Longitudinal Analytics:** cohort change statistics (paired change with CIs, BH/Holm, mixed models with actual dates, change vs baseline spike rate with within/between-patient terms, SOZ/irritative contrasts, leave-one-patient-out and QC sensitivity) and publication figures (SVG/PDF/300 dpi PNG with plotted data and settings). Electrophysiology analyses run only on a labelled SYNTHETIC cohort until real repeat MRIs and spike rates exist; see `docs/LONGITUDINAL_ANALYTICS_AUDIT.md`.

Pages that need optional inputs (electrodes, CT, repeat MRI) explain what is missing and stay usable without them.

See [docs/METHODS.md](docs/METHODS.md) for methods and conventions, and [docs/VALIDATION.md](docs/VALIDATION.md)
for what has and has not been validated.
