# AGENTS.md: working on Urneuro

Instructions for coding agents (Codex, Claude Code). Read this first, then `README.md`, `docs/PLACEMENT.md`, `docs/VALIDATION.md`.

## What this is

Urneuro (package `urneuro`, repo name neuromorph-qc) is a local Streamlit app for SEEG research in the Hsieh lab: it checks FreeSurfer reconstructions, measures cortical thickness (per region and in a 5 mm geodesic disc at each SEEG contact), maps contacts to cortex, validates electrode figures, places contacts from CT (prototype), and analyses repeat MRIs (longitudinal). Spike analysis is not built yet.

- **Scientific layer:** `src/urneuro/` (typed, tested, no UI code). **Interface:** `app.py` + `pages/` (Streamlit; calls the scientific layer only).
- Run: `.venv/bin/streamlit run app.py --server.port 8517` (binds 127.0.0.1). Tests: `.venv/bin/python -m pytest -p no:warnings` (206 pass as of 2026-12-09). CLI: `.venv/bin/urneuro --help`.
- Site paths live in git-ignored `config.local.yaml`; shared defaults in `config.yaml`.

## Hard rules

1. **Local only.** No patient data to outside services, APIs, telemetry or AI tools. No identifiable data in git or test fixtures (tests use `urneuro.synthetic`).
2. **Never modify source data:** FreeSurfer reconstructions, YAEL/RAVE files (`rave/meta/electrodes*.csv`), deliverables, EDF/CT. Urneuro writes only to `outputs/` and `review_state/`. The one exception (`placement/export.write_yael_plan`) refuses when a saved localization exists; keep it that way.
3. **Validated reference:** each patient's `deliverables/<subject>_electrodes_MNI.csv` (native_x/y/z = T1 scanner RAS) and YAEL's saved `electrodes.csv` are hand-validated and agree within 0.008 mm. Automatic results are checked against them, never the other way round.
4. **Don't fabricate** results, don't silently fill missing values (missing = blank + reason), don't present proposed features as existing, don't imply causality from associations. Unvalidated methods are labelled as such.
5. **Git:** commit only when the user asks; push via GitHub Desktop. Branch `urneuro`.
6. **Writing:** plain, lay-friendly English; short sentences; no jargon without a gloss.
7. When reporting work back: a **Must read** section (key takeaways, 1–4 bullets) first, then **Context**.

## UI rules (2026-12-08)

- Sentence case everywhere. **No** uppercase letter-spaced mono markers, **no** " · " separators in labels. Mono (IBM Plex Mono) only for measured values. Font: Inter Tight (bundled in `static/fonts`).
- One accent: Northwestern purple (#4E2A84 light, #B6ACD1 dark); CSS `--accent` mixes #6a4c9c with currentColor. Green only marks right hemisphere / passed checks.
- Light and dark themes (`.streamlit/config.toml` `[theme.light]`/`[theme.dark]`); all CSS in `src/urneuro/ui.py` `_CSS` derives colours from currentColor. Check both themes.
- With the Guided tour on, download buttons explain each file on hover (`src/urneuro/output_help.py`); add an entry for any new downloadable output (a test enforces this).
- Design checks: Impeccable (`impeccable detect http://127.0.0.1:8517/<page>`); last audit 14/20 in `.impeccable/audit-2026-12-08.md`. Its live mode cannot work on Streamlit.

## Key facts learned the hard way

- Electrode placement: finding shafts in CT and placing contacts is accurate (1,041/1,101 contacts within 1 mm on the right line, 7 patients), but **naming which CT line is which shaft is the weak step**. For patients with deliverables, lines come from the deliverables (`placement/reference.py`, 88/88). For new patients, map-based naming was 74/88 blind; doubtful rows must be ticked as checked before placing. Validation: `scripts/validate_placement.py` (writes `outputs/validation/`).
- An earlier version overwrote one patient's YAEL working file with wrong automatic placements (restored from backup). Hence rule 2.
- FreeSurfer: "finished without error" is not a quality check. Compare BrainSegVol between longitudinal and cross-sectional runs (±5%). In FS 7.3.2, `recon-all -long -parallel` crashes (use it only for `-base`).
- Coordinates: every position carries its space name; undeclared spaces are refused; MNI is display-only (no inverse warp). fsaverage6 (10 mm FWHM) only for longitudinal vertex maps.
- Group differences page (2026-12-09): `pages/group_differences.py`, stats in `src/urneuro/group_stats.py` (Welch per region, Hedges' g with interval, correction, SMD balance, correlation), figures in `src/urneuro/group_figures.py` (brain map one trace per region, forest, raincloud, group-by-time, correlation). Every section has a plain-language "What test was run?" panel; keep that pattern.
- Structure and function page (2026-12-10): `src/urneuro/structure_function/` (inputs, registry, synthetic, stats,
  figures), `pages/structure_function.py`. Built and tested on the SYNTHETIC cohort only (`sf_cohort`; IDs
  `SYNTH-SF..`). Primary estimate centres thickness and log spike rate within patient *and region*: region-relative
  thickness alone leaks the region confound at region borders (see docs/STRUCTURE_FUNCTION_ROADMAP.md). Contact
  table positions (`x_mm`..) are surface RAS. Figures export at 600 dpi with a statistics CSV.
- Contact thickness: 5 mm geodesic disc on the patient's own surface, uniform mean, edge scale 1.06 (matches the lab MATLAB pipeline exactly).

## Current state and next steps

Uncommitted work since 2026-12-06 is large (37 changed/new files: Demo page, light/dark + purple theme, CT projections and 3D view in Electrode Placement, live shaft adjustment, deliverable-based naming, map-letter shaft labels in figures, YAEL guard, validation script, output help). Commit it (with the user's OK) before starting anything new.

The prioritized task list with ready-to-paste prompts is in the user's Obsidian vault: `~/Documents/Obsidian Vault/Hsieh Lab/Urneuro after Wednesday.md` (patient-specific items live only there).
