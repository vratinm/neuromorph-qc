# Urneuro platform assessment (2026-11-30)

This is a critical review of whether Urneuro can become the research platform described in the "Updated Project
Direction" brief. It was written after inspecting the three local repositories, their documentation and validation
records, and the current outputs on this Mac. No code was changed for this assessment.

Every statement carries a tag:

| Tag | Meaning |
|---|---|
| **[V]** | Verified: checked in code, outputs or documentation during this review |
| **[A]** | Assumption: plausible, not checked |
| **[R]** | Recommendation |
| **[U]** | Unknown: needs data, a person or a literature search to resolve |

**Literature caveat.** No literature search was run for this document. Tools named as precedents are ones whose
existence is well established, but every novelty judgement below is provisional until a proper review is done
(sprint task S8).

---

## 0. The headline, before the detail

1. **The repository named in the brief is not Urneuro [V].** `github.com/vratinm/seeg-thickness` holds:
   - the MATLAB thickness pipeline;
   - the Quest signal-preprocessing jobs;
   - a feature branch with its own auto-placement code.

   Urneuro is in `~/Documents/GitHub/neuromorph-qc`, which **has no git remote**, so it exists only on this Mac.
   A third repository, `seeg-yael-pipeline` (MIT licence, the `seeg` command), produces the localization
   deliverables you send to collaborators.

   So there are three overlapping codebases, and the most-tested one has no off-machine copy.

2. **Urneuro already contains most of what the brief calls Core, Morphometry, Electrodes, QC and Reports [V].** It
   contains nothing for Signals or Networks [V]. The gap to a "platform" is therefore not missing modules. It is:
   - (a) one agreed contact-level data contract that signals can join to;
   - (b) independent anatomical validation;
   - (c) spike data, which does not exist yet [V].

3. **The scientific bottleneck is data and validation, not software [V/A].**
   - Spike rates are "not started" (`seeg-thickness/README.md`).
   - Only 5 subjects have Urneuro electrode outputs.
   - Every recorded manual QC status is "Not reviewed".
   - The strongest validation result (the exact MATLAB match) compares two implementations of the same method,
     both AI-assisted.

4. **Several items in the brief should be cut or deferred [R]:**
   - Networks;
   - a home-grown signal-processing stack;
   - a bespoke 3D "Studio" (RAVE's viewer, threeBrain, already does colour-by-value on the patient's brain);
   - further work on the longitudinal module (no real repeat MRI exists [V]);
   - generic "platform" abstraction for Urcardio and Urangio.

   The highest-value next work is narrower:
   - make the existing thickness-at-contact measurement defensible;
   - make it joinable to spike counts;
   - get a second person to check the anatomy.

---

## 1. Current architecture and capabilities

### 1.1 What exists, where

| Repository | Role today | Language | State |
|---|---|---|---|
| `neuromorph-qc` (Urneuro) | Thickness, FreeSurfer QC, electrode-to-cortex mapping, figure QC, clinical annotations, longitudinal prototype, CT-based placement prototype; Streamlit UI and CLI | Python 3.12 | about 5,900 lines in `src/` and `pages/`, 114 tests on synthetic data, **no remote** [V] |
| `seeg-yael-pipeline` | Production localization: implant map, EDF channels, ANTs CT→T1 and T1→MNI (SyN), YAEL placement (manual), deliverables (MNI table, tissue, images, validation video) | bash, Python, R | `seeg` CLI, `seeg doctor`, tests on a synthetic EDF header, MIT [V] |
| `seeg-thickness` | Original MATLAB thickness (`thk_*.m`), coverage tables, FieldTrip cross-check, Quest Slurm jobs for EDF conversion, notch filter, wavelets, bipolar and CAR references, signal QC (RAVE, R), auto-placement branch | MATLAB, R, Python, Slurm | on GitHub; many absolute paths; NM27 used as the worked example [V] |

### 1.2 Urneuro internals, mapped to the brief's module names

| Brief module | Urneuro code that already does it | Maturity |
|---|---|---|
| **Core** | `config.py` (YAML plus a git-ignored local file), `discovery.py` (subject registry, six reconstruction statuses), `provenance.py` (sidecar with versions, SHA-256 of inputs, parameters), `electrodes/coordinates.py` (4×4 transforms, scanner↔tkr↔voxel, MNI rejected), `exports.py` (output-path confinement), `cli.py` | Good. No BIDS output; BIDS *input* is supported for electrodes [V] |
| **Morphometry** | `freesurfer_io.py`, `thickness.py` (native aparc.stats plus independent vertex summaries), `asymmetry.py` | DK atlas only; no Destrieux, no subcortical volumes, no normative comparison [V] |
| **Electrodes** | `importers.py` (RAVE, BIDS, generic, with subject and space checks), `mapping.py` (midthickness anchor, tissue, eligibility, missingness), `geodesic.py` (5 mm disc), `geometry.py` (per-shaft QC), `ct_alignment.py` (metal checks), `placement/` (automatic contact placement, prototype) | Strongest part. Placement validated only against hand placement on the tuning subjects [V] |
| **QC** | `qc/automated.py` (completeness, grids, c_ras, Euler number, ribbon alignment), `qc/anatomical.py` (slices with surface overlays), `qc/manual.py` (append-only decisions), `qc/reports.py`, `figure_qc/` (figure-to-data validator with tamper tests) | Strong design; **no human review recorded yet** [V] |
| **Reports** | CSV tables with provenance sidecars, HTML QC and figure reports, PNG/SVG figures | Subject level yes; cohort level partial (`outputs/cohort/`); no methods text generator [V] |
| **Studio** | `figure_qc/visualization.py` (one FigureSpec feeds Plotly and matplotlib), Streamlit pages | Single-subject; colour by thickness only [V] |
| **Signals** | Nothing in Urneuro [V]. Preprocessing exists in `seeg-thickness/pipeline/jobs` (RAVE on Quest) [V] | No spike detection anywhere [V] |
| **Networks** | Nothing [V] | — |
| (extra) Clinical | `clinical.py`: transcribed SOZ, IED, stimulation labels and concordance checks | Works on NM28 (72 rows) [V] |
| (extra) Longitudinal | `longitudinal.py` | Synthetic only; no real repeat MRI [V] |

### 1.3 Numbers that describe the current evidence base [V]

- Reconstructions discovered: 11 subjects (LC16, NM25–NM32, NM36, yael_demo_001), FreeSurfer 7.3.2.
- Urneuro electrode outputs exist for **5 subjects**: NM27, NM28, NM29, NM30 and NM32, with 798 contacts in total.
  - **548 contacts are eligible** for disc thickness (93 / 125 / 112 / 94 / 124).
  - **244 of the 548 (45 %) are white matter by segmentation**; they get thickness through the "within 2 mm of
    the white surface" rule.
- NM31 and NM36 have YAEL folders but no Urneuro electrode outputs.
- Validation already recorded (`docs/VALIDATION.md`, `docs/PLACEMENT.md`):
  - native ThickAvg equals the uniform vertex mean (max 0.0012 mm);
  - ribbon alignment 96–99 %;
  - scanner↔tkr agreement ≤ 9×10⁻⁶ mm;
  - an exact MATLAB match on NM27 (46 contacts);
  - CT metal under 90–100 % of contacts;
  - automatic placement median 0.09 mm from hand placement on 901 visible contacts;
  - the 16 external-audit findings fixed.

---

## 2. Gap analysis

| Need from the brief | Current state | Gap | Size |
|---|---|---|---|
| Contacts join to signals | Contact output has `contact_id`, shaft and number but **no EDF channel or RAVE electrode number** [V]. Placement export does carry the EDF channel [V] | Add a stable channel key and a schema version to the contact table | Small, essential |
| One definition of grey/white | Deliverables (`seeg-yael-pipeline/lib/export_localization.py`): "grey" if a GM voxel is within 1.0 mm; "outside" beyond 1.2 mm [V]. Urneuro: tissue of the nearest ribbon/aseg voxel, plus the 2 mm white-surface rule for thickness [V] | Collaborators and your own analysis use **different tissue labels for the same contact** | Small to fix, important |
| Independent anatomical validation | Agreement with the MATLAB pipeline (same method), hand placement (same rater), one clinical chart (83 %, deliverable rule, NM28) [V] | Blinded expert review on a sample; inter-rater agreement | Medium; needs people |
| Spike rates | Not started; needs NREM recordings and montage sheets [V] | Detector choice, validation against expert marks, sleep staging | Large; blocked by data |
| Statistical analysis | Descriptive only (`clinical.py` deliberately has no test statistic) [V] | Mixed models with nesting, region adjustment, sensitivity analyses | Medium; can start on thickness alone |
| Normative comparison | None [V] | Regional z-scores against an external normative model | Medium |
| Publication figures | Figure system exists, validated against data [V] | Colour by any contact variable; cohort figures | Small |
| Another lab member can use it | One user, one Mac, Streamlit, no remote [V] | Remote copy, installation guide tested by someone else, sample data | Medium |
| Memory project | Nothing; data access unknown [U] | Contact table plus event-related analysis in an existing tool | Defer until data |
| BIDS / iEEG-BIDS | Reads BIDS electrodes [V]; writes none [V] | Write `*_electrodes.tsv` and `*_coordsystem.json` for sharing | Small to medium |

---

## 3. Potential scientific correctness issues

Each issue has a severity: **H** (could change a scientific conclusion), **M** (biases or adds noise), **L**
(cosmetic or edge case).

| # | Issue | Evidence | Sev. | What would resolve it |
|---|---|---|---|---|
| C1 | **White-matter contacts receive cortical thickness.** 45 % of thickness values come from contacts that segmentation calls WM. Their signal may come from nearby cortex, from a different bank, or mostly from white matter; the cortex the disc measures may not be the generator. | [V] counts above; rule inherited from the MATLAB pipeline | **H** | Report every analysis on the GM-only subset as well; treat the 2 mm rule as a sensitivity parameter (0, 1, 2, 3 mm). Ask the PI whether the rule has a citation |
| C2 | **Bipolar spikes vs single-contact thickness.** If spikes are detected on bipolar pairs (the preprocessing writes `reference_bipolar.csv` [V]), a spike belongs to a pair, not a contact. | [V] bipolar exists; [U] what montage the spike analysis will use | **H** | Decide the montage before analysis. For bipolar, define pair thickness (mean of both contacts, or the contact nearer cortex) and test both |
| C3 | **Regional confounding.** Thickness varies strongly by region in healthy brains (for example temporal pole vs occipital). Contacts are not placed at random: implants target suspected regions. A raw thickness–spike correlation can reflect where electrodes go, not pathology. | [A] well known; not measured here | **H** | Model region (fixed effect) or use region-wise z-scores from a normative model; compare within region |
| C4 | **Pseudoreplication.** Contacts are nested in shafts, shafts in patients, and adjacent contacts share signal and cortex (overlapping 5 mm discs). | [V] adjacent spacing ~3.5 mm < 2×5 mm disc radius, so neighbouring discs overlap | **H** | Mixed models with patient (and shaft) random effects; count of effective independent units; permutation within patient |
| C5 | **FreeSurfer errors in epileptic brains.** Lesions, FCD-type blurring and hippocampal sclerosis distort surfaces; thickness errors are not random. Euler numbers of −406 and −452 on NM29 [V] indicate poor initial topology. All manual QC statuses are "Not reviewed" [V]. | [V]/[A] | **H** | Manual QC of every surface near a contact before analysis; exclude or flag regions; record decisions in Urneuro's manual QC |
| C6 | **Same-method validation only.** MATLAB vs Python agree exactly, but both were AI-assisted and share every method choice (`seeg-thickness/docs/AI_ASSISTANCE.md` [V]). Placement accuracy is measured against hand placement by the same person on the tuning set [V]. | [V] | **H** for claims of accuracy | Blinded expert review of a random contact sample; a blind placement test on new subjects |
| C7 | **NM27 localization not human-verified.** NM27 contacts were placed by the assistant driving YAEL and "not yet visually verified by a person" (`AI_ASSISTANCE.md` [V]). NM27 is also the worked example and the MATLAB cross-check subject. NM27 shaft names, numbering and channel mapping are unconfirmed (`seeg-thickness/README.md` [V]). | [V] | **H** for NM27 results | Verify NM27 in YAEL by eye, or do not use it as the demonstration subject (see §6) |
| C8 | **Two grey/white definitions** (see §2). | [V] | M | One function, one documented rule, one agreement table |
| C9 | **Geodesic approximation.** Dijkstra with edge ÷ 1.06 is measured only on synthetic meshes (6–11 % overestimate); on straight edge directions the effective radius reaches 5.3 mm. | [V] | M (L for a 5 mm average) | Compare with an exact geodesic (heat method or MMP) on real meshes; report disc thickness sensitivity to the radius (3, 5, 7 mm) |
| C10 | **Registration error is not propagated.** CT→T1 is rigid (ANTs); brain shift and pneumocephalus after implant are not modelled; metal-check thresholds (2500 HU, 1.5 mm, 2 mm) are uncalibrated [V]. Contacts > 2 mm from metal: NM28 11, NM29 4, NM30 3 [V]. | [V]/[A] | M | Simulate localization error (jitter contacts by 1–2 mm) and report how much disc thickness, label and eligibility change |
| C11 | **YAEL affine MNI columns are 3.6–21 mm off** (`seeg-yael-pipeline/README.md` [V]). Deliverables use the nonlinear SyN coordinates; anyone reading RAVE's `MNI152_*` columns directly gets wrong locations. | [V] | M for collaborators | Never ship the affine columns; say so in every deliverable README |
| C12 | **Uniform vertex mean** gives densely meshed areas more weight; the area-weighted mean is reported too [V]. | [V] | L | Pre-register which one is primary (uniform matches the MATLAB m2 and ThickAvg) |
| C13 | **Hemisphere assignment** is by nearest midthickness vertex across both hemispheres. A declared-hemisphere mismatch and a pial/midthickness disagreement are flagged [V], but shafts are not checked for consistent hemisphere along their length [V]. | [V] | L | Add a per-shaft hemisphere-consistency flag (crossing the midline is rare and should be explained) |
| C14 | **FreeSurfer version.** Recons are 7.3.2; 8.2.0 is installed. NM27 shows a later 8.2.0 status-log entry [V]. Mixing builds across subjects would bias thickness. | [V] | M if mixed | Record the build per subject (already in provenance); refuse cohort tables that mix builds |
| C15 | **Missing data are not random.** Contacts excluded (deep, too far, insufficient coverage) cluster in mesial temporal structures, which are often the clinical targets. | [A] | M | Report exclusions by region and by SOZ/IED label; analyse hippocampal/amygdala contacts separately with volumes, not thickness |

---

## 4. Proposed architecture, grounded in the existing code

### 4.1 Principle

Do not rename folders into eight new packages. The current layout (`core-ish` files at the top of `src/urneuro/`,
then `electrodes/`, `qc/`, `figure_qc/`, `placement/`) already matches the brief well enough. The architectural
work that matters is **what crosses the boundaries**: one contact table and one measurement table [R].

```
         FreeSurfer recon          CT + YAEL placement (seeg-yael-pipeline)         RAVE / MNE on Quest
               │                              │                                           │
               ▼                              ▼                                           ▼
   Urneuro Morphometry  ──►  Urneuro Electrodes (mapping, disc, tissue)       per-channel measurements
   (thickness, QC)                 │                                           (spike counts, power…)
               │                    ▼                                                     │
               └──────►  CONTACT TABLE v1  (one row per contact, stable key = subject + EDF channel)
                                    │                                                     │
                                    └─────────────── join on key ─────────────────────────┘
                                                        ▼
                                       ANALYSIS TABLE (contact × measurement)
                                                        ▼
                                  Reports / statistics / figures (Urneuro)
```

### 4.2 Decisions, explained

The brief asks that each significant decision state: what it does, why it matters here, the alternatives, the
trade-offs, how to verify it, and where else it is used.

**D1. Give each repository one job [R].**
- *What:* three repositories with separate responsibilities.
  - `seeg-yael-pipeline`: produce localization (the deliverables collaborators use).
  - Urneuro: measure, QC and analyse.
  - `seeg-thickness`: frozen record of the original MATLAB method and the Quest jobs. Move the Quest signal jobs
    to `seeg-yael-pipeline` or their own repository.
  - Delete one of the two auto-placement copies (keep Urneuro's, which has tests).
- *Why:* today the same rule (tissue class, CT check, placement) exists in two or three places with different
  thresholds. That is how inconsistent results reach collaborators.
- *Alternatives:* one monorepo; or keep all three as they are.
- *Trade-off:* a monorepo is simplest to keep consistent, but mixes a shareable MIT tool with lab-specific code.
  Separate repos with clear roles keep `seeg-yael-pipeline` shareable.
- *Verify:* a short `ARCHITECTURE.md` listing each repo's inputs and outputs; grep shows each rule defined once.
- *Elsewhere:* the "single source of truth" principle; RAVE itself splits into core, threeBrain viewer and modules.

**D2. Contact table v1 as the integration contract [R].**
- *What:* a fixed, versioned set of columns (subject, `contact_id`, EDF channel, shaft, number, native and MNI
  coordinates, space, hemisphere, DK label, tissue under a named rule, distances, eligibility, thickness, QC
  flags, `schema_version`), with a data dictionary.
- *Why:* signals, clinical labels and collaborator analyses all need to attach to contacts. A stable key is what
  makes "integrate anatomy and electrophysiology" real.
- *Alternatives:* iEEG-BIDS `electrodes.tsv` (standard, but has no place for thickness or QC); a database.
- *Trade-off:* a database is overkill for under 20 subjects. Write the internal table, and *also* export
  iEEG-BIDS for sharing.
- *Verify:* a schema test that fails if a column changes without a version bump; a join test on a synthetic EDF.
- *Elsewhere:* data contracts in data engineering; CDISC standards in clinical trials; BIDS itself.

**D3. Signals = importers plus linking, not a signal-processing library [R].**
- *What:* read per-channel results produced by established tools (RAVE on Quest, MNE-Python, or a published
  spike detector) into a long "measurement" table (subject, channel, measure, value, units, window, source,
  parameters). Urneuro joins it to the contact table.
- *Why:* detection, filtering and time-frequency analysis are solved problems with validated implementations.
  Rebuilding them adds validation burden and no publishable novelty.
- *Alternatives:*
  - MNE-Python (Python, iEEG support, BIDS via MNE-BIDS);
  - FieldTrip (MATLAB, strong iEEG pipeline);
  - RAVE (already in use, with a GUI and the lab's preprocessing);
  - spike detectors such as the Janča et al. (2015) detector.
- *Trade-off:*
  - RAVE keeps the lab's current workflow but is R and GUI-centred;
  - MNE is scriptable and testable in Python, but a second preprocessing path must agree with RAVE.
  - Pick one per analysis and record it in provenance.
- *Verify:* spike detector output against expert-marked segments (sensitivity, precision, per patient);
  preprocessing reproduced from the same EDF on Mac vs Quest.
- *Elsewhere:* "adapter" layers in software; Brainstorm, FieldTrip and MNE all import each other's formats.

**D4. Studio: extend the figure system and export to the existing viewer; don't build a viewer [R].**
- *What:* allow the existing FigureSpec to colour contacts by any column of the analysis table. Export a
  threeBrain/RAVE-compatible table for interactive exploration.
- *Why:* interactive 3D brains with colour-by-value already exist (RAVE threeBrain, Brainstorm, MNE, iEEGview,
  3D Slicer). What they lack is Urneuro's figure-to-data validation, which is the distinctive part.
- *Alternatives:* a full custom WebGL viewer; Plotly only.
- *Trade-off:* a custom viewer means months of work and a maintenance burden for no scientific gain.
- *Verify:* the existing tamper tests, extended to arbitrary variables.
- *Elsewhere:* the "don't rebuild the renderer, own the data" pattern in scientific visualization.

**D5. Statistics: mixed-effects models with explicit nesting [R].**
- *What:* for example, spike_rate ~ thickness_z + region + tissue + (1 | patient) + (1 | patient:shaft), with a
  count family (Poisson or negative binomial, recording duration as offset).
- *Why:* contacts are not independent (C4) and regions confound (C3).
- *Alternatives:* per-patient correlations combined by meta-analysis; permutation tests within patient; a
  Bayesian hierarchical model.
- *Trade-off:* with about 5–8 patients, random-effect variances are poorly estimated. Report per-patient effects
  next to the pooled model; treat the results as a pilot.
- *Verify:* simulate data with a known effect and known nesting, and check the model recovers it and that naive
  contact-level regression overstates significance.
- *Elsewhere:* multi-electrode studies, longitudinal clinical data, ecology (sites within regions).

**D6. Keep the local-only design; no cloud [R].** Discussed separately: hosting would move patient-derived data
and needs IRB coverage. Shared lab use should go through a lab workstation or Quest.

---

## 5. Prioritized backlog

Priorities:
- **P0:** protects correctness or the code itself.
- **P1:** needed for the first paper.
- **P2:** useful.
- **P3:** defer.

"Data?" says whether the item is blocked by data you do not have.

| Pri | Item | Why | Effort | Data? |
|---|---|---|---|---|
| P0 | Push Urneuro code to a **private** GitHub repo (code only; `.gitignore` already excludes `outputs/*`, CSV/TSV, images, `config.local.yaml`, `review_state/` [V]) | Single copy on one laptop | 1 h | No |
| P0 | Write `ARCHITECTURE.md`: what each of the three repos owns; remove the duplicate placement code | C8, D1 | 2–3 h | No |
| P0 | One grey/white function; an agreement table of the two current rules on 5 subjects | C8 | 3 h | No |
| P0 | Contact table v1: add EDF channel and `schema_version`; data dictionary; schema test | D2 | 4 h | No |
| P0 | Human verification of NM27 in YAEL (or pick another demonstration subject) | C7 | 1–2 h of your time | No |
| P1 | Sensitivity analysis of contact thickness: disc vs nearest vertex vs parcel mean; GM-only vs WM rule 0–3 mm; radius 3/5/7 mm; ±1–2 mm localization jitter | C1, C9, C10; a publishable methods result | 1–2 weeks | No |
| P1 | Expert review package: a random, stratified sample of contacts with slice images; a recorded decision form (Urneuro manual QC) | C6 | 3 h to prepare, plus reviewer time | People |
| P1 | Surface QC near contacts: manual review of every region with eligible contacts | C5 | 2–4 h per subject | No |
| P1 | Measurement importer (long format) plus join, tested on a synthetic EDF and synthetic spike counts | D3 | 1 week | No |
| P1 | Analysis plan written **before** spike data arrive: primary outcome, montage, sleep stage, model, sensitivity analyses | C2–C4; prevents analysis drift | 1 week, with PI | No |
| P1 | Spike detector choice and validation plan (expert-marked minutes per patient) | Spike rate is the outcome | Planning now; running blocked | Yes |
| P2 | Regional normative z-scores (external normative model, or a matched control set if the lab has one) | C3 | 1–2 weeks | Maybe |
| P2 | iEEG-BIDS export (`electrodes.tsv`, `coordsystem.json`) | Sharing; collaborators | 3–4 days | No |
| P2 | Colour-by-any-variable figures, plus cohort figures | Publication figures | 3–4 days | No |
| P2 | Installation guide tested by another lab member on another machine | Adoption | 2–3 days | People |
| P2 | Run Urneuro on NM31 and NM36 | More subjects | 1–2 h | No |
| P2 | Per-shaft hemisphere consistency flag | C13 | 2 h | No |
| P3 | Exact geodesic (heat method) comparison on real meshes | C9; small expected effect | 1 week | No |
| P3 | Memory-project support beyond the contact table | No data access yet [U] | — | Yes |
| P3 | Networks, connectivity, propagation | No active question | — | Yes |
| P3 | Longitudinal module beyond its current state | No repeat MRI [V] | — | Yes |
| P3 | Placement prototype paper | Crowded field (see §8) | — | Blind test needed |
| Cut | Custom 3D viewer, Urcardio, Urangio, cloud hosting, clinical-facing features | Out of scope or duplicative | — | — |

---

## 6. A realistic two-week sprint (Dec 1–14, 2026)

**Constraint check [V from your plan].** These two weeks include the Hsieh meeting (Dec 2), finals, and
gap-year deadlines (Dec 7, 13, 14). Your agreed split for this period is 60 % understanding the pipeline,
25 % coding fundamentals, 10 % lab log, 5 % signal processing. So this sprint is **small, and mostly
understanding plus P0 items**, about 10–12 hours of building.

| # | Task | Done when | Est. |
|---|---|---|---|
| S1 | Private GitHub remote for Urneuro; push; confirm no data files went up (`git ls-files` review) | Remote exists; file list reviewed | 1 h |
| S2 | `ARCHITECTURE.md` across the three repos; decide where the Quest signal jobs live; remove the duplicate placement branch, or mark it superseded | Document reviewed with the PI on Dec 2 or after | 2 h |
| S3 | Grey/white reconciliation: compute both rules on NM27–NM32 and report the agreement table | Table in `docs/VALIDATION.md` | 3 h |
| S4 | Contact table v1 with EDF channel and `schema_version`, data dictionary and schema test | Tests pass; dictionary in `docs/` | 4 h |
| S5 | Demonstration subject: **NM28 instead of NM27** (placed by you, CT-checked, has a clinical grey/white chart and a full annotation file [V]). Verify NM27 later | Document says which subject and why | 0.5 h |
| S6 | Expert review package: 40 contacts stratified by tissue and by subject, slice images, a form | Ready to hand to the PI or a fellow | 2 h |
| S7 | Read and explain three things without the code open: the transform chain, the eligibility rules, the disc | Lab log entries; the battleplan objective | (understanding time) |
| S8 | Literature scan: precedents for (a) thickness or morphometry vs IED rate, (b) contact-to-cortex assignment methods, (c) automatic SEEG localization | One page of references with one line each | 3 h |

Not in this sprint: signals, normative data, new UI, new modules.

---

## 7. Work that does not depend on new clinical data

| Task | Data used | Output |
|---|---|---|
| Sensitivity analysis of contact thickness (P1) | Existing 5 subjects | Methods figure and table; most likely first publishable result |
| Grey/white rule agreement plus clinical chart comparison | NM28 chart [V]; other charts if transcribed | Validation table |
| Localization-error simulation | Existing meshes | How many mm of error changes thickness, label or eligibility |
| Synthetic spike-count dataset with known effect and nesting | Generated, labelled SYNTHETIC | Tests the model (D5) and the join (D2) |
| Public iEEG data run through the contact table and BIDS export | OpenNeuro iEEG-BIDS datasets with T1 and electrode coordinates [U: check licence and contents of a specific dataset first] | Shows the workflow is not NM-specific; reproducible demo without patient data |
| Public FreeSurfer subject (for example `bert` from the FreeSurfer distribution) as a shareable demo recon | Public | A demo that can live in the public repo |
| Schema, data dictionary, analysis plan, installation guide | None | Documents |
| Literature review (S8) | None | Reference list |

Rules (unchanged): no identifiable or patient-derived data in public repositories, external AI services or
unapproved environments.

---

## 8. Publication opportunities, ranked

Ranked by feasibility times scientific value, with the type of novelty stated.

| Rank | Idea | Novelty type | Feasibility | Value | Main risk |
|---|---|---|---|---|---|
| 1 | **How much does contact-level cortical thickness depend on the assignment method?** Disc vs vertex vs parcel; the WM rule; radius; localization error; across 5–7 patients | Methodological (modest) | **High: data exist now** | Medium; every thickness-at-contact study faces this | Prior work may exist [U, S8]; could become a section of #2 rather than its own paper |
| 2 | **Cortical thickness and interictal spike rate within patients**, region-adjusted, mixed models, irritative zone vs SOZ vs non-spiking | Neuroscience finding | Medium-low: blocked by NREM data, montage sheets and a spike detector [V] | **High** | Small n (pilot); confounding (C3); FreeSurfer errors in lesional cortex (C5) |
| 3 | **Segmentation vs clinician grey/white agreement** across subjects | Methodological or clinical validation (modest) | High if charts exist for more subjects [U] | Low-medium | Short-report scale |
| 4 | **QC framework for iEEG localization figures** (figure-to-data validation, tamper tests, provenance) as a software paper (e.g. JOSS) | Software engineering | Medium: needs a public repo, documentation and at least one other user | Low-medium scientifically; good for reproducibility | Reviewers expect external users; AI-assisted authorship disclosure |
| 5 | **Automatic SEEG contact placement from CT** | Methodological | Low-medium: needs a blind test and comparison | Medium | Crowded field with established tools (for example GARDEL, DEETO, SEEG Assistant for 3D Slicer, and others); novelty unlikely without a clear advantage |
| 6 | **Subsequent memory, localized** | Neuroscience (the existing project's) | Unknown [U] | High, but it is the project's paper, not Urneuro's | Data access; your role would be localization and anatomy, which fits authorship |

Strategy [R]:
- Let Urneuro serve papers #1 and #2 (and support #6) rather than becoming a product.
- #1 can start now, and its results feed straight into the methods of #2.
- A software paper (#4) only makes sense after another lab uses the tool.

---

## 9. Questions for Dr. Hsieh

**Data and scope**
1. Which recordings will define spike rate: which nights, which sleep stages, how many hours per patient? Who
   stages sleep?
2. Is there a lab-standard spike detector, or existing expert spike markings we can validate against?
3. Montage for the analysis: bipolar, CAR or monopolar? (Determines C2.)
4. Which patients are in scope (inclusion and exclusion criteria), and roughly how many by next spring?
5. The subsequent memory project: who owns the data, what task, what format, where stored, and which IRB?

**Method decisions he should own**
6. Does the "WM contacts within 2 mm get thickness" rule have a citation or clinical rationale? Would he accept
   GM-only as the primary analysis?
7. Is regional adjustment or normative comparison expected? Does the lab have control MRIs or a normative
   dataset?
8. Who can blindly review a sample of contact localizations and surfaces (a fellow or a neuroradiologist)?

**Governance**
9. Does the IRB cover running these analyses with AI coding assistants on patient-derived files? Claude Code
   sends file contents it reads to Anthropic's servers. Implant maps, clinical decks and electrode tables have
   been read in assistant sessions. The lab and university policy on this needs a clear answer.
10. Can Urneuro's code (no data) live on a private GitHub repo? Later, could it be public?
11. Authorship and disclosure norms for AI-assisted analysis code.

**Direction**
12. Does he want Urneuro used by others in the lab, or only for this project? Who would be the first other user?
13. Which paper is the priority for spring: the methods sensitivity analysis, or waiting for the spike data?

---

## 10. Concepts to understand personally

Ordered by how soon they matter.

| Concept | Why for you | Check yourself by |
|---|---|---|
| Affine matrices; voxel, scanner RAS, surface RAS, MNI | C10, C11; every coordinate in the project | Converting one contact by hand with `mri_info` output |
| How FreeSurfer builds white and pial surfaces and measures thickness; its failure modes | C5, C12 | Explaining why an Euler number of −400 matters |
| Rigid vs nonlinear registration (ANTs rigid, SyN); registration error | C10, C11 | Explaining why the affine MNI columns are wrong |
| Geodesic vs Euclidean distance; Dijkstra | C9 | Explaining the 1.06 factor and its limit |
| Montages and referencing (monopolar, bipolar, CAR): what a channel "sees" spatially | C2 | Drawing which cortex a bipolar pair samples |
| Interictal spikes: definition, detection, validation (sensitivity and precision vs expert) | Paper #2 | Reading one detector paper end to end |
| Sleep stages and why IED rate is measured in NREM | Paper #2 | — |
| Nesting, pseudoreplication, mixed-effects models, count models with offsets | C4, D5 | Fitting the model on the synthetic dataset and seeing the naive model overstate significance |
| Confounding and sampling bias in clinical implants | C3, C15 | Explaining why "thin cortex spikes more" could be an implant artefact |
| Multiple comparisons (FDR) and spatial autocorrelation | Analysis plan | — |
| Agreement statistics: ICC, Bland–Altman, Cohen's kappa | Validation tables | Computing kappa for the two grey/white rules |
| Time-frequency analysis (Morlet wavelets, baseline normalization), high-frequency activity, subsequent memory designs | Memory project | Reproducing one MNE tutorial |
| Normative modelling and z-scores | C3 | — |
| Software basics: version control with remotes, tests (unit vs regression vs validation), pinned environments, data schemas | Platform reliability | Explaining what each Urneuro test category proves |

---

## Appendix: verified facts used above

- `neuromorph-qc` has branches main, audit-fixes, feature/clinical-annotations, feature/electrode-placement and
  urneuro, and no remote; HEAD is `e4a8223` (2026-11-30).
- `seeg-thickness` is on GitHub, branch `feature/auto-electrode-placement`, last commit 2026-11-25.
- `seeg-yael-pipeline` is on branch main, MIT licence.
- Test suite: 114 passed (2026-11-30).
- Contact counts and white-matter shares come from `outputs/*/electrodes/electrode_mapping.csv` on 2026-11-30.
- The contact table columns contain no EDF channel or RAVE electrode number (NM28 output inspected).
- The deliverable tissue rule (1.0 mm / 1.2 mm) is in `seeg-yael-pipeline/lib/export_localization.py`; the
  Urneuro rule is in `src/urneuro/electrodes/mapping.py` and `docs/METHODS.md`.
- The AI-assistance and NM27 verification status are from `seeg-thickness/docs/AI_ASSISTANCE.md`.
- Spike rate not started: `seeg-thickness/README.md`, pipeline step 6.
