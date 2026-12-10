# Structure–function figures: ranked roadmap (proposal)

Status (2026-12-10): **ranks 1, 2 and 3 are built and tested on SYNTHETIC data only** (`structure_function/`
`synthetic.py`, `stats.py`, `figures.py`; page *Structure and function*). They have not been run on real patients
yet, and no real spike counts exist. Ranks 4 to 9 remain proposals.

One design change from the plan below, found while building on the SYNTHETIC cohort: region-relative thickness alone
does not remove the region confound. A 5 mm disc near a region border takes in the neighbouring region, so contacts
at the edge of a thick region read thinner than that region's mean; when thick regions also spike more, this creates
a spurious negative association (SYNTHETIC null cohorts: mean r about −0.12, intervals excluding 0 far more often
than 5%). The primary estimate therefore centres both thickness and log spike rate within each region of each
patient (regions with one contact drop out). The within-patient-only estimate is kept as a sensitivity row.

Original text of the proposal follows. This ranks the figures requested in the "Prospective Structure–Function
Analysis and Figure Generation" brief before any implementation. The question throughout is whether baseline cortical
morphology is associated with the spatial organization, intensity and temporal dynamics of epileptic activity. No
direction of effect is assumed: every figure must read just as clearly if there is no association.

## What exists today (2026-12-10)

| Input | Available now | Where |
|---|---|---|
| Contacts mapped to the cortex with 5 mm geodesic thickness | 7 patients, 1101 contacts, 754 with a usable thickness value | `electrodes/` (`electrode_mapping.csv`, with distances to the surfaces and missingness reasons) |
| Electrode localization accuracy | Automatic vs hand placement for 7 patients | `docs/PLACEMENT.md` |
| Clinical contact labels (spike populations, ictal onset/spread, stimulation) | 1 patient transcribed | `clinical.py` (`contact_labels.csv`) |
| Interictal spike rates, 2-hour windows, spike timestamps | **None yet** (only a SYNTHETIC cohort) | `synthetic.research_cohort` |
| Seizure times, medication, epileptogenicity index | **None yet** | |
| Repeat MRI | None for SEEG patients | Longitudinal pages (optional module, already built) |

Reusable parts: the publication figure exporter (`longitudinal_figures.export`: SVG, PDF, PNG, plotted data CSV,
settings JSON); within/between-patient decomposition and mixed models (`longitudinal_stats`); contact-to-region
aggregation; leave-one-patient-out; synthetic cohorts with known effects; the guided-tour text system.

## Statistical ground rules (apply to every figure)

1. **The patient is the unit of inference.** Contacts are repeated measurements within a patient and within a
   shaft. Main estimates are within-patient effects (patient-centred predictors, random intercept and slope per
   patient, shaft nested in patient), checked against patient-level aggregation. Hundreds of contacts from ten
   patients are reported as ten patients.
2. **Region is a confounder, not noise.** Thickness differs by up to 2x between regions (for example temporal pole vs
   cuneus), and spike propensity also differs by region (mesial temporal structures spike a lot and are thick). The
   primary thickness measure is therefore *region-adjusted*: a z-score against the same region in a reference set,
   or a residual after removing the region mean. Raw thickness is shown alongside, never alone.
3. **Spikes are counts.** Model spike counts per window with a negative binomial (or Poisson with overdispersion
   check) and log(recording minutes) as offset; show rates per minute in figures.
4. **"Not labelled" is not "non-involved".** A contact the clinical report does not mention is unknown. The
   non-involved group needs an explicit clinical label; otherwise the third group is called *not labelled*.
   No group is treated as healthy tissue.
5. **Only cortical contacts get a thickness value.** Contacts farther than the configured distance from the
   mid-thickness surface (default 3 mm) or with an incomplete sampling disc are excluded, and counted.
6. **Estimation over significance.** With roughly 7 to 15 patients, report effect sizes with intervals, patient
   counts and contact counts on every panel; p-values only where the model fits the design.

## Ranked figures

Score = scientific value, novelty, data needed, statistical validity, publication potential. Rank 1 is built first.

| Rank | Figure | Role in a paper | Data needed beyond today | Feasible now? |
|---|---|---|---|---|
| 1 | **Thickness vs spike burden, done properly** (brief §2) | Main result | Spike rates per contact | Synthetic only |
| 2 | **Structural–functional overview** (§1) | Figure 1 | Spike rates; clinical labels | Panels A, B now; C–E need spikes |
| 3 | **Methods, validation and sample accounting** (§8) | Supplement, required | Spike detector review set (one panel) | Mostly yes |
| 4 | **Spiking over time against static thickness** (§4) | Main, most novel | 2-hour window spike counts; seizure times | Synthetic only |
| 5 | **Onset vs propagation vs other contacts** (§3) | Main | Ictal labels for most patients | 1 patient only |
| 6 | **Anatomical specificity and distance from onset** (§6) | Main or supplement | Ictal labels; a thickness reference | Partly |
| 7 | **Spike co-occurrence networks** (§5) | Later paper or supplement | Spike timestamps | No |
| 8 | **Exploratory prediction** (§7) | Defer | Many more patients | No |
| 9 | **Longitudinal MRI extension** (§9) | Optional module | Repeat MRI | Already built, waits for data |

### 1. Thickness vs spike burden (main result)

* **Question:** within a patient, do contacts in thinner (region-adjusted) cortex show more interictal spikes?
* **Panels:** (a) within-patient standardized thickness vs standardized log spike rate, one colour per patient,
  patient-specific lines; (b) forest plot of per-patient slopes with intervals and the pooled mixed-model estimate;
  (c) the same estimate from three approaches side by side (mixed model, per-patient correlation then pooled,
  patient-level aggregation); (d) sensitivity: geodesic radius 3, 5, 10 mm, mean vs median, geodesic vs Euclidean
  sampling, raw vs region-adjusted thickness.
* **Why first:** it is the primary question, uses the most data, and its statistical design (ground rules 1 to 3)
  is reused by every later figure.
* **Cannot establish:** cause or direction (thin cortex causing spikes, spikes thinning cortex, or a shared cause).

### 2. Structural–functional overview (Figure 1)

* **Panels:** A patient surface with contacts (existing 3D viewer); B thickness heatmap on the same view;
  C contacts sized/coloured by spike rate; D clinical classification; E thickness vs spike rate for that patient,
  coloured as in D. One camera, one contact set, the same shaft letters in every panel.
* **Why second:** it teaches the reader the integration in one glance and is mostly assembly of existing parts.
* **Cannot establish:** anything beyond one patient; it is an illustration, not evidence.

### 3. Methods, validation and sample accounting (supplement)

* **Panels:** localization accuracy (existing validation); contact-to-surface distances; sampling coverage
  (valid disc fraction); thickness distributions before and after QC; radius sensitivity; geodesic vs Euclidean;
  missing-data pattern; spike detector agreement with manually reviewed events; a flow diagram of patients and
  contacts kept and dropped at each step.
* **Why high:** reviewers require it, and most of it can be built today from real outputs.

### 4. Spiking over time against static thickness (most novel)

* **Panels:** contact × 2-hour-window heatmap of spike rates, rows sorted by region-adjusted thickness, with
  sidebars for thickness and clinical class and ticks for seizures and medication changes; mean rate over time for
  lower vs higher thickness tertiles (within patient); persistence (fraction of windows with spikes) and
  variability (coefficient of variation) against thickness.
* **Questions:** is thinner cortex associated with *persistent* rather than intermittent spiking, and with stable
  high-burden regions?
* **Labelled as:** longitudinal **electrophysiology** on a single structural scan. No structural change is implied.
* **Care:** windows after seizures and after medication changes differ systematically; model time with patient-level
  random effects and mark those windows rather than averaging over them.

### 5. Onset vs propagation vs other contacts

* **Panels:** raincloud plots of region-adjusted thickness and of spike rate by clinical class; patient-connected
  dots (one line per patient: onset vs propagation vs other medians); thickness vs spike rate coloured by class;
  thickness vs epileptogenicity index and vs recruitment time when available.
* **Discrimination:** within-patient AUC for onset vs other from thickness alone, spikes alone, and both, pooled
  across patients with leave-one-patient-out. Reported as descriptive unless the patient count supports more.
* **Blocker:** explicit clinical labels for most patients (today: one).

### 6. Anatomical specificity

* **Panels:** region-specific effect sizes (only regions sampled in enough patients); thickness and spike rate
  against geodesic or Euclidean distance from the nearest onset contact; ipsilateral vs contralateral homologous
  regions where both are sampled.
* **Blocker:** a thickness reference for z-scores. Options: within-patient contralateral homologue (no extra data,
  but the contralateral side may also be abnormal), the cohort's own non-involved contacts (circular if labels
  drive selection), or a public normative set matched for age (best, needs a chosen dataset).

### 7. Networks (defer)

Needs spike timestamps precise to milliseconds. Requires a chance model (jittered spike times), control for
distance between contacts and for each contact's own rate, and wording that separates co-occurrence, functional
connectivity and directed propagation. Worth a separate paper once timestamps exist.

### 8. Prediction (defer)

With fewer than about 20 patients, patient-level cross-validation gives unstable and optimistic numbers. The module
will report "deferred: N patients" until the configured minimum is met.

### 9. Longitudinal MRI (optional)

Already implemented on the Longitudinal Analytics page; it stays optional and nothing above depends on it.

## How it would be built (reusing the current architecture)

* `src/urneuro/structure_function/`:
  * `registry.py`: one record per figure with question, required inputs, statistical method, outputs, caption,
    "what it cannot establish", and a feasibility check that reads which inputs exist for which patients.
  * `inputs.py`: loaders and validators for new inputs (`spike_counts.tsv`: patient, contact, window start/end,
    spike count, minutes; optional `spike_events.tsv`, `seizures.tsv`, `medications.tsv`, `ei.tsv`).
  * `stats.py`: count models, within/between decomposition, per-patient slopes, sensitivity grid.
  * `figures.py`: matplotlib figures through the existing exporter, extended to a configurable DPI (600 for this
    module).
* `synthetic.py`: a deterministic SYNTHETIC structure–function cohort with known effects, including a null cohort,
  so tests check that no effect is reported when none was simulated.
* `pages/structure_function.py`: a feasibility table (which figures can be made, for which patients, and what is
  missing), then the figures; guided-tour text for every figure.
* Palette: indigo and neutral grey; onset dark indigo, propagation light indigo, other or not labelled grey, with
  different marker shapes so the classes stay distinguishable in greyscale.
* Every figure: SVG, PDF, 600 dpi PNG, plotted data CSV, statistics CSV, settings JSON, patient and contact counts
  in the caption, and a SYNTHETIC banner whenever any input is synthetic.

## Decisions needed before building

1. **Spike data format:** which detector, and whether it gives counts per window, timestamps, or both.
2. **Clinical labels:** whether the epileptologists will label non-involved contacts explicitly.
3. **Thickness reference** for region-adjusted values (rank 6 and the adjusted measure in rank 1).
4. **Build order:** proposed 3 (real data now) and 1 with 2 (synthetic until spikes arrive), then 4 and 5.
