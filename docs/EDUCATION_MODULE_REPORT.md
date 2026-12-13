# Urneuro Learn: build report (2026-12-13)

## Must read

- **Built and working.** Urneuro Learn is a new patient-education module. It appears as a **Learn** section in the
  main app, and it also runs as a separate patient-facing site with no patient data:
  `streamlit run education_site.py --server.port 8502` (running now at http://localhost:8502).
- **Every medical statement cites a source.** There are 67 sources, mostly guidelines (ILAE, AAN, AES, AHA/ASA,
  NICE), trials and meta-analyses. All 65 DOIs were matched to the right paper on Crossref. Every number quoted
  was checked against the paper's PubMed abstract.
- **Two links need you.** The CDC seizure first-aid page and the American Stroke Association symptoms page refuse
  automated checks. The app marks them "link not yet confirmed" until you open them in a browser and add
  `manual: true` for each in `src/urneuro/education/content/evidence_verification.yaml`.
- **Nothing is pushed.** The work is on a local branch called `education`, committed under your name with no Claude
  credit. Tests: 251 pass (the 227 existing plus 24 new).

## Context

### What each part does

| Brief section | Where | What it does |
|---|---|---|
| 1 Disease atlas | Learn › Disease atlas | Epilepsy, stroke and blood vessels, and brain atrophy. Each has the five questions (anatomy, physiology, symptoms, progression, what can be done) at three reading levels, plus 5 topic views each. |
| 2 Lifestyle and prognosis | Learn › Lifestyle and risk | Two profiles compared across 11 factors. Short-term seizure triggers sit in a separate tab from long-term stroke and brain health. Population figures (INTERSTROKE) and a clearly labelled "educational simulation, not a model" chart with no axis numbers. |
| 3 Anatomy and pathways | Learn › Anatomy and pathways | 25 structures, networks, tracts and vascular territories on a 3D template brain. Selecting one shows its job, connections, related conditions and what injury causes. |
| 4 Neurologist | Learn › What the neurologist does | Tests and treatments for epilepsy, neurodegeneration and stroke, plus a synapse diagram of where seizure medicines act. |
| 5 Neurosurgeon and interventionalist | Learn › Surgery and procedures | 14 procedures, each shown as normal, disease and after treatment in 3D. Covers the problem, target, mechanism, what is removed, disconnected or modulated, benefits with trial figures, risks and recovery. |
| 6 Patient journeys | Learn › Patient journeys | Epilepsy (diagnosis to surgery), acute stroke, aneurysm and cognitive decline. Each step says why it happens, who does it and how it shapes what comes next, with links into the procedures. |
| 7 Personalised anatomy | Learn › This patient's anatomy (main app only) | Shows the selected patient's own reconstruction, the thickness map only once FreeSurfer QC is recorded as Pass, electrodes only once figure QC is reviewed, and clinician-marked onset contacts. Every layer is labelled measured, clinician-entered or illustrative. |
| 8 Evidence architecture | Learn › Evidence library, `content/evidence.yaml` | Each source records its type, whether it is established or emerging, who it applies to, its limits and a review date. Emergency boxes for prolonged seizures and stroke appear on the relevant pages. |
| 9 Design | `education/view.py` | Light warm-paper background with restrained indigo accents on the Learn pages. The separate site has a light sidebar. Labels on every picture say what kind of image it is. |
| 10 Architecture | `src/urneuro/education/` | Content lives in YAML files. `kb.py` loads and validates it, `anatomy3d.py` draws the template brain, `scenes.py` holds the named views, and `diagrams.py` the 2D charts. |

### How to add things later
- **A disorder, structure, procedure or journey:** add an entry to the matching YAML file in
  `src/urneuro/education/content/` and cite sources by id.
- **A new 3D view:** add a function to `scenes.py`.
- **A validated prognostic model:** it would go in a new tab on the Lifestyle page. None is included now, because
  no validated individual model was in scope.

### What was reused from Urneuro
- The FreeSurfer surface and label readers (`freesurfer_io`).
- The display mesh simplification from figure QC.
- The 3D plotting style from Group differences.
- The figure-QC and FreeSurfer-QC review records, which decide what the personal page may show.
- The existing app shell, theme and sidebar.

### Safeguards against misleading output
- The 3D brain is FreeSurfer's fsaverage template, an average adult. Every 3D view is labelled "Template anatomy",
  "Schematic", "Approximate map" or "Animated illustration". Animations and before/after views say they are
  illustrations, not recordings or plans.
- Pathways and arteries are hand-placed approximate courses, labelled schematic. They are not tractography or
  angiography.
- No personal prognosis is given anywhere. The trajectory chart has arbitrary shapes, no axis numbers, wide bands
  and an explicit caption saying so.
- Lifestyle text never says that changes reverse atrophy, cure epilepsy or guarantee stroke prevention. A test
  checks for those words.
- Emerging evidence is flagged next to the text it supports: interictal spikes and cortical thinning, laser
  ablation, flow diversion, the exercise trial on hippocampal volume, FINGER, and SPRINT MIND for dementia.
- **Privacy:**
  - The separate site cannot open the patient view.
  - In the main app, the patient view needs a reviewer name and an acknowledgement tick box.
  - Research outputs (group statistics, structure-function results, longitudinal change maps) are never shown on
    the patient view.
  - No patient codes or local paths appear in the content; a test checks this.

### Corrections made while checking
- **Removed claims the sources did not support:**
  - the "about one in three" drug-resistance figure;
  - alcohol as a seizure trigger (the cited trigger study names stress, sleep loss and tiredness);
  - lacunar syndrome names;
  - "visual field defects" as a laser-ablation risk.
- **Replaced loose wording with exact abstract figures:** flow diversion 73.6% occlusion and 5.6% major stroke or
  death; thrombectomy "1 in 2.6" restated as the published number needed to treat.
- **Lancet Commission 2024 on dementia:** its numbers could not be fetched to verify, so the app describes it in
  words only and quotes no percentages from it.

### Known limits
- **No lesion or resection outlines.** Urneuro does not yet store clinician-verified lesion masks or resection
  boundaries, so the personal page says this rather than drawing anything.
- **Access control is local only.** The app binds to this computer and has no logins.
- **Side views draw the brain smallish in the narrower column.** Scrolling zooms in.
- **The template brain needs FreeSurfer installed** (8.2 here). Without it, the pages show the text and sources
  and explain why the 3D views are missing.
- **The content has not been reviewed by a clinician.** A neurologist and a neurosurgeon should read it before
  any patient sees it.

### Files
- **New:**
  - `src/urneuro/education/` (`anatomy3d.py`, `scenes.py`, `kb.py`, `view.py`, `diagrams.py`, `content/*.yaml`)
  - `pages/learn/*.py` (9 pages)
  - `education_site.py`
  - `scripts/verify_evidence.py`
  - `tests/test_education.py`
  - `docs/EDUCATION_PROGRESS.md` (build log)
- **Changed:** `app.py` (Learn section), `README.md`.
- **Screenshots:** in `~/Desktop/Urneuro_Learn_report/`. They show template and synthetic data only.
