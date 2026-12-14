# OpenEvidence fact-check of Urneuro Learn content

Run 2026-12-13 in the OpenEvidence desktop app (model: Osler). Each batch asked OpenEvidence to mark every statement
Correct, Partly correct or Incorrect, with a reason and a reference. Numbers had already been checked against the
PubMed abstracts; this pass checks the clinical statements. OpenEvidence is a decision-support tool, not a substitute
for review by the clinicians responsible for the content.

## Batch 1: epilepsy basics (7 statements) — all Correct
Caveats and what changed:
- SUDEP (item 4): adult estimate has low confidence. Added the AAN/AES counselling figures (about 1 in 1,000 adults and
  1 in 4,500 children per year; freedom from tonic-clonic seizures lowers risk) to the patient text.
- 5-minute rule (item 5): applies to tonic-clonic (convulsive) seizures; other types have other time limits. Emergency
  box now says "convulsive (tonic-clonic, whole-body jerking)" and notes other types differ.
- Surgery trials (item 7): Wiebe enrolled temporal lobe epilepsy (not only mesial); both trials small, ERSET stopped
  early. Clinician text reworded.

## Batch 2: antiseizure medicine mechanisms (8 statements) — all Correct
- Lacosamide enhances slow inactivation of sodium channels, unlike carbamazepine, phenytoin and lamotrigine (fast
  inactivated state). Synapse diagram label updated.
- Carbamazepine's worsening of generalized seizures extends beyond absence and myoclonic seizures; the app's wording
  ("some medicines can worsen certain generalized seizure types") already covers this.


## Batches 4–7 (stroke, dementia, neuroanatomy, risk factors and emergency advice) — not yet run
The question texts are in docs/openevidence_questions/q3.txt to q7.txt; rerun them in OpenEvidence with the
window in the centre of the screen.

## Batch 3: epilepsy surgery (8 statements) — 6 Correct, 2 Partly correct
- ATL vs SAH (Partly): Josephson 2013 favoured ATL (RR 1.32), but Xu 2020 (26 studies, 2,930 patients) found no
  overall difference (63.8% vs 63.5%), ATL better only than the transsylvian SAH approach, and fewer visual field
  defects after SAH. Both are now described; Xu 2020 added to the evidence base (DOI verified, abstract checked).
- SEEG (Partly): mainly diagnostic, but in selected patients SEEG electrodes can deliver radiofrequency
  thermocoagulation. Added, with a 2026 systematic review on SEEG-guided thermocoagulation.
- Items 1, 2, 4–7 Correct.

## Batch 4: stroke (9 statements) — 7 Correct, 2 Partly correct
- Territories (Partly): simplified. Added that the posterior limb of the internal capsule is partly fed by the anterior
  choroidal artery and that thalamic branches arise near the posterior communicating artery; maps already say
  territories vary between people.
- Imaging before thrombolysis (Partly): MRI is an alternative to CT. Wording now "CT, or MRI where available".
- Items 3–9 Correct.

## Batch 5: atrophy and dementia (8 statements) — 7 Correct, 1 Partly correct
- Braak order (Partly): correct for the cortex, but tangles can appear earlier in brainstem nuclei and atypical AD
  differs. Text now says "in the cortex" and notes atypical forms.
- Items 2–8 Correct (lecanemab/donanemab, symptomatic drugs, SPRINT MIND, FINGER, ageing atrophy, risk factors).

## Batch 6: neuroanatomy (8 statements) — all Correct
- Papez circuit: name the cingulate gyrus as the node (the cingulum is its white-matter bundle). Reworded.
- Optional nuances noted, not changed: arcuate-type conduction aphasia also involves supramarginal cortex; spinothalamic
  fibres cross within one or two segments; DMN core hubs in the subsystem model; layer II also projects to CA3/CA2.
