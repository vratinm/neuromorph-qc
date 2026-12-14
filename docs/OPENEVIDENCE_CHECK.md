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

## Batch 3: epilepsy surgery — submitted, answer not yet read
## Batches 4–7 (stroke, dementia, neuroanatomy, risk factors and emergency advice) — not yet run
The question texts are in the build log's scratch folder (oe/q3.txt to q7.txt); rerun them in OpenEvidence with the
window in the centre of the screen.
