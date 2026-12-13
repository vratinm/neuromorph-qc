# Patient education module: build log and pick-up point

Branch: `education` (local, not pushed). Started 2026-12-13.

If work stops, resume from the first unchecked item.

- [x] Audit: reuse freesurfer_io (surfaces, annot), figure_qc.visualization decimation, group_figures 3D style;
      template = FreeSurfer fsaverage (`$FREESURFER_HOME/subjects/fsaverage`, aparc + aseg), read at run time, not committed.
- [x] Evidence base (`src/urneuro/education/content/evidence.yaml`, 63 sources) + `scripts/verify_evidence.py`.
      All 59 DOIs match Crossref. 4 web pages (CDC seizure first aid, stroke.org symptoms, NICE NG217, NICE NG97)
      refuse scripted checks: confirm them by hand in a browser, then mark them in evidence_verification.yaml.
      Later additions: ferlisi_precipitants_2014, sills_asm_mechanisms_2020, coss_2011, jam_moyamoya_2014 (67 total).
      Every number quoted in content was checked against the PubMed abstract. Lancet Commission 2024 figures could not
      be fetched, so no numbers from it are quoted.
- [x] 3D anatomy engine (`education/anatomy3d.py`): fsaverage5 cortex + aseg meshes (cached in outputs/education_cache),
      schematic pathways and arteries, territories
- [x] Content YAML: conditions, structures, risk_factors, care, procedures, journeys
- [x] kb.py, scenes.py, view.py, diagrams.py
- [x] Pages (pages/learn/*.py, 'Learn' group in app.py) + education_site.py (port 8502)
- [x] tests/test_education.py (23 pass)
- [x] Visual check in browser, full test suite (251 pass), report (docs/EDUCATION_MODULE_REPORT.md)

Done. Open items for the user: confirm 2 web links by hand; clinical review of content before patient use.
