"""Demo page: file checks, tables, the SYNTHETIC example's known change, and that the page renders.

All data are SYNTHETIC (urneuro.synthetic). The page test uses the SYNTHETIC example only.
"""

from pathlib import Path

import numpy as np
import pytest

from urneuro import demo_content as dc
from urneuro import demo_walkthrough as dw
from urneuro import freesurfer_io as fsio

ROOT = Path(__file__).resolve().parents[1]


def _text(recon: Path, hemi: str = "lh") -> str:
    return (recon / "stats" / f"{hemi}.aparc.stats").read_text()


def test_parse_stats_text_matches_file_reader(recon):
    a = fsio.parse_stats(recon / "stats" / "lh.aparc.stats")
    b = fsio.parse_stats_text(_text(recon), "lh.aparc.stats")
    assert a.table.equals(b.table) and a.measures == b.measures and a.header == b.header
    assert "user" not in b.header and "hostname" not in b.header


def test_good_file_passes_every_check(recon):
    f = dw.check_file("lh.aparc.stats", _text(recon))
    assert f.ok and f.hemi == "lh"
    assert set(f.checks["result"]) == {"Pass"}


@pytest.mark.parametrize("make_bad, failing", [
    (lambda t: "just some notes\n", "Readable"),
    (lambda t: t + t.splitlines()[-1] + "\n", "no duplicates"),            # a region twice
    (lambda t: t.replace("# hemi lh\n", ""), "Hemisphere"),                # no hemi line, neutral file name
    (lambda t: t.replace("superiorfrontal", "madeupregion"), "Desikan"),
])
def test_bad_files_fail_with_a_reason(recon, make_bad, failing):
    f = dw.check_file("upload.stats", make_bad(_text(recon)))
    assert not f.ok
    bad = f.checks[f.checks["result"] == "Fail"]
    assert len(bad) == 1 and failing in bad["check"].iloc[0] and bad["detail"].iloc[0]


def test_visit_table_refuses_failed_or_duplicate_hemispheres(recon):
    lh = dw.check_file("lh.aparc.stats", _text(recon, "lh"))
    rh = dw.check_file("rh.aparc.stats", _text(recon, "rh"))
    broken = dw.check_file("x.stats", "nothing")
    tab, prob = dw.visit_table([lh, rh])
    assert not prob and set(tab["hemisphere"]) == {"lh", "rh"}
    assert dw.visit_table([lh, lh])[1] == ["two files for lh"]
    tab, prob = dw.visit_table([lh, broken])
    assert tab.empty and prob == ["x.stats: failed a check"]


def test_synthetic_example_recovers_the_injected_change():
    ex = dw.synthetic_example()
    assert ex.synthetic and ex.years == 2.0
    tabs = {}
    for visit, by_hemi in ex.files.items():
        files = [dw.check_file(f"{h}.aparc.stats", p.read_text()) for h, p in by_hemi.items()]
        assert all(f.ok for f in files)
        tabs[visit], prob = dw.visit_table(files)
        assert not prob
    ch = dw.change_table(tabs["Scan 1"], tabs["Scan 2"], ex.years)
    expect = np.where(ch["region"] == "superiortemporal", -0.15, -0.05)
    assert np.allclose(ch["change_mm"], expect, atol=0.0015)          # stats files round to 0.001 mm
    assert np.allclose(ch["change_mm_per_year"], ch["change_mm"] / 2.0)
    assert dw.change_table(tabs["Scan 1"], tabs["Scan 2"], None)["change_mm_per_year"].isna().all()


def test_change_table_lists_regions_missing_at_one_scan(recon):
    t, _ = dw.visit_table([dw.check_file("lh.aparc.stats", _text(recon))])
    ch = dw.change_table(t, t[t.region != "insula"], 1.0)
    assert "insula" not in set(ch.region) and ch.attrs["missing_at_one_scan"] == ["lh insula"]


def test_demo_content_is_honest_about_status():
    for c in dc.CAPABILITIES:
        assert c["status"] in (dc.REAL, dc.PUBLIC, dc.SYNTH), c["name"]
        assert c["what"] and c["evidence"] and c["limit"], c["name"]
        assert (ROOT / c["page"]).exists(), c["page"]
    for f in dc.FUTURE:
        assert f["question"] and f["exists"] and f["missing"], f["name"]
    assert dc.PROPOSED.startswith("Proposed")


def test_demo_page_renders_with_the_synthetic_example():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)   # page links need the full navigation
    at.run()
    at.switch_page("pages/demo.py").run()
    assert not at.exception
    at.radio(key="demo_source").set_value(dw.synthetic_example().label).run()
    assert not at.exception
    assert any("SYNTHETIC" in w.value for w in at.warning)
    assert any("passed every check" in s.value for s in at.success)
    at.radio(key="demo_source").set_value("Open my own files").run()
    assert not at.exception
    assert any("Open at least one file" in i.value for i in at.info)


def test_every_downloadable_output_has_an_explanation():
    from urneuro.output_help import help_for
    downloadable = [   # the files the pages pass to ui.download_file
        "subject_registry.csv", "regional_thickness.csv", "hemispheric_asymmetry.csv", "patient_thickness_summary.csv",
        "vertex_thickness.npz", "vertex_consistency_checks.csv", "qc_report.html", "qc_summary.json", "qc_log.csv",
        "qc_findings.csv", "qc_automated_checks.csv", "electrode_mapping.csv", "electrode_mapping_qc.csv",
        "coordinate_transform_log.json", "contact_thickness_qc.csv", "shaft_geometry_qc.csv", "contact_geometry_qc.csv",
        "electrode_inventory_qc.csv", "figure_validation.csv", "figure_qc_checklist.csv", "figure_qc_summary.json",
        "figure_qc_report.html", "figure_interactive.html", "figure_left.png", "figure_top.svg", "placement.csv",
        "longitudinal_thickness.csv", "longitudinal_change.csv", "longitudinal_qc.csv", "radius_sensitivity.csv"] + [
        f"{stem}{suffix}" for stem in ("sf_thickness_vs_spikes", "sf_methods_qc", "sf_overview")
        for suffix in (".svg", ".pdf", ".png", "_data.csv", "_statistics.csv", "_settings.json")]
    assert not [n for n in downloadable if not help_for(n)]
    assert "fingerprints" in help_for("regional_thickness.csv.provenance.json")
    assert "left" in help_for("figure_left.png") and help_for("unknown.bin") is None
    # the figure-QC page offers whatever is in its output folder: every file there today is covered
    for f in (ROOT / "outputs").glob("*/figure_qc/current/*"):
        if f.suffix in (".csv", ".json", ".html", ".png", ".svg"):
            assert help_for(f), f.name
