"""Regression tests for the external audit of 2026-11-23 (findings F01–F16). Synthetic data only.

Each test asserts the corrected behaviour; the audit's probes asserted the defects.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from urneuro import config, freesurfer_io as fsio, longitudinal, synthetic
from urneuro.electrodes import coordinates, geodesic, importers, mapping, pipeline
from urneuro.figure_qc import consistency, visualization


def _rec(recon, subject="SYNTH01"):
    return SimpleNamespace(subject=subject, recon_dir=str(recon))


@pytest.fixture()
def contacts(tmp_path):
    return synthetic.write_rave_electrodes(tmp_path / "contacts.csv", "SYNTH01")


# F01 ---------------------------------------------------------------------------------------------------------
def test_f01_wrong_subject_rejected(cfg, recon, tmp_path):
    p = synthetic.write_rave_electrodes(tmp_path / "wrong.csv", "SYNTHOTHER")
    with pytest.raises(importers.SubjectMismatch):
        pipeline.run_subject(cfg, _rec(recon), p, "rave_electrodes_csv", write=False)


def test_f01_alias_allows_and_mixed_rejected(cfg, recon, tmp_path):
    p = synthetic.write_rave_electrodes(tmp_path / "alias.csv", "SYNTHOTHER")
    cfg["subjects"] = {"SYNTH01": {"electrode_subject_aliases": ["SYNTHOTHER"]}}
    out = pipeline.run_subject(cfg, _rec(recon), p, "rave_electrodes_csv", write=False)
    assert out["mapping"]["eligible"].any()
    raw = pd.read_csv(p)
    raw.loc[0, "SubjectCode"] = "SYNTHTHIRD"
    raw.to_csv(p, index=False)
    with pytest.raises(importers.SubjectMismatch, match="several subjects"):
        importers.load_contacts(p, "rave_electrodes_csv", "SYNTH01", cfg)
    g = tmp_path / "g.csv"
    pd.DataFrame({"subject": ["A", "B"], "contact": ["X1", "X2"], "x": [1, 2], "y": [0, 0], "z": [0, 0]}).to_csv(g, index=False)
    with pytest.raises(importers.SubjectMismatch):
        importers.load_contacts(g, "generic_csv", space="scanner_ras", units="mm")


# F02 ---------------------------------------------------------------------------------------------------------
def test_f02_missing_tissue_withholds_thickness(cfg, recon, tmp_path, contacts):
    d = tmp_path / "r"
    shutil.copytree(recon, d)
    (d / "mri" / "ribbon.mgz").unlink()
    m = pipeline.run_subject(cfg, _rec(d), contacts, "rave_electrodes_csv", write=False)["mapping"]
    assert not m["eligible"].any() and m["local_thickness_mm"].isna().all()
    loc = m[~m["coordinate_missing"]]
    assert loc["missingness_reason"].str.contains("tissue classification unavailable").all()
    assert loc["qc_flags"].str.contains("tissue class unavailable").all()


def test_f02_segmentation_off_orig_grid_rejected(cfg, recon, tmp_path):
    d = tmp_path / "r"
    shutil.copytree(recon, d)
    for n in ("ribbon", "aseg"):
        path = d / "mri" / f"{n}.mgz"
        img = nib.load(path)
        a = img.affine.copy()
        a[0, 3] += 100
        nib.save(nib.MGHImage(np.asanyarray(img.dataobj), a), path)
    ss = mapping.SubjectSurfaces.load(d, cfg)
    assert ss.ribbon is None and any("not on the orig.mgz grid" in n for n in ss.notes)


# F03 ---------------------------------------------------------------------------------------------------------
def test_f03_cache_tracks_settings_and_files(cfg, recon, tmp_path):
    d = tmp_path / "r"
    shutil.copytree(recon, d)
    pipeline._SS_CACHE.clear()
    a = pipeline.surfaces(cfg, str(d))
    c = copy.deepcopy(cfg)
    c["thickness"]["valid_range_mm"] = [0.0, 0.1]
    b = pipeline.surfaces(c, str(d))
    assert a is not b and not b.hemis["lh"].valid.any()
    p = d / "surf" / "lh.thickness"
    old = fsio.read_morph(p)
    import os
    import time
    time.sleep(0.01)
    nib.freesurfer.write_morph_data(str(p), np.full_like(old, 1.0).astype(np.float32))
    os.utime(p, ns=(time.time_ns(), time.time_ns() + 10_000_000))
    e = pipeline.surfaces(cfg, str(d))
    assert e is not a and np.allclose(e.hemis["lh"].thickness, 1.0)


# F04 ---------------------------------------------------------------------------------------------------------
def test_f04_duplicate_contacts_rejected(cfg, recon, contacts):
    raw = pd.read_csv(contacts)
    pd.concat([raw, raw.iloc[[0]]], ignore_index=True).to_csv(contacts, index=False)
    with pytest.raises(importers.DuplicateContacts):
        pipeline.run_subject(cfg, _rec(recon), contacts, "rave_electrodes_csv", write=False)


def test_f04_row_count_preserved(cfg, recon, contacts):
    m = pipeline.run_subject(cfg, _rec(recon), contacts, "rave_electrodes_csv", write=False)["mapping"]
    assert len(m) == len(pd.read_csv(contacts)) and not m["contact_id"].duplicated().any()


# F05 / F06 / F14 ---------------------------------------------------------------------------------------------
@pytest.fixture()
def longcfg(cfg, tmp_path):
    block = synthetic.write_longitudinal_demo(tmp_path / "long", level=1,
                                              dates=("2020-01-01", "2021-01-01", "2022-01-01"),
                                              offsets=(0.0, -0.05, -0.1))
    cfg["subjects"] = {"SYNTHL": block}
    return cfg, Path(block["longitudinal_subjects_dir"])


def test_f05_hemisphere_specific_missing_region_blocks_change(longcfg):
    cfg, sd = longcfg
    p = sd / "SYNTHL_tp1.long.SYNTHL_base" / "stats" / "lh.aparc.stats"
    p.write_text("\n".join(x for x in p.read_text().splitlines() if not x.startswith("precentral ")) + "\n")
    res = longitudinal.run_subject(cfg, "SYNTHL")
    q = res["qc"].set_index("check")
    assert not q.loc["regions_match_across_timepoints", "passed"]
    assert "SYNTHL_tp1:lh.precentral" in q.loc["regions_match_across_timepoints", "detail"]
    assert res["change"].empty
    with pytest.raises(ValueError, match="every time point"):
        longitudinal.change_table(res["thickness"])


def test_f06_unknown_builds_and_missing_base_tps_fail(longcfg):
    cfg, sd = longcfg
    for p in sd.glob("*.long.*/scripts/build-stamp.txt"):
        p.unlink()
    (sd / "SYNTHL_base" / "base-tps").unlink()
    th = longitudinal.thickness_table(cfg, "SYNTHL")
    q = longitudinal.qc(cfg, "SYNTHL", th).set_index("check")
    for chk in ("freesurfer_build_known", "same_freesurfer_build", "base_includes_all_timepoints"):
        assert not q.loc[chk, "passed"] and q.loc[chk, "severity"] == "error"
    with pytest.raises(ValueError, match="unknown"):
        longitudinal.change_table(th)


def test_f14_script_keeps_environment_home(longcfg):
    cfg, _ = longcfg
    cfg["freesurfer"]["home"] = None
    txt = longitudinal.write_script(cfg, "SYNTHL").read_text()
    assert "'$FREESURFER_HOME'" not in txt and '${FREESURFER_HOME:?' in txt
    cfg["freesurfer"]["home"] = "~/fs home"
    txt = longitudinal.write_script(cfg, "SYNTHL").read_text()
    assert f"export FREESURFER_HOME='{Path('~/fs home').expanduser()}'" in txt


# F07 ---------------------------------------------------------------------------------------------------------
@pytest.fixture()
def figctx(cfg, recon, contacts):
    m = pipeline.run_subject(cfg, _rec(recon), contacts, "rave_electrodes_csv", write=False)["mapping"]
    return m, visualization.build_spec("SYNTH01", m, cfg)


def _errors(fig, spec, m, cfg):
    v = consistency.validate_figure(fig, spec, m, cfg)
    return set(v.loc[(v.status == "fail") & (v.severity == "error"), "check"])


@pytest.mark.parametrize("mutation,check", [
    ("invisible", "contact_traces_visible"),
    ("transparent", "contact_traces_visible"),
    ("duplicate", "each_contact_drawn_once"),
    ("moved_shaft", "shaft_polylines_match_source"),
    ("swapped_counts", "title_and_caption_counts_match_data"),
])
def test_f07_validator_catches_material_errors(cfg, figctx, mutation, check):
    m, spec = figctx
    fig = visualization.render_plotly(spec)
    filled = next(t for t in fig.data if t.meta.get("role") == "contacts_filled")
    if mutation == "invisible":
        filled.visible = False
    elif mutation == "transparent":
        filled.marker.opacity = 0
    elif mutation == "duplicate":
        fig.add_trace(copy.deepcopy(filled))
    elif mutation == "moved_shaft":
        t = next(t for t in fig.data if t.meta.get("role") == "shaft_line")
        t.x = np.asarray(t.x) + 100
    else:
        fig.layout.title.text = ("SYNTH01: 14 left depth shafts, 14 localized shafts with 2 contacts; numbered 1–2"
                                 + "<br><sup>" + spec.caption + "</sup>")
    assert check in _errors(fig, spec, m, cfg)


def test_f07_untampered_figure_still_passes(cfg, figctx):
    m, spec = figctx
    assert not _errors(visualization.render_plotly(spec), spec, m, cfg)


# F08 ---------------------------------------------------------------------------------------------------------
def test_f08_no_script_breakout(cfg, figctx):
    m, spec = figctx
    payload = "</script><script>window.AUDIT_SENTINEL=1</script>"
    m = m.copy()
    m.loc[m.index[0], "contact_id"] = payload
    sp = visualization.build_spec("SYNTH01'</script>", m, cfg)
    html = visualization.live_viewer_html(sp, None)
    assert payload not in html and "AUDIT_SENTINEL=1</script>" not in html
    body = html.split("</script>", 1)[1]          # everything after the inlined plotly.js
    assert body.count("</script>") == 1           # only the viewer script's own terminator


# F09 ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("aff,shape,zooms", [
    (np.diag([1.0, 2.0, 3.0, 1.0]), (10, 20, 30), (1.0, 2.0, 3.0)),
    (np.diag([-1.0, 1.0, 1.0, 1.0]), (256, 256, 176), (1.0, 1.0, 1.0)),
])
def test_f09_tkr_matches_freesurfer_definition(aff, shape, zooms):
    hdr = nib.freesurfer.mghformat.MGHHeader()
    hdr.set_data_shape(shape)
    hdr.set_zooms(zooms)
    np.testing.assert_allclose(fsio.tkr_from_affine(aff, shape), hdr.get_vox2ras_tkr(), atol=1e-9)


# F10 ---------------------------------------------------------------------------------------------------------
def test_f10_gm_fraction_uses_physical_radius():
    rb = np.zeros((11, 11, 11), int)
    ss = SimpleNamespace(ribbon=rb, aseg=rb.copy(), tkr_to_vox=np.diag([0.5, 0.5, 0.5, 1.0]), lut={})
    rb[7, 5, 5] = 3                                     # 4 mm away on a 2 mm grid
    assert mapping.tissue_class(ss, np.array([[10.0, 10.0, 10.0]]))["gm_fraction_2mm"].iloc[0] == 0
    rb[6, 5, 5] = 3                                     # 2 mm away: inside
    got = mapping.tissue_class(ss, np.array([[10.0, 10.0, 10.0]]))["gm_fraction_2mm"].iloc[0]
    assert got == pytest.approx(1 / 7)                  # centre + 6 face neighbours at exactly 2 mm


# F11 ---------------------------------------------------------------------------------------------------------
def test_f11_malformed_stats_rejected(tmp_path):
    p = tmp_path / "bad.stats"
    p.write_text("# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd\ninsula 10 20 30 corrupt 0.2\n")
    with pytest.raises(ValueError, match="non-numeric"):
        fsio.parse_stats(p)
    p.write_text("# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd\n"
                 "insula 10 20 30 2.5 0.2\ninsula 10 20 30 2.6 0.2\n")
    with pytest.raises(ValueError, match="duplicate"):
        fsio.validate_aparc_stats(fsio.parse_stats(p))
    p.write_text("# ColHeaders StructName NumVert SurfArea\ninsula 10 20\n")
    with pytest.raises(ValueError, match="missing required"):
        fsio.validate_aparc_stats(fsio.parse_stats(p))


# F12 ---------------------------------------------------------------------------------------------------------
def test_f12_no_fallback_to_other_space_sidecar(tmp_path):
    p = tmp_path / "sub-SYNTH_space-ScanRAS_electrodes.tsv"
    p.write_text("name\tx\ty\tz\nA1\t1\t2\t3\n")
    (tmp_path / "sub-SYNTH_space-fsnative_coordsystem.json").write_text(
        json.dumps({"iEEGCoordinateSystem": "fsnative", "iEEGCoordinateUnits": "mm"}))
    with pytest.raises(coordinates.UnsupportedTransform):
        importers.load_contacts(p, "bids_electrodes_tsv")
    (tmp_path / "sub-SYNTH_space-ScanRAS_coordsystem.json").write_text(
        json.dumps({"iEEGCoordinateSystem": "fsnative", "iEEGCoordinateUnits": "mm"}))
    with pytest.raises(coordinates.UnsupportedTransform, match="contradictory"):
        importers.load_contacts(p, "bids_electrodes_tsv")


# F13 ---------------------------------------------------------------------------------------------------------
def test_f13_truncated_component_not_adequate():
    P, F = synthetic.flat_mesh(4, 0.1)
    mg = geodesic.MeshGraph.build(P, F)
    out = geodesic.sample_disc(mg, 5, np.full(len(P), 2.0), np.ones(len(P), bool),
                               {"radius_mm": 5.0, "min_valid_vertices": 10, "min_valid_fraction": 0.5})
    assert not out["coverage_ok"] and out["disc_component_exhausted"] and not out["disc_reaches_radius"]
    assert "area" in out["coverage_failures"]


def test_f13_full_disc_still_adequate():
    P, F = synthetic.flat_mesh(41, 1.0)
    a = int(np.argmin(np.linalg.norm(P, axis=1)))
    out = geodesic.sample_disc(geodesic.MeshGraph.build(P, F, 1.06), a, np.full(len(P), 2.0),
                               np.ones(len(P), bool), {"radius_mm": 5.0})
    assert out["coverage_ok"], out["coverage_failures"]


# F15 ---------------------------------------------------------------------------------------------------------
def test_f15_strict_vector_parsing(tmp_path):
    assert importers.parse_vector3("[1e-3 2 3]") == [0.001, 2.0, 3.0]
    for bad in ("[1 2]", "[1 2 3 4]", "[1 2 x]", "[nan 1 2]"):
        with pytest.raises(ValueError):
            importers.parse_vector3(bad)


# F16 ---------------------------------------------------------------------------------------------------------
def test_f16_output_paths_confined(cfg, tmp_path):
    for parts in (("../escape", "x"), ("/abs",), ("a/b",), ("..",)):
        with pytest.raises(config.UnsafeOutputPath):
            config.output_dir(cfg, *parts, create=False)
    c = copy.deepcopy(cfg)
    c["project"]["output_dir"] = str(Path(cfg["freesurfer"]["subjects_dirs"][0]["path"]) / "SYNTH01" / "out")
    with pytest.raises(config.UnsafeOutputPath, match="overlaps"):
        config.output_dir(c, "x", create=False)


def test_viewer_matches_the_app_theme_and_exports_on_white(cfg, figctx):
    import re
    m, spec = figctx
    light = visualization.live_viewer_html(spec, None)
    dark = visualization.live_viewer_html(spec, None, theme="dark")
    for html in (light, dark):
        body = html.split("</script>", 1)[1]
        assert not re.search(r"__[A-Z]+__", html.split("<script>", 1)[0] + body), "unfilled placeholder"
    paper = lambda html, c: re.search(r'"paper_bgcolor":\s*"' + c + '"', html)
    assert "background:#141415" in dark and "color-scheme:dark" in dark and paper(dark, "#141415")
    assert "background:#ffffff" in light and paper(light, "#ffffff")
    assert paper(dark, "white")                               # Save PNG switches to white paper before exporting
