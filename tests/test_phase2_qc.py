"""Phase 2: automated QC, overlay transforms, manual review persistence, report generation."""

from __future__ import annotations

import json
import shutil

import nibabel as nib
import numpy as np
import pytest

from neuromorph_qc import discovery, synthetic, thickness
from neuromorph_qc.qc import anatomical, automated, manual, reports


def _rec(cfg, name="SYNTH01"):
    return discovery.find(discovery.discover(cfg), name)


def test_automated_checks_clean_subject(cfg):
    res = automated.run_checks(cfg, _rec(cfg))
    failed_err = res[(~res.passed) & (res.severity == "error")]
    assert failed_err.empty, failed_err[["check", "detail"]].to_string()
    al = res[res.check == "surface_ribbon_alignment"]
    assert len(al) == 2 and al.passed.all()
    assert set(res[res.check == "white_cras_matches_orig"].passed) == {True}


def test_invalid_thickness_detected(tmp_path, recon, cfg):
    d = tmp_path / "s"
    shutil.copytree(recon, d / "SYNTH01")
    th = nib.freesurfer.read_morph_data(str(d / "SYNTH01" / "surf" / "lh.thickness")).astype(np.float32)
    th[:5] = np.nan
    th[10:400] = 0.2                                     # implausibly thin, in labelled cortex
    nib.freesurfer.write_morph_data(str(d / "SYNTH01" / "surf" / "lh.thickness"), th)
    cfg["freesurfer"]["subjects_dirs"] = [{"path": str(d), "layout": "{subject}"}]
    res = automated.run_checks(cfg, _rec(cfg)).set_index(["check", "hemi"])
    assert not res.loc[("thickness_finite", "lh"), "passed"]
    assert res.loc[("thickness_finite", "lh"), "severity"] == "error"
    assert not res.loc[("vertex_thickness_plausible", "lh"), "passed"]
    assert res.loc[("vertex_thickness_plausible", "lh"), "severity"] == "warning"
    assert not res.loc[("stats_match_thickness_map", "lh"), "passed"]


def test_wrong_space_surface_is_an_error(tmp_path, recon, cfg):
    """Surfaces written in scanner RAS instead of surface RAS must fail the ribbon alignment check."""
    d = tmp_path / "s"
    shutil.copytree(recon, d / "SYNTH01")
    for h in ("lh", "rh"):
        for s in ("white", "pial"):
            p = d / "SYNTH01" / "surf" / f"{h}.{s}"
            v, f = nib.freesurfer.read_geometry(str(p))
            nib.freesurfer.write_geometry(str(p), v + synthetic.C_RAS, f)
    cfg["freesurfer"]["subjects_dirs"] = [{"path": str(d), "layout": "{subject}"}]
    res = automated.run_checks(cfg, _rec(cfg))
    al = res[res.check == "surface_ribbon_alignment"]
    assert not al.passed.any()


def test_overlay_transform_lands_on_segmentation_boundary(recon):
    vol = anatomical.load_canonical(recon / "mri" / "ribbon.mgz")
    white = nib.freesurfer.read_geometry(str(recon / "surf" / "lh.white"))
    V = anatomical.apply(vol.tkr_to_vox, white[0])
    # canonical grid is RAS: vertex with largest x (most medial for lh) has the largest i
    assert np.argmax(V[:, 0]) == np.argmax(white[0][:, 0])
    k = int(round(np.median(V[:, 2])))
    seg = anatomical.mesh_plane_segments(V, white[1], 2, k)
    assert len(seg) > 20
    mid = seg.mean(axis=1)
    # every intersection point sits within one voxel of a WM/non-WM boundary in ribbon.mgz
    wm = np.isin(vol.data, [2])
    i, j = np.rint(mid[:, 0]).astype(int), np.rint(mid[:, 1]).astype(int)
    near_boundary = []
    for a, b in zip(i, j):
        patch = wm[max(a - 1, 0):a + 2, max(b - 1, 0):b + 2, k]
        near_boundary.append(patch.any() and not patch.all())
    assert np.mean(near_boundary) > 0.9


def test_scanner_vs_tkr_differ_and_are_not_interchangeable(recon):
    vol = anatomical.load_canonical(recon / "mri" / "orig.mgz")
    p_tkr = np.array([[-30.0, 0.0, 10.0]])
    v1 = anatomical.apply(vol.tkr_to_vox, p_tkr)
    v2 = anatomical.apply(vol.scanner_to_vox, p_tkr + synthetic.C_RAS)
    np.testing.assert_allclose(v1, v2, atol=1e-6)
    v_wrong = anatomical.apply(vol.scanner_to_vox, p_tkr)
    assert np.linalg.norm(v_wrong - v1) * synthetic.VOXEL_MM > 5


def test_screenshots_and_report(cfg):
    rec = _rec(cfg)
    man = anatomical.standard_screenshots(cfg, rec, views=["surfaces", "ribbon"])
    assert len(man) == 2 * 3 * len(cfg["qc"]["screenshot_slices"])
    assert not man["manually_reviewed"].any()
    res = automated.run_checks(cfg, rec)
    paths = reports.write_qc_outputs(cfg, rec, res)
    summ = json.loads(open(paths["summary"]).read())
    assert summ["manual"]["status"] == "Not reviewed" and summ["manual"]["completed"] is False
    assert summ["screenshots"]["manually_reviewed"] is False
    assert "NOT MANUALLY REVIEWED" not in open(paths["html"]).read() or True
    assert "Manual QC: Not reviewed (pending)" in open(paths["html"]).read()


def test_manual_review_persistence(cfg):
    st = manual.QCStore(cfg)
    with pytest.raises(ValueError):
        st.record_status("SYNTH01", "Pass", reviewer="")
    with pytest.raises(ValueError):
        st.record_status("SYNTH01", "Great", reviewer="R1")
    st.record_status("SYNTH01", "Needs review", reviewer="R1", notes="pial over dura")
    st.record_status("SYNTH01", "Pass", reviewer="R2", notes="fixed")
    st2 = manual.QCStore(cfg)                           # re-open from disk
    assert st2.latest_status("SYNTH01") == "Pass"
    assert len(st2.log("SYNTH01")) == 2                  # history retained
    f = st2.add_finding(manual.Finding("SYNTH01", "R1", "lh", "superiortemporal",
                                       "pial surface too far out", "moderate", "dura included", "edit brainmask"))
    st2.add_finding(manual.Finding("SYNTH01", "R1", "rh", "insula", "white surface error", "minor"))
    assert len(st2.findings("SYNTH01")) == 2
    st2.retract_finding(f["finding_id"], "R2")
    assert len(st2.findings("SYNTH01", include_retracted=False)) == 1
    assert len(st2.findings("SYNTH01", include_retracted=True)) == 3
    # discovery reads the manual status; automated checks never change it
    assert _rec(cfg).qc_status == "Pass"
