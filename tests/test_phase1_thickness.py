"""Phase 1: discovery, FreeSurfer parsing, regional/vertex thickness, asymmetry, exports."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

from neuromorph_qc import asymmetry, discovery, exports, freesurfer_io as fsio, synthetic, thickness


# ----------------------------------------------------------------------------------- stats parsing

def test_parse_stats_native_values_and_private_fields(recon):
    st = fsio.parse_stats(recon / "stats" / "lh.aparc.stats")
    assert list(st.table.columns[:5]) == ["StructName", "NumVert", "SurfArea", "GrayVol", "ThickAvg"]
    assert "MeanThickness" in st.measures and st.measures["MeanThickness"]["units"] == "mm"
    assert "user" not in st.header and "hostname" not in st.header      # identifying fields dropped
    assert st.header["cvs_version"] == "SYNTHETIC-7.3.2"
    assert (st.table["ThickAvg"] > 0).all()


def test_parse_stats_rejects_malformed(tmp_path):
    p = tmp_path / "bad.stats"
    p.write_text("# ColHeaders StructName NumVert\nfoo 1 2 3\n")
    with pytest.raises(ValueError):
        fsio.parse_stats(p)
    p.write_text("no header\n")
    with pytest.raises(ValueError):
        fsio.parse_stats(p)


# ----------------------------------------------------------------------------------- vertex loading

def test_vertex_thickness_loading_matches_known_field(recon, cfg):
    hd = thickness.load_hemisphere(recon, "lh", cfg)
    g = synthetic.hemisphere_geometry("lh")
    assert hd.n_vertices == len(g["white"])
    np.testing.assert_allclose(hd.thickness, g["thickness"], atol=1e-5)
    # pial - white distance equals the thickness map (by construction)
    d = np.linalg.norm(hd.pial.vertices - hd.white.vertices, axis=1)
    np.testing.assert_allclose(d, hd.thickness, atol=1e-4)
    assert all(c["passed"] for c in hd.consistency)


def test_validity_codes_medial_wall_and_nonfinite(recon, cfg):
    hd = thickness.load_hemisphere(recon, "lh", cfg)
    names = hd.label_names()
    assert (hd.validity[names == "unknown"] != 0).all()
    assert hd.valid[names == "precentral"].all()
    th = hd.thickness.copy()
    th[0] = np.nan
    th[1] = 7.0
    th[2] = -1.0
    code = thickness.vertex_validity(th, hd.annot, cfg)
    assert code[0] == 1 and code[1] == 3 and code[2] == 2


def test_hemisphere_assignment_and_label_mapping(recon, cfg):
    hs = thickness.load_subject(recon, cfg)
    assert hs["lh"].white.vertices[:, 0].mean() < 0 < hs["rh"].white.vertices[:, 0].mean()
    g = synthetic.hemisphere_geometry("rh")
    expected = np.array(synthetic.REGIONS, dtype=object)[g["labels"]]
    assert (hs["rh"].label_names() == expected).all()


def test_inconsistent_vertex_count_is_an_error(tmp_path, recon, cfg):
    bad = tmp_path / "SYNTHBAD"
    shutil.copytree(recon, bad)
    th = fsio.read_morph(bad / "surf" / "lh.thickness")
    import nibabel as nib
    nib.freesurfer.write_morph_data(str(bad / "surf" / "lh.thickness"), th[:-5].astype(np.float32))
    with pytest.raises(thickness.ReconstructionError, match="thickness_vertex_count"):
        thickness.load_hemisphere(bad, "lh", cfg)


def test_missing_file_handling(tmp_path, recon, cfg):
    bad = tmp_path / "SYNTHMISS"
    shutil.copytree(recon, bad)
    (bad / "surf" / "rh.pial").unlink()
    with pytest.raises(thickness.ReconstructionError, match="missing"):
        thickness.load_hemisphere(bad, "rh", cfg)
    reg = thickness.regional_thickness("SYNTHMISS", bad, cfg)
    rh = reg[reg["hemisphere"] == "rh"]
    assert rh["processing_status"].str.contains("vertex data unavailable").all()
    assert rh["mean_thickness_mm"].notna().all()      # native stats still read


# ----------------------------------------------------------------------------------- regional

def test_regional_native_vs_computed(recon, cfg):
    reg = thickness.regional_thickness("SYNTH01", recon, cfg)
    assert set(reg["hemisphere"]) == {"lh", "rh"}
    assert (reg["measurement_source"] == "freesurfer_native").all()
    assert len(reg) == 2 * (len(synthetic.REGIONS) - 1)
    # native ThickAvg (like FreeSurfer 7.3.2) is the uniform vertex mean within the label
    np.testing.assert_allclose(reg["computed_mean_uniform_mm"], reg["mean_thickness_mm"], atol=6e-4)
    assert (reg["computed_vertex_count_minus_native"] == 0).all()
    # the area-weighted mean is a different statistic and is kept separately
    assert reg["computed_mean_area_weighted_mm"].notna().all()


def test_patient_summary_whole_cortex_area_weighted(recon, cfg):
    hs = thickness.load_subject(recon, cfg)
    reg = thickness.regional_thickness("SYNTH01", recon, cfg, hs)
    s = thickness.patient_summary("SYNTH01", recon, hs, reg)
    both = s[s["hemisphere"] == "both"].iloc[0]
    h = s[s["hemisphere"].isin(["lh", "rh"])]
    exp = (h["native_mean_thickness_mm"] * h["native_white_surface_area_mm2"]).sum() / h[
        "native_white_surface_area_mm2"].sum()
    assert both["native_mean_thickness_mm"] == pytest.approx(exp)


# ----------------------------------------------------------------------------------- asymmetry

def test_laterality_index_convention_and_edge_cases():
    assert asymmetry.laterality_index(3.0, 2.0)[0] == pytest.approx(0.2)
    assert asymmetry.laterality_index(2.0, 3.0)[0] == pytest.approx(-0.2)
    li, why = asymmetry.laterality_index(0.0, 0.0)
    assert np.isnan(li) and "zero" in why
    li, why = asymmetry.laterality_index(np.nan, 2.0)
    assert np.isnan(li) and "missing" in why


def test_asymmetry_table_missing_region():
    reg = pd.DataFrame({"subject": "S", "hemisphere": ["lh", "rh", "lh"], "region": ["a", "a", "b"],
                        "mean_thickness_mm": [2.4, 2.6, 2.0]})
    a = asymmetry.hemispheric_asymmetry(reg).set_index("region")
    assert a.loc["a", "laterality_index"] == pytest.approx(-0.2 / 5.0)
    assert a.loc["a", "percent_difference"] == pytest.approx(100 * -0.2 / 2.5)
    assert np.isnan(a.loc["b", "laterality_index"]) and a.loc["b", "undefined_reason"]


# ----------------------------------------------------------------------------------- discovery + exports

def test_discovery_statuses(tmp_path, synth_subjects_dir, cfg):
    base = tmp_path / "sd"
    base.mkdir()
    shutil.copytree(synth_subjects_dir / "SYNTH01", base / "SYNTH01")
    shutil.copytree(synth_subjects_dir / "SYNTH01", base / "SYNTH02")
    (base / "SYNTH02" / "stats" / "lh.aparc.stats").unlink()
    synthetic.write_subject(base, "SYNTH03", finished=False)
    shutil.copytree(synth_subjects_dir / "SYNTH01", base / "SYNTH04")
    (base / "SYNTH04" / "scripts" / "recon-all.error").write_text("x")
    shutil.copytree(synth_subjects_dir / "SYNTH01", base / "SYNTH05")
    (base / "SYNTH05" / "surf" / "rh.white").write_bytes(b"")
    (base / "SYNTH01" / "scripts" / "IsRunning.lh+rh").write_text("x")
    (base / "notasubject").mkdir()
    cfg["freesurfer"]["subjects_dirs"] = [{"path": str(base), "layout": "{subject}"}]
    recs = {r.subject: r for r in discovery.discover(cfg)}
    assert "notasubject" not in recs
    assert recs["SYNTH01"].recon_status == "Complete"
    assert any("IsRunning" in w for w in recs["SYNTH01"].recon_warnings)
    assert recs["SYNTH02"].recon_status == "Incomplete" and "stats/lh.aparc.stats" in recs["SYNTH02"].missing_files
    assert recs["SYNTH03"].recon_status == "Unknown"
    assert recs["SYNTH04"].recon_status == "Failed"
    assert recs["SYNTH05"].recon_status == "Unreadable"
    assert recs["SYNTH01"].recon_fs_version == "7.3.2"


def test_discovery_nested_layout_missing_recon(tmp_path, synth_subjects_dir, cfg):
    base = tmp_path / "raw"
    (base / "SYNTH01" / "rave-imaging").mkdir(parents=True)
    shutil.copytree(synth_subjects_dir / "SYNTH01", base / "SYNTH01" / "rave-imaging" / "fs")
    (base / "SYNTH09").mkdir()
    cfg["freesurfer"]["subjects_dirs"] = [{"path": str(base), "layout": "{subject}/rave-imaging/fs"}]
    recs = {r.subject: r for r in discovery.discover(cfg)}
    assert recs["SYNTH01"].recon_status == "Complete"
    assert recs["SYNTH09"].recon_status == "Missing"


def test_run_thickness_exports(recon, cfg):
    res = exports.run_thickness(cfg, "SYNTH01", recon)
    assert not res["errors"]
    for k in ("regional", "asymmetry", "summary", "vertex"):
        assert res["paths"][k]
    reg = pd.read_csv(res["paths"]["regional"])
    assert {"subject", "hemisphere", "region", "mean_thickness_mm", "thickness_sd_mm", "surface_area_mm2",
            "vertex_count", "processing_status", "source_file"} <= set(reg.columns)
    z = np.load(res["paths"]["vertex"])
    assert z["lh_thickness_mm"].shape == z["lh_vertex_index"].shape == z["lh_validity_code"].shape
    assert (z["lh_vertex_index"] == np.arange(len(z["lh_vertex_index"]))).all()
    import json
    side = json.loads(open(res["paths"]["regional"] + ".provenance.json").read())
    assert side["packages"]["nibabel"] and side["generated_at"]


def test_pial_t1_fallback_recorded_as_warning(tmp_path, recon, cfg):
    d = tmp_path / "SYNTHPIAL"
    shutil.copytree(recon, d)
    (d / "surf" / "lh.pial").rename(d / "surf" / "lh.pial.T1")
    hd = thickness.load_hemisphere(d, "lh", cfg)
    assert hd.files["pial"].endswith("lh.pial.T1")
    warn = [c for c in hd.consistency if c["check"] == "pial_file_canonical"]
    assert warn and not warn[0]["passed"] and warn[0]["severity"] == "warning"
    # ambiguous when a refined pial exists
    shutil.copy(d / "surf" / "lh.pial.T1", d / "surf" / "lh.pial.T2")
    with pytest.raises(thickness.ReconstructionError, match="ambiguous"):
        thickness.load_hemisphere(d, "lh", cfg)


def test_ct_session_not_counted_as_mri(tmp_path, synth_subjects_dir, cfg):
    base = tmp_path / "raw"
    anat = base / "SYNTH01" / "rave-imaging" / "inputs" / "anat"
    anat.mkdir(parents=True)
    shutil.copytree(synth_subjects_dir / "SYNTH01", base / "SYNTH01" / "rave-imaging" / "fs")
    (anat / "sub-SYNTH01_ses-preop_desc-preproc_T1w.nii.gz").write_bytes(b"")
    (anat / "sub-SYNTH01_ses-postop_desc-preproc_CT.nii.gz").write_bytes(b"")
    cfg["freesurfer"]["subjects_dirs"] = [{"path": str(base), "layout": "{subject}/rave-imaging/fs"}]
    rec = discovery.find(discovery.discover(cfg), "SYNTH01")
    assert [s["session"] for s in rec.sessions] == ["preop"]
    assert not rec.longitudinal_eligible
