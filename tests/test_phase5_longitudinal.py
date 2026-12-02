"""Phase 5: longitudinal inventory, commands, QC, change computation."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

from urneuro import discovery, longitudinal, synthetic


@pytest.fixture()
def lcfg(cfg, tmp_path):
    sd = tmp_path / "long"
    block = synthetic.write_longitudinal_demo(sd)
    cfg["subjects"] = {"SYNTHL": block}
    return cfg, sd


def test_plan_and_no_commands_when_complete(lcfg):
    cfg, sd = lcfg
    p = longitudinal.plan(cfg, "SYNTHL")
    assert p["base_status"] == "Complete" and all(t["long_status"] == "Complete" for t in p["timepoints"])
    assert longitudinal.commands(cfg, "SYNTHL") == []


def test_commands_follow_freesurfer_stream(lcfg):
    cfg, sd = lcfg
    shutil.rmtree(sd / "SYNTHL_tp2.long.SYNTHL_base")
    shutil.rmtree(sd / "SYNTHL_base")
    cmds = longitudinal.commands(cfg, "SYNTHL")
    assert cmds[0][:3] == ["recon-all", "-base", "SYNTHL_base"] and cmds[0].count("-tp") == 2
    assert ["recon-all", "-long", "SYNTHL_tp1", "SYNTHL_base", "-all"] in cmds
    assert ["recon-all", "-long", "SYNTHL_tp2", "SYNTHL_base", "-all"] in cmds
    with pytest.raises(PermissionError):
        longitudinal.launch(cfg, "SYNTHL")                     # never runs without explicit approval


def test_change_and_annualized(lcfg):
    cfg, _ = lcfg
    res = longitudinal.run_subject(cfg, "SYNTHL")
    assert res["blocking"].empty
    ch = res["change"]
    yrs = (pd.Timestamp("2021-07-15") - pd.Timestamp("2020-01-15")).days / 365.25
    r = ch[(ch.region == "precentral") & (ch.hemisphere == "lh")].iloc[0]
    assert r["absolute_change_mm"] == pytest.approx(-0.045, abs=1.5e-3)          # stats rounded to 3 decimals
    assert r["annualized_change_mm_per_year"] == pytest.approx(r["absolute_change_mm"] / yrs)
    assert r["percent_change"] == pytest.approx(100 * r["absolute_change_mm"] / r["baseline_mm"])
    assert (ch["stream"] == "longitudinal").all()


def test_irregular_intervals_slope(cfg, tmp_path):
    sd = tmp_path / "l3"
    block = synthetic.write_longitudinal_demo(sd, dates=("2020-01-01", "2020-04-01", "2022-01-01"),
                                              offsets=(0.0, -0.01, -0.08))
    cfg["subjects"] = {"SYNTHL": block}
    res = longitudinal.run_subject(cfg, "SYNTHL")
    r = res["change"].query("region == 'insula' and hemisphere == 'rh'").iloc[0]
    assert r["n_timepoints"] == 3 and np.isfinite(r["ols_slope_mm_per_year"])
    assert r["ols_slope_mm_per_year"] < 0


def test_missing_session_and_incompatible_streams_block_change(lcfg):
    cfg, sd = lcfg
    shutil.rmtree(sd / "SYNTHL_tp2.long.SYNTHL_base")
    res = longitudinal.run_subject(cfg, "SYNTHL")
    assert "long_complete:SYNTHL_tp2" in res["blocking"]["check"].tolist()
    assert res["change"].empty
    th = longitudinal.thickness_table(cfg, "SYNTHL", "cross-sectional")
    mixed = pd.concat([th.assign(stream="cross-sectional"), th.assign(stream="longitudinal")])
    with pytest.raises(ValueError, match="incompatible"):
        longitudinal.change_table(mixed)


def test_bad_dates_and_short_interval(lcfg):
    cfg, _ = lcfg
    cfg["subjects"]["SYNTHL"]["timepoints"][1]["acquisition_date"] = "2020-01-20"
    q = longitudinal.qc(cfg, "SYNTHL").set_index("check")
    assert not q.loc["scan_interval_valid", "passed"] and q.loc["scan_interval_valid", "severity"] == "warning"
    cfg["subjects"]["SYNTHL"]["timepoints"][1]["acquisition_date"] = "unknown"
    q = longitudinal.qc(cfg, "SYNTHL").set_index("check")
    assert not q.loc["acquisition_dates_valid", "passed"]


def test_inventory_marks_single_session_ineligible(cfg):
    recs = discovery.discover(cfg)
    inv = longitudinal.inventory(cfg, recs)
    assert not inv.set_index("subject").loc["SYNTH01", "eligible"]


# ------------------------------------------------------------------------- acquisition_settings_match

_REAL_FORMAT_BLOCK = """ mri_info /data/fs/SUBJ_BL/mri/rawavg.mgz

rawavg.mgz ========================================
Volume information for /data/fs/SUBJ_BL/mri/rawavg.mgz
          type: MGH
    dimensions: 256 x 182 x 256
   voxel sizes: 0.880000, 1.200000, 0.880000
          type: FLOAT (3)
            TR: 0.00 msec, TE: 0.00 msec, TI: 0.00 msec, flip angle: 0.00 degrees
talairach xfm :
Orientation   : LAS
Primary Slice Direction: axial

Volume information for /data/fs/SUBJ_BL/mri/orig.mgz
    dimensions: 256 x 256 x 256
   voxel sizes: 1.000000, 1.000000, 1.000000
Orientation   : LIA
"""


def _set_input(sd, tp, vox, ori, dims=(256, 256, 256)):
    log = sd / tp / "scripts" / "recon-all.log"
    log.write_text(f"Volume information for /x/{tp}/mri/rawavg.mgz\n"
                   f"    dimensions: {' x '.join(map(str, dims))}\n"
                   f"   voxel sizes: {', '.join(f'{v:.6f}' for v in vox)}\n"
                   f"Orientation   : {ori}\n")


def _acq(cfg):
    q = longitudinal.run_subject(cfg, "SYNTHL")
    return q, q["qc"].set_index("check").loc["acquisition_settings_match"]


def test_parse_input_geometry_from_real_log_format(tmp_path):
    from urneuro import freesurfer_io as fsio
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "recon-all.log").write_text(_REAL_FORMAT_BLOCK)
    g = fsio.recon_input_geometry(tmp_path)                     # the rawavg block, not the conformed orig.mgz
    assert g.dims == (256, 182, 256) and g.voxel_mm == (0.88, 1.2, 0.88) and g.orientation == "LAS"
    assert g.voxel_by_axis() == {"LR": 0.88, "AP": 1.2, "IS": 0.88}
    assert fsio.recon_input_geometry(tmp_path / "nowhere") is None


def test_synthetic_demo_scans_match(lcfg):
    cfg, _ = lcfg
    _, r = _acq(cfg)
    assert r["passed"] and "same voxel size" in r["detail"]


def test_different_resolution_warns_but_does_not_block(lcfg):
    cfg, sd = lcfg
    _set_input(sd, "SYNTHL_tp1", (0.88, 1.2, 0.88), "LAS", (256, 182, 256))   # the ds000174 baseline protocol
    _set_input(sd, "SYNTHL_tp2", (1.0, 1.0, 1.0), "PIR", (256, 256, 170))      # its 1 mm follow-up protocol
    res, r = _acq(cfg)
    assert not r["passed"] and r["severity"] == "warning"
    assert "LR" in r["detail"] and "AP" in r["detail"] and "IS" in r["detail"]
    assert res["blocking"].empty and len(res["change"])              # still computed, but flagged


def test_same_resolution_stored_in_other_order_passes(lcfg):
    cfg, sd = lcfg
    _set_input(sd, "SYNTHL_tp1", (0.88, 1.2, 0.88), "LAS")
    _set_input(sd, "SYNTHL_tp2", (1.2, 0.88, 0.88), "ALS")      # same anatomical voxel, axes stored differently
    _, r = _acq(cfg)
    assert r["passed"]


def test_different_slice_direction_warns(lcfg):
    cfg, sd = lcfg
    _set_input(sd, "SYNTHL_tp1", (0.88, 1.2, 0.88), "LAS")      # thick axis anterior-posterior
    _set_input(sd, "SYNTHL_tp2", (0.88, 0.88, 1.2), "LAS")      # thick axis inferior-superior
    _, r = _acq(cfg)
    assert not r["passed"] and "AP, IS" in r["detail"]


def test_within_tolerance_passes_and_tolerance_is_configurable(lcfg):
    cfg, sd = lcfg
    _set_input(sd, "SYNTHL_tp1", (1.0, 1.0, 1.0), "LIA")
    _set_input(sd, "SYNTHL_tp2", (1.02, 1.0, 1.0), "LIA")
    assert _acq(cfg)[1]["passed"]
    cfg.setdefault("longitudinal", {})["voxel_size_tolerance_mm"] = 0.01
    assert not _acq(cfg)[1]["passed"]


def test_missing_scan_settings_cannot_verify(lcfg):
    cfg, sd = lcfg
    (sd / "SYNTHL_tp2" / "scripts" / "recon-all.log").write_text("no mri_info here\n")
    res, r = _acq(cfg)
    assert not r["passed"] and r["severity"] == "warning" and "cannot check" in r["detail"]
    assert res["blocking"].empty
