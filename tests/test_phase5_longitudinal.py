"""Phase 5: longitudinal inventory, commands, QC, change computation."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

from neuromorph_qc import discovery, longitudinal, synthetic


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
