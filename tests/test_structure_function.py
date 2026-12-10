"""Structure–function analysis on SYNTHETIC data only (urneuro.structure_function.synthetic): known effects, a null
cohort, a deliberate region confound, input validation, feasibility, figures and the disc radius check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from urneuro import discovery
from urneuro import longitudinal_figures as lf
from urneuro import synthetic
from urneuro.electrodes import geodesic, pipeline
from urneuro.structure_function import figures as sff
from urneuro.structure_function import inputs, registry
from urneuro.structure_function import stats as sfs
from urneuro.structure_function import synthetic as sfsyn

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def effect_cohort():
    return sfsyn.sf_cohort(effect=-0.3, seed=0)


@pytest.fixture(scope="module")
def null_cohort():
    return sfsyn.sf_cohort(effect=0.0, seed=0)


@pytest.fixture(scope="module")
def effect_result(effect_cohort):
    c = effect_cohort
    return sfs.analyse(c["contacts"], c["counts"], radii=c["radii"], n_boot=500, seed=0, synthetic=True)


@pytest.fixture(scope="module")
def null_result(null_cohort):
    c = null_cohort
    return sfs.analyse(c["contacts"], c["counts"], n_boot=500, seed=0, synthetic=True)


# ------------------------------------------------------------------------------------------- the cohort

def test_cohort_is_labelled_synthetic_and_matches_the_real_contact_table(effect_cohort):
    c = effect_cohort
    ct = c["contacts"]
    assert list(ct.columns) == inputs.CONTACT_COLUMNS
    assert ct["synthetic"].all() and ct["subject"].str.startswith("SYNTH-SF").all()
    assert c["synthetic"] and c["label"] == sfsyn.SYNTHETIC_LABEL
    assert ct["subject"].nunique() == 8
    assert set(ct["clinical_class"]) <= set(inputs.CLASS_ORDER) and "not_labelled" in set(ct["clinical_class"])
    shafts = ct.groupby("subject")["shaft"].nunique()
    assert shafts.between(8, 10).all()
    # oblique shafts: several contacts of some shafts lie in the cortical ribbon and get a thickness value
    per_shaft = ct[ct["eligible"]].groupby(["subject", "shaft"]).size()
    assert (per_shaft >= 3).sum() >= 8
    # ineligible contacts have a reason and no thickness; eligible ones have a thickness and no reason
    assert (ct.loc[~ct["eligible"], "missingness"] != "").all()
    assert ct.loc[~ct["eligible"], "thickness_mm"].isna().all()
    assert ct.loc[ct["eligible"], "thickness_mm"].notna().all()
    assert set(c["counts"].columns) == {"subject", "contact_id", "start_h", "minutes", "n_spikes"}
    assert c["counts"].groupby(["subject", "contact_id"]).size().eq(12).all()


def test_cohort_is_deterministic():
    a, b = sfsyn.sf_cohort(n_patients=3, seed=5, radii=()), sfsyn.sf_cohort(n_patients=3, seed=5, radii=())
    pd.testing.assert_frame_equal(a["contacts"], b["contacts"])
    pd.testing.assert_frame_equal(a["counts"], b["counts"])


# ------------------------------------------------------------------------------------------- statistics

def test_effect_cohort_recovers_the_injected_sign(effect_result):
    p, m, g = effect_result["pooled"], effect_result["mixed"], effect_result["gee"]
    assert p["n_patients"] == 8 and p["r"] < 0 and p["ci_high"] < 0
    assert m["estimate"] < 0 and m["ci_high"] < 0
    assert g["rate_ratio"] < 1
    assert any("only 8 patients" in w for w in m["warnings"])   # few patients: said so


def test_null_cohort_pooled_interval_covers_zero(null_result):
    p = null_result["pooled"]
    assert p["ci_low"] < 0 < p["ci_high"]
    assert abs(p["r"]) < 0.25


def test_region_confound_shows_in_raw_thickness_not_in_region_relative(null_result):
    s = null_result["sensitivity"].set_index(["variant", "scale"])
    raw = s.loc[("thickness_mm", "raw")]
    rel = s.loc[("thickness_mm", "region-relative")]
    assert raw["r"] > 0.4 and raw["ci_low"] > 0          # thicker regions spike more: region alone looks like an effect
    assert rel["ci_low"] < 0 < rel["ci_high"]
    assert "thickness_mm|patient_only" in null_result["sensitivity"]["variant"].tolist()


def test_bootstrap_is_seeded_and_pooling_behaves():
    c = sfsyn.sf_cohort(n_patients=4, seed=3, radii=())
    d = sfs.prepare(c["contacts"], c["counts"])
    a, b = sfs.per_patient_r(d, 300, seed=1), sfs.per_patient_r(d, 300, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert (a["var_z"] >= 1 / (a["n_contacts"] - 3) - 1e-12).all()
    same = sfs.random_effects([0.2, 0.2, 0.2], [0.01, 0.02, 0.03])
    assert same["tau2"] == 0 and same["i2"] == 0 and same["estimate"] == pytest.approx(0.2)
    spread = sfs.random_effects([-0.5, 0.0, 0.6, 0.9], [0.01, 0.01, 0.01, 0.01])
    assert spread["tau2"] > 0 and spread["i2"] > 0.9


def test_statistics_table_and_leave_one_out(effect_result):
    t = effect_result["stats"]
    assert {"analysis", "estimate", "ci_low", "ci_high", "n_patients", "n_contacts", "warnings", "synthetic"} <= set(t)
    assert t["synthetic"].all()
    assert len(effect_result["loo"]) == 8
    assert (effect_result["loo"]["n_patients"] == 7).all()


# ---------------------------------------------------------------------------------- inputs and feasibility

def test_feasibility_statuses():
    f = registry.feasibility({"contacts": {"P1", "P2", "P3"}}).set_index("key")
    assert f.loc["thickness_vs_spikes", "status"] == "needs data"
    assert f.loc["methods_qc", "status"] == "ready" and f.loc["overview", "status"] == "ready"
    assert f.loc["temporal_dynamics", "status"] == "planned"
    f = registry.feasibility({"contacts": {"P1", "P2", "P3"}, "spike_counts": {"P1", "P2"}}).set_index("key")
    assert f.loc["thickness_vs_spikes", "status"] == "needs ≥3 patients"
    f = registry.feasibility({"contacts": {"P1", "P2", "P3"}, "spike_counts": {"P1", "P2", "P3"}}).set_index("key")
    assert f.loc["thickness_vs_spikes", "status"] == "ready" and f.loc["thickness_vs_spikes", "patients"] == 3
    assert registry.BY_KEY["methods_qc"].panels[-1].startswith("h")


def _tsv(path: Path, rows: list[dict]) -> Path:
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    return path


def test_spike_file_validation_errors(tmp_path):
    ok = {"contact_id": "A1", "start_h": 0, "minutes": 120, "n_spikes": 3}
    contacts = pd.DataFrame({"contact_id": ["A1", "A2"]})
    d = inputs.load_spike_counts(_tsv(tmp_path / "ok.tsv", [ok]), "SYNTH-X", contacts)
    assert d["subject"].eq("SYNTH-X").all()
    bad_col = _tsv(tmp_path / "c.tsv", [{k: v for k, v in ok.items() if k != "minutes"}])
    with pytest.raises(inputs.SpikeInputError, match="missing column"):
        inputs.load_spike_counts(bad_col, "S")
    for bad in ({**ok, "n_spikes": -1}, {**ok, "minutes": 0}, {**ok, "start_h": "x"}):
        with pytest.raises(inputs.SpikeInputError, match="row"):
            inputs.load_spike_counts(_tsv(tmp_path / "b.tsv", [bad]), "S")
    with pytest.raises(inputs.SpikeInputError, match="not in the electrode table"):
        inputs.load_spike_counts(_tsv(tmp_path / "u.tsv", [{**ok, "contact_id": "Z9"}]), "S", contacts)
    # through the configured pattern: a broken file is reported, a good one is read, a missing one is skipped
    _tsv(tmp_path / "S1.tsv", [ok])
    _tsv(tmp_path / "S2.tsv", [{**ok, "n_spikes": -4}])
    cfg = {"structure_function": {"spike_counts": str(tmp_path / "{subject}.tsv")}}
    counts, problems = inputs.spike_counts(cfg, ["S1", "S2", "S3"])
    assert set(counts["subject"]) == {"S1"} and len(problems) == 1 and problems[0].startswith("S2")


def test_spike_summary_keeps_silent_contacts_finite():
    c = pd.DataFrame({"subject": "S", "contact_id": ["A1", "A1", "A2"], "start_h": [0, 2, 0],
                      "minutes": [120.0, 100.0, 120.0], "n_spikes": [0, 0, 12]})
    s = inputs.spike_summary(c).set_index("contact_id")
    assert np.isfinite(s.loc["A1", "log10_rate"]) and s.loc["A1", "spike_rate_per_min"] == 0
    assert s.loc["A2", "minutes"] == 120


# ------------------------------------------------------------------------------------------------- figures

def test_figures_build_and_export_every_file(tmp_path, effect_cohort, effect_result):
    c = effect_cohort
    s0 = sorted(c["geometry"])[0]
    surf = {h: {"vertices": g["pial"], "faces": g["faces"], "thickness": g["thickness"], "valid": g["valid"]}
            for h, g in c["geometry"][s0].items()}
    one = c["contacts"]["subject"] == s0
    bundles = [sff.thickness_vs_spikes(effect_result, synthetic=True),
               sff.methods_qc(c["contacts"], radii=c["radii"], synthetic=True),
               sff.methods_qc(c["contacts"].iloc[0:0], synthetic=True),            # every panel's empty state
               sff.overview(c["contacts"][one], surf, c["counts"][c["counts"]["subject"] == s0], synthetic=True),
               sff.overview(c["contacts"][one], surf, None, synthetic=True)]       # before spike counts exist
    for i, b in enumerate(bundles):
        out = tmp_path / str(i)
        paths = sff.export(b, out)
        names = {p.name for p in paths}
        assert names == {f"{b.name}{s}" for s in (".svg", ".pdf", ".png", "_data.csv", "_settings.json",
                                                   "_statistics.csv")}
        assert all(p.exists() and p.stat().st_size > 0 for p in paths)
        meta = json.loads((out / f"{b.name}_settings.json").read_text())
        assert meta["png_dpi"] == 600 and meta["settings"]["synthetic"] is True
        lf.plt.close(b.fig)
    # anonymised by default: no subject IDs in the figure data, statistics or text
    b = bundles[0]
    assert not b.data.astype(str).apply(lambda col: col.str.contains("SYNTH-SF")).any().any()
    assert not b.stats["analysis"].str.contains("SYNTH-SF").any()
    assert any("SYNTHETIC" in t.get_text() for t in b.fig.texts)


def test_export_keeps_300_dpi_by_default(tmp_path):
    fig, ax = lf._new((2, 2))
    ax.plot([0, 1], [0, 1])
    lf.export(lf.FigureBundle("t", fig, pd.DataFrame({"x": [0]})), tmp_path)
    assert json.loads((tmp_path / "t_settings.json").read_text())["png_dpi"] == 300
    lf.export(lf.FigureBundle("u", fig, pd.DataFrame({"x": [0]})), tmp_path, png_dpi=600)
    assert json.loads((tmp_path / "u_settings.json").read_text())["png_dpi"] == 600
    lf.plt.close(fig)


# ------------------------------------------------------------------------------------- disc radius check

def test_disc_radius_table_on_a_synthetic_surface():
    g = sfsyn.patient_geometry("lh", np.random.default_rng(0), level=5)
    mg = geodesic.MeshGraph.build(g["midthickness"], g["faces"], 1.06)
    v = np.flatnonzero(g["valid"] & (g["unit"][:, 0] < -0.5))[:5]
    t = sfs.disc_radius_table(mg, g["thickness"], g["valid"], g["labels"], v, (3.0, 5.0, 10.0), sfsyn.GEODESIC)
    ref = [geodesic.sample_disc(mg, int(a), g["thickness"], g["valid"], sfsyn.GEODESIC)["local_thickness_mm"]
           for a in v]
    np.testing.assert_allclose(t["thickness_r5mm"], ref)
    assert t[["thickness_r3mm", "thickness_r10mm"]].notna().all().all()
    # a larger disc averages over more cortex: its values spread less
    assert t["thickness_r10mm"].std() <= t["thickness_r3mm"].std() + 1e-9


def test_radius_sensitivity_reproduces_the_mapped_thickness(cfg, tmp_path):
    p = synthetic.write_rave_electrodes(tmp_path / "SYNTH01" / "electrodes.csv")
    cfg["electrodes"]["sources"] = [{"format": "rave_electrodes_csv", "path": str(tmp_path / "{subject}" /
                                                                                 "electrodes.csv")}]
    assert p.exists()
    rec = discovery.find(discovery.discover(cfg), "SYNTH01")
    out = pipeline.run_subject(cfg, rec)
    t = sfs.radius_sensitivity(cfg, rec)
    m = out["mapping"].set_index("contact_id")
    el = m[m["eligible"]]
    assert len(t) == len(el) > 0
    t = t.set_index("contact_id")
    np.testing.assert_allclose(t.loc[el.index, "thickness_r5mm"], el["local_thickness_mm"])
    # the contact table uses surface RAS (the surfaces' own space)
    ct = inputs.contact_table(cfg, ["SYNTH01"]).set_index("contact_id")
    np.testing.assert_allclose(ct.loc[m.index, "x_mm"], m["x_native"])
    assert not ct["synthetic"].any()


# ---------------------------------------------------------------------------------------------- the page

def test_page_renders_the_synthetic_cohort():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()
    at.switch_page("pages/structure_function.py").run()
    assert not at.exception
    if at.radio(key="sf_source").value != "SYNTHETIC demonstration cohort":
        at.radio(key="sf_source").set_value("SYNTHETIC demonstration cohort").run()
        assert not at.exception
    assert any("SYNTHETIC" in w.value for w in at.warning)
