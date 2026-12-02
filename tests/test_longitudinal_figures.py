"""Longitudinal figures: export contents, labelling of SYNTHETIC inputs, colour scales and plotted data.
All data are SYNTHETIC."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from urneuro import longitudinal_figures as lf
from urneuro import longitudinal_stats as ls
from urneuro import synthetic

warnings.filterwarnings("ignore", module="statsmodels")


@pytest.fixture(scope="module")
def data():
    c = synthetic.research_cohort(n_patients=8, seed=2)
    ch = ls.paired_change(c["thickness"])
    sf = ls.structure_function_table(ch, ls.aggregate_contacts(c["contacts"]))
    return c, ch, sf


def _texts(fig):
    return " ".join(t.get_text() for t in fig.texts)


def test_export_writes_all_formats_with_data_and_settings(data, tmp_path):
    from PIL import Image
    _, ch, _ = data
    b = lf.heatmap_change(ch, synthetic=True, settings={"measure": "annualized", "spike_threshold_per_min": 1.0})
    paths = lf.export(b, tmp_path)
    names = {p.name for p in paths}
    assert names == {"heatmap_change.svg", "heatmap_change.pdf", "heatmap_change.png", "heatmap_change_data.csv",
                     "heatmap_change_settings.json"}
    assert all(p.stat().st_size > 0 for p in paths)
    dpi = Image.open(tmp_path / "heatmap_change.png").info["dpi"]
    assert dpi[0] == pytest.approx(300, abs=1)
    meta = json.loads((tmp_path / "heatmap_change_settings.json").read_text())
    assert meta["settings"]["spike_threshold_per_min"] == 1.0 and meta["png_dpi"] == 300


def test_synthetic_watermark_and_label(data):
    _, ch, _ = data
    s = lf.change_distribution(ch, synthetic=True, label="EXPLORATORY")
    assert "SYNTHETIC DEMONSTRATION" in _texts(s.fig) and "EXPLORATORY analysis" in _texts(s.fig)
    r = lf.change_distribution(ch.assign(subject=ch["subject"].str.replace("SYNTH", "P")), synthetic=False,
                               label="PRESPECIFIED")
    assert "SYNTHETIC" not in _texts(r.fig) and "PRESPECIFIED analysis" in _texts(r.fig)


def test_heatmap_keeps_missing_cells_and_symmetric_scale(data):
    _, ch, _ = data
    holed = ch.drop(index=ch.index[0])                          # one patient-region not measured
    b = lf.heatmap_change(holed)
    assert b.data.drop(columns="subject").isna().sum().sum() == 1     # missing stays missing
    im = b.fig.axes[0].images[0]
    lo, hi = im.get_clim()
    assert lo == pytest.approx(-hi) and hi > 0


def test_region_values_to_vertices():
    labels = np.array([0, 1, 2, -1, 1])
    v = lf.region_values_to_vertices(labels, ["unknown", "a", "b"], {"a": 1.5, "b": -0.2})
    assert v[1] == 1.5 and v[4] == 1.5 and v[2] == -0.2
    assert np.isnan(v[0]) and np.isnan(v[3])                    # no value → NaN, never 0


def test_surface_maps_share_scales_and_use_the_same_views(data):
    c, ch, _ = data
    g = synthetic.hemisphere_geometry("lh", 2)
    sub = ch[ch["hemisphere"] == "lh"].groupby("region")
    base, fu = sub["baseline_mm"].mean().to_dict(), sub["followup_mm"].mean().to_dict()
    diff = sub["annualized_change_mm_per_year"].mean().to_dict()
    b = lf.surface_maps(g["pial"], g["faces"], g["labels"], synthetic.REGIONS, "lh", base, fu, diff, "icosphere", 8,
                        "interval", synthetic=True)
    lo, hi = b.settings["thickness_range"]
    assert lo <= min(min(base.values()), min(fu.values())) and hi >= max(max(base.values()), max(fu.values()))
    assert b.settings["colour_limit_change"] == pytest.approx(max(abs(v) for v in diff.values()))
    axes3d = [a for a in b.fig.axes if a.name == "3d"]
    assert len(axes3d) == 12
    views = [(a.elev, a.azim) for a in axes3d]
    assert views[:4] == views[4:8] == views[8:]                 # identical cameras in every row
    assert (b.data.columns.tolist() == ["region", "baseline", "follow-up", "difference"])


def test_stat_figures_build_from_results(data, tmp_path):
    c, ch, sf = data
    C = ls.change_vs_spikes(sf, synthetic=True)
    D = ls.category_contrasts(sf, synthetic=True)
    B = ls.trajectory_model(c["thickness"], "lh", "insula", synthetic=True)
    A = ls.regional_change(ch, synthetic=True, n_boot=0)
    R = ls.robustness(ch, c["contacts"], c["qc"], fit_table=lambda t: ls.change_vs_spikes(t)["within"])
    figs = [lf.change_vs_spikes_figure(C, synthetic=True), lf.category_figure(D, synthetic=True),
            lf.trajectories(B, synthetic=True), lf.forest_regional(A, synthetic=True),
            lf.robustness_figure(R, "robustness", "mm/year per spikes/min", synthetic=True)]
    for b in figs:
        assert "SYNTHETIC" in _texts(b.fig)
        assert len(lf.export(b, tmp_path)) == 5
    fr = figs[3].data
    assert len(fr) == ch.groupby(["hemisphere", "region"]).ngroups
    assert figs[0].settings["within"]["estimate"] == pytest.approx(C["within"].estimate)


def test_plotly_surface_uses_symmetric_diverging_scale(data):
    _, ch, _ = data
    g = synthetic.hemisphere_geometry("rh", 2)
    diff = ch[ch["hemisphere"] == "rh"].groupby("region")["annualized_change_mm_per_year"].mean().to_dict()
    fig = lf.surface_plotly(g["pial"], g["faces"], g["labels"], synthetic.REGIONS, diff, "rh", "medial")
    m = fig.data[0]
    assert m.cmin == pytest.approx(-m.cmax)


# ------------------------------------------------------- presentation settings (non-patient cohorts, caveats)

def _all_text(fig):
    return _texts(fig) + " " + " ".join(t.get_text() for ax in fig.axes for t in
                                        [ax.xaxis.label, ax.yaxis.label] + ax.get_yticklabels())


def test_default_wording_is_unchanged(data):
    _, ch, _ = data
    t = _all_text(lf.heatmap_change(ch, synthetic=True).fig)
    assert "patients" in t and "Caveat" not in t


def test_unit_noun_and_caveat_reach_every_regional_figure(data):
    c, ch, _ = data
    st = {"unit_noun": "subject", "caveat": "acquisition changed between visits"}
    res = ls.regional_change(ch, synthetic=True)
    traj = ls.trajectory_model(c["thickness"], "lh", ch["region"].iloc[0], synthetic=True)
    for b in (lf.heatmap_change(ch, synthetic=True, settings=st), lf.forest_regional(res, synthetic=True, settings=st),
              lf.change_distribution(ch, synthetic=True, settings=st), lf.trajectories(traj, synthetic=True, settings=st)):
        t = _all_text(b.fig)
        assert "patient" not in t.lower(), b.name
        assert "subject" in t and "Caveat: acquisition changed between visits" in t, b.name


def test_nominal_dates_are_labelled(data):
    c, ch, _ = data
    traj = ls.trajectory_model(c["thickness"], "lh", ch["region"].iloc[0], synthetic=True)
    assert "actual scan dates" in _all_text(lf.trajectories(traj, synthetic=True).fig)
    t = _all_text(lf.trajectories(traj, synthetic=True, settings={"dates_nominal": True}).fig)
    assert "NOMINAL" in t and "actual scan dates" not in t


def test_forest_top_n_keeps_largest_and_says_so(data):
    _, ch, _ = data
    res = ls.regional_change(ch, synthetic=True)
    full = ls.results_frame(res)
    full = full[np.isfinite(full["estimate"].astype(float))]
    b = lf.forest_regional(res, synthetic=True, top_n=5)
    assert len(b.data) == 5 and b.name == "forest_regional_top5"
    assert set(b.data["region"]) == set(full.loc[full["estimate"].abs().nlargest(5).index, "region"])
    assert f"Showing the 5 of {len(full)} regions" in _texts(b.fig)
    assert lf.forest_regional(res, synthetic=True).name == "forest_regional"


def test_groups_order_heatmap_rows_and_colour_trajectories(data):
    c, ch, _ = data
    subs = sorted(ch["subject"].unique())
    grp = {s: ("B" if i % 2 else "A") for i, s in enumerate(subs)}
    b = lf.heatmap_change(ch, synthetic=True, settings={"groups": grp})
    assert [grp[s] for s in b.data["subject"]] == sorted(grp[s] for s in subs)        # rows grouped
    traj = ls.trajectory_model(c["thickness"], "lh", ch["region"].iloc[0], synthetic=True)
    leg = lf.trajectories(traj, synthetic=True, settings={"groups": grp}).fig.axes[0].get_legend()
    labels = [t.get_text() for t in leg.get_texts()]
    assert any(l.startswith("A (n=") for l in labels) and any(l.startswith("B (n=") for l in labels)


def test_hemisphere_mean_title_is_readable():
    assert lf._region_title("lh.__hemisphere_mean__") == "left hemisphere mean thickness"
    assert lf._region_title("rh.insula") == "rh.insula"
