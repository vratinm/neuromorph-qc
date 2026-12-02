"""Vertex-wise change statistics and maps (analysis V). All data are SYNTHETIC."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from urneuro import longitudinal_figures as lf
from urneuro import longitudinal_stats as ls
from urneuro import synthetic


def _maps(n=10, nv=400, effect=-0.05, region=slice(0, 60), seed=0, groups=None, group_effect=0.0):
    rng = np.random.default_rng(seed)
    out, masks = {}, {}
    for h in ("lh", "rh"):
        out[h] = {}
        for i in range(n):
            s = f"s{i}"
            x = rng.normal(0, 0.02, nv)
            x[region] += effect
            if groups and groups[s] == "user":
                x[region] += group_effect
            out[h][s] = x
        m = np.ones(nv, bool)
        m[-40:] = False                                   # "medial wall": not cortex
        masks[h] = m
    return out, masks


def test_one_sample_matches_scipy_and_respects_mask():
    maps, masks = _maps()
    vs = ls.vertex_change_stats(maps, masks)
    X = np.vstack([maps["lh"][f"s{i}"] for i in range(10)])
    ref = stats.ttest_1samp(X[:, :360], 0)
    assert np.allclose(vs.t["lh"][:360], ref.statistic) and np.allclose(vs.p["lh"][:360], ref.pvalue)
    assert np.isnan(vs.t["lh"][360:]).all() and not vs.significant["lh"][360:].any()
    assert vs.n == 10 and vs.n_tested == 720


def test_fdr_is_pooled_across_both_hemispheres():
    maps, masks = _maps()
    vs = ls.vertex_change_stats(maps, masks)
    allp = np.concatenate([vs.p["lh"][masks["lh"]], vs.p["rh"][masks["rh"]]])
    adj = ls.adjust_pvalues(allp, "bh")
    assert np.allclose(np.concatenate([vs.p_adjusted["lh"][masks["lh"]], vs.p_adjusted["rh"][masks["rh"]]]), adj)


def test_planted_effect_found_and_noise_stays_clean():
    maps, masks = _maps(effect=-0.05)
    vs = ls.vertex_change_stats(maps, masks)
    for h in ("lh", "rh"):
        assert vs.significant[h][:60].mean() > 0.95            # the planted region is found
        assert vs.significant[h][60:360].mean() < 0.05         # elsewhere almost nothing
        assert (vs.t[h][:60] < 0).all()
    null = ls.vertex_change_stats(*_maps(effect=0.0, seed=3))
    assert null.n_significant <= 5                             # FDR q = 0.05 on pure noise


def test_two_group_matches_welch_and_finds_group_effect():
    groups = {f"s{i}": ("user" if i % 2 else "control") for i in range(12)}
    maps, masks = _maps(n=12, effect=-0.02, groups=groups, group_effect=-0.06, seed=4)
    vs = ls.vertex_change_stats(maps, masks, groups=groups)
    assert (vs.comparison, vs.reference) == ("user", "control") and vs.n_groups == {"user": 6, "control": 6}
    X = np.vstack([maps["rh"][f"s{i}"] for i in range(12)])
    u, c = X[[i for i in range(12) if i % 2]], X[[i for i in range(12) if not i % 2]]
    ref = stats.ttest_ind(u[:, :360], c[:, :360], equal_var=False)
    assert np.allclose(vs.t["rh"][:360], ref.statistic) and np.allclose(vs.p["rh"][:360], ref.pvalue)
    assert vs.significant["rh"][:60].mean() > 0.8
    g = {h: synthetic.hemisphere_geometry(h, 2) for h in ("lh", "rh")}
    nv = {h: len(g[h]["pial"]) for h in g}
    rng = np.random.default_rng(2)
    gm = {h: {s: rng.normal(0, 0.02, nv[h]) for s in groups} for h in g}
    vg = ls.vertex_change_stats(gm, {h: np.ones(nv[h], bool) for h in g}, groups=groups)
    b = lf.vertex_map_figure(vg, {h: (g[h]["pial"], g[h]["faces"]) for h in g},
                             {h: np.zeros(nv[h]) for h in g}, synthetic=True)
    titles = [a.get_title() for a in b.fig.axes if a.get_title()]
    assert "Faster thinning in the user group than the control group\nevidence strength (t)" in titles
    assert "Slower thinning in the user group than the control group\nevidence strength (t)" in titles
    assert not any(t.startswith("Thinning over time") for t in titles)


def test_uncorrected_threshold_uses_raw_p():
    maps, masks = _maps(effect=0.0, seed=7)
    vs = ls.vertex_change_stats(maps, masks, threshold="uncorrected", q=0.05)
    assert vs.significant["lh"].sum() == int((vs.p["lh"][masks["lh"]] < 0.05).sum())


def test_fsaverage_maps_load_and_annualize(tmp_path):
    thick = pd.DataFrame({"subject": ["A", "A"], "base": ["A_base", "A_base"]})
    change = pd.DataFrame({"subject": ["A"], "baseline_tp": ["A_BL"], "followup_tp": ["A_FU"], "interval_years": [2.0]})
    for tp, v in (("A_BL", 2.5), ("A_FU", 2.3)):
        img = nib.MGHImage(np.full((50, 1, 1), v, np.float32), np.eye(4))
        nib.save(img, str(tmp_path / f"{tp}.long.A_base.lh.thickness.fwhm10.fsaverage6.mgh"))
    m = ls.fsaverage_change_maps(change, thick, str(tmp_path), "lh")
    assert m["_missing"] == [] and np.allclose(m["A"], -0.1)
    assert ls.fsaverage_change_maps(change, thick, str(tmp_path), "rh")["_missing"] == ["A"]


def test_vertex_figure_renders_grey_when_nothing_passes(tmp_path):
    g = {h: synthetic.hemisphere_geometry(h, 3) for h in ("lh", "rh")}
    surfaces = {h: (g[h]["pial"], g[h]["faces"]) for h in g}
    nv = {h: len(g[h]["pial"]) for h in g}
    rng = np.random.default_rng(1)
    maps = {h: {f"s{i}": rng.normal(0, 0.02, nv[h]) for i in range(8)} for h in g}
    masks = {h: np.ones(nv[h], bool) for h in g}
    for h in g:                                                    # plant thinning on one patch
        for s in maps[h]:
            maps[h][s][: nv[h] // 6] -= 0.05
    vs = ls.vertex_change_stats(maps, masks)
    sulc = {h: rng.normal(0, 1, nv[h]) for h in g}
    b = lf.vertex_map_figure(vs, surfaces, sulc, synthetic=True, settings={"unit_noun": "subject"})
    text = " ".join(t.get_text() for t in b.fig.texts)
    assert "vertices coloured" in text and "SYNTHETIC" in text and len(b.data) == sum(nv.values())
    assert {p.name for p in lf.export(b, tmp_path)} >= {"vertex_map_one_sample.png"}
    null = ls.vertex_change_stats({h: {s: rng.normal(0, 0.02, nv[h]) for s in maps[h]} for h in g}, masks)
    b0 = lf.vertex_map_figure(null, surfaces, sulc, synthetic=True)
    if null.n_significant == 0:
        assert "the map is all grey" in " ".join(t.get_text() for t in b0.fig.texts)


def test_within_group_is_one_sample_on_that_group_only(tmp_path):
    groups = {f"s{i}": ("user" if i % 2 else "control") for i in range(12)}
    maps, masks = _maps(n=12, effect=0.0, groups=groups, group_effect=-0.06, seed=9)
    vu = ls.vertex_change_stats(maps, masks, groups=groups, within="user")
    vc = ls.vertex_change_stats(maps, masks, groups=groups, within="control")
    assert vu.kind == "one_sample" and vu.within == "user" and vu.n == 6 and vc.n == 6
    X = np.vstack([maps["lh"][s] for s in sorted(groups) if groups[s] == "user"])
    ref = stats.ttest_1samp(X[:, :360], 0)
    assert np.allclose(vu.t["lh"][:360], ref.statistic) and np.allclose(vu.p["lh"][:360], ref.pvalue)
    assert vu.significant["lh"][:60].mean() > 0.8 and vc.significant["lh"][:60].mean() < 0.2   # only users changed
    g = {h: synthetic.hemisphere_geometry(h, 2) for h in ("lh", "rh")}
    nv = {h: len(g[h]["pial"]) for h in g}
    rng = np.random.default_rng(3)
    gm = {h: {s: rng.normal(0, 0.02, nv[h]) for s in groups} for h in g}
    v = ls.vertex_change_stats(gm, {h: np.ones(nv[h], bool) for h in g}, groups=groups, within="user")
    b = lf.vertex_map_figure(v, {h: (g[h]["pial"], g[h]["faces"]) for h in g}, {h: np.zeros(nv[h]) for h in g},
                             synthetic=True)
    titles = [a.get_title() for a in b.fig.axes if a.get_title()]
    assert "Thinning over time in the user group\nevidence strength (t)" in titles
    assert "user group only" in " ".join(t.get_text() for t in b.fig.texts)
    assert b.name == "vertex_map_within_user" and b.settings["within_group"] == "user"
    with pytest.raises(ValueError):
        ls.vertex_change_stats(maps, masks, within="user")                       # needs groups
    with pytest.raises(ValueError):
        ls.vertex_change_stats(maps, masks, groups={"s0": "x", "s1": "y"}, within="x")   # too few
