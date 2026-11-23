"""Phase 3: coordinate transforms, importers, surface mapping, geodesic sampling, missingness, geometry."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

from neuromorph_qc import discovery, synthetic
from neuromorph_qc.electrodes import coordinates, geodesic, geometry, importers, mapping, pipeline


# ----------------------------------------------------------------------------------- coordinates

def test_scanner_tkr_transform_and_inverse(recon):
    fr = coordinates.SubjectFrame.from_recon(recon, None, do_hash=False)
    np.testing.assert_allclose(fr.c_ras(), synthetic.C_RAS, atol=1e-6)
    t = fr.transform("scanner_ras", "fs_tkr_ras")
    p = np.array([[10.0, -20.0, 30.0]])
    np.testing.assert_allclose(t.apply(p), p - synthetic.C_RAS, atol=1e-9)
    assert t.inverse_residual_mm < 1e-9
    # voxel → tkr matches the synthetic construction
    _, tkr = synthetic.conformed_affines()
    np.testing.assert_allclose(fr.matrix("voxel_orig", "fs_tkr_ras"), tkr, atol=1e-6)


def test_unsupported_and_ambiguous_transforms_rejected(recon):
    fr = coordinates.SubjectFrame.from_recon(recon, None, do_hash=False)
    with pytest.raises(coordinates.UnsupportedTransform):
        fr.transform("mni152", "fs_tkr_ras")
    with pytest.raises(coordinates.UnsupportedTransform):
        coordinates.to_native(np.zeros((1, 3)), "talairach", fr)


def test_landmark_check_detects_space_confusion(recon):
    fr = coordinates.SubjectFrame.from_recon(recon, None, do_hash=False)
    tkr = np.random.default_rng(0).normal(size=(10, 3)) * 20
    scanner = tkr + synthetic.C_RAS
    good = coordinates.landmark_check(tkr, "fs_tkr_ras", scanner, "scanner_ras", fr, 0.05)
    assert good["passed"] and good["max_error_mm"] < 1e-6
    assert good["error_if_spaces_treated_as_identical_mm"] == pytest.approx(np.linalg.norm(synthetic.C_RAS))
    bad = coordinates.landmark_check(tkr, "fs_tkr_ras", tkr, "scanner_ras", fr, 0.05)   # mislabeled space
    assert not bad["passed"]


# ----------------------------------------------------------------------------------- importers

def test_rave_importer_spaces_and_unlocalized(tmp_path):
    p = synthetic.write_rave_electrodes(tmp_path / "electrodes.csv")
    df = pd.read_csv(p)
    df.loc[3, ["Coord_x", "Coord_y", "Coord_z"]] = 0.0                        # RAVE "not localized"
    df.to_csv(p, index=False)
    cs = importers.load_contacts(p, "rave_electrodes_csv", "SYNTH01")
    assert cs.space == "fs_tkr_ras" and "scanner_ras" in cs.alternates
    assert cs.table.loc[3, "coordinate_missing"] and np.isnan(cs.table.loc[3, "x"])
    assert set(cs.table["shaft"]) == {"A", "B"}
    assert cs.table.loc[cs.table.contact_id == "A3", "contact_number"].item() == 3


def test_bids_importer_requires_coordsystem(tmp_path):
    tsv = tmp_path / "sub-SYNTH01_space-ScanRAS_electrodes.tsv"
    pd.DataFrame({"name": ["A1", "A2"], "x": [1.0, 2.0], "y": [0, 0], "z": [0, 0]}).to_csv(tsv, sep="\t", index=False)
    with pytest.raises(coordinates.UnsupportedTransform):
        importers.load_contacts(tsv, "bids_electrodes_tsv")
    (tmp_path / "sub-SYNTH01_space-ScanRAS_coordsystem.json").write_text(
        json.dumps({"iEEGCoordinateSystem": "ScanRAS", "iEEGCoordinateUnits": "cm"}))
    cs = importers.load_contacts(tsv, "bids_electrodes_tsv")
    assert cs.space == "scanner_ras" and cs.table["x"].tolist() == [10.0, 20.0]      # cm → mm
    (tmp_path / "sub-SYNTH01_space-ScanRAS_coordsystem.json").write_text(
        json.dumps({"iEEGCoordinateSystem": "Other", "iEEGCoordinateUnits": "mm"}))
    with pytest.raises(coordinates.UnsupportedTransform):
        importers.load_contacts(tsv, "bids_electrodes_tsv")


def test_generic_importer_needs_declared_space(tmp_path):
    p = tmp_path / "c.csv"
    pd.DataFrame({"contact": ["X1"], "x": [1.0], "y": [2.0], "z": [3.0]}).to_csv(p, index=False)
    with pytest.raises(coordinates.UnsupportedTransform):
        importers.load_contacts(p, "generic_csv")
    cs = importers.load_contacts(p, "generic_csv", space="scanner_ras", units="mm")
    assert cs.space == "scanner_ras"


# ----------------------------------------------------------------------------------- geodesic

def test_mesh_graph_flat_disc_matches_analytic():
    P, F = synthetic.flat_mesh(41, 1.0)
    a = int(np.argmin(np.linalg.norm(P, axis=1)))
    true = np.flatnonzero(np.linalg.norm(P[:, :2] - P[a, :2], axis=1) <= 5.0)
    mg = geodesic.MeshGraph.build(P, F, 1.0)
    got_unscaled = mg.disc(a, 5.0)[0]
    assert set(got_unscaled) <= set(true)                     # Dijkstra overestimates → subset
    mg_s = geodesic.MeshGraph.build(P, F, 1.06)
    got = set(mg_s.disc(a, 5.0)[0])
    assert len(got & set(true)) / len(got | set(true)) > 0.97
    # graph distances are never shorter than the true geodesic when unscaled
    d = mg.distances(a, 20)
    t = np.linalg.norm(P[:, :2] - P[a, :2], axis=1)
    ok = np.isfinite(d)
    assert np.all(d[ok] >= t[ok] - 1e-9)


def test_geodesic_is_not_euclidean_on_folded_surface():
    """A folded sheet (two banks 2 mm apart): the Euclidean ball crosses banks; the geodesic disc does not."""
    P, F = synthetic.flat_mesh(41, 0.5)
    x = P[:, 0].copy()
    # fold along x = 0: points with x > 0 are reflected to a second bank 2 mm above
    fold = x > 0
    P2 = P.copy()
    P2[fold, 0] = -x[fold]
    P2[fold, 2] = 2.0
    a = int(np.argmin(np.linalg.norm(P - np.array([-1.0, 0, 0]), axis=1)))
    mg = geodesic.MeshGraph.build(P2, F, 1.0)
    disc, _ = mg.disc(a, 3.0)
    ball = cKDTree(P2).query_ball_point(P2[a], 3.0)
    assert not fold[disc].any() or fold[disc].mean() < 0.2
    assert fold[ball].mean() > 0.3


def test_disconnected_components_not_crossed():
    P1, F1 = synthetic.flat_mesh(11, 1.0)
    P2 = P1 + np.array([0, 0, 0.5])                           # second sheet 0.5 mm away, no shared edges
    P = np.vstack([P1, P2])
    F = np.vstack([F1, F1 + len(P1)])
    mg = geodesic.MeshGraph.build(P, F, 1.0)
    idx, _ = mg.disc(60, 5.0)
    assert idx.max() < len(P1)
    assert mg.component[60] != mg.component[60 + len(P1)]


def test_invalid_vertices_and_aggregation():
    P, F = synthetic.flat_mesh(21, 1.0)
    a = int(np.argmin(np.linalg.norm(P, axis=1)))
    th = np.full(len(P), 2.0)
    valid = np.ones(len(P), bool)
    left = P[:, 0] < 0
    th[left], valid[left] = 0.0, False                         # medial-wall half
    th[(P[:, 0] > 0) & (P[:, 0] <= 2)] = 3.0
    g = {"radius_mm": 5.0, "summary": "uniform_mean", "min_valid_vertices": 5, "min_valid_fraction": 0.4}
    mg = geodesic.MeshGraph.build(P, F, 1.0)
    out = geodesic.sample_disc(mg, a, th, valid, g)
    vals = th[np.intersect1d(mg.disc(a, 5)[0], np.flatnonzero(valid))]
    assert out["local_thickness_mm"] == pytest.approx(vals.mean())
    assert 0.0 not in vals                                      # invalid vertices never averaged
    assert 0.4 < out["disc_valid_fraction"] < 0.7
    assert out["thickness_median_mm"] == pytest.approx(np.median(vals))
    g2 = dict(g, summary="area_weighted_mean")
    out2 = geodesic.sample_disc(mg, a, th, valid, g2)
    assert out2["thickness_summary_method"] == "area_weighted_mean"
    g3 = dict(g, min_valid_fraction=0.9)
    assert not geodesic.sample_disc(mg, a, th, valid, g3)["coverage_ok"]


def test_sparse_mesh_insufficient_coverage():
    P, F = synthetic.flat_mesh(5, 4.0)                         # 4 mm edges
    mg = geodesic.MeshGraph.build(P, F, 1.0)
    out = geodesic.sample_disc(mg, 12, np.full(len(P), 2.5), np.ones(len(P), bool),
                               {"radius_mm": 5.0, "min_valid_vertices": 10, "min_valid_fraction": 0.5})
    assert out["disc_n_valid"] < 10 and not out["coverage_ok"]


def test_sphere_disc_against_analytic_geodesic():
    U, F = synthetic.icosphere(5)
    R = 40.0
    P = U * R
    a = 0
    true = R * np.arccos(np.clip(U @ U[a], -1, 1))
    ratio = geodesic.measure_edge_scale(P, F, lambda P_, k: R * np.arccos(np.clip(U @ U[k], -1, 1)), [a, 5, 99])
    assert 1.0 < ratio["median_path_over_true"] < 1.2
    assert ratio["jaccard_scaled_by_ratio"] >= ratio["jaccard_unscaled"] - 0.02


# ----------------------------------------------------------------------------------- mapping

@pytest.fixture()
def rave_cfg(cfg, tmp_path):
    p = synthetic.write_rave_electrodes(tmp_path / "SYNTH01" / "electrodes.csv")
    cfg["electrodes"]["sources"] = [{"format": "rave_electrodes_csv", "path": str(tmp_path / "{subject}" / "electrodes.csv")}]
    return cfg


def test_full_mapping_pipeline_synthetic(rave_cfg):
    rec = discovery.find(discovery.discover(rave_cfg), "SYNTH01")
    assert rec.n_contacts == 14 and rec.n_shafts == 2
    out = pipeline.run_subject(rave_cfg, rec)
    m = out["mapping"].set_index("contact_id")
    assert out["transform_log"]["landmark_checks"][0]["passed"]
    # shaft B runs through the deep "subcortical" core: never cortical, never given thickness
    b = m[m.shaft == "B"]
    assert not b["eligible"].any() and b["local_thickness_mm"].isna().all()
    assert set(b["missingness"]) <= {"deep_or_white_matter", "too_far_from_cortex"}
    # shaft A: contacts in the ribbon get thickness close to the analytic field at the anchor
    a = m[(m.shaft == "A") & m.eligible.astype(bool)]
    assert len(a) >= 2
    g = synthetic.hemisphere_geometry("lh")
    for _, r in a.iterrows():
        assert r["hemisphere"] == "lh"
        assert abs(r["local_thickness_mm"] - g["thickness"][int(r["nearest_vertex"])]) < 0.35
    # contacts outside the brain are kept with an explicit reason
    far = m[m.missingness == "too_far_from_cortex"]
    assert len(far) >= 1 and far["local_thickness_mm"].isna().all()
    assert (m["missingness"].fillna("") != "").sum() + m["eligible"].astype(bool).sum() == len(m)
    # geometry: synthetic shafts are straight with even spacing
    assert (out["shafts"]["status"] == "ok").all()
    assert out["shafts"].set_index("shaft").loc["A", "median_spacing_mm"] == pytest.approx(3.5, abs=1e-6)


def test_landmark_failure_blocks_thickness(rave_cfg, tmp_path):
    p = tmp_path / "SYNTH01" / "electrodes.csv"
    df = pd.read_csv(p)
    df["T1R"] = df["Coord_x"]                                  # scanner column wrongly equal to tkr
    df["T1A"], df["T1S"] = df["Coord_y"], df["Coord_z"]
    df.to_csv(p, index=False)
    rec = discovery.find(discovery.discover(rave_cfg), "SYNTH01")
    out = pipeline.run_subject(rave_cfg, rec, write=False)
    assert "FAILED" in out["transform_log"]["status"]
    assert out["mapping"]["local_thickness_mm"].isna().all()
    assert (out["mapping"]["missingness"] == "coordinate_transformation_unresolved").all()


def test_manual_exclusion(rave_cfg):
    rave_cfg["subjects"] = {"SYNTH01": {"manual_exclusions": {"A4": "artifact on CT"}}}
    rec = discovery.find(discovery.discover(rave_cfg), "SYNTH01")
    m = pipeline.run_subject(rave_cfg, rec, write=False)["mapping"].set_index("contact_id")
    assert m.loc["A4", "missingness"] == "manual_exclusion" and np.isnan(m.loc["A4", "local_thickness_mm"])


def test_point_triangle_distance():
    A, B, C = np.array([[0, 0, 0.]]), np.array([[1, 0, 0.]]), np.array([[0, 1, 0.]])
    assert mapping.point_triangle_distance(np.array([0.2, 0.2, 3.0]), A, B, C)[0] == pytest.approx(3.0)
    assert mapping.point_triangle_distance(np.array([-1, 0, 0.]), A, B, C)[0] == pytest.approx(1.0)
    assert mapping.point_triangle_distance(np.array([1, 1, 0.]), A, B, C)[0] == pytest.approx(np.sqrt(0.5))


# ----------------------------------------------------------------------------------- geometry

def _shaft(n=10, spacing=3.5, direction=(1, 0, 0), start=(0, 0, 0), name="X"):
    u = np.asarray(direction, float) / np.linalg.norm(direction)
    P = np.asarray(start, float) + np.outer(np.arange(n) * spacing, u)
    return pd.DataFrame({"contact_id": [f"{name}{i + 1}" for i in range(n)], "shaft": name,
                         "contact_number": np.arange(1, n + 1), "x_native": P[:, 0], "y_native": P[:, 1],
                         "z_native": P[:, 2]})


def test_geometry_clean_and_defects():
    g = {"duplicate_tol_mm": 0.5, "spacing_plausible_mm": [1.5, 12], "spacing_rel_tol": 0.25,
         "max_residual_mm": 2.0, "max_bend_deg": 25}
    s, c = geometry.shaft_geometry(_shaft(), g)
    assert s.loc[0, "status"] == "ok" and s.loc[0, "median_spacing_mm"] == pytest.approx(3.5)
    assert s.loc[0, "order_inversions"] == 0
    # swapped ordering
    d = _shaft()
    d.loc[[3, 4], ["x_native"]] = d.loc[[4, 3], ["x_native"]].to_numpy()
    s, _ = geometry.shaft_geometry(d, g)
    assert s.loc[0, "order_inversions"] > 0 and s.loc[0, "status"] == "warning"
    # outlier off-axis
    d = _shaft()
    d.loc[5, "y_native"] = 6.0
    s, c = geometry.shaft_geometry(d, g)
    assert c.set_index("contact_id").loc["X6", "geometry_outlier"]
    # duplicate coordinates
    d = _shaft()
    d.loc[2, ["x_native", "y_native", "z_native"]] = d.loc[1, ["x_native", "y_native", "z_native"]].to_numpy()
    s, c = geometry.shaft_geometry(d, g)
    assert "duplicate" in s.loc[0, "qc_flags"]
    # missing contact number and implausible spacing
    d = _shaft(spacing=15).drop(index=4)
    s, _ = geometry.shaft_geometry(d, g)
    assert "missing" in s.loc[0, "qc_flags"] and "implausible" in s.loc[0, "qc_flags"] or "outside plausible" in s.loc[0, "qc_flags"]


def test_provisional_trajectory_matching():
    loc = _shaft(name="A")
    traj = pd.DataFrame([{"trajectory_id": "CT1", "deep_x": -1, "deep_y": 0.5, "deep_z": 0, "outer_x": 33,
                          "outer_y": 0.5, "outer_z": 0},
                         {"trajectory_id": "CT2", "deep_x": 0, "deep_y": 30, "deep_z": 0, "outer_x": 30,
                          "outer_y": 30, "outer_z": 0}])
    m = geometry.match_provisional(traj, loc, 3.0).set_index("trajectory_id")
    assert m.loc["CT1", "superseded"] and not m.loc["CT2", "superseded"]
