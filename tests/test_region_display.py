"""Display-only region labelling of clustered surface vertices (Surface map hover and highlight)."""

import numpy as np

from urneuro.figure_qc.visualization import cluster_index, cluster_majority_label, decimate_cluster_values


def test_majority_label_per_cluster():
    # two 2 mm cells: the first holds labels [0, 0, 1], the second [2, -1, -1]
    V = np.array([[0.1, 0, 0], [0.5, 0, 0], [1.0, 0, 0], [3.1, 0, 0], [3.5, 0, 0], [3.9, 0, 0]])
    labels = np.array([0, 0, 1, 2, -1, -1])
    inv = cluster_index(V, 2.0)
    assert list(cluster_majority_label(inv, labels)) == [0, -1]


def test_tie_goes_to_lower_label_and_order_matches_decimation():
    V = np.array([[0.1, 0, 0], [0.2, 0, 0], [5.0, 0, 0]])
    labels = np.array([3, 1, 2])
    inv = cluster_index(V, 2.0)
    assert list(cluster_majority_label(inv, labels)) == [1, 2]
    Vc, _, _ = decimate_cluster_values(V, np.zeros((0, 3), int), np.ones(3), np.ones(3, bool), 2.0)
    assert len(Vc) == inv.max() + 1          # one label per displayed vertex, in the same order


def test_lobes_cover_every_region_once():
    from urneuro.regions import DK_REGIONS, LOBE_ORDER, LOBES
    members = [r for lobe in LOBE_ORDER for r in LOBES[lobe]]
    assert sorted(members) == sorted(DK_REGIONS) and len(members) == 34
    # FreeSurfer's strict lobe grouping: 11 frontal, 5 parietal, 4 occipital, 9 temporal, 4 cingulate, 1 insula
    assert [len(LOBES[lobe]) for lobe in LOBE_ORDER] == [11, 5, 4, 9, 4, 1]
    assert "paracentral" in LOBES["Frontal"] and "entorhinal" in LOBES["Temporal"]


def test_surface_parts_split_by_group_highlight_and_opacity():
    from urneuro.figure_qc.visualization import compact_faces, surface_parts
    # 6 vertices: group 0 = vertices 0-2, group 1 = vertices 3-5; two faces, one per group
    F = np.array([[0, 1, 2], [3, 4, 5]])
    group = np.array([0, 0, 0, 1, 1, 1])
    parts = surface_parts(F, group, 2)
    assert [(p["group"], p["coloured"], len(p["faces"]), p["opacity"]) for p in parts] == [(0, True, 1, 1.0), (1, True, 1, 1.0)]
    hl = np.array([1, 1, 0, 0, 0, 0], bool)                 # face 0 is highlighted (2 of 3 vertices)
    parts = surface_parts(F, group, 2, hl, [0.5, 1.0])
    assert [(p["group"], p["coloured"], p["opacity"]) for p in parts] == [(0, True, 0.5), (1, False, 1.0)]
    assert [p["group"] for p in surface_parts(F, group, 2, hl, hide_rest=True)] == [0]
    assert [p["group"] for p in surface_parts(F, group, 2, opacity=[0.0, 1.0])] == [1]    # opacity 0 hides
    used, f = compact_faces(F[1:])
    assert list(used) == [3, 4, 5] and f.tolist() == [[0, 1, 2]]


def test_picker_labels_carry_the_lobe_letter():
    from urneuro.regions import DK_REGIONS, LOBE_ORDER, lobe_label, region_label
    assert region_label("superiorfrontal") == "superiorfrontal (F)"
    assert region_label("insula") == "insula (I)" and region_label("cuneus") == "cuneus (O)"
    assert region_label("(none)") == "(none)" and lobe_label("(none)") == "(none)"
    assert [lobe_label(l) for l in LOBE_ORDER][:4] == ["Frontal (F)", "Parietal (P)", "Occipital (O)", "Temporal (T)"]
    assert all(region_label(r).endswith(")") for r in DK_REGIONS)
