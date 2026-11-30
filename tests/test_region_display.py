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
