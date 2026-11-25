"""Clinical annotations and concordance checks (synthetic subject; no patient data)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from neuromorph_qc import clinical, synthetic
from neuromorph_qc.electrodes import pipeline
from neuromorph_qc.figure_qc import consistency


@pytest.fixture()
def mapped(cfg, recon, tmp_path):
    p = synthetic.write_rave_electrodes(tmp_path / "contacts.csv", "SYNTH01")
    return pipeline.run_subject(cfg, SimpleNamespace(subject="SYNTH01", recon_dir=str(recon)), p,
                                "rave_electrodes_csv", write=False)["mapping"]


def _write(tmp_path, rows):
    p = tmp_path / "contact_annotations.tsv"
    pd.DataFrame(rows, columns=clinical.COLUMNS).to_csv(p, sep="\t", index=False)
    return p


GOOD = [("contact", "A3", "interictal_spikes", "major", "pop 1", "test"),
        ("contact", "A4", "interictal_spikes", "minor", "pop 2", "test"),
        ("pair", "A1-A2", "stim_functional", "3 mA", "aphasia", "test"),
        ("pair", "A1-A2", "stim_seizure", "habitual", "", "test"),
        ("shaft", "B", "ictal", "involved", "", "test")]


def test_load_and_expand_labels(tmp_path, mapped):
    ann = clinical.load_annotations(_write(tmp_path, GOOD), mapped)
    lab = clinical.contact_labels(mapped, ann).set_index("contact_id")
    assert lab.loc["A3", "spike_maximal"] == "major" and lab.loc["A4", "spike_maximal"] == "minor"
    assert lab.loc["A1", "stim_seizure"] == "habitual" and lab.loc["A2", "stim_functional"] == "aphasia"
    assert (lab.loc[lab["shaft"] == "B", "ictal_shaft"] == "involved").all()
    assert (lab.loc[lab["shaft"] == "A", "ictal_shaft"] == "").all()
    assert lab.loc["A5", "spike_maximal"] == ""                       # unlabelled, not "uninvolved"


@pytest.mark.parametrize("bad,msg", [
    (("contact", "Z9", "interictal_spikes", "major", "", "t"), "not in the localization"),
    (("contact", "A1", "mood", "", "", "t"), "unknown category"),
    (("contact", "A1", "interictal_spikes", "huge", "", "t"), "not allowed"),
    (("pair", "A1", "stim_functional", "", "", "t"), "two contacts"),
    (("shaft", "Q", "ictal", "onset", "", "t"), "shaft 'Q'"),
    (("region", "A1", "ictal", "onset", "", "t"), "scope"),
])
def test_invalid_annotations_rejected(tmp_path, mapped, bad, msg):
    with pytest.raises(clinical.AnnotationError, match=msg):
        clinical.load_annotations(_write(tmp_path, GOOD + [bad]), mapped)


def test_thickness_by_group_is_descriptive(tmp_path, mapped):
    lab = clinical.contact_labels(mapped, clinical.load_annotations(_write(tmp_path, GOOD), mapped))
    tb = clinical.thickness_by_group(mapped, lab)
    ict = tb[tb.grouping == "ictal_shaft"].set_index("labelled")
    assert ict.loc[True, "n_contacts"] == 6 and ict.loc[False, "n_contacts"] == 8
    # shaft B never gets thickness (deep core): counted, not dropped silently
    assert ict.loc[True, "n_with_thickness"] == 0 and ict.loc[True, "n_without_thickness"] == 6
    assert "p_value" not in tb.columns and tb["note"].str.contains("descriptive").all()
    th = mapped.set_index("contact_id")["local_thickness_mm"]
    a3 = tb[(tb.grouping == "spike_maximal_major") & tb.labelled].iloc[0]
    assert a3["n_contacts"] == 1 and (np.isnan(a3["median_mm"]) if np.isnan(th["A3"]) else a3["median_mm"] == pytest.approx(th["A3"]))


def test_tissue_concordance(mapped):
    m = mapped.set_index("contact_id")
    chart = pd.DataFrame({"label": m.index, "clinical_tissue": ["grey"] * len(m)})
    tc = clinical.tissue_concordance(mapped, chart).set_index("contact_id")
    for cid, r in tc.iterrows():
        exp = "agree" if m.loc[cid, "tissue_class"] in clinical.CLINICAL_TO_CLASSES["grey"] else "disagree"
        assert r["tissue_agreement"] == exp
    chart.loc[0, "clinical_tissue"] = "outside"
    chart = chart[chart.label != chart.label.iloc[-1]]                 # one contact without a reading
    tc = clinical.tissue_concordance(mapped, chart).set_index("contact_id")
    assert tc.iloc[-1]["tissue_agreement"] == "not_applicable"


def test_target_concordance(cfg, mapped):
    a1 = mapped.sort_values("contact_number")
    region = a1[a1.shaft == "A"].iloc[0]["anatomical_region"]
    cfg["clinical"]["target_keywords"] = {"target region": [region], "elsewhere": ["no_such_label"]}
    targets = pd.DataFrame({"shaft": ["A", "B", "A"],
                            "clinical_target": ["Target region", "Elsewhere", "Unmapped place"]})
    tg = clinical.target_concordance(mapped, targets, cfg)
    assert list(tg["status"]) == ["concordant", "discordant", "not_applicable"]


def test_most_specific_keyword_wins(cfg, mapped):
    cfg["clinical"]["target_keywords"] = {"hippocampus": ["NEVER"], "parahippocampus": [".*"]}
    tg = clinical.target_concordance(mapped, pd.DataFrame({"shaft": ["A"], "clinical_target": ["Anterior parahippocampus"]}), cfg)
    assert tg.iloc[0]["expected_label_patterns"] == ".*"


def test_inventory_uses_grey_white_chart(mapped):
    chart = pd.DataFrame({"label": [f"A{i}" for i in range(1, 9)] + [f"B{i}" for i in range(1, 6)],
                          "clinical_tissue": "grey"})
    inv = consistency.inventory_qc("SYNTH01", mapped, None, None, {"clinical_grey_white": chart}).set_index("check")
    assert inv.loc["contacts_per_shaft:A", "status"] == "pass"
    assert inv.loc["contacts_per_shaft:B", "status"] == "fail"           # chart 5, localized 6
    assert "grey/white chart" in inv.loc["contacts_per_shaft:B", "detail"]


def test_run_subject_reports_missing_inputs(cfg, recon, tmp_path):
    synthetic.write_rave_electrodes(tmp_path / "SYNTH01" / "electrodes.csv")
    cfg["electrodes"]["sources"] = [{"format": "rave_electrodes_csv", "path": str(tmp_path / "{subject}" / "electrodes.csv")}]
    cfg["electrodes"]["implant_sheets"] = {"contact_annotations": str(tmp_path / "{subject}" / "contact_annotations.tsv")}
    out = clinical.run_subject(cfg, SimpleNamespace(subject="SYNTH01", recon_dir=str(recon)), write=False)
    assert out["available"] == [] and set(out["missing_inputs"]) == {"contact_annotations", "clinical_grey_white", "targets"}


def test_entry_text_ignored_and_short_keys_whole_word(cfg, mapped):
    cfg["clinical"]["target_keywords"] = {"insula": ["insula"], "ifg": ["parstriangularis"], "stg": ["superiortemporal"]}
    t = pd.DataFrame({"shaft": ["A", "A"], "clinical_target": ["Posterior insula (entry IFG pars triangularis)",
                                                               "Lastgate region"]})
    tg = clinical.target_concordance(mapped, t, cfg)
    assert tg.iloc[0]["expected_label_patterns"] == "insula"          # entry point not treated as the target
    assert tg.iloc[1]["status"] == "not_applicable"                    # 'stg' inside 'Lastgate' is not STG
