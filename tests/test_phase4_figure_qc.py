"""Phase 4: inventory QC, figure spec/rendering, figure-to-data validation (including tampered figures)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from urneuro import discovery, synthetic
from urneuro.electrodes import pipeline
from urneuro.figure_qc import consistency, reports, visualization


@pytest.fixture()
def ctx(cfg, tmp_path):
    synthetic.write_rave_electrodes(tmp_path / "SYNTH01" / "electrodes.csv")
    cfg["electrodes"]["sources"] = [{"format": "rave_electrodes_csv", "path": str(tmp_path / "{subject}" / "electrodes.csv")}]
    rec = discovery.find(discovery.discover(cfg), "SYNTH01")
    res = pipeline.run_subject(cfg, rec, write=False)
    traj = pd.DataFrame([{"trajectory_id": "CT1", "deep_x": -40.0, "deep_y": 20.0, "deep_z": 10.0,
                          "outer_x": -65.0, "outer_y": 22.0, "outer_z": 12.0}])
    from urneuro.electrodes import geometry
    match = geometry.match_provisional(traj, res["mapping"], 3.0)
    spec = visualization.build_spec("SYNTH01", res["mapping"], cfg, traj, match)
    fig = visualization.render_plotly(spec)
    return {"cfg": cfg, "rec": rec, "m": res["mapping"], "traj": traj, "match": match, "spec": spec, "fig": fig}


def _status(df, check):
    return df.set_index("check").loc[check, "status"]


def test_spec_counts_and_conventions(ctx):
    s = ctx["spec"]
    assert s.counts["localized_shafts"] == 2 and s.counts["provisional_shafts"] == 1 and s.counts["total_shafts"] == 3
    assert s.counts["localized_contacts"] == 14
    c = s.contacts
    assert (c["marker"].eq("open") == ~np.isfinite(c["thickness_mm"])).all()
    sh = s.shafts.set_index("shaft_id")
    assert sh.loc["CT1", "line_dash"] == "dash" and sh.loc["A", "line_dash"] == "solid"
    assert sorted(sh["shaft_number"]) == [1, 2, 3]
    # anterior-most shaft (largest mean y) is number 1
    assert sh["shaft_number"].idxmin() == sh["mean_y"].idxmax()
    assert "mm" in s.colorbar["title"] and "5 mm geodesic" in s.colorbar["title"]


def test_validator_passes_untampered_figure(ctx):
    v = consistency.validate_figure(ctx["fig"], ctx["spec"], ctx["m"], ctx["cfg"], ctx["traj"], ctx["match"])
    fails = v[(v.status == "fail") & (v.severity == "error")]
    assert fails.empty, fails[["check", "detail"]].to_string()


@pytest.mark.parametrize("tamper,check", [
    ("move_contact", "contact_positions_match_transformed_coordinates"),
    ("recolor", "contact_colors_encode_measured_thickness"),
    ("dash_localized", "line_style_reflects_localization_status"),
    ("relabel", "shaft_labels_match_metadata"),
    ("colorbar_units", "colorbar_units_mm"),
    ("colorbar_range", "colorbar_range_matches_config"),
    ("wrong_title", "title_and_caption_counts_match_data"),
    ("drop_contact", "every_localized_contact_drawn_or_hidden_with_reason"),
    ("fake_contact", "every_drawn_contact_has_source_record"),
    ("open_symbol", "open_markers_exactly_for_missing_thickness"),
])
def test_validator_catches_tampering(ctx, tamper, check):
    fig = visualization.render_plotly(ctx["spec"])     # fresh figure per tampering case
    by = {t.meta["role"]: t for t in fig.data if isinstance(t.meta, dict)}
    f = by["contacts_filled"]
    if tamper == "move_contact":
        x = list(f.x); x[0] += 1.0; f.x = x
    elif tamper == "recolor":
        c = list(f.marker.color); c[0] += 0.3; f.marker.color = c
    elif tamper == "dash_localized":
        next(t for t in fig.data if t.meta.get("role") == "shaft_line" and t.meta["status"] == "localized").line.dash = "dash"
    elif tamper == "relabel":
        t = by["shaft_labels"]; txt = list(t.text); txt[0], txt[1] = txt[1], txt[0]; t.text = txt
    elif tamper == "colorbar_units":
        f.marker.colorbar.title.text = "thickness"
    elif tamper == "colorbar_range":
        f.marker.cmax = 5.0
    elif tamper == "wrong_title":
        fig.layout.title.text = "SYNTH01: 7 right depth shafts"
    elif tamper == "drop_contact":
        for attr in ("x", "y", "z", "customdata"):
            setattr(f, attr, list(getattr(f, attr))[1:])
        f.marker.color = list(f.marker.color)[1:]
    elif tamper == "fake_contact":
        f.customdata = ["ZZ99"] + list(f.customdata)[1:]
    elif tamper == "open_symbol":
        by["contacts_open"].marker.symbol = "circle"
    v = consistency.validate_figure(fig, ctx["spec"], ctx["m"], ctx["cfg"], ctx["traj"], ctx["match"])
    assert _status(v, check) == "fail"


def test_hidden_contacts_need_reason(ctx):
    spec = visualization.build_spec("SYNTH01", ctx["m"], ctx["cfg"], ctx["traj"], ctx["match"],
                                    hidden={"A1": "outside the brain, omitted for clarity"})
    fig = visualization.render_plotly(spec)
    v = consistency.validate_figure(fig, spec, ctx["m"], ctx["cfg"], ctx["traj"], ctx["match"])
    assert _status(v, "every_localized_contact_drawn_or_hidden_with_reason") == "pass"
    assert _status(v, "hidden_contacts_have_reasons") == "pass"


def test_colormap_lookup_matches_plotly_scale():
    scale = visualization.plotly_colorscale("viridis")
    hexes = visualization.thickness_color(np.array([1.9, 2.75, 3.6, np.nan]), "viridis", 1.9, 3.6)
    assert hexes[3] is None
    assert consistency._colorscale_lookup(scale, 1.9, 1.9, 3.6) == hexes[0]
    assert consistency._colorscale_lookup(scale, 3.6, 1.9, 3.6) == hexes[2]


def test_inventory_expected_vs_observed(ctx):
    m = ctx["m"]
    inv = consistency.inventory_qc("SYNTH01", m, {"localized_shafts": 2, "localized_contacts": 14,
                                                  "provisional_shafts": 1, "total_shafts": 3}, ctx["match"], {})
    assert (inv.loc[inv.section == "inventory"].query("check in ['localized_shafts','localized_contacts','provisional_shafts','total_shafts']").status == "pass").all()
    inv2 = consistency.inventory_qc("SYNTH01", m, {"localized_contacts": 46}, ctx["match"], {})
    assert _status(inv2, "localized_contacts") == "fail"
    assert _status(inv2, "localized_shafts") == "not_applicable"          # nothing invented
    sheet = pd.DataFrame({"shaft": ["A"] * 10 + ["B"] * 6, "contact": list(range(1, 11)) + list(range(1, 7))})
    inv3 = consistency.inventory_qc("SYNTH01", m, None, ctx["match"], {"edf_channels": sheet})
    assert _status(inv3, "contacts_per_shaft:A") == "fail" and _status(inv3, "contacts_per_shaft:B") == "pass"


def test_full_figure_qc_outputs(ctx):
    out = reports.run_figure_qc(ctx["cfg"], ctx["rec"])
    import os
    for f in ("electrode_inventory_qc.csv", "shaft_geometry_qc.csv", "contact_thickness_qc.csv",
              "figure_qc_summary.json", "figure_qc_report.html", "figure_left.png", "figure_left.svg"):
        assert os.path.exists(os.path.join(out["output_dir"], f)), f
    assert out["summary"]["automated_failures"] == 0
    assert out["summary"]["manual_qc_pending"] == len(consistency.CHECKLIST)


def test_shafts_are_labelled_with_the_implant_map_letters(ctx):
    s, fig = ctx["spec"], ctx["fig"]
    sh = s.shafts.set_index("shaft_id")
    assert (sh["shaft_label"] == sh.index).all()                       # A, B ... and the CT-only line keeps "CT1"
    lab = [t for t in fig.data if (t.meta or {}).get("role") == "shaft_labels"][0]
    assert sorted(lab.text) == sorted(sh.index) and "implant-map letters" in s.title
    v = consistency.validate_figure(fig, s, ctx["m"], ctx["cfg"], ctx["traj"], ctx["match"])
    assert _status(v, "shaft_labels_match_metadata") == "pass"
    bad = copy.deepcopy(fig)                                           # a figure showing numbers instead is caught
    t = [t for t in bad.data if (t.meta or {}).get("role") == "shaft_labels"][0]
    t.text = [str(i + 1) for i in range(len(t.text))]
    v2 = consistency.validate_figure(bad, s, ctx["m"], ctx["cfg"], ctx["traj"], ctx["match"])
    assert _status(v2, "shaft_labels_match_metadata") == "fail"


def test_numbering_rule_still_available(ctx):
    cfg = copy.deepcopy(ctx["cfg"]); cfg.setdefault("figure", {})["number_shafts_by"] = "anterior_to_posterior"
    s = visualization.build_spec("SYNTH01", ctx["m"], cfg, ctx["traj"], ctx["match"])
    assert sorted(s.shafts["shaft_label"]) == ["1", "2", "3"] and "anterior to posterior" in s.title
