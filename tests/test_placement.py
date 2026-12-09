"""Automatic contact placement on a SYNTHETIC CT with contacts at known positions (no patient data)."""

from __future__ import annotations

import csv

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter

from urneuro import placement as pm
from urneuro.placement import export
from urneuro.placement.contacts import Adjust, offsets

VOX = 0.5
SHAPE = (170, 170, 170)


def _ijk_to_ras():
    A = np.diag([VOX, VOX, VOX, 1.0])
    A[:3, 3] = -VOX * np.array(SHAPE) / 2
    return A


def _draw(vol, A, centres, u, half_len=1.0, radius=1.0, value=9000.0):
    """Contacts as short cylinders (2 mm long, 2 mm wide once bloomed, as on a real CT) along unit direction u."""
    Ai = np.linalg.inv(A)
    for c in centres:
        lo = np.floor(Ai @ np.r_[c - 2.5, 1])[:3].astype(int); hi = np.ceil(Ai @ np.r_[c + 2.5, 1])[:3].astype(int)
        ii, jj, kk = [np.arange(max(0, a), min(s, b + 1)) for a, b, s in zip(lo, hi, SHAPE)]
        g = np.stack(np.meshgrid(ii, jj, kk, indexing="ij"), -1).reshape(-1, 3)
        p = (A @ np.c_[g, np.ones(len(g))].T)[:3].T - c
        along = p @ u
        perp = np.linalg.norm(p - np.outer(along, u), axis=1)
        sel = (np.abs(along) <= half_len) & (perp <= radius)
        vol[tuple(g[sel].T)] = np.maximum(vol[tuple(g[sel].T)], value)


SHAFTS = {
    # name: (deep tip contact centre, direction towards the surface, n, pattern)
    "A": (np.array([-5.0, -20.0, 0.0]), np.array([-1.0, 0.0, 0.0]), 10, None),
    "Y": (np.array([10.0, 10.0, -20.0]), np.array([0.0, 0.3, 1.0]), 15, (3, 5, 13.1)),
}


@pytest.fixture(scope="module")
def synth_ct():
    A = _ijk_to_ras()
    vol = np.full(SHAPE, -1000.0, np.float32)
    truth = {}
    for name, (c0, u, n, pat) in SHAFTS.items():
        u = u / np.linalg.norm(u)
        off = offsets(n, 3.5, pat[:2] if pat else None, pat[2] if pat else None)
        truth[name] = c0 + np.outer(off, u)
        _draw(vol, A, truth[name], u)
    # saturated shaft: one continuous rod clipped at the scanner maximum
    c0, u = np.array([20.0, -25.0, 5.0]), np.array([1.0, 0.2, 0.3]) / np.linalg.norm([1.0, 0.2, 0.3])
    truth["S"] = c0 + np.outer(np.arange(8) * 3.5, u)
    _draw(vol, A, [c0 + u * t for t in np.arange(-1.0, 7 * 3.5 + 1.0, 0.5)], u, half_len=0.5)
    vol = gaussian_filter(vol, 0.8)
    vol[vol > 3095] = 3095.0
    return pm.CTVolume(vol, A, np.eye(4)), truth


def test_finds_every_shaft(synth_ct):
    ct, truth = synth_ct
    lines = pm.find_shaft_lines(ct, min_length_mm=10)
    assert len(lines) == 3
    for name, X in truth.items():
        d = [np.median(np.linalg.norm((X - l.deep) - np.outer((X - l.deep) @ l.direction, l.direction), axis=1)) for l in lines]
        assert min(d) < 1.0, name


def _line_for(lines, X):
    return min(lines, key=lambda l: np.median(np.linalg.norm((X - l.deep) - np.outer((X - l.deep) @ l.direction, l.direction), axis=1)))


def test_places_even_and_grouped_contacts(synth_ct):
    ct, truth = synth_ct
    lines = pm.find_shaft_lines(ct, min_length_mm=10)
    for name in ("A", "Y"):
        ln = _line_for(lines, truth[name])
        pl = pm.place_shaft(ct, ln.deep, ln.entry, len(truth[name]), name)
        err = np.linalg.norm(pl.scanner - truth[name], axis=1)
        assert not pl.estimated
        assert np.median(err) < 0.3 and err.max() < 0.8, (name, pl.method, err.round(2))
    assert "3 groups of 5" in pm.place_shaft(ct, _line_for(lines, truth["Y"]).deep, _line_for(lines, truth["Y"]).entry,
                                             15, "Y").method


def test_saturated_shaft_is_flagged_and_close(synth_ct):
    ct, truth = synth_ct
    ln = _line_for(pm.find_shaft_lines(ct, min_length_mm=10), truth["S"])
    pl = pm.place_shaft(ct, ln.deep, ln.entry, 8, "S")
    assert pl.estimated
    assert np.median(np.linalg.norm(pl.scanner - truth["S"], axis=1)) < 1.5


def test_manual_shift_moves_shaft(synth_ct):
    ct, truth = synth_ct
    ln = _line_for(pm.find_shaft_lines(ct, min_length_mm=10), truth["A"])
    a = pm.place_shaft(ct, ln.deep, ln.entry, 10, "A", Adjust(refine=False))
    b = pm.place_shaft(ct, ln.deep, ln.entry, 10, "A", Adjust(tip_shift_mm=2.0, refine=False))
    assert abs(np.linalg.norm(b.scanner[0] - a.scanner[0]) - 2.0) < 0.2
    assert "adjusted" in b.method


def test_single_contact_move_leaves_the_others(synth_ct):
    ct, truth = synth_ct
    ln = _line_for(pm.find_shaft_lines(ct, min_length_mm=10), truth["A"])
    a = pm.place_shaft(ct, ln.deep, ln.entry, 10, "A", Adjust(refine=False))
    nudge = (0.0, 0.0, 1.5) + (0.0,) * 7
    b = pm.place_shaft(ct, ln.deep, ln.entry, 10, "A", Adjust(nudge_mm=nudge, refine=False))
    d = np.linalg.norm(b.scanner - a.scanner, axis=1)
    assert abs(d[2] - 1.5) < 0.2 and np.all(np.delete(d, 2) < 1e-6)
    assert np.allclose(b.contact_t - a.contact_t, nudge) and "adjusted" in b.method
    with pytest.raises(ValueError):
        pm.place_shaft(ct, ln.deep, ln.entry, 10, "A", Adjust(nudge_mm=(1.0, 0.0)))


def _plan_files(tmp_path):
    edf = tmp_path / "edf_channels.tsv"
    rows = [(i, f"POL O{i}", "O", i) for i in range(1, 11)] + [(11, "POL O13", "O", 13), (12, "POL O14", "O", 14),
            (13, "POL O15", "O", 15), (23, "POL O11", "O", 11), (24, "POL O12", "O", 12)] + \
           [(30 + k, f"POL A{k}", "A", k) for k in range(1, 4)] + [(99, "EKG", "", "")]
    with open(edf, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["edf_channel", "edf_label", "shaft", "contact"]); w.writerows(rows)
    return edf


def test_read_plan_keeps_out_of_order_channels(tmp_path):
    plan = pm.read_plan(_plan_files(tmp_path))
    o = next(p for p in plan if p.shaft == "O")
    assert o.n == 15 and o.channels[10:] == [23, 24, 11, 12, 13]
    assert [p.shaft for p in plan] == ["O", "A"]


def test_yael_plan_and_channel_fix(tmp_path):
    plan = pm.read_plan(_plan_files(tmp_path))
    meta = tmp_path / "meta"; meta.mkdir()
    # YAEL plan rows: channels handed out in increasing order per shaft (its behaviour)
    rows = []
    for p in plan:
        for k, ch in enumerate(sorted(p.channels)):
            rows.append(dict(Electrode=ch, Coord_x=0, Coord_y=0, Coord_z=0, OrigCoord_x=0, OrigCoord_y=0, OrigCoord_z=0,
                             Label=f"{p.shaft}{k + 1}", LabelPrefix=p.shaft, ContactOrder=k + 1, Dimension="x",
                             SurfaceElectrode="FALSE"))
    pd.DataFrame(rows).to_csv(meta / "electrodes_unsaved.csv", index=False)
    table = pd.DataFrame([dict(shaft=p.shaft, contact=k + 1, x=float(k), y=1.0, z=2.0) for p in plan for k in range(p.n)])
    backup = export.write_yael_plan(meta / "electrodes_unsaved.csv", table)
    assert backup.exists()
    filled = pd.read_csv(meta / "electrodes_unsaved.csv")
    assert (filled["Coord_y"] == 1.0).all() and (filled["OrigCoord_z"] == 2.0).all()
    assert filled["SurfaceElectrode"].dtype == bool          # still a logical column for R / pandas
    # simulate YAEL's save (wrong channels for O11-O15) and fix them from the EDF plan
    pd.DataFrame(rows).to_csv(meta / "electrodes.csv", index=False)
    pd.DataFrame({"Electrode": [r["Electrode"] for r in rows], "CT_R": range(len(rows))}).to_csv(meta / "electrodes_in_ct.csv", index=False)
    # once a localization is saved, the working plan is protected, and the saved positions can be compared
    with pytest.raises(FileExistsError):
        export.write_yael_plan(meta / "electrodes_unsaved.csv", table)
    filled.to_csv(tmp_path / "saved.csv", index=False)                 # a saved file holding these positions
    cmp = export.compare_to_saved(table, tmp_path / "saved.csv")
    assert list(cmp["shaft"]) == [p.shaft for p in plan] and cmp["agrees"].all()      # same positions: 0 mm
    moved = table.assign(x=table["x"] + np.where(table["shaft"] == plan[0].shaft, 40.0, 0.0))
    cmp2 = export.compare_to_saved(moved, tmp_path / "saved.csv")
    assert not cmp2.set_index("shaft").loc[plan[0].shaft, "agrees"] and cmp2["agrees"].sum() == len(plan) - 1
    res = export.fix_yael_channels(meta, plan)
    assert res["changed"] == 5 and res["mapping"] == {11: 23, 12: 24, 13: 11, 23: 12, 24: 13}
    e = pd.read_csv(meta / "electrodes.csv")
    got = dict(zip(e["Label"], e["Electrode"]))
    assert got["O11"] == 23 and got["O13"] == 11 and got["O15"] == 13 and got["A2"] == 32
    c = pd.read_csv(meta / "electrodes_in_ct.csv")
    assert sorted(c["Electrode"]) == sorted(e["Electrode"])
    assert c.set_index("Electrode").loc[23, "CT_R"] == 10     # O11's CT row followed it to channel 23
    assert export.fix_yael_channels(meta, plan)["changed"] == 0   # second run: nothing to do


def test_suggest_assigns_each_shaft_once(synth_ct, tmp_path):
    ct, truth = synth_ct
    lines = pm.find_shaft_lines(ct, min_length_mm=10)
    plan = [pm.PlanShaft("A", 10, list(range(1, 11))), pm.PlanShaft("Y", 15, list(range(11, 26))),
            pm.PlanShaft("Q", 8, list(range(26, 34)))]
    rows = pm.suggest(ct, lines, plan)
    assert len(rows) == 3 and len({r["ct_line"] for r in rows}) == 3
    assert any("length only (no target)" in r["reason"] for r in rows if r["shaft"] == "Q")
    assert all(r["confidence"] != "high" for r in rows if r["shaft"] == "Q")       # no map, no table: never high


def test_projections_show_the_metal_where_the_lines_are():
    ct, _ = _projection_ct()
    P = pm.projections(ct, margin_mm=5.0)
    assert set(P["mip"]) == {"Front", "Side", "Top"}
    nR, nA, nS = P["shape"]
    assert P["mip"]["Front"].shape == (nS, nR) and P["mip"]["Side"].shape == (nS, nA) and P["mip"]["Top"].shape == (nA, nR)
    # the brightest pixel of each view sits on the bright rod at R=10 (x), A=0..20 (y), S=-5 (z)
    o, s = P["origin"], P["step"]
    r, c = np.unravel_index(np.argmax(P["mip"]["Top"]), P["mip"]["Top"].shape)
    assert abs(o[0] + s * c - 10) <= 1.5 and -1.5 <= o[1] + s * r <= 21.5
    r, c = np.unravel_index(np.argmax(P["mip"]["Front"]), P["mip"]["Front"].shape)
    assert abs(o[0] + s * c - 10) <= 1.5 and abs(o[2] + s * r + 5) <= 1.5
    M = P["metal"]                                       # 3D points lie on the rod and nowhere else
    assert len(M) and np.all(np.abs(M[:, 0] - 10) <= 1.5) and np.all(np.abs(M[:, 2] + 5) <= 1.5)


def _projection_ct():
    """SYNTHETIC 1 mm CT, oblique-free, with one bright rod along A at R=10, S=-5."""
    vol = np.zeros((41, 41, 41), np.float32)
    A = np.eye(4); A[:3, 3] = -20                          # voxel (20,20,20) = RAS (0,0,0)
    vol[30, 20:41, 15] = 3000.0
    return pm.CTVolume(vol, A, np.eye(4)), None


def test_yael_helpers_find_project_and_build_a_local_command(tmp_path):
    from urneuro.placement import yael
    meta = tmp_path / "YAEL" / "NM99" / "rave" / "meta"
    assert yael.where(meta) == ("YAEL", "NM99") and yael.where(tmp_path) is None and yael.where(None) is None
    cmd = yael.command(17999)
    if cmd is not None:                                    # only where R is installed
        assert "rave::start_yael(" in cmd[-1] and "127.0.0.1" in cmd[-1] and "17999L" in cmd[-1]
    assert yael.url(17999) == "http://127.0.0.1:17999/"
    import socket
    with socket.socket() as s:                             # a port nobody listens on
        s.bind(("127.0.0.1", 0)); free = s.getsockname()[1]
    assert not yael.running(free)


def test_naming_follows_validated_contacts_and_the_subjects_own_map(synth_ct):
    from urneuro.placement import naming
    ct, truth = synth_ct
    lines = pm.find_shaft_lines(ct, min_length_mm=10)
    plan = [pm.PlanShaft(s, len(truth[s]), list(range(len(truth[s])))) for s in truth]
    ref = {s: truth[s] for s in truth}                    # validated contacts = the known positions
    rows = pm.assign_from_reference(lines, plan, ref, "deliverable")
    for r in rows:
        assert r["confidence"] == "validated"
        on = naming.segment_distance(truth[r["shaft"]], lines[r["ct_line"]].deep, lines[r["ct_line"]].entry)
        assert np.median(on) < 1.0
    far = {s: v + 40.0 for s, v in ref.items()}           # contacts nowhere near any line: refuse, do not guess
    assert all(r["ct_line"] is None and r["confidence"] == "none" for r in pm.assign_from_reference(lines, plan, far))
    # the map's words, entry and side
    assert naming.target_regions("Anterior hippocampus") == {"Hippocampus"}
    assert "insula" in naming.target_regions("Anterior insula") and "Thalamus" in naming.target_regions("Pulvinar")
    assert naming.split_target(pm.PlanShaft("F", 8, [], "Insula (entry IFG pars triangularis)")) == ("Insula", "IFG pars triangularis")
    assert naming.shaft_side(pm.PlanShaft("RA", 15, [], "Amygdala")) == "right"
    assert naming.shaft_side(pm.PlanShaft("R", 12, [], "Precuneus")) is None          # a plain letter R is not a side
    assert naming.shaft_side(pm.PlanShaft("B", 12, [], "Right anterior hippocampus")) == "right"
