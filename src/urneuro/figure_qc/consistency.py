"""Electrode inventory QC (D1), figure-to-data validation (D5) and the figure QC checklist (D8).

The validator reads the *rendered* Plotly figure object (trace coordinates, marker colours, symbols, line
dashes, label text, colorbar range, title) and recomputes every expected value independently from the
source tables. It never inspects pixels.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib import colors as mcolors

from .visualization import XYZ, FigureSpec, plotly_colorscale


def _row(section: str, check: str, passed: bool | None, detail: str, expected: Any = None, observed: Any = None,
         severity: str = "error") -> dict[str, Any]:
    status = "pass" if passed else ("not_applicable" if passed is None else "fail")
    return {"section": section, "check": check, "status": status, "severity": severity if status == "fail" else "",
            "expected": expected, "observed": observed, "detail": detail}


# ------------------------------------------------------------------------------------------- inventory

def inventory_qc(subject: str, mapping: pd.DataFrame, expected: dict[str, Any] | None,
                 trajectory_match: pd.DataFrame | None, implant: dict[str, pd.DataFrame] | None) -> pd.DataFrame:
    """Expected-versus-observed electrode inventory. Expected values come only from configuration or implant
    sheets; missing expectations are reported as not applicable, never invented."""
    rows = []
    loc = mapping[~mapping.get("coordinate_missing", pd.Series(False, index=mapping.index)).astype(bool)]
    n_prov = int((~trajectory_match["superseded"]).sum()) if trajectory_match is not None and len(trajectory_match) else 0
    observed = {"localized_shafts": int(loc["shaft"].nunique()), "localized_contacts": int(len(loc)),
                "provisional_shafts": n_prov, "total_shafts": int(loc["shaft"].nunique()) + n_prov}
    for k, v in observed.items():
        e = (expected or {}).get(k)
        rows.append(_row("inventory", k, None if e is None else (int(e) == v),
                         "no expected value configured" if e is None else f"expected {e}, observed {v}", e, v))
    dups = mapping["contact_id"][mapping["contact_id"].duplicated()].tolist()
    rows.append(_row("inventory", "unique_contact_ids", not dups, f"duplicates: {dups}" if dups else "all unique",
                     0, len(dups)))
    unloc = mapping.loc[mapping.get("coordinate_missing", False).astype(bool), "contact_id"].tolist() \
        if "coordinate_missing" in mapping else []
    rows.append(_row("inventory", "all_listed_contacts_localized", not unloc,
                     f"{len(unloc)} listed but not localized: {unloc[:10]}" if unloc else "all localized",
                     0, len(unloc), "warning"))
    # contacts per shaft and numbering gaps
    for shaft, g in mapping.groupby("shaft"):
        nums = sorted(g["contact_number"].dropna().astype(int))
        gaps = sorted(set(range(nums[0], nums[-1] + 1)) - set(nums)) if nums else []
        rows.append(_row("inventory", f"contact_numbering:{shaft}", not gaps,
                         f"{len(g)} contacts, numbers {nums[0] if nums else '?'}–{nums[-1] if nums else '?'}"
                         + (f"; missing {gaps}" if gaps else ""), None, len(g), "warning"))
    # naming consistency: label prefix equals shaft
    bad = []
    for _, r in mapping.iterrows():
        m = re.match(r"^([A-Za-z]+)", str(r["contact_id"]))
        if m and str(r["shaft"]) != m.group(1):
            bad.append(r["contact_id"])
    rows.append(_row("inventory", "shaft_naming_consistent", not bad,
                     f"label prefix ≠ shaft for {bad[:10]}" if bad else "label prefixes match shaft names", 0, len(bad)))
    # implant sheets (optional)
    implant = implant or {}
    sheet_name = None
    if "edf_channels" in implant:
        ch, sheet_name = implant["edf_channels"], "implant/EDF channel plan"
    elif "clinical_grey_white" in implant:
        from ..clinical import contacts_per_shaft_from_chart
        ch, sheet_name = contacts_per_shaft_from_chart(implant["clinical_grey_white"],
                                                       r"^([A-Za-z]+?)[\-_ ]?(\d+)$"), "clinical grey/white chart"
    if sheet_name:
        exp_counts = ch.groupby("shaft")["contact"].nunique().to_dict()
        obs_counts = loc.groupby("shaft")["contact_id"].nunique().to_dict()
        for s in sorted(set(exp_counts) | set(obs_counts)):
            e, o = exp_counts.get(s), obs_counts.get(s)
            rows.append(_row("implant_sheet", f"contacts_per_shaft:{s}", e == o,
                             f"{sheet_name} {e}, localized {o}", e, o))
    else:
        rows.append(_row("implant_sheet", "contacts_per_shaft", None, "no implant/EDF channel sheet available"))
    if "targets" in implant:
        tg = set(implant["targets"]["shaft"].astype(str))
        obs = set(loc["shaft"].astype(str))
        rows.append(_row("implant_sheet", "shaft_names_match_targets", tg == obs,
                         f"in targets only: {sorted(tg - obs)}; localized only: {sorted(obs - tg)}",
                         len(tg), len(obs)))
    else:
        rows.append(_row("implant_sheet", "shaft_names_match_targets", None, "no targets sheet available"))
    df = pd.DataFrame(rows)
    df.insert(0, "subject", subject)
    return df


# ------------------------------------------------------------------------------------------- validation

def _arr(v: Any, dtype: Any = float) -> np.ndarray:
    """Trace data as a NumPy array, decoding Plotly's base64 typed-array encoding when present."""
    import base64
    if isinstance(v, dict) and "bdata" in v:
        a = np.frombuffer(base64.b64decode(v["bdata"]), dtype=np.dtype(v["dtype"]))
        if "shape" in v:
            a = a.reshape([int(x) for x in str(v["shape"]).split(",")])
        return a.astype(dtype) if dtype is not None else a
    if v is None:
        return np.array([], dtype=dtype)
    return np.asarray(list(v) if not isinstance(v, np.ndarray) else v, dtype=dtype)


def _hex(c: Any) -> str:
    return mcolors.to_hex(c).lower()


def _colorscale_lookup(scale: list[list], v: float, vmin: float, vmax: float) -> str:
    """Piecewise-linear colour from a Plotly colorscale (as Plotly does), returned as hex."""
    t = (np.clip(v, vmin, vmax) - vmin) / (vmax - vmin)
    stops = np.array([s[0] for s in scale])
    cols = np.array([mcolors.to_rgb(s[1]) for s in scale])
    i = int(np.clip(np.searchsorted(stops, t, side="right") - 1, 0, len(stops) - 2))
    w = (t - stops[i]) / (stops[i + 1] - stops[i])
    return mcolors.to_hex(cols[i] * (1 - w) + cols[i + 1] * w)


def validate_figure(fig: go.Figure, spec: FigureSpec, mapping: pd.DataFrame, cfg: dict,
                    trajectories: pd.DataFrame | None = None, trajectory_match: pd.DataFrame | None = None,
                    tol_mm: float = 1e-6) -> pd.DataFrame:
    """Compare every rendered element with the source data. Returns one row per check."""
    rows: list[dict[str, Any]] = []
    fcfg = cfg.get("figure", {})
    traces = {}
    for t in fig.data:
        role = (t.meta or {}).get("role") if isinstance(t.meta, dict) else None
        traces.setdefault(role, []).append(t)
    src = mapping.set_index("contact_id")
    loc_ids = set(mapping.loc[np.isfinite(mapping[list(XYZ)].to_numpy(float)).all(axis=1), "contact_id"])

    # --- contacts drawn
    drawn: dict[str, tuple[np.ndarray, str, Any]] = {}
    count: dict[str, int] = {}
    invisible: list[str] = []
    for role in ("contacts_filled", "contacts_open"):
        for t in traces.get(role, []):
            ids = [str(x) for x in _arr(t.customdata, object)]
            mop = t.marker.opacity if t.marker is not None else None
            if t.visible is False or t.visible == "legendonly" or (t.opacity is not None and t.opacity <= 0) or \
                    (mop is not None and not isinstance(mop, (list, tuple, np.ndarray)) and mop <= 0) or \
                    "markers" not in (t.mode or "markers"):
                invisible.append(f"{role} ({len(ids)} contacts)")
            for cid in ids:
                count[cid] = count.get(cid, 0) + 1
            P = np.c_[_arr(t.x), _arr(t.y), _arr(t.z)]
            cols = _arr(t.marker.color) if role == "contacts_filled" and t.marker.color is not None and not isinstance(
                t.marker.color, str) else None
            for i, cid in enumerate(ids):
                col = cols[i] if cols is not None and i < len(cols) else None
                drawn[cid] = (P[i], role, col, t.marker.symbol)
    rows.append(_row("figure", "contact_traces_visible", not invisible,
                     f"hidden/transparent/markerless contact traces: {invisible}" if invisible else
                     "all contact traces visible with markers", 0, len(invisible)))
    multi = sorted(c for c, n in count.items() if n > 1)
    rows.append(_row("figure", "each_contact_drawn_once", not multi,
                     f"drawn more than once: {multi[:10]}" if multi else f"{len(count)} contacts, each drawn once",
                     0, len(multi)))
    unknown = sorted(set(drawn) - set(src.index))
    known = {k: v for k, v in drawn.items() if k in src.index}
    rows.append(_row("figure", "every_drawn_contact_has_source_record", not unknown,
                     f"{len(drawn)} drawn; without source record: {unknown[:10]}", 0, len(unknown)))
    hidden = set(spec.contacts.loc[~spec.contacts["visible"], "contact_id"])
    missing = sorted(loc_ids - set(drawn) - hidden)
    rows.append(_row("figure", "every_localized_contact_drawn_or_hidden_with_reason", not missing,
                     f"{len(loc_ids)} localized, {len(drawn)} drawn, {len(hidden)} explicitly hidden"
                     + (f"; silently missing: {missing[:10]}" if missing else ""), 0, len(missing)))
    no_reason = spec.contacts.loc[~spec.contacts["visible"] & spec.contacts["hidden_reason"].eq(""), "contact_id"].tolist()
    rows.append(_row("figure", "hidden_contacts_have_reasons", not no_reason, f"hidden without reason: {no_reason}",
                     0, len(no_reason)))
    # positions
    errs = [float(np.linalg.norm(p - src.loc[cid, list(XYZ)].to_numpy(float))) for cid, (p, *_r) in drawn.items()
            if cid in src.index]
    mx = max(errs) if errs else 0.0
    rows.append(_row("figure", "contact_positions_match_transformed_coordinates", mx <= tol_mm,
                     f"max |drawn − source native| = {mx:.2e} mm over {len(errs)} contacts", tol_mm, mx))
    # marker style vs thickness availability
    wrong_marker = []
    for cid, (_p, role, _c, sym) in known.items():
        th = src.loc[cid, "local_thickness_mm"]
        has = bool(np.isfinite(th))
        if has != (role == "contacts_filled"):
            wrong_marker.append(cid)
        if role == "contacts_open" and sym != "circle-open":
            wrong_marker.append(cid + " (symbol)")
        if role == "contacts_filled" and sym not in ("circle", None):
            wrong_marker.append(cid + " (symbol)")
    rows.append(_row("figure", "open_markers_exactly_for_missing_thickness", not wrong_marker,
                     f"mismatches: {wrong_marker[:10]}" if wrong_marker else
                     "filled ⇔ finite thickness; open circle ⇔ no usable thickness", 0, len(wrong_marker)))
    # open circles: missingness categories recorded (not all the same failure)
    open_ids = [cid for cid, (_p, role, *_r) in known.items() if role == "contacts_open"]
    cats = src.loc[open_ids, "missingness"].replace("", np.nan) if open_ids else pd.Series(dtype=object)
    rows.append(_row("figure", "open_markers_have_missingness_category", cats.notna().all() if len(cats) else True,
                     f"categories: {cats.value_counts().to_dict()}", len(open_ids), int(cats.notna().sum())))
    # colours: trace stores numeric thickness; check equals source and colorscale equals configured colormap
    bad_val = []
    for cid, (_p, role, col, _s) in known.items():
        if role != "contacts_filled":
            continue
        th = float(src.loc[cid, "local_thickness_mm"])
        if col is None or not np.isclose(float(col), th, atol=1e-9):
            bad_val.append(cid)
    rows.append(_row("figure", "contact_colors_encode_measured_thickness", not bad_val,
                     f"marker colour values differ from source thickness for {bad_val[:10]}" if bad_val else
                     "marker colour value = source local_thickness_mm for every filled contact", 0, len(bad_val)))
    vmin, vmax = fcfg.get("thickness_range_mm", [1.9, 3.6])
    cmap = fcfg.get("colormap", "viridis")
    filled_tr = traces.get("contacts_filled", [])
    if len(filled_tr) > 1:
        rows.append(_row("colorbar", "single_filled_contact_trace", False,
                         f"{len(filled_tr)} filled-contact traces; each must be checked against one colorbar"))
    if filled_tr:
        m = filled_tr[0].marker
        exp_scale = plotly_colorscale(cmap)
        got_scale = [[float(a), _hex(b)] for a, b in m.colorscale]
        same_scale = len(got_scale) == len(exp_scale) and all(
            abs(a - c) < 1e-9 and b == _hex(d) for (a, b), (c, d) in zip(got_scale, exp_scale))
        rows.append(_row("colorbar", "colormap_matches_config", same_scale, f"configured {cmap}", cmap,
                         "match" if same_scale else "differs"))
        rows.append(_row("colorbar", "colorbar_range_matches_config",
                         np.isclose(m.cmin, vmin) and np.isclose(m.cmax, vmax),
                         f"cmin/cmax {m.cmin}/{m.cmax}; configured {vmin}/{vmax}", [vmin, vmax], [m.cmin, m.cmax]))
        title = m.colorbar.title.text or ""
        rows.append(_row("colorbar", "colorbar_units_mm", "(mm)" in title or " mm" in title,
                         f"colorbar title: {title!r}", "mm", title))
        r = cfg.get("geodesic", {}).get("radius_mm", 5)
        rows.append(_row("colorbar", "colorbar_states_geodesic_radius", f"{r:g} mm geodesic" in title,
                         f"title should state the {r:g} mm geodesic disc", f"{r:g} mm", title))
        vals = src.loc[[c for c, (_p, role, *_r) in known.items() if role == "contacts_filled"], "local_thickness_mm"]
        clipped = int(((vals < vmin) | (vals > vmax)).sum())
        rows.append(_row("colorbar", "thickness_within_colorbar_range", clipped == 0,
                         f"{clipped} of {len(vals)} values outside [{vmin}, {vmax}] are drawn with the end colour"
                         + (f" (range {vals.min():.2f}–{vals.max():.2f} mm)" if len(vals) else ""),
                         0, clipped, "warning"))
        # spot-check rendered colour of each contact via the colorscale (what Plotly displays)
        exp_hex = {cid: _colorscale_lookup(exp_scale, float(src.loc[cid, "local_thickness_mm"]), vmin, vmax)
                   for cid in vals.index}
        spec_hex = spec.contacts.set_index("contact_id")["color"].to_dict()
        far = [cid for cid, h in exp_hex.items() if spec_hex.get(cid) and
               np.abs(np.array(mcolors.to_rgb(h)) - np.array(mcolors.to_rgb(spec_hex[cid]))).max() > 0.06]
        rows.append(_row("colorbar", "static_export_colors_match_interactive", not far,
                         f"{len(far)} contacts differ by >0.06 RGB between Plotly colorscale and matplotlib colormap",
                         0, len(far), "warning"))
    else:
        rows.append(_row("colorbar", "colorbar_present", None, "no contacts with thickness drawn"))

    # --- shafts: line style from status; numbering recomputed independently
    lines = traces.get("shaft_line", [])
    loc_shafts = set(mapping.loc[mapping["contact_id"].isin(loc_ids), "shaft"].astype(str))
    sup = set(trajectory_match.loc[trajectory_match["superseded"], "trajectory_id"]) if trajectory_match is not None and len(trajectory_match) else set()
    prov_ids = set(trajectories["trajectory_id"]) - sup if trajectories is not None and len(trajectories) else set()
    drawn_status = {t.meta["shaft_id"]: (t.meta["status"], t.line.dash, t.meta["shaft_number"]) for t in lines}
    wrong_style = [k for k, (st, dash, _n) in drawn_status.items()
                   if (st == "localized" and dash != fcfg.get("localized_line", {}).get("dash", "solid")) or
                   (st == "provisional" and dash != fcfg.get("provisional_line", {}).get("dash", "dash"))]
    wrong_status = [k for k, (st, *_r) in drawn_status.items()
                    if (k in loc_shafts and st != "localized") or (k in prov_ids and st != "provisional")]
    rows.append(_row("shafts", "line_style_reflects_localization_status", not wrong_style and not wrong_status,
                     f"style mismatches {wrong_style}; status mismatches {wrong_status}", 0,
                     len(wrong_style) + len(wrong_status)))
    rows.append(_row("shafts", "all_localized_shafts_drawn", loc_shafts <= set(drawn_status),
                     f"missing: {sorted(loc_shafts - set(drawn_status))}", len(loc_shafts),
                     len(loc_shafts & set(drawn_status))))
    rows.append(_row("shafts", "provisional_shown_only_if_not_superseded",
                     {k for k, v in drawn_status.items() if v[0] == "provisional"} == prov_ids,
                     f"provisional drawn {sorted(k for k, v in drawn_status.items() if v[0] == 'provisional')}; "
                     f"expected {sorted(prov_ids)}; superseded (not drawn) {sorted(sup)}"))
    # independent numbering: mean y of the source data
    means = {}
    for s in loc_shafts:
        means[s] = float(mapping.loc[(mapping["shaft"].astype(str) == s) & mapping["contact_id"].isin(loc_ids), XYZ[1]].mean())
    if trajectories is not None:
        for _, t in trajectories.iterrows():
            if t["trajectory_id"] in prov_ids:
                means[t["trajectory_id"]] = float((t["deep_y"] + t["outer_y"]) / 2)
    exp_num = {s: i + 1 for i, s in enumerate(sorted(means, key=lambda k: -means[k]))}
    bad_num = [s for s, (_st, _d, n) in drawn_status.items() if exp_num.get(s) != n]
    rows.append(_row("shafts", "shaft_numbers_anterior_to_posterior", not bad_num,
                     f"mismatched numbers: {bad_num}" if bad_num else
                     f"numbers 1–{len(exp_num)} follow descending mean y", 0, len(bad_num)))
    lab = traces.get("shaft_labels", [])
    if lab:
        t = lab[0]
        txt = dict(zip(t.meta["shaft_ids"], list(t.text)))
        by_letter = fcfg.get("number_shafts_by", "map_letter") == "map_letter"
        exp_lab = {s: (s if by_letter else str(n)) for s, n in exp_num.items()}   # letter = the source data's shaft
        bad_lab = [s for s, want in exp_lab.items() if txt.get(s) != want]
        rows.append(_row("shafts", "shaft_labels_match_metadata", not bad_lab,
                         f"label text differs for {bad_lab}" if bad_lab else
                         ("label text = the implant-map letter for every shaft" if by_letter else
                          "label text = shaft number for every shaft"), 0, len(bad_lab)))
    else:
        rows.append(_row("shafts", "shaft_labels_match_metadata", None, "shaft labels not drawn"))
    # --- shaft polylines against source coordinates
    bad_poly, hidden_lines = [], []
    for t in lines:
        sid = t.meta["shaft_id"]
        if t.visible is False or t.visible == "legendonly" or (t.opacity is not None and t.opacity <= 0):
            hidden_lines.append(sid)
        got = np.c_[_arr(t.x), _arr(t.y), _arr(t.z)]
        if t.meta["status"] == "localized":
            g = mapping[(mapping["shaft"].astype(str) == sid) & mapping["contact_id"].isin(loc_ids)].sort_values(
                "contact_number")
            exp = g[list(XYZ)].to_numpy(float)
        else:
            tr = trajectories.set_index("trajectory_id").loc[sid] if trajectories is not None and sid in set(
                trajectories["trajectory_id"]) else None
            exp = (np.array([tr[["deep_x", "deep_y", "deep_z"]].to_numpy(float),
                             tr[["outer_x", "outer_y", "outer_z"]].to_numpy(float)]) if tr is not None else None)
        if exp is None or exp.shape != got.shape or np.abs(exp - got).max() > tol_mm:
            bad_poly.append(sid)
    rows.append(_row("shafts", "shaft_polylines_match_source", not bad_poly,
                     f"polylines differing from source coordinates: {bad_poly}" if bad_poly else
                     f"{len(lines)} shaft lines equal their source coordinates", 0, len(bad_poly)))
    rows.append(_row("shafts", "shaft_lines_visible", not hidden_lines, f"hidden shaft lines: {hidden_lines}",
                     0, len(hidden_lines)))
    # --- title / caption: structured fields parsed and compared one by one (not a bag of numbers)
    title = fig.layout.title.text or ""
    head = title.split("<br>")[0]
    cap = re.sub(r"</?sup>", "", title.split("<br>", 1)[1]) if "<br>" in title else ""
    n_open = sum(1 for _p, role, *_r in drawn.values() if role == "contacts_open")
    expect = {"title_subject": spec.subject, "title_total_shafts": len(exp_num),
              "caption_localized_shafts": len(loc_shafts), "caption_localized_contacts": len(loc_ids),
              "caption_provisional_shafts": len(prov_ids), "caption_open_contacts": n_open}
    found: dict[str, Any] = {}
    m1 = re.match(r"^\s*(\S+): (\d+) (?:left|right|left and right) depth shafts\b", head)
    if m1:
        found["title_subject"], found["title_total_shafts"] = m1.group(1), int(m1.group(2))
    m2 = re.search(r"\b(\d+) localized shafts with (\d+) contacts\b", cap)
    if m2:
        found["caption_localized_shafts"], found["caption_localized_contacts"] = int(m2.group(1)), int(m2.group(2))
    m3 = re.search(r"\b(\d+) provisional CT-detected shafts\b", cap)
    found["caption_provisional_shafts"] = int(m3.group(1)) if m3 else 0
    m4 = re.search(r"open circles = no usable thickness \((\d+) contacts\)", cap)
    if m4:
        found["caption_open_contacts"] = int(m4.group(1))
    wrong = {k: (expect[k], found.get(k)) for k in expect if found.get(k) != expect[k]}
    rows.append(_row("caption", "title_and_caption_counts_match_data", not wrong,
                     f"mismatched or missing fields (expected, found): {wrong}" if wrong else
                     f"all structured fields match: {expect}", expect, found))
    side = {"lh": "left", "rh": "right"}
    hemis = sorted(set(mapping.loc[mapping["contact_id"].isin(loc_ids), "hemisphere"].dropna()))
    words_ok = all(side[h] in title for h in hemis) and not any(side[h] in title.split("<br>")[0]
                                                                  for h in set(side) - set(hemis))
    rows.append(_row("caption", "title_hemisphere_matches_data", words_ok,
                     f"contacts map to {hemis}; title: {title.split('<br>')[0]!r}", hemis, None))
    df = pd.DataFrame(rows)
    df.insert(0, "subject", spec.subject)
    return df


# ------------------------------------------------------------------------------------------- checklist

CHECKLIST: list[tuple[str, str, str, list[str]]] = [
    # (item_id, section, text, automated checks that inform it)
    ("inv_shafts", "Electrode inventory", "Correct number of shafts", ["total_shafts", "localized_shafts"]),
    ("inv_contacts", "Electrode inventory", "Correct contact counts", ["localized_contacts", "contacts_per_shaft"]),
    ("inv_ids", "Electrode inventory", "Correct identifiers", ["unique_contact_ids", "shaft_naming_consistent"]),
    ("inv_class", "Electrode inventory", "Correct provisional/localized classification",
     ["provisional_shafts", "provisional_shown_only_if_not_superseded"]),
    ("geo_spacing", "Geometry", "Plausible contact spacing", ["spacing"]),
    ("geo_order", "Geometry", "Correct contact ordering", ["ordering"]),
    ("geo_dup", "Geometry", "No duplicate coordinates", ["duplicate"]),
    ("geo_outliers", "Geometry", "No unexplained trajectory outliers", ["residual", "bend"]),
    ("ana_spaces", "Anatomical alignment", "Coordinate spaces validated", ["landmark"]),
    ("ana_chain", "Anatomical alignment", "Transform chain validated", ["mri_info", "inverse"]),
    ("ana_ctmri", "Anatomical alignment", "MRI–CT alignment reviewed", ["registration_review"]),
    ("ana_hemi", "Anatomical alignment", "Hemisphere assignment checked", ["title_hemisphere_matches_data"]),
    ("thk_surface", "Thickness sampling", "Correct cortical surface", ["surface"]),
    ("thk_radius", "Thickness sampling", "Correct geodesic radius", ["colorbar_states_geodesic_radius"]),
    ("thk_neigh", "Thickness sampling", "Valid neighborhood", ["coverage"]),
    ("thk_stat", "Thickness sampling", "Correct thickness statistic", ["contact_colors_encode_measured_thickness"]),
    ("thk_missing", "Thickness sampling", "Missingness correctly represented",
     ["open_markers_exactly_for_missing_thickness", "open_markers_have_missingness_category"]),
    ("fig_colors", "Figure consistency", "Correct contact colors", ["contact_colors_encode_measured_thickness"]),
    ("fig_cbar", "Figure consistency", "Correct colorbar", ["colorbar_range_matches_config", "colorbar_units_mm"]),
    ("fig_markers", "Figure consistency", "Correct marker conventions",
     ["open_markers_exactly_for_missing_thickness", "line_style_reflects_localization_status"]),
    ("fig_labels", "Figure consistency", "Correct shaft labels",
     ["shaft_labels_match_metadata", "shaft_numbers_anterior_to_posterior"]),
    ("fig_hidden", "Figure consistency", "No unexplained hidden contacts",
     ["every_localized_contact_drawn_or_hidden_with_reason"]),
    ("fig_caption", "Figure consistency", "Accurate title and caption", ["title_and_caption_counts_match_data"]),
]


def checklist_table(validation: pd.DataFrame, inventory: pd.DataFrame, manual: pd.DataFrame | None) -> pd.DataFrame:
    """Checklist with the automated evidence next to the (separate) manual decision."""
    auto = pd.concat([validation, inventory], ignore_index=True)
    rows = []
    for item_id, section, text, keys in CHECKLIST:
        hits = auto[auto["check"].apply(lambda c: any(c.startswith(k) or k in c for k in keys))]
        if hits.empty:
            a = "no automated check"
        elif (hits["status"] == "fail").any():
            a = f"automated FAIL ({', '.join(hits.loc[hits.status == 'fail', 'check'].head(4))})"
        elif (hits["status"] == "pass").any():
            a = "automated pass"
        else:
            a = "not applicable"
        m = manual[manual["item_id"] == item_id].iloc[-1] if manual is not None and len(manual) and (
            manual["item_id"] == item_id).any() else None
        rows.append({"item_id": item_id, "section": section, "item": text, "automated_evidence": a,
                     "manual_status": m["status"] if m is not None else "Not reviewed",
                     "reviewer": m["reviewer"] if m is not None else "", "review_date": m["review_date"] if m is not None else "",
                     "notes": m["notes"] if m is not None else ""})
    return pd.DataFrame(rows)
