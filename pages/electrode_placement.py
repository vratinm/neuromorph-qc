"""Page: Electrode Placement (prototype): find shafts in the CT, name them, place every contact, review, export."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from urneuro import placement as pm
from urneuro import ui
from urneuro.config import expand, output_dir
from urneuro.freesurfer_io import read_lut
from urneuro.placement import export
from urneuro.placement import yael
from urneuro.placement.reference import load_reference
from urneuro.placement.contacts import Adjust

st.title("Electrode Placement (prototype)")
ui.guide("electrode_placement")
st.caption("Automatic contact placement from the registered CT. Checked against the validated deliverables of NM27 to "
           "NM32 and NM36 (88 shafts, 1101 contacts): on the right CT line, 1041 contacts within 1 mm (saturated "
           "shafts are estimates, up to 2.7 mm off). Subjects with deliverables get their lines from them (88 of 88); "
           "for a new subject the map-based naming was right for 74 of 88 shafts, so confirm every flagged one.")
cfg = ui.cfg()
rec = ui.current_record()
if rec is None:
    st.stop()
S = rec.subject
sheets = (cfg.get("electrodes", {}) or {}).get("implant_sheets", {}) or {}
plan_tsv = expand(sheets.get("edf_channels"), S)
targets_tsv = expand(sheets.get("targets"), S)
paths = pm.coregistration_paths(cfg, S)
yael_meta = None
for src in (cfg.get("electrodes", {}) or {}).get("sources", []) or []:
    if src.get("format") == "rave_electrodes_csv":
        p = expand(src["path"], S)
        yael_meta = p.parent if p else None

c1, c2, c3, c4 = st.columns(4)
c1.metric("Recon", rec.recon_status)
c2.metric("Registered CT", "yes" if {"ct_raw", "ct_ijk_to_mr_ras"} <= set(paths) else "missing")
c3.metric("EDF channel plan", "yes" if plan_tsv and plan_tsv.exists() else "missing")
c4.metric("YAEL plan", "yes" if yael_meta and (yael_meta / "electrodes_unsaved.csv").exists() else "missing")
if not ui.need(rec.recon_status != "Missing" and {"ct_raw", "ct_ijk_to_mr_ras"} <= set(paths),
               "Needs a FreeSurfer recon and the CT registered to the T1 (CT_RAW.nii.gz + CT_IJK_to_MR_RAS.txt from "
               "YAEL's preprocessing; electrodes.coregistration in the config)."):
    st.stop()
if not ui.need(plan_tsv is not None and plan_tsv.exists(),
               "Needs the EDF channel plan (electrodes.implant_sheets.edf_channels, made by edf_channels.py): it gives "
               "each shaft's letter, contact count and EDF channels."):
    st.stop()
plan = pm.read_plan(plan_tsv, targets_tsv)
out = output_dir(cfg, S, "placement", create=False)
state = st.session_state.setdefault("placement", {})
if state.get("subject") != S:
    state.clear(); state["subject"] = S


@st.cache_resource(show_spinner="Loading the CT…", max_entries=1)
def _ct(subject: str, recon_dir: str, cfg_key: str):
    return pm.load_ct(cfg, subject, recon_dir, read_lut(cfg.get("freesurfer", {}).get("home")))


@st.cache_data(show_spinner="Projecting the CT…", max_entries=2)
def _projections(subject: str, recon_dir: str, cfg_key: str, ends: tuple) -> dict:
    return pm.projections(_ct(subject, recon_dir, cfg_key), np.array(ends).reshape(-1, 3), brain_margin_mm=3.0)


@st.cache_data(show_spinner="Loading the brain surface…", max_entries=2)
def _brain_mesh(subject: str, recon_dir: str, cfg_key: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pial surfaces in T1 scanner RAS, simplified for display (3 mm clustering). Empty when none can be read."""
    from urneuro import freesurfer_io as fsio
    from urneuro.figure_qc.visualization import decimate_cluster
    ct = _ct(subject, recon_dir, cfg_key)
    out = []
    for hemi in ("lh", "rh"):
        path, _ = fsio.resolve_surface(recon_dir, hemi, "pial")
        if path is None:
            continue
        surf = fsio.read_surface(path)
        V, F = decimate_cluster(ct.to_scanner(surf.vertices), surf.faces, 3.0)
        out.append((V, F))
    return out


def _rotate_figure(subject, recon_dir, cfg_key, lines, check, show_brain):
    """Rotatable 3D view: metal from the CT inside the brain, the fitted lines, and optionally the pial surface."""
    ends = tuple(np.r_[[l.deep for l in lines], [l.entry for l in lines]].round(1).ravel())
    M = _projections(subject, recon_dir, cfg_key, ends)["metal"]
    fig = go.Figure()
    if show_brain:
        for V, F in _brain_mesh(subject, recon_dir, cfg_key):
            fig.add_trace(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=F[:, 0], j=F[:, 1], k=F[:, 2],
                                    color="#9aa0a8", opacity=0.12, hoverinfo="skip", showscale=False,
                                    lighting=dict(ambient=0.9, diffuse=0.2, specular=0.0)))
    fig.add_trace(go.Scatter3d(x=M[:, 0], y=M[:, 1], z=M[:, 2], mode="markers", hoverinfo="skip",
                               marker=dict(size=1.6, color="#f2f2f2", opacity=0.75), name="CT metal"))
    for l in lines:
        flag = l.index in check
        col = "#e08a2e" if flag else "#7fb3e6"
        fig.add_trace(go.Scatter3d(
            x=[l.deep[0], l.entry[0]], y=[l.deep[1], l.entry[1]], z=[l.deep[2], l.entry[2]],
            mode="lines+markers+text", text=[str(l.index), ""], textposition="middle left",
            textfont=dict(color=col, size=13), marker=dict(size=[4, 0], color=col),
            line=dict(color=col, width=6 if flag else 4), opacity=0.9 if flag else 0.6,
            hovertemplate=f"line {l.index}, {l.length_mm:.1f} mm<br>deep end {l.deep_region}<extra></extra>"))
    lo, hi = (M.min(0), M.max(0)) if len(M) else (np.full(3, -70.0), np.full(3, 70.0))
    c, r = (lo + hi) / 2, (hi - lo) / 2 + 25
    tags = [("R", c + [r[0], 0, 0]), ("L", c - [r[0], 0, 0]), ("A", c + [0, r[1], 0]), ("P", c - [0, r[1], 0]),
            ("S", c + [0, 0, r[2]]), ("I", c - [0, 0, r[2]])]
    fig.add_trace(go.Scatter3d(x=[t[1][0] for t in tags], y=[t[1][1] for t in tags], z=[t[1][2] for t in tags],
                               mode="text", text=[t[0] for t in tags], hoverinfo="skip",
                               textfont=dict(color="#9aa0a8", size=14, family="IBM Plex Mono, monospace")))
    hidden = dict(visible=False, showbackground=False)
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)",
                      scene=dict(xaxis=hidden, yaxis=hidden, zaxis=hidden, aspectmode="data", bgcolor="#0e0f11",
                                 camera=dict(eye=dict(x=1.4, y=0.9, z=0.6))))
    return fig


def _projection_figure(subject, recon_dir, cfg_key, lines, check):
    """Front, side and top maximum-intensity projections of the CT with the fitted lines drawn on them."""
    from plotly.subplots import make_subplots
    ends = tuple(np.r_[[l.deep for l in lines], [l.entry for l in lines]].round(1).ravel())
    P = _projections(subject, recon_dir, cfg_key, ends)
    top = max(_ct(subject, recon_dir, cfg_key).top, 2500.0)
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.04, subplot_titles=[v[0] for v in pm.VIEWS])
    side = {0: ("L", "R"), 1: ("P", "A"), 2: ("I", "S")}     # low and high end of each RAS axis
    for c, (name, _, h, v) in enumerate(pm.VIEWS, start=1):
        img = np.clip((P["mip"][name] - 200) / (top - 200), 0, 1)
        xs = P["origin"][h] + P["step"] * np.arange(img.shape[1])
        ys = P["origin"][v] + P["step"] * np.arange(img.shape[0])
        fig.add_trace(go.Heatmap(z=img, x=xs, y=ys, colorscale="gray", showscale=False, hoverinfo="skip"),
                      row=1, col=c)
        for l in lines:
            flag = l.index in check
            col = "#e08a2e" if flag else "#7fb3e6"
            fig.add_trace(go.Scatter(
                x=[l.deep[h], l.entry[h]], y=[l.deep[v], l.entry[v]], mode="lines+markers+text",
                line=dict(color=col, width=2 if flag else 1.2), marker=dict(size=[6, 0], color=col),
                opacity=0.9 if flag else 0.55,
                text=[str(l.index), ""], textposition="middle left", textfont=dict(color=col, size=12),
                hovertemplate=f"line {l.index}, {l.length_mm:.1f} mm<br>deep end {l.deep_region}<extra></extra>",
                showlegend=False), row=1, col=c)
        ax = "" if c == 1 else str(c)
        fig.update_layout({f"xaxis{ax}": dict(showgrid=False, zeroline=False, showticklabels=False,
                                              title=dict(text=f"{side[h][0]}  ←  →  {side[h][1]}", font=dict(size=11))),
                           f"yaxis{ax}": dict(showgrid=False, zeroline=False, showticklabels=False,
                                              scaleanchor=f"x{ax}", scaleratio=1, constrain="domain",
                                              title=dict(text=f"{side[v][0]}  ←  →  {side[v][1]}", font=dict(size=11)))})
    fig.update_layout(height=420, margin=dict(l=24, r=0, t=28, b=24),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


ct = _ct(S, str(rec.recon_dir), str(st.session_state.get("config_path")))
st.caption(f"CT voxel {np.round(ct.voxel_mm, 2).tolist()} mm, brightest metal {ct.top:.0f}"
           + (" (low ceiling: shafts may saturate, their contacts are then estimated)" if ct.top < 4000 else ""))

# ---------------------------------------------------------------------------------------------------- 1
st.subheader("1. Find shafts in the CT")
if st.button("Find shafts", type="primary"):
    with st.spinner("Fitting straight lines to the metal inside the brain…"):
        state["lines"] = pm.find_shaft_lines(ct)
        state.pop("placements", None)
        state.pop("naming", None)                       # new lines: name them again
lines = state.get("lines")
if not lines:
    st.info(f"{len(plan)} shafts planned from the EDF ({sum(p.n for p in plan)} contacts). Press **Find shafts**.")
    st.stop()
lt = pd.DataFrame([dict(line=l.index, length_mm=round(l.length_mm, 1), deep_end=l.deep_region, entry=l.entry_region)
                   for l in lines])
SHORT_MM = 20.0
check = {l.index for l in lines if l.length_mm < SHORT_MM or l.deep_region in ("Unknown", "?")}
st.write(f"**{len(lines)} lines** found for **{len(plan)} planned shafts**"
         + ("" if len(lines) == len(plan) else ": counts differ, check for merged or split shafts"))
cfg_key = str(st.session_state.get("config_path"))
show_brain = st.toggle("Show brain surface", value=True, key="pl_brain",
                       help="The pial surface, see-through, for orientation. Display only.")
st.plotly_chart(_rotate_figure(S, str(rec.recon_dir), cfg_key, lines, check, show_brain), width="stretch",
                config={"displaylogo": False})
st.caption("Drag to rotate, scroll to zoom. White points are CT metal inside the brain; each fitted line is drawn "
           "through them, numbered at its deep end.")
st.plotly_chart(_projection_figure(S, str(rec.recon_dir), str(st.session_state.get("config_path")), lines, check),
                width="stretch", config={"displaylogo": False})
st.caption("The CT seen from the front, the side and the top, showing the brightest voxel along each view: metal is "
           "white, bone grey. Metal outside the brain (scalp wires, bolts) is dimmed. Each fitted line is drawn on top, numbered at its deep end. "
           + (f"**Check {', '.join(str(i) for i in sorted(check))}** (orange): shorter than {SHORT_MM:.0f} mm or "
              "deep end outside a labelled brain region, so possibly a piece of a split shaft or metal that is not a "
              "contact. " if check else "")
           + "A line with no white metal under it, or one bright track with two lines on it, points to a merge or "
             "split.")
ui.df(lt.assign(check=lt["line"].map(lambda i: "check" if i in check else "")), height=240)

# ---------------------------------------------------------------------------------------------------- 2
st.subheader("2. Name the shafts")
ref, ref_src = load_reference(S, yael_meta, ct)
if "naming" not in state or "checked" not in state["naming"].columns:
    rows = pm.assign_from_reference(lines, plan, ref, ref_src) if ref else pm.suggest(ct, lines, plan)
    nm0 = pd.DataFrame(rows)
    nm0["checked"] = nm0["confidence"].isin(["validated", "high"])
    state["naming"] = nm0
nm = state["naming"]
if ref:
    st.success(f"Lines assigned from the {ref_src}: each letter gets the CT line its validated contacts lie on. "
               "No guessing; nothing is written back.")
else:
    st.caption("Suggested from this subject's own implant map (targets.tsv: target, entry, side), line length and "
               "front-to-back order. On 7 earlier subjects this was right for 74 of 88 shafts, and most misses were "
               "marked low: **check every row that is not high confidence on the CT views above, fix ct_line if "
               "needed, and tick checked**.")
edited = st.data_editor(
    nm[["shaft", "contacts", "ct_line", "confidence", "checked", "reason"]], hide_index=True, width="stretch",
    disabled=["shaft", "contacts", "confidence", "reason"], key=f"naming_editor_{S}",
    column_config={"ct_line": st.column_config.SelectboxColumn("ct_line", options=[l.index for l in lines], required=False),
                   "checked": st.column_config.CheckboxColumn("checked", help="Ticked once you have confirmed this "
                                                              "line on the CT views. Required before placing.")})
dups = edited["ct_line"].dropna()[edited["ct_line"].dropna().duplicated()]
if len(dups):
    st.error(f"CT line(s) {sorted(set(int(x) for x in dups))} assigned to more than one shaft.")
unchecked = edited.loc[~edited["checked"].fillna(False).astype(bool), "shaft"].tolist()
if unchecked:
    st.warning(f"Confirm before placing: **{', '.join(unchecked)}** (tick checked once the line is right).")
assign = {r.shaft: int(r.ct_line) for r in edited.itertuples() if pd.notna(r.ct_line)}

# ---------------------------------------------------------------------------------------------------- 3
st.subheader("3. Place every contact")
if st.button("Place contacts", type="primary", disabled=bool(len(dups)) or not assign or bool(unchecked)):
    adj = state.setdefault("adjust", {})
    with st.spinner("Fitting each shaft's contact pattern to the CT…"):
        state["placements"] = {p.shaft: pm.place_shaft(ct, lines[assign[p.shaft]].deep, lines[assign[p.shaft]].entry,
                                                       p.n, p.shaft, adj.get(p.shaft)) for p in plan if p.shaft in assign}
    state["assign"] = dict(assign)
    state.setdefault("review", {})
pls = state.get("placements")
if not pls:
    st.stop()
if state.get("assign") != assign:
    st.warning("Shaft names changed since placing: press **Place contacts** again.")
summary = pd.DataFrame([dict(shaft=s, contacts=p.n, ct_line=state["assign"].get(s), method=p.method,
                             tip_offset_mm=p.tip_offset_mm, pitch_mm=p.pitch_mm, contrast=p.contrast,
                             review=state["review"].get(s, "not reviewed")) for s, p in pls.items()])
saved_csv = yael_meta / "electrodes.csv" if yael_meta else None
if saved_csv is not None and saved_csv.exists():
    vs = export.compare_to_saved(export.placement_table(S, pls, plan, ct, state["assign"]), saved_csv)
    summary = summary.merge(vs[["shaft", "median_mm"]].rename(columns={"median_mm": "vs_saved_yael_mm"}),
                            on="shaft", how="left")
    off = vs.loc[~vs["agrees"], "shaft"].tolist()
    if off:
        st.error(f"**{', '.join(off)}** sit more than {export.SAVED_AGREE_MM:.0f} mm from {S}'s saved YAEL "
                 "localization (vs_saved_yael_mm, median per contact): most likely matched to another shaft's CT "
                 "line. Fix ct_line in step 2 before trusting them. The saved localization is not changed by this page.")
    else:
        st.success(f"Every shaft is within {export.SAVED_AGREE_MM:.0f} mm of {S}'s saved YAEL localization.")
ui.df(summary)
n_est = int(sum(p.estimated for p in pls.values()))
if n_est:
    st.warning(f"{n_est} shaft(s) estimated because the CT is saturated along them: review those first.")

def _yael_button(label: str, key: str, primary: bool = False) -> None:
    """One click: start YAEL here if it is not running, then open it in the configured browser (a new tab)."""
    if yael.command() is None and not yael.running():
        st.caption("YAEL needs R and the rave package on this computer.")
        return
    if st.button(label, key=key, type="primary" if primary else "secondary",
                 help="Opens YAEL (RAVE's electrode localization) on this computer, starting it first if needed "
                      "(about 20 s). Local only: 127.0.0.1."):
        with st.spinner("Starting YAEL…" if not yael.running() else "Opening YAEL…"):
            ok = yael.ensure_running(Path(out) / "yael.log")
        if not ok:
            st.error(f"YAEL did not start. See {Path(out) / 'yael.log'}.")
            return
        ui._cfg.clear()                              # re-read the config, so a new yael_browser applies now
        browser = (ui.cfg().get("electrodes", {}) or {}).get("yael_browser")
        try:
            yael.open_in_browser(yael.url(), browser)
            loc = yael.where(yael_meta)
            st.toast(f"YAEL opened{' in ' + browser if browser else ''}: Electrode localization, project "
                     f"{loc[0] if loc else '?'}, subject {loc[1] if loc else S}.")
        except Exception as e:                       # noqa: BLE001 - show any launcher failure with the address
            st.warning(f"Could not open a browser ({e}). YAEL is at {yael.url()}")


# ---------------------------------------------------------------------------------------------------- 4
st.subheader("4. Review each shaft on the CT")
order = sorted(pls, key=lambda s: (not pls[s].estimated, list(pls).index(s)))
shaft = st.selectbox("Shaft", order, format_func=lambda s: f"{s} ({pls[s].n} contacts, {state['review'].get(s, 'not reviewed')}"
                     + (", estimated)" if pls[s].estimated else ")"))
plot_box = st.container()                 # filled after the adjustments below, so the plot shows their result
with st.expander("Adjust this shaft", expanded=shaft in state.get("adjust", {})):
    pl0 = pls[shaft]
    prev = state.setdefault("adjust", {}).get(shaft) or Adjust()
    a1, a2, a3 = st.columns(3)
    shift = a1.slider("Move whole shaft (mm, + = towards the surface)", -5.0, 5.0, float(prev.tip_shift_mm), 0.1,
                      key=f"shift_{shaft}")
    pitch = a2.number_input("Spacing (mm, 0 = fit)", 0.0, 6.0, float(prev.pitch_mm or 0.0), 0.05, key=f"pitch_{shaft}")
    pats = {"fit automatically": None, "even": (1, pl0.n, 0.0)}
    for g, m in ((2, 5), (3, 5), (2, 6), (3, 6), (3, 4), (2, 8)):
        if g * m == pl0.n:
            pats[f"{g} groups of {m}"] = (g, m, 13.1)
    names = list(pats)
    prev_name = next((k for k, v in pats.items() if v and prev.pattern and v[:2] == prev.pattern[:2]), names[0])
    pat_name = a3.selectbox("Contact pattern", names, index=names.index(prev_name), key=f"pat_{shaft}")
    gap = a3.number_input("Gap between groups (mm, centre to centre)", 5.0, 20.0,
                          float(prev.pattern[2]) if prev.pattern and prev.pattern[0] > 1 else 13.1, 0.1,
                          key=f"gap_{shaft}") if pats[pat_name] and pats[pat_name][0] > 1 else None
    pat = pats[pat_name]
    if pat and gap:
        pat = (pat[0], pat[1], gap)
    st.markdown("**Move single contacts**")
    moves0 = list(prev.nudge_mm or (0.0,) * pl0.n)
    ed = st.data_editor(
        pd.DataFrame({"contact": [f"{shaft}{k + 1}" for k in range(pl0.n)],
                      "at_mm": np.round(pl0.contact_t - pl0.onset_mm, 2), "move_mm": moves0}),
        hide_index=True, width="stretch", key=f"nudge_{shaft}", disabled=["contact", "at_mm"],
        column_config={"at_mm": st.column_config.NumberColumn("at (mm from the tip)", format="%.2f"),
                       "move_mm": st.column_config.NumberColumn("move (mm, + = towards the surface)",
                                                                min_value=-6.0, max_value=6.0, step=0.1, format="%.1f")})
    moves = tuple(float(x) if pd.notna(x) else 0.0 for x in ed["move_mm"])
    adj = Adjust(tip_shift_mm=shift, pitch_mm=pitch or None, pattern=pat,
                 nudge_mm=moves if any(moves) else None)
    def _same(a, b):                      # field by field, so settings saved before a code reload still compare
        return all(getattr(a, f, None) == getattr(b, f, None) for f in ("tip_shift_mm", "pitch_mm", "pattern", "nudge_mm"))
    if not _same(adj, prev):              # any change re-places the shaft at once; no button needed
        ln = lines[state["assign"][shaft]]
        pls[shaft] = pm.place_shaft(ct, ln.deep, ln.entry, pl0.n, shaft, adj)
        if _same(adj, Adjust()):
            state["adjust"].pop(shaft, None)
        else:
            state["adjust"][shaft] = adj
        if state["review"].pop(shaft, None):
            st.info("Changed after review, so this shaft's decision was cleared: accept or flag it again.")
    st.caption("Changes apply as you make them. Moved contacts are only re-centred sideways, so your moves stay. "
               "Set everything back to 0 and fit automatically to undo.")
pl = pls[shaft]
with plot_box:
    img, t, s_mm, ck = pm.shaft_slice(ct, pl)
    hi = max(float(np.percentile(img, 99.5)), 1.0)
    fig = go.Figure(go.Heatmap(z=np.clip(img, -200, hi), x=t, y=s_mm, colorscale="gray", showscale=False))
    fig.add_trace(go.Scatter(x=ck[:, 0], y=ck[:, 1], mode="markers+text", text=[f"{shaft}{k + 1}" for k in range(pl.n)],
                             textposition="top center", textfont=dict(color="#8fd1ad", size=10),
                             marker=dict(size=11, color="rgba(0,0,0,0)", line=dict(color="#8fd1ad", width=2))))
    fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="black",
                      xaxis=dict(title="mm along the shaft (deep → surface)", showgrid=False, zeroline=False),
                      yaxis=dict(scaleanchor="x", title="mm", showgrid=False, zeroline=False))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{pl.method}. Each circle should sit on its own bright contact. Profile contrast {pl.contrast:.2f}.")


def _set_reviewer():
    st.session_state["reviewer"] = st.session_state.get("pl_reviewer", "").strip()


who = st.session_state.get("reviewer")
if not who:
    st.text_input("Reviewer name", key="pl_reviewer", on_change=_set_reviewer, placeholder="Your name",
                  help="Recorded with each Accept or Needs work. Same as the Reviewer box in the sidebar.")
r1, r2, r4, r3 = st.columns([1, 1, 1.2, 2.8], vertical_alignment="center")
if r1.button("Accept shaft", disabled=not who):
    state["review"][shaft] = f"accepted by {who}"; st.rerun()
if r2.button("Needs work", disabled=not who):
    state["review"][shaft] = f"flagged by {who}"; st.rerun()
with r4:
    _yael_button("Open in YAEL", "yael_review")
r3.caption(f"Reviewing as **{who}** (change it in the sidebar)." if who else
           "Type your name above to turn on Accept shaft and Needs work.")

needs = [k for k, v in state["review"].items() if v.startswith("flagged")]
if needs:
    with st.container(border=True):
        st.markdown(f"**Fix by hand: {', '.join(needs)}**")
        h1, h2 = st.columns(2)
        with h1:
            st.markdown("**Here in Urneuro**")
            st.caption("Pick the shaft above, open **Adjust this shaft**, and move the whole shaft or single contacts. "
                       "The CT strip updates as you type. Then accept it.")
        with h2:
            st.markdown("**In YAEL**")
            loc = yael.where(yael_meta)
            _yael_button("Open in YAEL", "yael_fix", primary=True)
            st.caption(
                ("1. This subject already has a saved YAEL localization: YAEL opens with it.  \n" if
                 (yael_meta and (yael_meta / "electrodes.csv").exists()) else
                 "1. In step 5 press **Fill YAEL plan**, so YAEL opens with these positions as a starting point.  \n")
                + f"2. In YAEL: **Electrode localization**, project **{loc[0] if loc else '?'}**, subject "
                f"**{loc[1] if loc else S}**. Fix {', '.join(needs)}, then **Save to subject**.  \n"
                "3. Back here, press **Fix YAEL channel numbers after saving** in step 5.")

# ---------------------------------------------------------------------------------------------------- 5
st.subheader("5. Export")
accepted = sum(v.startswith("accepted") for v in state["review"].values())
st.write(f"{accepted} of {len(pls)} shafts accepted.")
table = export.placement_table(S, pls, plan, ct, state["assign"], state["review"])
e1, e2, e3 = st.columns(3)
if e1.button("Save placement table"):
    p = export.write_placement(cfg, out, table, summary, [plan_tsv, Path(paths["ct_raw"]), Path(paths["ct_ijk_to_mr_ras"])],
                               {"assign": state["assign"], "adjust": {k: vars(v) for k, v in state.get("adjust", {}).items()}})
    st.success(f"Wrote {p} (contacts in FreeSurfer tkrRAS with their EDF channels).")
yplan = yael_meta / "electrodes_unsaved.csv" if yael_meta else None
n_reviewed = sum(v.startswith(("accepted", "flagged")) for v in state["review"].values())
has_saved = bool(saved_csv is not None and saved_csv.exists())
if e2.button("Fill YAEL plan", disabled=has_saved or not (yplan and yplan.exists()) or n_reviewed < len(pls),
             help=(f"Off: {S} already has a saved YAEL localization, and filling the plan would put these automatic "
                   "positions over it in YAEL." if has_saved else
                   "Writes the positions into YAEL's electrodes_unsaved.csv (backup kept). Needs every shaft accepted "
                   "or marked Needs work; those marked Needs work go in as a starting point to fix in YAEL.")):
    b = export.write_yael_plan(yplan, table)
    st.success(f"YAEL plan filled; backup {b.name}. In YAEL: Refresh file list, Load subject, then per shaft "
               "Re-compute FreeSurfer labels, Stage, Save to subject. Then come back for the channel fix.")
if e3.button("Fix YAEL channel numbers after saving", disabled=not (yael_meta and (yael_meta / "electrodes.csv").exists()),
             help="YAEL numbers out-of-order shafts by sorted channel; this sets every saved contact to its EDF channel."):
    res = export.fix_yael_channels(yael_meta, plan)
    st.success("Nothing to fix: every saved contact already has its EDF channel." if not res["changed"] else
               f"Renumbered {res['changed']} contacts {res['mapping']}; backups {[Path(x).name for x in res['backups']]}")
ui.download_file(out / "placement.csv", "Download placement.csv")
