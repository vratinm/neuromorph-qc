"""Page 0: Demo: a step-by-step walkthrough on one example, what the app can do today, and proposed uses.

Interface only: file checks and tables come from urneuro.demo_walkthrough; the text from urneuro.demo_content.
Files opened here are read in memory and never saved.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from urneuro import demo_content as dc
from urneuro import demo_walkthrough as dw
from urneuro import longitudinal_figures as lf
from urneuro import ui
from urneuro.asymmetry import LI_CONVENTION
from urneuro.regions import LOBE_ORDER

st.title("Demo")
ui.guide("demo")
cfg = ui.cfg()
st.markdown("A short tour of Urneuro on one example: open a file, check it, measure it, compare two scans. "
            "Then what the app does today, and where it could go. **Research use only; not for clinical decisions.**")

t_walk, t_cap, t_fut, t_talk = st.tabs(["Walkthrough", "Capabilities", "Future applications", "Talk track"])

HEMI_NAME = {"lh": "Left", "rh": "Right"}
# Chart text, grid and axis colours are left to Streamlit's chart theme, so they follow a light/dark switch at once
# (the page does not rerun on a switch). The marks use mid tones that read on both backgrounds.
MARK, GREY, ACCENT = "#6b6480", "#9aa0a8", "#6a4c9c"
LINE, ZERO = "rgba(128,128,128,.35)", "rgba(128,128,128,.9)"
MONO = "IBM Plex Mono, ui-monospace, monospace"
# Thickness on the cortex in one hue, pale blue-grey (thin) to navy (thick); readable on either theme.
THICK_SCALE = [[i / 7, c] for i, c in enumerate(
    ["#e4e0ee", "#ccc4df", "#b6acd1", "#a495c3", "#836eaa", "#684c96", "#5b3b8d", "#4e2a84"])]


def step(n: int, title: str):
    box = st.container(border=True)
    box.markdown(f"<span class='mk'>Step {n}</span><span class='ttl'>{title}</span>", unsafe_allow_html=True)
    return box


def region_order(table: pd.DataFrame) -> list[str]:
    lobe_rank = {lobe: i for i, lobe in enumerate(LOBE_ORDER)}
    r = table.drop_duplicates("region").assign(_l=lambda d: d["lobe"].map(lobe_rank).fillna(99))
    return r.sort_values(["_l", "region"])["region"].tolist()


def readout(fig: go.Figure, rows: int, xtitle: str) -> go.Figure:
    """Instrument-style chart: mono ticks with a fine minor scale, hairline grid, one row per region."""
    fig.update_layout(height=20 * rows + 90, margin=dict(l=0, r=8, t=28, b=0), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter Tight, sans-serif", size=12),
                      legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", font=dict(family=MONO, size=11),
                                  bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(font=dict(family=MONO, size=12)))
    fig.update_xaxes(title=dict(text=xtitle, font=dict(family=MONO, size=11)), tickfont=dict(family=MONO, size=11),
                     zeroline=False, showline=True, ticks="outside", ticklen=6,
                     minor=dict(ticks="outside", ticklen=3, showgrid=False))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=12), ticks="", showline=False)
    return fig


def dot_rows(d: pd.DataFrame, x: str, order: list[str], colour_of=None, hover: str = "") -> go.Figure:
    """One row per region: left (filled dot) and right (open dot) joined by a hairline."""
    d = d.assign(name=d["region"].map(dw.region_name))
    names = [dw.region_name(r) for r in order]
    wide = d.pivot_table(index="name", columns="hemisphere", values=x).reindex(names)
    fig = go.Figure()
    if {"lh", "rh"} <= set(wide.columns):
        xs, ys = [], []
        for n, row in wide.iterrows():
            xs += [row["lh"], row["rh"], None]
            ys += [n, n, None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=LINE, width=1.5), hoverinfo="skip",
                                 showlegend=False))
    for h, sym in (("lh", "circle"), ("rh", "circle-open")):
        s = d[d["hemisphere"] == h]
        if len(s):
            col = [colour_of(r) for r in s["region"]] if colour_of else MARK
            fig.add_trace(go.Scatter(x=s[x], y=s["name"], mode="markers", name=HEMI_NAME[h],
                                     marker=dict(symbol=sym, size=8, color=col, line=dict(width=1.5, color=col)),
                                     hovertemplate="%{y}, " + HEMI_NAME[h].lower() + "<br>%{x:" + hover +
                                                   "}<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=names)
    return fig


@st.cache_data(show_spinner="Drawing the cortex…")
def cortex_figure(surface_dir: str, hemi: str, values: dict[str, float], lo: float, hi: float, scale: bool):
    surf = dw.example_surface(surface_dir, hemi)
    if surf is None:
        return None
    V, F, labels, names, _ = surf
    fig = lf.surface_plotly(V, F, labels, names, values, hemi, "lateral", diverging=False, vmin=lo, vmax=hi,
                            units="mm", fmt=".2f", colorscale=THICK_SCALE, height=380,
                            title=f"{HEMI_NAME[hemi]} hemisphere, lateral")
    fig.update_traces(showscale=scale, colorbar=dict(title=dict(text="mm", font=dict(family=MONO, size=11)),
                                                     tickfont=dict(family=MONO, size=11), thickness=8, len=0.7,
                                                     outlinewidth=0))
    eye = fig.layout.scene.camera.eye
    fig.update_layout(title=dict(font=dict(family=MONO, size=11), x=0, y=0.98),
                      hoverlabel=dict(font=dict(family=MONO, size=12)), margin=dict(l=0, r=0, t=28, b=0),
                      paper_bgcolor="rgba(0,0,0,0)",
                      scene_camera_eye=dict(x=eye.x * 0.78, y=eye.y * 0.78, z=eye.z * 0.78))   # fill the panel
    fig.update_traces(lighting=dict(ambient=0.9, diffuse=0.25, specular=0.0, roughness=1.0),
                      selector=dict(type="mesh3d"))
    return fig


# ------------------------------------------------------------------------------------------------ walkthrough
with t_walk:
    public = dw.public_example(cfg)
    examples = ([public] if public else []) + [dw.synthetic_example()]
    OWN = "Open my own files"
    labels = [e.label for e in examples] + [OWN]

    s1 = step(1, "Choose the files")
    choice = s1.radio("Example", labels, key="demo_source", label_visibility="collapsed")
    texts: dict[str, list[tuple[str, str]]] = {"Scan 1": [], "Scan 2": []}
    years = None
    is_synthetic = False
    surface_dir = None
    if choice == OWN:
        s1.markdown("Open FreeSurfer's `lh.aparc.stats` and `rh.aparc.stats` (from a subject's `stats` folder). "
                    "Add the same two files from a later scan to see change.")
        c = s1.columns(2)
        up1 = c[0].file_uploader("Scan 1", type=["stats"], accept_multiple_files=True, key="demo_up1")
        up2 = c[1].file_uploader("Scan 2 (optional)", type=["stats"], accept_multiple_files=True, key="demo_up2")
        years = s1.number_input("Years between the scans (optional)", min_value=0.0, max_value=50.0, value=None,
                                step=0.5, key="demo_years")
        for visit, ups in (("Scan 1", up1), ("Scan 2", up2)):
            texts[visit] = [(u.name, u.getvalue().decode("utf-8", errors="replace")) for u in ups or []]
        s1.caption("Files are read in memory on this computer. Nothing is saved and nothing leaves the computer; "
                   "the app only accepts connections from this computer.")
    else:
        ex = next(e for e in examples if e.label == choice)
        is_synthetic, years, surface_dir = ex.synthetic, ex.years, ex.surface_dir
        (s1.warning if ex.synthetic else s1.info)(ex.about)
        for visit, by_hemi in ex.files.items():
            texts[visit] = [(f"{h}.aparc.stats", p.read_text(errors="replace")) for h, p in by_hemi.items()]
        s1.caption("Files: " + ", ".join(f"{v}: lh.aparc.stats, rh.aparc.stats" for v in ex.files))
        if not public:
            s1.caption("The public example appears here when the ds000174 cohort is configured and on this computer.")

    if not texts["Scan 1"]:
        st.info("Open at least one file for Scan 1 to start.")
    else:
        checked = {v: [dw.check_file(n, t) for n, t in texts[v]] for v in texts if texts[v]}
        s2 = step(2, "Check the files before using any number")
        all_ok = True
        for visit, files in checked.items():
            for f in files:
                with s2.expander(f"{visit}, {f.name}, {'all checks pass' if f.ok else 'FAILED'}",
                                 expanded=not f.ok):
                    ui.df(f.checks)
                all_ok &= f.ok
        tables, problems = {}, []
        for visit, files in checked.items():
            tab, prob = dw.visit_table(files)
            tables[visit] = tab
            problems += [f"{visit}: {p}" for p in prob]
        if problems:
            s2.error("Stopped here. Urneuro does not use files that fail a check: " + "; ".join(problems) + ".")
        else:
            s2.success(f"{sum(len(f) for f in checked.values())} files passed every check.")

        if not problems:
            scan1 = tables["Scan 1"]
            s3 = step(3, "Cortical thickness by region")
            means = dw.hemisphere_means(checked["Scan 1"])
            m = s3.columns(3)
            m[0].metric("Regions", len(scan1), help=f"{scan1.region.nunique()} regions × "
                                                    f"{scan1.hemisphere.nunique()} hemisphere(s)")
            for i, h in enumerate(("lh", "rh"), start=1):
                if h in means:
                    m[i].metric(f"{HEMI_NAME[h]} mean", f"{means[h]:.2f} mm",
                                help="FreeSurfer's whole-hemisphere MeanThickness")
            thick = scan1.loc[scan1.mean_thickness_mm.idxmax()]
            thin = scan1.loc[scan1.mean_thickness_mm.idxmin()]
            lo, hi = float(scan1.mean_thickness_mm.min()), float(scan1.mean_thickness_mm.max())
            brains = {}
            if surface_dir is not None:
                for h in ("lh", "rh"):
                    vals = scan1[scan1.hemisphere == h].set_index("region")["mean_thickness_mm"].to_dict()
                    if vals:
                        brains[h] = cortex_figure(str(surface_dir), h, vals, lo, hi, scale=(h == "rh"))
            if brains and all(f is not None for f in brains.values()):
                cols = s3.columns(len(brains))
                for c, (h, f) in zip(cols, brains.items()):
                    c.plotly_chart(f, width="stretch", key=f"demo_cortex_{h}")
                which = dw.example_surface(surface_dir, "lh")[4]
                where = "outer (pial) surface" if which == "pial" else "grey–white boundary surface"
                s3.caption("Scan 1 thickness, one value per region, drawn on this participant's own brain: the "
                           f"{where} of the template FreeSurfer's longitudinal stream builds from both scans. "
                           "Darker is thicker. Drag to turn the brain; hover for a region's value.")
            d = scan1
            order = region_order(d)
            fig = readout(dot_rows(d, "mean_thickness_mm", order, hover=".2f"), len(order),
                          "Average thickness (mm)")
            s3.plotly_chart(fig, width="stretch", key="demo_thk")
            s3.caption(f"Every region, grouped by lobe ({', '.join(LOBE_ORDER)}). Filled dot left, open dot right. "
                       f"Thickest: {dw.region_name(thick.region).lower()} ({HEMI_NAME[thick.hemisphere].lower()}, "
                       f"{thick.mean_thickness_mm:.2f} mm); thinnest: {dw.region_name(thin.region).lower()} "
                       f"({HEMI_NAME[thin.hemisphere].lower()}, {thin.mean_thickness_mm:.2f} mm). Healthy regions "
                       "differ a lot, so compare a region with itself (left vs right, over time, across people), "
                       "not with other regions.")

            s4 = step(4, "Left vs right")
            a = dw.asymmetry(scan1)
            if a["laterality_index"].notna().sum() == 0:
                s4.info("Needs both hemispheres from the same scan.")
            else:
                top = a.dropna(subset=["laterality_index"])
                top = top.loc[top.laterality_index.abs().sort_values(ascending=False).index]
                s4.markdown(f"Median difference between sides: **{a.absolute_difference_mm.median():.2f} mm**. "
                            "Largest differences:")
                with s4:
                    t5 = top.head(5)[["region", "left_thickness_mm", "right_thickness_mm", "absolute_difference_mm",
                                      "laterality_index"]].assign(region=lambda t: t["region"].map(dw.region_name))
                    mm = st.column_config.NumberColumn
                    ui.df(t5, column_config={"region": "Region", "left_thickness_mm": mm("Left (mm)", format="%.3f"),
                                             "right_thickness_mm": mm("Right (mm)", format="%.3f"),
                                             "absolute_difference_mm": mm("Difference (mm)", format="%.3f"),
                                             "laterality_index": mm("LI", format="%+.3f")})
                s4.caption(LI_CONVENTION + ". Small differences between sides are normal; the app has no "
                           "reference range.")

            s5 = step(5, "Change between two scans")
            if "Scan 2" not in tables:
                s5.info("Add the same files from a later scan to see change.")
            else:
                ch = dw.change_table(scan1, tables["Scan 2"], years)
                per_year = years is not None and years > 0
                col = "change_mm_per_year" if per_year else "change_mm"
                unit = "mm/yr" if per_year else "mm"
                m = s5.columns(4)
                m[0].metric("Regions", len(ch), help="Regions present at both scans")
                m[1].metric("Thinner", int((ch.change_mm < 0).sum()), help="Regions thinner at scan 2")
                m[2].metric("Thicker", int((ch.change_mm > 0).sum()), help="Regions thicker at scan 2")
                m[3].metric("Median change", f"{ch[col].median():+.3f} {unit}", help="Median change across regions")
                by_region = ch.groupby("region")[col].mean().sort_values()
                most = set(by_region.head(5).index[by_region.head(5) < 0])
                order = by_region.index.tolist()
                fig = readout(dot_rows(ch, col, order, colour_of=lambda r: ACCENT if r in most else GREY,
                                       hover="+.3f"), len(order), f"Change ({unit}); left of 0 = thinner")
                fig.add_vline(x=0, line_width=1, line_color=ZERO)
                s5.plotly_chart(fig, width="stretch", key="demo_change")
                s5.caption("Sorted from most thinning (top) to most thickening. Navy marks the five regions that "
                           "thinned most on average across both sides; filled dot left, open dot right.")
                if ch.attrs.get("missing_at_one_scan"):
                    s5.caption("Left out (missing at one scan): " + ", ".join(ch.attrs["missing_at_one_scan"]))
                if is_synthetic:
                    s5.warning("SYNTHETIC: the change was put in on purpose, so this only shows the app recovers it.")
                elif choice == OWN:
                    s5.warning("One person's change is not a finding. If the two scans were processed separately "
                               "rather than with FreeSurfer's longitudinal stream, the change is noisier.")
                else:
                    s5.warning("One person's change is not a finding. This participant's scan settings changed "
                               "between visits, so part of this change comes from the scanner. In the full cohort "
                               "(Longitudinal Analytics) the defensible comparison is between groups.")

            s6 = step(6, "Save the table")
            out = scan1.drop(columns="subject")
            if "Scan 2" in tables:
                out = out.merge(dw.change_table(scan1, tables["Scan 2"], years)
                                [["hemisphere", "region", "scan2_mm", "change_mm", "change_mm_per_year"]],
                                on=["hemisphere", "region"], how="left")
            s6.download_button("Download regional_thickness_demo.csv", out.to_csv(index=False).encode(),
                               file_name="regional_thickness_demo.csv", key="demo_dl")
            s6.caption("Built in memory from the files above. The full pages save tables to the outputs folder with "
                       "a record of inputs, settings and versions.")

    s7 = step(7, "What the full app adds")
    for page, title, what in [
        ("pages/thickness.py", "Cortical Thickness", "each region recalculated, plus a 3D map"),
        ("pages/freesurfer_qc.py", "FreeSurfer QC", "automated checks, slice viewer, reviewer decisions"),
        ("pages/electrode_mapping.py", "Electrode Mapping", "thickness under each SEEG contact"),
        ("pages/longitudinal_research.py", "Longitudinal Analytics",
         "the 39-person cohort: group comparison and whole-brain maps"),
    ]:
        s7.page_link(page, label=f"{title}: {what}", icon=":material/arrow_forward:")

# ------------------------------------------------------------------------------------------------ capabilities
with t_cap:
    st.markdown("What Urneuro does **today**. Each card says how it was checked and where it stops.")
    k = st.columns(4)
    k[0].metric("Capabilities", len(dc.CAPABILITIES))
    k[1].metric("Real data", sum(c["status"] == dc.REAL for c in dc.CAPABILITIES), help=dc.REAL)
    k[2].metric("Public data", sum(c["status"] == dc.PUBLIC for c in dc.CAPABILITIES), help=dc.PUBLIC)
    k[3].metric("Tests pass", f"{dc.TESTS_PASSED[0]}", help=f"Automated tests on synthetic data (pytest, "
                                                            f"{dc.TESTS_PASSED[1]})")
    cols = st.columns(2)
    for i, c in enumerate(dc.CAPABILITIES):
        box = cols[i % 2].container(border=True)
        box.markdown(f"<span class='mk'>{c['status']}</span><span class='ttl'>{c['name']}</span>",
                     unsafe_allow_html=True)
        box.markdown(f"{c['what']}\n\n**How it was checked:** {c['evidence']}\n\n**Limit:** {c['limit']}")
        box.page_link(c["page"], label="Open page", icon=":material/arrow_forward:")
    st.subheader("Known gaps")
    st.markdown("\n".join(f"- {g}" for g in dc.KNOWN_GAPS))

# ------------------------------------------------------------------------------------------------ future
with t_fut:
    st.warning("**Proposals, not features.** Nothing on this tab is built or validated. Each card says what already "
               "exists and what is still missing.")
    cols = st.columns(2)
    for i, f in enumerate(dc.FUTURE):
        box = cols[i % 2].container(border=True)
        box.markdown(f"<span class='mk'>{dc.PROPOSED}</span><span class='ttl'>{f['name']}</span>",
                     unsafe_allow_html=True)
        box.markdown(f"{f['question']}\n\n**Already exists:** {f['exists']}\n\n**Missing:** {f['missing']}")

# ------------------------------------------------------------------------------------------------ talk track
with t_talk:
    st.markdown("A suggested order for about four minutes. Turn off **Guided tour** in the sidebar first, so the "
                "tour panel is hidden.")
    for i, (title, say) in enumerate(dc.TALK_TRACK, start=1):
        st.markdown(f"**{i}. {title}**  \n{say}")
