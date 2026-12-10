"""Page: Structure and function. Baseline cortical thickness against interictal spiking, one MRI per patient.

Statistics: src/urneuro/structure_function/stats.py. Figures: src/urneuro/structure_function/figures.py.
Writes only to outputs/ (figure exports and the disc radius check).
"""

from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from urneuro import ui
from urneuro.config import output_dir, output_root
from urneuro.structure_function import figures as sff
from urneuro.structure_function import inputs, registry
from urneuro.structure_function import stats as sfstats
from urneuro.structure_function import synthetic as sfsyn

st.title("Structure and function")
ui.guide("structure_function")
cfg = ui.cfg()

REAL, SYNTH = "Configured patients", "SYNTHETIC demonstration cohort"


@st.cache_data(show_spinner="Building the SYNTHETIC cohort…")
def _synthetic(n: int, seed: int, effect: float) -> dict:
    return sfsyn.sf_cohort(n_patients=n, seed=seed, effect=effect)


@st.cache_data(show_spinner="Reading contacts and spike counts…", ttl=600)
def _real(path_key: str | None, subjects: tuple[str, ...]) -> dict:
    contacts = inputs.contact_table(cfg, list(subjects))
    counts, problems = inputs.spike_counts(cfg, list(subjects), contacts if len(contacts) else None)
    radii = sfstats.load_radius_sensitivity(cfg, list(subjects))
    return {"contacts": contacts, "counts": counts, "problems": problems, "radii": radii}


@st.cache_data(show_spinner="Fitting the models (bootstrap, mixed model, count model)…")
def _analyse(contacts: pd.DataFrame, counts: pd.DataFrame, radii: pd.DataFrame, seed: int, synthetic: bool) -> dict:
    return sfstats.analyse(contacts, counts, radii=radii if len(radii) else None, n_boot=2000, seed=seed,
                           synthetic=synthetic)


for f in st.session_state.pop("sf_open_figures", []):     # figures from the previous run
    plt.close(f)
bundles: dict[str, sff.SFBundle] = {}


def show(b: sff.SFBundle) -> None:
    st.pyplot(b.fig, clear_figure=False)
    bundles[b.name] = b
    st.session_state.setdefault("sf_open_figures", []).append(b.fig)


def tested(title: str, body: str) -> None:
    with st.expander(title):
        st.markdown(body)


# ------------------------------------------------------------------------------------------------ data
records = ui.registry()
subjects = tuple(r.subject for r in records)
real = _real(str(st.session_state.get("config_path")), subjects) if subjects else None
has_real = real is not None and len(real["contacts"]) > 0
c0 = st.columns([2, 1.2])
source = c0[0].radio("Data", [REAL, SYNTH], index=0 if has_real else 1, key="sf_source", horizontal=True)
anonymise = c0[1].toggle("Show patients as Patient 1, 2, …", value=True, key="sf_anon",
                         help="Figures and exported tables use Patient 1..n (sorted by patient ID) instead of IDs.")

if source == SYNTH:
    s1 = st.columns(3)
    n_pat = s1[0].slider("SYNTHETIC patients", 4, 15, 8, key="sf_n")
    seed = int(s1[1].number_input("Seed", 0, 10_000, 0, key="sf_seed"))
    effect = float(s1[2].number_input("Injected effect (log rate per region-relative SD; 0 = none)", -1.0, 1.0,
                                      -0.3, 0.1, format="%.1f", key="sf_effect"))
    data = _synthetic(n_pat, seed, effect)
    contacts, counts, radii, problems = data["contacts"], data["counts"], data["radii"], []
    is_synth = True
    st.warning(f"**{sfsyn.SYNTHETIC_LABEL}.** Every contact, spike count and surface on this view was generated, "
               f"with a known within-region effect of {effect:+.1f} (0 means none) and a deliberate region "
               "confound (thicker regions spike more). It shows what the analysis does and that it recovers what "
               "was put in. It is never a result.")
else:
    if not ui.need(has_real, "No patient has mapped electrode contacts yet. Map them on the Electrode Mapping "
                   "page, or choose the SYNTHETIC demonstration cohort to see what this page produces."):
        st.stop()
    contacts, counts, radii, problems = real["contacts"], real["counts"], real["radii"], real["problems"]
    is_synth = bool(contacts["synthetic"].any())
    if is_synth:
        st.warning(f"**{sfsyn.SYNTHETIC_LABEL}.** Some configured patients are SYNTHETIC.")
    for p in problems:
        st.error(f"Spike file not used: {p}")
    if counts.empty:
        st.info("No spike counts yet. Set `structure_function.spike_counts` in config.local.yaml (one "
                "tab-separated file per patient: contact_id, start_h, minutes, n_spikes). Until then only the "
                "methods figure and panels A and B of the overview can be made.")

# ------------------------------------------------------------------------------------------ feasibility
kept = contacts[contacts["eligible"] & contacts["thickness_mm"].notna()]
available = {"contacts": set(kept["subject"]), "spike_counts": set(counts["subject"]) if len(counts) else set(),
             "clinical_labels": set(contacts.loc[contacts["clinical_class"] != "not_labelled", "subject"])}
val_path = None if is_synth else sff.newest_validation(output_root(cfg))
validation = pd.read_csv(val_path) if val_path else None
if validation is not None and "subject" in validation:
    available["placement_validation"] = set(validation["subject"].astype(str))
feas = registry.feasibility(available)
with st.expander("Which figures can be made now", expanded=False):
    st.caption("Built figures are marked ready, or say what they still need. Planned figures are not built yet "
               "and are listed only as plans.")
    ui.df(feas[["rank", "figure", "status", "patients", "min_patients", "missing", "optional_present"]])

t_main, t_over, t_qc, t_exp = st.tabs(["Thickness vs spikes", "Overview (one patient)", "Methods and QC",
                                        "Downloads"])

# ---------------------------------------------------------------------------------- rank 1: main result
with t_main:
    n_ready = len(available["contacts"] & available["spike_counts"])
    spec = registry.BY_KEY["thickness_vs_spikes"]
    if ui.need(n_ready >= spec.min_patients, f"Needs thickness and spike counts for at least {spec.min_patients} "
               f"patients; {n_ready} have both."):
        res = _analyse(contacts, counts, radii, 0, is_synth)
        p, m = res["pooled"], res["mixed"]
        st.markdown(f"**Within patients and regions, thickness and spike rate correlate at r = {p['r']:.2f} "
                    f"(95% CI {p['ci_low']:.2f} to {p['ci_high']:.2f})**, from {p['n_patients']} patients and "
                    f"{p['n_contacts']} contacts. The mixed model gives {m['estimate']:.2f} "
                    f"({m['ci_low']:.2f} to {m['ci_high']:.2f}). This is an association; it says nothing about "
                    "cause or direction." + (" SYNTHETIC: the effect was put in on purpose." if is_synth else ""))
        for w in sorted(set(m["warnings"] + res["gee"]["warnings"])):
            st.caption(f"Note: {w}")
        if res["dropped"]:
            st.caption("Left out: " + "; ".join(f"{k} ({v})" for k, v in res["dropped"].items()))
        show(sff.thickness_vs_spikes(res, synthetic=is_synth, anonymise=anonymise))
        tested("What test was run?", """
Each contact gets two numbers: its **thickness relative to its own region** (how much thicker or thinner than that
region's average in this patient, in standard deviations) and its **spike rate** (spikes per minute, on a log
scale). Both are then compared **inside each region of each patient**: a region's usual thickness and its usual
tendency to spike are taken out, so the only question left is whether the thinner spots of a region spike more or
less than its thicker spots.

* **a** shows every contact after that centring, one thin line per patient and the pooled line.
* **b** gives one correlation per patient. Its interval comes from resampling whole shafts, because contacts on
  one shaft are not independent. The pooled diamond is a random-effects average: patients may truly differ, and
  *tau²* and *I²* say how much.
* **c** asks the same question three ways. The mixed model fits all contacts at once, with a slope for each
  patient and an allowance for shafts. The between-patient correlation uses one mean per patient, so its sample
  size is the number of patients; it answers a different question. The count model (negative binomial GEE) works
  on the raw spike counts with recording minutes as exposure and gives a rate ratio per SD of thickness.
* **d** repeats the pooled correlation for other thickness measures. Grey circles use raw millimetres with region
  ignored: they show how strongly region alone can create an apparent association.

With fewer than about 10 patients, intervals from the mixed model and the count model are too narrow; the
leave-one-patient-out range in **c** shows how much one patient moves the answer.
""")
        with st.expander("Statistics table"):
            ui.df(res["stats"])

# ---------------------------------------------------------------------------------- rank 2: overview
with t_over:
    pats = sorted(set(contacts["subject"]))
    names = sff.patient_names(pats, anonymise)
    who = st.selectbox("Patient", pats, format_func=names.get, key="sf_patient")
    ct = contacts[contacts["subject"] == who]
    surfaces = None
    if is_synth and source == SYNTH:
        g = data["geometry"][who]
        surfaces = {h: {"vertices": x["pial"], "faces": x["faces"], "thickness": x["thickness"],
                        "valid": x["valid"]} for h, x in g.items()}
    else:
        rec = next((r for r in records if r.subject == who), None)
        if rec is not None:
            try:
                from urneuro.electrodes import pipeline
                ss = pipeline.surfaces(cfg, rec.recon_dir)
                hemis = [h for h in ct["hemisphere"].dropna().unique() if h in ss.hemis] or list(ss.hemis)
                surfaces = {h: {"vertices": ss.hemis[h].pial.vertices, "faces": ss.hemis[h].pial.faces,
                                "thickness": ss.hemis[h].thickness, "valid": ss.hemis[h].valid} for h in hemis}
            except Exception as e:  # noqa: BLE001 - shown to the user, page keeps working
                st.error(f"Could not load the surfaces: {type(e).__name__}: {e}")
    if surfaces:
        cnt = counts[counts["subject"] == who] if len(counts) else None
        show(sff.overview(ct, surfaces, cnt, label=names[who], synthetic=is_synth,
                          cell_mm=2.5 if is_synth else 3.0))
        tested("What does this figure show?", """
One patient, seen from one direction in every brain panel, with the same contacts and shaft letters each time.
**A** the brain surface as glass with every contact; **B** the thickness map; **C** each contact sized and coloured
by its spike rate; **D** the clinical class of each contact (onset, propagation, non-involved, or not labelled:
not mentioned in the clinical report, which is *not* the same as healthy). **E** plots thickness against spike rate
for this patient only. There is no line and no test in **E**: one patient is an illustration, not evidence.
The surface is simplified for drawing only; every number comes from the full-resolution surface.
""")

# ---------------------------------------------------------------------------------- rank 3: methods and QC
with t_qc:
    if not is_synth:
        todo = [r for r in records if r.subject in available["contacts"]]
        if todo and st.button("Run the disc radius check (3, 5 and 10 mm)", key="sf_radius",
                              help="Re-measures thickness at each kept contact with three disc sizes. Reads the "
                                   "FreeSurfer surfaces; writes outputs/<patient>/structure_function/"
                                   "radius_sensitivity.csv."):
            with st.spinner("Measuring discs…"):
                for r in todo:
                    t = sfstats.radius_sensitivity(cfg, r)
                    pth = sfstats.radius_file(cfg, r.subject)
                    pth.parent.mkdir(parents=True, exist_ok=True)
                    t.to_csv(pth, index=False)
            _real.clear()
            st.rerun()
    show(sff.methods_qc(contacts, radii=radii if len(radii) else None, validation=validation,
                        max_dist_mid_mm=float((cfg.get("mapping") or {}).get("max_dist_mid_mm", 4.0)),
                        min_area_coverage=float((cfg.get("geodesic") or {}).get("min_area_coverage", 0.5)),
                        synthetic=is_synth, anonymise=anonymise))
    if val_path:
        st.caption(f"Localization accuracy from {val_path.name}.")
    tested("What does this figure show?", """
Where contacts are lost and whether the thickness value depends on how it is measured. **a** every contact per
patient, split into kept (it has a thickness value) and the reason the others have none. **b** how far each contact
is from the middle of the cortex, with the distance limit from the settings. **c** how much of each 5 mm disc had
usable surface. **d** thickness before quality control (nearest surface point, every contact) and after (5 mm disc,
kept contacts). **e** the geodesic disc against a straight-line ball of the same radius: they differ where the ball
reaches across a fold. **f** discs of 3 and 10 mm against 5 mm. **g** automatic electrode placement against the
hand placement. **h** the spike detector against a reviewer (not available yet). Nothing here is a test.
""")

# ------------------------------------------------------------------------------------------- downloads
with t_exp:
    st.markdown(f"**{len(bundles)} figures** from the current settings" + (" (SYNTHETIC)." if is_synth else "."))
    if st.button("Export figures, data and statistics", type="primary", key="sf_export"):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = output_dir(cfg, "_synthetic_structure_function" if is_synth else "_structure_function", "figures",
                         stamp)
        files = []
        for b in bundles.values():
            files += sff.export(b, out)
        st.session_state["sf_exported"] = [str(f) for f in files]
        st.success(f"Wrote {len(files)} files to {out}")
    from pathlib import Path
    for f in st.session_state.get("sf_exported", []):
        ui.download_file(Path(f), key=f"sf_dl_{f}")
    st.caption("Each figure is written as SVG, PDF and 600 dpi PNG, with <name>_data.csv (the plotted values), "
               "<name>_statistics.csv (every estimate with its interval and counts) and <name>_settings.json.")
