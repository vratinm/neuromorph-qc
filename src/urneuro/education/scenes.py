"""Named 3D views for the education module: still scenes, animated stage sequences and before/after states.

Every view is drawn on the template brain (an average adult, not the patient). Animations and procedure states
are ILLUSTRATIONS: the order of events is drawn from the cited literature, but timing, extent and shape are
schematic. Captions say so on screen.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import plotly.graph_objects as go

from . import anatomy3d as a3

INDIGO, RED, AMBER, CORE, OK_GREEN, REMOVED, DEVICE = "#3f3d9e", "#c4473a", "#e0a040", "#7a1f1f", "#5f9e7f", "#3b3b3b", "#2a2a2a"
TEMPORAL = ["temporalpole", "superiortemporal", "middletemporal", "inferiortemporal", "entorhinal", "parahippocampal",
            "fusiform", "transversetemporal", "bankssts"]
MCA_REGIONS = [r for r, t in a3.TERRITORY.items() if t == "MCA"]


@dataclass
class View:
    caption: str
    scene: a3.Scene | None = None
    stages: list[tuple[str, a3.Scene]] = field(default_factory=list)
    kind: str = "Template anatomy"            # shown as a label: what kind of picture this is
    animated: bool = False                    # True: stages play as an animation; False: stages are a comparison


def _glass(**kw) -> a3.Scene:
    base = dict(cortex_opacity=0.16, dim=0.25)
    base.update(kw)
    return a3.Scene(**base)


def _both(name: str) -> list[str]:
    return [f"Left {name}", f"Right {name}"]


# ------------------------------------------------------------------------------------------- epilepsy

def epilepsy_overview() -> View:
    return View("Mesial temporal structures that most often start focal seizures in adults evaluated for surgery: "
                "hippocampus (indigo) and amygdala (amber), seen through a see-through cortex.",
                _glass(structures={"Left hippocampus": (INDIGO, 1), "Right hippocampus": (INDIGO, 1),
                                   "Left amygdala": (AMBER, 1), "Right amygdala": (AMBER, 1)}, view="left-front"))


def focal_vs_generalized() -> View:
    focal = a3.Scene(highlight_by_hemi={"lh": {r: RED for r in ["superiortemporal", "middletemporal", "temporalpole"]}},
                     view="left")
    gen = a3.Scene(highlight={r: RED for r in ["superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal",
                                               "precentral", "superiorparietal", "inferiorparietal", "lateraloccipital",
                                               "superiortemporal", "middletemporal", "supramarginal", "postcentral",
                                               "parsopercularis", "parstriangularis"]},
                   structures={"Left thalamus": (RED, 0.9), "Right thalamus": (RED, 0.9)}, cortex_opacity=0.55,
                   view="top")
    return View("Focal: one network on one side (left temporal shown). Generalized: networks on both sides, including "
                "thalamocortical circuits, from the start. Illustration.", stages=[("Focal onset", focal),
                                                                                    ("Generalized onset", gen)],
                kind="Illustration on template anatomy")


def tle_hs() -> View:
    return View("Left hippocampus (red) as the typical site of hippocampal sclerosis, shown in a see-through left "
                "hemisphere. On MRI a sclerotic hippocampus is smaller than the other side; size here is not altered.",
                _glass(hemis=("lh",), structures={"Left hippocampus": (RED, 1), "Left amygdala": (AMBER, 1),
                                                  "Left lateral ventricle": ("#8fb3d9", 0.35)}, view="left-front"))


def seizure_spread() -> View:
    """Illustrative left mesial temporal propagation, five stages."""
    seq = [("Onset: hippocampus and amygdala", [], {"Left hippocampus", "Left amygdala"}),
           ("Entorhinal and parahippocampal cortex", ["entorhinal", "parahippocampal"], set()),
           ("Lateral temporal cortex", ["temporalpole", "superiortemporal", "middletemporal", "inferiortemporal"], set()),
           ("Insula and orbitofrontal cortex", ["insula", "lateralorbitofrontal", "medialorbitofrontal", "parsorbitalis"], set()),
           ("Spread to the other side", [], set())]
    stages, done_l, deep = [], [], set()
    for i, (label, regions, structs) in enumerate(seq):
        done_l = done_l + regions
        deep |= structs
        hl = {"lh": {r: (RED if r in regions else AMBER) for r in done_l}}
        if i == len(seq) - 1:
            hl["rh"] = {r: RED for r in ["entorhinal", "parahippocampal", "temporalpole", "superiortemporal", "middletemporal"]}
        st = {s: (RED if s in structs else AMBER, 1.0) if s in deep else ("#bdb6a6", 0.0)
              for s in ["Left hippocampus", "Left amygdala", "Right hippocampus", "Right amygdala"]}
        if i == len(seq) - 1:
            st["Right hippocampus"] = (RED, 1.0)
            st["Right amygdala"] = (RED, 1.0)
        stages.append((label, a3.Scene(highlight_by_hemi=hl, structures=st, cortex_opacity=0.55, view="bottom")))
    return View("One common pattern of spread in mesial temporal lobe epilepsy, seen from below (so the left side of "
                "the brain is on the right of the picture). Red: newly involved; "
                "amber: already involved. Real seizures vary in order and timing; this is not a recording.",
                stages=stages, kind="Animated illustration", animated=True)


def interictal_structure() -> View:
    regions = ["entorhinal", "parahippocampal", "superiortemporal", "middletemporal", "precentral", "postcentral",
               "superiorfrontal", "caudalmiddlefrontal"]
    return View("Regions where group studies of common epilepsies report thinner cortex on average (shaded). "
                "Group averages only; not a finding in any individual, and the cause is not settled.",
                a3.Scene(highlight={r: "#9a8fc7" for r in regions}, view="left"), kind="Illustration of group findings (emerging)")


def memory_language_epilepsy() -> View:
    return View("Language areas (indigo: inferior frontal; purple: posterior temporal) on the usually dominant left "
                "side, with both hippocampi (amber) that support new memories.",
                a3.Scene(hemis=("lh",), highlight={"parsopercularis": INDIGO, "parstriangularis": INDIGO,
                                                   "superiortemporal": "#7a4e9e", "bankssts": "#7a4e9e"},
                         structures={"Left hippocampus": (AMBER, 1)}, cortex_opacity=0.6,
                         pathways={"Arcuate fasciculus": ("lh",)}, view="left"))


# ------------------------------------------------------------------------------------------- vascular

def territories(watershed: bool = False) -> View:
    hl = {r: a3.TERRITORY_COLOURS[t] for r, t in a3.TERRITORY.items()}
    if watershed:
        hl = {r: "#6b5b8a" for r in a3.WATERSHED}
    return View("Approximate arterial territories (blue: ACA; amber: MCA; green: PCA), after Tatu et al. 1998. "
                "Borders vary between people." if not watershed else
                "Approximate cortical watershed zones between territories. Borders vary between people.",
                a3.Scene(highlight=hl, view="left-front", arteries={k: "" for k in a3.ARTERIES}),
                kind="Approximate map on template anatomy")


def ischemic_vs_hemorrhagic() -> View:
    isch = a3.Scene(highlight_by_hemi={"lh": {r: CORE for r in ["superiortemporal", "supramarginal", "postcentral", "insula"]}},
                    arteries={"Middle cerebral artery (MCA)": "", "Internal carotid artery (ICA)": ""}, view="left")
    V, F = a3.ellipsoid((-24, 2, 4), (12, 9, 8))
    hem = a3.Scene(hemis=("lh",), cortex_opacity=0.2, dim=0.25, structures={"Left putamen": ("#bdb6a6", 0.6)},
                   extra=[a3.mesh_trace(V, F, "#8b1a1a", 0.95, "Blood (intracerebral hemorrhage)")], view="left")
    return View("Ischemic: a blocked artery starves its territory (dark red). Hemorrhagic: a vessel bursts and blood "
                "collects in the brain (deep bleed near the putamen shown). Illustration.",
                stages=[("Ischemic stroke", isch), ("Hemorrhagic stroke", hem)], kind="Illustration on template anatomy")


def mca_occlusion() -> View:
    core_order = [["insula"], ["superiortemporal", "supramarginal"], ["postcentral", "precentral", "parsopercularis"],
                  ["middletemporal", "inferiorparietal", "caudalmiddlefrontal", "parstriangularis"]]
    stages, core = [], []
    for i, add in enumerate(core_order):
        core = core + add
        hl = {r: AMBER for r in MCA_REGIONS}
        hl.update({r: CORE for r in core})
        clot = a3.markers_trace([(-30, 3, -12)], "#111111", 9, "Clot in the MCA")
        stages.append((f"Stage {i + 1}: core grows" if i else "Early: small core, large at-risk area",
                       a3.Scene(highlight_by_hemi={"lh": hl}, arteries={"Middle cerebral artery (MCA)": "#7a7a7a",
                                                                       "Internal carotid artery (ICA)": ""},
                                extra=[clot], view="left")))
    return View("Left MCA blockage (black dot). Dark red: core of dead tissue; amber: at-risk tissue that might be "
                "saved if flow returns. Shows the idea of core growth; real timing varies widely.",
                stages=stages, kind="Animated illustration", animated=True)


def aneurysm_avm() -> View:
    V, F = a3.ellipsoid((0, 15, -9), (3.5, 3.5, 3.5))
    nV, nF = a3.ellipsoid((-38, -40, 30), (7, 6, 6))
    tangle = [a3.line_trace(np.c_[-38 + 6 * np.cos(t * 3 + k), -40 + 5 * np.sin(t * 2 + k), 30 + 5 * np.sin(t * 4)],
                            "#b3362f", 3) for k, t in enumerate([np.linspace(0, 6, 40)] * 4)]
    return View("Aneurysm (amber bulge) at the anterior communicating artery, a common site; AVM (purple nidus with "
                "tangled vessels) in the left parietal lobe. Schematic vessels.",
                _glass(arteries={k: "" for k in a3.ARTERIES}, extra=[a3.mesh_trace(V, F, AMBER, 1, "Aneurysm"),
                                                                     a3.mesh_trace(nV, nF, "#7a4e9e", 0.6, "AVM nidus")] + tangle,
                       view="left-front"), kind="Schematic on template anatomy")


def small_vessel() -> View:
    rng = np.random.default_rng(3)
    spots = []
    for side in (-1, 1):
        P = np.c_[side * rng.uniform(16, 30, 18), rng.uniform(-30, 20, 18), rng.uniform(10, 28, 18)]
        spots.append(a3.markers_trace(P, "#e8e2c8", 6, "White matter change (illustrative)"))
    return View("Deep white matter changes (pale dots) around the ventricles and small deep strokes, fed by perforating "
                "arteries. Positions are illustrative.",
                _glass(structures={"Left lateral ventricle": ("#8fb3d9", 0.5), "Right lateral ventricle": ("#8fb3d9", 0.5)},
                       arteries={"Lenticulostriate (perforating) arteries": "", "Thalamoperforating arteries": "",
                                 "Middle cerebral artery (MCA)": "", "Posterior cerebral artery (PCA)": ""},
                       extra=spots, view="left-front"), kind="Illustration on template anatomy")


def vascular_cognitive() -> View:
    v = small_vessel()
    v.caption = ("Small vessel damage in deep white matter can disconnect frontal and subcortical circuits that support "
                 "speed and planning. Positions are illustrative.")
    v.scene = replace(v.scene, highlight={"superiorfrontal": "#9a8fc7", "rostralmiddlefrontal": "#9a8fc7",
                                          "caudalmiddlefrontal": "#9a8fc7"})
    return v


def antithrombotic() -> View:
    clot = a3.markers_trace([(-30, 3, -12)], "#111111", 9, "Clot")
    return View("Antithrombotic medicines aim to stop clots like this one (black) forming in arteries or in the heart. "
                "Schematic arteries.", _glass(arteries={k: "" for k in a3.ARTERIES}, extra=[clot], view="left-front"),
                kind="Schematic on template anatomy")


# ------------------------------------------------------------------------------------------- atrophy

def _scaled(name: str, factor: float, fs_home=None):
    V, F = a3.structures(fs_home)[name]
    c = V.mean(0)
    return c + (V - c) * factor, F


def aging_vs_ad() -> View:
    stages = []
    for label, thin, vent, hip in [("Younger adult", 0.0, 1.0, 1.0), ("Normal ageing (exaggerated)", 0.25, 1.25, 0.93),
                                   ("Alzheimer's pattern (exaggerated)", 0.6, 1.6, 0.75)]:
        ad = "Alzheimer" in label
        hl = {}
        for r in a3.REGION_NAMES:
            w = thin * (1.0 if ad and r in ("entorhinal", "parahippocampal", "inferiorparietal", "precuneus",
                                            "posteriorcingulate", "middletemporal", "inferiortemporal") else 0.35)
            if w > 0:
                c = (np.array([222, 217, 207]) * (1 - w) + np.array([120, 90, 140]) * w).astype(int)
                hl[r] = "#%02x%02x%02x" % tuple(c)
        extra = []
        for side in ("Left", "Right"):
            V, F = _scaled(f"{side} lateral ventricle", vent)
            extra.append(a3.mesh_trace(V, F, "#8fb3d9", 0.55, f"{side} lateral ventricle"))
            V, F = _scaled(f"{side} hippocampus", hip)
            extra.append(a3.mesh_trace(V, F, INDIGO, 1, f"{side} hippocampus"))
        stages.append((label, a3.Scene(highlight=hl, cortex_opacity=0.35, extra=extra, view="left-front")))
    return View("Exaggerated illustration: purple shading marks thinning; ventricles (blue) enlarge and hippocampi "
                "(indigo) shrink. Changes are enlarged so they can be seen; they are not measurements.",
                stages=stages, kind="Animated illustration (exaggerated)", animated=True)


def braak_spread() -> View:
    seq = [("Stages I-II: entorhinal cortex", ["entorhinal"], False),
           ("Stages III-IV: limbic, including hippocampus", ["entorhinal", "parahippocampal", "fusiform", "inferiortemporal"], True),
           ("Stages V-VI: association cortex", ["entorhinal", "parahippocampal", "fusiform", "inferiortemporal",
                                                "middletemporal", "superiortemporal", "inferiorparietal", "supramarginal",
                                                "precuneus", "superiorfrontal", "rostralmiddlefrontal", "lateraloccipital"], True)]
    stages = [(label, a3.Scene(highlight={r: "#7a4e9e" for r in regs}, cortex_opacity=0.6,
                               structures={"Left hippocampus": ("#7a4e9e" if hip else "#bdb6a6", 1.0),
                                           "Right hippocampus": ("#7a4e9e" if hip else "#bdb6a6", 1.0)}, view="bottom"))
              for label, regs, hip in seq]
    return View("Simplified order in which tau changes usually spread (after Braak and Braak 1991), seen from below "
                "(left and right appear swapped). "
                "Region outlines are approximate.", stages=stages, kind="Animated illustration", animated=True)


def hippocampus_ventricles() -> View:
    return View("Hippocampi (indigo) and lateral ventricles (blue) of the template brain. In atrophy the hippocampus "
                "shrinks and the ventricles enlarge.",
                _glass(structures={"Left hippocampus": (INDIGO, 1), "Right hippocampus": (INDIGO, 1),
                                   "Left lateral ventricle": ("#8fb3d9", 0.6), "Right lateral ventricle": ("#8fb3d9", 0.6)},
                       view="left-front"))


def atrophy_overview() -> View:
    return hippocampus_ventricles()


def modifiable_vs_not() -> View:
    return View("Vascular risk factors act on arteries (red) that feed the whole brain, including memory structures "
                "(indigo). Schematic arteries.",
                _glass(structures={"Left hippocampus": (INDIGO, 1), "Right hippocampus": (INDIGO, 1)},
                       arteries={k: "" for k in a3.ARTERIES}, view="left-front"), kind="Schematic on template anatomy")


# ------------------------------------------------------------------------------------------- procedures

def _temporal_mask(h: a3.Hemisphere, depth_mm: float = 40.0) -> np.ndarray:
    m = np.isin(h.region, TEMPORAL)
    ytip = h.V[m, 1].max()
    return m & (h.V[:, 1] > ytip - depth_mm)


def _rgb_mask(h: a3.Hemisphere, mask: np.ndarray, colour: str) -> np.ndarray:
    out = np.full((len(h.V), 3), np.nan)
    out[mask] = a3._hex(colour)
    return out


def _electrode(entry, target, n=8, colour=DEVICE, name="Depth electrode"):
    P = np.linspace(entry, target, 2)
    C = np.linspace(np.asarray(target) + (np.asarray(entry) - np.asarray(target)) * 0.35, target, n)
    return [a3.line_trace(P, colour, 4, name), a3.markers_trace(C, "#c9c2b0", 3, f"{name} contacts")]


def procedure_view(pid: str, state: str) -> View:
    """state: normal | disease | after."""
    fn = PROCEDURE_SCENES[pid]
    return fn(state)


def _p_seeg(state):
    s = {"Left hippocampus": (INDIGO, 1), "Left amygdala": (AMBER, 1)}
    extra = []
    if state == "after":
        for entry, tgt in [((-68, -20, -8), (-26, -18, -16)), ((-66, 0, -20), (-22, -4, -20)), ((-66, 8, 10), (-36, 6, 4)),
                           ((-40, 50, -6), (-20, 30, -16)), ((-10, 40, 56), (-6, 20, 30)), ((-62, -50, 30), (-36, -40, 20))]:
            extra += _electrode(entry, tgt)
    cap = {"normal": "Template left hemisphere with hippocampus and amygdala.",
           "disease": "Seizure source unclear: several candidate areas (shaded) in the left temporal-insular-frontal network.",
           "after": "Depth electrodes (thin lines, grey contacts) sample the candidate network. Positions are illustrative."}[state]
    hl = {"insula": AMBER, "lateralorbitofrontal": AMBER, "superiortemporal": AMBER} if state != "normal" else {}
    return View(cap, a3.Scene(hemis=("lh",), cortex_opacity=0.3, dim=0.2, highlight=hl, structures=s, extra=extra,
                              view="left-front"), kind="Illustration on template anatomy")


def _p_atl(state):
    h = a3.cortex("lh")
    mask = _temporal_mask(h)
    if state == "after":
        vr = {"lh": _rgb_mask(h, mask, REMOVED)}
        s = {"Left hippocampus": ("#6b6b6b", 0.35), "Left amygdala": ("#6b6b6b", 0.2)}
        cap = ("After: the front of the left temporal lobe, the amygdala and the front of the hippocampus are removed "
               "(dark grey). Illustrative extent; the real extent is planned for each person.")
    else:
        vr = {"lh": _rgb_mask(h, mask, RED)} if state == "disease" else {}
        s = {"Left hippocampus": (RED if state == "disease" else INDIGO, 1), "Left amygdala": (AMBER, 1)}
        cap = ("Disease: seizures start in the left mesial temporal lobe (red)." if state == "disease"
               else "Normal left temporal lobe with hippocampus (indigo) and amygdala (amber).")
    return View(cap, a3.Scene(hemis=("lh",), cortex_opacity=0.55, vertex_rgb=vr, structures=s,
                              pathways={"Optic radiation (with Meyer's loop)": ("lh",)}, view="left"),
                kind="Illustration on template anatomy")


def _p_sah(state):
    after = state == "after"
    s = {"Left hippocampus": ("#6b6b6b" if after else (RED if state == "disease" else INDIGO), 0.25 if after else 1),
         "Left amygdala": ("#6b6b6b" if after else AMBER, 0.2 if after else 1)}
    cap = {"normal": "Normal left amygdala (amber) and hippocampus (indigo).",
           "disease": "Disease: seizures start in the left hippocampus and amygdala (red).",
           "after": "After: amygdala and hippocampus removed (faded grey); lateral temporal cortex preserved."}[state]
    return View(cap, _glass(hemis=("lh",), structures=s, view="left-front"), kind="Illustration on template anatomy")


def _p_litt(state):
    c, ax, half = a3.structure_axis("Left hippocampus")
    s = {"Left hippocampus": (RED if state == "disease" else INDIGO, 0.3 if state == "after" else 1),
         "Left amygdala": (AMBER, 0.3 if state == "after" else 1)}
    extra = []
    if state == "after":
        target = c - ax * half * 0.9          # anterior end (amygdala side)
        entry = c + ax * 95                   # behind, through the occipital region
        extra.append(a3.line_trace([entry, target], DEVICE, 5, "Laser fibre"))
        V, F = a3.ellipsoid(c - ax * half * 0.2, (half * 1.0, 6, 6), axis=ax)
        extra.append(a3.mesh_trace(V, F, "#d9822b", 0.9, "Ablated volume (illustrative)"))
    cap = {"normal": "Normal left amygdala and hippocampus.",
           "disease": "Disease: seizures start in the left mesial temporal structures (red).",
           "after": "A laser fibre enters from behind along the hippocampus; heat ablates the shaded volume, sparing the "
                    "surrounding cortex. Illustrative."}[state]
    return View(cap, _glass(hemis=("lh",), structures=s, extra=extra, view="left-front"), kind="Illustration on template anatomy")


def _p_rns(state):
    c, ax, half = a3.structure_axis("Left hippocampus")
    s = {"Left hippocampus": (RED if state == "disease" else INDIGO, 1)}
    extra = []
    if state == "after":
        extra += _electrode(c + ax * 80, c - ax * half * 0.8, name="RNS depth lead")
        extra.append(a3.markers_trace([(-44, -50, 62)], DEVICE, 12, "Neurostimulator in the skull"))
        extra.append(a3.line_trace([c + ax * 80, (-44, -50, 62)], DEVICE, 3, "Lead connection"))
    cap = {"normal": "Normal left hippocampus.", "disease": "Disease: seizures start in the left hippocampus (red), and removal is judged unsafe.",
           "after": "A lead in the seizure source connects to a stimulator in the skull that detects and interrupts "
                    "abnormal activity. Tissue is preserved. Illustrative."}[state]
    return View(cap, _glass(hemis=("lh",), structures=s, extra=extra, view="left-front"), kind="Illustration on template anatomy")


def _p_dbs(state):
    s = {"Left thalamus": ("#bdb6a6", 0.7), "Right thalamus": ("#bdb6a6", 0.7),
         "Left hippocampus": (INDIGO, 0.8), "Right hippocampus": (INDIGO, 0.8)}
    extra, paths = [], {"Papez circuit": ("lh", "rh")}
    if state == "after":
        for side in (-1, 1):
            extra += _electrode((side * 30, 24, 64), (side * 7, -6, 12), n=4, name="DBS lead")
    if state == "disease":
        s["Left hippocampus"] = (RED, 1)
        s["Right hippocampus"] = (RED, 1)
    cap = {"normal": "The Papez circuit (orange lines) runs through the anterior thalamus.",
           "disease": "Disease: seizures arise in one or more places and spread through limbic circuits.",
           "after": "Leads reach the anterior thalamus on both sides; stimulation modulates the circuit. Tissue is "
                    "preserved. Target position approximate."}[state]
    return View(cap, _glass(structures=s, pathways=paths, extra=extra, view="left-front"), kind="Illustration on template anatomy")


def _p_vns(state):
    extra = []
    nerve = [(-4, -40, -50), (-10, -42, -70), (-18, -40, -95), (-22, -36, -120)]
    extra.append(a3.line_trace(a3.spline(nerve), "#d9c27a", 5, "Left vagus nerve (schematic, leaves the template)"))
    if state == "after":
        extra.append(a3.markers_trace([(-22, -36, -118)], DEVICE, 9, "Electrode coil on the vagus nerve"))
        extra.append(a3.markers_trace([(-50, -10, -160)], DEVICE, 14, "Pulse generator under the chest skin"))
        extra.append(a3.line_trace([(-22, -36, -118), (-50, -10, -160)], DEVICE, 3, "Lead"))
    cap = {"normal": "The vagus nerve leaves the brainstem and runs down the neck (schematic).",
           "disease": "Drug-resistant seizures; surgery on the brain is not possible.",
           "after": "A coil on the left vagus nerve in the neck connects to a generator in the chest; pulses travel up "
                    "into the brainstem. No brain tissue is touched. Schematic."}[state]
    return View(cap, a3.Scene(cortex_opacity=0.3, dim=0.2, structures={"Brainstem": (AMBER, 1)}, extra=extra, view="left-front"),
                kind="Schematic")


def _art(**over):
    d = {k: "" for k in a3.ARTERIES}
    d.update(over)
    return d


def _p_thrombectomy(state):
    hl = {}
    extra = []
    if state == "disease":
        hl = {r: AMBER for r in MCA_REGIONS}
        hl.update({r: CORE for r in ["insula", "superiortemporal"]})
        extra.append(a3.markers_trace([(-30, 3, -12)], "#111111", 9, "Clot"))
        arts = _art(**{"Middle cerebral artery (MCA)": "#7a7a7a", "MCA lower branch": "#7a7a7a"})
    elif state == "after":
        hl = {r: OK_GREEN for r in MCA_REGIONS}
        hl.update({r: CORE for r in ["insula", "superiortemporal"]})
        arts = _art()
        extra.append(a3.line_trace([(-24, -10, -60), (-16, 0, -30), (-26, 2, -14)], "#555555", 3, "Catheter (schematic)"))
    else:
        arts = _art()
    cap = {"normal": "Normal flow in the left middle cerebral artery.",
           "disease": "A clot (black) blocks the MCA: dark red core, amber at-risk tissue.",
           "after": "Clot removed and flow restored: at-risk tissue that survived (green) can recover; the core does not. "
                    "Illustrative."}[state]
    return View(cap, a3.Scene(hemis=("lh",), highlight_by_hemi={"lh": hl}, arteries=arts, extra=extra, view="left"),
                kind="Illustration on template anatomy")


def _aneurysm_parts(state, method):
    centre = (0, 15, -9)
    V, F = a3.ellipsoid(centre, (4, 4, 4))
    extra = []
    if state == "normal":
        return extra
    if state == "disease" or method == "flow":
        extra.append(a3.mesh_trace(V, F, AMBER, 0.95 if state == "disease" else 0.35, "Aneurysm"))
    if state == "after" and method == "clip":
        extra.append(a3.mesh_trace(V, F, "#9a9a9a", 0.5, "Aneurysm, closed off"))
        extra.append(a3.line_trace([(-3, 12.5, -13), (3, 12.5, -13)], "#d0d0d0", 10, "Clip across the neck"))
    if state == "after" and method == "coil":
        t = np.linspace(0, 30, 300)
        coil = np.c_[centre[0] + 3 * np.sin(t) * np.cos(t * 0.7), centre[1] + 3 * np.sin(t * 1.3),
                     centre[2] + 3 * np.cos(t) * np.sin(t * 0.9)]
        extra.append(a3.mesh_trace(V, F, "#9a9a9a", 0.25, "Aneurysm"))
        extra.append(a3.line_trace(coil, "#d8d8d8", 3, "Platinum coils"))
    if state == "after" and method == "flow":
        P = np.linspace((-6, 14, -12), (6, 14, -12), 40)
        extra.append(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="lines", line=dict(color="#d8d8d8", width=16),
                                  opacity=0.6, name="Flow diverter", showlegend=False,
                                  hovertemplate="Flow-diverting stent<extra></extra>"))
    return extra


def _p_aneurysm(method):
    def f(state):
        cap = {"normal": "Normal circle of Willis (schematic arteries).",
               "disease": "An aneurysm (amber) at the anterior communicating artery.",
               "after": {"clip": "A clip closes the aneurysm neck; the parent arteries stay open.",
                         "coil": "Coils fill the aneurysm so it clots and is sealed off.",
                         "flow": "A fine-mesh stent across the neck diverts flow; the aneurysm clots and shrinks over "
                                 "months."}[method]}[state]
        return View(cap + " Schematic.", a3.Scene(cortex_opacity=0.12, dim=0.3, arteries=_art(),
                                                  extra=_aneurysm_parts(state, method), view="bottom"),
                    kind="Schematic on template anatomy")
    return f


def _p_avm(state):
    extra = []
    if state != "normal":
        nV, nF = a3.ellipsoid((-38, -40, 30), (7, 6, 6))
        op = 0.0 if state == "after" else 0.65
        if op:
            extra.append(a3.mesh_trace(nV, nF, "#7a4e9e", op, "AVM nidus"))
            for k in range(4):
                t = np.linspace(0, 6, 40)
                extra.append(a3.line_trace(np.c_[-38 + 6 * np.cos(t * 3 + k), -40 + 5 * np.sin(t * 2 + k),
                                                 30 + 5 * np.sin(t * 4)], "#b3362f", 3))
            extra.append(a3.line_trace([(-46, -16, 14), (-40, -32, 26)], "#b3362f", 5, "Feeding artery"))
            extra.append(a3.line_trace([(-36, -46, 34), (-30, -60, 60)], "#4a6fa5", 6, "Draining vein"))
        else:
            extra.append(a3.markers_trace([(-38, -40, 30)], REMOVED, 10, "Nidus removed"))
    cap = {"normal": "Normal left parietal lobe.", "disease": "An AVM: feeding artery (red) flows straight into a draining "
                                                               "vein (blue) through a tangle (purple nidus).",
           "after": "After complete treatment the nidus is gone (dark marker). Schematic."}[state]
    return View(cap, a3.Scene(hemis=("lh",), cortex_opacity=0.35, dim=0.2, extra=extra,
                              arteries={"Middle cerebral artery (MCA)": ""}, view="left"),
                kind="Schematic on template anatomy")


def _p_bypass(state):
    extra = []
    hl = {}
    if state in ("disease", "after"):
        hl = {r: (AMBER if state == "disease" else OK_GREEN) for r in ["caudalmiddlefrontal", "precentral", "postcentral",
                                                                       "supramarginal"]}
    if state == "after":
        extra.append(a3.line_trace(a3.spline([(-80, 10, -10), (-78, -6, 20), (-70, -14, 40), (-58, -16, 44)]), "#b3362f", 5,
                                   "Scalp artery connected to a brain-surface artery"))
    cap = {"normal": "Normal supply to the left frontal-parietal surface.",
           "disease": "Poor supply (amber) from a narrowed or blocked artery.",
           "after": "A scalp artery is joined to a brain-surface artery to add supply (green). Benefit depends on the "
                    "condition; see the evidence. Schematic."}[state]
    return View(cap, a3.Scene(hemis=("lh",), highlight=hl, extra=extra, view="left"), kind="Schematic on template anatomy")


def _skull(lh_flap: bool, swell: float = 1.0):
    V, F = a3.ellipsoid((0, -18, 14), (76, 98, 74), n=40)
    keep = np.ones(len(F), bool)
    if lh_flap:
        cen = V[F].mean(1)
        keep = ~((cen[:, 0] < -40) & (cen[:, 1] > -70) & (cen[:, 1] < 30) & (cen[:, 2] > -5))
    return a3.mesh_trace(V, F[keep], "#e9e4d8", 0.18, "Skull (schematic)")


def _p_craniectomy(state):
    hl = {}
    if state != "normal":
        hl = {r: CORE for r in MCA_REGIONS}
    extra = [_skull(state == "after")]
    if state == "disease":
        extra.append(a3.line_trace([(-2, 30, 20), (6, -10, 20), (2, -40, 20)], "#c4473a", 6, "Midline pushed over by swelling"))
    cap = {"normal": "Brain inside the skull (schematic shell).",
           "disease": "A large MCA stroke swells and pushes the brain across the midline inside the closed skull.",
           "after": "A large bone flap is removed so the swollen brain can expand outwards. The bone is replaced later. "
                    "Schematic."}[state]
    return View(cap, a3.Scene(highlight_by_hemi={"lh": hl}, extra=extra, view="front"), kind="Schematic on template anatomy")


PROCEDURE_SCENES = {"seeg": _p_seeg, "atl": _p_atl, "selective_ah": _p_sah, "litt": _p_litt, "rns": _p_rns,
                    "dbs": _p_dbs, "vns": _p_vns, "thrombectomy": _p_thrombectomy, "clipping": _p_aneurysm("clip"),
                    "coiling": _p_aneurysm("coil"), "flow_diversion": _p_aneurysm("flow"), "avm": _p_avm,
                    "bypass": _p_bypass, "craniectomy": _p_craniectomy}

SCENES = {"epilepsy_overview": epilepsy_overview, "focal_vs_generalized": focal_vs_generalized, "tle_hs": tle_hs,
          "seizure_spread": seizure_spread, "interictal_structure": interictal_structure,
          "memory_language_epilepsy": memory_language_epilepsy, "territories": territories,
          "ischemic_vs_hemorrhagic": ischemic_vs_hemorrhagic, "mca_occlusion": mca_occlusion,
          "aneurysm_avm": aneurysm_avm, "small_vessel": small_vessel, "vascular_cognitive": vascular_cognitive,
          "atrophy_overview": atrophy_overview, "aging_vs_ad": aging_vs_ad, "braak_spread": braak_spread,
          "hippocampus_ventricles": hippocampus_ventricles, "modifiable_vs_not": modifiable_vs_not,
          "antithrombotic": antithrombotic}


def view(name: str) -> View:
    return SCENES[name]()


# ------------------------------------------------------------------------------------- figure building

def stage_figure(v: View, height: int = 540) -> go.Figure:
    """One figure with a play button and a stage slider. Stages must share the same traces (count and kind)."""
    figs = []
    for _label, sc in v.stages:
        figs.append(a3.figure(replace(sc, height=height)))
    base = figs[0]
    n = len(base.data)
    for f in figs[1:]:
        if len(f.data) != n:
            raise ValueError("animation stages must draw the same traces")
    frames = [go.Frame(name=str(i), data=list(f.data), traces=list(range(n))) for i, f in enumerate(figs)]
    base.frames = frames
    steps = [dict(method="animate", label=f"{i + 1}. {label}", args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                                      transition=dict(duration=0))])
             for i, (label, _) in enumerate(v.stages)]
    base.update_layout(
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.02, xanchor="left", yanchor="top",
                          pad=dict(r=4, t=0), showactive=False,
                          buttons=[dict(label="Play", method="animate",
                                        args=[None, dict(frame=dict(duration=1400, redraw=True), fromcurrent=True,
                                                         transition=dict(duration=0), mode="immediate")])])],
        sliders=[dict(active=0, x=0.1, y=0.0, len=0.88, xanchor="left", yanchor="top", pad=dict(t=0, b=0),
                      font=dict(color="rgba(0,0,0,0)", size=1), ticklen=4,
                      currentvalue=dict(prefix="Now showing: ", visible=True, xanchor="left", font=dict(size=13, color="#6b6b6b")),
                      steps=steps)],
        margin=dict(l=0, r=0, t=0, b=90), height=height + 90)
    return base


def figure_for(v: View, height: int = 540, stage: int = 0) -> go.Figure:
    """Animated views get a play button; comparison views draw the chosen ``stage``."""
    if v.stages:
        if v.animated and len(v.stages) > 1:
            return stage_figure(v, height)
        return a3.figure(replace(v.stages[min(stage, len(v.stages) - 1)][1], height=height))
    return a3.figure(replace(v.scene, height=height))


def structure_scene(spec: dict) -> a3.Scene:
    """3D view for an anatomy-explorer entry (``show`` in structures.yaml)."""
    hemis = tuple(spec.get("hemis") or a3.HEMIS)
    colour = INDIGO
    sc = a3.Scene(hemis=hemis, view="left-front")
    if spec.get("glass"):
        sc.cortex_opacity, sc.dim = 0.18, 0.25
    if spec.get("cortex"):
        sc.highlight = {r: colour for r in spec["cortex"]}
        if spec.get("glass"):
            sc.cortex_opacity = 0.45
    if spec.get("aseg"):
        palette = [INDIGO, AMBER, "#7a4e9e", "#5f9e7f", "#c4473a"]
        names = []
        for n in spec["aseg"]:
            if n.startswith(("Left ", "Right ")) or n in a3.ASEG:
                names.append(n)
        sc.structures = {n: (palette[i % len(palette)] if "ventricle" not in n else "#8fb3d9", 1.0 if "ventricle" not in n else 0.4)
                         for i, n in enumerate(names)}
    if spec.get("pathways"):
        sc.pathways = {p: hemis if p not in ("Optic nerve and tract",) else hemis for p in spec["pathways"]}
    arts = spec.get("arteries")
    if arts == "all":
        sc.arteries = {k: "" for k in a3.ARTERIES}
        sc.view = "bottom"
    elif arts:
        sc.arteries = {k: "" for k in arts}
    if spec.get("territory"):
        t = spec["territory"]
        sc.highlight = {r: a3.TERRITORY_COLOURS[t] for r, tt in a3.TERRITORY.items() if tt == t}
        sc.view = "left" if t == "MCA" else ("inside-left" if t == "ACA" else "back")
        if t == "ACA":
            sc.hemis = ("lh",)
    if spec.get("watershed"):
        sc.highlight = {r: "#6b5b8a" for r in a3.WATERSHED}
        sc.view = "left"
    if hemis == ("lh",) and not spec.get("territory"):
        sc.view = "left" if not spec.get("glass") else "left-front"
    return sc
