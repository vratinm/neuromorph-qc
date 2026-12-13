"""Template 3D anatomy for the patient-education module (display only, no measurement).

What is drawn, and how true it is:
- Cortex: FreeSurfer's fsaverage5 pial surface with Desikan-Killiany regions (an average adult brain, not any
  one person). Read from the local FreeSurfer install at run time; nothing derived from it is committed.
- Deep structures: fsaverage's aseg labels turned into surfaces (voxel boundaries, then smoothed).
- Pathways and arteries: SCHEMATIC lines through approximate positions in the template's coordinate space
  (close to MNI305). They are teaching sketches, not tractography or angiography, and are labelled as such.
- Vascular territories: each cortical region assigned to the artery that supplies most of it (after Tatu et al.
  1998). Real territories vary between people; borders are approximate.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from .. import freesurfer_io as fsio

HEMIS = ("lh", "rh")

# ------------------------------------------------------------------------------------------- template files

class TemplateMissing(RuntimeError):
    pass


def find_freesurfer_home(cfg: dict | None = None) -> Path:
    """FreeSurfer home: config freesurfer.home, then $FREESURFER_HOME, then the newest /Applications/freesurfer/*."""
    cands = [((cfg or {}).get("freesurfer") or {}).get("home"), os.environ.get("FREESURFER_HOME")]
    cands += sorted(glob.glob("/Applications/freesurfer/*"), reverse=True) + ["/usr/local/freesurfer"]
    for c in cands:
        if c and (Path(c).expanduser() / "subjects" / "fsaverage5" / "surf" / "lh.pial").exists():
            return Path(c).expanduser()
    raise TemplateMissing("FreeSurfer's fsaverage template was not found. Install FreeSurfer or set freesurfer.home "
                          "in config.local.yaml.")


@dataclass
class Hemisphere:
    V: np.ndarray            # (N, 3) template RAS, mm
    F: np.ndarray            # (M, 3)
    region: np.ndarray       # (N,) Desikan-Killiany name per vertex ("unknown" for the medial wall)
    shade: np.ndarray        # (N,) 0..1, 1 = crown of a gyrus (from sulcal depth), used only for shading


@lru_cache(maxsize=2)
def _cortex(fs_home: str, hemi: str, surface: str = "pial") -> Hemisphere:
    d = Path(fs_home) / "subjects" / "fsaverage5"
    s = fsio.read_surface(d / "surf" / f"{hemi}.{surface}")
    a = fsio.read_annot(d / "label" / f"{hemi}.aparc.annot")
    names = np.array([str(n) for n in a.vertex_names()], dtype=object)
    names[names == "<unassigned>"] = "unknown"
    sulc = fsio.read_morph(d / "surf" / f"{hemi}.sulc")
    lo, hi = np.percentile(sulc, [2, 98])
    shade = np.clip((hi - sulc) / (hi - lo), 0, 1)
    return Hemisphere(s.vertices, s.faces, names, shade)


def cortex(hemi: str, fs_home: str | None = None) -> Hemisphere:
    return _cortex(str(fs_home or find_freesurfer_home()), hemi)


# deep structures: aseg label numbers (FreeSurferColorLUT)
ASEG = {
    "Left hippocampus": 17, "Right hippocampus": 53, "Left amygdala": 18, "Right amygdala": 54,
    "Left thalamus": 10, "Right thalamus": 49, "Left caudate": 11, "Right caudate": 50,
    "Left putamen": 12, "Right putamen": 51, "Left pallidum": 13, "Right pallidum": 52,
    "Left lateral ventricle": (4, 5), "Right lateral ventricle": (43, 44), "Third ventricle": 14, "Fourth ventricle": 15,
    "Brainstem": 16, "Left cerebellum": (7, 8), "Right cerebellum": (46, 47),
    "Left ventral diencephalon": 28, "Right ventral diencephalon": 60,
}


def _voxel_surface(mask: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed surface of a binary voxel mask: one quad per exposed voxel face, corners shared (display only)."""
    m = np.pad(mask, 1)
    quads = []
    # for each axis and direction, faces where a voxel is inside and its neighbour outside
    corners = {0: [(0, 0), (1, 0), (1, 1), (0, 1)]}
    for ax in range(3):
        for sgn in (1, -1):
            nb = np.roll(m, -sgn, axis=ax)
            idx = np.argwhere(m & ~nb)
            if not len(idx):
                continue
            o = [a for a in range(3) if a != ax]
            base = idx.astype(np.float64) - 1.0     # undo padding
            base[:, ax] += 0.5 + 0.5 * sgn          # the face lies on the far (sgn=+1) or near side of the voxel
            q = np.repeat(base[:, None, :], 4, axis=1)
            for k, (du, dv) in enumerate(corners[0]):
                q[:, k, o[0]] += du
                q[:, k, o[1]] += dv
            if sgn < 0:
                q = q[:, ::-1]
            quads.append(q)
    q = np.concatenate(quads)                        # (Q, 4, 3) voxel-corner coordinates (corners at integer+0)
    q = q - 0.5                                      # voxel centres at integers -> corners at half-integers
    P = q.reshape(-1, 3)
    uniq, inv = np.unique(np.round(P * 2).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.reshape(-1, 4)
    F = np.concatenate([inv[:, [0, 1, 2]], inv[:, [0, 2, 3]]])
    V = uniq / 2.0
    V = (affine @ np.c_[V, np.ones(len(V))].T).T[:, :3]
    return V, F


def _taubin(V: np.ndarray, F: np.ndarray, iters: int = 20, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Taubin smoothing (shrink-free Laplacian smoothing), display only."""
    from scipy.sparse import coo_matrix
    n = len(V)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1
    X = V.copy()
    for _ in range(iters):
        for f in (lam, mu):
            X = X + f * ((A @ X) / deg[:, None] - X)
    return X


@lru_cache(maxsize=1)
def _aseg_meshes(fs_home: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    import nibabel as nib
    from ..config import PROJECT_ROOT
    cache = PROJECT_ROOT / "outputs" / "education_cache" / "aseg_meshes_v1.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return {n: (z[f"{i}_V"], z[f"{i}_F"]) for i, n in enumerate(ASEG) if f"{i}_V" in z}
    im = nib.load(str(Path(fs_home) / "subjects" / "fsaverage" / "mri" / "aseg.mgz"))
    a = np.asarray(im.dataobj)
    aff = im.header.get_vox2ras_tkr()
    out, save = {}, {}
    for i, (name, lab) in enumerate(ASEG.items()):
        labs = lab if isinstance(lab, tuple) else (lab,)
        mask = np.isin(a, labs)
        if not mask.any():
            continue
        step = 2 if mask.sum() > 20000 else 1        # large structures at 2 mm: lighter, looks the same
        sub = mask[::step, ::step, ::step]
        V, F = _voxel_surface(sub, aff @ np.diag([step, step, step, 1]))
        V = _taubin(V, F, iters=25 if step == 1 else 15)
        out[name] = (V.astype(np.float32), F.astype(np.int32))
        save[f"{i}_V"], save[f"{i}_F"] = out[name]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **save)
    return out


def structures(fs_home: str | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return _aseg_meshes(str(fs_home or find_freesurfer_home()))


# ------------------------------------------------------------------------------- schematic pathways, arteries

def _mirror(pts):
    return [(-x, y, z) for x, y, z in pts]


def spline(points, n: int = 18) -> np.ndarray:
    """Centripetal-free Catmull-Rom through the control points (smooth display curve)."""
    P = np.asarray(points, dtype=float)
    if len(P) < 3:
        return np.linspace(P[0], P[-1], n)
    P = np.vstack([P[0] * 2 - P[1], P, P[-1] * 2 - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-2])
    return np.asarray(out)


# Left-hemisphere control points (template RAS, mm; x < 0 is left). Right side = mirror image.
# Approximate courses after standard anatomy texts and Catani & Thiebaut de Schotten 2008. SCHEMATIC.
PATHWAYS: dict[str, dict] = {
    "Corticospinal tract": dict(pts=[(-38, -20, 64), (-30, -17, 46), (-25, -14, 28), (-21, -12, 12), (-17, -17, 0),
                                     (-13, -21, -12), (-9, -25, -24), (-7, -30, -36), (-5, -38, -50)],
                                colour="#3f3d9e", note="From the motor strip down through the internal capsule and brainstem."),
    "Arcuate fasciculus": dict(pts=[(-56, -42, -4), (-50, -48, 10), (-44, -44, 24), (-40, -30, 29), (-40, -12, 27),
                                    (-44, 4, 21), (-50, 16, 14)],
                               colour="#7a4e9e", note="Arches round the end of the Sylvian fissure, linking temporal and frontal language areas."),
    "Superior longitudinal fasciculus": dict(pts=[(-40, 26, 32), (-38, 2, 36), (-36, -22, 38), (-36, -46, 41), (-33, -62, 42)],
                                             colour="#9a6fb8", note="Long front-to-back fibres above the arcuate."),
    "Ventral language pathway": dict(pts=[(-46, -60, -10), (-44, -40, -10), (-38, -16, -12), (-34, 0, -10), (-32, 16, -6),
                                          (-38, 28, 2)],
                                     colour="#5c7fb3", note="Runs through the temporal lobe and extreme capsule to the inferior frontal gyrus."),
    "Fornix": dict(pts=[(-28, -38, -4), (-22, -38, 10), (-12, -30, 20), (-4, -16, 20), (-3, -2, 10), (-3, 2, 0),
                        (-4, -8, -10)],
                   colour="#b5651d", note="Carries output from the hippocampus to the mammillary body."),
    "Papez circuit": dict(pts=[(-26, -24, -14), (-24, -38, -2), (-12, -30, 20), (-3, -6, 14), (-4, -8, -10),
                               (-7, -8, 8), (-8, 14, 28), (-8, -16, 38), (-8, -44, 30), (-22, -40, -8), (-24, -18, -22),
                               (-26, -24, -14)],
                          colour="#c07a2c", note="Hippocampus, fornix, mammillary body, anterior thalamus, cingulate, parahippocampal gyrus, back to hippocampus."),
    "Optic nerve and tract": dict(pts=[(-30, 52, -34), (-18, 34, -22), (-6, 14, -14), (0, 4, -12), (-8, -4, -10),
                                       (-16, -14, -8), (-22, -24, -6)],
                                  colour="#2f8f6f", note="From the eye to the chiasm, where the inner halves of each retina cross, then to the thalamus (LGN)."),
    "Optic radiation (with Meyer's loop)": dict(pts=[(-22, -24, -6), (-30, -16, -12), (-36, -8, -14), (-38, -22, -6),
                                                     (-34, -40, 2), (-28, -62, 4), (-16, -82, 4), (-8, -90, 2)],
                                                colour="#3aa07d", note="Lower fibres loop forward round the temporal horn (Meyer's loop) before running back to visual cortex."),
    "Dorsal column-medial lemniscus": dict(pts=[(-3, -42, -52), (-5, -32, -32), (-9, -23, -14), (-15, -20, 4),
                                                (-22, -24, 20), (-34, -28, 44), (-42, -30, 58)],
                                           colour="#a24a6a", note="Touch, vibration and position sense; crosses in the lower brainstem."),
    "Spinothalamic tract": dict(pts=[(-8, -44, -52), (-11, -33, -32), (-13, -24, -14), (-16, -21, 4),
                                     (-23, -25, 20), (-36, -30, 46), (-44, -32, 56)],
                                colour="#c25b5b", note="Pain and temperature; crosses in the spinal cord, then ascends."),
    "Basal ganglia-thalamocortical loop": dict(pts=[(-30, -6, 62), (-26, 4, 30), (-25, 4, 2), (-18, -3, -2),
                                                    (-12, -12, 6), (-20, -10, 30), (-30, -6, 62)],
                                               colour="#6d6a5f", note="Cortex to striatum to pallidum to thalamus and back to cortex."),
}


def pathway_points(name: str, hemi: str) -> np.ndarray:
    p = PATHWAYS[name]["pts"]
    return spline(p if hemi == "lh" else _mirror(p))


# Schematic arteries (left side; mirrored). Circle of Willis at the base, then the major cortical branches.
ARTERIES: dict[str, dict] = {
    "Vertebral artery": dict(pts=[(-10, -46, -62), (-6, -42, -52), (-2, -38, -46)], side=True, group="vertebrobasilar"),
    "Basilar artery": dict(pts=[(0, -38, -46), (0, -30, -34), (0, -20, -24), (0, -16, -19)], side=False, group="vertebrobasilar"),
    "Posterior cerebral artery (PCA)": dict(pts=[(0, -16, -19), (-10, -18, -17), (-20, -30, -10), (-20, -50, -4),
                                                 (-14, -72, 0), (-10, -86, 2)], side=True, group="PCA"),
    "Posterior communicating artery": dict(pts=[(-11, -18, -17), (-13, -9, -17), (-15, -2, -17)], side=True, group="circle"),
    "Internal carotid artery (ICA)": dict(pts=[(-20, 0, -44), (-18, -2, -32), (-16, 2, -22), (-15, -2, -17)], side=True, group="ICA"),
    "Anterior cerebral artery (ACA)": dict(pts=[(-15, -2, -17), (-8, 8, -14), (-3, 14, -12), (-4, 24, -4), (-4, 34, 10),
                                                (-4, 30, 24), (-4, 12, 32), (-4, -18, 38), (-4, -42, 36)], side=True, group="ACA"),
    "Anterior communicating artery": dict(pts=[(-3, 14, -12), (3, 14, -12)], side=False, group="circle"),
    "Middle cerebral artery (MCA)": dict(pts=[(-15, -2, -17), (-26, 2, -14), (-36, 4, -8), (-40, 0, 2), (-46, -16, 14),
                                              (-48, -34, 22)], side=True, group="MCA"),
    "MCA lower branch": dict(pts=[(-40, 0, 2), (-50, -20, 0), (-52, -42, 4)], side=True, group="MCA"),
    "Lenticulostriate (perforating) arteries": dict(pts=[(-22, 2, -15), (-22, 4, -4), (-21, 4, 8)], side=True, group="perforator",
                                                    extra=[[(-26, 2, -14), (-26, 2, -3), (-25, 2, 9)],
                                                           [(-18, 1, -15), (-18, 3, -5), (-17, 3, 6)]]),
    "Thalamoperforating arteries": dict(pts=[(-5, -17, -18), (-6, -16, -8), (-8, -14, 2)], side=True, group="perforator"),
}


def artery_points(name: str, hemi: str | None) -> list[np.ndarray]:
    a = ARTERIES[name]
    segs = [a["pts"]] + a.get("extra", [])
    if a["side"] and hemi == "rh":
        segs = [_mirror(s) for s in segs]
    return [spline(s, 10) for s in segs]


# Cortical region -> territory (the artery supplying most of the region; after Tatu et al. 1998). Approximate.
TERRITORY = {
    "superiorfrontal": "ACA", "medialorbitofrontal": "ACA", "rostralanteriorcingulate": "ACA",
    "caudalanteriorcingulate": "ACA", "posteriorcingulate": "ACA", "paracentral": "ACA", "precuneus": "ACA",
    "frontalpole": "ACA",
    "rostralmiddlefrontal": "MCA", "caudalmiddlefrontal": "MCA", "parsopercularis": "MCA", "parstriangularis": "MCA",
    "parsorbitalis": "MCA", "lateralorbitofrontal": "MCA", "precentral": "MCA", "postcentral": "MCA",
    "supramarginal": "MCA", "inferiorparietal": "MCA", "superiorparietal": "MCA", "superiortemporal": "MCA",
    "middletemporal": "MCA", "transversetemporal": "MCA", "bankssts": "MCA", "insula": "MCA", "temporalpole": "MCA",
    "inferiortemporal": "PCA", "fusiform": "PCA", "lingual": "PCA", "pericalcarine": "PCA", "cuneus": "PCA",
    "lateraloccipital": "PCA", "parahippocampal": "PCA", "entorhinal": "PCA", "isthmuscingulate": "PCA",
}
# regions lying on the borders between territories (cortical watershed zones), approximate
WATERSHED = {"caudalmiddlefrontal": "ACA-MCA", "superiorparietal": "ACA-MCA", "inferiortemporal": "MCA-PCA",
             "lateraloccipital": "MCA-PCA"}
TERRITORY_COLOURS = {"ACA": "#5b6bbf", "MCA": "#c8873a", "PCA": "#3f9e8a"}
DEEP_TERRITORY = {"thalamus": "PCA (thalamoperforating and thalamogeniculate branches)",
                  "putamen": "MCA (lenticulostriate branches)", "caudate": "MCA lenticulostriate and ACA branches",
                  "pallidum": "MCA lenticulostriate and anterior choroidal branches",
                  "hippocampus": "PCA and anterior choroidal branches"}


# ------------------------------------------------------------------------------------------------- scene

BASE = np.array([222, 217, 207])        # warm grey tissue
LIGHT = dict(ambient=0.55, diffuse=0.7, specular=0.08, roughness=0.6, fresnel=0.1)


def _hex(c: str) -> np.ndarray:
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


def shaded_colours(h: Hemisphere, highlight: dict[str, str] | None = None, dim: float = 0.0,
                   vertex_rgb: np.ndarray | None = None) -> list[str]:
    """Per-vertex colours: sulcal shading on warm grey; highlighted regions in their colour.
    ``vertex_rgb`` (N,3 in 0..255, NaN = keep base) overrides per vertex (used by animations and maps)."""
    s = (0.72 + 0.28 * h.shade)[:, None]
    rgb = np.repeat(BASE[None, :], len(h.V), axis=0)
    if dim:
        rgb = rgb * (1 - dim) + 245 * dim
    for region, col in (highlight or {}).items():
        rgb[h.region == region] = _hex(col)
    if vertex_rgb is not None:
        ok = np.isfinite(vertex_rgb).all(1)
        rgb[ok] = vertex_rgb[ok]
    rgb = np.clip(rgb * s, 0, 255).astype(int)
    return [f"rgb({r},{g},{b})" for r, g, b in rgb]


@dataclass
class Scene:
    """What to draw. Everything optional; the default is both hemispheres of the template cortex."""
    hemis: tuple[str, ...] = HEMIS
    cortex_opacity: float = 1.0
    highlight: dict[str, str] = field(default_factory=dict)          # region -> colour (both hemispheres)
    highlight_by_hemi: dict[str, dict[str, str]] = field(default_factory=dict)
    vertex_rgb: dict[str, np.ndarray] = field(default_factory=dict)  # hemi -> (N,3)
    dim: float = 0.0
    structures: dict[str, tuple[str, float]] = field(default_factory=dict)   # name -> (colour, opacity)
    pathways: dict[str, tuple[str, ...]] = field(default_factory=dict)       # name -> hemis
    arteries: dict[str, str] = field(default_factory=dict)                   # name -> colour ("" = default red)
    extra: list = field(default_factory=list)                                # ready plotly traces
    view: str = "left"
    height: int = 560
    hover_regions: bool = True


VIEWS = {"left": (-1.35, 0.0, 0.2), "right": (1.35, 0.0, 0.2), "front": (0.0, 1.45, 0.25), "back": (0.0, -1.45, 0.25),
         "top": (0.0, -0.05, 1.8), "bottom": (0.0, 0.05, -1.8), "left-front": (-1.05, 0.85, 0.4),
         "inside-left": (1.35, 0.0, 0.2), "inside-right": (-1.35, 0.0, 0.2)}


def pretty_region(name: str) -> str:
    return REGION_NAMES.get(name, name)


REGION_NAMES = {
    "superiorfrontal": "superior frontal gyrus", "rostralmiddlefrontal": "middle frontal gyrus (front)",
    "caudalmiddlefrontal": "middle frontal gyrus (back)", "parsopercularis": "pars opercularis (Broca's area)",
    "parstriangularis": "pars triangularis (Broca's area)", "parsorbitalis": "pars orbitalis",
    "lateralorbitofrontal": "lateral orbitofrontal cortex", "medialorbitofrontal": "medial orbitofrontal cortex",
    "precentral": "precentral gyrus (primary motor cortex)", "postcentral": "postcentral gyrus (primary sensory cortex)",
    "paracentral": "paracentral lobule (leg motor and sensory)", "superiorparietal": "superior parietal lobule",
    "inferiorparietal": "inferior parietal lobule", "supramarginal": "supramarginal gyrus", "precuneus": "precuneus",
    "superiortemporal": "superior temporal gyrus", "middletemporal": "middle temporal gyrus",
    "inferiortemporal": "inferior temporal gyrus", "transversetemporal": "transverse temporal gyrus (primary hearing)",
    "bankssts": "banks of the superior temporal sulcus", "temporalpole": "temporal pole", "entorhinal": "entorhinal cortex",
    "parahippocampal": "parahippocampal gyrus", "fusiform": "fusiform gyrus", "lingual": "lingual gyrus",
    "pericalcarine": "calcarine cortex (primary visual cortex)", "cuneus": "cuneus", "lateraloccipital": "lateral occipital cortex",
    "insula": "insula", "rostralanteriorcingulate": "anterior cingulate (front)", "caudalanteriorcingulate": "anterior cingulate (back)",
    "posteriorcingulate": "posterior cingulate", "isthmuscingulate": "isthmus of the cingulate", "frontalpole": "frontal pole",
    "unknown": "medial wall (no cortex label)", "corpuscallosum": "corpus callosum",
}


def figure(scene: Scene, fs_home: str | None = None) -> go.Figure:
    fs_home = str(fs_home or find_freesurfer_home())
    fig = go.Figure()
    for h in scene.hemis:
        hm = _cortex(fs_home, h)
        hl = dict(scene.highlight)
        hl.update(scene.highlight_by_hemi.get(h, {}))
        cols = shaded_colours(hm, hl, scene.dim, scene.vertex_rgb.get(h))
        side = "Left" if h == "lh" else "Right"
        text = [f"{side} {REGION_NAMES.get(r, r)}" for r in hm.region] if scene.hover_regions else None
        fig.add_trace(go.Mesh3d(x=hm.V[:, 0], y=hm.V[:, 1], z=hm.V[:, 2], i=hm.F[:, 0], j=hm.F[:, 1], k=hm.F[:, 2],
                                vertexcolor=cols, opacity=scene.cortex_opacity, lighting=LIGHT, flatshading=False,
                                lightposition=dict(x=-200 if h == "lh" else 200, y=200, z=300),
                                text=text, hovertemplate="%{text}<extra></extra>" if text else None,
                                hoverinfo="text" if text else "skip", name=f"{side} cortex", showlegend=False))
    if scene.structures:
        meshes = _aseg_meshes(fs_home)
        for name, (col, op) in scene.structures.items():
            if name not in meshes:
                continue
            V, F = meshes[name]
            fig.add_trace(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=F[:, 0], j=F[:, 1], k=F[:, 2], color=col,
                                    opacity=op, lighting=LIGHT, flatshading=False, name=name, showlegend=False,
                                    hovertemplate=f"{name}<extra></extra>"))
    for name, hemis in scene.pathways.items():
        p = PATHWAYS[name]
        for h in hemis:
            P = pathway_points(name, h)
            fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="lines",
                                       line=dict(color=p["colour"], width=9), name=name, showlegend=False,
                                       hovertemplate=f"{name} (schematic)<extra></extra>"))
    for name, col in scene.arteries.items():
        a = ARTERIES[name]
        for h in (HEMIS if a["side"] else (None,)):
            for P in artery_points(name, h):
                fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="lines",
                                           line=dict(color=col or "#b3362f", width=7 if a["group"] != "perforator" else 3),
                                           name=name, showlegend=False,
                                           hovertemplate=f"{name} (schematic)<extra></extra>"))
    for t in scene.extra:
        fig.add_trace(t)
    eye = VIEWS.get(scene.view, VIEWS["left"])
    fig.update_layout(height=scene.height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
                                 bgcolor="rgba(0,0,0,0)",
                                 camera=dict(eye=dict(x=eye[0], y=eye[1], z=eye[2]), up=dict(x=0, y=0, z=1))),
                      showlegend=False, uirevision="keep")
    return fig


# ------------------------------------------------------------------------------------------ simple shapes

def ellipsoid(centre, radii, n: int = 18, axis=None) -> tuple[np.ndarray, np.ndarray]:
    """Ellipsoid mesh (display only). ``axis`` (3,) orients the first radius along that direction."""
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(0, np.pi, n // 2 + 1))
    X = np.c_[(np.cos(u) * np.sin(v)).ravel() * radii[0], (np.sin(u) * np.sin(v)).ravel() * radii[1],
              np.cos(v).ravel() * radii[2]]
    if axis is not None:
        a = np.asarray(axis, float)
        a /= np.linalg.norm(a)
        t = np.cross(a, [0, 0, 1.0])
        if np.linalg.norm(t) < 1e-6:
            t = np.array([0, 1.0, 0])
        t /= np.linalg.norm(t)
        b = np.cross(a, t)
        X = X @ np.vstack([a, t, b])
    X = X + np.asarray(centre, float)
    rows, cols = n // 2 + 1, n
    F = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            p = r * cols + c
            F += [(p, p + 1, p + cols), (p + 1, p + cols + 1, p + cols)]
    return X, np.asarray(F)


def mesh_trace(V, F, colour: str, opacity: float = 1.0, name: str = "") -> go.Mesh3d:
    return go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=F[:, 0], j=F[:, 1], k=F[:, 2], color=colour, opacity=opacity,
                     lighting=LIGHT, name=name, showlegend=False, hovertemplate=f"{name}<extra></extra>" if name else None)


def line_trace(points, colour: str, width: int = 6, name: str = "", dash: str | None = None) -> go.Scatter3d:
    P = np.asarray(points, float)
    return go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="lines", line=dict(color=colour, width=width, dash=dash),
                        name=name, showlegend=False, hovertemplate=f"{name}<extra></extra>" if name else None)


def markers_trace(points, colour: str, size: int = 5, name: str = "") -> go.Scatter3d:
    P = np.asarray(points, float)
    return go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers", marker=dict(color=colour, size=size),
                        name=name, showlegend=False, hovertemplate=f"{name}<extra></extra>" if name else None)


def structure_centre(name: str, fs_home: str | None = None) -> np.ndarray:
    V, _ = structures(fs_home)[name]
    return V.mean(0)


def structure_axis(name: str, fs_home: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre, long axis (unit vector) and half-length of a structure (display only, for drawing devices)."""
    V, _ = structures(fs_home)[name]
    c = V.mean(0)
    w, U = np.linalg.eigh(np.cov((V - c).T))
    a = U[:, -1]
    if a[1] > 0:                 # point it backwards (posterior), a convention for drawing
        a = -a
    proj = (V - c) @ a
    return c, a, float(np.percentile(np.abs(proj), 95))
