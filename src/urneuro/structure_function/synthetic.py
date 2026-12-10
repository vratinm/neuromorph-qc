"""SYNTHETIC structure–function cohort with KNOWN effects, for tests and demonstrations only.

Nothing here describes a person. Subject IDs start with ``SYNTH-SF`` and every table carries ``synthetic=True``.

Geometry: each patient gets the synthetic icosphere hemisphere of :func:`urneuro.synthetic.hemisphere_geometry`
with a patient-specific thickness field (the shared smooth field plus a patient offset and a few smooth bumps), so
regions differ in thickness, and thickness also varies inside each region. SEEG shafts enter obliquely; contacts
are numbered from the deepest (1) outwards, as in the clinical tables. Contact thickness is measured exactly as
for real patients: the 5 mm geodesic disc of :func:`urneuro.electrodes.geodesic.sample_disc` on the midthickness
surface, with the same eligibility rules (distance to midthickness, tissue, medial wall, disc coverage).

Spike model (counts per window, negative binomial, offset = recorded minutes):

    log(rate per minute) = patient intercept
                           + region effect           (correlated with the region's mean thickness: a deliberate
                                                      confound, so raw thickness looks related to spiking even
                                                      with ``effect = 0``)
                           + effect · region-relative z of the contact's thickness
                           + shaft random effect + contact noise

``effect = 0`` gives the null cohort: no within-region association at all.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .. import synthetic as base
from ..electrodes import geodesic
from .inputs import CLASS_ORDER, CONTACT_COLUMNS

SYNTHETIC_LABEL = base.SYNTHETIC_LABEL
PREFIX = "SYNTH-SF"
GEODESIC = {"radius_mm": 5.0, "edge_scale": 1.06, "summary": "uniform_mean", "min_valid_vertices": 10,
            "min_valid_fraction": 0.5, "min_area_coverage": 0.5, "min_extent_fraction": 0.9}
SPACING_MM = 3.5
REGION_LEVEL_MM = dict(base._REGION_MEAN_MM)   # region thickness levels (mm), shared by all SYNTHETIC patients
VERTEX_NOISE_MM = 0.25


def patient_geometry(hemi: str, rng: np.random.Generator, level: int = 5) -> dict[str, np.ndarray]:
    """Synthetic hemisphere with a patient-specific thickness field (mm; 0 on the medial wall).

    Thickness = the region's level (:data:`REGION_LEVEL_MM`, the same in every patient) + a patient offset + smooth
    local patches of about 6 mm + a little vertex noise. Position inside a region carries no other signal, so the
    region-relative z of a contact is unrelated to which region it is in.
    """
    g = base.hemisphere_geometry(hemi, level)
    unit, R = g["unit"], float(g["radius"])
    names = np.array(base.REGIONS)[g["labels"]]
    th = np.array([REGION_LEVEL_MM.get(n, 0.0) for n in names]) + rng.normal(0, 0.08)
    for _ in range(14):                                  # smooth bumps (local thick/thin patches)
        c = unit[rng.integers(len(unit))]
        d2 = ((unit - c) ** 2).sum(1) * R ** 2
        th += rng.normal(0, 0.3) * np.exp(-d2 / (2 * 6.0 ** 2))
    th += rng.normal(0, VERTEX_NOISE_MM, size=len(th))   # vertex-level noise, as in real FreeSurfer maps
    th = np.clip(th, 1.2, 4.5)
    th[g["labels"] == 0] = 0.0
    out = dict(g)
    out.update(thickness=th, pial=g["centre"] + (R + th)[:, None] * unit,
               midthickness=g["centre"] + (R + th / 2)[:, None] * unit, valid=(g["labels"] > 0) & (th > 0))
    return out


def _shaft(g: dict, rng: np.random.Generator, n: int, entries: list[np.ndarray]) -> np.ndarray:
    """Contact positions (deepest first) of one oblique shaft entering lateral cortex, at least about 12 mm from
    the other shafts' entry points (``entries`` is updated)."""
    unit, R = g["unit"], float(g["radius"])
    lateral = np.flatnonzero((unit[:, 0] < 0.2) if g["centre"][0] < 0 else (unit[:, 0] > -0.2))
    lateral = lateral[g["labels"][lateral] > 0]
    for _ in range(50):
        u = unit[int(rng.choice(lateral))]
        if all(np.linalg.norm(u - e) * R > 12.0 for e in entries):
            break
    entries.append(u)
    t = np.cross(u, rng.normal(size=3))
    t /= np.linalg.norm(t)
    theta = np.radians(rng.uniform(35, 60))              # angle below the tangent plane: oblique entry
    d = np.cos(theta) * t - np.sin(theta) * u
    start = g["centre"] + (R + 3.0 + rng.uniform(0, 2)) * u
    P = start + np.outer(np.arange(n) * SPACING_MM, d)    # superficial -> deep
    return P[::-1]                                        # contact 1 = deepest


def _measure(g: dict, P: np.ndarray, mg: geodesic.MeshGraph, tree: cKDTree, max_dist_mid_mm: float,
             max_white_mm: float = 2.0) -> list[dict]:
    """Mapping and disc thickness for each contact, following electrodes.mapping's rules and wording."""
    R, centre = float(g["radius"]), g["centre"]
    names = np.array(base.REGIONS)
    rows = []
    for p in P:
        dist, v = tree.query(p)
        v = int(v)
        r = float(np.linalg.norm(p - centre))
        th_v = float(g["thickness"][v])
        if r <= 0.35 * R:
            tissue = "subcortical"
        elif r < R:
            tissue = "white_matter"
        elif r <= R + max(th_v, 1e-6):
            tissue = "cortical_gm"
        else:
            tissue = "out_of_brain"
        row = {"nearest_vertex": v, "region": str(names[g["labels"][v]]), "dist_mid_vertex_mm": float(dist),
               "tissue_class": tissue, "nearest_vertex_thickness_mm": th_v if g["valid"][v] else np.nan}
        reason = None
        if tissue == "subcortical":
            reason = ("deep_or_white_matter", "tissue class subcortical")
        elif dist > max_dist_mid_mm:
            reason = ("too_far_from_cortex", f"{dist:.2f} mm from midthickness > {max_dist_mid_mm} mm")
        elif tissue == "white_matter" and R - r > max_white_mm:
            reason = ("deep_or_white_matter", f"white matter, {R - r:.2f} mm from white surface > {max_white_mm} mm")
        elif not g["valid"][v]:
            reason = ("invalid_thickness_values", "anchor vertex on medial wall / invalid thickness (unknown)")
        if reason is None:
            s = geodesic.sample_disc(mg, v, g["thickness"], g["valid"], GEODESIC, g["labels"])
            idx, _ = mg.disc(v, s["geodesic_radius_mm"])
            e = geodesic.euclidean_ball(tree, g["midthickness"], g["midthickness"][v], s["geodesic_radius_mm"],
                                        g["thickness"], g["valid"], idx)
            row.update(thickness_mm=s["local_thickness_mm"], thickness_median_mm=s["thickness_median_mm"],
                       thickness_area_weighted_mm=s["thickness_area_weighted_mm"],
                       euclid_ball_mean_mm=e["euclid_ball_mean_mm"], disc_valid_fraction=s["disc_valid_fraction"],
                       disc_area_coverage=s["disc_area_coverage"])
            if not s["coverage_ok"]:
                reason = ("insufficient_geodesic_coverage", s["coverage_failures"])
        row["eligible"] = reason is None
        row["missingness"] = reason[0] if reason else ""
        row["missingness_reason"] = reason[1] if reason else ""
        if reason:
            row["thickness_mm"] = np.nan
        rows.append(row)
    return rows


def disc_radii(g: dict, vertices: np.ndarray, radii: tuple[float, ...] = (3.0, 5.0, 10.0),
               mg: geodesic.MeshGraph | None = None, gcfg: dict | None = None) -> pd.DataFrame:
    """Disc thickness at several radii for the given anchor vertices of one synthetic hemisphere."""
    from .stats import disc_radius_table
    mg = mg or geodesic.MeshGraph.build(g["midthickness"], g["faces"], GEODESIC["edge_scale"])
    return disc_radius_table(mg, g["thickness"], g["valid"], g["labels"], vertices, radii, gcfg or GEODESIC)


def sf_cohort(n_patients: int = 8, seed: int = 0, effect: float = -0.3, n_windows: int = 12,
              window_minutes: float = 120.0, confound: float = 0.8, level: int = 5, max_dist_mid_mm: float = 4.0,
              radii: tuple[float, ...] = (3.0, 5.0, 10.0), nb_dispersion: float = 4.0) -> dict:
    """SYNTHETIC structure–function cohort. Returns ``contacts`` (same columns as ``inputs.subject_contacts``),
    ``counts`` (subject, contact_id, start_h, minutes, n_spikes), ``geometry`` ({subject: {hemi: surfaces}}),
    ``radii`` (disc thickness at several radii for eligible contacts) and ``truth`` (injected parameters and the
    true log rate per contact)."""
    rng = np.random.default_rng(seed)
    regs = [r for r in base.REGIONS if r != "unknown"]
    # region effect on spiking from the cohort-level region mean of the shared thickness field (the confound)
    rmean = pd.Series({r: REGION_LEVEL_MM[r] for r in regs})
    region_effect = (confound * (rmean - rmean.mean()) / rmean.std(ddof=0)).to_dict()
    contacts, counts, truth_rows, geometry, radius_rows = [], [], [], {}, []
    for p in range(n_patients):
        sid = f"{PREFIX}{p + 1:02d}"
        hemi = "lh" if rng.random() < 0.5 else "rh"
        g = patient_geometry(hemi, rng, level)
        geometry[sid] = {hemi: g}
        mg = geodesic.MeshGraph.build(g["midthickness"], g["faces"], GEODESIC["edge_scale"])
        tree = cKDTree(g["midthickness"])
        names = np.array(base.REGIONS)[g["labels"]]
        reg_stats = {r: (float(g["thickness"][g["valid"] & (names == r)].mean()),
                         float(g["thickness"][g["valid"] & (names == r)].std(ddof=0))) for r in regs}
        a_p = rng.normal(np.log(0.8), 0.6)
        n_shafts = int(rng.integers(8, 11))
        rows, entries = [], []
        for s in range(n_shafts):
            letter = chr(ord("A") + s)
            n = int(rng.integers(8, 13))
            P = _shaft(g, rng, n, entries)
            shaft_re = rng.normal(0, 0.3)
            for k, (pos, m) in enumerate(zip(P, _measure(g, P, mg, tree, max_dist_mid_mm)), start=1):
                rm, rs = reg_stats.get(m["region"], (np.nan, np.nan))
                z = (m["thickness_mm"] - rm) / rs if m["eligible"] else np.nan
                # the true thickness signal for every contact: measured z if eligible, otherwise from the nearest
                # vertex (so ineligible contacts still follow the same model)
                z_true = z if np.isfinite(z) else ((m["nearest_vertex_thickness_mm"] - rm) / rs
                                                   if np.isfinite(m["nearest_vertex_thickness_mm"]) and rs > 0
                                                   else 0.0)
                log_rate = (a_p + region_effect.get(m["region"], 0.0) + effect * z_true + shaft_re
                            + rng.normal(0, 0.35))
                rows.append({"subject": sid, "contact_id": f"{letter}{k}", "shaft": letter, "contact_number": k,
                             "hemisphere": hemi, "x_mm": pos[0], "y_mm": pos[1], "z_mm": pos[2],
                             "region_mean_mm": rm if m["region"] in reg_stats else np.nan,
                             "region_sd_mm": rs if m["region"] in reg_stats else np.nan,
                             "thickness_region_z": z, "_log_rate": log_rate, "_shaft_re": shaft_re, **m})
        t = pd.DataFrame(rows)
        # clinical classes: the shaft with the highest true burden holds the onset; two more shafts propagation;
        # in labelled patients two further shafts are explicitly non-involved; the rest stay not labelled
        burden = t.groupby("shaft")["_log_rate"].mean().sort_values(ascending=False)
        onset_shaft = burden.index[0]
        prop = list(burden.index[1:3])
        rest = [s for s in burden.index[3:]]
        rng.shuffle(rest)
        labelled = p < max(1, int(round(0.75 * n_patients)))
        non_inv = rest[:2] if labelled else []
        cls = np.full(len(t), "not_labelled", dtype=object)
        on = t.shaft.eq(onset_shaft)
        cls[on & (t._log_rate >= t.loc[on, "_log_rate"].median())] = "onset"
        cls[on & (t._log_rate < t.loc[on, "_log_rate"].median())] = "propagation"
        cls[t.shaft.isin(prop)] = "propagation"
        cls[t.shaft.isin(non_inv)] = "non_involved"
        if not labelled:
            cls[:] = "not_labelled"
        t["clinical_class"] = cls
        t["synthetic"] = True
        # spike counts: negative binomial per window, minutes lost to artifacts vary by window
        lost = rng.uniform(0.0, 0.15, size=n_windows)
        minutes = window_minutes * (1 - lost)
        window_factor = rng.normal(0, 0.2, size=n_windows)  # shared by every contact of the patient
        for _, c in t.iterrows():
            mu = np.exp(c["_log_rate"] + window_factor) * minutes
            n_sp = rng.negative_binomial(nb_dispersion, nb_dispersion / (nb_dispersion + mu))
            counts += [{"subject": sid, "contact_id": c.contact_id, "start_h": w * window_minutes / 60.0,
                        "minutes": float(minutes[w]), "n_spikes": int(n_sp[w])} for w in range(n_windows)]
            truth_rows.append({"subject": sid, "contact_id": c.contact_id, "true_log_rate_per_min": c["_log_rate"],
                               "region_effect": region_effect.get(c["region"], 0.0),
                               "shaft_effect": c["_shaft_re"]})
        el = t[t.eligible]
        if len(el) and radii:
            rt = disc_radii(g, el["nearest_vertex"].to_numpy(int), radii, mg)
            rt.insert(0, "contact_id", el["contact_id"].to_numpy())
            rt.insert(0, "subject", sid)
            radius_rows.append(rt)
        contacts.append(t)
    ct = pd.concat(contacts, ignore_index=True)
    vertices = ct[["subject", "contact_id", "nearest_vertex"]]
    ct = ct[CONTACT_COLUMNS]
    assert set(ct.clinical_class) <= set(CLASS_ORDER)
    truth = {"effect": effect, "confound": confound, "region_effect": region_effect,
             "region_mean_thickness_mm": rmean.to_dict(), "seed": seed, "n_windows": n_windows,
             "window_minutes": window_minutes, "nb_dispersion": nb_dispersion,
             "contacts": pd.DataFrame(truth_rows), "nearest_vertex": vertices, "label": SYNTHETIC_LABEL}
    return {"contacts": ct, "counts": pd.DataFrame(counts), "geometry": geometry,
            "radii": pd.concat(radius_rows, ignore_index=True) if radius_rows else pd.DataFrame(),
            "truth": truth, "synthetic": True, "label": SYNTHETIC_LABEL}
