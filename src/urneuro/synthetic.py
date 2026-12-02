"""SYNTHETIC FreeSurfer-like subjects for tests and demonstrations.

Everything written here is artificial and labelled as such (subject IDs start with ``SYNTH``, build stamp
``freesurfer-SYNTHETIC-…``, a ``SYNTHETIC_DATA.txt`` marker in the subject directory). These data never
describe a person and must never be mixed with real-patient outputs.

Geometry: each hemisphere is an icosphere "white" surface; the "pial" surface is the white surface pushed
outward along the radial normal by a known thickness field, so thickness, areas and geodesic distances are
known analytically.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

SYNTH_MARKER = "SYNTHETIC_DATA.txt"
REGIONS = ["unknown", "superiorfrontal", "precentral", "postcentral", "superiorparietal",
           "lateraloccipital", "superiortemporal", "middletemporal", "insula"]


def icosphere(level: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Unit icosphere (vertices on the unit sphere, outward-oriented faces)."""
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], dtype=float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                  [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], dtype=np.int64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(level):
        verts = list(v)
        cache: dict[tuple[int, int], int] = {}

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = (verts[a] + verts[b]) / 2
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        nf = []
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        v, f = np.array(verts), np.array(nf, dtype=np.int64)
    return v, f


def flat_mesh(n: int = 41, spacing: float = 1.0, jitter: float = 0.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Planar triangulated grid in z=0 (true geodesic = in-plane Euclidean distance)."""
    rng = np.random.default_rng(seed)
    xs = (np.arange(n) - (n - 1) / 2) * spacing
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    P = np.c_[X.ravel(), Y.ravel(), np.zeros(n * n)]
    if jitter:
        interior = (np.abs(P[:, 0]) < xs.max()) & (np.abs(P[:, 1]) < xs.max())
        P[interior, :2] += rng.uniform(-jitter, jitter, size=(interior.sum(), 2)) * spacing
    idx = np.arange(n * n).reshape(n, n)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            if (i + j) % 2 == 0:
                F += [[a, b, c], [a, c, d]]
            else:
                F += [[a, b, d], [b, c, d]]
    return P, np.array(F, dtype=np.int64)


def thickness_field(unit: np.ndarray) -> np.ndarray:
    """Known smooth thickness (mm) on the unit sphere: 2.5 + 0.6·z + 0.3·sin(3·atan2(y, x))."""
    return 2.5 + 0.6 * unit[:, 2] + 0.3 * np.sin(3 * np.arctan2(unit[:, 1], unit[:, 0]))


def _labels(unit: np.ndarray, hemi: str) -> np.ndarray:
    """Medial cap (toward the midline) = 'unknown'; the rest split into 8 longitude sectors."""
    medial = unit[:, 0] > 0.85 if hemi == "lh" else unit[:, 0] < -0.85
    ang = np.arctan2(unit[:, 2], unit[:, 1])
    sector = ((ang + np.pi) / (2 * np.pi) * 8).astype(int).clip(0, 7) + 1
    lab = sector.astype(np.int64)
    lab[medial] = 0
    return lab


def _ctab(n: int) -> np.ndarray:
    rng = np.random.default_rng(7)
    rgb = rng.integers(20, 235, size=(n, 3))
    ct = np.c_[rgb, np.zeros(n, int), rgb[:, 0] + rgb[:, 1] * 256 + rgb[:, 2] * 65536]
    return ct.astype(np.int64)


# Conformed-like geometry (LIA orientation as FreeSurfer's orig.mgz), with a non-zero c_ras so that
# scanner RAS and surface RAS differ, exactly the trap the coordinate code must handle.
SHAPE = (96, 96, 96)
VOXEL_MM = 2.0
C_RAS = np.array([4.0, -18.0, 11.0])


def conformed_affines() -> tuple[np.ndarray, np.ndarray]:
    """(scanner vox2ras, tkr vox2ras) for the synthetic LIA grid."""
    R = np.array([[-1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float) * VOXEL_MM   # columns: i→-x, j→-z, k→+y
    centre = np.array(SHAPE, dtype=float) / 2
    tkr = np.eye(4)
    tkr[:3, :3] = R
    tkr[:3, 3] = -R @ centre
    scanner = tkr.copy()
    scanner[:3, 3] += C_RAS
    return scanner, tkr


def hemisphere_geometry(hemi: str, level: int = 4, radius: float = 28.0) -> dict[str, np.ndarray]:
    unit, faces = icosphere(level)
    centre = np.array([-32.0 if hemi == "lh" else 32.0, -5.0, 8.0])
    th = thickness_field(unit)
    lab = _labels(unit, hemi)
    th = np.where(lab == 0, 0.0, th)            # FreeSurfer writes 0 thickness on the medial wall
    white = centre + radius * unit
    pial = centre + (radius + th)[:, None] * unit
    return {"unit": unit, "faces": faces, "centre": centre, "radius": np.array(radius), "thickness": th,
            "labels": lab, "white": white, "pial": pial}


def write_subject(subjects_dir: str | Path, subject: str = "SYNTH01", level: int = 4,
                  stats_offset: float = 0.0, finished: bool = True,
                  region_offsets: dict[str, float] | None = None) -> Path:
    """Write a synthetic FreeSurfer subject. ``stats_offset`` shifts the native ThickAvg (longitudinal demos);
    ``region_offsets`` adds a further shift to named regions' ThickAvg only (MeanThickness is unchanged)."""
    if not subject.startswith("SYNTH"):
        raise ValueError("synthetic subject IDs must start with 'SYNTH'")
    sd = Path(subjects_dir) / subject
    for d in ("surf", "label", "stats", "mri", "scripts"):
        (sd / d).mkdir(parents=True, exist_ok=True)
    (sd / SYNTH_MARKER).write_text("Synthetic test data generated by urneuro.synthetic. Not a person.\n")
    scanner, tkr = conformed_affines()
    vol_info = {"head": np.array([2, 0, 20], dtype=np.int32), "valid": "1  # volume info valid",
                "filename": "orig.mgz", "volume": np.array(SHAPE), "voxelsize": np.array([VOXEL_MM] * 3),
                "xras": np.array([-1.0, 0, 0]), "yras": np.array([0, 0, -1.0]), "zras": np.array([0, 1.0, 0]),
                "cras": C_RAS}
    geo = {}
    for h in ("lh", "rh"):
        g = hemisphere_geometry(h, level)
        geo[h] = g
        nib.freesurfer.write_geometry(str(sd / "surf" / f"{h}.white"), g["white"], g["faces"], volume_info=vol_info)
        nib.freesurfer.write_geometry(str(sd / "surf" / f"{h}.pial"), g["pial"], g["faces"], volume_info=vol_info)
        infl = g["centre"] + 1.15 * (g["white"] - g["centre"])
        nib.freesurfer.write_geometry(str(sd / "surf" / f"{h}.inflated"), infl, g["faces"], volume_info=vol_info)
        nib.freesurfer.write_morph_data(str(sd / "surf" / f"{h}.thickness"), g["thickness"].astype(np.float32))
        area = vertex_areas(g["white"], g["faces"])
        nib.freesurfer.write_morph_data(str(sd / "surf" / f"{h}.area"), area.astype(np.float32))
        nib.freesurfer.write_annot(str(sd / "label" / f"{h}.aparc.annot"), g["labels"], _ctab(len(REGIONS)),
                                   REGIONS, fill_ctab=True)
        _write_stats(sd / "stats" / f"{h}.aparc.stats", subject, h, g, area, stats_offset, region_offsets)
    _write_volumes(sd, geo, scanner)
    (sd / "scripts" / "build-stamp.txt").write_text("freesurfer-SYNTHETIC-7.3.2-00000000-test\n")
    log = sd / "scripts" / "recon-all.log"
    log.write_text("SYNTHETIC\nVolume information for SYNTHETIC/mri/rawavg.mgz\n"
                   "    dimensions: 256 x 256 x 256\n   voxel sizes: 1.000000, 1.000000, 1.000000\n"
                   "Orientation   : LIA\n"
                   "orig.nofix lheno =  -12, rheno = -8\n7 defects found, arbitrating\n"
                   "5 defects found, arbitrating\n#@#%# recon-all-run-time-hours 0.000\n")
    status = "#@# MotionCor SYNTHETIC\n" + (f"recon-all -s {subject} finished without error at SYNTHETIC\n"
                                            if finished else "")
    (sd / "scripts" / "recon-all-status.log").write_text(status)
    return sd


def vertex_areas(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """One third of the area of each incident triangle (FreeSurfer's ?h.area convention)."""
    tri = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    a = np.zeros(len(v))
    for k in range(3):
        np.add.at(a, f[:, k], tri / 3)
    return a


def _write_stats(path: Path, subject: str, hemi: str, g: dict, area: np.ndarray, offset: float,
                 region_offsets: dict[str, float] | None = None) -> None:
    lines = ["# Table of FreeSurfer cortical parcellation anatomical statistics ", "# SYNTHETIC",
             "# generating_program urneuro.synthetic", "# cvs_version SYNTHETIC-7.3.2",
             f"# subjectname {subject}", f"# hemi {hemi}", "# user should-not-be-exported",
             "# hostname should-not-be-exported"]
    cortex = g["labels"] > 0
    t = g["thickness"]
    # FreeSurfer's ThickAvg/MeanThickness are uniform vertex means within the cortex label
    mean_all = float(t[cortex].mean()) + offset
    lines += [f"# Measure Cortex, NumVert, Number of Vertices, {int(cortex.sum())}, unitless",
              f"# Measure Cortex, WhiteSurfArea, White Surface Total Area, {area[cortex].sum():.0f}, mm^2",
              f"# Measure Cortex, MeanThickness, Mean Thickness, {mean_all:.5f}, mm",
              "# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd MeanCurv GausCurv FoldInd CurvInd"]
    for k, name in enumerate(REGIONS):
        if k == 0:
            continue
        m = g["labels"] == k
        if not m.any():
            continue
        ta = float(t[m].mean()) + offset + float((region_offsets or {}).get(name, 0.0))
        lines.append(f"{name:<40} {int(m.sum()):6d} {area[m].sum():6.0f} {area[m].sum() * ta:6.0f} "
                     f"{ta:6.3f} {t[m].std():5.3f} 0.100 0.020 5 1.0")
    path.write_text("\n".join(lines) + "\n")


def _write_volumes(sd: Path, geo: dict, scanner: np.ndarray) -> None:
    _, tkr = conformed_affines()
    ijk = np.indices(SHAPE).reshape(3, -1).T
    xyz = (tkr @ np.c_[ijk, np.ones(len(ijk))].T).T[:, :3]
    ribbon = np.zeros(len(ijk), np.int16)
    aseg = np.zeros(len(ijk), np.int16)
    for h, (wm, gm, ctx) in {"lh": (2, 3, 3), "rh": (41, 42, 42)}.items():
        g = geo[h]
        rel = xyz - g["centre"]
        r = np.linalg.norm(rel, axis=1)
        u = rel / np.maximum(r[:, None], 1e-9)
        tloc = thickness_field(u)
        inside_w = r <= g["radius"]
        inside_p = r <= g["radius"] + tloc
        ribbon[inside_p & ~inside_w] = gm
        ribbon[inside_w] = wm
        aseg[inside_p & ~inside_w] = ctx
        aseg[inside_w] = wm
        deep = r <= 0.35 * g["radius"]                   # a "subcortical" core (thalamus label)
        aseg[deep] = 10 if h == "lh" else 49
        ribbon[deep] = 0
    brain = np.where(aseg > 0, 80, 0).astype(np.uint8)
    brain[ribbon == 2] = brain[ribbon == 41] = 0
    brain = np.where(np.isin(ribbon, [2, 41]), 110, brain).astype(np.uint8)
    for name, arr, dt in (("ribbon", ribbon, np.int32), ("aseg", aseg, np.int32), ("brain", brain, np.uint8),
                          ("orig", brain, np.uint8), ("T1", brain, np.uint8)):
        img = nib.MGHImage(arr.reshape(SHAPE).astype(dt), scanner)
        nib.save(img, str(sd / "mri" / f"{name}.mgz"))


def write_rave_electrodes(path: str | Path, subject: str = "SYNTH01") -> Path:
    """RAVE/YAEL-style electrodes.csv for the synthetic subject: two shafts entering lh cortex.

    Shaft "A": 8 contacts, 3.5 mm spacing, radial from outside the pial surface into white matter.
    Shaft "B": 6 contacts passing through the deep "subcortical" core (never cortical).
    Coord_* = surface RAS (tkrRAS); T1R/A/S = scanner RAS (= tkr + c_ras), as RAVE writes them.
    """
    import pandas as pd

    g = hemisphere_geometry("lh")
    u = np.array([-0.6, 0.3, 0.74])
    u /= np.linalg.norm(u)
    start = g["centre"] + (g["radius"] + 6.0) * u          # outside the pial surface
    A = start - np.outer(np.arange(8) * 3.5, u)
    v = np.array([-1.0, 0.0, 0.0])
    B = g["centre"] + np.outer(np.linspace(-20, -2.5, 6), -v)
    rows = []
    for shaft, P in (("A", A), ("B", B)):
        for i, p in enumerate(P, start=1):
            s = p + C_RAS
            rows.append({"Electrode": len(rows) + 1, "Coord_x": p[0], "Coord_y": p[1], "Coord_z": p[2],
                         "Label": f"{shaft}{i}", "LabelPrefix": shaft, "ContactOrder": i, "Hemisphere": "left",
                         "T1R": s[0], "T1A": s[1], "T1S": s[2], "SubjectCode": subject})
    df = pd.DataFrame(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def write_longitudinal_demo(subjects_dir: str | Path, subject: str = "SYNTHL", level: int = 3,
                            dates: tuple[str, ...] = ("2020-01-15", "2021-07-15"),
                            offsets: tuple[float, ...] = (0.0, -0.045),
                            region_offsets: tuple[dict[str, float] | None, ...] | None = None) -> dict:
    """SYNTHETIC longitudinal dataset in FreeSurfer's naming: <tp>, <base>, <tp>.long.<base>.

    ``region_offsets`` (one dict or None per time point) adds region-specific ThickAvg shifts.
    Returns the per-subject config block (timepoints, base) to merge into ``cfg['subjects']``.
    """
    sd = Path(subjects_dir)
    base = f"{subject}_base"
    tps = [f"{subject}_tp{i + 1}" for i in range(len(dates))]
    roff = list(region_offsets) if region_offsets is not None else [None] * len(tps)
    for tp, off, ro in zip(tps, offsets, roff):
        write_subject(sd, tp, level=level, stats_offset=off, region_offsets=ro)
        long_name = f"{tp}.long.{base}"
        write_subject(sd, "SYNTH_tmp", level=level, stats_offset=off, region_offsets=ro)
        (sd / "SYNTH_tmp").rename(sd / long_name)
    write_subject(sd, base, level=level)
    (sd / base / "base-tps").write_text("\n".join(tps) + "\n")
    return {"timepoints": [{"id": tp, "acquisition_date": d} for tp, d in zip(tps, dates)],
            "longitudinal_base": base, "longitudinal_subjects_dir": str(sd)}


# ------------------------------------------------------------------------------------ research cohort (tables)

SYNTHETIC_LABEL = "SYNTHETIC DEMONSTRATION — not research data"
_REGION_MEAN_MM = {"superiorfrontal": 2.75, "precentral": 2.55, "postcentral": 2.15, "superiorparietal": 2.30,
                   "lateraloccipital": 2.25, "superiortemporal": 2.85, "middletemporal": 2.95, "insula": 3.05}


def research_cohort(n_patients: int = 10, seed: int = 0, n_timepoints: int = 2, base_rate: float = -0.015,
                    spike_effect_within: float = -0.004, spike_effect_between: float = 0.0,
                    slope_sd: float = 0.004, intercept_sd: float = 0.12, measurement_sd: float = 0.02,
                    n_acquisition_mismatch: int = 2, acquisition_bias: float = -0.03, level: int = 3,
                    contacts_per_region: tuple[int, int] = (2, 4)) -> dict:
    """SYNTHETIC multi-patient longitudinal cohort with baseline SEEG-like spike rates and KNOWN effects.

    Nothing here describes a person. Regions are the synthetic sectors (:data:`REGIONS`), so the same labels exist on
    the synthetic surface (:func:`hemisphere_geometry`) and the contacts can be drawn on it.

    Generative model (per patient p, region r; t in years since that patient's baseline):

    * true annualized change ``c_pr = base_rate + u_p + β_w·(s_pr − s̄_p) + β_b·(s̄_p − s̄)`` for regions sampled by
      electrodes (``s`` = region spike rate, spikes/min; ``s̄_p`` = patient mean over sampled regions), and
      ``base_rate + u_p`` elsewhere; ``u_p ~ N(0, slope_sd)``;
    * observed thickness ``y_prt = μ_r + a_p + e_pr + c_pr·t + ε``, ``a_p ~ N(0, intercept_sd)``,
      ``e_pr ~ N(0, 0.05)``, ``ε ~ N(0, measurement_sd)``;
    * ``n_acquisition_mismatch`` patients have every follow-up shifted by ``acquisition_bias`` mm (an acquisition
      change, flagged as failing ``acquisition_settings_match``), which is NOT part of the true change.

    Spike rates are one baseline (SEEG admission) measurement per contact: they are not longitudinal.
    Returns tables: ``thickness`` (same columns as longitudinal.thickness_table), ``contacts``, ``covariates``,
    ``qc`` (per subject) and ``truth`` (injected parameters and the per-region true change).
    """
    rng = np.random.default_rng(seed)
    regs = [r for r in REGIONS if r != "unknown"]
    geo = {h: hemisphere_geometry(h, level) for h in ("lh", "rh")}
    th_rows, ct_rows, cov_rows, qc_rows, truth_rows = [], [], [], [], []
    mismatch = set(rng.choice(n_patients, size=min(n_acquisition_mismatch, n_patients), replace=False).tolist())
    patients = []
    for p in range(n_patients):
        sid = f"SYNTHR{p + 1:02d}"
        hemi = "lh" if rng.random() < 0.5 else "rh"
        sampled = list(rng.choice(regs, size=5, replace=False))
        soz = sampled[0]
        irritative = sampled[1:1 + int(rng.integers(1, 3))]
        factor = float(np.exp(rng.normal(0, 0.4)))          # between-patient differences in overall spiking
        rate = {}
        for r in sampled:
            if r == soz:
                rate[r] = 8.0 * factor * float(np.exp(rng.normal(0, 0.25)))
            elif r in irritative:
                rate[r] = 4.0 * factor * float(np.exp(rng.normal(0, 0.25)))
            else:
                rate[r] = float(rng.uniform(0.0, 0.4))
        patients.append({"sid": sid, "hemi": hemi, "sampled": sampled, "soz": soz, "irritative": irritative,
                         "rate": rate})
    grand = float(np.mean([np.mean(list(pt["rate"].values())) for pt in patients]))
    for p, pt in enumerate(patients):
        sid, hemi = pt["sid"], pt["hemi"]
        pmean = float(np.mean(list(pt["rate"].values())))
        u_p, a_p = rng.normal(0, slope_sd), rng.normal(0, intercept_sd)
        start = np.datetime64("2018-01-01") + np.timedelta64(int(rng.integers(0, 720)), "D")
        gaps = rng.uniform(1.0, 4.0, size=n_timepoints - 1)
        years = np.r_[0.0, np.cumsum(gaps)]
        dates = [str(start + np.timedelta64(int(round(y * 365.25)), "D")) for y in years]
        bad = p in mismatch
        cov_rows.append({"subject": sid, "age_at_baseline": float(np.round(rng.uniform(18, 50), 1)),
                         "sex": "F" if rng.random() < 0.5 else "M", "implanted_hemisphere": hemi})
        qc_rows.append({"subject": sid, "acquisition_settings_match": not bad, "blocking_checks": "",
                        "n_timepoints": n_timepoints, "synthetic": True})
        for h in ("lh", "rh"):
            for r in regs:
                s = pt["rate"].get(r) if h == hemi else None
                c = base_rate + u_p + (spike_effect_within * (s - pmean) + spike_effect_between * (pmean - grand)
                                       if s is not None else 0.0)
                mu = _REGION_MEAN_MM[r] + a_p + rng.normal(0, 0.05)
                truth_rows.append({"subject": sid, "hemisphere": h, "region": r, "true_annualized_change": c,
                                   "true_baseline_mm": mu, "region_spike_rate": s})
                for k, (y, d) in enumerate(zip(years, dates)):
                    val = mu + c * y + rng.normal(0, measurement_sd) + (acquisition_bias if bad and k > 0 else 0.0)
                    th_rows.append({"subject": sid, "timepoint": f"{sid}_tp{k + 1}", "acquisition_date": d,
                                    "stream": "longitudinal", "base": f"{sid}_base", "hemisphere": h, "region": r,
                                    "mean_thickness_mm": float(val), "surface_area_mm2": np.nan,
                                    "source_file": "SYNTHETIC", "build": "freesurfer-SYNTHETIC-7.3.2"})
        g = geo[hemi]
        names = np.array(REGIONS)[g["labels"]]
        n = 0
        for r in pt["sampled"]:
            idx = np.flatnonzero(names == r)
            for _ in range(int(rng.integers(contacts_per_region[0], contacts_per_region[1] + 1))):
                n += 1
                v = int(rng.choice(idx))
                off = float(rng.normal(0, 1.8))                      # radial offset from mid-thickness (mm)
                pos = g["centre"] + (g["radius"] + g["thickness"][v] / 2 + off) * g["unit"][v]
                if r == pt["soz"]:
                    cr = pt["rate"][r] * float(np.exp(rng.normal(0, 0.2)))
                elif r in pt["irritative"]:
                    cr = pt["rate"][r] * float(np.exp(rng.normal(0, 0.2)))
                else:
                    cr = float(rng.uniform(0.0, 0.4))
                ct_rows.append({"subject": sid, "contact_id": f"{chr(64 + 1 + (n - 1) // 6)}{(n - 1) % 6 + 1}",
                                "hemisphere": hemi, "anatomical_region": r, "nearest_vertex": v,
                                "dist_mid_vertex_mm": abs(off), "x_native": pos[0], "y_native": pos[1],
                                "z_native": pos[2], "spike_rate_per_min": cr,
                                "recording_minutes": 60.0, "spike_measure": "baseline SEEG admission (single epoch)",
                                "ictal_contact": "onset" if r == pt["soz"] else "",
                                "spike_maximal": "major" if r in pt["irritative"] else "",
                                "synthetic": True})
    truth = {"base_rate": base_rate, "spike_effect_within": spike_effect_within,
             "spike_effect_between": spike_effect_between, "slope_sd": slope_sd, "intercept_sd": intercept_sd,
             "measurement_sd": measurement_sd, "acquisition_bias": acquisition_bias,
             "acquisition_mismatch_subjects": sorted(f"SYNTHR{i + 1:02d}" for i in mismatch),
             "regions": pd_frame(truth_rows), "seed": seed, "label": SYNTHETIC_LABEL}
    return {"thickness": pd_frame(th_rows), "contacts": pd_frame(ct_rows), "covariates": pd_frame(cov_rows),
            "qc": pd_frame(qc_rows), "truth": truth, "level": level, "synthetic": True}


def pd_frame(rows: list[dict]):
    import pandas as pd
    return pd.DataFrame(rows)
