"""Electrode coordinate importers (Module C1).

Each format declares the coordinate space of its columns; nothing is guessed from value ranges.

``rave_electrodes_csv``  RAVE/YAEL ``electrodes.csv``. ``Coord_x/y/z`` = FreeSurfer surface RAS (tkrRAS);
                         ``T1R/T1A/T1S`` = scanner RAS of the T1 (kept as an independent landmark set);
                         ``MNI152_*`` = template space (never used for native mapping). RAVE writes
                         ``(0, 0, 0)`` for contacts that were not localized; those rows are kept and marked.
``bids_electrodes_tsv``  BIDS iEEG ``*_electrodes.tsv`` + sibling ``*_coordsystem.json``.
``generic_csv``          Any CSV with contact, x, y, z plus an explicit space and units (column or argument).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .coordinates import SPACES, UnsupportedTransform

UNIT_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0}
BIDS_SPACE = {"ScanRAS": "scanner_ras", "fsnative": "fs_tkr_ras"}
BIDS_TEMPLATES = ("MNI152", "MNI305", "fsaverage", "Talairach", "ICBM")


class SubjectMismatch(ValueError):
    """Coordinates declare a different subject than the reconstruction they would be mapped onto."""


class DuplicateContacts(ValueError):
    """The same contact ID appears more than once in a coordinate table."""


@dataclass
class ContactSet:
    table: pd.DataFrame                    # contact_id, shaft, contact_number, x, y, z, space, units, ...
    space: str
    source_file: str
    fmt: str
    alternates: dict[str, pd.DataFrame] = field(default_factory=dict)   # space -> contact_id, x, y, z
    notes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def split_label(label: str, regex: str) -> tuple[str | None, int | None]:
    m = re.match(regex, str(label).strip())
    if not m:
        return None, None
    return m.group(1), int(m.group(2))


def _finish(df: pd.DataFrame, subject: str | None, regex: str) -> pd.DataFrame:
    if "shaft" not in df or df["shaft"].isna().all():
        parsed = df["contact_id"].map(lambda s: split_label(s, regex))
        df["shaft"] = [p[0] for p in parsed]
        df["contact_number"] = [p[1] for p in parsed]
    elif "contact_number" not in df or df["contact_number"].isna().all():
        df["contact_number"] = [split_label(s, regex)[1] for s in df["contact_id"]]
    if subject is not None:
        df["subject"] = subject
    df["coordinate_missing"] = ~np.isfinite(df[["x", "y", "z"]].to_numpy(float)).all(axis=1)
    return df


def load_rave_csv(path: Path, subject: str | None, regex: str) -> ContactSet:
    raw = pd.read_csv(path)
    need = {"Label", "Coord_x", "Coord_y", "Coord_z"}
    if not need <= set(raw.columns):
        raise ValueError(f"{path}: not a RAVE electrodes.csv (needs {sorted(need)})")
    df = pd.DataFrame({
        "contact_id": raw["Label"].astype(str),
        "x": raw["Coord_x"].astype(float), "y": raw["Coord_y"].astype(float), "z": raw["Coord_z"].astype(float),
    })
    if "LabelPrefix" in raw:
        df["shaft"] = raw["LabelPrefix"].astype(str)
        df["contact_number"] = [split_label(s, regex)[1] for s in df["contact_id"]]
    if "ContactOrder" in raw:
        df["contact_order_declared"] = raw["ContactOrder"]
    if "Hemisphere" in raw:
        df["hemisphere_declared"] = raw["Hemisphere"].astype(str)
    if "SubjectCode" in raw:
        df["subject_declared"] = raw["SubjectCode"].astype(str)
    for c in ("FSLabel", "Electrode"):
        if c in raw:
            df[f"rave_{c}"] = raw[c]
    unloc = (df[["x", "y", "z"]] == 0).all(axis=1)
    df.loc[unloc, ["x", "y", "z"]] = np.nan                     # RAVE's (0,0,0) = not localized
    df["space"] = "fs_tkr_ras"
    df["units"] = "mm"
    df["source_file"] = str(path)
    df["source_row"] = np.arange(len(df)) + 2
    df["rave_unlocalized_000"] = unloc
    cs = ContactSet(_finish(df, subject, regex), "fs_tkr_ras", str(path), "rave_electrodes_csv")
    if {"T1R", "T1A", "T1S"} <= set(raw.columns):
        alt = pd.DataFrame({"contact_id": df["contact_id"], "x": raw["T1R"].astype(float),
                            "y": raw["T1A"].astype(float), "z": raw["T1S"].astype(float)})
        alt.loc[unloc, ["x", "y", "z"]] = np.nan
        cs.alternates["scanner_ras"] = alt
    if {"MNI152_x", "MNI152_y", "MNI152_z"} <= set(raw.columns):
        cs.metadata["has_mni152"] = True
    cs.notes.append("RAVE Coord_x/y/z declared as FreeSurfer surface RAS (tkrRAS); T1R/A/S as scanner RAS")
    if unloc.any():
        cs.notes.append(f"{int(unloc.sum())} contact(s) at (0,0,0) treated as not localized")
    return cs


def bids_entities(name: str) -> dict[str, str]:
    """BIDS key-value entities of a file name (sub, ses, acq, space, …) plus its suffix."""
    stem = name.split(".")[0]
    parts = stem.split("_")
    out = {"suffix": parts[-1]}
    for part in parts[:-1]:
        if "-" in part:
            k, v = part.split("-", 1)
            out[k] = v
    return out


def resolve_coordsystem(path: Path, ents: dict[str, str]) -> Path:
    """The single *_coordsystem.json whose sub/ses/acq/space entities match the electrodes file exactly.

    No fallback: a sidecar declaring another space, session or subject is never used.
    """
    if "sub" not in ents:
        raise UnsupportedTransform(f"{path}: file name has no sub- entity")
    keys = ("sub", "ses", "acq", "space")
    cands = []
    for c in sorted(path.parent.glob(f"sub-{ents['sub']}*_coordsystem.json")):
        ce = bids_entities(c.name)
        if all(ce.get(k) == ents.get(k) for k in keys):
            cands.append(c)
    if len(cands) != 1:
        raise UnsupportedTransform(f"{path}: need exactly one *_coordsystem.json with matching sub/ses/acq/space "
                                   f"entities, found {len(cands)}; pass the sidecar explicitly if needed")
    return cands[0]


def load_bids(path: Path, subject: str | None, regex: str, coordsystem: Path | None = None) -> ContactSet:
    raw = pd.read_csv(path, sep="\t", na_values=["n/a"])
    ents = bids_entities(path.name)
    if coordsystem is None:
        coordsystem = resolve_coordsystem(path, ents)
    else:
        ce = bids_entities(Path(coordsystem).name)
        for k in ("sub", "ses", "space"):
            if ents.get(k) != ce.get(k):
                raise UnsupportedTransform(f"{coordsystem}: {k} entity {ce.get(k)!r} does not match electrodes "
                                           f"file ({ents.get(k)!r})")
    cs_json = json.loads(Path(coordsystem).read_text())
    sysname = cs_json.get("iEEGCoordinateSystem")
    units = cs_json.get("iEEGCoordinateUnits")
    if ents.get("space") and sysname != ents["space"]:
        raise UnsupportedTransform(f"{path}: file name declares space-{ents['space']} but {Path(coordsystem).name} "
                                   f"declares iEEGCoordinateSystem={sysname!r}; contradictory metadata")
    if sysname in BIDS_SPACE:
        space = BIDS_SPACE[sysname]
    elif sysname and sysname.startswith(BIDS_TEMPLATES):
        space = "mni152" if sysname.startswith("MNI152") else None
        if space is None:
            raise UnsupportedTransform(f"BIDS coordinate system {sysname!r} is not supported")
    else:
        raise UnsupportedTransform(f"BIDS coordinate system {sysname!r} is ambiguous/unsupported "
                                   "(declare the space explicitly with the generic importer)")
    if units not in UNIT_TO_MM:
        raise UnsupportedTransform(f"BIDS units {units!r} unsupported (mm, cm, m)")
    f = UNIT_TO_MM[units]
    df = pd.DataFrame({"contact_id": raw["name"].astype(str), "x": raw["x"].astype(float) * f,
                       "y": raw["y"].astype(float) * f, "z": raw["z"].astype(float) * f})
    df["space"] = space
    df["units"] = "mm"
    df["source_units"] = units
    df["source_file"] = str(path)
    df["source_row"] = np.arange(len(df)) + 2
    out = ContactSet(_finish(df, subject, regex), space, str(path), "bids_electrodes_tsv")
    out.metadata = {"coordsystem_json": str(coordsystem), "iEEGCoordinateSystem": sysname, "units": units}
    return out


def load_generic(path: Path, subject: str | None, regex: str, space: str | None = None,
                 units: str | None = None, columns: dict[str, str] | None = None) -> ContactSet:
    raw = pd.read_csv(path, sep=None, engine="python")
    cols = {"contact_id": "contact", "x": "x", "y": "y", "z": "z", "shaft": "shaft", "space": "space",
            "units": "units", "subject": "subject"}
    cols.update(columns or {})
    if cols["contact_id"] not in raw or not {cols["x"], cols["y"], cols["z"]} <= set(raw.columns):
        raise ValueError(f"{path}: needs columns {cols['contact_id']}, {cols['x']}, {cols['y']}, {cols['z']}")
    if space is None:
        if cols["space"] not in raw or raw[cols["space"]].nunique() != 1:
            raise UnsupportedTransform(f"{path}: coordinate space must be declared (a single-valued "
                                       f"'{cols['space']}' column or an explicit argument)")
        space = str(raw[cols["space"]].iloc[0])
    if space not in SPACES:
        raise UnsupportedTransform(f"declared space {space!r} unknown; use one of {sorted(SPACES)}")
    if units is None:
        if cols["units"] not in raw or raw[cols["units"]].nunique() != 1:
            raise UnsupportedTransform(f"{path}: units must be declared")
        units = str(raw[cols["units"]].iloc[0])
    if space != "voxel_orig" and units not in UNIT_TO_MM:
        raise UnsupportedTransform(f"units {units!r} unsupported")
    f = 1.0 if space == "voxel_orig" else UNIT_TO_MM[units]
    df = pd.DataFrame({"contact_id": raw[cols["contact_id"]].astype(str),
                       "x": raw[cols["x"]].astype(float) * f, "y": raw[cols["y"]].astype(float) * f,
                       "z": raw[cols["z"]].astype(float) * f})
    if cols["shaft"] in raw:
        df["shaft"] = raw[cols["shaft"]].astype(str)
    if cols["subject"] in raw:
        declared = sorted(raw[cols["subject"]].astype(str).unique())
        if len(declared) != 1:
            raise SubjectMismatch(f"{path}: file contains several subjects {declared}; split it per subject")
        df["subject_declared"] = declared[0]
        subject = subject or declared[0]
    df["space"] = space
    df["units"] = "voxel" if space == "voxel_orig" else "mm"
    df["source_units"] = units
    df["source_file"] = str(path)
    df["source_row"] = np.arange(len(df)) + 2
    return ContactSet(_finish(df, subject, regex), space, str(path), "generic_csv")


def check_subject(cs: ContactSet, subject: str | None, cfg: dict | None) -> None:
    """Every subject identity declared in the file must equal the reconstruction's subject (or a configured alias,
    ``subjects.<S>.electrode_subject_aliases``). Mixed-subject files are rejected."""
    if "subject_declared" not in cs.table or subject is None:
        return
    declared = sorted(set(cs.table["subject_declared"].dropna().astype(str)))
    if len(declared) > 1:
        raise SubjectMismatch(f"{cs.source_file}: file contains several subjects {declared}")
    aliases = set(((cfg or {}).get("subjects") or {}).get(subject, {}).get("electrode_subject_aliases") or [])
    bad = [d for d in declared if d != subject and d not in aliases]
    if bad:
        raise SubjectMismatch(f"{cs.source_file}: coordinates declare subject {bad[0]!r} but the reconstruction is "
                              f"{subject!r}; refusing to map (configure electrode_subject_aliases if they are the "
                              "same person)")
    if declared and declared[0] != subject:
        cs.notes.append(f"declared subject {declared[0]!r} accepted as configured alias of {subject!r}")


def load_contacts(path: str | Path, fmt: str | None, subject: str | None = None, cfg: dict | None = None,
                  **kw) -> ContactSet:
    regex = ((cfg or {}).get("electrodes", {}) or {}).get("shaft_regex", r"^([A-Za-z]+?)[\-_ ]?(\d+)$")
    p = Path(path).expanduser()
    if fmt == "rave_electrodes_csv":
        cs = load_rave_csv(p, subject, regex)
    elif fmt == "bids_electrodes_tsv":
        cs = load_bids(p, subject, regex, kw.get("coordsystem"))
    elif fmt == "generic_csv":
        cs = load_generic(p, subject, regex, kw.get("space"), kw.get("units"), kw.get("columns"))
    else:
        raise ValueError(f"unknown electrode format {fmt!r} (rave_electrodes_csv, bids_electrodes_tsv, generic_csv)")
    check_subject(cs, subject, cfg)
    dup = cs.table["contact_id"].duplicated(keep=False)
    if dup.any():
        cs.notes.append(f"duplicate contact IDs: {sorted(set(cs.table.loc[dup, 'contact_id']))}")
    return cs


def parse_vector3(text: object) -> list[float]:
    """Parse '[x, y, z]' / 'x y z' (exponent notation allowed). Exactly three finite numbers or ValueError."""
    body = str(text).strip()
    if body.startswith("[") and body.endswith("]"):
        body = body[1:-1]
    toks = [t for t in re.split(r"[,\s]+", body.strip()) if t]
    if len(toks) != 3:
        raise ValueError(f"expected 3 coordinates, got {len(toks)}: {text!r}")
    vals = [float(t) for t in toks]          # float() rejects malformed tokens
    if not all(np.isfinite(vals)):
        raise ValueError(f"non-finite coordinate in {text!r}")
    return vals


def load_provisional_trajectories(path: str | Path, fmt: str, space: str) -> pd.DataFrame:
    """Provisional (CT-detected, not localized) shaft trajectories: deep and outer endpoints only.

    These are displayed as trajectories; no contact positions or thickness values are derived from them.
    """
    if space not in SPACES:
        raise UnsupportedTransform(f"declared space {space!r} unknown")
    raw = pd.read_csv(Path(path).expanduser())
    if fmt == "ct_metal_rows":
        vec = parse_vector3
        rows = []
        for _, r in raw.iterrows():
            d, o = vec(r["deep_tkr"]), vec(r["outer_tkr"])
            rows.append({"trajectory_id": f"CT{int(r['row'])}", "deep_x": d[0], "deep_y": d[1], "deep_z": d[2],
                         "outer_x": o[0], "outer_y": o[1], "outer_z": o[2],
                         "n_blobs": r.get("n_blobs"), "median_gap_mm": r.get("median_gap_mm"),
                         "source_note": str(r.get("fieldtrip_shaft", "")), "space": space,
                         "source_file": str(path)})
        return pd.DataFrame(rows)
    if fmt == "generic":
        need = {"trajectory_id", "deep_x", "deep_y", "deep_z", "outer_x", "outer_y", "outer_z"}
        if not need <= set(raw.columns):
            raise ValueError(f"provisional trajectories need columns {sorted(need)}")
        raw["space"] = space
        raw["source_file"] = str(path)
        return raw
    raise ValueError(f"unknown provisional trajectory format {fmt!r}")


def load_implant_sheet(paths: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Optional implant/montage tables. Only what is present is returned; nothing is invented."""
    out = {}
    for kind, p in paths.items():
        if kind not in ("edf_channels", "targets", "clinical_grey_white"):
            continue                       # e.g. contact_annotations has its own validated loader
        pp = Path(p).expanduser()
        if pp.exists():
            out[kind] = pd.read_csv(pp, sep="\t")
    return out
