"""Clinical contact annotations and clinical-concordance checks (optional inputs).

Annotation file (``contact_annotations.tsv``, tab-separated, one row per statement transcribed from a clinical
source such as a case-conference deck):

=========  ======================================================================================
scope      ``contact`` (e.g. S7), ``pair`` (bipolar stimulation pair, e.g. J1-J2) or ``shaft`` (e.g. K)
target     the contact, pair or shaft
category   one of :data:`CATEGORIES`
value      category-specific value (see :data:`CATEGORIES`); may be empty
detail     free text as written in the source (no interpretation)
source     where it came from (e.g. "EPMC deck slide 72")
=========  ======================================================================================

Only what the source states is recorded. Contacts that a source does not mention are *unlabelled*, which is not
the same as *uninvolved* (e.g. field involvement shown only in images is not transcribed). Comparisons below are
therefore "labelled vs not labelled" and are descriptive: contacts on one shaft or one subject are not independent,
so no p-values are produced.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CATEGORIES: dict[str, tuple[str, ...] | None] = {
    "interictal_spikes": ("major", "minor"),          # maximal contacts of an interictal population
    "interictal_hfo": None,
    "interictal_slowing": None,
    "ictal": ("onset", "spread", "late_spread", "involved", "not_involved"),   # not_involved only if stated
    "stim_functional": None,                          # value = intensity; detail = evoked phenomenon
    "stim_afterdischarge": None,                      # detail = duration as written
    "stim_cleared": None,                             # stimulated without clinical response
    "stim_seizure": ("habitual", "non_habitual"),     # stimulation-provoked seizure
}
SCOPES = ("contact", "pair", "shaft")
COLUMNS = ["scope", "target", "category", "value", "detail", "source"]


class AnnotationError(ValueError):
    """The annotation file is malformed or refers to contacts/shafts that do not exist."""


def load_annotations(path: str | Path, contacts: pd.DataFrame) -> pd.DataFrame:
    """Read and validate an annotation file against the subject's contact table (contact_id, shaft).

    Returns the validated rows with an added ``contacts`` column (list of contact IDs the row applies to;
    empty for shaft scope).
    """
    p = Path(path).expanduser()
    df = pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False, comment="#")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise AnnotationError(f"{p}: missing columns {missing}")
    ids = set(contacts["contact_id"].astype(str))
    shafts = set(contacts["shaft"].dropna().astype(str))
    errors, applied = [], []
    for i, r in df.iterrows():
        line = i + 2
        if r["scope"] not in SCOPES:
            errors.append(f"line {line}: scope {r['scope']!r} not in {SCOPES}")
        if r["category"] not in CATEGORIES:
            errors.append(f"line {line}: unknown category {r['category']!r}")
        allowed = CATEGORIES.get(r["category"])
        if allowed and r["value"] not in allowed:
            errors.append(f"line {line}: value {r['value']!r} not allowed for {r['category']} {allowed}")
        tgt = r["target"].strip()
        if r["scope"] == "contact":
            members = [tgt]
        elif r["scope"] == "pair":
            members = [x.strip() for x in tgt.split("-")]
            if len(members) != 2:
                errors.append(f"line {line}: pair {tgt!r} must be two contacts joined by '-'")
        else:
            members = []
            if tgt not in shafts:
                errors.append(f"line {line}: shaft {tgt!r} not in the localization ({sorted(shafts)})")
        unknown = [m for m in members if m not in ids]
        if unknown:
            errors.append(f"line {line}: contact(s) {unknown} not in the localization")
        applied.append(members)
    if errors:
        raise AnnotationError(f"{p}:\n  " + "\n  ".join(errors))
    df["contacts"] = applied
    return df


def contact_labels(contacts: pd.DataFrame, ann: pd.DataFrame) -> pd.DataFrame:
    """One row per contact with label columns derived from the annotations (empty string = not labelled)."""
    out = contacts[["contact_id", "shaft"]].copy()
    out["shaft"] = out["shaft"].astype(str)
    cols = {"spike_maximal": "", "spike_population": "", "hfo": False, "slowing": False, "ictal_shaft": "",
            "ictal_contact": "", "stim_functional": "", "stim_afterdischarge": False, "stim_cleared": False,
            "stim_seizure": ""}
    for c, v in cols.items():
        out[c] = v
    out = out.set_index("contact_id")
    for _, r in ann.iterrows():
        cat = r["category"]
        rows = r["contacts"] if r["scope"] != "shaft" else list(out.index[out["shaft"] == r["target"]])
        for cid in rows:
            if cat == "interictal_spikes":
                prev = out.at[cid, "spike_maximal"]
                out.at[cid, "spike_maximal"] = "major" if "major" in (prev, r["value"]) else r["value"]
                out.at[cid, "spike_population"] = ";".join(x for x in (out.at[cid, "spike_population"], r["detail"]) if x)
            elif cat == "interictal_hfo":
                out.at[cid, "hfo"] = True
            elif cat == "interictal_slowing":
                out.at[cid, "slowing"] = True
            elif cat == "ictal":
                col = "ictal_shaft" if r["scope"] == "shaft" else "ictal_contact"
                out.at[cid, col] = r["value"] or "involved"
            elif cat == "stim_functional":
                out.at[cid, "stim_functional"] = ";".join(x for x in (out.at[cid, "stim_functional"], r["detail"]) if x)
            elif cat == "stim_afterdischarge":
                out.at[cid, "stim_afterdischarge"] = True
            elif cat == "stim_cleared":
                out.at[cid, "stim_cleared"] = True
            elif cat == "stim_seizure":
                prev = out.at[cid, "stim_seizure"]
                out.at[cid, "stim_seizure"] = "habitual" if "habitual" in (prev, r["value"]) else r["value"]
    return out.reset_index()


GROUPINGS = {
    "spike_maximal_major": ("spike_maximal", lambda s: s == "major", "maximal contact of a major interictal population"),
    "spike_maximal_any": ("spike_maximal", lambda s: s != "", "maximal contact of any interictal population"),
    "ictal_shaft": ("ictal_shaft", lambda s: s != "", "on a shaft involved in seizures (shaft-level map)"),
    "stim_seizure": ("stim_seizure", lambda s: s != "", "stimulation-provoked seizure (bipolar pair)"),
    "stim_functional": ("stim_functional", lambda s: s != "", "functional response to stimulation"),
    "stim_afterdischarge": ("stim_afterdischarge", lambda s: s.astype(bool), "after-discharges on stimulation"),
}


def thickness_by_group(mapping: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Descriptive thickness summary, labelled vs not labelled, for each grouping. Only contacts with a usable
    5 mm geodesic-disc thickness enter; the number excluded per group is reported."""
    m = mapping[["contact_id", "local_thickness_mm", "eligible"]].merge(labels, on="contact_id", validate="one_to_one")
    rows = []
    for name, (col, rule, desc) in GROUPINGS.items():
        lab = rule(m[col])
        if not lab.any():
            continue
        for flag, sub in ((True, m[lab]), (False, m[~lab])):
            t = sub["local_thickness_mm"].dropna()
            rows.append({"grouping": name, "description": desc, "labelled": flag, "n_contacts": int(len(sub)),
                         "n_with_thickness": int(len(t)), "n_without_thickness": int(len(sub) - len(t)),
                         "median_mm": float(t.median()) if len(t) else np.nan,
                         "q1_mm": float(t.quantile(0.25)) if len(t) else np.nan,
                         "q3_mm": float(t.quantile(0.75)) if len(t) else np.nan,
                         "mean_mm": float(t.mean()) if len(t) else np.nan})
    out = pd.DataFrame(rows)
    if len(out):
        med = out.pivot_table(index="grouping", columns="labelled", values="median_mm")
        out["median_difference_mm"] = out["grouping"].map(
            (med.get(True) - med.get(False)) if True in med and False in med else {})
        out["note"] = "descriptive only; contacts are not independent (shared shafts/subject); no test statistic"
    return out


# ------------------------------------------------------------------------------------------ concordance checks

CLINICAL_TO_CLASSES = {
    "grey": {"cortical_gm", "hippocampus_amygdala", "subcortical"},
    "white": {"white_matter"},
    "outside": {"out_of_brain", "outside_volume", "ventricle_csf"},
}


def tissue_concordance(mapping: pd.DataFrame, chart: pd.DataFrame) -> pd.DataFrame:
    """Clinician grey/white/outside reading vs the app's tissue class and thickness eligibility, per contact."""
    c = chart.rename(columns={"label": "contact_id"})
    m = mapping.merge(c[["contact_id", "clinical_tissue"]], on="contact_id", how="left", validate="one_to_one")
    out = m[["contact_id", "shaft", "clinical_tissue", "tissue_class", "tissue_label", "dist_mid_vertex_mm",
             "dist_white_mm", "eligible", "local_thickness_mm", "missingness"]].copy()

    def judge(r) -> tuple[str, str]:
        ct = r["clinical_tissue"]
        if not isinstance(ct, str) or ct not in CLINICAL_TO_CLASSES:
            return "not_applicable", "no clinical reading" if not isinstance(ct, str) else f"unrecognised reading {ct!r}"
        agrees = r["tissue_class"] in CLINICAL_TO_CLASSES[ct]
        notes = []
        if not agrees:
            notes.append(f"clinician {ct}, segmentation {r['tissue_class']}")
        if ct == "white" and bool(r["eligible"]):
            notes.append("clinician white but thickness assigned (within the white-matter distance rule)")
        if ct == "outside" and bool(r["eligible"]):
            notes.append("clinician outside but thickness assigned")
        if ct == "grey" and not bool(r["eligible"]) and r["tissue_class"] == "cortical_gm":
            notes.append(f"clinician grey cortex but no thickness ({r['missingness']})")
        return ("agree" if agrees else "disagree"), "; ".join(notes)
    res = out.apply(judge, axis=1, result_type="expand")
    out["tissue_agreement"], out["review_note"] = res[0], res[1]
    out["needs_review"] = out["review_note"] != ""
    return out


def target_concordance(mapping: pd.DataFrame, targets: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Planned clinical target per shaft vs the anatomical labels of its deepest contacts.

    "Deepest" follows the SEEG numbering convention (contact 1 is the tip). Text in "(entry …)" is ignored.
    Short keys (≤ 4 letters, e.g. abbreviations like STG) must match whole words.

    The free-text target is matched to FreeSurfer/DK label patterns via ``clinical.target_keywords`` in config;
    unmatched targets are reported as not interpretable rather than guessed.
    """
    ccfg = cfg.get("clinical", {}) or {}
    kw: dict[str, list[str]] = ccfg.get("target_keywords", {}) or {}
    n_deep = int(ccfg.get("deep_contacts", 2))
    rows = []
    for _, t in targets.iterrows():
        shaft, target = str(t["shaft"]), str(t["clinical_target"])
        text = re.sub(r"\(\s*entry[^)]*\)", " ", target, flags=re.I).lower()   # entry point is not the target
        hits = [k for k in kw if re.search(rf"(?<![a-z]){re.escape(k.lower())}(?![a-z])", text)
                or (len(k) > 4 and k.lower() in text)]
        hits = [k for k in hits if not any(k != o and k.lower() in o.lower() for o in hits)]   # most specific
        pats = sorted({p for k in hits for p in kw[k]})
        g = mapping[mapping["shaft"].astype(str) == shaft].sort_values("contact_number").head(n_deep)
        labels = [f"{r.contact_id}: {r.tissue_label} / {r.anatomical_region}" for r in g.itertuples()]
        if g.empty:
            status, detail = "not_applicable", "shaft not localized"
        elif not pats:
            status, detail = "not_applicable", "target text not mapped to anatomical labels (add a keyword in config)"
        else:
            hit = [r.contact_id for r in g.itertuples()
                   if any(re.search(p, f"{r.tissue_label} {r.anatomical_region}", re.I) for p in pats)]
            status = "concordant" if hit else "discordant"
            detail = f"matched {hit}" if hit else f"none of the deepest {len(g)} contacts carry {pats}"
        rows.append({"shaft": shaft, "clinical_target": target, "expected_label_patterns": "; ".join(pats),
                     "deepest_contacts": " | ".join(labels), "status": status, "detail": detail})
    return pd.DataFrame(rows)


def contacts_per_shaft_from_chart(chart: pd.DataFrame, regex: str) -> pd.DataFrame:
    """Expected contact counts per shaft from a clinical grey/white chart (one row per implanted contact)."""
    from .electrodes.importers import split_label
    parsed = chart["label"].astype(str).map(lambda s: split_label(s, regex))
    d = pd.DataFrame({"shaft": [p[0] for p in parsed], "contact": [p[1] for p in parsed]})
    return d.dropna()


# ------------------------------------------------------------------------------------------ runner

def run_subject(cfg: dict, rec, write: bool = True) -> dict[str, Any]:
    """All clinical checks available for one subject (each needs its own optional input)."""
    from .config import expand, output_dir
    from .electrodes import pipeline
    from .exports import write_json, write_table
    from .provenance import file_record, now_iso

    sheets = (cfg.get("electrodes", {}) or {}).get("implant_sheets", {}) or {}
    paths = {k: expand(v, rec.subject) for k, v in sheets.items()}
    paths = {k: p for k, p in paths.items() if p and p.exists()}
    res = pipeline.run_subject(cfg, rec, write=False)
    m = res["mapping"]
    out: dict[str, Any] = {"subject": rec.subject, "inputs": {k: str(v) for k, v in paths.items()},
                           "generated_at": now_iso()}
    tables: dict[str, pd.DataFrame] = {}
    if "contact_annotations" in paths:
        ann = load_annotations(paths["contact_annotations"], m)
        labels = contact_labels(m, ann)
        tables["contact_labels.csv"] = labels
        tables["thickness_by_annotation.csv"] = thickness_by_group(m, labels)
        out["n_annotation_rows"] = int(len(ann))
    if "clinical_grey_white" in paths:
        chart = pd.read_csv(paths["clinical_grey_white"], sep="\t")
        tc = tissue_concordance(m, chart)
        tables["tissue_concordance.csv"] = tc
        ok = tc[tc["tissue_agreement"] != "not_applicable"]
        out["tissue_agreement_fraction"] = float((ok["tissue_agreement"] == "agree").mean()) if len(ok) else None
        out["tissue_contacts_needing_review"] = int(tc["needs_review"].sum())
    if "targets" in paths:
        tg = target_concordance(m, pd.read_csv(paths["targets"], sep="\t"), cfg)
        tables["target_concordance.csv"] = tg
        out["targets"] = tg["status"].value_counts().to_dict()
    out["available"] = sorted(tables)
    out["missing_inputs"] = [k for k in ("contact_annotations", "clinical_grey_white", "targets") if k not in paths]
    if write and tables:
        d = output_dir(cfg, rec.subject, "clinical")
        inputs = [file_record(p) for p in paths.values()]
        for name, df in tables.items():
            write_table(df, d / name, cfg, inputs, {"clinical": cfg.get("clinical")})
        write_json(out, d / "clinical_summary.json")
        out["output_dir"] = str(d)
    out["tables"] = tables
    return out
