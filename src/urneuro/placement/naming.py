"""Which CT line is which shaft: read the implant plan and suggest an assignment.

The plan comes from ``edf_channels.tsv`` (edf_channel, edf_label, shaft, contact): shaft letters, contact counts and
the EDF channel of every contact. The letters are the subject's own (from the implant map); nothing here renames them.

Two ways to match letters to CT lines:

* :func:`assign_from_reference`: when the subject has validated contacts (the deliverables), each letter gets the
  line its validated contacts lie on. No guessing.
* :func:`suggest`: for a new subject, match each letter using that subject's own map (``targets.tsv``: clinical
  target and, when given, entry), the side (R-prefixed shafts such as RA, or "right"/"left" in the target, are kept
  to that hemisphere), and the line length. Shafts aiming at the same structure keep their anterior / mid /
  posterior order. The built-in NMH letter table is used only for a shaft with no target in the map.
  These are suggestions: low-confidence rows must be checked on the CT before placing.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .ct import CTVolume
from .lines import ShaftLine

# deep-end and entry regions (aparc+aseg names without the ctx-?h- / Left-/Right- prefix)
NMH_CONVENTION: dict[str, dict] = {
    "A": {"deep": {"Amygdala"}, "entry": {"middletemporal", "superiortemporal", "inferiortemporal"}},
    "B": {"deep": {"Hippocampus", "Amygdala"}, "entry": {"middletemporal", "superiortemporal", "inferiortemporal"}},
    "C": {"deep": {"Hippocampus"}, "entry": {"middletemporal", "inferiortemporal"}},
    "D": {"deep": {"Hippocampus"}, "entry": {"middletemporal", "inferiortemporal", "superiortemporal"}},
    "J": {"deep": {"temporalpole", "entorhinal", "Amygdala"}, "entry": {"temporalpole", "middletemporal", "superiortemporal", "inferiortemporal"}},
    "O": {"deep": {"lateralorbitofrontal", "medialorbitofrontal", "parsorbitalis"}, "entry": {"parsorbitalis", "parstriangularis", "rostralmiddlefrontal", "lateralorbitofrontal"}},
    "AC": {"deep": {"caudalanteriorcingulate", "rostralanteriorcingulate", "superiorfrontal"}, "entry": {"rostralmiddlefrontal", "caudalmiddlefrontal", "parstriangularis"}},
    "Y": {"deep": {"insula", "lateralorbitofrontal"}, "entry": {"superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal"}},
    "Z": {"deep": {"insula", "Putamen"}, "entry": {"superiorfrontal", "caudalmiddlefrontal", "precentral", "postcentral"}},
    "S": {"deep": {"parahippocampal", "entorhinal", "fusiform"}, "entry": {"inferiortemporal", "middletemporal"}},
    "T": {"deep": {"parahippocampal", "fusiform", "lingual"}, "entry": {"inferiortemporal", "middletemporal"}},
    "L": {"deep": {"insula", "superiortemporal", "transversetemporal", "Thalamus"}, "entry": {"superiortemporal", "supramarginal"}},
    "W": {"deep": {"isthmuscingulate", "posteriorcingulate", "precuneus"}, "entry": {"supramarginal", "inferiorparietal"}},
}


ORDER_FAMILIES = [["A", "B", "C", "D"], ["J", "S", "T"], ["Y", "Z"]]   # NMH letters, anterior to posterior by deep end


@dataclass
class PlanShaft:
    shaft: str
    n: int
    channels: list[int]          # EDF channel of contact 1..n
    target: str = ""
    entry: str = ""


def read_plan(edf_channels_tsv: str | Path, targets_tsv: str | Path | None = None) -> list[PlanShaft]:
    rows = [r for r in csv.DictReader(open(edf_channels_tsv), delimiter="\t") if (r.get("shaft") or "").strip()]
    by: dict[str, dict[int, int]] = {}
    for r in rows:
        by.setdefault(r["shaft"].strip(), {})[int(r["contact"])] = int(r["edf_channel"])
    tg, en = {}, {}
    if targets_tsv and Path(targets_tsv).exists():
        for r in csv.DictReader(open(targets_tsv), delimiter="\t"):
            k = r.get("shaft", "").strip()
            tg[k] = (r.get("clinical_target") or r.get("expected_target") or "").strip()
            en[k] = (r.get("entry") or "").strip()
    order = sorted(by, key=lambda s: min(by[s].values()))          # EDF order
    out = []
    for s in order:
        contacts = by[s]
        if sorted(contacts) != list(range(1, len(contacts) + 1)):
            raise ValueError(f"shaft {s}: contact numbers {sorted(contacts)} are not 1..n")
        out.append(PlanShaft(s, len(contacts), [contacts[k] for k in range(1, len(contacts) + 1)], tg.get(s, ""),
                             en.get(s, "")))
    return out


def _clean(label: str) -> str:
    for p in ("ctx-lh-", "ctx-rh-", "ctx_lh_", "ctx_rh_", "Left-", "Right-"):
        if label.startswith(p):
            return label[len(p):]
    return label


def line_regions(ct: CTVolume, line: ShaftLine, from_deep_mm: float = 8.0, from_entry_mm: float = 8.0) -> tuple[set, set]:
    u = line.direction
    d = [line.deep + k * u for k in np.arange(0, from_deep_mm + 0.1, 1.0)]
    e = [line.entry - k * u for k in np.arange(0, from_entry_mm + 0.1, 1.0)]
    return {_clean(x) for x in ct.region(np.array(d))}, {_clean(x) for x in ct.region(np.array(e))}


def expected_span_mm(n: int, shaft: str) -> float:
    from .contacts import KNOWN_PATTERNS
    pat = KNOWN_PATTERNS.get((shaft, n))
    if pat:
        g, m, gap = pat
        return g * (m - 1) * 3.5 + (g - 1) * gap
    return (n - 1) * 3.5


def segment_distance(P: np.ndarray, a: np.ndarray, b: np.ndarray, extend_mm: float = 10.0) -> np.ndarray:
    """Distance of points ``P`` to the segment a-b, extended by ``extend_mm`` at both ends."""
    L = float(np.linalg.norm(b - a))
    u = (b - a) / L
    t = np.clip((np.atleast_2d(P) - a) @ u, -extend_mm, L + extend_mm)
    return np.linalg.norm(np.atleast_2d(P) - (a + t[:, None] * u), axis=1)


REFERENCE_MAX_MM = 2.0   # validated contacts further than this (median) from their line: the line is not theirs


def assign_from_reference(lines: list[ShaftLine], plan: list[PlanShaft], reference: dict[str, np.ndarray],
                          source: str = "validated contacts") -> list[dict]:
    """Each planned shaft gets the CT line its reference contacts (scanner RAS) lie on, one line per shaft."""
    if not lines or not plan:
        return []
    have = [p for p in plan if p.shaft in reference and len(reference[p.shaft])]
    D = np.full((len(have), len(lines)), 1e6)
    for i, ps in enumerate(have):
        for j, ln in enumerate(lines):
            D[i, j] = float(np.median(segment_distance(reference[ps.shaft], ln.deep, ln.entry)))
    pick = dict(zip(*linear_sum_assignment(D))) if len(have) else {}
    out = []
    for i, ps in enumerate(have):
        j = int(pick[i]) if i in pick else None
        d = D[i, j] if j is not None else np.inf
        ok = d <= REFERENCE_MAX_MM
        out.append(dict(shaft=ps.shaft, contacts=ps.n, ct_line=j if ok else None,
                        confidence="validated" if ok else "none",
                        reason=(f"{source}: within {d:.1f} mm of this line" if ok else
                                f"{source}: no CT line within {REFERENCE_MAX_MM:.0f} mm (nearest {d:.1f} mm)")))
    for ps in plan:
        if ps.shaft not in reference:
            out.append(dict(shaft=ps.shaft, contacts=ps.n, ct_line=None, confidence="none",
                            reason=f"not in the {source}"))
    order = {p.shaft: k for k, p in enumerate(plan)}
    return sorted(out, key=lambda r: order[r["shaft"]])


# Words in a clinical target or entry -> aparc+aseg region names (without ctx-?h- / Left- / Right- prefixes).
# Order matters only for readability; every matching phrase adds its regions.
TARGET_WORDS: list[tuple[tuple[str, ...], set[str]]] = [
    (("amygdala",), {"Amygdala"}),
    (("hippocamp",), {"Hippocampus"}),
    (("entorhinal",), {"entorhinal"}),
    (("parahippocamp",), {"parahippocampal"}),
    (("temporal pole",), {"temporalpole"}),
    (("fusiform",), {"fusiform"}),
    (("lingual", "infracalcarine"), {"lingual"}),
    (("calcarine",), {"pericalcarine", "cuneus", "lingual"}),
    (("cuneus",), {"cuneus"}),
    (("precuneus",), {"precuneus"}),
    (("basal occipital",), {"lingual", "fusiform", "lateraloccipital"}),
    (("occipital",), {"lateraloccipital"}),
    (("basal temporal",), {"fusiform", "parahippocampal", "inferiortemporal", "entorhinal"}),
    (("temporo-occipital",), {"inferiortemporal", "middletemporal", "lateraloccipital", "fusiform"}),
    (("insula",), {"insula"}),
    (("orbitofrontal", "pars orbitalis", "orbital"), {"lateralorbitofrontal", "medialorbitofrontal", "parsorbitalis"}),
    (("pars triangularis",), {"parstriangularis"}),
    (("inferior frontal", "ifg"), {"parsopercularis", "parstriangularis", "parsorbitalis"}),
    (("middle frontal", "mfg"), {"rostralmiddlefrontal", "caudalmiddlefrontal"}),
    (("superior frontal", "sfg", "sma"), {"superiorfrontal"}),
    (("anterior cingulate",), {"rostralanteriorcingulate", "caudalanteriorcingulate"}),
    (("mid cingulate", "middle cingulate", "anterior/mid cingulate"), {"caudalanteriorcingulate", "posteriorcingulate"}),
    (("posterior cingulate",), {"posteriorcingulate", "isthmuscingulate"}),
    (("superior temporal", "stg"), {"superiortemporal", "transversetemporal", "bankssts"}),
    (("middle temporal", "mtg"), {"middletemporal"}),
    (("inferior temporal", "itg"), {"inferiortemporal"}),
    (("angular",), {"inferiorparietal"}),
    (("supramarginal",), {"supramarginal"}),
    (("thalam", "pulvinar"), {"Thalamus"}),
    (("putamen",), {"Putamen"}),
]
_ORDER_WORDS = [(0, ("anterior", "head")), (1, ("mid", "middle", "body")), (2, ("posterior", "tail"))]


def target_regions(text: str) -> set[str]:
    t = " " + text.lower().replace("_", " ") + " "
    out: set[str] = set()
    for words, regions in TARGET_WORDS:
        if any(w in t for w in words):
            out |= regions
    if "cingulate" in t and not out & {"rostralanteriorcingulate", "caudalanteriorcingulate", "posteriorcingulate"}:
        out |= {"rostralanteriorcingulate", "caudalanteriorcingulate", "posteriorcingulate", "isthmuscingulate"}
    return out


def split_target(ps: PlanShaft) -> tuple[str, str]:
    """(deep target text, entry text); an entry written as '(entry X)' inside the target is split off."""
    tgt, entry = ps.target or "", ps.entry or ""
    low = tgt.lower()
    if "(entry" in low:
        k = low.index("(entry")
        entry = entry or tgt[k + 6:].strip(" )")
        tgt = tgt[:k].strip()
    return tgt, entry


def shaft_side(ps: PlanShaft) -> str | None:
    """'right' / 'left' from the target text or an R- / L- prefixed two-letter name (RA, LB); None if unknown."""
    t = (ps.target or "").lower()
    if "right" in t:
        return "right"
    if "left" in t:
        return "left"
    s = ps.shaft
    if len(s) >= 2 and s[0] in "RL" and s[1:].isalpha() and s[1:].isupper():
        return "right" if s[0] == "R" else "left"
    return None


def _order_rank(text: str) -> int | None:
    t = text.lower()
    for rank, words in _ORDER_WORDS:
        if any(w in t.split() or t.startswith(w) for w in words):
            return rank
    return None


def line_side(ct: CTVolume, line: ShaftLine, from_deep_mm: float = 10.0) -> str | None:
    u = line.direction
    labs = ct.region(np.array([line.deep + k * u for k in np.arange(0, from_deep_mm + 0.1, 1.0)]))
    l = sum(x.startswith(("ctx-lh-", "ctx_lh_", "Left-")) for x in labs)
    r = sum(x.startswith(("ctx-rh-", "ctx_rh_", "Right-")) for x in labs)
    return None if l == r else ("left" if l > r else "right")


def suggest(ct: CTVolume, lines: list[ShaftLine], plan: list[PlanShaft]) -> list[dict]:
    """One row per planned shaft: suggested CT line, confidence and a short reason, from the subject's own map."""
    if not lines or not plan:
        return []
    deep_regs = [line_regions(ct, ln, from_deep_mm=12.0)[0] for ln in lines]
    entry_regs = [line_regions(ct, ln)[1] for ln in lines]
    sides = [line_side(ct, ln) for ln in lines]
    marked = {p.shaft: shaft_side(p) for p in plan}
    if any(v == "right" for v in marked.values()) and not any(v == "left" for v in marked.values()):
        marked = {k: (v or "left") for k, v in marked.items()}       # bilateral map: unmarked shafts are left
    if any(v == "left" for v in marked.values()) and not any(v == "right" for v in marked.values()):
        marked = {k: (v or "right") for k, v in marked.items()}
    C = np.zeros((len(plan), len(lines)))
    info: dict[tuple[int, int], dict] = {}
    usual_flags: dict[str, bool] = {}
    for i, ps in enumerate(plan):
        tgt, ent = split_target(ps)
        want_deep, want_entry = target_regions(tgt), target_regions(ent)
        table = NMH_CONVENTION.get(ps.shaft)
        conv = None if want_deep else table
        if conv:
            want_deep, want_entry = conv["deep"], want_entry or conv["entry"]
        # the letter table helps only where the map shows this letter keeps its usual meaning in this subject
        usual = bool(table and target_regions(tgt) and target_regions(tgt) & table["deep"])
        if usual and not want_entry:
            want_entry = table["entry"]
        usual_flags[ps.shaft] = usual or bool(conv)
        span = expected_span_mm(ps.n, ps.shaft)
        for j, ln in enumerate(lines):
            rc = 0.6 if not want_deep else (0.0 if deep_regs[j] & want_deep else 1.0)
            ec = 0.25 if not want_entry else (0.0 if entry_regs[j] & want_entry else 0.5)
            sc = 0.0 if marked[ps.shaft] is None or sides[j] is None else (0.0 if sides[j] == marked[ps.shaft] else 3.0)
            lc = min(1.0, abs(ln.length_mm - span) / max(span, 10.0))
            tc = 0.0 if not usual else (0.0 if deep_regs[j] & table["deep"] else 0.3)
            C[i, j] = rc + ec + sc + 0.5 * lc + tc
            info[(i, j)] = dict(rc=rc, ec=ec, sc=sc, lc=lc, basis="map" if not conv and target_regions(tgt) else
                                ("NMH letter table (no target in the map)" if conv else "length only (no target)"))
    rows_i, cols_j = linear_sum_assignment(C)
    assign = {plan[i].shaft: int(j) for i, j in zip(rows_i, cols_j)}
    # shafts aiming at the same structure keep their anterior / mid / posterior order (larger A = more anterior)
    groups: dict[frozenset, list[tuple[int, str]]] = {}
    for ps in plan:
        tgt, _ = split_target(ps)
        rank, regs = _order_rank(tgt), frozenset(target_regions(tgt))
        if rank is not None and regs and ps.shaft in assign:
            groups.setdefault(regs, []).append((rank, ps.shaft))
    for members in groups.values():
        if len(members) > 1 and len({r for r, _ in members}) == len(members):
            js = sorted((assign[s] for _, s in members), key=lambda j: -lines[j].deep[1])
            for (_, s), j in zip(sorted(members), js):
                assign[s] = j
    # NMH letter families (A-B-C-D, J-S-T, Y-Z) keep front-to-back order when those letters keep their usual meaning
    for fam in ORDER_FAMILIES:
        present = [x for x in fam if x in assign and usual_flags.get(x)]
        if len(present) > 1:
            js = sorted((assign[x] for x in present), key=lambda j: -lines[j].deep[1])
            for x, j in zip(present, js):
                assign[x] = j
    idx = {p.shaft: i for i, p in enumerate(plan)}
    out = []
    for ps in plan:
        j = assign.get(ps.shaft)
        if j is None:
            out.append(dict(shaft=ps.shaft, contacts=ps.n, ct_line=None, confidence="none",
                            reason="more planned shafts than CT lines"))
            continue
        i = idx[ps.shaft]
        f = info[(i, j)]
        others = np.delete(C[i], j)
        margin = float(others.min() - C[i, j]) if len(others) else 9.0
        if f["rc"] == 0 and f["sc"] == 0 and f["ec"] == 0 and f["lc"] < 0.35 and margin >= 0.3 and f["basis"] == "map":
            conf = "high"
        elif f["rc"] == 0 and f["sc"] == 0 and margin >= 0.15:
            conf = "medium"
        else:
            conf = "low"
        why = [f"matched by {f['basis']}",
               f"deep end in {', '.join(sorted(deep_regs[j]))[:60] or 'unlabelled'}",
               f"enters {', '.join(sorted(entry_regs[j]))[:40] or 'unlabelled'}",
               f"{sides[j] or 'side unclear'}" + (f" (map: {marked[ps.shaft]})" if marked[ps.shaft] else ""),
               f"length {lines[j].length_mm:.0f} mm vs {expected_span_mm(ps.n, ps.shaft):.0f} mm for {ps.n} contacts"]
        if f["rc"]:
            why.insert(0, f"deep end not in the target ({split_target(ps)[0] or 'none given'})")
        if f["sc"]:
            why.insert(0, "WRONG SIDE for this shaft")
        if margin < 0.3:
            why.append("another line fits almost as well")
        out.append(dict(shaft=ps.shaft, contacts=ps.n, ct_line=j, confidence=conf, reason="; ".join(why)))
    return out
