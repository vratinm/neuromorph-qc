"""Which CT line is which shaft: read the implant plan and suggest an assignment.

The plan comes from ``edf_channels.tsv`` (edf_channel, edf_label, shaft, contact): shaft letters, contact counts and
the EDF channel of every contact. Suggestions use the NMH shaft-letter convention (letters map to the same targets
across the NM27 to NM35 implant decks) plus the line's length, then keep anterior-to-posterior order within families
(B, C, D; S, T; Y, Z). They are suggestions only: the reviewer confirms every shaft.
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
ORDER_FAMILIES = [["A", "B", "C", "D"], ["J", "S", "T"], ["Y", "Z"]]   # anterior to posterior by deep end


@dataclass
class PlanShaft:
    shaft: str
    n: int
    channels: list[int]          # EDF channel of contact 1..n
    target: str = ""


def read_plan(edf_channels_tsv: str | Path, targets_tsv: str | Path | None = None) -> list[PlanShaft]:
    rows = [r for r in csv.DictReader(open(edf_channels_tsv), delimiter="\t") if (r.get("shaft") or "").strip()]
    by: dict[str, dict[int, int]] = {}
    for r in rows:
        by.setdefault(r["shaft"].strip(), {})[int(r["contact"])] = int(r["edf_channel"])
    tg = {}
    if targets_tsv and Path(targets_tsv).exists():
        for r in csv.DictReader(open(targets_tsv), delimiter="\t"):
            tg[r.get("shaft", "").strip()] = (r.get("clinical_target") or r.get("expected_target") or "").strip()
    order = sorted(by, key=lambda s: min(by[s].values()))          # EDF order
    out = []
    for s in order:
        contacts = by[s]
        if sorted(contacts) != list(range(1, len(contacts) + 1)):
            raise ValueError(f"shaft {s}: contact numbers {sorted(contacts)} are not 1..n")
        out.append(PlanShaft(s, len(contacts), [contacts[k] for k in range(1, len(contacts) + 1)], tg.get(s, "")))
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


def suggest(ct: CTVolume, lines: list[ShaftLine], plan: list[PlanShaft]) -> list[dict]:
    """One row per planned shaft: suggested CT line, cost parts and a short reason."""
    if not lines or not plan:
        return []
    regs = [line_regions(ct, ln) for ln in lines]
    C = np.zeros((len(plan), len(lines)))
    parts: dict[tuple[int, int], tuple[float, float, float]] = {}
    for i, ps in enumerate(plan):
        conv = NMH_CONVENTION.get(ps.shaft)
        span = expected_span_mm(ps.n, ps.shaft)
        for j, ln in enumerate(lines):
            deep_set, entry_set = regs[j]
            rc = 0.5 if conv is None else (0.0 if deep_set & conv["deep"] else 1.0)
            ec = 0.25 if conv is None else (0.0 if entry_set & conv["entry"] else 0.5)
            lc = min(1.0, abs(ln.length_mm - span) / max(span, 10.0))
            parts[(i, j)] = (rc, ec, lc)
            C[i, j] = rc + ec + 0.5 * lc
    rows_i, cols_j = linear_sum_assignment(C)
    assign = {plan[i].shaft: int(j) for i, j in zip(rows_i, cols_j)}
    # keep anterior-to-posterior order inside each family (deep end A coordinate, larger = more anterior)
    for fam in ORDER_FAMILIES:
        present = [s for s in fam if s in assign]
        if len(present) > 1:
            js = sorted((assign[s] for s in present), key=lambda j: -lines[j].deep[1])
            for s, j in zip(present, js):
                assign[s] = j
    idx = {p.shaft: i for i, p in enumerate(plan)}
    out = []
    for ps in plan:
        j = assign.get(ps.shaft)
        if j is None:
            out.append(dict(shaft=ps.shaft, contacts=ps.n, ct_line=None, confidence="none", reason="more planned shafts than CT lines"))
            continue
        rc, ec, lc = parts[(idx[ps.shaft], j)]
        conf = "high" if rc == 0 and ec == 0 and lc < 0.35 else ("medium" if rc == 0 else "low")
        why = [f"deep end in {', '.join(sorted(regs[j][0]))[:60]}", f"enters {', '.join(sorted(regs[j][1]))[:40]}",
               f"in-brain length {lines[j].length_mm:.0f} mm vs {expected_span_mm(ps.n, ps.shaft):.0f} mm for {ps.n} contacts"]
        if ps.shaft not in NMH_CONVENTION:
            why.insert(0, "letter not in the NMH convention: matched by length only")
        out.append(dict(shaft=ps.shaft, contacts=ps.n, ct_line=j, confidence=conf, reason="; ".join(why)))
    return out
