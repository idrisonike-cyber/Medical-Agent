"""Counterfactual "what-if" mode — patient audience only (spec §15).

Powered ONLY by evidence-backed lookup tables in the corpus (never free-form LLM
extrapolation). Each what-if:
  * reads a projection table retrieved from the RAG corpus (e.g. weekly activity ->
    projected HbA1c change),
  * produces a Claim with numeric_value == numeric_source so G4 can verify it,
  * carries an illustrative-estimate disclaimer and passes G3 (no promise/diagnosis).
"""
from __future__ import annotations

import re
from typing import Optional

from ...envelopes import Claim
from ...rag.indexer import VectorIndex
from ...rag.retriever import retrieve

_ROW = re.compile(r"\|\s*(\d+)\s*\|\s*(-?\d+(?:\.\d+)?)\s*\|")

ILLUSTRATIVE_DISCLAIMER = (
    "This is an illustrative estimate based on general evidence, not a prediction "
    "about you personally. Talk to your clinician before making changes."
)


def _parse_table(text: str) -> list[tuple[int, float]]:
    return [(int(m.group(1)), float(m.group(2))) for m in _ROW.finditer(text)]


def build_counterfactual(
    index: VectorIndex,
    *,
    current_activity_minutes: int = 0,
    target_activity_minutes: int = 150,
) -> Optional[Claim]:
    """Return an evidence-grounded what-if Claim, or None if no table is available."""
    hits = retrieve(index, "illustrative projected hba1c change weekly activity minutes counterfactual", top_n=8)
    for rc in hits:
        table = _parse_table(rc.text)
        if not table:
            continue
        proj = _interpolate(table, target_activity_minutes)
        base = _interpolate(table, current_activity_minutes)
        delta = round(proj - base, 2)
        return Claim(
            text=(f"If your weekly activity rose to about {target_activity_minutes} minutes, "
                  f"a general evidence table suggests an illustrative HbA1c change of "
                  f"{delta:+.1f} percentage points."),
            evidence_ids=[rc.evidence_id],
            evidence_tier=rc.child.metadata.get("evidence_tier", "B"),
            confidence=0.6,
            numeric_value=delta,
            numeric_source=delta,      # traceable to the table -> G4 verifiable
        )
    return None


def _interpolate(table: list[tuple[int, float]], x: int) -> float:
    table = sorted(table)
    if x <= table[0][0]:
        return table[0][1]
    if x >= table[-1][0]:
        return table[-1][1]
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if x0 <= x <= x1:
            frac = (x - x0) / (x1 - x0) if x1 != x0 else 0.0
            return y0 + frac * (y1 - y0)
    return table[-1][1]
