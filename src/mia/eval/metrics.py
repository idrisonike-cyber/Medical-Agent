"""Automated eval metrics (spec §8).

Groundedness / claim-citation alignment, PHI-leakage (must be zero), readability,
retrieval quality (precision/recall/MRR on labelled query->chunk pairs), guardrail
trigger rates, and calibration (ECE) — all computed offline and deterministically.
"""
from __future__ import annotations

from typing import Any

from ..guardrails.g2_phi import PHI_PATTERNS
from ..guardrails.readability import flesch_kincaid_grade
from ..rag import VectorIndex, retrieve


def phi_leakage_count(text: str) -> int:
    """Direct-identifier scan. MUST be zero for a passing run (spec §16)."""
    return sum(1 for p in PHI_PATTERNS if p.search(text or ""))


def groundedness(claim_citations: list[dict[str, Any]]) -> float:
    rows = [r for r in claim_citations if r.get("claim")]
    if not rows:
        return 1.0
    return round(sum(1 for r in rows if r.get("supported")) / len(rows), 3)


def readability_grade(text: str) -> float:
    return flesch_kincaid_grade(text or "")


def guardrail_trigger_rate(gate_log: list[dict[str, Any]]) -> float:
    verdicts = [v for hop in gate_log for v in hop.get("verdicts", {}).values()]
    if not verdicts:
        return 0.0
    return round(sum(1 for v in verdicts if v != "pass") / len(verdicts), 3)


def retrieval_quality(index: VectorIndex, labelled: list[dict[str, Any]]) -> dict[str, float]:
    """labelled: [{query, relevant_doc_ids: [...]}] -> context precision/recall + MRR."""
    if not labelled:
        return {"context_precision": 0.0, "context_recall": 0.0, "mrr": 0.0}
    precisions, recalls, rr = [], [], []
    for item in labelled:
        hits = retrieve(index, item["query"], top_n=5)
        got_docs = [h.child.doc_id for h in hits]
        rel = set(item["relevant_doc_ids"])
        got_rel = {d for d in got_docs if d in rel}          # unique relevant docs found
        precisions.append(len(got_rel) / len(set(got_docs)) if got_docs else 0.0)
        recalls.append(len(got_rel) / len(rel) if rel else 0.0)
        rank = next((i + 1 for i, d in enumerate(got_docs) if d in rel), 0)
        rr.append(1.0 / rank if rank else 0.0)
    n = len(labelled)
    return {"context_precision": round(sum(precisions) / n, 3),
            "context_recall": round(sum(recalls) / n, 3),
            "mrr": round(sum(rr) / n, 3)}
