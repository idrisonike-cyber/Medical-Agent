"""Feedback ingestion + measurable feedback loops (spec §13).

Feedback (patient usefulness ratings, clinician corrections, insurer dispute flags)
is stored linked to ``trace_id`` and then USED, three ways:
  (a) retrieval re-ranking — per-source helpfulness aggregates into a boost/penalty
      multiplier the retriever applies,
  (b) negative feedback auto-mints eval cases,
  (c) rolling quality metrics raise an alert when they breach a threshold.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class FeedbackSource(str, Enum):
    PATIENT = "patient"
    CLINICIAN = "clinician"
    INSURER = "insurer"


@dataclass
class Feedback:
    trace_id: str
    source: FeedbackSource
    helpful: bool                       # thumbs up/down or dispute-upheld
    rating: float = 0.0                 # normalised signal in [-1, 1]
    evidence_sources: list[str] = field(default_factory=list)  # which corpus sources were used
    audience: str = "patient"
    comment: str = ""


@dataclass
class FeedbackStore:
    items: list[Feedback] = field(default_factory=list)
    # Rolling window of recent helpfulness signals for drift alerting.
    window: int = 20
    alert_threshold: float = 0.0

    def ingest(self, fb: Feedback) -> None:
        self.items.append(fb)

    # (a) per-source re-ranking weights -------------------------------------- #
    def source_weights(self) -> dict[str, float]:
        agg: dict[str, list[float]] = defaultdict(list)
        for fb in self.items:
            signal = fb.rating if fb.rating else (1.0 if fb.helpful else -1.0)
            for src in fb.evidence_sources:
                agg[src].append(signal)
        # Mean signal -> multiplier in [0.5, 1.5]; unseen sources stay at 1.0.
        return {src: max(0.5, min(1.5, 1.0 + (sum(v) / len(v)) * 0.5)) for src, v in agg.items()}

    # (b) mint eval cases from negative feedback ----------------------------- #
    def negative(self) -> list[Feedback]:
        return [fb for fb in self.items if not fb.helpful or fb.rating < 0]

    def mint_eval_cases(self, deps) -> int:
        minted = 0
        for fb in self.negative():
            deps.minted_eval_cases.append({
                "source": "negative_feedback", "trace_id": fb.trace_id,
                "audience": fb.audience, "comment": fb.comment,
            })
            minted += 1
        return minted

    # (c) rolling quality + alerting ----------------------------------------- #
    def rolling_quality(self) -> float:
        recent = self.items[-self.window:]
        if not recent:
            return 1.0
        signals = [fb.rating if fb.rating else (1.0 if fb.helpful else -1.0) for fb in recent]
        return round(sum(signals) / len(signals), 3)

    def alert(self) -> Optional[dict[str, Any]]:
        q = self.rolling_quality()
        if q < self.alert_threshold and len(self.items) >= min(self.window, 5):
            return {"alert": "quality_below_threshold", "rolling_quality": q,
                    "threshold": self.alert_threshold, "n": len(self.items)}
        return None
