"""ReviewService — drives the interrupt/resume lifecycle (spec §9).

Runs a request through the review-enabled graph; when the graph interrupts for
clinician review it records a pending ReviewItem. A decision resumes the same
thread (via ``Command(resume=...)``) and the learning loop folds it back into
memory. State survives across the pause because of the checkpointer.
"""
from __future__ import annotations

import uuid
from typing import Any, Optional

from langgraph.types import Command

from ..envelopes import Audience
from ..graph import build_graph, make_ingress_envelope
from ..layers.base import Deps
from ..routing import CostMeter
from .review import ReviewDecision, ReviewItem


class ReviewService:
    def __init__(self, deps: Deps, graph=None) -> None:
        self.deps = deps
        self.graph = graph or build_graph(with_review=True)
        self.pending: dict[str, ReviewItem] = {}
        self._configs: dict[str, dict[str, Any]] = {}

    async def submit(self, patient_ref: str, audience: Audience, *,
                     thread_id: Optional[str] = None, force_review: bool = False) -> dict[str, Any]:
        thread_id = thread_id or str(uuid.uuid4())
        meter = CostMeter()
        config = {"configurable": {"deps": self.deps, "cost_meter": meter,
                                   "thread_id": thread_id, "force_review": force_review}}
        env = make_ingress_envelope(patient_ref, audience)
        state = await self.graph.ainvoke({"envelope": env.model_dump(mode="json")}, config)
        self._configs[thread_id] = config

        intr = state.get("__interrupt__")
        if intr:
            payload = intr[0].value
            item = ReviewItem(review_id=thread_id, thread_id=thread_id,
                              trace_id=payload["trace_id"], audience=payload["audience"],
                              kind=payload["type"], payload=payload)
            self.pending[thread_id] = item
            return {"status": "pending_review", "review_id": thread_id, "kind": payload["type"]}
        return {"status": state.get("stage"), "thread_id": thread_id,
                "final": state.get("final"), "cost": meter.summary()}

    def list_pending(self) -> list[ReviewItem]:
        return [i for i in self.pending.values() if i.status == "pending"]

    def get(self, review_id: str) -> Optional[ReviewItem]:
        return self.pending.get(review_id)

    async def decide(self, review_id: str, decision: ReviewDecision) -> dict[str, Any]:
        item = self.pending[review_id]
        config = self._configs[item.thread_id]
        state = await self.graph.ainvoke(Command(resume=decision.to_resume()), config)
        item.status = "resolved"
        meter = config["configurable"]["cost_meter"]
        return {"status": state.get("stage"), "final": state.get("final"),
                "escalated": state.get("escalated"), "cost": meter.summary()}
