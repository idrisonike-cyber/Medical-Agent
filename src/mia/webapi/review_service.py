"""Persistent variant of the HITL ReviewService for the web backend.

Differs from :class:`mia.hitl.service.ReviewService` in two ways:

* queue metadata lives in a :class:`ReviewStore` (SQLite), not an in-process dict,
  so pending reviews survive a backend restart;
* ``decide`` rebuilds the graph config from the stored ``thread_id`` instead of a
  cached in-memory config, so a run interrupted in one process can be resumed in a
  later one (the LangGraph ``AsyncSqliteSaver`` holds the paused state).
"""
from __future__ import annotations

import uuid
from typing import Any

from langgraph.types import Command

from ..envelopes import Audience
from ..graph import make_ingress_envelope
from ..hitl.review import ReviewDecision, ReviewItem
from ..layers.base import Deps
from ..routing import CostMeter
from .store import ReviewStore


class PersistentReviewService:
    def __init__(self, deps: Deps, graph: Any, store: ReviewStore) -> None:
        self.deps = deps
        self.graph = graph          # compiled with a persistent (Sqlite) checkpointer
        self.store = store

    async def submit(self, patient_ref: str, audience: Audience, *,
                     force_review: bool = True) -> dict[str, Any]:
        thread_id = str(uuid.uuid4())
        meter = CostMeter()
        config = {"configurable": {"deps": self.deps, "cost_meter": meter,
                                   "thread_id": thread_id, "force_review": force_review}}
        env = make_ingress_envelope(patient_ref, audience)
        state = await self.graph.ainvoke({"envelope": env.model_dump(mode="json")}, config)

        intr = state.get("__interrupt__")
        if intr:
            payload = intr[0].value
            # Stash force_review so decide() can reconstruct an equivalent config: on
            # resume the review node re-runs _should_review BEFORE interrupt(), so the
            # same gate decision must hold or the edit/decision would be dropped.
            payload["_force_review"] = force_review
            item = ReviewItem(review_id=thread_id, thread_id=thread_id,
                              trace_id=payload["trace_id"], audience=payload["audience"],
                              kind=payload["type"], payload=payload)
            self.store.upsert(item)
            return {"status": "pending_review", "review_id": thread_id, "kind": payload["type"]}
        return {"status": state.get("stage"), "thread_id": thread_id,
                "final": state.get("final"), "cost": meter.summary()}

    def list_pending(self) -> list[ReviewItem]:
        return self.store.list_pending()

    def get(self, review_id: str) -> ReviewItem | None:
        return self.store.get(review_id)

    async def decide(self, review_id: str, decision: ReviewDecision) -> dict[str, Any]:
        item = self.store.get(review_id)
        if item is None:
            raise KeyError(review_id)
        meter = CostMeter()
        config = {"configurable": {"deps": self.deps, "cost_meter": meter,
                                   "thread_id": item.thread_id,
                                   "force_review": item.payload.get("_force_review", True)}}
        state = await self.graph.ainvoke(Command(resume=decision.to_resume()), config)
        result = {"status": state.get("stage"), "final": state.get("final"),
                  "escalated": state.get("escalated"), "cost": meter.summary()}
        self.store.mark_resolved(review_id, result)
        return result
