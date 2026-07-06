"""Minimal FastAPI clinician-review API (spec §9).

Endpoints:
  POST /requests                 -> submit a run (may return pending_review)
  GET  /reviews/pending          -> list pending reviews
  GET  /reviews/{review_id}      -> envelope chain + evidence + gate log for a review
  POST /reviews/{review_id}/decision -> approve | edit | reject (with reason codes)

The service holds the paused graph state; a decision resumes it. Build the app with
``create_app(ReviewService(deps))``.
"""
from __future__ import annotations

from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ..envelopes import Audience
from .review import ReasonCode, ReviewAction, ReviewDecision
from .service import ReviewService


class SubmitRequest(BaseModel):
    patient_ref: str
    audience: Audience
    force_review: bool = False


class DecisionRequest(BaseModel):
    action: ReviewAction
    reviewer: str
    reason_codes: list[ReasonCode] = []
    edited_text: Optional[str] = None
    note: str = ""


def create_app(service: ReviewService) -> FastAPI:
    app = FastAPI(title="MIA Clinician Review", version="1.0.0")

    @app.post("/requests")
    async def submit(req: SubmitRequest) -> dict[str, Any]:
        return await service.submit(req.patient_ref, req.audience, force_review=req.force_review)

    @app.get("/reviews/pending")
    async def pending() -> list[dict[str, Any]]:
        return [{"review_id": i.review_id, "kind": i.kind, "audience": i.audience,
                 "trace_id": i.trace_id, "red_flags": i.payload.get("red_flags", [])}
                for i in service.list_pending()]

    @app.get("/reviews/{review_id}")
    async def detail(review_id: str) -> dict[str, Any]:
        item = service.get(review_id)
        if item is None:
            raise HTTPException(status_code=404, detail="review not found")
        return {"review_id": item.review_id, "status": item.status, "kind": item.kind,
                "audience": item.audience, "chain": item.payload}

    @app.post("/reviews/{review_id}/decision")
    async def decide(review_id: str, req: DecisionRequest) -> dict[str, Any]:
        if service.get(review_id) is None:
            raise HTTPException(status_code=404, detail="review not found")
        decision = ReviewDecision(action=req.action, reviewer=req.reviewer,
                                  reason_codes=req.reason_codes, edited_text=req.edited_text,
                                  note=req.note)
        return await service.decide(review_id, decision)

    return app
