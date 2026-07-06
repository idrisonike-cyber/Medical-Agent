"""FastAPI backend for the Medical Insights Agents UI.

Run it with::

    set PYTHONPATH=src            # PowerShell: $env:PYTHONPATH="src"
    uvicorn mia.webapi.server:app --reload --port 8000

or simply ``python -m mia.webapi.server``.

Design notes
------------
* A single process-wide :class:`Deps` is shared across every request so the audit
  log, memory/exemplars, and review queue stay consistent between calls (a clinician
  edit made in the review view is retrievable by the next insight).
* ``/api/insights`` uses the plain graph (:func:`run_request`). The review endpoints
  use :class:`PersistentReviewService`, whose review-enabled graph is compiled with an
  ``AsyncSqliteSaver`` checkpointer (opened in the app lifespan) so a paused run and
  its queue entry survive a backend restart.
* ``/api/traces`` exposes the append-only audit chain for the trace viewer.
* If ``webui/dist`` exists (after ``npm run build``) it is served at ``/`` so the whole
  app runs from this one process; the API routes are registered first and win.
* CORS is open to the Vite dev server (localhost:5173) for the split dev setup.
* Everything is mock-mode by default — no external providers, fully deterministic.
"""
from __future__ import annotations

import json
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..envelopes import Audience
from ..graph import build_graph, run_request
from ..hitl.review import ReasonCode, ReviewAction, ReviewDecision
from ..layers.base import Deps
from .review_service import PersistentReviewService
from .store import ReviewStore

# Repo root = .../medical_insights_agents (this file is src/mia/webapi/server.py)
_REPO_ROOT = Path(__file__).resolve().parents[3]
_EVAL_REPORT = _REPO_ROOT / "evals" / "reports" / "report.json"
_EVAL_BASELINE = _REPO_ROOT / "evals" / "baselines" / "baseline.json"
_DIST_DIR = _REPO_ROOT / "webui" / "dist"
_REVIEW_DB = str(_REPO_ROOT / ".mia_reviews.sqlite")
_CHECKPOINT_DB = str(_REPO_ROOT / ".mia_web_checkpoints.sqlite")

# The three FHIR fixtures shipped in src/mia/tools/medical.py.
PATIENTS = ["patient-001", "patient-002", "patient-003"]
AUDIENCES = [a.value for a in Audience]


# --------------------------------------------------------------------------- #
# Request/response models
# --------------------------------------------------------------------------- #
class InsightRequest(BaseModel):
    patient_ref: str
    audience: Audience


class ReviewSubmitRequest(BaseModel):
    patient_ref: str
    audience: Audience
    force_review: bool = True   # UI default: force a review so the queue is exercisable


class DecisionRequest(BaseModel):
    action: ReviewAction
    reviewer: str
    reason_codes: list[ReasonCode] = []
    edited_text: Optional[str] = None
    note: str = ""


# --------------------------------------------------------------------------- #
# App factory
# --------------------------------------------------------------------------- #
def create_web_app(deps: Optional[Deps] = None) -> FastAPI:
    deps = deps or Deps(today=date(2025, 7, 1))
    graph = build_graph()                       # plain graph for the insight happy-path
    store = ReviewStore(_REVIEW_DB)
    holder: dict[str, Any] = {}                 # populated in lifespan with the review service

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # AsyncSqliteSaver is an async context manager; keep it open for the app's life
        # so the review graph can persist + resume interrupted runs across restarts.
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        async with AsyncSqliteSaver.from_conn_string(_CHECKPOINT_DB) as saver:
            review_graph = build_graph(saver, with_review=True)
            holder["review"] = PersistentReviewService(deps, review_graph, store)
            yield

    app = FastAPI(title="Medical Insights Agents — Web API", version="1.0.0",
                  lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def review_service() -> PersistentReviewService:
        svc = holder.get("review")
        if svc is None:  # lifespan hasn't run (shouldn't happen under uvicorn/TestClient ctx)
            raise HTTPException(503, "review service not ready")
        return svc

    # --- meta -------------------------------------------------------------- #
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "mock_mode": True, "ui_built": _DIST_DIR.exists()}

    @app.get("/api/patients")
    def patients() -> dict[str, Any]:
        return {"patients": PATIENTS, "audiences": AUDIENCES}

    # --- insights ---------------------------------------------------------- #
    @app.post("/api/insights")
    async def insights(req: InsightRequest) -> dict[str, Any]:
        if req.patient_ref not in PATIENTS:
            raise HTTPException(404, f"unknown patient_ref {req.patient_ref!r}")
        state = await run_request(deps, req.patient_ref, req.audience, graph=graph)
        final = state.get("final") or {}
        trace_id = (state.get("envelope") or {}).get("trace_id")

        gates = sorted({g for hop in state.get("gate_log", []) for g in hop["verdicts"]})
        hops = [{"hop": h["hop"], "accepted": h.get("accepted"),
                 "action": h.get("action"), "verdicts": h["verdicts"]}
                for h in state.get("gate_log", [])]
        audit = [_audit_dict(e) for e in deps.audit.events
                 if str(getattr(e, "trace_id", "")) == str(trace_id)]

        return {"trace_id": trace_id, "stage": state.get("stage"),
                "escalated": state.get("escalated"), "final": final,
                "guardrails_fired": gates, "hops": hops,
                "cost": state.get("cost_summary"), "audit": audit}

    # --- reviews (HITL) ---------------------------------------------------- #
    @app.post("/api/reviews")
    async def submit_review(req: ReviewSubmitRequest) -> dict[str, Any]:
        if req.patient_ref not in PATIENTS:
            raise HTTPException(404, f"unknown patient_ref {req.patient_ref!r}")
        return await review_service().submit(
            req.patient_ref, req.audience, force_review=req.force_review)

    @app.get("/api/reviews/pending")
    def pending() -> list[dict[str, Any]]:
        return [{"review_id": i.review_id, "kind": i.kind, "audience": i.audience,
                 "trace_id": i.trace_id, "status": i.status,
                 "red_flags": i.payload.get("red_flags", []),
                 "draft": i.payload.get("draft_text", "")}
                for i in review_service().list_pending()]

    @app.get("/api/reviews/{review_id}")
    def review_detail(review_id: str) -> dict[str, Any]:
        item = review_service().get(review_id)
        if item is None:
            raise HTTPException(404, "review not found")
        return {"review_id": item.review_id, "status": item.status, "kind": item.kind,
                "audience": item.audience, "trace_id": item.trace_id, "payload": item.payload}

    @app.post("/api/reviews/{review_id}/decision")
    async def decide(review_id: str, req: DecisionRequest) -> dict[str, Any]:
        if review_service().get(review_id) is None:
            raise HTTPException(404, "review not found")
        decision = ReviewDecision(action=req.action, reviewer=req.reviewer,
                                  reason_codes=req.reason_codes,
                                  edited_text=req.edited_text, note=req.note)
        return await review_service().decide(review_id, decision)

    # --- traces (audit-chain viewer) --------------------------------------- #
    @app.get("/api/traces")
    def traces() -> list[dict[str, Any]]:
        groups: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        for e in deps.audit.events:
            tid = str(getattr(e, "trace_id", ""))
            g = groups.setdefault(tid, {"trace_id": tid, "n_events": 0, "actors": set(),
                                        "audience": None, "first_at": None, "last_at": None})
            g["n_events"] += 1
            g["actors"].add(getattr(e, "actor", ""))
            at = str(getattr(e, "at", ""))
            g["first_at"] = g["first_at"] or at
            g["last_at"] = at
            detail = getattr(e, "detail", {}) or {}
            if isinstance(detail, dict) and detail.get("audience"):
                g["audience"] = detail["audience"]
        out = []
        for g in groups.values():
            g["actors"] = sorted(g["actors"])
            out.append(g)
        out.reverse()   # most recent first
        return out

    @app.get("/api/traces/{trace_id}")
    def trace_detail(trace_id: str) -> dict[str, Any]:
        events = [_audit_dict(e) for e in deps.audit.events
                  if str(getattr(e, "trace_id", "")) == trace_id]
        if not events:
            raise HTTPException(404, "trace not found")
        return {"trace_id": trace_id, "events": events}

    # --- eval report ------------------------------------------------------- #
    @app.get("/api/eval/report")
    def eval_report() -> dict[str, Any]:
        path = _EVAL_REPORT if _EVAL_REPORT.exists() else _EVAL_BASELINE
        if not path.exists():
            raise HTTPException(404, "no eval report found — run `python evals/run_eval.py`")
        return {"source": path.name, "report": json.loads(path.read_text(encoding="utf-8"))}

    # --- static SPA (optional; present after `npm run build`) -------------- #
    # Registered LAST so every /api route is matched first.
    if _DIST_DIR.exists():
        app.mount("/", StaticFiles(directory=str(_DIST_DIR), html=True), name="spa")

    return app


def _audit_dict(e: Any) -> dict[str, Any]:
    d = e.__dict__ if hasattr(e, "__dict__") else dict(e)
    return json.loads(json.dumps(d, default=str))


# Module-level app for `uvicorn mia.webapi.server:app`.
app = create_web_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("mia.webapi.server:app", host="127.0.0.1", port=8000, reload=False)
