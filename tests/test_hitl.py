"""HITL interrupt/resume + learning loop + review API tests (spec §9, §16)."""
from __future__ import annotations

from datetime import date

import pytest
from fastapi.testclient import TestClient

from mia.envelopes import Audience
from mia.hitl import ReasonCode, ReviewAction, ReviewDecision, ReviewService
from mia.hitl.api import create_app
from mia.layers.base import Deps


async def test_escalation_interrupts_then_resumes_on_approve():
    deps = Deps(today=date(2025, 7, 1))
    svc = ReviewService(deps)
    # patient-003 has a critical potassium -> escalation -> interrupt.
    res = await svc.submit("patient-003", Audience.PATIENT, thread_id="t-esc")
    assert res["status"] == "pending_review" and res["kind"] == "escalation"
    assert svc.list_pending()

    out = await svc.decide("t-esc", ReviewDecision(
        action=ReviewAction.APPROVE, reviewer="dr_smith", reason_codes=[ReasonCode.ACCURATE]))
    assert out["status"] == "done"
    assert not svc.list_pending()                    # resolved
    # Reviewer audit trail recorded.
    assert any(e.actor == "hitl.reviewer" and e.verdict == "approve" for e in deps.audit.events)


async def test_qa_sample_interrupt_and_edit_becomes_exemplar():
    deps = Deps(today=date(2025, 7, 1))
    svc = ReviewService(deps)
    res = await svc.submit("patient-001", Audience.PATIENT, thread_id="t-qa", force_review=True)
    assert res["status"] == "pending_review" and res["kind"] == "qa_sample"

    edited = "Walk a little each day. Eat more fruit. Talk to your clinician."
    out = await svc.decide("t-qa", ReviewDecision(
        action=ReviewAction.EDIT, reviewer="dr_lee", reason_codes=[ReasonCode.TONE],
        edited_text=edited))
    assert out["status"] == "done"
    assert out["final"]["text"] == edited            # edited output delivered

    # The approved edit is now a retrievable exemplar (learning loop, spec §9).
    ex = deps.memory.top_exemplars(edited, "patient", k=3)
    assert ex and ex[0].approved_text == edited


async def test_reject_withholds_and_mints_eval_case():
    deps = Deps(today=date(2025, 7, 1))
    svc = ReviewService(deps)
    await svc.submit("patient-001", Audience.PATIENT, thread_id="t-rej", force_review=True)
    out = await svc.decide("t-rej", ReviewDecision(
        action=ReviewAction.REJECT, reviewer="dr_who", reason_codes=[ReasonCode.NOT_GROUNDED]))
    assert out["status"] == "halted"
    assert out["final"]["reviewer_rejected"] is True
    # Rejection auto-minted an eval case.
    assert deps.minted_eval_cases and deps.minted_eval_cases[-1]["source"] == "hitl_rejection"


async def test_clean_run_without_force_is_not_interrupted():
    deps = Deps(today=date(2025, 7, 1))
    svc = ReviewService(deps)
    # A thread id that hashes above the 5% sample bucket -> no review.
    res = await svc.submit("patient-001", Audience.HOSPITAL, thread_id="no-review-please")
    assert res["status"] == "done"


def test_review_api_endpoints():
    deps = Deps(today=date(2025, 7, 1))
    svc = ReviewService(deps)
    client = TestClient(create_app(svc))

    r = client.post("/requests", json={"patient_ref": "patient-003", "audience": "patient"})
    assert r.status_code == 200 and r.json()["status"] == "pending_review"
    rid = r.json()["review_id"]

    pending = client.get("/reviews/pending").json()
    assert any(p["review_id"] == rid for p in pending)

    detail = client.get(f"/reviews/{rid}").json()
    assert detail["kind"] == "escalation" and "chain" in detail

    dec = client.post(f"/reviews/{rid}/decision",
                      json={"action": "approve", "reviewer": "dr_api", "reason_codes": ["accurate"]})
    assert dec.status_code == 200 and dec.json()["status"] == "done"
