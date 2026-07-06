"""HITL review model + learning loop (spec §9).

A clinician can approve / edit / reject an interrupted run with reason codes. The
learning loop turns those decisions into durable signal:
  * approve / edit -> a curated few-shot Exemplar in LTM (retrieved at generation
    time by Personalisation + Composer) and an episodic record,
  * reject         -> an episodic feedback record AND an auto-minted eval case,
  * every decision -> a full reviewer audit-trail entry (who, when, what changed).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from ..memory import EpisodicRecord, Exemplar


class ReviewAction(str, Enum):
    APPROVE = "approve"
    EDIT = "edit"
    REJECT = "reject"


class ReasonCode(str, Enum):
    ACCURATE = "accurate"
    INCOMPLETE = "incomplete"
    UNSAFE = "unsafe"
    TONE = "tone"
    NOT_GROUNDED = "not_grounded"
    OTHER = "other"


@dataclass
class ReviewItem:
    review_id: str
    thread_id: str
    trace_id: str
    audience: str
    kind: str                       # escalation | qa_sample
    payload: dict[str, Any]         # interrupt payload (draft, red flags, gate log, evidence)
    status: str = "pending"         # pending | resolved


@dataclass
class ReviewDecision:
    action: ReviewAction
    reviewer: str
    reason_codes: list[ReasonCode] = field(default_factory=list)
    edited_text: Optional[str] = None
    note: str = ""

    def to_resume(self) -> dict[str, Any]:
        return {"action": self.action.value, "reviewer": self.reviewer,
                "reason_codes": [c.value for c in self.reason_codes],
                "edited_text": self.edited_text, "note": self.note}


def apply_learning(deps, env_data: dict[str, Any], audience: str, decision: dict[str, Any],
                   trace_id: str, pseudonym_id: str) -> None:
    """Fold a reviewer decision back into memory + eval store (the learning loop)."""
    action = decision.get("action")
    context = _context_text(env_data)
    text = decision.get("edited_text") or _draft_text(env_data)

    # Reviewer audit trail (who/when/what) — append-only.
    deps.audit.write(trace_id=trace_id, kind="decision", actor="hitl.reviewer",
                     verdict=action, detail={"reviewer": decision.get("reviewer"),
                                             "reason_codes": decision.get("reason_codes", []),
                                             "edited": bool(decision.get("edited_text"))})
    deps.review_decisions.append({"trace_id": trace_id, "audience": audience, **decision})

    if action in (ReviewAction.APPROVE.value, ReviewAction.EDIT.value) and text:
        deps.memory.add_exemplar(Exemplar(
            audience=audience, prompt_context=context, approved_text=text,
            reason_codes=decision.get("reason_codes", []),
        ))
        deps.memory.write_episodic(EpisodicRecord(
            pseudonym_id, "exemplar", {"text": text, "action": action}, trace_id=trace_id))
    elif action == ReviewAction.REJECT.value:
        deps.memory.write_episodic(EpisodicRecord(
            pseudonym_id, "feedback", {"rejected": True, "reasons": decision.get("reason_codes", [])},
            trace_id=trace_id))
        # A rejection auto-mints an eval case (spec §9, §13).
        deps.minted_eval_cases.append({
            "source": "hitl_rejection", "trace_id": trace_id, "audience": audience,
            "context": context, "reason_codes": decision.get("reason_codes", []),
        })


def _draft_text(env_data: dict[str, Any]) -> str:
    return env_data.get("text") or ""


def _context_text(env_data: dict[str, Any]) -> str:
    claims = env_data.get("risk_factors", []) + env_data.get("lifestyle_levers", [])
    return " ".join(c.get("text", "") for c in claims) or env_data.get("text", "")
