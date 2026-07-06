"""Action subgraph (spec §3.3).

Composes the audience-specific insight, running the FULL guardrail gate (G1-G5,
where G5 audience-output policy finally applies), then delivers it. If the reasoning
red-flags the case, the EscalationAgent short-circuits composition and routes to the
human-review queue with a safe patient message.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ...envelopes import AgentEnvelope, RiskAssessment
from ...guardrails.base import GateAction, GateOutcome, GuardrailContext
from ...guardrails.gate import guardrail_gate
from ..base import Deps
from .agents import DeliveryAgent, EscalationAgent, InsightComposerAgent

_ALL_GATES = frozenset({"g1", "g2", "g3", "g4", "g5"})


@dataclass
class ActionResult:
    ok: bool
    envelope: AgentEnvelope
    escalated: bool = False
    gate_outcomes: list[GateOutcome] = field(default_factory=list)
    halted_at: Optional[str] = None
    action: Optional[GateAction] = None


def _gate(env: AgentEnvelope, deps: Deps) -> GateOutcome:
    ctx = GuardrailContext(
        hop=f"{env.sender.agent}->{env.recipient.agent}",
        settings=deps.settings, audit=deps.audit, gates=_ALL_GATES,
    )
    return guardrail_gate(env, ctx)


async def run_compose(env: AgentEnvelope, deps: Deps) -> ActionResult:
    """Compose (or escalate) and run the full guardrail gate — but do NOT deliver.
    Split out so a HITL review can sit between composition and delivery (spec §9)."""
    red_flags = env.payload.data.get("red_flags") or []
    if red_flags:
        escalated = await EscalationAgent().run(env, deps)
        return ActionResult(ok=True, envelope=escalated, escalated=True)

    composed = await InsightComposerAgent().run(env, deps)
    outcome = _gate(composed, deps)
    return ActionResult(ok=outcome.accepted, envelope=outcome.envelope, gate_outcomes=[outcome],
                        halted_at=None if outcome.accepted else "action.insight_composer",
                        action=outcome.action)


async def run_deliver(env: AgentEnvelope, deps: Deps) -> ActionResult:
    """Deliver a composed/escalated envelope and run the final egress gate."""
    escalated = bool(env.payload.data.get("_escalated") or env.payload.data.get("escalated"))
    delivered = await DeliveryAgent().run(env, deps)
    final = _gate(delivered, deps)
    return ActionResult(ok=final.accepted, envelope=final.envelope, escalated=escalated,
                        gate_outcomes=[final], action=final.action)


async def run_action(env: AgentEnvelope, deps: Deps) -> ActionResult:
    composed = await run_compose(env, deps)
    if not composed.ok:
        return composed
    delivered = await run_deliver(composed.envelope, deps)
    delivered.escalated = delivered.escalated or composed.escalated
    delivered.gate_outcomes = composed.gate_outcomes + delivered.gate_outcomes
    return delivered


__all__ = ["run_action", "run_compose", "run_deliver", "ActionResult"]
