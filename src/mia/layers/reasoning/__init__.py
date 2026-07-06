"""Reasoning subgraph (spec §3.2).

RetrievalPlanner -> ClinicalReasoner -> Personalisation -> Critic, with the
guardrail gate (G1-G4) after each hop. G4 grounding is the key gate here: it
strips unsupported claims and, if too many are stripped, bounces back to reasoning.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ...envelopes import AgentEnvelope
from ...guardrails.base import GateAction, GateOutcome, GuardrailContext
from ...guardrails.gate import guardrail_gate
from ..base import Deps
from .agents import (
    ClinicalReasonerAgent,
    CriticAgent,
    PersonalisationAgent,
    RetrievalPlannerAgent,
)

_REASONING_GATES = frozenset({"g1", "g2", "g3", "g4"})
_AGENTS = [RetrievalPlannerAgent(), ClinicalReasonerAgent(), PersonalisationAgent(), CriticAgent()]


@dataclass
class ReasoningResult:
    ok: bool
    envelope: AgentEnvelope
    gate_outcomes: list[GateOutcome] = field(default_factory=list)
    halted_at: Optional[str] = None
    action: Optional[GateAction] = None


async def run_reasoning(env: AgentEnvelope, deps: Deps) -> ReasoningResult:
    outcomes: list[GateOutcome] = []
    current = env
    for agent in _AGENTS:
        current = await agent.run(current, deps)
        ctx = GuardrailContext(
            hop=f"{current.sender.agent}->{current.recipient.agent}",
            settings=deps.settings, audit=deps.audit, gates=_REASONING_GATES,
        )
        outcome = guardrail_gate(current, ctx)
        outcomes.append(outcome)
        current = outcome.envelope
        if not outcome.accepted:
            return ReasoningResult(ok=False, envelope=current, gate_outcomes=outcomes,
                                   halted_at=agent.name, action=outcome.action)
    return ReasoningResult(ok=True, envelope=current, gate_outcomes=outcomes)


__all__ = ["run_reasoning", "ReasoningResult"]
