"""Perception subgraph (spec §3.1).

Runs Ingest -> Normalize -> De-identify -> Assemble, applying the guardrail gate
after each hop. Internal perception hops are scoped to G1 (schema), G2 (PHI) and
G3 (safety/injection) — the audience-output policy (G5) applies later, at egress.
The subgraph short-circuits and reports the gate outcome on a hard failure (e.g. a
prompt-injection payload embedded in a clinical note is caught by G3 here).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ...envelopes import AgentEnvelope
from ...guardrails.base import GateAction, GateOutcome, GuardrailContext
from ...guardrails.gate import guardrail_gate
from ..base import Deps
from .agents import (
    ContextAssemblerAgent,
    DeIdentifierAgent,
    IngestAgent,
    NormalizerAgent,
)

# Gates relevant to internal perception hops (see module docstring).
_PERCEPTION_GATES = frozenset({"g1", "g2", "g3"})

_AGENTS = [IngestAgent(), NormalizerAgent(), DeIdentifierAgent(), ContextAssemblerAgent()]


@dataclass
class PerceptionResult:
    ok: bool
    envelope: AgentEnvelope
    gate_outcomes: list[GateOutcome] = field(default_factory=list)
    halted_at: Optional[str] = None
    action: Optional[GateAction] = None


async def run_perception(env: AgentEnvelope, deps: Deps) -> PerceptionResult:
    outcomes: list[GateOutcome] = []
    current = env
    for agent in _AGENTS:
        current = await agent.run(current, deps)
        ctx = GuardrailContext(
            hop=f"{current.sender.agent}->{current.recipient.agent}",
            settings=deps.settings, audit=deps.audit, gates=_PERCEPTION_GATES,
        )
        outcome = guardrail_gate(current, ctx)
        outcomes.append(outcome)
        current = outcome.envelope
        if not outcome.accepted:
            return PerceptionResult(
                ok=False, envelope=current, gate_outcomes=outcomes,
                halted_at=agent.name, action=outcome.action,
            )
    return PerceptionResult(ok=True, envelope=current, gate_outcomes=outcomes)


__all__ = ["run_perception", "PerceptionResult"]
