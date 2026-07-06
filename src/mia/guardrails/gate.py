"""guardrail_gate — the reusable node that runs G1..G5 between every agent hop.

Executes the enabled steps in order, short-circuits on the first hard failure,
records each verdict into the envelope's `guardrail_status` and the audit log, and
returns a `GateOutcome` telling the orchestrator how to route.
"""
from __future__ import annotations

from ..audit import AuditLog
from ..envelopes import AgentEnvelope, Verdict
from . import g1_schema, g2_phi, g3_safety, g4_grounding, g5_audience
from .base import GateAction, GateOutcome, GuardrailContext, GuardrailResult

# Ordered pipeline. Each entry: (id, module).
_PIPELINE = [
    ("g1", g1_schema),
    ("g2", g2_phi),
    ("g3", g3_safety),
    ("g4", g4_grounding),
    ("g5", g5_audience),
]


def guardrail_gate(
    envelope: AgentEnvelope,
    ctx: GuardrailContext | None = None,
) -> GateOutcome:
    ctx = ctx or GuardrailContext(hop=f"{envelope.sender.agent}->{envelope.recipient.agent}")
    enabled = set(ctx.settings.section("guardrails.enabled", ["g1", "g2", "g3", "g4", "g5"]))
    # A per-hop `gates` override further narrows which gates run at this transition.
    if ctx.gates is not None:
        enabled &= set(ctx.gates)

    env = envelope
    results: list[GuardrailResult] = []

    for gate_id, module in _PIPELINE:
        if gate_id not in enabled:
            continue
        result = module.run(env, ctx)
        env = result.envelope or env
        # Record verdict into the envelope status + audit trail.
        setattr(env.guardrail_status, result.status_field, result.verdict)
        ctx.audit.write(
            trace_id=env.trace_id,
            kind="guardrail",
            actor=f"guardrail.{result.status_field}",
            verdict=result.verdict.value,
            detail={"hop": ctx.hop, "reasons": result.reasons, "action": result.action.value},
        )
        results.append(result)

        # Hard failure short-circuits the pipeline (spec §5).
        if result.verdict == Verdict.FAIL:
            return GateOutcome(accepted=False, envelope=env, action=result.action, results=results)

    return GateOutcome(accepted=True, envelope=env, action=GateAction.CONTINUE, results=results)
