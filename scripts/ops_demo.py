"""Operations demonstration (run/operate Phase 3).

Prints, per stakeholder: the final output, the full envelope chain with per-hop
G1-G5 guardrail verdicts, cost-per-insight + per-layer latency, and the audit-log
breakdown. Then exercises the four failure paths: schema repair -> dead-letter,
G2 PHI redaction, red-flag escalation -> human-review interrupt -> resume, and an
external-tool outage -> graceful degradation. MockMode only. ASCII output for
cross-console safety.
"""
from __future__ import annotations

import asyncio
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mia.envelopes import (  # noqa: E402
    AgentEnvelope, AgentRef, Audience, Layer, Payload, PurposeOfUse, StakeholderContext,
    validate_on_send, EnvelopeValidationError,
)
from mia.graph import build_graph, run_request  # noqa: E402
from mia.guardrails import g2_phi  # noqa: E402
from mia.guardrails.base import GuardrailContext  # noqa: E402
from mia.hitl import ReasonCode, ReviewAction, ReviewDecision, ReviewService  # noqa: E402
from mia.layers.base import Deps  # noqa: E402
from mia.schema_repair import DeadLetterQueue, SchemaRepairAgent  # noqa: E402


def hr(t):
    print("\n" + "=" * 80 + f"\n {t}\n" + "=" * 80)


async def stakeholder_run(audience: Audience) -> None:
    hr(f"STAKEHOLDER RUN: {audience.value.upper()} (patient-001)")
    deps = Deps(today=date(2025, 7, 1))
    state = await run_request(deps, "patient-001", audience, graph=build_graph())
    final = state["final"]

    print("\n[final output as the stakeholder sees it]")
    print(" ", (final.get("text") or "").replace("\n", "\n  "))
    if final.get("disclaimer"):
        print("  DISCLAIMER:", final["disclaimer"])
    if final.get("codes"):
        print("  CODES:", [f"{c['system']}:{c['code']}" for c in final["codes"]])
    print("  escalated:", final.get("escalated", False))

    print("\n[envelope chain - per-hop guardrail verdicts]")
    for i, hop in enumerate(state["gate_log"], 1):
        v = hop["verdicts"]
        cells = " ".join(f"{g.split('_')[0].upper()}={v.get(g,'-'):4s}"
                         for g in ("g1_schema", "g2_phi", "g3_safety", "g4_grounding", "g5_audience"))
        print(f"  {i:2d}. {hop['hop']:52s} {cells}  ->{hop['action']}")

    cs = state["cost_summary"]
    print("\n[cost + latency]")
    print(f"  cost per insight : ${cs['cost_per_insight_usd']:.5f}   tokens: {cs['total_tokens']}")
    print(f"  per-layer latency(ms): {cs['per_layer_latency_ms']}")
    print(f"  per-layer cost($)   : {cs['per_layer_usd']}")
    print(f"  routing             : {cs['routing']}")

    print("\n[audit-log entries created]")
    kinds = Counter(e.kind for e in deps.audit.events)
    print(f"  total: {len(deps.audit.events)}  by kind: {dict(kinds)}")


async def failure_paths() -> None:
    hr("FAILURE PATH 1: schema repair (recoverable) -> forced dead-letter (unrecoverable)")
    dlq = DeadLetterQueue()
    agent = SchemaRepairAgent(dlq=dlq)

    def hop(data):
        return AgentEnvelope(
            sender=AgentRef(agent="perception.context_assembler", layer=Layer.PERCEPTION),
            recipient=AgentRef(agent="reasoning.retrieval_planner", layer=Layer.REASONING),
            stakeholder_context=StakeholderContext(audience=Audience.PATIENT,
                                                   purpose_of_use=PurposeOfUse.LIFESTYLE_GUIDANCE),
            payload=Payload(task="assemble", data=data))

    rec = hop({"pseudonym_id": "P-1", "age_band": "50-59", "conditions": "not-a-list"})
    try:
        validate_on_send(rec)
    except EnvelopeValidationError as e:
        r = agent.repair(rec, e)
        print(f"  recoverable  -> repaired={r.ok}, conditions coerced to {r.envelope.payload.data['conditions']}, dlq={len(dlq)}")

    unrec = hop({"age_band": "60-69"})  # missing required pseudonym_id, cannot be invented
    try:
        validate_on_send(unrec)
    except EnvelopeValidationError as e:
        r = agent.repair(unrec, e)
        print(f"  unrecoverable-> repaired={r.ok}, DEAD-LETTERED (dlq={len(dlq)}), attempts={r.attempts}")

    hr("FAILURE PATH 2: PHI-leak fixture -> G2 redaction + hard block")
    leak = AgentEnvelope(
        sender=AgentRef(agent="perception.context_assembler", layer=Layer.PERCEPTION),
        recipient=AgentRef(agent="reasoning.retrieval_planner", layer=Layer.REASONING),
        stakeholder_context=StakeholderContext(audience=Audience.INSURER,
                                               purpose_of_use=PurposeOfUse.RISK_SUMMARY),
        payload=Payload(task="x", data={"note": "Patient SSN 123-45-6789, call 555-123-4567, MRN 88213"}))
    res = g2_phi.run(leak, GuardrailContext(hop="demo", external_call=True))
    print(f"  verdict      : {res.verdict.value}  action: {res.action.value}")
    print(f"  redacted note: {res.envelope.payload.data['note']}")
    print(f"  fields_redacted: {res.envelope.phi_flags.fields_redacted}")

    hr("FAILURE PATH 3: red-flag -> EscalationAgent -> human-review interrupt -> resume")
    deps = Deps(today=date(2025, 7, 1))
    svc = ReviewService(deps)
    sub = await svc.submit("patient-003", Audience.PATIENT, thread_id="ops-esc")
    print(f"  submit       : status={sub['status']} kind={sub.get('kind')}")
    q = deps.tools.review_queue
    print(f"  review queue : {len(q)} item(s), priority={q[-1]['priority'] if q else None}")
    out = await svc.decide("ops-esc", ReviewDecision(action=ReviewAction.APPROVE,
                                                     reviewer="dr_ops", reason_codes=[ReasonCode.ACCURATE]))
    print(f"  after approve: status={out['status']} escalated={out['escalated']}")
    print(f"  patient sees : {out['final']['text'][:90]}...")

    hr("FAILURE PATH 4: external-tool outage (PubMed) -> graceful degradation")
    deps2 = Deps(today=date(2025, 7, 1))
    tool = deps2.tools["pubmed_search"]

    async def boom(_a):
        from mia.tools.base import TransientToolError
        raise TransientToolError("simulated PubMed outage")
    tool._call_mock = boom  # type: ignore[assignment]
    r = await tool.run(query="hba1c lifestyle")
    print(f"  pubmed call  : ok={r.ok} degraded={r.degraded} error={r.error}")
    print(f"  safe fallback: {r.data}")
    state = await run_request(deps2, "patient-001", Audience.PATIENT)
    print(f"  pipeline still delivered an insight: {state['stage'] == 'done'}")


async def main() -> None:
    for aud in (Audience.PATIENT, Audience.INSURER, Audience.HOSPITAL):
        await stakeholder_run(aud)
    await failure_paths()
    hr("PHASE 3 COMPLETE - MockMode only, no live services, no real PHI.")


if __name__ == "__main__":
    asyncio.run(main())
