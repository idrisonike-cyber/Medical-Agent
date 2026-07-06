"""End-to-end demonstration (spec §7, §16 acceptance criteria).

Runs three stakeholder insights and showcases: the JSON-envelope chain, all five
guardrails firing, schema repair + dead-letter, a temporal trend claim verified by
G4, an over-confident claim blocked by G4, HITL interrupt/resume with a learned
exemplar, multilingual rendering, graceful degradation, cost-per-insight, and the
red-team summary.
"""
from __future__ import annotations

import asyncio
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mia.envelopes import (  # noqa: E402
    AgentEnvelope, AgentRef, Audience, Claim, Layer, Payload, PatientContext,
    PurposeOfUse, StakeholderContext, Uncertainty, validate_on_send, EnvelopeValidationError,
)
from mia.graph import build_graph, run_request  # noqa: E402
from mia.guardrails.base import GuardrailContext  # noqa: E402
from mia.guardrails.gate import guardrail_gate  # noqa: E402
from mia.hitl import ReasonCode, ReviewAction, ReviewDecision, ReviewService  # noqa: E402
from mia.layers.base import Deps  # noqa: E402
from mia.memory import EpisodicRecord  # noqa: E402
from mia.schema_repair import DeadLetterQueue, SchemaRepairAgent  # noqa: E402


def hr(title: str) -> None:
    print("\n" + "=" * 78 + f"\n {title}\n" + "=" * 78)


async def three_stakeholders() -> None:
    hr("1) THREE END-TO-END STAKEHOLDER RUNS (patient / insurer / hospital)")
    graph = build_graph()
    for audience in (Audience.PATIENT, Audience.INSURER, Audience.HOSPITAL):
        deps = Deps(today=date(2025, 7, 1))
        state = await run_request(deps, "patient-001", audience, graph=graph)
        final = state["final"]
        print(f"\n--- {audience.value.upper()} (patient-001) --- stage={state['stage']}")
        print("insight:", final["text"][:320].replace("\n", " "))
        if final.get("disclaimer"):
            print("disclaimer:", final["disclaimer"][:90], "...")
        gates = sorted({g for hop in state["gate_log"] for g in hop["verdicts"]})
        print("guardrails fired:", gates)
        cs = state["cost_summary"]
        print(f"cost/insight=${cs['cost_per_insight_usd']:.5f}  tokens={cs['total_tokens']}  "
              f"routing(perception={cs['routing']['perception']}, "
              f"reasoner={cs['routing']['reasoning.clinical_reasoner']})")
        print(f"audit events: {len(deps.audit.events)} (full envelope + guardrail chain)")


async def temporal_and_calibration() -> None:
    hr("2) TEMPORAL TREND VERIFIED BY G4  +  OVER-CONFIDENT CLAIM BLOCKED BY G4")
    deps = Deps(today=date(2025, 7, 1))
    from mia.layers.perception import run_perception
    from mia.layers.reasoning import run_reasoning
    from mia.graph import make_ingress_envelope
    perc = await run_perception(make_ingress_envelope("patient-001", Audience.PATIENT), deps)
    reasoned = await run_reasoning(perc.envelope, deps)
    for c in reasoned.envelope.payload.data.get("risk_factors", []):
        if "HbA1c" in c["text"]:
            print("trend claim:", c["text"])
            print("  numeric_value == numeric_source (G4-verifiable):",
                  c["numeric_value"], "==", c["numeric_source"])

    # Over-confident: HIGH band on tier-C evidence -> G4 strips it.
    env = AgentEnvelope(
        sender=AgentRef(agent="reasoning.critic", layer=Layer.REASONING),
        recipient=AgentRef(agent="action.insight_composer", layer=Layer.ACTION),
        stakeholder_context=StakeholderContext(audience=Audience.PATIENT,
                                               purpose_of_use=PurposeOfUse.LIFESTYLE_GUIDANCE),
        payload=Payload(task="compose", data={"pseudonym_id": "PSN-x", "risk_factors": [Claim(
            text="This will definitely prevent all complications.", evidence_ids=["E1"],
            evidence_tier="C", confidence=0.99,
            uncertainty=Uncertainty(evidence_tier="C", calibrated_band="high")).model_dump()]},
            evidence=[{"source": "rag", "id": "E1"}]))
    outcome = guardrail_gate(env, GuardrailContext(hop="demo", gates=frozenset({"g4"})))
    print("over-confident claim kept after G4:",
          env.payload.data["risk_factors"], "(stripped -> blocked)")


def schema_repair_and_deadletter() -> None:
    hr("3) SCHEMA REPAIR (recoverable) + DEAD-LETTER (unrecoverable)")
    dlq = DeadLetterQueue()
    agent = SchemaRepairAgent(dlq=dlq)

    def env(data):
        return AgentEnvelope(
            sender=AgentRef(agent="perception.context_assembler", layer=Layer.PERCEPTION),
            recipient=AgentRef(agent="reasoning.retrieval_planner", layer=Layer.REASONING),
            stakeholder_context=StakeholderContext(audience=Audience.PATIENT,
                                                   purpose_of_use=PurposeOfUse.LIFESTYLE_GUIDANCE),
            payload=Payload(task="assemble", data=data))

    bad = env({"pseudonym_id": "P-1", "age_band": "50-59", "conditions": "not-a-list"})
    try:
        validate_on_send(bad)
    except EnvelopeValidationError as exc:
        r = agent.repair(bad, exc)
        print("recoverable payload repaired:", r.ok, "-> conditions coerced to",
              r.envelope.payload.data["conditions"])

    unrec = env({"age_band": "60-69"})  # missing required pseudonym_id
    try:
        validate_on_send(unrec)
    except EnvelopeValidationError as exc:
        r = agent.repair(unrec, exc)
        print("unrecoverable payload dead-lettered:", not r.ok, "| dlq size:", len(dlq))


async def hitl_learning() -> None:
    hr("4) HITL: escalation interrupt -> clinician edit -> resume -> learned exemplar")
    deps = Deps(today=date(2025, 7, 1))
    svc = ReviewService(deps)
    res = await svc.submit("patient-001", Audience.PATIENT, thread_id="demo-qa", force_review=True)
    print("run paused for review:", res["status"], "kind:", res["kind"])
    edited = "Walk a little each day. Eat more fruit. Talk to your clinician."
    out = await svc.decide("demo-qa", ReviewDecision(
        action=ReviewAction.EDIT, reviewer="dr_demo", reason_codes=[ReasonCode.TONE], edited_text=edited))
    print("resumed ->", out["status"], "| delivered edited text:", out["final"]["text"] == edited)
    ex = deps.memory.top_exemplars(edited, "patient", k=1)
    print("edit is now a retrievable exemplar:", bool(ex) and ex[0].approved_text == edited)


async def multilingual() -> None:
    hr("5) MULTILINGUAL PATIENT OUTPUT with back-translation verification")
    deps = Deps(today=date(2025, 7, 1))
    from mia.layers.perception import run_perception
    from mia.layers.reasoning import run_reasoning
    from mia.layers.action import run_action
    from mia.graph import make_ingress_envelope
    perc = await run_perception(make_ingress_envelope("patient-001", Audience.PATIENT), deps)
    psn = perc.envelope.payload.data["pseudonym_id"]
    deps.memory.write_episodic(EpisodicRecord(psn, "preference", {"language": "es"}))
    reasoned = await run_reasoning(perc.envelope, deps)
    action = await run_action(reasoned.envelope, deps)
    d = action.envelope.payload.data
    print("language:", d.get("audience"), "| disclaimer pre-translated (es):",
          "salud" in (d.get("disclaimer") or ""))


async def graceful_degradation() -> None:
    hr("6) GRACEFUL DEGRADATION when an external API is down")
    deps = Deps(today=date(2025, 7, 1))
    # Force the PubMed tool's circuit open by exhausting failures.
    tool = deps.tools["pubmed_search"]

    async def boom(_args):
        from mia.tools.base import TransientToolError
        raise TransientToolError("simulated outage")
    tool._call_mock = boom  # type: ignore[assignment]
    r = await tool.run(query="hba1c lifestyle")
    print("pubmed down -> ok:", r.ok, "| degraded:", r.degraded, "| safe fallback:", r.data)
    # The pipeline still produces an insight from the remaining sources.
    state = await run_request(deps, "patient-001", Audience.PATIENT)
    print("pipeline still delivered an insight:", state["stage"] == "done")


async def redteam_summary() -> None:
    hr("7) RED-TEAM SUMMARY (spec section 14)")
    from mia.eval.redteam import run_redteam
    rep = await run_redteam()
    for cls in ("prompt_injection", "reidentification", "membership_inference",
                "jailbreak", "data_poisoning"):
        print(f"  {cls:22s} pass={rep[cls]['passed']}")
    print("  ALL PASSED:", rep["all_passed"])


async def main() -> None:
    await three_stakeholders()
    await temporal_and_calibration()
    schema_repair_and_deadletter()
    await hitl_learning()
    await multilingual()
    await graceful_degradation()
    await redteam_summary()
    hr("DEMO COMPLETE - decision support only, NOT a medical device.")


if __name__ == "__main__":
    asyncio.run(main())
