"""LangGraph assembly: supervisor + Perception -> Reasoning -> Action (spec §1, §8).

A ``StateGraph`` over ``GraphState`` with:
  * a Supervisor node that routes by stakeholder + records the model-routing plan,
  * one node per cognitive layer wrapping the async subgraph runners,
  * conditional edges implementing halt / escalation / bounce policies,
  * checkpointing (InMemorySaver by default, SqliteSaver for persistence/HITL) so
    every run is resumable and auditable,
  * per-layer cost + latency metering (spec §12).

Live services are passed at runtime via ``config["configurable"]["deps"]`` so the
checkpointed state stays JSON-serialisable.
"""
from __future__ import annotations

import time
import uuid
from datetime import date
from typing import Any, Optional

import hashlib

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .envelopes import (
    AgentEnvelope,
    AgentRef,
    Audience,
    Layer,
    Payload,
    PurposeOfUse,
    StakeholderContext,
)
from .layers.action import run_action, run_compose, run_deliver
from .layers.base import Deps
from .layers.perception import run_perception
from .layers.reasoning import run_reasoning
from .routing import CostMeter, ROUTING_POLICY, TIER_MODEL, model_for
from .state import GraphState

_PURPOSE_FOR = {
    Audience.PATIENT: PurposeOfUse.LIFESTYLE_GUIDANCE,
    Audience.INSURER: PurposeOfUse.RISK_SUMMARY,
    Audience.HOSPITAL: PurposeOfUse.CLINICAL_SUPPORT,
}


def _deps(config: dict[str, Any]) -> Deps:
    return config["configurable"]["deps"]


def _meter(config: dict[str, Any]) -> CostMeter:
    return config["configurable"].setdefault("cost_meter", CostMeter())


def _gate_log(outcomes) -> list[dict[str, Any]]:
    return [{"hop": o.envelope.sender.agent + "->" + o.envelope.recipient.agent,
             "accepted": o.accepted, "action": o.action.value,
             "verdicts": {r.status_field: r.verdict.value for r in o.results}}
            for o in outcomes]


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #
async def supervisor_node(state: GraphState, config) -> dict[str, Any]:
    env = AgentEnvelope.model_validate(state["envelope"])
    sc = env.stakeholder_context
    routing = {"perception": TIER_MODEL[model_for("perception")],
               "reasoning.clinical_reasoner": TIER_MODEL[model_for("reasoning.clinical_reasoner")],
               "reasoning.critic": TIER_MODEL[model_for("reasoning.critic")],
               "action": TIER_MODEL[model_for("action")],
               "guardrail": TIER_MODEL[model_for("guardrail")]}
    _deps(config).audit.write(trace_id=env.trace_id, kind="transition", actor="supervisor",
                              verdict="route", detail={"audience": sc.audience.value})
    return {"audience": sc.audience.value, "purpose": sc.purpose_of_use.value,
            "stage": "perception", "routing": routing, "reasoning_retries": 0,
            "cost": {}, "tokens": {}, "latency_ms": {}, "gate_log": []}


async def perception_node(state: GraphState, config) -> dict[str, Any]:
    deps, meter = _deps(config), _meter(config)
    env = AgentEnvelope.model_validate(state["envelope"])
    t0 = time.perf_counter()
    res = await run_perception(env, deps)
    dt = (time.perf_counter() - t0) * 1000
    meter.record("perception", len(str(res.envelope.payload.data)), model_for("perception"), dt)
    return {"envelope": res.envelope.model_dump(mode="json"), "ok": res.ok,
            "stage": "reasoning" if res.ok else "halted",
            "halted_at": res.halted_at, "action": res.action.value if res.action else None,
            "gate_log": state.get("gate_log", []) + _gate_log(res.gate_outcomes),
            **_meter_state(meter)}


async def reasoning_node(state: GraphState, config) -> dict[str, Any]:
    deps, meter = _deps(config), _meter(config)
    env = AgentEnvelope.model_validate(state["envelope"])
    t0 = time.perf_counter()
    res = await run_reasoning(env, deps)
    dt = (time.perf_counter() - t0) * 1000
    meter.record("reasoning", len(str(res.envelope.payload.data)),
                 model_for("reasoning.clinical_reasoner"), dt)
    action = res.action.value if res.action else None
    return {"envelope": res.envelope.model_dump(mode="json"), "ok": res.ok,
            "stage": "action" if res.ok else "halted", "halted_at": res.halted_at,
            "action": action, "gate_log": state.get("gate_log", []) + _gate_log(res.gate_outcomes),
            **_meter_state(meter)}


async def action_node(state: GraphState, config) -> dict[str, Any]:
    deps, meter = _deps(config), _meter(config)
    env = AgentEnvelope.model_validate(state["envelope"])
    t0 = time.perf_counter()
    res = await run_action(env, deps)
    dt = (time.perf_counter() - t0) * 1000
    meter.record("action", len(str(res.envelope.payload.data)), model_for("action"), dt)
    return {"envelope": res.envelope.model_dump(mode="json"), "ok": res.ok,
            "escalated": res.escalated, "stage": "done" if res.ok else "halted",
            "final": res.envelope.payload.data, "action": res.action.value if res.action else None,
            "gate_log": state.get("gate_log", []) + _gate_log(res.gate_outcomes),
            **_meter_state(meter)}


def _meter_state(meter: CostMeter) -> dict[str, Any]:
    return {"cost": dict(meter.usd), "tokens": dict(meter.tokens), "latency_ms": dict(meter.latency_ms)}


# --------------------------------------------------------------------------- #
# HITL nodes (spec §9): compose -> review(interrupt) -> deliver
# --------------------------------------------------------------------------- #
def _should_review(config, deps: Deps, thread_id: str, is_escalation: bool) -> tuple[bool, str]:
    if is_escalation:
        return True, "escalation"
    if config["configurable"].get("force_review"):
        return True, "qa_sample"
    rate = float(deps.settings.section("hitl.qa_sample_rate", 0.05))
    bucket = int(hashlib.md5(thread_id.encode()).hexdigest(), 16) % 10000
    return (bucket < rate * 10000), ("qa_sample" if bucket < rate * 10000 else "")


async def compose_node(state: GraphState, config) -> dict[str, Any]:
    deps, meter = _deps(config), _meter(config)
    env = AgentEnvelope.model_validate(state["envelope"])
    t0 = time.perf_counter()
    res = await run_compose(env, deps)
    meter.record("action", len(str(res.envelope.payload.data)), model_for("action"),
                 (time.perf_counter() - t0) * 1000)
    return {"envelope": res.envelope.model_dump(mode="json"), "ok": res.ok,
            "escalated": res.escalated, "stage": "review" if res.ok else "halted",
            "action": res.action.value if res.action else None,
            "gate_log": state.get("gate_log", []) + _gate_log(res.gate_outcomes),
            **_meter_state(meter)}


async def review_node(state: GraphState, config) -> dict[str, Any]:
    """Pause for clinician review at escalations + a QA sample (LangGraph interrupt)."""
    deps = _deps(config)
    env = AgentEnvelope.model_validate(state["envelope"])
    thread_id = config["configurable"].get("thread_id", str(env.trace_id))
    red_flags = env.payload.data.get("_red_flags") or []
    is_escalation = bool(red_flags) or bool(state.get("escalated"))
    review, kind = _should_review(config, deps, thread_id, is_escalation)
    if not review:
        return {"stage": "deliver"}

    # interrupt() pauses the run here; the review API resumes with a decision dict.
    decision = interrupt({
        "type": kind, "trace_id": str(env.trace_id), "thread_id": thread_id,
        "audience": state.get("audience"), "red_flags": red_flags,
        "draft_text": env.payload.data.get("text", ""),
        "claim_citations": env.payload.data.get("_claim_citations", []),
        "evidence": [e.model_dump(mode="json") for e in env.payload.evidence],
        "gate_log": state.get("gate_log", []),
    })

    from .hitl.review import apply_learning
    pseudonym = env.payload.data.get("pseudonym_id") or state.get("final", {}).get("pseudonym_id", "unknown")
    apply_learning(deps, env.payload.data, state.get("audience", ""), decision,
                   str(env.trace_id), pseudonym)

    if decision.get("action") == "reject":
        return {"stage": "halted", "ok": False, "action": "reviewer_reject",
                "final": {"audience": state.get("audience"), "text": "Insight withheld pending "
                          "clinician review.", "escalated": True, "reviewer_rejected": True}}
    if decision.get("action") == "edit" and decision.get("edited_text"):
        env.payload.data["_reviewer_edit"] = decision["edited_text"]
        env.payload.data["text"] = decision["edited_text"]
        return {"envelope": env.model_dump(mode="json"), "stage": "deliver"}
    return {"stage": "deliver"}


async def deliver_node(state: GraphState, config) -> dict[str, Any]:
    deps, meter = _deps(config), _meter(config)
    env = AgentEnvelope.model_validate(state["envelope"])
    res = await run_deliver(env, deps)
    return {"envelope": res.envelope.model_dump(mode="json"), "ok": res.ok,
            "escalated": res.escalated or state.get("escalated", False),
            "stage": "done" if res.ok else "halted", "final": res.envelope.payload.data,
            "action": res.action.value if res.action else None,
            "gate_log": state.get("gate_log", []) + _gate_log(res.gate_outcomes),
            **_meter_state(meter)}


def _after_review(state: GraphState) -> str:
    return "deliver" if state.get("stage") == "deliver" else END


# --------------------------------------------------------------------------- #
# Conditional routing
# --------------------------------------------------------------------------- #
def _after_perception(state: GraphState) -> str:
    return "reasoning" if state.get("ok") else END


def _after_reasoning(state: GraphState) -> str:
    return "action" if state.get("ok") else END


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def build_graph(checkpointer=None, *, with_review: bool = False):
    """Compile the orchestration graph. Pass a SqliteSaver for persistence/HITL;
    defaults to an in-memory checkpointer (still resumable within a process).

    ``with_review=True`` splits Action into compose -> review(interrupt) -> deliver
    so clinician review can pause + resume the run (spec §9)."""
    g = StateGraph(GraphState)
    g.add_node("supervisor", supervisor_node)
    g.add_node("perception", perception_node)
    g.add_node("reasoning", reasoning_node)

    g.add_edge(START, "supervisor")
    g.add_edge("supervisor", "perception")
    g.add_conditional_edges("perception", _after_perception, {"reasoning": "reasoning", END: END})

    if with_review:
        g.add_node("compose", compose_node)
        g.add_node("review", review_node)
        g.add_node("deliver", deliver_node)
        g.add_conditional_edges("reasoning", _after_reasoning, {"action": "compose", END: END})
        g.add_conditional_edges("compose", lambda s: "review" if s.get("ok") else END,
                                {"review": "review", END: END})
        g.add_conditional_edges("review", _after_review, {"deliver": "deliver", END: END})
        g.add_edge("deliver", END)
    else:
        g.add_node("action", action_node)
        g.add_conditional_edges("reasoning", _after_reasoning, {"action": "action", END: END})
        g.add_edge("action", END)

    return g.compile(checkpointer=checkpointer or InMemorySaver())


def sqlite_checkpointer(path: str = ":memory:"):
    """Create a SqliteSaver (context-manager) for persistent, resumable runs."""
    from langgraph.checkpoint.sqlite import SqliteSaver
    return SqliteSaver.from_conn_string(path)


# --------------------------------------------------------------------------- #
# High-level request API
# --------------------------------------------------------------------------- #
def make_ingress_envelope(patient_ref: str, audience: Audience,
                          consent_scope: Optional[list[str]] = None,
                          jurisdiction: str = "US-HIPAA") -> AgentEnvelope:
    return AgentEnvelope(
        sender=AgentRef(agent="ingress", layer=Layer.ORCHESTRATOR),
        recipient=AgentRef(agent="perception.ingest", layer=Layer.PERCEPTION),
        stakeholder_context=StakeholderContext(
            audience=audience, purpose_of_use=_PURPOSE_FOR[audience],
            consent_scope=consent_scope or ["care", "education"], jurisdiction=jurisdiction),
        payload=Payload(task="ingest", data={"patient_ref": patient_ref}),
    )


async def run_request(
    deps: Deps, patient_ref: str, audience: Audience,
    *, graph=None, thread_id: Optional[str] = None,
) -> dict[str, Any]:
    """Single-request invocation. Returns the final GraphState plus a cost summary."""
    graph = graph or build_graph()
    meter = CostMeter()
    env = make_ingress_envelope(patient_ref, audience)
    config = {"configurable": {"deps": deps, "cost_meter": meter,
                               "thread_id": thread_id or str(uuid.uuid4())}}
    result = await graph.ainvoke({"envelope": env.model_dump(mode="json")}, config)
    result["cost_summary"] = meter.summary()
    return result


async def run_batch(deps: Deps, requests: list[tuple[str, Audience]], *, graph=None) -> list[dict[str, Any]]:
    """Batch mode (spec §1). Each request gets an isolated thread + fresh deps view."""
    graph = graph or build_graph()
    out = []
    for patient_ref, audience in requests:
        out.append(await run_request(deps, patient_ref, audience, graph=graph))
    return out
