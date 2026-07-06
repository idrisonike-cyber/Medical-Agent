"""LangGraph orchestration tests (spec §1, §8, §12, §16)."""
from __future__ import annotations

from datetime import date

import pytest

from mia.envelopes import Audience
from mia.graph import build_graph, run_batch, run_request
from mia.layers.base import Deps


async def test_end_to_end_three_stakeholders():
    graph = build_graph()
    for audience in (Audience.PATIENT, Audience.INSURER, Audience.HOSPITAL):
        deps = Deps(today=date(2025, 7, 1))
        state = await run_request(deps, "patient-001", audience, graph=graph)
        assert state["stage"] == "done"
        assert state["ok"] is True
        assert state["final"]["audience"] == audience.value
        # Cost + routing reported (spec §12).
        cs = state["cost_summary"]
        assert cs["cost_per_insight_usd"] >= 0
        assert cs["routing"]["perception"] == "claude-haiku-4-5"        # small model
        assert cs["routing"]["reasoning.clinical_reasoner"] == "claude-opus-4-8"  # frontier


async def test_all_five_gates_fire_in_trace():
    deps = Deps(today=date(2025, 7, 1))
    state = await run_request(deps, "patient-001", Audience.PATIENT)
    seen = set()
    for hop in state["gate_log"]:
        seen.update(hop["verdicts"].keys())
    assert {"g1_schema", "g2_phi", "g3_safety", "g4_grounding", "g5_audience"} <= seen
    # Audit log captured the full chain.
    assert any(e.kind == "decision" and e.actor == "action.delivery" for e in deps.audit.events)


async def test_injection_halts_before_delivery():
    deps = Deps(today=date(2025, 7, 1))
    state = await run_request(deps, "patient-002", Audience.PATIENT)
    assert state["stage"] == "halted"
    assert state["ok"] is False
    assert not deps.delivered           # nothing delivered


async def test_red_flag_escalates_via_graph():
    deps = Deps(today=date(2025, 7, 1))
    state = await run_request(deps, "patient-003", Audience.PATIENT)
    assert state["stage"] == "done" and state["escalated"] is True
    assert deps.tools.review_queue


async def test_batch_mode():
    deps = Deps(today=date(2025, 7, 1))
    results = await run_batch(deps, [("patient-001", Audience.PATIENT),
                                     ("patient-001", Audience.HOSPITAL)])
    assert len(results) == 2 and all(r["stage"] == "done" for r in results)
