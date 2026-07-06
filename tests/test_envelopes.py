"""Envelope contract tests: round-trip, double validation, registry, repair, dead-letter."""
from __future__ import annotations

import json

import pytest
from conftest import make_envelope

from mia.envelopes import (
    AgentEnvelope,
    AgentRef,
    Audience,
    Evidence,
    Layer,
    Payload,
    PurposeOfUse,
    StakeholderContext,
    Verdict,
    EnvelopeValidationError,
    data_schema_for,
    validate_on_receive,
    validate_on_send,
)
from mia.schema_repair import DeadLetterQueue, SchemaRepairAgent


def _registered_env(data: dict) -> AgentEnvelope:
    """A hop that HAS a registered payload schema (context_assembler -> retrieval_planner => PatientContext)."""
    return AgentEnvelope(
        sender=AgentRef(agent="perception.context_assembler", layer=Layer.PERCEPTION),
        recipient=AgentRef(agent="reasoning.retrieval_planner", layer=Layer.REASONING),
        stakeholder_context=StakeholderContext(
            audience=Audience.PATIENT, purpose_of_use=PurposeOfUse.LIFESTYLE_GUIDANCE
        ),
        payload=Payload(task="assemble", data=data),
    )


def test_envelope_json_round_trip():
    env = make_envelope(data={"text": "hello"})
    blob = env.model_dump_json()
    restored = AgentEnvelope.model_validate_json(blob)
    assert restored.trace_id == env.trace_id
    assert restored.payload.data["text"] == "hello"
    # Whole thing is JSON-serialisable (real inter-agent transport).
    json.loads(blob)


def test_double_validation_send_and_receive():
    env = make_envelope(data={"text": "ok"})
    sent = validate_on_send(env)
    received = validate_on_receive(sent)
    assert received.envelope_id == env.envelope_id


def test_extra_top_level_key_rejected():
    env = make_envelope()
    raw = env.model_dump(mode="json")
    raw["surprise"] = "not allowed"
    with pytest.raises(Exception):
        AgentEnvelope.model_validate(raw)


def test_bad_schema_version_rejected():
    env = make_envelope()
    raw = env.model_dump(mode="json")
    raw["schema_version"] = "9.9.9"
    with pytest.raises(Exception):
        AgentEnvelope.model_validate(raw)


def test_registered_hop_payload_validation_passes():
    valid = {"pseudonym_id": "P-001", "age_band": "45-54"}
    assert data_schema_for("perception.context_assembler", "reasoning.retrieval_planner") is not None
    env = _registered_env(valid)
    validate_on_send(env)  # should not raise


def test_registered_hop_payload_validation_fails_on_missing_required():
    env = _registered_env({"age_band": "45-54"})  # missing required pseudonym_id
    with pytest.raises(EnvelopeValidationError):
        validate_on_send(env)


def test_schema_repair_success_fills_defaults():
    # pseudonym_id present but a bunch of optional/list fields absent + junk key.
    env = _registered_env({"pseudonym_id": "P-002", "age_band": "30-39", "junk": "drop me"})
    # Junk key alone is fine (model ignores extras by default), so force a real failure:
    env.payload.data.pop("age_band")  # remove required field
    with pytest.raises(EnvelopeValidationError):
        validate_on_send(env)

    # Repair can't invent age_band -> should dead-letter (no fabrication of clinical data).
    agent = SchemaRepairAgent(dlq=DeadLetterQueue())
    try:
        validate_on_send(env)
    except EnvelopeValidationError as exc:
        result = agent.repair(env, exc)
    assert result.ok is False
    assert result.dead_letter is not None
    assert env.guardrail_status.g1_schema == Verdict.FAIL


def test_schema_repair_coerces_recoverable_payload():
    # Required field present; only extra junk + missing OPTIONAL lists. Repair should succeed.
    env = _registered_env({"pseudonym_id": "P-003", "age_band": "50-59", "junk": "x"})
    # Make payload technically invalid: conditions given as wrong type.
    env.payload.data["conditions"] = "not-a-list"
    with pytest.raises(EnvelopeValidationError):
        validate_on_send(env)

    agent = SchemaRepairAgent()
    try:
        validate_on_send(env)
    except EnvelopeValidationError as exc:
        result = agent.repair(env, exc)
    assert result.ok is True
    assert result.envelope.guardrail_status.g1_schema == Verdict.PASS
    # conditions coerced to the schema default (empty list), no fabrication.
    assert result.envelope.payload.data["conditions"] == []


def test_dead_letter_after_max_attempts():
    dlq = DeadLetterQueue()
    agent = SchemaRepairAgent(dlq=dlq, max_attempts=2)
    env = _registered_env({"age_band": "60-69"})  # missing pseudonym_id (unrecoverable)
    try:
        validate_on_send(env)
    except EnvelopeValidationError as exc:
        result = agent.repair(env, exc)
    assert not result.ok
    assert len(dlq) == 1
    assert result.attempts <= 2


def test_next_hop_preserves_trace_and_sets_parent():
    parent = make_envelope(data={"text": "a"})
    child = parent.next_hop(
        AgentRef(agent="reasoning.critic", layer=Layer.REASONING),
        AgentRef(agent="action.insight_composer", layer=Layer.ACTION),
        task="compose",
    )
    assert child.trace_id == parent.trace_id
    assert child.parent_envelope_id == parent.envelope_id


def test_evidence_and_confidence_bounds():
    with pytest.raises(Exception):
        Payload(task="t", confidence=1.5)  # out of [0,1]
    ev = Evidence(source="pubmed", id="PMID:123", snippet_ref="p2")
    assert ev.source == "pubmed"
