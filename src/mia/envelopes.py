"""AgentEnvelope — the validated JSON contract passed between every agent.

Spec §2. Rules implemented here:
  * One Pydantic model (`AgentEnvelope`) wraps EVERY inter-agent message.
  * `payload.data` has a per-hop sub-schema, registered by (sender, recipient).
  * Validation runs on SEND and on RECEIVE (double validation).
  * A validation failure is repairable (SchemaRepairAgent, <=2 attempts) and then
    dead-lettered — see `schema_repair.py`.

This module deliberately depends only on pydantic + stdlib so the contract layer
runs and is testable with zero heavy installs.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator


# --------------------------------------------------------------------------- #
# Enums / controlled vocabularies
# --------------------------------------------------------------------------- #
class Audience(str, Enum):
    PATIENT = "patient"
    INSURER = "insurer"
    HOSPITAL = "hospital"


class Layer(str, Enum):
    PERCEPTION = "perception"
    REASONING = "reasoning"
    ACTION = "action"
    MEMORY = "memory"
    ORCHESTRATOR = "orchestrator"


class PurposeOfUse(str, Enum):
    LIFESTYLE_GUIDANCE = "lifestyle_guidance"
    RISK_SUMMARY = "risk_summary"
    CLINICAL_SUPPORT = "clinical_support"


class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    PENDING = "pending"


# --------------------------------------------------------------------------- #
# Envelope sub-models
# --------------------------------------------------------------------------- #
class AgentRef(BaseModel):
    agent: str = Field(..., min_length=1, description="e.g. 'perception.normalizer'")
    layer: Layer


class StakeholderContext(BaseModel):
    audience: Audience
    purpose_of_use: PurposeOfUse
    consent_scope: list[str] = Field(default_factory=list)
    jurisdiction: str = "US-HIPAA"


class Evidence(BaseModel):
    source: str = Field(..., description="pubmed|umls|internal_db|rag|openfda|rxnorm|...")
    id: str
    snippet_ref: Optional[str] = None


class Payload(BaseModel):
    task: str
    # `data` is task-specific; the concrete sub-schema is validated against the
    # SCHEMA_REGISTRY entry for (sender, recipient). Kept as dict here so a single
    # envelope model covers every hop.
    data: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    evidence: list[Evidence] = Field(default_factory=list)


class PhiFlags(BaseModel):
    contains_phi: bool = True
    deidentified: bool = False
    fields_redacted: list[str] = Field(default_factory=list)


class GuardrailStatus(BaseModel):
    g1_schema: Verdict = Verdict.PENDING
    g2_phi: Verdict = Verdict.PENDING
    g3_safety: Verdict = Verdict.PENDING
    g4_grounding: Verdict = Verdict.PENDING
    g5_audience: Verdict = Verdict.PENDING


class EnvelopeError(BaseModel):
    stage: str
    code: str
    message: str
    at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# --------------------------------------------------------------------------- #
# The envelope
# --------------------------------------------------------------------------- #
class AgentEnvelope(BaseModel):
    envelope_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    trace_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    parent_envelope_id: Optional[uuid.UUID] = None
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    schema_version: str = "1.0.0"

    sender: AgentRef
    recipient: AgentRef
    stakeholder_context: StakeholderContext
    payload: Payload
    phi_flags: PhiFlags = Field(default_factory=PhiFlags)
    guardrail_status: GuardrailStatus = Field(default_factory=GuardrailStatus)
    errors: list[EnvelopeError] = Field(default_factory=list)

    # Forbid unexpected top-level keys — a malformed producer is caught by G1.
    model_config = {"extra": "forbid"}

    @field_validator("schema_version")
    @classmethod
    def _known_schema(cls, v: str) -> str:
        if v != "1.0.0":
            raise ValueError(f"unsupported schema_version {v!r}")
        return v

    # -- convenience for the next hop -------------------------------------- #
    def next_hop(
        self,
        sender: AgentRef,
        recipient: AgentRef,
        *,
        task: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> "AgentEnvelope":
        """Create a child envelope for the next agent, preserving the trace."""
        return AgentEnvelope(
            trace_id=self.trace_id,
            parent_envelope_id=self.envelope_id,
            sender=sender,
            recipient=recipient,
            stakeholder_context=self.stakeholder_context,
            payload=Payload(
                task=task or self.payload.task,
                data=data if data is not None else dict(self.payload.data),
                confidence=self.payload.confidence,
                evidence=list(self.payload.evidence),
            ),
            phi_flags=self.phi_flags.model_copy(deep=True),
        )


# --------------------------------------------------------------------------- #
# Per-hop payload.data sub-schemas (spec §2, §3)
# --------------------------------------------------------------------------- #
class LabValue(BaseModel):
    code: str                       # LOINC when available
    name: str
    value: float
    unit: str
    reference_low: Optional[float] = None
    reference_high: Optional[float] = None
    trend: Optional[str] = None     # "rising" | "falling" | "stable"


class CodedEntity(BaseModel):
    text: str
    system: str                     # SNOMED | ICD-10 | RxNorm | LOINC | UMLS
    code: str
    confidence: float = Field(1.0, ge=0.0, le=1.0)


class NormalizedRecord(BaseModel):
    """Perception.normalizer -> perception.deidentifier -> context_assembler.

    ``patient_ref`` holds the real reference before de-identification and the
    pseudonym after. ``demographics`` and ``observations`` carry the data the
    temporal builder needs; the de-identifier date-shifts observations and bands
    the age so intervals survive without exposing raw PHI (spec §3.3, §11).
    """
    patient_ref: str
    conditions: list[CodedEntity] = Field(default_factory=list)
    medications: list[CodedEntity] = Field(default_factory=list)
    labs: list[LabValue] = Field(default_factory=list)
    free_text: Optional[str] = None
    demographics: dict[str, Any] = Field(default_factory=dict)
    observations: list[dict[str, Any]] = Field(default_factory=list)


class PatientContext(BaseModel):
    """Perception.context_assembler -> reasoning."""
    pseudonym_id: str
    age_band: str                   # e.g. "45-54" (no exact DOB — de-identified)
    sex: Optional[str] = None
    conditions: list[CodedEntity] = Field(default_factory=list)
    medications: list[CodedEntity] = Field(default_factory=list)
    labs: list[LabValue] = Field(default_factory=list)
    lifestyle: dict[str, Any] = Field(default_factory=dict)
    claims_history: list[dict[str, Any]] = Field(default_factory=list)  # only when audience=insurer
    trajectories: list[dict[str, Any]] = Field(default_factory=list)    # temporal summaries (spec §11)


class Uncertainty(BaseModel):
    """Structured uncertainty (spec §10) — replaces a bare confidence float.

    ``calibrated_band`` is capped by ``evidence_tier`` (A->high, B->moderate,
    C->low); G4 blocks any claim whose band exceeds what its tier permits.
    """
    evidence_tier: str = "C"                 # GRADE-like A/B/C
    model_confidence: float = Field(0.5, ge=0.0, le=1.0)
    data_completeness: float = Field(1.0, ge=0.0, le=1.0)
    calibrated_band: str = "moderate"        # high | moderate | low


class Claim(BaseModel):
    """A single assertion the system may surface, with its evidence linkage."""
    text: str
    evidence_ids: list[str] = Field(default_factory=list)   # ids into Payload.evidence
    evidence_tier: str = "C"        # GRADE-like A/B/C
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    numeric_value: Optional[float] = None   # for G4 numeric consistency check
    numeric_source: Optional[float] = None
    uncertainty: Optional[Uncertainty] = None


class RiskAssessment(BaseModel):
    """Reasoning -> action."""
    pseudonym_id: str
    risk_factors: list[Claim] = Field(default_factory=list)
    drug_interactions: list[Claim] = Field(default_factory=list)
    lifestyle_levers: list[Claim] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)   # triggers escalation


class InsightDraft(BaseModel):
    """Action.composer internal draft (pre-final guardrails)."""
    audience: Audience
    text: str
    claims: list[Claim] = Field(default_factory=list)
    disclaimer: Optional[str] = None


class FinalInsight(BaseModel):
    """Egress artefact."""
    audience: Audience
    text: str
    disclaimer: Optional[str] = None
    citations: list[Evidence] = Field(default_factory=list)
    codes: list[CodedEntity] = Field(default_factory=list)   # hospital coding completeness
    reading_grade: Optional[float] = None
    escalated: bool = False


# --------------------------------------------------------------------------- #
# Schema registry: (sender_agent, recipient_agent) -> data model
# --------------------------------------------------------------------------- #
SCHEMA_REGISTRY: dict[tuple[str, str], type[BaseModel]] = {}


def register_hop(sender: str, recipient: str, model: type[BaseModel]) -> None:
    SCHEMA_REGISTRY[(sender, recipient)] = model


# Canonical hops (agents named per spec §3).
register_hop("perception.normalizer", "perception.deidentifier", NormalizedRecord)
register_hop("perception.deidentifier", "perception.context_assembler", NormalizedRecord)
register_hop("perception.context_assembler", "reasoning.retrieval_planner", PatientContext)
register_hop("reasoning.clinical_reasoner", "reasoning.critic", RiskAssessment)
register_hop("reasoning.critic", "action.insight_composer", RiskAssessment)
register_hop("action.insight_composer", "action.delivery", InsightDraft)
register_hop("action.delivery", "egress", FinalInsight)


def data_schema_for(sender: str, recipient: str) -> Optional[type[BaseModel]]:
    return SCHEMA_REGISTRY.get((sender, recipient))


# --------------------------------------------------------------------------- #
# Double validation (send + receive)
# --------------------------------------------------------------------------- #
class EnvelopeValidationError(Exception):
    """Raised when an envelope or its hop-payload fails validation."""

    def __init__(self, message: str, *, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or [message]


def _validate_payload_data(env: AgentEnvelope) -> None:
    """Validate payload.data against the registered sub-schema for this hop, if any."""
    model = data_schema_for(env.sender.agent, env.recipient.agent)
    if model is None:
        return  # no registered contract for this hop -> envelope-level validation only
    try:
        model.model_validate(env.payload.data)
    except ValidationError as exc:
        raise EnvelopeValidationError(
            f"payload.data invalid for hop {env.sender.agent}->{env.recipient.agent}",
            errors=[e["msg"] for e in exc.errors()],
        ) from exc


def validate_envelope(env: AgentEnvelope) -> AgentEnvelope:
    """Full validation: re-parse the envelope model + validate the hop payload.

    Re-parsing (not just trusting the instance) catches objects mutated into an
    invalid state after construction.
    """
    try:
        env = AgentEnvelope.model_validate(env.model_dump(mode="python"))
    except ValidationError as exc:
        raise EnvelopeValidationError(
            "envelope failed schema validation",
            errors=[f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()],
        ) from exc
    _validate_payload_data(env)
    return env


def validate_on_send(env: AgentEnvelope) -> AgentEnvelope:
    """Producer-side validation (spec §2: validate on send)."""
    return validate_envelope(env)


def validate_on_receive(env: AgentEnvelope) -> AgentEnvelope:
    """Consumer-side validation (spec §2: validate on receive) — the double check."""
    return validate_envelope(env)
