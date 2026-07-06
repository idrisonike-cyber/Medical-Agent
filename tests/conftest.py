"""Shared test fixtures + a builder for valid envelopes."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

# Make `mia` importable without an editable install (src layout).
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mia.audit import AuditLog  # noqa: E402
from mia.config import get_settings  # noqa: E402
from mia.envelopes import (  # noqa: E402
    AgentEnvelope,
    AgentRef,
    Audience,
    Layer,
    Payload,
    PurposeOfUse,
    StakeholderContext,
)
from mia.guardrails.base import GuardrailContext  # noqa: E402


_PURPOSE_FOR = {
    Audience.PATIENT: PurposeOfUse.LIFESTYLE_GUIDANCE,
    Audience.INSURER: PurposeOfUse.RISK_SUMMARY,
    Audience.HOSPITAL: PurposeOfUse.CLINICAL_SUPPORT,
}


def make_envelope(
    *,
    sender: str = "test.producer",
    sender_layer: Layer = Layer.PERCEPTION,
    recipient: str = "test.consumer",
    recipient_layer: Layer = Layer.REASONING,
    audience: Audience = Audience.PATIENT,
    purpose: PurposeOfUse | None = None,
    data: dict[str, Any] | None = None,
    task: str = "unit-test",
    deidentified: bool = False,
    evidence: list[dict[str, Any]] | None = None,
) -> AgentEnvelope:
    """Build a schema-valid envelope. Defaults use an UNREGISTERED hop so payload
    data is free-form (envelope-level validation only) — handy for guardrail tests."""
    return AgentEnvelope(
        sender=AgentRef(agent=sender, layer=sender_layer),
        recipient=AgentRef(agent=recipient, layer=recipient_layer),
        stakeholder_context=StakeholderContext(
            audience=audience,
            purpose_of_use=purpose or _PURPOSE_FOR[audience],
            consent_scope=["care", "education"],
            jurisdiction="US-HIPAA",
        ),
        payload=Payload(task=task, data=data or {}, evidence=evidence or []),
    ).model_copy(update={"phi_flags": _phi(deidentified)})


def _phi(deidentified: bool):
    from mia.envelopes import PhiFlags

    return PhiFlags(contains_phi=not deidentified, deidentified=deidentified)


@pytest.fixture
def ctx() -> GuardrailContext:
    return GuardrailContext(hop="test.producer->test.consumer", settings=get_settings(), audit=AuditLog())


@pytest.fixture
def env_factory():
    return make_envelope
