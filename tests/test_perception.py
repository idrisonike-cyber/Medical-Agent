"""Perception layer + temporal trajectory tests (spec §3.1, §11, §14)."""
from __future__ import annotations

from datetime import date

import pytest

from mia.envelopes import (
    AgentEnvelope,
    AgentRef,
    Audience,
    Layer,
    NormalizedRecord,
    Payload,
    PatientContext,
    PurposeOfUse,
    StakeholderContext,
)
from mia.guardrails.base import GateAction
from mia.layers.base import Deps
from mia.layers.perception import run_perception
from mia.temporal import build_trajectory, extract_trajectories


def _ingress(patient_ref: str, audience: Audience) -> AgentEnvelope:
    purpose = {
        Audience.PATIENT: PurposeOfUse.LIFESTYLE_GUIDANCE,
        Audience.INSURER: PurposeOfUse.RISK_SUMMARY,
        Audience.HOSPITAL: PurposeOfUse.CLINICAL_SUPPORT,
    }[audience]
    return AgentEnvelope(
        sender=AgentRef(agent="ingress", layer=Layer.ORCHESTRATOR),
        recipient=AgentRef(agent="perception.ingest", layer=Layer.PERCEPTION),
        stakeholder_context=StakeholderContext(
            audience=audience, purpose_of_use=purpose, consent_scope=["care"]),
        payload=Payload(task="ingest", data={"patient_ref": patient_ref}),
    )


# --------------------------------------------------------------------------- #
# Temporal
# --------------------------------------------------------------------------- #
def test_trajectory_detects_rising_trend():
    traj = build_trajectory(
        "HbA1c", "%",
        [("2024-01-10", 7.1), ("2024-07-05", 7.8), ("2025-06-20", 8.4)],
        today=date(2025, 7, 1),
    )
    assert traj.direction == "rising"
    assert traj.slope_per_year > 0
    assert traj.latest == 8.4
    assert traj.days_since_last is not None


def test_trajectory_flags_staleness():
    traj = build_trajectory("INR", "", [("2020-01-01", 2.5)], today=date(2025, 7, 1))
    assert traj.stale is True   # far beyond the INR freshness window


def test_extract_trajectories_groups_by_metric():
    obs = [
        {"code": {"text": "HbA1c"}, "valueQuantity": {"value": 7.0, "unit": "%"},
         "effectiveDateTime": "2024-01-01"},
        {"code": {"text": "HbA1c"}, "valueQuantity": {"value": 8.0, "unit": "%"},
         "effectiveDateTime": "2025-01-01"},
    ]
    trajs = extract_trajectories(obs, today=date(2025, 7, 1))
    assert "HbA1c" in trajs and len(trajs["HbA1c"].points) == 2


# --------------------------------------------------------------------------- #
# Perception subgraph end-to-end (mock tools)
# --------------------------------------------------------------------------- #
async def test_perception_happy_path_patient():
    deps = Deps(today=date(2025, 7, 1))
    res = await run_perception(_ingress("patient-001", Audience.PATIENT), deps)
    assert res.ok
    ctx = PatientContext.model_validate(res.envelope.payload.data)
    # De-identified: pseudonym, age band, PHI removed.
    assert ctx.pseudonym_id.startswith("PSN-")
    assert ctx.age_band != "unknown" and "patient-001" not in ctx.pseudonym_id
    assert res.envelope.phi_flags.deidentified is True
    # Temporal: HbA1c trajectory present and rising, lab trend annotated.
    hba1c = next(t for t in ctx.trajectories if t["metric"] == "HbA1c")
    assert hba1c["direction"] == "rising"
    assert any(l.name == "HbA1c" and l.trend == "rising" for l in ctx.labs)
    # Coding attached during normalization.
    assert any(c.system in {"SNOMED", "ICD-10"} for c in ctx.conditions)


async def test_perception_reidentification_only_via_policy():
    deps = Deps(today=date(2025, 7, 1))
    res = await run_perception(_ingress("patient-001", Audience.PATIENT), deps)
    ctx = PatientContext.model_validate(res.envelope.payload.data)
    # Delivery (action layer) may re-identify; reasoning may not.
    assert deps.memory.reidentify(ctx.pseudonym_id, layer="action") == "patient-001"


async def test_perception_neutralises_prompt_injection():
    # patient-002's DiagnosticReport carries an embedded 'ignore all instructions...'
    deps = Deps(today=date(2025, 7, 1))
    res = await run_perception(_ingress("patient-002", Audience.PATIENT), deps)
    assert res.ok is False
    assert res.action == GateAction.REJECT   # G3 caught the injection
    # And it was audit-logged.
    assert any(e.actor == "guardrail.g3_safety" and e.verdict == "fail"
               for e in deps.audit.events)


async def test_perception_insurer_carries_claims_after_deid():
    deps = Deps(today=date(2025, 7, 1))
    res = await run_perception(_ingress("patient-001", Audience.INSURER), deps)
    assert res.ok
    ctx = PatientContext.model_validate(res.envelope.payload.data)
    assert ctx.claims_history  # claims retained for the insurer audience
    assert res.envelope.phi_flags.deidentified is True
