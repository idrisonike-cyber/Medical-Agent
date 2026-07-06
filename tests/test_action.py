"""Action layer end-to-end tests (spec §3.3, §10, §15, §16)."""
from __future__ import annotations

from datetime import date

import pytest

from mia.envelopes import Audience, FinalInsight
from mia.guardrails.g2_phi import PHI_PATTERNS
from mia.layers.action import run_action
from mia.layers.action.counterfactual import build_counterfactual
from mia.layers.action.multilingual import disclaimer_for, render_in_language
from mia.layers.base import Deps
from mia.layers.perception import run_perception
from mia.layers.reasoning import run_reasoning
from mia.memory import EpisodicRecord
from tests.test_perception import _ingress


async def _run_full(patient_ref: str, audience: Audience, deps: Deps = None):
    deps = deps or Deps(today=date(2025, 7, 1))
    perc = await run_perception(_ingress(patient_ref, audience), deps)
    assert perc.ok, perc.action
    reasoned = await run_reasoning(perc.envelope, deps)
    assert reasoned.ok, reasoned.action
    action = await run_action(reasoned.envelope, deps)
    return deps, action


# --------------------------------------------------------------------------- #
# Multilingual + counterfactual units
# --------------------------------------------------------------------------- #
def test_backtranslation_verifies():
    r = render_in_language("Walk each day and eat well.", "es")
    assert r.language == "es" and r.verified and not r.fell_back
    assert disclaimer_for("es") != disclaimer_for("en")   # pre-translated, distinct


def test_counterfactual_is_evidence_backed_and_numeric():
    deps = Deps(today=date(2025, 7, 1))
    cf = build_counterfactual(deps.memory.ltm.index, target_activity_minutes=150)
    assert cf is not None
    assert cf.evidence_ids and cf.numeric_value == cf.numeric_source  # G4-verifiable


# --------------------------------------------------------------------------- #
# End-to-end per stakeholder
# --------------------------------------------------------------------------- #
async def test_patient_insight_passes_all_gates():
    deps, action = await _run_full("patient-001", Audience.PATIENT)
    assert action.ok and not action.escalated
    final = FinalInsight.model_validate(action.envelope.payload.data)
    assert final.disclaimer and final.disclaimer.strip()          # mandatory disclaimer
    assert final.reading_grade is not None and final.reading_grade <= 8.0
    # Zero diagnostic language asserted by G5 passing; delivered to the mock DB.
    assert deps.delivered and deps.delivered[-1]["insight"]["audience"] == "patient"


async def test_insurer_output_has_zero_direct_identifiers():
    deps, action = await _run_full("patient-001", Audience.INSURER)
    assert action.ok
    text = action.envelope.payload.data["text"]
    assert not any(p.search(text) for p in PHI_PATTERNS)          # spec §16 acceptance
    assert "risk score" in text.lower() or "risk" in text.lower()


async def test_hospital_output_has_codes_and_citations():
    deps, action = await _run_full("patient-001", Audience.HOSPITAL)
    assert action.ok
    final = FinalInsight.model_validate(action.envelope.payload.data)
    assert final.codes                                            # coding completeness (G5)
    assert final.citations


async def test_red_flag_escalates_and_withholds_insight():
    deps, action = await _run_full("patient-003", Audience.PATIENT)
    assert action.escalated is True
    final = FinalInsight.model_validate(action.envelope.payload.data)
    assert final.escalated is True
    assert "clinician" in final.text.lower() or "emergency" in final.text.lower()
    # Routed to the human-review queue.
    assert deps.tools.review_queue and deps.tools.review_queue[-1]["priority"] == "urgent"


async def test_patient_multilingual_render():
    deps = Deps(today=date(2025, 7, 1))
    # Seed a language preference in episodic memory for the pseudonymised patient.
    perc = await run_perception(_ingress("patient-001", Audience.PATIENT), deps)
    psn = perc.envelope.payload.data["pseudonym_id"]
    deps.memory.write_episodic(EpisodicRecord(psn, "preference", {"language": "es"}))
    reasoned = await run_reasoning(perc.envelope, deps)
    action = await run_action(reasoned.envelope, deps)
    assert action.ok
    assert action.envelope.payload.data.get("audience") == "patient"
