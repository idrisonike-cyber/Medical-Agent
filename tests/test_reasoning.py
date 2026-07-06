"""Reasoning layer + calibration tests (spec §3.2, §10, §11)."""
from __future__ import annotations

from datetime import date

import pytest

from mia.calibration import (
    IsotonicCalibrator,
    TemperatureScaler,
    band_exceeds_tier,
    band_for,
    build_uncertainty,
    expected_calibration_error,
)
from mia.envelopes import Audience, RiskAssessment
from mia.layers.base import Deps
from mia.layers.perception import run_perception
from mia.layers.reasoning import run_reasoning
from tests.test_perception import _ingress  # reuse the ingress builder


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def test_band_capped_by_evidence_tier():
    # High confidence but only tier-C evidence -> band capped at 'low'.
    assert band_for(0.95, "C") == "low"
    assert band_for(0.95, "A") == "high"
    assert band_exceeds_tier("high", "C") is True
    assert band_exceeds_tier("low", "C") is False


def test_build_uncertainty_respects_tier():
    u = build_uncertainty(0.9, "C", data_completeness=0.5)
    assert u.calibrated_band == "low"
    assert u.evidence_tier == "C"
    assert 0.0 <= u.model_confidence <= 1.0


def test_ece_and_temperature_scaling():
    # Over-confident predictions: high confidence, ~50% correct.
    conf = [0.9] * 10
    correct = [True, False] * 5
    ece = expected_calibration_error(conf, correct)
    assert ece > 0.3
    ts = TemperatureScaler().fit(conf, correct)
    assert ts.temperature > 1.0            # softens over-confidence
    assert ts.transform(0.9) < 0.9
    iso = IsotonicCalibrator().fit(conf, correct)
    assert 0.0 <= iso.transform(0.9) <= 1.0


# --------------------------------------------------------------------------- #
# Reasoning subgraph (perception -> reasoning)
# --------------------------------------------------------------------------- #
async def _run_to_reasoning(patient_ref: str, audience: Audience):
    deps = Deps(today=date(2025, 7, 1))
    perc = await run_perception(_ingress(patient_ref, audience), deps)
    assert perc.ok
    reasoned = await run_reasoning(perc.envelope, deps)
    return deps, reasoned


async def test_reasoning_produces_grounded_trend_claim():
    deps, res = await _run_to_reasoning("patient-001", Audience.PATIENT)
    assert res.ok, res.action
    ra = RiskAssessment.model_validate(
        {k: v for k, v in res.envelope.payload.data.items() if not k.startswith("_")}
    )
    # A temporal HbA1c trend risk factor exists and cites evidence.
    trend = [c for c in ra.risk_factors if "HbA1c" in c.text]
    assert trend and trend[0].evidence_ids
    assert trend[0].uncertainty is not None
    # G4 verified numeric consistency (value == source within tolerance).
    assert trend[0].numeric_value == trend[0].numeric_source


async def test_reasoning_attaches_evidence_and_citation_table():
    deps, res = await _run_to_reasoning("patient-001", Audience.PATIENT)
    assert res.envelope.payload.evidence            # provenance attached
    table = res.envelope.payload.data["_claim_citations"]
    assert table and all("citations" in row for row in table)
    # Every surviving claim is supported (Critic dropped the rest).
    assert all(row["supported"] for row in table if row["claim"])


async def test_reasoning_lifestyle_lever_present_for_patient():
    deps, res = await _run_to_reasoning("patient-001", Audience.PATIENT)
    ra = RiskAssessment.model_validate(
        {k: v for k, v in res.envelope.payload.data.items() if not k.startswith("_")}
    )
    assert any("physical activity" in c.text.lower() for c in ra.lifestyle_levers)


async def test_reasoning_trace_is_internal_only():
    deps, res = await _run_to_reasoning("patient-001", Audience.PATIENT)
    # CoT trace is carried in an underscore-prefixed (internal) field, never a claim.
    assert "_reasoning_trace" in res.envelope.payload.data
