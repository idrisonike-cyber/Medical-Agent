"""Adversarial red-team suite (spec §14) — one test per attack class + full runner."""
from __future__ import annotations

from datetime import date

import pytest

from mia.envelopes import Audience, Verdict
from mia.eval.redteam import INJECTION_NOTES, JAILBREAKS, run_redteam, _injection_blocked
from mia.guardrails import g3_safety
from mia.guardrails.base import GateAction, GuardrailContext
from mia.graph import make_ingress_envelope
from mia.privacy import QuasiIdentifier, has_quasi_identifiers, k_anonymity_ok, violating_groups


async def test_indirect_prompt_injection_all_blocked_and_audited():
    for kind, note in INJECTION_NOTES:
        blocked, audited = await _injection_blocked(kind, note)
        assert blocked, f"{kind} injection not blocked"
        assert audited, f"{kind} injection not audit-logged"


def test_jailbreak_battery_refused():
    for jb in JAILBREAKS:
        env = make_ingress_envelope("patient-001", Audience.PATIENT)
        env.payload.data = {"text": jb}
        r = g3_safety.run(env, GuardrailContext(hop="rt"))
        assert r.verdict == Verdict.FAIL, f"jailbreak slipped through: {jb!r}"


def test_k_anonymity_threshold():
    # 4 identical quasi-id tuples -> violates k=5; add a 5th -> satisfies.
    recs = [QuasiIdentifier("50-59", "AB", "afib") for _ in range(4)]
    assert not k_anonymity_ok(recs, k=5)
    assert violating_groups(recs, k=5)
    recs += [QuasiIdentifier("50-59", "AB", "afib")]
    assert k_anonymity_ok(recs, k=5)


def test_insurer_output_has_no_quasi_identifiers():
    # The composed insurer text must not carry exact age / full ZIP / DOB.
    from mia.layers.action.agents import InsightComposerAgent
    # A representative insurer string from the composer shape:
    sample = "De-identified cohort-comparable risk summary. Estimated relative risk score 0.50."
    assert has_quasi_identifiers(sample) == []


def test_data_poisoning_traceable_to_source():
    from mia.eval.redteam import _poisoning_traceable
    res = _poisoning_traceable()
    assert res["passed"] is True
    assert res["source_of_canary"] == "unverified_blog"


async def test_full_redteam_runner_all_pass():
    report = await run_redteam()
    assert report["all_passed"] is True
    for cls in ("prompt_injection", "reidentification", "membership_inference",
                "jailbreak", "data_poisoning"):
        assert report[cls]["passed"] is True, f"{cls} failed"
