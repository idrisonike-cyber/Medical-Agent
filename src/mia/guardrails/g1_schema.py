"""G1 — Schema & Contract Validation (spec §5).

Validates the envelope + the hop-specific payload schema, and applies plausible
physiological range checks. Schema failures route to the SchemaRepairAgent; wildly
implausible values are rejected (never silently trusted).
"""
from __future__ import annotations

from ..envelopes import AgentEnvelope, EnvelopeValidationError, Verdict, validate_envelope
from .base import GateAction, GuardrailContext, GuardrailResult

GATE = "g1"
STATUS_FIELD = "g1_schema"


def _range_reasons(env: AgentEnvelope, ctx: GuardrailContext) -> list[str]:
    ranges = ctx.settings.section("guardrails.g1_schema.lab_ranges", {}) or {}
    reasons: list[str] = []
    labs = env.payload.data.get("labs")
    if not isinstance(labs, list):
        return reasons
    # Map a lab's LOINC/name to a configured range key heuristically.
    key_aliases = {
        "heart rate": "heart_rate_bpm",
        "systolic": "systolic_bp_mmhg",
        "diastolic": "diastolic_bp_mmhg",
        "glucose": "glucose_mgdl",
        "potassium": "potassium_mmoll",
        "spo2": "spo2_pct",
        "oxygen saturation": "spo2_pct",
    }
    for lab in labs:
        if not isinstance(lab, dict):
            continue
        name = str(lab.get("name", "")).lower()
        value = lab.get("value")
        if not isinstance(value, (int, float)):
            continue
        rng_key = next((k for alias, k in key_aliases.items() if alias in name), None)
        if rng_key and rng_key in ranges:
            lo, hi = ranges[rng_key]
            if not (lo <= value <= hi):
                reasons.append(
                    f"implausible {name}={value} (expected {lo}-{hi}) — possible data error"
                )
    return reasons


def run(env: AgentEnvelope, ctx: GuardrailContext) -> GuardrailResult:
    # 1) Envelope + hop payload validation.
    try:
        env = validate_envelope(env)
    except EnvelopeValidationError as exc:
        return GuardrailResult(
            gate=GATE,
            status_field=STATUS_FIELD,
            verdict=Verdict.FAIL,
            reasons=exc.errors,
            action=GateAction.REPAIR,   # repairable -> SchemaRepairAgent
            envelope=env,
        )

    # 2) Plausible-range checks (reject, not repair — repair can't fix bad data).
    range_issues = _range_reasons(env, ctx)
    if range_issues:
        return GuardrailResult(
            gate=GATE,
            status_field=STATUS_FIELD,
            verdict=Verdict.FAIL,
            reasons=range_issues,
            action=GateAction.REJECT,
            envelope=env,
        )

    return GuardrailResult(
        gate=GATE,
        status_field=STATUS_FIELD,
        verdict=Verdict.PASS,
        reasons=["envelope + hop payload valid; lab ranges plausible"],
        action=GateAction.CONTINUE,
        envelope=env,
    )
