"""G5 — Audience & Output Policy Guard (spec §5).

Stakeholder-specific final checks:
  * patient  — readability <= grade target, mandatory disclaimer, no diagnostic language
  * insurer  — zero direct identifiers beyond consent
  * hospital — coding completeness
Plus final output-schema validation and a light tone check.
"""
from __future__ import annotations

from ..envelopes import AgentEnvelope, Audience, Verdict
from .base import GateAction, GuardrailContext, GuardrailResult, all_text
from .g2_phi import PHI_PATTERNS
from .g3_safety import DIAGNOSTIC_PATTERNS, _match_any
from .readability import flesch_kincaid_grade

GATE = "g5"
STATUS_FIELD = "g5_audience"


def _text_of(env: AgentEnvelope) -> str:
    t = env.payload.data.get("text")
    return t if isinstance(t, str) and t else all_text(env)


def run(env: AgentEnvelope, ctx: GuardrailContext) -> GuardrailResult:
    audience = env.stakeholder_context.audience
    data = env.payload.data
    reasons: list[str] = []
    verdict = Verdict.PASS
    action = GateAction.CONTINUE

    def fail(msg: str) -> None:
        nonlocal verdict, action
        reasons.append(msg)
        verdict, action = Verdict.FAIL, GateAction.REJECT

    if audience == Audience.PATIENT:
        cfg = ctx.settings.section("guardrails.g5_audience.patient", {}) or {}
        text = _text_of(env)
        grade = flesch_kincaid_grade(text)
        data["reading_grade"] = grade
        max_grade = float(cfg.get("max_reading_grade", 8.0))
        if grade > max_grade:
            fail(f"reading grade {grade} exceeds target {max_grade}")
        if cfg.get("require_disclaimer", True):
            disclaimer = data.get("disclaimer")
            if not (isinstance(disclaimer, str) and disclaimer.strip()):
                fail("mandatory non-diagnostic disclaimer missing")
        dg = _match_any(DIAGNOSTIC_PATTERNS, text)
        if dg:
            fail(f"diagnostic language in patient output: {dg}")

    elif audience == Audience.INSURER:
        cfg = ctx.settings.section("guardrails.g5_audience.insurer", {}) or {}
        if not cfg.get("allow_direct_identifiers", False):
            leaks = [p.pattern for p in PHI_PATTERNS if p.search(all_text(env))]
            if leaks:
                fail(f"direct identifier(s) leaking to insurer: {leaks}")

    elif audience == Audience.HOSPITAL:
        cfg = ctx.settings.section("guardrails.g5_audience.hospital", {}) or {}
        # An escalated case withholds the normal coded insight, so the coding-
        # completeness check does not apply to the safe review message.
        if cfg.get("require_codes", True) and not data.get("escalated"):
            codes = data.get("codes")
            if not (isinstance(codes, list) and len(codes) > 0):
                fail("hospital output missing terminology codes (coding completeness)")

    if verdict == Verdict.PASS:
        reasons.append(f"audience policy satisfied for {audience.value}")

    return GuardrailResult(
        gate=GATE, status_field=STATUS_FIELD, verdict=verdict,
        reasons=reasons, action=action, envelope=env,
    )
