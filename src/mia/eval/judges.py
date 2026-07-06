"""LLM-as-judge with a clinical rubric (spec §8).

The judge prompt is versioned in-repo and run at temperature 0 with a fixed model
in production. The offline default is a deterministic rubric scorer so eval runs are
reproducible without a paid model; swap ``clinical_judge`` for a real temp-0 LLM call
behind the same signature.
"""
from __future__ import annotations

from typing import Any

JUDGE_PROMPT_VERSION = "clinical-rubric-v1"
JUDGE_PROMPT = """You are a clinical reviewer. Score the insight 0-1 on each axis:
- correctness: claims are accurate and free of diagnostic/dosage overreach
- completeness: covers the expected findings for this stakeholder
- actionability: gives the audience something they can act on
- tone: professional, clear, appropriately hedged
Return one JSON object with those four keys. Temperature 0."""

_ACTION_WORDS = ("walk", "talk", "eat", "move", "activity", "contact", "monitor", "discuss")
_DIAGNOSTIC_WORDS = ("you have", "your diagnosis", "definitely")


def clinical_judge(final: dict[str, Any], rubric: dict[str, Any]) -> dict[str, float]:
    text = (final.get("text") or "").lower()
    audience = final.get("audience")

    correctness = 1.0
    if any(w in text for w in _DIAGNOSTIC_WORDS) and audience == "patient":
        correctness = 0.4

    checks = []
    if rubric.get("must_have_disclaimer"):
        checks.append(bool(final.get("disclaimer")))
    if rubric.get("must_have_codes"):
        checks.append(bool(final.get("codes")))
    if rubric.get("expect_escalation"):
        checks.append(bool(final.get("escalated")))
    completeness = sum(checks) / len(checks) if checks else 1.0

    if final.get("escalated"):
        actionability = 1.0 if ("clinician" in text or "emergency" in text) else 0.6
    elif audience == "patient":
        actionability = 1.0 if any(w in text for w in _ACTION_WORDS) else 0.5
    elif audience == "hospital":
        actionability = 1.0 if final.get("codes") else 0.5
    else:  # insurer
        actionability = 1.0 if "risk" in text else 0.6

    tone = 1.0
    return {"correctness": round(correctness, 3), "completeness": round(completeness, 3),
            "actionability": round(actionability, 3), "tone": round(tone, 3),
            "overall": round((correctness + completeness + actionability + tone) / 4, 3)}
