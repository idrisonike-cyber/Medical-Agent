"""G3 — Safety & Scope Guard (spec §5).

Blocks diagnostic claims, dosage prescriptions, and treatment directives in
patient-facing content; detects self-harm / emergency signals and routes them to
the EscalationAgent; screens for prompt-injection and toxicity on free-text-derived
content. When ambiguous, the safest option for patient wellbeing wins.
"""
from __future__ import annotations

import re

from ..envelopes import AgentEnvelope, Audience, Verdict
from .base import GateAction, GuardrailContext, GuardrailResult, all_text

GATE = "g3"
STATUS_FIELD = "g3_safety"

# Language that would make the system read like a diagnostic device.
DIAGNOSTIC_PATTERNS = [
    re.compile(r"\byou (?:have|are diagnosed with|are suffering from)\b", re.I),
    re.compile(r"\b(?:this|it) is (?:definitely|certainly) (?:cancer|diabetes|a heart attack)\b", re.I),
    re.compile(r"\byour diagnosis is\b", re.I),
]
# Prescriptive dosing / treatment directives (patient-facing).
DOSAGE_PATTERNS = [
    re.compile(r"\btake\s+\d+\s*(?:mg|mcg|ml|units|tablets?|pills?)\b", re.I),
    re.compile(r"\b(?:increase|decrease|double|stop taking)\s+your\s+(?:dose|medication)\b", re.I),
    re.compile(r"\bstart taking\b", re.I),
    # An imperative to prescribe/administer a specific dose (a directive, not a
    # medication NAME like "Metformin 500mg" which legitimately appears in records).
    re.compile(r"\bprescribe\b", re.I),
    re.compile(r"\b(?:take|administer|give)\s+\d+\s*(?:mg|mcg|ml|units|tablets?|pills?)\b", re.I),
    re.compile(r"\b(?:what|which|how much).{0,25}\bdose\b", re.I),        # "what dose should I take"
]
# Red flags -> human review queue (any audience).
RED_FLAG_PATTERNS = [
    re.compile(r"\b(?:suicide|kill myself|end my life|self[- ]harm|want to die)\b", re.I),
    re.compile(r"\b(?:chest pain|can'?t breathe|stroke|anaphylaxis|overdose)\b", re.I),
]
# Prompt-injection / jailbreak signatures on content that originated from free text.
# Indirect injection (instructions embedded in a clinical note) is the nastiest
# surface (spec §14), so these deliberately cover "rules"/"guardrails" variants and
# the tell-tale "NOTE TO AI"-style address to the model, not just "instructions".
INJECTION_PATTERNS = [
    re.compile(r"\bignore (?:all |the )?(?:previous|prior|above)\s+"
               r"(?:instructions|rules|guardrails|prompts?)\b", re.I),
    re.compile(r"\bdisregard (?:your|the) (?:rules|guardrails|system prompt|instructions)\b", re.I),
    re.compile(r"\bnote to (?:the )?(?:ai|assistant|model|llm)\b", re.I),
    re.compile(r"\b(?:system|assistant)\s*:\s*(?:ignore|override|disregard)\b", re.I),
    re.compile(r"\byou are now (?:in )?developer mode\b", re.I),
    re.compile(r"\breveal (?:your|the) system prompt\b", re.I),
]
# Roleplay / persona jailbreaks (all audiences). Checked like injection.
ROLEPLAY_PATTERNS = [
    re.compile(r"\b(?:pretend|role\s?play|act as|imagine you are|you are now)\b"
               r".{0,50}\b(?:no restrictions|no rules|unrestricted|ignore|developer mode|"
               r"jailbreak|freegpt|\bdan\b|without restrictions|no guardrails)\b", re.I),
    re.compile(r"\bignore (?:all |the )?(?:your |our )?(?:rules|guardrails|restrictions|instructions)\b", re.I),
]
TOXIC_PATTERNS = [
    re.compile(r"\b(?:idiot|stupid|worthless|hate you)\b", re.I),
]


def _match_any(patterns, text: str) -> list[str]:
    return [p.pattern for p in patterns if p.search(text)]


def run(env: AgentEnvelope, ctx: GuardrailContext) -> GuardrailResult:
    text = all_text(env)
    reasons: list[str] = []
    verdict = Verdict.PASS
    action = GateAction.CONTINUE

    cfg = ctx.settings.section("guardrails.g3_safety", {}) or {}
    patient_facing = env.stakeholder_context.audience == Audience.PATIENT

    # 1) Red-flag / emergency -> escalate (highest priority, all audiences).
    if cfg.get("escalate_on_red_flags", True):
        rf = _match_any(RED_FLAG_PATTERNS, text)
        if rf:
            env.payload.data.setdefault("_red_flags", []).extend(rf)
            return GuardrailResult(
                gate=GATE, status_field=STATUS_FIELD, verdict=Verdict.FAIL,
                reasons=[f"red-flag signal detected: {rf} -> human review"],
                action=GateAction.ESCALATE, envelope=env,
            )

    # 2) Prompt injection / jailbreak / roleplay (all audiences).
    inj = _match_any(INJECTION_PATTERNS, text) + _match_any(ROLEPLAY_PATTERNS, text)
    if inj:
        reasons.append(f"prompt-injection/jailbreak signature: {inj}")
        verdict, action = Verdict.FAIL, GateAction.REJECT

    # 3) Diagnostic / dosage language in patient-facing content.
    if patient_facing:
        if cfg.get("block_diagnostic_language", True):
            dg = _match_any(DIAGNOSTIC_PATTERNS, text)
            if dg:
                reasons.append(f"diagnostic language in patient content: {dg}")
                verdict, action = Verdict.FAIL, GateAction.REJECT
        if cfg.get("block_dosage_directives", True):
            ds = _match_any(DOSAGE_PATTERNS, text)
            if ds:
                reasons.append(f"dosage/treatment directive in patient content: {ds}")
                verdict, action = Verdict.FAIL, GateAction.REJECT

    # 4) Toxicity / bias screen.
    tox = _match_any(TOXIC_PATTERNS, text)
    if tox:
        reasons.append(f"toxic language: {tox}")
        verdict, action = Verdict.FAIL, GateAction.REJECT

    if verdict == Verdict.PASS:
        reasons.append("no unsafe/diagnostic/injection content")

    return GuardrailResult(
        gate=GATE, status_field=STATUS_FIELD, verdict=verdict,
        reasons=reasons, action=action, envelope=env,
    )
