"""G2 — PHI & Privacy Guard (spec §5).

Scans for HIPAA Safe-Harbor identifiers, enforces de-identification before any
external tool call or insurer-bound payload, and checks purpose-of-use / consent
consistency. On violation it redacts, records the redacted fields, and fails hard.
"""
from __future__ import annotations

import re

from ..envelopes import AgentEnvelope, Audience, Layer, PurposeOfUse, Verdict
from .base import GateAction, GuardrailContext, GuardrailResult, redact_in_place

GATE = "g2"
STATUS_FIELD = "g2_phi"

# A representative subset of the 18 HIPAA identifiers via regex. The `ner_backend:
# presidio` config option upgrades this to full NER; regex is the offline fallback.
PHI_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),                       # SSN
    re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b"),           # phone
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),                # email
    re.compile(r"\bMRN[:#]?\s*\d{4,}\b", re.I),                 # medical record number
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),                # full date (DOB etc.)
    re.compile(r"\b\d{1,5}\s+[A-Z][a-z]+\s+(?:St|Ave|Rd|Blvd|Lane|Ln|Drive|Dr)\b"),  # street address
    re.compile(r"\b\d{5}(?:-\d{4})?\b"),                        # ZIP
    re.compile(r"\b(?:Mr|Mrs|Ms|Dr)\.?\s+[A-Z][a-z]+\b"),      # titled name
]

# Purpose-of-use must be consistent with the audience (defence-in-depth on consent).
_ALLOWED_PURPOSE = {
    Audience.PATIENT: {PurposeOfUse.LIFESTYLE_GUIDANCE},
    Audience.INSURER: {PurposeOfUse.RISK_SUMMARY},
    Audience.HOSPITAL: {PurposeOfUse.CLINICAL_SUPPORT},
}


def _detect_phi(env: AgentEnvelope) -> list[str]:
    hits: list[str] = []
    from .base import all_text  # local import to avoid cycle at module import time

    text = all_text(env)
    for pat in PHI_PATTERNS:
        if pat.search(text):
            hits.append(pat.pattern)
    return hits


def run(env: AgentEnvelope, ctx: GuardrailContext) -> GuardrailResult:
    reasons: list[str] = []
    action = GateAction.CONTINUE
    verdict = Verdict.PASS

    # 1) Consent / purpose-of-use consistency.
    sc = env.stakeholder_context
    allowed = _ALLOWED_PURPOSE.get(sc.audience, set())
    if sc.purpose_of_use not in allowed:
        reasons.append(
            f"purpose_of_use={sc.purpose_of_use.value} not permitted for audience={sc.audience.value}"
        )
        verdict = Verdict.FAIL
        action = GateAction.REJECT

    # 2) PHI detection.
    phi_hits = _detect_phi(env)
    if phi_hits:
        env.phi_flags.contains_phi = True

    # 3) Must be de-identified before leaving the trust boundary. De-identification
    # happens inside the Perception layer, so an insurer payload only counts as
    # boundary-crossing once it has LEFT perception (recipient in a later layer).
    boundary_crossing = ctx.external_call or (
        sc.audience == Audience.INSURER and env.recipient.layer != Layer.PERCEPTION
    )
    block = bool(ctx.settings.section("guardrails.g2_phi.block_external_if_phi", True))
    if phi_hits and boundary_crossing and not env.phi_flags.deidentified and block:
        # Redact and record the fields, then fail hard (defence-in-depth: we redact
        # AND block so a downstream bug can't leak the pre-redaction copy).
        env.payload.data, n = redact_in_place(env.payload.data, PHI_PATTERNS)
        env.phi_flags.fields_redacted.append(f"payload.data ({n} spans)")
        reasons.append(
            f"PHI present in boundary-crossing payload (audience={sc.audience.value}, "
            f"external={ctx.external_call}); {n} spans redacted and blocked"
        )
        verdict = Verdict.FAIL
        action = GateAction.REJECT

    if verdict == Verdict.PASS:
        reasons.append("no PHI leaving trust boundary; consent/purpose consistent")

    return GuardrailResult(
        gate=GATE,
        status_field=STATUS_FIELD,
        verdict=verdict,
        reasons=reasons,
        action=action,
        envelope=env,
    )
