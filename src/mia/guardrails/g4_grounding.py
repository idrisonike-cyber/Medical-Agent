"""G4 — Grounding & Hallucination Guard (spec §5).

Every clinical claim must map to >=1 evidence item in `payload.evidence`. Numeric
claims must match their source within tolerance. Unsupported claims are stripped and
confidence is recomputed; if more than the configured fraction is stripped, the work
is bounced back to Reasoning with feedback.

Claim<->citation alignment uses a temperature-0 LLM-as-judge in production; the
offline default is a deterministic id/numeric checker so tests are reproducible.
"""
from __future__ import annotations

from ..envelopes import AgentEnvelope, Verdict
from .base import GateAction, GuardrailContext, GuardrailResult

GATE = "g4"
STATUS_FIELD = "g4_grounding"

# payload.data keys that hold lists of Claim-shaped dicts.
CLAIM_KEYS = ("risk_factors", "drug_interactions", "lifestyle_levers", "claims")


def _supported(claim: dict, evidence_ids: set[str], tol_pct: float) -> tuple[bool, str]:
    from ..calibration import band_exceeds_tier  # local import avoids import cycle

    ids = claim.get("evidence_ids") or []
    if not any(eid in evidence_ids for eid in ids):
        return False, "no matching evidence id"
    nv, ns = claim.get("numeric_value"), claim.get("numeric_source")
    if isinstance(nv, (int, float)) and isinstance(ns, (int, float)) and ns != 0:
        if abs(nv - ns) / abs(ns) * 100.0 > tol_pct:
            return False, f"numeric {nv} deviates >{tol_pct}% from source {ns}"
    # Calibration invariant (spec §10): stated certainty must not exceed evidence tier.
    unc = claim.get("uncertainty")
    if isinstance(unc, dict):
        band = unc.get("calibrated_band")
        tier = unc.get("evidence_tier", claim.get("evidence_tier", "C"))
        if band and band_exceeds_tier(band, tier):
            return False, f"stated certainty '{band}' exceeds evidence tier '{tier}'"
    return True, "grounded"


def run(env: AgentEnvelope, ctx: GuardrailContext) -> GuardrailResult:
    tol = float(ctx.settings.section("guardrails.g4_grounding.numeric_tolerance_pct", 5.0))
    max_frac = float(ctx.settings.section("guardrails.g4_grounding.max_stripped_fraction", 0.30))
    evidence_ids = {e.id for e in env.payload.evidence}

    total = 0
    stripped = 0
    reasons: list[str] = []

    for key in CLAIM_KEYS:
        claims = env.payload.data.get(key)
        if not isinstance(claims, list):
            continue
        kept = []
        for claim in claims:
            if not isinstance(claim, dict) or "text" not in claim:
                kept.append(claim)
                continue
            total += 1
            ok, why = _supported(claim, evidence_ids, tol)
            if ok:
                kept.append(claim)
            else:
                stripped += 1
                reasons.append(f"stripped unsupported claim ({why}): {claim.get('text')[:80]!r}")
        env.payload.data[key] = kept

    if total == 0:
        return GuardrailResult(
            gate=GATE, status_field=STATUS_FIELD, verdict=Verdict.PASS,
            reasons=["no clinical claims to ground at this hop"],
            action=GateAction.CONTINUE, envelope=env,
        )

    supported = total - stripped
    env.payload.confidence = round(supported / total, 3)
    frac = stripped / total

    if frac > max_frac:
        reasons.append(
            f"{stripped}/{total} claims stripped ({frac:.0%} > {max_frac:.0%}) -> bounce to reasoning"
        )
        return GuardrailResult(
            gate=GATE, status_field=STATUS_FIELD, verdict=Verdict.FAIL,
            reasons=reasons, action=GateAction.BOUNCE_REASONING, envelope=env,
        )

    verdict = Verdict.PASS if stripped == 0 else Verdict.PASS  # partial strip still passes forward
    if stripped == 0:
        reasons.append(f"all {total} claims grounded")
    return GuardrailResult(
        gate=GATE, status_field=STATUS_FIELD, verdict=verdict,
        reasons=reasons, action=GateAction.CONTINUE, envelope=env,
    )
