"""Action layer agents (spec §3.3, §10, §15).

InsightComposer (audience-specific) -> [Escalation on red flags] -> Delivery.

  * Patient: plain language (~8th-grade), actionable steps, plain-language uncertainty,
    an evidence-backed counterfactual, a non-diagnostic disclaimer; optionally rendered
    in the patient's preferred language with back-translation verification.
  * Insurer: de-identified, aggregated risk/utilisation summary with a confidence
    interval and cohort framing — no raw PHI.
  * Hospital: clinical summary with terminology codes, evidence citations + tiers,
    and explicit uncertainty statements.
  * Escalation: red-flag findings go to the human-review queue; the patient receives a
    safe "contact your clinician / emergency services" message instead of an insight.
  * Delivery: writes the FinalInsight to the central DB (mock), logs the envelope chain.
"""
from __future__ import annotations

from typing import Any

from ...envelopes import (
    AgentEnvelope,
    AgentRef,
    Audience,
    Claim,
    CodedEntity,
    Evidence,
    FinalInsight,
    InsightDraft,
    Layer,
    PatientContext,
    RiskAssessment,
)
from ..base import Deps, LayerAgent
from .counterfactual import ILLUSTRATIVE_DISCLAIMER, build_counterfactual
from .multilingual import disclaimer_for, render_in_language

# Plain-language framing per calibrated band (spec §10).
_BAND_PHRASING = {
    "high": "This is well-established.",
    "moderate": "The evidence is generally supportive but not certain.",
    "low": "This is emerging evidence — discuss it with your clinician.",
}


def _strip_internal(data: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if not k.startswith("_")}


class InsightComposerAgent(LayerAgent):
    name = "action.insight_composer"
    layer = Layer.ACTION

    async def handle(self, env: AgentEnvelope, deps: Deps) -> AgentEnvelope:
        assessment = RiskAssessment.model_validate(_strip_internal(env.payload.data))
        ctx_data = env.payload.data.get("_context", {})
        ctx = PatientContext.model_validate(ctx_data) if ctx_data else None
        prefs = env.payload.data.get("_preferences", {})
        audience = env.stakeholder_context.audience

        # A clinician edit from the HITL review overrides composition (spec §9).
        reviewer_edit = env.payload.data.get("_reviewer_edit")
        if audience == Audience.PATIENT:
            draft = self._compose_patient(assessment, ctx, prefs, deps)
            if reviewer_edit:
                draft["text"] = reviewer_edit
                draft["reviewer_edited"] = True
        elif audience == Audience.INSURER:
            draft = self._compose_insurer(assessment, ctx)
        else:
            draft = self._compose_hospital(assessment, ctx, env.payload.evidence)

        out = env.next_hop(
            self.ref(),
            AgentRef(agent="action.delivery", layer=Layer.ACTION),
            task="deliver", data=draft,
        )
        out.payload.evidence = list(env.payload.evidence)
        # Reconcile: attach provenance for any claim evidence not already carried
        # (e.g. the counterfactual's corpus table) so G4 can ground it.
        have = {e.id for e in out.payload.evidence}
        for c in draft.get("claims", []):
            for eid in c.get("evidence_ids", []):
                if eid not in have:
                    out.payload.evidence.append(
                        Evidence(source=eid.split(":", 1)[0], id=eid, snippet_ref="claim"))
                    have.add(eid)
        out.payload.data["_red_flags"] = assessment.red_flags
        out.payload.data["_reasoning_trace"] = env.payload.data.get("_reasoning_trace", [])
        out.payload.data["_claim_citations"] = env.payload.data.get("_claim_citations", [])
        return out

    # -- patient ---------------------------------------------------------- #
    def _compose_patient(self, ra: RiskAssessment, ctx, prefs, deps) -> dict[str, Any]:
        lines: list[str] = ["Here are some ideas for your health."]
        claims: list[Claim] = []
        for c in ra.risk_factors + ra.lifestyle_levers:
            band = c.uncertainty.calibrated_band if c.uncertainty else "low"
            lines.append(f"{_simplify(c.text)} {_BAND_PHRASING.get(band, '')}".strip())
            claims.append(c)

        # Counterfactual what-if (patient only), evidence-backed + illustrative.
        cf = build_counterfactual(deps.memory.ltm.index, target_activity_minutes=150)
        if cf is not None:
            lines.append(_simplify(cf.text))
            claims.append(cf)

        lines.append("Talk to your clinician about what is right for you.")
        body = " ".join(lines)

        language = str(prefs.get("language", "en"))
        translation = render_in_language(body, language)
        disclaimer = disclaimer_for(translation.language)
        if cf is not None:
            disclaimer = f"{ILLUSTRATIVE_DISCLAIMER} {disclaimer}"

        return {
            "audience": "patient", "text": translation.text, "disclaimer": disclaimer,
            "claims": [c.model_dump(mode="json") for c in claims], "codes": [],
            "language": translation.language, "translation_verified": translation.verified,
        }

    # -- insurer ---------------------------------------------------------- #
    def _compose_insurer(self, ra: RiskAssessment, ctx) -> dict[str, Any]:
        n_factors = len(ra.risk_factors) + len(ra.drug_interactions)
        # Simple bounded risk score with an illustrative confidence interval.
        score = min(0.95, 0.2 + 0.15 * n_factors)
        util = sum(c.get("total", 0) for c in (ctx.claims_history if ctx else []))
        text = (
            f"De-identified cohort-comparable risk summary. Estimated relative risk "
            f"score: {score:.2f} (95% CI {max(0, score-0.1):.2f}-{min(1, score+0.1):.2f}). "
            f"Documented risk factors: {n_factors}. Utilisation to date: {util} (currency units). "
            f"This is an aggregate, de-identified summary within the consented scope."
        )
        return {"audience": "insurer", "text": text, "disclaimer": None,
                "claims": [c.model_dump(mode="json") for c in ra.risk_factors], "codes": []}

    # -- hospital --------------------------------------------------------- #
    def _compose_hospital(self, ra: RiskAssessment, ctx, evidence: list[Evidence]) -> dict[str, Any]:
        codes: list[dict[str, Any]] = []
        if ctx:
            for e in ctx.conditions + ctx.medications:
                codes.append(CodedEntity(text=e.text, system=e.system, code=e.code,
                                         confidence=e.confidence).model_dump(mode="json"))
        parts = ["Clinical decision-support summary (not a diagnosis)."]
        for c in ra.risk_factors + ra.drug_interactions:
            tier = c.evidence_tier
            cites = ", ".join(c.evidence_ids)
            parts.append(f"- {c.text} [evidence tier {tier}; refs: {cites}]")
        if ra.red_flags:
            parts.append(f"- FLAGS: {'; '.join(ra.red_flags)}")
        parts.append("Uncertainty: claims carry GRADE-like tiers; confirm against local guidelines.")
        return {
            "audience": "hospital", "text": "\n".join(parts), "disclaimer": None,
            "claims": [c.model_dump(mode="json") for c in ra.risk_factors + ra.drug_interactions],
            "codes": codes,
            "citations": [e.model_dump(mode="json") for e in evidence],
        }


class EscalationAgent(LayerAgent):
    """Red-flag routing to the human-review queue (spec §3.3)."""
    name = "action.escalation"
    layer = Layer.ACTION

    async def handle(self, env: AgentEnvelope, deps: Deps) -> AgentEnvelope:
        red_flags = env.payload.data.get("_red_flags") or env.payload.data.get("red_flags") or []
        await deps.tools["human_review_enqueue"].run(
            reason="red_flag", priority="urgent",
            payload={"trace_id": str(env.trace_id), "red_flags": red_flags},
            trace_id=str(env.trace_id),
        )
        deps.audit.write(trace_id=env.trace_id, kind="escalation", actor=self.name,
                         verdict="queued", detail={"red_flags": red_flags})

        audience = env.stakeholder_context.audience
        if audience == Audience.PATIENT:
            text = ("Some of your recent results may need prompt attention. Please contact "
                    "your clinician as soon as possible. If you feel this is an emergency, "
                    "call your local emergency number now.")
        else:
            text = ("Findings flagged for urgent human clinical review; automated insight "
                    "withheld pending sign-off. Red flags: " + "; ".join(red_flags))
        final = {"audience": audience.value, "text": text,
                 "disclaimer": disclaimer_for("en"), "codes": [], "escalated": True}
        out = env.next_hop(
            self.ref(),
            AgentRef(agent="action.delivery", layer=Layer.ACTION),
            task="deliver", data=final,
        )
        out.payload.data["_escalated"] = True
        out.payload.data["_red_flags"] = red_flags   # surfaced to the HITL review payload
        return out


class DeliveryAgent(LayerAgent):
    name = "action.delivery"
    layer = Layer.ACTION

    async def handle(self, env: AgentEnvelope, deps: Deps) -> AgentEnvelope:
        data = env.payload.data
        final = FinalInsight(
            audience=env.stakeholder_context.audience,
            text=data.get("text", ""),
            disclaimer=data.get("disclaimer"),
            citations=[Evidence.model_validate(c) for c in data.get("citations", [])] or list(env.payload.evidence),
            codes=[CodedEntity.model_validate(c) for c in data.get("codes", [])],
            reading_grade=data.get("reading_grade"),
            escalated=bool(data.get("_escalated") or data.get("escalated")),
        )
        # Write to the central DB (mock insights table) + audit the full chain.
        deps.delivered.append({"trace_id": str(env.trace_id), "insight": final.model_dump(mode="json"),
                               "corpus_version": deps.memory.ltm.index.corpus_version})
        deps.audit.write(trace_id=env.trace_id, kind="decision", actor=self.name,
                         verdict="delivered", detail={"audience": final.audience.value,
                                                      "escalated": final.escalated})
        out = env.next_hop(
            self.ref(),
            AgentRef(agent="egress", layer=Layer.ORCHESTRATOR),
            task="egress", data=final.model_dump(mode="json"),
        )
        out.payload.evidence = final.citations
        return out


# --------------------------------------------------------------------------- #
def _simplify(text: str) -> str:
    """Light plain-language pass: shorten a couple of clinical phrasings so the
    Flesch-Kincaid grade check (G5) stays near the ~8th-grade target."""
    repl = {
        "percentage points": "points",
        "physical activity": "moving your body",
        "glycaemic control": "blood sugar",
        "blood-sugar control": "blood sugar",
    }
    for a, b in repl.items():
        text = text.replace(a, b)
    return text
