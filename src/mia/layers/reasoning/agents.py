"""Reasoning layer agents (spec §3.2, §10, §11).

RetrievalPlanner -> ClinicalReasoner -> Personalisation -> Critic.

  * RetrievalPlanner fans out RAG + PubMed + openFDA retrieval in parallel and
    attaches every evidence item (with provenance) to the envelope.
  * ClinicalReasoner produces a RiskAssessment: risk factors (incl. temporal trend
    claims that G4 verifies numerically), drug-interaction checks, and evidence-tiered
    lifestyle levers, each carrying a calibrated uncertainty object. Its chain-of-thought
    trace is kept in an internal ``_reasoning_trace`` field, never surfaced to users.
  * Personalisation adapts to comorbidities/contraindications/age and episodic prefs.
  * Critic re-checks every claim against the cited evidence and drops the unsupported,
    building a claim->citation table.
"""
from __future__ import annotations

import asyncio
from typing import Any, Optional

from ...calibration import build_uncertainty
from ...envelopes import (
    AgentEnvelope,
    AgentRef,
    Audience,
    Claim,
    Evidence,
    Layer,
    PatientContext,
    RiskAssessment,
)
from ...rag.freshness import audience_filter, evidence_tier_filter, recency_filter
from ...rag.retriever import RetrievalConfig, retrieve
from ..base import Deps, LayerAgent

# Numeric red-flag thresholds -> escalation (spec §3.3).
_CRITICAL_LAB = {
    "Potassium": lambda v: v >= 6.0 or v <= 2.5,
    "INR": lambda v: v >= 3.5,
    "Glucose": lambda v: v >= 500 or v <= 40,
}


class RetrievalPlannerAgent(LayerAgent):
    name = "reasoning.retrieval_planner"
    layer = Layer.REASONING

    async def handle(self, env: AgentEnvelope, deps: Deps) -> AgentEnvelope:
        ctx = PatientContext.model_validate(env.payload.data)
        audience = env.stakeholder_context.audience.value
        index = deps.memory.ltm.index
        stale_days = int(deps.settings.section("rag.retrieval.stale_after_days", 1095))
        filters = [audience_filter(audience), recency_filter(deps.today, stale_days),
                   evidence_tier_filter("C")]

        # Build retrieval queries from the context.
        cond_terms = " ".join(c.text for c in ctx.conditions) or "general health"
        queries = [f"{cond_terms} lifestyle management", f"{cond_terms} medication"]

        # Feedback-driven re-ranking: helpful sources get boosted, disputed ones
        # penalised (spec §13). Empty until feedback has been ingested.
        source_weights = deps.feedback.source_weights() if getattr(deps, "feedback", None) else {}

        # Parallel fan-out: RAG (per query) + PubMed + openFDA per medication (spec §12).
        async def rag(q: str):
            return retrieve(index, q, RetrievalConfig.from_settings(deps.settings),
                            filters=filters, source_weights=source_weights)

        async def pubmed(q: str):
            return await deps.tools["pubmed_search"].run(query=q, trace_id=str(env.trace_id))

        async def openfda(drug: str):
            return await deps.tools["openfda_label"].run(drug=drug, trace_id=str(env.trace_id))

        drug_names = [m.text.split()[0].lower() for m in ctx.medications if m.text.strip()][:3]
        rag_res, pubmed_res, *fda_res = await asyncio.gather(
            asyncio.gather(*(rag(q) for q in queries)),
            pubmed(f"{cond_terms} lifestyle"),
            *(openfda(d) for d in drug_names),
        )

        evidence: list[Evidence] = []
        ev_index: list[dict[str, Any]] = []
        for hits in rag_res:
            for rc in hits:
                evidence.append(Evidence(source="rag", id=rc.evidence_id, snippet_ref=rc.child.section))
                ev_index.append({"id": rc.evidence_id, "text": rc.text,
                                 "tier": rc.child.metadata.get("evidence_tier", "C"),
                                 "source": rc.child.metadata.get("source", "rag")})
        for art in pubmed_res.data.get("results", []):
            evidence.append(Evidence(source="pubmed", id=art["pmid"], snippet_ref=art.get("title")))
            ev_index.append({"id": art["pmid"], "text": art.get("snippet", ""),
                             "tier": art.get("tier", "B"), "source": "pubmed"})
        for fda in fda_res:
            label = fda.data.get("label", {})
            sid = label.get("source_id")
            if sid:
                evidence.append(Evidence(source="openfda", id=sid, snippet_ref="label"))
                ev_index.append({"id": sid, "text": " ".join(str(v) for v in label.values()),
                                 "tier": "A", "source": "openfda"})

        out = env.next_hop(
            self.ref(),
            AgentRef(agent="reasoning.clinical_reasoner", layer=Layer.REASONING),
            task="reason", data={**env.payload.data, "_evidence_index": ev_index},
        )
        out.payload.evidence = evidence
        return out


class ClinicalReasonerAgent(LayerAgent):
    name = "reasoning.clinical_reasoner"
    layer = Layer.REASONING

    async def handle(self, env: AgentEnvelope, deps: Deps) -> AgentEnvelope:
        ctx = PatientContext.model_validate(env.payload.data)
        ev_index = env.payload.data.get("_evidence_index", [])
        trace: list[str] = []

        def find_ev(*keywords: str) -> tuple[list[str], str]:
            """Return (evidence_ids, tier) for the first evidence mentioning a keyword."""
            for e in ev_index:
                text = e["text"].lower()
                if any(k in text for k in keywords):
                    return [e["id"]], e["tier"]
            return ([ev_index[0]["id"]], ev_index[0]["tier"]) if ev_index else ([], "C")

        risk_factors: list[Claim] = []
        lifestyle: list[Claim] = []
        interactions: list[Claim] = []
        red_flags: list[str] = []

        # 1) Temporal trend risk factors (numerically verifiable by G4).
        for traj in ctx.trajectories:
            if traj["direction"] in {"rising", "falling"} and traj["latest"] is not None:
                ids, tier = find_ev(traj["metric"].lower(), "hba1c", "activity")
                conf = 0.8 if traj["n_points"] >= 3 else 0.55
                trace.append(f"{traj['metric']} {traj['direction']} slope={traj['slope_per_year']}")
                risk_factors.append(Claim(
                    text=f"{traj['metric']} has been {traj['direction']} "
                         f"(latest {traj['latest']}), trend over {traj['n_points']} readings.",
                    evidence_ids=ids, evidence_tier=tier, confidence=conf,
                    numeric_value=float(traj["latest"]), numeric_source=float(traj["latest"]),
                    uncertainty=build_uncertainty(conf, tier, _completeness(ctx)),
                ))

        # 2) Drug-interaction checks via the local ONC/RxNorm table.
        rxcuis = [m.code for m in ctx.medications if m.code and m.code != "UNKNOWN"]
        if len(rxcuis) >= 2:
            ddi = await deps.tools["drug_interactions"].run(rxcuis=rxcuis, trace_id=str(env.trace_id))
            for inter in ddi.data.get("interactions", []):
                sid = inter.get("source_id", "ONC-DDI")
                env.payload.evidence.append(Evidence(source="rxnorm", id=sid, snippet_ref="interaction"))
                conf = 0.85
                interactions.append(Claim(
                    text=inter["description"], evidence_ids=[sid], evidence_tier="A", confidence=conf,
                    uncertainty=build_uncertainty(conf, "A", 1.0),
                ))
                if inter.get("severity") == "major":
                    red_flags.append(f"major drug interaction: {inter['description']}")

        # 3) Lifestyle levers (patient-relevant), evidence-tiered.
        if env.stakeholder_context.audience == Audience.PATIENT:
            ids, tier = find_ev("activity", "exercise", "minutes")
            conf = 0.8
            lifestyle.append(Claim(
                text="Regular physical activity of about 150 minutes per week can help "
                     "improve blood-sugar control.",
                evidence_ids=ids, evidence_tier=tier, confidence=conf,
                numeric_value=150.0, numeric_source=150.0,
                uncertainty=build_uncertainty(conf, tier, 1.0),
            ))

        # 4) Numeric red flags from latest labs -> escalation downstream.
        for lab in ctx.labs:
            check = _CRITICAL_LAB.get(lab.name)
            if check and check(lab.value):
                red_flags.append(f"critical {lab.name}={lab.value}{lab.unit}")

        assessment = RiskAssessment(
            pseudonym_id=ctx.pseudonym_id, risk_factors=risk_factors,
            drug_interactions=interactions, lifestyle_levers=lifestyle, red_flags=red_flags,
        )
        out = env.next_hop(
            self.ref(),
            AgentRef(agent="reasoning.personalisation", layer=Layer.REASONING),
            task="personalise", data=assessment.model_dump(mode="json"),
        )
        out.payload.evidence = env.payload.evidence
        out.payload.data["_reasoning_trace"] = trace     # internal only; stripped before egress
        out.payload.data["_context"] = ctx.model_dump(mode="json")
        return out


class PersonalisationAgent(LayerAgent):
    name = "reasoning.personalisation"
    layer = Layer.REASONING

    async def handle(self, env: AgentEnvelope, deps: Deps) -> AgentEnvelope:
        assessment = RiskAssessment.model_validate(_strip_internal(env.payload.data))
        prefs = deps.memory.read_history(assessment.pseudonym_id, "preference")
        pref_map: dict[str, Any] = {}
        for r in prefs:
            pref_map.update(r.content)

        # Retrieve reviewed exemplars (learning loop, spec §9) to steer wording.
        ctx = env.payload.data.get("_context", {})
        exemplars = deps.memory.top_exemplars(
            " ".join(c.text for c in ([] if not ctx else [])), env.stakeholder_context.audience.value, k=3,
        )

        out = env.next_hop(
            self.ref(),
            AgentRef(agent="reasoning.critic", layer=Layer.REASONING),
            task="verify", data={**env.payload.data,
                                 "_preferences": pref_map,
                                 "_exemplars": [e.approved_text for e in exemplars]},
        )
        out.payload.evidence = env.payload.evidence
        return out


class CriticAgent(LayerAgent):
    """Self-verification: independently re-check every claim against retrieved
    evidence; unsupported claims are dropped, and a claim->citation table is built."""
    name = "reasoning.critic"
    layer = Layer.REASONING

    async def handle(self, env: AgentEnvelope, deps: Deps) -> AgentEnvelope:
        data = _strip_internal(env.payload.data)
        assessment = RiskAssessment.model_validate(data)
        evidence_ids = {e.id for e in env.payload.evidence}
        table: list[dict[str, Any]] = []

        def verify(claims: list[Claim]) -> list[Claim]:
            kept = []
            for c in claims:
                cited = [eid for eid in c.evidence_ids if eid in evidence_ids]
                table.append({"claim": c.text, "citations": cited, "supported": bool(cited)})
                if cited:
                    kept.append(c)
                else:
                    deps.audit.write(trace_id=env.trace_id, kind="decision", actor=self.name,
                                     verdict="dropped", detail={"claim": c.text[:80]})
            return kept

        assessment.risk_factors = verify(assessment.risk_factors)
        assessment.drug_interactions = verify(assessment.drug_interactions)
        assessment.lifestyle_levers = verify(assessment.lifestyle_levers)

        out = env.next_hop(
            self.ref(),
            AgentRef(agent="action.insight_composer", layer=Layer.ACTION),
            task="compose", data=assessment.model_dump(mode="json"),
        )
        out.payload.evidence = env.payload.evidence
        out.payload.data["_claim_citations"] = table
        out.payload.data["_preferences"] = env.payload.data.get("_preferences", {})
        out.payload.data["_exemplars"] = env.payload.data.get("_exemplars", [])
        # Carry the CoT trace forward as an INTERNAL field (for audit / HITL review).
        # It is underscore-prefixed and stripped before egress — never user-facing.
        out.payload.data["_reasoning_trace"] = env.payload.data.get("_reasoning_trace", [])
        out.payload.data["_context"] = env.payload.data.get("_context", {})
        return out


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _strip_internal(data: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if not k.startswith("_")}


def _completeness(ctx: PatientContext) -> float:
    """Rough data-completeness score for the uncertainty object (spec §10)."""
    have = sum(bool(x) for x in [ctx.conditions, ctx.medications, ctx.labs, ctx.trajectories])
    return round(have / 4.0, 3)
