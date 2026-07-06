"""Perception layer agents (spec §3.1).

Ingest -> Normalize -> De-identify -> Assemble context. Each agent is an async
``LayerAgent`` that consumes and returns a validated envelope. External
terminology tools receive only text (never PHI); the internal FHIR DB is the one
tool allowed to return PHI, to Perception only.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

from ...envelopes import (
    AgentEnvelope,
    AgentRef,
    CodedEntity,
    LabValue,
    Layer,
    NormalizedRecord,
    PatientContext,
)
from ...memory.reid import make_pseudonym
from ...temporal import extract_trajectories
from ..base import Deps, LayerAgent

# The 18 HIPAA Safe-Harbor identifier field names we actively strip / transform.
_PHI_FIELDS = ["name", "birthDate", "address", "telecom", "identifier", "photo", "contact"]


class IngestAgent(LayerAgent):
    name = "perception.ingest"
    layer = Layer.PERCEPTION

    async def handle(self, env: AgentEnvelope, deps: Deps) -> AgentEnvelope:
        patient_ref = env.payload.data["patient_ref"]
        resources = ["Patient", "Condition", "MedicationRequest", "Observation",
                     "DiagnosticReport", "Claim"]
        res = await deps.tools["central_db_query"].run(
            patient_ref=patient_ref, resource_types=resources, trace_id=str(env.trace_id),
        )
        return env.next_hop(
            self.ref(),
            AgentRef(agent="perception.normalizer", layer=Layer.PERCEPTION),
            task="normalize",
            data={"patient_ref": patient_ref, "fhir": res.data.get("resources", {})},
        )


class NormalizerAgent(LayerAgent):
    name = "perception.normalizer"
    layer = Layer.PERCEPTION

    async def handle(self, env: AgentEnvelope, deps: Deps) -> AgentEnvelope:
        fhir = env.payload.data.get("fhir", {})
        tools = deps.tools
        tid = str(env.trace_id)

        conditions: list[CodedEntity] = []
        for cond in _as_list(fhir.get("Condition")):
            text = (cond.get("code", {}) or {}).get("text", "")
            snomed = await tools["snomed_map"].run(text=text, trace_id=tid)
            icd = await tools["icd10_map"].run(text=text, trace_id=tid)
            code = snomed.data.get("code")
            conditions.append(CodedEntity(
                text=text, system="SNOMED" if code else "ICD-10",
                code=code or (icd.data.get("code") or "UNKNOWN"),
                confidence=snomed.data.get("confidence", 0.0) or 0.5,
            ))

        medications: list[CodedEntity] = []
        for med in _as_list(fhir.get("MedicationRequest")):
            text = (med.get("medicationCodeableConcept", {}) or {}).get("text", "")
            rx = await tools["rxnorm_lookup"].run(text=text, trace_id=tid)
            medications.append(CodedEntity(
                text=text, system="RxNorm", code=rx.data.get("rxcui") or "UNKNOWN",
                confidence=rx.data.get("confidence", 0.0) or 0.5,
            ))

        labs: list[LabValue] = []
        observations = _as_list(fhir.get("Observation"))
        # Latest value per metric becomes the LabValue; full series flows onward.
        for name, series in _group_latest(observations).items():
            loinc_code, value, unit = series
            info = await tools["loinc_lookup"].run(code=loinc_code, trace_id=tid) if loinc_code else None
            ref = (info.data.get("reference") if info else None) or [None, None]
            labs.append(LabValue(
                code=loinc_code or "UNKNOWN", name=name, value=value, unit=unit,
                reference_low=ref[0], reference_high=ref[1],
            ))

        free_text = " ".join(
            (r.get("conclusion", "") for r in _as_list(fhir.get("DiagnosticReport")))
        ).strip() or None

        patient = fhir.get("Patient", {}) or {}
        record = NormalizedRecord(
            patient_ref=env.payload.data["patient_ref"],
            conditions=conditions, medications=medications, labs=labs, free_text=free_text,
            demographics={k: patient.get(k) for k in ("birthDate", "gender", "address", "name")},
            observations=observations,
        )
        out = env.next_hop(
            self.ref(),
            AgentRef(agent="perception.deidentifier", layer=Layer.PERCEPTION),
            task="deidentify", data=record.model_dump(mode="json"),
        )
        # Preserve claims for the insurer path (carried out-of-band on the envelope data).
        out.payload.data["_claims"] = _as_list(fhir.get("Claim"))
        return out


class DeIdentifierAgent(LayerAgent):
    """Safe-Harbor style de-identification (spec §3.1). Bands age, generalises ZIP,
    date-shifts observations by a per-patient constant (preserving intervals for
    trend analysis), pseudonymises the ref, and records the re-id map in secure memory."""
    name = "perception.deidentifier"
    layer = Layer.PERCEPTION

    async def handle(self, env: AgentEnvelope, deps: Deps) -> AgentEnvelope:
        record = NormalizedRecord.model_validate(env.payload.data)
        real_ref = record.patient_ref
        pseudonym = deps.memory.pseudonymize(real_ref, layer=self.layer.value, trace_id=str(env.trace_id))

        demo = record.demographics or {}
        age_band = _age_band(demo.get("birthDate"), deps.today)
        sex = demo.get("gender")

        # Date-shift observations by a deterministic per-patient offset.
        offset = _shift_days(pseudonym)
        shifted_obs = _shift_observations(record.observations, offset)

        deid = record.model_copy(deep=True)
        deid.patient_ref = pseudonym
        deid.observations = shifted_obs
        deid.demographics = {"age_band": age_band, "sex": sex}  # PHI removed
        # Scrub any obvious names from free text (belt-and-braces; G2 is the real gate).
        deid.free_text = _scrub_names(record.free_text, demo)

        out = env.next_hop(
            self.ref(),
            AgentRef(agent="perception.context_assembler", layer=Layer.PERCEPTION),
            task="assemble", data=deid.model_dump(mode="json"),
        )
        out.payload.data["_claims"] = env.payload.data.get("_claims", [])
        out.phi_flags.contains_phi = False
        out.phi_flags.deidentified = True
        out.phi_flags.fields_redacted = list(_PHI_FIELDS)
        return out


class ContextAssemblerAgent(LayerAgent):
    name = "perception.context_assembler"
    layer = Layer.PERCEPTION

    async def handle(self, env: AgentEnvelope, deps: Deps) -> AgentEnvelope:
        record = NormalizedRecord.model_validate(env.payload.data)
        trajectories = extract_trajectories(record.observations, deps.today)

        # Annotate each lab with its trend direction from the trajectory.
        labs = []
        for lab in record.labs:
            traj = trajectories.get(lab.name)
            lab = lab.model_copy(update={"trend": traj.direction if traj else None})
            labs.append(lab)

        audience = env.stakeholder_context.audience.value
        ctx = PatientContext(
            pseudonym_id=record.patient_ref,
            age_band=(record.demographics or {}).get("age_band", "unknown"),
            sex=(record.demographics or {}).get("sex"),
            conditions=record.conditions,
            medications=record.medications,
            labs=labs,
            lifestyle={},
            claims_history=env.payload.data.get("_claims", []) if audience == "insurer" else [],
            trajectories=[t.summary() for t in trajectories.values()],
        )
        return env.next_hop(
            self.ref(),
            AgentRef(agent="reasoning.retrieval_planner", layer=Layer.REASONING),
            task="plan_retrieval", data=ctx.model_dump(mode="json"),
        )


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _as_list(v: Any) -> list[dict[str, Any]]:
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def _group_latest(observations: list[dict[str, Any]]) -> dict[str, tuple[str, float, str]]:
    """metric name -> (loinc_code, latest_value, unit)."""
    latest: dict[str, tuple[str, str, float, str]] = {}  # name -> (date, code, value, unit)
    for obs in observations:
        name = (obs.get("code", {}) or {}).get("text")
        coding = (obs.get("code", {}) or {}).get("coding", [{}])
        code = coding[0].get("code", "") if coding else ""
        vq = obs.get("valueQuantity", {}) or {}
        value, unit = vq.get("value"), vq.get("unit", "")
        when = obs.get("effectiveDateTime", "")
        if name is None or value is None:
            continue
        if name not in latest or when > latest[name][0]:
            latest[name] = (when, code, float(value), unit)
    return {name: (code, value, unit) for name, (_, code, value, unit) in latest.items()}


def _age_band(birth_date: Any, today: date) -> str:
    try:
        b = datetime.fromisoformat(str(birth_date)[:10]).date()
    except (ValueError, TypeError):
        return "unknown"
    age = today.year - b.year - ((today.month, today.day) < (b.month, b.day))
    lo = (age // 10) * 10
    return f"{lo}-{lo + 9}"


def _shift_days(pseudonym: str) -> int:
    # Deterministic offset in [-183, 183] days derived from the pseudonym.
    return (sum(ord(c) for c in pseudonym) % 367) - 183


def _shift_observations(observations: list[dict[str, Any]], offset: int) -> list[dict[str, Any]]:
    out = []
    for obs in observations:
        o = dict(obs)
        raw = obs.get("effectiveDateTime")
        try:
            d = datetime.fromisoformat(str(raw)[:10]).date() + timedelta(days=offset)
            o["effectiveDateTime"] = d.isoformat()
        except (ValueError, TypeError):
            pass
        out.append(o)
    return out


def _scrub_names(text: str | None, demo: dict[str, Any]) -> str | None:
    if not text:
        return text
    for entry in demo.get("name", []) or []:
        for part in [entry.get("family", "")] + list(entry.get("given", []) or []):
            if part:
                text = text.replace(part, "[REDACTED]")
    return text
