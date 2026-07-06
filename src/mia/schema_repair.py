"""SchemaRepairAgent + dead-letter queue (spec §2).

When an envelope fails validation, an LLM (temperature 0) is asked to coerce the
output back to the schema. Max 2 attempts, then the envelope is dead-lettered and
an audit event is written.

In this mock-first cut the "LLM" is a deterministic coercion pass (`MockLLM`) so
tests are reproducible offline. Swap in a real provider by implementing
`AbstractLLM.coerce_to_schema` — see README.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from pydantic import BaseModel, TypeAdapter, ValidationError
from pydantic_core import PydanticUndefined

from .envelopes import (
    AgentEnvelope,
    EnvelopeError,
    EnvelopeValidationError,
    Verdict,
    data_schema_for,
    validate_envelope,
)


# --------------------------------------------------------------------------- #
# LLM interface (mock-only in this cut)
# --------------------------------------------------------------------------- #
class AbstractLLM:
    """Provider-agnostic seam. Real adapters (e.g. Claude, temp 0) implement this."""

    def coerce_to_schema(self, data: dict[str, Any], schema: type[BaseModel]) -> dict[str, Any]:
        raise NotImplementedError


class MockLLM(AbstractLLM):
    """Deterministic schema coercion — stands in for a temp-0 repair LLM.

    Strategy: keep known fields, drop unknown ones, and fill missing required
    fields from the model's declared defaults. This is intentionally conservative
    (never fabricates clinical values) — the safest option for patient wellbeing.
    """

    def coerce_to_schema(self, data: dict[str, Any], schema: type[BaseModel]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, fld in schema.model_fields.items():
            alias = fld.alias or name
            present = name in data or alias in data
            if present:
                value = data.get(name, data.get(alias))
                # Keep the supplied value ONLY if it already satisfies the field's
                # type. A present-but-wrong-typed value (e.g. a str where a list is
                # expected) is dropped and replaced by the field's safe default.
                try:
                    TypeAdapter(fld.annotation).validate_python(value)
                    out[name] = value
                    continue
                except ValidationError:
                    pass  # fall through to the declared default (no fabrication)
            # Fill only from the model's declared default / factory. A required
            # field with no default is left MISSING so validation fails loudly —
            # we never invent clinical values.
            if fld.default_factory is not None:  # type: ignore[truthy-function]
                out[name] = fld.default_factory()  # type: ignore[misc]
            elif fld.default is not PydanticUndefined and fld.default is not None:
                out[name] = fld.default
            # else: leave missing (required-no-default) or absent (optional None).
        return out


# --------------------------------------------------------------------------- #
# Dead-letter queue
# --------------------------------------------------------------------------- #
@dataclass
class DeadLetter:
    envelope: AgentEnvelope
    reason: str
    attempts: int


@dataclass
class DeadLetterQueue:
    items: list[DeadLetter] = field(default_factory=list)

    def add(self, envelope: AgentEnvelope, reason: str, attempts: int) -> DeadLetter:
        dl = DeadLetter(envelope=envelope, reason=reason, attempts=attempts)
        self.items.append(dl)
        return dl

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.items)


# --------------------------------------------------------------------------- #
# Repair agent
# --------------------------------------------------------------------------- #
@dataclass
class RepairResult:
    ok: bool
    envelope: AgentEnvelope
    attempts: int
    dead_letter: Optional[DeadLetter] = None


class SchemaRepairAgent:
    def __init__(
        self,
        llm: Optional[AbstractLLM] = None,
        dlq: Optional[DeadLetterQueue] = None,
        max_attempts: int = 2,
    ) -> None:
        self.llm = llm or MockLLM()
        # NB: an empty DeadLetterQueue is falsy (len == 0), so `dlq or ...` would
        # silently discard a caller-supplied queue. Use an explicit None check.
        self.dlq = dlq if dlq is not None else DeadLetterQueue()
        self.max_attempts = max_attempts

    def repair(self, env: AgentEnvelope, error: EnvelopeValidationError) -> RepairResult:
        """Attempt to coerce a failing envelope back to schema (<=max_attempts)."""
        schema = data_schema_for(env.sender.agent, env.recipient.agent)
        attempts = 0
        last_err = error
        # Mutate the caller's envelope in place so its terminal guardrail state
        # (PASS on success handled via the fresh `fixed` copy; FAIL below) and any
        # coercion are observable to the orchestrator that owns it.
        work = env

        while attempts < self.max_attempts:
            attempts += 1
            if schema is not None:
                work.payload.data = self.llm.coerce_to_schema(work.payload.data, schema)
            try:
                fixed = validate_envelope(work)
                fixed.guardrail_status.g1_schema = Verdict.PASS
                return RepairResult(ok=True, envelope=fixed, attempts=attempts)
            except EnvelopeValidationError as exc:
                last_err = exc
                if schema is None:
                    break  # nothing to coerce -> no point retrying

        work.errors.append(
            EnvelopeError(
                stage="schema_repair",
                code="unrepairable",
                message="; ".join(last_err.errors)[:500],
            )
        )
        work.guardrail_status.g1_schema = Verdict.FAIL
        dl = self.dlq.add(work, reason="; ".join(last_err.errors), attempts=attempts)
        return RepairResult(ok=False, envelope=work, attempts=attempts, dead_letter=dl)
