"""Append-only audit memory (spec §3.4, §5).

Every guardrail verdict, tool call, envelope transition, and human-review decision
is recorded here as an immutable event. Events are append-only: there is no update
or delete API. The in-memory implementation is the test/demo default; a Postgres
append-only table is the documented production backend.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _hash(payload: Any) -> str:
    """Stable content hash for request/response bodies (spec §6: request/response hashes)."""
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class AuditEvent:
    event_id: str
    trace_id: str
    at: str
    kind: str                 # guardrail | tool_call | transition | escalation | dead_letter | decision
    actor: str                # e.g. "guardrail.g2_phi" / "action.delivery"
    verdict: str | None
    detail: dict[str, Any]


@dataclass
class AuditLog:
    events: list[AuditEvent] = field(default_factory=list)

    def write(
        self,
        *,
        trace_id: str | uuid.UUID,
        kind: str,
        actor: str,
        verdict: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> AuditEvent:
        ev = AuditEvent(
            event_id=str(uuid.uuid4()),
            trace_id=str(trace_id),
            at=datetime.now(timezone.utc).isoformat(),
            kind=kind,
            actor=actor,
            verdict=verdict,
            detail=detail or {},
        )
        self.events.append(ev)
        return ev

    def for_trace(self, trace_id: str | uuid.UUID) -> list[AuditEvent]:
        tid = str(trace_id)
        return [e for e in self.events if e.trace_id == tid]

    def hash_of(self, payload: Any) -> str:
        return _hash(payload)
