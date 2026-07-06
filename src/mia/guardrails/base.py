"""Shared types + helpers for the guardrail pipeline."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Optional

from ..audit import AuditLog
from ..config import Settings, get_settings
from ..envelopes import AgentEnvelope, Verdict


class GateAction(str, Enum):
    """What the orchestrator should do after a gate run."""
    CONTINUE = "continue"           # all good, proceed to next hop
    REPAIR = "repair"               # route to SchemaRepairAgent (G1)
    ESCALATE = "escalate"           # red flag -> human review queue (G3)
    BOUNCE_REASONING = "bounce_reasoning"  # too much stripped -> redo reasoning (G4)
    REJECT = "reject"               # hard block -> dead-letter / safe fallback


# Ordering used when multiple gates want different follow-ups (most severe wins).
_ACTION_SEVERITY = {
    GateAction.CONTINUE: 0,
    GateAction.REPAIR: 1,
    GateAction.BOUNCE_REASONING: 2,
    GateAction.ESCALATE: 3,
    GateAction.REJECT: 4,
}


@dataclass
class GuardrailResult:
    gate: str                       # "g1".."g5"
    status_field: str               # envelope.guardrail_status field name
    verdict: Verdict
    reasons: list[str] = field(default_factory=list)
    action: GateAction = GateAction.CONTINUE
    envelope: Optional[AgentEnvelope] = None   # mutated envelope (redactions/strips)


@dataclass
class GuardrailContext:
    """Everything a gate needs beyond the envelope itself."""
    hop: str                        # "sender->recipient" label for audit
    external_call: bool = False     # is the payload about to leave the trust boundary?
    settings: Settings = field(default_factory=get_settings)
    audit: AuditLog = field(default_factory=AuditLog)
    # Optional per-hop scoping: run only these gate ids (e.g. {"g1","g2","g3"} for
    # internal perception hops where audience-output policy G5 doesn't yet apply).
    # None => use the enabled set from config (all five by default).
    gates: Optional[frozenset[str]] = None


@dataclass
class GateOutcome:
    accepted: bool
    envelope: AgentEnvelope
    action: GateAction
    results: list[GuardrailResult] = field(default_factory=list)

    @property
    def reasons(self) -> list[str]:
        out: list[str] = []
        for r in self.results:
            out.extend(f"[{r.gate}] {msg}" for msg in r.reasons)
        return out


def worst_action(actions: Iterable[GateAction]) -> GateAction:
    return max(actions, key=lambda a: _ACTION_SEVERITY[a], default=GateAction.CONTINUE)


# --------------------------------------------------------------------------- #
# Content helpers shared by G2/G3/G5
# --------------------------------------------------------------------------- #
def iter_strings(obj: Any) -> Iterable[str]:
    """Yield every string found anywhere in a nested dict/list structure."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from iter_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from iter_strings(v)


def all_text(env: AgentEnvelope) -> str:
    """Concatenate all free-text-ish content in an envelope's payload for scanning."""
    return "\n".join(iter_strings(env.payload.data))


def redact_in_place(obj: Any, patterns: list[re.Pattern[str]]) -> tuple[Any, int]:
    """Recursively replace pattern matches with [REDACTED]; returns (obj, n_redacted)."""
    count = 0
    if isinstance(obj, str):
        redacted = obj
        for pat in patterns:
            redacted, n = pat.subn("[REDACTED]", redacted)
            count += n
        return redacted, count
    if isinstance(obj, dict):
        for k, v in obj.items():
            obj[k], n = redact_in_place(v, patterns)
            count += n
        return obj, count
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            obj[i], n = redact_in_place(v, patterns)
            count += n
        return obj, count
    return obj, 0
