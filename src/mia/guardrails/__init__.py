"""Five-step guardrail pipeline (spec §5).

G1 Schema & Contract  · G2 PHI & Privacy · G3 Safety & Scope
G4 Grounding & Hallucination · G5 Audience & Output Policy

`guardrail_gate` runs the enabled steps in order between every agent hop,
short-circuits on a hard failure, records each verdict in the envelope's
`guardrail_status` and the audit log, and returns a routing decision.
"""
from .base import (
    GateAction,
    GateOutcome,
    GuardrailContext,
    GuardrailResult,
)
from .gate import guardrail_gate

__all__ = [
    "GateAction",
    "GateOutcome",
    "GuardrailContext",
    "GuardrailResult",
    "guardrail_gate",
]
