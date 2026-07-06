"""Model routing, cost & latency engineering (spec §12).

Routing policy: cheap/small models for Perception, de-identifier assist, schema
repair and guardrail LLM checks; a frontier model only for the ClinicalReasoner and
Critic; embeddings per corpus. The policy is data, exposed here and echoed into the
run summary so it is auditable ("small models visibly assigned to Perception").

Because the offline system does not call a paid LLM, costs are *estimated* from
text size and the per-tier price table — enough to report cost-per-insight and
per-layer latency in the demo/eval, and to enforce a per-request budget ceiling.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Layer -> model tier. Frontier reserved for the hardest reasoning (spec §12).
ROUTING_POLICY: dict[str, str] = {
    "perception": "small",
    "reasoning.retrieval_planner": "small",
    "reasoning.clinical_reasoner": "frontier",
    "reasoning.critic": "frontier",
    "reasoning.personalisation": "small",
    "reasoning": "frontier",         # default for the layer
    "action": "small",
    "guardrail": "small",
    "schema_repair": "small",
}

# Illustrative blended $/1K tokens by tier (documented target models in config).
_PRICE_PER_1K = {"small": 0.0008, "frontier": 0.015, "embedding": 0.0001}

# Rough model ids per tier (Claude family; see config.llm.model).
TIER_MODEL = {"small": "claude-haiku-4-5", "frontier": "claude-opus-4-8"}


def model_for(key: str) -> str:
    return ROUTING_POLICY.get(key, ROUTING_POLICY.get(key.split(".")[0], "small"))


@dataclass
class CostMeter:
    """Estimates tokens + USD per layer and enforces a per-request ceiling (spec §12)."""
    usd_ceiling: float = 0.50
    tokens: dict[str, int] = field(default_factory=dict)
    usd: dict[str, float] = field(default_factory=dict)
    latency_ms: dict[str, float] = field(default_factory=dict)

    def record(self, layer: str, text_len: int, tier: str, latency_ms: float = 0.0) -> None:
        toks = max(1, text_len // 4)         # ~4 chars/token heuristic
        cost = toks / 1000.0 * _PRICE_PER_1K.get(tier, _PRICE_PER_1K["small"])
        self.tokens[layer] = self.tokens.get(layer, 0) + toks
        self.usd[layer] = round(self.usd.get(layer, 0.0) + cost, 6)
        self.latency_ms[layer] = round(self.latency_ms.get(layer, 0.0) + latency_ms, 3)

    @property
    def total_usd(self) -> float:
        return round(sum(self.usd.values()), 6)

    @property
    def total_tokens(self) -> int:
        return sum(self.tokens.values())

    def over_budget(self) -> bool:
        return self.total_usd > self.usd_ceiling

    def summary(self) -> dict[str, Any]:
        return {"cost_per_insight_usd": self.total_usd, "total_tokens": self.total_tokens,
                "per_layer_usd": dict(self.usd), "per_layer_latency_ms": dict(self.latency_ms),
                "routing": {k: TIER_MODEL.get(v, v) for k, v in _visible_routing().items()}}


def _visible_routing() -> dict[str, str]:
    return {"perception": ROUTING_POLICY["perception"],
            "reasoning.clinical_reasoner": ROUTING_POLICY["reasoning.clinical_reasoner"],
            "reasoning.critic": ROUTING_POLICY["reasoning.critic"],
            "action": ROUTING_POLICY["action"],
            "guardrail": ROUTING_POLICY["guardrail"]}
