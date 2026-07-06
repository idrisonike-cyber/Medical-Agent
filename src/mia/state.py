"""GraphState — the LangGraph working-memory object (spec §3.4 STM, §8).

Everything here is JSON-serialisable so the checkpointer can persist and resume
every run. Live services (tools, memory, audit) are NOT in the state; they are
passed at runtime via ``config["configurable"]["deps"]`` so the state stays
checkpoint-safe.
"""
from __future__ import annotations

from typing import Any, Optional, TypedDict


class GraphState(TypedDict, total=False):
    envelope: dict[str, Any]        # current AgentEnvelope (model_dump)
    audience: str
    purpose: str
    stage: str                      # supervisor | perception | reasoning | action | done | halted
    ok: bool
    escalated: bool
    halted_at: Optional[str]
    action: Optional[str]           # last gate action if halted
    reasoning_retries: int
    routing: dict[str, str]         # layer -> assigned model tier
    cost: dict[str, float]          # layer -> estimated USD
    tokens: dict[str, int]          # layer -> estimated tokens
    latency_ms: dict[str, float]    # layer -> wall-clock ms
    final: dict[str, Any]           # FinalInsight (model_dump) on success
    gate_log: list[dict[str, Any]]  # per-hop gate verdicts for the run summary
