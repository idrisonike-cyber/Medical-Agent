"""Shared scaffolding for layer agents (spec §3).

``Deps`` bundles the services every agent needs (toolbox, memory router, audit,
settings, and the reproducible ``today``). ``LayerAgent`` is the async base: each
agent consumes an envelope and returns the envelope for the next hop. The graph
layer (step 8) wraps these into LangGraph nodes; here they are plain async callables
so the whole pipeline runs and is testable without LangGraph installed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from ..audit import AuditLog
from ..config import Settings, get_settings
from ..envelopes import AgentEnvelope, AgentRef, Layer
from ..feedback import FeedbackStore
from ..memory import MemoryRouter
from ..tools import Toolbox, build_toolbox


@dataclass
class Deps:
    settings: Settings = field(default_factory=get_settings)
    audit: AuditLog = field(default_factory=AuditLog)
    tools: Toolbox = None  # type: ignore[assignment]
    memory: MemoryRouter = None  # type: ignore[assignment]
    today: date = field(default_factory=lambda: date(2025, 7, 1))
    seed_corpus: bool = True     # index the default RAG corpus so reasoning can retrieve
    delivered: list = field(default_factory=list)   # DeliveryAgent's insights sink (mock DB)
    review_decisions: list = field(default_factory=list)  # HITL reviewer audit trail (spec §9)
    minted_eval_cases: list = field(default_factory=list)  # eval cases auto-minted from rejections
    feedback: FeedbackStore = field(default_factory=FeedbackStore)  # feedback loops (spec §13)

    def __post_init__(self) -> None:
        if self.tools is None:
            self.tools = build_toolbox(self.settings, audit=self.audit)
        if self.memory is None:
            self.memory = MemoryRouter(settings=self.settings, audit=self.audit)
        if self.seed_corpus and not self.memory.ltm.index.chunks:
            from ..rag.corpus import seed_default_corpus
            seed_default_corpus(self.memory.ltm.index)


class LayerAgent:
    """Base async agent. Subclasses set name/layer and implement ``handle``."""

    name: str = "agent"
    layer: Layer = Layer.ORCHESTRATOR

    def ref(self) -> AgentRef:
        return AgentRef(agent=self.name, layer=self.layer)

    async def run(self, env: AgentEnvelope, deps: Deps) -> AgentEnvelope:
        deps.audit.write(trace_id=env.trace_id, kind="transition", actor=self.name,
                         verdict="enter", detail={"task": env.payload.task})
        out = await self.handle(env, deps)
        deps.audit.write(trace_id=env.trace_id, kind="transition", actor=self.name,
                         verdict="exit", detail={"recipient": out.recipient.agent})
        return out

    async def handle(self, env: AgentEnvelope, deps: Deps) -> AgentEnvelope:
        raise NotImplementedError
