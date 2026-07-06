"""Tool registry (spec §6).

``build_toolbox`` wires every MedicalTool with a shared audit log + semantic cache
and the run-mode from config. Agents pull tools by name from the returned dict, so
the graph never hard-codes a concrete integration.
"""
from __future__ import annotations

from typing import Optional

from ..audit import AuditLog
from ..config import Settings, get_settings
from .base import CircuitBreaker, MedicalTool, ToolError, ToolResult, TransientToolError
from .cache import SemanticCache
from .medical import (
    CentralDBQuery,
    DrugInteractions,
    HumanReviewEnqueue,
    ICD10Map,
    LoincLookup,
    OpenFDAEvents,
    OpenFDALabel,
    PubMedSearch,
    RxNormLookup,
    SnomedMap,
    UMLSLookup,
)

_TOOL_CLASSES: list[type[MedicalTool]] = [
    CentralDBQuery, UMLSLookup, SnomedMap, ICD10Map, RxNormLookup, DrugInteractions,
    PubMedSearch, OpenFDALabel, OpenFDAEvents, LoincLookup, HumanReviewEnqueue,
]


class Toolbox(dict):
    """Name -> MedicalTool, with the shared human-review queue exposed for HITL."""

    @property
    def review_queue(self) -> list:
        return self["human_review_enqueue"].queue  # type: ignore[attr-defined]


def build_toolbox(
    settings: Optional[Settings] = None,
    *,
    audit: Optional[AuditLog] = None,
    cache: Optional[SemanticCache] = None,
) -> Toolbox:
    settings = settings or get_settings()
    audit = audit or AuditLog()
    cache = cache if cache is not None else SemanticCache()
    mock = settings.mock_mode

    box = Toolbox()
    for cls in _TOOL_CLASSES:
        box[cls.name] = cls(mock_mode=mock, cache=cache, audit=audit, breaker=CircuitBreaker())
    return box


__all__ = [
    "MedicalTool", "ToolResult", "ToolError", "TransientToolError", "CircuitBreaker",
    "SemanticCache", "Toolbox", "build_toolbox",
]
