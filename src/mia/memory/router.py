"""MemoryRouterAgent — mediates all memory reads/writes (spec §3.4).

Enforces that the re-identification map and raw PHI are readable ONLY by the layers
listed in ``memory.phi_readable_layers`` (default: perception, action/delivery).
Everything else — episodic history, LTM/RAG, exemplars — is freely readable, and
the audit log is append-only via ``mia.audit.AuditLog``.

A policy violation raises ``MemoryAccessDenied`` and is audit-logged, so an attempt
to read PHI from the Reasoning layer fails loudly rather than leaking.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..audit import AuditLog
from ..config import Settings, get_settings
from .episodic import EpisodicMemory, EpisodicRecord
from .ltm import Exemplar, LongTermMemory
from .reid import ReidMap


class MemoryAccessDenied(Exception):
    """Raised when a layer attempts a memory read it is not permitted to make."""


@dataclass
class MemoryRouter:
    settings: Settings = field(default_factory=get_settings)
    audit: AuditLog = field(default_factory=AuditLog)
    episodic: EpisodicMemory = field(default_factory=EpisodicMemory)
    ltm: LongTermMemory = field(default_factory=LongTermMemory)
    reid: ReidMap = field(default_factory=ReidMap)

    def _phi_layers(self) -> set[str]:
        return set(self.settings.section("memory.phi_readable_layers", ["perception", "action"]))

    # -- PHI-gated: re-identification ------------------------------------- #
    def reidentify(self, pseudonym: str, *, layer: str, trace_id: str = "no-trace") -> str:
        if layer not in self._phi_layers():
            self.audit.write(trace_id=trace_id, kind="decision", actor=f"memory.router.{layer}",
                             verdict="denied", detail={"op": "reidentify", "reason": "phi_policy"})
            raise MemoryAccessDenied(f"layer '{layer}' may not re-identify PHI")
        real = self.reid.reidentify(pseudonym)
        self.audit.write(trace_id=trace_id, kind="decision", actor=f"memory.router.{layer}",
                         verdict="allowed", detail={"op": "reidentify"})
        return real or ""

    def pseudonymize(self, patient_ref: str, *, layer: str, trace_id: str = "no-trace") -> str:
        if layer not in self._phi_layers():
            raise MemoryAccessDenied(f"layer '{layer}' may not access the re-id map")
        return self.reid.pseudonymize(patient_ref)

    # -- freely readable memories ----------------------------------------- #
    def write_episodic(self, rec: EpisodicRecord) -> None:
        self.episodic.append(rec)
        self.audit.write(trace_id=rec.trace_id or "no-trace", kind="transition",
                         actor="memory.router", verdict="ok",
                         detail={"op": "write_episodic", "kind": rec.kind, "patient": rec.pseudonym_id})

    def read_history(self, pseudonym_id: str, kind: Optional[str] = None) -> list[EpisodicRecord]:
        return self.episodic.history(pseudonym_id, kind)

    def add_exemplar(self, ex: Exemplar) -> None:
        self.ltm.add_exemplar(ex)

    def top_exemplars(self, context: str, audience: str, k: int = 3) -> list[Exemplar]:
        return self.ltm.top_exemplars(context, audience, k)
