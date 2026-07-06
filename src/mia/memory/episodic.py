"""Episodic memory (spec §3.4).

Per-patient interaction history — prior insights, stated preferences, and feedback
— keyed by the de-identified pseudonym. The in-memory store is the test/demo
default; a Postgres table keyed by pseudonym is the documented production backend.
Personalisation + the learning loop read from here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EpisodicRecord:
    pseudonym_id: str
    kind: str                         # "insight" | "preference" | "feedback" | "exemplar"
    content: dict[str, Any]
    trace_id: str | None = None


@dataclass
class EpisodicMemory:
    _by_patient: dict[str, list[EpisodicRecord]] = field(default_factory=dict)

    def append(self, rec: EpisodicRecord) -> None:
        self._by_patient.setdefault(rec.pseudonym_id, []).append(rec)

    def history(self, pseudonym_id: str, kind: str | None = None) -> list[EpisodicRecord]:
        recs = self._by_patient.get(pseudonym_id, [])
        return [r for r in recs if kind is None or r.kind == kind]

    def preferences(self, pseudonym_id: str) -> dict[str, Any]:
        prefs: dict[str, Any] = {}
        for r in self.history(pseudonym_id, "preference"):
            prefs.update(r.content)
        return prefs
