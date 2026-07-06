"""Long-term semantic memory (spec §3.4).

Wraps the RAG ``VectorIndex`` (clinical guidelines, drug monographs, patient-
education corpus, de-identified historical insights) and a curated few-shot
exemplar store fed by the HITL learning loop. Composer/Personalisation retrieve
top-k reviewed exemplars here at generation time (spec §9).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ..embeddings import Embedder, MockEmbedder, cosine
from ..rag.indexer import VectorIndex


@dataclass
class Exemplar:
    audience: str
    prompt_context: str
    approved_text: str
    reason_codes: list[str] = field(default_factory=list)


@dataclass
class LongTermMemory:
    index: VectorIndex = field(default_factory=VectorIndex)
    embedder: Embedder = field(default_factory=MockEmbedder)
    _exemplars: list[tuple[list[float], Exemplar]] = field(default_factory=list)

    def add_exemplar(self, ex: Exemplar) -> None:
        self._exemplars.append((self.embedder.embed(ex.prompt_context), ex))

    def top_exemplars(self, context: str, audience: str, k: int = 3) -> list[Exemplar]:
        qv = self.embedder.embed(context)
        scored = [
            (cosine(qv, vec), ex)
            for vec, ex in self._exemplars
            if ex.audience == audience
        ]
        scored.sort(key=lambda t: t[0], reverse=True)
        return [ex for _, ex in scored[:k]]
