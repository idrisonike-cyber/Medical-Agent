"""In-memory vector index over hierarchical chunks (spec §4).

The production backend is Qdrant/pgvector; this offline index stores child + parent
chunks, their dense vectors, a sparse term index for BM25, and a parent lookup so
the retriever can do small-to-big (match child, return parent). It also tracks a
``corpus_version`` snapshot so every insight can record what corpus it was built
from (spec §13).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from ..embeddings import Embedder, MockEmbedder
from .chunking import Chunk, ChunkingConfig, chunk_document


@dataclass
class VectorIndex:
    embedder: Embedder = field(default_factory=MockEmbedder)
    corpus_version: str = "v1"

    chunks: dict[str, Chunk] = field(default_factory=dict)
    vectors: dict[str, list[float]] = field(default_factory=dict)     # child id -> vec
    parents: dict[str, Chunk] = field(default_factory=dict)           # parent id -> parent
    # Sparse index for BM25 over children.
    _df: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _doc_terms: dict[str, dict[str, int]] = field(default_factory=dict)
    _doclen: dict[str, int] = field(default_factory=dict)
    _avg_len: float = 0.0

    def add_chunks(self, chunks: Iterable[Chunk]) -> None:
        for ch in chunks:
            if ch.level == "parent":
                self.parents[ch.id] = ch
                continue
            self.chunks[ch.id] = ch
            self.vectors[ch.id] = self.embedder.embed(ch.text)
            terms = _term_freqs(ch.text)
            self._doc_terms[ch.id] = terms
            self._doclen[ch.id] = sum(terms.values())
            for t in terms:
                self._df[t] += 1
        if self._doclen:
            self._avg_len = sum(self._doclen.values()) / len(self._doclen)

    def index_documents(
        self, docs: list[dict[str, Any]], cfg: Optional[ChunkingConfig] = None
    ) -> int:
        n = 0
        for doc in docs:
            doc.setdefault("corpus_version", self.corpus_version)
            chunks = chunk_document(doc, cfg, self.embedder)
            self.add_chunks(chunks)
            n += len([c for c in chunks if c.level == "child"])
        return n

    def parent_of(self, child_id: str) -> Optional[Chunk]:
        ch = self.chunks.get(child_id)
        if ch is None or ch.parent_id is None:
            return None
        return self.parents.get(ch.parent_id)

    # -- scoring primitives used by the retriever -------------------------- #
    def bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> dict[str, float]:
        q_terms = list(_term_freqs(query).keys())
        N = max(1, len(self.chunks))
        scores: dict[str, float] = defaultdict(float)
        for t in q_terms:
            df = self._df.get(t, 0)
            if df == 0:
                continue
            idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
            for cid, terms in self._doc_terms.items():
                tf = terms.get(t, 0)
                if tf == 0:
                    continue
                dl = self._doclen[cid]
                denom = tf + k1 * (1 - b + b * dl / (self._avg_len or 1))
                scores[cid] += idf * (tf * (k1 + 1)) / denom
        return dict(scores)

    def dense_scores(self, query: str) -> dict[str, float]:
        from ..embeddings import cosine
        qv = self.embedder.embed(query)
        return {cid: cosine(qv, v) for cid, v in self.vectors.items()}


def _term_freqs(text: str) -> dict[str, int]:
    tf: dict[str, int] = defaultdict(int)
    for tok in text.lower().split():
        tok = "".join(ch for ch in tok if ch.isalnum())
        if tok:
            tf[tok] += 1
    return dict(tf)
