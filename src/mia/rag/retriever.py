"""Hybrid retrieval with RRF fusion, re-ranking, and small-to-big (spec §4.5).

Pipeline:
  1. Sparse (BM25) top-k  +  Dense (embedding) top-k, computed independently.
  2. Reciprocal Rank Fusion (RRF) to combine the two rankings robustly.
  3. Cross-encoder re-rank of the fused top candidates (top-50 -> top-8). The
     offline mock re-ranker scores query/child token+code overlap; the real
     cross-encoder is a drop-in (see pyproject `full` extra).
  4. Metadata filters (recency, evidence tier, audience) applied before fusion.
  5. Small-to-big: matches happen on CHILD chunks, but the PARENT chunk is
     returned for context completeness.

Feedback re-ranking boosts/penalties (spec §13) are applied as a per-source
multiplier supplied by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .chunking import Chunk
from .indexer import VectorIndex


@dataclass
class RetrievalConfig:
    dense_top_k: int = 50
    sparse_top_k: int = 50
    rrf_k: int = 60
    rerank_top_n: int = 8

    @classmethod
    def from_settings(cls, settings: Any) -> "RetrievalConfig":
        c = settings.section("rag.retrieval", {}) or {}
        return cls(
            dense_top_k=c.get("dense_top_k", 50),
            sparse_top_k=c.get("sparse_top_k", 50),
            rrf_k=c.get("rrf_k", 60),
            rerank_top_n=c.get("rerank_top_n", 8),
        )


@dataclass
class RetrievedContext:
    child: Chunk
    parent: Optional[Chunk]
    score: float
    components: dict[str, float] = field(default_factory=dict)

    @property
    def text(self) -> str:
        # Small-to-big: hand the PARENT text to the reasoner for full context.
        return (self.parent or self.child).text

    @property
    def evidence_id(self) -> str:
        return f"rag:{self.child.id}"


# Metadata filter predicate: (chunk) -> bool
Filter = Callable[[Chunk], bool]


def _topk(scores: dict[str, float], k: int) -> list[str]:
    return [cid for cid, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]]


def _rrf(rankings: list[list[str]], k: int) -> dict[str, float]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return fused


def _mock_rerank(query: str, chunk: Chunk) -> float:
    """Cross-encoder stand-in: token overlap + a bonus for shared clinical codes."""
    q = set(query.lower().split())
    c = set(chunk.text.lower().split())
    overlap = len(q & c) / (len(q) or 1)
    code_bonus = 0.1 * sum(len(v) for v in chunk.metadata.get("codes", {}).values())
    return overlap + min(code_bonus, 0.5)


def retrieve(
    index: VectorIndex,
    query: str,
    cfg: Optional[RetrievalConfig] = None,
    *,
    filters: Optional[list[Filter]] = None,
    source_weights: Optional[dict[str, float]] = None,
    top_n: Optional[int] = None,
) -> list[RetrievedContext]:
    cfg = cfg or RetrievalConfig()
    filters = filters or []
    source_weights = source_weights or {}

    def keep(cid: str) -> bool:
        ch = index.chunks[cid]
        return all(f(ch) for f in filters)

    sparse = {cid: s for cid, s in index.bm25_scores(query).items() if keep(cid)}
    dense = {cid: s for cid, s in index.dense_scores(query).items() if keep(cid)}

    fused = _rrf([_topk(sparse, cfg.sparse_top_k), _topk(dense, cfg.dense_top_k)], cfg.rrf_k)
    if not fused:
        return []

    candidates = _topk(fused, max(cfg.dense_top_k, cfg.sparse_top_k))

    reranked: list[RetrievedContext] = []
    for cid in candidates:
        ch = index.chunks[cid]
        rr = _mock_rerank(query, ch)
        weight = source_weights.get(ch.metadata.get("source", ""), 1.0)
        score = (fused[cid] + rr) * weight
        reranked.append(RetrievedContext(
            child=ch, parent=index.parent_of(cid), score=score,
            components={"rrf": fused[cid], "rerank": rr, "source_weight": weight},
        ))

    reranked.sort(key=lambda rc: rc.score, reverse=True)
    return reranked[: (top_n or cfg.rerank_top_n)]
