"""Semantic cache for tool calls + RAG retrievals (spec §12).

Two layers, checked in order:
  1. Exact-match — identical normalised key returns instantly.
  2. Semantic  — cosine similarity of the key embedding vs stored keys; a hit above
     the configured threshold returns the cached value.

Entries carry a per-source TTL (source volatility differs: a drug label is stable
for months, an adverse-event feed for hours). Expired entries are ignored and
lazily evicted. A bounded LRU-ish cap prevents unbounded growth.

Time is injected via ``now_fn`` so tests are deterministic without real clocks.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..embeddings import Embedder, MockEmbedder, cosine


@dataclass
class _Entry:
    key: str
    vec: list[float]
    value: Any
    expires_at: float


@dataclass
class CacheStats:
    exact_hits: int = 0
    semantic_hits: int = 0
    misses: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.exact_hits + self.semantic_hits + self.misses
        return 0.0 if total == 0 else (self.exact_hits + self.semantic_hits) / total


class SemanticCache:
    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        *,
        threshold: float = 0.95,
        ttl_s: float = 3600.0,
        max_entries: int = 512,
        now_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.embedder = embedder or MockEmbedder()
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._now = now_fn
        self._exact: dict[str, _Entry] = {}
        self._entries: list[_Entry] = []
        self.stats = CacheStats()

    @staticmethod
    def _norm_key(key: str) -> str:
        return " ".join(key.lower().split())

    def get(self, key: str) -> Optional[Any]:
        now = self._now()
        nk = self._norm_key(key)

        # Layer 1: exact match.
        ent = self._exact.get(nk)
        if ent is not None and ent.expires_at > now:
            self.stats.exact_hits += 1
            return ent.value

        # Layer 2: semantic match over live entries.
        qv = self.embedder.embed(nk)
        best: Optional[_Entry] = None
        best_sim = self.threshold
        for e in self._entries:
            if e.expires_at <= now:
                continue
            sim = cosine(qv, e.vec)
            if sim >= best_sim:
                best_sim, best = sim, e
        if best is not None:
            self.stats.semantic_hits += 1
            return best.value

        self.stats.misses += 1
        return None

    def put(self, key: str, value: Any, *, ttl_s: Optional[float] = None) -> None:
        now = self._now()
        nk = self._norm_key(key)
        entry = _Entry(
            key=nk,
            vec=self.embedder.embed(nk),
            value=value,
            expires_at=now + (ttl_s if ttl_s is not None else self.ttl_s),
        )
        self._exact[nk] = entry
        self._entries.append(entry)
        self._evict(now)

    def _evict(self, now: float) -> None:
        # Drop expired first, then oldest-by-insertion if still over cap.
        if len(self._entries) <= self.max_entries:
            self._entries = [e for e in self._entries if e.expires_at > now]
        while len(self._entries) > self.max_entries:
            dropped = self._entries.pop(0)
            if self._exact.get(dropped.key) is dropped:
                del self._exact[dropped.key]
