"""Embedding seam (spec §4.5, §12).

Production uses a real dense model (e.g. ``text-embedding-3-large`` or a clinical
embedding model) behind ``Embedder``. The core ships a deterministic, offline
``MockEmbedder`` so the semantic cache and RAG retrieval run and are testable with
zero heavy installs — no network, no model download, fully reproducible.

The mock is a hashed bag-of-words projection: identical text embeds identically
(so the cache's exact + semantic layers both work), and text sharing many tokens
embeds close in cosine space (so near-duplicate queries hit the semantic layer).
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, Sequence, runtime_checkable

_TOKEN = re.compile(r"[a-z0-9]+")


@runtime_checkable
class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> list[float]: ...


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class MockEmbedder:
    """Deterministic hashed bag-of-words embedder (offline stand-in)."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _tokens(text):
            # Stable per-token bucket + sign from a content hash (no Python hash
            # randomisation, so results are reproducible across processes).
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            bucket = h % self.dim
            sign = 1.0 if (h >> 8) & 1 else -1.0
            vec[bucket] += sign
        return _l2_normalize(vec)


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity for equal-length (already-normalised) vectors."""
    if len(a) != len(b):
        raise ValueError("vector length mismatch")
    dot = sum(x * y for x, y in zip(a, b))
    # Inputs from MockEmbedder are unit vectors, so dot == cosine; clamp for safety.
    return max(-1.0, min(1.0, dot))
