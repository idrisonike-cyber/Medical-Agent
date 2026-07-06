"""RAG package: structure-aware chunking, hybrid retrieval, freshness (spec §4)."""
from __future__ import annotations

from .chunking import Chunk, ChunkingConfig, chunk_document, estimate_tokens
from .freshness import (
    FreshnessReport,
    FreshnessWatcher,
    audience_filter,
    evidence_tier_filter,
    recency_filter,
    scan_stale,
)
from .indexer import VectorIndex
from .retriever import RetrievalConfig, RetrievedContext, retrieve

__all__ = [
    "Chunk", "ChunkingConfig", "chunk_document", "estimate_tokens",
    "VectorIndex", "RetrievalConfig", "RetrievedContext", "retrieve",
    "recency_filter", "evidence_tier_filter", "audience_filter", "scan_stale",
    "FreshnessWatcher", "FreshnessReport",
]
