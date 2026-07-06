"""Corpus freshness + hygiene (spec §4.6, §13).

Provides:
  * a recency metadata filter that DEMOTES (not deletes) stale chunks from
    retrieval by age threshold,
  * a stale-source scan for the freshness watcher job,
  * chunk-version bookkeeping so superseded guideline chunks can be flagged.

Dates are compared against a caller-supplied ``today`` so runs are deterministic
(no hidden clock — matches the workflow/eval reproducibility requirement).
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Optional

from .chunking import Chunk
from .retriever import Filter


def _parse_date(value: Any) -> Optional[date]:
    if not value:
        return None
    if isinstance(value, date):
        return value
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except ValueError:
        return None


def recency_filter(today: date, stale_after_days: int) -> Filter:
    """Keep chunks newer than the threshold. Chunks with no date are kept but the
    scan below flags them for review."""
    def _f(chunk: Chunk) -> bool:
        d = _parse_date(chunk.metadata.get("date"))
        if d is None:
            return True
        return (today - d).days <= stale_after_days
    return _f


def evidence_tier_filter(min_tier: str = "C") -> Filter:
    order = {"A": 3, "B": 2, "C": 1}
    floor = order.get(min_tier, 1)

    def _f(chunk: Chunk) -> bool:
        return order.get(chunk.metadata.get("evidence_tier", "C"), 1) >= floor
    return _f


def audience_filter(audience: str) -> Filter:
    def _f(chunk: Chunk) -> bool:
        aud = chunk.metadata.get("audience", ["patient", "insurer", "hospital"])
        return audience in aud if isinstance(aud, (list, tuple)) else True
    return _f


def scan_stale(index_chunks: dict[str, Chunk], today: date, stale_after_days: int) -> list[str]:
    """Return chunk ids whose source is stale or undated — input to the re-index job."""
    stale: list[str] = []
    for cid, ch in index_chunks.items():
        d = _parse_date(ch.metadata.get("date"))
        if d is None or (today - d).days > stale_after_days:
            stale.append(cid)
    return stale


# --------------------------------------------------------------------------- #
# Freshness watcher job (spec §13)
# --------------------------------------------------------------------------- #
from dataclasses import dataclass, field  # noqa: E402


@dataclass
class FreshnessReport:
    stale_chunk_ids: list[str] = field(default_factory=list)
    superseded_doc_ids: list[str] = field(default_factory=list)
    reindexed_children: int = 0
    new_corpus_version: str = ""
    demoted_sources: dict[str, float] = field(default_factory=dict)


class FreshnessWatcher:
    """Checks source feeds for updates, flags superseded chunks, re-indexes new
    versions, and demotes stale sources in retrieval scoring (spec §4.6, §13)."""

    def __init__(self, index) -> None:
        self.index = index

    def run(
        self,
        today: date,
        stale_after_days: int,
        *,
        source_feed: dict[str, str] | None = None,   # doc_id -> latest publication date
        updated_docs: list[dict] | None = None,      # fresh docs to re-index
        chunking_cfg=None,
    ) -> FreshnessReport:
        report = FreshnessReport()
        report.stale_chunk_ids = scan_stale(self.index.chunks, today, stale_after_days)

        # Which currently-indexed docs are superseded by a newer feed entry?
        source_feed = source_feed or {}
        current_dates: dict[str, date | None] = {}
        for ch in list(self.index.chunks.values()) + list(self.index.parents.values()):
            current_dates.setdefault(ch.doc_id, _parse_date(ch.metadata.get("date")))
        for doc_id, feed_date in source_feed.items():
            fd = _parse_date(feed_date)
            cur = current_dates.get(doc_id)
            if fd and (cur is None or fd > cur):
                report.superseded_doc_ids.append(doc_id)

        # Re-index updated docs under a bumped corpus version.
        if updated_docs:
            old_v = self.index.corpus_version
            new_v = _bump_version(old_v)
            for d in updated_docs:
                d["corpus_version"] = new_v
            report.reindexed_children = self.index.index_documents(updated_docs, chunking_cfg)
            self.index.corpus_version = new_v
            report.new_corpus_version = new_v

        # Demote stale sources so retrieval down-weights them (not deletion).
        stale_sources = {self.index.chunks[cid].metadata.get("source", "unknown")
                         for cid in report.stale_chunk_ids}
        report.demoted_sources = {s: 0.5 for s in stale_sources if s}
        return report


def _bump_version(v: str) -> str:
    try:
        return f"v{int(v.lstrip('v')) + 1}"
    except ValueError:
        return "v2"
