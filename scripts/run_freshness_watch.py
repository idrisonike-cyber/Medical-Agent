"""Run the corpus freshness watcher once (spec §7, §13).

In production this is a scheduled job that polls guideline feeds (NICE/AHA/WHO),
flags superseded chunks, re-indexes updates under a bumped corpus version, and
demotes stale sources in retrieval scoring.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mia.rag import FreshnessWatcher, VectorIndex  # noqa: E402
from mia.rag.corpus import DEFAULT_CORPUS, seed_default_corpus  # noqa: E402


def main() -> None:
    idx = VectorIndex(corpus_version="v1")
    seed_default_corpus(idx)
    watcher = FreshnessWatcher(idx)

    updated = [{**DEFAULT_CORPUS[0], "date": "2025-06-01",
                "text": "PHYSICAL ACTIVITY\nUpdated 2025 guidance: 150-300 minutes/week."}]
    report = watcher.run(today=date(2025, 7, 1), stale_after_days=1095,
                         source_feed={DEFAULT_CORPUS[0]["id"]: "2025-06-01"},
                         updated_docs=updated)
    print("Freshness watcher report:")
    print(f"  stale chunks flagged : {len(report.stale_chunk_ids)}")
    print(f"  superseded docs      : {report.superseded_doc_ids}")
    print(f"  re-indexed children  : {report.reindexed_children}")
    print(f"  new corpus version   : {report.new_corpus_version or idx.corpus_version}")
    print(f"  demoted sources      : {report.demoted_sources}")


if __name__ == "__main__":
    main()
