"""Index the default clinical corpus into the RAG vector store (spec §7)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mia.rag import VectorIndex  # noqa: E402
from mia.rag.corpus import DEFAULT_CORPUS, seed_default_corpus  # noqa: E402


def main() -> None:
    idx = VectorIndex(corpus_version="v1")
    n_children = seed_default_corpus(idx)
    print(f"Indexed {len(DEFAULT_CORPUS)} documents -> {len(idx.parents)} parent chunks, "
          f"{n_children} child chunks (corpus_version={idx.corpus_version}).")
    for doc in DEFAULT_CORPUS:
        print(f"  {doc['id']:32s} source={doc['source']:16s} tier={doc['evidence_tier']}")


if __name__ == "__main__":
    main()
