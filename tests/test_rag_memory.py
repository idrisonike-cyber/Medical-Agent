"""RAG + memory tests (spec §4, §3.4, §16 acceptance criteria)."""
from __future__ import annotations

from datetime import date

import pytest

from mia.rag import (
    ChunkingConfig,
    VectorIndex,
    chunk_document,
    recency_filter,
    retrieve,
    scan_stale,
)
from mia.rag.chunking import _segment_units, split_children
from mia.memory import EpisodicMemory, EpisodicRecord, Exemplar, MemoryAccessDenied, MemoryRouter
from mia.memory.reid import make_pseudonym


_GUIDELINE = {
    "id": "doc-diabetes",
    "source": "guideline",
    "doc_type": "guideline",
    "evidence_tier": "A",
    "date": "2024-01-01",
    "audience": ["patient", "hospital"],
    "text": (
        "LIFESTYLE MANAGEMENT\n"
        "Regular physical activity improves glycaemic control in type 2 diabetes. "
        "Aerobic exercise of 150 minutes per week is recommended. "
        "Dietary changes reduce HbA1c over time.\n\n"
        "DOSAGE TABLE\n"
        "| Drug | Dose |\n"
        "| Metformin | 500 mg twice daily |\n"
        "| Lisinopril | 10 mg once daily |\n"
        "Reference range for HbA1c is 4.0 - 5.6 percent.\n"
    ),
}


def test_chunking_produces_parents_and_children():
    chunks = chunk_document(_GUIDELINE)
    parents = [c for c in chunks if c.level == "parent"]
    children = [c for c in chunks if c.level == "child"]
    assert parents and children
    # Every child links to a real parent (small-to-big precondition).
    pids = {p.id for p in parents}
    assert all(c.parent_id in pids for c in children)


def test_table_and_dosage_never_split():
    units = _segment_units(_GUIDELINE["text"])
    # The 2-row table must survive as ONE atomic unit.
    table_units = [u for u in units if u.count("|") >= 4 and "\n" in u]
    assert table_units, "table rows should be grouped into one atomic block"
    # Dosage lines stay whole.
    assert any("500 mg twice daily" in u for u in units)
    # Reference range kept atomic (not split around the hyphen).
    assert any("4.0 - 5.6" in u for u in units)


def test_child_chunks_respect_atomic_units():
    cfg = ChunkingConfig(child_target_tokens=8)  # force many splits
    children = split_children(_GUIDELINE["text"], cfg, embedder=VectorIndex().embedder)
    # No child should split a table row apart from its siblings mid-row.
    for ch in children:
        # a child containing a pipe should contain a complete row (even count of pipes minimally)
        if "|" in ch:
            assert "Drug" in ch or "Metformin" in ch or "Lisinopril" in ch


def test_hybrid_retrieval_returns_parent_for_child_match():
    idx = VectorIndex(corpus_version="v1")
    idx.index_documents([_GUIDELINE])
    hits = retrieve(idx, "physical activity exercise glycaemic control")
    assert hits
    top = hits[0]
    # Matched a child but got the parent text back (small-to-big).
    assert top.child.level == "child"
    assert top.parent is not None
    assert top.evidence_id.startswith("rag:")


def test_recency_filter_demotes_stale():
    stale_doc = {**_GUIDELINE, "id": "old", "date": "2010-01-01"}
    idx = VectorIndex()
    idx.index_documents([stale_doc])
    today = date(2025, 1, 1)
    # Nothing survives a 3-year window.
    hits = retrieve(idx, "physical activity", filters=[recency_filter(today, 1095)])
    assert hits == []
    # Freshness scan flags them for re-index.
    assert len(scan_stale(idx.chunks, today, 1095)) == len(idx.chunks)


def test_source_weight_reranks():
    idx = VectorIndex()
    idx.index_documents([_GUIDELINE])
    base = retrieve(idx, "diet HbA1c")
    boosted = retrieve(idx, "diet HbA1c", source_weights={"guideline": 5.0})
    assert boosted[0].score > base[0].score


# --------------------------------------------------------------------------- #
# Memory
# --------------------------------------------------------------------------- #
def test_pseudonym_is_stable_and_opaque():
    a = make_pseudonym("patient-001")
    b = make_pseudonym("patient-001")
    assert a == b and a.startswith("PSN-") and "patient-001" not in a


def test_episodic_history_and_preferences():
    mem = EpisodicMemory()
    mem.append(EpisodicRecord("PSN-x", "preference", {"language": "es"}))
    mem.append(EpisodicRecord("PSN-x", "insight", {"text": "prior"}))
    assert mem.preferences("PSN-x") == {"language": "es"}
    assert len(mem.history("PSN-x", "insight")) == 1


def test_router_blocks_phi_read_from_reasoning():
    router = MemoryRouter()
    router.pseudonymize("patient-001", layer="perception")  # allowed
    with pytest.raises(MemoryAccessDenied):
        router.reidentify("PSN-anything", layer="reasoning")  # denied by policy


def test_router_allows_phi_read_from_delivery():
    router = MemoryRouter()
    psn = router.pseudonymize("patient-002", layer="perception")
    real = router.reidentify(psn, layer="action")
    assert real == "patient-002"


def test_exemplar_retrieval_is_audience_scoped():
    router = MemoryRouter()
    router.add_exemplar(Exemplar("patient", "diabetes lifestyle advice", "Walk 30 min daily."))
    router.add_exemplar(Exemplar("hospital", "diabetes clinical summary", "HbA1c trending up."))
    ex = router.top_exemplars("diabetes lifestyle", "patient", k=3)
    assert ex and ex[0].audience == "patient"
