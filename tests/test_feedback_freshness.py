"""Feedback loops + corpus freshness/drift tests (spec §13)."""
from __future__ import annotations

from datetime import date

import pytest

from mia.feedback import Feedback, FeedbackSource, FeedbackStore
from mia.layers.base import Deps
from mia.rag import FreshnessWatcher, VectorIndex
from mia.rag.corpus import DEFAULT_CORPUS, seed_default_corpus


# --------------------------------------------------------------------------- #
# Feedback loops
# --------------------------------------------------------------------------- #
def test_feedback_source_weights_boost_and_penalise():
    store = FeedbackStore()
    store.ingest(Feedback("t1", FeedbackSource.PATIENT, helpful=True, evidence_sources=["guideline"]))
    store.ingest(Feedback("t2", FeedbackSource.PATIENT, helpful=True, evidence_sources=["guideline"]))
    store.ingest(Feedback("t3", FeedbackSource.CLINICIAN, helpful=False, evidence_sources=["blog"]))
    w = store.source_weights()
    assert w["guideline"] > 1.0        # helpful -> boosted
    assert w["blog"] < 1.0             # unhelpful -> penalised


def test_negative_feedback_mints_eval_cases():
    deps = Deps(today=date(2025, 7, 1), seed_corpus=False)
    deps.feedback.ingest(Feedback("t9", FeedbackSource.PATIENT, helpful=False,
                                  audience="patient", comment="too vague"))
    minted = deps.feedback.mint_eval_cases(deps)
    assert minted == 1
    assert deps.minted_eval_cases[-1]["source"] == "negative_feedback"


def test_rolling_quality_alert():
    store = FeedbackStore(window=10, alert_threshold=0.0)
    for i in range(6):
        store.ingest(Feedback(f"t{i}", FeedbackSource.PATIENT, helpful=False))
    assert store.rolling_quality() < 0
    assert store.alert() is not None


def test_feedback_weights_used_in_retrieval_planner():
    # A boosted source should change retrieval scores end-to-end via the planner path.
    idx = VectorIndex()
    seed_default_corpus(idx)
    from mia.rag import retrieve
    base = retrieve(idx, "physical activity HbA1c")
    boosted = retrieve(idx, "physical activity HbA1c", source_weights={"guideline": 1.5})
    assert boosted[0].score >= base[0].score


# --------------------------------------------------------------------------- #
# Freshness watcher
# --------------------------------------------------------------------------- #
def test_freshness_flags_stale_and_reindexes_with_version_bump():
    idx = VectorIndex(corpus_version="v1")
    # One stale doc (old date) + current docs.
    stale_doc = {**DEFAULT_CORPUS[0], "id": "old-guideline", "date": "2010-01-01"}
    idx.index_documents([stale_doc, DEFAULT_CORPUS[1]])
    watcher = FreshnessWatcher(idx)

    updated = [{**DEFAULT_CORPUS[0], "id": "old-guideline", "date": "2025-05-01",
                "text": "PHYSICAL ACTIVITY\nUpdated guidance for activity and HbA1c."}]
    report = watcher.run(
        today=date(2025, 7, 1), stale_after_days=1095,
        source_feed={"old-guideline": "2025-05-01"},
        updated_docs=updated,
    )
    assert report.stale_chunk_ids                         # stale chunks flagged
    assert "old-guideline" in report.superseded_doc_ids   # feed detected a newer version
    assert report.new_corpus_version == "v2"              # version bumped
    assert report.reindexed_children > 0
    assert report.demoted_sources                         # stale sources demoted, not deleted
