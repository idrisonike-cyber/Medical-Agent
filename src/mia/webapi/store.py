"""SQLite-backed persistence for the clinician-review queue.

The review-queue *metadata* (which runs are paused, their draft/evidence/gate-log
payload, and resolution status) is stored here so the queue survives a backend
restart. The paused graph *state* itself is persisted separately by the LangGraph
``AsyncSqliteSaver`` checkpointer (keyed by ``thread_id``); together they let a run
that was interrupted in one process be listed and resumed in another.

Caveat: the shared ``Deps`` (audit log, episodic memory, learned exemplars) uses
in-memory backends in this cut, so those reset on restart even though the queue and
checkpoint do not. Point ``memory.episodic_backend`` / ``audit_backend`` at postgres
(config.yaml) for full durability.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any, Optional

from ..hitl.review import ReviewItem

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
    review_id   TEXT PRIMARY KEY,
    thread_id   TEXT NOT NULL,
    trace_id    TEXT,
    audience    TEXT,
    kind        TEXT,
    status      TEXT NOT NULL DEFAULT 'pending',
    payload     TEXT NOT NULL,
    result      TEXT
);
"""


class ReviewStore:
    def __init__(self, path: str = ".mia_reviews.sqlite") -> None:
        # check_same_thread=False: FastAPI may serve requests on a threadpool.
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def upsert(self, item: ReviewItem) -> None:
        self._conn.execute(
            "INSERT INTO reviews (review_id, thread_id, trace_id, audience, kind, status, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(review_id) DO UPDATE SET status=excluded.status, payload=excluded.payload",
            (item.review_id, item.thread_id, item.trace_id, item.audience, item.kind,
             item.status, json.dumps(item.payload)),
        )
        self._conn.commit()

    def mark_resolved(self, review_id: str, result: dict[str, Any]) -> None:
        self._conn.execute(
            "UPDATE reviews SET status='resolved', result=? WHERE review_id=?",
            (json.dumps(result, default=str), review_id),
        )
        self._conn.commit()

    def get(self, review_id: str) -> Optional[ReviewItem]:
        row = self._conn.execute(
            "SELECT * FROM reviews WHERE review_id=?", (review_id,)).fetchone()
        return _row_to_item(row) if row else None

    def list_pending(self) -> list[ReviewItem]:
        rows = self._conn.execute(
            "SELECT * FROM reviews WHERE status='pending' ORDER BY rowid").fetchall()
        return [_row_to_item(r) for r in rows]

    def close(self) -> None:
        self._conn.close()


def _row_to_item(row: sqlite3.Row) -> ReviewItem:
    return ReviewItem(
        review_id=row["review_id"], thread_id=row["thread_id"], trace_id=row["trace_id"],
        audience=row["audience"], kind=row["kind"], status=row["status"],
        payload=json.loads(row["payload"]),
    )
