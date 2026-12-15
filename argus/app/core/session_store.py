"""SQLite persistence layer for ARGUS research sessions and jobs.

Stores ResearchSession checkpoints and ResearchJob state so users can inspect
past sessions and resume interrupted/failed research jobs by unique session_id
across server restarts.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.models.session import ResearchSession

logger = logging.getLogger(__name__)

_DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "argus.db"


class SQLiteSessionStore:
    """Thread-safe SQLite store for ResearchSession and ResearchJob persistence."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        raw_path = db_path if db_path is not None else os.getenv("ARGUS_DB_PATH", str(_DEFAULT_DB_PATH))
        self.db_path = str(raw_path)
        self._lock = threading.RLock()

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS research_sessions (
                    session_id TEXT PRIMARY KEY,
                    job_id TEXT,
                    status TEXT NOT NULL,
                    current_stage TEXT NOT NULL DEFAULT 'queued',
                    question TEXT NOT NULL,
                    domain TEXT,
                    session_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS research_jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    current_stage TEXT NOT NULL DEFAULT 'queued',
                    question TEXT NOT NULL,
                    domain TEXT,
                    max_web_sources INTEGER NOT NULL,
                    routing_json TEXT NOT NULL,
                    events_json TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_updated ON research_sessions(updated_at DESC)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_updated ON research_jobs(updated_at DESC)"
            )
            self._conn.commit()

    def save_session(self, session: ResearchSession) -> None:
        """Persist or update a ResearchSession snapshot."""
        now = time.time()
        created = session.created_at.timestamp() if session.created_at else now
        updated = session.updated_at.timestamp() if session.updated_at else now
        payload = session.model_dump_json()

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO research_sessions (
                    session_id, job_id, status, current_stage,
                    question, domain, session_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    job_id = excluded.job_id,
                    status = excluded.status,
                    current_stage = excluded.current_stage,
                    question = excluded.question,
                    domain = excluded.domain,
                    session_json = excluded.session_json,
                    updated_at = excluded.updated_at
                """,
                (
                    session.id,
                    session.job_id or session.id,
                    session.status,
                    session.current_stage,
                    session.question_text,
                    session.domain,
                    payload,
                    created,
                    updated,
                ),
            )
            self._conn.commit()

    def load_session(self, session_id: str) -> Optional[ResearchSession]:
        """Load a ResearchSession by unique session_id, or return None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT session_json FROM research_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return ResearchSession.model_validate_json(row["session_json"])

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List persisted sessions ordered by most recently updated."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT session_id, job_id, status, current_stage, question, domain, created_at, updated_at
                FROM research_sessions
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_session(self, session_id: str) -> bool:
        """Delete a persisted session and its corresponding job."""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM research_sessions WHERE session_id = ?",
                (session_id,),
            )
            self._conn.execute(
                "DELETE FROM research_jobs WHERE job_id = ?",
                (session_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def save_job(self, job_data: Dict[str, Any]) -> None:
        """Persist or update a ResearchJob record."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO research_jobs (
                    job_id, status, current_stage, question, domain,
                    max_web_sources, routing_json, events_json, result_json,
                    error, cancel_requested, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status = excluded.status,
                    current_stage = excluded.current_stage,
                    routing_json = excluded.routing_json,
                    events_json = excluded.events_json,
                    result_json = excluded.result_json,
                    error = excluded.error,
                    cancel_requested = excluded.cancel_requested,
                    updated_at = excluded.updated_at
                """,
                (
                    job_data["id"],
                    job_data["status"],
                    job_data.get("current_stage", "queued"),
                    job_data["question"],
                    job_data.get("domain"),
                    int(job_data.get("max_web_sources", 2)),
                    json.dumps(job_data["routing"]),
                    json.dumps(job_data.get("events", [])),
                    json.dumps(job_data["result"]) if job_data.get("result") is not None else None,
                    job_data.get("error"),
                    1 if job_data.get("cancel_requested") else 0,
                    float(job_data["created_at"]),
                    float(job_data["updated_at"]),
                ),
            )
            self._conn.commit()

    def load_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Load a persisted ResearchJob record by job_id/session_id."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM research_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["job_id"],
            "status": row["status"],
            "current_stage": row["current_stage"],
            "question": row["question"],
            "domain": row["domain"],
            "max_web_sources": row["max_web_sources"],
            "routing": json.loads(row["routing_json"]),
            "events": json.loads(row["events_json"]),
            "result": json.loads(row["result_json"]) if row["result_json"] is not None else None,
            "error": row["error"],
            "cancel_requested": bool(row["cancel_requested"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def mark_interrupted_jobs(self) -> int:
        """Mark any queued/running jobs from a previous process as interrupted."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE research_jobs
                SET status = 'interrupted', updated_at = ?
                WHERE status IN ('queued', 'running')
                """,
                (now,),
            )
            self._conn.execute(
                """
                UPDATE research_sessions
                SET status = 'interrupted', updated_at = ?
                WHERE status IN ('active', 'queued', 'running')
                """,
                (now,),
            )
            self._conn.commit()
            return cur.rowcount

    def close(self) -> None:
        with self._lock:
            self._conn.close()


_GLOBAL_SESSION_STORE: Optional[SQLiteSessionStore] = None
_GLOBAL_STORE_LOCK = threading.Lock()


def get_session_store() -> SQLiteSessionStore:
    """Return the global SQLiteSessionStore singleton."""
    global _GLOBAL_SESSION_STORE
    if _GLOBAL_SESSION_STORE is None:
        with _GLOBAL_STORE_LOCK:
            if _GLOBAL_SESSION_STORE is None:
                _GLOBAL_SESSION_STORE = SQLiteSessionStore()
    return _GLOBAL_SESSION_STORE


def set_session_store(store: Optional[SQLiteSessionStore]) -> None:
    """Override the global SQLiteSessionStore (useful in tests)."""
    global _GLOBAL_SESSION_STORE
    with _GLOBAL_STORE_LOCK:
        if _GLOBAL_SESSION_STORE is not None and _GLOBAL_SESSION_STORE is not store:
            _GLOBAL_SESSION_STORE.close()
        _GLOBAL_SESSION_STORE = store


def reset_session_store() -> None:
    """Close and reset the global SQLiteSessionStore singleton."""
    set_session_store(None)
