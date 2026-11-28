# -*- coding: utf-8 -*-
"""
MetroSafe AI — SQLite Persistence Layer (Audit Log & Background Jobs).
Stores every confirmed 11-field event, HITL operator review status, and video job state.
"""
from __future__ import annotations
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MetroSafeDatabase:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    job_id TEXT,
                    event_type TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    timestamp_sec REAL,
                    severity TEXT NOT NULL,
                    confidence REAL,
                    message TEXT NOT NULL,
                    evidence_image TEXT,
                    evidence_clip TEXT,
                    evidence_image_url TEXT,
                    evidence_clip_url TEXT,
                    metadata_json TEXT NOT NULL,
                    acknowledged INTEGER NOT NULL DEFAULT 0,
                    review_status TEXT NOT NULL DEFAULT 'pending',
                    reviewer TEXT,
                    review_notes TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_events_camera ON events(camera_id);
                CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
                CREATE INDEX IF NOT EXISTS idx_events_severity ON events(severity);
                CREATE INDEX IF NOT EXISTS idx_events_ts ON events(timestamp DESC);

                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    input_type TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    error TEXT,
                    result_json TEXT
                );
                """
            )

    def save_events(self, events: List[Dict[str, Any]], job_id: Optional[str] = None) -> int:
        if not events:
            return 0
        now = _iso_now()
        with self._lock, self._connect() as conn:
            for ev in events:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO events (
                        event_id, job_id, event_type, camera_id, timestamp, timestamp_sec,
                        severity, confidence, message, evidence_image, evidence_clip,
                        evidence_image_url, evidence_clip_url, metadata_json,
                        acknowledged, review_status, reviewer, review_notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev["event_id"],
                        job_id,
                        ev["event_type"],
                        ev["camera_id"],
                        ev["timestamp"],
                        ev.get("timestamp_sec"),
                        ev.get("severity", "medium"),
                        ev.get("confidence"),
                        ev.get("message", ""),
                        ev.get("evidence_image"),
                        ev.get("evidence_clip"),
                        ev.get("evidence_image_url"),
                        ev.get("evidence_clip_url"),
                        json.dumps(ev.get("metadata") or {}, ensure_ascii=False),
                        int(bool(ev.get("acknowledged", False))),
                        ev.get("review_status", "pending"),
                        ev.get("reviewer"),
                        ev.get("review_notes"),
                        now,
                    ),
                )
        return len(events)

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "event_id": row["event_id"],
            "event_type": row["event_type"],
            "camera_id": row["camera_id"],
            "timestamp": row["timestamp"],
            "timestamp_sec": row["timestamp_sec"],
            "severity": row["severity"],
            "confidence": row["confidence"],
            "message": row["message"],
            "evidence_image": row["evidence_image"],
            "evidence_clip": row["evidence_clip"],
            "evidence_image_url": row["evidence_image_url"],
            "evidence_clip_url": row["evidence_clip_url"],
            "metadata": json.loads(row["metadata_json"] or "{}"),
            "acknowledged": bool(row["acknowledged"]),
            "review_status": row["review_status"],
            "reviewer": row["reviewer"],
            "review_notes": row["review_notes"],
        }

    def list_events(
        self,
        camera_id: Optional[str] = None,
        event_type: Optional[str] = None,
        severity: Optional[str] = None,
        acknowledged: Optional[bool] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        clauses = []
        params: List[Any] = []
        if camera_id:
            clauses.append("camera_id = ?")
            params.append(camera_id)
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type.upper())
        if severity:
            clauses.append("severity = ?")
            params.append(severity.lower())
        if acknowledged is not None:
            clauses.append("acknowledged = ?")
            params.append(int(acknowledged))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._lock, self._connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM events {where_sql}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM events {where_sql} ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()

        return {
            "total": int(total),
            "limit": limit,
            "offset": offset,
            "items": [self._row_to_event(r) for r in rows],
        }

    def get_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
        return self._row_to_event(row) if row else None

    def acknowledge_event(
        self,
        event_id: str,
        acknowledged: bool,
        review_status: str,
        reviewer: Optional[str],
        review_notes: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE events
                SET acknowledged = ?, review_status = ?, reviewer = ?, review_notes = ?
                WHERE event_id = ?
                """,
                (int(acknowledged), review_status, reviewer, review_notes, event_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
        return self._row_to_event(row) if row else None

    def get_stats(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            total_events = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            unacked = conn.execute("SELECT COUNT(*) FROM events WHERE acknowledged = 0").fetchone()[0]
            by_type = {
                r["event_type"]: r["c"]
                for r in conn.execute("SELECT event_type, COUNT(*) AS c FROM events GROUP BY event_type")
            }
            by_severity = {
                r["severity"]: r["c"]
                for r in conn.execute("SELECT severity, COUNT(*) AS c FROM events GROUP BY severity")
            }
            by_camera = {
                r["camera_id"]: r["c"]
                for r in conn.execute("SELECT camera_id, COUNT(*) AS c FROM events GROUP BY camera_id")
            }
            total_jobs = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        return {
            "total_events": int(total_events),
            "unacknowledged_events": int(unacked),
            "total_jobs": int(total_jobs),
            "by_event_type": by_type,
            "by_severity": by_severity,
            "by_camera": by_camera,
        }

    # --- Job tracking ---
    def upsert_job(
        self,
        job_id: str,
        status: str,
        camera_id: str,
        input_type: str,
        error: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = _iso_now()
        res_str = json.dumps(result, ensure_ascii=False) if result is not None else None
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT created_at FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            created_at = existing["created_at"] if existing else now
            conn.execute(
                """
                INSERT OR REPLACE INTO jobs (job_id, status, camera_id, input_type, created_at, updated_at, error, result_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (job_id, status, camera_id, input_type, created_at, now, error, res_str),
            )

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            return None
        return {
            "job_id": row["job_id"],
            "status": row["status"],
            "camera_id": row["camera_id"],
            "input_type": row["input_type"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "error": row["error"],
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
        }
