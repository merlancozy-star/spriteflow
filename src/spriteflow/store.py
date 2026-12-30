from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

from .models import JobRecord


class JobStore:
    """SQLite state checkpoint queue supporting idempotent spec_hash dedup and crash recovery."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    asset_id TEXT NOT NULL,
                    spec_hash TEXT NOT NULL UNIQUE,
                    spec_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_retries INTEGER NOT NULL DEFAULT 2,
                    final_seed INTEGER NOT NULL DEFAULT 0,
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    qa_reason TEXT NOT NULL DEFAULT '',
                    outputs_json TEXT NOT NULL DEFAULT '{}',
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS job_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    attempt_no INTEGER NOT NULL,
                    seed INTEGER NOT NULL,
                    passed INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def enqueue(
        self,
        batch_id: str,
        asset_id: str,
        spec_hash: str,
        spec_payload: dict[str, Any],
        max_retries: int = 2,
    ) -> tuple[JobRecord, bool]:
        """Enqueues a job or returns existing record if spec_hash already exists (idempotent dedup)."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE spec_hash = ?", (spec_hash,)).fetchone()
            if row is not None:
                return self._row_to_record(row), False
            job_id = f"job_{uuid.uuid4().hex[:10]}"
            now = time.time()
            conn.execute(
                """
                INSERT INTO jobs (job_id, batch_id, asset_id, spec_hash, spec_json, status, attempts, max_retries, updated_at)
                VALUES (?, ?, ?, ?, ?, 'PENDING', 0, ?, ?)
                """,
                (job_id, batch_id, asset_id, spec_hash, json.dumps(spec_payload, ensure_ascii=False), max_retries, now),
            )
            new_row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_record(new_row), True

    def recover_interrupted_jobs(self, batch_id: str | None = None) -> int:
        """Resets mid-crash RUNNING / QA_RETRY jobs back to PENDING for clean breakpoint resume."""
        with self._connect() as conn:
            if batch_id:
                cur = conn.execute(
                    "UPDATE jobs SET status = 'PENDING', updated_at = ? WHERE batch_id = ? AND status IN ('RUNNING', 'QA_RETRY')",
                    (time.time(), batch_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE jobs SET status = 'PENDING', updated_at = ? WHERE status IN ('RUNNING', 'QA_RETRY')",
                    (time.time(),),
                )
            return cur.rowcount

    def mark_running(self, job_id: str, attempt_no: int, warnings: list[str]) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET status = 'RUNNING', attempts = ?, warnings_json = ?, updated_at = ? WHERE job_id = ?",
                (attempt_no, json.dumps(warnings, ensure_ascii=False), time.time(), job_id),
            )

    def record_attempt(self, job_id: str, attempt_no: int, seed: int, passed: bool, reason: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO job_attempts (job_id, attempt_no, seed, passed, reason, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (job_id, attempt_no, seed, 1 if passed else 0, reason, time.time()),
            )

    def mark_qa_retry(self, job_id: str, attempt_no: int, reason: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET status = 'QA_RETRY', attempts = ?, qa_reason = ?, updated_at = ? WHERE job_id = ?",
                (attempt_no, reason, time.time(), job_id),
            )

    def mark_finished(
        self,
        job_id: str,
        succeeded: bool,
        attempts: int,
        final_seed: int,
        qa_reason: str,
        outputs: dict[str, Any],
    ) -> JobRecord:
        status = "SUCCEEDED" if succeeded else "FAILED"
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, attempts = ?, final_seed = ?, qa_reason = ?, outputs_json = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (status, attempts, final_seed, qa_reason, json.dumps(outputs, ensure_ascii=False), time.time(), job_id),
            )
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_record(row)

    def list_jobs(self, batch_id: str | None = None) -> list[JobRecord]:
        with self._connect() as conn:
            if batch_id:
                rows = conn.execute("SELECT * FROM jobs WHERE batch_id = ? ORDER BY rowid ASC", (batch_id,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM jobs ORDER BY rowid ASC").fetchall()
            return [self._row_to_record(r) for r in rows]

    def get_job(self, job_id: str) -> tuple[JobRecord, dict[str, Any]] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            return self._row_to_record(row), json.loads(row["spec_json"])

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            job_id=row["job_id"],
            batch_id=row["batch_id"],
            asset_id=row["asset_id"],
            spec_hash=row["spec_hash"],
            status=row["status"],
            attempts=row["attempts"],
            max_retries=row["max_retries"],
            final_seed=row["final_seed"],
            warnings=json.loads(row["warnings_json"]),
            qa_reason=row["qa_reason"],
            outputs=json.loads(row["outputs_json"]),
        )
