"""SQLite WAL-mode audit store with single-writer batched idempotent upserts."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.schemas import AuditResult, CallRecord, Violation


class AuditStore:
    """Thread-safe SQLite WAL store designed for single-writer batched persistence."""

    def __init__(self, db_path: Path | str = Path("data/sentinel_audit.db")) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()

    def _configure_pragmas(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA foreign_keys=ON;")

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS audits (
                    call_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    violation_count INTEGER NOT NULL,
                    violations_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_id TEXT NOT NULL REFERENCES audits(call_id) ON DELETE CASCADE,
                    rule_id TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    turn_id INTEGER,
                    tier TEXT NOT NULL,
                    evidence TEXT NOT NULL,
                    confidence REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS call_payloads (
                    call_id TEXT PRIMARY KEY,
                    record_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_audits_status ON audits(status);
                CREATE INDEX IF NOT EXISTS idx_violations_rule_id ON audit_violations(rule_id);
                CREATE INDEX IF NOT EXISTS idx_violations_call_id ON audit_violations(call_id);
                """
            )

    def get_pragmas(self) -> dict[str, Any]:
        """Return active SQLite journal_mode, synchronous, and busy_timeout settings."""
        with self._lock:
            journal = self._conn.execute("PRAGMA journal_mode;").fetchone()[0]
            sync = self._conn.execute("PRAGMA synchronous;").fetchone()[0]
            timeout = self._conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        return {
            "journal_mode": str(journal).lower(),
            "synchronous": int(sync),
            "busy_timeout": int(timeout),
        }

    def save_batch(self, results: Sequence[AuditResult]) -> int:
        """Persist a batch of AuditResult records idempotently in one transaction.

        Uses `ON CONFLICT(call_id) DO NOTHING` so replaying identical `call_id`s
        never creates duplicate rows in `audits` or `audit_violations`.
        Returns the count of newly inserted audit records.
        """
        if not results:
            return 0

        now_iso = datetime.now(UTC).isoformat()
        inserted = 0
        seen_in_batch: set[str] = set()

        with self._lock, self._conn:
            for res in results:
                if res.call_id in seen_in_batch:
                    continue
                seen_in_batch.add(res.call_id)

                violations_payload = json.dumps(
                    [v.model_dump(mode="json") for v in res.violations],
                    separators=(",", ":"),
                )
                cur = self._conn.execute(
                    """
                    INSERT INTO audits (
                        call_id, status, violation_count, violations_json, latency_ms, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(call_id) DO NOTHING
                    """,
                    (
                        res.call_id,
                        res.status,
                        len(res.violations),
                        violations_payload,
                        float(res.latency_ms),
                        now_iso,
                    ),
                )
                if cur.rowcount == 1:
                    inserted += 1
                    if res.violations:
                        self._conn.executemany(
                            """
                            INSERT INTO audit_violations (
                                call_id, rule_id, severity, turn_id, tier, evidence, confidence
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            [
                                (
                                    res.call_id,
                                    v.rule_id,
                                    v.severity,
                                    v.turn_id,
                                    v.tier,
                                    v.evidence,
                                    float(v.confidence),
                                )
                                for v in res.violations
                            ],
                        )
        return inserted

    def save_result(self, result: AuditResult) -> bool:
        """Idempotently persist a single AuditResult. Returns True if newly inserted."""
        return self.save_batch([result]) == 1

    def save_call_record(self, record: CallRecord) -> None:
        """Idempotently persist a CallRecord JSON payload for forensic UI inspection."""
        payload = record.model_dump_json()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO call_payloads (call_id, record_json)
                VALUES (?, ?)
                ON CONFLICT(call_id) DO NOTHING
                """,
                (record.call_id, payload),
            )

    def save_call_records_batch(self, records: Sequence[CallRecord]) -> None:
        """Idempotently persist multiple CallRecord payloads in one transaction."""
        if not records:
            return
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO call_payloads (call_id, record_json)
                VALUES (?, ?)
                ON CONFLICT(call_id) DO NOTHING
                """,
                [(rec.call_id, rec.model_dump_json()) for rec in records],
            )

    def get_call_record(self, call_id: str) -> CallRecord | None:
        """Fetch stored CallRecord payload by call_id, if present."""
        with self._lock:
            row = self._conn.execute(
                "SELECT record_json FROM call_payloads WHERE call_id = ?",
                (call_id,),
            ).fetchone()
        if row is None:
            return None
        return CallRecord.model_validate_json(str(row["record_json"]))

    def count_audits(self) -> int:
        """Return total number of distinct audited calls stored."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM audits").fetchone()
        return int(row[0]) if row else 0

    def get_audit_by_id(self, call_id: str) -> AuditResult | None:
        """Fetch a single AuditResult by call_id."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT call_id, status, violations_json, latency_ms
                FROM audits
                WHERE call_id = ?
                """,
                (call_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_audit_result(row)

    def get_recent_audits(self, limit: int = 50) -> list[AuditResult]:
        """Return the most recently persisted AuditResult records."""
        safe_limit = max(1, min(int(limit), 1000))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT call_id, status, violations_json, latency_ms
                FROM audits
                ORDER BY rowid DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [self._row_to_audit_result(r) for r in rows]

    def get_stats(self) -> dict[str, Any]:
        """Return aggregated call counts, latency summary, and per-rule breach counts."""
        with self._lock:
            agg = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_calls,
                    COALESCE(SUM(CASE WHEN status = 'PASS' THEN 1 ELSE 0 END), 0) AS pass_count,
                    COALESCE(
                        SUM(CASE WHEN status = 'FLAGGED' THEN 1 ELSE 0 END), 0
                    ) AS flagged_count,
                    COALESCE(
                        SUM(CASE WHEN status = 'CRITICAL_BREACH' THEN 1 ELSE 0 END), 0
                    ) AS critical_breach_count,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
                FROM audits
                """
            ).fetchone()
            rule_rows = self._conn.execute(
                """
                SELECT rule_id, COUNT(*) AS cnt
                FROM audit_violations
                GROUP BY rule_id
                ORDER BY rule_id ASC
                """
            ).fetchall()
            tier_rows = self._conn.execute(
                """
                SELECT tier, COUNT(*) AS cnt
                FROM audit_violations
                GROUP BY tier
                ORDER BY tier ASC
                """
            ).fetchall()

        return {
            "total_calls": int(agg["total_calls"]),
            "pass_count": int(agg["pass_count"]),
            "flagged_count": int(agg["flagged_count"]),
            "critical_breach_count": int(agg["critical_breach_count"]),
            "avg_latency_ms": round(float(agg["avg_latency_ms"]), 4),
            "rule_counts": {str(r["rule_id"]): int(r["cnt"]) for r in rule_rows},
            "tier_counts": {str(r["tier"]): int(r["cnt"]) for r in tier_rows},
        }

    @staticmethod
    def _row_to_audit_result(row: sqlite3.Row) -> AuditResult:
        raw_viols = json.loads(row["violations_json"])
        violations = [Violation.model_validate(item) for item in raw_viols]
        return AuditResult(
            call_id=str(row["call_id"]),
            status=row["status"],
            violations=violations,
            latency_ms=float(row["latency_ms"]),
        )

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._conn.close()
