"""Burst concurrency, SQLite WAL idempotency, and observability tests."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

from src.engine.pipeline import evaluate_call, run_streaming_pipeline
from src.observability.metrics import export_prometheus_metrics
from src.simulator.generator import generate_dataset
from src.storage import AuditStore


class TestSQLiteWALAndIdempotency:
    def test_wal_pragmas_enabled_on_file_store(self, tmp_path: Path) -> None:
        store = AuditStore(tmp_path / "wal_test.db")
        try:
            pragmas = store.get_pragmas()
            assert pragmas["journal_mode"] == "wal"
            assert pragmas["synchronous"] == 1  # NORMAL
            assert pragmas["busy_timeout"] == 5000
        finally:
            store.close()

    def test_idempotent_replay_produces_zero_duplicates(self, tmp_path: Path) -> None:
        store = AuditStore(tmp_path / "idempotent.db")
        try:
            cases = generate_dataset(count=100, seed=77)
            results = [evaluate_call(c.record) for c in cases]

            inserted_first = store.save_batch(results)
            assert inserted_first == 100
            first_stats = store.get_stats()

            # Replay exact same 100 calls + intra-batch duplicates
            replayed = results + results[:25]
            inserted_replay = store.save_batch(replayed)
            assert inserted_replay == 0
            assert store.count_audits() == 100
            assert store.get_stats() == first_stats

            # Verify get_audit_by_id & get_recent_audits
            fetched = store.get_audit_by_id(results[0].call_id)
            assert fetched is not None
            assert fetched.call_id == results[0].call_id
            assert fetched.status == results[0].status
            assert len(store.get_recent_audits(limit=20)) == 20
        finally:
            store.close()

    def test_concurrent_readers_during_batched_writes_no_lock_errors(self, tmp_path: Path) -> None:
        store = AuditStore(tmp_path / "concurrent_rw.db")
        cases = generate_dataset(count=300, seed=88)
        results = [evaluate_call(c.record) for c in cases]
        errors: list[Exception] = []

        def writer() -> None:
            try:
                for idx in range(0, len(results), 25):
                    store.save_batch(results[idx : idx + 25])
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        def reader() -> None:
            try:
                for _ in range(30):
                    store.get_stats()
                    store.get_recent_audits(limit=10)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        try:
            threads = [threading.Thread(target=writer)] + [
                threading.Thread(target=reader) for _ in range(4)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert errors == []
            assert store.count_audits() == 300
        finally:
            store.close()


class TestBurstPipelineStress:
    def test_2400_call_burst_streaming_pipeline_and_prometheus(self, tmp_path: Path) -> None:
        store = AuditStore(tmp_path / "burst.db")
        cases = generate_dataset(count=2400, seed=2026)
        records = [c.record for c in cases]

        try:
            report = asyncio.run(
                run_streaming_pipeline(
                    records,
                    store=store,
                    batch_size=128,
                    emit_logs=False,
                )
            )
            print(
                f"\n[Burst N={report.total_calls}] elapsed={report.elapsed_sec}s | "
                f"throughput={report.throughput_calls_per_sec} calls/s | "
                f"p50={report.p50_ms}ms p95={report.p95_ms}ms p99={report.p99_ms}ms | "
                f"peak_rss={report.peak_rss_mb}MB"
            )

            assert report.total_calls == 2400
            assert store.count_audits() == 2400
            assert report.p99_ms < 50.0
            # 100k calls/day == ~1.16 calls/sec; burst target easily > 50 calls/sec
            assert report.throughput_calls_per_sec > 50.0

            stats = store.get_stats()
            assert stats["total_calls"] == 2400
            assert stats["rule_counts"] == report.rule_counts

            payload_bytes, content_type = export_prometheus_metrics()
            payload = payload_bytes.decode("utf-8")
            assert "text/plain" in content_type
            assert "sentinel_calls_audited_total" in payload
            assert "sentinel_breaches_total" in payload
            assert "sentinel_audit_latency_seconds" in payload
        finally:
            store.close()
