"""High-throughput concurrent verification pipeline (ProcessPoolExecutor + asyncio)."""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import time
from collections import Counter
from collections.abc import AsyncIterable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

from src.engine.tier1_invariants import evaluate_tier1
from src.engine.tier2_semantic import evaluate_tier2, load_tier2_model
from src.engine.train_tier2 import DEFAULT_MODEL_PATH
from src.observability.metrics import log_audit_result, record_audit_metrics
from src.schemas import AuditResult, CallRecord
from src.storage import AuditStore

resource: ModuleType | None
try:
    import resource as _resource
except ImportError:  # Windows does not provide the POSIX resource module
    resource = None
else:
    resource = _resource


@dataclass(frozen=True)
class BenchmarkReport:
    """Structured throughput, latency percentile, RSS, and breach summary."""

    total_calls: int
    elapsed_sec: float
    throughput_calls_per_sec: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    peak_rss_mb: float
    status_counts: dict[str, int]
    rule_counts: dict[str, int]
    results: list[AuditResult] = field(default_factory=list)


def evaluate_call(
    record: CallRecord,
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> AuditResult:
    """Statelessly evaluate a single CallRecord across Tier 1 and Tier 2."""
    start_ns = time.perf_counter_ns()
    t1_result = evaluate_tier1(record)
    t2_violations = evaluate_tier2(record, model_path=model_path)
    all_violations = [*t1_result.violations, *t2_violations]

    if not all_violations:
        status = "PASS"
    elif any(v.severity == "CRITICAL" for v in all_violations):
        status = "CRITICAL_BREACH"
    else:
        status = "FLAGGED"

    latency_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    return AuditResult(
        call_id=record.call_id,
        status=status,  # type: ignore[arg-type]
        violations=all_violations,
        latency_ms=latency_ms,
    )


def _init_worker(model_path_str: str) -> None:
    """Worker initializer: pre-load Tier 2 joblib artifact once per process."""
    # Prevent OpenMP/BLAS thread oversubscription inside worker processes
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    load_tier2_model(Path(model_path_str))


def _evaluate_chunk_worker(
    records: list[CallRecord],
    model_path_str: str,
) -> list[AuditResult]:
    """Stateless worker entrypoint returning AuditResult objects for a batch."""
    model_path = Path(model_path_str)
    return [evaluate_call(rec, model_path=model_path) for rec in records]


def _chunked(records: Iterable[CallRecord], batch_size: int) -> Iterator[list[CallRecord]]:
    batch: list[CallRecord] = []
    for rec in records:
        batch.append(rec)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = (len(sorted_values) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = idx - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _peak_rss_mb() -> float:
    if resource is None:
        return 0.0
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return round((self_kb + child_kb) / 1024.0, 2)


async def run_streaming_pipeline(
    records: Iterable[CallRecord] | AsyncIterable[CallRecord],
    *,
    store: AuditStore | None = None,
    batch_size: int = 128,
    max_workers: int | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    collect_results: bool = False,
    emit_logs: bool = False,
) -> BenchmarkReport:
    """Stream CallRecords through stateless ProcessPoolExecutor workers and single-writer SQLite.

    All SQLite WAL writes happen strictly inside the main asyncio process via batched
    idempotent upserts so worker processes never touch SQLite directly.
    """
    workers = max_workers or min(os.cpu_count() or 2, 4)
    # Ensure model artifact exists before spawning workers
    load_tier2_model(model_path)
    model_path_str = str(model_path.resolve())

    loop = asyncio.get_running_loop()
    mp_ctx = multiprocessing.get_context("spawn")

    latencies: list[float] = []
    status_counter: Counter[str] = Counter()
    rule_counter: Counter[str] = Counter()
    collected: list[AuditResult] = []
    total_calls = 0

    max_in_flight = max(workers * 2, 4)
    in_flight: set[asyncio.Future[list[AuditResult]]] = set()

    def _consume_batch(batch_results: list[AuditResult]) -> None:
        nonlocal total_calls
        if store is not None:
            store.save_batch(batch_results)
        for res in batch_results:
            total_calls += 1
            latencies.append(res.latency_ms)
            status_counter[res.status] += 1
            for viol in res.violations:
                rule_counter[viol.rule_id] += 1
            record_audit_metrics(res)
            if emit_logs:
                log_audit_result(res)
        if collect_results:
            collected.extend(batch_results)

    start_wall = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp_ctx,
        initializer=_init_worker,
        initargs=(model_path_str,),
    ) as pool:
        if isinstance(records, AsyncIterable):
            chunk: list[CallRecord] = []
            async for rec in records:
                chunk.append(rec)
                if len(chunk) >= batch_size:
                    fut = loop.run_in_executor(pool, _evaluate_chunk_worker, chunk, model_path_str)
                    in_flight.add(fut)
                    chunk = []
                    if len(in_flight) >= max_in_flight:
                        done, in_flight = await asyncio.wait(
                            in_flight, return_when=asyncio.FIRST_COMPLETED
                        )
                        for completed in done:
                            _consume_batch(completed.result())
            if chunk:
                fut = loop.run_in_executor(pool, _evaluate_chunk_worker, chunk, model_path_str)
                in_flight.add(fut)
        else:
            for chunk in _chunked(records, batch_size):
                fut = loop.run_in_executor(pool, _evaluate_chunk_worker, chunk, model_path_str)
                in_flight.add(fut)
                if len(in_flight) >= max_in_flight:
                    done, in_flight = await asyncio.wait(
                        in_flight, return_when=asyncio.FIRST_COMPLETED
                    )
                    for completed in done:
                        _consume_batch(completed.result())

        if in_flight:
            done, _ = await asyncio.wait(in_flight)
            for completed in done:
                _consume_batch(completed.result())

    elapsed_sec = max(time.perf_counter() - start_wall, 1e-6)
    latencies.sort()

    return BenchmarkReport(
        total_calls=total_calls,
        elapsed_sec=round(elapsed_sec, 4),
        throughput_calls_per_sec=round(total_calls / elapsed_sec, 2),
        p50_ms=round(_percentile(latencies, 50.0), 3),
        p95_ms=round(_percentile(latencies, 95.0), 3),
        p99_ms=round(_percentile(latencies, 99.0), 3),
        peak_rss_mb=_peak_rss_mb(),
        status_counts=dict(status_counter),
        rule_counts=dict(sorted(rule_counter.items())),
        results=collected,
    )
