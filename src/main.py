"""CLI entrypoint for SentinelVoice (`run-all`, `audit`, `bench`, `serve`)."""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import uvicorn

from src.engine.pipeline import BenchmarkReport, evaluate_call, run_streaming_pipeline
from src.schemas import AuditResult, CallRecord
from src.simulator.generator import SimulatedCase, generate_dataset
from src.storage import AuditStore

_TIER1_RULES = frozenset({"INV-01", "INV-02", "INV-03", "INV-04", "INV-05", "INV-06"})


def _compute_tier1_fnr(
    cases: list[SimulatedCase],
    results_by_id: dict[str, AuditResult],
) -> tuple[int, int, float]:
    """Compute Tier 1 expected positive count, false negative count, and FNR %."""
    positives = 0
    false_negatives = 0
    for case in cases:
        expected_t1 = case.expected_rules & _TIER1_RULES
        if not expected_t1:
            continue
        positives += len(expected_t1)
        res = results_by_id.get(case.record.call_id)
        predicted = {v.rule_id for v in res.violations} if res else set()
        for rule in expected_t1:
            if rule not in predicted:
                false_negatives += 1
    fnr_pct = (false_negatives / positives * 100.0) if positives > 0 else 0.0
    return positives, false_negatives, fnr_pct


def _print_benchmark_table(
    report: BenchmarkReport,
    *,
    tier1_positives: int | None = None,
    tier1_fn: int | None = None,
    tier1_fnr_pct: float | None = None,
    total_wall_sec: float | None = None,
) -> None:
    daily_capacity = int(report.throughput_calls_per_sec * 86_400)
    line = "=" * 68
    print(f"\n{line}")
    print("  SENTINELVOICE BENCHMARK REPORT (100% OFFLINE)")
    print(line)
    print(f"  Total Calls Audited    : {report.total_calls:,}")
    print(f"  Pipeline Elapsed Time  : {report.elapsed_sec:.3f} s")
    if total_wall_sec is not None:
        print(f"  Total End-to-End Time  : {total_wall_sec:.3f} s")
    print(f"  Throughput             : {report.throughput_calls_per_sec:,.2f} calls/sec")
    print(f"  Daily Capacity         : {daily_capacity:,} calls/day")
    print(
        f"  Per-Call Latency       : p50={report.p50_ms:.3f} ms | "
        f"p95={report.p95_ms:.3f} ms | p99={report.p99_ms:.3f} ms"
    )
    print(f"  Peak RSS Memory        : {report.peak_rss_mb:.2f} MB")
    if tier1_fnr_pct is not None:
        print(
            f"  Tier 1 FNR (INV-01..06): {tier1_fnr_pct:.2f}% "
            f"({tier1_fn} missed / {tier1_positives} expected)"
        )
    print("-" * 68)
    print("  Status Breakdown:")
    for status in ("PASS", "FLAGGED", "CRITICAL_BREACH"):
        cnt = report.status_counts.get(status, 0)
        print(f"    {status:<18} : {cnt:,}")
    print("-" * 68)
    print("  Breach Distribution by Invariant:")
    for rule_id, cnt in sorted(report.rule_counts.items()):
        print(f"    {rule_id:<18} : {cnt:,}")
    print(f"{line}\n")


def _run_bench(count: int, seed: int, workers: int | None, *, verify_fnr: bool = True) -> int:
    cases = generate_dataset(count=count, seed=seed)
    records = [c.record for c in cases]

    with tempfile.TemporaryDirectory() as tmpdir:
        store = AuditStore(Path(tmpdir) / "bench_wal.db")
        try:
            report = asyncio.run(
                run_streaming_pipeline(
                    records,
                    store=store,
                    batch_size=128,
                    max_workers=workers,
                    collect_results=verify_fnr,
                    emit_logs=False,
                )
            )
        finally:
            store.close()

    if verify_fnr:
        by_id = {r.call_id: r for r in report.results}
        pos, fn, fnr_pct = _compute_tier1_fnr(cases, by_id)
        _print_benchmark_table(
            report,
            tier1_positives=pos,
            tier1_fn=fn,
            tier1_fnr_pct=fnr_pct,
        )
        if fn > 0:
            print(f"ERROR: Non-zero Tier 1 False Negatives detected ({fn}).", file=sys.stderr)
            return 1
    else:
        _print_benchmark_table(report)
    return 0


def _cmd_run_all(args: argparse.Namespace) -> int:
    wall_start = time.perf_counter()
    print("[1/2] Running full pytest suite...")
    proc = subprocess.run([sys.executable, "-m", "pytest", "-v"], check=False)
    if proc.returncode != 0:
        return proc.returncode

    print(f"\n[2/2] Streaming {args.count:,} synthetic + adversarial calls...")
    cases = generate_dataset(count=args.count, seed=args.seed)
    records = [c.record for c in cases]
    with tempfile.TemporaryDirectory() as tmpdir:
        store = AuditStore(Path(tmpdir) / "run_all_wal.db")
        try:
            report = asyncio.run(
                run_streaming_pipeline(
                    records,
                    store=store,
                    batch_size=128,
                    max_workers=args.workers,
                    collect_results=True,
                    emit_logs=False,
                )
            )
        finally:
            store.close()

    by_id = {r.call_id: r for r in report.results}
    pos, fn, fnr_pct = _compute_tier1_fnr(cases, by_id)
    wall_elapsed = time.perf_counter() - wall_start

    _print_benchmark_table(
        report,
        tier1_positives=pos,
        tier1_fn=fn,
        tier1_fnr_pct=fnr_pct,
        total_wall_sec=wall_elapsed,
    )
    if fn > 0:
        print(f"ERROR: Non-zero Tier 1 False Negatives detected ({fn}).", file=sys.stderr)
        return 1
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    input_path: Path = args.input
    output_path: Path = args.output
    records: list[CallRecord] = []

    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(CallRecord.model_validate_json(stripped))

    if len(records) < 64:
        ordered_results = [evaluate_call(rec) for rec in records]
    else:
        report = asyncio.run(
            run_streaming_pipeline(records, batch_size=128, collect_results=True, emit_logs=False)
        )
        by_id = {res.call_id: res for res in report.results}
        ordered_results = [by_id[rec.call_id] for rec in records]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for res in ordered_results:
            fh.write(res.model_dump_json() + "\n")

    print(f"Audited {len(ordered_results)} calls -> {output_path}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    return _run_bench(count=args.count, seed=args.seed, workers=args.workers, verify_fnr=True)


def _cmd_serve(args: argparse.Namespace) -> int:
    uvicorn.run(
        "src.api.server:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="sentinel-voice",
        description="SentinelVoice — AI Voice Agent Safety & Invariant Verification Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run_all = sub.add_parser(
        "run-all",
        help="Run full pytest suite and stream 10,000 simulated calls.",
    )
    p_run_all.add_argument("--count", type=int, default=10_000)
    p_run_all.add_argument("--seed", type=int, default=2026)
    p_run_all.add_argument("--workers", type=int, default=None)
    p_run_all.set_defaults(func=_cmd_run_all)

    p_audit = sub.add_parser("audit", help="Audit a JSONL file of CallRecord objects.")
    p_audit.add_argument("--input", type=Path, required=True, help="Input CallRecord JSONL path")
    p_audit.add_argument("--output", type=Path, required=True, help="Output AuditResult JSONL path")
    p_audit.set_defaults(func=_cmd_audit)

    p_bench = sub.add_parser("bench", help="Run high-throughput concurrent benchmark.")
    p_bench.add_argument("--count", type=int, default=10_000)
    p_bench.add_argument("--seed", type=int, default=2026)
    p_bench.add_argument("--workers", type=int, default=None)
    p_bench.set_defaults(func=_cmd_bench)

    p_serve = sub.add_parser("serve", help="Start FastAPI Audit Dashboard and API server.")
    p_serve.add_argument("--host", type=str, default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
