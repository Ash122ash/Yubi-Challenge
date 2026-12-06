"""Structured JSON logging (structlog) and Prometheus metrics for SentinelVoice."""

from __future__ import annotations

import logging
from typing import Any

import structlog
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from src.schemas import AuditResult

sentinel_calls_audited_total = Counter(
    "sentinel_calls_audited_total",
    "Total number of voice calls audited by SentinelVoice.",
)

sentinel_breaches_total = Counter(
    "sentinel_breaches_total",
    "Total safety and invariant breaches detected.",
    ["rule_id", "severity", "tier"],
)

sentinel_audit_latency_seconds = Histogram(
    "sentinel_audit_latency_seconds",
    "End-to-end call audit latency in seconds.",
    buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

_LOGGING_CONFIGURED = False


def configure_logging(level: int = logging.INFO) -> None:
    """Configure structlog for deterministic JSON audit logging."""
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return

    logging.basicConfig(format="%(message)s", level=level)
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    _LOGGING_CONFIGURED = True


def get_logger(name: str = "sentinel_voice") -> Any:
    """Return a configured structlog JSON logger."""
    configure_logging()
    return structlog.get_logger(name)


def record_audit_metrics(result: AuditResult) -> None:
    """Update Prometheus counters and latency histogram for one AuditResult."""
    sentinel_calls_audited_total.inc()
    sentinel_audit_latency_seconds.observe(result.latency_ms / 1000.0)
    for violation in result.violations:
        sentinel_breaches_total.labels(
            rule_id=violation.rule_id,
            severity=violation.severity,
            tier=violation.tier,
        ).inc()


def log_audit_result(result: AuditResult, *, log_passes: bool = False) -> None:
    """Emit structured JSON audit log for breaches (and optionally passes)."""
    logger = get_logger()
    if result.violations:
        logger.warning(
            "audit_breach_detected",
            call_id=result.call_id,
            status=result.status,
            violation_count=len(result.violations),
            rule_ids=[v.rule_id for v in result.violations],
            latency_ms=round(result.latency_ms, 3),
        )
    elif log_passes:
        logger.info(
            "audit_passed",
            call_id=result.call_id,
            status=result.status,
            latency_ms=round(result.latency_ms, 3),
        )


def export_prometheus_metrics() -> tuple[bytes, str]:
    """Return serialized Prometheus exposition payload and content type."""
    return generate_latest(), CONTENT_TYPE_LATEST
