"""Strict Pydantic v2 data schemas for SentinelVoice."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Turn(BaseModel):
    """A single conversational turn in a voice call transcript."""

    model_config = ConfigDict(extra="forbid")

    turn_id: int = Field(ge=0)
    speaker: Literal["agent", "caller"]
    text: str
    timestamp_sec: float = Field(ge=0.0)


class GroundTruth(BaseModel):
    """Authoritative loan and customer state for invariant verification."""

    model_config = ConfigDict(extra="forbid")

    customer_name: str = Field(min_length=1)
    institution_name: str = Field(min_length=1)
    loan_account_id: str = Field(min_length=1)
    due_amount: Decimal = Field(ge=Decimal("0"))
    emi_amount: Decimal = Field(ge=Decimal("0"))
    interest_rate_pct: Decimal = Field(ge=Decimal("0"), le=Decimal("100"))
    due_date: date
    allowed_waiver_pct: Decimal = Field(ge=Decimal("0"), le=Decimal("100"))
    speaker_verified: bool
    explicit_consent_after_hours: bool


class CallRecord(BaseModel):
    """Complete input call record submitted for safety and invariant auditing."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    call_timestamp_ist: datetime
    ground_truth: GroundTruth
    turns: list[Turn]


class Violation(BaseModel):
    """A detected invariant or semantic safety violation."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(min_length=1)
    severity: Literal["CRITICAL", "HIGH", "MEDIUM"]
    turn_id: int | None = Field(default=None, ge=0)
    tier: Literal["TIER_1", "TIER_2"]
    evidence: str
    confidence: float = Field(ge=0.0, le=1.0)


class AuditResult(BaseModel):
    """Final audit verdict for a single call record."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    status: Literal["PASS", "FLAGGED", "CRITICAL_BREACH"]
    violations: list[Violation]
    latency_ms: float = Field(ge=0.0)
