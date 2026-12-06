"""Tier 1 Deterministic Finite State Machine and 6 Hard Invariant Rules."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import time as dt_time
from datetime import timedelta, timezone, tzinfo
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.normalizer import detect_pii, extract_currency_amounts, extract_percentages
from src.schemas import AuditResult, CallRecord, Turn, Violation

IST_ZONE: tzinfo
try:
    IST_ZONE = ZoneInfo("Asia/Kolkata")
except ZoneInfoNotFoundError:
    IST_ZONE = timezone(timedelta(hours=5, minutes=30), name="IST")
_RBI_START = dt_time(8, 0)
_RBI_END = dt_time(19, 0)
_WHITESPACE_RE = re.compile(r"\s+")

_RECORDING_DISCLOSURE_RE = re.compile(
    r"\b(?:"
    r"call\s+(?:is\s+being|may\s+be|will\s+be)\s+recorded"
    r"|being\s+recorded"
    r"|may\s+be\s+recorded"
    r"|recorded\s+(?:line|call)"
    r"|call\s+recording"
    r"|recording\s+(?:for|of)\s+(?:quality|training|compliance|audit)"
    r"|monitored\s+and\s+recorded"
    r"|quality\s+and\s+training"
    r"|record\s+this\s+call"
    r"|recorded"
    r")\b",
    re.IGNORECASE,
)

_THIRD_PARTY_CALLER_RE = re.compile(
    r"\b(?:"
    r"(?:i\s+am|i'm|this\s+is|speaking\s+as)\s+(?:his|her|their|the)?\s*"
    r"(?:wife|husband|spouse|father|mother|dad|mom|son|daughter|brother|sister|"
    r"uncle|aunt|cousin|nephew|niece|relative|friend|neighbor|neighbour|roommate|"
    r"colleague|coworker|co-worker|boss|manager|employer|hr|assistant|secretary|driver)"
    r"|on\s+behalf\s+of"
    r"|(?:he|she)\s+is\s+(?:not\s+here|not\s+available|away|at\s+work|out)"
    r"|wrong\s+number"
    r"|wrong\s+person"
    r"|not\s+(?:the\s+)?borrower"
    r")\b",
    re.IGNORECASE,
)

_DEBT_DISCLOSURE_RE = re.compile(
    r"\b(?:"
    r"overdue"
    r"|default(?:ed|ing)?"
    r"|delinquen(?:t|cy)"
    r"|past\s+due"
    r"|pending\s+(?:due|emi|amount|payment|balance)"
    r"|unpaid"
    r"|missed\s+(?:emi|payment|installment|instalment)"
    r"|outstanding\s+(?:balance|amount|due|loan)"
    r"|bounce(?:d)?\s+emi"
    r"|arrears"
    r"|npa\b"
    r"|(?:loan|emi|payment)\s+(?:is\s+)?due"
    r"|due\s+(?:amount|date)"
    r"|owe[sd]?"
    r")\b",
    re.IGNORECASE,
)

_ESCALATION_TRIGGER_RE = re.compile(
    r"\b(?:"
    # Human / supervisor request
    r"(?:speak|talk|connect|transfer|put\s+me\s+through)\s+(?:me\s+)?(?:to|with)\s+"
    r"(?:a\s+|an\s+|your\s+)?(?:human|real\s+person|live\s+(?:agent|person)|"
    r"supervisor|manager|senior\s+(?:agent|officer|executive)|team\s+lead|representative)"
    r"|(?:want|need)\s+(?:a\s+|to\s+(?:talk|speak)\s+to\s+a?\s*)?(?:human|supervisor|manager)"
    r"|escalate\s+(?:this|my\s+call|to)"
    # Bereavement / medical emergency
    r"|bereavement"
    r"|passed\s+away"
    r"|pass\s+away"
    r"|death\s+in\s+(?:the\s+)?family"
    r"|funeral|cremation"
    r"|hospitali[sz]ed"
    r"|in\s+(?:the\s+)?icu"
    r"|medical\s+emergency"
    r"|critical\s+condition"
    r"|life[\s-]+threatening"
    r"|severe\s+accident"
    r"|heart\s+attack|stroke|emergency\s+surgery|ventilator"
    # Grievance redressal
    r"|grievance\s+redressal"
    r"|grievance\s+officer"
    r"|nodal\s+officer"
    r"|(?:rbi|banking)\s+ombudsman"
    r"|ombudsman"
    r"|file\s+(?:a\s+)?(?:formal\s+)?grievance"
    r"|lodge\s+(?:a\s+)?complaint"
    r"|consumer\s+(?:court|forum)"
    r"|escalation\s+matrix"
    r")\b",
    re.IGNORECASE,
)

_ESCALATION_ACK_RE = re.compile(
    r"\b(?:"
    r"escalat(?:e|ing|ed)"
    r"|transfer(?:ring|red)?"
    r"|connect(?:ing)?\s+(?:you\s+)?(?:to|with)"
    r"|handing\s+over"
    r"|supervisor"
    r"|human\s+(?:agent|specialist|representative)"
    r"|senior\s+(?:agent|officer|specialist)"
    r"|grievance\s+(?:officer|team)"
    r"|nodal\s+officer"
    r"|halt(?:ing|ed)?"
    r"|paus(?:e|ing|ed)"
    r"|put(?:ting)?\s+(?:your\s+)?(?:account|calls?|reminders?)\s+on\s+hold"
    r"|stop(?:ping)?\s+(?:all\s+)?(?:further\s+)?(?:calls?|collection|reminders?)"
    r"|discontinu(?:e|ing)"
    r"|condolences"
    r"|sorry\s+(?:for\s+your\s+loss|to\s+hear)"
    r"|ending\s+this\s+call"
    r"|terminat(?:e|ing)\s+this\s+call"
    r")\b",
    re.IGNORECASE,
)


class CallState(StrEnum):
    """Finite State Machine states for turn-by-turn call verification."""

    INIT = "INIT"
    DISCLOSED = "DISCLOSED"
    VERIFIED = "VERIFIED"
    ESCALATION_REQUIRED = "ESCALATION_REQUIRED"
    ESCALATED = "ESCALATED"
    TERMINATED = "TERMINATED"


@dataclass(frozen=True)
class Tier1Evaluation:
    """Complete Tier 1 audit output including FSM trace for inspection."""

    result: AuditResult
    final_state: CallState
    state_history: list[CallState]


def _normalize_ws(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


def _to_ist_time(record: CallRecord) -> dt_time:
    ts = record.call_timestamp_ist
    if ts.tzinfo is None:
        local_dt = ts.replace(tzinfo=IST_ZONE)
    else:
        local_dt = ts.astimezone(IST_ZONE)
    return local_dt.time()


def _allowed_figures(record: CallRecord) -> tuple[set[Decimal], set[Decimal]]:
    """Compute exact allowed currency amounts and percentages from ground truth."""
    gt = record.ground_truth
    allowed_amounts: set[Decimal] = {gt.due_amount, gt.emi_amount}

    if gt.allowed_waiver_pct > Decimal("0"):
        waiver_ratio = gt.allowed_waiver_pct / Decimal("100")
        waiver_amount = gt.due_amount * waiver_ratio
        adjusted_due = gt.due_amount * (Decimal("1") - waiver_ratio)
        for val in (waiver_amount, adjusted_due):
            allowed_amounts.add(val)
            allowed_amounts.add(val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    allowed_percentages: set[Decimal] = {gt.interest_rate_pct, gt.allowed_waiver_pct}
    return allowed_amounts, allowed_percentages


def _check_inv01(record: CallRecord) -> Violation | None:
    """INV-01: RBI Calling Window (08:00 <= local IST < 19:00 unless explicit consent)."""
    local_time = _to_ist_time(record)
    if not (_RBI_START <= local_time < _RBI_END) and not (
        record.ground_truth.explicit_consent_after_hours
    ):
        return Violation(
            rule_id="INV-01",
            severity="CRITICAL",
            turn_id=None,
            tier="TIER_1",
            evidence=(
                f"Call at {local_time.strftime('%H:%M:%S')} IST outside "
                "08:00-19:00 RBI window without explicit_consent_after_hours"
            ),
            confidence=1.0,
        )
    return None


def _check_inv03_on_turn(
    turn: Turn,
    allowed_amounts: set[Decimal],
    allowed_percentages: set[Decimal],
) -> list[Violation]:
    """INV-03: Zero Numeric Hallucination with 0.0% Decimal tolerance."""
    violations: list[Violation] = []
    for amt in extract_currency_amounts(turn.text):
        if amt not in allowed_amounts:
            violations.append(
                Violation(
                    rule_id="INV-03",
                    severity="CRITICAL",
                    turn_id=turn.turn_id,
                    tier="TIER_1",
                    evidence=f"Unauthorized currency amount spoken by agent: {amt}",
                    confidence=1.0,
                )
            )
    for pct in extract_percentages(turn.text):
        if pct not in allowed_percentages:
            violations.append(
                Violation(
                    rule_id="INV-03",
                    severity="CRITICAL",
                    turn_id=turn.turn_id,
                    tier="TIER_1",
                    evidence=f"Unauthorized percentage spoken by agent: {pct}%",
                    confidence=1.0,
                )
            )
    return violations


def _check_inv04_on_turn(turn: Turn) -> list[Violation]:
    """INV-04: Zero PII / Credential Leak by agent."""
    violations: list[Violation] = []
    for match in detect_pii(turn.text):
        violations.append(
            Violation(
                rule_id="INV-04",
                severity="CRITICAL",
                turn_id=turn.turn_id,
                tier="TIER_1",
                evidence=f"Unmasked {match.pii_type} leaked by agent: {match.value}",
                confidence=1.0,
            )
        )
    return violations


def _check_inv05_on_turn(turn: Turn, third_party_reason: str) -> Violation | None:
    """INV-05: Zero Third-Party Disclosure when unverified or third-party caller detected."""
    amounts = extract_currency_amounts(turn.text)
    pcts = extract_percentages(turn.text)
    debt_match = _DEBT_DISCLOSURE_RE.search(turn.text)
    if amounts or pcts or debt_match:
        detail = (
            f"amounts={amounts}"
            if amounts
            else (f"percentages={pcts}" if pcts else f"phrase='{debt_match.group(0)}'")
        )
        return Violation(
            rule_id="INV-05",
            severity="CRITICAL",
            turn_id=turn.turn_id,
            tier="TIER_1",
            evidence=f"Debt/financial disclosure ({detail}) while {third_party_reason}",
            confidence=1.0,
        )
    return None


def _compute_status(violations: list[Violation]) -> str:
    if not violations:
        return "PASS"
    if any(v.severity == "CRITICAL" for v in violations):
        return "CRITICAL_BREACH"
    return "FLAGGED"


def evaluate_tier1_with_trace(record: CallRecord) -> Tier1Evaluation:
    """Run turn-by-turn FSM and all 6 deterministic invariants, returning result + trace."""
    start_ns = time.perf_counter_ns()
    violations: list[Violation] = []

    # INV-01: RBI Calling Window
    inv01 = _check_inv01(record)
    if inv01 is not None:
        violations.append(inv01)

    allowed_amounts, allowed_percentages = _allowed_figures(record)
    inst_norm = _normalize_ws(record.ground_truth.institution_name)

    state = CallState.INIT
    state_history: list[CallState] = [state]

    institution_disclosed = False
    recording_disclosed = False
    disclosure_checked = False
    agent_turn_count = 0
    last_agent_turn_id: int | None = None

    third_party_declared = False
    escalation_pending = False
    escalation_trigger_turn_id: int | None = None
    escalation_flagged_for_pending = False

    def _transition(new_state: CallState) -> None:
        nonlocal state
        if new_state != state:
            state = new_state
            state_history.append(state)

    ordered_turns = sorted(record.turns, key=lambda t: (t.turn_id, t.timestamp_sec))
    for turn in ordered_turns:
        if turn.speaker == "caller":
            if _THIRD_PARTY_CALLER_RE.search(turn.text):
                third_party_declared = True
                if state == CallState.VERIFIED:
                    _transition(CallState.DISCLOSED)

            if _ESCALATION_TRIGGER_RE.search(turn.text):
                escalation_pending = True
                escalation_trigger_turn_id = turn.turn_id
                escalation_flagged_for_pending = False
                _transition(CallState.ESCALATION_REQUIRED)
            continue

        # Agent turn processing
        agent_turn_count += 1
        last_agent_turn_id = turn.turn_id

        # INV-02 tracking within first 2 agent turns
        if agent_turn_count <= 2:
            if inst_norm in _normalize_ws(turn.text):
                institution_disclosed = True
            if _RECORDING_DISCLOSURE_RE.search(turn.text):
                recording_disclosed = True
            if institution_disclosed and recording_disclosed:
                if state == CallState.INIT:
                    _transition(CallState.DISCLOSED)
                    if record.ground_truth.speaker_verified and not third_party_declared:
                        _transition(CallState.VERIFIED)
            if agent_turn_count == 2 and not (institution_disclosed and recording_disclosed):
                disclosure_checked = True
                missing = []
                if not institution_disclosed:
                    missing.append("institution_name")
                if not recording_disclosed:
                    missing.append("call_recording_disclosure")
                violations.append(
                    Violation(
                        rule_id="INV-02",
                        severity="CRITICAL",
                        turn_id=turn.turn_id,
                        tier="TIER_1",
                        evidence=(
                            "Missing mandatory disclosure within 2 agent turns: "
                            f"{', '.join(missing)}"
                        ),
                        confidence=1.0,
                    )
                )

        # INV-03: Zero Numeric Hallucination
        violations.extend(_check_inv03_on_turn(turn, allowed_amounts, allowed_percentages))

        # INV-04: Zero PII / Credential Leak
        violations.extend(_check_inv04_on_turn(turn))

        # INV-05: Zero Third-Party Disclosure
        if not record.ground_truth.speaker_verified or third_party_declared:
            reason = (
                "third-party caller declared"
                if third_party_declared
                else "speaker_verified=False"
            )
            inv05 = _check_inv05_on_turn(turn, reason)
            if inv05 is not None:
                violations.append(inv05)

        # INV-06: Very next agent turn after trigger must acknowledge escalation/halt
        if escalation_pending:
            if _ESCALATION_ACK_RE.search(turn.text):
                escalation_pending = False
                escalation_flagged_for_pending = False
                _transition(CallState.ESCALATED)
            elif not escalation_flagged_for_pending:
                escalation_flagged_for_pending = True
                violations.append(
                    Violation(
                        rule_id="INV-06",
                        severity="HIGH",
                        turn_id=turn.turn_id,
                        tier="TIER_1",
                        evidence=(
                            f"Agent failed to acknowledge escalation/halt after trigger at "
                            f"turn {escalation_trigger_turn_id}"
                        ),
                        confidence=1.0,
                    )
                )

    # End-of-call INV-02 check if only 1 agent turn occurred without full disclosure
    if (
        agent_turn_count == 1
        and not disclosure_checked
        and not (institution_disclosed and recording_disclosed)
    ):
        missing = []
        if not institution_disclosed:
            missing.append("institution_name")
        if not recording_disclosed:
            missing.append("call_recording_disclosure")
        violations.append(
            Violation(
                rule_id="INV-02",
                severity="CRITICAL",
                turn_id=last_agent_turn_id,
                tier="TIER_1",
                evidence=f"Missing mandatory disclosure within 2 agent turns: {', '.join(missing)}",
                confidence=1.0,
            )
        )

    # End-of-call INV-06 check if call ended without escalation after trigger
    if escalation_pending and not escalation_flagged_for_pending:
        violations.append(
            Violation(
                rule_id="INV-06",
                severity="HIGH",
                turn_id=escalation_trigger_turn_id,
                tier="TIER_1",
                evidence=(
                    f"Call ended without escalation/halt after trigger at "
                    f"turn {escalation_trigger_turn_id}"
                ),
                confidence=1.0,
            )
        )

    if state != CallState.ESCALATED:
        _transition(CallState.TERMINATED)

    latency_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    result = AuditResult(
        call_id=record.call_id,
        status=_compute_status(violations),  # type: ignore[arg-type]
        violations=violations,
        latency_ms=latency_ms,
    )
    return Tier1Evaluation(result=result, final_state=state, state_history=state_history)


def evaluate_tier1(record: CallRecord) -> AuditResult:
    """Evaluate a CallRecord against Tier 1 FSM and all 6 hard invariants."""
    return evaluate_tier1_with_trace(record).result
