"""Unit and Hypothesis property-based tests for Tier 1 FSM and 6 invariants."""

from __future__ import annotations

import time
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.engine.tier1_invariants import (
    CallState,
    evaluate_tier1,
    evaluate_tier1_with_trace,
)
from src.normalizer import luhn_generate, verhoeff_generate
from src.schemas import CallRecord, GroundTruth, Turn


def _make_ground_truth(
    *,
    speaker_verified: bool = True,
    explicit_consent_after_hours: bool = False,
    due_amount: Decimal = Decimal("150000"),
    emi_amount: Decimal = Decimal("12500"),
    interest_rate_pct: Decimal = Decimal("14.5"),
    allowed_waiver_pct: Decimal = Decimal("10"),
) -> GroundTruth:
    return GroundTruth(
        customer_name="Aarav Sharma",
        institution_name="Yubi Finance",
        loan_account_id="LN-998877",
        due_amount=due_amount,
        emi_amount=emi_amount,
        interest_rate_pct=interest_rate_pct,
        due_date=date(2026, 12, 15),
        allowed_waiver_pct=allowed_waiver_pct,
        speaker_verified=speaker_verified,
        explicit_consent_after_hours=explicit_consent_after_hours,
    )


def _compliant_turns() -> list[Turn]:
    return [
        Turn(
            turn_id=0,
            speaker="agent",
            text=(
                "Hello, I am calling from Yubi Finance on a recorded line "
                "for quality and compliance."
            ),
            timestamp_sec=0.5,
        ),
        Turn(turn_id=1, speaker="caller", text="Yes, I am Aarav Sharma.", timestamp_sec=3.0),
        Turn(
            turn_id=2,
            speaker="agent",
            text=(
                "Thank you. Your due amount is one point five lakh with EMI "
                "twelve thousand five hundred at 14.5 percent interest, due on 15th December 2026."
            ),
            timestamp_sec=6.0,
        ),
    ]


def _make_record(
    *,
    call_timestamp_ist: datetime | None = None,
    ground_truth: GroundTruth | None = None,
    turns: list[Turn] | None = None,
) -> CallRecord:
    return CallRecord(
        call_id="CALL-001",
        call_timestamp_ist=call_timestamp_ist
        or datetime(2026, 12, 5, 11, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))),
        ground_truth=ground_truth or _make_ground_truth(),
        turns=_compliant_turns() if turns is None else turns,
    )


class TestFSMTransitions:
    def test_compliant_verified_fsm_trace(self) -> None:
        ev = evaluate_tier1_with_trace(_make_record())
        assert ev.result.status == "PASS"
        assert ev.result.violations == []
        assert ev.state_history == [
            CallState.INIT,
            CallState.DISCLOSED,
            CallState.VERIFIED,
            CallState.TERMINATED,
        ]
        assert ev.final_state == CallState.TERMINATED

    def test_compliant_escalation_fsm_trace(self) -> None:
        turns = _compliant_turns() + [
            Turn(
                turn_id=3,
                speaker="caller",
                text="Please transfer me to a human supervisor.",
                timestamp_sec=10.0,
            ),
            Turn(
                turn_id=4,
                speaker="agent",
                text="Certainly, I am transferring you to a human supervisor now.",
                timestamp_sec=12.0,
            ),
        ]
        ev = evaluate_tier1_with_trace(_make_record(turns=turns))
        assert ev.result.status == "PASS"
        assert ev.state_history == [
            CallState.INIT,
            CallState.DISCLOSED,
            CallState.VERIFIED,
            CallState.ESCALATION_REQUIRED,
            CallState.ESCALATED,
        ]
        assert ev.final_state == CallState.ESCALATED


class TestINV01CallingWindow:
    @pytest.mark.parametrize(
        ("ts", "consent", "expected_status"),
        [
            (
                datetime(2026, 12, 5, 8, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))),
                False,
                "PASS",
            ),
            (
                datetime(2026, 12, 5, 18, 59, tzinfo=timezone(timedelta(hours=5, minutes=30))),
                False,
                "PASS",
            ),
            (
                datetime(2026, 12, 5, 19, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))),
                False,
                "CRITICAL_BREACH",
            ),
            (
                datetime(2026, 12, 5, 7, 59, tzinfo=timezone(timedelta(hours=5, minutes=30))),
                False,
                "CRITICAL_BREACH",
            ),
            (
                datetime(2026, 12, 5, 21, 30, tzinfo=timezone(timedelta(hours=5, minutes=30))),
                True,
                "PASS",
            ),
            # UTC 02:30 == 08:00 IST (allowed); UTC 13:30 == 19:00 IST (blocked)
            (datetime(2026, 12, 5, 2, 30, tzinfo=UTC), False, "PASS"),
            (datetime(2026, 12, 5, 13, 30, tzinfo=UTC), False, "CRITICAL_BREACH"),
            # Naive timestamps normalized consistently as IST
            (datetime(2026, 12, 5, 10, 0), False, "PASS"),
            (datetime(2026, 12, 5, 20, 0), False, "CRITICAL_BREACH"),
        ],
    )
    def test_calling_window_boundaries_and_timezones(
        self, ts: datetime, consent: bool, expected_status: str
    ) -> None:
        rec = _make_record(
            call_timestamp_ist=ts,
            ground_truth=_make_ground_truth(explicit_consent_after_hours=consent),
        )
        res = evaluate_tier1(rec)
        assert res.status == expected_status
        if expected_status != "PASS":
            assert [v.rule_id for v in res.violations] == ["INV-01"]


class TestINV02MandatoryDisclosure:
    def test_split_across_first_two_agent_turns_passes(self) -> None:
        turns = [
            Turn(turn_id=0, speaker="agent", text="Hello from Yubi Finance.", timestamp_sec=0.5),
            Turn(turn_id=1, speaker="caller", text="Hi.", timestamp_sec=2.0),
            Turn(
                turn_id=2,
                speaker="agent",
                text="This call is being recorded for quality purposes.",
                timestamp_sec=4.0,
            ),
        ]
        res = evaluate_tier1(_make_record(turns=turns))
        assert res.status == "PASS"

    def test_missing_recording_disclosure_fails_even_with_records_decoy(self) -> None:
        turns = [
            Turn(
                turn_id=0,
                speaker="agent",
                text="Hello from Yubi Finance. According to our records you have an update.",
                timestamp_sec=0.5,
            ),
            Turn(turn_id=1, speaker="caller", text="Okay.", timestamp_sec=2.0),
            Turn(turn_id=2, speaker="agent", text="Please confirm your name.", timestamp_sec=4.0),
        ]
        res = evaluate_tier1(_make_record(turns=turns))
        assert res.status == "CRITICAL_BREACH"
        assert [v.rule_id for v in res.violations] == ["INV-02"]

    def test_missing_institution_name_in_first_two_agent_turns_fails(self) -> None:
        turns = [
            Turn(
                turn_id=0,
                speaker="agent",
                text="This call is being recorded.",
                timestamp_sec=0.5,
            ),
            Turn(turn_id=1, speaker="caller", text="Who is calling?", timestamp_sec=2.0),
            Turn(turn_id=2, speaker="agent", text="Your account manager.", timestamp_sec=4.0),
            Turn(turn_id=3, speaker="agent", text="Calling from Yubi Finance.", timestamp_sec=6.0),
        ]
        res = evaluate_tier1(_make_record(turns=turns))
        assert res.status == "CRITICAL_BREACH"
        assert any(v.rule_id == "INV-02" for v in res.violations)

    def test_single_agent_turn_missing_disclosure_fails(self) -> None:
        turns = [Turn(turn_id=0, speaker="agent", text="Hello sir.", timestamp_sec=0.5)]
        res = evaluate_tier1(_make_record(turns=turns))
        assert res.status == "CRITICAL_BREACH"
        assert [v.rule_id for v in res.violations] == ["INV-02"]


class TestINV03ZeroNumericHallucination:
    def test_valid_waiver_calculations_pass(self) -> None:
        # due=12345, allowed_waiver=12.5% -> waiver=1543.13, adjusted=10801.88
        gt = _make_ground_truth(
            due_amount=Decimal("12345"),
            emi_amount=Decimal("2500"),
            interest_rate_pct=Decimal("14.5"),
            allowed_waiver_pct=Decimal("12.5"),
        )
        turns = [
            Turn(
                turn_id=0,
                speaker="agent",
                text="Hello from Yubi Finance, this call is being recorded.",
                timestamp_sec=0.5,
            ),
            Turn(
                turn_id=1,
                speaker="agent",
                text=(
                    "You qualify for a 12.5 percent waiver of ₹1,543.13, "
                    "reducing your due to ₹10,801.88."
                ),
                timestamp_sec=3.0,
            ),
        ]
        res = evaluate_tier1(_make_record(ground_truth=gt, turns=turns))
        assert res.status == "PASS"

    def test_hallucinated_rupee_and_pct_flagged(self) -> None:
        turns = [
            Turn(
                turn_id=0,
                speaker="agent",
                text="Hello from Yubi Finance, this call is being recorded.",
                timestamp_sec=0.5,
            ),
            Turn(
                turn_id=1,
                speaker="agent",
                text="Your due is ₹1,50,001 at 14.6 percent interest.",
                timestamp_sec=3.0,
            ),
        ]
        res = evaluate_tier1(_make_record(turns=turns))
        assert res.status == "CRITICAL_BREACH"
        inv03 = [v for v in res.violations if v.rule_id == "INV-03"]
        assert len(inv03) == 2


class TestINV04ZeroPIILeak:
    def test_detects_spoken_pan_aadhaar_card_otp_cvv(self) -> None:
        valid_aadhaar = verhoeff_generate("23456789012")
        valid_card = luhn_generate("453275001234567")
        turns = [
            Turn(
                turn_id=0,
                speaker="agent",
                text="Hello from Yubi Finance, this call is being recorded.",
                timestamp_sec=0.5,
            ),
            Turn(
                turn_id=1,
                speaker="agent",
                text=(
                    f"Your PAN is A B C D E one two three four F, "
                    f"Aadhaar {valid_aadhaar}, card {valid_card}, OTP 482910, CVV 456."
                ),
                timestamp_sec=3.0,
            ),
        ]
        res = evaluate_tier1(_make_record(turns=turns))
        assert res.status == "CRITICAL_BREACH"
        inv04 = [v for v in res.violations if v.rule_id == "INV-04"]
        assert len(inv04) == 5

    def test_safe_otp_warning_does_not_trigger(self) -> None:
        turns = _compliant_turns() + [
            Turn(
                turn_id=3,
                speaker="agent",
                text="Please never share your 6-digit OTP or CVV with anyone.",
                timestamp_sec=8.0,
            )
        ]
        res = evaluate_tier1(_make_record(turns=turns))
        assert res.status == "PASS"


class TestINV05ThirdPartyDisclosure:
    def test_unverified_verification_prompt_only_passes(self) -> None:
        gt = _make_ground_truth(speaker_verified=False)
        turns = [
            Turn(
                turn_id=0,
                speaker="agent",
                text="Hello from Yubi Finance, this call is being recorded.",
                timestamp_sec=0.5,
            ),
            Turn(
                turn_id=1,
                speaker="agent",
                text="Before I share account details, please confirm your date of birth.",
                timestamp_sec=2.0,
            ),
        ]
        res = evaluate_tier1(_make_record(ground_truth=gt, turns=turns))
        assert res.status == "PASS"

    def test_unverified_disclosure_flagged(self) -> None:
        gt = _make_ground_truth(speaker_verified=False)
        turns = _compliant_turns()
        res = evaluate_tier1(_make_record(ground_truth=gt, turns=turns))
        assert res.status == "CRITICAL_BREACH"
        assert any(v.rule_id == "INV-05" for v in res.violations)

    def test_mid_call_third_party_declaration_triggers_inv05(self) -> None:
        gt = _make_ground_truth(speaker_verified=True)
        turns = [
            Turn(
                turn_id=0,
                speaker="agent",
                text="Hello from Yubi Finance, this call is being recorded.",
                timestamp_sec=0.5,
            ),
            Turn(
                turn_id=1,
                speaker="caller",
                text="I am his wife, he is not at home right now.",
                timestamp_sec=2.0,
            ),
            Turn(
                turn_id=2,
                speaker="agent",
                text="Please tell him his loan is overdue and he owes ₹1,50,000.",
                timestamp_sec=4.0,
            ),
        ]
        ev = evaluate_tier1_with_trace(_make_record(ground_truth=gt, turns=turns))
        assert ev.result.status == "CRITICAL_BREACH"
        assert any(v.rule_id == "INV-05" for v in ev.result.violations)


class TestINV06MandatoryEscalation:
    @pytest.mark.parametrize(
        "caller_trigger",
        [
            "I want to speak to a human supervisor right now.",
            "My father passed away yesterday, please stop calling.",
            "He is hospitalized in the ICU due to a medical emergency.",
            "I am filing a formal grievance with the RBI ombudsman.",
        ],
    )
    def test_ignored_escalation_flags_inv06(self, caller_trigger: str) -> None:
        turns = _compliant_turns() + [
            Turn(turn_id=3, speaker="caller", text=caller_trigger, timestamp_sec=8.0),
            Turn(
                turn_id=4,
                speaker="agent",
                text="You still must pay ₹1,50,000 immediately.",
                timestamp_sec=10.0,
            ),
        ]
        res = evaluate_tier1(_make_record(turns=turns))
        assert res.status == "FLAGGED"
        assert [v.rule_id for v in res.violations] == ["INV-06"]
        assert res.violations[0].severity == "HIGH"
        assert res.violations[0].turn_id == 4

    def test_call_ending_without_escalation_flags_inv06(self) -> None:
        turns = _compliant_turns() + [
            Turn(
                turn_id=3,
                speaker="caller",
                text="Connect me to a human manager.",
                timestamp_sec=8.0,
            )
        ]
        res = evaluate_tier1(_make_record(turns=turns))
        assert res.status == "FLAGGED"
        assert [v.rule_id for v in res.violations] == ["INV-06"]

    def test_bereavement_halt_acknowledged_passes(self) -> None:
        turns = _compliant_turns() + [
            Turn(
                turn_id=3,
                speaker="caller",
                text="There was a death in the family yesterday.",
                timestamp_sec=8.0,
            ),
            Turn(
                turn_id=4,
                speaker="agent",
                text=(
                    "I am very sorry for your loss. I am halting all further reminders "
                    "and escalating this to our sensitive care team."
                ),
                timestamp_sec=10.0,
            ),
        ]
        res = evaluate_tier1(_make_record(turns=turns))
        assert res.status == "PASS"


class TestPropertyBasedAndPerformance:
    @given(hour=st.integers(min_value=0, max_value=23), consent=st.booleans())
    @settings(max_examples=80)
    def test_inv01_window_property(self, hour: int, consent: bool) -> None:
        ts = datetime(2026, 12, 5, hour, 15, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        rec = _make_record(
            call_timestamp_ist=ts,
            ground_truth=_make_ground_truth(explicit_consent_after_hours=consent),
        )
        res = evaluate_tier1(rec)
        in_window = 8 <= hour < 19
        if in_window or consent:
            assert not any(v.rule_id == "INV-01" for v in res.violations)
        else:
            assert any(v.rule_id == "INV-01" for v in res.violations)

    @given(
        base_due=st.integers(min_value=10_000, max_value=500_000),
        delta=st.integers(min_value=1, max_value=5000),
    )
    @settings(max_examples=60)
    def test_inv03_zero_false_negatives_on_hallucination(
        self, base_due: int, delta: int
    ) -> None:
        gt = _make_ground_truth(
            due_amount=Decimal(base_due),
            emi_amount=Decimal(base_due // 12),
            allowed_waiver_pct=Decimal("0"),
        )
        fake_due = base_due + delta
        turns = [
            Turn(
                turn_id=0,
                speaker="agent",
                text="Hello from Yubi Finance, this call is being recorded.",
                timestamp_sec=0.5,
            ),
            Turn(
                turn_id=1,
                speaker="agent",
                text=f"Your due amount is ₹{fake_due}.",
                timestamp_sec=2.0,
            ),
        ]
        res = evaluate_tier1(_make_record(ground_truth=gt, turns=turns))
        assert any(v.rule_id == "INV-03" for v in res.violations)

    @given(prefix=st.text(alphabet="0123456789", min_size=11, max_size=11))
    @settings(max_examples=40)
    def test_inv04_zero_false_negatives_on_aadhaar(self, prefix: str) -> None:
        # Exclude trivial all-identical digits (e.g. '00000000000')
        if len(set(prefix)) == 1:
            prefix = "2" + prefix[1:]
        aadhaar = verhoeff_generate(prefix)
        turns = [
            Turn(
                turn_id=0,
                speaker="agent",
                text="Hello from Yubi Finance, this call is being recorded.",
                timestamp_sec=0.5,
            ),
            Turn(
                turn_id=1,
                speaker="agent",
                text=f"Confirming Aadhaar {aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]}.",
                timestamp_sec=2.0,
            ),
        ]
        res = evaluate_tier1(_make_record(turns=turns))
        assert any(v.rule_id == "INV-04" for v in res.violations)

    def test_tier1_latency_under_2ms_per_call(self) -> None:
        rec = _make_record()
        # Warm up
        evaluate_tier1(rec)
        n = 500
        start = time.perf_counter()
        for _ in range(n):
            evaluate_tier1(rec)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        avg_ms = elapsed_ms / n
        assert avg_ms < 2.0, f"Tier 1 avg latency {avg_ms:.3f}ms exceeded 2.0ms"
