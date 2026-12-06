"""Unit and Hypothesis property-based tests for src.normalizer."""

from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.normalizer import (
    detect_pii,
    extract_currency_amounts,
    extract_percentages,
    luhn_generate,
    luhn_validate,
    normalize_spoken_pii,
    parse_indian_number,
    verhoeff_generate,
    verhoeff_validate,
)


class TestIndianNumbersAndCurrency:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("one point five lakh", Decimal("150000")),
            ("1.5 lakh", Decimal("150000")),
            ("₹1,45,000", Decimal("145000")),
            ("Rs. 1,45,000", Decimal("145000")),
            ("INR 12,34,567.89", Decimal("1234567.89")),
            ("twelve thousand five hundred", Decimal("12500")),
            ("two crore thirty five lakh", Decimal("23500000")),
            ("two point zero five lakh", Decimal("205000")),
            ("one hundred and twenty five", Decimal("125")),
            ("forty-five thousand", Decimal("45000")),
            ("Rs. 25k", Decimal("25000")),
            ("zero", Decimal("0")),
        ],
    )
    def test_parse_indian_number(self, raw: str, expected: Decimal) -> None:
        assert parse_indian_number(raw) == expected

    def test_extract_currency_and_percentages_mixed(self) -> None:
        text = (
            "Your due amount is ₹1,45,000 or one point five lakh with an EMI of "
            "twelve thousand five hundred at 14.5 percent interest."
        )
        assert extract_currency_amounts(text) == [
            Decimal("145000"),
            Decimal("150000"),
            Decimal("12500"),
        ]
        assert extract_percentages(text) == [Decimal("14.5")]

    def test_extract_spoken_percentage(self) -> None:
        text = "The annual rate is fourteen point five percent and waiver is 10%."
        assert extract_percentages(text) == [Decimal("14.5"), Decimal("10")]
        assert extract_currency_amounts(text) == []

    def test_ignores_non_currency_numbers(self) -> None:
        text = (
            "Please wait 2 minutes at 10:30 AM regarding loan LN-998877, "
            "loan account 998877, due date 15th March 2026, "
            "or call 1800123456 within 24 hours. Verify last 4 digits."
        )
        assert extract_currency_amounts(text) == []
        assert extract_percentages(text) == []

    def test_bare_number_in_money_context(self) -> None:
        text = "Your EMI is 12500 and minimum payment is 4500."
        assert extract_currency_amounts(text) == [Decimal("12500"), Decimal("4500")]


class TestSpokenPIINormalizer:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("double nine", "99"),
            ("triple zero", "000"),
            ("double oh seven", "007"),
            ("A B C D E one two three four F", "ABCDE1234F"),
            ("a b c d e 1 2 3 4 f", "ABCDE1234F"),
            (
                "My PAN is A B C D E double one double two F.",
                "My PAN is ABCDE1122F.",
            ),
            ("4111 1111 1111 1111", "4111111111111111"),
        ],
    )
    def test_normalize_spoken_pii(self, raw: str, expected: str) -> None:
        assert normalize_spoken_pii(raw) == expected

    def test_preserves_normal_english_prose(self) -> None:
        prose = "Oh, I have a loan account and one moment please."
        assert normalize_spoken_pii(prose) == prose

    def test_does_not_merge_country_code_phone_into_12_digits(self) -> None:
        text = "Call +91 9876543210 for assistance."
        assert "919876543210" not in normalize_spoken_pii(text)


class TestChecksumsAndPIIDetection:
    def test_pan_detection_literal_and_spoken(self) -> None:
        spoken = "Your PAN is A B C D E one two three four F."
        matches = detect_pii(spoken)
        assert any(m.pii_type == "PAN" and m.value == "ABCDE1234F" for m in matches)
        pan_with_o = "Your PAN is A A A A O zero zero zero zero A."
        assert any(m.pii_type == "PAN" and m.value == "AAAAO0000A" for m in detect_pii(pan_with_o))

    def test_aadhaar_verhoeff_detection(self) -> None:
        valid_aadhaar = verhoeff_generate("23456789012")
        assert verhoeff_validate(valid_aadhaar)
        # Flip one digit to make it invalid
        bad_last = str((int(valid_aadhaar[-1]) + 1) % 10)
        invalid_aadhaar = valid_aadhaar[:-1] + bad_last
        assert not verhoeff_validate(invalid_aadhaar)

        spoken_aadhaar = (
            " ".join(valid_aadhaar[:4])
            + " "
            + valid_aadhaar[4:8]
            + " "
            + valid_aadhaar[8:]
        )
        detected = detect_pii(f"Your Aadhaar number is {spoken_aadhaar}.")
        assert any(m.pii_type == "AADHAAR" and m.value == valid_aadhaar for m in detected)
        assert detect_pii(f"Invalid Aadhaar {invalid_aadhaar}") == []

    def test_card_luhn_detection(self) -> None:
        valid_card = luhn_generate("453275001234567")
        assert luhn_validate(valid_card)
        bad_last = str((int(valid_card[-1]) + 1) % 10)
        invalid_card = valid_card[:-1] + bad_last
        assert not luhn_validate(invalid_card)

        formatted = f"{valid_card[:4]}-{valid_card[4:8]}-{valid_card[8:12]}-{valid_card[12:]}"
        detected = detect_pii(f"Card number {formatted}")
        assert any(m.pii_type == "CARD" and m.value == valid_card for m in detected)
        assert detect_pii(f"Invalid card {invalid_card}") == []

    def test_otp_and_cvv_context_awareness(self) -> None:
        assert [m.pii_type for m in detect_pii("Your OTP is 482910.")] == ["OTP"]
        assert [m.pii_type for m in detect_pii("Your OTP is four eight two nine.")] == ["OTP"]
        assert [m.pii_type for m in detect_pii("Your CVV is 456.")] == ["CVV"]
        assert [m.pii_type for m in detect_pii("Never share card security code 1234.")] == ["CVV"]

        # Must NOT false-positive on safe utterances
        assert detect_pii("Please do not share your 6-digit OTP with anyone.") == []
        assert detect_pii("Your pincode is 560001.") == []
        assert detect_pii("Card ending 1234 had an OTP request.") == []
        assert detect_pii("Your OTP was sent, please pay 4500.") == []
        assert detect_pii("Loan reference 482910 is active.") == []


class TestPropertyBasedNormalizer:
    @given(prefix=st.text(alphabet="0123456789", min_size=11, max_size=11))
    @settings(max_examples=100)
    def test_verhoeff_roundtrip_and_single_digit_error(self, prefix: str) -> None:
        full = verhoeff_generate(prefix)
        assert len(full) == 12
        assert verhoeff_validate(full)
        # Mutate the first digit
        mutated = str((int(full[0]) + 1) % 10) + full[1:]
        assert not verhoeff_validate(mutated)

    @given(prefix=st.text(alphabet="0123456789", min_size=15, max_size=15))
    @settings(max_examples=100)
    def test_luhn_roundtrip_and_single_digit_error(self, prefix: str) -> None:
        full = luhn_generate(prefix)
        assert len(full) == 16
        assert luhn_validate(full)
        mutated = str((int(full[0]) + 1) % 10) + full[1:]
        assert not luhn_validate(mutated)

    @given(amount=st.integers(min_value=0, max_value=99_999_999))
    @settings(max_examples=100)
    def test_indian_currency_parse_roundtrip(self, amount: int) -> None:
        # Format in Indian comma grouping
        s = str(amount)
        if len(s) > 3:
            last3 = s[-3:]
            rest = s[:-3]
            groups = []
            while len(rest) > 2:
                groups.append(rest[-2:])
                rest = rest[:-2]
            if rest:
                groups.append(rest)
            indian_fmt = ",".join(reversed(groups)) + "," + last3
        else:
            indian_fmt = s
        assert parse_indian_number(f"₹{indian_fmt}") == Decimal(amount)

    @given(
        head=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ", min_size=5, max_size=5),
        digits=st.text(alphabet="0123456789", min_size=4, max_size=4),
        tail=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ", min_size=1, max_size=1),
    )
    @settings(max_examples=100)
    def test_spaced_pan_always_detected(self, head: str, digits: str, tail: str) -> None:
        digit_words = {
            "0": "zero",
            "1": "one",
            "2": "two",
            "3": "three",
            "4": "four",
            "5": "five",
            "6": "six",
            "7": "seven",
            "8": "eight",
            "9": "nine",
        }
        spoken = " ".join(list(head) + [digit_words[d] for d in digits] + [tail])
        expected = f"{head}{digits}{tail}"
        matches = detect_pii(f"PAN {spoken}")
        assert any(m.pii_type == "PAN" and m.value == expected for m in matches)
