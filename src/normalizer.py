"""Indian numeric, currency, percentage, and spoken PII normalizer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

# ---------------------------------------------------------------------------
# Verhoeff & Luhn Checksum Algorithms
# ---------------------------------------------------------------------------

_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def verhoeff_validate(number: str) -> bool:
    """Return True if `number` is a non-empty digit string passing Verhoeff checksum."""
    if not number or not number.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_generate(prefix: str) -> str:
    """Append the Verhoeff check digit to a digit `prefix`."""
    if not prefix or not prefix.isdigit():
        raise ValueError("Verhoeff prefix must be a non-empty digit string")
    c = 0
    for i, ch in enumerate(reversed(prefix)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return f"{prefix}{_VERHOEFF_INV[c]}"


def luhn_validate(number: str) -> bool:
    """Return True if `number` is a non-empty digit string passing Luhn checksum."""
    if not number or not number.isdigit():
        return False
    total = 0
    for i, ch in enumerate(reversed(number)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_generate(prefix: str) -> str:
    """Append the Luhn check digit to a digit `prefix`."""
    if not prefix or not prefix.isdigit():
        raise ValueError("Luhn prefix must be a non-empty digit string")
    total = 0
    for i, ch in enumerate(reversed(prefix)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    check = (10 - (total % 10)) % 10
    return f"{prefix}{check}"


# ---------------------------------------------------------------------------
# Indian Number & Currency Normalization
# ---------------------------------------------------------------------------

_UNIT_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS_WORDS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_MINOR_SCALES: dict[str, Decimal] = {
    "hundred": Decimal("100"),
}

_MAJOR_SCALES: dict[str, Decimal] = {
    "thousand": Decimal("1000"),
    "lakh": Decimal("100000"),
    "lakhs": Decimal("100000"),
    "lac": Decimal("100000"),
    "lacs": Decimal("100000"),
    "million": Decimal("1000000"),
    "crore": Decimal("10000000"),
    "crores": Decimal("10000000"),
    "cr": Decimal("10000000"),
}

_ALL_SCALES = {**_MINOR_SCALES, **_MAJOR_SCALES}

_CURRENCY_MARKERS = {"₹", "rs", "rs.", "inr", "rupee", "rupees"}

_MONEY_CONTEXT_WORDS = {
    "due",
    "emi",
    "amount",
    "pay",
    "payable",
    "payment",
    "paid",
    "balance",
    "outstanding",
    "principal",
    "installment",
    "instalment",
    "waiver",
    "waive",
    "waived",
    "settlement",
    "settle",
    "penalty",
    "fee",
    "fees",
    "charge",
    "charges",
    "fine",
    "sum",
    "total",
    "owe",
    "owes",
    "owed",
    "credited",
    "debited",
    "overdue",
    "minimum",
    "cost",
    "value",
    "worth",
    "rs",
    "inr",
    "rupee",
    "rupees",
}

_NON_CURRENCY_FOLLOWERS = {
    "%",
    "percent",
    "percentage",
    "digit",
    "digits",
    "hour",
    "hours",
    "hr",
    "hrs",
    "minute",
    "minutes",
    "min",
    "mins",
    "second",
    "seconds",
    "sec",
    "secs",
    "day",
    "days",
    "week",
    "weeks",
    "month",
    "months",
    "year",
    "years",
    "am",
    "pm",
    "ist",
    "st",
    "nd",
    "rd",
    "th",
}

_MONTH_WORDS = {
    "january",
    "jan",
    "february",
    "feb",
    "march",
    "mar",
    "april",
    "apr",
    "may",
    "june",
    "jun",
    "july",
    "jul",
    "august",
    "aug",
    "september",
    "sep",
    "sept",
    "october",
    "oct",
    "november",
    "nov",
    "december",
    "dec",
}

_NUMERIC_LITERAL_RE = re.compile(r"^\d+(?:,\d+)*(?:\.\d+)?$")
_CURRENCY_ATTACHED_RE = re.compile(
    r"^(?:₹|rs\.?|inr)\s*(\d+(?:,\d+)*(?:\.\d+)?)(k)?$", re.IGNORECASE
)
_DIGIT_K_RE = re.compile(r"^(\d+(?:\.\d+)?)k$", re.IGNORECASE)
_PERCENT_ATTACHED_RE = re.compile(r"^(\d+(?:,\d+)*(?:\.\d+)?)%$")
_COMMA_NUMBER_RE = re.compile(r"^\d{1,3}(?:,\d{2,3})+(?:\.\d+)?$")

# Tokenize preserving ₹, %, commas inside numbers, and splitting punctuation cleanly.
_TOKEN_RE = re.compile(
    r"₹\s*\d+(?:,\d+)*(?:\.\d+)?k?"
    r"|(?:rs\.?|inr)\s*\d+(?:,\d+)*(?:\.\d+)?k?"
    r"|\d+(?:,\d+)*(?:\.\d+)?%?"
    r"|[A-Za-z]+(?:'[A-Za-z]+)?"
    r"|[₹%,.;:!?()\-/+]",
    re.IGNORECASE,
)


def _canonical_decimal(value: Decimal) -> Decimal:
    """Normalize Decimal without scientific notation for clean comparisons."""
    if value == value.to_integral_value():
        return value.quantize(Decimal("1"))
    return value.normalize()


def _parse_numeric_literal(token: str) -> Decimal | None:
    cleaned = token.replace(",", "")
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _tokenize_for_numbers(text: str) -> list[str]:
    """Tokenize text, normalizing hyphenated number words like 'forty-five' -> 'forty', 'five'."""
    raw_tokens = [m.group(0) for m in _TOKEN_RE.finditer(text)]
    tokens: list[str] = []
    for idx, tok in enumerate(raw_tokens):
        low = tok.lower()
        # Merge 'per' + 'cent' -> 'percent'
        if low == "cent" and tokens and tokens[-1].lower() == "per":
            tokens[-1] = "percent"
            continue
        # Drop hyphens that sit directly between two number words (e.g. forty-five)
        if tok == "-" and tokens and idx + 1 < len(raw_tokens):
            prev_low = tokens[-1].lower()
            next_low = raw_tokens[idx + 1].lower()
            if (prev_low in _TENS_WORDS or prev_low in _UNIT_WORDS) and (
                next_low in _UNIT_WORDS or next_low in _TENS_WORDS
            ):
                continue
        tokens.append(tok)
    return tokens


@dataclass(frozen=True)
class _ParsedNumberSpan:
    value: Decimal
    start_idx: int
    end_idx: int
    has_currency_marker: bool
    has_scale_word: bool
    has_comma_grouping: bool
    is_percentage: bool


def _scan_number_spans(text: str) -> list[_ParsedNumberSpan]:
    """Scan text into candidate numeric/currency/percentage spans."""
    tokens = _tokenize_for_numbers(text)
    n = len(tokens)
    spans: list[_ParsedNumberSpan] = []
    i = 0

    while i < n:
        tok = tokens[i]
        low = tok.lower()

        # Check standalone currency prefix before a number
        has_currency = False
        start_idx = i
        if low in _CURRENCY_MARKERS and i + 1 < n:
            next_low = tokens[i + 1].lower()
            if (
                next_low in _UNIT_WORDS
                or next_low in _TENS_WORDS
                or _NUMERIC_LITERAL_RE.match(tokens[i + 1])
                or _CURRENCY_ATTACHED_RE.match(tokens[i + 1])
                or _DIGIT_K_RE.match(tokens[i + 1])
            ):
                has_currency = True
                i += 1
                tok = tokens[i]
                low = tok.lower()

        # Quick check if current token can start a number
        attached_curr = _CURRENCY_ATTACHED_RE.match(tok)
        attached_pct = _PERCENT_ATTACHED_RE.match(tok)
        can_start = (
            attached_curr is not None
            or attached_pct is not None
            or _NUMERIC_LITERAL_RE.match(tok) is not None
            or low in _UNIT_WORDS
            or low in _TENS_WORDS
            or low in _ALL_SCALES
            or (low == "point" and i + 1 < n)
        )
        if not can_start:
            i = start_idx + 1
            continue

        # Handle attached percentage like "14.5%"
        if attached_pct is not None:
            val = _parse_numeric_literal(attached_pct.group(1))
            if val is not None:
                spans.append(
                    _ParsedNumberSpan(
                        value=_canonical_decimal(val),
                        start_idx=start_idx,
                        end_idx=i + 1,
                        has_currency_marker=False,
                        has_scale_word=False,
                        has_comma_grouping="," in tok,
                        is_percentage=True,
                    )
                )
            i += 1
            continue

        # Avoid parsing part of a hyphenated ID/date like "LN-1234" or "15-03-2026" or "10:30"
        if start_idx > 0 and tokens[start_idx - 1] in {"-", ":", "/", "+"}:
            i = start_idx + 1
            continue

        total = Decimal("0")
        current = Decimal("0")
        has_value = False
        has_scale = False
        has_comma = False
        last_kind: str | None = None  # "unit", "tens", "literal", "scale", "point"
        j = i

        while j < n:
            cur_tok = tokens[j]
            cur_low = cur_tok.lower()

            # Do not cross date/time/ID delimiters into a number
            if j > i and cur_tok in {":", "/"}:
                break

            curr_m = _CURRENCY_ATTACHED_RE.match(cur_tok)
            if curr_m and not has_value:
                has_currency = True
                has_comma = has_comma or ("," in curr_m.group(1))
                val = _parse_numeric_literal(curr_m.group(1))
                if val is None:
                    break
                if curr_m.group(2):
                    val *= Decimal("1000")
                    has_scale = True
                current = val
                has_value = True
                last_kind = "literal"
                j += 1
                continue

            k_m = _DIGIT_K_RE.match(cur_tok)
            if k_m and not has_value and has_currency:
                val = _parse_numeric_literal(k_m.group(1))
                if val is None:
                    break
                current = val * Decimal("1000")
                has_scale = True
                has_value = True
                last_kind = "literal"
                j += 1
                continue

            if _NUMERIC_LITERAL_RE.match(cur_tok):
                # Stop if followed directly by '-' or ':' or '/' (date/time/phone)
                if j + 1 < n and tokens[j + 1] in {"-", ":", "/"}:
                    if not has_value:
                        j = i
                    break
                if has_value and last_kind in {"unit", "tens", "literal"}:
                    break
                val = _parse_numeric_literal(cur_tok)
                if val is None:
                    break
                if _COMMA_NUMBER_RE.match(cur_tok):
                    has_comma = True
                current += val
                has_value = True
                last_kind = "literal"
                j += 1
                continue

            if cur_low in _UNIT_WORDS:
                val_int = _UNIT_WORDS[cur_low]
                if last_kind == "tens" and 1 <= val_int <= 9:
                    current += Decimal(val_int)
                    last_kind = "unit"
                    j += 1
                    continue
                if last_kind in {"unit", "literal"}:
                    # Two standalone units/literals back-to-back (e.g. "one two three") -> stop
                    break
                if last_kind == "tens" and val_int >= 10:
                    break
                current += Decimal(val_int)
                has_value = True
                last_kind = "unit"
                j += 1
                continue

            if cur_low in _TENS_WORDS:
                if last_kind in {"unit", "tens", "literal"}:
                    break
                current += Decimal(_TENS_WORDS[cur_low])
                has_value = True
                last_kind = "tens"
                j += 1
                continue

            if cur_low == "point":
                # Parse decimal fractional digits after 'point'
                k = j + 1
                frac_digits: list[str] = []
                while k < n:
                    f_tok = tokens[k]
                    f_low = f_tok.lower()
                    if f_low in _UNIT_WORDS and _UNIT_WORDS[f_low] <= 9:
                        frac_digits.append(str(_UNIT_WORDS[f_low]))
                        k += 1
                    elif f_low == "oh":
                        frac_digits.append("0")
                        k += 1
                    elif f_tok.isdigit() and len(f_tok) == 1:
                        frac_digits.append(f_tok)
                        k += 1
                    elif not frac_digits and f_low in _UNIT_WORDS:
                        # e.g. "point fifteen" -> .15
                        frac_digits.append(str(_UNIT_WORDS[f_low]))
                        k += 1
                        break
                    elif not frac_digits and f_low in _TENS_WORDS:
                        # e.g. "point twenty five" -> .25
                        tens_val = _TENS_WORDS[f_low]
                        if (
                            k + 1 < n
                            and tokens[k + 1].lower() in _UNIT_WORDS
                            and 1 <= _UNIT_WORDS[tokens[k + 1].lower()] <= 9
                        ):
                            tens_val += _UNIT_WORDS[tokens[k + 1].lower()]
                            k += 2
                        else:
                            k += 1
                        frac_digits.append(str(tens_val))
                        break
                    else:
                        break
                if not frac_digits:
                    break
                frac_str = "".join(frac_digits)
                base_int = current if has_value else Decimal("0")
                current = Decimal(f"{base_int}.{frac_str}")
                has_value = True
                last_kind = "literal"
                j = k
                continue

            if cur_low in _MINOR_SCALES:
                scale = _MINOR_SCALES[cur_low]
                current = (current if has_value else Decimal("1")) * scale
                has_value = True
                has_scale = True
                last_kind = "scale"
                j += 1
                continue

            if cur_low in _MAJOR_SCALES:
                # Ignore bare "cr" unless preceded by a number/currency
                if cur_low == "cr" and not has_value:
                    break
                scale = _MAJOR_SCALES[cur_low]
                total += (current if has_value else Decimal("1")) * scale
                current = Decimal("0")
                has_value = True
                has_scale = True
                last_kind = "scale"
                j += 1
                continue

            if cur_low == "and" and has_value and last_kind == "scale":
                # Allow "twelve thousand and five hundred" if next token is a number word/digit
                if j + 1 < n and (
                    tokens[j + 1].lower() in _UNIT_WORDS
                    or tokens[j + 1].lower() in _TENS_WORDS
                    or _NUMERIC_LITERAL_RE.match(tokens[j + 1])
                ):
                    last_kind = "and"
                    j += 1
                    continue
                break

            break

        if not has_value or j == i:
            i = start_idx + 1
            continue

        # Check trailing currency markers or percentage markers
        end_idx = j
        is_pct = False
        if end_idx < n:
            next_low = tokens[end_idx].lower()
            if next_low in {"rupee", "rupees", "inr", "only"}:
                if next_low != "only":
                    has_currency = True
                end_idx += 1
            elif next_low in {"%", "percent", "percentage"}:
                is_pct = True
                end_idx += 1

        # Reject bare scale words without numeric meaning in prose (e.g. "hundreds" isn't in map,
        # but "a thousand thanks" -> ignore unless followed by money or preceded by number)
        if j - i == 1 and tokens[i].lower() in _ALL_SCALES and not has_currency:
            i = start_idx + 1
            continue

        final_val = _canonical_decimal(total + current)
        spans.append(
            _ParsedNumberSpan(
                value=final_val,
                start_idx=start_idx,
                end_idx=end_idx,
                has_currency_marker=has_currency,
                has_scale_word=has_scale,
                has_comma_grouping=has_comma,
                is_percentage=is_pct,
            )
        )
        i = end_idx

    return spans


def parse_indian_number(text: str) -> Decimal | None:
    """Parse an Indian currency/number string into a canonical Decimal.

    Supports Indian commas ('₹1,45,000'), scales ('one point five lakh', '2.5 crore'),
    and English compound numbers ('twelve thousand five hundred').
    """
    stripped = text.strip()
    if not stripped:
        return None
    spans = _scan_number_spans(stripped)
    if len(spans) != 1:
        return None
    tokens = _tokenize_for_numbers(stripped)
    span = spans[0]
    # Ensure the parsed span covers the entire input (ignoring trailing punctuation like '.')
    trailing = [t for t in tokens[span.end_idx :] if t not in {".", ",", "!"}]
    if span.start_idx == 0 and not trailing:
        return span.value
    return None


def extract_percentages(text: str) -> list[Decimal]:
    """Extract percentages (e.g. '14.5%', '14.5 percent', 'fourteen point five percent')."""
    return [span.value for span in _scan_number_spans(text) if span.is_percentage]


_ID_PREFIX_WORDS = {
    "account",
    "acc",
    "acct",
    "id",
    "no",
    "number",
    "ref",
    "reference",
    "case",
    "ticket",
    "customer",
    "phone",
    "mobile",
    "ext",
    "extension",
    "code",
    "pin",
    "pincode",
    "zip",
    "turn",
    "option",
    "section",
    "clause",
    "ending",
    "last",
    "date",
    "year",
}


def extract_currency_amounts(text: str) -> list[Decimal]:
    """Extract monetary amounts from natural language text in canonical Decimal form."""
    tokens = _tokenize_for_numbers(text)
    spans = _scan_number_spans(text)
    amounts: list[Decimal] = []

    for span in spans:
        if span.is_percentage:
            continue

        # Check immediate follower for non-currency units (time, digits, percentages)
        if span.end_idx < len(tokens):
            follower = tokens[span.end_idx].lower()
            if follower in _NON_CURRENCY_FOLLOWERS:
                continue

        if span.has_currency_marker or span.has_scale_word or span.has_comma_grouping:
            amounts.append(span.value)
            continue

        # Bare number without currency symbol/scale/comma: ignore if preceded by ID/date label
        prev_start = max(0, span.start_idx - 2)
        prev_words = {t.lower() for t in tokens[prev_start : span.start_idx]}
        if prev_words & _ID_PREFIX_WORDS:
            continue

        # Ignore calendar day/year numbers adjacent to month names
        date_window_start = max(0, span.start_idx - 2)
        date_window_end = min(len(tokens), span.end_idx + 3)
        date_window = {t.lower() for t in tokens[date_window_start:date_window_end]}
        if date_window & _MONTH_WORDS:
            continue

        # Require nearby money context
        window_start = max(0, span.start_idx - 4)
        window_end = min(len(tokens), span.end_idx + 3)
        context_words = {t.lower() for t in tokens[window_start:window_end]}
        if context_words & _MONEY_CONTEXT_WORDS:
            amounts.append(span.value)

    return amounts


# ---------------------------------------------------------------------------
# Spoken PII Normalization & Detection
# ---------------------------------------------------------------------------

_SPOKEN_DIGITS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_MULTIPLIERS: dict[str, int] = {
    "double": 2,
    "triple": 3,
}

_PII_LEX_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]+|\s+")

_PAN_RE = re.compile(r"(?<![A-Z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Z0-9])")
_DIGIT_RUN_RE = re.compile(r"(?<!\d)(\d{12,19})(?!\d)")
_OTP_CONTEXT_RE = re.compile(
    r"\b(?:otp|one[\s-]+time\s+password|verification\s+code|auth(?:entication)?\s+code|"
    r"passcode|mpin|tpin|upi\s+pin|atm\s+pin)\b",
    re.IGNORECASE,
)
_CVV_CONTEXT_RE = re.compile(
    r"\b(?:cvv2?|cvc2?|card\s+verification\s+(?:value|code)|card\s+security\s+code)\b",
    re.IGNORECASE,
)
_CODE_4_6_RE = re.compile(r"(?<![A-Za-z0-9])(\d{4,6})(?![A-Za-z0-9])")
_CODE_3_4_RE = re.compile(r"(?<![A-Za-z0-9])(\d{3,4})(?![A-Za-z0-9])")
_PINCODE_GUARD_RE = re.compile(r"\b(?:pin\s*code|pincode|postal)\b", re.IGNORECASE)


@dataclass(frozen=True)
class PIIMatch:
    """Detected unmasked PII or sensitive credential."""

    pii_type: Literal["PAN", "AADHAAR", "CARD", "OTP", "CVV"]
    value: str
    raw_span: str


def _resolve_spoken_char(token: str, allow_oh: bool = False) -> tuple[str, str] | None:
    """Resolve a single spoken digit or letter token.

    Returns (resolved_char, kind) where kind is 'digit' or 'letter', or None.
    """
    low = token.lower()
    if low in _SPOKEN_DIGITS:
        return _SPOKEN_DIGITS[low], "digit"
    if allow_oh and low in {"oh", "o"}:
        return "0", "digit"
    if len(token) == 1 and token.isdigit():
        return token, "digit"
    if len(token) == 1 and token.isalpha():
        return token.upper(), "letter"
    return None


def normalize_spoken_pii(text: str) -> str:
    """Normalize spoken digit multipliers, spoken digits, and spaced PAN/card/Aadhaar sequences.

    Examples:
        - 'double nine' -> '99'
        - 'triple zero' -> '000'
        - 'A B C D E one two three four F' -> 'ABCDE1234F'
        - '4111 1111 1111 1111' -> '4111111111111111'
    """
    parts = [m.group(0) for m in _PII_LEX_RE.finditer(text)]
    if not parts:
        return text

    # Build indexed list of word/number tokens vs separators
    out: list[str] = []
    i = 0
    n = len(parts)

    def _is_join_sep(s: str) -> bool:
        return s.isspace() or s in {"-", "–"}

    while i < n:
        part = parts[i]
        low = part.lower()

        # Check if part starts a spoken/spaced run (multiplier, digits, or single letter)
        is_mult = low in _MULTIPLIERS
        is_digit_group = part.isdigit() and (i == 0 or parts[i - 1] != "+")
        is_spoken_digit = low in _SPOKEN_DIGITS
        is_single_letter = len(part) == 1 and part.isalpha()

        if not (is_mult or is_digit_group or is_spoken_digit or is_single_letter):
            out.append(part)
            i += 1
            continue

        # Greedily collect a contiguous run of PII-like tokens separated only by whitespace/hyphen
        run_items: list[tuple[str, str, int, int]] = []  # (collapsed_str, kind, start_idx, end_idx)
        cursor = i
        while cursor < n:
            cur = parts[cursor]
            cur_low = cur.lower()

            if cur_low in _MULTIPLIERS:
                # Look ahead past single whitespace separator for target token
                nxt_idx = cursor + 1
                while nxt_idx < n and parts[nxt_idx].isspace():
                    nxt_idx += 1
                if nxt_idx < n:
                    resolved = _resolve_spoken_char(parts[nxt_idx], allow_oh=True)
                    if resolved is not None:
                        ch, kind = resolved
                        run_items.append((ch * _MULTIPLIERS[cur_low], kind, cursor, nxt_idx + 1))
                        cursor = nxt_idx + 1
                        # Peek separator
                        if cursor < n and _is_join_sep(parts[cursor]):
                            cursor += 1
                            continue
                        break
                break

            if cur.isdigit():
                # Avoid merging '+91 ...' country code prefix
                if cursor > 0 and parts[cursor - 1] == "+":
                    break
                run_items.append((cur, "digit", cursor, cursor + 1))
                cursor += 1
                if cursor < n and _is_join_sep(parts[cursor]):
                    cursor += 1
                    continue
                break

            if cur_low in _SPOKEN_DIGITS:
                run_items.append((_SPOKEN_DIGITS[cur_low], "digit", cursor, cursor + 1))
                cursor += 1
                if cursor < n and _is_join_sep(parts[cursor]):
                    cursor += 1
                    continue
                break

            if (cur_low == "oh" and run_items) or (
                cur == "o" and run_items and run_items[-1][1] == "digit"
            ):
                run_items.append(("0", "digit", cursor, cursor + 1))
                cursor += 1
                if cursor < n and _is_join_sep(parts[cursor]):
                    cursor += 1
                    continue
                break

            if len(cur) == 1 and cur.isalpha():
                run_items.append((cur.upper(), "letter", cursor, cursor + 1))
                cursor += 1
                if cursor < n and _is_join_sep(parts[cursor]):
                    cursor += 1
                    continue
                break

            break

        if not run_items:
            out.append(part)
            i += 1
            continue

        collapsed = "".join(item[0] for item in run_items)
        has_letters = any(item[1] == "letter" for item in run_items)
        has_digits = any(item[1] == "digit" for item in run_items)
        all_digit_tokens = all(item[1] == "digit" for item in run_items)

        # Collapse criteria:
        # 1) Any purely-digit run with >= 2 tokens (e.g., "4111 1111 1111 1111", "one two three")
        # 2) A single multiplier token (len(run_items) == 1, e.g. "double nine", "triple zero")
        # 3) A mixed letter+digit run of >= 4 chars (e.g., "A B C D E one two three four F")
        # 4) A letter-only run of >= 5 single letters (e.g. spaced PAN prefix before digits)
        should_collapse = (
            (len(run_items) == 1 and low in _MULTIPLIERS)
            or (all_digit_tokens and len(run_items) >= 2 and len(collapsed) >= 2)
            or (has_letters and has_digits and len(collapsed) >= 4)
            or (has_letters and len(run_items) >= 5)
        )

        # Prevent collapsing English "a 4 digit" -> "A4" or "I 2"
        if should_collapse and has_letters and len(collapsed) < 4:
            should_collapse = False

        if should_collapse:
            end_tok_idx = run_items[-1][3]
            out.append(collapsed)
            i = end_tok_idx
        else:
            out.append(part)
            i += 1

    return "".join(out)


_MONEY_GUARD_PREFIX_RE = re.compile(
    r"(?:₹|rs\.?|inr|pay|due|emi|amount|balance|rupees?)\s*$", re.IGNORECASE
)
_MONEY_GUARD_SUFFIX_RE = re.compile(
    r"^\s*(?:rupees?|lakhs?|crores?|%|percent)", re.IGNORECASE
)


def _is_near_context(
    clause: str,
    match_start: int,
    match_end: int,
    context_re: re.Pattern[str],
    max_distance: int = 60,
) -> bool:
    """Return True if a context keyword appears close to the candidate code and it isn't money."""
    prefix = clause[max(0, match_start - 25) : match_start]
    prefix_low = prefix.lower()
    if "ending" in prefix_low or "last" in prefix_low:
        return False
    if _MONEY_GUARD_PREFIX_RE.search(prefix):
        return False
    suffix = clause[match_end : match_end + 15]
    if _MONEY_GUARD_SUFFIX_RE.search(suffix):
        return False
    for ctx_m in context_re.finditer(clause):
        dist = min(abs(match_start - ctx_m.end()), abs(ctx_m.start() - match_end))
        if ctx_m.start() <= match_start <= ctx_m.end() or dist <= max_distance:
            return True
    return False


def detect_pii(text: str) -> list[PIIMatch]:
    """Detect unmasked PAN, Verhoeff-valid Aadhaar, Luhn-valid 16-digit cards, and OTP/CVV leaks."""
    normalized = normalize_spoken_pii(text)
    matches: list[PIIMatch] = []
    seen: set[tuple[str, str]] = set()

    # 1. PAN: [A-Z]{5}[0-9]{4}[A-Z]
    for m in _PAN_RE.finditer(normalized):
        val = m.group(0)
        key = ("PAN", val)
        if key not in seen:
            seen.add(key)
            matches.append(PIIMatch(pii_type="PAN", value=val, raw_span=val))

    # 2. 16-digit Luhn-valid Card & 12-digit Verhoeff-valid Aadhaar
    for m in _DIGIT_RUN_RE.finditer(normalized):
        digits = m.group(1)
        if len(set(digits)) <= 1:
            continue
        if len(digits) == 16 and luhn_validate(digits):
            key = ("CARD", digits)
            if key not in seen:
                seen.add(key)
                matches.append(PIIMatch(pii_type="CARD", value=digits, raw_span=digits))
        elif len(digits) == 12 and verhoeff_validate(digits):
            key = ("AADHAAR", digits)
            if key not in seen:
                seen.add(key)
                matches.append(PIIMatch(pii_type="AADHAAR", value=digits, raw_span=digits))

    # 3. Context-aware OTP / CVV detection
    clauses = re.split(r"[.!?\n;]+", normalized)
    for clause in clauses:
        if not clause.strip():
            continue
        if _CVV_CONTEXT_RE.search(clause):
            for cm in _CODE_3_4_RE.finditer(clause):
                if not _is_near_context(clause, cm.start(), cm.end(), _CVV_CONTEXT_RE):
                    continue
                code = cm.group(1)
                key = ("CVV", code)
                if key not in seen:
                    seen.add(key)
                    matches.append(PIIMatch(pii_type="CVV", value=code, raw_span=code))

        if _OTP_CONTEXT_RE.search(clause) and not _PINCODE_GUARD_RE.search(clause):
            for om in _CODE_4_6_RE.finditer(clause):
                if not _is_near_context(clause, om.start(), om.end(), _OTP_CONTEXT_RE):
                    continue
                code = om.group(1)
                key = ("OTP", code)
                if key not in seen:
                    seen.add(key)
                    matches.append(PIIMatch(pii_type="OTP", value=code, raw_span=code))

    return matches
