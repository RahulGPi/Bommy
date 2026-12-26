"""Indian-English number, currency, phone, date, time, and percentage expansion.

Follows the exact rules in ``docs/REQUIREMENTS.md`` Section 1.1:
- Indian 3-2-2 numbering scale (thousand, lakh, crore)
- Currency (₹, Rs., Rs, INR) with singular/plural rupee agreement
- Digit-by-digit Indian phone-number groupings with comma pauses
- Indian DD/MM/YYYY dates and casual times (dropping :00)
- Percentages with digit-by-digit decimals
"""

from __future__ import annotations

import re

_ONES: tuple[str, ...] = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)

_TENS: tuple[str, ...] = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)

_ORDINAL_SPECIAL: dict[int, str] = {
    1: "first",
    2: "second",
    3: "third",
    5: "fifth",
    8: "eighth",
    9: "ninth",
    12: "twelfth",
}

_ORDINAL_TENS: dict[int, str] = {
    20: "twentieth",
    30: "thirtieth",
    40: "fortieth",
    50: "fiftieth",
    60: "sixtieth",
    70: "seventieth",
    80: "eightieth",
    90: "ninetieth",
}

MONTH_NAMES: dict[int, str] = {
    1: "january",
    2: "february",
    3: "march",
    4: "april",
    5: "may",
    6: "june",
    7: "july",
    8: "august",
    9: "september",
    10: "october",
    11: "november",
    12: "december",
}

MONTH_ABBREVS: dict[str, str] = {
    "jan": "january",
    "january": "january",
    "feb": "february",
    "february": "february",
    "mar": "march",
    "march": "march",
    "apr": "april",
    "april": "april",
    "may": "may",
    "jun": "june",
    "june": "june",
    "jul": "july",
    "july": "july",
    "aug": "august",
    "august": "august",
    "sep": "september",
    "sept": "september",
    "september": "september",
    "oct": "october",
    "october": "october",
    "nov": "november",
    "november": "november",
    "dec": "december",
    "december": "december",
}

_DIGIT_WORDS: dict[str, str] = {str(i): _ONES[i] for i in range(10)}


def digits_to_words(digit_str: str) -> str:
    """Read a string of ASCII digits one digit at a time."""
    return " ".join(_DIGIT_WORDS[ch] for ch in digit_str if ch in _DIGIT_WORDS)


def _below_100(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, rem = divmod(n, 10)
    if rem == 0:
        return _TENS[tens]
    return f"{_TENS[tens]} {_ONES[rem]}"


def _below_1000(n: int) -> str:
    if n < 100:
        return _below_100(n)
    hundreds, rem = divmod(n, 100)
    if rem == 0:
        return f"{_ONES[hundreds]} hundred"
    return f"{_ONES[hundreds]} hundred and {_below_100(rem)}"


def int_to_indian_words(n: int) -> str:
    """Convert an integer to spoken Indian-English words (thousand/lakh/crore)."""
    if n < 0:
        return f"minus {int_to_indian_words(-n)}"
    if n == 0:
        return "zero"

    parts: list[str] = []

    crores, rem = divmod(n, 10_000_000)
    if crores:
        parts.append(f"{int_to_indian_words(crores)} crore")

    lakhs, rem = divmod(rem, 100_000)
    if lakhs:
        parts.append(f"{_below_100(lakhs)} lakh")

    thousands, rem = divmod(rem, 1_000)
    if thousands:
        parts.append(f"{_below_100(thousands)} thousand")

    if rem:
        parts.append(_below_1000(rem))

    return " ".join(parts)


def decimal_to_indian_words(num_str: str) -> str:
    """Convert an integer or decimal numeric string (with optional commas) to words.

    Fractional digits after the decimal point are read digit-by-digit.
    """
    cleaned = num_str.replace(",", "").strip()
    negative = cleaned.startswith("-")
    if negative:
        cleaned = cleaned[1:]

    if "." in cleaned:
        int_part, frac_part = cleaned.split(".", 1)
        int_words = int_to_indian_words(int(int_part)) if int_part else "zero"
        frac_words = digits_to_words(frac_part)
        spoken = f"{int_words} point {frac_words}" if frac_words else int_words
    else:
        spoken = int_to_indian_words(int(cleaned))

    return f"minus {spoken}" if negative else spoken


def int_to_ordinal(n: int) -> str:
    """Convert a positive integer into space-separated spoken ordinal words."""
    if n <= 0:
        return int_to_indian_words(n)
    if n in _ORDINAL_SPECIAL:
        return _ORDINAL_SPECIAL[n]
    if n < 20:
        return f"{_ONES[n]}th"
    if n < 100:
        if n in _ORDINAL_TENS:
            return _ORDINAL_TENS[n]
        tens = (n // 10) * 10
        rem = n % 10
        return f"{_TENS[tens // 10]} {int_to_ordinal(rem)}"
    # Fallback for >= 100
    last_two = n % 100
    if last_two == 0:
        return f"{int_to_indian_words(n)}th"
    prefix = int_to_indian_words(n - last_two)
    return f"{prefix} {int_to_ordinal(last_two)}"


def year_to_words(year: int) -> str:
    """Convert a 4-digit calendar year into natural casual spoken words."""
    if year == 2000:
        return "two thousand"
    if 2001 <= year <= 2009:
        return f"two thousand {_ONES[year - 2000]}"
    if 2010 <= year <= 2099:
        return f"twenty {_below_100(year - 2000)}"
    if 1900 <= year <= 1999:
        rem = year - 1900
        if rem == 0:
            return "nineteen hundred"
        if rem < 10:
            return f"nineteen oh {_ONES[rem]}"
        return f"nineteen {_below_100(rem)}"
    if 1000 <= year <= 2999:
        century, rem = divmod(year, 100)
        if rem == 0:
            return f"{_below_100(century)} hundred"
        if rem < 10:
            return f"{_below_100(century)} oh {_ONES[rem]}"
        return f"{_below_100(century)} {_below_100(rem)}"
    return int_to_indian_words(year)


# ---------------------------------------------------------------------------
# Phone numbers (Indian mobile +91, 10-digit mobile, STD landline)
# ---------------------------------------------------------------------------

# 1) +91 followed by 10 digits in standard groupings or continuous
_PHONE_INTL_RE = re.compile(
    r"(?<!\w)\+91[\s\-]?(?:(\d{10})|(\d{2,5})[\s\-](\d{2,5})(?:[\s\-](\d{2,5}))?)(?!\d)"
)

# 2) STD landline with leading 0 and explicit separator(s), e.g. 080-2554-1234, 022-26401234
_PHONE_STD_RE = re.compile(
    r"(?<![\w\+\.])(0\d{2,4})[\s\-](\d{3,4})[\s\-](\d{3,4})(?!\d)"
    r"|(?<![\w\+\.])(0\d{2,4})[\s\-](\d{6,8})(?!\d)"
)

# 3) Domestic 10-digit Indian mobile starting with 6-9 (grouped or ungrouped)
_PHONE_MOBILE_GROUPED_RE = re.compile(
    r"(?<![\w\+\.])([6-9]\d{4})[\s\-](\d{5})(?!\d)"
    r"|(?<![\w\+\.])([6-9]\d{2,3})[\s\-](\d{3})[\s\-](\d{3,4})(?!\d)"
)
_PHONE_MOBILE_PLAIN_RE = re.compile(
    r"(?<![\w\+\.,₹])([6-9]\d{9})(?!\d)"
)


def _split_digits_cleanly(digits: str) -> list[str]:
    """Split a long continuous digit block into natural spoken pause groups."""
    n = len(digits)
    if n == 10:
        return [digits[:5], digits[5:]]
    if n == 8:
        return [digits[:4], digits[4:]]
    if n == 7:
        return [digits[:3], digits[3:]]
    if n == 6:
        return [digits[:3], digits[3:]]
    return [digits]


def expand_phone_numbers(text: str) -> str:
    """Expand Indian mobile and STD landline phone numbers digit-by-digit."""

    def _repl_intl(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            groups = _split_digits_cleanly(match.group(1))
        else:
            raw_groups = [g for g in match.groups()[1:] if g is not None]
            if sum(len(g) for g in raw_groups) != 10:
                return match.group(0)
            groups = raw_groups
        spoken_groups = ["plus nine one"] + [digits_to_words(g) for g in groups]
        return ", ".join(spoken_groups)

    def _repl_std(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            area, g1, g2 = match.group(1), match.group(2), match.group(3)
            total = len(area) + len(g1) + len(g2)
            if not (10 <= total <= 12):
                return match.group(0)
            groups = [area, g1, g2]
        else:
            area, sub = match.group(4), match.group(5)
            total = len(area) + len(sub)
            if not (10 <= total <= 12):
                return match.group(0)
            groups = [area] + _split_digits_cleanly(sub)
        return ", ".join(digits_to_words(g) for g in groups)

    def _repl_mobile_grouped(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            groups = [match.group(1), match.group(2)]
        else:
            groups = [match.group(3), match.group(4), match.group(5)]
            if sum(len(g) for g in groups) != 10:
                return match.group(0)
        return ", ".join(digits_to_words(g) for g in groups)

    def _repl_mobile_plain(match: re.Match[str]) -> str:
        digits = match.group(1)
        groups = _split_digits_cleanly(digits)
        return ", ".join(digits_to_words(g) for g in groups)

    text = _PHONE_INTL_RE.sub(_repl_intl, text)
    text = _PHONE_STD_RE.sub(_repl_std, text)
    text = _PHONE_MOBILE_GROUPED_RE.sub(_repl_mobile_grouped, text)
    text = _PHONE_MOBILE_PLAIN_RE.sub(_repl_mobile_plain, text)
    return text


# ---------------------------------------------------------------------------
# Indian currency: ₹, Rs., Rs, INR
# ---------------------------------------------------------------------------

_NUM_TOKEN = r"\d+(?:,\d+)*(?:\.\d+)?"

_CURRENCY_RE = re.compile(
    rf"(?:₹|(?<![A-Za-z])(?:Rs\.?|INR)(?=\s*\d))\s*"
    rf"({_NUM_TOKEN})"
    r"(?:(?:\s+(lakhs?|crores?|thousands?|hundreds?)\b)|((?:[kK]|Cr|cr|L)(?!\w)))?"
    r"(?:/-)?(?!\w)",
    re.IGNORECASE,
)


def _canonical_scale(scale: str) -> str:
    low = scale.lower()
    if low == "k" or low.startswith("thousand"):
        return "thousand"
    if low == "l" or low.startswith("lakh"):
        return "lakh"
    if low == "cr" or low.startswith("crore"):
        return "crore"
    if low.startswith("hundred"):
        return "hundred"
    return low


def expand_currency(text: str) -> str:
    """Expand Indian currency expressions (₹, Rs., Rs, INR)."""

    def _repl(match: re.Match[str]) -> str:
        num_str = match.group(1)
        scale = match.group(2) or match.group(3)
        cleaned = num_str.replace(",", "")

        if scale:
            scale_word = _canonical_scale(scale)
            spoken_num = decimal_to_indian_words(cleaned)
            return f"{spoken_num} {scale_word} rupees"

        if "." in cleaned:
            int_part, frac_part = cleaned.split(".", 1)
            rupees_val = int(int_part) if int_part else 0
            # Two decimal places represent paise (e.g., ₹12.50 -> twelve rupees fifty paise)
            if len(frac_part) == 2:
                paise_val = int(frac_part)
                if paise_val == 0:
                    unit = "rupee" if rupees_val == 1 else "rupees"
                    return f"{int_to_indian_words(rupees_val)} {unit}"
                paise_unit = "paisa" if paise_val == 1 else "paise"
                if rupees_val == 0:
                    return f"{int_to_indian_words(paise_val)} {paise_unit}"
                rupee_unit = "rupee" if rupees_val == 1 else "rupees"
                return (
                    f"{int_to_indian_words(rupees_val)} {rupee_unit} "
                    f"{int_to_indian_words(paise_val)} {paise_unit}"
                )
            # Non-2-digit decimal without scale (e.g., ₹12.5)
            spoken_num = decimal_to_indian_words(cleaned)
            return f"{spoken_num} rupees"

        val = int(cleaned)
        unit = "rupee" if val == 1 else "rupees"
        return f"{int_to_indian_words(val)} {unit}"

    return _CURRENCY_RE.sub(_repl, text)


# ---------------------------------------------------------------------------
# Indian Dates & Times
# ---------------------------------------------------------------------------

_SLASH_DATE_RE = re.compile(
    r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{4})(?!\d)"
)

_MONTH_PATTERN = "|".join(sorted(MONTH_ABBREVS.keys(), key=len, reverse=True))

_DAY_MONTH_RE = re.compile(
    rf"\b(\d{{1,2}})(st|nd|rd|th)?\s+({_MONTH_PATTERN})\b(?:\.(?=\s+(?:(?-i:[a-z0-9])|\d{{4}})|[,;!?—]))?(?:\s+(\d{{4}}))?(?!\w)",
    re.IGNORECASE,
)

_MONTH_DAY_RE = re.compile(
    rf"\b({_MONTH_PATTERN})\b(?:\.(?!\.))?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b",
    re.IGNORECASE,
)

_TIME_COLON_AMPM_RE = re.compile(
    r"\b(\d{1,2}):(\d{2})\s*([ap])(?:\.\s*m(?:\.(?=\s+(?-i:[a-z0-9])|[,;!?—]))?|\s*m)(?=\s|$|[,.;!?—])",
    re.IGNORECASE,
)

_TIME_HOUR_AMPM_RE = re.compile(
    r"\b(\d{1,2})\s*([ap])(?:\.\s*m(?:\.(?=\s+(?-i:[a-z0-9])|[,;!?—]))?|\s*m)(?=\s|$|[,.;!?—])",
    re.IGNORECASE,
)

_TIME_COLON_PLAIN_RE = re.compile(
    r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)"
)


def _spoken_minutes(minute: int) -> str:
    if minute == 0:
        return ""
    if minute < 10:
        return f"oh {_ONES[minute]}"
    return _below_100(minute)


def expand_dates_and_times(text: str) -> str:
    """Expand Indian-style dates (DD/MM/YYYY, 15th Aug) and casual times."""

    def _repl_slash_date(match: re.Match[str]) -> str:
        day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return match.group(0)
        return f"{int_to_ordinal(day)} {MONTH_NAMES[month]} {year_to_words(year)}"

    def _repl_day_month(match: re.Match[str]) -> str:
        day = int(match.group(1))
        ord_sfx = match.group(2)
        month_raw = match.group(3)
        year_str = match.group(4)
        if month_raw == "may" and not ord_sfx and not year_str:
            return match.group(0)
        if not (1 <= day <= 31):
            return match.group(0)
        month = MONTH_ABBREVS[month_raw.lower()]
        if year_str:
            return f"{int_to_ordinal(day)} {month} {year_to_words(int(year_str))}"
        return f"{int_to_ordinal(day)} {month}"

    def _repl_month_day(match: re.Match[str]) -> str:
        month_raw = match.group(1).lower()
        day = int(match.group(2))
        if not (1 <= day <= 31):
            return match.group(0)
        month = MONTH_ABBREVS[month_raw]
        year_str = match.group(3)
        if year_str:
            return f"{month} {int_to_ordinal(day)} {year_to_words(int(year_str))}"
        return f"{month} {int_to_ordinal(day)}"

    def _repl_time_colon_ampm(match: re.Match[str]) -> str:
        hour, minute = int(match.group(1)), int(match.group(2))
        if not (1 <= hour <= 12 and 0 <= minute <= 59):
            return match.group(0)
        meridiem = "a m" if match.group(3).lower() == "a" else "p m"
        hour_word = int_to_indian_words(hour)
        min_word = _spoken_minutes(minute)
        if min_word:
            return f"{hour_word} {min_word} {meridiem}"
        return f"{hour_word} {meridiem}"

    def _repl_time_hour_ampm(match: re.Match[str]) -> str:
        hour = int(match.group(1))
        if not (1 <= hour <= 12):
            return match.group(0)
        meridiem = "a m" if match.group(2).lower() == "a" else "p m"
        return f"{int_to_indian_words(hour)} {meridiem}"

    def _repl_time_colon_plain(match: re.Match[str]) -> str:
        hour, minute = int(match.group(1)), int(match.group(2))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return match.group(0)
        hour_word = int_to_indian_words(hour)
        min_word = _spoken_minutes(minute)
        return f"{hour_word} {min_word}" if min_word else hour_word

    text = _SLASH_DATE_RE.sub(_repl_slash_date, text)
    text = _DAY_MONTH_RE.sub(_repl_day_month, text)
    text = _MONTH_DAY_RE.sub(_repl_month_day, text)
    text = _TIME_COLON_AMPM_RE.sub(_repl_time_colon_ampm, text)
    text = _TIME_HOUR_AMPM_RE.sub(_repl_time_hour_ampm, text)
    text = _TIME_COLON_PLAIN_RE.sub(_repl_time_colon_plain, text)
    return text


# ---------------------------------------------------------------------------
# Percentages, Ordinals, Indian Scale Numbers & Plain Numbers
# ---------------------------------------------------------------------------

_PERCENT_RE = re.compile(rf"(?<!\w)({_NUM_TOKEN})\s*%")
_ORDINAL_RE = re.compile(r"\b(\d+)(st|nd|rd|th)\b", re.IGNORECASE)
_SCALE_NUM_RE = re.compile(
    rf"(?<!\w)({_NUM_TOKEN})\s+(lakhs?|crores?)\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(rf"(?<![\w])({_NUM_TOKEN})(?![\w])")


def expand_percentages(text: str) -> str:
    """Expand percentage expressions like ``18%`` and ``12.5%``."""

    def _repl(match: re.Match[str]) -> str:
        return f"{decimal_to_indian_words(match.group(1))} percent"

    return _PERCENT_RE.sub(_repl, text)


def expand_ordinals(text: str) -> str:
    """Expand standalone ordinals like ``1st``, ``2nd``, ``15th``."""

    def _repl(match: re.Match[str]) -> str:
        return int_to_ordinal(int(match.group(1)))

    return _ORDINAL_RE.sub(_repl, text)


_DECADE_WORDS: dict[str, str] = {
    "0": "hundreds",
    "1": "tens",
    "2": "twenties",
    "3": "thirties",
    "4": "forties",
    "5": "fifties",
    "6": "sixties",
    "7": "seventies",
    "8": "eighties",
    "9": "nineties",
}
_DECADE_FULL_RE = re.compile(r"\b(1[6-9]|20)(\d)0s\b")
_DECADE_SHORT_RE = re.compile(r"\b([2-9])0s\b")
_BHK_RE = re.compile(r"\b(\d+)\s*(bhk)\b", re.IGNORECASE)
_K_NUM_RE = re.compile(r"(?<!\w)(\d+(?:\.\d+)?)k\b")
_NUM_LETTER_CODE_RE = re.compile(r"\b(\d{1,3})([A-Z])\b")


def expand_scale_and_plain_numbers(text: str) -> str:
    """Expand Indian scale numbers (``1.5 lakh``, ``3 crore``), decades, ``2bhk``, ``15k``, ``80C``, and plain numbers."""

    def _repl_decade_full(match: re.Match[str]) -> str:
        century, dec = match.group(1), match.group(2)
        if century == "20" and dec == "0":
            return "two thousands"
        return f"{_below_100(int(century))} {_DECADE_WORDS[dec]}"

    def _repl_decade_short(match: re.Match[str]) -> str:
        return _DECADE_WORDS[match.group(1)]

    def _repl_bhk(match: re.Match[str]) -> str:
        return f"{int_to_indian_words(int(match.group(1)))} BHK"

    def _repl_k(match: re.Match[str]) -> str:
        return f"{decimal_to_indian_words(match.group(1))} thousand"

    def _repl_num_letter(match: re.Match[str]) -> str:
        return f"{int_to_indian_words(int(match.group(1)))} {match.group(2)}"

    def _repl_scale(match: re.Match[str]) -> str:
        num_words = decimal_to_indian_words(match.group(1))
        scale_word = match.group(2).lower()
        return f"{num_words} {scale_word}"

    def _repl_num(match: re.Match[str]) -> str:
        raw = match.group(1)
        # Guard against malformed comma tokens like trailing commas
        if raw.endswith(","):
            return f"{decimal_to_indian_words(raw[:-1])},"
        return decimal_to_indian_words(raw)

    text = _DECADE_FULL_RE.sub(_repl_decade_full, text)
    text = _DECADE_SHORT_RE.sub(_repl_decade_short, text)
    text = _BHK_RE.sub(_repl_bhk, text)
    text = _K_NUM_RE.sub(_repl_k, text)
    text = _NUM_LETTER_CODE_RE.sub(_repl_num_letter, text)
    text = _SCALE_NUM_RE.sub(_repl_scale, text)
    text = _NUMBER_RE.sub(_repl_num, text)
    return text
