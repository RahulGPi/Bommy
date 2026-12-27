"""Deterministic Indian English text normalizer."""

from __future__ import annotations

import re

from runtime.text_norm.lexicon import (
    DEFAULT_LEXICON,
    MIXED_CASE_EXPANSIONS,
    WORD_READ_ACRONYMS,
    PronunciationLexicon,
)
from runtime.text_norm.numbers import (
    decimal_to_indian_words,
    expand_currency,
    expand_dates_and_times,
    expand_ordinals,
    expand_percentages,
    expand_phone_numbers,
    expand_scale_and_plain_numbers,
)
from runtime.text_norm.tags import mask_and_validate_tags, restore_tags

# Honorific expansions
_HONORIFICS: dict[str, str] = {
    "dr": "doctor",
    "mr": "mister",
    "mrs": "missus",
    "ms": "miss",
    "prof": "professor",
}

_HONORIFIC_DOT_RE = re.compile(
    r"\b(Dr|Mr|Mrs|Ms|Prof)\s*\.(?!\.)",
    re.IGNORECASE,
)
_HONORIFIC_POSS_RE = re.compile(r"\b(Dr|Mr|Mrs|Ms|Prof)'s\b", re.IGNORECASE)
_WIFI_HYPHEN_RE = re.compile(r"\bwi-fi\b", re.IGNORECASE)
_AMPERSAND_RE = re.compile(r"\s*&\s*")

# Unit map: abbreviation -> (singular, plural)
# NOTE: Casual 'sec' / 'secs' is intentionally preserved as spoken shorthand.
_UNITS: dict[str, tuple[str, str]] = {
    "min": ("minute", "minutes"),
    "mins": ("minute", "minutes"),
    "hr": ("hour", "hours"),
    "hrs": ("hour", "hours"),
    "km": ("kilometer", "kilometers"),
    "kms": ("kilometer", "kilometers"),
    "kg": ("kilogram", "kilograms"),
    "kgs": ("kilogram", "kilograms"),
    "gm": ("gram", "grams"),
    "gms": ("gram", "grams"),
    "mg": ("milligram", "milligrams"),
    "mgs": ("milligram", "milligrams"),
    "ml": ("milliliter", "milliliters"),
    "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"),
    "ft": ("foot", "feet"),
    "kmph": ("kilometers per hour", "kilometers per hour"),
    "km/h": ("kilometers per hour", "kilometers per hour"),
}

_UNIT_KEYS_PATTERN = "|".join(
    re.escape(k) for k in sorted(_UNITS.keys(), key=len, reverse=True)
)

_NUM_UNIT_RE = re.compile(
    rf"(?<!\w)(\d+(?:,\d+)*(?:\.\d+)?)\s*({_UNIT_KEYS_PATTERN})(?!\w)",
    re.IGNORECASE,
)

_STANDALONE_UNITS: dict[str, str] = {
    "mins": "minutes",
    "hrs": "hours",
    "kms": "kilometers",
    "kgs": "kilograms",
}

_STANDALONE_UNIT_RE = re.compile(
    r"\b(" + "|".join(_STANDALONE_UNITS.keys()) + r")\b",
    re.IGNORECASE,
)

_ELLIPSIS_PLACEHOLDER = "__TTSELLIPSIS__"
_EM_DASH_RE = re.compile(r"\s*(?:—|--|\s-\s)\s*")


def _preclean_unicode(text: str) -> str:
    """Normalize smart quotes, ellipsis character, and control whitespace."""
    replacements = {
        "\u2018": "'",  # left single quote
        "\u2019": "'",  # right single quote / apostrophe
        "\u201c": '"',  # left double quote
        "\u201d": '"',  # right double quote
        "\u2026": "...",  # unicode ellipsis
        "\u2013": "-",    # en-dash -> hyphen (spaced ' - ' becomes ' — ' later)
        "\u00a0": " ",    # non-breaking space
        "\u200b": "",   # zero-width space
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    # Collapse 4+ consecutive dots into standard ellipsis '...'
    text = re.sub(r"\.{4,}", "...", text)
    # Normalize newlines/tabs into single spaces
    text = re.sub(r"[\r\n\t]+", " ", text)
    return text


def _expand_honorifics(text: str) -> str:
    """Expand standard honorifics like Dr., Mr., Mrs., Ms., Prof., and possessives."""

    def _repl_dot(match: re.Match[str]) -> str:
        key = match.group(1).lower()
        end = match.end()
        # Preserve/insert space if glued to a following word (e.g. "Dr.Sharma")
        need_space = end < len(text) and text[end].isalnum()
        return f"{_HONORIFICS[key]} " if need_space else _HONORIFICS[key]

    def _repl_poss(match: re.Match[str]) -> str:
        key = match.group(1).lower()
        return f"{_HONORIFICS[key]}'s"

    text = _HONORIFIC_DOT_RE.sub(_repl_dot, text)
    text = _HONORIFIC_POSS_RE.sub(_repl_poss, text)
    return text


def _is_singular_quantity(num_str: str) -> bool:
    cleaned = num_str.replace(",", "")
    try:
        return float(cleaned) == 1.0 and "." not in cleaned
    except ValueError:
        return False


def _expand_units(text: str) -> str:
    """Expand measurement units with singular/plural agreement while keeping 'sec'."""

    def _repl_num_unit(match: re.Match[str]) -> str:
        num_str = match.group(1)
        unit_key = match.group(2).lower()
        singular, plural = _UNITS[unit_key]
        unit_word = singular if _is_singular_quantity(num_str) else plural
        return f"{decimal_to_indian_words(num_str)} {unit_word}"

    def _repl_standalone(match: re.Match[str]) -> str:
        return _STANDALONE_UNITS[match.group(1).lower()]

    text = _NUM_UNIT_RE.sub(_repl_num_unit, text)
    text = _STANDALONE_UNIT_RE.sub(_repl_standalone, text)
    return text


_SPECIAL_ACRONYM_KEYS = sorted(MIXED_CASE_EXPANSIONS.keys(), key=len, reverse=True)
_SPECIAL_ACRONYM_RE = re.compile(
    "|".join(
        r"(?<![A-Za-z0-9])C\+\+(?![A-Za-z0-9+])"
        if k == "C++"
        else rf"(?<![A-Za-z0-9]){re.escape(k)}('s|s)?(?![A-Za-z0-9])"
        for k in _SPECIAL_ACRONYM_KEYS
    )
)
_ADJ_ACRONYM_RE = re.compile(r"\b([A-Z]{2,})('s|s)?\s+(?=[A-Z]{2,}(?:'s|s)?\b)")
_NEXT_ACRONYM_RE = re.compile(r"([A-Z]{2,})('s|s)?\b")


def _expand_special_acronyms(text: str) -> str:
    """Expand mixed-case, alphanumeric, and symbol acronyms case-sensitively."""

    def _repl(match: re.Match[str]) -> str:
        raw = match.group(0)
        if raw == "C++":
            return MIXED_CASE_EXPANSIONS["C++"]
        suffix = ""
        base = raw
        if raw.endswith("'s"):
            base, suffix = raw[:-2], "'s"
        elif raw.endswith("s") and raw not in MIXED_CASE_EXPANSIONS:
            base, suffix = raw[:-1], "s"
        expanded = MIXED_CASE_EXPANSIONS.get(base)
        if expanded is None:
            return raw
        if suffix in ("'s", "s"):
            return f"{expanded}'s" if suffix == "'s" else f"{expanded}s"
        return expanded

    return _SPECIAL_ACRONYM_RE.sub(_repl, text)


def _expand_acronyms(text: str, lexicon: PronunciationLexicon) -> str:
    """Separate adjacent uppercase acronyms and spell curated initialisms letter-by-letter."""
    known_all = lexicon.acronyms | WORD_READ_ACRONYMS
    if not known_all:
        return text

    # 1. Insert a comma boundary between adjacent uppercase acronyms (e.g. "UPI OTP" -> "UPI, OTP")
    def _repl_adj(match: re.Match[str]) -> str:
        first_base = match.group(1)
        next_match = _NEXT_ACRONYM_RE.match(text, match.end())
        if next_match is None:
            return match.group(0)
        second_base = next_match.group(1)
        if first_base in known_all and second_base in known_all:
            suffix = match.group(2) or ""
            return f"{first_base}{suffix}, "
        return match.group(0)

    text = _ADJ_ACRONYM_RE.sub(_repl_adj, text)

    if not lexicon.acronyms:
        return text

    # 2. Match uppercase tokens of length >= 2 (optional possessive 's or plural s)
    pattern = re.compile(r"\b([A-Z]{2,})('s|s)?\b")

    def _repl(match: re.Match[str]) -> str:
        token = match.group(1)
        suffix = match.group(2) or ""
        if token in lexicon.acronyms:
            spelled = " ".join(token)
            if suffix in ("'s", "s"):
                return f"{spelled}'s"
            return spelled
        return match.group(0)

    return pattern.sub(_repl, text)


def _normalize_punctuation(text: str) -> str:
    """Preserve tone-carrying punctuation (?, !, ..., ,, —) with clean spacing."""
    # Protect ellipsis so single-dot rules don't touch it
    text = text.replace("...", _ELLIPSIS_PLACEHOLDER)

    # Normalize hyphenated Wi-Fi -> WiFi and '&' -> ' and ' before punctuation cleanup
    text = _WIFI_HYPHEN_RE.sub("WiFi", text)
    text = _AMPERSAND_RE.sub(" and ", text)

    # Map colons & semicolons (after times were expanded) to comma pauses so G2P preserves them
    text = re.sub(r"[:;]+", ", ", text)

    # Collapse repeated exclamation and question marks
    text = re.sub(r"!{2,}", "!", text)
    text = re.sub(r"\?{2,}", "?", text)

    # Normalize conversational em-dashes (— / -- / spaced ' - ') cleanly
    # Intra-word hyphens like 'well-known' are preserved untouched.
    text = _EM_DASH_RE.sub(" — ", text)

    # Remove stray whitespace immediately before standard punctuation,
    # except right after a masked tag placeholder (__TTSTAG\d+__).
    text = re.sub(r"(?<!__)\s+([,?!.])", r"\1", text)
    text = re.sub(r"(?<!__)\s+" + re.escape(_ELLIPSIS_PLACEHOLDER), _ELLIPSIS_PLACEHOLDER, text)

    # Ensure single space after comma or sentence-ending period before capitalized word
    text = re.sub(r",(?=[A-Za-z0-9\"'\[])", ", ", text)
    text = re.sub(r"\.(?=[A-Z])", ". ", text)

    # Restore ellipsis
    text = text.replace(_ELLIPSIS_PLACEHOLDER, "...")

    # Collapse runs of whitespace
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def normalize(
    text: str,
    *,
    strict_tags: bool = False,
    lexicon: PronunciationLexicon | None = None,
) -> str:
    """Deterministically normalize casual Indian-English text for TTS.

    Parameters
    ----------
    text:
        Raw input utterance text.
    strict_tags:
        If True (strict data-prep mode), raise :class:`InvalidTagError` on any
        bracketed tag outside the closed 5-tag schema. If False (inference
        mode), strip unknown tags with a logged warning.
    lexicon:
        Optional :class:`PronunciationLexicon` for custom pronunciation
        overrides and extra spoken acronyms. Defaults to :data:`DEFAULT_LEXICON`.

    Returns
    -------
    str
        Clean, deterministic, speakable normalized text.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")
    if not text.strip():
        return ""

    active_lexicon = lexicon if lexicon is not None else DEFAULT_LEXICON

    # 1. Unicode & control whitespace cleanup
    out = _preclean_unicode(text)

    # 2. Protect valid 5-schema tags and handle unknown tags
    out, saved_tags = mask_and_validate_tags(out, strict=strict_tags)

    # 3. Expand Indian currency before phone numbers so ₹<10-digit> isn't read digit-by-digit
    out = expand_currency(out)

    # 4. Expand phone numbers (before dashes/numbers/dates)
    out = expand_phone_numbers(out)

    # 5. Expand Indian-style dates and times
    out = expand_dates_and_times(out)

    # 6. Expand percentages
    out = expand_percentages(out)

    # 7. Expand honorifics (Dr., Mr., Mrs., Ms., Prof.)
    out = _expand_honorifics(out)

    # 8. Expand numeric units (preserving casual 'sec')
    out = _expand_units(out)

    # 8b. Expand mixed-case / alphanumeric / symbol acronyms before plain-number rules
    out = _expand_special_acronyms(out)

    # 9. Expand standalone ordinals, Indian scale numbers, and plain numbers
    out = expand_ordinals(out)
    out = expand_scale_and_plain_numbers(out)

    # 10. Expand spoken uppercase acronyms (UPI, OTP, GST, ATM, EMI, ID, ...)
    out = _expand_acronyms(out, active_lexicon)

    # 11. Apply optional local pronunciation overrides
    out = active_lexicon.apply_overrides(out)

    # 12. Normalize tone-carrying punctuation and spacing
    out = _normalize_punctuation(out)

    # 13. Restore valid tags verbatim with clean whitespace boundaries
    out = restore_tags(out, saved_tags)
    out = re.sub(r"\s{2,}", " ", out).strip()

    return out
