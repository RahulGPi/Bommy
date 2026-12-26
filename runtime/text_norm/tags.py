"""Closed 5-tag casual prosody & non-speech tag contract.

Single source of truth shared by ``src.text_norm`` and ``src.data`` per
``docs/REQUIREMENTS.md`` Section 1.2.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

VALID_TAGS: tuple[str, ...] = (
    "[short_pause]",
    "[pause]",
    "[laugh]",
    "[chuckle]",
    "[sigh]",
)
VALID_TAG_SET: frozenset[str] = frozenset(VALID_TAGS)

# Matches any bracketed tag token like [laugh], [short_pause], [cough], [MUSIC]
BRACKET_TAG_RE = re.compile(r"\[[^\[\]\r\n]+\]")


class InvalidTagError(ValueError):
    """Raised in strict mode when an unknown bracketed tag is encountered."""

    def __init__(self, unknown_tags: list[str]) -> None:
        self.unknown_tags = unknown_tags
        tags_str = ", ".join(unknown_tags)
        valid_str = ", ".join(VALID_TAGS)
        super().__init__(
            f"Unknown bracketed tag(s) found: {tags_str}. "
            f"Allowed tags are strictly: {valid_str}"
        )


def extract_tags(text: str) -> list[str]:
    """Return all bracketed tokens found in *text* in order of appearance."""
    return BRACKET_TAG_RE.findall(text)


def find_unknown_tags(text: str) -> list[str]:
    """Return any bracketed tokens in *text* outside the closed 5-tag schema."""
    return [tag for tag in extract_tags(text) if tag not in VALID_TAG_SET]


def mask_and_validate_tags(
    text: str,
    *,
    strict: bool = False,
) -> tuple[str, list[str]]:
    """Validate bracketed tags and replace valid tags with safe placeholders.

    Parameters
    ----------
    text:
        Raw input text possibly containing bracketed tags.
    strict:
        If True (data-prep mode), raise :class:`InvalidTagError` on any
        unknown bracketed tag. If False (inference mode), strip unknown tags
        and emit a warning.

    Returns
    -------
    tuple[str, list[str]]
        ``(masked_text, saved_valid_tags)`` where each valid tag has been
        replaced by ``__TTSTAG<index>__``.
    """
    unknown = find_unknown_tags(text)
    if unknown:
        if strict:
            raise InvalidTagError(unknown)
        logger.warning(
            "Stripping unknown bracketed tag(s) in inference mode: %s",
            ", ".join(unknown),
        )

    saved_tags: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token in VALID_TAG_SET:
            idx = len(saved_tags)
            saved_tags.append(token)
            # Surround with spaces so the tag never merges with adjacent words
            # or stray punctuation during downstream normalization.
            return f" __TTSTAG{idx}__ "
        # Unknown tag in non-strict mode: strip cleanly without speaking it.
        return " "

    masked = BRACKET_TAG_RE.sub(_replace, text)
    return masked, saved_tags


def restore_tags(text: str, saved_tags: list[str]) -> str:
    """Restore masked valid tags verbatim with clean whitespace separation."""
    result = text
    for idx, tag in enumerate(saved_tags):
        placeholder = f"__TTSTAG{idx}__"
        result = result.replace(placeholder, f" {tag} ")
    return result
