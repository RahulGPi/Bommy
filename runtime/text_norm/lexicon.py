"""Indian-English lexicon: acronyms, casual fillers, protected names, and overrides.

Architecture-agnostic and deterministic. Keeps casual Romanized Indian-English
fillers and local names/places intact while supporting an optional, extensible
pronunciation override dictionary.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

# Casual Romanized fillers that must ALWAYS be preserved verbatim.
CASUAL_FILLERS: tuple[str, ...] = (
    "yaar",
    "achha",
    "na",
    "bro",
    "arre",
    "haan",
    "chal",
    "theek hai",
    "abey",
    "bas",
)

# Reference Indian personal & place names guaranteed never to be split/mangled.
INDIAN_NAMES_AND_PLACES: tuple[str, ...] = (
    "Priya",
    "Rohan",
    "Ananya",
    "Vikram",
    "Sharma",
    "Kapoor",
    "Koramangala",
    "Indiranagar",
    "Bandra",
    "Bengaluru",
    "Pune",
    "Jayanagar",
    "Goa",
    "Silk Board",
)

# Curated uppercase initialisms pronounced letter-by-letter in Indian English.
# Excludes pronounceable acronyms (PAN, PIN, SIM, WiFi) and ordinary English
# words (IT, AM, PM, OK, NO, IN, ON, UP, US, etc.).
SPOKEN_ACRONYMS: frozenset[str] = frozenset(
    {
        "UPI",
        "OTP",
        "GST",
        "ATM",
        "EMI",
        "ID",
        "KYC",
        "IFSC",
        "IMPS",
        "RTGS",
        "QR",
        "CA",
        "HDFC",
        "MG",
        "NRI",
        "SBI",
        "AMC",
        "OPD",
        "ECS",
        "NRE",
        "NRO",
        "ELSS",
        "DNC",
        "DICGC",
        "HTML",
        "ATP",
        "ABC",
        "UFO",
        "SMS",
        "PDF",
        "URL",
        "CPU",
        "GPU",
        "VPN",
        "BHK",
        "HSR",
        "NBFC",
        "NCR",
        "DND",
        "PG",
        "AC",
        "TV",
        "HR",
        "PR",
        "CEO",
        "CTO",
        "CFO",
        "MBA",
        "IAS",
        "IPS",
        "IIT",
        "IIM",
        "NIT",
        "RBI",
        "SEBI",
        "IRCTC",
        "PNR",
        "ETA",
        "FYI",
        "BTW",
        "OMG",
        "DIY",
        "FAQ",
        "WFH",
        "CTC",
        "LPA",
        "TDS",
        "EPF",
        "PPF",
        "NPS",
        "FD",
        "RD",
        "COD",
        "MRP",
        "EV",
        "SUV",
        "CCTV",
        "USB",
        "SSD",
        "OS",
        "API",
        "AI",
        "ML",
        "TTS",
        "ASR",
    }
)


class PronunciationLexicon:
    """Extensible local override dictionary for tricky names and acronyms.

    By default, ``overrides`` is empty so Indian names and places remain
    verbatim in normalized text. Users or downstream pipelines may register
    custom spoken overrides or additional letter-by-letter acronyms cleanly.
    """

    def __init__(
        self,
        overrides: dict[str, str] | None = None,
        extra_acronyms: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.overrides: dict[str, str] = dict(overrides or {})
        self.acronyms: frozenset[str] = SPOKEN_ACRONYMS | frozenset(
            a.upper() for a in (extra_acronyms or set())
        )

    @classmethod
    def from_json(cls, path: str | Path) -> PronunciationLexicon:
        """Load overrides (and optional ``_acronyms`` list) from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Lexicon JSON must be an object mapping terms to strings.")
        extra_acronyms: set[str] = set()
        overrides: dict[str, str] = {}
        for key, value in data.items():
            if key == "_acronyms":
                if not isinstance(value, list) or not all(
                    isinstance(v, str) for v in value
                ):
                    raise ValueError("'_acronyms' in lexicon JSON must be a list of strings.")
                extra_acronyms.update(value)
            elif isinstance(value, str):
                overrides[key] = value
            else:
                raise ValueError(
                    f"Lexicon entry for {key!r} must be a string, got {type(value).__name__}."
                )
        return cls(overrides=overrides, extra_acronyms=extra_acronyms)

    def lookup(self, term: str) -> str | None:
        """Look up an explicit pronunciation override (exact or case-insensitive)."""
        if term in self.overrides:
            return self.overrides[term]
        lowered = term.lower()
        for key, val in self.overrides.items():
            if key.lower() == lowered:
                return val
        return None

    def apply_overrides(self, text: str) -> str:
        """Apply any configured custom word-boundary overrides to *text*."""
        if not self.overrides:
            return text
        # Apply longer keys first so multi-word names match before sub-words.
        result = text
        for key in sorted(self.overrides, key=len, reverse=True):
            pattern = re.compile(rf"\b{re.escape(key)}\b")
            result = pattern.sub(self.overrides[key], result)
        return result


DEFAULT_LEXICON = PronunciationLexicon()
