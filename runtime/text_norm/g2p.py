"""Closed 54-token IPA grapheme-to-phoneme (G2P) converter and lexicon utilities.

Inventory:
- 4 special tokens: ``<pad>``, ``<bos>``, ``<eos>``, ``<sp>``
- 39 stress-stripped canonical CMUdict-to-IPA phonemes
- 6 prosody-carrying punctuation tokens: ``?``, ``!``, ``...``, ``,``, ``—``, ``.``
- 5 atomic paralinguistic/pause tokens: ``[short_pause]``, ``[pause]``, ``[laugh]``, ``[chuckle]``, ``[sigh]``
- Total ``VOCAB_SIZE = 54``

Lookup order per word:
1. Custom Indian English pronunciation lexicon (``lexicon_en_in.json``)
2. Canonical CMUdict (stress-stripped ARPAbet -> 39 IPA phonemes)
3. Possessive ``'s`` / contraction stem lookup
4. Deterministic rule-based G2P fallback emitting strictly from ``PHONEME_TOKENS``.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import cmudict

from runtime.text_norm.normalizer import normalize as normalize_text
from runtime.text_norm.tags import VALID_TAGS

# ---------------------------------------------------------------------------
# Closed 54-token shared vocabulary (exact order locked)
# ---------------------------------------------------------------------------

PAD_TOKEN: str = "<pad>"
BOS_TOKEN: str = "<bos>"
EOS_TOKEN: str = "<eos>"
SPACE_TOKEN: str = "<sp>"

SPECIAL_TOKENS_TUPLE: tuple[str, ...] = (
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    SPACE_TOKEN,
)

# Canonical 39 stress-stripped ARPAbet -> IPA mapping (sorted alphabetically by ARPAbet)
ARPABET_TO_IPA: dict[str, str] = {
    "AA": "ɑ",
    "AE": "æ",
    "AH": "ʌ",
    "AO": "ɔ",
    "AW": "aʊ",
    "AY": "aɪ",
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "EH": "ɛ",
    "ER": "ɝ",
    "EY": "eɪ",
    "F": "f",
    "G": "ɡ",
    "HH": "h",
    "IH": "ɪ",
    "IY": "i",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "P": "p",
    "R": "ɹ",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "UH": "ʊ",
    "UW": "u",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}

PHONEME_TOKENS_TUPLE: tuple[str, ...] = tuple(ARPABET_TO_IPA.values())
PUNCT_TOKENS_TUPLE: tuple[str, ...] = ("?", "!", "...", ",", "—", ".")
TAG_TOKENS_TUPLE: tuple[str, ...] = VALID_TAGS

VOCAB: tuple[str, ...] = (
    SPECIAL_TOKENS_TUPLE
    + PHONEME_TOKENS_TUPLE
    + PUNCT_TOKENS_TUPLE
    + TAG_TOKENS_TUPLE
)

TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}
ID_TO_TOKEN: dict[int, str] = {idx: tok for idx, tok in enumerate(VOCAB)}
VOCAB_SIZE: int = len(VOCAB)

PAD_ID: int = TOKEN_TO_ID[PAD_TOKEN]
BOS_ID: int = TOKEN_TO_ID[BOS_TOKEN]
EOS_ID: int = TOKEN_TO_ID[EOS_TOKEN]
SPACE_ID: int = TOKEN_TO_ID[SPACE_TOKEN]

PHONEME_TOKENS: frozenset[str] = frozenset(PHONEME_TOKENS_TUPLE)
PUNCT_TOKENS: frozenset[str] = frozenset(PUNCT_TOKENS_TUPLE)
TAG_TOKENS: frozenset[str] = frozenset(TAG_TOKENS_TUPLE)

assert VOCAB_SIZE == 54, f"Expected closed VOCAB_SIZE=54, got {VOCAB_SIZE}"
assert len(PHONEME_TOKENS) == 39

# ---------------------------------------------------------------------------
# Indian English pronunciation lexicon & CMUdict loading
# ---------------------------------------------------------------------------

LEXICON_PATH: Path = Path(__file__).resolve().parent / "lexicon_en_in.json"


def _load_lexicon(path: Path = LEXICON_PATH) -> dict[str, tuple[str, ...]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path}")
    overrides: dict[str, tuple[str, ...]] = {}
    for word, phones in raw.items():
        if not isinstance(word, str) or not isinstance(phones, list) or not phones:
            raise ValueError(f"Invalid override entry for {word!r} in {path}")
        bad = [p for p in phones if p not in PHONEME_TOKENS]
        if bad:
            raise ValueError(
                f"Override for {word!r} contains out-of-inventory phoneme(s): {bad}"
            )
        overrides[word.lower()] = tuple(phones)
    return overrides


def load_lexicon(path: str | Path) -> int:
    """Load and apply a pronunciation lexicon JSON file in-place."""
    loaded = _load_lexicon(Path(path))
    PRONUNCIATION_LEXICON.clear()
    PRONUNCIATION_LEXICON.update(loaded)
    return len(PRONUNCIATION_LEXICON)


PRONUNCIATION_LEXICON: dict[str, tuple[str, ...]] = (
    _load_lexicon() if LEXICON_PATH.exists() else {}
)

# Strictly case-sensitive word-read acronyms and mixed-case tech/program names.
# Checked BEFORE lowercasing so ordinary lowercase English words (pan, pin, sim,
# ram, cat, mat, gate, bits, sail, neat, ...) always stay standard CMUdict English.
_CASE_SENSITIVE_RAW: dict[str, tuple[str, ...]] = {
    "PAN": ("p", "æ", "n"),
    "PIN": ("p", "ɪ", "n"),
    "SIM": ("s", "ɪ", "m"),
    "RAM": ("ɹ", "æ", "m"),
    "ROM": ("ɹ", "ɑ", "m"),
    "ISRO": ("ɪ", "s", "ɹ", "oʊ"),
    "BHIM": ("b", "i", "m"),
    "AIIMS": ("eɪ", "m", "z"),
    "NAAC": ("n", "æ", "k"),
    "NITI": ("n", "i", "t", "i"),
    "ONDC": ("oʊ", "ɛ", "n", "d", "i", "s", "i"),
    "OCEN": ("oʊ", "s", "ɛ", "n"),
    "ABHA": ("ɑ", "b", "ɑ"),
    "NEAT": ("n", "i", "t"),
    "SWAYAM": ("s", "w", "ʌ", "j", "ʌ", "m"),
    "DIKSHA": ("d", "i", "k", "ʃ", "ɑ"),
    "UMANG": ("ʊ", "m", "ʌ", "ŋ", "ɡ"),
    "AGMARK": ("æ", "ɡ", "m", "ɑ", "ɹ", "k"),
    "AYUSH": ("ɑ", "j", "ʊ", "ʃ"),
    "MGNREGA": ("m", "ʌ", "n", "ɹ", "eɪ", "ɡ", "ɑ"),
    "BITS": ("b", "ɪ", "t", "s"),
    "GATE": ("ɡ", "eɪ", "t"),
    "NEET": ("n", "i", "t"),
    "CAT": ("k", "æ", "t"),
    "XAT": ("z", "æ", "t"),
    "MAT": ("m", "æ", "t"),
    "CLAT": ("k", "l", "æ", "t"),
    "AFCAT": ("æ", "f", "k", "æ", "t"),
    "NOTA": ("n", "oʊ", "t", "ɑ"),
    "TRAI": ("t", "ɹ", "aɪ"),
    "GAIL": ("ɡ", "eɪ", "l"),
    "SAIL": ("s", "eɪ", "l"),
    "BHEL": ("b", "eɪ", "l"),
    "JSON": ("dʒ", "eɪ", "s", "ʌ", "n"),
    "YAML": ("j", "æ", "m", "ʌ", "l"),
    "JPEG": ("dʒ", "eɪ", "p", "ɛ", "ɡ"),
    "WAV": ("w", "eɪ", "v"),
    "FLAC": ("f", "l", "æ", "k"),
    "CRED": ("k", "ɹ", "ɛ", "d"),
    "OYO": ("oʊ", "j", "oʊ"),
    "INOX": ("aɪ", "n", "ɑ", "k", "s"),
    "SEZ": ("ɛ", "s", "i", "z", "i"),
    "NIFTY": ("n", "ɪ", "f", "t", "i"),
    "SENSEX": ("s", "ɛ", "n", "s", "ɛ", "k", "s"),
    "DEMAT": ("d", "i", "m", "æ", "t"),
    "COVID": ("k", "oʊ", "v", "ɪ", "d"),
    "ONNX": ("ɑ", "n", "ɪ", "k", "s"),
    "NASA": ("n", "æ", "s", "ʌ"),
    "UNESCO": ("j", "u", "n", "ɛ", "s", "k", "oʊ"),
    "FASTag": ("f", "ɑ", "s", "t", "æ", "ɡ"),
    "RuPay": ("ɹ", "u", "p", "eɪ"),
    "DigiLocker": ("d", "ɪ", "dʒ", "i", "l", "ɑ", "k", "ɝ"),
    "CoWIN": ("k", "oʊ", "w", "ɪ", "n"),
    "eSanjeevani": ("i", "s", "ʌ", "n", "dʒ", "i", "v", "ʌ", "n", "i"),
    "SaaS": ("s", "æ", "s"),
    "PaaS": ("p", "æ", "s"),
    "IaaS": ("aɪ", "æ", "s"),
    "PyTorch": ("p", "aɪ", "t", "ɔ", "ɹ", "tʃ"),
    "WiFi": ("w", "aɪ", "f", "aɪ"),
    "VoLTE": ("v", "oʊ", "l", "t", "i"),
    "iPhone": ("aɪ", "f", "oʊ", "n"),
    "iPad": ("aɪ", "p", "æ", "d"),
    "macOS": ("m", "æ", "k", "oʊ", "ɛ", "s"),
    "WhatsApp": ("w", "ɑ", "t", "s", "æ", "p"),
    "YouTube": ("j", "u", "t", "u", "b"),
    "LinkedIn": ("l", "ɪ", "ŋ", "k", "t", "ɪ", "n"),
    "GitHub": ("ɡ", "ɪ", "t", "h", "ʌ", "b"),
    "HuggingFace": ("h", "ʌ", "ɡ", "ɪ", "ŋ", "f", "eɪ", "s"),
    "ChatGPT": ("tʃ", "æ", "t", "dʒ", "i", "p", "i", "t", "i"),
    "OpenAI": ("oʊ", "p", "ʌ", "n", "eɪ", "aɪ"),
    "DeepSeek": ("d", "i", "p", "s", "i", "k"),
}

for _cs_word, _cs_phones in _CASE_SENSITIVE_RAW.items():
    _cs_bad = [p for p in _cs_phones if p not in PHONEME_TOKENS]
    if _cs_bad:
        raise ValueError(
            f"CASE_SENSITIVE_OVERRIDES entry {_cs_word!r} contains out-of-inventory phoneme(s): {_cs_bad}"
        )

CASE_SENSITIVE_OVERRIDES: dict[str, tuple[str, ...]] = dict(_CASE_SENSITIVE_RAW)


def lookup_case_sensitive_override(word: str) -> tuple[str, ...] | None:
    """Exact-case lookup for word-read acronyms & mixed-case names (+ 's / plural s)."""
    raw = word.strip("'")
    if not raw:
        return None
    if raw in CASE_SENSITIVE_OVERRIDES:
        return CASE_SENSITIVE_OVERRIDES[raw]
    if raw.endswith("'s") and len(raw) > 2:
        stem = raw[:-2]
        if stem in CASE_SENSITIVE_OVERRIDES:
            return _append_possessive_s(CASE_SENSITIVE_OVERRIDES[stem])
    if raw.endswith("s") and len(raw) > 2:
        stem = raw[:-1]
        if stem in CASE_SENSITIVE_OVERRIDES:
            return _append_possessive_s(CASE_SENSITIVE_OVERRIDES[stem])
    return None


@lru_cache(maxsize=1)
def _get_cmudict() -> dict[str, list[list[str]]]:
    return cmudict.dict()


def _arpabet_seq_to_ipa(arpa_phones: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for sym in arpa_phones:
        base = sym.rstrip("012")
        ipa = ARPABET_TO_IPA.get(base)
        if ipa is not None:
            out.append(ipa)
    return tuple(out)


# Common English contractions fallback (guarantees clean lookup even if absent from CMUdict)
_CONTRACTIONS: dict[str, tuple[str, ...]] = {
    "don't": ("d", "oʊ", "n", "t"),
    "we'll": ("w", "i", "l"),
    "they're": ("ð", "ɛ", "ɹ"),
    "hasn't": ("h", "æ", "z", "ʌ", "n", "t"),
    "wasn't": ("w", "ɑ", "z", "ʌ", "n", "t"),
    "haven't": ("h", "æ", "v", "ʌ", "n", "t"),
    "didn't": ("d", "ɪ", "d", "ʌ", "n", "t"),
    "i'm": ("aɪ", "m"),
    "i'll": ("aɪ", "l"),
    "it's": ("ɪ", "t", "s"),
    "let's": ("l", "ɛ", "t", "s"),
    "we're": ("w", "ɪ", "ɹ"),
    "you're": ("j", "ʊ", "ɹ"),
    "you'll": ("j", "u", "l"),
    "you've": ("j", "u", "v"),
    "can't": ("k", "æ", "n", "t"),
    "won't": ("w", "oʊ", "n", "t"),
    "isn't": ("ɪ", "z", "ʌ", "n", "t"),
    "aren't": ("ɑ", "ɹ", "n", "t"),
    "weren't": ("w", "ɝ", "n", "t"),
    "wouldn't": ("w", "ʊ", "d", "ʌ", "n", "t"),
    "couldn't": ("k", "ʊ", "d", "ʌ", "n", "t"),
    "shouldn't": ("ʃ", "ʊ", "d", "ʌ", "n", "t"),
    "that's": ("ð", "æ", "t", "s"),
    "there's": ("ð", "ɛ", "ɹ", "z"),
    "what's": ("w", "ʌ", "t", "s"),
    "who's": ("h", "u", "z"),
    "she's": ("ʃ", "i", "z"),
    "he's": ("h", "i", "z"),
    "i've": ("aɪ", "v"),
    "i'd": ("aɪ", "d"),
    "we've": ("w", "i", "v"),
    "they've": ("ð", "eɪ", "v"),
    "they'll": ("ð", "eɪ", "l"),
}

_SIBILANT_FINALS = frozenset({"s", "z", "ʃ", "ʒ", "tʃ", "dʒ"})
_VOICELESS_FINALS = frozenset({"p", "t", "k", "f", "θ"})

# Deterministic Indic-Romanized / English OOV rule table (longest match first)
_OOV_MULTI_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tion", ("ʃ", "ʌ", "n")),
    ("sion", ("ʒ", "ʌ", "n")),
    ("ough", ("oʊ",)),
    ("chh", ("tʃ",)),
    ("tch", ("tʃ",)),
    ("dge", ("dʒ",)),
    ("igh", ("aɪ",)),
    ("ing", ("ɪ", "ŋ")),
    ("ang", ("ʌ", "ŋ", "ɡ")),
    ("sh", ("ʃ",)),
    ("ch", ("tʃ",)),
    ("th", ("t",)),  # Indian-English friendly in-inventory /t/ for Romanized Indic OOVs
    ("ph", ("f",)),
    ("bh", ("b",)),
    ("dh", ("d",)),
    ("gh", ("ɡ",)),
    ("jh", ("dʒ",)),
    ("kh", ("k",)),
    ("rh", ("ɹ",)),
    ("ng", ("ŋ",)),
    ("wh", ("w",)),
    ("qu", ("k", "w")),
    ("ck", ("k",)),
    ("aa", ("ɑ",)),
    ("ee", ("i",)),
    ("oo", ("u",)),
    ("ai", ("aɪ",)),
    ("ay", ("eɪ",)),
    ("au", ("ɔ",)),
    ("aw", ("ɔ",)),
    ("ea", ("i",)),
    ("ei", ("eɪ",)),
    ("ey", ("eɪ",)),
    ("ie", ("i",)),
    ("oa", ("oʊ",)),
    ("oi", ("ɔɪ",)),
    ("oy", ("ɔɪ",)),
    ("ou", ("aʊ",)),
    ("ow", ("oʊ",)),
    ("er", ("ɝ",)),
    ("ir", ("ɝ",)),
    ("ur", ("ɝ",)),
)

_OOV_SINGLE_RULES: dict[str, tuple[str, ...]] = {
    "a": ("ʌ",),
    "b": ("b",),
    "c": ("k",),
    "d": ("d",),
    "e": ("ɛ",),
    "f": ("f",),
    "g": ("ɡ",),
    "h": ("h",),
    "i": ("ɪ",),
    "j": ("dʒ",),
    "k": ("k",),
    "l": ("l",),
    "m": ("m",),
    "n": ("n",),
    "o": ("oʊ",),
    "p": ("p",),
    "q": ("k",),
    "r": ("ɹ",),
    "s": ("s",),
    "t": ("t",),
    "u": ("ʊ",),
    "v": ("v",),
    "w": ("w",),
    "x": ("k", "s"),
    "y": ("j",),
    "z": ("z",),
}


def _append_possessive_s(stem_phones: tuple[str, ...]) -> tuple[str, ...]:
    if not stem_phones:
        return ("s",)
    last = stem_phones[-1]
    if last in _SIBILANT_FINALS:
        return stem_phones + ("ɪ", "z")
    if last in _VOICELESS_FINALS:
        return stem_phones + ("s",)
    return stem_phones + ("z",)


def fallback_word_to_ipa(word: str) -> tuple[str, ...]:
    """Deterministic Indic-Romanized / English rule-based G2P fallback.

    Strictly emits phonemes from :data:`PHONEME_TOKENS` (never crashes,
    never produces out-of-inventory symbols).
    """
    clean = re.sub(r"[^a-z]", "", word.lower())
    if not clean:
        return ()

    phones: list[str] = []
    i = 0
    n = len(clean)
    while i < n:
        # Handle soft 'c' before e/i/y
        if clean[i] == "c" and i + 1 < n and clean[i + 1] in "eiy":
            phones.append("s")
            i += 1
            continue

        # Final silent 'e' on longer English words (e.g., "cake")
        if i == n - 1 and clean[i] == "e" and n >= 4 and clean[i - 1] not in "aeiouy":
            i += 1
            continue

        # Collapse doubled consonants (e.g., "tt", "ll", "nn")
        if i + 1 < n and clean[i] == clean[i + 1] and clean[i] not in "aeiou":
            ch = clean[i]
            phones.extend(_OOV_SINGLE_RULES.get(ch, ()))
            i += 2
            continue

        matched = False
        for grapheme, ipa_seq in _OOV_MULTI_RULES:
            if clean.startswith(grapheme, i):
                phones.extend(ipa_seq)
                i += len(grapheme)
                matched = True
                break
        if matched:
            continue

        # Final 'y' / 'i' act as tense vowel /i/ in English/Indic names
        if i == n - 1 and clean[i] in ("y", "i") and n > 1:
            phones.append("i")
        # Final 'a' acts as open /ɑ/ in Indic names
        elif i == n - 1 and clean[i] == "a" and n > 1:
            phones.append("ɑ")
        else:
            phones.extend(_OOV_SINGLE_RULES.get(clean[i], ()))
        i += 1

    return tuple(p for p in phones if p in PHONEME_TOKENS)


def word_to_ipa(word: str) -> tuple[str, ...]:
    """Convert a single alphabetic/apostrophe word into closed-inventory IPA phonemes."""
    # 0. Strictly case-sensitive word-read acronyms & mixed-case names (e.g. PAN, PIN, ISRO, RuPay)
    cs = lookup_case_sensitive_override(word)
    if cs is not None:
        return cs

    key = word.lower().strip("'")
    if not key:
        return ()

    # 1. Explicit Indian-English override lexicon
    if key in PRONUNCIATION_LEXICON:
        return PRONUNCIATION_LEXICON[key]
    if key == "dr's":
        return _append_possessive_s(word_to_ipa("doctor"))

    # 2. Possessive 's check against pronunciation lexicon first
    if key.endswith("'s") and len(key) > 2:
        stem = key[:-2]
        if stem in PRONUNCIATION_LEXICON:
            return _append_possessive_s(PRONUNCIATION_LEXICON[stem])

    # 3. Canonical CMUdict lookup
    cmu = _get_cmudict()
    if key in cmu and cmu[key]:
        return _arpabet_seq_to_ipa(cmu[key][0])

    # 4. Built-in contractions table
    if key in _CONTRACTIONS:
        return _CONTRACTIONS[key]

    # 5. Possessive 's fallback on CMUdict or rule-based stem
    if key.endswith("'s") and len(key) > 2:
        stem = key[:-2]
        stem_phones = word_to_ipa(stem)
        if stem_phones:
            return _append_possessive_s(stem_phones)

    # 6. Plural/3rd-person -s or past -ed stem fallback before raw rule G2P
    if key.endswith("s") and len(key) > 3 and not key.endswith("ss"):
        stem = key[:-1]
        if stem in PRONUNCIATION_LEXICON:
            return _append_possessive_s(PRONUNCIATION_LEXICON[stem])
        if stem in cmu and cmu[stem]:
            return _append_possessive_s(_arpabet_seq_to_ipa(cmu[stem][0]))

    # 7. Deterministic Indic-Romanized / English rule-based G2P fallback
    return fallback_word_to_ipa(key)


# Tokenizer scan pattern: tags first, then ellipsis, then punctuation, then words
_TAG_PATTERN = "|".join(re.escape(tag) for tag in TAG_TOKENS_TUPLE)
_SCAN_RE = re.compile(
    rf"({_TAG_PATTERN})"
    r"|(\.\.\.)"
    r"|([?!,—\.])"
    r"|([A-Za-z]+(?:'[A-Za-z]+)*)"
)


def _is_letter_name_a(
    items: list[tuple[str, str]],
    idx: int,
) -> bool:
    """Return True if word token 'a'/'A' at *idx* is a spoken letter name.

    Matches single-letter initialisms like ``a m``, ``A T M``, ``M B A``,
    ``a t m``, ``A I``, ``I A S`` by requiring an immediately adjacent
    same-case single-letter alphabetic word (preserving article ``a`` in
    phrases like ``a flat``, ``a cold coffee``, and ``a U P I app``).
    """
    kind, val = items[idx]
    low = val.lower()
    if kind != "word" or low not in ("a", "a's"):
        return False

    is_lower = val[0].islower()

    def _is_matching_letter(tok_kind: str, tok_val: str) -> bool:
        if tok_kind != "word":
            return False
        base = tok_val[:-2] if (len(tok_val) == 3 and tok_val.endswith("'s")) else tok_val
        if len(base) != 1 or not base.isalpha():
            return False
        if base.islower() != is_lower:
            return False
        # Avoid false positives on lowercase 'a' next to pronoun 'i'
        if base.lower() == "i" and is_lower:
            return False
        return True

    for neighbor_idx in (idx - 1, idx + 1):
        if 0 <= neighbor_idx < len(items):
            n_kind, n_val = items[neighbor_idx]
            if _is_matching_letter(n_kind, n_val):
                return True
            # Dotted initials like "Dr. A. P. J."
            if n_kind == "punct" and n_val == ".":
                step = -2 if neighbor_idx < idx else 2
                far_idx = idx + step
                if 0 <= far_idx < len(items) and _is_matching_letter(*items[far_idx]):
                    return True
    return False


def text_to_tokens(
    text: str,
    *,
    normalize: bool = True,
    strict_tags: bool = False,
) -> list[str]:
    """Convert raw or normalized Indian-English text into closed 54-vocab tokens.

    Word boundary ``<sp>`` is inserted strictly between consecutive words
    (never duplicated, never leading/trailing, never adjacent to punctuation or tags).
    """
    processed = normalize_text(text, strict_tags=strict_tags) if normalize else text
    if not processed.strip():
        return []

    scanned: list[tuple[str, str]] = []
    for match in _SCAN_RE.finditer(processed):
        tag_tok, ellipsis_tok, punct_tok, word_tok = match.groups()
        if tag_tok is not None:
            scanned.append(("tag", tag_tok))
        elif ellipsis_tok is not None:
            scanned.append(("ellipsis", "..."))
        elif punct_tok is not None:
            scanned.append(("punct", punct_tok))
        elif word_tok is not None:
            scanned.append(("word", word_tok))

    tokens: list[str] = []
    prev_was_word = False

    for idx, (kind, val) in enumerate(scanned):
        if kind in ("tag", "ellipsis", "punct"):
            tokens.append(val)
            prev_was_word = False
        else:
            if _is_letter_name_a(scanned, idx):
                phones = ("eɪ", "z") if val.lower() == "a's" else ("eɪ",)
            else:
                phones = word_to_ipa(val)
            if not phones:
                continue
            if prev_was_word:
                tokens.append(SPACE_TOKEN)
            tokens.extend(phones)
            prev_was_word = True

    return tokens


def text_to_ids(
    text: str,
    *,
    normalize: bool = True,
    strict_tags: bool = False,
    add_bos_eos: bool = True,
) -> list[int]:
    """Convert text directly into closed-vocabulary integer token IDs."""
    tokens = text_to_tokens(text, normalize=normalize, strict_tags=strict_tags)
    ids = [TOKEN_TO_ID[tok] for tok in tokens]
    if add_bos_eos:
        return [BOS_ID] + ids + [EOS_ID]
    return ids


def ids_to_tokens(ids: Sequence[int]) -> list[str]:
    """Decode token IDs back into vocabulary token strings."""
    return [ID_TO_TOKEN[int(i)] for i in ids]


def verify_lexicon_phonemes_subset(
    observed_phonemes: set[str],
) -> tuple[bool, set[str]]:
    """Verify every phoneme used by ``lexicon_en_in.json`` appears in *observed_phonemes*.

    Returns
    -------
    tuple[bool, set[str]]
        ``(is_subset, missing_phonemes)``
    """
    lexicon_phonemes = {
        ph for phones in PRONUNCIATION_LEXICON.values() for ph in phones
    }
    missing = lexicon_phonemes - set(observed_phonemes)
    return (len(missing) == 0, missing)


def get_vocab_info() -> dict[str, Any]:
    """Return structured metadata describing the closed 54-token vocabulary."""
    return {
        "vocab_size": VOCAB_SIZE,
        "pad_id": PAD_ID,
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
        "space_id": SPACE_ID,
        "special_tokens": list(SPECIAL_TOKENS_TUPLE),
        "phoneme_tokens": list(PHONEME_TOKENS_TUPLE),
        "punct_tokens": list(PUNCT_TOKENS_TUPLE),
        "tag_tokens": list(TAG_TOKENS_TUPLE),
        "vocab": list(VOCAB),
        "lexicon_count": len(PRONUNCIATION_LEXICON),
    }
