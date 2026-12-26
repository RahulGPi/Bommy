"""Stress-preserving phoneme inventory, lexical lookup, and subword tokenizer wrappers.

Maintains a closed 55-token vocabulary (special tokens, 39 IPA phonemes, punctuation,
and paralinguistic markers) paired with parallel lexical stress IDs (0..3) and
word-boundary IDs (0..4), aligned to ALBERT SentencePiece subword tokens.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from runtime.text_norm.g2p import (
    ARPABET_TO_IPA,
    PRONUNCIATION_LEXICON,
    PHONEME_TOKENS,
    PHONEME_TOKENS_TUPLE,
    PUNCT_TOKENS_TUPLE,
    TAG_TOKENS_TUPLE,
    _CONTRACTIONS,
    _SCAN_RE,
    _append_possessive_s,
    _get_cmudict,
    _is_letter_name_a,
    fallback_word_to_ipa,
)
from runtime.text_norm.normalizer import normalize as normalize_text

# ---------------------------------------------------------------------------
# Closed 55-token phoneme and control vocabulary
# ---------------------------------------------------------------------------

PAD_TOKEN: str = "<pad>"
BLANK_TOKEN: str = "<blank>"
BOS_TOKEN: str = "<bos>"
EOS_TOKEN: str = "<eos>"
SPACE_TOKEN: str = "<sp>"  # Explicit pause token

SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    BLANK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    SPACE_TOKEN,
)

VOCAB: tuple[str, ...] = (
    SPECIAL_TOKENS
    + PHONEME_TOKENS_TUPLE
    + PUNCT_TOKENS_TUPLE
    + TAG_TOKENS_TUPLE
)

TOKEN_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(VOCAB)}
ID_TO_TOKEN: dict[int, str] = {i: tok for i, tok in enumerate(VOCAB)}
VOCAB_SIZE: int = len(VOCAB)

PAD_ID: int = TOKEN_TO_ID[PAD_TOKEN]
BLANK_ID: int = TOKEN_TO_ID[BLANK_TOKEN]
BOS_ID: int = TOKEN_TO_ID[BOS_TOKEN]
EOS_ID: int = TOKEN_TO_ID[EOS_TOKEN]
SPACE_ID: int = TOKEN_TO_ID[SPACE_TOKEN]

assert VOCAB_SIZE == 55, f"Expected VOCAB_SIZE=55, got {VOCAB_SIZE}"

# Canonical 15 IPA vowels (stress-bearing nuclei)
VOWEL_IPA: frozenset[str] = frozenset(
    {
        "ɑ",
        "æ",
        "ʌ",
        "ɔ",
        "aʊ",
        "aɪ",
        "ɛ",
        "ɝ",
        "eɪ",
        "ɪ",
        "i",
        "oʊ",
        "ɔɪ",
        "ʊ",
        "u",
    }
)

# Stress IDs: 0=non-vowel/special, 1=unstressed, 2=secondary, 3=primary
STRESS_NONE: int = 0
STRESS_UNSTRESSED: int = 1
STRESS_SECONDARY: int = 2
STRESS_PRIMARY: int = 3
NUM_STRESS_LEVELS: int = 4

# Word-boundary IDs: 0=non-word/blank, 1=word-start, 2=word-interior, 3=word-end, 4=single-phone-word
WB_NONE: int = 0
WB_START: int = 1
WB_INTERIOR: int = 2
WB_END: int = 3
WB_SINGLE: int = 4
NUM_WB_TYPES: int = 5

# Heavy/long vowels preferred for Indian-English stress heuristic on overrides/OOVs
_HEAVY_VOWELS: frozenset[str] = frozenset({"ɑ", "i", "u", "eɪ", "oʊ", "aɪ", "aʊ", "ɔɪ", "ɔ", "ɝ"})


def _assign_heuristic_stress(phones: Sequence[str]) -> tuple[int, ...]:
    """Assign primary/unstressed stress IDs to vowel phonemes lacking CMUdict stress.

    Indian-English / Indic-Romanized stress heuristic:
    - Non-vowels always get STRESS_NONE (0).
    - 1 vowel -> STRESS_PRIMARY (3).
    - >=2 vowels -> prefer the last heavy vowel before the final syllable (or penultimate
      heavy vowel, else first vowel) as STRESS_PRIMARY (3), remaining vowels STRESS_UNSTRESSED (1).
    """
    vowel_indices = [idx for idx, ph in enumerate(phones) if ph in VOWEL_IPA]
    stress = [STRESS_NONE] * len(phones)
    if not vowel_indices:
        return tuple(stress)
    if len(vowel_indices) == 1:
        stress[vowel_indices[0]] = STRESS_PRIMARY
        return tuple(stress)

    for v_idx in vowel_indices:
        stress[v_idx] = STRESS_UNSTRESSED

    # Prefer penultimate heavy vowel (typical Indic / Indian-English rhythm: ko-ra-MAN-ga-la, in-di-RA-na-gar)
    primary_idx = vowel_indices[0]
    for v_idx in reversed(vowel_indices[:-1]):
        if phones[v_idx] in _HEAVY_VOWELS:
            primary_idx = v_idx
            break
    else:
        # If no non-final heavy vowel, check if final syllable is heavy (e.g., "achha", "yaar")
        if phones[vowel_indices[-1]] in _HEAVY_VOWELS and len(vowel_indices) == 2:
            primary_idx = vowel_indices[0]
    stress[primary_idx] = STRESS_PRIMARY
    return tuple(stress)


def _arpabet_seq_to_ipa_and_stress(
    arpa_phones: Sequence[str],
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Convert CMUdict ARPAbet with digits 0/1/2 into parallel (IPA, stress_id) tuples."""
    phones: list[str] = []
    stresses: list[int] = []
    for sym in arpa_phones:
        digit = sym[-1] if sym and sym[-1] in "012" else ""
        base = sym.rstrip("012")
        ipa = ARPABET_TO_IPA.get(base)
        if ipa is None:
            continue
        phones.append(ipa)
        if ipa in VOWEL_IPA:
            if digit == "1":
                stresses.append(STRESS_PRIMARY)
            elif digit == "2":
                stresses.append(STRESS_SECONDARY)
            else:
                stresses.append(STRESS_UNSTRESSED)
        else:
            stresses.append(STRESS_NONE)
    return tuple(phones), tuple(stresses)


def word_to_ipa_and_stress(word: str) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Convert a single word into parallel ``(ipa_phones, stress_ids)``."""
    key = word.lower().strip("'")
    if not key:
        return (), ()

    # 1. Explicit Indian-English override lexicon (with Indian-English vowel stress)
    if key in PRONUNCIATION_LEXICON:
        ph = PRONUNCIATION_LEXICON[key]
        return ph, _assign_heuristic_stress(ph)

    # 2. Possessive 's on override lexicon
    if key.endswith("'s") and len(key) > 2:
        stem = key[:-2]
        if stem in PRONUNCIATION_LEXICON:
            base_ph = PRONUNCIATION_LEXICON[stem]
            base_st = _assign_heuristic_stress(base_ph)
            full_ph = _append_possessive_s(base_ph)
            extra = full_ph[len(base_ph) :]
            extra_st = tuple(STRESS_UNSTRESSED if p in VOWEL_IPA else STRESS_NONE for p in extra)
            return full_ph, base_st + extra_st

    # 3. Canonical CMUdict lookup (exact primary/secondary/unstressed lexical stress!)
    cmu = _get_cmudict()
    if key in cmu and cmu[key]:
        return _arpabet_seq_to_ipa_and_stress(cmu[key][0])

    # 4. Built-in contractions table
    if key in _CONTRACTIONS:
        ph = _CONTRACTIONS[key]
        return ph, _assign_heuristic_stress(ph)

    # 5. Possessive 's on CMUdict / rule stem
    if key.endswith("'s") and len(key) > 2:
        stem = key[:-2]
        stem_ph, stem_st = word_to_ipa_and_stress(stem)
        if stem_ph:
            full_ph = _append_possessive_s(stem_ph)
            extra = full_ph[len(stem_ph) :]
            extra_st = tuple(STRESS_UNSTRESSED if p in VOWEL_IPA else STRESS_NONE for p in extra)
            return full_ph, stem_st + extra_st

    # 6. Plural / 3rd-person -s stem fallback
    if key.endswith("s") and len(key) > 3 and not key.endswith("ss"):
        stem = key[:-1]
        if stem in PRONUNCIATION_LEXICON:
            base_ph = PRONUNCIATION_LEXICON[stem]
            base_st = _assign_heuristic_stress(base_ph)
            full_ph = _append_possessive_s(base_ph)
            extra = full_ph[len(base_ph) :]
            extra_st = tuple(STRESS_UNSTRESSED if p in VOWEL_IPA else STRESS_NONE for p in extra)
            return full_ph, base_st + extra_st
        if stem in cmu and cmu[stem]:
            base_ph, base_st = _arpabet_seq_to_ipa_and_stress(cmu[stem][0])
            full_ph = _append_possessive_s(base_ph)
            extra = full_ph[len(base_ph) :]
            extra_st = tuple(STRESS_UNSTRESSED if p in VOWEL_IPA else STRESS_NONE for p in extra)
            return full_ph, base_st + extra_st

    # 7. Deterministic Indic-Romanized / English rule-based G2P fallback
    ph = fallback_word_to_ipa(key)
    return ph, _assign_heuristic_stress(ph)


# ---------------------------------------------------------------------------
# Lightweight ALBERT subword tokenizer wrapper (zero-PyTorch safe!)
# ---------------------------------------------------------------------------

class SubwordTokenizer(Protocol):
    cls_token_id: int
    sep_token_id: int
    pad_token_id: int

    def encode_piece(self, piece: str) -> list[int]:
        ...


class FallbackHashTokenizer:
    """Deterministic zero-dependency subword tokenizer for offline unit tests."""

    def __init__(self, vocab_size: int = 30000) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.cls_token_id = 2
        self.sep_token_id = 3

    def encode_piece(self, piece: str) -> list[int]:
        s = piece.strip().lower()
        if not s:
            return []
        # Deterministic 1..2 subword split so word2ph multi-subword alignment is tested
        chunks = [s[:4], s[4:]] if len(s) > 6 and s.isalpha() else [s]
        ids: list[int] = []
        for ch in chunks:
            h = 5381
            for byte in ch.encode("utf-8"):
                h = ((h << 5) + h + byte) & 0x7FFFFFFF
            ids.append(4 + (h % (self.vocab_size - 4)))
        return ids


class AlbertFastTokenizer:
    """Thin zero-PyTorch wrapper over Hugging Face ``tokenizers.Tokenizer`` JSON or SPM."""

    def __init__(self, tokenizer_path: str | Path) -> None:
        import json
        from tokenizers import Tokenizer

        path = Path(tokenizer_path)
        self._tok = Tokenizer.from_file(str(path))

        # Support tokenizers versions with/without Tokenizer.token_to_id()
        vocab: dict[str, int] = {}
        if not hasattr(self._tok, "token_to_id"):
            if hasattr(self._tok, "get_vocab"):
                vocab = self._tok.get_vocab(with_added_tokens=True)
            else:
                raw = json.loads(path.read_text(encoding="utf-8"))
                for item in raw.get("added_tokens", []):
                    vocab[str(item["content"])] = int(item["id"])

        def _tid(token: str, default: int) -> int:
            val = self._tok.token_to_id(token) if hasattr(self._tok, "token_to_id") else vocab.get(token)
            return default if val is None else int(val)

        self.pad_token_id = _tid("<pad>", 0)
        self.cls_token_id = _tid("[CLS]", 2)
        self.sep_token_id = _tid("[SEP]", 3)

    def encode_piece(self, piece: str) -> list[int]:
        enc = self._tok.encode(piece, add_special_tokens=False)
        ids = [int(i) for i in enc.ids if int(i) not in (self.cls_token_id, self.sep_token_id, self.pad_token_id)]
        return ids if ids else [1]  # <unk>



@dataclass(frozen=True)
class FrontendInputs:
    """Complete front-end payload linking stress-marked phonemes to ALBERT subwords."""

    normalized_text: str
    phoneme_ids: list[int]          # [T_ph] token IDs bounded by <bos>/<eos>
    stress_ids: list[int]           # [T_ph] 0..3
    word_boundary_ids: list[int]    # [T_ph] 0..4
    albert_input_ids: list[int]     # [T_sub] [CLS] ... [SEP]
    albert_attention_mask: list[int]  # [T_sub] all 1s
    ph_to_albert_idx: list[int]     # [T_ph] valid index in [0, T_sub - 1]
    tokens: list[str]               # Human-readable token list matching phoneme_ids


def _word_boundary_seq(n_phones: int) -> list[int]:
    if n_phones <= 0:
        return []
    if n_phones == 1:
        return [WB_SINGLE]
    return [WB_START] + [WB_INTERIOR] * (n_phones - 2) + [WB_END]
