"""Stress-preserving Indian-English G2P, blank interleaving & word2ph alignment (V2).

Fixes V1 fluency root causes (FP-01, FP-02, FP-03 in docs/V2_OPTION4_FAILURE_AUDIT.md):
  1. Preserves CMUdict primary (3), secondary (2), and unstressed (1) vowel stress as a
     parallel ``stress_ids`` tensor so every acoustic phoneme maps to real sound frames
     (zero fake stress-symbol duration frames in MAS).
  2. Uses blank-token interleaving (``[<bos>, <blank>, p1, <blank>, ..., <eos>]``) and
     parallel ``word_boundary_ids`` instead of forcing >=1-frame silent ``<sp>`` gaps
     between connected words — allowing smooth co-articulation while letting ``<blank>``
     expand into syntactic pauses wherever ALBERT + WavLM dictate.
  3. Produces exact ``word2ph`` index mappings (``ph_to_albert_idx``) aligning every
     phoneme and adjacent blank to its corresponding ALBERT-base-v2 SentencePiece subword
     token (BERT-VITS2 / MeloTTS mechanism, Apache 2.0, zero GPLv3 espeak-ng, zero OOV).
  4. Zero PyTorch or Transformers runtime requirement: uses lightweight ``tokenizers``
     (fast Rust SentencePiece/Tokenizer JSON) or deterministic whitespace-hash fallback
     for offline unit testing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from runtime.text_norm.g2p import (
    ARPABET_TO_IPA,
    INDIAN_OVERRIDES,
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
# Closed 55-token V2 vocabulary (adds <blank> for MAS/CTC interleaving)
# ---------------------------------------------------------------------------

PAD_TOKEN: str = "<pad>"
BLANK_TOKEN: str = "<blank>"
BOS_TOKEN: str = "<bos>"
EOS_TOKEN: str = "<eos>"
SPACE_TOKEN: str = "<sp>"  # Reserved for optional explicit pause/legacy compat

SPECIAL_TOKENS_V2: tuple[str, ...] = (
    PAD_TOKEN,
    BLANK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    SPACE_TOKEN,
)

VOCAB_V2: tuple[str, ...] = (
    SPECIAL_TOKENS_V2
    + PHONEME_TOKENS_TUPLE
    + PUNCT_TOKENS_TUPLE
    + TAG_TOKENS_TUPLE
)

TOKEN_TO_ID_V2: dict[str, int] = {tok: i for i, tok in enumerate(VOCAB_V2)}
ID_TO_TOKEN_V2: dict[int, str] = {i: tok for i, tok in enumerate(VOCAB_V2)}
VOCAB_V2_SIZE: int = len(VOCAB_V2)

PAD_ID_V2: int = TOKEN_TO_ID_V2[PAD_TOKEN]
BLANK_ID_V2: int = TOKEN_TO_ID_V2[BLANK_TOKEN]
BOS_ID_V2: int = TOKEN_TO_ID_V2[BOS_TOKEN]
EOS_ID_V2: int = TOKEN_TO_ID_V2[EOS_TOKEN]
SPACE_ID_V2: int = TOKEN_TO_ID_V2[SPACE_TOKEN]

assert VOCAB_V2_SIZE == 55, f"Expected VOCAB_V2_SIZE=55, got {VOCAB_V2_SIZE}"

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
    if key in INDIAN_OVERRIDES:
        ph = INDIAN_OVERRIDES[key]
        return ph, _assign_heuristic_stress(ph)

    # 2. Possessive 's on override lexicon
    if key.endswith("'s") and len(key) > 2:
        stem = key[:-2]
        if stem in INDIAN_OVERRIDES:
            base_ph = INDIAN_OVERRIDES[stem]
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
        if stem in INDIAN_OVERRIDES:
            base_ph = INDIAN_OVERRIDES[stem]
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
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(tokenizer_path))
        self.pad_token_id = self._tok.token_to_id("<pad>") or 0
        self.cls_token_id = self._tok.token_to_id("[CLS]") or 2
        self.sep_token_id = self._tok.token_to_id("[SEP]") or 3

    def encode_piece(self, piece: str) -> list[int]:
        enc = self._tok.encode(piece, add_special_tokens=False)
        ids = [int(i) for i in enc.ids if int(i) not in (self.cls_token_id, self.sep_token_id, self.pad_token_id)]
        return ids if ids else [1]  # <unk>


class AlbertTransformersTokenizer:
    """Wrapper over ``transformers.AutoTokenizer`` (for Colab training / export)."""

    def __init__(self, model_name: str = "albert/albert-base-v2") -> None:
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.pad_token_id = int(self._tok.pad_token_id or 0)
        self.cls_token_id = int(self._tok.cls_token_id or 2)
        self.sep_token_id = int(self._tok.sep_token_id or 3)

    def encode_piece(self, piece: str) -> list[int]:
        ids = self._tok.encode(piece, add_special_tokens=False)
        return [int(i) for i in ids] if ids else [int(self._tok.unk_token_id or 1)]

    def save_fast_json(self, out_path: str | Path) -> Path:
        """Save standalone ``tokenizer.json`` for zero-PyTorch ONNX runtime."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self._tok.backend_tokenizer.save(str(out))
        return out


@dataclass(frozen=True)
class V2FrontendOutput:
    """Complete front-end payload linking stress-marked phonemes to ALBERT subwords."""

    normalized_text: str
    phoneme_ids: list[int]          # [T_ph] blank-interleaved with <bos>/<eos>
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


def text_to_v2_inputs(
    text: str,
    *,
    tokenizer: SubwordTokenizer | None = None,
    normalize: bool = True,
    strict_tags: bool = False,
    intersperse_blank: bool = True,
    strip_pause_tags: bool = False,
) -> V2FrontendOutput:
    """Convert raw Indian-English text into stress-marked blank-interleaved V2 inputs.

    Produces exact ``ph_to_albert_idx`` mapping each phoneme (and its adjacent blank)
    proportionally across its surface word's ALBERT subword indices so ONNX uses a
    single static-safe ``Gather`` op with zero loops.
    """
    tok = tokenizer if tokenizer is not None else FallbackHashTokenizer()
    processed = normalize_text(text, strict_tags=strict_tags) if normalize else text
    if strip_pause_tags:
        processed = re.sub(r"\[(?:short_pause|pause)\]", " ", processed)
        processed = re.sub(r"\s+", " ", processed).strip()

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

    albert_ids: list[int] = [int(tok.cls_token_id)]
    raw_tokens: list[str] = []
    raw_stresses: list[int] = []
    raw_wbs: list[int] = []
    raw_albert_idx: list[int] = []

    for idx, (kind, val) in enumerate(scanned):
        if kind in ("punct", "ellipsis"):
            sub_ids = tok.encode_piece(val)
            start_sub = len(albert_ids)
            albert_ids.extend(sub_ids)
            raw_tokens.append(val)
            raw_stresses.append(STRESS_NONE)
            raw_wbs.append(WB_NONE)
            raw_albert_idx.append(start_sub)
        elif kind == "tag":
            # Map casual tag semantically to a neutral punctuation/word cue in ALBERT
            cue = "," if val in ("[short_pause]", "[pause]") else "!"
            sub_ids = tok.encode_piece(cue)
            start_sub = len(albert_ids)
            albert_ids.extend(sub_ids)
            raw_tokens.append(val)
            raw_stresses.append(STRESS_NONE)
            raw_wbs.append(WB_NONE)
            raw_albert_idx.append(start_sub)
        else:
            if _is_letter_name_a(scanned, idx):
                phones, stresses = ("eɪ",), (STRESS_PRIMARY,)
            else:
                phones, stresses = word_to_ipa_and_stress(val)
            if not phones:
                continue
            sub_ids = tok.encode_piece(val)
            start_sub = len(albert_ids)
            albert_ids.extend(sub_ids)
            n_sub = len(sub_ids)
            n_ph = len(phones)
            wbs = _word_boundary_seq(n_ph)
            for p_i, (ph, st, wb) in enumerate(zip(phones, stresses, wbs)):
                # Proportional subword-to-phoneme mapping (every syllable gets its exact subword)
                sub_offset = min((p_i * n_sub) // max(n_ph, 1), n_sub - 1)
                raw_tokens.append(ph)
                raw_stresses.append(st)
                raw_wbs.append(wb)
                raw_albert_idx.append(start_sub + sub_offset)

    sep_idx = len(albert_ids)
    albert_ids.append(int(tok.sep_token_id))
    albert_mask = [1] * len(albert_ids)

    # Assemble final sequence with <bos>, optional <blank> interleaving, and <eos>
    out_tokens: list[str] = [BOS_TOKEN]
    out_stresses: list[int] = [STRESS_NONE]
    out_wbs: list[int] = [WB_NONE]
    out_aidx: list[int] = [0]  # [CLS]

    if intersperse_blank:
        out_tokens.append(BLANK_TOKEN)
        out_stresses.append(STRESS_NONE)
        out_wbs.append(WB_NONE)
        out_aidx.append(raw_albert_idx[0] if raw_albert_idx else 0)

    for tok_str, st, wb, aidx in zip(raw_tokens, raw_stresses, raw_wbs, raw_albert_idx):
        out_tokens.append(tok_str)
        out_stresses.append(st)
        out_wbs.append(wb)
        out_aidx.append(aidx)
        if intersperse_blank:
            out_tokens.append(BLANK_TOKEN)
            out_stresses.append(STRESS_NONE)
            out_wbs.append(WB_NONE)
            out_aidx.append(aidx)

    out_tokens.append(EOS_TOKEN)
    out_stresses.append(STRESS_NONE)
    out_wbs.append(WB_NONE)
    out_aidx.append(sep_idx)

    out_ids = [TOKEN_TO_ID_V2[t] for t in out_tokens]
    return V2FrontendOutput(
        normalized_text=processed,
        phoneme_ids=out_ids,
        stress_ids=out_stresses,
        word_boundary_ids=out_wbs,
        albert_input_ids=albert_ids,
        albert_attention_mask=albert_mask,
        ph_to_albert_idx=out_aidx,
        tokens=out_tokens,
    )
