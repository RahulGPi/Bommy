"""Indian English grapheme-to-phoneme (G2P) frontend with heteronym disambiguation.

Provides lexical stress preservation, context-aware heteronym resolution,
custom lexicon lookup, and SentencePiece subword-to-phoneme alignment.
"""

from __future__ import annotations

import re
from typing import Sequence

from runtime.text_norm.g2p import (
    PHONEME_TOKENS,
    PRONUNCIATION_LEXICON,
    _CONTRACTIONS,
    _SCAN_RE,
    _append_possessive_s,
    _get_cmudict,
    _is_letter_name_a,
    fallback_word_to_ipa,
    lookup_case_sensitive_override,
)
from runtime.text_norm.normalizer import normalize as normalize_text
from runtime.phonemes import (
    BLANK_ID,
    BLANK_TOKEN,
    BOS_ID,
    BOS_TOKEN,
    EOS_ID,
    EOS_TOKEN,
    ID_TO_TOKEN,
    NUM_STRESS_LEVELS,
    NUM_WB_TYPES,
    PAD_ID,
    PAD_TOKEN,
    SPACE_ID,
    SPACE_TOKEN,
    STRESS_NONE,
    STRESS_PRIMARY,
    STRESS_SECONDARY,
    STRESS_UNSTRESSED,
    TOKEN_TO_ID,
    VOCAB,
    VOCAB_SIZE,
    VOWEL_IPA,
    WB_END,
    WB_INTERIOR,
    WB_NONE,
    WB_SINGLE,
    WB_START,
    AlbertFastTokenizer,
    FallbackHashTokenizer,
    SubwordTokenizer,
    FrontendInputs,
    _HEAVY_VOWELS,
    _arpabet_seq_to_ipa_and_stress,
    _word_boundary_seq,
)

__all__ = [
    "BLANK_ID",
    "BLANK_TOKEN",
    "BOS_ID",
    "BOS_TOKEN",
    "EOS_ID",
    "EOS_TOKEN",
    "ID_TO_TOKEN",
    "NUM_STRESS_LEVELS",
    "NUM_WB_TYPES",
    "PAD_ID",
    "PAD_TOKEN",
    "SPACE_ID",
    "SPACE_TOKEN",
    "STRESS_NONE",
    "STRESS_PRIMARY",
    "STRESS_SECONDARY",
    "STRESS_UNSTRESSED",
    "TOKEN_TO_ID",
    "VOCAB",
    "VOCAB_SIZE",
    "VOWEL_IPA",
    "WB_END",
    "WB_INTERIOR",
    "WB_NONE",
    "WB_SINGLE",
    "WB_START",
    "AlbertFastTokenizer",
    "FallbackHashTokenizer",
    "SubwordTokenizer",
    "FrontendInputs",
    "resolve_heteronym",
    "word_to_ipa_and_stress",
    "encode_text",
]


_LIVE_PREV_BROADCAST: frozenset[str] = frozenset(
    {"go", "went", "is", "are", "watch", "stream", "youtube", "yt", "insta", "twitch", "now"}
)
_LIVE_NEXT_BROADCAST: frozenset[str] = frozenset(
    {
        "stream", "video", "show", "concert", "match", "game", "event", "session", "chat",
        "call", "class", "demo", "feed", "tv", "channel", "broadcast", "coverage", "update",
        "updates", "score", "scores", "music", "performance", "wire", "audience", "action",
        "now", "from", "band", "cricket", "news", "webinar", "podcast", "location",
        "tracking", "map", "support", "agent",
    }
)
_LIVE_VERB_PREV_FOR_ON: frozenset[str] = frozenset(
    {"i", "we", "you", "they", "to", "don't", "did", "do", "can", "could", "will", "would", "should"}
)


def resolve_heteronym(
    word: str,
    prev_word: str = "",
    next_word: str = "",
) -> tuple[tuple[str, ...], tuple[int, ...]] | None:
    """Resolve context-dependent heteronyms and true-stress CMUdict defaults."""
    w = word.lower().strip("'")
    p = prev_word.lower().strip("'")
    n = next_word.lower().strip("'")

    if w == "live":
        if (
            p in _LIVE_PREV_BROADCAST
            or n in _LIVE_NEXT_BROADCAST
            or (n == "on" and p not in _LIVE_VERB_PREV_FOR_ON)
        ):
            return ("l", "aɪ", "v"), (0, 3, 0)
        return ("l", "ɪ", "v"), (0, 3, 0)

    if w == "read":
        if p in {"have", "has", "had", "just", "already", "was", "were", "been", "being", "never", "ever", "recently"} or n in {"yesterday", "earlier", "before"}:
            return ("ɹ", "ɛ", "d"), (0, 3, 0)
        return ("ɹ", "i", "d"), (0, 3, 0)

    if w == "lead":
        if n in {"pipe", "pipes", "paint", "poisoning", "pencil", "pencils", "acid", "battery", "batteries", "weight", "weights", "free", "content", "levels", "solder"}:
            return ("l", "ɛ", "d"), (0, 3, 0)
        return ("l", "i", "d"), (0, 3, 0)

    if w == "wind":
        if n in {"up", "down", "around", "through", "back"}:
            return ("w", "aɪ", "n", "d"), (0, 3, 0, 0)
        return ("w", "ɪ", "n", "d"), (0, 3, 0, 0)

    if w == "use":
        if p in {
            "the", "a", "an", "no", "any", "good", "great", "daily", "personal", "common",
            "heavy", "fair", "full", "of", "in", "for", "make", "makes", "made", "making",
            "its", "their", "our", "your", "my", "what's", "single", "multi", "public",
            "private", "commercial",
        }:
            return ("j", "u", "s"), (0, 3, 0)
        return ("j", "u", "z"), (0, 3, 0)

    if w == "close":
        adj_prev = {
            "very", "so", "too", "pretty", "quite", "really", "super", "how", "is", "are",
            "was", "were", "be", "get", "getting", "got", "stay", "feel", "a", "my", "our",
            "his", "her", "their",
        }
        verb_next = {
            "the", "this", "that", "it", "them", "your", "my", "our", "his", "her", "their",
            "all", "down", "up", "out", "off", "everything", "both",
        }
        verb_prev = {"to", "please", "pls", "let's", "don't", "didn't", "won't"}
        if p not in adj_prev and (n in verb_next or p in verb_prev):
            return ("k", "l", "oʊ", "z"), (0, 0, 3, 0)
        return ("k", "l", "oʊ", "s"), (0, 0, 3, 0)

    if w == "wound":
        if n in {"up", "down", "around"}:
            return ("w", "aʊ", "n", "d"), (0, 3, 0, 0)
        return ("w", "u", "n", "d"), (0, 3, 0, 0)

    if w == "record":
        noun_prev = {
            "a", "the", "new", "world", "track", "my", "his", "her", "our", "your", "their",
            "medical", "criminal", "off", "on", "for", "break", "broke", "broken", "set",
            "hold", "holds", "holding", "official", "personal", "high", "low", "good", "bad",
            "clean", "guinness",
        }
        noun_next = {
            "high", "low", "time", "breaking", "holder", "label", "player", "store", "book",
            "keeping", "number",
        }
        if p in noun_prev or n in noun_next:
            return ("ɹ", "ɛ", "k", "ɝ", "d"), (0, 3, 0, 1, 0)
        return ("ɹ", "ɪ", "k", "ɔ", "ɹ", "d"), (0, 1, 0, 3, 0, 0)

    if w == "present":
        verb_prev = {
            "to", "will", "would", "can", "could", "should", "let's", "i", "we", "you",
            "they", "going", "gonna", "please",
        }
        verb_next = {
            "the", "a", "an", "this", "that", "our", "my", "your", "it", "them", "you",
            "him", "her", "his",
        }
        if p in verb_prev and n in verb_next:
            return ("p", "ɹ", "ɪ", "z", "ɛ", "n", "t"), (0, 0, 1, 0, 3, 0, 0)
        return ("p", "ɹ", "ɛ", "z", "ʌ", "n", "t"), (0, 0, 3, 0, 1, 0, 0)

    if w == "resume":
        cv_prev = {
            "my", "your", "his", "her", "our", "their", "a", "the", "updated", "new", "old",
            "send", "sent", "upload", "uploaded", "review", "check", "attach", "attached",
            "share", "shared", "submit", "submitted",
        }
        if p in cv_prev:
            return ("ɹ", "ɛ", "z", "ʌ", "m", "eɪ"), (0, 3, 0, 1, 0, 2)
        return ("ɹ", "ɪ", "z", "u", "m"), (0, 1, 0, 3, 0)

    if w == "tear":
        if p in {"to", "don't", "will", "would", "can", "could", "might", "gonna"} or n in {
            "it", "up", "down", "off", "out", "apart", "through", "open", "the", "this", "that",
        }:
            return ("t", "ɛ", "ɹ"), (0, 3, 0)
        return ("t", "ɪ", "ɹ"), (0, 3, 0)

    if w == "bow":
        if n in {"tie", "and", "arrow", "arrows", "string"} or p in {"violin", "cello", "hair", "red", "ribbon"}:
            return ("b", "oʊ"), (0, 3)
        return ("b", "aʊ"), (0, 3)

    if w == "invalid":
        return ("ɪ", "n", "v", "æ", "l", "ɪ", "d"), (2, 0, 0, 3, 0, 1, 0)
    if w == "hello":
        return ("h", "ɛ", "l", "oʊ"), (0, 1, 0, 3)
    if w == "status":
        return ("s", "t", "eɪ", "t", "ʌ", "s"), (0, 0, 3, 0, 1, 0)
    if w == "bass":
        if n in {"fish", "fishing", "lake", "river", "sea"}:
            return ("b", "æ", "s"), (0, 3, 0)
        return ("b", "eɪ", "s"), (0, 3, 0)

    return None


def _assign_heuristic_stress(phones: Sequence[str]) -> tuple[int, ...]:
    """Assign primary/unstressed stress IDs to vowels lacking CMUdict stress."""
    vowel_indices = [idx for idx, ph in enumerate(phones) if ph in VOWEL_IPA]
    stress = [STRESS_NONE] * len(phones)
    if not vowel_indices:
        return tuple(stress)
    if len(vowel_indices) == 1:
        stress[vowel_indices[0]] = STRESS_PRIMARY
        return tuple(stress)

    for v_idx in vowel_indices:
        stress[v_idx] = STRESS_UNSTRESSED

    primary_idx = vowel_indices[0]
    for v_idx in reversed(vowel_indices[:-1]):
        if phones[v_idx] in _HEAVY_VOWELS:
            primary_idx = v_idx
            break
    else:
        # Light+heavy disyllables (e.g. kapoor, achha, arre, abey) stress final heavy vowel
        if phones[vowel_indices[-1]] in _HEAVY_VOWELS and len(vowel_indices) == 2:
            primary_idx = vowel_indices[-1]
    stress[primary_idx] = STRESS_PRIMARY
    return tuple(stress)


def word_to_ipa_and_stress(word: str) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Convert a single word into parallel ``(ipa_phones, stress_ids)`` with lexical stress."""
    # 0. Strictly case-sensitive word-read acronyms & mixed-case names (e.g. PAN, PIN, ISRO, RuPay)
    cs = lookup_case_sensitive_override(word)
    if cs is not None:
        return cs, _assign_heuristic_stress(cs)

    key = word.lower().strip("'")
    if not key:
        return (), ()

    if key in PRONUNCIATION_LEXICON:
        ph = PRONUNCIATION_LEXICON[key]
        return ph, _assign_heuristic_stress(ph)

    if key == "dr's":
        base_ph, base_st = word_to_ipa_and_stress("doctor")
        full_ph = _append_possessive_s(base_ph)
        extra = full_ph[len(base_ph) :]
        extra_st = tuple(STRESS_UNSTRESSED if p in VOWEL_IPA else STRESS_NONE for p in extra)
        return full_ph, base_st + extra_st

    if key.endswith("'s") and len(key) > 2:
        stem = key[:-2]
        if stem in PRONUNCIATION_LEXICON:
            base_ph = PRONUNCIATION_LEXICON[stem]
            base_st = _assign_heuristic_stress(base_ph)
            full_ph = _append_possessive_s(base_ph)
            extra = full_ph[len(base_ph) :]
            extra_st = tuple(STRESS_UNSTRESSED if p in VOWEL_IPA else STRESS_NONE for p in extra)
            return full_ph, base_st + extra_st

    cmu = _get_cmudict()
    if key in cmu and cmu[key]:
        return _arpabet_seq_to_ipa_and_stress(cmu[key][0])

    if key in _CONTRACTIONS:
        ph = _CONTRACTIONS[key]
        return ph, _assign_heuristic_stress(ph)

    if key.endswith("'s") and len(key) > 2:
        stem = key[:-2]
        stem_ph, stem_st = word_to_ipa_and_stress(stem)
        if stem_ph:
            full_ph = _append_possessive_s(stem_ph)
            extra = full_ph[len(stem_ph) :]
            extra_st = tuple(STRESS_UNSTRESSED if p in VOWEL_IPA else STRESS_NONE for p in extra)
            return full_ph, stem_st + extra_st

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

    ph = fallback_word_to_ipa(key)
    return ph, _assign_heuristic_stress(ph)


# Syllable-paced ALBERT-aligned prosodic word plans for Priority 0 fixes and
# long multi-syllable Indian cities/names (every phoneme validated in PHONEME_TOKENS).
_ProsodicSyllable = tuple[str, tuple[str, ...], tuple[int, ...], tuple[int, ...]]
_PROSODIC_WORD_PLANS: dict[str, tuple[_ProsodicSyllable, ...]] = {
    "otp": (
        ("oh", ("oʊ",), (STRESS_PRIMARY,), (WB_START,)),
        ("tee", ("t", "i"), (STRESS_NONE, STRESS_SECONDARY), (WB_START, WB_END)),
        ("pee", ("p", "i"), (STRESS_NONE, STRESS_PRIMARY), (WB_START, WB_END)),
    ),
    "pune": (
        ("poo", ("p", "u"), (STRESS_NONE, STRESS_PRIMARY), (WB_START, WB_END)),
        ("nay", ("n", "eɪ"), (STRESS_NONE, STRESS_SECONDARY), (WB_START, WB_END)),
    ),
    "kochi": (
        ("co", ("k", "oʊ"), (STRESS_NONE, STRESS_PRIMARY), (WB_START, WB_END)),
        ("chi", ("tʃ", "i"), (STRESS_NONE, STRESS_SECONDARY), (WB_START, WB_END)),
    ),
    "gayathri": (
        ("gaa", ("ɡ", "ɑ"), (STRESS_NONE, STRESS_PRIMARY), (WB_START, WB_END)),
        ("ya", ("j", "ʌ"), (STRESS_NONE, STRESS_UNSTRESSED), (WB_START, WB_END)),
        ("tree", ("t", "ɹ", "i"), (STRESS_NONE, STRESS_NONE, STRESS_SECONDARY), (WB_START, WB_INTERIOR, WB_END)),
    ),
    "gayatri": (
        ("gaa", ("ɡ", "ɑ"), (STRESS_NONE, STRESS_PRIMARY), (WB_START, WB_END)),
        ("ya", ("j", "ʌ"), (STRESS_NONE, STRESS_UNSTRESSED), (WB_START, WB_END)),
        ("tree", ("t", "ɹ", "i"), (STRESS_NONE, STRESS_NONE, STRESS_SECONDARY), (WB_START, WB_INTERIOR, WB_END)),
    ),
    "thiruvananthapuram": (
        ("thiru", ("t", "ɪ", "ɹ", "u"), (STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE, STRESS_SECONDARY), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_END)),
        ("vanantha", ("v", "ʌ", "n", "ʌ", "n", "t", "ɑ"), (STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE, STRESS_NONE, STRESS_PRIMARY), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_END)),
        ("puram", ("p", "ʊ", "ɹ", "ʌ", "m"), (STRESS_NONE, STRESS_SECONDARY, STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_END)),
    ),
    "subrahmanyam": (
        ("sub", ("s", "ʊ", "b"), (STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE), (WB_START, WB_INTERIOR, WB_END)),
        ("rah", ("ɹ", "ʌ"), (STRESS_NONE, STRESS_UNSTRESSED), (WB_START, WB_END)),
        ("manyam", ("m", "ʌ", "n", "j", "ʌ", "m"), (STRESS_NONE, STRESS_PRIMARY, STRESS_NONE, STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_END)),
    ),
    "venkateswaran": (
        ("venka", ("v", "ɛ", "ŋ", "k", "ʌ"), (STRESS_NONE, STRESS_SECONDARY, STRESS_NONE, STRESS_NONE, STRESS_UNSTRESSED), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_END)),
        ("tesh", ("t", "eɪ", "ʃ"), (STRESS_NONE, STRESS_PRIMARY, STRESS_NONE), (WB_START, WB_INTERIOR, WB_END)),
        ("waran", ("w", "ʌ", "ɹ", "ʌ", "n"), (STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_END)),
    ),
    "balasubramanian": (
        ("bala", ("b", "ɑ", "l", "ʌ"), (STRESS_NONE, STRESS_SECONDARY, STRESS_NONE, STRESS_UNSTRESSED), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_END)),
        ("subra", ("s", "ʊ", "b", "ɹ", "ʌ"), (STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE, STRESS_NONE, STRESS_UNSTRESSED), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_END)),
        ("manian", ("m", "ʌ", "n", "j", "ʌ", "n"), (STRESS_NONE, STRESS_PRIMARY, STRESS_NONE, STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_END)),
    ),
    "chhatrapati": (
        ("chatra", ("tʃ", "ʌ", "t", "ɹ", "ʌ"), (STRESS_NONE, STRESS_PRIMARY, STRESS_NONE, STRESS_NONE, STRESS_UNSTRESSED), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_END)),
        ("pati", ("p", "ʌ", "t", "i"), (STRESS_NONE, STRESS_SECONDARY, STRESS_NONE, STRESS_UNSTRESSED), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_END)),
    ),
    "sambhajinagar": (
        ("sambha", ("s", "ʌ", "m", "b", "ɑ"), (STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE, STRESS_NONE, STRESS_PRIMARY), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_END)),
        ("ji", ("dʒ", "i"), (STRESS_NONE, STRESS_UNSTRESSED), (WB_START, WB_END)),
        ("nagar", ("n", "ʌ", "ɡ", "ʌ", "ɹ"), (STRESS_NONE, STRESS_SECONDARY, STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_END)),
    ),
    "tiruchirappalli": (
        ("tiru", ("t", "ɪ", "ɹ", "u"), (STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE, STRESS_SECONDARY), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_END)),
        ("chira", ("tʃ", "ɪ", "ɹ", "ɑ"), (STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE, STRESS_PRIMARY), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_END)),
        ("palli", ("p", "ʌ", "l", "i"), (STRESS_NONE, STRESS_SECONDARY, STRESS_NONE, STRESS_UNSTRESSED), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_END)),
    ),
    "udhagamandalam": (
        ("udha", ("ʊ", "d", "ʌ"), (STRESS_UNSTRESSED, STRESS_NONE, STRESS_UNSTRESSED), (WB_START, WB_INTERIOR, WB_END)),
        ("ga", ("ɡ", "ʌ"), (STRESS_NONE, STRESS_UNSTRESSED), (WB_START, WB_END)),
        ("mandalam", ("m", "ʌ", "n", "d", "ʌ", "l", "ʌ", "m"), (STRESS_NONE, STRESS_PRIMARY, STRESS_NONE, STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE, STRESS_UNSTRESSED, STRESS_NONE), (WB_START, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_INTERIOR, WB_END)),
    ),
}

_CASE_SENSITIVE_PROSODIC_PLANS: dict[str, tuple[_ProsodicSyllable, ...]] = {
    "ISRO": (
        ("is", ("ɪ", "s"), (STRESS_PRIMARY, STRESS_NONE), (WB_START, WB_END)),
        ("ro", ("ɹ", "oʊ"), (STRESS_NONE, STRESS_UNSTRESSED), (WB_START, WB_END)),
    ),
}

for _plan_map in (_PROSODIC_WORD_PLANS, _CASE_SENSITIVE_PROSODIC_PLANS):
    for _pw, _syls in _plan_map.items():
        for _alb_cue, _phs, _sts, _wbs in _syls:
            assert len(_phs) == len(_sts) == len(_wbs) and len(_phs) > 0
            _bad_p = [p for p in _phs if p not in PHONEME_TOKENS]
            if _bad_p:
                raise ValueError(f"Prosodic plan {_pw!r} has invalid phoneme(s): {_bad_p}")


def _emit_prosodic_plan(
    syllables: Sequence[_ProsodicSyllable],
    *,
    is_possessive: bool,
    tok: SubwordTokenizer,
    sp_space_id: int | None,
    albert_ids: list[int],
    raw_tokens: list[str],
    raw_stresses: list[int],
    raw_wbs: list[int],
    raw_albert_idx: list[int],
) -> None:
    last_idx = len(syllables) - 1
    for s_i, (alb_w, syl_ph, syl_st, syl_wb) in enumerate(syllables):
        if is_possessive and s_i == last_idx:
            alb_w = f"{alb_w}'s"
            full_ph = _append_possessive_s(syl_ph)
            extra = full_ph[len(syl_ph) :]
            syl_ph = full_ph
            syl_st = syl_st + tuple(STRESS_UNSTRESSED if p in VOWEL_IPA else STRESS_NONE for p in extra)
            syl_wb = _word_boundary_seq(len(syl_ph))
        sub_ids = list(tok.encode_piece(alb_w))
        start_sub = len(albert_ids)
        albert_ids.extend(sub_ids)
        content_offsets = [k for k, sid in enumerate(sub_ids) if sp_space_id is None or sid != sp_space_id]
        if not content_offsets:
            content_offsets = [0]
        n_sub = len(content_offsets)
        n_ph = len(syl_ph)
        for p_i, (ph, st, wb) in enumerate(zip(syl_ph, syl_st, syl_wb)):
            c_idx = min((p_i * n_sub) // max(n_ph, 1), n_sub - 1)
            raw_tokens.append(ph)
            raw_stresses.append(st)
            raw_wbs.append(wb)
            raw_albert_idx.append(start_sub + content_offsets[c_idx])


def _detect_sp_space_id(tok: SubwordTokenizer) -> int | None:
    """Detect standalone SentencePiece `'▁'` prefix token ID (e.g. 13 in ALBERT-base-v2)."""
    cached = getattr(tok, "_sp_space_id_cached", False)
    if cached:
        return getattr(tok, "_sp_space_id", None)
    c_ids = tok.encode_piece(",")
    p_ids = tok.encode_piece(".")
    sp_id: int | None = None
    if len(c_ids) >= 2 and len(p_ids) >= 2 and c_ids[0] == p_ids[0]:
        sp_id = int(c_ids[0])
    try:
        setattr(tok, "_sp_space_id", sp_id)
        setattr(tok, "_sp_space_id_cached", True)
    except Exception:
        pass
    return sp_id


def encode_text(
    text: str,
    *,
    tokenizer: SubwordTokenizer | None = None,
    normalize: bool = True,
    strict_tags: bool = False,
    intersperse_blank: bool = False,
    strip_pause_tags: bool = False,
) -> FrontendInputs:
    """Convert raw Indian-English text into stress-marked phoneme IDs and ALBERT subword alignment indices."""
    tok = tokenizer if tokenizer is not None else FallbackHashTokenizer()
    sp_space_id = _detect_sp_space_id(tok)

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

    idx = 0
    n_scanned = len(scanned)
    while idx < n_scanned:
        kind, val = scanned[idx]
        if kind in ("punct", "ellipsis"):
            # ALBERT vocab lacks Unicode em-dash '—' (maps to <unk>); feed ',' for pause semantics
            alb_piece = "," if val == "—" else val
            sub_ids = list(tok.encode_piece(alb_piece))
            if sp_space_id is not None and len(sub_ids) > 1 and sub_ids[0] == sp_space_id:
                sub_ids = sub_ids[1:]
            start_sub = len(albert_ids)
            albert_ids.extend(sub_ids)
            raw_tokens.append(val)
            raw_stresses.append(STRESS_NONE)
            raw_wbs.append(WB_NONE)
            raw_albert_idx.append(start_sub)
            idx += 1
        elif kind == "tag":
            cue = "," if val in ("[short_pause]", "[pause]") else "!"
            sub_ids = list(tok.encode_piece(cue))
            if sp_space_id is not None and len(sub_ids) > 1 and sub_ids[0] == sp_space_id:
                sub_ids = sub_ids[1:]
            start_sub = len(albert_ids)
            albert_ids.extend(sub_ids)
            raw_tokens.append(val)
            raw_stresses.append(STRESS_NONE)
            raw_wbs.append(WB_NONE)
            raw_albert_idx.append(start_sub)
            idx += 1
        else:
            norm_word = val.lower().strip("'")
            if norm_word in ("bommy", "bommy's"):
                # Use word-initial bilabial onset and secondary stress for consistent pronunciation.
                is_poss = norm_word.endswith("'s")
                syllables: tuple[tuple[str, tuple[str, ...], tuple[int, ...], tuple[int, ...]], ...] = (
                    ("bah", ("b", "ɑ"), (STRESS_NONE, STRESS_PRIMARY), (WB_START, WB_END)),
                    (
                        "me's" if is_poss else "me",
                        ("m", "i", "z") if is_poss else ("m", "i"),
                        (STRESS_NONE, STRESS_SECONDARY, STRESS_NONE) if is_poss else (STRESS_NONE, STRESS_SECONDARY),
                        (WB_START, WB_INTERIOR, WB_END) if is_poss else (WB_START, WB_END),
                    ),
                )
                for alb_w, syl_ph, syl_st, syl_wb in syllables:
                    sub_ids = list(tok.encode_piece(alb_w))
                    start_sub = len(albert_ids)
                    albert_ids.extend(sub_ids)
                    content_offsets = [
                        k for k, sid in enumerate(sub_ids) if sp_space_id is None or sid != sp_space_id
                    ]
                    if not content_offsets:
                        content_offsets = [0]
                    n_sub = len(content_offsets)
                    n_ph = len(syl_ph)
                    for p_i, (ph, st, wb) in enumerate(zip(syl_ph, syl_st, syl_wb)):
                        c_idx = min((p_i * n_sub) // max(n_ph, 1), n_sub - 1)
                        raw_tokens.append(ph)
                        raw_stresses.append(st)
                        raw_wbs.append(wb)
                        raw_albert_idx.append(start_sub + content_offsets[c_idx])
                idx += 1
                continue

            # Expanded uppercase initialism sequence: "O T P" / "O T P's"
            if (
                idx + 2 < n_scanned
                and scanned[idx][0] == "word"
                and scanned[idx][1] == "O"
                and scanned[idx + 1] == ("word", "T")
                and scanned[idx + 2][0] == "word"
                and scanned[idx + 2][1] in ("P", "P's")
            ):
                _emit_prosodic_plan(
                    _PROSODIC_WORD_PLANS["otp"],
                    is_possessive=(scanned[idx + 2][1] == "P's"),
                    tok=tok,
                    sp_space_id=sp_space_id,
                    albert_ids=albert_ids,
                    raw_tokens=raw_tokens,
                    raw_stresses=raw_stresses,
                    raw_wbs=raw_wbs,
                    raw_albert_idx=raw_albert_idx,
                )
                idx += 3
                continue

            raw_stripped = val.strip("'")
            cs_stem = raw_stripped[:-2] if raw_stripped.endswith("'s") and len(raw_stripped) > 2 else raw_stripped
            if cs_stem in _CASE_SENSITIVE_PROSODIC_PLANS:
                _emit_prosodic_plan(
                    _CASE_SENSITIVE_PROSODIC_PLANS[cs_stem],
                    is_possessive=raw_stripped.endswith("'s") and len(raw_stripped) > 2,
                    tok=tok,
                    sp_space_id=sp_space_id,
                    albert_ids=albert_ids,
                    raw_tokens=raw_tokens,
                    raw_stresses=raw_stresses,
                    raw_wbs=raw_wbs,
                    raw_albert_idx=raw_albert_idx,
                )
                idx += 1
                continue

            is_poss = norm_word.endswith("'s") and len(norm_word) > 2
            low_stem = norm_word[:-2] if is_poss else norm_word
            if low_stem in _PROSODIC_WORD_PLANS:
                _emit_prosodic_plan(
                    _PROSODIC_WORD_PLANS[low_stem],
                    is_possessive=is_poss,
                    tok=tok,
                    sp_space_id=sp_space_id,
                    albert_ids=albert_ids,
                    raw_tokens=raw_tokens,
                    raw_stresses=raw_stresses,
                    raw_wbs=raw_wbs,
                    raw_albert_idx=raw_albert_idx,
                )
                idx += 1
                continue

            if _is_letter_name_a(scanned, idx):
                if val.lower() == "a's":
                    phones, stresses = ("eɪ", "z"), (STRESS_PRIMARY, STRESS_NONE)
                else:
                    phones, stresses = ("eɪ",), (STRESS_PRIMARY,)
            else:
                prev_word = ""
                for j in range(idx - 1, -1, -1):
                    if scanned[j][0] in ("punct", "ellipsis", "tag"):
                        break
                    if scanned[j][0] == "word":
                        prev_word = scanned[j][1]
                        break
                next_word = ""
                for j in range(idx + 1, n_scanned):
                    if scanned[j][0] in ("punct", "ellipsis", "tag"):
                        break
                    if scanned[j][0] == "word":
                        next_word = scanned[j][1]
                        break
                ctx = resolve_heteronym(val, prev_word=prev_word, next_word=next_word)
                if ctx is not None:
                    phones, stresses = ctx
                else:
                    phones, stresses = word_to_ipa_and_stress(val)
            if not phones:
                idx += 1
                continue
            sub_ids = list(tok.encode_piece(val))
            start_sub = len(albert_ids)
            albert_ids.extend(sub_ids)
            # Align phonemes strictly to content subwords (skip standalone leading '▁' token!)
            content_offsets = [k for k, sid in enumerate(sub_ids) if sp_space_id is None or sid != sp_space_id]
            if not content_offsets:
                content_offsets = [0]
            n_sub = len(content_offsets)
            n_ph = len(phones)
            wbs = _word_boundary_seq(n_ph)
            for p_i, (ph, st, wb) in enumerate(zip(phones, stresses, wbs)):
                c_idx = min((p_i * n_sub) // max(n_ph, 1), n_sub - 1)
                raw_tokens.append(ph)
                raw_stresses.append(st)
                raw_wbs.append(wb)
                raw_albert_idx.append(start_sub + content_offsets[c_idx])
            idx += 1

    sep_idx = len(albert_ids)
    albert_ids.append(int(tok.sep_token_id))
    albert_mask = [1] * len(albert_ids)

    out_tokens: list[str] = [BOS_TOKEN]
    out_stresses: list[int] = [STRESS_NONE]
    out_wbs: list[int] = [WB_NONE]
    out_aidx: list[int] = [0]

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

    out_ids = [TOKEN_TO_ID[t] for t in out_tokens]
    return FrontendInputs(
        normalized_text=processed,
        phoneme_ids=out_ids,
        stress_ids=out_stresses,
        word_boundary_ids=out_wbs,
        albert_input_ids=albert_ids,
        albert_attention_mask=albert_mask,
        ph_to_albert_idx=out_aidx,
        tokens=out_tokens,
    )
