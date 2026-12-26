"""V3 Stress-Preserving G2P & Clean ALBERT word2ph Alignment (Leaves ``src/tts_v2/`` Untouched).

Fixes the 3 audit defects discovered in V2's frontend while keeping ``src/tts_v2/`` frozen:
  1. **P0-1 (ALBERT `'▁'` & em-dash `<unk>` alignment):** Strips leading bare SentencePiece
     space tokens (`id=13` `'▁'`) on punctuation/tags (mapping `'—'` -> `','` for ALBERT so
     it never emits `<unk>`), and maps word phonemes proportionally across *content* subwords
     only (never pointing phonemes of `'▁'`-split words like ``Arre``/``Achha``/``Priya's``/
     ``T`` onto bare `'▁'`).
  2. **P1-1 (`Dr's` lookup):** Mirrors ``src/text_norm/g2p.py`` so direct `normalize=False`
     calls on `"Dr's"` produce ``doctor's`` instead of CMUdict `"dr"` -> `"drives"`.
  3. **P1-5 (Heuristic stress no-op):** Fixes light+heavy disyllables (`kapoor`, `achha`,
     `arre`, `abey`) so primary stress lands on the final heavy vowel (`vowel_indices[-1]`).
"""

from __future__ import annotations

import re
from typing import Sequence

from runtime.text_norm.g2p import (
    INDIAN_OVERRIDES,
    _CONTRACTIONS,
    _SCAN_RE,
    _append_possessive_s,
    _get_cmudict,
    _is_letter_name_a,
    fallback_word_to_ipa,
)
from runtime.text_norm.normalizer import normalize as normalize_text
from runtime.g2p_v2 import (
    BLANK_ID_V2,
    BLANK_TOKEN,
    BOS_ID_V2,
    BOS_TOKEN,
    EOS_ID_V2,
    EOS_TOKEN,
    ID_TO_TOKEN_V2,
    NUM_STRESS_LEVELS,
    NUM_WB_TYPES,
    PAD_ID_V2,
    PAD_TOKEN,
    SPACE_ID_V2,
    SPACE_TOKEN,
    STRESS_NONE,
    STRESS_PRIMARY,
    STRESS_SECONDARY,
    STRESS_UNSTRESSED,
    TOKEN_TO_ID_V2,
    VOCAB_V2,
    VOCAB_V2_SIZE,
    VOWEL_IPA,
    WB_END,
    WB_INTERIOR,
    WB_NONE,
    WB_SINGLE,
    WB_START,
    AlbertFastTokenizer,
    AlbertTransformersTokenizer,
    FallbackHashTokenizer,
    SubwordTokenizer,
    V2FrontendOutput,
    _HEAVY_VOWELS,
    _arpabet_seq_to_ipa_and_stress,
    _word_boundary_seq,
)

__all__ = [
    "BLANK_ID_V2",
    "BLANK_TOKEN",
    "BOS_ID_V2",
    "BOS_TOKEN",
    "EOS_ID_V2",
    "EOS_TOKEN",
    "ID_TO_TOKEN_V2",
    "NUM_STRESS_LEVELS",
    "NUM_WB_TYPES",
    "PAD_ID_V2",
    "PAD_TOKEN",
    "SPACE_ID_V2",
    "SPACE_TOKEN",
    "STRESS_NONE",
    "STRESS_PRIMARY",
    "STRESS_SECONDARY",
    "STRESS_UNSTRESSED",
    "TOKEN_TO_ID_V2",
    "VOCAB_V2",
    "VOCAB_V2_SIZE",
    "VOWEL_IPA",
    "WB_END",
    "WB_INTERIOR",
    "WB_NONE",
    "WB_SINGLE",
    "WB_START",
    "AlbertFastTokenizer",
    "AlbertTransformersTokenizer",
    "FallbackHashTokenizer",
    "SubwordTokenizer",
    "V2FrontendOutput",
    "resolve_context_pronunciation_v3",
    "word_to_ipa_and_stress_v3",
    "text_to_v3_inputs",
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


def resolve_context_pronunciation_v3(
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


def _assign_heuristic_stress_v3(phones: Sequence[str]) -> tuple[int, ...]:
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


def word_to_ipa_and_stress_v3(word: str) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Convert a single word into parallel ``(ipa_phones, stress_ids)`` with V3 fixes."""
    key = word.lower().strip("'")
    if not key:
        return (), ()

    if key in INDIAN_OVERRIDES:
        ph = INDIAN_OVERRIDES[key]
        return ph, _assign_heuristic_stress_v3(ph)

    if key == "dr's":
        base_ph, base_st = word_to_ipa_and_stress_v3("doctor")
        full_ph = _append_possessive_s(base_ph)
        extra = full_ph[len(base_ph) :]
        extra_st = tuple(STRESS_UNSTRESSED if p in VOWEL_IPA else STRESS_NONE for p in extra)
        return full_ph, base_st + extra_st

    if key.endswith("'s") and len(key) > 2:
        stem = key[:-2]
        if stem in INDIAN_OVERRIDES:
            base_ph = INDIAN_OVERRIDES[stem]
            base_st = _assign_heuristic_stress_v3(base_ph)
            full_ph = _append_possessive_s(base_ph)
            extra = full_ph[len(base_ph) :]
            extra_st = tuple(STRESS_UNSTRESSED if p in VOWEL_IPA else STRESS_NONE for p in extra)
            return full_ph, base_st + extra_st

    cmu = _get_cmudict()
    if key in cmu and cmu[key]:
        return _arpabet_seq_to_ipa_and_stress(cmu[key][0])

    if key in _CONTRACTIONS:
        ph = _CONTRACTIONS[key]
        return ph, _assign_heuristic_stress_v3(ph)

    if key.endswith("'s") and len(key) > 2:
        stem = key[:-2]
        stem_ph, stem_st = word_to_ipa_and_stress_v3(stem)
        if stem_ph:
            full_ph = _append_possessive_s(stem_ph)
            extra = full_ph[len(stem_ph) :]
            extra_st = tuple(STRESS_UNSTRESSED if p in VOWEL_IPA else STRESS_NONE for p in extra)
            return full_ph, stem_st + extra_st

    if key.endswith("s") and len(key) > 3 and not key.endswith("ss"):
        stem = key[:-1]
        if stem in INDIAN_OVERRIDES:
            base_ph = INDIAN_OVERRIDES[stem]
            base_st = _assign_heuristic_stress_v3(base_ph)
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
    return ph, _assign_heuristic_stress_v3(ph)


def _detect_sp_space_id(tok: SubwordTokenizer) -> int | None:
    """Detect standalone SentencePiece `'▁'` prefix token ID (e.g. 13 in ALBERT-base-v2)."""
    cached = getattr(tok, "_v3_sp_space_id_cached", False)
    if cached:
        return getattr(tok, "_v3_sp_space_id", None)
    c_ids = tok.encode_piece(",")
    p_ids = tok.encode_piece(".")
    sp_id: int | None = None
    if len(c_ids) >= 2 and len(p_ids) >= 2 and c_ids[0] == p_ids[0]:
        sp_id = int(c_ids[0])
    try:
        setattr(tok, "_v3_sp_space_id", sp_id)
        setattr(tok, "_v3_sp_space_id_cached", True)
    except Exception:
        pass
    return sp_id


def text_to_v3_inputs(
    text: str,
    *,
    tokenizer: SubwordTokenizer | None = None,
    normalize: bool = True,
    strict_tags: bool = False,
    intersperse_blank: bool = False,
    strip_pause_tags: bool = False,
) -> V2FrontendOutput:
    """Convert raw Indian-English text into V3 stress-marked phonemes & clean ALBERT word2ph."""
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

    for idx, (kind, val) in enumerate(scanned):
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
        else:
            norm_word = val.lower().strip("'")
            if norm_word in ("bommy", "bommy's"):
                # Split WB_START on /m/ + secondary stress on /i/ + "bah"/"me" ALBERT alignment
                # keeps /m/ bilabial so Bommy never drifts toward "Bonni".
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
                continue

            if _is_letter_name_a(scanned, idx):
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
                for j in range(idx + 1, len(scanned)):
                    if scanned[j][0] in ("punct", "ellipsis", "tag"):
                        break
                    if scanned[j][0] == "word":
                        next_word = scanned[j][1]
                        break
                ctx = resolve_context_pronunciation_v3(val, prev_word=prev_word, next_word=next_word)
                if ctx is not None:
                    phones, stresses = ctx
                else:
                    phones, stresses = word_to_ipa_and_stress_v3(val)
            if not phones:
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
