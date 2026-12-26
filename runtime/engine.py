"""Offline CPU ONNX Runtime inference engine for Bommy (no PyTorch or Transformers).

Pipeline (``onnxruntime + numpy + scipy + tokenizers``):
  text -> G2P frontend -> albert_encoder.onnx -> acoustic_encoder.onnx
  -> length regulation -> prosody_predictor.onnx
  -> Euler ODE with Classifier-Free Guidance over flow_decoder.onnx
  -> vocos_vocoder.onnx -> NumPy iSTFT (24 kHz mono PCM16)
"""

from __future__ import annotations

import json
import math
import re
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.io import wavfile

from runtime.text_norm.g2p import PRONUNCIATION_LEXICON, PUNCT_TOKENS_TUPLE, load_lexicon
from runtime.istft_np import istft_numpy
from runtime.g2p import (
    BOS_ID,
    EOS_ID,
    SPACE_ID,
    TOKEN_TO_ID,
    VOWEL_IPA,
    AlbertFastTokenizer,
    FallbackHashTokenizer,
    SubwordTokenizer,
    FrontendInputs,
    encode_text,
)

PAUSE_TOKEN_IDS: frozenset[int] = frozenset(
    {SPACE_ID, BOS_ID, EOS_ID}
    | {TOKEN_TO_ID[p] for p in PUNCT_TOKENS_TUPLE if p in TOKEN_TO_ID}
)
VOWEL_TOKEN_IDS: frozenset[int] = frozenset(
    TOKEN_TO_ID[v] for v in VOWEL_IPA if v in TOKEN_TO_ID
)
_EXPRESSIVE_TAG_RE = re.compile(r"\s*\[(?:laugh|chuckle|sigh|short_pause|pause)\]\s*", re.IGNORECASE)
_LEADING_GREETING_RE = re.compile(
    r"(^|[.!?]\s+)"
    r"((?:good\s+(?:morning|afternoon|evening)|"
    r"theek\s+hai|"
    r"arre\s+yaar|"
    r"hi\s+there|hey\s+there|hello\s+there|"
    r"hi|hey|hello|heya|yo|hola|namaste|bye|goodbye|"
    r"ok|okay|alright|arre|achha|haan|abey|hmm|wow|oops))"
    r"(?=\s+[A-Za-z0-9'])",
    re.IGNORECASE,
)
_TRAILING_PUNCT_RE = re.compile(r"(?:[.!?—]|\.{3})[\"'”’\)\]]*$")
_QUESTION_START_RE = re.compile(
    r"^(?:who|what|when|where|why|how|which|whose|whom|"
    r"is|are|am|was|were|did|does|can|could|will|would|shall|should|may|might|"
    r"do\s+(?:you|we|they|i|he|she|it)\b|"
    r"have\s+(?:you|we|they|i)\b|"
    r"has\s+(?:he|she|it|anyone|everyone|someone)\b)\b",
    re.IGNORECASE,
)


def _ensure_natural_punctuation(text: str) -> str:
    """Add light clause/end punctuation to unpunctuated text so word boundaries stay crisp."""
    out = re.sub(r"\s+", " ", text).strip()
    if not out:
        return out
    out = _LEADING_GREETING_RE.sub(r"\1\2,", out)
    if not _TRAILING_PUNCT_RE.search(out) and re.search(r"[A-Za-z0-9]", out[-1]):
        if out.endswith((",", ";", ":")):
            return out
        # Inspect the final clause (after the last sentence/comma break) for question form
        tail = re.split(r"[.!?,;—]\s*", out)[-1].strip()
        out += "?" if _QUESTION_START_RE.match(tail) else "."
    return out


def wav_to_pcm16_array(wav: np.ndarray) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 0.94:
        arr = arr * (0.94 / peak)
    return np.clip(np.round(arr * 32767.0), -32768, 32767).astype(np.int16)


def wav_to_pcm16_bytes(wav: np.ndarray) -> bytes:
    return wav_to_pcm16_array(wav).astype('<i2', copy=False).tobytes()


def save_wav_24k_pcm16(path: Path, wav: np.ndarray, sample_rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), sample_rate, wav_to_pcm16_array(wav))


class OnnxTTSEngine:
    """Offline CPU ONNX Runtime engine for Bommy text-to-speech synthesis."""

    def __init__(
        self,
        bundle_dir: str | Path,
        intra_op_threads: int = 4,
        tokenizer: SubwordTokenizer | None = None,
        allow_fallback_tokenizer: bool = False,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        meta_path = self.bundle_dir / "config.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing config.json in {self.bundle_dir}")
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.model_cfg = self.meta["model_config"]
        self.audio_cfg = self.meta["audio_config"]
        self.sample_rate = int(self.audio_cfg.get("sample_rate", 24000))
        self.n_fft = int(self.audio_cfg.get("n_fft", 1024))
        self.hop_length = int(self.audio_cfg.get("hop_length", 256))
        self.win_length = int(self.audio_cfg.get("win_length", 1024))
        self.n_mels = int(self.model_cfg.get("n_mels", 100))
        self.mel_mean = float(self.model_cfg.get("mel_mean", -4.5))
        self.mel_std = float(self.model_cfg.get("mel_std", 2.5))

        lexicon_path = self.bundle_dir / self.meta.get("lexicon_json", "lexicon_en_in.json")
        if lexicon_path.exists():
            self.num_lexicon_entries = load_lexicon(lexicon_path)
        else:
            self.num_lexicon_entries = len(PRONUNCIATION_LEXICON)

        self.speaker_table = np.load(str(self.bundle_dir / self.meta["speaker_embeddings_npy"])).astype(np.float32)

        if tokenizer is not None:
            self.tokenizer: SubwordTokenizer = tokenizer
        elif self.meta.get("tokenizer_json") and (self.bundle_dir / self.meta["tokenizer_json"]).exists():
            self.tokenizer = AlbertFastTokenizer(self.bundle_dir / self.meta["tokenizer_json"])
        elif allow_fallback_tokenizer:
            warnings.warn(
                "Missing tokenizer.json in ONNX bundle; using FallbackHashTokenizer (synthetic/test only).",
                UserWarning,
                stacklevel=2,
            )
            self.tokenizer = FallbackHashTokenizer(
                vocab_size=int(self.model_cfg.get("albert_vocab_size", 30000))
            )
        else:
            raise FileNotFoundError(
                f"Missing tokenizer.json in ONNX bundle ({self.bundle_dir}); "
                "pass tokenizer=... or allow_fallback_tokenizer=True explicitly."
            )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = intra_op_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["CPUExecutionProvider"]

        self.albert_sess = ort.InferenceSession(
            str(self.bundle_dir / self.meta["albert_onnx"]), sess_options=sess_opts, providers=providers
        )
        self.enc_sess = ort.InferenceSession(
            str(self.bundle_dir / self.meta["encoder_prosody_onnx"]), sess_options=sess_opts, providers=providers
        )
        self.f0_sess = ort.InferenceSession(
            str(self.bundle_dir / self.meta["f0_energy_onnx"]), sess_options=sess_opts, providers=providers
        )
        self.flow_sess = ort.InferenceSession(
            str(self.bundle_dir / self.meta["flow_unet_onnx"]), sess_options=sess_opts, providers=providers
        )
        vocos_fn = self.meta.get("vocos_head_onnx")
        if vocos_fn:
            vocos_p = self.bundle_dir / vocos_fn
            if not vocos_p.exists():
                raise FileNotFoundError(
                    f"config.json declares vocos_head_onnx={vocos_fn!r}, but file is missing: {vocos_p}"
                )
            self.vocos_sess = ort.InferenceSession(str(vocos_p), sess_options=sess_opts, providers=providers)
        else:
            self.vocos_sess = None

    def bundle_disk_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.bundle_dir.rglob("*") if p.is_file())

    def _speaker_vec(self, speaker_id: int, speaker_blend: float) -> np.ndarray:
        if speaker_blend <= 0.0 or self.speaker_table.shape[0] < 2:
            sid = int(np.clip(speaker_id, 0, self.speaker_table.shape[0] - 1))
            return self.speaker_table[sid : sid + 1].copy()
        b = float(np.clip(speaker_blend, 0.0, 1.0))
        return ((1.0 - b) * self.speaker_table[0:1] + b * self.speaker_table[1:2]).astype(np.float32)

    def synthesize_frontend(
        self,
        fe: FrontendInputs,
        *,
        speaker_id: int = 0,
        speaker_blend: float = 0.0,
        length_scale: float = 1.0,
        pause_scale: float = 1.0,
        min_vowel_frames: int = 1,
        max_vowel_frames: int = 20,
        max_consonant_frames: int = 12,
        min_bos_frames: int = 3,
        f0_scale: float = 1.0,
        f0_clip: float = 2.2,
        energy_scale: float = 1.0,
        nfe: int = 16,
        cfg_scale: float = 1.7,
        temperature: float = 0.80,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Synthesize speech from prepared frontend inputs and return waveform/mel + RTF metrics."""
        if len(fe.albert_input_ids) > 512:
            raise ValueError(
                f"ALBERT input length {len(fe.albert_input_ids)} exceeds max_position_embeddings=512; "
                "use synthesize_text() for automatic chunking."
            )
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)

        a_ids = np.asarray([fe.albert_input_ids], dtype=np.int64)
        a_mask = np.asarray([fe.albert_attention_mask], dtype=np.int64)
        ph_ids = np.asarray([fe.phoneme_ids], dtype=np.int64)
        st_ids = np.asarray([fe.stress_ids], dtype=np.int64)
        wb_ids = np.asarray([fe.word_boundary_ids], dtype=np.int64)
        ph2a = np.asarray([fe.ph_to_albert_idx], dtype=np.int64)
        spk_emb = self._speaker_vec(speaker_id, speaker_blend)

        (albert_h,) = self.albert_sess.run(
            ["albert_hidden"],
            {"albert_input_ids": a_ids, "albert_attention_mask": a_mask},
        )
        h_enc, mu_x, log_dur = self.enc_sess.run(
            ["h_enc", "mu_x", "log_dur"],
            {
                "phoneme_ids": ph_ids,
                "stress_ids": st_ids,
                "word_boundary_ids": wb_ids,
                "albert_hidden": albert_h,
                "ph_to_albert_idx": ph2a,
                "spk_emb": spk_emb,
            },
        )

        log_dur_safe = np.clip(np.nan_to_num(log_dur[0], nan=0.0, posinf=4.1, neginf=-4.0), -4.0, 4.1)
        raw_durs = np.exp(log_dur_safe) * float(length_scale)
        p_mask = np.asarray([pid in PAUSE_TOKEN_IDS for pid in fe.phoneme_ids], dtype=bool)
        v_mask = np.asarray([pid in VOWEL_TOKEN_IDS for pid in fe.phoneme_ids], dtype=bool)
        c_mask = (~p_mask) & (~v_mask)
        if abs(float(pause_scale) - 1.0) > 1e-4:
            raw_durs = raw_durs.copy()
            raw_durs[p_mask] *= float(pause_scale)
        durs = np.clip(np.rint(raw_durs), 1, 60).astype(np.int64)
        if int(min_vowel_frames) > 1:
            durs[v_mask] = np.maximum(durs[v_mask], min(int(min_vowel_frames), 60))
        if int(max_vowel_frames) > 0:
            durs[v_mask] = np.minimum(durs[v_mask], int(max_vowel_frames))
        if int(max_consonant_frames) > 0:
            durs[c_mask] = np.minimum(durs[c_mask], int(max_consonant_frames))
        if int(min_bos_frames) > 1 and durs.size > 0 and fe.phoneme_ids[0] == BOS_ID:
            durs[0] = max(durs[0], int(min_bos_frames))
        if durs.size > 1 and c_mask[1]:
            durs[1] = max(durs[1], 3)
        h_frames = np.repeat(h_enc, durs, axis=2)
        mu_y = np.repeat(mu_x, durs, axis=2)
        t_mel = int(mu_y.shape[2])

        (pros_feat,) = self.f0_sess.run(
            ["pros_feat"],
            {"h_frames": h_frames, "spk_emb": spk_emb},
        )
        if abs(float(f0_scale) - 1.0) > 1e-4 or abs(float(energy_scale) - 1.0) > 1e-4 or float(f0_clip) > 0.0:
            pros_feat = pros_feat.copy()
            if abs(float(f0_scale) - 1.0) > 1e-4:
                pros_feat[:, 0, :] *= float(f0_scale)
            if float(f0_clip) > 0.0:
                pros_feat[:, 0, :] = np.clip(pros_feat[:, 0, :], -float(f0_clip), float(f0_clip))
            if abs(float(energy_scale) - 1.0) > 1e-4:
                pros_feat[:, 2, :] *= float(energy_scale)
            pros_feat[:, 2, :] = np.clip(pros_feat[:, 2, :], -3.0, 3.0)

        # Pad T_mel to multiple of 4 for exact ConvTranspose1d skip alignment
        pad_r = (4 - (t_mel % 4)) % 4
        if pad_r > 0:
            mu_p = np.pad(mu_y, ((0, 0), (0, 0), (0, pad_r)), mode="constant")
            pros_p = np.pad(pros_feat, ((0, 0), (0, 0), (0, pad_r)), mode="constant")
            mask_p = np.zeros((1, 1, t_mel + pad_r), dtype=np.float32)
            mask_p[:, :, :t_mel] = 1.0
        else:
            mu_p, pros_p = mu_y, pros_feat
            mask_p = np.ones((1, 1, t_mel), dtype=np.float32)

        t_pad = int(mu_p.shape[2])
        x = (rng.standard_normal((1, self.n_mels, t_pad)) * float(temperature)).astype(np.float32)
        zeros_mu = np.zeros_like(mu_p)
        zeros_pros = np.zeros_like(pros_p)
        zeros_spk = np.zeros_like(spk_emb)

        steps = max(int(nfe), 1)
        dt = 1.0 / float(steps)
        use_cfg = abs(float(cfg_scale) - 1.0) > 1e-4
        for step in range(steps):
            t_arr = np.asarray([step * dt], dtype=np.float32)
            (v_cond,) = self.flow_sess.run(
                ["v_pred"],
                {
                    "x_t": x,
                    "t": t_arr,
                    "mu_y": mu_p,
                    "pros_feat": pros_p,
                    "spk_emb": spk_emb,
                    "mask": mask_p,
                },
            )
            if use_cfg:
                (v_uncond,) = self.flow_sess.run(
                    ["v_pred"],
                    {
                        "x_t": x,
                        "t": t_arr,
                        "mu_y": zeros_mu,
                        "pros_feat": zeros_pros,
                        "spk_emb": zeros_spk,
                        "mask": mask_p,
                    },
                )
                v = v_uncond + float(cfg_scale) * (v_cond - v_uncond)
            else:
                v = v_cond
            x = x + dt * v

        mel_vocos = (x[:, :, :t_mel] * self.mel_std + self.mel_mean).astype(np.float32)

        wav: np.ndarray | None = None
        if self.vocos_sess is not None:
            log_mag, phase_angle = self.vocos_sess.run(
                ["log_mag", "phase_angle"],
                {"mel_vocos": mel_vocos},
            )
            wav = istft_numpy(
                log_mag[0],
                phase_angle[0],
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
            )

        elapsed = time.perf_counter() - t0
        est_samples = wav.size if wav is not None else max(0, (t_mel - 1) * self.hop_length)
        audio_sec = float(est_samples) / float(self.sample_rate)
        rtf = elapsed / max(audio_sec, 1e-6)
        return {
            "wav": wav,
            "mel_vocos": mel_vocos,
            "sample_rate": self.sample_rate,
            "durations": durs.tolist(),
            "n_frames": t_mel,
            "audio_sec": audio_sec,
            "elapsed_sec": elapsed,
            "rtf": rtf,
        }

    def _chunk_text_for_albert(
        self,
        text: str,
        *,
        max_subwords: int = 400,
        strict_tags: bool = False,
    ) -> list[str]:
        def _subword_len(s: str) -> int:
            return len(
                encode_text(
                    s,
                    tokenizer=self.tokenizer,
                    normalize=True,
                    strict_tags=strict_tags,
                    intersperse_blank=False,
                    strip_pause_tags=True,
                ).albert_input_ids
            )

        def _split_piece(piece: str, pat: str) -> list[str]:
            parts = [p.strip() for p in re.split(pat, piece) if p.strip()]
            return parts if len(parts) > 1 else [piece.strip()]

        def _split_oversized_token(tok_str: str) -> list[str]:
            if len(tok_str) <= 1 or _subword_len(tok_str) <= max_subwords:
                return [tok_str]
            mid = len(tok_str) // 2
            return _split_oversized_token(tok_str[:mid]) + _split_oversized_token(tok_str[mid:])

        def _pack(units: list[str], sep: str = " ", *, allow_clause_split: bool = True) -> list[str]:
            chunks: list[str] = []
            cur = ""
            for u in units:
                if _subword_len(u) > max_subwords:
                    if cur:
                        chunks.append(cur)
                        cur = ""
                    if allow_clause_split and any(ch in u for ch in ",;—"):
                        clause_parts = _split_piece(u, r"(?<=[,;—])\s+")
                        if len(clause_parts) > 1:
                            chunks.extend(_pack(clause_parts, sep=" ", allow_clause_split=False))
                            continue
                    words = u.split()
                    if len(words) <= 1:
                        chunks.extend(_split_oversized_token(u))
                    else:
                        w_cur = ""
                        for w in words:
                            w_pieces = _split_oversized_token(w) if _subword_len(w) > max_subwords else [w]
                            for wp in w_pieces:
                                cand = f"{w_cur} {wp}".strip() if w_cur else wp
                                if w_cur and _subword_len(cand) > max_subwords:
                                    chunks.append(w_cur)
                                    w_cur = wp
                                else:
                                    w_cur = cand
                        if w_cur:
                            chunks.append(w_cur)
                    continue
                cand = f"{cur}{sep}{u}".strip() if cur else u
                if cur and _subword_len(cand) > max_subwords:
                    chunks.append(cur)
                    cur = u
                else:
                    cur = cand
            if cur:
                chunks.append(cur)
            return chunks

        sents = _split_piece(text, r"(?<=[.!?])\s+")
        return _pack(sents, sep=" ", allow_clause_split=True)

    def synthesize_text(
        self,
        text: str,
        *,
        speaker_id: int = 0,
        speaker_blend: float = 0.0,
        length_scale: float = 1.0,
        pause_scale: float = 1.0,
        min_vowel_frames: int = 1,
        max_vowel_frames: int = 20,
        max_consonant_frames: int = 12,
        min_bos_frames: int = 3,
        f0_scale: float = 1.0,
        f0_clip: float = 2.2,
        energy_scale: float = 1.0,
        nfe: int = 16,
        cfg_scale: float = 1.7,
        temperature: float = 0.80,
        seed: int | None = None,
        strict_tags: bool = False,
        strip_expressive_tags: bool = True,
    ) -> dict[str, Any]:
        text_in = text
        if strip_expressive_tags and not strict_tags:
            text_in = re.sub(r"\s+", " ", _EXPRESSIVE_TAG_RE.sub(" ", text)).strip()
            text_in = re.sub(r"\s+([,.;:!?])", r"\1", text_in)
        text_in = _ensure_natural_punctuation(text_in)
        fe = encode_text(
            text_in,
            tokenizer=self.tokenizer,
            normalize=True,
            strict_tags=strict_tags,
            intersperse_blank=False,
            strip_pause_tags=True,
        )
        if len(fe.albert_input_ids) <= 512:
            res = self.synthesize_frontend(
                fe,
                speaker_id=speaker_id,
                speaker_blend=speaker_blend,
                length_scale=length_scale,
                pause_scale=pause_scale,
                min_vowel_frames=min_vowel_frames,
                max_vowel_frames=max_vowel_frames,
                max_consonant_frames=max_consonant_frames,
                min_bos_frames=min_bos_frames,
                f0_scale=f0_scale,
                f0_clip=f0_clip,
                energy_scale=energy_scale,
                nfe=nfe,
                cfg_scale=cfg_scale,
                temperature=temperature,
                seed=seed,
            )
            res["normalized_text"] = fe.normalized_text
            res["num_phonemes"] = len(fe.phoneme_ids)
            res["num_subwords"] = len(fe.albert_input_ids)
            res["num_chunks"] = 1
            return res

        chunks = self._chunk_text_for_albert(text_in, max_subwords=400, strict_tags=strict_tags)
        gap_frames = max(1, int(round(0.18 * self.sample_rate / self.hop_length)))
        gap_wav = np.zeros(gap_frames * self.hop_length, dtype=np.float32)
        gap_mel = np.full((1, self.n_mels, gap_frames), float(math.log(1e-7)), dtype=np.float32)
        wav_parts: list[np.ndarray] = []
        mel_parts: list[np.ndarray] = []
        durs_all: list[int] = []
        norm_parts: list[str] = []
        total_ph = 0
        total_sub = 0
        total_frames = 0
        total_elapsed = 0.0
        has_wav = True
        for idx, ch in enumerate(chunks):
            ch_fe = encode_text(
                ch,
                tokenizer=self.tokenizer,
                normalize=True,
                strict_tags=strict_tags,
                intersperse_blank=False,
                strip_pause_tags=True,
            )
            ch_seed = None if seed is None else int(seed) + idx
            ch_res = self.synthesize_frontend(
                ch_fe,
                speaker_id=speaker_id,
                speaker_blend=speaker_blend,
                length_scale=length_scale,
                pause_scale=pause_scale,
                min_vowel_frames=min_vowel_frames,
                max_vowel_frames=max_vowel_frames,
                max_consonant_frames=max_consonant_frames,
                min_bos_frames=min_bos_frames,
                f0_scale=f0_scale,
                f0_clip=f0_clip,
                energy_scale=energy_scale,
                nfe=nfe,
                cfg_scale=cfg_scale,
                temperature=temperature,
                seed=ch_seed,
            )
            if ch_res["wav"] is None:
                has_wav = False
            else:
                if wav_parts:
                    wav_parts.append(gap_wav)
                wav_parts.append(ch_res["wav"])
            if mel_parts:
                mel_parts.append(gap_mel)
                total_frames += gap_frames
            mel_parts.append(ch_res["mel_vocos"])
            durs_all.extend(ch_res["durations"])
            norm_parts.append(ch_fe.normalized_text)
            total_ph += len(ch_fe.phoneme_ids)
            total_sub += len(ch_fe.albert_input_ids)
            total_frames += int(ch_res["n_frames"])
            total_elapsed += float(ch_res["elapsed_sec"])

        wav_merged = np.concatenate(wav_parts, axis=0) if (has_wav and wav_parts) else None
        mel_merged = np.concatenate(mel_parts, axis=2)
        est_samples = wav_merged.size if wav_merged is not None else max(0, (total_frames - 1) * self.hop_length)
        audio_sec = float(est_samples) / float(self.sample_rate)
        return {
            "wav": wav_merged,
            "mel_vocos": mel_merged,
            "sample_rate": self.sample_rate,
            "durations": durs_all,
            "n_frames": total_frames,
            "audio_sec": audio_sec,
            "elapsed_sec": total_elapsed,
            "rtf": total_elapsed / max(audio_sec, 1e-6),
            "normalized_text": " ".join(norm_parts),
            "num_phonemes": total_ph,
            "num_subwords": total_sub,
            "num_chunks": len(chunks),
        }
