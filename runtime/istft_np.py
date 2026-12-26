"""Pure-NumPy inverse STFT matching ``torch.istft(..., center=True)``.

Kept in a PyTorch-free module so offline CPU ONNX inference (``src/tts/infer.py``)
runs strictly on ``onnxruntime + numpy + scipy`` with zero PyTorch import overhead.
"""

from __future__ import annotations

import numpy as np


def _periodic_hann_window(win_length: int) -> np.ndarray:
    """Periodic Hann window matching ``torch.hann_window(win_length, periodic=True)``."""
    n = np.arange(win_length, dtype=np.float64)
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * n / float(win_length)))


def istft_numpy(
    log_mag: np.ndarray,
    phase_angle: np.ndarray,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
) -> np.ndarray:
    """Pure-NumPy inverse STFT matching ``torch.istft(..., center=True)``.

    Parameters
    ----------
    log_mag:
        Log-magnitude array of shape ``(F, T_frames)`` or ``(B, F, T_frames)``
        where ``F = n_fft // 2 + 1``.
    phase_angle:
        Phase angle array ``p`` (radians) matching ``log_mag`` shape.

    Returns
    -------
    np.ndarray
        Reconstructed float32 waveform of shape ``(T_samples,)`` for 2D input
        or ``(B, T_samples)`` for 3D input.
    """
    log_mag = np.asarray(log_mag, dtype=np.float64)
    phase_angle = np.asarray(phase_angle, dtype=np.float64)
    if log_mag.shape != phase_angle.shape:
        raise ValueError(
            f"log_mag shape {log_mag.shape} != phase_angle shape {phase_angle.shape}"
        )

    squeeze = False
    if log_mag.ndim == 2:
        log_mag = log_mag[None, :, :]
        phase_angle = phase_angle[None, :, :]
        squeeze = True
    if log_mag.ndim != 3:
        raise ValueError(f"Expected 2D or 3D spectrogram, got shape {log_mag.shape}")

    batch_size, n_freqs, n_frames = log_mag.shape
    expected_freqs = n_fft // 2 + 1
    if n_freqs != expected_freqs:
        raise ValueError(f"Expected {expected_freqs} frequency bins, got {n_freqs}")
    if n_frames < 2:
        raise ValueError(f"iSTFT requires at least 2 frames, got {n_frames}")

    mag = np.clip(np.exp(np.clip(log_mag, -12.0, 12.0)), 0.0, 1e2)
    spec = mag * (np.cos(phase_angle) + 1j * np.sin(phase_angle))

    # Build padded periodic Hann window matching PyTorch torch.istft.
    win = _periodic_hann_window(win_length)
    if win_length < n_fft:
        pad_left = (n_fft - win_length) // 2
        pad_right = n_fft - win_length - pad_left
        win = np.pad(win, (pad_left, pad_right), mode="constant")

    # (B, T_frames, n_fft)
    frames = np.fft.irfft(spec, n=n_fft, axis=1).transpose(0, 2, 1) * win[None, None, :]

    output_len = n_fft + hop_length * (n_frames - 1)
    y = np.zeros((batch_size, output_len), dtype=np.float64)
    win_sq = win * win
    win_env = np.zeros((output_len,), dtype=np.float64)

    for i in range(n_frames):
        start = i * hop_length
        end = start + n_fft
        y[:, start:end] += frames[:, i, :]
        win_env[start:end] += win_sq

    # Trim center=True reflection padding (n_fft // 2 on each side).
    pad = n_fft // 2
    y_trim = y[:, pad : output_len - pad]
    env_trim = win_env[pad : output_len - pad]
    y_trim = y_trim / np.maximum(env_trim[None, :], 1e-11)

    out = y_trim.astype(np.float32)
    return out[0] if squeeze else out
