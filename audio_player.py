"""Zero-dependency live audio playback via system audio pipes with automatic fallback."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile

from runtime import save_wav_24k_pcm16, wav_to_pcm16_array


def _wav_bytes(wav: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    wavfile.write(buf, sample_rate, wav_to_pcm16_array(wav))
    return buf.getvalue()


class LiveAudioPlayer:
    """Streams synthesized 24 kHz mono WAV directly to speakers without saving to disk."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._temp_file: Path | None = None
        self._stop_event = threading.Event()
        self._backends = self._detect_backends()
        self._backend = self._backends[0] if self._backends else "none"
        self.last_error: str = ""

    @staticmethod
    def _detect_backends() -> list[str]:
        return [name for name in ("pw-play", "paplay", "aplay", "ffplay", "afplay") if shutil.which(name)]

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    @staticmethod
    def _build_command(backend: str, temp_wav: Path | None = None) -> list[str]:
        if backend == "pw-play":
            return ["pw-play", "-"]
        if backend == "paplay":
            return ["paplay"]
        if backend == "aplay":
            return ["aplay", "-q", "-"]
        if backend == "ffplay":
            return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error", "-"]
        if backend == "afplay" and temp_wav is not None:
            return ["afplay", str(temp_wav)]
        return []

    def stop(self) -> None:
        """Immediately stop any active audio playback."""
        self._stop_event.set()
        with self._lock:
            proc = self._proc
            tmp = self._temp_file
            self._proc = None
            self._temp_file = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()
            except Exception:
                pass
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

    def _run_backend(
        self,
        backend: str,
        wav: np.ndarray,
        wav_payload: bytes,
        sample_rate: int,
        *,
        blocking: bool,
    ) -> tuple[bool, str]:
        temp_wav: Path | None = None
        use_stdin = backend != "afplay"
        if not use_stdin:
            fd, name = tempfile.mkstemp(prefix="bommy_tui_", suffix=".wav")
            os.close(fd)
            temp_wav = Path(name)
            save_wav_24k_pcm16(temp_wav, wav, sample_rate=sample_rate)

        cmd = self._build_command(backend, temp_wav)
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE if use_stdin else subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except Exception as exc:
            if temp_wav is not None:
                temp_wav.unlink(missing_ok=True)
            return False, f"{backend} failed to start: {exc}"

        stop_event = threading.Event()
        with self._lock:
            self._proc = proc
            self._temp_file = temp_wav
            self._stop_event = stop_event

        outcome: dict[str, Any] = {"done": False, "rc": 0, "err": ""}

        def _worker() -> None:
            try:
                _, stderr_b = proc.communicate(input=wav_payload if use_stdin else None)
                rc = proc.returncode
                outcome["rc"] = rc
                if not stop_event.is_set() and rc not in (0, -15, None):
                    msg = stderr_b.decode("utf-8", errors="replace").strip() if stderr_b else f"exit code {rc}"
                    outcome["err"] = f"{backend}: {msg}"
                    self.last_error = outcome["err"]
            except Exception as exc:
                if not stop_event.is_set():
                    outcome["rc"] = -1
                    outcome["err"] = f"{backend}: {exc}"
                    self.last_error = outcome["err"]
            finally:
                outcome["done"] = True
                with self._lock:
                    if self._proc is proc:
                        self._proc = None
                    if temp_wav is not None and self._temp_file is temp_wav:
                        self._temp_file = None
                if temp_wav is not None:
                    try:
                        temp_wav.unlink(missing_ok=True)
                    except Exception:
                        pass

        thread = threading.Thread(target=_worker, daemon=True)
        with self._lock:
            self._thread = thread
        thread.start()

        # Wait briefly in non-blocking mode so immediate daemon/device errors trigger fallback.
        thread.join(timeout=None if blocking else 0.15)
        if outcome["done"] and outcome["err"]:
            return False, outcome["err"]
        return True, ""

    def play(self, wav: np.ndarray, sample_rate: int = 24000, *, blocking: bool = False) -> tuple[bool, str]:
        """Play *wav* directly from memory with backend fallback. Returns ``(ok, error_message)``."""
        if not self._backends:
            err = "No audio backend found (install pipewire/pw-play, pulseaudio/paplay, aplay, or ffplay)."
            self.last_error = err
            return False, err

        self.stop()
        self.last_error = ""
        wav_payload = _wav_bytes(wav, sample_rate)
        errors: list[str] = []

        for backend in list(self._backends):
            ok, err = self._run_backend(backend, wav, wav_payload, sample_rate, blocking=blocking)
            if ok:
                self._backend = backend
                # Promote the working backend so future plays start immediately with it.
                if self._backends[0] != backend:
                    self._backends.remove(backend)
                    self._backends.insert(0, backend)
                return True, ""
            errors.append(err)

        combined = " | ".join(errors)
        self.last_error = combined
        return False, combined
