"""Zero-dependency live PCM audio playback via system audio pipes."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

from runtime import save_wav_24k_pcm16, wav_to_pcm16_bytes


class LiveAudioPlayer:
    """Streams synthesized 24 kHz mono PCM16 directly to speakers without saving to disk."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._temp_file: Path | None = None
        self._backend = self._detect_backend()

    @staticmethod
    def _detect_backend() -> str:
        for name in ("pw-play", "paplay", "aplay", "ffplay", "afplay"):
            if shutil.which(name):
                return name
        return "none"

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _build_command(self, sample_rate: int, temp_wav: Path | None = None) -> list[str]:
        if self._backend == "pw-play":
            return ["pw-play", "--raw", "--rate", str(sample_rate), "--format", "s16", "--channels", "1", "-"]
        if self._backend == "paplay":
            return ["paplay", "--raw", f"--rate={sample_rate}", "--format=s16le", "--channels=1"]
        if self._backend == "aplay":
            return ["aplay", "-q", "-f", "S16_LE", "-r", str(sample_rate), "-c", "1", "-"]
        if self._backend == "ffplay":
            return [
                "ffplay",
                "-nodisp",
                "-autoexit",
                "-loglevel",
                "quiet",
                "-f",
                "s16le",
                "-ar",
                str(sample_rate),
                "-ac",
                "1",
                "-",
            ]
        if self._backend == "afplay" and temp_wav is not None:
            return ["afplay", str(temp_wav)]
        return []

    def stop(self) -> None:
        """Immediately stop any active audio playback."""
        proc: subprocess.Popen[bytes] | None
        tmp: Path | None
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

    def play(self, wav: np.ndarray, sample_rate: int = 24000, *, blocking: bool = False) -> tuple[bool, str]:
        """Play *wav* directly from memory. Returns ``(started_ok, error_message)``."""
        if self._backend == "none":
            return False, "No audio backend found (install pipewire/pw-play, pulseaudio/paplay, aplay, or ffplay)."

        self.stop()
        pcm_bytes = wav_to_pcm16_bytes(wav)
        temp_wav: Path | None = None
        use_stdin = self._backend != "afplay"

        if not use_stdin:
            fd, name = tempfile.mkstemp(prefix="tts_tui_", suffix=".wav")
            import os

            os.close(fd)
            temp_wav = Path(name)
            save_wav_24k_pcm16(temp_wav, wav, sample_rate=sample_rate)

        cmd = self._build_command(sample_rate, temp_wav)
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
            return False, f"{self._backend} failed to start: {exc}"

        with self._lock:
            self._proc = proc
            self._temp_file = temp_wav

        err_holder: list[str] = []

        def _worker() -> None:
            try:
                if use_stdin and proc.stdin is not None:
                    try:
                        proc.stdin.write(pcm_bytes)
                        proc.stdin.flush()
                    except BrokenPipeError:
                        pass
                    finally:
                        try:
                            proc.stdin.close()
                        except Exception:
                            pass
                _, stderr_b = proc.communicate()
                if proc.returncode not in (0, -15, None) and stderr_b:
                    err_holder.append(stderr_b.decode("utf-8", errors="replace").strip())
            except Exception as exc:
                err_holder.append(str(exc))
            finally:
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

        if blocking:
            thread.join()
            if err_holder:
                return False, err_holder[0]
        return True, ""
