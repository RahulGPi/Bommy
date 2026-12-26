#!/usr/bin/env python3
"""Standalone live-playback Rich TUI & CLI for Bommy (en-IN).

Loads the FP32 ONNX model bundle directly from Hugging Face or a local directory,
streams 24 kHz audio immediately to speakers without cluttering disk, and lets you
save clips on demand (/save) or automatically (/autosave).
"""

from __future__ import annotations

import argparse
import readline  # noqa: F401  (enables arrow-key history and line editing for input())
import re
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from audio_player import LiveAudioPlayer
from runtime import OnnxTTSEngine, save_wav_24k_pcm16

DEFAULT_REPO_ID = "RahulPi/Bommy"
APP_DIR = Path(__file__).resolve().parent
LOCAL_MODEL_DIR = APP_DIR / "model"
DEFAULT_SAVE_DIR = APP_DIR / "outputs"

PRESETS: dict[str, dict[str, float | int]] = {
    "brisk": {
        "length_scale": 0.84,
        "pause_scale": 0.70,
        "min_vowel_frames": 4,
        "f0_scale": 1.35,
        "energy_scale": 1.15,
        "cfg_scale": 1.30,
        "temperature": 0.62,
        "nfe": 24,
    },
    "natural": {
        "length_scale": 0.95,
        "pause_scale": 0.85,
        "min_vowel_frames": 4,
        "f0_scale": 1.20,
        "energy_scale": 1.10,
        "cfg_scale": 1.30,
        "temperature": 0.65,
        "nfe": 24,
    },
    "calm": {
        "length_scale": 1.05,
        "pause_scale": 1.00,
        "min_vowel_frames": 4,
        "f0_scale": 1.05,
        "energy_scale": 1.00,
        "cfg_scale": 1.25,
        "temperature": 0.60,
        "nfe": 24,
    },
}


@dataclass
class HistoryItem:
    idx: int
    text: str
    audio_sec: float
    elapsed_sec: float
    rtf: float
    saved_name: str = "-"


@dataclass
class RuntimeState:
    preset: str = "brisk"
    length_scale: float = 0.84
    pause_scale: float = 0.70
    min_vowel_frames: int = 4
    f0_scale: float = 1.35
    energy_scale: float = 1.15
    cfg_scale: float = 1.30
    temperature: float = 0.62
    nfe: int = 24
    threads: int = 4
    speaker_id: int = 0
    seed: int | None = None
    live_play: bool = True
    auto_save: bool = False
    save_dir: Path = DEFAULT_SAVE_DIR

    def apply_preset(self, name: str) -> bool:
        key = name.strip().lower()
        if key not in PRESETS:
            return False
        cfg = PRESETS[key]
        self.preset = key
        self.length_scale = float(cfg["length_scale"])
        self.pause_scale = float(cfg["pause_scale"])
        self.min_vowel_frames = int(cfg["min_vowel_frames"])
        self.f0_scale = float(cfg["f0_scale"])
        self.energy_scale = float(cfg["energy_scale"])
        self.cfg_scale = float(cfg["cfg_scale"])
        self.temperature = float(cfg["temperature"])
        self.nfe = int(cfg["nfe"])
        return True


def _slugify_filename(text: str, max_len: int = 36) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (slug[:max_len].rstrip("_") or "utterance")


def _auto_wav_path(save_dir: Path, text: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return save_dir / f"{ts}_{_slugify_filename(text)}.wav"


def _resolve_save_path(save_dir: Path, raw_name: str, last_text: str) -> Path:
    name = raw_name.strip()
    if not name:
        return _auto_wav_path(save_dir, last_text)
    p = Path(name)
    if p.suffix.lower() != ".wav":
        p = p.with_suffix(".wav")
    if p.is_absolute():
        return p
    return save_dir / p


def _resolve_model_dir(args: argparse.Namespace, console: Console) -> tuple[Path, str]:
    if args.model_dir:
        p = Path(args.model_dir).expanduser().resolve()
        if not (p / "config.json").exists():
            raise FileNotFoundError(f"Missing config.json in --model-dir: {p}")
        return p, f"local ({p})"
    if (LOCAL_MODEL_DIR / "config.json").exists():
        return LOCAL_MODEL_DIR, f"local ({LOCAL_MODEL_DIR})"
    with console.status(f"[bold cyan]Fetching model from Hugging Face ({args.repo_id})..."):
        dl = Path(snapshot_download(repo_id=args.repo_id, repo_type="model"))
    return dl, f"HF ({args.repo_id})"


def _build_dashboard(
    *,
    source_label: str,
    engine: OnnxTTSEngine,
    player: LiveAudioPlayer,
    state: RuntimeState,
    history: deque[HistoryItem],
    status_msg: str,
    status_style: str = "cyan",
) -> Group:
    play_badge = "[bold green]ON[/]" if state.live_play else "[bold yellow]OFF[/]"
    save_badge = "[bold green]ON[/]" if state.auto_save else "[dim]OFF[/]"
    backend = f"[green]{player.backend_name}[/]" if player.backend_name != "none" else "[red]none[/]"

    top = Table.grid(expand=True, padding=(0, 2))
    top.add_column(ratio=2)
    top.add_column(ratio=2)
    top.add_column(ratio=1)
    top.add_row(
        f"[bold]Model:[/] Bommy (en-IN)",
        f"[bold]Source:[/] {source_label}",
        f"[bold]Lexicon:[/] [cyan]{engine.num_lexicon_entries:,}[/]",
    )
    top.add_row(
        f"[bold]Audio Backend:[/] {backend}",
        f"[bold]Save Dir:[/] [dim]{state.save_dir}[/]",
        f"[bold]Play:[/] {play_badge}  [bold]Auto-Save:[/] {save_badge}",
    )

    params = Text.assemble(
        ("preset=", "dim"), (f"{state.preset}  ", "bold cyan"),
        ("len=", "dim"), (f"{state.length_scale:.2f}  ", "white"),
        ("pause=", "dim"), (f"{state.pause_scale:.2f}  ", "white"),
        ("f0=", "dim"), (f"{state.f0_scale:.2f}  ", "white"),
        ("energy=", "dim"), (f"{state.energy_scale:.2f}  ", "white"),
        ("cfg=", "dim"), (f"{state.cfg_scale:.2f}  ", "white"),
        ("temp=", "dim"), (f"{state.temperature:.2f}  ", "white"),
        ("nfe=", "dim"), (f"{state.nfe}  ", "white"),
        ("threads=", "dim"), (f"{state.threads}", "white"),
    )

    hist_table = Table(box=box.SIMPLE_HEAVY, expand=True, show_edge=False)
    hist_table.add_column("#", width=4, justify="right", style="dim")
    hist_table.add_column("Text", ratio=4, overflow="ellipsis", no_wrap=True)
    hist_table.add_column("Audio", width=8, justify="right")
    hist_table.add_column("Synth", width=8, justify="right")
    hist_table.add_column("RTF", width=7, justify="right", style="cyan")
    hist_table.add_column("Saved", ratio=2, overflow="ellipsis", no_wrap=True, style="green")

    if history:
        for item in history:
            hist_table.add_row(
                str(item.idx),
                item.text,
                f"{item.audio_sec:.2f}s",
                f"{item.elapsed_sec:.2f}s",
                f"{item.rtf:.3f}",
                item.saved_name,
            )
    else:
        hist_table.add_row("-", "[dim]Type any sentence below and press Enter to speak it live.[/]", "-", "-", "-", "-")

    cmds = Text(
        "/save [name]  /autosave  /replay  /stop  /play  /speed <x>  /f0 <x>  /cfg <x>  /nfe <n>  /preset <brisk|natural|calm>  /clear  /help  /quit",
        style="dim",
    )

    return Group(
        Panel(
            Group(top, params),
            title="[bold cyan]Bommy — Live TTS TUI[/]",
            border_style="cyan",
            box=box.ROUNDED,
        ),
        Panel(hist_table, title="[bold]Recent Utterances[/]", border_style="blue", box=box.ROUNDED),
        Panel(Text(status_msg, style=status_style), border_style="bright_black", box=box.ROUNDED, padding=(0, 1)),
        cmds,
    )


def _help_text() -> str:
    return (
        "Commands: /save [name] (save last clip) | /autosave (toggle auto-save) | "
        "/replay (replay last clip) | /stop (stop playback) | /play (toggle live audio) | "
        "/speed <x> (length_scale = 1/x) | /f0 <x> | /cfg <x> | /nfe <n> | "
        "/preset <brisk|natural|calm> | /clear | /quit"
    )


def _synthesize_one(
    engine: OnnxTTSEngine,
    text: str,
    state: RuntimeState,
) -> dict[str, Any]:
    return engine.synthesize_text(
        text,
        speaker_id=state.speaker_id,
        length_scale=state.length_scale,
        pause_scale=state.pause_scale,
        min_vowel_frames=state.min_vowel_frames,
        f0_scale=state.f0_scale,
        energy_scale=state.energy_scale,
        cfg_scale=state.cfg_scale,
        temperature=state.temperature,
        nfe=state.nfe,
        seed=state.seed,
        strip_expressive_tags=True,
    )


def _run_tui(
    engine: OnnxTTSEngine,
    player: LiveAudioPlayer,
    source_label: str,
    state: RuntimeState,
    console: Console,
) -> int:
    history: deque[HistoryItem] = deque(maxlen=8)
    utterance_count = 0
    last_clip: tuple[Any, int, str] | None = None
    status_msg = "Ready. Type text to synthesize and play live on the spot (saving is optional)."
    status_style = "green"
    is_tty = sys.stdin.isatty()

    while True:
        if player.last_error and status_style != "red":
            status_msg = f"Audio playback error: {player.last_error}"
            status_style = "red"
            player.last_error = ""
        if is_tty:
            console.clear()
        console.print(
            _build_dashboard(
                source_label=source_label,
                engine=engine,
                player=player,
                state=state,
                history=history,
                status_msg=status_msg,
                status_style=status_style,
            )
        )
        try:
            line = input("\nSay > ").strip()
        except EOFError:
            player.stop()
            break
        except KeyboardInterrupt:
            if player.is_playing:
                player.stop()
                status_msg = "Playback stopped. (Press Ctrl+C again or type /quit to exit.)"
                status_style = "yellow"
                continue
            player.stop()
            console.print("\n[dim]Exiting.[/]")
            break

        if not line:
            continue

        if line.startswith("/"):
            parts = line.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in ("/quit", "/exit", "/q"):
                player.stop()
                break
            if cmd == "/help":
                status_msg = _help_text()
                status_style = "cyan"
            elif cmd == "/stop":
                player.stop()
                status_msg = "Playback stopped."
                status_style = "yellow"
            elif cmd == "/clear":
                history.clear()
                status_msg = "History cleared."
                status_style = "dim"
            elif cmd == "/play":
                state.live_play = not state.live_play
                status_msg = f"Live playback {'ENABLED' if state.live_play else 'DISABLED'}."
                status_style = "green" if state.live_play else "yellow"
            elif cmd == "/autosave":
                state.auto_save = not state.auto_save
                status_msg = f"Auto-save {'ENABLED' if state.auto_save else 'DISABLED'} -> {state.save_dir}"
                status_style = "green" if state.auto_save else "yellow"
            elif cmd == "/replay":
                if last_clip is None:
                    status_msg = "No utterance synthesized yet."
                    status_style = "yellow"
                elif not state.live_play:
                    status_msg = "Live playback is OFF. Run /play to turn it back on."
                    status_style = "yellow"
                else:
                    wav, sr, txt = last_clip
                    ok, err = player.play(wav, sample_rate=sr, blocking=False)
                    status_msg = f"Replaying: \"{txt}\"" if ok else f"Audio error: {err}"
                    status_style = "green" if ok else "red"
            elif cmd == "/save":
                if last_clip is None:
                    status_msg = "No utterance to save yet."
                    status_style = "yellow"
                else:
                    wav, sr, txt = last_clip
                    out_path = _resolve_save_path(state.save_dir, arg, txt)
                    save_wav_24k_pcm16(out_path, wav, sample_rate=sr)
                    if history:
                        history[-1].saved_name = out_path.name
                    status_msg = f"Saved last clip to {out_path}"
                    status_style = "green"
            elif cmd == "/preset":
                if state.apply_preset(arg):
                    status_msg = f"Applied preset '{state.preset}'."
                    status_style = "cyan"
                else:
                    status_msg = f"Unknown preset '{arg}'. Choose: {', '.join(PRESETS)}."
                    status_style = "red"
            elif cmd == "/speed":
                try:
                    spd = float(arg)
                    if spd <= 0.25 or spd > 3.0:
                        raise ValueError("must be in (0.25, 3.0]")
                    state.length_scale = 1.0 / spd
                    status_msg = f"Speed set to {spd:.2f}x (length_scale={state.length_scale:.2f})."
                    status_style = "cyan"
                except ValueError:
                    status_msg = "Usage: /speed <0.5..2.0> (e.g. /speed 1.2)"
                    status_style = "red"
            elif cmd == "/f0":
                try:
                    val = float(arg)
                    if val < 0.0 or val > 3.0:
                        raise ValueError("out of range")
                    state.f0_scale = val
                    status_msg = f"f0_scale set to {val:.2f}."
                    status_style = "cyan"
                except ValueError:
                    status_msg = "Usage: /f0 <0.0..3.0>"
                    status_style = "red"
            elif cmd == "/cfg":
                try:
                    val = float(arg)
                    if val < 0.5 or val > 4.0:
                        raise ValueError("out of range")
                    state.cfg_scale = val
                    status_msg = f"cfg_scale set to {val:.2f}."
                    status_style = "cyan"
                except ValueError:
                    status_msg = "Usage: /cfg <0.5..4.0>"
                    status_style = "red"
            elif cmd == "/nfe":
                try:
                    val = int(arg)
                    if val < 1 or val > 100:
                        raise ValueError("out of range")
                    state.nfe = val
                    status_msg = f"nfe set to {val}."
                    status_style = "cyan"
                except ValueError:
                    status_msg = "Usage: /nfe <1..100>"
                    status_style = "red"
            else:
                status_msg = f"Unknown command '{cmd}'. Type /help for options."
                status_style = "red"
            continue

        t0 = time.perf_counter()
        with console.status("[bold cyan]Synthesizing...[/]"):
            res = _synthesize_one(engine, line, state)
        wall = time.perf_counter() - t0
        wav = res["wav"]
        sr = int(res["sample_rate"])
        last_clip = (wav, sr, line)
        utterance_count += 1

        saved_name = "-"
        if state.auto_save:
            out_path = _auto_wav_path(state.save_dir, line)
            save_wav_24k_pcm16(out_path, wav, sample_rate=sr)
            saved_name = out_path.name

        history.append(
            HistoryItem(
                idx=utterance_count,
                text=line,
                audio_sec=float(res["audio_sec"]),
                elapsed_sec=wall,
                rtf=float(res["rtf"]),
                saved_name=saved_name,
            )
        )

        if state.live_play:
            ok, err = player.play(wav, sample_rate=sr, blocking=False)
            if ok:
                extra = f" | saved {saved_name}" if saved_name != "-" else " | /save to keep"
                status_msg = f"Playing ({res['audio_sec']:.2f}s audio, {wall:.2f}s synth, RTF {res['rtf']:.3f}){extra}"
                status_style = "green"
            else:
                status_msg = f"Synthesized OK, but audio playback failed: {err}"
                status_style = "red"
        else:
            extra = f" | saved {saved_name}" if saved_name != "-" else ""
            status_msg = f"Synthesized {res['audio_sec']:.2f}s in {wall:.2f}s (RTF {res['rtf']:.3f}, live play OFF){extra}"
            status_style = "yellow"

    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Standalone live-playback Rich TUI & CLI for Bommy (en-IN)."
    )
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face model repo ID.")
    p.add_argument("--model-dir", default=None, help="Optional local folder with ONNX bundle files.")
    p.add_argument("--text", default=None, help="One-shot mode: synthesize and play this text immediately.")
    p.add_argument("--save", default=None, help="One-shot mode: optional WAV path to also save.")
    p.add_argument("--save-dir", default=str(DEFAULT_SAVE_DIR), help="Directory for /save and --autosave.")
    p.add_argument("--autosave", action="store_true", help="Automatically save every utterance to --save-dir.")
    p.add_argument("--no-play", action="store_true", help="Disable live speaker playback.")
    p.add_argument("--preset", default="brisk", choices=sorted(PRESETS.keys()))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--speaker-id", type=int, default=0)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    console = Console()
    state = RuntimeState(
        threads=args.threads,
        speaker_id=args.speaker_id,
        seed=args.seed,
        live_play=not args.no_play,
        auto_save=bool(args.autosave),
        save_dir=Path(args.save_dir).expanduser().resolve(),
    )
    state.apply_preset(args.preset)

    model_dir, source_label = _resolve_model_dir(args, console)
    with console.status("[bold cyan]Loading ONNX graphs into memory..."):
        engine = OnnxTTSEngine(model_dir, intra_op_threads=state.threads)
    player = LiveAudioPlayer()

    if args.text is not None:
        res = _synthesize_one(engine, args.text, state)
        wav = res["wav"]
        sr = int(res["sample_rate"])
        saved_path: Path | None = None
        if args.save:
            saved_path = Path(args.save).expanduser().resolve()
            save_wav_24k_pcm16(saved_path, wav, sample_rate=sr)
        elif state.auto_save:
            saved_path = _auto_wav_path(state.save_dir, args.text)
            save_wav_24k_pcm16(saved_path, wav, sample_rate=sr)

        if state.live_play:
            ok, err = player.play(wav, sample_rate=sr, blocking=True)
            if not ok:
                console.print(f"[red]Audio playback error:[/] {err}")
        save_note = f" | saved={saved_path}" if saved_path else ""
        console.print(
            f"[green]OK[/] | audio={res['audio_sec']:.2f}s | synth={res['elapsed_sec']:.2f}s "
            f"| rtf={res['rtf']:.4f} | lexicon={engine.num_lexicon_entries}{save_note}"
        )
        return 0

    return _run_tui(engine, player, source_label, state, console)


if __name__ == "__main__":
    raise SystemExit(main())
