# Bommy — Standalone Live TUI

Self-contained, zero-PyTorch terminal app that downloads the final ONNX bundle from the private Hugging Face repo `RahulPi/Bommy` (or loads a local `--model-dir`) and plays 24 kHz audio immediately on the spot without cluttering disk. Saving is optional (`/save` or `/autosave`).

## Setup

```bash
pip install -r requirements.txt
# System audio player (Linux): pw-play (PipeWire), paplay (PulseAudio), aplay (ALSA), or ffplay
```

If pulling from the private HF repo, log in once via `huggingface-cli login` (or pass `--model-dir /path/to/bundle`).

## Run

```bash
# Interactive TUI (default: live playback ON, auto-save OFF)
python app.py

# Interactive TUI with auto-save enabled
python app.py --autosave --save-dir ./outputs

# One-shot CLI playback (optional --save out.wav)
python app.py --text "Arre yaar, did you reach Koramangala yet?"
```

## TUI Commands

| Command | Description |
| --- | --- |
| `<any text>` | Synthesize and play immediately on the spot |
| `/save [name]` | Save the last spoken clip into `save_dir` |
| `/autosave` | Toggle automatic WAV saving for every utterance |
| `/replay` | Replay the last spoken clip from memory |
| `/stop` | Stop active playback immediately |
| `/play` | Toggle live speaker playback on/off |
| `/speed <x>` | Set speaking speed (`length_scale = 1/x`) |
| `/f0 <x>` | Adjust pitch variation (`f0_scale`) |
| `/cfg <x>` | Adjust CFG guidance strength (`cfg_scale`) |
| `/nfe <n>` | Set flow-matching ODE steps (`nfe`) |
| `/preset <brisk\|natural\|calm>` | Switch prosody preset |
| `/clear` | Clear history table |
| `/help` | Show command summary |
| `/quit` | Exit |
