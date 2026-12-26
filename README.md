# Bommy

## Introduction

**Bommy** is a standalone, zero-PyTorch live-playback terminal UI (TUI) and CLI for Indian English (`en-IN`) text-to-speech. It automatically fetches the final FP32 ONNX bundle from Hugging Face (`RahulPi/Bommy`) or loads a local directory, synthesizes 24 kHz speech offline on CPU, and streams PCM16 audio straight to your speakers without cluttering disk — saving clips only when you ask (`/save` or `/autosave`).

## TUI & Model Overview

The TUI and model summary information and architecture diagram are as follows:

<div align="center">
<table align="center" style="display: table; width: auto; margin: 0 auto;">
  <thead>
    <tr>
      <th>Component</th>
      <th>Bommy TUI</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Interface</td><td>Interactive <code>rich</code> dashboard with <code>readline</code> history + one-shot CLI</td></tr>
    <tr><td>Live Playback</td><td>In-memory raw PCM16 stdin pipe (<code>pw-play</code> → <code>paplay</code> → <code>aplay</code> → <code>ffplay</code> → <code>afplay</code>)</td></tr>
    <tr><td>Disk Saving</td><td>Optional (OFF by default); <code>/save [name]</code> or <code>/autosave</code></td></tr>
    <tr><td>Presets</td><td><code>brisk</code> (default), <code>natural</code>, <code>calm</code> + live tuning (<code>/speed</code>, <code>/f0</code>, <code>/cfg</code>, <code>/nfe</code>)</td></tr>
    <tr><td>Runtime Stack</td><td>Zero PyTorch / transformers (<code>onnxruntime</code>, <code>numpy</code>, <code>scipy</code>, <code>tokenizers</code>, <code>cmudict</code>)</td></tr>
    <tr><td>Model Source</td><td>Private HF repo <code>RahulPi/Bommy</code> (auto-cached) or local <code>--model-dir</code> / <code>./model</code></td></tr>
    <tr><td>Architecture</td><td>Matcha-ALBERT-Vocos V3 — 38.11M ONNX params (24.58M acoustic + 13.53M frozen Vocos)</td></tr>
    <tr><td>Audio Format</td><td>24 kHz mono PCM16, 100-bin mel, <code>n_fft=1024</code>, <code>hop=256</code></td></tr>
    <tr><td>ONNX Bundle Size</td><td>148.07 MB (FP32, opset 17)</td></tr>
    <tr><td>Frontend &amp; Guards</td><td>1,747 Indian English IPA overrides, context heteronyms (e.g. <code>live</code>), syllable-split <code>Bommy</code>, onset/duration/F0 clamps</td></tr>
    <tr><td>CPU Benchmark</td><td>Mean RTF <code>0.1587</code> (<code>p95 0.1750</code> / <code>max 0.1874</code> — <code>6.3×</code> real-time), load <code>0.425 s</code>, peak RSS <code>424.2 MB</code></td></tr>
  </tbody>
</table>
</div>

![Bommy Architecture](architecture.png)

## Setup

```bash
git clone https://github.com/RahulGPi/Bommy.git
cd Bommy
pip install -r requirements.txt
```

- **Private HF repo auth:** Run `huggingface-cli login` once (or pass `--model-dir /path/to/bundle`, or place the bundle files directly inside `./model/`).
- **System audio player:** Linux needs one of `pw-play` (PipeWire), `paplay` (PulseAudio), `aplay` (ALSA), or `ffplay` (FFmpeg); macOS falls back to `afplay`.

## Usage

```bash
# Interactive TUI (default: live playback ON, auto-save OFF)
python app.py

# Interactive TUI with auto-save enabled
python app.py --autosave --save-dir ./outputs

# Load from a local ONNX bundle instead of Hugging Face
python app.py --model-dir /path/to/bundle

# One-shot CLI playback (optionally also save WAV or disable speaker playback)
python app.py --text "Hi, I am Bommy, and I live in Bengaluru!"
python app.py --text "Hello there!" --save hello.wav --no-play
```

## TUI Commands

| Command | Description |
| --- | --- |
| `<any text>` | Synthesize and play immediately on the spot (non-blocking) |
| `/save [name]` | Save the last spoken clip into `save_dir` (auto-named if omitted) |
| `/autosave` | Toggle automatic WAV saving for every utterance |
| `/replay` | Replay the last spoken clip from memory |
| `/stop` | Stop active playback immediately |
| `/play` | Toggle live speaker playback on/off |
| `/speed <x>` | Set speaking speed (`0.25 < x <= 3.0`, sets `length_scale = 1 / x`) |
| `/f0 <x>` | Adjust pitch variation (`0.0 <= f0_scale <= 3.0`) |
| `/cfg <x>` | Adjust Classifier-Free Guidance strength (`0.5 <= cfg_scale <= 4.0`) |
| `/nfe <n>` | Set flow-matching ODE steps (`1 <= nfe <= 100`) |
| `/preset <brisk\|natural\|calm>` | Switch prosody preset |
| `/clear` | Clear the recent utterances table |
| `/help` | Show command summary in the status bar |
| `/quit` | Exit (aliases: `/exit`, `/q`) |

Pressing `Ctrl+C` stops active playback if audio is playing; pressing it again exits cleanly.

## Presets

| Preset | `length_scale` | `pause_scale` | `min_vowel_frames` | `f0_scale` | `energy_scale` | `cfg_scale` | `temperature` | `nfe` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `brisk` *(default)* | `0.84` | `0.70` | `4` | `1.35` | `1.15` | `1.30` | `0.62` | `24` |
| `natural` | `0.95` | `0.85` | `4` | `1.20` | `1.10` | `1.30` | `0.65` | `24` |
| `calm` | `1.05` | `1.00` | `4` | `1.05` | `1.00` | `1.25` | `0.60` | `24` |

## CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--repo-id` | `RahulPi/Bommy` | Hugging Face model repository ID |
| `--model-dir` | `None` | Local folder containing the ONNX bundle files |
| `--text` | `None` | One-shot mode: synthesize and play this text immediately |
| `--save` | `None` | One-shot mode: optional WAV output path |
| `--save-dir` | `./outputs` | Directory used by `/save` and `--autosave` |
| `--autosave` | `False` | Automatically save every utterance as a timestamped WAV |
| `--no-play` | `False` | Disable live speaker playback |
| `--preset` | `brisk` | Initial prosody preset (`brisk`, `natural`, `calm`) |
| `--threads` | `4` | ONNX Runtime CPU `intra_op` thread count |
| `--speaker-id` | `0` | Speaker embedding index |
| `--seed` | `None` | Optional deterministic RNG seed |

## License

Released under the **MIT + No Capture License (MITNC-1.1)** (`LicenseRef-MITNC-1.1`). See [LICENSE](LICENSE) for full terms.
