# android-monitor

A suite of tools for monitoring Android device hardware (CPU/GPU/NPU, memory, thermal) and on-device LLM performance over ADB.

## Tools

| Tool | Description |
|------|-------------|
| **llmdash.py** | Textual TUI dashboard: phase timeline, bottleneck meters (compute/memory/thermal/paging), per-core frequency bars, GPU/NPU sparklines, thread groups, and plain-language advice. |
| **llmtop.py** | Low-overhead ADB hardware/LLM sampler with cached thermal zones & zero-fork builtins. Curses UI with `--once` for a 2s snapshot, CSV logging (`--log`). |
| **llmtui.py** | Curses TUI: top pane shows CPU/RSS/thermal sparklines, bottom pane tails logcat (regex filter) so you see per-iteration tok/s next to the thermal curve that produced it. |
| **llmbench.py** | Headless benchmark harness: fixed-duration run, records monitor CSV + logcat, parses app `[llmBench]`/`[llmEngine]` lines, writes `summary.json`/`.md`, supports `compare` subcommand. |
| **hwtop.py** | btop-style live CPU/GPU/NPU view (curses). `--once` prints a snapshot. |
| **hwmon.sh** | Minimal Zsh one-liner: GPU busy %, per-core MHz, NSP/GPU temps, memory. |

## Quickstart

```bash
# Install deps
pip install -r requirements.txt

# Set device serial (optional if only one device connected)
export ANDROID_SERIAL=abc123

# Run the Textual dashboard (recommended)
python3 llmdash.py --pkg com.example.app

# Or the curses samplers
python3 llmtop.py --pkg com.example.app --once
python3 llmtui.py -p com.example.app
python3 hwtop.py --once

# Benchmark
python3 llmbench.py run --out ./runs --label test1 --pkg com.example.app --duration 60
python3 llmbench.py compare ./runs/test1 --md compare.md
```

### Usage examples

```bash
# Explicit serial/pkg
python3 llmdash.py abc123 --pkg com.example.app --interval 1

# Via environment (auto-detects single device if empty)
ANDROID_SERIAL=abc123 python3 llmtop.py --pkg com.example.app --log out.csv

# hwmon.sh (Zsh)
./hwmon.sh abc123 10
./hwmon.sh  # uses ANDROID_SERIAL or auto
```

All tools read `ANDROID_SERIAL` and `ANDROID_PKG` environment variables as defaults. When `ANDROID_SERIAL` is empty, ADB auto-selects the single connected device.

## Requirements

- Python 3.10+
- `adb` in PATH with a device authorized (`adb devices` shows `device`)
- `rich`, `textual` (via `requirements.txt`)

## License

MIT
