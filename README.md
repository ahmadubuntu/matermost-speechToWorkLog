# Mattermost Speech-to-WorkLog

Voice-driven work logging for Mattermost. Speak in Persian (with DevOps / data platform terminology), and the daemon transcribes locally with Whisper, parses task categories, and posts structured messages to a private Mattermost channel.

## Features

- **Local STT** — faster-whisper with Persian fine-tuned model (`fa-large` / `vhdm/whisper-large-fa-v1`), CUDA when available. Audio is never sent to a cloud STT API.
- **Choose model** — presets (`tiny`…`large-v3`) or a local path; offline mode with `local_files_only`
- **Wake / stop words** — openWakeWord ONNX models (custom trainable)
- **Technical vocabulary** — hotwords + fuzzy post-processing for Kubernetes, Helios, staging, etc.
- **Category parser** — extracts backlog/story labels and formats Mattermost messages
- **GNOME tray extension** — enable/disable from the system tray (GNOME Shell 50)
- **D-Bus API** — `com.matermost.WorkLog` for extension and external control
- **systemd user service** — auto-start on login
- **Debug pipeline logs** — recording → STT → Mattermost stages

## Quick start

### 1. Install

```bash
chmod +x scripts/*.sh
./scripts/install.sh
```

### 2. Configure Mattermost

Edit `~/.config/worklog-daemon/settings.toml`:

```toml
[mattermost]
url = "https://your-mattermost.example.com"
token = "your-personal-access-token"
channel_id = "your-private-channel-id"
```

Create a Personal Access Token in Mattermost: **Profile → Security → Personal Access Tokens**. Add the bot/user to your private channel.

### 3. Test Mattermost connection

```bash
./scripts/test_mattermost.sh "سلام، تست WorkLog"
```

### 4. Test manual recording (no wake word)

```bash
~/.local/share/worklog-daemon/venv/bin/python -m daemon.main record --duration 15
```

### 5. Run daemon + tray

```bash
systemctl --user start worklog-daemon
```

Enable the **WorkLog Tray** extension in GNOME Extensions. Click the microphone icon to toggle listening.

## Usage flow

1. Enable listening from the tray icon (green = idle, waiting for wake word)
2. Say your **wake word** (default: `helios`) → recording starts (red icon)
3. Speak your work log, e.g.:
   > بکلاگ گتوی، استوری هلیوس. کالکشن Helios رو روی stage ایجاد کردم
4. Say your **stop word** (default: `tamam`) → transcribe & post
5. Formatted message appears in Mattermost:

```
**بکلاگ گتوی** › **استوری Helios**
کالکشن Helios رو روی stage ایجاد کردم
```

## CLI commands

```bash
# List local STT model presets
python -m daemon.main list-models

# Run daemon with D-Bus (used by systemd)
python -m daemon.main run

# Start enabled immediately, offline (no model download)
python -m daemon.main --debug run --enable --model small --offline

# Manual record with debug pipeline logs
python -m daemon.main --debug record --duration 15 --model fa-large

# Test Mattermost
python -m daemon.main test-mattermost --message "test"
```

### Fully offline STT

Inference is always on-device. Download models once with the built-in downloader:

```bash
# See presets + approximate sizes
python -m daemon.main list-models

# Exact Hub size, destination, confirmation, then download
python -m daemon.main download-model fa-large
# or smaller smoke-test model:
python -m daemon.main download-model tiny
```

```toml
[stt]
model = "fa-large"
local_files_only = true
download_root = "models/whisper"
```

```bash
python -m daemon.main --debug record --duration 15 --model fa-large --offline
```

### Debug logs

Set `log_level = "debug"` in settings, or pass `--debug`. Pipeline markers:

- Recording started / finished
- Sending audio to STT model
- Received text from model
- Posting to Mattermost
- Posted to Mattermost

## Wake word training

Train custom ONNX models:

```bash
WAKE_PHRASE=helios STOP_PHRASE=tamam ./scripts/train-wake-word.sh
```

Or use [openwakeword.com](https://openwakeword.com/) and place models in `models/`.

## D-Bus API

| Method | Description |
|--------|-------------|
| `Enable()` | Start listening for wake word |
| `Disable()` | Stop listening |
| `Toggle()` | Enable or disable |
| `GetStatus()` | Returns `(state, message)` |
| `StatusChanged` signal | Emitted on state changes |

```bash
dbus-send --session --print-reply \
  --dest=com.matermost.WorkLog /com/matermost/WorkLog \
  com.matermost.WorkLog.GetStatus
```

## Project structure

```
daemon/           Python backend (audio, STT, parser, Mattermost, D-Bus)
extension/        GNOME Shell tray extension
config/           vocabulary, categories, settings template
systemd/          user service unit
scripts/          install, test, train-wake-word
tests/            unit tests
```

## Python version note

Ubuntu 26.04 ships Python 3.14. The `openwakeword` package installs with `--no-deps` (ONNX mode works; `tflite-runtime` has no 3.14 wheel). For best compatibility, use Python 3.12 in a venv.

If wake word ONNX models are not trained yet, set `mode = "vad"` in settings — speech starts recording, silence stops it.

## Hardware notes

- **GPU**: RTX 3050 Ti — uses `int8_float16` on CUDA; falls back to CPU `int8` if no GPU
- **Idle RAM**: ~200–400 MB (wake word only); Whisper loads lazily during transcribe
- Whisper model unloads after each post to free VRAM

## Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -v
```

## For AI agents / maintainers

Start with [`AGENTS.md`](AGENTS.md). Debug playbook: [`docs/DEBUG_CHEATSHEET.md`](docs/DEBUG_CHEATSHEET.md). Cursor loads `.cursor/rules/` automatically by topic.

## License

MIT
