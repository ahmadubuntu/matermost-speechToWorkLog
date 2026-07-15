# Agent guide — Mattermost Speech-to-WorkLog

Read this before exploring the repo. Version: **0.3.0**. Repo: https://github.com/ahmadubuntu/matermost-speechToWorkLog

## What this is

Laptop daemon: **Persian speech → local faster-whisper → category parse → Mattermost private channel**. No cloud STT. GNOME tray talks to the daemon over D-Bus.

## Layout (read these first)

| Path | Role |
|------|------|
| `daemon/main.py` | CLI: `run`, `record`, `list-models`, `download-model`, `list-channels`, `test-mattermost` |
| `daemon/state_machine.py` | Idle → recording → STT → post; VAD/wake loop |
| `daemon/stt/transcriber.py` | Whisper load/transcribe, garbage reject, quality knobs |
| `daemon/stt/models.py` | Presets (`fa-large` → `SadeghK/whisper-large-v3-turbo-ct2`) |
| `daemon/stt/vocabulary.py` | Hotwords prompt + fuzzy/alias post-process |
| `daemon/parser/category_parser.py` | Categories + Mattermost message format |
| `daemon/mattermost/client.py` | REST v4; no retry on 403/401 |
| `daemon/config.py` | Config + `STT_QUALITY_PROFILES` |
| `config/categories.yaml` | **Phonetic aliases** (Whisper misspellings → canonical terms) |
| `config/vocabulary.txt` | Tech word list |
| `config/settings.example.toml` | Template only — real secrets live elsewhere |
| `extension/` | GNOME Shell 50 tray |
| `systemd/worklog-daemon.service` | User service |

Runtime config (NOT in git): `~/.config/worklog-daemon/settings.toml`  
Logs/history: `~/.local/share/worklog-daemon/`  
Models cache: `models/whisper/` (gitignored)

## Environment

- Prefer **`.venv/bin/python`** (system Python lacks deps).
- Host: Ubuntu 26.04, Python 3.14, **RTX 3050 Ti 4GB**, 64GB RAM.
- Mattermost host used in setup: `goft.charisma.ir` (do not commit tokens).

## Pipeline

```
mic → wake/VAD → record → Transcriber → VocabularyProcessor → CategoryParser → MattermostClient.post_message
```

Default quality: clean first pass (`use_hotwords=false`, `use_initial_prompt=false`). Fix tech terms via **aliases in `categories.yaml`**, not long Whisper prompts.

## Quick verify commands

```bash
.venv/bin/python -m daemon.main list-models
.venv/bin/python -m daemon.main list-channels
.venv/bin/python -m daemon.main test-mattermost --message "ping"
.venv/bin/python -m daemon.main --debug record --duration 15 --model fa-large --offline --quality max_vram
.venv/bin/pytest tests/ -v
```

## Open work / likely next fixes

1. Grow `config/categories.yaml` aliases whenever Whisper invents new misspellings.
2. Train wake/stop ONNX (`scripts/train-wake-word.sh`) or keep `wake_word.mode = "vad"` (default). If mode is `openwakeword` but deps/models are missing, the daemon **auto-falls back to VAD** instead of tray Error.
3. Polish GNOME extension install / preferences UI.
4. STT quality tuning under 4GB VRAM (OOM → auto float16 fallback already exists).

## Hard rules for agents

- **Never commit** `settings.toml`, tokens, or model binaries.
- Do **not** re-enable long `initial_prompt` / hotwords by default — they caused Persian garbage (`ه می‌هاید`, etc.).
- Prefer aliases over prompt hacks for MySQL/Postgres/ES/Kafka/….
- Match existing style; small focused diffs; run pytest after parser/config/STT changes.
- Cursor rules: `.cursor/rules/` (auto-attached by topic).
