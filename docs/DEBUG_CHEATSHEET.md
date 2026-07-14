# Debug cheatsheet

Token-cheap playbook when something breaks. Prefer this over re-reading the whole tree.

## 1. Classify the failure

| Layer | How to tell | First command / file |
|-------|-------------|----------------------|
| Mattermost | Auth/post errors, 401/403 | `list-channels`, `test-mattermost` · `daemon/mattermost/client.py` |
| STT garbage / empty | Logs show nonsense or reject | `--debug record` · `daemon/stt/transcriber.py` |
| Wrong tech term | Readable Persian but wrong product name | `config/categories.yaml` aliases |
| Mic / silence | No audio / cutting early | `daemon/audio/*`, VAD settings |
| Daemon / tray | Icon dead, no D-Bus | `systemctl --user status worklog-daemon`, `dbus-send` GetStatus |

## 2. STT one-liner

```bash
.venv/bin/python -m daemon.main --debug record \
  --duration 15 --model fa-large --offline --quality max_vram
```

Look for pipeline markers: recording → STT → received text → Mattermost.

## 3. Alias add (most common STT “fix”)

Whisper writes `فوسکرس` instead of PostgreSQL:

```yaml
# config/categories.yaml
aliases:
  "فوسکرس": "PostgreSQL"
```

Longest-match wins. Re-run parser tests: `.venv/bin/pytest tests/test_parser.py -v`

## 4. VRAM / OOM

Laptop GPU is **4GB**. Prefer `quality` or `balanced`; `max_vram` uses float32 and may OOM → expect float16 fallback. Do not “fix” OOM by enabling huge prompts.

## 5. Secrets check

```bash
# Confirm channel without printing token
.venv/bin/python -m daemon.main list-channels
```

If configured ID is missing from the list, update `channel_id` in `~/.config/worklog-daemon/settings.toml`.

## 6. Where not to dig

- Do not reimplement cloud STT.
- Do not enlarge Whisper `initial_prompt` for vocabulary — use aliases.
- Do not commit runtime settings or `models/whisper/`.
