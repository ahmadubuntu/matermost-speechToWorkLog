#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="${WORKLOG_CONFIG:-$HOME/.config/worklog-daemon/settings.toml}"
MESSAGE="${1:-🎙️ WorkLog test message}"

if [[ ! -f "$CONFIG" ]]; then
  echo "Config not found: $CONFIG"
  echo "Copy config/settings.example.toml to $CONFIG and fill in values."
  exit 1
fi

cd "$ROOT"
PYTHON="${ROOT}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON=python3
fi

exec "$PYTHON" -m daemon.main --config "$CONFIG" test-mattermost --message "$MESSAGE"
