#!/usr/bin/env bash
# Install worklog daemon, Python venv, systemd user service, and GNOME extension.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$HOME/.local/share/worklog-daemon/venv}"
CONFIG_DIR="$HOME/.config/worklog-daemon"
CONFIG_FILE="$CONFIG_DIR/settings.toml"
EXT_UUID="worklog-tray@matermost-speech"
EXT_TARGET="$HOME/.local/share/gnome-shell/extensions/$EXT_UUID"
SERVICE_DIR="$HOME/.config/systemd/user"
SERVICE_FILE="$SERVICE_DIR/worklog-daemon.service"

echo "==> Installing system packages (may prompt for sudo)"
sudo apt-get update -qq
sudo apt-get install -y \
  python3-venv python3-pip \
  portaudio19-dev libsndfile1 \
  gnome-shell-extension-prefs \
  libnotify-bin

echo "==> Creating Python virtualenv at $VENV_DIR"
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --upgrade pip wheel
pip install -e "$ROOT"
# openwakeword has no Py3.14 wheel for tflite-runtime; ONNX mode works with --no-deps
pip install openwakeword --no-deps 2>/dev/null || true

echo "==> Setting up config"
mkdir -p "$CONFIG_DIR"
if [[ ! -f "$CONFIG_FILE" ]]; then
  cp "$ROOT/config/settings.example.toml" "$CONFIG_FILE"
  echo "Created $CONFIG_FILE — edit Mattermost URL, token, and channel_id."
fi

mkdir -p "$HOME/.local/share/worklog-daemon/history"
mkdir -p "$ROOT/models"

echo "==> Installing GNOME Shell extension"
mkdir -p "$EXT_TARGET"
cp "$ROOT/extension/extension.js" "$EXT_TARGET/"
cp "$ROOT/extension/metadata.json" "$EXT_TARGET/"
cp "$ROOT/extension/stylesheet.css" "$EXT_TARGET/"
gnome-extensions enable "$EXT_UUID" 2>/dev/null || true

echo "==> Installing systemd user service"
mkdir -p "$SERVICE_DIR"
sed "s|%h|$HOME|g" "$ROOT/systemd/worklog-daemon.service" > "$SERVICE_FILE"
# Point ExecStart to installed venv
sed -i "s|\.local/share/worklog-daemon/venv|$VENV_DIR|g" "$SERVICE_FILE"

systemctl --user daemon-reload
systemctl --user enable worklog-daemon.service

echo ""
echo "Installation complete."
echo ""
echo "Next steps:"
echo "  1. Edit $CONFIG_FILE with your Mattermost credentials"
echo "  2. Test Mattermost:  $ROOT/scripts/test_mattermost.sh"
echo "  3. Test recording:    $VENV_DIR/bin/python -m daemon.main record --duration 10"
echo "  4. Start daemon:      systemctl --user start worklog-daemon"
echo "  5. Toggle from GNOME tray icon (microphone)"
echo ""
echo "Train custom wake/stop words: $ROOT/scripts/train-wake-word.sh"
