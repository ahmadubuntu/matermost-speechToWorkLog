#!/usr/bin/env bash
# Train custom openWakeWord ONNX models for wake and stop phrases.
# Needs PyTorch + pronouncing (heavy). Easier alternative: use mode = "phrase" in settings.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${VENV:-$HOME/.local/share/worklog-daemon/venv}"
PYTHON="${VENV}/bin/python"
MODELS_DIR="$ROOT/models"

WAKE_PHRASE="${WAKE_PHRASE:-helios}"
STOP_PHRASE="${STOP_PHRASE:-tamam}"

mkdir -p "$MODELS_DIR"

if [[ ! -x "$PYTHON" ]]; then
  PYTHON=python3
fi

echo "==> Checking openWakeWord training dependencies"
if ! "$PYTHON" -c "from openwakeword.train import train_model" 2>/dev/null; then
  echo "Training deps missing (need torch + pronouncing)."
  echo "Install in the daemon venv:"
  echo "  $PYTHON -m pip install torch pronouncing"
  echo ""
  echo "Or skip ONNX and use phrase mode in ~/.config/worklog-daemon/settings.toml:"
  echo '  mode = "phrase"'
  echo "  wake_phrase = \"${WAKE_PHRASE}\""
  echo "  stop_phrase = \"${STOP_PHRASE}\""
  echo ""
  echo "Online training: https://openwakeword.com/ → download ONNX to models/"
  exit 1
fi

train_one() {
  local phrase="$1"
  local kind="$2"
  local out="$MODELS_DIR/${kind}_${phrase// /_}.onnx"
  echo "==> Training ${kind} model for: ${phrase}"
  "$PYTHON" - "$ROOT" "$phrase" "$kind" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
phrase = sys.argv[2]
kind = sys.argv[3]
out = root / "models" / f"{kind}_{phrase.replace(' ', '_')}.onnx"

from openwakeword.train import train_model

train_model(
    target_phrase=phrase,
    output_path=str(out),
    n_samples=1000,
)
print(f"Saved model: {out}")
PY
}

train_one "$WAKE_PHRASE" wake
train_one "$STOP_PHRASE" stop

echo ""
echo "Update ~/.config/worklog-daemon/settings.toml:"
echo "  mode = \"openwakeword\""
echo "  wake_model = \"models/wake_${WAKE_PHRASE}.onnx\""
echo "  stop_model = \"models/stop_${STOP_PHRASE}.onnx\""
echo "Then: systemctl --user restart worklog-daemon"
