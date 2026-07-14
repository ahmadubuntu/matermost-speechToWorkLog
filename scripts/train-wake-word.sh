#!/usr/bin/env bash
# Train custom openWakeWord ONNX models for wake and stop phrases.
# Requires: pip install openwakeword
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

echo "==> Training wake word model for: $WAKE_PHRASE"
"$PYTHON" - "$ROOT" "$WAKE_PHRASE" wake <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
phrase = sys.argv[2]
kind = sys.argv[3]
out = root / "models" / f"{kind}_{phrase.replace(' ', '_')}.onnx"

try:
    from openwakeword.train import train_model
except ImportError:
    print("openwakeword training module not available in this version.")
    print("Use https://openwakeword.com/ to train online, then place ONNX in models/")
    sys.exit(0)

train_model(
    target_phrase=phrase,
    output_path=str(out),
    n_samples=1000,
)
print(f"Saved model: {out}")
PY

echo "==> Training stop word model for: $STOP_PHRASE"
"$PYTHON" - "$ROOT" "$STOP_PHRASE" stop <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
phrase = sys.argv[2]
kind = sys.argv[3]
out = root / "models" / f"{kind}_{phrase.replace(' ', '_')}.onnx"

try:
    from openwakeword.train import train_model
except ImportError:
    print("openwakeword training module not available — use openwakeword.com")
    sys.exit(0)

train_model(
    target_phrase=phrase,
    output_path=str(out),
    n_samples=1000,
)
print(f"Saved model: {out}")
PY

echo ""
echo "Update config/settings.toml:"
echo "  wake_model = \"models/wake_${WAKE_PHRASE}.onnx\""
echo "  stop_model = \"models/stop_${STOP_PHRASE}.onnx\""
