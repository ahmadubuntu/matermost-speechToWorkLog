"""Wake and stop word detection using openWakeWord."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from daemon.config import WakeWordConfig

logger = logging.getLogger(__name__)


class WakeWordDetector:
    """Detects wake and stop phrases from microphone chunks."""

    def __init__(self, config: WakeWordConfig, root: Path) -> None:
        self._config = config
        self._root = root
        self._model = None
        self._wake_key: str | None = None
        self._stop_key: str | None = None
        self._load_attempted = False
        self._unavailable_reason: str | None = None

    def _resolve_model(self, relative: str) -> Path:
        path = Path(relative)
        if not path.is_absolute():
            path = self._root / path
        return path

    @property
    def unavailable_reason(self) -> str | None:
        """Human-readable reason models cannot be used (after probe)."""
        self.probe()
        return self._unavailable_reason

    def probe(self) -> bool:
        """Return True if ONNX wake/stop models are loadable. Never raises."""
        self._load()
        return self._model is not None

    def _load(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True

        try:
            from openwakeword.model import Model
        except ImportError as exc:
            # Common when install used --no-deps and requests/scipy are missing
            missing = getattr(exc, "name", None) or str(exc)
            self._unavailable_reason = (
                f"openwakeword import failed ({missing}). "
                f"In the daemon venv run: pip install -e '.[wake]' "
                f"or: pip install openwakeword --no-deps && pip install requests scipy scikit-learn onnxruntime"
            )
            logger.warning("%s", self._unavailable_reason)
            self._model = None
            return

        wake_path = self._resolve_model(self._config.wake_model)
        stop_path = self._resolve_model(self._config.stop_model)
        model_paths: list[str] = []
        wake_key = stop_key = None

        if wake_path.is_file():
            model_paths.append(str(wake_path))
            wake_key = wake_path.stem
        else:
            logger.warning("Wake model not found at %s", wake_path)

        if stop_path.is_file():
            model_paths.append(str(stop_path))
            stop_key = stop_path.stem
        else:
            logger.warning("Stop model not found at %s", stop_path)

        if not model_paths:
            self._unavailable_reason = (
                f"No wake/stop ONNX models (looked for {wake_path.name}, {stop_path.name}). "
                f"Train with scripts/train-wake-word.sh or set wake_word.mode = \"vad\""
            )
            logger.warning("%s", self._unavailable_reason)
            self._model = None
            return

        try:
            self._model = Model(
                wakeword_models=model_paths,
                inference_framework="onnx",
            )
            self._wake_key = wake_key
            self._stop_key = stop_key
            self._unavailable_reason = None
        except Exception as exc:
            self._unavailable_reason = f"Failed loading wake models: {exc}"
            logger.warning("%s", self._unavailable_reason)
            self._model = None

    @property
    def available(self) -> bool:
        return self.probe()

    def process_chunk(self, audio: np.ndarray) -> str | None:
        """Return 'wake', 'stop', or None."""
        self._load()
        if self._model is None:
            return None

        # openWakeWord expects int16 PCM
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        predictions = self._model.predict(pcm)

        threshold = 1.0 - self._config.sensitivity
        for name, score in predictions.items():
            if score < threshold:
                continue
            if self._wake_key and name == self._wake_key:
                logger.debug("Wake word detected (score=%.3f)", score)
                return "wake"
            if self._stop_key and name == self._stop_key:
                logger.debug("Stop word detected (score=%.3f)", score)
                return "stop"
        return None

    def process_text_fallback(self, text: str) -> str | None:
        """Fallback when ONNX models are unavailable — match transcribed text."""
        normalized = text.strip().lower()
        wake = self._config.wake_phrase.lower()
        stop = self._config.stop_phrase.lower()
        if stop in normalized:
            return "stop"
        if wake in normalized:
            return "wake"
        return None
