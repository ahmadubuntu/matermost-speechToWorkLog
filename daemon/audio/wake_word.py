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

    def _resolve_model(self, relative: str) -> Path:
        path = Path(relative)
        if not path.is_absolute():
            path = self._root / path
        return path

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from openwakeword.model import Model
        except ImportError as exc:
            raise RuntimeError(
                "openwakeword is required for wake word detection. "
                "Install with: pip install openwakeword"
            ) from exc

        wake_path = self._resolve_model(self._config.wake_model)
        stop_path = self._resolve_model(self._config.stop_model)
        model_paths: list[str] = []
        wake_key = stop_key = None

        if wake_path.is_file():
            model_paths.append(str(wake_path))
            wake_key = wake_path.stem
        else:
            logger.warning("Wake model not found at %s — using text fallback", wake_path)

        if stop_path.is_file():
            model_paths.append(str(stop_path))
            stop_key = stop_path.stem
        else:
            logger.warning("Stop model not found at %s — using text fallback", stop_path)

        if model_paths:
            self._model = Model(
                wakeword_models=model_paths,
                inference_framework="onnx",
            )
            self._wake_key = wake_key
            self._stop_key = stop_key
        else:
            self._model = None

    @property
    def available(self) -> bool:
        self._load()
        return self._model is not None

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
