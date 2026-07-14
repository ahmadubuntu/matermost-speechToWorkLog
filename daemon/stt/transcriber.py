"""faster-whisper transcription wrapper with Persian model support."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from daemon.config import SttConfig
from daemon.stt.vocabulary import VocabularyProcessor

logger = logging.getLogger(__name__)


class Transcriber:
    def __init__(self, config: SttConfig, root: Path) -> None:
        self._config = config
        self._root = root
        self._model = None
        self._vocabulary = VocabularyProcessor(config.vocabulary_file, root)

    def _resolve_device(self) -> tuple[str, str]:
        device = self._config.device
        compute = self._config.compute_type
        if device == "auto":
            try:
                import ctranslate2

                if ctranslate2.get_cuda_device_count() > 0:
                    return "cuda", compute
            except Exception:
                pass
            return "cpu", "int8"
        if device == "cpu":
            return "cpu", "int8"
        return device, compute

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        device, compute_type = self._resolve_device()
        logger.info("Loading Whisper model %s on %s (%s)", self._config.model, device, compute_type)
        try:
            self._model = WhisperModel(
                self._config.model,
                device=device,
                compute_type=compute_type,
            )
        except Exception as exc:
            logger.warning("Failed to load %s: %s — falling back to large-v3-turbo", self._config.model, exc)
            self._model = WhisperModel("large-v3-turbo", device=device, compute_type=compute_type)
        return self._model

    def unload(self) -> None:
        self._model = None

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        if audio.size == 0:
            return ""

        model = self._ensure_model()
        hotwords = self._vocabulary.hotwords_prompt()
        initial_prompt = self._vocabulary.initial_prompt()

        segments, _info = model.transcribe(
            audio,
            language=self._config.language,
            beam_size=5,
            vad_filter=True,
            initial_prompt=initial_prompt or None,
            hotwords=hotwords or None,
            condition_on_previous_text=True,
        )
        text = " ".join(segment.text.strip() for segment in segments)
        text = self._vocabulary.post_process(text)
        logger.info("Transcribed: %s", text[:120])
        return text.strip()
