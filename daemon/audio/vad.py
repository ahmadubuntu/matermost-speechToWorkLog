"""Voice activity detection using Silero VAD via faster-whisper."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class VoiceActivityDetector:
    """Thin wrapper around faster-whisper's Silero VAD utilities."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self._sample_rate = sample_rate
        self._ready = False

    def _ensure(self) -> None:
        if self._ready:
            return
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        self._VadOptions = VadOptions
        self._get_speech_timestamps = get_speech_timestamps
        self._ready = True

    def _timestamps(self, audio: np.ndarray, threshold: float = 0.5) -> list[dict]:
        self._ensure()
        options = self._VadOptions(
            threshold=threshold,
            min_speech_duration_ms=100,
            min_silence_duration_ms=300,
            speech_pad_ms=200,
        )
        return self._get_speech_timestamps(
            audio.astype(np.float32, copy=False),
            options,
            sampling_rate=self._sample_rate,
        )

    def has_speech(self, audio: np.ndarray, threshold: float = 0.5) -> bool:
        if audio.size == 0:
            return False
        # Silero needs at least one window (~512 samples)
        if audio.size < 512:
            return float(np.abs(audio).mean()) > 0.01
        try:
            return len(self._timestamps(audio, threshold=threshold)) > 0
        except Exception:
            logger.debug("VAD has_speech failed; using energy fallback", exc_info=True)
            return float(np.abs(audio).mean()) > 0.01

    def trim_silence(self, audio: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        if audio.size == 0:
            return audio
        try:
            timestamps = self._timestamps(audio, threshold=threshold)
        except Exception:
            logger.warning("VAD trim failed; using raw audio", exc_info=True)
            return audio
        if not timestamps:
            # Keep original audio — Whisper's own vad_filter can still help
            logger.info("VAD found no speech segments; keeping original audio")
            return audio
        parts = [audio[int(ts["start"]): int(ts["end"])] for ts in timestamps]
        return np.concatenate(parts).astype(np.float32, copy=False)
