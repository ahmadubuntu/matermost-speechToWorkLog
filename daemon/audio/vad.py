"""Voice activity detection — energy gate for live audio + Silero for trim."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class VoiceActivityDetector:
    """Live speech uses RMS energy (reliable on short chunks).

    Silero via faster-whisper is used for post-record silence trimming; on
    ~80ms streaming windows it often returns no timestamps even when speech is
    clearly present, which previously blocked VAD wake mode entirely.
    """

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

    @staticmethod
    def rms(audio: np.ndarray) -> float:
        if audio.size == 0:
            return 0.0
        a = audio.astype(np.float32, copy=False)
        return float(np.sqrt(np.mean(np.square(a))))

    def energy_threshold(self, sensitivity: float = 0.5) -> float:
        """Map wake_word.sensitivity (0..1, higher = more sensitive) → RMS gate."""
        s = min(max(float(sensitivity), 0.05), 0.95)
        # sensitivity 0.5 → ~0.035 ; 0.8 → ~0.014 ; 0.3 → ~0.056
        return max(0.012, 0.07 * (1.0 - s))

    def has_speech(
        self,
        audio: np.ndarray,
        threshold: float = 0.5,
        *,
        sensitivity: float = 0.5,
    ) -> bool:
        if audio.size == 0:
            return False
        energy = self.rms(audio)
        gate = self.energy_threshold(sensitivity)
        if energy >= gate:
            return True

        # Quiet audio: try Silero only on longer windows (≥250ms)
        if audio.size < int(self._sample_rate * 0.25):
            return False
        try:
            return len(self._timestamps(audio, threshold=min(threshold, 0.4))) > 0
        except Exception:
            logger.debug("VAD has_speech Silero failed; energy=%.4f gate=%.4f", energy, gate)
            return False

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

    def trim_silence(
        self,
        audio: np.ndarray,
        threshold: float = 0.5,
        *,
        pad_ms: int = 400,
        min_silence_ms: int = 500,
    ) -> np.ndarray:
        if audio.size == 0:
            return audio
        try:
            self._ensure()
            options = self._VadOptions(
                threshold=threshold,
                min_speech_duration_ms=100,
                min_silence_duration_ms=min_silence_ms,
                speech_pad_ms=pad_ms,
            )
            timestamps = self._get_speech_timestamps(
                audio.astype(np.float32, copy=False),
                options,
                sampling_rate=self._sample_rate,
            )
        except Exception:
            logger.warning("VAD trim failed; using raw audio", exc_info=True)
            return audio
        if not timestamps:
            logger.info("VAD found no speech segments; keeping original audio")
            return audio
        parts = [audio[int(ts["start"]): int(ts["end"])] for ts in timestamps]
        return np.concatenate(parts).astype(np.float32, copy=False)

    @staticmethod
    def normalize(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
        """Peak-normalize so quiet mic input uses more of the model's dynamic range."""
        if audio.size == 0:
            return audio
        a = audio.astype(np.float32, copy=False)
        mx = float(np.max(np.abs(a)))
        if mx < 1e-6:
            return a
        return (a / mx) * peak
