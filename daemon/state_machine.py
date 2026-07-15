"""Daemon state machine orchestrating audio → STT → Mattermost pipeline."""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

import numpy as np

from daemon.audio.capture import AudioCapture
from daemon.audio.vad import VoiceActivityDetector
from daemon.audio.wake_word import WakeWordDetector
from daemon.config import AppConfig
from daemon.mattermost.client import MattermostClient
from daemon.parser.category_parser import CategoryParser
from daemon.stt.transcriber import Transcriber

logger = logging.getLogger(__name__)


class DaemonState(str, Enum):
    DISABLED = "disabled"
    IDLE = "idle"
    RECORDING = "recording"
    TRANSCRIBING = "transcribing"
    POSTING = "posting"
    ERROR = "error"


@dataclass
class StateChange:
    state: DaemonState
    message: str = ""
    timestamp: float = field(default_factory=time.time)


class WorkLogDaemon:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._state = DaemonState.DISABLED
        self._state_message = ""
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._record_stop = threading.Event()
        self._listener_thread: threading.Thread | None = None
        self._recording_buffer: list[np.ndarray] = []

        self._capture = AudioCapture(config.audio)
        self._vad = VoiceActivityDetector(config.audio.sample_rate)
        self._wake = WakeWordDetector(config.wake_word, config.root)
        self._transcriber = Transcriber(config.stt, config.root)
        self._parser = CategoryParser(config.parser.categories_file, config.root)
        self._mattermost = MattermostClient(config.mattermost)
        self._listeners: list[callable] = []
        # Resolved at enable-time: may fall back from openwakeword → vad
        self._active_wake_mode: str = config.wake_word.mode

        config.history_path.mkdir(parents=True, exist_ok=True)

    @property
    def state(self) -> DaemonState:
        with self._lock:
            return self._state

    @property
    def state_message(self) -> str:
        with self._lock:
            return self._state_message

    def add_listener(self, callback: callable) -> None:
        self._listeners.append(callback)

    def _set_state(self, state: DaemonState, message: str = "") -> None:
        with self._lock:
            self._state = state
            self._state_message = message
        change = StateChange(state=state, message=message)
        for listener in self._listeners:
            try:
                listener(change)
            except Exception:
                logger.exception("State listener failed")

    def _resolve_wake_mode(self) -> str:
        """Pick wake mode for this session; auto-fallback when OWW isn't usable."""
        configured = (self._config.wake_word.mode or "phrase").strip().lower()
        if configured in {"vad", "phrase"}:
            return configured
        if configured != "openwakeword":
            return "phrase"
        if self._wake.probe():
            return "openwakeword"
        reason = self._wake.unavailable_reason or "openwakeword unavailable"
        logger.warning(
            "Wake mode openwakeword not usable — falling back to phrase mode. %s",
            reason,
        )
        return "phrase"

    @staticmethod
    def _normalize_phrase_text(text: str) -> str:
        t = (text or "").replace("\u200c", " ")
        return re.sub(r"\s+", " ", t).strip().lower()

    def _phrase_variants(self, phrase: str) -> list[str]:
        phrase = (phrase or "").strip()
        if not phrase:
            return []
        variants = {self._normalize_phrase_text(phrase)}
        extras = {
            "helios": ("helios", "هلیوس", "هلیس", "helius"),
            "tamam": ("tamam", "تمام", "تما"),
            "بنویس": ("بنویس", "بنوی", "ب نویس", "بنویسم", "benevis"),
            "تمام": ("تمام", "تما", "tamam"),
        }
        key = phrase.lower()
        for alt in extras.get(key, extras.get(self._normalize_phrase_text(phrase), ())):
            variants.add(self._normalize_phrase_text(alt))
        return list(variants)

    def _wake_phrase_variants(self) -> list[str]:
        return self._phrase_variants(self._config.wake_word.wake_phrase)

    def _stop_phrase_variants(self) -> list[str]:
        return self._phrase_variants(self._config.wake_word.stop_phrase)

    def _text_has_phrase(self, text: str, phrase: str) -> bool:
        phrase = (phrase or "").strip()
        if not phrase:
            return True
        norm = self._normalize_phrase_text(text)
        for variant in self._wake_phrase_variants():
            if variant and variant in norm:
                return True
        return self._normalize_phrase_text(phrase) in norm

    def _apply_phrase_filter(self, text: str) -> str | None:
        """Require wake_phrase in transcript; strip wake/stop tokens from body."""
        wake = self._config.wake_word.wake_phrase
        stop = self._config.wake_word.stop_phrase
        if not self._text_has_phrase(text, wake):
            logger.info(
                'Skip post: wake phrase %r not in transcript (%r)',
                wake,
                (text or "")[:80],
            )
            return None
        body = text
        for phrase in (wake, stop):
            if not phrase:
                continue
            body = re.sub(re.escape(phrase), "", body, flags=re.IGNORECASE)
        for variant in self._wake_phrase_variants() + self._stop_phrase_variants():
            if variant:
                body = re.sub(re.escape(variant), "", body, flags=re.IGNORECASE)
        body = re.sub(r"\s+", " ", body).strip(" ،,.")
        return body or text.strip()

    def enable(self) -> None:
        if self._state not in (DaemonState.DISABLED, DaemonState.ERROR):
            return
        self._stop_event.clear()
        self._active_wake_mode = self._resolve_wake_mode()
        wake = self._config.wake_word.wake_phrase
        stop = self._config.wake_word.stop_phrase
        if self._active_wake_mode == "vad":
            idle_msg = "Listening (VAD — speak to record)"
        elif self._active_wake_mode == "openwakeword":
            idle_msg = f'Listening for "{wake}"'
        else:
            idle_msg = f'Say "{wake}" … "{stop}" (phrase mode)'
        self._set_state(DaemonState.IDLE, idle_msg)
        self._listener_thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._listener_thread.start()
        logger.info("Daemon enabled (wake_mode=%s)", self._active_wake_mode)

    def disable(self) -> None:
        self._stop_event.set()
        self._record_stop.set()
        self._capture.stop()
        if self._listener_thread and self._listener_thread.is_alive():
            self._listener_thread.join(timeout=3)
        self._listener_thread = None
        self._set_state(DaemonState.DISABLED, "Disabled")
        logger.info("Daemon disabled")

    def get_status(self) -> dict:
        return {
            "state": self.state.value,
            "message": self.state_message,
            "wake_word_enabled": self._config.wake_word.enabled,
            "wake_phrase": self._config.wake_word.wake_phrase,
            "stop_phrase": self._config.wake_word.stop_phrase,
        }

    def record_and_post(self, duration: float = 30.0) -> str:
        """Manual recording for CLI/testing without wake word."""
        logger.debug("Recording started (manual, %.1fs)", duration)
        self._set_state(DaemonState.RECORDING, f"Recording {duration}s")
        audio = self._capture.record_seconds(duration)
        logger.debug("Recording finished: samples=%d", int(audio.size))
        return self._process_audio(audio)

    def _listen_loop(self) -> None:
        self._capture.start()
        last_speech_time = time.time()
        sensitivity = self._config.wake_word.sensitivity
        # Phrase mode filters by wake_phrase AFTER STT — use normal (not stricter) VAD.
        if self._active_wake_mode == "phrase":
            sensitivity = max(sensitivity, 0.5)
        base_gate = self._vad.energy_threshold(sensitivity)
        energy_gate = base_gate
        sample_rate = self._config.audio.sample_rate
        # Short window for speech gate
        window_samples = int(sample_rate * 0.4)
        # Keep ~1.2s before trigger so the first words aren't clipped
        preroll_samples = int(sample_rate * 1.2)
        roll: list[np.ndarray] = []
        roll_n = 0
        preroll: list[np.ndarray] = []
        preroll_n = 0
        last_level_log = 0.0
        calibrate_until = time.time() + 2.0
        noise_samples: list[float] = []
        calibrated = False
        recent_levels: list[float] = []
        last_recalibrate = 0.0
        speech_streak = 0
        need_streak = 5 if self._active_wake_mode == "phrase" else 8
        recording_started_at = 0.0
        min_record_seconds = 2.0
        max_energy_gate = 0.06
        logger.info(
            "Listener mic open (mode=%s base_gate=%.4f sensitivity=%.2f; "
            "stay quiet ~2s for noise calibration…)",
            self._active_wake_mode,
            base_gate,
            sensitivity,
        )

        def _compute_gate(samples: list[float]) -> float:
            if not samples:
                return base_gate
            floor = float(np.percentile(np.array(samples, dtype=np.float32), 20))
            adaptive = max(floor * 2.2, floor + 0.012)
            # Trust noise calibration; base_gate only caps in very loud rooms.
            return float(min(max(adaptive, 0.012), min(base_gate, max_energy_gate)))

        def _adaptive_gate_from_levels(levels: list[float]) -> float:
            if not levels:
                return energy_gate
            p75 = float(np.percentile(np.array(levels, dtype=np.float32), 75))
            adaptive = max(p75 * 3.5 + 0.012, 0.012)
            return float(min(adaptive, min(base_gate, max_energy_gate)))

        try:
            while not self._stop_event.is_set():
                chunk = self._capture.read_chunk(timeout=0.5)
                if chunk is None:
                    if (
                        self._state == DaemonState.RECORDING
                        and self._active_wake_mode in ("vad", "phrase")
                        and time.time() - recording_started_at >= min_record_seconds
                        and time.time() - last_speech_time
                        >= self._config.wake_word.silence_stop_seconds
                    ):
                        self._finish_recording()
                    continue

                flat = chunk.flatten()

                # Always refresh pre-roll (except while already recording)
                if self._state != DaemonState.RECORDING:
                    preroll.append(flat)
                    preroll_n += int(flat.size)
                    while preroll and preroll_n > preroll_samples:
                        dropped = preroll.pop(0)
                        preroll_n -= int(dropped.size)

                roll.append(flat)
                roll_n += int(flat.size)
                while roll and roll_n > window_samples:
                    dropped = roll.pop(0)
                    roll_n -= int(dropped.size)
                window = np.concatenate(roll) if roll else flat
                rms = self._vad.rms(window)

                if not calibrated:
                    if time.time() < calibrate_until:
                        noise_samples.append(rms)
                        continue
                    energy_gate = _compute_gate(noise_samples)
                    calibrated = True
                    last_recalibrate = time.time()
                    floor = float(np.percentile(np.array(noise_samples, dtype=np.float32), 20)) if noise_samples else 0.0
                    logger.info(
                        "Noise floor rms≈%.4f (p20) → speech gate=%.4f",
                        floor,
                        energy_gate,
                    )

                recent_levels.append(rms)
                if len(recent_levels) > 80:
                    recent_levels.pop(0)

                # If gate is clearly too high vs live levels, re-calibrate from recent quiet samples
                now = time.time()
                if (
                    calibrated
                    and self._state == DaemonState.IDLE
                    and now - last_recalibrate >= 20.0
                    and len(recent_levels) >= 40
                ):
                    p75 = float(np.percentile(np.array(recent_levels, dtype=np.float32), 75))
                    new_gate = _adaptive_gate_from_levels(recent_levels)
                    if new_gate < energy_gate * 0.85:
                        old_gate = energy_gate
                        energy_gate = new_gate
                        last_recalibrate = now
                        logger.warning(
                            "Speech gate lowered %.4f → %.4f (recent p75=%.4f)",
                            old_gate,
                            energy_gate,
                            p75,
                        )

                has_speech = rms >= energy_gate
                if has_speech:
                    speech_streak += 1
                else:
                    speech_streak = 0

                now = time.time()
                if self._state == DaemonState.IDLE and now - last_level_log >= 5.0:
                    last_level_log = now
                    logger.info(
                        "Mic level rms=%.4f gate=%.4f speech=%s streak=%d",
                        rms,
                        energy_gate,
                        has_speech,
                        speech_streak,
                    )

                # While STT/posting, ignore triggers (pre-roll still updates above)
                if self._state not in (DaemonState.IDLE, DaemonState.RECORDING):
                    continue

                if self._state == DaemonState.IDLE:
                    if not self._config.wake_word.enabled:
                        continue
                    if self._active_wake_mode in ("vad", "phrase") and speech_streak >= need_streak:
                        self._begin_recording(seed=list(preroll))
                        recording_started_at = time.time()
                        last_speech_time = time.time()
                        speech_streak = 0
                        preroll, preroll_n = [], 0
                    elif self._active_wake_mode == "openwakeword":
                        detected = self._wake.process_chunk(flat)
                        if detected == "wake":
                            self._begin_recording(seed=list(preroll))
                            recording_started_at = time.time()
                            last_speech_time = time.time()
                            preroll, preroll_n = [], 0

                elif self._state == DaemonState.RECORDING:
                    if self._active_wake_mode == "openwakeword":
                        detected = self._wake.process_chunk(flat)
                        if detected == "stop":
                            self._finish_recording()
                            continue

                    if has_speech:
                        last_speech_time = time.time()

                    self._recording_buffer.append(flat)

                    if (
                        self._active_wake_mode in ("vad", "phrase")
                        and time.time() - recording_started_at >= min_record_seconds
                        and time.time() - last_speech_time
                        >= self._config.wake_word.silence_stop_seconds
                    ):
                        self._finish_recording()
        except Exception as exc:
            logger.exception("Listener loop error")
            self._set_state(DaemonState.ERROR, str(exc).split("\n")[0][:180])
        finally:
            self._capture.stop()

    def _begin_recording(self, seed: list[np.ndarray] | None = None) -> None:
        self._recording_buffer = list(seed) if seed else []
        self._record_stop.clear()
        self._set_state(DaemonState.RECORDING, "Recording…")
        logger.info(
            "Recording started (pre-roll samples=%d)",
            sum(int(x.size) for x in self._recording_buffer),
        )
        logger.debug("Recording started (wake/VAD)")

    def _finish_recording(self) -> None:
        if self._state != DaemonState.RECORDING:
            return
        audio = (
            np.concatenate(self._recording_buffer)
            if self._recording_buffer
            else np.array([], dtype=np.float32)
        )
        self._recording_buffer = []
        # Leave RECORDING immediately so the listener does not keep buffering
        # into a second utterance while STT runs.
        self._set_state(DaemonState.TRANSCRIBING, "Transcribing")
        logger.debug("Recording stopped: samples=%d — starting processing", int(audio.size))
        threading.Thread(target=self._process_audio, args=(audio,), daemon=True).start()

    def _process_audio(self, audio: np.ndarray) -> str:
        result_text = ""
        idle_msg = (
            "Listening (VAD — speak to record)"
            if self._active_wake_mode == "vad"
            else f'Say "{self._config.wake_word.wake_phrase}" … "{self._config.wake_word.stop_phrase}" (phrase mode)'
            if self._active_wake_mode == "phrase"
            else f'Listening for "{self._config.wake_word.wake_phrase}"'
        )
        try:
            if self._state != DaemonState.TRANSCRIBING:
                self._set_state(DaemonState.TRANSCRIBING, "Transcribing")
            logger.debug("Pre-processing audio, raw_samples=%d", int(audio.size))
            processed = audio.astype(np.float32, copy=False)
            if self._config.stt.silence_trim:
                processed = self._vad.trim_silence(processed, pad_ms=500, min_silence_ms=700)
                logger.debug("After silence trim: samples=%d", int(processed.size))
            else:
                logger.debug("silence_trim=false — keeping full recording for max quality")
            if self._config.stt.normalize_audio:
                processed = self._vad.normalize(processed)
                logger.debug(
                    "Normalized audio peak=%.3f",
                    float(np.max(np.abs(processed))) if processed.size else 0.0,
                )
            logger.debug("Sending audio to STT model, samples=%d", int(processed.size))
            text = self._transcriber.transcribe(processed, self._config.audio.sample_rate)
            logger.debug(
                "Received from STT model: %s",
                text[:200] if text else "(empty)",
            )
            if not text:
                reason = (
                    "unreliable transcript rejected"
                    if self._transcriber.last_unreliable
                    else "no speech"
                )
                logger.warning("Skip Mattermost post: %s", reason)
                self._set_state(DaemonState.IDLE, reason)
                if self._config.notifications.enabled:
                    self._notify("Work log skipped", reason)
                return ""

            if self._active_wake_mode == "phrase":
                filtered = self._apply_phrase_filter(text)
                if not filtered:
                    reason = f'wake phrase "{self._config.wake_word.wake_phrase}" not heard'
                    self._set_state(DaemonState.IDLE, reason)
                    if (
                        self._config.notifications.enabled
                        and self._config.notifications.notify_wake_miss
                    ):
                        self._notify("Work log skipped", reason)
                    return ""
                text = filtered

            parsed = self._parser.parse(text)
            message = parsed.format_mattermost()
            logger.debug("Parsed for Mattermost: %s", message[:200])

            self._set_state(DaemonState.POSTING, "Posting to Mattermost")
            logger.debug("Posting to Mattermost channel=%s", self._config.mattermost.channel_id)
            result = self._mattermost.post_message(message)
            logger.debug("Posted to Mattermost: post_id=%s", result.post_id)
            logger.info("Posted to Mattermost: post_id=%s", result.post_id)
            self._save_history(text, message, result.post_id)
            if not self._config.stt.keep_model_loaded:
                self._transcriber.unload()
            else:
                logger.debug("Keeping STT model loaded on device (keep_model_loaded=true)")
            result_text = message

            if self._config.notifications.enabled:
                self._notify("Work log posted", message[:100])

            self._set_state(DaemonState.IDLE, idle_msg)
            return message
        except Exception as exc:
            logger.exception("Processing failed")
            self._set_state(DaemonState.ERROR, str(exc))
            if self._config.notifications.enabled:
                self._notify("Work log error", str(exc)[:100])
            return ""
        finally:
            if self._state not in (DaemonState.ERROR, DaemonState.DISABLED) and not self._stop_event.is_set():
                if self._state != DaemonState.IDLE:
                    self._set_state(DaemonState.IDLE, idle_msg)
    def _save_history(self, raw_text: str, formatted: str, post_id: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = self._config.history_path / f"{ts}_{post_id[:8]}.txt"
        path.write_text(
            f"RAW:\n{raw_text}\n\nFORMATTED:\n{formatted}\n\nPOST_ID: {post_id}\n",
            encoding="utf-8",
        )

    @staticmethod
    def _notify(title: str, body: str) -> None:
        try:
            import subprocess

            subprocess.run(
                ["notify-send", title, body],
                check=False,
                timeout=5,
            )
        except Exception:
            logger.debug("notify-send unavailable")
