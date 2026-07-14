"""Daemon state machine orchestrating audio → STT → Mattermost pipeline."""

from __future__ import annotations

import logging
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

    def enable(self) -> None:
        if self._state not in (DaemonState.DISABLED, DaemonState.ERROR):
            return
        self._stop_event.clear()
        self._set_state(DaemonState.IDLE, "Listening for wake word")
        self._listener_thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._listener_thread.start()
        logger.info("Daemon enabled")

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
        try:
            while not self._stop_event.is_set():
                chunk = self._capture.read_chunk(timeout=0.5)
                if chunk is None:
                    if (
                        self._state == DaemonState.RECORDING
                        and self._config.wake_word.mode == "vad"
                        and time.time() - last_speech_time
                        >= self._config.wake_word.silence_stop_seconds
                    ):
                        self._finish_recording()
                    continue

                flat = chunk.flatten()
                has_speech = self._vad.has_speech(flat)

                if self._state == DaemonState.IDLE:
                    if not self._config.wake_word.enabled:
                        continue
                    if self._config.wake_word.mode == "vad" and has_speech:
                        self._begin_recording()
                        last_speech_time = time.time()
                    elif self._config.wake_word.mode == "openwakeword":
                        detected = self._wake.process_chunk(flat)
                        if detected == "wake":
                            self._begin_recording()
                            last_speech_time = time.time()

                elif self._state == DaemonState.RECORDING:
                    if self._config.wake_word.mode == "openwakeword":
                        detected = self._wake.process_chunk(flat)
                        if detected == "stop":
                            self._finish_recording()
                            continue

                    if has_speech:
                        last_speech_time = time.time()

                    self._recording_buffer.append(flat)

                    if (
                        self._config.wake_word.mode == "vad"
                        and time.time() - last_speech_time
                        >= self._config.wake_word.silence_stop_seconds
                    ):
                        self._finish_recording()
        except Exception as exc:
            logger.exception("Listener loop error")
            self._set_state(DaemonState.ERROR, str(exc))
        finally:
            self._capture.stop()

    def _begin_recording(self) -> None:
        self._recording_buffer = []
        self._record_stop.clear()
        self._set_state(DaemonState.RECORDING, "Recording…")
        logger.info("Recording started")
        logger.debug("Recording started (wake/VAD)")

    def _finish_recording(self) -> None:
        audio = (
            np.concatenate(self._recording_buffer)
            if self._recording_buffer
            else np.array([], dtype=np.float32)
        )
        self._recording_buffer = []
        logger.debug("Recording stopped: samples=%d — starting processing", int(audio.size))
        threading.Thread(target=self._process_audio, args=(audio,), daemon=True).start()

    def _process_audio(self, audio: np.ndarray) -> str:
        result_text = ""
        try:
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
                reason = "unreliable transcript rejected" if self._transcriber.last_unreliable else "no speech"
                logger.warning("Skip Mattermost post: %s", reason)
                self._set_state(DaemonState.IDLE, reason)
                if self._config.notifications.enabled:
                    self._notify("Work log skipped", reason)
                return ""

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

            self._set_state(DaemonState.IDLE, "Message sent")
            return message
        except Exception as exc:
            logger.exception("Processing failed")
            self._set_state(DaemonState.ERROR, str(exc))
            if self._config.notifications.enabled:
                self._notify("Work log error", str(exc)[:100])
            raise
        finally:
            if self._state != DaemonState.ERROR and not self._stop_event.is_set():
                self._set_state(DaemonState.IDLE, "Listening for wake word")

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
