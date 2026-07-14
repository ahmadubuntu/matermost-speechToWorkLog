"""Microphone capture utilities."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import sounddevice as sd

if TYPE_CHECKING:
    from daemon.config import AudioConfig


class AudioCapture:
    def __init__(self, config: AudioConfig) -> None:
        self._config = config
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._stream: sd.InputStream | None = None
        self._running = False

    @property
    def sample_rate(self) -> int:
        return self._config.sample_rate

    def _callback(self, indata: np.ndarray, _frames: int, _time, _status) -> None:
        self._queue.put(indata.copy())

    def start(self) -> None:
        if self._running:
            return
        self._stream = sd.InputStream(
            samplerate=self._config.sample_rate,
            channels=self._config.channels,
            dtype="float32",
            device=self._config.device,
            callback=self._callback,
            blocksize=int(self._config.sample_rate * 0.08),
        )
        self._stream.start()
        self._running = True

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self._running = False
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def read_chunk(self, timeout: float = 1.0) -> np.ndarray | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def record_seconds(self, duration: float) -> np.ndarray:
        frames = int(duration * self._config.sample_rate)
        recording = sd.rec(
            frames,
            samplerate=self._config.sample_rate,
            channels=self._config.channels,
            dtype="float32",
            device=self._config.device,
        )
        sd.wait()
        return recording.flatten()

    def stream_chunks(
        self,
        on_chunk: Callable[[np.ndarray], None],
        stop_event: threading.Event,
    ) -> None:
        self.start()
        try:
            while not stop_event.is_set():
                chunk = self.read_chunk(timeout=0.5)
                if chunk is not None:
                    on_chunk(chunk.flatten())
        finally:
            self.stop()

    def drain_to_buffer(self, stop_event: threading.Event) -> np.ndarray:
        chunks: list[np.ndarray] = []
        self.start()
        try:
            while not stop_event.is_set():
                chunk = self.read_chunk(timeout=0.5)
                if chunk is not None:
                    chunks.append(chunk.flatten())
        finally:
            self.stop()
        if not chunks:
            return np.array([], dtype=np.float32)
        return np.concatenate(chunks)
