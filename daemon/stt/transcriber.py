"""faster-whisper transcription wrapper with fully-local / offline support."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import numpy as np

from daemon.config import SttConfig
from daemon.stt.models import resolve_model_id
from daemon.stt.vocabulary import VocabularyProcessor

logger = logging.getLogger(__name__)


class Transcriber:
    def __init__(self, config: SttConfig, root: Path) -> None:
        self._config = config
        self._root = root
        self._model = None
        self._loaded_model_id: str | None = None
        self._vocabulary = VocabularyProcessor(config.vocabulary_file, root)
        self.last_unreliable = False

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
            return "cpu", "int8" if "float" in compute else compute
        return device, compute

    def _model_path_or_id(self) -> str:
        raw = resolve_model_id(self._config.model)
        path = Path(raw)
        if not path.is_absolute():
            candidate = (self._root / path).resolve()
            if candidate.exists():
                return str(candidate)
        if path.exists():
            return str(path.resolve())
        return raw

    def _download_root(self) -> str | None:
        if not self._config.download_root:
            return None
        path = Path(self._config.download_root)
        if not path.is_absolute():
            path = self._root / path
        path.mkdir(parents=True, exist_ok=True)
        return str(path.resolve())

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        device, compute_type = self._resolve_device()
        model_id = self._model_path_or_id()
        local_only = self._config.local_files_only
        download_root = self._download_root()

        logger.debug(
            "Loading STT model id=%s device=%s compute=%s local_files_only=%s download_root=%s",
            model_id,
            device,
            compute_type,
            local_only,
            download_root,
        )
        logger.info(
            "STT local inference on %s (%s) model=%s%s keep_loaded=%s quality=%s",
            device,
            compute_type,
            model_id,
            " [cache only, no download]" if local_only else " [may download if missing]",
            self._config.keep_model_loaded,
            self._config.quality,
        )

        compute_attempts = [compute_type]
        for alt in ("float16", "int8_float16", "int8"):
            if alt not in compute_attempts:
                compute_attempts.append(alt)

        last_exc: Exception | None = None
        for attempt_compute in compute_attempts:
            try:
                self._model = WhisperModel(
                    model_id,
                    device=device,
                    compute_type=attempt_compute,
                    download_root=download_root,
                    local_files_only=local_only,
                )
                self._loaded_model_id = model_id
                if attempt_compute != compute_type:
                    logger.warning(
                        "Requested compute_type=%s failed; loaded with %s instead",
                        compute_type,
                        attempt_compute,
                    )
                return self._model
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                is_oom = "out of memory" in msg or ("cuda" in msg and "memory" in msg)
                if device == "cuda" and is_oom:
                    logger.warning(
                        "CUDA OOM with compute_type=%s — trying softer type",
                        attempt_compute,
                    )
                    continue
                break

        if device == "cuda" and last_exc is not None:
            logger.warning("GPU load failed (%s) — falling back to CPU int8", last_exc)
            try:
                self._model = WhisperModel(
                    model_id,
                    device="cpu",
                    compute_type="int8",
                    download_root=download_root,
                    local_files_only=local_only,
                )
                self._loaded_model_id = model_id
                return self._model
            except Exception as exc:
                last_exc = exc

        hint = (
            f"Failed to load STT model {model_id!r} from local cache "
            f"(download_root={download_root}, local_files_only={local_only}). "
        )
        if last_exc and "out of memory" in str(last_exc).lower():
            hint += (
                "GPU ran out of VRAM. Use compute_type=\"float16\" "
                "(float32 usually does not fit on 4GB cards). "
            )
        elif local_only:
            hint += "Model files missing in cache. Run: python -m daemon.main download-model fa-large "
        hint += f"Error: {last_exc}"
        raise RuntimeError(hint) from last_exc

    @property
    def loaded_model_id(self) -> str | None:
        return self._loaded_model_id

    def unload(self) -> None:
        self._model = None
        self._loaded_model_id = None
        logger.debug("STT model unloaded from memory")

    def _initial_prompt(self) -> str | None:
        if not self._config.use_initial_prompt:
            return None
        override = (self._config.initial_prompt or "").strip()
        if override:
            return override
        return self._vocabulary.initial_prompt() or None

    def _hotwords(self) -> str | None:
        if not self._config.use_hotwords:
            return None
        hotwords = self._vocabulary.hotwords_prompt()
        return hotwords or None

    @staticmethod
    def _avg_logprob(segments) -> float | None:
        probs = [s.avg_logprob for s in segments if getattr(s, "avg_logprob", None) is not None]
        if not probs:
            return None
        return float(sum(probs) / len(probs))

    @staticmethod
    def _word_count(text: str) -> int:
        return len(re.findall(r"[\u0600-\u06FFA-Za-z0-9]+", text or ""))

    def _looks_like_garbage(self, text: str, duration_s: float = 0.0) -> bool:
        cleaned = (text or "").strip()
        if not cleaned:
            return True
        if cleaned in {"ه می‌هاید", "می‌هاید", "ه", ".", "؟", "?", "درباید؟", "درباید"}:
            return True
        letters = re.findall(r"[\u0600-\u06FFa-zA-Z]", cleaned)
        if len(letters) < 6:
            return True
        words = self._word_count(cleaned)
        if words <= 1 and len(cleaned) < 20:
            return True
        # 12s of speech → one short word is almost always a failed decode
        if duration_s >= 4.0 and words < max(2, int(duration_s / 3.5)):
            return True
        return False

    def _score(self, text: str, avg: float | None, duration_s: float) -> float:
        """Higher is better."""
        if self._looks_like_garbage(text, duration_s):
            return -100.0
        words = self._word_count(text)
        conf = avg if avg is not None else -2.0
        return words * 2.0 + conf * 5.0 + min(len(text), 200) * 0.01

    def _run_once(
        self,
        model,
        audio: np.ndarray,
        *,
        initial_prompt: str | None,
        hotwords: str | None,
    ) -> tuple[str, float | None]:
        segments_iter, _info = model.transcribe(
            audio,
            language=self._config.language or None,
            beam_size=self._config.beam_size,
            best_of=self._config.best_of,
            patience=self._config.patience,
            vad_filter=self._config.whisper_vad_filter,
            initial_prompt=initial_prompt,
            hotwords=hotwords,
            condition_on_previous_text=False,
            log_prob_threshold=self._config.log_prob_threshold,
            no_speech_threshold=self._config.no_speech_threshold,
            compression_ratio_threshold=self._config.compression_ratio_threshold,
            temperature=[0.0, 0.2],
            without_timestamps=True,
        )
        segments = list(segments_iter)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        avg = self._avg_logprob(segments)
        return text, avg

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        self.last_unreliable = False
        if audio.size == 0:
            return ""

        duration_s = float(audio.size) / float(sample_rate or 1)
        model = self._ensure_model()
        prompt = self._initial_prompt()
        hotwords = self._hotwords()

        # Pass A: clean Persian decode (no prompt/hotwords) — most reliable for long speech
        logger.debug(
            "Pass A (clean) model=%s duration=%.2fs samples=%d",
            self._loaded_model_id,
            duration_s,
            int(audio.size),
        )
        started = time.perf_counter()
        text_a, avg_a = self._run_once(model, audio, initial_prompt=None, hotwords=None)
        logger.debug("Pass A avg_logprob=%s text=%r", avg_a, (text_a or "")[:160])

        candidates = [("clean", text_a, avg_a)]

        # Pass B: optional domain hint — only if enabled; often hurts Persian fluency
        if self._config.use_initial_prompt or self._config.use_hotwords:
            logger.debug(
                "Pass B (domain) prompt=%r hotwords=%s",
                prompt,
                "on" if hotwords else "off",
            )
            text_b, avg_b = self._run_once(
                model,
                audio,
                initial_prompt=prompt if self._config.use_initial_prompt else None,
                hotwords=hotwords if self._config.use_hotwords else None,
            )
            logger.debug("Pass B avg_logprob=%s text=%r", avg_b, (text_b or "")[:160])
            candidates.append(("domain", text_b, avg_b))

        best_name, best_text, best_avg = max(
            candidates,
            key=lambda c: self._score(c[1], c[2], duration_s),
        )
        logger.info(
            "Chosen pass=%s score=%.2f avg_logprob=%s text=%r",
            best_name,
            self._score(best_text, best_avg, duration_s),
            best_avg,
            (best_text or "")[:120],
        )

        text = self._vocabulary.post_process(best_text or "")
        if self._config.reject_unreliable and self._looks_like_garbage(text, duration_s):
            self.last_unreliable = True
            logger.warning(
                "Transcript unreliable for %.1fs audio (%r) — will NOT post "
                "(set [stt].reject_unreliable=true only if you want this filter)",
                duration_s,
                text,
            )
            text = ""
        elif self._looks_like_garbage(text, duration_s):
            logger.info(
                "Low-confidence transcript kept (reject_unreliable=false): %r",
                (text or "")[:120],
            )

        elapsed = time.perf_counter() - started
        logger.debug(
            "Final transcript in %.2fs (avg_logprob=%s): %s",
            elapsed,
            best_avg,
            text[:200] if text else "(empty/rejected)",
        )
        if text:
            logger.info("Transcribed: %s", text[:120])
        return text.strip()
