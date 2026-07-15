"""Tests for phrase-mode wake filtering."""

from daemon.config import AppConfig, WakeWordConfig
from daemon.state_machine import WorkLogDaemon


def _daemon_with_phrases(wake: str = "بنویس", stop: str = "تمام") -> WorkLogDaemon:
    cfg = AppConfig()
    cfg.wake_word = WakeWordConfig(
        mode="phrase",
        wake_phrase=wake,
        stop_phrase=stop,
    )
    return WorkLogDaemon(cfg)


class TestPhraseFilter:
    def test_requires_wake_phrase(self):
        d = _daemon_with_phrases()
        assert d._apply_phrase_filter("اوه اوه") is None
        assert d._apply_phrase_filter("ههه.") is None

    def test_strips_wake_and_stop(self):
        d = _daemon_with_phrases()
        out = d._apply_phrase_filter("بنویس امروز kafka تمام")
        assert out is not None
        assert "بنویس" not in out
        assert "تمام" not in out
        assert "kafka" in out.lower()

    def test_benevis_variant(self):
        d = _daemon_with_phrases()
        assert d._apply_phrase_filter("benevis امروز kafka") is not None

    def test_openwakeword_fallback_is_phrase_not_vad(self):
        d = _daemon_with_phrases()
        d._config.wake_word.mode = "openwakeword"
        assert d._resolve_wake_mode() == "phrase"
