"""Config loading tests."""

from pathlib import Path

from daemon.config import load_config

ROOT = Path(__file__).resolve().parent.parent


def test_load_example_config():
    config = load_config(ROOT / "config" / "settings.example.toml")
    assert config.audio.sample_rate == 16000
    assert config.stt.language == "fa"
    assert config.wake_word.wake_phrase == "helios"
    assert config.wake_word.mode in ("openwakeword", "vad")
