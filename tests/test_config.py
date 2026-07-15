"""Config loading tests."""

from pathlib import Path

from daemon.config import load_config

ROOT = Path(__file__).resolve().parent.parent


def test_load_example_config():
    config = load_config(ROOT / "config" / "settings.example.toml")
    assert config.audio.sample_rate == 16000
    assert config.stt.language == "fa"
    assert config.stt.model == "fa-large"
    assert config.stt.local_files_only is False
    assert config.stt.download_root == "models/whisper"
    assert config.daemon.log_level == "info"
    assert config.wake_word.wake_phrase == "بنویس"
    assert config.wake_word.mode in ("openwakeword", "vad", "phrase")


def test_model_presets_resolve():
    from daemon.stt.models import format_bytes, resolve_model_id, resolve_repo_id

    assert resolve_model_id("fa-large") == "SadeghK/whisper-large-v3-turbo-ct2"
    assert resolve_repo_id("fa-large") == "SadeghK/whisper-large-v3-turbo-ct2"
    assert resolve_model_id("tiny") == "tiny"
    assert resolve_repo_id("tiny") == "Systran/faster-whisper-tiny"
    assert resolve_model_id("/opt/models/my-whisper") == "/opt/models/my-whisper"
    assert format_bytes(1536) == "1.5 KB"
    assert format_bytes(1_500_000_000).endswith("GB")


def test_download_allow_filter():
    from daemon.stt.downloader import _matches_allow

    assert _matches_allow("model.bin")
    assert _matches_allow("vocabulary.json")
    assert not _matches_allow("README.md")


