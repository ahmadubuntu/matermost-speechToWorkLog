"""Configuration loader for the worklog daemon."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def _expand(path: str | None) -> Path | None:
    if path is None:
        return None
    return Path(os.path.expanduser(path)).resolve()


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


@dataclass
class MattermostConfig:
    url: str = ""
    token: str = ""
    channel_id: str = ""


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    device: int | None = None


@dataclass
class WakeWordConfig:
    enabled: bool = True
    # vad | phrase | openwakeword
    # phrase = no ONNX needed; transcript must contain wake_phrase or post is skipped
    mode: str = "phrase"
    wake_phrase: str = "بنویس"
    stop_phrase: str = "تمام"
    wake_model: str = "models/wake_helios.onnx"
    stop_model: str = "models/stop_tamam.onnx"
    sensitivity: float = 0.5
    silence_stop_seconds: float = 2.0


@dataclass
class SttConfig:
    # Preset alias (tiny/base/small/medium/large-v3-turbo/large-v3/fa-large) or HF id or local path
    model: str = "fa-large"
    fallback_model: str = "large-v3-turbo"
    device: str = "auto"
    # economy | balanced | quality | max_vram  — sets compute/beam/keep_model defaults
    quality: str = "quality"
    compute_type: str = "float16"
    language: str = "fa"
    vocabulary_file: str = "config/vocabulary.txt"
    # If true, never download — inference is ALWAYS local either way
    local_files_only: bool = False
    download_root: str = "models/whisper"
    use_hotwords: bool = False
    use_initial_prompt: bool = False
    initial_prompt: str = ""
    beam_size: int = 8
    best_of: int = 5
    log_prob_threshold: float = -1.5
    no_speech_threshold: float = 0.6
    compression_ratio_threshold: float = 2.4
    condition_on_previous_text: bool = False
    reject_avg_logprob: float = -0.8
    # If true, discard short/low-confidence transcripts instead of posting them.
    # Default false: post whatever Whisper returns (user can re-enable filtering).
    reject_unreliable: bool = False
    keep_model_loaded: bool = True
    # Audio front-end (more signal retained → better accuracy, uses a bit more GPU work)
    silence_trim: bool = True
    normalize_audio: bool = True
    # Whisper internal VAD (can drop soft speech — often disable for max quality)
    whisper_vad_filter: bool = True
    patience: float = 1.0


# Applied when [stt].quality is set (explicit fields in toml still win after merge)
STT_QUALITY_PROFILES: dict[str, dict] = {
    "economy": {
        "compute_type": "int8_float16",
        "beam_size": 5,
        "best_of": 3,
        "keep_model_loaded": False,
        "use_hotwords": False,
        "use_initial_prompt": False,
        "silence_trim": True,
        "normalize_audio": True,
        "whisper_vad_filter": True,
        "patience": 1.0,
    },
    "balanced": {
        "compute_type": "float16",
        "beam_size": 5,
        "best_of": 5,
        "keep_model_loaded": True,
        "use_hotwords": False,
        "use_initial_prompt": False,
        "silence_trim": True,
        "normalize_audio": True,
        "whisper_vad_filter": True,
        "patience": 1.0,
    },
    "quality": {
        "compute_type": "float16",
        "beam_size": 8,
        "best_of": 5,
        "keep_model_loaded": True,
        "use_hotwords": False,
        "use_initial_prompt": False,
        "silence_trim": False,
        "normalize_audio": True,
        "whisper_vad_filter": True,
        "patience": 1.5,
    },
    # Maximize useful GPU memory on 4GB: float32 weights + wider beam.
    # If CUDA OOM occurs, loader auto-falls back to float16.
    "max_vram": {
        "compute_type": "float32",
        "beam_size": 15,
        "best_of": 8,
        "keep_model_loaded": True,
        "use_hotwords": False,
        "use_initial_prompt": False,
        "silence_trim": False,
        "normalize_audio": True,
        "whisper_vad_filter": False,
        "patience": 2.0,
    },
}


def apply_stt_quality_profile(stt: SttConfig, profile_name: str) -> None:
    profile = STT_QUALITY_PROFILES.get((profile_name or "").strip().lower())
    if not profile:
        return
    for key, value in profile.items():
        setattr(stt, key, value)
    stt.quality = profile_name.strip().lower()


@dataclass
class ParserConfig:
    categories_file: str = "config/categories.yaml"


@dataclass
class DaemonConfig:
    enabled_on_start: bool = False
    log_file: str = "~/.local/share/worklog-daemon/daemon.log"
    history_dir: str = "~/.local/share/worklog-daemon/history"
    log_level: str = "info"  # debug | info | warning | error


@dataclass
class NotificationsConfig:
    enabled: bool = True
    # Notify when wake_phrase was not heard in phrase mode (off by default).
    notify_wake_miss: bool = False


@dataclass
class AppConfig:
    mattermost: MattermostConfig = field(default_factory=MattermostConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    wake_word: WakeWordConfig = field(default_factory=WakeWordConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    parser: ParserConfig = field(default_factory=ParserConfig)
    daemon: DaemonConfig = field(default_factory=DaemonConfig)
    notifications: NotificationsConfig = field(default_factory=NotificationsConfig)
    root: Path = field(default_factory=_project_root)

    def resolve(self, relative: str) -> Path:
        path = Path(relative)
        if path.is_absolute():
            return path
        return (self.root / path).resolve()

    @property
    def log_path(self) -> Path:
        return _expand(self.daemon.log_file) or (_project_root() / "daemon.log")

    @property
    def history_path(self) -> Path:
        return _expand(self.daemon.history_dir) or (_project_root() / "history")


def _merge_dataclass(instance: Any, data: dict[str, Any]) -> None:
    for key, value in data.items():
        if hasattr(instance, key):
            setattr(instance, key, value)


def load_config(path: Path | None = None) -> AppConfig:
    root = _project_root()
    candidates = [
        path,
        Path(os.environ.get("WORKLOG_CONFIG", "")) if os.environ.get("WORKLOG_CONFIG") else None,
        Path.home() / ".config" / "worklog-daemon" / "settings.toml",
        root / "config" / "settings.toml",
        root / "config" / "settings.example.toml",
    ]
    config = AppConfig(root=root)
    apply_stt_quality_profile(config.stt, config.stt.quality)

    for candidate in candidates:
        if candidate and candidate.is_file():
            with candidate.open("rb") as fh:
                data = tomllib.load(fh)
            stt_data = data.get("stt") if isinstance(data.get("stt"), dict) else {}
            if "quality" in stt_data:
                apply_stt_quality_profile(config.stt, str(stt_data["quality"]))
            for section, values in data.items():
                if hasattr(config, section) and isinstance(values, dict):
                    _merge_dataclass(getattr(config, section), values)
            break
    return config


def save_default_config(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    example = root / "config" / "settings.example.toml"
    if example.is_file():
        path.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        import tomli_w

        with path.open("wb") as fh:
            tomli_w.dump(
                {
                    "mattermost": {"url": "", "token": "", "channel_id": ""},
                },
                fh,
            )


root = _project_root()
