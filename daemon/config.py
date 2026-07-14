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
    mode: str = "openwakeword"
    wake_phrase: str = "helios"
    stop_phrase: str = "tamam"
    wake_model: str = "models/wake_helios.onnx"
    stop_model: str = "models/stop_tamam.onnx"
    sensitivity: float = 0.5
    silence_stop_seconds: float = 2.0


@dataclass
class SttConfig:
    model: str = "vhdm/whisper-large-fa-v1"
    device: str = "auto"
    compute_type: str = "int8_float16"
    language: str = "fa"
    vocabulary_file: str = "config/vocabulary.txt"


@dataclass
class ParserConfig:
    categories_file: str = "config/categories.yaml"


@dataclass
class DaemonConfig:
    enabled_on_start: bool = False
    log_file: str = "~/.local/share/worklog-daemon/daemon.log"
    history_dir: str = "~/.local/share/worklog-daemon/history"


@dataclass
class NotificationsConfig:
    enabled: bool = True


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
    for candidate in candidates:
        if candidate and candidate.is_file():
            with candidate.open("rb") as fh:
                data = tomllib.load(fh)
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
