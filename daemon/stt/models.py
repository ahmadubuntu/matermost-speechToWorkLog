"""Built-in STT model catalog for local faster-whisper (CTranslate2)."""

from __future__ import annotations

# Keys users put in settings.toml [stt].model
# repo: HuggingFace CTranslate2 repo (ready for faster-whisper)
# approx_bytes: fallback size if Hub API is unreachable
MODEL_PRESETS: dict[str, dict] = {
    "tiny": {
        "id": "tiny",
        "repo": "Systran/faster-whisper-tiny",
        "desc": "Fastest, lowest quality — smoke tests",
        "approx_bytes": 75_000_000,
    },
    "base": {
        "id": "base",
        "repo": "Systran/faster-whisper-base",
        "desc": "Light CPU / laptop-friendly",
        "approx_bytes": 145_000_000,
    },
    "small": {
        "id": "small",
        "repo": "Systran/faster-whisper-small",
        "desc": "Balanced speed/quality",
        "approx_bytes": 475_000_000,
    },
    "medium": {
        "id": "medium",
        "repo": "Systran/faster-whisper-medium",
        "desc": "Better quality, heavier",
        "approx_bytes": 1_500_000_000,
    },
    "large-v3-turbo": {
        "id": "large-v3-turbo",
        "repo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "desc": "Strong multilingual (good for technical English terms)",
        "approx_bytes": 1_600_000_000,
    },
    "large-v3": {
        "id": "large-v3",
        "repo": "Systran/faster-whisper-large-v3",
        "desc": "Highest quality, slowest / most VRAM",
        "approx_bytes": 3_000_000_000,
    },
    "fa-large": {
        "id": "SadeghK/whisper-large-v3-turbo-ct2",
        "repo": "SadeghK/whisper-large-v3-turbo-ct2",
        "desc": "Persian fine-tuned large-v3-turbo (CTranslate2)",
        "approx_bytes": 1_600_000_000,
    },
}

# Files faster-whisper actually downloads
DOWNLOAD_ALLOW_PATTERNS = (
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
)


def resolve_model_id(name_or_path: str) -> str:
    """Map preset alias to faster-whisper model id, or return path/HF id as-is."""
    key = name_or_path.strip()
    if key in MODEL_PRESETS:
        return MODEL_PRESETS[key]["id"]
    return key


def resolve_repo_id(name_or_path: str) -> str:
    """HuggingFace repo used for download."""
    key = name_or_path.strip()
    if key in MODEL_PRESETS:
        return MODEL_PRESETS[key]["repo"]
    if "/" in key:
        return key
    # bare size names → Systran mapping via faster_whisper
    from faster_whisper.utils import _MODELS

    repo = _MODELS.get(key)
    if repo:
        return repo
    raise ValueError(f"Unknown model {name_or_path!r}. Use list-models or a HF repo id.")


def format_bytes(n: int | float | None) -> str:
    if n is None:
        return "unknown"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(n)} {unit}"
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} TB"
