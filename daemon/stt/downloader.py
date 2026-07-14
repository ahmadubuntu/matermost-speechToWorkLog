"""Interactive HuggingFace model downloader for local STT."""

from __future__ import annotations

import fnmatch
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from daemon.stt.models import (
    DOWNLOAD_ALLOW_PATTERNS,
    MODEL_PRESETS,
    format_bytes,
    resolve_model_id,
    resolve_repo_id,
)

logger = logging.getLogger(__name__)


@dataclass
class ModelSizeInfo:
    repo_id: str
    model_id: str
    bytes_total: int
    approximate: bool
    files: list[tuple[str, int]]


def default_download_root(project_root: Path, configured: str | None = None) -> Path:
    raw = configured or "models/whisper"
    path = Path(raw)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _matches_allow(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in DOWNLOAD_ALLOW_PATTERNS)


def fetch_remote_size(repo_id: str, timeout: float = 30.0) -> ModelSizeInfo:
    """Query HuggingFace Hub for file sizes that faster-whisper will download."""
    from huggingface_hub import HfApi

    api = HfApi()
    data = api.model_info(repo_id, files_metadata=True, timeout=timeout)
    siblings = data.siblings or []
    files: list[tuple[str, int]] = []
    total = 0
    for sib in siblings:
        name = getattr(sib, "rfilename", None) or ""
        size = getattr(sib, "size", None)
        if size is None or not _matches_allow(name):
            continue
        size_i = int(size)
        files.append((name, size_i))
        total += size_i

    approximate = total <= 0
    if approximate:
        for meta in MODEL_PRESETS.values():
            if meta["repo"] == repo_id:
                total = int(meta["approx_bytes"])
                break
        else:
            total = 0

    return ModelSizeInfo(
        repo_id=repo_id,
        model_id=repo_id,
        bytes_total=total,
        approximate=approximate,
        files=sorted(files, key=lambda x: x[0]),
    )


def size_for_preset_or_id(name: str) -> ModelSizeInfo:
    repo = resolve_repo_id(name)
    model_id = resolve_model_id(name)
    try:
        info = fetch_remote_size(repo)
        info.model_id = model_id
        return info
    except Exception as exc:
        logger.warning("Could not query Hub size for %s: %s", repo, exc)
        approx = 0
        if name in MODEL_PRESETS:
            approx = int(MODEL_PRESETS[name]["approx_bytes"])
        return ModelSizeInfo(
            repo_id=repo,
            model_id=model_id,
            bytes_total=approx,
            approximate=True,
            files=[],
        )


def confirm(prompt: str) -> bool:
    try:
        answer = input(f"{prompt} [y/N]: ").strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


def download_stt_model(
    name: str,
    download_root: Path,
    *,
    yes: bool = False,
    show_files: bool = True,
) -> Path:
    """Show size + destination, ask confirmation, then download via faster-whisper."""
    from faster_whisper.utils import download_model

    info = size_for_preset_or_id(name)
    download_root.mkdir(parents=True, exist_ok=True)

    free = shutil.disk_usage(download_root).free
    size_label = format_bytes(info.bytes_total) + (" (approx)" if info.approximate else "")

    print()
    print("STT model download")
    print("-" * 60)
    print(f"  Preset / id : {name}")
    print(f"  Model id    : {info.model_id}")
    print(f"  HuggingFace : https://huggingface.co/{info.repo_id}")
    print(f"  Download to : {download_root}")
    print(f"  Size        : {size_label}")
    print(f"  Free disk   : {format_bytes(free)}")
    if show_files and info.files:
        print("  Files:")
        for fname, fsize in info.files:
            print(f"    - {fname}: {format_bytes(fsize)}")
    print("-" * 60)

    if info.bytes_total and free < info.bytes_total * 1.1:
        print("WARNING: free disk space may be insufficient.")

    if not yes and not confirm("Download this model?"):
        print("Cancelled.")
        raise SystemExit(1)

    logger.info("Downloading %s → %s", info.repo_id, download_root)
    # size aliases (tiny/small/…) go through faster-whisper map; HF ids use repo path
    path = download_model(
        info.repo_id if "/" in info.model_id else info.model_id,
        cache_dir=str(download_root),
        local_files_only=False,
    )
    print(f"Downloaded OK → {path}")
    return Path(path)
