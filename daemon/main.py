"""Entry point for the worklog daemon and CLI commands."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

from daemon.config import load_config
from daemon.mattermost.client import MattermostAPIError, MattermostClient
from daemon.stt.models import MODEL_PRESETS

CHANNEL_TYPES = {"O": "public", "P": "private", "D": "DM", "G": "group"}


def setup_logging(log_path: Path, verbose: bool = False, level_name: str | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if level_name:
        level = getattr(logging, level_name.upper(), logging.INFO)
    else:
        level = logging.DEBUG if verbose else logging.INFO
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path, encoding="utf-8"),
    ]
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    if level > logging.DEBUG:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)


def _apply_stt_overrides(config, model: str | None, offline: bool, quality: str | None = None) -> None:
    from daemon.config import apply_stt_quality_profile

    if quality:
        apply_stt_quality_profile(config.stt, quality)
    if model:
        config.stt.model = model
    if offline:
        config.stt.local_files_only = True


def _log_stt_banner(config) -> None:
    logging.info(
        "STT always on THIS machine | model=%s device=%s compute=%s quality=%s "
        "keep_loaded=%s beam=%s best_of=%s silence_trim=%s whisper_vad=%s "
        "normalize=%s allow_download=%s",
        config.stt.model,
        config.stt.device,
        config.stt.compute_type,
        config.stt.quality,
        config.stt.keep_model_loaded,
        config.stt.beam_size,
        config.stt.best_of,
        config.stt.silence_trim,
        config.stt.whisper_vad_filter,
        config.stt.normalize_audio,
        not config.stt.local_files_only,
    )
    # Optional VRAM snapshot (helps tune float32 vs float16)
    try:
        import subprocess

        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        used, total = [x.strip() for x in out.split(",")[:2]]
        logging.info("GPU VRAM before load: %s / %s MiB", used, total)
    except Exception:
        pass



def cmd_test_mattermost(config_path: Path | None, message: str, debug: bool) -> int:
    config = load_config(config_path)
    setup_logging(config.log_path, verbose=debug, level_name="debug" if debug else config.daemon.log_level)
    client = MattermostClient(config.mattermost)
    try:
        user = client.test_connection()
        logging.info(
            "Connected as %s (@%s)",
            user.get("nickname") or user.get("username"),
            user.get("username"),
        )
        logging.info("Configured channel_id=%s", config.mattermost.channel_id)
        try:
            channel = client.get_channel()
            logging.info(
                "Channel OK: display_name=%r name=%r type=%s",
                channel.get("display_name"),
                channel.get("name"),
                CHANNEL_TYPES.get(channel.get("type", ""), channel.get("type")),
            )
        except MattermostAPIError as exc:
            logging.error(
                "Cannot access channel_id=%s — %s",
                config.mattermost.channel_id,
                exc,
            )
            logging.error(
                "Fix: open the private channel in Mattermost, copy the channel ID "
                "from the URL (…/channels/<CHANNEL_ID>), put it in settings.toml, "
                "and make sure your user is a member of that channel."
            )
            return 1
        result = client.post_message(message)
        logging.info("Posted OK: post_id=%s", result.post_id)
        return 0
    except MattermostAPIError as exc:
        logging.error("%s", exc)
        if exc.status_code == 403:
            logging.error(
                "403 usually means: wrong channel_id, you are not a member, "
                "or the Personal Access Token lacks create_post permission."
            )
        return 1


def cmd_list_channels(config_path: Path | None, debug: bool) -> int:
    config = load_config(config_path)
    setup_logging(config.log_path, verbose=debug, level_name="debug" if debug else config.daemon.log_level)
    client = MattermostClient(config.mattermost)
    try:
        channels = client.list_my_channels()
    except MattermostAPIError as exc:
        logging.error("%s", exc)
        return 1

    configured = config.mattermost.channel_id
    print(f"{'ID':<28} {'TYPE':<8} {'NAME':<30} DISPLAY")
    print("-" * 90)
    for ch in sorted(channels, key=lambda c: (c.get("type", ""), c.get("display_name") or "")):
        marker = " *" if ch.get("id") == configured else "  "
        print(
            f"{ch.get('id', ''):<28} "
            f"{CHANNEL_TYPES.get(ch.get('type', ''), ch.get('type', '')):<8} "
            f"{(ch.get('name') or '')[:30]:<30} "
            f"{ch.get('display_name') or ''}{marker}"
        )
    print()
    print("* = currently configured channel_id in settings.toml")
    if configured and not any(c.get("id") == configured for c in channels):
        print(f"WARNING: configured channel_id {configured} is NOT in your channel list.")
    return 0


def cmd_list_models(show_remote_size: bool = False) -> int:
    from daemon.stt.downloader import size_for_preset_or_id
    from daemon.stt.models import format_bytes

    print("Built-in STT presets (inference is always local on this machine):\n")
    print(f"{'PRESET':<18} {'SIZE':<14} {'REPO':<48} DESCRIPTION")
    print("-" * 110)
    for name, meta in MODEL_PRESETS.items():
        if show_remote_size:
            try:
                info = size_for_preset_or_id(name)
                size = format_bytes(info.bytes_total) + ("~" if info.approximate else "")
            except Exception:
                size = format_bytes(meta["approx_bytes"]) + "~"
        else:
            size = format_bytes(meta["approx_bytes"]) + "~"
        print(f"{name:<18} {size:<14} {meta['repo']:<48} {meta['desc']}")
    print()
    print("~ = approximate / catalog size. Use download-model for exact Hub size + confirm.")
    print()
    print("Download example:")
    print("  python -m daemon.main download-model fa-large")
    print("  python -m daemon.main download-model small --yes")
    print()
    print("Then set in settings.toml:")
    print('  [stt]')
    print('  model = "fa-large"')
    print('  local_files_only = true')
    print('  download_root = "models/whisper"')
    return 0


def cmd_download_model(
    config_path: Path | None,
    name: str,
    yes: bool,
    download_root_arg: str | None,
) -> int:
    from daemon.stt.downloader import default_download_root, download_stt_model

    config = load_config(config_path)
    root = default_download_root(config.root, download_root_arg or config.stt.download_root)
    try:
        path = download_stt_model(name, root, yes=yes)
    except SystemExit as exc:
        return int(exc.code or 1)
    except Exception as exc:
        logging.error("Download failed: %s", exc)
        return 1
    print()
    print("Next steps:")
    print(f'  Set [stt].model = "{name}"')
    print(f'  Set [stt].download_root = "{config.stt.download_root}"')
    print("  Optionally set local_files_only = true")
    print(f"  Model path: {path}")
    return 0


def cmd_record(
    config_path: Path | None,
    duration: float,
    debug: bool,
    model: str | None,
    offline: bool,
    quality: str | None,
) -> int:
    from daemon.state_machine import WorkLogDaemon

    config = load_config(config_path)
    _apply_stt_overrides(config, model, offline, quality)
    level = "debug" if debug else config.daemon.log_level
    setup_logging(config.log_path, verbose=debug, level_name=level)
    _log_stt_banner(config)
    daemon = WorkLogDaemon(config)
    message = daemon.record_and_post(duration=duration)
    print(message or "(no speech detected)")
    return 0 if message else 1


def cmd_run(
    config_path: Path | None,
    enable_on_start: bool | None,
    debug: bool,
    model: str | None,
    offline: bool,
    quality: str | None,
) -> int:
    from daemon.dbus_service import run_dbus_service
    from daemon.state_machine import WorkLogDaemon

    config = load_config(config_path)
    _apply_stt_overrides(config, model, offline, quality)
    level = "debug" if debug else config.daemon.log_level
    setup_logging(config.log_path, verbose=debug, level_name=level)
    _log_stt_banner(config)
    daemon = WorkLogDaemon(config)

    should_enable = (
        enable_on_start
        if enable_on_start is not None
        else config.daemon.enabled_on_start
    )
    if should_enable:
        daemon.enable()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def shutdown(*_args):
        daemon.disable()
        for task in asyncio.all_tasks(loop):
            task.cancel()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, shutdown)

    try:
        loop.run_until_complete(run_dbus_service(daemon))
    except asyncio.CancelledError:
        pass
    finally:
        daemon.disable()
        loop.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mattermost Speech-to-WorkLog daemon")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to settings.toml (default: ~/.config/worklog-daemon/settings.toml)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG logs (recording / STT / Mattermost stages)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run daemon with D-Bus service")
    run_p.add_argument("--enable", action="store_true", help="Start listening immediately")
    run_p.add_argument("--no-enable", action="store_true", help="Start disabled")
    run_p.add_argument("--model", default=None, help="Override [stt].model preset/path")
    run_p.add_argument("--offline", action="store_true", help="Do not download models (inference still local)")
    run_p.add_argument(
        "--quality",
        choices=["economy", "balanced", "quality", "max_vram"],
        default=None,
        help="VRAM/accuracy profile",
    )

    rec_p = sub.add_parser("record", help="Manual record and post (MVP test)")
    rec_p.add_argument("--duration", type=float, default=30.0, help="Recording seconds")
    rec_p.add_argument("--model", default=None, help="Override [stt].model preset/path")
    rec_p.add_argument("--offline", action="store_true", help="Do not download models (inference still local)")
    rec_p.add_argument(
        "--quality",
        choices=["economy", "balanced", "quality", "max_vram"],
        default=None,
        help="VRAM/accuracy profile",
    )

    test_p = sub.add_parser("test-mattermost", help="Test Mattermost connection and post")
    test_p.add_argument("--message", default="🎙️ WorkLog test message", help="Message to post")

    sub.add_parser("list-channels", help="List channels your token can access (find channel_id)")
    list_models_p = sub.add_parser("list-models", help="List built-in local STT model presets")
    list_models_p.add_argument(
        "--remote-size",
        action="store_true",
        help="Query HuggingFace for current file sizes (needs network)",
    )

    dl_p = sub.add_parser("download-model", help="Download an STT model after size confirmation")
    dl_p.add_argument("name", help="Preset (fa-large, small, …) or HuggingFace repo id")
    dl_p.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")
    dl_p.add_argument(
        "--download-root",
        default=None,
        help="Override cache directory (default: [stt].download_root)",
    )

    args = parser.parse_args(argv)

    if args.command == "run":
        enable = True if args.enable else False if args.no_enable else None
        return cmd_run(args.config, enable, args.debug, args.model, args.offline, args.quality)
    if args.command == "record":
        return cmd_record(args.config, args.duration, args.debug, args.model, args.offline, args.quality)
    if args.command == "test-mattermost":
        return cmd_test_mattermost(args.config, args.message, args.debug)
    if args.command == "list-channels":
        return cmd_list_channels(args.config, args.debug)
    if args.command == "list-models":
        return cmd_list_models(show_remote_size=args.remote_size)
    if args.command == "download-model":
        return cmd_download_model(args.config, args.name, args.yes, args.download_root)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
