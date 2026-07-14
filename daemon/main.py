"""Entry point for the worklog daemon and CLI commands."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

from daemon.config import load_config
from daemon.dbus_service import run_dbus_service
from daemon.mattermost.client import MattermostAPIError, MattermostClient
from daemon.state_machine import WorkLogDaemon

CHANNEL_TYPES = {"O": "public", "P": "private", "D": "DM", "G": "group"}


def setup_logging(log_path: Path, verbose: bool = False) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if verbose else logging.INFO
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path, encoding="utf-8"),
    ]
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )


def cmd_test_mattermost(config_path: Path | None, message: str) -> int:
    config = load_config(config_path)
    setup_logging(config.log_path, verbose=False)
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


def cmd_list_channels(config_path: Path | None) -> int:
    config = load_config(config_path)
    setup_logging(config.log_path, verbose=False)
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


def cmd_record(config_path: Path | None, duration: float) -> int:
    config = load_config(config_path)
    setup_logging(config.log_path, verbose=True)
    daemon = WorkLogDaemon(config)
    message = daemon.record_and_post(duration=duration)
    print(message or "(no speech detected)")
    return 0 if message else 1


def cmd_run(config_path: Path | None, enable_on_start: bool | None) -> int:
    config = load_config(config_path)
    setup_logging(config.log_path, verbose=True)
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
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run daemon with D-Bus service")
    run_p.add_argument("--enable", action="store_true", help="Start listening immediately")
    run_p.add_argument("--no-enable", action="store_true", help="Start disabled")

    rec_p = sub.add_parser("record", help="Manual record and post (MVP test)")
    rec_p.add_argument("--duration", type=float, default=30.0, help="Recording seconds")

    test_p = sub.add_parser("test-mattermost", help="Test Mattermost connection and post")
    test_p.add_argument("--message", default="🎙️ WorkLog test message", help="Message to post")

    sub.add_parser("list-channels", help="List channels your token can access (find channel_id)")

    args = parser.parse_args(argv)

    if args.command == "run":
        enable = True if args.enable else False if args.no_enable else None
        return cmd_run(args.config, enable)
    if args.command == "record":
        return cmd_record(args.config, args.duration)
    if args.command == "test-mattermost":
        return cmd_test_mattermost(args.config, args.message)
    if args.command == "list-channels":
        return cmd_list_channels(args.config)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
