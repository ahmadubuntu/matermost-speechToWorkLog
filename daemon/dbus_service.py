"""D-Bus service for GNOME Shell extension integration."""

from __future__ import annotations

import asyncio
import logging

from dbus_next.aio import MessageBus
from dbus_next.constants import BusType, RequestNameReply
from dbus_next.service import ServiceInterface, method, signal

from daemon.state_machine import DaemonState, WorkLogDaemon

logger = logging.getLogger(__name__)

DBUS_NAME = "com.matermost.WorkLog"
DBUS_PATH = "/com/matermost/WorkLog"
DBUS_INTERFACE = "com.matermost.WorkLog"


class WorkLogDBusInterface(ServiceInterface):
    def __init__(self, daemon: WorkLogDaemon) -> None:
        super().__init__(DBUS_INTERFACE)
        self._daemon = daemon
        daemon.add_listener(self._on_state_change)

    def _on_state_change(self, change) -> None:
        self.StatusChanged(change.state.value, change.message)

    @method()
    def Enable(self) -> "s":
        self._daemon.enable()
        return "ok"

    @method()
    def Disable(self) -> "s":
        self._daemon.disable()
        return "ok"

    @method()
    def Toggle(self) -> "s":
        if self._daemon.state == DaemonState.DISABLED:
            self._daemon.enable()
            return "enabled"
        self._daemon.disable()
        return "disabled"

    @method()
    def GetStatus(self) -> "ss":
        status = self._daemon.get_status()
        # dbus_next requires a list for multi-arg out signatures (not a tuple)
        return [status["state"], status["message"]]

    @method()
    def GetConfig(self) -> "ss":
        return [
            self._daemon._config.wake_word.wake_phrase,
            self._daemon._config.wake_word.stop_phrase,
        ]

    @signal()
    def StatusChanged(self, state: "s", message: "s") -> "ss":
        return [state, message]


async def run_dbus_service(daemon: WorkLogDaemon) -> None:
    bus = await MessageBus(bus_type=BusType.SESSION).connect()
    interface = WorkLogDBusInterface(daemon)
    bus.export(DBUS_PATH, interface)

    reply = await bus.request_name(DBUS_NAME)
    if reply != RequestNameReply.PRIMARY_OWNER:
        logger.warning("Could not acquire D-Bus name %s (reply=%s)", DBUS_NAME, reply)
        return

    logger.info("D-Bus service running at %s", DBUS_NAME)
    await asyncio.Future()
