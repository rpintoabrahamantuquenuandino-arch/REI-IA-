"""Register daemon state only after Uvicorn has opened its listening socket."""

from __future__ import annotations

import os
import socket
import logging
from typing import Any

import uvicorn

from ultron.cli.daemon_cmd import clear_server_state, record_server_state


class _QuietPollingAccessLog(logging.Filter):
    """Drop routine access lines from endpoints the HUD polls continuously."""

    _quiet_paths = {"/health", "/v1/ultron/stats", "/v1/ultron/events"}

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if not isinstance(args, tuple) or len(args) < 3:
            return True
        path = str(args[2]).split("?", 1)[0]
        return path not in self._quiet_paths


class DaemonServer(uvicorn.Server):
    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        if not self.started:
            return
        listener = next(
            sock for server in self.servers for sock in (server.sockets or [])
        )
        host, port = listener.getsockname()[:2]
        try:
            record_server_state(os.getpid(), host, port)
        except Exception:
            # A second supervised server must not take over an existing live
            # daemon's entry. Close this listener and its application cleanly.
            await self.shutdown(sockets=sockets)
            raise


def run_server(app: Any, *, host: str, port: int, log_level: str = "info") -> None:
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _QuietPollingAccessLog) for f in access_logger.filters):
        access_logger.addFilter(_QuietPollingAccessLog())
    server = DaemonServer(
        uvicorn.Config(app, host=host, port=port, log_level=log_level)
    )
    try:
        server.run()
    finally:
        # Includes startup failure: remove a parent-created pending entry, but
        # never an entry belonging to a different server process.
        clear_server_state(os.getpid())
