"""Bootstrap an importable application; inference and tools live in the application module."""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
import signal
import socket
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ..ready import write_marker

if TYPE_CHECKING:
    from starlette.types import ASGIApp


async def run(module: str, marker: Path, registered: bool) -> None:
    application = importlib.import_module(module)
    factory = getattr(application, "create_app", None)
    if factory is not None:
        if registered:
            raise ValueError("an ASGI application cannot register as a voice worker")
        await _serve_asgi(factory, marker)
        return

    from livekit.agents import AgentServer
    from livekit.agents._generated.worker_options import ProcessOptions

    from ..resources import finish_cleanup, serving

    server = application.server
    if not isinstance(server, AgentServer):
        raise TypeError(f"{module}.server must be an AgentServer")
    # a diagnosis run reads the SDK's debug lines in the application's log
    if level := os.environ.get("E2E_LOG_LEVEL"):
        logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s")
        logging.getLogger("livekit.agents").setLevel(level.upper())
    # SIGTERM, the harness's teardown, closes at once; SIGINT drains first, as the CLI does
    stopped, draining = asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()

    def drain() -> None:
        draining.set()
        stopped.set()

    loop.add_signal_handler(signal.SIGTERM, stopped.set)
    loop.add_signal_handler(signal.SIGINT, drain)
    # a restarted application serves again where its callers already reach it
    port = int(os.environ.get("E2E_PUBLIC_PORT", "0"))

    if not registered:
        async with serving(server, port=port) as url:
            write_marker(marker, {"url": url})
            await stopped.wait()
            if draining.is_set():
                await server._drain()
        return

    # spawned as job_worker.py's are: the start method is under test in test_preload, not here
    server._update_options(
        ProcessOptions(multiprocessing_context="spawn"),
        listeners={"health": {"port": 0}, "public": {"port": port}},
        num_idle_processes=1,
    )
    started = asyncio.Event()
    server._on_started.append(started.set)
    running = asyncio.create_task(server._run(devmode=True))
    try:
        async with asyncio.timeout(30):
            while not started.is_set() or server.id in ("", "unregistered"):
                if running.done():
                    running.result()
                await asyncio.sleep(0.01)
        # Voice-only workers have no text listener. The client reaches them through dispatch.
        url = server._config.delegation_url("").rstrip("/") if server._a2a_endpoints else ""
        write_marker(marker, {"url": url})
        await stopped.wait()
        if draining.is_set():
            await server._drain()
    finally:

        async def close() -> None:
            await server.aclose()
            await running

        await finish_cleanup(close())


async def _serve_asgi(factory: Callable[[str], ASGIApp], marker: Path) -> None:
    """Run an ordinary ASGI factory without importing the LiveKit SDK into its process."""
    import uvicorn

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        server = uvicorn.Server(
            uvicorn.Config(factory(url), access_log=False, timeout_graceful_shutdown=5)
        )
        running = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(30):
                while not server.started:
                    if running.done():
                        running.result()
                        raise RuntimeError("the ASGI server exited before startup")
                    await asyncio.sleep(0.01)
            write_marker(marker, {"url": url})
            await running
        finally:
            server.should_exit = True
            await running


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1], Path(sys.argv[2]), sys.argv[3] == "voice"))
