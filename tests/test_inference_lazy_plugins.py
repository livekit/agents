"""inference classes that live in a plugin work in a job on the thread executor."""

from __future__ import annotations

import asyncio
import builtins
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from livekit.agents import AgentServer, JobContext, JobExecutorType, inference

pytestmark = pytest.mark.unit

_PLUGIN = "_lazy_plugin_under_test"


@pytest.fixture
def lazy_plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """An installed plugin, not imported yet, in place of the google plugin."""
    module = tmp_path / f"{_PLUGIN}.py"
    module.write_text("import threading\n\nIMPORTED_ON = threading.current_thread()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(inference, "_LAZY_PLUGINS", (_PLUGIN,))
    sys.modules.pop(_PLUGIN, None)
    yield module
    sys.modules.pop(_PLUGIN, None)


def test_preload_imports_an_installed_plugin_on_the_main_thread(lazy_plugin: Path) -> None:
    inference._preload_plugins()
    assert sys.modules[_PLUGIN].IMPORTED_ON is threading.main_thread()


def test_preload_does_nothing_off_the_main_thread(lazy_plugin: Path) -> None:
    thread = threading.Thread(target=inference._preload_plugins)
    thread.start()
    thread.join()
    assert _PLUGIN not in sys.modules


def test_preload_skips_a_plugin_that_is_not_installed(
    lazy_plugin: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(inference, "_LAZY_PLUGINS", ("_lazy_plugin_not_installed",))
    inference._preload_plugins()
    assert "_lazy_plugin_not_installed" not in sys.modules


def test_preload_leaves_a_failing_plugin_to_its_first_use(lazy_plugin: Path) -> None:
    lazy_plugin.write_text("raise RuntimeError('broken plugin')\n")
    inference._preload_plugins()
    assert _PLUGIN not in sys.modules


def test_gemini_realtime_first_used_off_the_main_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _import(name: str, *args: object, **kwargs: object) -> object:
        if name == "livekit.plugins.google.realtime":
            raise RuntimeError("Plugins must be registered on the main thread")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", _import)
    with pytest.raises(RuntimeError, match="import livekit.plugins.google on the main thread"):
        inference.GeminiRealtime  # noqa: B018


async def _noop_entrypoint(ctx: JobContext) -> None:
    pass


@pytest.mark.parametrize("executor", [JobExecutorType.THREAD, JobExecutorType.PROCESS])
async def test_the_server_preloads_once_for_the_thread_executor(
    monkeypatch: pytest.MonkeyPatch, executor: JobExecutorType
) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(
        inference,
        "_preload_plugins",
        lambda: calls.append(threading.current_thread() is threading.main_thread()),
    )
    server = AgentServer(
        ws_url="ws://127.0.0.1:1",  # connection refused, so run() ends after startup
        api_key="devkey",
        api_secret="devsecret",
        max_retry=0,
        num_idle_processes=0,
        job_executor_type=executor,
    )
    server.rtc_session()(_noop_entrypoint)
    server._simulation = True  # skip binding the health HTTP server

    fake_pool = MagicMock()
    fake_pool.start = AsyncMock()
    fake_pool.aclose = AsyncMock()
    fake_pool.processes = []

    with patch("livekit.agents.ipc.proc_pool.ProcPool", return_value=fake_pool):
        try:
            with pytest.raises(RuntimeError, match="failed to connect"):
                await asyncio.wait_for(server.run(devmode=True), timeout=10)
        finally:
            await server.aclose()
    assert calls == ([True] if executor == JobExecutorType.THREAD else [])


def test_the_console_preloads_before_its_server_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.agents.cli import _legacy

    calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        inference,
        "_preload_plugins",
        lambda: calls.append(("preload", threading.current_thread() is threading.main_thread())),
    )
    monkeypatch.setattr(
        _legacy._ConsoleWorker,
        "_worker_thread",
        lambda self: calls.append(
            ("server", threading.current_thread() is threading.main_thread())
        ),
    )
    worker = _legacy._ConsoleWorker(server=None, shutdown_cb=lambda: None)  # type: ignore[arg-type]
    worker.start()
    worker.join()
    assert calls == [("preload", True), ("server", False)]
