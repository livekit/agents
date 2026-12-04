"""Owned subprocess applications and public text clients, shared across feature stories."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import sys
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from livekit.agents.a2a import AgentClient

from ..resources import STARTUP_SECONDS, Child, child_process, finish_cleanup
from ..sfu import KEY, SECRET
from .providers import SITE, Providers

ROOT = Path(__file__).resolve().parents[3]

if TYPE_CHECKING:
    from .voice import VoiceClient


class RunningApp:
    """An ordinary SDK application process; restarting preserves its environment, data and
    address."""

    def __init__(
        self, module: str, directory: Path, env: dict[str, str], voice: bool, python: str
    ) -> None:
        self.module, self.directory, self.env, self.voice = module, directory, env, voice
        self.python = python
        self.agent_name = env["LIVEKIT_AGENT_NAME"]
        self.url = ""
        self.child: Child | None = None
        self._process: AbstractAsyncContextManager[Child] | None = None
        self._attempt = 0

    def endpoint(self, name: str) -> str:
        return f"{self.url}/{name}"

    async def start(self) -> None:
        if self._process is not None:
            raise RuntimeError("application already started")
        self._attempt += 1
        marker = self.directory / f"ready-{self._attempt}.json"
        self._process = child_process(
            self.python,
            "-m",
            "tests.e2e.framework.runner",
            self.module,
            str(marker),
            "voice" if self.voice else "text",
            log=self.directory / f"app-{self._attempt}.log",
            env=self.env,
        )
        self.child = await self._process.__aenter__()
        async with asyncio.timeout(STARTUP_SECONDS):
            while not marker.exists():
                if self.child.process.returncode is not None:
                    raise RuntimeError(self.child.log.read_text())
                await asyncio.sleep(0.01)
        self.url = json.loads(marker.read_text())["url"]
        if self.url:
            self.env.setdefault("E2E_PUBLIC_PORT", str(urlsplit(self.url).port))

    async def stop(self) -> None:
        if self._process is not None:
            # a paused process wakes to stop
            with contextlib.suppress(ProcessLookupError, PermissionError):
                self._signal(signal.SIGCONT)
            process, self._process = self._process, None
            await process.__aexit__(None, None, None)

    async def kill(self) -> None:
        if self.child is not None:
            await self.child.kill()
        await self.stop()

    async def restart(self) -> None:
        await self.stop()
        await self.start()

    def pause(self) -> None:
        """Freeze the whole process group, as a hung host: its sockets stay open, unanswered."""
        self._signal(signal.SIGSTOP)

    def resume(self) -> None:
        self._signal(signal.SIGCONT)

    def shut_down(self) -> None:
        """Begin a clean shutdown, as a deployment's stop does; `exited()` waits for its end."""
        self._signal(signal.SIGINT)

    async def exited(self, timeout: float) -> None:
        assert self.child is not None, "the application never started"
        async with asyncio.timeout(timeout):
            await self.child.process.wait()

    def _signal(self, sig: signal.Signals) -> None:
        assert self.child is not None, "the application never started"
        os.killpg(self.child.process.pid, sig)


class E2E:
    """Fixture facade over the existing subprocess, SFU and client infrastructure."""

    def __init__(self, directory: Path, sfu: Callable[[], str]) -> None:
        self.directory, self._sfu = directory, sfu
        self._resources = AsyncExitStack()
        self._apps = 0

    async def start_app(
        self,
        module: str,
        *,
        env: Mapping[str, str] | None = None,
        voice: bool = False,
        python: str = sys.executable,
        path: Path | None = None,
        providers: Providers | None = None,
        project: bool = False,
    ) -> RunningApp:
        """Run `module` (importable from `path` when given) in its own process. `providers`
        replaces its inference models and speech before it is imported. `project` runs it
        against the configured LiveKit project (`LIVEKIT_URL`, key and secret): its rooms,
        endpoint routing and AgentDB, instead of the isolated SFU and local credentials."""
        self._apps += 1
        directory = self.directory / f"app-{self._apps}"
        directory.mkdir()
        child_env = dict(os.environ)
        if project:
            missing = [
                v
                for v in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
                if not os.environ.get(v)
            ]
            if missing:
                raise RuntimeError(f"a project app needs {', '.join(missing)}")
        # Each app uses private local credentials/data; exported project routing cannot affect it.
        for name in (
            "LIVEKIT_URL",
            "LIVEKIT_AGENT_NAME_OVERRIDE",
            "LIVEKIT_AGENT_DEPLOYMENT",
            "LIVEKIT_AGENT_VERSION",
        ):
            child_env.pop(name, None)
        name = "e2e-" + uuid.uuid4().hex
        roots = [str(ROOT / "python/livekit-agents"), str(ROOT)]
        if path is not None:
            roots.insert(0, str(path))
            child_env["E2E_APP_MAIN"] = "1"
        if providers is not None:
            roots.insert(0, str(SITE))
            child_env.update(providers.environment())
        if project:
            child_env["LIVEKIT_URL"] = os.environ["LIVEKIT_URL"]
        else:
            child_env.update(LIVEKIT_API_KEY=KEY, LIVEKIT_API_SECRET=SECRET)
        child_env.update(
            LIVEKIT_AGENT_NAME=name,
            # An application that names itself still registers under the test's name.
            LIVEKIT_AGENT_NAME_OVERRIDE=name,
            LIVEKIT_AGENT_THREADS_DIR=str(directory / "threads"),
            E2E_ARTIFACT_DIR=str(directory),
            PYTHONPATH=os.pathsep.join(roots),
        )
        if voice and not project:
            child_env["LIVEKIT_URL"] = self._sfu()
        child_env.update(env or {})
        app = RunningApp(module, directory, child_env, voice, python)
        self._resources.push_async_callback(app.stop)
        await app.start()
        return app

    @asynccontextmanager
    async def text_client(
        self, app: RunningApp, endpoint: str = "desk"
    ) -> AsyncIterator[AgentClient]:
        # The local unregistered listener vouches for callers, just like the console listener.
        client = AgentClient(app.endpoint(endpoint))
        try:
            yield client
        finally:
            await client.aclose()

    def voice_client(
        self, app: RunningApp, *, phrases: Mapping[int, str] | None = None, thread_id: str = ""
    ) -> AbstractAsyncContextManager[VoiceClient]:
        """A caller; `thread_id` makes the dispatch carry the call's durable thread."""
        from .voice import connected_voice

        return (
            connected_voice(app, phrases=phrases, thread_id=thread_id)
            if phrases is not None
            else connected_voice(app, thread_id=thread_id)
        )

    async def aclose(self) -> None:
        await finish_cleanup(self._resources.aclose())
