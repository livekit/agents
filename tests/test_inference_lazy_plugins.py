"""inference classes that live in a plugin work in a job on the thread executor."""

from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

# a fresh interpreter: in this one, other tests have imported the google plugin already
_JOB_ON_A_THREAD = textwrap.dedent(
    """
    import asyncio
    import multiprocessing as mp
    import sys
    import threading
    import uuid

    from livekit.agents import JobContext, inference, ipc, job
    from livekit.protocol import agent

    assert "livekit.plugins.google" not in sys.modules
    result = {}


    async def _entrypoint(ctx: JobContext) -> None:
        try:
            result["class"] = inference.GeminiRealtime.__name__
        except Exception as e:
            result["error"] = repr(e)
        ctx.shutdown("done")


    async def main() -> None:
        pool = ipc.proc_pool.ProcPool(
            initialize_process_fnc=lambda proc: None,
            job_entrypoint_fnc=_entrypoint,
            session_end_fnc=None,
            simulation_end_fnc=None,
            num_idle_processes=1,
            job_executor_type=job.JobExecutorType.THREAD,
            initialize_timeout=20.0,
            close_timeout=20.0,
            session_end_timeout=300.0,
            inference_executor=None,
            memory_warn_mb=0,
            memory_limit_mb=0,
            http_proxy=None,
            http_proxy_from_env=False,
            mp_ctx=mp.get_context("spawn"),
            loop=asyncio.get_running_loop(),
        )
        info = job.RunningJobInfo(
            job=agent.Job(id=f"fake_job_{uuid.uuid4().hex}", type=agent.JobType.JT_ROOM),
            url="fake_url",
            token="fake_token",
            accept_arguments=job.JobAcceptArguments(name="", identity="", metadata=""),
            worker_id="fake_id",
            fake_job=True,
        )
        try:
            await pool.start()
            await pool.launch_job(info).wait_for_launch()
            for _ in range(400):
                if result:
                    break
                await asyncio.sleep(0.05)
        finally:
            await pool.aclose()
        print(repr(result))


    if sys.argv[1] == "main":
        asyncio.run(main())
    else:
        # the console's server loop runs on a thread of its own, after preloading on this one
        inference._preload_plugins()
        loop_thread = threading.Thread(target=lambda: asyncio.run(main()))
        loop_thread.start()
        loop_thread.join()
    """
)


@pytest.mark.parametrize("server_loop", ["main", "own_thread"])
def test_gemini_realtime_on_the_thread_executor(tmp_path: Path, server_loop: str) -> None:
    script = tmp_path / "job_on_a_thread.py"
    script.write_text(_JOB_ON_A_THREAD)
    proc = subprocess.run(
        [sys.executable, str(script), server_loop], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    result = ast.literal_eval(proc.stdout.strip().splitlines()[-1])
    assert result == {"class": "GeminiRealtime"}, result


def test_the_console_preloads_before_its_server_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.agents import inference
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
