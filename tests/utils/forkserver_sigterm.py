"""Exercise a service-wide SIGTERM with an active job and no LiveKit connection."""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import signal
from functools import partial
from multiprocessing.connection import Connection

from livekit.agents import AgentServer, JobContext
from livekit.agents.inference_runner import _InferenceRunner
from livekit.agents.ipc.job_proc_executor import ProcJobExecutor


class _Echo(_InferenceRunner):
    INFERENCE_METHOD = "echo"

    def initialize(self) -> None:
        pass

    def run(self, data: bytes) -> bytes:
        return data


async def _job(ctx: JobContext, *, pipe: Connection) -> None:
    with pipe:
        pipe.send("ready")
        if not pipe.poll(10) or pipe.recv() != "finish":
            raise RuntimeError("worker did not release the job")
        # A draining job can still need its inference process.
        result = await ctx.inference_executor.do_inference("echo", b"finished")
        pipe.send(result)
    ctx.shutdown()


def _sibling() -> None:
    # This is an unrelated multiprocessing child using the same forkserver.
    os.kill(os.getpid(), signal.SIGTERM)


async def _main() -> None:
    if os.getsid(0) != os.getpid():
        raise RuntimeError("run this helper in a new session")

    _InferenceRunner.register_runner(_Echo)
    context = mp.get_context("forkserver")
    parent, child = context.Pipe()
    server = AgentServer(multiprocessing_context="forkserver", num_idle_processes=0)
    server._simulation = True
    server.rtc_session(partial(_job, pipe=child))
    started = asyncio.Event()
    server.on("worker_started", started.set)
    stopping = asyncio.Event()
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, stopping.set)
    running = asyncio.create_task(server.run(unregistered=True))
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
        await server.simulate_job(room="test", fake_job=True)
        child.close()
        assert await asyncio.to_thread(parent.poll, 10)
        assert parent.recv() == "ready"
        (proc,) = server._proc_pool.processes
        assert isinstance(proc, ProcJobExecutor)

        os.killpg(os.getpid(), signal.SIGTERM)
        await asyncio.wait_for(stopping.wait(), timeout=5)
        # Release the job only once drain() yields to the event loop.
        loop.call_soon(parent.send, "finish")
        await server.drain(timeout=10)
        assert proc.exitcode == 0, proc.exitcode
        assert parent.poll() and parent.recv() == b"finished"

        sibling = context.Process(target=_sibling)
        sibling.start()
        sibling.join(5)
        assert sibling.exitcode == -signal.SIGTERM, sibling.exitcode
    finally:
        parent.close()
        child.close()
        await server.aclose()
        await running


if __name__ == "__main__":
    asyncio.run(_main())
