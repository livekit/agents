"""Behavioral: wait_until_call_ready must raise when the worker dies before video ready.

_on_worker_transport_lost sets _call_ready to unblock the forwarder. That wake is
not a successful call_is_ready; the public wait must raise instead of returning.
"""

from __future__ import annotations

import asyncio
import uuid

import aiohttp
from aiohttp import web

from livekit.agents.voice.avatar import QueueAudioOutput
from livekit.plugins.akapulu.avatar import SAMPLE_RATE, AvatarSession, _WorkerTransportClosed


async def _run_worker_that_closes_after_streams() -> tuple[str, web.AppRunner]:
    audio_path = "/v1/audio"

    async def control_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30.0)
        await ws.prepare(request)
        first = await ws.receive()
        if first.type != aiohttp.WSMsgType.TEXT:
            raise RuntimeError(f"control expected text hello, got {first.type}")
        host = request.host
        scheme = "wss" if request.secure else "ws"
        await ws.send_json(
            {
                "type": "streams",
                "audio": f"{scheme}://{host}{audio_path}",
            }
        )
        # Drop both sockets before any video-ready path can run.
        await ws.close()
        return ws

    async def audio_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30.0)
        await ws.prepare(request)
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/v1/live", control_handler)
    app.router.add_get(audio_path, audio_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    sockets = site._server.sockets  # type: ignore[union-attr]
    if not sockets:
        raise RuntimeError("local worker has no bound socket")
    port = sockets[0].getsockname()[1]
    return f"ws://127.0.0.1:{port}/v1/live", runner


async def test_wait_until_call_ready_raises_when_worker_lost_before_ready() -> None:
    worker_wss, runner = await _run_worker_that_closes_after_streams()
    avatar = AvatarSession(
        avatar_id=str(uuid.uuid4()),
        session_id=str(uuid.uuid4()),
    )
    avatar._http = aiohttp.ClientSession()
    avatar._audio_buffer = QueueAudioOutput(sample_rate=SAMPLE_RATE, wait_playback_start=True)
    await avatar._audio_buffer.start()
    avatar._session_id = str(uuid.uuid4())

    async def _fake_wait_worker_wss() -> str:
        return worker_wss

    avatar._wait_worker_wss = _fake_wait_worker_wss  # type: ignore[method-assign]

    main = asyncio.create_task(avatar._main_task(), name="test-main-loss-before-ready")
    wait_task = asyncio.create_task(
        avatar.wait_until_call_ready(timeout=5.0),
        name="test-wait-ready",
    )

    wait_exc: BaseException | None = None
    try:
        await wait_task
    except BaseException as exc:
        wait_exc = exc

    if wait_exc is None:
        raise RuntimeError(
            "wait_until_call_ready returned successfully after worker loss before _ready_emitted"
        )
    if not isinstance(wait_exc, RuntimeError):
        raise RuntimeError(
            f"wait_until_call_ready must raise RuntimeError on loss; got {wait_exc!r}"
        )
    if "worker lost before call_is_ready" not in str(wait_exc):
        raise RuntimeError(f"wait_until_call_ready error text is wrong: {wait_exc!r}")
    if avatar._ready_emitted:
        raise RuntimeError("_ready_emitted must stay false when worker dies early")

    main_exc: BaseException | None = None
    try:
        await asyncio.wait_for(main, timeout=5.0)
    except BaseException as exc:
        main_exc = exc
    if not isinstance(main_exc, _WorkerTransportClosed):
        raise RuntimeError(f"main task must raise _WorkerTransportClosed; got {main_exc!r}")

    await avatar.aclose()
    await runner.cleanup()


def test_wait_until_call_ready_raises_when_worker_lost_before_ready_sync() -> None:
    asyncio.run(test_wait_until_call_ready_raises_when_worker_lost_before_ready())


if __name__ == "__main__":
    test_wait_until_call_ready_raises_when_worker_lost_before_ready_sync()
    print("ok")
