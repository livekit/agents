"""Behavioral: worker socket close must not leave later replies hung on playout.

Spins a local aiohttp worker, drives AvatarSession._main_task against it, closes
the sockets, then asserts AgentSession.shutdown(drain=False) and that a second
segment's wait_for_playout does not hang forever.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field

import aiohttp
from aiohttp import web
from livekit import rtc
from livekit.agents.voice.avatar import QueueAudioOutput

from livekit.plugins.akapulu.avatar import SAMPLE_RATE, AvatarSession, _WorkerTransportClosed


@dataclass
class _FakeAgentSession:
    interrupt_calls: list[dict] = field(default_factory=list)
    shutdown_calls: list[dict] = field(default_factory=list)

    async def interrupt(self, force: bool = False) -> None:
        self.interrupt_calls.append({"force": force})

    def shutdown(self, *, drain: bool = True) -> None:
        self.shutdown_calls.append({"drain": drain})

    def off(self, *args, **kwargs) -> None:
        return None


def _pcm_frame(*, samples: int = 480) -> rtc.AudioFrame:
    # 20 ms of silence at 24 kHz mono s16.
    data = b"\x00\x00" * samples
    return rtc.AudioFrame(
        data=data,
        sample_rate=SAMPLE_RATE,
        num_channels=1,
        samples_per_channel=samples,
    )


async def _run_local_worker(close_after_idle: asyncio.Event) -> tuple[str, web.AppRunner]:
    """Control + audio WS. Closes both after close_after_idle is set."""

    audio_path = "/v1/audio"
    control_sockets: list[web.WebSocketResponse] = []
    audio_sockets: list[web.WebSocketResponse] = []

    async def control_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30.0)
        await ws.prepare(request)
        control_sockets.append(ws)
        first = await ws.receive()
        if first.type != aiohttp.WSMsgType.TEXT:
            raise RuntimeError(f"control expected text hello, got {first.type}")
        body = json.loads(first.data)
        if body.get("type") != "livekit":
            raise RuntimeError(f"control hello type is {body.get('type')!r}")
        host = request.host
        scheme = "wss" if request.secure else "ws"
        await ws.send_json(
            {
                "type": "streams",
                "audio": f"{scheme}://{host}{audio_path}",
            }
        )
        try:
            async for _msg in ws:
                pass
        except (asyncio.CancelledError, ConnectionResetError):
            raise
        return ws

    async def audio_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30.0)
        await ws.prepare(request)
        audio_sockets.append(ws)
        try:
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                body = json.loads(msg.data)
                if body.get("type") == "speaking" and body.get("state") == "stopped":
                    await ws.send_json({"type": "idle"})
                    await close_after_idle.wait()
                    await ws.close()
                    for control in control_sockets:
                        if not control.closed:
                            await control.close()
                    return ws
        except (asyncio.CancelledError, ConnectionResetError):
            raise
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


async def test_worker_transport_close_shuts_down_and_second_playout_does_not_hang() -> None:
    close_after_idle = asyncio.Event()
    worker_wss, runner = await _run_local_worker(close_after_idle)
    session = _FakeAgentSession()
    avatar = AvatarSession(
        avatar_id=str(uuid.uuid4()),
        session_id=str(uuid.uuid4()),
    )
    avatar._agent_session = session  # type: ignore[assignment]
    avatar._http = aiohttp.ClientSession()
    avatar._audio_buffer = QueueAudioOutput(
        sample_rate=SAMPLE_RATE, wait_playback_start=True
    )
    await avatar._audio_buffer.start()
    avatar._session_id = str(uuid.uuid4())

    async def _fake_wait_worker_wss() -> str:
        return worker_wss

    avatar._wait_worker_wss = _fake_wait_worker_wss  # type: ignore[method-assign]
    # Skip the LiveKit video gate; this test is about the audio worker sockets.
    avatar._call_ready.set()

    main = asyncio.create_task(avatar._main_task(), name="test-main")

    # First reply: capture PCM, flush, wait for playout (worker idle ack).
    await asyncio.wait_for(avatar._audio_ready.wait(), timeout=5.0)
    first_playout = asyncio.create_task(
        avatar._audio_buffer.wait_for_playout(), name="first-playout"
    )
    await avatar._audio_buffer.capture_frame(_pcm_frame())
    avatar._audio_buffer.flush()
    # Worker acks idle after speaking/stopped; finish first playout, then drop sockets.
    await asyncio.wait_for(first_playout, timeout=5.0)
    close_after_idle.set()

    # Main task should treat socket close as transport loss.
    with _expect_worker_closed():
        await asyncio.wait_for(main, timeout=5.0)

    if not session.interrupt_calls:
        raise RuntimeError("worker close did not interrupt the AgentSession")
    if session.shutdown_calls != [{"drain": False}]:
        raise RuntimeError(
            f"worker close must shutdown(drain=False); got {session.shutdown_calls!r}"
        )

    # Second reply into the same queue: capture may ChanClosed after the queue
    # channel is closed, but QueueAudioOutput can still bump pending first.
    # wait_for_playout must finish (loss drain / shutdown path), not hang.
    capture_error: BaseException | None = None
    try:
        await avatar._audio_buffer.capture_frame(_pcm_frame())
        avatar._audio_buffer.flush()
    except BaseException as exc:
        capture_error = exc
    try:
        await asyncio.wait_for(avatar._audio_buffer.wait_for_playout(), timeout=1.0)
    except TimeoutError as exc:
        raise RuntimeError(
            "second wait_for_playout hung after worker loss "
            f"(capture_error={capture_error!r}; nobody finished the segment)"
        ) from exc

    await avatar.aclose()
    await runner.cleanup()


class _expect_worker_closed:
    def __enter__(self) -> _expect_worker_closed:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            raise RuntimeError("main task returned without _WorkerTransportClosed")
        if issubclass(exc_type, _WorkerTransportClosed):
            return True
        return False


def test_worker_transport_close_shuts_down_and_second_playout_does_not_hang_sync() -> None:
    asyncio.run(
        test_worker_transport_close_shuts_down_and_second_playout_does_not_hang()
    )


if __name__ == "__main__":
    test_worker_transport_close_shuts_down_and_second_playout_does_not_hang_sync()
    print("ok")
