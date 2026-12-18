"""Voicefinder Pulsar (`model="pulsar-1"`) against an in-process fake of its WebSocket."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any

import aiohttp
import pytest
from aiohttp import web

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
)
from livekit.agents.types import USERDATA_TIMED_TRANSCRIPT
from livekit.agents.voice.io import TimedString
from livekit.plugins import voicefinder

pytestmark = pytest.mark.unit

NO_RETRY = APIConnectOptions(max_retry=0, timeout=2.0)
WORD_PCM = b"\x01\x02" * 1200  # 50 ms of 16-bit mono at 24 kHz per word


class FakePulsar:
    """Speaks the client side of `wss://api.voicefinder.io/v1/pulsar?format=json`.

    Text of each context is buffered until `flush` or a `speak` with `"continue": false`; then
    every buffered word comes back as one audio message of `WORD_PCM`, followed by the phrase's
    word timestamps.
    """

    def __init__(
        self,
        *,
        handshake_status: int = 101,
        error_code: str | None = None,
        session_error: str | None = None,
        slow: bool = False,
        stale_context: bool = False,
    ) -> None:
        self.handshake_status = handshake_status
        self.error_code = error_code
        self.session_error = session_error
        self.slow = slow
        self.stale_context = stale_context
        self.received: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.query: list[dict[str, str]] = []
        self.connections = 0
        self.cancelled = asyncio.Event()

    async def handler(self, request: web.Request) -> web.StreamResponse:
        self.headers.append(dict(request.headers))
        self.query.append(dict(request.query))
        if self.handshake_status != 101:
            return web.json_response(
                {"detail": {"code": "pulsar_unavailable"}}, status=self.handshake_status
            )
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.connections += 1
        if self.session_error:
            await ws.send_json({"type": "error", "code": self.session_error, "message": "no"})
            await ws.send_json({"type": "closing", "reason": self.session_error})
            await ws.close()
            return ws
        await ws.send_json({"type": "session", "model": "pulsar", "sample_rate_native": 24000})

        buffers: dict[str, list[str]] = {}
        seqs: dict[str, int] = {}
        render_tasks: set[asyncio.Task[None]] = set()

        async def render(cid: str, words: list[str], then: str) -> None:
            seq = seqs.get(cid, 0)
            if self.stale_context:
                await ws.send_json(
                    {"type": "audio", "context_id": "old", "seq": 0, "audio": "AAAA"}
                )
                await ws.send_json({"type": "done", "context_id": "old"})
            for i, _ in enumerate(words):
                if self.slow:
                    await asyncio.sleep(0.05)
                await ws.send_json(
                    {
                        "type": "audio",
                        "context_id": cid,
                        "seq": seq + i,
                        "audio": base64.b64encode(WORD_PCM).decode(),
                        "sample_rate": 24000,
                    }
                )
            if words:
                # one timestamps message per phrase, relative to its first chunk
                await ws.send_json(
                    {
                        "type": "timestamps",
                        "context_id": cid,
                        "seq": seq,
                        "words": words,
                        "start": [i * 0.05 for i in range(len(words))],
                        "end": [(i + 1) * 0.05 for i in range(len(words))],
                    }
                )
            seqs[cid] = seq + len(words)
            await ws.send_json({"type": then, "context_id": cid})

        async for msg in ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            self.received.append(data)
            cid = data["context_id"]
            if data["type"] == "cancel":
                for t in render_tasks:
                    t.cancel()
                self.cancelled.set()
                await ws.send_json({"type": "cancelled", "context_id": cid})
                continue
            if data["type"] == "speak" and self.error_code:
                await ws.send_json(
                    {"type": "error", "context_id": cid, "code": self.error_code, "message": "x"}
                )
                continue
            buffers.setdefault(cid, []).extend(data.get("text", "").split())
            if data["type"] == "flush" or (data["type"] == "speak" and not data["continue"]):
                words, buffers[cid] = buffers[cid], []
                then = "flush_done" if data["type"] == "flush" else "done"
                task = asyncio.create_task(render(cid, words, then))
                render_tasks.add(task)
                task.add_done_callback(render_tasks.discard)
                if not self.slow:
                    await task
        return ws


@contextlib.asynccontextmanager
async def serve(fake: FakePulsar, **kwargs: Any) -> AsyncIterator[voicefinder.TTS]:
    app = web.Application()
    app.router.add_get("/v1/pulsar", fake.handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    async with aiohttp.ClientSession() as session:
        tts = voicefinder.TTS(
            model="pulsar-1",
            api_key="vf_test",
            base_url=f"http://127.0.0.1:{port}/v1",
            http_session=session,
            **kwargs,
        )
        try:
            yield tts
        finally:
            await tts.aclose()
            await runner.cleanup()


def _timed(ev: Any) -> list[TimedString]:
    return list(ev.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT) or [])


async def _stream(tts: voicefinder.TTS, tokens: list[str]) -> tuple[bytes, list[TimedString]]:
    pcm = b""
    timed: list[TimedString] = []
    async with tts.stream(conn_options=NO_RETRY) as stream:
        for tok in tokens:
            stream.push_text(tok)
        stream.end_input()
        async for ev in stream:
            pcm += bytes(ev.frame.data.cast("b"))
            timed += _timed(ev)
    return pcm, timed


def test_capabilities_follow_the_model() -> None:
    voyager = voicefinder.TTS(api_key="vf_test")
    assert not voyager.capabilities.streaming
    assert voyager.model == "voyager-1"
    pulsar = voicefinder.TTS(api_key="vf_test", model="pulsar-1")
    assert pulsar.capabilities.streaming and pulsar.capabilities.aligned_transcript
    assert pulsar.model == "pulsar-1"
    with pytest.raises(NotImplementedError):
        voyager.stream()
    with pytest.raises(ValueError):
        pulsar.update_options(model="voyager-1")


async def test_synthesize_speak_audio_done() -> None:
    fake = FakePulsar()
    async with serve(fake, voice="v1", language="es") as tts:
        pcm = b""
        timed: list[TimedString] = []
        async with tts.synthesize("Hola, buenos días.", conn_options=NO_RETRY) as stream:
            async for ev in stream:
                pcm += bytes(ev.frame.data.cast("b"))
                timed += _timed(ev)
    assert pcm[: 3 * len(WORD_PCM)] == WORD_PCM * 3
    assert fake.query == [{"format": "json"}]
    assert fake.headers[0]["xi-api-key"] == "vf_test"
    assert fake.headers[0]["User-Agent"].startswith("livekit-plugins-voicefinder/")
    (speak,) = fake.received
    assert speak == {
        "type": "speak",
        "context_id": speak["context_id"],
        "voice_id": "v1",
        "text": "Hola, buenos días.",
        "continue": False,
        "output_format": "pcm_24000",
        "language": "es",
    }
    assert [str(t) for t in timed] == ["Hola, ", "buenos ", "días. "]


async def test_stream_flushes_each_sentence_with_aligned_timestamps() -> None:
    fake = FakePulsar()
    async with serve(fake) as tts:
        pcm, timed = await _stream(
            tts, ["Hello there, ", "this is Voicefinder. ", "How are ", "you doing today?"]
        )
    kinds = [(m["type"], m.get("text"), m.get("continue")) for m in fake.received]
    assert kinds == [
        ("speak", "Hello there, this is Voicefinder. ", True),
        ("flush", None, None),
        ("speak", "How are you doing today? ", True),
        ("flush", None, None),
        ("speak", "", False),
    ]
    assert len({m["context_id"] for m in fake.received}) == 1
    assert pcm[: 9 * len(WORD_PCM)] == WORD_PCM * 9
    words = "Hello there, this is Voicefinder. How are you doing today?".split()
    assert [str(t) for t in timed] == [f"{w} " for w in words]
    # the second phrase starts after the first one's 250 ms of audio, not at 0
    assert [round(t.start_time, 3) for t in timed] == [round(i * 0.05, 3) for i in range(10)]


async def test_stream_reuses_the_socket_and_ignores_stale_contexts() -> None:
    fake = FakePulsar(stale_context=True)
    async with serve(fake) as tts:
        first, _ = await _stream(tts, ["One turn."])
        second, _ = await _stream(tts, ["Two turns now."])
    assert fake.connections == 1
    assert second[: 3 * len(WORD_PCM)] == WORD_PCM * 3
    assert b"\x00\x00\x00" not in first[: 2 * len(WORD_PCM)]  # "AAAA" of context "old"


async def test_interruption_cancels_the_turn() -> None:
    fake = FakePulsar(slow=True)
    async with serve(fake) as tts:
        stream = tts.stream(conn_options=NO_RETRY)
        stream.push_text("One two three four five six seven eight nine ten.")
        stream.flush()
        async for _ in stream:
            break  # first audio: the user barges in
        await stream.aclose()
        await asyncio.wait_for(fake.cancelled.wait(), 2)
    cancel = fake.received[-1]
    assert cancel["type"] == "cancel"
    assert cancel["context_id"] == fake.received[0]["context_id"]


@pytest.mark.parametrize(
    ("code", "retryable"),
    [("voice_not_found", False), ("content_policy_violation", False), ("engine_error", True)],
)
async def test_context_errors(code: str, retryable: bool) -> None:
    fake = FakePulsar(error_code=code)
    async with serve(fake) as tts:
        with pytest.raises(APIError) as exc:
            await _stream(tts, ["Hello there."])
    assert exc.value.retryable is retryable
    assert code in exc.value.message


async def test_session_error_before_any_turn() -> None:
    fake = FakePulsar(session_error="insufficient_credits")
    async with serve(fake) as tts:
        with pytest.raises(APIError) as exc:
            await _stream(tts, ["Hello there."])
    assert not exc.value.retryable
    assert "insufficient_credits" in exc.value.message


@pytest.mark.parametrize("status", [503, 403, 401])
async def test_no_preview_access_is_a_clear_status_error(status: int) -> None:
    fake = FakePulsar(handshake_status=status)
    async with serve(fake) as tts:
        with pytest.raises(APIStatusError) as exc:
            await _stream(tts, ["Hello there."])
    assert exc.value.status_code == status
    assert not exc.value.retryable
    assert "https://voicefinder.io/contact-sales?product=pulsar" in exc.value.message
    assert "vf_test" not in str(exc.value)


async def test_dropped_connection_is_a_connection_error() -> None:
    async def handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive()
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/v1/pulsar", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        async with aiohttp.ClientSession() as session:
            tts = voicefinder.TTS(
                model="pulsar-1",
                api_key="vf_test",
                base_url=f"http://127.0.0.1:{port}/v1",
                http_session=session,
            )
            with pytest.raises((APIStatusError, APIConnectionError)):
                await _stream(tts, ["Hello there."])
            await tts.aclose()
    finally:
        await runner.cleanup()


def test_pulsar_url_comes_from_base_url() -> None:
    tts = voicefinder.TTS(api_key="vf_test", model="pulsar-1")
    assert tts._opts.pulsar_url() == "wss://api.voicefinder.io/v1/pulsar?format=json"
