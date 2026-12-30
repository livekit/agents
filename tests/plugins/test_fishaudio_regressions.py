"""Fish Audio TTS regressions: socket reuse, User-Agent and error events."""

import msgpack  # type: ignore[import-untyped]  # msgpack ships no type information
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import APIConnectOptions, APIError, http
from livekit.plugins.fishaudio import TTS
from livekit.plugins.fishaudio.tts import USER_AGENT


async def test_a_short_reply_flushes_on_finish_and_the_next_reuses_its_socket() -> None:
    """A one-chunk reply plays whole when Fish finishes it, and the next reply reuses the socket.

    https://github.com/livekit/agents/pull/6368 (its cold-start prebuffer was dropped by
    https://github.com/livekit/agents/pull/6423: playout starts on the first chunk)
    """
    connections = 0
    pcm = b"\x03\x00" * 2400

    async def speak(request: web.Request) -> web.StreamResponse:
        nonlocal connections
        connections += 1
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            packet = msgpack.unpackb(msg.data, raw=False)
            if packet["event"] == "stop":
                await ws.send_bytes(
                    msgpack.packb({"event": "audio", "audio": pcm}, use_bin_type=True)
                )
                await ws.send_bytes(
                    msgpack.packb({"event": "finish", "reason": "stop"}, use_bin_type=True)
                )
        return ws

    app = web.Application()
    app.router.add_get("/v1/tts/live", speak)
    async with TestServer(app) as server, http.open() as session:
        provider = TTS(
            api_key="key",
            output_format="pcm",
            sample_rate=24000,
            base_url=str(server.make_url("")),
            http_session=session,
        )
        try:
            for _ in range(2):
                async with provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
                    stream.push_text("Hello.")
                    stream.end_input()
                    frames = [ev async for ev in stream]
                assert b"".join(bytes(ev.frame.data) for ev in frames) == pcm
            assert connections == 1
        finally:
            await provider.aclose()


async def test_both_tts_paths_name_the_plugin_in_the_user_agent() -> None:
    """The one-shot POST /v1/tts and the /v1/tts/live socket both send the plugin's User-Agent.

    https://github.com/livekit/agents/pull/9506
    """
    user_agents: dict[str, str] = {}
    pcm = b"\x03\x00" * 2400

    async def synthesize(request: web.Request) -> web.Response:
        user_agents["http"] = request.headers.get("User-Agent", "")
        return web.Response(body=pcm, content_type="audio/pcm")

    async def speak(request: web.Request) -> web.StreamResponse:
        user_agents["ws"] = request.headers.get("User-Agent", "")
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            if msgpack.unpackb(msg.data, raw=False)["event"] == "stop":
                await ws.send_bytes(
                    msgpack.packb({"event": "audio", "audio": pcm}, use_bin_type=True)
                )
                await ws.send_bytes(
                    msgpack.packb({"event": "finish", "reason": "stop"}, use_bin_type=True)
                )
        return ws

    app = web.Application()
    app.router.add_post("/v1/tts", synthesize)
    app.router.add_get("/v1/tts/live", speak)
    async with TestServer(app) as server, http.open() as session:
        provider = TTS(
            api_key="key",
            output_format="pcm",
            sample_rate=24000,
            base_url=str(server.make_url("")),
            http_session=session,
        )
        options = APIConnectOptions(max_retry=0)
        try:
            async with provider.synthesize("Hello.", conn_options=options) as chunked:
                # the last frame is padded to a full frame with silence
                assert b"".join([bytes(ev.frame.data) async for ev in chunked]).startswith(pcm)
            async with provider.stream(conn_options=options) as stream:
                stream.push_text("Hello.")
                stream.end_input()
                assert b"".join([bytes(ev.frame.data) async for ev in stream]) == pcm
        finally:
            await provider.aclose()

    assert user_agents["http"] == USER_AGENT
    assert user_agents["ws"] == USER_AGENT


async def _tts_answering_with_an_error(text: str) -> tuple[APIError, int]:
    """A /v1/tts/live server that answers every session with an `error` event and no `finish`,
    leaving the socket open as Fish does. Returns the raised error and how many sockets opened."""
    connections = 0

    async def speak(request: web.Request) -> web.StreamResponse:
        nonlocal connections
        connections += 1
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            if msgpack.unpackb(msg.data, raw=False)["event"] == "start":
                await ws.send_bytes(msgpack.packb({"event": "error", "error": text}))
        return ws

    app = web.Application()
    app.router.add_get("/v1/tts/live", speak)
    async with TestServer(app) as server, http.open() as session:
        provider = TTS(api_key="key", base_url=str(server.make_url("")), http_session=session)
        try:
            options = APIConnectOptions(max_retry=1, retry_interval=0)
            async with provider.stream(conn_options=options) as stream:
                stream.push_text("Hello.")
                stream.end_input()
                with pytest.raises(APIError) as raised:
                    async for _ in stream:
                        pass
        finally:
            await provider.aclose()
    return raised.value, connections


async def test_an_error_event_for_a_refused_request_fails_the_stream_without_a_retry() -> None:
    """Fish's `error` event has no `finish` after it; the stream used to wait for good.

    https://github.com/livekit/agents/pull/9318
    """
    error, connections = await _tts_answering_with_an_error("Reference not found")

    assert error.kind == "invalid_request"
    assert not error.retryable
    assert error.detail == "Reference not found"
    assert connections == 1


async def test_any_other_error_event_is_retried_on_a_new_socket() -> None:
    """https://github.com/livekit/agents/pull/9318"""
    error, connections = await _tts_answering_with_an_error("Too many concurrent requests")

    assert error.retryable
    assert connections == 2
