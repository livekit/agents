"""Tests for the Resemble TTS plugin's websocket stream."""

from __future__ import annotations

import asyncio

import aiohttp
import pytest
from aiohttp import web

from livekit.agents import APIConnectOptions, APIStatusError

pytestmark = pytest.mark.plugin("resemble")

# the error Resemble documents for a request it rejects; the socket stays open after it
REQUEST_ERROR = {
    "type": "error",
    "success": False,
    "error_name": "BadJSON",
    "error_params": {"explanation": "Provide your query in the 'data' field"},
    "message": "Invalid JSON",
    "status_code": 400,
}


async def test_request_error_on_an_open_socket_ends_the_stream(monkeypatch: pytest.MonkeyPatch):
    from livekit.plugins.resemble import TTS, tts as resemble_tts

    requests = 0

    async def handler(request: web.Request) -> web.WebSocketResponse:
        nonlocal requests
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for _ in ws:
            requests += 1
            await ws.send_json(REQUEST_ERROR)
        return ws

    app = web.Application()
    app.router.add_get("/stream", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    port = runner.addresses[0][1]
    monkeypatch.setattr(resemble_tts, "RESEMBLE_WEBSOCKET_URL", f"ws://127.0.0.1:{port}/stream")

    async def consume() -> None:
        async for _ in stream:
            pass

    try:
        async with aiohttp.ClientSession() as session:
            tts = TTS(api_key="test-key", http_session=session)
            stream = tts.stream(conn_options=APIConnectOptions(max_retry=2, retry_interval=0.01))
            try:
                stream.push_text("Hello there.")
                stream.end_input()
                with pytest.raises(APIStatusError) as exc_info:
                    await asyncio.wait_for(consume(), timeout=5)
            finally:
                await stream.aclose()
                await tts.aclose()
    finally:
        await runner.cleanup()

    assert exc_info.value.status_code == 400
    assert "BadJSON" in str(exc_info.value)
    assert requests == 1, "a rejected request is not retried"
