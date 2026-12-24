from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Any

import aiohttp
import pytest

from livekit.agents import APIConnectOptions
from livekit.plugins.murf import TTS

pytestmark = pytest.mark.unit


class _IdleClosingWS:
    def __init__(self) -> None:
        self._last_activity = time.time()
        self._messages: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()

    async def send_str(self, data: str) -> None:
        now = time.time()
        idle, self._last_activity = now - self._last_activity, now
        if idle >= 180:
            self._messages.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, 1000, None))
            return
        payload = json.loads(data)
        if payload.get("end"):
            reply = {"final": True, "context_id": payload["context_id"]}
        else:
            audio = base64.b64encode(b"\x01\x00" * 2400).decode()
            reply = {"audio": audio, "context_id": payload["context_id"]}
        self._messages.put_nowait(
            aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(reply), None)
        )

    async def receive(self) -> aiohttp.WSMessage:
        return await self._messages.get()

    async def close(self) -> None:
        pass


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
async def test_pool_does_not_reuse_a_socket_murf_closed_for_inactivity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def connect_ws(self: Any, timeout: float) -> Any:
        return _IdleClosingWS()

    monkeypatch.setattr(TTS, "_connect_ws", connect_ws)
    tts = TTS(api_key="test-key")
    try:
        for text in ("Thanks for calling.", "How can I help you today?"):
            async with tts.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
                stream.push_text(text)
                stream.end_input()
                assert [event async for event in stream]
            await asyncio.sleep(185)
    finally:
        await tts.aclose()
