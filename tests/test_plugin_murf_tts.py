from __future__ import annotations

import asyncio
import json

import aiohttp
import pytest

from livekit.agents import APIConnectOptions, APIError
from livekit.plugins.murf import TTS

from .stt_reconnect import FakeWebSocket

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


class ErrorSocket(FakeWebSocket):
    """Answers text with an error frame and stays open, as Murf does for an unknown voice."""

    def __init__(self, error_code: str) -> None:
        super().__init__()
        self._error_code = error_code

    async def send_str(self, data: str) -> None:
        packet = json.loads(data)
        if "text" in packet:
            error = {
                "error": "something went wrong",
                "error_code": self._error_code,
                "fatal": True,
                "context_id": packet["context_id"],
            }
            self.incoming.put_nowait(
                aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(error), "")
            )


@pytest.mark.parametrize(
    ("error_code", "attempts"),
    [("INVALID_VOICE", 1), ("REGION_ACCESS_DENIED", 1), ("INTERNAL_ERROR", 2)],
)
async def test_error_frame_fails_the_stream(
    monkeypatch: pytest.MonkeyPatch, error_code: str, attempts: int
) -> None:
    sockets: list[ErrorSocket] = []

    async def connect_ws(self: TTS, timeout: float) -> ErrorSocket:
        sockets.append(ErrorSocket(error_code))
        return sockets[-1]

    monkeypatch.setattr(TTS, "_connect_ws", connect_ws)
    tts = TTS(api_key="test-key")
    try:
        async with asyncio.timeout(60):
            async with tts.stream(conn_options=APIConnectOptions(max_retry=1)) as stream:
                stream.push_text("Hello there.")
                stream.end_input()
                with pytest.raises(APIError, match=f"{error_code}: something went wrong"):
                    async for _ in stream:
                        pass
    finally:
        await tts.aclose()

    # an unknown voice or a blocked region fails the same way again, so it is not retried
    assert len(sockets) == attempts
