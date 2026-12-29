from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError
from livekit.agents.llm import ChatContext
from livekit.plugins import trueopen
from livekit.plugins.trueopen.services import _phrases

pytestmark = pytest.mark.unit


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> list[httpx2.Request]:
    calls: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        data = json.loads(request.content)
        if request.url.path == "/v1/chat/completions":
            event = {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": data["model"],
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "Hello"},
                        "finish_reason": "stop",
                    }
                ],
            }
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode(),
            )
        if data["input"] == "busy":
            return httpx2.Response(429, headers={"x-request-id": "test-id"})
        if data["input"] == "invalid":
            return httpx2.Response(200, json={"error": "unexpected"})
        return httpx2.Response(
            200, headers={"content-type": "audio/pcm"}, content=b"\x01\x00" * 2400
        )

    class Client(httpx2.AsyncClient):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(transport=httpx2.MockTransport(handle), **kwargs)

    monkeypatch.setattr(httpx2, "AsyncClient", Client)
    monkeypatch.setenv("TRUEOPEN_API_KEY", "unit-test")
    return calls


async def test_huihui_stream(requests: list[httpx2.Request]) -> None:
    model = trueopen.LLM()
    ctx = ChatContext.empty()
    ctx.add_message(role="user", content="Hi")
    try:
        async with model.chat(chat_ctx=ctx, conn_options=APIConnectOptions(max_retry=0)) as stream:
            parts = [chunk.delta.content async for chunk in stream if chunk.delta]
        assert "Hello" in parts
        (req,) = requests
        assert str(req.url) == "https://llm.trueopen.ai/v1/chat/completions"
        assert req.headers["Authorization"] == "Bearer unit-test"
        data = json.loads(req.content)
        assert data["model"] == "huihui-ai/huihui-qwen3.8-27b-abliterated"
        assert data["stream"] is True
    finally:
        await model.aclose()


async def test_speech_pcm(requests: list[httpx2.Request]) -> None:
    speech = trueopen.TTS(api_key="explicit", voice="nova", speed=1.25)
    try:
        async with speech.synthesize("猫" * 201) as stream:
            frames = [evt.frame async for evt in stream]
        assert sum(f.samples_per_channel for f in frames) == 4800
        assert all(f.sample_rate == 24000 and f.num_channels == 1 for f in frames)
        assert len(requests) == 2
        for req, n in zip(requests, [200, 1], strict=True):
            assert str(req.url) == "https://llm.trueopen.ai/v1/audio/speech"
            assert req.headers["Authorization"] == "Bearer explicit"
            assert json.loads(req.content) == {
                "model": "qwen/qwen3-tts-1.7b",
                "input": "猫" * n,
                "speed": 1.25,
                "voice": "nova",
                "response_format": "pcm",
            }
    finally:
        await speech.aclose()


@pytest.mark.parametrize("text", ["busy", "invalid"])
async def test_speech_errors(requests: list[httpx2.Request], text: str) -> None:
    speech = trueopen.TTS()
    try:
        async with speech.synthesize(text, conn_options=APIConnectOptions(max_retry=0)) as stream:
            with pytest.raises(APIStatusError if text == "busy" else APIConnectionError):
                async for _ in stream:
                    pytest.fail("invalid response emitted audio")
        assert len(requests) == 1
    finally:
        await speech.aclose()


def test_limits() -> None:
    assert list(_phrases("🐈" * 151)) == ["🐈" * 150, "🐈"]
    assert list(_phrases("Hello. " + "x" * 200)) == ["Hello.", "x" * 200]


def test_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRUEOPEN_API_KEY", raising=False)
    with pytest.raises(ValueError, match="TRUEOPEN_API_KEY"):
        trueopen.LLM()
    with pytest.raises(ValueError, match="TRUEOPEN_API_KEY"):
        trueopen.TTS()
    with pytest.raises(ValueError, match="voice"):
        trueopen.TTS(voice="missing")
    with pytest.raises(ValueError, match="speed"):
        trueopen.TTS(speed=0)
