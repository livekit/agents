# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import aiohttp
import pytest
from aiohttp import web

from livekit import rtc
from livekit.agents import APIConnectionError, APIStatusError, APITimeoutError
from livekit.agents.types import APIConnectOptions
from livekit.plugins.nvidia import TranscribeSTT

pytestmark = pytest.mark.unit


def _frame() -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=b"\x01\x00" * 1600,
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=1600,
    )


class _Server:
    """A small local HTTP server that records requests and replies as configured."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        self.status = 200
        self.payload: object = {"choices": [{"message": {"content": " hello world "}}]}
        self.delay = 0.0
        self._runner: web.AppRunner | None = None
        self.base_url = ""

    async def _handle(self, request: web.Request) -> web.Response:
        self.requests.append(await request.json())
        self.headers.append(dict(request.headers))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.status >= 400:
            return web.Response(status=self.status, text="bad request")
        return web.json_response(self.payload)

    async def start(self) -> None:
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = self._runner.addresses[0][1]
        self.base_url = f"http://127.0.0.1:{port}/v1"

    async def stop(self) -> None:
        if self._runner:
            await self._runner.cleanup()


@pytest.fixture
async def server():
    s = _Server()
    await s.start()
    yield s
    await s.stop()


@pytest.fixture
async def session():
    async with aiohttp.ClientSession() as s:
        yield s


async def test_transcribe_sends_audio_only_and_returns_text(server, session):
    service = TranscribeSTT(base_url=server.base_url, http_session=session)
    event = await service.recognize(_frame())

    assert event.alternatives[0].text == "hello world"
    body = server.requests[0]
    assert body["model"] == "nvidia-nemotron-3p5-transcribe"
    assert body["stream"] is False
    assert "language" not in body
    (content,) = [m["content"] for m in body["messages"]]
    assert [part["type"] for part in content] == ["input_audio"]
    assert content[0]["input_audio"]["format"] == "wav"
    assert "authorization" not in {k.lower() for k in server.headers[0]}


async def test_transcribe_sends_prompt_and_language(server, session):
    prompt = TranscribeSTT.contextual_prompt(["Nemotron", "LiveKit"])
    service = TranscribeSTT(
        base_url=server.base_url + "/",
        language="en",
        prompt=prompt,
        api_key="secret",
        http_session=session,
    )
    event = await service.recognize(_frame())

    body = server.requests[0]
    parts = body["messages"][0]["content"]
    assert [p["type"] for p in parts] == ["input_audio", "text"]
    assert parts[1]["text"] == prompt
    assert body["language"] == "en"
    assert event.alternatives[0].language == "en"
    assert server.headers[0]["Authorization"] == "Bearer secret"


async def test_transcribe_call_language_overrides_default(server, session):
    service = TranscribeSTT(base_url=server.base_url, language="en", http_session=session)
    await service.recognize(_frame(), language="fr")
    assert server.requests[0]["language"] == "fr"


async def test_transcribe_update_options(server, session):
    service = TranscribeSTT(base_url=server.base_url, prompt="p", http_session=session)
    service.update_options(prompt=None, language="de")
    await service.recognize(_frame())

    body = server.requests[0]
    assert [p["type"] for p in body["messages"][0]["content"]] == ["input_audio"]
    assert body["language"] == "de"


async def test_transcribe_http_error_is_status_error(server, session):
    server.status = 400
    service = TranscribeSTT(base_url=server.base_url, http_session=session)
    with pytest.raises(APIStatusError) as info:
        await service._recognize_impl([_frame()])
    assert info.value.status_code == 400
    assert not info.value.retryable


async def test_transcribe_server_error_is_retryable(server, session):
    server.status = 503
    service = TranscribeSTT(base_url=server.base_url, http_session=session)
    with pytest.raises(APIStatusError) as info:
        await service._recognize_impl([_frame()])
    assert info.value.status_code == 503
    assert info.value.retryable


async def test_transcribe_timeout(server, session):
    server.delay = 1.0
    service = TranscribeSTT(base_url=server.base_url, http_session=session)
    with pytest.raises(APITimeoutError):
        await service._recognize_impl([_frame()], conn_options=APIConnectOptions(timeout=0.1))


async def test_transcribe_connection_error(session):
    service = TranscribeSTT(base_url="http://127.0.0.1:1/v1", http_session=session)
    with pytest.raises(APIConnectionError):
        await service._recognize_impl([_frame()])


async def test_transcribe_unexpected_response(server, session):
    server.payload = {"unexpected": True}
    service = TranscribeSTT(base_url=server.base_url, http_session=session)
    with pytest.raises(APIConnectionError):
        await service._recognize_impl([_frame()])


def test_transcribe_capabilities():
    service = TranscribeSTT(base_url="http://localhost:9000/v1")
    caps = service.capabilities
    assert caps.streaming is False
    assert caps.interim_results is False
    assert caps.offline_recognize is True
    assert service.provider == "NVIDIA"


def test_contextual_prompt_matches_nim_documentation_example():
    assert TranscribeSTT.contextual_prompt(["CUDA", "TensorRT", "NVLink"]) == (
        "Transcribe this English technical discussion with punctuation and capitalization. "
        "Vocabulary hints: CUDA, TensorRT, and NVLink. Use these spellings only when "
        "supported by the speech; do not add a term merely because it appears in this list. "
        "Return only the transcript."
    )


def test_contextual_prompt_lists_one_and_two_terms():
    assert "Vocabulary hints: CUDA." in TranscribeSTT.contextual_prompt(["CUDA"])
    assert "Vocabulary hints: CUDA and NVLink." in TranscribeSTT.contextual_prompt(
        ["CUDA", "NVLink"]
    )
