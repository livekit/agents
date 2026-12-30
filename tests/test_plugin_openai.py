from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import time
import wave
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import httpcore2
import httpx
import httpx2
import openai
import pytest

from livekit.agents import APIConnectOptions, APIStatusError
from livekit.agents.llm import CacheBreakpoint, ChatContext, Tool, function_tool
from livekit.agents.llm.chat_context import Instructions
from livekit.agents.voice.generation import mark_instructions_cache_boundary, update_instructions
from livekit.plugins.openai import LLM, STT, TTS, responses

pytestmark = pytest.mark.unit

STATIC = "You are the Riverside Clinic voice agent. Follow the clinic rules."
DYNAMIC = "Current time: 09:01. Caller number: +15551234567."
DOC = "Insurance card on file: Acme Health, member 1234."
BREAKPOINT = {"mode": "explicit"}
AZURE = {"azure_endpoint": "https://res.openai.azure.com", "api_version": "2025-04-01-preview"}
PCM = b"\x00\x01" * 4800  # 200ms of 16-bit mono at 24kHz

_SSE = (
    'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"m",'
    '"choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"},"finish_reason":null}]}\n\n'
    'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"m",'
    '"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
)


def test_responses_default_model_is_current() -> None:
    llm = responses.LLM(api_key="k", use_websocket=False)
    assert llm.model == "gpt-6-luna"


def _chat_ctx() -> ChatContext:
    ctx = ChatContext()
    ctx.add_message(role="system", content=[STATIC, CacheBreakpoint(), DYNAMIC])
    ctx.add_message(role="user", content="Hi, I need to reschedule.")
    return ctx


@pytest.mark.parametrize(
    ("make_llm", "enabled"),
    [
        (lambda: LLM(model="gpt-5.6", api_key="k"), True),
        (lambda: LLM(model="gpt-4.1", api_key="k"), False),
        (lambda: LLM(model="gpt-5.6", api_key="k", base_url="https://openrouter.ai/api/v1"), False),
        (lambda: LLM.with_azure(model="gpt-5.6", api_key="k", **AZURE), False),
        (
            lambda: LLM.with_azure(
                model="gpt-5.6", api_key="k", prompt_cache_breakpoints=True, **AZURE
            ),
            True,
        ),
        (lambda: LLM(model="gpt-5.6", api_key="k", prompt_cache_breakpoints=False), False),
        (
            lambda: LLM(
                model="gpt-4.1",
                api_key="k",
                base_url="https://gw.example/v1",
                prompt_cache_breakpoints=True,
            ),
            True,
        ),
    ],
    ids=[
        "gpt-5.6",
        "gpt-4.1",
        "compatible-host",
        "azure",
        "azure-opt-in",
        "explicit-false",
        "explicit-true",
    ],
)
async def test_chat_cache_breakpoints_resolve_per_model_and_host(make_llm, enabled: bool) -> None:
    llm = make_llm()
    stream = llm.chat(chat_ctx=_chat_ctx())
    try:
        assert stream._prompt_cache_breakpoints is enabled
    finally:
        await stream.aclose()
        await llm.aclose()


@function_tool
async def ping() -> str:
    """Ping."""
    return "pong"


async def _chat_wire_body(
    model: str | None = None, *, tools: list[Tool] | None = None, **kwargs: Any
) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    if model is not None:
        kwargs["model"] = model

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_SSE)

    client = openai.AsyncClient(
        api_key="k", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    llm = LLM(client=client, **kwargs)
    stream = llm.chat(chat_ctx=_chat_ctx(), tools=tools)
    try:
        async for _ in stream:
            pass
    finally:
        await stream.aclose()
        await llm.aclose()
        await client.close()
    return captured


async def test_chat_wire_default_model_accepts_function_tools() -> None:
    body = await _chat_wire_body(tools=[ping])

    assert body["model"] == "gpt-6-luna"
    assert body["reasoning_effort"] == "none"
    assert [tool["function"]["name"] for tool in body["tools"]] == ["ping"]


async def test_chat_wire_carries_breakpoint_and_cache_options_for_gpt_5_6() -> None:
    body = await _chat_wire_body("gpt-5.6", prompt_cache_options={"ttl": "30m"})

    assert body["messages"][0]["content"] == [
        {"type": "text", "text": STATIC, "prompt_cache_breakpoint": BREAKPOINT},
        {"type": "text", "text": f"\n{DYNAMIC}"},
    ]
    assert body["prompt_cache_options"] == {"ttl": "30m"}


async def test_chat_wire_omits_breakpoint_for_gpt_4_1() -> None:
    body = await _chat_wire_body("gpt-4.1")

    assert body["messages"][0]["content"] == f"{STATIC}\n{DYNAMIC}"
    assert "prompt_cache_breakpoint" not in json.dumps(body)


@pytest.mark.parametrize(
    ("kwargs", "enabled"),
    [
        ({"model": "gpt-5.6-luna"}, True),
        ({"model": "gpt-6-sol", "use_websocket": False}, True),
        ({"model": "gpt-5.6", "base_url": "wss://api.openai.com:443/v1/responses"}, True),
        (
            {
                "model": "gpt-5.6",
                "use_websocket": False,
                "base_url": "https://api.openai.com:443/v1",
            },
            True,
        ),
        ({"model": "gpt-5.6", "base_url": "wss://api.openai.com./v1/responses"}, True),
        ({"model": "gpt-4.1"}, False),
        ({"model": "gpt-5.6", "base_url": "wss://gw.example/v1/responses"}, False),
        ({"model": "gpt-5.6", "prompt_cache_breakpoints": False}, False),
        (
            {
                "model": "gpt-4.1",
                "base_url": "wss://gw.example/v1/responses",
                "prompt_cache_breakpoints": True,
            },
            True,
        ),
    ],
)
async def test_responses_cache_breakpoints_resolve_per_model_and_host(
    kwargs: dict[str, Any], enabled: bool
) -> None:
    llm = responses.LLM(api_key="k", **kwargs)
    try:
        assert llm._resolve_prompt_cache_breakpoints() is enabled
    finally:
        await llm.aclose()


def _responses_ctx() -> ChatContext:
    ctx = ChatContext()
    update_instructions(
        ctx, instructions=Instructions(STATIC, dynamic=DYNAMIC), add_if_missing=True
    )
    mark_instructions_cache_boundary(ctx)
    ctx.add_message(role="user", content="Hi, I need to reschedule.")
    return ctx


async def _responses_body(
    model: str | None = None, ctx: ChatContext | None = None, **kwargs: Any
) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    if model is not None:
        kwargs["model"] = model

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(500, json={"error": {"message": "stop here"}})

    client = openai.AsyncClient(
        api_key="k",
        base_url="https://api.openai.com/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    llm = responses.LLM(client=client, use_websocket=False, **kwargs)
    stream = llm.chat(chat_ctx=ctx or _responses_ctx(), conn_options=APIConnectOptions(max_retry=0))
    try:
        with pytest.raises(APIStatusError):
            async for _ in stream:
                pass
    finally:
        await stream.aclose()
        await llm.aclose()
        await client.close()
    return captured


def _tagged_parts(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        part
        for item in body["input"]
        if isinstance(item.get("content"), list)
        for part in item["content"]
        if "prompt_cache_breakpoint" in part
    ]


async def test_responses_wire_default_model() -> None:
    body = await _responses_body()

    assert body["model"] == "gpt-6-luna"
    assert body["reasoning"] == {"effort": "none"}


async def test_responses_wire_tags_the_instructions_for_gpt_5_6() -> None:
    body = await _responses_body("gpt-5.6-luna")

    assert body["input"][0]["content"] == [
        {"type": "input_text", "text": STATIC, "prompt_cache_breakpoint": BREAKPOINT}
    ]
    assert body["input"][1] == {"role": "system", "content": DYNAMIC}
    assert "prompt_cache_options" not in body


async def test_responses_wire_folds_dynamic_and_omits_breakpoints_for_gpt_4_1() -> None:
    body = await _responses_body("gpt-4.1")

    assert body["input"][0] == {"role": "system", "content": f"{STATIC}\n{DYNAMIC}"}
    assert _tagged_parts(body) == []


async def test_responses_wire_tags_a_caller_placed_breakpoint_in_a_user_message() -> None:
    ctx = _responses_ctx()
    ctx.add_message(role="user", content=[DOC, CacheBreakpoint(), "Is my plan accepted?"])

    body = await _responses_body("gpt-5.6-luna", ctx=ctx)

    assert body["input"][-1]["content"] == [
        {"type": "input_text", "text": DOC, "prompt_cache_breakpoint": BREAKPOINT},
        {"type": "input_text", "text": "\nIs my plan accepted?"},
    ]


async def test_responses_wire_forwards_cache_options_even_with_breakpoints_off() -> None:
    # prompt_cache_options is the caller's own setting; it is not gated like breakpoints
    body = await _responses_body(
        "gpt-5.6-luna",
        prompt_cache_breakpoints=False,
        prompt_cache_options={"mode": "implicit", "ttl": "30m"},
    )

    assert body["prompt_cache_options"] == {"mode": "implicit", "ttl": "30m"}
    assert _tagged_parts(body) == []


class _FakeWebSocket:
    async def send_json(self, _data: object) -> None:
        pass


class _FakeSession:
    def __init__(self) -> None:
        self.url = ""

    async def ws_connect(self, url: str, **_kwargs: object) -> _FakeWebSocket:
        self.url = url
        return _FakeWebSocket()


@pytest.mark.parametrize(
    ("base_url", "model", "netloc", "query"),
    [
        (
            "wss://gateway.example.com/v1/responses",
            "gateway-responses",
            "gateway.example.com",
            {"model": ["gateway-responses"]},
        ),
        (
            "https://gateway.example.com/v1/responses",
            "gateway-responses",
            "gateway.example.com",
            {"model": ["gateway-responses"]},
        ),
        (None, "gpt-4.1", "api.openai.com", {}),
    ],
    ids=["gateway", "gateway-http-scheme", "native"],
)
async def test_responses_connect_url_names_the_model_only_for_a_gateway(
    base_url: str | None, model: str, netloc: str, query: dict[str, list[str]]
) -> None:
    kwargs = {"base_url": base_url} if base_url else {}
    instance = responses.LLM(api_key="test-key", model=model, use_websocket=True, **kwargs)
    assert instance._ws is not None
    session = _FakeSession()
    instance._ws._session = session

    await instance._ws._create_ws(5)

    url = urlparse(session.url)
    assert (url.scheme, url.netloc, url.path) == ("wss", netloc, "/v1/responses")
    assert parse_qs(url.query) == query


def _tts(handler, *, model: str, response_format: str = "pcm", sample_rate: int = 24000) -> TTS:
    client = openai.AsyncClient(
        api_key="test",
        base_url="https://compatible.example.com/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return TTS(model=model, client=client, response_format=response_format, sample_rate=sample_rate)


async def _synthesize(tts: TTS) -> bytes:
    audio = b""
    async with tts.synthesize("hello") as stream:
        async for ev in stream:
            audio += ev.frame.data.tobytes()
    return audio


@pytest.mark.parametrize("sample_rate", [-1, 0, 9, 10.5, float("nan"), float("inf")])
def test_tts_rejects_invalid_sample_rate(sample_rate: float) -> None:
    with pytest.raises(ValueError, match="sample_rate must be an integer of at least 10 Hz"):
        TTS(api_key="test", sample_rate=sample_rate)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("sample_rate", "expected_rate"), [(None, 24000), (10, 10), (44100, 44100)]
)
async def test_tts_preserves_pcm_and_frame_metadata_for_sample_rate(
    sample_rate: int | None, expected_rate: int
) -> None:
    samples = bytes(i % 256 for i in range((expected_rate // 5 + 1) * 2))

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=samples, headers={"content-type": "audio/pcm"})

    kwargs = {} if sample_rate is None else {"sample_rate": sample_rate}
    tts = _tts(handler, model="tts-1", **kwargs)
    events = []
    async with tts.synthesize("hello") as stream:
        async for event in stream:
            events.append(event)

    assert tts.sample_rate == expected_rate
    frames = [event.frame for event in events]
    assert frames
    assert all(frame.sample_rate == expected_rate for frame in frames)
    assert all(frame.num_channels == 1 for frame in frames)
    audio = b"".join(frame.data.tobytes() for frame in frames)
    assert audio[: len(samples)] == samples
    assert not any(audio[len(samples) :])
    assert not any(event.is_final for event in events[:-1])
    assert events[-1].is_final


@pytest.mark.parametrize(
    ("model", "expected_format"),
    [("tts-1", "audio"), ("tts-1-hd", "audio"), ("gpt-4o-mini-tts", "sse")],
)
async def test_tts_plain_audio_body_is_decoded_whatever_format_was_requested(
    model: str, expected_format: str
) -> None:
    """A compatible server may ignore stream_format and answer with plain audio bytes."""
    requests: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return httpx2.Response(200, content=PCM, headers={"content-type": "audio/pcm"})

    audio = await _synthesize(_tts(handler, model=model))

    # sse is not supported for tts-1/tts-1-hd, so those must keep requesting audio
    assert requests[0]["stream_format"] == expected_format
    assert audio[: len(PCM)] == PCM


async def test_tts_declared_content_type_wins_over_requested_format() -> None:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(PCM)
    wav = buf.getvalue()

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=wav, headers={"content-type": "audio/wav"})

    # mp3 is requested, but the server answers with wav and says so
    audio = await _synthesize(_tts(handler, model="kokoro", response_format="mp3"))

    assert audio


async def test_tts_sse_body_is_parsed() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        events = [
            json.dumps({"type": "speech.audio.delta", "delta": base64.b64encode(PCM).decode()}),
            json.dumps({"type": "speech.audio.done", "usage": {"input_tokens": 1}}),
        ]
        body = "".join(f"data: {e}\n\n" for e in events) + "data: [DONE]\n\n"
        return httpx2.Response(
            200, content=body.encode(), headers={"content-type": "text/event-stream"}
        )

    audio = await _synthesize(_tts(handler, model="gpt-4o-mini-tts"))

    assert audio[: len(PCM)] == PCM


async def test_tts_a_second_prewarm_does_not_replace_one_still_in_flight() -> None:
    """aclose() cancels only the task it holds, so a replaced prewarm would outlive the close."""
    release = asyncio.Event()
    in_flight = asyncio.Semaphore(0)

    async def handler(request: httpx2.Request) -> httpx2.Response:
        in_flight.release()
        await release.wait()
        return httpx2.Response(200, content=b"", headers={"content-type": "text/plain"})

    tts = _tts(handler, model="gpt-4o-mini-tts")
    tts.prewarm()
    first = tts._prewarm_task
    await in_flight.acquire()
    tts.prewarm()

    await tts.aclose()
    try:
        assert first is not None and first.done(), "a prewarm task outlived aclose()"
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)


_NEBIUS_MODEL = "openai/gpt-oss-120b"
_NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
_NEBIUS_STREAM_RESPONSE = b"""data: {"id":"chatcmpl-test","choices":[{"delta":{"content":"ok","role":"assistant"},"finish_reason":null,"index":0}],"created":0,"model":"openai/gpt-oss-120b","object":"chat.completion.chunk"}

data: {"id":"chatcmpl-test","choices":[{"delta":{},"finish_reason":"stop","index":0}],"created":0,"model":"openai/gpt-oss-120b","object":"chat.completion.chunk"}

data: [DONE]

"""


class _NebiusRecordingTransport(httpx2.AsyncBaseTransport):
    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        await request.aread()
        self.requests.append(request)
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_NEBIUS_STREAM_RESPONSE,
            request=request,
        )


def test_nebius_helper_configures_token_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "env-key")

    with patch("livekit.plugins.openai.llm.openai.AsyncClient") as client_cls:
        client = client_cls.return_value
        llm = LLM.with_nebius(model=_NEBIUS_MODEL)

    assert llm.model == _NEBIUS_MODEL
    assert client_cls.call_args.kwargs["api_key"] == "env-key"
    assert str(client_cls.call_args.kwargs["base_url"]) == _NEBIUS_BASE_URL
    assert client is llm._client


async def test_nebius_helper_sends_request_to_configured_client() -> None:
    transport = _NebiusRecordingTransport()
    llm = LLM.with_nebius(
        model=_NEBIUS_MODEL,
        api_key="test-key",
        base_url=_NEBIUS_BASE_URL,
        client=None,
    )
    await llm._client.close()
    llm._client = openai.AsyncClient(
        api_key="test-key",
        base_url=_NEBIUS_BASE_URL,
        http_client=httpx2.AsyncClient(transport=transport),
    )
    chat_ctx = ChatContext.empty()
    chat_ctx.add_message(role="user", content="hello")

    stream = llm.chat(chat_ctx=chat_ctx)
    try:
        async for _ in stream:
            pass
    finally:
        await stream.aclose()
        await llm.aclose()

    assert len(transport.requests) == 1
    request = transport.requests[0]
    assert str(request.url) == f"{_NEBIUS_BASE_URL}chat/completions"
    payload = json.loads(request.content)
    assert payload["model"] == _NEBIUS_MODEL
    assert payload["messages"] == [{"role": "user", "content": "hello"}]


def test_nebius_helper_requires_explicit_model() -> None:
    with pytest.raises(TypeError, match="model"):
        LLM.with_nebius(api_key="test-key")  # type: ignore[call-arg]


def test_nebius_helper_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Nebius API key is required"):
        LLM.with_nebius(model=_NEBIUS_MODEL)


async def test_nebius_helper_preserves_custom_client_and_unlisted_model() -> None:
    client = openai.AsyncClient(api_key="custom-key", base_url="https://example.invalid/v1/")
    llm = LLM.with_nebius(model="vendor/future-model", api_key="test-key", client=client)
    try:
        assert llm._client is client
        assert llm.model == "vendor/future-model"
        assert str(client.base_url) == "https://example.invalid/v1/"
    finally:
        await llm.aclose()


async def _serve_keep_alive(connections: list[asyncio.StreamWriter]) -> asyncio.Server:
    """An HTTP/1.1 server that keeps each connection open and answers every request with []."""

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        connections.append(writer)
        with contextlib.suppress(asyncio.IncompleteReadError, ConnectionResetError):
            while await reader.readuntil(b"\r\n\r\n"):
                body = b'{"object": "list", "data": []}'
                writer.write(
                    b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n"
                    b"content-length: %d\r\n\r\n%s" % (len(body), body)
                )
                await writer.drain()
        writer.close()

    return await asyncio.start_server(handle, "127.0.0.1", 0)


def _sdk_default_azure_client(**kwargs: Any) -> openai.AsyncAzureOpenAI:
    return openai.AsyncAzureOpenAI(**kwargs)


# Patches httpcore2's module clock, which every test on a shared --concurrent loop would see.
@pytest.mark.no_concurrent
@pytest.mark.parametrize(
    ("make_client", "expected_connections"),
    [
        (lambda **kw: LLM.with_azure(**kw)._client, 1),
        (lambda **kw: TTS.with_azure(**kw)._client, 1),
        (lambda **kw: STT.with_azure(**kw)._client, 1),
        # Control: the SDK's default pool must reconnect, or the clock patch below no longer
        # reaches the pool and the cases above would pass without the fix.
        (_sdk_default_azure_client, 2),
    ],
    ids=["llm", "tts", "stt", "sdk-default-control"],
)
async def test_with_azure_keeps_its_connection_between_turns(
    make_client: Any, expected_connections: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    connections: list[asyncio.StreamWriter] = []
    server = await _serve_keep_alive(connections)
    port = server.sockets[0].getsockname()[1]
    client = make_client(
        api_key="k", azure_endpoint=f"http://127.0.0.1:{port}", api_version="2025-04-01-preview"
    )

    try:
        await client.models.list()
        # A pause between two turns, as the connection pool measures it.
        monkeypatch.setattr(
            httpcore2._async.http11,
            "time",
            SimpleNamespace(monotonic=lambda: time.monotonic() + 10),
        )
        await client.models.list()
    finally:
        await client.close()
        server.close()
        await server.wait_closed()

    assert len(connections) == expected_connections


@pytest.mark.parametrize(
    ("make_stt", "owns_client"),
    [
        (lambda: STT(api_key="k"), True),
        (lambda: STT.with_azure(api_key="k", **AZURE), True),
        (lambda: STT(client=openai.AsyncOpenAI(api_key="k")), False),
    ],
    ids=["default", "azure", "caller-client"],
)
async def test_stt_aclose_closes_only_the_client_it_owns(make_stt: Any, owns_client: bool) -> None:
    stt = make_stt()

    await stt.aclose()

    assert stt._client.is_closed() is owns_client


async def test_realtime_unheard_results_note_replaces_the_one_before() -> None:
    from unittest.mock import AsyncMock

    from livekit.agents.llm import ChatMessage
    from livekit.agents.llm._realtime.openai import RealtimeSession

    session: Any = SimpleNamespace(update_chat_ctx=AsyncMock(), chat_ctx=ChatContext.empty())
    chat_ctx = ChatContext(items=[ChatMessage(role="user", content=["Cancel it."])])
    await RealtimeSession._send_unheard_results_note(session, chat_ctx, "first")
    chat_ctx.add_message(role="user", content=["Reschedule."])
    await RealtimeSession._send_unheard_results_note(session, chat_ctx, "again")

    texts = [i.text_content for i in chat_ctx.items]  # type: ignore[union-attr]
    assert texts == ["Cancel it.", "Reschedule.", "again"]


async def test_realtime_unheard_results_note_keeps_items_only_the_model_has() -> None:
    """A caller turn the agent's copy lacks must not be deleted by the note's sync."""
    from unittest.mock import AsyncMock

    from livekit.agents.llm import ChatMessage
    from livekit.agents.llm._realtime.openai import RealtimeSession

    caller_turn = ChatMessage(role="user", content=[])
    session: Any = SimpleNamespace(
        update_chat_ctx=AsyncMock(), chat_ctx=ChatContext(items=[caller_turn])
    )
    await RealtimeSession._send_unheard_results_note(session, ChatContext.empty(), "note")

    (synced,) = session.update_chat_ctx.call_args.args
    assert [i.id for i in synced.items][0] == caller_turn.id
    assert synced.items[-1].text_content == "note"


class _VLMRunTransport(httpx2.AsyncBaseTransport):
    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        await request.aread()
        self.requests.append(request)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=_SSE, request=request
        )


@pytest.fixture
def vlmrun_transport(monkeypatch: pytest.MonkeyPatch) -> _VLMRunTransport:
    from livekit.plugins.openai import llm as openai_llm

    transport = _VLMRunTransport()

    class _Client(httpx2.AsyncClient):
        def __init__(self, **kwargs: Any) -> None:
            kwargs.pop("limits", None)
            super().__init__(transport=transport, **kwargs)

    monkeypatch.setattr(openai_llm.httpx, "AsyncClient", _Client)
    monkeypatch.setenv("VLMRUN_API_KEY", "vlm-env")
    return transport


async def _vlmrun_request(
    transport: _VLMRunTransport, ctx: ChatContext, **chat_kwargs: Any
) -> httpx2.Request:
    llm = LLM.with_vlmrun()
    try:
        async with llm.chat(chat_ctx=ctx, **chat_kwargs) as stream:
            async for _ in stream:
                pass
    finally:
        await llm.aclose()
    return transport.requests[-1]


def _user_ctx() -> ChatContext:
    ctx = ChatContext()
    ctx.add_message(role="user", content="hi")
    return ctx


async def test_with_vlmrun_route_key_and_client_header(vlmrun_transport: _VLMRunTransport) -> None:
    req = await _vlmrun_request(vlmrun_transport, _user_ctx())
    assert str(req.url) == "https://gateway.vlm.run/openai/chat/completions"
    assert req.headers["authorization"] == "Bearer vlm-env"
    assert req.headers["x-vlmrun-client"].startswith("livekit-agents/")
    body = json.loads(req.content)
    assert body["model"] == "qwen/qwen4-35b-a3b", "default model"
    assert "temperature" not in body, "unset sampling fields are not sent"


def test_with_vlmrun_lists_the_gateway_chat_models() -> None:
    from typing import get_args

    from livekit.plugins.openai.models import VLMRunChatModels

    # task "chat" on GET https://gateway.vlm.run/openai/models, 2026-12-14; the hosted
    # Gemini, Kimi, MiniMax and Muse models are left out for now, at VLM Run's request
    models = get_args(VLMRunChatModels)
    assert "qwen/qwen4-35b-a3b" in models
    assert not [
        m for m in models if m.startswith(("google/gemini", "moonshotai/", "minimax/", "meta/"))
    ]


def test_with_vlmrun_requires_a_key_only_without_a_client(monkeypatch: pytest.MonkeyPatch) -> None:
    import openai

    monkeypatch.delenv("VLMRUN_API_KEY", raising=False)
    with pytest.raises(ValueError, match="VLMRUN_API_KEY"):
        LLM.with_vlmrun()
    client = openai.AsyncClient(api_key="vlm-own", base_url="https://gateway.vlm.run/openai")
    assert LLM.with_vlmrun(client=client)._client is client


async def test_with_vlmrun_greeting_gets_a_placeholder_user_turn(
    vlmrun_transport: _VLMRunTransport,
) -> None:
    ctx = ChatContext()
    ctx.add_message(role="system", content="Greet the user.")
    ctx.add_message(role="assistant", content="Hello!")
    messages = json.loads((await _vlmrun_request(vlmrun_transport, ctx)).content)["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert messages[1]["content"] == "(empty)"
    assert len(ctx.items) == 2, "the caller's context is not modified"


async def test_with_vlmrun_later_instructions_stay_after_the_history(
    vlmrun_transport: _VLMRunTransport,
) -> None:
    ctx = ChatContext()
    ctx.add_message(role="system", content="Be terse.")
    ctx.add_message(role="user", content="hi")
    ctx.add_message(role="assistant", content="hello")
    ctx.add_message(role="system", content="Say goodbye.")
    messages = json.loads((await _vlmrun_request(vlmrun_transport, ctx)).content)["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert "Say goodbye." in messages[-1]["content"]


async def test_with_vlmrun_timeout_outlasts_the_gateway_first_token_deadline(
    vlmrun_transport: _VLMRunTransport,
) -> None:
    from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

    req = await _vlmrun_request(vlmrun_transport, _user_ctx())
    assert req.extensions["timeout"]["read"] > 60
    req = await _vlmrun_request(
        vlmrun_transport, _user_ctx(), conn_options=DEFAULT_API_CONNECT_OPTIONS
    )
    assert req.extensions["timeout"]["read"] > 60, "an AgentSession passes the framework default"
    req = await _vlmrun_request(
        vlmrun_transport, _user_ctx(), conn_options=APIConnectOptions(timeout=10.0)
    )
    assert req.extensions["timeout"]["read"] == 10.0, "an explicit timeout is kept"
    req = await _vlmrun_request(vlmrun_transport, _user_ctx(), conn_options=APIConnectOptions())
    assert req.extensions["timeout"]["read"] == APIConnectOptions().timeout, (
        "an explicit APIConnectOptions() equal to the default keeps the framework timeout"
    )


async def test_with_vlmrun_developer_message_goes_out_as_the_system_preamble(
    vlmrun_transport: _VLMRunTransport,
) -> None:
    # the gateway answers role "developer" with 400 "Input should be 'system', 'user', ..."
    ctx = ChatContext()
    ctx.add_message(role="developer", content="Be terse.")
    ctx.add_message(role="user", content="hi")
    messages = json.loads((await _vlmrun_request(vlmrun_transport, ctx)).content)["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == "Be terse."


def test_with_vlmrun_rejects_a_sampling_field_the_model_does_not_take(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLMRUN_API_KEY", "vlm-env")
    model = "google/diffusiongemma-26b-a4b-it"
    with pytest.raises(ValueError, match="does not accept 'temperature'"):
        LLM.with_vlmrun(model=model, temperature=0.2)
    LLM.with_vlmrun(model=model, top_p=0.9)
    LLM.with_vlmrun(model="qwen/qwen3.8-27b", temperature=0.2, top_p=0.9)


async def test_with_vlmrun_sends_tools_without_strict_schemas(
    vlmrun_transport: _VLMRunTransport,
) -> None:
    from livekit.agents.llm import function_tool

    @function_tool
    async def look_up(city: str, days: int = 1) -> str:
        """Look up the weather.

        Args:
            city: The city.
            days: How many days.
        """
        return "sunny"

    req = await _vlmrun_request(vlmrun_transport, _user_ctx(), tools=[look_up])
    (tool,) = json.loads(req.content)["tools"]
    assert tool["function"]["name"] == "look_up"
    assert not tool["function"].get("strict"), "the gateway's models take plain JSON schemas"
    assert tool["function"]["parameters"]["required"] == ["city"], "days keeps its default"
