from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
import pytest

from livekit.agents import APIConnectionError, APIStatusError, APITimeoutError, utils
from livekit.agents.metrics import TTSMetrics
from livekit.agents.tts import StreamAdapter, TTSError
from livekit.agents.types import APIConnectOptions
from livekit.plugins import breezeblue
from livekit.plugins.breezeblue._realtime import RealtimeConnection
from livekit.plugins.breezeblue._text import utf8_chunks
from livekit.plugins.breezeblue.tts import _raise_for_status

pytestmark = pytest.mark.unit


class _PcmResponse:
    content_type = "audio/pcm"
    headers: dict[str, str] = {}

    def __init__(self, pcm: bytes, status: int) -> None:
        self.status = status
        self._pcm = pcm
        self.content = self

    async def iter_any(self):
        yield self._pcm


class _FakeHttp:
    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.texts: list[str] = []

    @asynccontextmanager
    async def post(self, url, *, json, **options):
        self.texts.append(json["text"])
        value = 1000 * len(self.texts)
        yield _PcmResponse(value.to_bytes(2, "little") * 480, self.status)


async def test_http_session_uses_livekit_context_without_closing_it():
    async with utils.http_context.open() as shared, aiohttp.ClientSession() as caller:
        async with breezeblue.TTS(voice="test", api_key="test") as provider:
            assert provider._http_session() is shared
        assert not shared.closed
        async with breezeblue.TTS(voice="test", api_key="test", http_session=caller) as provider:
            assert provider._http_session() is caller
        assert not caller.closed

    async with breezeblue.TTS(voice="test", api_key="test") as provider:
        owned = provider._http_session()
        assert provider._http_session() is owned
    assert owned.closed


async def test_blank_http_text_synthesizes_nothing():
    http = _FakeHttp()
    async with (
        breezeblue.TTS(voice="test", api_key="test", http_session=http) as provider,
        provider.synthesize("   ") as stream,
    ):
        assert [event async for event in stream] == []
    assert http.texts == []


def test_default_model_follows_language():
    for language, model in [
        ("en", "breeze-tts-2"),
        ("zh", "breeze-tts-2"),
        ("es", "breeze-tts-2-multilingual"),
        (None, "breeze-tts-2-multilingual"),
    ]:
        assert breezeblue.TTS(voice="test", api_key="test", language=language).model == model


async def test_http_over_limit_fails_before_request():
    http = _FakeHttp()
    async with (
        breezeblue.TTS(
            voice="test", api_key="test", http_session=http, max_characters=6
        ) as provider,
        provider.synthesize("A longer sentence.") as stream,
    ):
        with pytest.raises(APIStatusError) as failure:
            await anext(stream)
    assert not failure.value.retryable
    assert http.texts == []


@pytest.mark.virtual_time
async def test_http_adapter_streams_sentences_and_reports_metrics_once():
    http = _FakeHttp()
    metrics: list[TTSMetrics] = []
    async with (
        breezeblue.TTS(voice="test", api_key="test", http_session=http) as provider,
        StreamAdapter(tts=provider).stream() as stream,
    ):
        provider.on("metrics_collected", metrics.append)
        stream.push_text("The first complete sentence is ready. The next sentence")
        assert (await asyncio.wait_for(anext(stream), timeout=1)).frame.samples_per_channel
        assert http.texts == ["The first complete sentence is ready."]
        stream.push_text(".")
        stream.end_input()
        assert [event async for event in stream]
    assert [text.strip() for text in http.texts] == [
        "The first complete sentence is ready.",
        "The next sentence.",
    ]
    assert [event.characters_count for event in metrics] == [len(text) for text in http.texts]


async def test_http_retry_after():
    class _RateLimited:
        status = 429
        headers = {"Retry-After": "0.15"}

        def release(self):
            pass

    pause = AsyncMock()
    with (
        patch("livekit.plugins.breezeblue.tts.asyncio.sleep", pause),
        pytest.raises(APIStatusError) as failure,
    ):
        await _raise_for_status(_RateLimited(), timeout=1.0)
    pause.assert_awaited_once_with(0.15)
    assert failure.value.retryable


@pytest.mark.virtual_time
@pytest.mark.parametrize("streaming", [False, True])
async def test_http_synthesis_uses_one_retry_budget_and_reports_one_terminal_error(streaming):
    http = _FakeHttp(status=503)
    conn_options = APIConnectOptions(max_retry=1)
    reply = "The complete reply."
    errors: list[TTSError] = []
    async with breezeblue.TTS(voice="test", api_key="test", http_session=http) as provider:
        provider.on("error", errors.append)
        if streaming:
            stream = StreamAdapter(tts=provider).stream(conn_options=conn_options)
            stream.push_text(reply)
            stream.end_input()
        else:
            stream = provider.synthesize(reply, conn_options=conn_options)
        async with stream:
            with pytest.raises(APIStatusError) as failure:
                await anext(stream)

    assert failure.value.status_code == 503
    assert http.texts == [reply, reply]
    assert [event.recoverable for event in errors] == [True, False]
    assert errors[-1].error is failure.value


class _RealtimeWire:
    max_characters = 1000
    max_append_bytes = 2048
    options: dict[str, str] = {}
    last_used = 0.0

    def __init__(self, *, finish_turns: bool = False) -> None:
        self.finish_turns = finish_turns
        self.socket = None
        self.turn_id: str | None = None
        self.commands: list[str] = []
        self.text = ""
        self.flushed: list[str] = []
        self.flushed_turn_ids: list[str] = []
        self.events: asyncio.Queue[bytes | dict[str, str]] = asyncio.Queue()

    def reusable(self) -> bool:
        return True

    async def send(self, kind: str, **fields: str) -> None:
        self.commands.append(kind)
        if kind == "turn.start":
            assert self.turn_id is None
            self.turn_id = fields["turn_id"]
            self.events.put_nowait({"type": "turn.started", "turn_id": self.turn_id})
        if kind == "text.append":
            assert fields["text"].strip(), "Breeze rejects whitespace-only text.append payloads"
            self.text += fields["text"]
        if kind == "text.flush":
            assert self.turn_id is not None
            self.flushed.append(self.text)
            self.flushed_turn_ids.append(self.turn_id)
            self.text = ""
            self.events.put_nowait(b"\x00\x08" * 1920)
        if kind == "turn.cancel" or (
            kind == "turn.end" and (self.finish_turns or "turn.cancel" in self.commands)
        ):
            assert self.turn_id is not None
            event = "turn.cancelled" if kind == "turn.cancel" else "turn.done"
            self.events.put_nowait({"type": event, "turn_id": self.turn_id})
            self.turn_id = None

    async def receive(self, socket):
        return await self.events.get()

    async def receive_event(self, timeout):
        return await self.receive(self.socket)

    async def probe(self, timeout):
        pass

    async def close(self) -> None:
        pass


@pytest.mark.parametrize(
    ("code", "meta", "status", "retryable", "delay"),
    [
        ("AUTH_SESSION_EXPIRED", {}, 502, True, None),
        ("AUTH_REQUIRED", {}, 401, False, None),
        ("RATE_LIMITED", {"retry_after_ms": 250}, 429, True, 0.25),
        ("RATE_LIMITED", {"retry_after_seconds": 0.5, "retry_after_ms": "bad"}, 429, True, 0.5),
        ("RATE_LIMITED", {"retry_after_ms": "bad"}, 429, True, None),
    ],
)
async def test_realtime_error_reports_only_safe_retry_metadata(
    code, meta, status, retryable, delay
):
    payload = {"type": "error", "code": code, "message": "raw provider details", "meta": meta}
    socket = Mock()
    socket.receive = AsyncMock(return_value=Mock(type=aiohttp.WSMsgType.TEXT))
    socket.receive.return_value.json.return_value = payload

    with pytest.raises(APIStatusError) as failure:
        await RealtimeConnection.receive(socket)

    assert failure.value.status_code == status
    assert failure.value.retryable is retryable
    assert failure.value.body == {"code": code, "retry_after": delay or 0}
    assert "raw provider details" not in str(failure.value)


async def test_realtime_cancel_then_reuse_connection():
    wire = _RealtimeWire()
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)) as connect:
        async with breezeblue.TTS(
            voice="test",
            api_key="test",
            transport="websocket",
            input_chunk_length_schedule=[5, 7],
        ) as provider:
            async with provider.stream() as stream:
                stream.push_text("The first reply.")
                assert (await anext(stream)).frame.samples_per_channel
            assert wire.turn_id is None
            assert "turn.cancel" in wire.commands
            async with provider.stream() as stream:
                stream.push_text("The next reply.")
                stream.end_input()
                assert [event async for event in stream]
    assert wire.commands.count("turn.start") == 2
    connect.assert_awaited_once()


@pytest.mark.virtual_time
async def test_realtime_chunk_schedule_keeps_one_turn_without_added_pause():
    wire = _RealtimeWire(finish_turns=True)
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)) as connect:
        async with (
            breezeblue.TTS(
                voice="test",
                api_key="test",
                transport="websocket",
                input_chunk_length_schedule=[5, 7],
            ) as provider,
            provider.stream(conn_options=APIConnectOptions(timeout=0.05, max_retry=0)) as stream,
        ):
            stream.push_text("abcd")
            await asyncio.sleep(0)
            assert wire.commands == []
            stream.push_text("efghi")
            first = await asyncio.wait_for(anext(stream), timeout=1)
            assert wire.flushed == ["abcde"]
            assert wire.turn_id is not None
            assert "turn.end" not in wire.commands
            # Waiting for more LLM text must not trigger an audio timeout.
            await asyncio.sleep(0.2)
            stream.push_text("jklm")
            stream.end_input()
            frames = [first.frame] + [event.frame async for event in stream]

    assert wire.flushed == ["abcde", "fghijkl", "m"]
    assert len(set(wire.flushed_turn_ids)) == 1
    assert wire.commands.count("turn.start") == wire.commands.count("turn.end") == 1
    samples = [sample for frame in frames for sample in frame.data]
    assert samples == [2048] * (1920 * 3)
    connect.assert_awaited_once()


@pytest.mark.virtual_time
@pytest.mark.parametrize("schedule", [None, [5, 7]])
async def test_realtime_explicit_flush_finishes_turn_before_input_ends(schedule):
    wire = _RealtimeWire(finish_turns=True)
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)) as connect:
        async with breezeblue.TTS(
            voice="test",
            api_key="test",
            transport="websocket",
            input_chunk_length_schedule=schedule,
        ) as provider:
            async with provider.stream() as stream:
                stream.push_text("abcdefg")
                stream.flush()
                frames = []
                async for event in stream:
                    frames.append(event.frame)
                    if event.is_final:
                        break
                first_chunks = ["abcde", "fg"] if schedule else ["abcdefg"]
                assert wire.flushed == first_chunks
                assert wire.turn_id is None
                assert wire.commands.count("turn.end") == 1
                stream.end_input()
                assert not [event async for event in stream]
            async with provider.stream() as stream:
                stream.push_text("hijklm")
                stream.end_input()
                frames.extend([event.frame async for event in stream])
    assert wire.flushed == first_chunks + (["hijkl", "m"] if schedule else ["hijklm"])
    turns = wire.flushed_turn_ids
    assert len(set(turns[: len(first_chunks)])) == len(set(turns[len(first_chunks) :])) == 1
    assert turns[0] != turns[-1]
    assert wire.commands.count("turn.start") == wire.commands.count("turn.end") == 2
    assert [sample for frame in frames for sample in frame.data] == [2048] * (1920 * len(turns))
    connect.assert_awaited_once()


@pytest.mark.parametrize(
    ("options", "server_limit"),
    [
        ({"input_chunk_length_schedule": [5, 7], "max_characters": 12}, 1000),
        ({"input_chunk_length_schedule": [5, 7]}, 12),
        ({"input_chunk_length_schedule": [26]}, 12),
    ],
)
async def test_realtime_input_respects_client_and_server_turn_limits(options, server_limit):
    wire = _RealtimeWire(finish_turns=True)
    wire.max_characters = server_limit
    reply = "abcdefghijklmnopqrstuvwxyz"
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)) as connect:
        async with (
            breezeblue.TTS(
                voice="test",
                api_key="test",
                transport="websocket",
                **options,
            ) as provider,
            provider.stream() as stream,
        ):
            stream.push_text(reply)
            stream.end_input()
            frames = [event.frame async for event in stream]
    assert "".join(wire.flushed) == reply
    turn_texts: dict[str, str] = {}
    for turn_id, text in zip(wire.flushed_turn_ids, wire.flushed, strict=True):
        turn_texts[turn_id] = turn_texts.get(turn_id, "") + text
    assert len(turn_texts) > 1
    assert all(len(text) <= 12 for text in turn_texts.values())
    assert wire.commands.count("turn.start") == wire.commands.count("turn.end") == len(turn_texts)
    assert [sample for frame in frames for sample in frame.data] == [2048] * (
        1920 * len(wire.flushed)
    )
    connect.assert_awaited_once()


@pytest.mark.parametrize("text", ["€✓🚆a" * 500, "€" * 682 + "ab "])
def test_append_chunks_preserve_utf8_text_without_blank_payloads(text):
    chunks = list(utf8_chunks(text, 2048))
    assert "".join(chunks) == text
    assert all(chunk.strip() and len(chunk.encode("utf-8")) <= 2048 for chunk in chunks)


@pytest.mark.virtual_time
async def test_realtime_sentences_share_turn_and_next_reply_reuses_connection():
    wire = _RealtimeWire(finish_turns=True)
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)) as connect:
        async with breezeblue.TTS(voice="test", api_key="test", transport="websocket") as provider:
            async with provider.stream() as stream:
                stream.push_text("The first sentence is ready. The second sentence")
                first = await asyncio.wait_for(anext(stream), 1)
                assert wire.flushed == ["The first sentence is ready. "]
                assert wire.commands.count("turn.start") == 1
                assert "turn.end" not in wire.commands
                stream.push_text(" is ready! Here is the final sentence.")
                stream.end_input()
                frames = [first.frame] + [event.frame async for event in stream]
            assert len(set(wire.flushed_turn_ids)) == 1
            assert wire.flushed == [
                "The first sentence is ready. ",
                "The second sentence is ready! ",
                "Here is the final sentence.",
            ]
            assert [sample for frame in frames for sample in frame.data] == [2048] * (1920 * 3)
            async with provider.stream() as stream:
                stream.push_text("The next reply.")
                stream.end_input()
                assert [event async for event in stream]
    assert wire.commands.count("turn.start") == wire.commands.count("turn.end") == 2
    connect.assert_awaited_once()


@pytest.mark.parametrize(
    "text",
    [
        "Hello.",
        "Hi. A.",
        " \tHello.\n\nNext  sentence!",
        "Caf\u00e9. \u20ac\u2713\U0001f686! Next sentence.",
    ],
)
async def test_realtime_sentences_preserve_source_text(text):
    wire = _RealtimeWire(finish_turns=True)
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)):
        async with (
            breezeblue.TTS(voice="test", api_key="test", transport="websocket") as provider,
            provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream,
        ):
            for start in range(0, len(text), 3):
                stream.push_text(text[start : start + 3])
            stream.end_input()
            assert [event async for event in stream]
    assert "".join(wire.flushed) == text
    assert all(chunk.strip() for chunk in wire.flushed)
    assert len(set(wire.flushed_turn_ids)) == 1


@pytest.mark.parametrize(
    ("guidance", "initial_instructions", "reconnect"),
    [(4.0, None, True), (1.0, None, False), (4.0, "Speak clearly.", False)],
)
async def test_realtime_instruction_changes_use_a_compatible_session(
    guidance, initial_instructions, reconnect
):
    first = _RealtimeWire(finish_turns=True)
    second = _RealtimeWire(finish_turns=True)
    first.close = AsyncMock()
    first.update = AsyncMock()
    if reconnect:
        first.update.side_effect = APIStatusError(
            "Instructions require a new session", status_code=400, retryable=False
        )
    with patch.object(
        RealtimeConnection, "connect", AsyncMock(side_effect=[first, second])
    ) as connect:
        async with breezeblue.TTS(
            voice="test",
            api_key="test",
            transport="websocket",
            instructions=initial_instructions,
            voice_settings=breezeblue.VoiceSettings(guidance_scale=guidance),
        ) as provider:
            first.options = provider._options()
            for instructions in [initial_instructions, "Speak calmly."]:
                provider.update_options(instructions=instructions)
                async with provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
                    stream.push_text("A complete reply.")
                    stream.end_input()
                    assert [event async for event in stream]
            if reconnect:
                first.update.assert_not_awaited()
                first.close.assert_awaited_once()
                assert connect.await_count == 2
                assert connect.await_args.args[2]["instructions"] == "Speak calmly."
            else:
                first.update.assert_awaited_once()
                connect.assert_awaited_once()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"input_chunk_length_schedule": [120]}, "requires websocket"),
        ({"transport": "websocket", "voice_settings": breezeblue.VoiceSettings(speed=1)}, "HTTP"),
        ({"max_characters": True}, "max_characters"),
        (
            {"transport": "websocket", "input_chunk_length_schedule": []},
            "input_chunk_length_schedule",
        ),
        (
            {"transport": "websocket", "input_chunk_length_schedule": [0]},
            "input_chunk_length_schedule",
        ),
        (
            {"transport": "websocket", "input_chunk_length_schedule": [True]},
            "input_chunk_length_schedule",
        ),
        (
            {"transport": "websocket", "input_chunk_length_schedule": [1001]},
            "input_chunk_length_schedule",
        ),
        ({"model": " "}, "model ID"),
    ],
)
def test_invalid_configuration_is_rejected(options, message):
    with pytest.raises(ValueError, match=message):
        breezeblue.TTS(voice="test", api_key="test", **options)


@pytest.mark.virtual_time
async def test_http_adapter_cancellation_closes_request_and_accepts_next_reply():
    closed = asyncio.Event()

    class BlockingResponse(_PcmResponse):
        async def iter_any(self):
            yield b"\x00\x08" * 4800
            await asyncio.Event().wait()

    class BlockingHttp(_FakeHttp):
        @asynccontextmanager
        async def post(self, url, *, json, **options):
            self.texts.append(json["text"])
            try:
                if len(self.texts) == 1:
                    yield BlockingResponse(b"", 200)
                else:
                    yield _PcmResponse(b"\x00\x08" * 480, 200)
            finally:
                closed.set()

    http = BlockingHttp()
    async with breezeblue.TTS(voice="test", api_key="test", http_session=http) as provider:
        async with StreamAdapter(tts=provider) as adapter:
            async with adapter.stream() as stream:
                stream.push_text("The first complete reply.")
                stream.end_input()
                assert (await asyncio.wait_for(anext(stream), 1)).frame.samples_per_channel
            assert closed.is_set()
            async with adapter.stream() as stream:
                stream.push_text("The replacement reply.")
                stream.end_input()
                assert [event async for event in stream]
    assert http.texts == ["The first complete reply.", "The replacement reply."]


@pytest.mark.virtual_time
async def test_http_does_not_retry_after_partial_audio():
    class BrokenResponse(_PcmResponse):
        async def iter_any(self):
            yield b"\x00\x08" * 4800
            raise aiohttp.ClientPayloadError("connection lost")

    class BrokenHttp(_FakeHttp):
        @asynccontextmanager
        async def post(self, url, *, json, **options):
            self.texts.append(json["text"])
            yield BrokenResponse(b"", 200)

    http = BrokenHttp()
    async with breezeblue.TTS(voice="test", api_key="test", http_session=http) as provider:
        async with provider.synthesize("The complete reply.") as stream:
            with pytest.raises(APIConnectionError) as failure:
                async for _ in stream:
                    pass
    assert not failure.value.retryable
    assert len(http.texts) == 1


@pytest.mark.parametrize("transport", ["http", "websocket"])
@pytest.mark.parametrize("configured", [False, True])
async def test_model_and_optional_settings_reach_api(transport, configured):
    payloads = []
    model = "future-model-id" if configured else None
    instructions = "Speak gently." if configured else None

    class CaptureHttp(_FakeHttp):
        @asynccontextmanager
        async def post(self, url, *, json, **options):
            payloads.append((url, json))
            response = _PcmResponse(b"\x00\x08" * 480, 200)
            response.json = AsyncMock(
                return_value={
                    "websocket_url": "wss://example.invalid/realtime",
                    "client_secret": "test",
                }
            )
            yield response

        ws_connect = AsyncMock()

    socket = Mock(protocol="breeze-realtime-v1", closed=False)
    socket.close = AsyncMock()
    http = CaptureHttp()
    http.ws_connect = AsyncMock(return_value=socket)
    async with breezeblue.TTS(
        voice="cloned-voice",
        api_key="test",
        http_session=http,
        model=model,
        language="zh",
        transport=transport,
        instructions=instructions,
        voice_settings=breezeblue.VoiceSettings(guidance_scale=1.0) if configured else None,
    ) as provider:
        assert provider.capabilities.streaming is (transport == "websocket")

        async def request():
            if transport == "http":
                async with provider.synthesize("A complete sentence.") as stream:
                    assert [event async for event in stream]
            else:
                with patch.object(
                    RealtimeConnection, "receive", AsyncMock(return_value={"type": "session.ready"})
                ):
                    await provider._get_realtime(provider._voice, provider._options(), 1)

        await request()
        url, payload = payloads[-1]
        assert url.endswith("/realtime-sessions" if transport == "websocket" else "/stream")
        if model is None:
            assert "model_id" not in payload
            assert provider.model == "breeze-tts-2"
        else:
            assert payload["model_id"] == provider.model == model
        assert payload["language_code"] == "zh"
        if not configured:
            assert "voice_settings" not in payload
            assert "instructions" not in payload
        else:
            assert payload["voice_settings"] == {"guidance_scale": 1.0}
            assert payload["instructions"] == instructions
            provider.update_options(instructions="")
            await request()
            assert "instructions" not in payloads[-1][1]
            assert payloads[-1][1]["model_id"] == model
            if transport == "websocket":
                # Removing instructions must create a fresh session rather than reuse styled state.
                assert len(payloads) == 2


async def test_realtime_reconnects_between_turns_when_session_expires():
    class ExpiringWire(_RealtimeWire):
        def reusable(self):
            return not self.flushed

        async def send(self, kind, **fields):
            if kind == "turn.start" and self.flushed:
                raise APIConnectionError("session expired")
            await super().send(kind, **fields)

    first = ExpiringWire(finish_turns=True)
    first.close = AsyncMock()
    second = _RealtimeWire(finish_turns=True)
    with patch.object(RealtimeConnection, "connect", AsyncMock(side_effect=[first, second])):
        async with (
            breezeblue.TTS(
                voice="test", api_key="test", transport="websocket", max_characters=25
            ) as provider,
            provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream,
        ):
            stream.push_text("The first sentence. The next sentence.")
            stream.end_input()
            assert [event async for event in stream]
    assert [t.strip() for t in first.flushed] == ["The first sentence."]
    assert [text.strip() for text in second.flushed] == ["The next sentence."]
    first.close.assert_awaited_once()


@pytest.mark.virtual_time
async def test_realtime_cancel_send_timeout_closes_connection():
    class StalledWire(_RealtimeWire):
        async def send(self, kind, **fields):
            if kind == "turn.cancel":
                await asyncio.Event().wait()
            await super().send(kind, **fields)

    wire = StalledWire()
    wire.close = AsyncMock()
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)):
        async with breezeblue.TTS(voice="test", api_key="test", transport="websocket") as provider:
            stream = provider.stream(conn_options=APIConnectOptions(timeout=0.05, max_retry=0))
            stream.push_text("The reply to interrupt.")
            stream.end_input()
            assert (await anext(stream)).frame.samples_per_channel
            await asyncio.wait_for(stream.aclose(), 1)
            assert provider._realtime is None
    wire.close.assert_awaited_once()


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("reply", "schedule", "ready_text"),
    [
        ("Hello\n    world!!", [5, 5, 120], "Hello\n    world"),
        ("Hello\n    yes!", [5, 5, 1], "Hello\n    yes!"),
        ("Hi 🚆 café there", [1], "Hi 🚆 café there"),
    ],
)
async def test_realtime_schedule_preserves_spaces_without_delaying_ready_text(
    reply, schedule, ready_text
):
    wire = _RealtimeWire(finish_turns=True)
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)):
        async with (
            breezeblue.TTS(
                voice="test",
                api_key="test",
                transport="websocket",
                input_chunk_length_schedule=schedule,
            ) as provider,
            provider.stream() as stream,
        ):
            for character in reply:
                stream.push_text(character)

            async def wait_for_ready_text():
                while not "".join(wire.flushed).startswith(ready_text):
                    await anext(stream)

            await asyncio.wait_for(wait_for_ready_text(), 1)
            stream.end_input()
            assert [event async for event in stream]
    assert "".join(wire.flushed) == reply
    assert all(text.strip() for text in wire.flushed)


@pytest.mark.virtual_time
@pytest.mark.parametrize("command", ["text.append", "turn.end"])
async def test_realtime_write_backpressure_respects_timeout(command):
    class StalledWire(_RealtimeWire):
        async def send(self, kind, **fields):
            if kind == command:
                await asyncio.Event().wait()
            await super().send(kind, **fields)

    wire = StalledWire(finish_turns=True)
    wire.close = AsyncMock()
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)):
        async with (
            breezeblue.TTS(
                voice="test",
                api_key="test",
                transport="websocket",
                input_chunk_length_schedule=[5],
            ) as provider,
            provider.stream(conn_options=APIConnectOptions(timeout=0.05, max_retry=0)) as stream,
        ):
            stream.push_text("hello")
            stream.end_input()

            async def consume():
                return [event async for event in stream]

            with pytest.raises(APITimeoutError):
                await asyncio.wait_for(consume(), 1)
            assert provider._realtime is None
    wire.close.assert_awaited_once()


@pytest.mark.virtual_time
async def test_realtime_session_update_timeout_includes_write():
    socket = Mock(closed=False)

    async def stalled_send(event):
        await asyncio.Event().wait()

    socket.send_json = stalled_send
    wire = RealtimeConnection(socket, {}, {})
    loop = asyncio.get_running_loop()
    start = loop.time()
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(wire.update("Speak calmly.", timeout=0.05), 1)
    assert loop.time() - start < 0.1


@pytest.mark.virtual_time
async def test_cancelled_instruction_update_discards_uncertain_connection():
    updating = asyncio.Event()
    first = _RealtimeWire(finish_turns=True)
    first.options = {"instructions": "Original style."}
    first.close = AsyncMock()

    async def pending_update(instructions, timeout):
        updating.set()
        await asyncio.Event().wait()

    first.update = pending_update
    second = _RealtimeWire(finish_turns=True)
    with patch.object(
        RealtimeConnection, "connect", AsyncMock(side_effect=[first, second])
    ) as connect:
        async with breezeblue.TTS(
            voice="test",
            api_key="test",
            transport="websocket",
            instructions="Original style.",
        ) as provider:
            await provider._get_realtime(provider._voice, provider._options(), 1)
            provider.update_options(instructions="New style.")
            async with provider.stream() as stream:
                stream.push_text("A complete sentence.")
                stream.end_input()
                await asyncio.wait_for(updating.wait(), 1)
            assert provider._realtime is None
            first.close.assert_awaited_once()
            provider.update_options(instructions="Original style.")
            async with provider.stream() as stream:
                stream.push_text("A replacement sentence.")
                stream.end_input()
                assert [event async for event in stream]
    assert connect.await_count == 2


@pytest.mark.virtual_time
@pytest.mark.parametrize("partial_audio", [False, True])
async def test_realtime_receive_failure_surfaces_before_input_ends(partial_audio):
    class BrokenWire(_RealtimeWire):
        async def send(self, kind, **fields):
            if kind != "text.flush" or partial_audio:
                await super().send(kind, **fields)
            if kind == "text.flush":
                self.events.put_nowait(APIConnectionError("connection lost"))

        async def receive(self, socket):
            event = await self.events.get()
            if isinstance(event, Exception):
                raise event
            return event

    wire = BrokenWire(finish_turns=True)
    wire.close = AsyncMock()
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)):
        async with (
            breezeblue.TTS(
                voice="test",
                api_key="test",
                transport="websocket",
                input_chunk_length_schedule=[5],
            ) as provider,
            provider.stream(conn_options=APIConnectOptions(timeout=0.05, max_retry=0)) as stream,
        ):
            stream.push_text("hello")

            async def consume():
                return [event async for event in stream]

            with pytest.raises(APIConnectionError) as failure:
                await asyncio.wait_for(consume(), 1)
            assert not failure.value.retryable
            assert provider._realtime is None
    wire.close.assert_awaited_once()


@pytest.mark.parametrize("partial", [False, True])
async def test_http_failure_preserves_partial_audio_without_replaying(partial):
    class BrokenResponse(_PcmResponse):
        async def iter_any(self):
            if partial:
                yield b"\x00"
                yield b"\x08" + b"\x00\x08" * 479
                raise aiohttp.ClientConnectionError()
            return

    class BrokenHttp(_FakeHttp):
        @asynccontextmanager
        async def post(self, url, *, json, **options):
            self.texts.append(json["text"])
            yield BrokenResponse(b"", 200)

    http = BrokenHttp()
    async with (
        breezeblue.TTS(voice="test", api_key="test", http_session=http) as provider,
        provider.synthesize("hello", conn_options=APIConnectOptions(max_retry=0)) as stream,
    ):
        with pytest.raises(APIConnectionError) as failure:
            async for _ in stream:
                pass
    assert failure.value.retryable is not partial
    assert http.texts == ["hello"]


@pytest.mark.virtual_time
async def test_realtime_first_audio_timeout_before_input_ends():
    class SilentWire(_RealtimeWire):
        async def send(self, kind, **fields):
            if kind != "text.flush":
                await super().send(kind, **fields)

    wire = SilentWire(finish_turns=True)
    wire.close = AsyncMock()
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)):
        async with (
            breezeblue.TTS(
                voice="test",
                api_key="test",
                transport="websocket",
                input_chunk_length_schedule=[5],
            ) as provider,
            provider.stream(conn_options=APIConnectOptions(timeout=0.05, max_retry=0)) as stream,
        ):
            stream.push_text("hello")
            with pytest.raises(APITimeoutError):
                await asyncio.wait_for(anext(stream), 1)
    wire.close.assert_awaited_once()


@pytest.mark.parametrize("payload", [ValueError("invalid json"), {"type": None}])
async def test_realtime_malformed_event_is_a_connection_error(payload):
    message = Mock(type=aiohttp.WSMsgType.TEXT)
    if isinstance(payload, Exception):
        message.json.side_effect = payload
    else:
        message.json.return_value = payload
    socket = Mock(receive=AsyncMock(return_value=message))
    with pytest.raises(APIConnectionError):
        await RealtimeConnection.receive(socket)


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    "connect_error",
    [
        APIConnectionError("offline"),
        aiohttp.WSServerHandshakeError(Mock(), (), status=429),
    ],
    ids=["connect", "handshake_429"],
)
async def test_realtime_retry_preserves_pending_and_subsequent_input(connect_error):
    second = _RealtimeWire(finish_turns=True)
    with patch.object(
        RealtimeConnection,
        "connect",
        AsyncMock(side_effect=[connect_error, second]),
    ) as connect:
        async with (
            breezeblue.TTS(
                voice="test",
                api_key="test",
                transport="websocket",
                input_chunk_length_schedule=[5],
            ) as provider,
            provider.stream(conn_options=APIConnectOptions(max_retry=1)) as stream,
        ):
            stream.push_text("hello")
            assert (await asyncio.wait_for(anext(stream), 1)).frame.samples_per_channel
            stream.push_text(" world")
            stream.end_input()
            assert [event async for event in stream]
    assert "".join(second.flushed) == "hello world"
    assert connect.await_count == 2


@pytest.mark.virtual_time
async def test_prewarm_reused_and_provider_close_cancels_active_turn():
    wire = _RealtimeWire()
    wire.close = AsyncMock()
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)) as connect:
        provider = breezeblue.TTS(
            voice="test",
            api_key="test",
            transport="websocket",
            input_chunk_length_schedule=[5],
        )
        try:
            provider.prewarm()
            await asyncio.wait_for(provider._prewarm_task, 1)
            stream = provider.stream()
            stream.push_text("hello")
            assert (await asyncio.wait_for(anext(stream), 1)).frame.samples_per_channel
            await asyncio.wait_for(provider.aclose(), 1)
            assert "turn.cancel" in wire.commands
            assert provider._realtime is None
            wire.close.assert_awaited_once()
        finally:
            await provider.aclose()
    connect.assert_awaited_once()


@pytest.mark.parametrize(
    "ready",
    [
        {"max_turn_characters": 0},
        {"max_append_bytes": True},
        {"max_session_seconds": float("inf")},
        {"inactivity_timeout_seconds": "invalid"},
        {"expires_at": "not-a-date"},
    ],
)
def test_realtime_invalid_session_limits_fail_before_sending(ready):
    with pytest.raises(APIConnectionError):
        RealtimeConnection(Mock(), ready, {})


def test_utf8_append_limit_cannot_split_a_codepoint():
    with pytest.raises(APIConnectionError):
        list(utf8_chunks("🚆", 3))


@pytest.mark.virtual_time
async def test_realtime_missing_turn_completion_does_not_retry_partial_audio():
    wire = _RealtimeWire()
    wire.close = AsyncMock()
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)) as connect:
        async with (
            breezeblue.TTS(voice="test", api_key="test", transport="websocket") as provider,
            provider.stream(conn_options=APIConnectOptions(timeout=0.05, max_retry=1)) as stream,
        ):
            stream.push_text("A complete sentence.")
            stream.end_input()
            assert (await asyncio.wait_for(anext(stream), 1)).frame.samples_per_channel

            async def consume():
                return [event async for event in stream]

            with pytest.raises(APITimeoutError) as failure:
                await asyncio.wait_for(consume(), 1)
            assert not failure.value.retryable
    connect.assert_awaited_once()
    wire.close.assert_awaited_once()


async def test_realtime_empty_later_turn_is_not_silently_skipped_or_retried():
    class EmptySecondTurn(_RealtimeWire):
        async def send(self, kind, **fields):
            if kind == "text.flush" and self.flushed:
                return
            await super().send(kind, **fields)

    wire = EmptySecondTurn(finish_turns=True)
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)) as connect:
        async with (
            breezeblue.TTS(
                voice="test", api_key="test", transport="websocket", max_characters=25
            ) as provider,
            provider.stream() as stream,
        ):
            stream.push_text("The first sentence. The second sentence.")
            stream.end_input()
            with pytest.raises(APIConnectionError) as failure:
                async for _ in stream:
                    pass
            assert not failure.value.retryable
    connect.assert_awaited_once()


@pytest.mark.parametrize(
    "credentials",
    [
        ValueError("invalid json"),
        [],
        {},
        {"direct_websocket_url": "wss://example.invalid"},
    ],
)
async def test_realtime_invalid_session_response_is_a_connection_error(credentials):
    response = Mock(status=201)
    response.json = AsyncMock(
        **(
            {"side_effect": credentials}
            if isinstance(credentials, Exception)
            else {"return_value": credentials}
        )
    )

    class InvalidSessionHttp:
        ws_connect = AsyncMock()

        @asynccontextmanager
        async def post(self, *args, **kwargs):
            yield response

    http = InvalidSessionHttp()
    async with breezeblue.TTS(
        voice="test", api_key="test", http_session=http, transport="websocket"
    ) as provider:
        with pytest.raises(APIConnectionError):
            await provider._get_realtime(provider._voice, provider._options(), 1)
    http.ws_connect.assert_not_called()


@pytest.mark.virtual_time
@pytest.mark.parametrize("boundary", ["reply", "limit", "cancel"])
async def test_realtime_rejected_start_retries_only_admission(boundary):
    class BusyWire(_RealtimeWire):
        rejected = False

        async def send(self, kind, **fields):
            if kind == "turn.start" and self.flushed and not self.rejected:
                self.rejected = True
                self.commands.append(kind)
                self.events.put_nowait(
                    APIStatusError(
                        "busy",
                        status_code=429,
                        body={"code": "GENERATION_CONCURRENCY_EXCEEDED", "retry_after": 0.23},
                    )
                )
                return
            await super().send(kind, **fields)

        async def receive(self, socket):
            event = await self.events.get()
            if isinstance(event, Exception):
                raise event
            return event

    wire = BusyWire(finish_turns=True)
    loop = asyncio.get_running_loop()
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)) as connect:
        async with breezeblue.TTS(
            voice="test",
            api_key="test",
            transport="websocket",
            max_characters=5,
            input_chunk_length_schedule=[5],
        ) as provider:
            async with provider.stream(conn_options=APIConnectOptions(max_retry=1)) as stream:
                stream.push_text("hello")
                assert (await anext(stream)).frame.samples_per_channel
                start = loop.time()
                if boundary == "limit":
                    stream.push_text("world")
                if boundary == "cancel":
                    await stream.aclose()
                else:
                    stream.end_input()
                    async for _ in stream:
                        pass
            if boundary != "limit":
                async with provider.stream(conn_options=APIConnectOptions(max_retry=1)) as stream:
                    stream.push_text("world")
                    stream.end_input()
                    assert [event async for event in stream]
    assert loop.time() - start >= 0.23
    assert wire.flushed == ["hello", "world"]
    assert wire.commands.count("turn.start") == 3
    connect.assert_awaited_once()


@pytest.mark.virtual_time
async def test_realtime_admission_retries_have_one_bounded_budget():
    class BusyWire(_RealtimeWire):
        async def send(self, kind, **fields):
            self.commands.append(kind)

        async def receive(self, socket):
            raise APIStatusError(
                "busy",
                status_code=429,
                body={"code": "GENERATION_CONCURRENCY_EXCEEDED", "retry_after": 0.2},
            )

    wire = BusyWire()
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=wire)) as connect:
        async with (
            breezeblue.TTS(voice="test", api_key="test", transport="websocket") as provider,
            provider.stream(conn_options=APIConnectOptions(max_retry=1)) as stream,
        ):
            stream.push_text("This text must not be submitted.")
            stream.end_input()
            with pytest.raises(APIStatusError) as failure:
                await anext(stream)
    assert not failure.value.retryable
    assert wire.commands == ["turn.start", "turn.start"]
    connect.assert_awaited_once()


@pytest.mark.virtual_time
@pytest.mark.parametrize("ack", [True, False])
async def test_realtime_heartbeat_requires_inbound_acknowledgement(ack):
    queue = asyncio.Queue()

    async def receive(socket):
        return await queue.get()

    async def send(event):
        assert event == {"type": "ping"}
        if ack:
            queue.put_nowait({"type": "pong"})

    socket = Mock(closed=False, send_json=AsyncMock(side_effect=send))
    wire = RealtimeConnection(socket, {"inactivity_timeout_seconds": 0.3}, {})
    with patch.object(RealtimeConnection, "receive", staticmethod(receive)):
        if ack:
            assert await wire.receive_event(0.1) == {"type": "pong"}
        else:
            with pytest.raises(asyncio.TimeoutError):
                await wire.receive_event(0.1)
    socket.send_json.assert_awaited_once()


async def test_realtime_instruction_acknowledgement_must_match():
    socket = Mock(closed=False, send_json=AsyncMock(), close=AsyncMock())
    wire = RealtimeConnection(socket, {}, {"instructions": "Original."})
    with patch.object(
        RealtimeConnection,
        "receive",
        AsyncMock(return_value={"type": "session.updated", "instructions": "Different."}),
    ):
        async with breezeblue.TTS(voice="test", api_key="test", transport="websocket") as provider:
            provider._realtime = ("test", wire)
            with pytest.raises(APIConnectionError) as failure:
                await provider._get_realtime("test", {"instructions": "Requested."}, 1)
            assert not failure.value.retryable
            assert wire.options == {"instructions": "Original."}
            assert provider._realtime is None
    socket.close.assert_awaited_once()


@pytest.mark.virtual_time
async def test_realtime_idle_probe_failure_reconnects_before_turn_start():
    first = _RealtimeWire(finish_turns=True)
    first.probe = AsyncMock(side_effect=APIConnectionError("idle connection closed"))
    first.close = AsyncMock()
    second = _RealtimeWire(finish_turns=True)
    with patch.object(RealtimeConnection, "connect", AsyncMock(side_effect=[first, second])):
        async with breezeblue.TTS(voice="test", api_key="test", transport="websocket") as provider:
            await provider._get_realtime("test", {}, 1)
            async with provider.stream(conn_options=APIConnectOptions(max_retry=1)) as stream:
                stream.push_text("A complete sentence.")
                stream.end_input()
                assert [event async for event in stream]
    assert first.commands == []
    assert [t.strip() for t in second.flushed] == ["A complete sentence."]
    first.close.assert_awaited_once()


async def test_realtime_expiry_notice_defers_rotation_until_turn_boundary():
    socket = Mock(closed=False, close=AsyncMock())
    wire = RealtimeConnection(socket, {}, {})
    with patch.object(
        RealtimeConnection, "receive", AsyncMock(return_value={"type": "session.expiring"})
    ):
        assert wire.reusable()
        assert await wire.receive_event(1) == {"type": "session.expiring"}
        assert not wire.reusable()
    socket.close.assert_not_awaited()


@pytest.mark.virtual_time
async def test_realtime_failed_turn_preserves_retry_hint_for_next_reply():
    class CapacityWire(_RealtimeWire):
        async def send(self, kind, **fields):
            if kind == "text.flush":
                self.events.put_nowait(
                    APIStatusError(
                        "capacity",
                        status_code=429,
                        body={"code": "GENERATION_CAPACITY_EXCEEDED", "retry_after": 0.3},
                    )
                )
            else:
                await super().send(kind, **fields)

        async def receive(self, socket):
            event = await self.events.get()
            if isinstance(event, Exception):
                raise event
            return event

    first = CapacityWire(finish_turns=True)
    second = _RealtimeWire(finish_turns=True)
    loop = asyncio.get_running_loop()
    with patch.object(
        RealtimeConnection, "connect", AsyncMock(side_effect=[first, second])
    ) as connect:
        async with breezeblue.TTS(voice="test", api_key="test", transport="websocket") as provider:
            async with provider.stream() as stream:
                stream.push_text("A rejected generation.")
                stream.end_input()
                with pytest.raises(APIStatusError) as failure:
                    await anext(stream)
                assert not failure.value.retryable
            start = loop.time()
            async with provider.stream() as stream:
                stream.push_text("A new reply.")
                stream.end_input()
                assert [event async for event in stream]
            assert loop.time() - start >= 0.3
    assert connect.await_count == 2
    assert first.commands.count("turn.start") == 1
    assert [t.strip() for t in second.flushed] == ["A new reply."]


def test_realtime_absolute_expiry_prevents_reuse():
    wire = RealtimeConnection(
        Mock(closed=False),
        {
            "expires_at": "2000-01-01T00:00:00Z",
            "max_session_seconds": 1800,
        },
        {},
    )
    assert not wire.reusable()


async def test_realtime_expiry_during_probe_rotates_before_new_turn():
    first = RealtimeConnection(Mock(closed=False, close=AsyncMock()), {}, {})

    async def probe(timeout):
        first.expires = 0

    first.probe = probe
    second = _RealtimeWire(finish_turns=True)
    with patch.object(RealtimeConnection, "connect", AsyncMock(return_value=second)) as connect:
        async with breezeblue.TTS(voice="test", api_key="test", transport="websocket") as provider:
            provider._realtime = ("test", first)
            connection = await provider._get_realtime("test", {}, 1)
            assert connection is second
    first.socket.close.assert_awaited_once()
    connect.assert_awaited_once()


@pytest.mark.virtual_time
@pytest.mark.parametrize("failure_mode", ["transient", "exhausted", "terminal"])
async def test_realtime_reconnect_retry_after_completed_turn_preserves_remaining_text(failure_mode):
    class ExpiringWire(_RealtimeWire):
        def reusable(self):
            return not self.flushed

    first = ExpiringWire(finish_turns=True)
    second = _RealtimeWire(finish_turns=True)
    outcomes = {
        "transient": [first, APIConnectionError("temporary setup failure"), second],
        "exhausted": [first, APIConnectionError("offline"), APIConnectionError("still offline")],
        "terminal": [first, APIStatusError("unauthorized", status_code=401, retryable=False)],
    }[failure_mode]
    with patch.object(RealtimeConnection, "connect", AsyncMock(side_effect=outcomes)) as connect:
        async with (
            breezeblue.TTS(
                voice="test",
                api_key="test",
                transport="websocket",
                max_characters=25,
            ) as provider,
            provider.stream(conn_options=APIConnectOptions(max_retry=1)) as stream,
        ):
            stream.push_text("The first sentence. The next sentence.")
            stream.end_input()
            if failure_mode == "transient":
                assert [event async for event in stream]
            else:
                with pytest.raises((APIConnectionError, APIStatusError)) as failure:
                    async for _ in stream:
                        pass
                assert not failure.value.retryable
    assert [text.strip() for text in first.flushed] == ["The first sentence."]
    assert [text.strip() for text in second.flushed] == (
        ["The next sentence."] if failure_mode == "transient" else []
    )
    assert connect.await_count == len(outcomes)
