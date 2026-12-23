"""BytePlus v3 contracts at the aiohttp boundary and the public LiveKit audio stream."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    LanguageCode,
    tts,
)
from livekit.agents.types import NOT_GIVEN, USERDATA_TIMED_TRANSCRIPT
from livekit.plugins.byteplus import TTS

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

ORIGIN = "https://voice.example.invalid"
PCM = b"\x01\x02" * 2400  # 100 ms at 24 kHz, mono, signed 16-bit
ONCE = APIConnectOptions(max_retry=0, timeout=3)
RETRY = APIConnectOptions(max_retry=1, retry_interval=0, timeout=3)
Message = dict[str, Any]


def audio(pcm: bytes = PCM) -> Message:
    return {"event": "audio", "audio": base64.b64encode(pcm).decode("ascii")}


def alignment(text: str, *words: tuple[str, float, float]) -> Message:
    return {
        "event": "alignment",
        "text": text,
        "words": [{"word": w, "startTime": start, "endTime": end} for w, start, end in words],
    }


def final(reason: str) -> Message:
    return {"event": "final", "reason": f"TTS_STREAM_FINAL_REASON_{reason}", "is_final": True}


def line(event: Message) -> bytes:
    return json.dumps(event, ensure_ascii=False).encode() + b"\n"


BUSY = {"event": "error", "error": {"code": "rate_limit_exceeded", "request_id": "busy-id"}}


@asynccontextmanager
async def response(*chunks: bytes | asyncio.Event, status: int = 200) -> AsyncIterator[Mock]:
    async def content() -> AsyncIterator[bytes]:
        for chunk in chunks:
            if isinstance(chunk, bytes):
                yield chunk
            else:
                await chunk.wait()

    resp = Mock(spec=aiohttp.ClientResponse, status=status, headers={"X-Request-Id": "http-id"})
    resp.content.iter_any.side_effect = content
    yield resp


def speak(peer: Peer, command: str, text: str) -> None:
    if text.strip():
        peer.emit(audio())
    peer.emit(final("CLOSED" if command == "close" else "FLUSHED"))


class Peer:
    """A JSON WebSocket peer. Only a flush or close submits pending text for synthesis."""

    def __init__(self, reply: Callable[[Peer, str, str], None] = speak) -> None:
        self.reply = reply
        self.incoming = asyncio.Queue[aiohttp.WSMessage]()
        self.sent: list[Message] = []
        self.pending = ""
        self.closed = False

    @property
    def text(self) -> str:
        return "".join(m["content"] for m in self.sent if m["event"] == "text")

    def emit(self, event: Message) -> None:
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(event), ""))

    async def send_json(self, message: Message) -> None:
        self.sent.append(message)
        command = message["event"]
        if command == "init":
            self.emit({"event": "ready", "session_id": "peer-id"})
        elif command == "text":
            self.pending += message["content"]
        elif command in ("flush", "close"):
            self.reply(self, command, self.pending)
            self.pending = ""

    async def receive(self) -> aiohttp.WSMessage:
        return await self.incoming.get()

    async def close(self) -> None:
        self.closed = True


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setenv("BYTEPLUS_API_KEY", "env-key")
    monkeypatch.setenv("BYTEPLUS_TTS_BASE_URL", ORIGIN)
    session = Mock(spec=aiohttp.ClientSession, trace_configs=[], closed=False)
    session.post.side_effect = []
    session.ws_connect = AsyncMock(side_effect=[])
    return session


def assert_pcm(events: list[tts.SynthesizedAudio], expected: bytes = PCM) -> None:
    actual = b"".join(bytes(event.frame.data) for event in events)
    assert actual[: len(expected)] == expected
    assert not any(actual[len(expected) :])  # LiveKit may append a silent final marker.


@pytest.mark.parametrize("ssml", [False, True], ids=["text", "ssml"])
async def test_v3_http_request_and_fragmented_ndjson(client: Mock, ssml: bool) -> None:
    ready = line({"event": "ready", "session_id": "caf\u00e9"})
    split = ready.index(b"\xc3") + 1
    record = line(audio(PCM[100:]))
    client.post.side_effect = [
        response(
            ready[:split],
            ready[split:] + b"\r\n" + line(audio(PCM[:100])) + record[:9],
            record[9:] + line(final("CLOSED")).rstrip(b"\n"),
        )
    ]
    text = "<speak> Good morning! </speak>" if ssml else " [happy] Good morning!\n"
    provider = TTS(http_session=client, api_key="override", voice="my/voice", sample_rate=16000)
    provider.update_options(speed=1.25)
    async with provider, provider.synthesize(text, ssml=ssml, conn_options=ONCE) as stream:
        frame = await stream.collect()
        assert frame.sample_rate == 16000 and frame.num_channels == 1
        assert bytes(frame.data) == PCM
    (url,), kwargs = client.post.call_args
    assert url == ORIGIN + "/api/v3/text-to-speech/my%2Fvoice/streaming"
    assert kwargs["headers"]["X-Api-Key"] == "override"
    body = kwargs["json"]
    assert body["model_id"] == "dola-seed-tts-3.0"
    assert body["output_format"] == {"format": "pcm", "sample_rate": 16000}
    assert body["voice_settings"]["speed"] == 1.25
    assert body["ssml" if ssml else "text"] == text
    assert ("text" in body) != ("ssml" in body)


@pytest.mark.parametrize(
    ("language", "expected", "update"),
    [
        (LanguageCode("en-US"), "en", True),
        ("english", "en", True),
        ("en-GB", "en-GB", True),
        ("zh-CN-x-sichuan", "zh-CN-x-sichuan", False),
    ],
)
async def test_subtitle_language_sent_to_provider(
    client: Mock, language: str, expected: str, update: bool
) -> None:
    client.post.side_effect = [response(line(audio()), line(final("CLOSED")))]
    async with TTS(http_session=client, language_code=None if update else language) as provider:
        if update:
            provider.update_options(language_code=language)
        provider.update_options(enable_subtitle=True)
        assert provider.capabilities.aligned_transcript and provider.capabilities.streaming
        with pytest.raises(ValueError):
            provider.update_options(language_code="hi")
        async with provider.synthesize("Hello", conn_options=ONCE) as stream:
            await stream.collect()
    body = client.post.call_args.kwargs["json"]
    assert body["enable_subtitle"] is True and body["language_code"] == expected


@pytest.mark.parametrize(
    "options",
    [
        {"enable_subtitle": True, "base_url": "https://voice.eu-west.bytepluses.com"},
        {"enable_subtitle": True, "language_code": "hi"},
        {"audio_format": "ogg_opus", "sample_rate": 24000},
        {"audio_format": "pcm", "bit_rate": 64000},
        {"speed": 2.1},
    ],
)
def test_unsupported_options(client: Mock, options: Message) -> None:
    with pytest.raises(ValueError):
        TTS(http_session=client, **options)


async def test_blank_http_input_never_posts(client: Mock) -> None:
    async with TTS(http_session=client) as provider, provider.synthesize(" \t\n") as stream:
        assert [ev async for ev in stream] == []
    client.post.assert_not_called()


@pytest.mark.parametrize("normalized", [False, True])
async def test_http_caption_uses_the_provider_text_and_clock(
    client: Mock, normalized: bool
) -> None:
    # Spelled-out words retain their source clock; untimed text has no invented timestamps.
    packet = (
        alignment("2 USD", ("two", 0.01, 0.04), ("dollars", 0.05, 0.09))
        if normalized
        else alignment("two dollars")
    )
    client.post.side_effect = [response(line(audio()), line(packet), line(final("CLOSED")))]
    async with (
        TTS(http_session=client, enable_subtitle=True) as provider,
        provider.synthesize("Price", conn_options=ONCE) as stream,
    ):
        words = [w async for ev in stream for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]]
    assert "".join(words) == "two dollars"
    if normalized:
        assert [(w.start_time, w.end_time) for w in words] == [(0.01, 0.04), (0.05, 0.09)]
    else:
        assert (
            len(words) == 1 and words[0].start_time is NOT_GIVEN and words[0].end_time is NOT_GIVEN
        )


@pytest.mark.parametrize(
    "chunk",
    [b"not-json\n", b'{"event":"audio","audio":"?#"}\n', line(final("UNRECOGNIZED"))],
    ids=["json", "base64", "bad-final"],
)
async def test_http_malformed_records_are_permanent(client: Mock, chunk: bytes) -> None:
    client.post.side_effect = [response(chunk)]
    provider = TTS(http_session=client)
    async with provider, provider.synthesize("Hello", conn_options=RETRY) as stream:
        with pytest.raises(APIStatusError) as error:
            await stream.collect()
    assert not error.value.retryable and client.post.call_count == 1


@pytest.mark.parametrize(("status", "expected"), [(200, 401), (403, 403)])
async def test_remote_failure_preserves_status_and_request_id(
    client: Mock, status: int, expected: int
) -> None:
    event = {"event": "error", "error": {"code": "invalid_api_key", "request_id": "remote-id"}}
    client.post.side_effect = [response(line(event), status=status)]
    provider = TTS(http_session=client)
    async with provider, provider.synthesize("Hello", conn_options=RETRY) as stream:
        with pytest.raises(APIStatusError) as error:
            await stream.collect()
    assert (error.value.status_code, error.value.request_id) == (expected, "remote-id")
    assert not error.value.retryable and client.post.call_count == 1


async def test_http_eof_is_not_final_closed(client: Mock) -> None:
    client.post.side_effect = [response(line(audio()), line(final("FLUSHED")))]
    provider = TTS(http_session=client)
    async with provider, provider.synthesize("Hi", conn_options=ONCE) as stream:
        with pytest.raises(APIConnectionError):
            await stream.collect()


async def test_ws_disconnect_is_not_final_closed(client: Mock) -> None:
    def disconnect(peer: Peer, command: str, text: str) -> None:
        if text:
            peer.emit(audio())
        peer.emit(final("FLUSHED"))
        peer.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, ""))

    client.ws_connect.side_effect = [Peer(disconnect)]
    async with TTS(http_session=client) as provider, provider.stream(conn_options=ONCE) as stream:
        stream.push_text("Hello")
        stream.end_input()
        with pytest.raises(APIConnectionError):
            _ = [ev async for ev in stream]


async def test_default_stream_submits_one_livekit_segment(client: Mock) -> None:
    peer = Peer()
    client.ws_connect.side_effect = [peer]
    async with TTS(http_session=client) as provider, provider.stream(conn_options=ONCE) as stream:
        assert provider.capabilities.streaming and not provider.capabilities.aligned_transcript
        assert type(stream).push_text is tts.SynthesizeStream.push_text
        assert type(stream).flush is tts.SynthesizeStream.flush
        assert type(stream).end_input is tts.SynthesizeStream.end_input
        stream.flush()  # No input yet: this does not consume the segment.
        stream.push_text("Good ")
        stream.push_text("morning.")
        stream.flush()
        first = await asyncio.wait_for(anext(stream), 2)
        stream.end_input()
        events = [first, *[ev async for ev in stream]]
    (url,), kwargs = client.ws_connect.call_args
    path = "/api/v3/text-to-speech/multi_female_tuanzi_v3_uranus_bigtts/streaming-input"
    assert url == "wss://voice.example.invalid" + path
    assert kwargs["headers"]["X-Api-Key"] == "env-key"
    assert peer.sent[0]["event"] == "init" and peer.sent[0]["model_id"] == "dola-seed-tts-3.0"
    assert peer.text == "Good morning."
    assert_pcm(events)
    assert sum(ev.is_final for ev in events) == 1 and events[-1].is_final
    assert len({ev.segment_id for ev in events}) == 1
    client.post.assert_not_called()


async def test_late_provider_words_keep_global_times_and_spacing(client: Mock) -> None:
    def captions(peer: Peer, command: str, text: str) -> None:
        if "GPS" in text:
            peer.emit(audio())
        if "station" in text:
            peer.emit(audio(PCM[::-1]))
        if command == "flush":
            peer.emit(final("FLUSHED"))
        if "GPS" in text:
            peer.emit(alignment("Go", ("Go", 0.01, 0.09)))
        if "station" in text:
            peer.emit(alignment("North  East!", ("North", 0.12, 0.15), ("East!", 0.16, 0.19)))
        if command == "close":
            peer.emit(final("CLOSED"))

    peer = Peer(captions)
    client.ws_connect.side_effect = [peer]
    provider = TTS(http_session=client, enable_subtitle=True, first_sentence_flush=True)
    async with provider, provider.stream(conn_options=ONCE) as stream:
        stream.push_text("Open the map and follow the GPS.")
        await asyncio.sleep(1)
        stream.push_text(" The route continues towards the")
        first = await asyncio.wait_for(anext(stream), 2)
        stream.push_text(" station.")
        stream.end_input()
        events = [first, *[ev async for ev in stream]]
    assert_pcm(events, PCM + PCM[::-1])
    assert peer.sent[0]["enable_subtitle"] is True
    marks = [w for ev in events for w in ev.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])]
    assert [w.strip() for w in marks] == ["Go", "North", "East!"]
    assert "".join(marks[1:]).strip() == "North  East!"
    assert [(w.start_time, w.end_time) for w in marks] == [(0.01, 0.09), (0.12, 0.15), (0.16, 0.19)]


async def test_first_complete_sentence_plays_while_producer_is_open(client: Mock) -> None:
    peer = Peer()
    client.ws_connect.side_effect = [peer]
    async with (
        TTS(http_session=client, first_sentence_flush=True) as provider,
        provider.stream(conn_options=ONCE) as stream,
    ):
        stream.push_text("Our appointment is with Dr. ")
        await asyncio.sleep(1)  # A pause at an abbreviation is not a sentence boundary.
        assert not any(m["event"] == "flush" for m in peer.sent)
        stream.push_text("Jones tomorrow. The clinic opens")
        first = await asyncio.wait_for(anext(stream), 2)
        assert bytes(first.frame.data).startswith(PCM[:2]) and not first.is_final
        stream.push_text(" at nine.")
        stream.end_input()
        rest = [ev async for ev in stream]
    assert rest[-1].is_final and all(ev.segment_id == first.segment_id for ev in rest)
    expected = "Our appointment is with Dr. Jones tomorrow. The clinic opens at nine."
    assert peer.text == expected
    assert next(m["content"] for m in peer.sent if m["event"] == "text").endswith("Jones tomorrow.")


@pytest.mark.parametrize("early_flush", [False, True])
async def test_stream_tokenizes_every_sentence_before_eof(client: Mock, early_flush: bool) -> None:
    peer = Peer()
    client.ws_connect.side_effect = [peer]
    provider = TTS(http_session=client, first_sentence_flush=early_flush)
    async with provider, provider.stream(conn_options=ONCE) as stream:
        for part in ("[hap", "py]第一", "句。第", "二句。", "第三", "句。"):
            stream.push_text(part)
        await asyncio.sleep(1)
        assert [m["content"] for m in peer.sent if m["event"] == "text"] == [
            "[happy]第一句。",
            "第二句。",
        ]
        assert sum(m["event"] == "flush" for m in peer.sent) == int(early_flush)
        stream.end_input()
        assert_pcm([ev async for ev in stream], PCM * (1 + int(early_flush)))
    assert [m["content"] for m in peer.sent if m["event"] == "text"] == [
        "[happy]第一句。",
        "第二句。",
        "第三句。",
    ]
    assert [m["event"] for m in peer.sent].count("close") == 1


@pytest.mark.parametrize("tag", ["[laughs]", "[happy]", "[laughs] [happy]"])
async def test_standalone_tag_forwards_provider_audio(client: Mock, tag: str) -> None:
    peer = Peer()
    client.ws_connect.side_effect = [peer]
    async with TTS(http_session=client) as provider, provider.stream(conn_options=ONCE) as stream:
        stream.push_text(tag[:3])
        stream.push_text(tag[3:])
        stream.end_input()
        assert_pcm([ev async for ev in stream])
    assert peer.text == tag
    client.ws_connect.assert_awaited_once()


@pytest.mark.parametrize("text", ["[happy]", "Hello"])
async def test_ws_preserves_provider_error_after_empty_flush(client: Mock, text: str) -> None:
    failure = {
        "event": "error",
        "error": {
            "code": "invalid_text",
            "message": "Input rejected by provider",
            "request_id": "remote-id",
        },
    }

    def reply(peer: Peer, command: str, _text: str) -> None:
        peer.emit(final("FLUSHED") if command == "flush" else failure)

    peer = Peer(reply)
    client.ws_connect.side_effect = [peer]
    async with TTS(http_session=client) as provider, provider.stream(conn_options=ONCE) as stream:
        stream.push_text(text)
        stream.flush()
        await asyncio.sleep(1)
        stream.end_input()
        with pytest.raises(APIStatusError, match="Input rejected by provider") as error:
            _ = [ev async for ev in stream]
    assert peer.text == text and [m["event"] for m in peer.sent] == [
        "init",
        "text",
        "flush",
        "close",
    ]
    assert error.value.body == failure
    assert (error.value.status_code, error.value.request_id) == (400, "remote-id")


@pytest.mark.parametrize("text", ["[laughs]", "Hello"])
async def test_ws_empty_closed_response_uses_sdk_no_audio_check(client: Mock, text: str) -> None:
    peer = Peer(lambda p, _command, _text: p.emit(final("CLOSED")))
    client.ws_connect.side_effect = [peer]
    async with TTS(http_session=client) as provider, provider.stream(conn_options=ONCE) as stream:
        stream.push_text(text)
        stream.end_input()
        with pytest.raises(APIError, match="no audio frames were pushed") as error:
            _ = [ev async for ev in stream]
    assert peer.text == text and error.value.body is None


async def test_tokenizer_drains_trailing_tag_on_end_input(client: Mock) -> None:
    peer = Peer()
    client.ws_connect.side_effect = [peer]
    async with TTS(http_session=client) as provider, provider.stream(conn_options=ONCE) as stream:
        stream.push_text("Good morning! ")
        stream.push_text("[la")
        await asyncio.sleep(1)
        assert "[la" not in peer.text
        stream.push_text("ughs]")
        stream.end_input()
        assert_pcm([ev async for ev in stream])
    assert peer.text == "Good morning! [laughs]"
    assert not any(m["event"] == "flush" for m in peer.sent)


async def test_empty_stream_ends_without_a_connection(client: Mock) -> None:
    async with TTS(http_session=client) as provider, provider.stream(conn_options=RETRY) as stream:
        stream.flush()
        stream.push_text(" \t\n")
        stream.end_input()
        assert [ev async for ev in stream] == []
    client.ws_connect.assert_not_called()


async def test_first_sentence_flush_keeps_trailing_directive_with_speech(client: Mock) -> None:
    peer = Peer()
    client.ws_connect.side_effect = [peer]
    provider = TTS(http_session=client, first_sentence_flush=True)
    async with provider, provider.stream(conn_options=ONCE) as stream:
        stream.push_text("Hello! —")
        await asyncio.sleep(1)
        assert not any(m["event"] == "flush" for m in peer.sent)
        stream.push_text("[la")
        stream.push_text("ughs]")
        stream.end_input()
        assert_pcm([ev async for ev in stream])
    assert not any(m["event"] == "flush" for m in peer.sent)
    assert peer.text == "Hello! —[laughs]"


async def check_retry_output(
    stream: tts.ChunkedStream | tts.SynthesizeStream, fail_after_audio: Callable[[], None] | None
) -> None:
    if fail_after_audio is None:
        assert_pcm([ev async for ev in stream])
        return
    assert (await asyncio.wait_for(anext(stream), 2)).frame.duration > 0
    fail_after_audio()
    with pytest.raises(APIStatusError) as error:
        _ = [ev async for ev in stream]
    assert (error.value.status_code, error.value.request_id) == (429, "busy-id")


@pytest.mark.parametrize("playable", [False, True], ids=["before-audio", "after-audio"])
async def test_http_retry_only_before_playable_audio(client: Mock, playable: bool) -> None:
    heard = asyncio.Event()
    prefix = (line(audio()), heard) if playable else (line(audio(b"\xff")),)
    client.post.side_effect = [
        response(*prefix, line(BUSY)),
        response(line(audio()), line(final("CLOSED"))),
    ]
    provider = TTS(http_session=client)
    async with provider, provider.synthesize("Try again.", conn_options=RETRY) as stream:
        await check_retry_output(stream, heard.set if playable else None)
    texts = [call.kwargs["json"]["text"] for call in client.post.call_args_list]
    assert texts == ["Try again."] * (1 if playable else 2)


@pytest.mark.parametrize("playable", [False, True], ids=["before-audio", "after-audio"])
async def test_ws_retry_only_before_playable_audio(client: Mock, playable: bool) -> None:
    def limited(peer: Peer, command: str, text: str) -> None:
        if text:
            peer.emit(audio(PCM if playable else b"\xff"))
            if not playable:
                peer.emit(BUSY)

    first, second = Peer(limited), Peer()
    client.ws_connect.side_effect = [first, second]
    chunks = ["[la", "ughs]", "Try ", "again."]
    async with TTS(http_session=client) as provider, provider.stream(conn_options=RETRY) as stream:
        for chunk in chunks:
            stream.push_text(chunk)
        stream.end_input()
        await check_retry_output(stream, (lambda: first.emit(BUSY)) if playable else None)
    assert client.ws_connect.call_count == (1 if playable else 2)
    sentences = ["[laughs]Try again."]
    assert [m["content"] for m in first.sent if m["event"] == "text"] == sentences
    assert [m["content"] for m in second.sent if m["event"] == "text"] == (
        [] if playable else sentences
    )


async def test_retried_tokenizer_continues_with_new_input(client: Mock) -> None:
    busy, ok = Peer(lambda p, _cmd, _txt: p.emit(BUSY)), Peer()
    client.ws_connect.side_effect = [busy, ok]
    provider = TTS(http_session=client, first_sentence_flush=True)
    async with provider, provider.stream(conn_options=RETRY) as stream:
        stream.push_text("First sentence. Second")
        first = await asyncio.wait_for(anext(stream), 2)
        stream.push_text(" sentence. Third sentence.")
        stream.end_input()
        assert_pcm([first, *[ev async for ev in stream]], PCM * 2)
    assert busy.text == "First sentence."
    assert [m["content"] for m in ok.sent if m["event"] == "text"] == [
        "First sentence.",
        " Second sentence.",
        " Third sentence.",
    ]


async def test_information_events_are_ignored_before_ready_and_during_synthesis(
    client: Mock,
) -> None:
    info = {"event": "usageUpdate", "characters": 2}

    def reply(peer: Peer, command: str, text: str) -> None:
        peer.emit(info)
        speak(peer, command, text)

    peer = Peer(reply)
    peer.emit(info)  # Arrives before the peer's ready message.
    client.ws_connect.side_effect = [peer]
    client.post.side_effect = [response(line(info), line(audio()), line(final("CLOSED")))]
    async with TTS(http_session=client) as provider, provider.stream(conn_options=ONCE) as ws:
        ws.push_text("Hi")
        ws.end_input()
        assert_pcm([ev async for ev in ws])
        async with provider.synthesize("Hi", conn_options=ONCE) as http:
            assert_pcm([ev async for ev in http])


async def test_cancelling_a_live_stream_interrupts_and_closes_its_socket(client: Mock) -> None:
    peer = Peer()
    client.ws_connect.side_effect = [peer]
    async with TTS(http_session=client) as provider, provider.stream(conn_options=ONCE) as stream:
        stream.push_text("Speak.")
        stream.flush()
        assert (await anext(stream)).frame.duration > 0
    assert peer.closed and peer.sent[-1] == {"event": "interrupt"}
    assert not client.closed
