from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import Mock

import aiohttp
import pytest

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    tts,
    utils,
)
from livekit.agents.types import NOT_GIVEN, USERDATA_TIMED_TRANSCRIPT, TimedString
from livekit.plugins.byteplus import tts as byteplus_tts
from livekit.plugins.byteplus.tts import _TTSOptions

from .test_plugin_byteplus_tts import byteplus_test_endpoint as byteplus_test_endpoint

pytestmark = pytest.mark.unit


def _options(**overrides: Any) -> _TTSOptions:
    defaults = {
        "base_url": "https://voice.eu-west.bytepluses.com/",
        "api_key": "test-key",
        "voice": "my/voice +%",
        "audio_format": "pcm",
        "sample_rate": 24000,
        "bit_rate": None,
        "speed": None,
        "volume": None,
        "pitch": -2,
        "instructions": None,
        "language_code": None,
        "similarity_boost": None,
        "enable_subtitle": None,
        "session_id": None,
        "text_normalization": None,
        "enable_markdown_filter": None,
        "pronunciation_dictionary": None,
        "silence_duration": None,
        "request_timeout": 19.0,
    }
    return _TTSOptions(**(defaults | overrides))


def test_common_config_defaults_rates_and_omits_unset_fields() -> None:
    assert byteplus_tts._build_config(_options(silence_duration=250)) == {
        "model_id": "dola-seed-tts-3.0",
        "output_format": {"format": "pcm", "sample_rate": 24000},
        "voice_settings": {"speed": 1.0, "volume": 1.0, "pitch": -2},
    }


def test_common_config_preserves_explicit_values_for_both_transports() -> None:
    opts = _options(
        audio_format="mp3",
        bit_rate=64000,
        speed=1.125,
        volume=0.95,
        instructions=["Warm and natural"],
        similarity_boost=False,
        language_code="zh-CN-x-sichuan",
        session_id="conversation",
        enable_subtitle=False,
        text_normalization=False,
        enable_markdown_filter=True,
        pronunciation_dictionary=["omg/oh my god"],
    )
    assert byteplus_tts._build_config(opts) == {
        "model_id": "dola-seed-tts-3.0",
        "output_format": {"format": "mp3", "sample_rate": 24000, "bit_rate": 64000},
        "voice_settings": {
            "speed": 1.125,
            "volume": 0.95,
            "pitch": -2,
            "instructions": ["Warm and natural"],
            "similarity_boost": False,
        },
        "language_code": "zh-CN-x-sichuan",
        "session_id": "conversation",
        "enable_subtitle": False,
        "text_normalization": False,
        "enable_markdown_filter": True,
        "pronunciation_dictionary": {"tone": ["omg/oh my god"]},
    }


def test_transport_urls_and_headers() -> None:
    opts = _options()
    path = "voice.eu-west.bytepluses.com/api/v3/text-to-speech/my%2Fvoice%20%2B%25/streaming"
    assert byteplus_tts._request_url(opts, websocket=False) == "https://" + path
    assert byteplus_tts._request_url(opts, websocket=True) == "wss://" + path + "-input"
    assert byteplus_tts._request_headers(opts, request_id="client") == {
        "Content-Type": "application/json",
        "X-Api-Key": "test-key",
        "X-Request-Id": "client",
    }


_FLUSHED = {"event": "final", "is_final": True, "reason": "TTS_STREAM_FINAL_REASON_FLUSHED"}
_CLOSED = {"event": "final", "is_final": True, "reason": "TTS_STREAM_FINAL_REASON_CLOSED"}


def _handle(data: dict[str, Any], emitter: tts.AudioEmitter) -> str:
    event = byteplus_tts._parse_event(json.dumps(data), request_id="client")
    return byteplus_tts._handle_event(
        event,
        output_emitter=emitter,
        request_id="client",
        audio=byteplus_tts._AudioSink(emitter, _options()),
        captions=byteplus_tts._AlignmentOutput(emitter, 24000, byteplus_tts._HTTP_TAG_PATTERN),
    )


def test_shared_events_deliver_audio_and_late_alignment_once() -> None:
    emitter = Mock(spec=tts.AudioEmitter)
    assert _handle({"event": "ready", "session_id": "provider"}, emitter) == "ready"
    assert _handle({"event": "audio", "audio": "AP8="}, emitter) == "audio"
    emitter.push.assert_called_once_with(b"\0\xff")
    assert _handle(_FLUSHED, emitter) == "flushed"
    words = [
        {"word": " Here", "startTime": 0.0, "endTime": 0.125},
        {"word": " ", "startTime": 0.125, "endTime": 0.125},
        {"word": "again! ", "startTime": 0.125, "endTime": 0.25},
    ]
    assert _handle({"event": "alignment", "text": " Here again! ", "words": words}, emitter) == (
        "alignment"
    )
    assert _handle(_CLOSED, emitter) == "closed"
    emitter.push_timed_transcript.assert_called_once()
    marks: list[TimedString] = emitter.push_timed_transcript.call_args.args[0]
    assert [(str(w), w.start_time, w.end_time) for w in marks] == [
        (" Here", 0.0, 0.125),
        (" ", 0.125, 0.125),
        ("again! ", 0.125, 0.25),
    ]
    assert all(w.confidence is NOT_GIVEN for w in marks)


def test_alignment_restores_separators_from_provider_segment_text() -> None:
    emitter = Mock(spec=tts.AudioEmitter)
    _handle(
        {
            "event": "alignment",
            "text": "  Hello,  world!\n",
            "words": [
                {"word": "Hello", "startTime": 0, "endTime": 0.25},
                {"word": "world", "startTime": 0.5, "endTime": 1},
            ],
        },
        emitter,
    )
    words = emitter.push_timed_transcript.call_args.args[0]
    assert len(words) == 2
    assert "".join(words) == "  Hello,  world!\n"


def test_alignment_keeps_currency_and_word_boundaries_without_inventing_timestamps() -> None:
    emitter = Mock(spec=tts.AudioEmitter)
    _handle(
        {
            "event": "alignment",
            "text": "I paid $2.50 today. ",
            "words": [
                {"word": word, "startTime": t, "endTime": t + 0.25}
                for t, word in enumerate(["I", "paid", "2.50", "today", "."])
            ],
        },
        emitter,
    )
    marks = emitter.push_timed_transcript.call_args.args[0]
    assert list(marks) == ["I", " paid", " $2.50", " today", ". "]
    assert [(m.start_time, m.end_time) for m in marks] == [(t, t + 0.25) for t in range(5)]


@pytest.mark.virtual_time
async def test_late_alignment_uses_buffered_audio_before_the_next_provider_event() -> None:
    # The audio arrived faster than playback. The first caption becomes available
    # while LiveKit still has real PCM to carry it, then the network goes quiet.
    dst = utils.aio.Chan[tts.SynthesizedAudio]()
    emitter = tts.AudioEmitter(label="test", dst_ch=dst)
    emitter.initialize(request_id="test", sample_rate=24000, num_channels=1, mime_type="audio/pcm")
    pcm = b"\x01\0" * 48000
    try:
        emitter.push(pcm)
        first = await anext(dst)
        assert not first.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        await asyncio.sleep(0.1)
        _handle(
            {
                "event": "alignment",
                "words": [{"word": "Hello", "startTime": 0.02, "endTime": 0.35}],
            },
            emitter,
        )

        async def receive_caption() -> None:
            async for item in dst:
                if marks := item.frame.userdata[USERDATA_TIMED_TRANSCRIPT]:
                    assert list(marks) == ["Hello"]
                    assert marks[0].start_time == 0.02
                    return
            pytest.fail("no caption")

        await asyncio.wait_for(receive_caption(), timeout=0.1)
    finally:
        await emitter.aclose()
        dst.close()


def test_alignment_excludes_unspoken_tags_but_preserves_literal_brackets() -> None:
    emitter = Mock(spec=tts.AudioEmitter)
    _handle(
        {
            "event": "alignment",
            "text": "[happy] Hello [A] [laughs]",
            "words": [
                {"word": "Hello", "startTime": 0.1, "endTime": 0.4},
                {"word": "A", "startTime": 0.5, "endTime": 0.7},
                {"word": "[laughs]", "startTime": 0.7, "endTime": 0.8},
            ],
        },
        emitter,
    )
    words = emitter.push_timed_transcript.call_args.args[0]
    assert "".join(words).strip() == "Hello [A]"
    assert [(word.start_time, word.end_time) for word in words] == [(0.1, 0.4), (0.5, 0.7)]


@pytest.mark.parametrize(
    ("text", "tokens", "expected"),
    [
        ("Acme® software.", ["Acme", "software"], "Acme® software."),
        ("One two three.", ["One", "three"], "One two three."),
        ("I paid $2 today.", ["I", "paid", "two", "dollars", "today"], "I paid $2 today."),
        ("[inhales deeply] Hello [A].", ["[inhales", " deeply]", "Hello", "A"], " Hello [A]."),
        ("[inhales deeply] Hello.", ["[inhales", "deeply]", "Hello"], " Hello."),
        ("[hap py]", ["[hap", "py]"], "[hap py]"),
        ("", ["[inhales", " deeply]", "Hello."], "Hello."),
    ],
)
def test_full_subtitle_text_survives_word_mapping(
    text: str, tokens: list[str], expected: str
) -> None:
    emitter = Mock(spec=tts.AudioEmitter)
    words = [
        {"word": token, "startTime": i / 10, "endTime": (i + 1) / 10}
        for i, token in enumerate(tokens)
    ]
    _handle({"event": "alignment", "text": text, "words": words}, emitter)
    marks = emitter.push_timed_transcript.call_args.args[0]
    assert "".join(marks) == expected
    if tokens[0].startswith("[inhales"):
        assert marks[0].start_time == 0.2


@pytest.mark.parametrize(
    "raw",
    [
        b"\xff",
        b"{",
        b"{}{}",
        b"null",
        b"[]",
        b"{}",
        b'{"event":[]}',
        b'{"event":"init"}',
        b'{"event":"ready","session_id":42}',
        b'{"event":"audio","audio":4}',
        b'{"event":"alignment","words":{}}',
        b'{"event":"final","reason":"unexpected"}',
        b'{"event":"final","reason":"TTS_STREAM_FINAL_REASON_CLOSED","is_final":false}',
        b'{"event":"error","error":"bad"}',
        b'{"event":"error","error":{"code":[]}}',
        b'{"event":"error","error":{"type":"internal_error","request_id":[]}}',
    ],
)
def test_invalid_server_messages_are_not_retryable(raw: bytes) -> None:
    with pytest.raises(APIStatusError) as exc:
        byteplus_tts._parse_event(raw, request_id="client")
    assert not exc.value.retryable
    assert exc.value.request_id == "client"


@pytest.mark.parametrize(
    "payload",
    [
        {"event": "audio", "audio": "/?=="},
        {"event": "audio", "audio": "\N{SNOWMAN}"},
        {"event": "alignment", "words": [None]},
        {"event": "alignment", "words": [{"word": [], "startTime": 0, "endTime": 2}]},
        {"event": "alignment", "words": [{"word": "hi", "startTime": True, "endTime": 2}]},
        {"event": "alignment", "words": [{"word": "hi", "startTime": 1, "endTime": 0}]},
        {"event": "alignment", "words": [{"word": "hi", "startTime": 1, "endTime": 10**400}]},
    ],
)
def test_invalid_event_payload_does_not_emit(payload: dict[str, Any]) -> None:
    emitter = Mock(spec=tts.AudioEmitter)
    with pytest.raises(APIStatusError) as exc:
        _handle(payload, emitter)
    assert not exc.value.retryable
    assert exc.value.request_id == "client"
    assert not emitter.method_calls


@pytest.mark.parametrize(
    ("details", "status", "retryable"),
    [
        ({"type": "validation_error"}, 400, False),
        ({"code": "invalid_content_type"}, 400, False),
        ({"code": "invalid_api_key"}, 401, False),
        ({"code": "insufficient_credits"}, 402, False),
        ({"type": "authorization_error"}, 403, False),
        ({"code": "pronunciation_dictionary_not_found"}, 404, False),
        ({"code": "concurrent_limit_exceeded"}, 429, True),
        ({"code": "new_code", "type": "rate_limit_error"}, 429, True),
        ({"type": "internal_error"}, 500, True),
        ({"code": "undocumented"}, -1, False),
    ],
)
def test_in_band_errors_preserve_provider_details(
    details: dict[str, str], status: int, retryable: bool
) -> None:
    event = {
        "event": "error",
        "error": {**details, "param": "voice_id", "message": "diagnostic", "request_id": "remote"},
    }
    with pytest.raises(APIStatusError) as exc:
        _handle(event, Mock(spec=tts.AudioEmitter))
    assert exc.value.status_code == status
    assert exc.value.retryable is retryable
    assert exc.value.request_id == "remote"
    assert exc.value.body == event
    assert "voice_id" in str(exc.value)


def _line(event: dict[str, Any]) -> bytes:
    return json.dumps(event, ensure_ascii=False).encode() + b"\n"


async def _chunks(*chunks: bytes) -> AsyncIterator[bytes]:
    for chunk in chunks:
        yield chunk


def _session(chunks: AsyncIterator[bytes], status: int = 200) -> Mock:
    @asynccontextmanager
    async def response() -> AsyncIterator[Mock]:
        resp = Mock(spec=aiohttp.ClientResponse)
        resp.content.iter_any.return_value = chunks
        resp.headers = {"X-Request-Id": "response-id"}
        resp.status = status
        yield resp

    session = Mock(spec=aiohttp.ClientSession)
    session.post.return_value = response()
    return session


async def _request(
    session: Mock,
    *,
    emitter: tts.AudioEmitter | None = None,
    ssml: bool = False,
    silence: int | None = None,
) -> None:
    await byteplus_tts._request_http(
        session=session,
        opts=_options(silence_duration=silence),
        text="<speak>hello</speak>",
        output_emitter=emitter if emitter is not None else Mock(spec=tts.AudioEmitter),
        conn_options=APIConnectOptions(timeout=3),
        request_id="client",
        ssml=ssml,
    )


@pytest.mark.parametrize(("ssml", "silence"), [(True, 0), (False, None)])
async def test_http_selects_exactly_one_input_and_does_not_follow_redirects(
    ssml: bool, silence: int | None
) -> None:
    session = _session(_chunks(_line(_CLOSED).rstrip(b"\n")))
    await _request(session, ssml=ssml, silence=silence)
    (target,), kwargs = session.post.call_args
    assert target == byteplus_tts._request_url(_options(), websocket=False)
    assert kwargs["headers"] == byteplus_tts._request_headers(_options(), request_id="client")
    payload = byteplus_tts._build_config(_options()) | {
        "ssml" if ssml else "text": "<speak>hello</speak>"
    }
    if silence is not None:
        payload["silence_duration"] = silence
    assert kwargs["json"] == payload
    assert kwargs["allow_redirects"] is False
    assert kwargs["timeout"].total == 19
    assert kwargs["timeout"].sock_connect == 3


async def test_http_emits_before_next_read_handles_fragments_and_stops_at_closed() -> None:
    emitter = Mock(spec=tts.AudioEmitter)
    ready = _line({"event": "ready", "session_id": "caf\N{LATIN SMALL LETTER E WITH ACUTE}"})
    split = ready.index(b"\xc3") + 1
    first = _line({"event": "audio", "audio": "AQI="})
    second = _line({"event": "audio", "audio": "AwQ="})

    async def content() -> AsyncIterator[bytes]:
        yield ready[:split]
        yield ready[split:] + b"\r\n" + first + second[:5]
        emitter.push.assert_called_once_with(b"\x01\x02")
        yield second[5:] + _line(_FLUSHED) + _line(_CLOSED) + b"ignored\n"
        pytest.fail("read past CLOSED")

    await _request(_session(content()), emitter=emitter)
    assert [call.args[0] for call in emitter.push.call_args_list] == [b"\x01\x02", b"\x03\x04"]


@pytest.mark.virtual_time
async def test_http_alignment_reaches_final_frame_after_all_pcm_has_drained() -> None:
    dst = utils.aio.Chan[tts.SynthesizedAudio]()
    emitter = tts.AudioEmitter(label="test", dst_ch=dst)
    emitter.initialize(
        request_id="client", sample_rate=24000, num_channels=1, mime_type="audio/pcm"
    )
    pcm = b"\x01\0" * 2400
    words = [{"word": " hi ", "startTime": 0.02, "endTime": 0.1}]

    async def content() -> AsyncIterator[bytes]:
        yield _line({"event": "audio", "audio": base64.b64encode(pcm).decode()})
        await asyncio.sleep(1)  # virtual time: allow AudioEmitter's automatic flush to fire
        assert emitter.pushed_duration() == pytest.approx(0.1)
        yield _line({"event": "alignment", "text": " hi ", "words": words}) + _line(_CLOSED)

    try:
        await _request(_session(content()), emitter=emitter)
        emitter.end_input()
        await emitter.join()
        dst.close()
        frames = [item async for item in dst]
    finally:
        await emitter.aclose()
    assert frames[-1].is_final
    assert b"".join(item.frame.data.tobytes() for item in frames[:-1]) == pcm
    marks = [w for item in frames for w in item.frame.userdata[USERDATA_TIMED_TRANSCRIPT]]
    assert [(str(w), w.start_time, w.end_time) for w in marks] == [(" hi ", 0.02, 0.1)]
    assert frames[-1].frame.userdata[USERDATA_TIMED_TRANSCRIPT] == marks


@pytest.mark.virtual_time
@pytest.mark.parametrize("missing_words", [[], [" "]], ids=["no-words", "blank-word"])
async def test_http_alignment_without_words_keeps_spoken_segment(
    missing_words: list[str],
) -> None:
    pcm = _line({"event": "audio", "audio": base64.b64encode(b"\x01\0" * 2400).decode()})

    def alignment(text: str, words: list[str]) -> bytes:
        return _line(
            {
                "event": "alignment",
                "text": text,
                "words": [{"word": word, "startTime": 0, "endTime": 0.1} for word in words],
            }
        )

    session = _session(
        _chunks(
            pcm + alignment("Click. ", ["Click."]),
            pcm + alignment("[happy]继续。", missing_words),
            alignment("No corresponding audio.", []),
            _line(_CLOSED),
        )
    )
    async with byteplus_tts.TTS(api_key="fake", http_session=session) as provider:
        async with provider.synthesize("Click. [happy]继续。") as stream:
            marks = [
                mark
                async for event in stream
                for mark in event.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
            ]
    assert [(str(w), w.start_time, w.end_time) for w in marks] == [
        ("Click. ", 0, 0.1),
        ("继续。", 0.1, 0.2),
    ]


@pytest.mark.parametrize(
    "tail",
    [
        b"",
        _line(_FLUSHED),
        b'{"event":"rea',
        b'{"text":"a\xc3',
        b'{"flag":nu',
        b'{"n":1e-',
        b'{"s":"\\u12',
    ],
)
async def test_http_eof_without_closed_or_with_a_valid_json_prefix_is_retryable(
    tail: bytes,
) -> None:
    with pytest.raises(APIConnectionError) as exc:
        await _request(_session(_chunks(tail)))
    assert exc.value.retryable


@pytest.mark.parametrize(
    "tail",
    [
        b'{"flag":nux',
        b'{"flag":nu ',
        b'{"flag":nu\n',
        b'{"v":true.',
        b'{"s":"\\u1X',
        b'{"text":"a\xff',
        b'{"event":"unknown"}',
        b'{"event":"ready"}{}',
        b"\x0b\n",
    ],
)
async def test_http_malformed_record_is_not_a_retryable_disconnect(tail: bytes) -> None:
    with pytest.raises(APIStatusError) as exc:
        await _request(_session(_chunks(tail)))
    assert not exc.value.retryable
    assert exc.value.request_id == "response-id"


async def test_jsonl_limit_is_per_record_and_enforced_before_next_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limit = 100
    monkeypatch.setattr(byteplus_tts, "_MAX_EVENT_BYTES", limit)
    await _request(_session(_chunks(_line({"event": "ready"}) * 12 + _line(_CLOSED))))

    async def oversized() -> AsyncIterator[bytes]:
        yield b" " * limit
        yield b" "
        pytest.fail("kept reading an oversized record")

    with pytest.raises(APIStatusError) as exc:
        await _request(_session(oversized()))
    assert not exc.value.retryable


@pytest.mark.parametrize(
    ("status", "retryable"),
    [
        (302, False),
        (400, False),
        (401, False),
        (402, False),
        (403, False),
        (404, False),
        (429, True),
        (502, True),
        (503, True),
        (504, True),
    ],
)
async def test_malformed_http_error_body_never_masks_real_status(
    status: int, retryable: bool
) -> None:
    with pytest.raises(APIStatusError) as exc:
        await _request(_session(_chunks(b"<html>", b"proxy error"), status))
    assert exc.value.status_code == status
    assert exc.value.retryable is retryable
    assert exc.value.request_id == "response-id"


async def test_real_http_status_wins_over_nested_error_code() -> None:
    body = {
        "event": "error",
        "error": {"code": "internal_error", "param": "model_id", "request_id": "body-id"},
    }
    raw = _line(body)
    with pytest.raises(APIStatusError) as exc:
        await _request(_session(_chunks(raw[:5], raw[5:]), 401))
    assert exc.value.body == body
    assert exc.value.request_id == "body-id"
    assert exc.value.status_code == 401
    assert not exc.value.retryable


async def test_gateway_error_body_is_bounded_before_next_network_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(byteplus_tts, "_MAX_ERROR_BYTES", 16)

    async def content() -> AsyncIterator[bytes]:
        yield b"proxy: "
        yield b"x" * 30
        pytest.fail("error body reader exceeded its byte budget")

    with pytest.raises(APIStatusError) as exc:
        await _request(_session(content(), 502))
    assert exc.value.status_code == 502
    assert exc.value.body == "proxy: " + "x" * 9


@pytest.mark.parametrize(
    ("error", "expected"),
    [(aiohttp.ClientPayloadError(), APIConnectionError), (asyncio.TimeoutError(), APITimeoutError)],
)
async def test_interrupted_error_body_keeps_status_but_success_body_reports_transport_failure(
    error: Exception, expected: type[APIConnectionError]
) -> None:
    async def interrupted() -> AsyncIterator[bytes]:
        yield b'{"event":'
        raise error

    with pytest.raises(APIStatusError) as exc:
        await _request(_session(interrupted(), 403))
    assert exc.value.status_code == 403 and not exc.value.retryable
    with pytest.raises(expected):
        await _request(_session(interrupted()))


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (aiohttp.ClientPayloadError("incomplete body"), APIConnectionError),
        (asyncio.TimeoutError(), APITimeoutError),
    ],
)
async def test_http_body_read_failure_reports_provider_request_id(
    failure: Exception, expected: type[APIConnectionError]
) -> None:
    async def interrupted() -> AsyncIterator[bytes]:
        yield b'{"event":'
        raise failure

    with pytest.raises(expected, match="response-id") as exc:
        await _request(_session(interrupted()))
    assert exc.value.retryable
    assert exc.value.__cause__ is failure
