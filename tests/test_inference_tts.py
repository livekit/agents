from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections import deque
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

import livekit.agents.inference.tts as inference_tts
from livekit.agents import APIConnectionError, APIConnectOptions, APIError, APIStatusError
from livekit.agents.inference import FallbackActivatedEvent
from livekit.agents.inference._utils import HEADER_SESSION_ID
from livekit.agents.inference.tts import (
    TTS,
    FallbackModel,
    _build_session_create_payload,
    _normalize_fallback,
    _parse_model_string,
)
from livekit.agents.types import NOT_GIVEN, USERDATA_TIMED_TRANSCRIPT, NotGivenOr

pytestmark = pytest.mark.unit

_AUDIO = {"type": "output_audio", "audio": base64.b64encode(b"\0\0" * 2400).decode()}


def _make_tts(model: str = "cartesia/sonic-3", **kwargs: Any) -> TTS:
    return TTS(
        model=model,
        **{
            "api_key": "test-key",
            "api_secret": "test-secret-long-enough-for-hs256-signing",
            "base_url": "https://example.livekit.cloud",
            **kwargs,
        },
    )


@pytest.mark.parametrize(
    ("model", "provider_key"),
    [
        ("cartesia/sonic-3", "cartesia"),
        ("cartesia/sonic-3.6", "cartesia"),
        ("cartesia/sonic-latest", "cartesia"),
        ("cartesia/sonic-2", ""),
        ("cartesia/sonic-turbo", ""),
        ("cartesia/sonic", ""),
        ("inworld/inworld-tts-2", "inworld"),
        ("inworld/inworld-tts-2-flash", ""),
        ("inworld/inworld-tts-1.5-max", ""),
        ("fishaudio/s3-pro", "fishaudio"),
    ],
)
def test_applies_markup_only_to_models_that_support_expressive_mode(
    model: str, provider_key: str
) -> None:
    assert _make_tts(model).markup._provider_key() == provider_key


@pytest.mark.parametrize(
    ("model_str", "expected_model", "expected_voice"),
    [
        ("cartesia", "cartesia", None),
        ("cartesia/sonic", "cartesia/sonic", None),
        ("cartesia:my-voice-id", "cartesia", "my-voice-id"),
        ("cartesia/sonic:my-voice-id", "cartesia/sonic", "my-voice-id"),
        ("rime/mistv2:narrator", "rime/mistv2", "narrator"),
        ("inworld/inworld-tts-1:character", "inworld/inworld-tts-1", "character"),
        # an empty string after the colon still counts as a voice
        ("cartesia/sonic:", "cartesia/sonic", ""),
    ],
)
def test_parse_model_string(
    model_str: str, expected_model: str, expected_voice: str | None
) -> None:
    assert _parse_model_string(model_str) == (expected_model, expected_voice)


@pytest.mark.parametrize(
    ("fallback", "expected"),
    [
        ("cartesia/sonic", [{"model": "cartesia/sonic", "voice": ""}]),
        ("cartesia/sonic:my-voice", [{"model": "cartesia/sonic", "voice": "my-voice"}]),
        (
            FallbackModel(model="cartesia/sonic", voice="narrator"),
            [{"model": "cartesia/sonic", "voice": "narrator"}],
        ),
        ([], []),
        (
            [
                FallbackModel(model="cartesia/sonic", voice="v1", extra_kwargs={"speed": "slow"}),
                "deepgram:voice2",
                "rime/mist",
            ],
            [
                {"model": "cartesia/sonic", "voice": "v1", "extra_kwargs": {"speed": "slow"}},
                {"model": "deepgram", "voice": "voice2"},
                {"model": "rime/mist", "voice": ""},
            ],
        ),
    ],
)
def test_normalize_fallback(fallback: Any, expected: list[dict[str, Any]]) -> None:
    assert _normalize_fallback(fallback) == expected


@pytest.mark.parametrize(
    ("extra_kwargs", "expected"),
    [
        (None, True),
        ({"word_timestamps": True}, True),
        ({"word_timestamps": False}, False),
        ({"word_timestamps": "no"}, True),
    ],
)
def test_assemblyai_claims_aligned_transcript_unless_turned_off(
    extra_kwargs: dict[str, Any] | None, expected: bool
) -> None:
    # word_boundaries is on by default on the service, and the gateway forwards them
    kwargs = {"extra_kwargs": extra_kwargs} if extra_kwargs is not None else {}
    tts = _make_tts("assemblyai/assemblyai-tts-1", **kwargs)
    assert tts.capabilities.aligned_transcript is expected


class _FakeWebSocket:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self._messages = deque(messages)
        self.sent: list[dict[str, Any]] = []

    async def send_str(self, data: str) -> None:
        self.sent.append(json.loads(data))

    async def receive(self, *, timeout: float) -> SimpleNamespace:
        if not self._messages:
            return SimpleNamespace(type=aiohttp.WSMsgType.CLOSED)
        return SimpleNamespace(
            type=aiohttp.WSMsgType.TEXT, data=json.dumps(self._messages.popleft())
        )


class _FakePool:
    def __init__(self, websocket: _FakeWebSocket) -> None:
        self._websocket = websocket
        self.last_acquire_time = 0.0
        self.last_connection_reused = False

    def connection(self, *, timeout: float):  # noqa: ANN201, ARG002
        websocket = self._websocket

        class _Context:
            async def __aenter__(self):  # noqa: ANN204
                return SimpleNamespace(
                    ws=websocket,
                    session_id="inference_connection",
                    receive=websocket.receive,
                    in_use=False,
                    handoff_id=None,
                    inbox=asyncio.Queue(),
                )

            async def __aexit__(self, *_exc: object) -> bool:  # noqa: ANN204
                return False

        return _Context()


async def _synthesize(tts: TTS, messages: list[dict[str, Any]], text: str) -> list[Any]:
    websocket = _FakeWebSocket([{"type": "session.created", "session_id": "s"}, *messages])
    tts._pool = _FakePool(websocket)  # type: ignore[assignment]
    async with tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=1.0)) as stream:
        stream.push_text(text)
        stream.end_input()
        return [event async for event in stream]


@pytest.mark.parametrize(
    ("model", "extra_kwargs", "words"),
    [
        # cartesia sends bare words and the SDK appends the separator
        ("cartesia/sonic-3", {"add_timestamps": True}, ["hello", "world."]),
        # the gateway already appends assemblyai's separator, so words pass through verbatim
        ("assemblyai/assemblyai-tts-1", {"word_timestamps": True}, ["hello ", "world. "]),
    ],
)
async def test_alignment_words_keep_one_separator(
    model: str, extra_kwargs: dict[str, Any], words: list[str]
) -> None:
    alignment = {
        "type": "output_alignment",
        "words": [
            {"word": words[0], "start": 0.0, "end": 0.2},
            {"word": words[1], "start": 0.2, "end": 0.5},
        ],
    }
    tts = _make_tts(model, extra_kwargs=extra_kwargs)

    events = await _synthesize(tts, [_AUDIO, alignment, {"type": "done"}], "hello world.")

    timed = [t for event in events for t in event.frame.userdata[USERDATA_TIMED_TRANSCRIPT]]
    assert all(event.request_id.startswith("inference_connection_tts_") for event in events)
    assert list(map(str, timed)) == ["hello ", "world. "]
    assert [(w.start_time, w.end_time) for w in timed] == [(0.0, 0.2), (0.2, 0.5)]


async def test_model_switch_mid_stream_keeps_the_stream_dialect() -> None:
    tts = _make_tts("fishaudio/s2.1-pro")
    tts._set_expressive(True)
    websocket = _FakeWebSocket(
        [{"type": "session.created", "session_id": "s"}, _AUDIO, {"type": "done"}]
    )
    tts._pool = _FakePool(websocket)  # type: ignore[assignment]

    async with tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=1.0)) as stream:
        # drama-3 lowers differently; this stream still sends s2.1-pro
        tts.update_options(model="fishaudio/drama-3")
        stream.push_text('<expr type="expression" label="sad"/> Sorry about that.')
        stream.end_input()
        _ = [event async for event in stream]

    packets = [packet for packet in websocket.sent if packet["type"] == "input_transcript"]
    assert [packet["transcript"] for packet in packets] == ["[very sad] Sorry about that. "]
    assert packets[0]["generation_config"]["model"] == "fishaudio/s2.1-pro"


@pytest.mark.virtual_time
async def test_failed_handshake_explains_exhausted_credits(
    quota_http_session: SimpleNamespace,
) -> None:
    tts = _make_tts(http_session=quota_http_session)
    try:
        with pytest.raises(APIStatusError) as caught:
            await tts._connect_ws(timeout=1.0)
    finally:
        await tts.aclose()

    assert "Credit quota exhausted." in caught.value.message
    assert caught.value.status_code == 429
    assert caught.value.retryable is False
    assert caught.value.request_id == "quota-test-request"
    assert caught.value.body == {"category": "MaxGatewayCredits"}


async def test_region_restriction_is_sent_on_the_dial() -> None:
    http_session = MagicMock()
    http_session.ws_connect = AsyncMock(return_value=_FakeWebSocket([]))
    tts = _make_tts(http_session=http_session, region_restrictions="eu")

    await tts._connect_ws(timeout=1.0)

    headers = http_session.ws_connect.await_args.kwargs["headers"]
    assert headers["X-LiveKit-Deployment-Tags"] == "eu"


async def test_dial_carries_model_and_session_id(monkeypatch: pytest.MonkeyPatch) -> None:
    websocket = _FakeWebSocket([])

    class _FakeHTTPSession:
        url = ""
        headers: dict[str, str] = {}

        async def ws_connect(self, url: str, *, headers: dict[str, str]) -> _FakeWebSocket:
            self.url, self.headers = url, headers
            return websocket

    http_session = _FakeHTTPSession()
    monkeypatch.setattr(
        inference_tts,
        "get_inference_headers",
        lambda **_kwargs: {HEADER_SESSION_ID: "inference_connection"},
    )
    tts = _make_tts(http_session=http_session)

    connection = await tts._connect_ws(timeout=1.0)

    assert aiohttp.client_reqrep.URL(http_session.url).query["model"] == "cartesia/sonic-3"
    assert http_session.headers[HEADER_SESSION_ID] == "inference_connection"
    assert connection.session_id == "inference_connection"
    assert connection.ws is websocket


@pytest.mark.parametrize("fallback", [None, []])
def test_session_create_omits_empty_fallback(fallback: list[str] | None) -> None:
    kwargs = {} if fallback is None else {"fallback": fallback}

    payload = _build_session_create_payload(_make_tts(**kwargs)._opts)

    assert payload == {
        "type": "session.create",
        "sample_rate": "24000",
        "encoding": "pcm_s16le",
        "extra": {},
        "model": "cartesia/sonic-3",
        "connection": {"timeout": 10.0, "retries": 3},
        "handoff_protocol": 1,
    }


@pytest.mark.parametrize("fallback", [None, []])
def test_session_create_can_disable_system_fallback_without_models(
    fallback: list[str] | None,
) -> None:
    kwargs: dict[str, Any] = {"disable_system_default_fallback": True}
    if fallback is not None:
        kwargs["fallback"] = fallback

    payload = _build_session_create_payload(_make_tts(**kwargs)._opts)

    assert payload["fallback"] == {
        "models": [],
        "disable_system_default_fallback": True,
    }


@pytest.mark.parametrize("disable_system_default_fallback", [False, True])
def test_session_create_maps_fallback_models_exactly(
    disable_system_default_fallback: bool,
) -> None:
    tts = _make_tts(
        fallback=[
            "deepgram/aura-2:asteria",
            FallbackModel(
                model="rime/mistv3",
                voice="speaker-1",
                extra_kwargs={"speed_alpha": 0.9},
            ),
        ],
        disable_system_default_fallback=disable_system_default_fallback,
    )

    payload = _build_session_create_payload(tts._opts)

    assert payload["fallback"] == {
        "models": [
            {"model": "deepgram/aura-2", "voice": "asteria", "extra": {}},
            {
                "model": "rime/mistv3",
                "voice": "speaker-1",
                "extra": {"speed_alpha": 0.9},
            },
        ],
        **({"disable_system_default_fallback": True} if disable_system_default_fallback else {}),
    }


@pytest.mark.parametrize(
    "model", ["google/gemini-3.8-flash-tts", "google/gemini-3.8-flash-lite-tts"]
)
def test_session_create_sends_gemini_style_as_extra(model: str) -> None:
    tts = _make_tts(model, voice="Kore", extra_kwargs={"style": "calm and warm"})

    payload = _build_session_create_payload(tts._opts)

    assert payload["model"] == model
    assert payload["voice"] == "Kore"
    assert payload["extra"] == {"style": "calm and warm"}


def test_session_create_sends_rime_custom_lexicon_as_extra() -> None:
    extra = {"custom_lexicon": [{"spelling": "Aoife", "pronunciation": '" i . f @'}]}
    tts = _make_tts(
        "rime/coda",
        extra_kwargs=extra,
        fallback=FallbackModel(model="rime/coda", voice="", extra_kwargs=extra),
    )

    payload = _build_session_create_payload(tts._opts)

    assert payload["extra"] == extra
    assert payload["fallback"]["models"][0]["extra"] == extra


@pytest.mark.parametrize(
    ("model", "key"),
    [
        ("google/gemini-3.8-flash-tts", "gemini"),
        ("google/gemini-3.8-flash-lite-tts", "gemini"),
        ("google/some-future-tts", ""),
    ],
)
def test_gemini_models_use_the_gemini_markup(model: str, key: str) -> None:
    assert _make_tts(model).markup._provider_key() == key


async def test_gemini_expression_markers_ride_each_transcripts_style() -> None:
    tts = _make_tts("google/gemini-3.8-flash-tts", extra_kwargs={"style": "warm"})
    tts._set_expressive(True)
    websocket = _FakeWebSocket(
        [{"type": "session.created", "session_id": "s"}, _AUDIO, {"type": "done"}]
    )
    tts._pool = _FakePool(websocket)  # type: ignore[assignment]

    async with tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=1.0)) as stream:
        stream.push_text(
            '<expr type="expression" label="thoughtful"/> <expr type="sound" label="chuckle"/>'
            " Sienna? Okay. Let me check. "
            '<expr type="expression" label="wistful"/> What is on your mind?'
        )
        stream.end_input()
        _ = [event async for event in stream]

    packets = [p for p in websocket.sent if p["type"] == "input_transcript"]
    # the marker leaves the words; the inline sound stays, lowered to Gemini's tag
    assert [(p["transcript"], p["extra"]) for p in packets] == [
        ("<chuckle> Sienna? Okay. Let me check. ", {"style": "warm, thoughtful"}),
        ("What is on your mind? ", {"style": "warm, wistful"}),
    ]


def test_gemini_packets_clear_the_style_on_an_unmarked_span() -> None:
    packets = inference_tts._gemini_packets('Hi. <expr type="expression" label="sad"/> Sorry.', {})
    # the gateway keeps the last style sent, so the span without a marker names it empty
    assert packets == [("Hi.", {"style": ""}), ("Sorry.", {"style": "sad"})]


def test_gemini_packets_keep_the_base_style_when_a_marker_would_overflow() -> None:
    base = "x" * 995
    packets = inference_tts._gemini_packets(
        '<expr type="expression" label="cheerful"/> Hello.', {"style": base}
    )
    assert packets == [("Hello.", {"style": base})]


def _fallback_notice(**overrides: Any) -> dict[str, Any]:
    return {
        "type": "fallback_activated",
        "session_id": "s",
        "fallback_type": "fallback",
        "provider": "deepgram",
        "model": "deepgram/aura-2",
        "voice": "asteria",
        "cause": "provider_error",
        **overrides,
    }


@pytest.mark.parametrize(
    ("fallback_type", "cause", "expected_fallback_type", "expected_cause"),
    [
        ("fallback", "quota_exceeded", "fallback", "quota_exceeded"),
        ("future_type", "future_cause", "unknown", "unknown"),
    ],
)
async def test_emits_fallback_activated_event(
    fallback_type: str,
    cause: str,
    expected_fallback_type: str,
    expected_cause: str,
) -> None:
    tts = _make_tts()
    fallback_events: list[FallbackActivatedEvent] = []
    tts.on("fallback_activated", fallback_events.append)

    notice = _fallback_notice(fallback_type=fallback_type, cause=cause)
    audio_events = await _synthesize(tts, [notice, _AUDIO, {"type": "done"}], "hello")

    assert fallback_events == [
        FallbackActivatedEvent(
            session_id="s",
            fallback_type=expected_fallback_type,
            provider="deepgram",
            model="deepgram/aura-2",
            voice="asteria",
            cause=expected_cause,
        )
    ]
    assert audio_events


@pytest.mark.parametrize(
    ("missing_field", "overrides"),
    [
        ("provider", {}),
        ("fallback_type", {}),
        (None, {"fallback_type": 1}),
        ("cause", {}),
        (None, {"cause": []}),
    ],
)
async def test_malformed_fallback_notice_does_not_interrupt_audio(
    missing_field: str | None,
    overrides: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    notice = _fallback_notice(**overrides)
    if missing_field is not None:
        notice.pop(missing_field)
    tts = _make_tts()
    fallback_events: list[FallbackActivatedEvent] = []
    tts.on("fallback_activated", fallback_events.append)

    with caplog.at_level(logging.DEBUG, logger="livekit.agents"):
        audio_events = await _synthesize(tts, [notice, _AUDIO, {"type": "done"}], "hello")

    assert fallback_events == []
    assert audio_events
    fallback_logs = [r for r in caplog.records if "fallback" in r.getMessage()]
    assert [(r.levelno, r.getMessage()) for r in fallback_logs] == [
        (logging.WARNING, "ignoring invalid fallback activation notice")
    ]


def _fallback_log_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.getMessage().startswith("LiveKit Inference TTS:")]


async def test_system_default_fallback_logs_warning_with_docs_link(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tts = _make_tts()
    fallback_events: list[FallbackActivatedEvent] = []
    logged_before_emit: list[bool] = []

    def _on_fallback(event: FallbackActivatedEvent) -> None:
        logged_before_emit.append(bool(_fallback_log_records(caplog)))
        fallback_events.append(event)

    tts.on("fallback_activated", _on_fallback)

    notice = _fallback_notice(fallback_type="system_default", cause="timeout")
    with caplog.at_level(logging.DEBUG, logger="livekit.agents"):
        audio_events = await _synthesize(tts, [notice, _AUDIO, {"type": "done"}], "hello")

    assert audio_events
    assert fallback_events == [
        FallbackActivatedEvent(
            session_id="s",
            fallback_type="system_default",
            provider="deepgram",
            model="deepgram/aura-2",
            voice="asteria",
            cause="timeout",
        )
    ]
    assert logged_before_emit == [True]

    records = _fallback_log_records(caplog)
    assert len(records) == 1
    record = records[0]
    assert record.levelno == logging.WARNING
    message = record.getMessage()
    assert "(deepgram/aura-2, cause: timeout)" in message
    assert "deepgram/deepgram" not in message
    assert "cause: timeout" in message
    assert "https://docs.livekit.io/agents/logic/fallback-strategies/#inference" in message
    assert record.session_id == "s"  # type: ignore[attr-defined]
    assert record.provider == "deepgram"  # type: ignore[attr-defined]
    assert record.model == "deepgram/aura-2"  # type: ignore[attr-defined]
    assert record.voice == "asteria"  # type: ignore[attr-defined]
    assert record.cause == "timeout"  # type: ignore[attr-defined]


@pytest.mark.parametrize("fallback_type", ["fallback", "future_type"])
async def test_fallback_logs_info_without_docs_link(
    fallback_type: str, caplog: pytest.LogCaptureFixture
) -> None:
    tts = _make_tts()
    fallback_events: list[FallbackActivatedEvent] = []
    tts.on("fallback_activated", fallback_events.append)

    notice = _fallback_notice(fallback_type=fallback_type)
    with caplog.at_level(logging.DEBUG, logger="livekit.agents"):
        await _synthesize(tts, [notice, _AUDIO, {"type": "done"}], "hello")

    assert len(fallback_events) == 1
    records = _fallback_log_records(caplog)
    assert [(r.levelno, r.getMessage()) for r in records] == [
        (
            logging.INFO,
            "LiveKit Inference TTS: fallback model deepgram/aura-2 is serving "
            "this turn (cause: provider_error).",
        )
    ]
    assert "http" not in records[0].getMessage()


async def test_unknown_gateway_message_remains_harmless() -> None:
    future = {"type": "future_message", "session_id": "s", "data": "ignored"}

    audio_events = await _synthesize(_make_tts(), [future, _AUDIO, {"type": "done"}], "hello")

    assert audio_events


# -- coordinated gateway handoff --


class _GatewaySocket:
    """One in-memory `/tts` connection; `reply` and `hang_up` act as the gateway."""

    def __init__(
        self,
        index: int,
        flush_error: dict[str, Any] | None = None,
        after_done: dict[str, Any] | None = None,
    ) -> None:
        self.index = index
        self.closed = False
        self.flush_error = flush_error
        self.after_done = after_done
        self.sent: list[dict[str, Any]] = []
        self._inbox: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()

    async def send_str(self, data: str) -> None:
        if self.closed:
            raise ConnectionResetError("socket is closed")
        event = json.loads(data)
        self.sent.append(event)
        if event["type"] == "session.flush":
            if self.flush_error is not None:
                fields = dict(self.flush_error)
                self.reply(fields.pop("type"), **fields)
                return
            self.reply("output_audio", audio=_AUDIO["audio"])
            self.reply("done")
            if self.after_done is not None:
                fields = dict(self.after_done)
                self.reply(fields.pop("type"), **fields)

    async def receive(self, timeout: float | None = None) -> aiohttp.WSMessage:
        return await self._inbox.get()

    async def close(self, **kwargs: Any) -> bool:
        self.closed = True
        self._inbox.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None))
        return True

    def reply(self, msg_type: str, **fields: Any) -> None:
        payload = json.dumps({"type": msg_type, "session_id": f"s{self.index}", **fields})
        self._inbox.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, payload, None))

    def hang_up(self) -> None:
        self._inbox.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, 1001, None))

    def types(self) -> list[str]:
        return [e["type"] for e in self.sent]


class _Gateway:
    closed = False

    def __init__(
        self,
        flush_error: dict[str, Any] | None = None,
        first_after_done: dict[str, Any] | None = None,
    ) -> None:
        self.sockets: list[_GatewaySocket] = []
        self.flush_error = flush_error
        self.first_after_done = first_after_done

    async def ws_connect(self, url: str, **kwargs: Any) -> _GatewaySocket:
        after_done = self.first_after_done if not self.sockets else None
        socket = _GatewaySocket(len(self.sockets), self.flush_error, after_done)
        self.sockets.append(socket)
        return socket


async def _speak(tts: TTS, text: str) -> float:
    async with tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=1.0)) as stream:
        stream.push_text(text)
        stream.end_input()
        return sum([event.frame.duration async for event in stream])


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("model", "voice_override", "expected_voice"),
    [
        ("cartesia/sonic-3:embedded", NOT_GIVEN, "embedded"),
        ("cartesia/sonic-3:embedded", "explicit", "explicit"),
        ("cartesia/sonic-3", NOT_GIVEN, "original"),
        ("cartesia/sonic-3:", NOT_GIVEN, None),
        ("cartesia/sonic-3:embedded", "", None),
    ],
    ids=["embedded", "explicit", "bare", "empty-suffix", "empty-override"],
)
async def test_updated_model_and_voice_reach_the_gateway(
    model: NotGivenOr[str], voice_override: NotGivenOr[str], expected_voice: str | None
) -> None:
    gateway = _Gateway()
    tts = _make_tts("deepgram/aura-2", voice="original", http_session=gateway)
    expected_config = {"model": "cartesia/sonic-3"}
    if expected_voice is not None:
        expected_config["voice"] = expected_voice

    try:
        tts.update_options(model=model, voice=voice_override)
        await _speak(tts, "Hello there.")

        (socket,) = gateway.sockets
        packets = [p for p in socket.sent if p["type"] == "input_transcript"]
        assert [p["generation_config"] for p in packets] == [expected_config]
        assert tts.model == expected_config["model"]
    finally:
        await tts.aclose()


def test_update_options_warns_when_explicit_voice_overrides_model_suffix(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tts = _make_tts()
    model = "cartesia/sonic-3:embedded"

    with caplog.at_level(logging.WARNING, logger="livekit.agents"):
        tts.update_options(model=model)
        assert not caplog.records
        tts.update_options(model=model, voice="explicit")

    assert caplog.record_tuples == [
        (
            "livekit.agents",
            logging.WARNING,
            "ignoring model voice suffix because an explicit voice was provided",
        )
    ]


def test_provider_only_model_update_refreshes_alignment_and_markup() -> None:
    tts = _make_tts("deepgram/aura-2")
    tts.update_options(model="cartesia:embedded", extra_kwargs={"add_timestamps": True})
    assert (tts.capabilities.aligned_transcript, tts.markup._provider_key()) == (True, "cartesia")
    assert tts.model == "cartesia"


async def _until(condition: Any) -> None:
    async with asyncio.timeout(1.0):
        while not condition():
            await asyncio.sleep(0.005)


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("model", "expressive", "stream_words"),
    [
        ("gradium/default", False, True),
        ("gradium/gradium-tts-beta", False, True),
        ("gradium/default", True, False),
        ("xai/tts-1", False, False),
    ],
)
async def test_inference_tts_streams_words_for_plain_gradium_speech(
    model: str, expressive: bool, stream_words: bool
) -> None:
    gateway = _Gateway()
    tts = _make_tts(model, http_session=gateway)
    tts._set_expressive(expressive)
    try:
        async with tts.stream() as stream:
            stream.push_text("Hel")
            stream.push_text("lo, how are ")
            if stream_words:
                await _until(
                    lambda: gateway.sockets and "input_transcript" in gateway.sockets[0].types()
                )
            stream.push_text("you?")
            stream.end_input()
            _ = [event async for event in stream]
        packets = [
            event["transcript"]
            for event in gateway.sockets[0].sent
            if event["type"] == "input_transcript"
        ]
        expected = (
            ["Hello, ", "how ", "are ", "you? "] if stream_words else ["Hello, how are you? "]
        )
        assert packets == expected
    finally:
        await tts.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        # "1 234,56 €" groups the digits with U+202F and keeps the currency attached with
        # U+00A0; the first chunk ends right after a no-break space
        (
            ["Votre solde est de 1\u202f", "234,56\u00a0€."],
            ["Votre ", "solde ", "est ", "de ", "1\u202f234,56\u00a0€. "],
        ),
        # a CJK reply has no spaces between words, so it streams by clause
        (["你好，", "世界。"], ["你好， ", "世界。 "]),
    ],
)
async def test_inference_tts_streams_gradium_words_as_written(
    chunks: list[str], expected: list[str]
) -> None:
    gateway = _Gateway()
    tts = _make_tts("gradium/default", http_session=gateway)
    try:
        async with tts.stream() as stream:
            for chunk in chunks:
                stream.push_text(chunk)
            stream.end_input()
            _ = [event async for event in stream]
        packets = [
            event["transcript"]
            for event in gateway.sockets[0].sent
            if event["type"] == "input_transcript"
        ]
        assert packets == expected
    finally:
        await tts.aclose()


async def test_session_create_advertises_handoff_protocol() -> None:
    gateway = _Gateway()
    tts = _make_tts(http_session=gateway)
    try:
        await _speak(tts, "hello.")
        assert gateway.sockets[0].sent[0]["type"] == "session.create"
        assert gateway.sockets[0].sent[0]["handoff_protocol"] == 1
    finally:
        await tts.aclose()


async def test_idle_connection_leaves_on_handoff_request() -> None:
    gateway = _Gateway()
    errors: list[Any] = []
    tts = _make_tts(http_session=gateway)
    tts.on("error", errors.append)
    try:
        await _speak(tts, "first.")
        old = gateway.sockets[0]
        old.reply("session.handoff.request", handoff_id="h1")
        await _until(lambda: old.closed)
        assert old.sent[-1] == {"type": "session.handoff.complete", "handoff_id": "h1"}

        assert await _speak(tts, "second.") > 0
        assert "input_transcript" not in old.types()[old.types().index("session.flush") + 1 :]
        assert any("input_transcript" in s.types() for s in gateway.sockets[1:])
        assert errors == []
    finally:
        await tts.aclose()


async def test_busy_connection_finishes_its_turn_before_leaving() -> None:
    gateway = _Gateway()
    tts = _make_tts(http_session=gateway)
    try:
        async with tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=1.0)) as stream:
            stream.push_text("first.")
            stream.flush()
            await _until(
                lambda: gateway.sockets and "input_transcript" in gateway.sockets[0].types()
            )
            old = gateway.sockets[0]
            old.reply("session.handoff.request", handoff_id="h1")
            await asyncio.sleep(0.02)
            assert not old.closed
            stream.end_input()
            audio = sum([event.frame.duration async for event in stream])

        assert audio > 0
        await _until(lambda: old.closed)
        assert old.types()[-2:] == ["session.flush", "session.handoff.complete"]
        assert await _speak(tts, "second.") > 0
        assert old.types().count("input_transcript") == 1
    finally:
        await tts.aclose()


async def test_idle_connection_closed_by_the_gateway_is_not_reused() -> None:
    gateway = _Gateway()
    errors: list[Any] = []
    tts = _make_tts(http_session=gateway)
    tts.on("error", errors.append)
    try:
        await _speak(tts, "first.")
        gateway.sockets[0].hang_up()
        await asyncio.sleep(0.02)

        assert await _speak(tts, "second.") > 0
        assert gateway.sockets[0].types().count("input_transcript") == 1
        assert errors == []
    finally:
        await tts.aclose()


@pytest.mark.virtual_time
async def test_socket_error_fails_synthesis_without_waiting_for_receive_timeout() -> None:
    gateway = _Gateway()
    tts = _make_tts(http_session=gateway)
    try:
        async with tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=10.0)) as stream:
            stream.push_text("hello.")
            stream.flush()
            await _until(
                lambda: gateway.sockets and "input_transcript" in gateway.sockets[0].types()
            )
            gateway.sockets[0]._inbox.put_nowait(
                aiohttp.WSMessage(aiohttp.WSMsgType.ERROR, ConnectionResetError("lost"), None)
            )
            with pytest.raises(APIConnectionError, match="Gateway connection lost"):
                async with asyncio.timeout(0.1):
                    async for _ in stream:
                        pass
    finally:
        await tts.aclose()


_BAD_REQUEST = {
    "type": "error",
    "code": "BAD_REQUEST",
    "data": "no TTS candidate accepts the request parameters",
    "retryable": False,
}


async def _run_failing_stream(tts: TTS) -> tuple[list[Any], APIError | None]:
    errors: list[Any] = []
    tts.on("error", errors.append)
    raised: APIError | None = None
    try:
        async with tts.stream(
            conn_options=APIConnectOptions(max_retry=3, retry_interval=0.0, timeout=1.0)
        ) as stream:
            stream.push_text("hello there.")
            stream.end_input()
            try:
                async for _ in stream:
                    pass
            except APIError as e:
                raised = e
    finally:
        await tts.aclose()
    return errors, raised


async def test_non_retryable_error_frame_is_not_retried() -> None:
    gateway = _Gateway(flush_error=_BAD_REQUEST)
    errors, raised = await _run_failing_stream(_make_tts(http_session=gateway))

    assert len(gateway.sockets) == 1
    assert [e.recoverable for e in errors] == [False]
    assert raised is not None and raised.retryable is False
    assert "BAD_REQUEST" in raised.message
    assert "no TTS candidate" in raised.message
    assert isinstance(raised.body, dict) and raised.body["code"] == "BAD_REQUEST"


@pytest.mark.parametrize("extra", [{}, {"retryable": True}])
async def test_error_frame_without_retryable_false_is_retried(extra: dict[str, Any]) -> None:
    frame = {"type": "error", "code": "SERVER_ERROR", "data": "boom", **extra}
    gateway = _Gateway(flush_error=frame)
    errors, raised = await _run_failing_stream(_make_tts(http_session=gateway))

    assert len(gateway.sockets) == 4
    assert [e.recoverable for e in errors] == [True, True, True, False]
    assert raised is not None and raised.retryable is True


async def test_error_frame_on_idle_connection_is_dropped_from_pool() -> None:
    gateway = _Gateway()
    errors: list[Any] = []
    tts = _make_tts(http_session=gateway)
    tts.on("error", errors.append)
    try:
        assert await _speak(tts, "first.") > 0
        gateway.sockets[0].reply("error", code="CONNECTION_ERROR", data="provider went away")
        await _until(lambda: not any(c.ws is gateway.sockets[0] for c in tts._pool._connections))

        assert await _speak(tts, "second.") > 0
        assert len(gateway.sockets) == 2
        assert gateway.sockets[1].types().count("input_transcript") == 1
        assert errors == []
    finally:
        await tts.aclose()


async def test_error_frame_on_in_use_connection_is_still_delivered() -> None:
    gateway = _Gateway(flush_error={"type": "error", "code": "SERVER_ERROR", "data": "mid-turn"})
    tts = _make_tts(http_session=gateway)
    try:
        async with tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=1.0)) as stream:
            stream.push_text("hello.")
            stream.end_input()
            with pytest.raises(APIError, match="mid-turn"):
                async for _ in stream:
                    pass
        assert len(gateway.sockets) == 1
    finally:
        await tts.aclose()


@pytest.mark.parametrize("extra", [{}, {"retryable": False}])
async def test_error_frame_right_after_done_does_not_fail_the_next_turn(
    extra: dict[str, Any],
) -> None:
    stale = {"type": "error", "code": "SERVER_ERROR", "data": "stale", **extra}
    gateway = _Gateway(first_after_done=stale)
    errors: list[Any] = []
    tts = _make_tts(http_session=gateway)
    tts.on("error", errors.append)
    try:
        assert await _speak(tts, "first.") > 0
        assert await _speak(tts, "second.") > 0
        assert len(gateway.sockets) == 2
        assert gateway.sockets[0].types().count("input_transcript") == 1
        assert gateway.sockets[1].types().count("input_transcript") == 1
        assert errors == []
    finally:
        await tts.aclose()


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        (
            {"code": "SERVER_ERROR", "data": "", "message": "quota exhausted"},
            "SERVER_ERROR: quota exhausted",
        ),
        ({"code": "SERVER_ERROR", "message": "quota exhausted"}, "SERVER_ERROR: quota exhausted"),
        ({"code": "SERVER_ERROR", "data": "boom", "message": "ignored"}, "SERVER_ERROR: boom"),
        ({"code": "SERVER_ERROR"}, "SERVER_ERROR"),
        ({"message": "quota exhausted"}, "quota exhausted"),
    ],
)
async def test_error_frame_message_formatting(frame: dict[str, Any], expected: str) -> None:
    gateway = _Gateway(flush_error={"type": "error", "retryable": False, **frame})
    _, raised = await _run_failing_stream(_make_tts(http_session=gateway))

    assert raised is not None
    assert raised.message == f"LiveKit Inference TTS returned error: {expected}"


def test_assemblyai_overload_accepts_disable_system_default_fallback() -> None:
    # runtime always accepted it; the overload is what `make type-check` reads
    tts = TTS(
        "assemblyai/assemblyai-tts-1",
        api_key="test-key",
        api_secret="test-secret-long-enough-for-hs256-signing",
        base_url="https://example.livekit.cloud",
        disable_system_default_fallback=True,
    )
    assert tts.model == "assemblyai/assemblyai-tts-1"
