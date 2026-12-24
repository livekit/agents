from __future__ import annotations

import asyncio
import json
import logging
import time
from types import SimpleNamespace
from urllib.parse import parse_qsl, urlsplit

import aiohttp
import pytest

from livekit.agents import APIConnectOptions, APIStatusError, LanguageCode, stt
from livekit.agents.voice.audio_recognition import AudioRecognition
from livekit.plugins.cartesia._recognize_streams.auto_finalize_recognize_stream import (
    AutoFinalizeRecognizeStream,
)
from livekit.plugins.cartesia._recognize_streams.legacy_recognize_stream import (
    LegacyRecognizeStream,
)
from livekit.plugins.cartesia._stt_languages import (
    effective_language_hints,
    normalize_language_hints,
)

from .stt_reconnect import FakeWebSocket, wait_until

pytestmark = pytest.mark.plugin("cartesia")


def test_auto_endpoint_does_not_use_billed_duration_as_speech_end():
    from livekit.plugins.cartesia._recognize_streams.auto_finalize_recognize_stream import (
        AutoFinalizeRecognizeStream,
    )

    stream = object.__new__(AutoFinalizeRecognizeStream)
    stream._speaking = False
    stream._language = "en"
    stream._request_id = "test"
    stream._speech_duration = 100.0
    stream._input_ch = SimpleNamespace(start_time_offset=7.0)
    events = []
    stream._event_ch = SimpleNamespace(send_nowait=events.append, closed=False)
    stream._process_stream_event({"type": "turn.start", "request_id": "test"})
    stream._process_stream_event({"type": "turn.end", "transcript": "hello", "request_id": "test"})
    assert events[-1].type == stt.SpeechEventType.END_OF_SPEECH
    assert events[-1].alternatives == []
    assert events[-1].speech_end_time is None


@pytest.mark.parametrize("end_time", [0.4, 0.0, None])
def test_endpoint_uses_words_and_preserves_transcript_spans(end_time):
    stream = object.__new__(LegacyRecognizeStream)
    stream._speaking = False
    stream._language = None
    stream._request_id = "test"
    stream._speech_duration = 0.0
    stream._last_speech_end_time = 0.0
    stream._input_ch = SimpleNamespace(start_time_offset=7.0)
    events = []
    stream._event_ch = SimpleNamespace(send_nowait=events.append, closed=False)
    for turn in range(2):
        for is_final, start, end in [(False, 7.0, 7.5), (True, 7.5, 8.0)]:
            message = {
                "type": "transcript",
                "is_final": is_final,
                "text": "hello",
                "duration": 0.5,
            }
            if end_time is not None:
                message["words"] = [
                    {
                        "word": "hello",
                        "start": 0.1 + turn,
                        "end": end_time + turn if end_time else 0.0,
                    }
                ]
            stream._process_stream_event(message)
            transcript = events[-2] if is_final else events[-1]
            assert transcript.type == (
                stt.SpeechEventType.FINAL_TRANSCRIPT
                if is_final
                else stt.SpeechEventType.INTERIM_TRANSCRIPT
            )
            assert transcript.alternatives[0].start_time == pytest.approx(start + turn)
            assert transcript.alternatives[0].end_time == pytest.approx(end + turn)
        assert events[-1].type == stt.SpeechEventType.END_OF_SPEECH
        if end_time:
            assert events[-1].alternatives[0].start_time == pytest.approx(7.1 + turn)
            assert events[-1].alternatives[0].end_time == pytest.approx(7.4 + turn)
        else:
            assert events[-1].alternatives == []


@pytest.mark.no_concurrent
async def test_internal_reconnect_reanchors_transcript_and_audio_clock(monkeypatch):
    import asyncio

    from livekit.agents import APIConnectOptions
    from livekit.plugins.cartesia.stt import STT

    from .stt_reconnect import ReconnectClock, wait_until

    clock = ReconnectClock(monkeypatch)
    provider = STT(api_key="test-key", model="ink-whisper", http_session=clock)
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=0))
    stream.start_time_offset = 7.0
    try:
        for index, captured_at, expected_start in [(0, 1000.0, 7.0), (1, 1010.0, 17.0)]:
            if index:
                clock.now = captured_at
                stream.update_options(language="fr")
                await wait_until(lambda: len(clock.sockets) == 2)
            await clock.push(stream, captured_at=captured_at)
            assert stream.start_time_offset == pytest.approx(expected_start)
            clock.sockets[index].respond(
                {"type": "transcript", "is_final": True, "text": "hello", "duration": 0.5}
            )
            async with asyncio.timeout(2):
                async for event in stream:
                    if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                        assert event.alternatives[0].start_time == pytest.approx(expected_start)
                        assert event.alternatives[0].end_time == pytest.approx(expected_start + 0.5)
                        break
                else:
                    pytest.fail("stream ended without a final transcript")
    finally:
        await stream.aclose()
        await provider.aclose()


# --- ink-preview, language hints, model selection, detected languages, words, errors ---

_CONNECTED = {"type": "connected", "request_id": "test"}


class _Session:
    """Fake aiohttp session that records each connection URL."""

    def __init__(self, *responses: list[dict]) -> None:
        # one list of server messages per connection; later connections reuse the last
        self._responses = list(responses) or [[_CONNECTED]]
        self.sockets: list[FakeWebSocket] = []
        self.urls: list[str] = []

    def ws_connect(self, url: str, **kwargs) -> FakeWebSocket:
        ws = FakeWebSocket()
        index = min(len(self.sockets), len(self._responses) - 1)
        for message in self._responses[index]:
            if message == "close":
                ws.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, 1008, ""))
            else:
                ws.respond(message)
        self.urls.append(url)
        self.sockets.append(ws)
        return ws

    async def close(self) -> None:
        pass

    def hints(self, index: int = -1) -> list[str]:
        query = parse_qsl(urlsplit(self.urls[index]).query)
        return [value for key, value in query if key == "language_hint"]

    def model(self, index: int = -1) -> str:
        return dict(parse_qsl(urlsplit(self.urls[index]).query))["model"]

    def configs(self, index: int = -1) -> list[dict]:
        sent = [json.loads(m) for m in self.sockets[index].sent if isinstance(m, str)]
        return [m for m in sent if m.get("type") == "config"]


def _stt(**kwargs):
    from livekit.plugins.cartesia import STT

    return STT(api_key="test-key", **kwargs)


def _bare_stream(*, model: str = "ink-preview", language: str | None = None):
    """An auto stream with the state _process_stream_event needs, without a connection."""
    stream = object.__new__(AutoFinalizeRecognizeStream)
    stream._model = model
    stream._language = LanguageCode(language) if language else None
    stream._request_id = "test"
    stream._speaking = False
    stream._speech_duration = 0.0
    stream._current_transcript = ""
    stream._current_words = []
    stream._connected = True
    stream._language_hints = []
    stream._input_ch = SimpleNamespace(start_time_offset=7.0)
    events: list[stt.SpeechEvent] = []
    stream._event_ch = SimpleNamespace(send_nowait=events.append, closed=False)
    return stream, events


def _of_type(events, event_type):
    return [e for e in events if e.type == event_type]


def test_language_hints_are_normalized_to_distinct_base_codes():
    assert normalize_language_hints(["es-AR", "en", "es"], model="ink-preview") == ["es", "en"]
    assert normalize_language_hints([], model="ink-preview") == []
    # a model the plugin does not know gets format and count checks only
    assert normalize_language_hints(["xx"], model="ink-future") == ["xx"]


@pytest.mark.parametrize(
    "hints",
    [
        ["en", "es", "fr", "de", "it", "pt", "ja"],
        ["hr"],  # not an ink-preview language
        "es",  # a string, not a list
    ],
)
def test_invalid_language_hints_raise_before_changing_state(hints):
    with pytest.raises(ValueError):
        _stt(model="ink-preview", language_hint=hints)

    provider = _stt(model="ink-preview", language_hint=["es"])
    with pytest.raises(ValueError):
        provider.update_options(language_hint=hints)
    assert provider._language_hint == ["es"]


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, "ink-2"),
        ({"language": "en"}, "ink-2"),
        ({"language": "es-MX"}, "ink-2"),
        ({"language": "ja"}, "ink-2"),
        ({"language": "multi"}, "ink-2"),
        ({"language": "de"}, "ink-preview"),
        ({"language": "yue"}, "ink-preview"),
        ({"language": "hr"}, "ink-whisper"),
        ({"language_hint": ["es"]}, "ink-preview"),
        ({"language": "es", "language_hint": ["es", "en"]}, "ink-preview"),
        ({"language": "hr", "language_hint": ["en"]}, "ink-preview"),
        ({"language_hint": []}, "ink-2"),
        ({"model": "ink-2", "language": "de"}, "ink-2"),
        ({"model": "ink-whisper", "language": "es"}, "ink-whisper"),
        ({"model": "ink-preview"}, "ink-preview"),
    ],
)
def test_model_selection(kwargs, expected):
    assert _stt(**kwargs).model == expected


def test_language_hint_with_ink_whisper_raises():
    with pytest.raises(ValueError, match="language_hint"):
        _stt(model="ink-whisper", language_hint=["es"])


@pytest.mark.parametrize(
    ("model", "expected"),
    [("ink-preview", "word"), ("ink-whisper", "word"), ("ink-2", False), ("ink-future", False)],
)
def test_word_timestamp_capability(model, expected):
    assert _stt(model=model).capabilities.aligned_transcript == expected


@pytest.mark.parametrize(
    ("model", "hint", "language", "expected"),
    [
        ("ink-preview", None, "es", ["es"]),  # an explicit language doubles as a hint
        ("ink-preview", None, "es-AR", ["es"]),
        ("ink-preview", ["en"], "es", ["en"]),  # explicit hints win
        ("ink-preview", [], "es", []),
        ("ink-preview", None, "hr", []),  # unsupported: no hint
        ("ink-preview", None, "multi", []),
        ("ink-preview", None, None, []),
        ("ink-2", ["es"], "es", []),
        ("ink-2", None, "es", []),
        # pinned and unknown turn models get hints only when given explicitly
        ("ink-future", None, "es", []),
        ("ink-future", ["xx"], "es", ["xx"]),
        ("ink-2-test-snapshot", None, "es", []),
    ],
)
def test_effective_language_hints(model, hint, language, expected):
    code = LanguageCode(language) if language else None
    assert effective_language_hints(model=model, language_hint=hint, language=code) == expected


def test_ink_2_drops_language_hints_with_one_warning(caplog):
    with caplog.at_level(logging.WARNING):
        provider = _stt(model="ink-2", language_hint=["es"])
        provider.update_options(language_hint=["fr"])
        provider.update_options(language="es")
    warnings = [r for r in caplog.records if "does not accept language hints" in r.getMessage()]
    assert len(warnings) == 1
    assert not [r for r in caplog.records if "does not support the configured" in r.getMessage()]
    assert provider._language_hint == ["es"]


def test_unsupported_language_warns_once_on_ink_preview(caplog):
    with caplog.at_level(logging.WARNING):
        _stt(model="ink-preview", language="hr")
    warnings = [r for r in caplog.records if "does not support the configured" in r.getMessage()]
    assert len(warnings) == 1


def _reject(ws) -> None:
    ws.respond({"type": "error", "status_code": 400, "message": "Unsupported language"})


async def _open(provider, session, **stream_kwargs):
    provider._session = session
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=0), **stream_kwargs)
    await wait_until(lambda: stream._connected or stream._task.done())
    return stream


@pytest.mark.no_concurrent
@pytest.mark.parametrize(
    ("kwargs", "model", "hints"),
    [
        ({"model": "ink-preview", "language": "es"}, "ink-preview", ["es"]),
        (
            {"model": "ink-preview", "language": "es", "language_hint": ["en"]},
            "ink-preview",
            ["en"],
        ),
        ({"language_hint": ["es-AR", "en", "es"]}, "ink-preview", ["es", "en"]),
        ({"language": "de"}, "ink-preview", ["de"]),
        ({"model": "ink-2", "language_hint": ["es"]}, "ink-2", []),
        ({"model": "ink-2-test-snapshot", "language": "es"}, "ink-2-test-snapshot", []),
        ({"model": "ink-future", "language": "es"}, "ink-future", []),
        ({"model": "ink-future", "language_hint": ["es"]}, "ink-future", ["es"]),
        ({"language": "es"}, "ink-2", []),
        ({}, "ink-2", []),
    ],
)
async def test_connection_url_carries_model_and_hints(kwargs, model, hints):
    session = _Session()
    provider = _stt(**kwargs)
    stream = await _open(provider, session)
    try:
        assert session.model() == model
        assert session.hints() == hints
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_mid_call_hint_updates_are_sent_in_order_and_last_wins():
    session = _Session()
    provider = _stt(model="ink-preview", language_hint=["es"])
    stream = await _open(provider, session)
    try:
        provider.update_options(language_hint=["hi"])
        await wait_until(lambda: len(session.configs()) == 1)
        provider.update_options(language_hint=[])
        await wait_until(lambda: len(session.configs()) == 2)
        # rapid replacements collapse to the latest value
        provider.update_options(language_hint=["fr"])
        provider.update_options(language_hint=["ja"])
        provider.update_options(language_hint=["ko", "en"])
        await wait_until(lambda: session.configs()[-1]["language_hints"] == ["ko", "en"])
        await asyncio.sleep(0.01)
        sent = [m["language_hints"] for m in session.configs()]
        assert sent[:2] == [["hi"], []]
        assert sent[-1] == ["ko", "en"]
        assert len(session.sockets) == 1  # no reconnect
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_ink_2_sends_no_hint_update():
    session = _Session()
    provider = _stt(model="ink-2")
    stream = await _open(provider, session)
    try:
        provider.update_options(language_hint=["es"])
        stream.update_options(language="es")
        await asyncio.sleep(0.01)
        assert session.configs() == []
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_hints_changed_while_connecting_are_sent_after_connected():
    session = _Session([])  # the server has not sent `connected` yet
    provider = _stt(model="ink-preview", language_hint=["es"])
    provider._session = session
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=0))
    try:
        await wait_until(lambda: len(session.sockets) == 1)
        provider.update_options(language_hint=["fr"])
        await asyncio.sleep(0.01)
        assert session.hints() == ["es"]
        assert session.configs() == []
        session.sockets[0].respond(_CONNECTED)
        await wait_until(lambda: len(session.configs()) == 1)
        assert session.configs()[0]["language_hints"] == ["fr"]
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_rejected_connection_raises_without_retrying():
    rejection = {
        "type": "error",
        "status_code": 400,
        "message": "Language hints not supported",
        "request_id": "test",
    }
    session = _Session([rejection, "close"])
    provider = _stt(model="ink-preview", http_session=session)
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=3, retry_interval=0))
    try:
        with pytest.raises(APIStatusError) as raised:
            async with asyncio.timeout(2):
                async for _ in stream:
                    pass
        assert raised.value.status_code == 400
        assert raised.value.retryable is False
        assert len(session.sockets) == 1
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_server_error_before_connected_is_retried():
    failure = {"type": "error", "status_code": 500, "message": "internal", "request_id": "x"}
    session = _Session([failure, "close"], [_CONNECTED])
    provider = _stt(model="ink-preview", http_session=session)
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=1, retry_interval=0))
    try:
        await wait_until(lambda: len(session.sockets) == 2 and stream._connected)
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_rejected_update_keeps_the_session_and_reconnect_sends_the_requested_hints(caplog):
    session = _Session()
    provider = _stt(model="ink-preview", language_hint=["es"])
    provider._session = session
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=1, retry_interval=0))
    try:
        await wait_until(lambda: stream._connected)
        stream.update_options(language_hint=["fr"])
        await wait_until(lambda: len(session.configs()) == 1)
        ws = session.sockets[0]
        with caplog.at_level(logging.WARNING):
            _reject(ws)
            ws.respond({"type": "turn.start", "request_id": "test"})
            ws.respond({"type": "turn.end", "transcript": "hola", "request_id": "test"})
            async with asyncio.timeout(2):
                async for event in stream:
                    if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                        assert event.alternatives[0].text == "hola"
                        break
        assert any("rejected a message" in r.getMessage() for r in caplog.records)
        # no acknowledgment means no rollback: the stream keeps what was requested
        assert stream._language_hints == ["fr"]

        ws.respond({"type": "error", "status_code": 500, "message": "internal"})
        await wait_until(lambda: len(session.sockets) == 2 and stream._connected)
        assert session.hints(1) == ["fr"]
    finally:
        await stream.aclose()


@pytest.mark.parametrize(
    ("status", "retryable"),
    [(401, False), (402, False), (408, True), (429, True), (500, True)],
)
def test_errors_after_connected_end_the_session(status, retryable):
    stream, _ = _bare_stream()
    with pytest.raises(APIStatusError) as raised:
        stream._process_stream_event({"type": "error", "status_code": status, "message": "x"})
    assert raised.value.status_code == status
    assert raised.value.retryable is retryable


def test_config_error_after_connected_keeps_the_session(caplog):
    stream, events = _bare_stream()
    with caplog.at_level(logging.WARNING):
        stream._process_stream_event({"type": "error", "status_code": 400, "message": "x"})
    assert events == []
    assert any("rejected a message" in r.getMessage() for r in caplog.records)


def test_each_event_is_labelled_with_its_own_detected_languages():
    stream, events = _bare_stream()
    stream._process_stream_event({"type": "turn.start", "request_id": "test"})
    stream._process_stream_event({"type": "turn.update", "transcript": "ok", "request_id": "t"})
    stream._process_stream_event(
        {
            "type": "turn.eager_end",
            "transcript": "ok",
            "languages": [{"language": "es", "confidence": 0.6}, {"language": "en"}],
            "request_id": "test",
        }
    )
    stream._process_stream_event(
        {
            "type": "turn.end",
            "transcript": "ok",
            "languages": [{"language": "en", "confidence": 0.7}],
            "request_id": "test",
        }
    )
    interim = _of_type(events, stt.SpeechEventType.INTERIM_TRANSCRIPT)[0].alternatives[0]
    preflight = _of_type(events, stt.SpeechEventType.PREFLIGHT_TRANSCRIPT)[0].alternatives[0]
    final = _of_type(events, stt.SpeechEventType.FINAL_TRANSCRIPT)[0].alternatives[0]
    assert interim.language == "multi"
    assert interim.source_languages is None
    assert preflight.language == "es"
    assert preflight.source_languages == ["es", "en"]
    assert final.language == "en"
    assert final.source_languages == ["en"]


@pytest.mark.parametrize(
    ("model", "language", "expected"),
    [
        ("ink-preview", None, "multi"),
        ("ink-preview", "es", "es"),
        ("ink-2", None, "en"),
        ("ink-2-test-snapshot", None, "en"),
        ("ink-future", None, "en"),
        ("ink-future", "de", "de"),
    ],
)
def test_transcripts_without_detection_use_the_fallback_language(model, language, expected):
    stream, events = _bare_stream(model=model, language=language)
    stream._process_stream_event({"type": "turn.start", "request_id": "test"})
    stream._process_stream_event({"type": "turn.end", "transcript": "hola", "request_id": "t"})
    final = _of_type(events, stt.SpeechEventType.FINAL_TRANSCRIPT)[0].alternatives[0]
    assert final.language == expected


def test_words_use_the_stream_offset_once():
    stream, events = _bare_stream()
    words = [
        {"word": "hola", "start": 0.5, "end": 0.9},
        {"word": "", "start": 1.0, "end": 1.0},  # zero-length pieces are kept
        {"word": "amigo", "start": 1.0, "end": 1.4},
    ]
    stream._process_stream_event({"type": "turn.start", "request_id": "test"})
    stream._process_stream_event(
        {"type": "turn.update", "transcript": "hola amigo", "words": words, "request_id": "t"}
    )
    stream._process_stream_event(
        {"type": "turn.end", "transcript": "hola amigo", "words": words, "request_id": "t"}
    )
    final = _of_type(events, stt.SpeechEventType.FINAL_TRANSCRIPT)[0].alternatives[0]
    assert [str(w) for w in final.words] == ["hola", "", "amigo"]
    assert [w.start_time for w in final.words] == pytest.approx([7.5, 8.0, 8.0])
    assert [w.end_time for w in final.words] == pytest.approx([7.9, 8.0, 8.4])
    assert all(w.start_time_offset == 7.0 for w in final.words)
    assert final.start_time == pytest.approx(7.5)
    assert final.end_time == pytest.approx(8.4)
    end = events[-1]
    assert end.type == stt.SpeechEventType.END_OF_SPEECH
    assert end.alternatives[0].end_time == pytest.approx(8.4)


def test_missing_words_are_an_empty_list():
    stream, events = _bare_stream(model="ink-2")
    stream._process_stream_event({"type": "turn.start", "request_id": "test"})
    stream._process_stream_event({"type": "turn.end", "transcript": "hi", "request_id": "t"})
    final = _of_type(events, stt.SpeechEventType.FINAL_TRANSCRIPT)[0].alternatives[0]
    assert final.words is None
    assert events[-1].alternatives == []


@pytest.mark.parametrize("model", ["ink-preview", "ink-2"])
def test_empty_turn_never_locks_the_session_language(model):
    stream, events = _bare_stream(model=model)
    for transcript, language in [("", "en"), ("Sí.", "es")]:
        stream._process_stream_event({"type": "turn.start", "request_id": "test"})
        stream._process_stream_event(
            {
                "type": "turn.end",
                "transcript": transcript,
                "languages": [{"language": language}] if model == "ink-preview" else [],
                "request_id": "test",
            }
        )
    finals = [e.alternatives[0] for e in _of_type(events, stt.SpeechEventType.FINAL_TRANSCRIPT)]
    assert finals[0].text == ""
    assert finals[0].language == "multi"

    # replay LiveKit's caller-language tracker over the finals
    tracker = SimpleNamespace(_last_language=None)
    for final in finals:
        AudioRecognition._update_last_language(tracker, final.language, final.text)
    assert tracker._last_language == ("es" if model == "ink-preview" else "en")


def _final_and_preflight_labels(events):
    preflights = _of_type(events, stt.SpeechEventType.PREFLIGHT_TRANSCRIPT)
    finals = _of_type(events, stt.SpeechEventType.FINAL_TRANSCRIPT)
    return (
        [e.alternatives[0].language for e in preflights],
        [e.alternatives[0].language for e in finals],
    )


def test_detected_language_outside_the_hints_is_kept():
    stream, events = _bare_stream(language="ja")
    stream._language_hints = ["ja"]
    stream._process_stream_event({"type": "turn.start", "request_id": "test"})
    stream._process_stream_event(
        {
            "type": "turn.end",
            "transcript": "I would like to check my order.",
            "languages": [{"language": "en"}],
            "request_id": "test",
        }
    )
    final = _of_type(events, stt.SpeechEventType.FINAL_TRANSCRIPT)[0].alternatives[0]
    assert final.language == "en"
    assert final.source_languages == ["en"]


def test_labels_follow_a_language_switch():
    stream, events = _bare_stream()
    stream._language_hints = ["es", "en"]
    for transcript, language in [
        ("Hola, quiero pagar mi factura.", "es"),
        ("Actually, can we switch to English?", "en"),
    ]:
        stream._process_stream_event({"type": "turn.start", "request_id": "test"})
        stream._process_stream_event(
            {
                "type": "turn.end",
                "transcript": transcript,
                "languages": [{"language": language}],
                "request_id": "test",
            }
        )
    assert _final_and_preflight_labels(events)[1] == ["es", "en"]


def test_short_preflight_and_final_are_labelled_independently():
    stream, events = _bare_stream()
    stream._process_stream_event({"type": "turn.start", "request_id": "test"})
    stream._process_stream_event(
        {
            "type": "turn.eager_end",
            "transcript": "Sí.",
            "languages": [{"language": "en"}, {"language": "es"}],
            "request_id": "test",
        }
    )
    stream._process_stream_event(
        {
            "type": "turn.end",
            "transcript": "Sí.",
            "languages": [{"language": "es"}, {"language": "en"}],
            "request_id": "test",
        }
    )
    assert _final_and_preflight_labels(events) == (["en"], ["es"])


@pytest.mark.no_concurrent
@pytest.mark.parametrize("hints", [["fr"], []])
async def test_identical_hints_can_be_resent_after_a_rejection(hints):
    session = _Session()
    provider = _stt(model="test-turn-model", language_hint=["es"])
    stream = await _open(provider, session)
    try:
        provider.update_options(language_hint=hints)
        await wait_until(lambda: len(session.configs()) == 1)
        _reject(session.sockets[0])
        await asyncio.sleep(0.01)
        provider.update_options(language_hint=hints)
        await wait_until(lambda: len(session.configs()) == 2)
        assert [m["language_hints"] for m in session.configs()] == [hints, hints]
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_identical_hints_can_be_resent_after_a_failed_write():
    session = _Session()
    provider = _stt(model="ink-preview", language_hint=["es"])
    stream = await _open(provider, session)
    ws = session.sockets[0]
    send_str = ws.send_str
    failures = []

    async def fail_once(data: str) -> None:
        if not failures:
            failures.append(data)
            raise ConnectionResetError("write failed")
        await send_str(data)

    ws.send_str = fail_once
    try:
        stream.update_options(language_hint=["fr"])
        await wait_until(lambda: len(failures) == 1)
        stream.update_options(language_hint=["fr"])
        await wait_until(lambda: len(session.configs()) == 1)
        assert session.configs()[0]["language_hints"] == ["fr"]
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_clear_right_after_an_update_is_sent_without_delay():
    session = _Session()
    provider = _stt(model="ink-preview", language_hint=["es"])
    stream = await _open(provider, session)
    try:
        provider.update_options(language_hint=["fr"])
        await wait_until(lambda: len(session.configs()) == 1)
        started = time.monotonic()
        provider.update_options(language_hint=[])
        await wait_until(lambda: len(session.configs()) == 2)
        assert time.monotonic() - started < 0.1
        assert session.configs()[-1]["language_hints"] == []
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_a_400_never_changes_the_requested_hints(caplog):
    session = _Session()
    provider = _stt(model="ink-preview", language_hint=["es"])
    provider._session = session
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=1, retry_interval=0))
    other = None
    try:
        await wait_until(lambda: stream._connected)
        ws = session.sockets[0]
        provider.update_options(language_hint=["hi"])
        await wait_until(lambda: len(session.configs()) == 1)
        with caplog.at_level(logging.WARNING):
            ws.respond({"type": "error", "status_code": 400, "title": "Invalid client message"})
            await wait_until(
                lambda: any("rejected a message" in r.getMessage() for r in caplog.records)
            )
        assert stream._language_hints == ["hi"]
        assert provider._language_hint == ["hi"]

        ws.respond({"type": "error", "status_code": 500, "message": "internal"})
        await wait_until(lambda: len(session.sockets) == 2 and stream._connected)
        assert session.hints(1) == ["hi"]
        other = provider.stream()
        await wait_until(lambda: other._connected)
        assert session.hints(2) == ["hi"]
    finally:
        if other is not None:
            await other.aclose()
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_stream_update_does_not_change_the_stt_defaults():
    session = _Session()
    provider = _stt(model="ink-preview", language_hint=["es"])
    provider._session = session
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=1, retry_interval=0))
    other = None
    try:
        await wait_until(lambda: stream._connected)
        stream.update_options(language_hint=["hi"])
        await wait_until(lambda: len(session.configs(0)) == 1)
        assert provider._language_hint == ["es"]
        other = provider.stream()
        await wait_until(lambda: other._connected)
        assert session.hints(1) == ["es"]

        # the stream reconnects with its own latest hints
        session.sockets[0].respond({"type": "error", "status_code": 500, "message": "internal"})
        await wait_until(lambda: len(session.sockets) == 3 and stream._connected)
        assert session.hints(2) == ["hi"]
    finally:
        if other is not None:
            await other.aclose()
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_stt_update_applies_to_every_open_stream():
    session = _Session()
    provider = _stt(model="ink-preview", language_hint=["es"])
    stream = await _open(provider, session)
    try:
        stream.update_options(language_hint=["hi"])
        await wait_until(lambda: len(session.configs()) == 1)
        provider.update_options(language_hint=["fr"])
        await wait_until(lambda: len(session.configs()) == 2)
        assert session.configs()[-1]["language_hints"] == ["fr"]
        assert stream._language_hints == ["fr"]
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_rejected_reconnect_raises_without_retrying():
    setup_rejection = {
        "type": "error",
        "status_code": 400,
        "message": "Language is not supported by this model.",
        "request_id": "test",
    }
    session = _Session([_CONNECTED], [setup_rejection, "close"])
    provider = _stt(model="test-turn-model", http_session=session)
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=3, retry_interval=0))
    try:
        await wait_until(lambda: stream._connected)
        stream.update_options(language_hint=["fr"])
        await wait_until(lambda: len(session.configs()) == 1)
        session.sockets[0].respond({"type": "error", "status_code": 500, "message": "internal"})
        with pytest.raises(APIStatusError) as raised:
            async with asyncio.timeout(2):
                async for _ in stream:
                    pass
        assert session.hints(1) == ["fr"]
        assert raised.value.status_code == 400
        assert raised.value.retryable is False
        assert len(session.sockets) == 2
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_invalid_ink_preview_hints_fail_before_changing_state():
    session = _Session()
    provider = _stt(model="ink-preview", language_hint=["es"])
    stream = await _open(provider, session)
    try:
        with pytest.raises(ValueError):
            stream.update_options(language_hint=["hr"])
        with pytest.raises(ValueError):
            provider.update_options(language_hint=["es", "hr"])
        await asyncio.sleep(0.01)
        assert stream._language_hints == ["es"]
        assert provider._language_hint == ["es"]
        assert session.configs() == []
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
@pytest.mark.parametrize("model", ["ink-2", "ink-2-test-snapshot", "ink-future"])
async def test_language_updates_send_no_hint_outside_ink_preview(model):
    session = _Session()
    provider = _stt(model=model, language="es")
    stream = await _open(provider, session)
    try:
        provider.update_options(language="fr")
        stream.update_options(language="ja")
        await asyncio.sleep(0.01)
        assert session.hints() == []
        assert session.configs() == []
    finally:
        await stream.aclose()


@pytest.mark.parametrize(
    ("model", "language", "detected", "expected"),
    [
        ("ink-preview", "es", [{"language": "fr"}], "fr"),  # detection wins
        ("ink-preview", "es", [], "es"),  # then the configured language
        ("ink-preview", None, [], "multi"),  # then the model's fallback
        ("ink-future", None, [], "en"),
    ],
)
def test_language_label_precedence(model, language, detected, expected):
    stream, events = _bare_stream(model=model, language=language)
    stream._process_stream_event({"type": "turn.start", "request_id": "test"})
    stream._process_stream_event(
        {"type": "turn.end", "transcript": "bonjour", "languages": detected, "request_id": "t"}
    )
    final = _of_type(events, stt.SpeechEventType.FINAL_TRANSCRIPT)[0].alternatives[0]
    assert final.language == expected


class _BlockedWrites:
    """Makes a fake socket's text writes wait until released."""

    def __init__(self, ws) -> None:
        self.ws = ws
        self.original = ws.send_str
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.stopped = asyncio.Event()
        self.blocked: list[str] = []
        ws.send_str = self.send_str

    async def send_str(self, data: str) -> None:
        if self.release.is_set():
            await self.original(data)
            return
        self.blocked.append(data)
        self.started.set()
        try:
            await self.release.wait()
            await self.original(data)
        finally:
            self.stopped.set()


@pytest.mark.no_concurrent
@pytest.mark.parametrize("latest", [["fr"], []])
async def test_update_during_an_in_progress_write_is_not_lost(latest):
    session = _Session()
    provider = _stt(model="ink-preview", language_hint=["de"])
    stream = await _open(provider, session)
    blocked = _BlockedWrites(session.sockets[0])
    try:
        stream.update_options(language_hint=["es"])
        await asyncio.wait_for(blocked.started.wait(), 2)
        stream.update_options(language_hint=latest)
        await asyncio.sleep(0.01)
        blocked.release.set()
        await wait_until(lambda: len(session.configs()) == 2)
        assert [m["language_hints"] for m in session.configs()] == [["es"], latest]
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_stalled_write_on_an_old_connection_does_not_block_the_new_one():
    session = _Session()
    provider = _stt(model="ink-preview", language_hint=["es"], http_session=session)
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=1, retry_interval=0))
    try:
        await wait_until(lambda: stream._connected)
        blocked = _BlockedWrites(session.sockets[0])
        stream.update_options(language_hint=["fr"])
        await asyncio.wait_for(blocked.started.wait(), 2)
        session.sockets[0].respond({"type": "error", "status_code": 500, "message": "internal"})
        await wait_until(lambda: len(session.sockets) == 2 and stream._connected)
        assert session.hints(1) == ["fr"]
        # the old connection's sender was cancelled at teardown
        assert blocked.stopped.is_set()
        stream.update_options(language_hint=[])
        await wait_until(lambda: len(session.configs(1)) == 1)
        assert session.configs(1)[0]["language_hints"] == []
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_closing_the_stream_stops_an_in_progress_write():
    session = _Session()
    provider = _stt(model="ink-preview", language_hint=["es"])
    stream = await _open(provider, session)
    blocked = _BlockedWrites(session.sockets[0])
    stream.update_options(language_hint=["fr"])
    await asyncio.wait_for(blocked.started.wait(), 2)
    stream.update_options(language_hint=[])
    async with asyncio.timeout(2):
        await stream.aclose()
    assert blocked.stopped.is_set()
