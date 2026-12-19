"""Smoke tests for the AirCaps AI STT plugin against a fake AirCaps server: no network."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from typing import Any, cast

import aiohttp
import pytest

from livekit import rtc
from livekit.agents import APIConnectOptions, APIStatusError, stt
from livekit.plugins import aircaps

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

_OPTIONS = APIConnectOptions(max_retry=1, retry_interval=0.0, timeout=5.0)
_WS_URL = "wss://rt.example.test/v1/realtime"


class _FakeServer:
    """One AirCaps session: answers control messages like the real service."""

    def __init__(self, *, answer_finalize: bool = True) -> None:
        self.answer_finalize = answer_finalize  # False: the test sends the finals
        self.text = ""
        self.incoming: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
        self.messages: list[dict[str, Any]] = []
        self.audio = bytearray()
        self.ready = False
        self.closed = False
        self.close_code: int | None = None

    def queue(self, message: dict[str, Any]) -> None:
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(message), ""))

    def transcript(self, text: str, *, is_final: bool = False, **extra: Any) -> None:
        self.text = text
        self.queue({"type": "transcript", "text": text, "is_final": is_final, **extra})

    def end(self, code: int = 1000) -> None:
        """The server closes the connection."""
        self.close_code = code
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, code, ""))

    def sent(self, kind: str) -> list[dict[str, Any]]:
        return [m for m in self.messages if m["type"] == kind]

    # aiohttp.ClientWebSocketResponse
    async def send_str(self, data: str) -> None:
        message = json.loads(data)
        self.messages.append(message)
        kind = message["type"]
        if kind == "start":
            self.ready = True
            self.queue({"type": "ready"})
        elif kind == "finalize" and self.answer_finalize:
            self.transcript(self.text, is_final=True)
        elif kind == "finish":
            self.transcript(self.text, is_final=True)
            self.queue({"type": "finished"})
            self.end()
        elif kind == "ping":
            self.queue({"type": "pong"})

    async def send_bytes(self, data: bytes) -> None:
        assert self.ready, "audio sent before ready"
        self.audio += data

    async def receive(self) -> aiohttp.WSMessage:
        return await self.incoming.get()

    async def ping(self, data: bytes = b"") -> None:
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.PONG, data, ""))

    async def pong(self, data: bytes = b"") -> None:
        pass

    async def close(self, **kwargs: Any) -> bool:
        self.closed = True
        return True


class _Response:
    def __init__(self, status: int, body: Any) -> None:
        self.status = status
        self._body = body

    async def text(self) -> str:
        return json.dumps(self._body)

    async def __aenter__(self) -> _Response:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


class _FakeHttp:
    """The AirCaps API: each address lookup hands out the next session."""

    def __init__(
        self, *sessions: _FakeServer, lookup_status: int = 200, connect_delay: float = 0.0
    ) -> None:
        self.sessions = deque(sessions)
        self.lookup_status = lookup_status
        self.connect_delay = connect_delay
        self.lookups: list[dict[str, Any]] = []
        self.connects: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, **kwargs: Any) -> _Response:
        self.lookups.append({"url": url, **kwargs})
        if self.lookup_status != 200:
            return _Response(
                self.lookup_status, {"error": {"code": "unauthorized", "message": "x"}}
            )
        return _Response(200, {"websocket_url": _WS_URL, "model": "aircaps-live-1"})

    async def ws_connect(self, url: str, **kwargs: Any) -> _FakeServer:
        self.connects.append((url, kwargs))
        await asyncio.sleep(self.connect_delay)
        return self.sessions.popleft()


def _stt(http: _FakeHttp, **kwargs: Any) -> aircaps.STT:
    return aircaps.STT(api_key="test-key", http_session=cast(aiohttp.ClientSession, http), **kwargs)


def _audio(seconds: float) -> rtc.AudioFrame:
    samples = int(16000 * seconds)
    return rtc.AudioFrame(
        data=b"\x01\x00" * samples, sample_rate=16000, num_channels=1, samples_per_channel=samples
    )


async def _wait_for(predicate: Any, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        assert loop.time() < deadline, "timed out"
        await asyncio.sleep(0.01)


async def _events(stream: aircaps.SpeechStream) -> list[stt.SpeechEvent]:
    return [event async for event in stream]


def _summary(events: list[stt.SpeechEvent]) -> list[tuple[str, str]]:
    return [
        (event.type.value, event.alternatives[0].text if event.alternatives else "")
        for event in events
        if event.type != stt.SpeechEventType.RECOGNITION_USAGE
    ]


START, END = ("start_of_speech", ""), ("end_of_speech", "")
_START_MESSAGE = {
    "type": "start",
    "model": "aircaps-live-1",
    "encoding": "pcm_s16le",
    "sample_rate": 16000,
    "channels": 1,
    "language": "en",
}


def test_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AIRCAPS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="AIRCAPS_API_KEY"):
        aircaps.STT()

    monkeypatch.setenv("AIRCAPS_API_KEY", "env-key")
    provider = aircaps.STT()
    assert provider.model == "aircaps-live-1"
    assert provider.provider == "AirCaps AI"
    assert provider.capabilities == stt.STTCapabilities(
        streaming=True,
        interim_results=True,
        offline_recognize=False,
        manual_flush=True,
        keyterms=True,
    )


async def test_flush_ends_the_turn() -> None:
    server = _FakeServer()
    http = _FakeHttp(server)
    stream = _stt(http).stream(conn_options=_OPTIONS)
    stream.push_frame(_audio(0.2))
    await _wait_for(lambda: server.audio)
    server.transcript("Hi there")
    stream.flush()
    await _wait_for(lambda: server.sent("finalize"))
    stream.end_input()
    events = await _events(stream)

    # the address is looked up with the key, and the socket opened with the same key
    assert http.lookups[0]["url"] == "https://api.aircaps.com/v1/realtime/endpoint"
    assert http.lookups[0]["params"] == {"model": "aircaps-live-1", "language": "en"}
    headers = http.lookups[0]["headers"]
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["X-AirCaps-Client"] == "livekit"
    assert headers["X-AirCaps-Client-Version"] == aircaps.__version__
    assert http.connects[0][0] == _WS_URL
    assert http.connects[0][1]["headers"] == headers

    assert server.sent("start") == [_START_MESSAGE]
    assert len(server.audio) == 6400  # 0.2 s of 16 kHz 16-bit audio
    assert _summary(events)[:4] == [
        START,
        ("interim_transcript", "Hi there"),
        ("final_transcript", "Hi there"),
        END,
    ]
    usage = [e for e in events if e.type == stt.SpeechEventType.RECOGNITION_USAGE]
    assert sum(e.recognition_usage.audio_duration for e in usage) == pytest.approx(0.2)


async def test_model_ends_the_turn() -> None:
    server = _FakeServer()
    stream = _stt(_FakeHttp(server), end_of_turn=True, end_of_turn_mode="min_latency").stream(
        conn_options=_OPTIONS
    )
    stream.push_frame(_audio(0.2))
    await _wait_for(lambda: server.audio)
    server.transcript("I need a taxi")
    await asyncio.sleep(1.5)  # the plugin never ends a turn on its own
    assert not server.sent("finalize")
    server.transcript("I need a taxi.", is_final=True, end_of_turn=True, reason="model")
    stream.end_input()
    events = await _events(stream)

    assert server.sent("start") == [
        {**_START_MESSAGE, "end_of_turn": True, "end_of_turn_mode": "min_latency"}
    ]
    assert _summary(events)[:4] == [
        START,
        ("interim_transcript", "I need a taxi"),
        ("final_transcript", "I need a taxi."),
        END,
    ]


async def test_reconnects_when_the_session_drops() -> None:
    first, second = _FakeServer(), _FakeServer()
    http = _FakeHttp(first, second)
    stream = _stt(http).stream(conn_options=_OPTIONS)
    stream.push_frame(_audio(0.2))
    await _wait_for(lambda: first.audio)
    first.transcript("Can you")
    first.end(1011)
    await _wait_for(lambda: second.ready)
    stream.push_frame(_audio(0.2))
    await _wait_for(lambda: second.audio)
    second.transcript("hear me")
    stream.end_input()
    events = await _events(stream)

    assert len(http.lookups) == 2  # the address is looked up again for the new session
    assert _summary(events)[:8] == [
        START,
        ("interim_transcript", "Can you"),
        ("final_transcript", "Can you"),  # the turn cut short ends with its text so far
        END,
        START,
        ("interim_transcript", "hear me"),
        ("final_transcript", "hear me"),
        END,
    ]


async def test_refused_key_is_not_retried() -> None:
    http = _FakeHttp(_FakeServer(), lookup_status=401)
    stream = _stt(http).stream(conn_options=_OPTIONS)
    stream.end_input()
    with pytest.raises(APIStatusError) as error:
        await _events(stream)
    assert error.value.status_code == 401
    assert error.value.retryable is False
    assert len(http.lookups) == 1
    assert "test-key" not in str(error.value)


async def test_closing_the_provider_closes_its_open_streams() -> None:
    server = _FakeServer()
    provider = _stt(_FakeHttp(server))
    stream = provider.stream(conn_options=_OPTIONS)
    await _wait_for(lambda: server.ready)
    await provider.aclose()
    assert server.closed
    assert stream._task.done()


async def test_language_keyterms_and_formatting_reach_the_lookup_and_start() -> None:
    server = _FakeServer()
    http = _FakeHttp(server)
    provider = _stt(
        http,
        language="es-MX",
        keyterms=[" tostadas ", "tostadas", "café  con leche"],
        background_suppression=False,
    )
    stream = provider.stream(conn_options=_OPTIONS)
    stream.push_frame(_audio(0.2))
    await _wait_for(lambda: server.audio)
    server.transcript("Hola.", is_final=True)
    stream.end_input()
    events = await _events(stream)

    # the lookup and the session name the same language: it picks the engine
    assert http.lookups[0]["params"] == {"model": "aircaps-live-1", "language": "es"}
    assert server.sent("start") == [
        {
            **_START_MESSAGE,
            "language": "es",
            "keyterms": ["tostadas", "café con leche"],
            "background_suppression": False,
        }
    ]
    finals = [e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert finals[0].alternatives[0].language == "es"


async def test_detected_language_comes_from_each_final() -> None:
    server = _FakeServer()
    http = _FakeHttp(server)
    stream = _stt(http, language="auto").stream(conn_options=_OPTIONS)
    stream.push_frame(_audio(0.2))
    await _wait_for(lambda: server.audio)
    # sub-word pieces, punctuation labelled neutral: the labels are counted, not the text
    labels = [
        ["Hola", "es", 1.0],
        [",", "neutral", 0.5],
        [" quis", "es", 1.0],
        [" coffee", "en", 0.9],
    ]
    server.transcript("Hola, quisiera coffee", is_final=True, token_languages=labels)
    stream.end_input()
    events = await _events(stream)

    assert http.lookups[0]["params"]["language"] == "auto"
    assert server.sent("start")[0]["language"] == "auto"
    final = next(e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT)
    assert final.alternatives[0].language == "es"
    assert final.alternatives[0].source_languages == ["es", "en"]


async def test_a_keyterm_change_opens_a_new_session_after_the_turn() -> None:
    first, second = _FakeServer(), _FakeServer()
    provider = _stt(_FakeHttp(first, second), keyterms=["Zephyr Kart"])
    stream = provider.stream(conn_options=_OPTIONS)
    stream.push_frame(_audio(0.2))
    await _wait_for(lambda: first.audio)
    first.transcript("Book a")
    await _wait_for(lambda: stream._in_turn)
    # the framework's keyterms (session config, detection): merged with the user's, and the
    # open turn is not cut
    provider._update_session_keyterms(["window seat"])
    await asyncio.sleep(0.2)
    assert not second.ready
    stream.flush()
    await _wait_for(lambda: second.ready)
    assert second.sent("start")[0]["keyterms"] == ["Zephyr Kart", "window seat"]
    stream.end_input()
    events = await _events(stream)
    assert ("final_transcript", "Book a") in _summary(events)


@pytest.mark.parametrize("value", [False, None])
async def test_suppression_change_starts_a_new_session(value: bool | None) -> None:
    first, second = _FakeServer(), _FakeServer()
    provider = _stt(_FakeHttp(first, second), background_suppression=True)
    stream = provider.stream(conn_options=_OPTIONS)
    await _wait_for(lambda: first.ready)
    assert first.sent("start") == [{**_START_MESSAGE, "background_suppression": True}]
    provider.update_options(background_suppression=value)
    await _wait_for(lambda: second.ready)
    expected = dict(_START_MESSAGE)
    if value is not None:
        expected["background_suppression"] = value
    assert second.sent("start") == [expected]
    await stream.aclose()
    await provider.aclose()


async def test_a_new_session_keeps_what_the_old_one_heard() -> None:
    first, second = _FakeServer(), _FakeServer()
    http = _FakeHttp(first, second)
    provider = _stt(http)
    stream = provider.stream(conn_options=_OPTIONS)
    stream.push_frame(_audio(0.2))
    await _wait_for(lambda: first.audio)
    first.text = "My code"  # heard, before any transcript was sent
    provider.update_options(language="es")
    await _wait_for(lambda: second.ready)
    stream.push_frame(_audio(0.2))
    await _wait_for(lambda: second.audio)
    second.transcript("es 1234", is_final=True)
    stream.end_input()
    events = await _events(stream)

    # the old session transcribed what it heard and closed, then the new one opened in Spanish
    assert first.sent("finalize") and first.closed
    assert [lookup["params"]["language"] for lookup in http.lookups] == ["en", "es"]
    assert second.sent("start")[0]["language"] == "es"
    finals = [
        (e.alternatives[0].text, e.alternatives[0].language)
        for e in events
        if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT and e.alternatives[0].text
    ]
    assert finals == [("My code", "en"), ("es 1234", "es")]


async def test_a_switch_waits_for_every_final_it_asked_for() -> None:
    first, second = _FakeServer(answer_finalize=False), _FakeServer()
    provider = _stt(_FakeHttp(first, second))
    stream = provider.stream(conn_options=_OPTIONS)
    stream.push_frame(_audio(0.2))
    stream.flush()
    stream.push_frame(_audio(0.2))  # the next words, sent before the flush is answered
    await _wait_for(lambda: len(first.audio) == 12800)
    provider.update_options(language="es")
    await _wait_for(lambda: len(first.sent("finalize")) == 2)
    first.transcript("My code", is_final=True)  # the flush's final
    await asyncio.sleep(0.2)
    assert not second.ready  # the switch's own final is still due
    first.transcript("My code is 1234", is_final=True)
    await _wait_for(lambda: second.ready)
    stream.end_input()
    events = await _events(stream)
    finals = [
        e.alternatives[0].text
        for e in events
        if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT and e.alternatives[0].text
    ]
    assert finals == ["My code", "is 1234"]


async def test_audio_during_a_switch_reaches_the_new_session() -> None:
    # the old session answers after 0.6 s and the new one connects in 0.8 s: the audio that
    # queued meanwhile (1.4 s) all goes to the new session
    first, second = _FakeServer(answer_finalize=False), _FakeServer()
    provider = _stt(_FakeHttp(first, second, connect_delay=0.8))
    stream = provider.stream(conn_options=_OPTIONS)
    await _wait_for(lambda: first.ready)

    async def speak() -> None:
        for _ in range(150):  # 3 s, in real time
            stream.push_frame(_audio(0.02))
            await asyncio.sleep(0.02)

    speaking = asyncio.create_task(speak())
    await asyncio.sleep(0.5)
    provider.update_options(language="es")
    await _wait_for(lambda: first.sent("finalize"))
    await asyncio.sleep(0.6)
    first.transcript("", is_final=True)
    await speaking
    stream.end_input()
    await _events(stream)
    assert second.sent("start")[0]["language"] == "es"
    assert len(first.audio) + len(second.audio) == 150 * 640


async def test_smart_format_is_refused_while_a_stream_is_not_english() -> None:
    provider = _stt(_FakeHttp(_FakeServer()))
    stream = provider.stream(language="es", conn_options=_OPTIONS)
    with pytest.raises(ValueError, match="English only"):
        provider.update_options(smart_format=True)
    assert not provider._opts.smart_format and not stream._opts.smart_format
    await stream.aclose()
    provider.update_options(smart_format=True)  # a closed stream does not hold it back
    await provider.aclose()


@pytest.mark.parametrize(
    "options, problem",
    [
        ({"background_suppression": "false"}, "background_suppression"),
        ({"language": "it"}, "does not transcribe"),
        ({"keyterms": [f"t{i}" for i in range(61)]}, "up to 60"),
        ({"keyterms": ["a\nb"]}, "line break"),
        ({"smart_format": True, "language": "es"}, "English only"),
    ],
)
def test_settings_the_api_would_refuse(options: dict[str, Any], problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        _stt(_FakeHttp(_FakeServer()), **options)
