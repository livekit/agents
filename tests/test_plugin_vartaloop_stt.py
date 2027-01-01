"""Vartaloop STT against a local server that speaks ``WS /v1/stt/stream`` and ``POST /v1/stt``.

The common lifecycle (drain, cancel, retry, liveness, fallback) is covered by tests/stt_harness with
livekit-plugins-vartaloop/tests/stt_protocol.py; these tests are about what is particular to Vartaloop.
"""

from __future__ import annotations

import asyncio
import io
import json
import wave
from collections.abc import AsyncIterator
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import APIConnectOptions, APIStatusError, stt
from livekit.plugins.vartaloop import STT

pytestmark = [pytest.mark.unit, pytest.mark.no_concurrent]

RATE = 24000  # what an AgentSession takes from the room
EventType = stt.SpeechEventType


class Connection:
    def __init__(self, request: web.Request, ws: web.WebSocketResponse) -> None:
        self.query = dict(request.query)
        self.ws = ws
        self.messages: list[dict[str, Any]] = []
        self.audio: list[bytes] = []
        self.closed = asyncio.Event()

    async def say(self, **event: Any) -> None:
        await self.ws.send_json(event)

    async def final(self, text: str, start_ms: float, end_ms: float, **fields: Any) -> None:
        words = text.split()
        step = (end_ms - start_ms) / max(1, len(words))
        await self.say(
            **{
                "type": "final",
                "text": text,
                "spoken": text,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "confidence": 0.9,
                "words": [
                    {
                        "word": word,
                        "start_ms": start_ms + i * step,
                        "end_ms": start_ms + (i + 1) * step,
                        "confidence": 0.9,
                    }
                    for i, word in enumerate(words)
                ],
                "speech_final": True,
                "from_finalize": False,
                **fields,
            }
        )

    def sent(self, kind: str) -> list[dict[str, Any]]:
        return [message for message in self.messages if message["type"] == kind]

    def abort(self) -> None:
        assert self.ws._req is not None and self.ws._req.transport is not None
        self.ws._req.transport.abort()


class Server:
    def __init__(self) -> None:
        self.connections: asyncio.Queue[Connection] = asyncio.Queue()
        self.requests: list[web.Request] = []
        self.bodies: list[bytes] = []
        self.answer = web.json_response({})
        app = web.Application()
        app.router.add_get("/v1/stt/stream", self._stream)
        app.router.add_post("/v1/stt", self._recognize)
        self.http = TestServer(app)

    async def _stream(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        connection = Connection(request, ws)
        self.connections.put_nowait(connection)
        async for message in ws:
            if message.type == aiohttp.WSMsgType.BINARY:
                connection.audio.append(message.data)
            elif message.type == aiohttp.WSMsgType.TEXT:
                connection.messages.append(json.loads(message.data))
                if connection.messages[-1]["type"] == "end":
                    await connection.final("", 0, 0, from_finalize=True)
                    await ws.close()
        connection.closed.set()
        return ws

    async def _recognize(self, request: web.Request) -> web.Response:
        self.requests.append(request)
        self.bodies.append(await request.read())
        return self.answer

    async def connection(self) -> Connection:
        return await asyncio.wait_for(self.connections.get(), 2)


@pytest.fixture
async def server() -> AsyncIterator[Server]:
    server = Server()
    await server.http.start_server()
    yield server
    await server.http.close()


@pytest.fixture
async def http_session() -> AsyncIterator[aiohttp.ClientSession]:
    async with aiohttp.ClientSession() as session:
        yield session


class Client:
    """A stream and the events it has produced."""

    def __init__(self, instance: STT, **conn_options: Any) -> None:
        options = {"max_retry": 2, "retry_interval": 0.0, "timeout": 2.0, **conn_options}
        self.stt = instance
        self.stream = instance.stream(conn_options=APIConnectOptions(**options))
        self.events: list[stt.SpeechEvent] = []
        self.task = asyncio.create_task(self._collect())

    async def _collect(self) -> None:
        async for event in self.stream:
            self.events.append(event)

    def push(self, pcm: bytes, rate: int = RATE) -> None:
        self.stream.push_frame(rtc.AudioFrame(pcm, rate, 1, len(pcm) // 2))

    def of(self, kind: stt.SpeechEventType) -> list[stt.SpeechEvent]:
        return [event for event in self.events if event.type == kind]

    async def wait(self, kind: stt.SpeechEventType, count: int = 1) -> stt.SpeechEvent:
        await until(lambda: len(self.of(kind)) >= count)
        return self.of(kind)[count - 1]


async def until(condition: Any) -> None:
    async def poll() -> None:
        while not condition():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), 3)


@pytest.fixture
async def connect(server: Server, http_session: aiohttp.ClientSession) -> AsyncIterator[Any]:
    clients: list[Client] = []

    def open_client(*, conn_options: dict[str, Any] | None = None, **options: Any) -> Client:
        instance = STT(
            api_key="test-key",
            base_url=str(server.http.make_url("/")),
            http_session=http_session,
            **options,
        )
        clients.append(Client(instance, **(conn_options or {})))
        return clients[-1]

    yield open_client
    for client in clients:
        await client.stream.aclose()
        await asyncio.gather(client.task, return_exceptions=True)


def pcm(start_ms: int, duration_ms: int, rate: int = RATE) -> bytes:
    """Audio that tells where it belongs: the value of a sample is its millisecond."""
    return b"".join(
        (start_ms + ms).to_bytes(2, "little") * (rate // 1000) for ms in range(duration_ms)
    )


def milliseconds(audio: list[bytes], rate: int = RATE) -> list[int]:
    data = b"".join(audio)
    step = rate // 1000 * 2
    return [int.from_bytes(data[i : i + 2], "little") for i in range(0, len(data), step)]


# --- what goes out ---------------------------------------------------------------------------


@pytest.mark.parametrize(("rate", "frame_ms"), [(24000, 50), (48000, 10), (8000, 20)])
async def test_audio_is_sent_as_it_comes(
    server: Server, connect: Any, rate: int, frame_ms: int
) -> None:
    """No resampling and no regrouping: both would hold back the newest audio."""
    client = connect()
    peer = await server.connection()
    frames = [pcm(i * frame_ms, frame_ms, rate) for i in range(3)]
    for i, frame in enumerate(frames):
        client.push(frame, rate)
        await until(lambda i=i: len(peer.audio) == i + 1)  # each one by itself, at once
    assert peer.audio == frames
    assert peer.messages == [{"type": "start", "format": f"audio/l16;rate={rate}"}]


async def test_settings_are_in_the_query(server: Server, connect: Any) -> None:
    connect()
    assert (await server.connection()).query == {"language": "hi", "endpointing": "160"}
    connect(language="auto", script="roman", endpointing_ms=0, expect="digits", verbatim=True)
    assert (await server.connection()).query == {
        "language": "auto",
        "script": "roman",
        "expect": "digits",
        "verbatim": "true",
    }


def test_a_language_may_carry_a_region() -> None:
    assert STT(api_key="k", language="hi-IN")._opts.language == "hi"
    assert STT(api_key="k", language="en-US")._opts.language == "en"
    assert STT(api_key="k", language="multi")._opts.language == "auto"


def test_an_unknown_language_is_sent_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    """So that a language the API gains works at once; until then its transcripts may be empty."""
    STT(api_key="k", language="hi-IN")
    assert not caplog.records
    assert STT(api_key="k", language="ta")._opts.language == "ta"
    assert "language 'ta' is not one of hi, en, auto" in caplog.text


@pytest.mark.parametrize(
    "options", [{"script": "latin"}, {"expect": "phone"}, {"endpointing_ms": -1}]
)
def test_wrong_options_are_refused(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        STT(api_key="k", **options)
    with pytest.raises(ValueError):
        STT(api_key="k").update_options(**options)


def test_the_api_key_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VARTALOOP_STT_API_KEY", raising=False)
    monkeypatch.delenv("VARTALOOP_API_KEY", raising=False)
    with pytest.raises(ValueError, match="VARTALOOP_STT_API_KEY or VARTALOOP_API_KEY"):
        STT()
    monkeypatch.setenv("VARTALOOP_API_KEY", "account")
    assert STT()._opts.api_key == "account"
    monkeypatch.setenv("VARTALOOP_STT_API_KEY", "speech-to-text")
    assert STT()._opts.api_key == "speech-to-text"
    assert STT(api_key="given")._opts.api_key == "given"


# --- what comes back -------------------------------------------------------------------------


async def test_an_utterance_becomes_events_with_times(server: Server, connect: Any) -> None:
    client = connect()
    peer = await server.connection()
    client.push(pcm(0, 1200))
    await until(lambda: peer.audio)
    await peer.say(type="speech_started", start_ms=192)
    word = {"word": "घर", "start_ms": 200, "end_ms": 500, "confidence": 0.8}
    await peer.say(type="partial", text="घर", words=[word], start_ms=0, end_ms=520)
    await peer.final("घर जाना", 200, 800, speech_end_ms=780)
    await client.wait(EventType.END_OF_SPEECH)

    assert [event.type for event in client.events] == [
        EventType.START_OF_SPEECH,
        EventType.INTERIM_TRANSCRIPT,
        EventType.FINAL_TRANSCRIPT,
        EventType.END_OF_SPEECH,
    ]
    session_started_at = client.stream._input_ch.input_started_at
    assert client.events[0].speech_start_time == pytest.approx(session_started_at + 0.192)
    final = client.events[2].alternatives[0]
    assert (final.text, final.language, final.confidence) == ("घर जाना", "hi", 0.9)
    assert final.start_time == pytest.approx(0.2)
    assert [str(word) for word in final.words] == ["घर", "जाना"]
    assert final.words[1].start_time == pytest.approx(0.5)
    # the session counts its endpointing delay from here, not from the arrival of the event
    assert client.events[3].alternatives[0].end_time == pytest.approx(0.78)
    assert not peer.sent("finalize")


def test_the_session_flushes_only_if_the_server_ends_no_utterance() -> None:
    """Its flush follows the turn detector and may cut in two what the user says next."""
    vartaloop_stt = STT(api_key="key")
    assert vartaloop_stt.capabilities.manual_flush is False
    vartaloop_stt.update_options(endpointing_ms=0)
    assert vartaloop_stt.capabilities.manual_flush is True
    vartaloop_stt.update_options(language="en")
    assert vartaloop_stt.capabilities.manual_flush is True
    assert STT(api_key="key", endpointing_ms=0).capabilities.manual_flush is True


async def test_a_flush_is_answered_even_if_nothing_is_left_to_say(
    server: Server, connect: Any
) -> None:
    """Committing a turn waits for a final, for up to two seconds."""
    client = connect()
    peer = await server.connection()
    client.push(pcm(0, 100))
    client.stream.flush()
    await until(lambda: peer.sent("finalize"))
    await peer.final("", 0, 100, from_finalize=True, speech_final=False)
    assert (await client.wait(EventType.FINAL_TRANSCRIPT)).alternatives[0].text == ""


async def test_words_without_times_are_words_all_the_same(server: Server, connect: Any) -> None:
    client = connect()
    peer = await server.connection()
    client.push(pcm(0, 500))
    await until(lambda: peer.audio)
    await peer.say(type="partial", text="हाँ", start_ms=100, end_ms=300)
    await peer.say(type="final", text="हाँ", start_ms=100, end_ms=300, speech_final=True)
    await client.wait(EventType.END_OF_SPEECH)
    for kind in (EventType.INTERIM_TRANSCRIPT, EventType.FINAL_TRANSCRIPT):
        data = client.of(kind)[0].alternatives[0]
        assert (data.text, data.words, data.end_time) == ("हाँ", None, 0.0)


async def test_a_noise_without_words_is_no_transcript(server: Server, connect: Any) -> None:
    client = connect()
    peer = await server.connection()
    client.push(pcm(0, 500))
    await until(lambda: peer.audio)
    await peer.say(type="speech_started", start_ms=100)
    await peer.final("", 0, 300, speech_end_ms=250)
    end = await client.wait(EventType.END_OF_SPEECH)
    assert end.alternatives[0].end_time == pytest.approx(0.25)
    assert not client.of(EventType.FINAL_TRANSCRIPT)


async def test_interim_results_can_be_turned_off(server: Server, connect: Any) -> None:
    client = connect(interim_results=False)
    assert client.stt.capabilities.interim_results is False
    peer = await server.connection()
    client.push(pcm(0, 500))
    await until(lambda: peer.audio)
    word = {"word": "हाँ", "start_ms": 100, "end_ms": 300, "confidence": 0.8}
    await peer.say(type="partial", text="हाँ", words=[word], start_ms=0, end_ms=300)
    await peer.final("हाँ", 100, 300)
    await client.wait(EventType.END_OF_SPEECH)
    assert client.of(EventType.START_OF_SPEECH) and client.of(EventType.FINAL_TRANSCRIPT)
    assert not client.of(EventType.INTERIM_TRANSCRIPT)


async def test_auto_names_the_language_that_was_spoken(server: Server, connect: Any) -> None:
    client = connect(language="auto", script="roman")
    peer = await server.connection()
    client.push(pcm(0, 500))
    await until(lambda: peer.audio)
    await peer.final("mera order", 0, 200, spoken="मेरा order")
    await peer.final("my order", 200, 400)
    await peer.final("", 400, 500, from_finalize=True)
    await client.wait(EventType.FINAL_TRANSCRIPT, 3)
    languages = [e.alternatives[0].language for e in client.of(EventType.FINAL_TRANSCRIPT)]
    assert languages == ["hi", "en", "hi"]


async def test_usage_is_reported_while_the_call_goes_on(server: Server, connect: Any) -> None:
    client = connect()
    await server.connection()
    for i in range(6):
        client.push(pcm(i * 1000, 1000))
    usage = await client.wait(EventType.RECOGNITION_USAGE)
    assert usage.recognition_usage.audio_duration == pytest.approx(5)
    client.stream.end_input()
    await asyncio.wait_for(client.task, 2)
    total = sum(e.recognition_usage.audio_duration for e in client.of(EventType.RECOGNITION_USAGE))
    assert total == pytest.approx(6)


# --- nothing is lost -------------------------------------------------------------------------


async def test_a_broken_connection_costs_no_words(server: Server, connect: Any) -> None:
    client = connect()
    first = await server.connection()
    client.push(pcm(0, 3000))
    await until(lambda: first.audio)
    await first.final("पहला वाक्य", 200, 1000)
    await client.wait(EventType.FINAL_TRANSCRIPT)
    await first.say(type="speech_started", start_ms=1200)
    await client.wait(EventType.START_OF_SPEECH)
    first.abort()

    second = await server.connection()
    await until(lambda: second.audio)
    client.push(pcm(3000, 500))
    await until(lambda: len(second.audio) == 2)
    # from the end of the last final, in order, nothing twice
    assert milliseconds(second.audio) == list(range(1000, 3500))
    assert second.messages == [{"type": "start", "format": f"audio/l16;rate={RATE}"}]
    # and on the second connection's clock, which starts at 1000 ms, the times are right again
    await second.final("दूसरा", 500, 900)
    final = (await client.wait(EventType.FINAL_TRANSCRIPT, 2)).alternatives[0]
    session_ms = client.stream.start_time_offset * 1000 - 2000 + 500
    assert final.start_time * 1000 == pytest.approx(session_ms)


async def test_an_unanswered_flush_is_asked_again(server: Server, connect: Any) -> None:
    client = connect()
    first = await server.connection()
    client.push(pcm(0, 65))
    client.stream.flush()
    await until(lambda: first.sent("finalize"))
    first.abort()
    second = await server.connection()
    await until(lambda: second.sent("finalize"))
    assert milliseconds(second.audio) == list(range(65))
    await second.final("हाँ", 0, 60, from_finalize=True)
    assert (await client.wait(EventType.FINAL_TRANSCRIPT)).alternatives[0].text == "हाँ"


async def test_while_nobody_speaks_little_is_sent_again(server: Server, connect: Any) -> None:
    """Enough for what was said before the dead connection was noticed, and not all the silence."""
    client = connect(conn_options={"liveness_timeout": 1.0})
    first = await server.connection()
    client.push(pcm(0, 10000))
    await until(lambda: first.audio)
    first.abort()
    second = await server.connection()
    await until(lambda: second.audio)
    assert milliseconds(second.audio) == list(range(7000, 10000))


async def test_expect_changes_without_a_new_connection(server: Server, connect: Any) -> None:
    client = connect()
    peer = await server.connection()
    client.stt.update_options(expect="digits")
    await until(lambda: peer.messages)
    assert peer.messages == [{"type": "expect", "expect": "digits"}]
    client.stt.update_options(expect="digits")  # no change, nothing to say
    client.push(pcm(0, 20))
    await until(lambda: peer.audio)
    assert len(peer.messages) == 2 and server.connections.empty()


async def test_a_new_language_takes_over_the_open_utterance(server: Server, connect: Any) -> None:
    client = connect()
    first = await server.connection()
    client.push(pcm(0, 400))
    await until(lambda: first.audio)
    client.stt.update_options(language="en")
    second = await server.connection()
    assert second.query["language"] == "en"
    await until(lambda: second.audio)
    client.push(pcm(400, 100))
    await until(lambda: len(second.audio) == 2)
    assert milliseconds(second.audio) == list(range(500))
    await second.final("go home", 100, 400)
    final = (await client.wait(EventType.FINAL_TRANSCRIPT)).alternatives[0]
    assert final.language == "en" and final.start_time == pytest.approx(0.1)
    await asyncio.wait_for(first.closed.wait(), 2)


# --- one recording ---------------------------------------------------------------------------


def _wav(body: bytes) -> tuple[int, int, int]:
    with wave.open(io.BytesIO(body)) as file:
        return file.getnchannels(), file.getframerate(), file.getnframes()


async def test_recognize_posts_a_mono_wav(
    server: Server, http_session: aiohttp.ClientSession
) -> None:
    server.answer = web.json_response(
        {
            "text": "नमस्ते",
            "spoken": "नमस्ते",
            "confidence": 0.9,
            "words": [{"word": "नमस्ते", "start_ms": 100, "end_ms": 600, "confidence": 0.9}],
        }
    )
    instance = STT(
        api_key="test-key",
        base_url=str(server.http.make_url("/")),
        script="roman",
        http_session=http_session,
    )
    stereo = rtc.AudioFrame(bytes(4 * 1600), 16000, 2, 1600)
    event = await instance.recognize([stereo, stereo], language="en-IN")
    assert event.alternatives[0].text == "नमस्ते" and event.alternatives[0].language == "en"
    assert event.alternatives[0].end_time == pytest.approx(0.6)
    assert dict(server.requests[0].query) == {"language": "en", "script": "roman"}
    assert server.requests[0].headers["Authorization"] == "Bearer test-key"
    assert _wav(server.bodies[0]) == (1, 16000, 3200)


async def test_recognize_reports_the_servers_error(
    server: Server, http_session: aiohttp.ClientSession
) -> None:
    server.answer = web.json_response({"error": "missing or wrong x-api-key"}, status=401)
    instance = STT(
        api_key="wrong", base_url=str(server.http.make_url("/")), http_session=http_session
    )
    with pytest.raises(APIStatusError) as error:
        await instance.recognize(
            rtc.AudioFrame(bytes(320), 16000, 1, 160),
            conn_options=APIConnectOptions(max_retry=3, retry_interval=0),
        )
    assert error.value.status_code == 401 and not error.value.retryable
    assert "may need a key of its own" in str(error.value)
    assert len(server.requests) == 1


async def test_the_api_key_is_not_in_an_error(connect: Any, server: Server) -> None:
    class Refusing:
        closed = False

        async def ws_connect(self, *_: Any, **__: Any) -> None:
            raise ConnectionError("wss://api.vartaloop.ai/v1/stt/stream?api_key=secret")

    instance = STT(api_key="secret", http_session=Refusing())  # type: ignore[arg-type]
    client = Client(instance, max_retry=0)
    with pytest.raises(Exception) as error:
        await asyncio.wait_for(client.task, 2)
    chain: list[str] = []
    cause: BaseException | None = error.value
    while cause is not None:
        chain.append(repr(cause))
        cause = cause.__cause__
    assert "secret" not in " ".join(chain)
    await client.stream.aclose()
