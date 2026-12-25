import asyncio
import base64
import json
import sys
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from typing import Any, Literal
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
)
from livekit.agents.tts import SynthesizeStream
from livekit.agents.types import USERDATA_TIMED_TRANSCRIPT
from livekit.agents.voice.io import TimedString
from livekit.plugins import plivo

from .stt_reconnect import FakeWebSocket, wait_until

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

CHAR = 2400  # samples of the fake's audio for one character: 100 ms at 24 kHz
PCM = {"container": "raw", "encoding": "pcm_s16le", "sample_rate": 24000}
OPTIONS: dict[str, Any] = {"model": "koyal-v2", "voice": "v2", "language": "hi", "speed": 1.1}
OPTIONS |= {"volume": 1.5, "pronunciation_dictionary_id": "d1", "seed": 0, "continuation": False}
OPTIONS |= {"text_normalization": False, "use_normalized_timestamps": False}
SENT = {"model_id": "koyal-v2", "voice_id": "v2", "language": "hi", "pace": 1.1, "volume": 1.5}
SENT |= {"pronunciation_dictionary_id": "d1", "seed": 0, "text_normalization": False}
REALTIME = {"continuation": False, "use_normalized_timestamps": False}
REST_ERROR = '{"api_id": "a1", "error": "voice not found", "code": "voice_not_found"}'
AUTH = {"Authorization": f"Basic {base64.b64encode(b'MA1:token').decode()}"}


def _audio(context_id: str, char: str) -> bytes:
    samples = char.encode("utf-16-le") * CHAR  # every sample is the character: a test reads it
    return len(context_id).to_bytes(2, "little") + context_id.encode() + samples


def _error(context_id: str, code: str, status: int) -> dict[str, Any]:
    error = {"code": code, "message": code.replace("_", " "), "status_code": status}
    return {"type": "error", "context_id": context_id, **error, "api_id": "plivo-api-error"}


def _done(context_id: str) -> dict[str, Any]:
    return {"type": "done", "context_id": context_id}


class _Plivo(FakeWebSocket):
    """Plivo's Realtime API in memory: a flush or a finish speaks the new text; a finish ends."""

    def __init__(self) -> None:
        super().__init__()
        self._writer, self._response = Mock(), Mock(headers={"api-id": "plivo-api-1"})
        self.aborted = asyncio.Event()
        self._writer.transport.abort.side_effect = self.aborted.set
        self.holds: set[str] = set()  # "close", "pong": held until the transport is aborted
        self.endings: list[Callable[[str], list[dict[str, Any]]]] = []
        self.refusals: list[tuple[str, int]] = []
        self.mute = False  # Plivo drops the text: no audio, then the done
        self.pongs: list[bytes] = []
        self._texts: dict[str, str] = defaultdict(str)  # each context's text not yet spoken
        self._refused: set[str] = set()
        self._said: dict[str, int] = defaultdict(int)
        self.exception = lambda: None

    @property
    def messages(self) -> list[dict[str, Any]]:
        return [json.loads(message) for message in self.sent]

    def push(self, kind: aiohttp.WSMsgType, data: Any) -> None:
        self.incoming.put_nowait(aiohttp.WSMessage(kind, data, None))

    async def pong(self, data: bytes) -> None:
        self.pongs.append(data)
        if "pong" in self.holds:
            await self.aborted.wait()

    async def close(self) -> None:
        await super().close()
        if "close" in self.holds:
            await self.aborted.wait()

    async def send_str(self, data: str) -> None:
        self.sent.append(data)
        message = json.loads(data)
        context_id = message["context_id"]
        if context_id in self._refused:
            return
        if "voice_id" in message and len(message["text"]) > 20_000:  # the API's limit
            self.refusals.insert(0, ("text_too_long", 400))
        if "voice_id" in message and self.refusals:
            self._refused.add(context_id)
            return self.respond(_error(context_id, *self.refusals.pop(0)))
        if message["type"] == "cancel":  # the audio on its way, then the done
            self.push(aiohttp.WSMsgType.BINARY, _audio(context_id, "x"))
            return self.respond(_done(context_id))
        self._texts[context_id] += message.get("text", "")
        if message["type"] == "flush" or message.get("finish"):
            text, start = self._texts.pop(context_id), self._said[context_id]
            text = "" if self.mute else text
            self._said[context_id] += len(text)
            for char in text:
                self.push(aiohttp.WSMsgType.BINARY, _audio(context_id, char))
            if text:
                ms = [100 * n for n in range(start, start + len(text))]
                timing = {"chars": list(text), "start_ms": ms, "duration_ms": [100] * len(text)}
                self.respond({"type": "timestamps", "context_id": context_id, **timing})
        if message.get("finish"):
            for event in self.endings.pop(0)(context_id) if self.endings else [_done(context_id)]:
                self.respond(event)


class _Session:
    """A WebSocket is a _Plivo; a POST answers the next of `statuses` (200: 2,400 samples).
    A `connect` "opens", "hangs" until cancelled (a WebSocket's cancel then becomes aiohttp's
    timeout, as its timer can on 3.10) or opens "late", when its caller gave up."""

    def __init__(self) -> None:
        self.sockets: list[_Plivo] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.posted: list[dict[str, Any]] = []
        self.responses: list[Mock] = []
        self.statuses: list[int] = []
        self.charset: str | None = None
        self.error_body = REST_ERROR
        self.read_error: aiohttp.ClientError | None = None
        self.connect: Literal["opens", "hangs", "late"] | aiohttp.ClientError = "opens"

    async def _connect(self, url: str, timer: bool, **options: Any) -> None:
        self.requests.append((url, options))
        if isinstance(self.connect, aiohttp.ClientError):
            raise self.connect
        if self.connect != "opens":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if self.connect == "hangs":
                    if timer:
                        raise asyncio.TimeoutError from None
                    raise

    async def ws_connect(self, url: str, **options: Any) -> _Plivo:
        await self._connect(url, timer=True, **options)
        self.sockets.append(_Plivo())
        return self.sockets[-1]

    async def post(self, url: str, *, json: Any, timeout: Any, headers: Any) -> Mock:
        await self._connect(url, timer=False, headers=headers)
        self.posted.append(json)

        async def chunks() -> AsyncIterator[tuple[bytes, bool]]:
            yield b"\0\0" * CHAR, False
            if self.read_error:
                raise self.read_error

        status = self.statuses.pop(0) if self.statuses else 200
        response = Mock(status=status, headers={"api-id": f"plivo-api-{len(self.posted)}"})
        response.timeout, response.content.iter_chunks = timeout, chunks
        raw, charset = self.error_body.encode(self.charset or "utf-8"), self.charset or "utf-8"
        response.content.read = AsyncMock(return_value=raw)
        response.text = AsyncMock(side_effect=lambda errors="strict": raw.decode(charset, errors))
        self.responses.append(response)
        return response


@pytest.fixture
def session() -> _Session:
    return _Session()


def _tts(session, **options: Any) -> plivo.TTS:
    return plivo.TTS(auth_id="MA1", auth_token="token", http_session=session, **options)


@pytest.fixture
async def tts(session: _Session) -> AsyncIterator[plivo.TTS]:
    async with _tts(session) as tts:
        yield tts


async def _spoken(stream: SynthesizeStream) -> tuple[str, list[TimedString]]:
    async with asyncio.timeout(2 * plivo.tts.DEAD_LIMIT):
        frames = [event.frame async for event in stream]
    samples = memoryview(b"".join(frame.data for frame in frames)).cast("h")
    words = [word for frame in frames for word in frame.userdata[USERDATA_TIMED_TRANSCRIPT]]
    return "".join(map(chr, samples[::CHAR])).rstrip("\0"), words


def _stream(tts: plivo.TTS, *chunks: str, **options: Any) -> SynthesizeStream:
    stream = tts.stream(conn_options=APIConnectOptions(**{"max_retry": 0, **options}))
    for chunk in chunks:
        stream.push_text(chunk)
    return stream


async def _speak(tts: plivo.TTS, *chunks: str, **options: Any) -> str:
    async with _stream(tts, *chunks, **options) as stream:
        stream.end_input()
        return (await _spoken(stream))[0]


async def _open(tts: plivo.TTS, session: _Session, text: str) -> SynthesizeStream:
    def sent() -> int:
        return sum(len(m.get("text", "")) for ws in session.sockets for m in ws.messages)

    stream, before = _stream(tts, text), sent()
    await wait_until(lambda: sent() == before + len(text))
    return stream


async def test_credentials_and_default_session(session, monkeypatch):
    monkeypatch.delenv("PLIVO_AUTH_ID", raising=False)
    monkeypatch.delenv("PLIVO_AUTH_TOKEN", raising=False)
    with pytest.raises(ValueError, match="Plivo credentials are required"):
        plivo.TTS()
    monkeypatch.setenv("PLIVO_AUTH_ID", "MA1")
    with pytest.raises(ValueError, match="Plivo credentials are required"):
        plivo.TTS()
    monkeypatch.setenv("PLIVO_AUTH_TOKEN", "token")
    monkeypatch.setattr(plivo.tts.utils.http_context, "http_session", lambda: session)
    async with plivo.TTS(base_url="http://localhost:9999/", language="hi-IN") as tts:
        assert (tts.model, tts.provider) == ("koyal-v1", "Plivo")
        assert (tts.sample_rate, tts.num_channels) == (24000, 1)
        assert tts.capabilities.streaming and tts.capabilities.aligned_transcript
        tts.update_options(model="koyal-v2")
        assert tts.model == "koyal-v2"
        assert await _speak(tts, "Hi.") == "Hi."
    url = "ws://localhost:9999/v1/Account/MA1/TTS/Realtime"
    assert session.requests == [(url, {"headers": AUTH, "autoping": False, "autoclose": False})]
    first = session.sockets[0].messages[0]
    assert (first["model_id"], first["language"]) == ("koyal-v2", "hi")


async def test_streams_share_one_connection(session):
    async with _tts(session, client_ref="ref-1", **OPTIONS) as tts:
        assert await _speak(tts, " ", "\n") == ""
        streams = [_stream(tts, " Hi ", "there."), _stream(tts, "Bye.")]
        for stream in streams:
            stream.end_input()
        (first, words), second = await asyncio.gather(*map(_spoken, streams))
    options = {"headers": {**AUTH, "client-ref": "ref-1"}, "autoping": False}
    url = "wss://api.plivo.com/v1/Account/MA1/TTS/Realtime"
    assert session.requests == [(url, {**options, "autoclose": False})]
    assert (first, second) == (" Hi there.", ("Bye.", ["Bye."]))
    timed = [(word, word.start_time, word.end_time) for word in words]
    assert timed == [(" Hi ", 0.0, 0.4), ("there.", 0.4, 1.0)]
    (ws,) = session.sockets
    context_id = ws.messages[0]["context_id"]
    sent = {**SENT, **REALTIME, "output_format": PCM, "timestamps": True}
    assert [m for m in ws.messages if m.pop("context_id") == context_id] == [
        {"type": "text", **sent, "text": " Hi "},
        {"type": "text", "text": "there."},
        {"type": "flush"},
        {"type": "text", "finish": True},
    ]


async def test_prewarm_and_option_snapshots(session):
    async with _tts(session, word_timestamps=False) as tts:
        assert not tts.capabilities.aligned_transcript
        tts.prewarm()
        await wait_until(lambda: len(session.sockets) == 1)
        made_before = _stream(tts, "One.")
        batch_before = tts.synthesize("Batch.")
        tts.update_options(**OPTIONS)
        made_before.end_input()
        await _spoken(made_before)
        await batch_before.collect()
        await _speak(tts, "Two.")
        tts.update_options(language=None, seed=None)
        await _speak(tts, "Three.")

    keep = {"type", "context_id", "text"}
    firsts = [{k: m[k] for k in m.keys() - keep} for m in session.sockets[0].messages]
    cleared = {k: v for k, v in SENT.items() if k not in ("language", "seed")}
    shared = {"output_format": PCM, "timestamps": False}
    default = {"model_id": "koyal-v1", "voice_id": plivo.models.TTSDefaultVoiceId}
    assert [first for first in firsts if "voice_id" in first] == [
        {**default, **shared},
        {**SENT, **REALTIME, **shared},
        {**cleared, **REALTIME, **shared},
    ]
    assert session.posted == [{**default, "output_format": PCM, "text": "Batch."}]


@pytest.mark.parametrize("after_audio", [False, True], ids=["before-audio", "after-audio"])
async def test_error_event_fails_only_its_stream(tts, session, after_audio):
    other = await _open(tts, session, "Other.")
    (ws,) = session.sockets
    code, status = ("internal_error", 503) if after_audio else ("voice_not_found", 404)
    if not after_audio:
        ws.refusals = [("at_capacity", 503), (code, status)]
    async with _stream(tts, "Hello.", max_retry=2) as stream:
        if after_audio:
            stream.flush()
            async with asyncio.timeout(1):
                assert (await anext(stream)).frame.duration > 0
            context_id = next(m["context_id"] for m in ws.messages if m.get("text") == "Hello.")
            ws.respond(_error(context_id, code, status))
        else:
            stream.end_input()
        with pytest.raises(APIStatusError) as exc:
            await _spoken(stream)
    other.end_input()
    assert (await _spoken(other))[0] == "Other."
    contexts = [m["context_id"] for m in ws.messages if "voice_id" in m]
    assert len(contexts) == len(set(contexts)) == (2 if after_audio else 3)
    assert len(session.requests) == 1
    expected = _error(contexts[-1], code, status)
    assert (exc.value.status_code, exc.value.retryable) == (status, after_audio)
    assert exc.value.message == f"Plivo error {code}" and expected["message"] not in str(exc.value)
    assert exc.value.request_id == "plivo-api-error" and exc.value.body is None


@pytest.mark.parametrize(
    ("ending", "logged"),
    [
        (lambda c: [_done(c), _error(c, "internal_error", 500)], []),
        (lambda c: [{"type": "error"}, _done(c)], [("error", None, None)]),
        (
            lambda c: (
                [{"type": "warning", "context_id": c, "code": "w", "message": "x"}] * 2
                + [{"type": "error", "code": "w"}, _done(c)]
            ),
            [("warning", "w", "x"), ("error", "w", None)],
        ),
    ],
    ids=["second end event", "no context, code or message", "a warning twice, an error"],
)
async def test_unexpected_event_ends_no_stream(tts, session, caplog, ending, logged):
    other = await _open(tts, session, "Other.")
    session.sockets[0].endings = [ending]
    assert await _speak(tts, "Hello.") == "Hello."
    other.end_input()
    assert (await _spoken(other))[0] == "Other."
    records = [r for r in caplog.records if r.name == "livekit.plugins.plivo"]
    assert all(r.getMessage() == "Plivo sent a warning or an error" for r in records)
    fields = [(r.plivo_event_type, r.plivo_code, getattr(r, "lk.pii.event")) for r in records]
    assert [(kind, code, event.get("message")) for kind, code, event in fields] == logged


async def test_long_text_goes_in_several_messages(tts, session):
    limit = plivo.tts.MAX_TEXT_LENGTH
    text = "\U0001f600" * limit + "अ" * limit + "इ"  # 12 and 6 bytes a character as JSON
    stream = await _open(tts, session, text)
    (ws,) = session.sockets
    assert "".join(m["text"] for m in ws.messages) == text
    assert ["voice_id" in m for m in ws.messages] == [True, False, False]
    assert max(len(message.encode()) for message in ws.sent) <= 2**20  # Plivo closes on more
    stream.end_input()  # a context's text past 20,000 characters is the API's to refuse
    with pytest.raises(APIStatusError, match="text_too_long"):
        await _spoken(stream)


async def test_ping_silence_and_closing(tts, session):
    await _speak(tts, "One.")
    ws = session.sockets[0]
    await asyncio.sleep(15)
    ws.holds = {"pong"}  # a pong that never ends holds up no audio
    ws.push(aiohttp.WSMsgType.PING, b"alive")
    await wait_until(lambda: ws.pongs == [b"alive"])
    ws.push(aiohttp.WSMsgType.PONG, b"alive")
    await asyncio.sleep(15)  # until Plivo's next ping: the connection is kept
    await _speak(tts, "Two.")
    assert ws.pongs == [b"alive"] and len(session.sockets) == 1
    await asyncio.sleep(20)  # a ping 5 s late: the connection takes no new stream
    await _speak(tts, "Three.")
    await wait_until(lambda: ws.closed)
    session.sockets[1].closed = True  # as aiohttp marks it before its receive loop ends
    await _speak(tts, "Four.")
    assert len(session.sockets) == 3


async def test_stream_times_out_after_its_input_ends(tts, session):
    """Audio restarts the wait; the next stream gets a new connection; aclose() ends the old one."""
    other = await _open(tts, session, "Other.")
    ws, loop = session.sockets[0], asyncio.get_running_loop()
    ws.endings = [lambda _: []]
    async with tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=0.05)) as stream:
        stream.push_text("Hello.")
        stream.end_input()
        await wait_until(lambda: ws.messages[-1].get("finish"))
        context_id = ws.messages[-1]["context_id"]
        for ms in range(1, 101):  # audio for 100 ms, longer than the timeout
            loop.call_later(ms / 1000, ws.push, aiohttp.WSMsgType.BINARY, _audio(context_id, "x"))
        ended = loop.time()
        with pytest.raises(APITimeoutError):
            await _spoken(stream)
    assert loop.time() - ended == pytest.approx(0.1 + 0.05, abs=0.01)
    assert await _speak(tts, "Next.") == "Next." and not ws.closed
    ws.holds = {"close"}  # a peer that never answers its close
    other.end_input()
    assert (await _spoken(other))[0] == "Other."
    await wait_until(lambda: ws.closed)  # its last stream ended: the old connection closes
    await tts.aclose()
    assert ws.aborted.is_set() and len(session.sockets) == 2


async def test_interrupt_cancels_only_its_context(tts, session):
    interrupted = await _open(tts, session, "Cut.")
    interrupted.flush()
    async with asyncio.timeout(1):
        await anext(interrupted)  # audio while the input is still open
    other = await _open(tts, session, "Other.")
    await interrupted.aclose()
    (ws,) = session.sockets
    cancel = {"type": "cancel", "context_id": ws.messages[0]["context_id"]}
    await wait_until(lambda: ws.messages[-1] == cancel)
    other.end_input()
    assert (await _spoken(other))[0] == "Other."


@pytest.mark.parametrize(
    ("ends", "error", "match", "after"),
    [
        ("with an error", APIStatusError, "Plivo error insufficient_balance", 0),
        ("after an error", APIConnectionError, "close code 1012", 0),
        ("as a write fails", APIConnectionError, "close code 1006", 0),
        ("as a read fails", APIConnectionError, "close code 1006", 0),
        ("with a WebSocket error", APIConnectionError, "close code 1006", 0),
        ("in silence", APIConnectionError, "close code 1006", 40 + plivo.tts.DEAD_LIMIT),
    ],
)
async def test_ended_connection_fails_its_streams(tts, session, ends, error, match, after):
    """The error just before Plivo closes is its streams' error; a ping holds off the silence."""
    streams = [await _open(tts, session, "One."), await _open(tts, session, "Two.")]
    ws, loop = session.sockets[0], asyncio.get_running_loop()
    started = loop.time()
    if ends == "in silence":
        loop.call_later(40, ws.push, aiohttp.WSMsgType.PING, b"")
    elif ends == "as a write fails":
        ws.send_str = AsyncMock(side_effect=ConnectionError("Connection lost"))
        streams[0].end_input()
    elif ends == "as a read fails":
        ws.receive = AsyncMock(side_effect=ConnectionError("Connection lost"))
        ws.push(aiohttp.WSMsgType.PONG, b"")  # wake the read already in progress
    elif ends == "with a WebSocket error":
        failure = ConnectionError("Connection lost")
        ws.exception = lambda: failure
        ws.closed = True  # aiohttp closes before returning ERROR, then returns CLOSED
        ws.push(aiohttp.WSMsgType.ERROR, failure)
        ws.push(aiohttp.WSMsgType.CLOSED, None)
    else:
        ws.respond({"type": "error", "code": "insufficient_balance", "status_code": 400})
        if ends == "after an error":
            ws.respond(_done("other"))
        ws.close_code = 1008 if ends == "with an error" else 1012
        ws.push(aiohttp.WSMsgType.CLOSED, None)
    for stream in streams:
        with pytest.raises(error, match=match) as exc:
            await _spoken(stream)
        assert type(exc.value) is error
        assert exc.value.retryable is (error is APIConnectionError)
        if ends == "with a WebSocket error":
            assert exc.value.__cause__ is ws.exception()
    assert loop.time() - started == pytest.approx(after, abs=0.1)
    ws._response.close.assert_called()
    assert await _speak(tts, "Again.") == "Again." and len(session.sockets) == 2


async def test_cancelled_aclose_still_ends_streams_and_frees_the_socket(session, monkeypatch):
    tts = _tts(session)
    await _open(tts, session, "Open.")
    (ws,) = session.sockets
    ws.holds = {"close", "pong"}
    ws.push(aiohttp.WSMsgType.PING, b"alive")
    await wait_until(lambda: ws.pongs == [b"alive"])
    (pong,) = [t for t in asyncio.all_tasks() if t.get_coro().__qualname__ == "_Plivo.pong"]
    callback_errors = Mock()
    monkeypatch.setattr(asyncio.get_running_loop(), "call_exception_handler", callback_errors)
    closing = asyncio.create_task(tts.aclose())
    await asyncio.sleep(0)
    closing.cancel()
    pong.cancel()  # job-loop teardown cancels pending writes too
    await asyncio.sleep(plivo.tts.CLOSE_TIMEOUT + 0.1)
    assert ws.aborted.is_set() and ws.messages[-1]["type"] == "cancel"
    ws._response.close.assert_called()
    with pytest.raises(asyncio.CancelledError):
        await closing
    callback_errors.assert_not_called()


async def test_synthesize(session):
    """Batch requests normalize language, bound reads, and retry only transient errors."""
    sent = {"hi-IN": "hi", "en-us": "en-US"}
    omitted = ("en", "english")  # no plain English: the model finds the language
    refused = ("fr", "")  # sent as given: the API refuses them
    async with _tts(session, sample_rate=8000, **OPTIONS) as tts:
        for language in sent:
            tts.update_options(language=language)
            async with tts.synthesize("Hello.") as stream:
                events = [event async for event in stream]
            assert sum(event.frame.duration for event in events) == pytest.approx(0.3, abs=0.011)
            assert {event.request_id for event in events} == {f"plivo-api-{len(session.posted)}"}
        for language in omitted:
            tts.update_options(language=language)
            assert (await tts.synthesize("Hello.").collect()).duration > 0
        for language in refused:
            tts.update_options(language=language)
            session.statuses = [400]
            with pytest.raises(APIStatusError):
                await tts.synthesize("Hello.").collect()
        assert len(session.posted) == len(sent) + len(omitted) + len(refused)
        session.statuses = [500, 404]
        with pytest.raises(APIStatusError) as exc:
            await tts.synthesize("Hello.", conn_options=APIConnectOptions(max_retry=2)).collect()
        session.read_error = aiohttp.ClientPayloadError("Truncated audio")
        with pytest.raises(APIConnectionError) as read_error:
            await tts.synthesize("Hi.", conn_options=APIConnectOptions(max_retry=0)).collect()
        assert read_error.value.__cause__ is session.read_error
    error = exc.value
    assert (error.status_code, error.request_id, error.retryable) == (404, "plivo-api-8", False)
    assert error.message == "Plivo error" and error.body == REST_ERROR
    assert len(session.posted) == 9
    batch = {k: v for k, v in SENT.items() if k != "language"}
    batch |= {"output_format": {**PCM, "sample_rate": 8000}, "text": "Hello."}
    assert session.posted[:6] == [
        *({**batch, "language": c} for c in sent.values()),
        *(batch for _ in omitted),
        *({**batch, "language": c} for c in refused),
    ]
    url = "https://api.plivo.com/v1/Account/MA1/TTS"
    assert session.requests == [(url, {"headers": AUTH})] * len(session.posted)
    per_read = aiohttp.ClientTimeout(total=None, sock_read=10.0)
    assert all(r.timeout == per_read and r.release.called for r in session.responses)


UNAUTHORIZED = aiohttp.WSServerHandshakeError(Mock(), (), status=401, headers={"api-id": "1"})


@pytest.mark.parametrize(
    ("batch", "fails", "error", "connects"),
    [
        (True, "hangs", APITimeoutError, 2),
        (False, "hangs", APITimeoutError, 2),
        (True, aiohttp.ClientConnectionError(), APIConnectionError, 2),
        (False, aiohttp.ClientConnectionError(), APIConnectionError, 2),
        (False, UNAUTHORIZED, APIStatusError, 1),
    ],
    ids=["Batch hangs", "stream hangs", "Batch is refused", "stream is refused", "unauthorized"],
)
async def test_failed_connect(tts, session, batch, fails, error, connects):
    """A connect or a Batch request that hangs, from the connect to the answer, times out."""
    session.connect = fails
    retry = APIConnectOptions(max_retry=1)
    with pytest.raises(error) as exc:
        if batch:
            async with asyncio.timeout(60):
                await tts.synthesize("Hello.", conn_options=retry).collect()
        else:
            await _speak(tts, "Hello.", max_retry=1)
    assert type(exc.value) is error and len(session.requests) == connects
    if error is APIStatusError:  # aiohttp's error holds the Authorization header: not chained
        err = exc.value
        assert (err.request_id, err.__cause__, err.__suppress_context__) == ("1", None, True)


async def test_failed_prewarm_is_logged(tts, session, caplog):
    session.connect = UNAUTHORIZED
    tts.prewarm()
    await wait_until(lambda: any(r.name == "livekit.plugins.plivo" for r in caplog.records))
    (logged,) = [r for r in caplog.records if r.name == "livekit.plugins.plivo"]
    assert logged.getMessage() == "failed to prewarm Plivo connection"
    assert "status_code=401" in getattr(logged, "lk.pii.error")


async def test_batch_error_body_is_read_in_its_charset(tts, session):
    session.statuses, session.charset, session.error_body = [502], "iso-8859-1", "Bad gateway: é"
    with pytest.raises(APIStatusError) as exc:
        await tts.synthesize("Hi.", conn_options=APIConnectOptions(max_retry=0)).collect()
    assert exc.value.body == "Bad gateway: é"


async def test_done_without_audio_fails_without_the_text(tts, session):
    """Plivo can drop all of a context's text: the stream fails, and its error quotes none of it."""
    stream = await _open(tts, session, "Secret words.")
    session.sockets[0].mute = True
    stream.end_input()
    with pytest.raises(APIError) as exc:
        await _spoken(stream)
    assert not exc.value.retryable and "Secret" not in repr(exc.value)


@pytest.mark.parametrize("timeout", [2, 12])
async def test_timeout_covers_a_prewarm(tts, session, timeout):
    """One deadline covers the wait for a prewarm's connect too; a late connection is freed."""
    session.connect = "late"
    tts.prewarm()
    started = asyncio.get_running_loop().time()
    with pytest.raises(APITimeoutError):
        await _speak(tts, "Hi.", timeout=timeout)
    assert asyncio.get_running_loop().time() - started == pytest.approx(timeout, abs=0.01)
    await asyncio.sleep(10)
    assert session.sockets and all(ws.aborted.is_set() for ws in session.sockets)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="eager tasks are Python 3.12+")
async def test_timeout_zero_takes_no_lock_with_eager_tasks(tts, session):
    stream = _stream(tts, "Hi.", timeout=0)
    loop = asyncio.get_running_loop()
    loop.set_task_factory(asyncio.eager_task_factory)
    try:
        stream.end_input()
        with pytest.raises(APITimeoutError):
            await _spoken(stream)
    finally:
        loop.set_task_factory(None)
    assert await _speak(tts, "Hello.") == "Hello."


async def test_timeout_zero_sends_nothing(tts, session):
    """Timeout 0 fails before a socket, a stream's text or a Batch request goes out."""
    with pytest.raises(APITimeoutError):
        await _speak(tts, "Hi.", timeout=0)
    assert not session.sockets
    other = await _open(tts, session, "Other.")
    ws = session.sockets[0]
    sent = len(ws.messages)
    with pytest.raises(APITimeoutError):
        await _speak(tts, "Hi.", timeout=0)
    with pytest.raises(APITimeoutError):
        await tts.synthesize(
            "Hi.", conn_options=APIConnectOptions(max_retry=0, timeout=0)
        ).collect()
    assert len(ws.messages) == sent and len(session.sockets) == 1 and not session.posted
    other.end_input()
    assert (await _spoken(other))[0] == "Other."


@pytest.mark.parametrize(("batch", "connect"), [(False, "hangs"), (False, "late"), (True, "late")])
async def test_close_while_connecting(tts, session, batch, connect):
    """Not retried: a cancel stays a cancel where aiohttp's timer makes it a timeout (3.10)."""
    session.connect = connect
    retry = APIConnectOptions(max_retry=1)
    stream = tts.synthesize("Hi", conn_options=retry) if batch else _stream(tts, "Hi", max_retry=1)
    await wait_until(lambda: len(session.requests) == 1)
    async with asyncio.timeout(5):
        await stream.aclose()
    assert len(session.requests) == 1
    if connect == "late":  # what opens after the close is freed
        if batch:
            await wait_until(lambda: len(session.responses) == 1)
            await wait_until(lambda: session.responses[0].close.called)
        else:
            await wait_until(lambda: len(session.sockets) == 1)
            await wait_until(session.sockets[0].aborted.is_set)
