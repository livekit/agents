import asyncio
import base64
import json
from typing import Any
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest
from multidict import CIMultiDict
from yarl import URL

from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError, APITimeoutError
from livekit.agents.stt import SpeechEvent, SpeechEventType as Type
from livekit.plugins import plivo

from .stt_reconnect import FakeWebSocket, wait_until

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

AUTH = f"Basic {base64.b64encode(b'MA1:token').decode()}"
HEADERS = {"Authorization": AUTH, "User-Agent": f"livekit-plugins-plivo/{plivo.__version__}"}
RETRY = APIConnectOptions(max_retry=1, retry_interval=0.1)
SECOND = rtc.AudioFrame.create(16000, 1, 16000)


def _results(text: str, *, final: bool = False, end: bool = False, **alternative: Any) -> dict:
    return {
        "type": "Results",
        "start": 1.0,
        "duration": 0.5,
        "is_final": final,
        "speech_final": end,
        "channel": {"alternatives": [{"transcript": text, "confidence": 0.9, **alternative}]},
        "metadata": {"request_id": "r1"},
    }


class _Socket(FakeWebSocket):
    """The server's half of a stream: CloseStream is answered by Metadata and a normal close."""

    def close_with(self, code: int | None) -> None:
        self.close_code = code
        kind = aiohttp.WSMsgType.CLOSE if code else aiohttp.WSMsgType.CLOSED
        self.incoming.put_nowait(aiohttp.WSMessage(kind, code, ""))

    async def ping(self) -> None:
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.PONG, b"", ""))

    async def send_str(self, data: str) -> None:
        await super().send_str(data)
        if json.loads(data)["type"] == "CloseStream":
            for _ in range(2):  # a second Metadata changes nothing
                self.respond({"type": "Metadata", "request_id": "r1", "duration": 1.5})
            self.close_with(1000)


class _Session:
    def __init__(self) -> None:
        self.sockets: list[_Socket] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.refuse: int | None = None
        self.hang = False
        self.status, self.body = 200, "{}"

    async def ws_connect(self, url: str, **options: Any) -> _Socket:
        self.requests.append((url, options))
        if self.hang:
            await asyncio.Event().wait()
        if self.refuse:
            raise aiohttp.WSServerHandshakeError(
                aiohttp.RequestInfo(URL(url), "GET", CIMultiDict(), URL(url)),
                (),
                status=self.refuse,
                headers=CIMultiDict({"api-id": "a1"}),
            )
        self.sockets.append(_Socket())
        return self.sockets[-1]

    async def post(self, url: str, **options: Any) -> Mock:
        self.requests.append((url, options))
        response = Mock(status=self.status, headers={"api-id": "a1"})
        response.content.read = AsyncMock(return_value=self.body.encode())
        return response


@pytest.fixture
def session() -> _Session:
    return _Session()


def _stt(session: _Session, **options: Any) -> plivo.STT:
    return plivo.STT(auth_id="MA1", auth_token="token", http_session=session, **options)


async def _open(session: _Session, **options: Any) -> tuple[plivo.SpeechStream, _Socket]:
    stream = _stt(session).stream(**options)
    await wait_until(lambda: len(session.sockets) == 1)
    return stream, session.sockets[0]


async def _finish(stream: plivo.SpeechStream) -> list[SpeechEvent]:
    stream.end_input()
    return [event async for event in stream]


def test_credentials_are_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PLIVO_AUTH_ID", raising=False)
    monkeypatch.delenv("PLIVO_AUTH_TOKEN", raising=False)
    with pytest.raises(ValueError, match="PLIVO_AUTH_ID"):
        plivo.STT()


async def test_stream_connects_with_the_options_and_basic_auth(session: _Session) -> None:
    stream, _ = await _open(session, language="hi")

    url, options = session.requests[0]
    assert url == "wss://api.plivo.com/v1/Account/MA1/STT/Realtime/"
    assert options["headers"] == HEADERS
    assert options["params"] == {
        "model": "mayna-v1",
        "language": "hi",
        "encoding": "linear16",
        "sample_rate": 16000,
        "interim_results": "true",
        "vad_events": "true",
        "endpointing": 200,
        "utterance_end_ms": 1000,
        "punct_hold": 0,
    }
    await stream.aclose()


async def test_update_options_reconnects_the_stream_with_them(session: _Session) -> None:
    speech_to_text = _stt(session)
    stream = speech_to_text.stream()
    await wait_until(lambda: len(session.sockets) == 1)

    speech_to_text.update_options(model="mayna", language="hi", endpointing_ms=500, punct_hold=None)
    await wait_until(lambda: len(session.sockets) == 2)
    session.sockets[1].respond(_results("again", final=True))
    events = await _finish(stream)

    params = session.requests[1][1]["params"]
    assert (params["model"], params["language"], params["endpointing"]) == ("mayna", "hi", 500)
    assert "punct_hold" not in params
    assert session.sockets[0].closed
    assert events[1].alternatives[0].language == "hi"
    assert speech_to_text.model == "mayna"


async def test_update_options_waits_for_the_phrase_in_progress(session: _Session) -> None:
    speech_to_text = _stt(session)
    stream = speech_to_text.stream()
    await wait_until(lambda: len(session.sockets) == 1)
    first = session.sockets[0]
    send_str = first.send_str

    async def answer_last_text(data: str) -> None:
        if json.loads(data)["type"] == "CloseStream":
            first.respond(_results(", last words", final=True))
        await send_str(data)

    first.send_str = answer_last_text
    stream.push_frame(SECOND)
    speech_to_text.update_options(language="hi")
    await wait_until(lambda: len(session.sockets) == 2)
    events = await _finish(stream)

    finals = [e.alternatives[0] for e in events if e.type == Type.FINAL_TRANSCRIPT]
    assert [(f.text, f.language) for f in finals] == [("last words", "en")]


async def test_results_become_speech_events(session: _Session) -> None:
    stream, ws = await _open(session)
    stream.start_time_offset = 10.0
    word = {"word": "Hello", "start": 1.0, "end": 1.4, "confidence": 0.8}

    ws.respond({"type": "SpeechStarted", "timestamp": 1.0})
    ws.respond({"type": "SpeechStarted", "timestamp": 1.0})
    ws.respond(_results("Hel"))
    ws.respond(_results("Hello", final=True, end=True, words=[word]))
    ws.respond({"type": "UtteranceEnd", "last_word_end": 1.4})  # the speech has ended already
    ws.respond(_results("again", final=True))  # speech with no SpeechStarted
    ws.respond({"type": "UtteranceEnd", "last_word_end": 2.0})
    events = [e for e in await _finish(stream) if e.type != Type.RECOGNITION_USAGE]

    assert [e.type for e in events] == [
        Type.START_OF_SPEECH,
        Type.INTERIM_TRANSCRIPT,
        Type.FINAL_TRANSCRIPT,
        Type.END_OF_SPEECH,
        Type.START_OF_SPEECH,
        Type.FINAL_TRANSCRIPT,
        Type.END_OF_SPEECH,
    ]
    data = events[2].alternatives[0]
    assert (events[2].request_id, data.text, data.language) == ("r1", "Hello", "en")
    assert (data.confidence, data.start_time, data.end_time) == (0.9, 11.0, 11.5)
    assert data.words == ["Hello"]
    assert (data.words[0].start_time, data.words[0].end_time) == (11.0, 11.4)


async def test_a_result_without_words_is_not_a_transcript(session: _Session) -> None:
    stream, ws = await _open(session)

    ws.respond(_results("Hi", final=True))
    ws.respond(_results("", final=True, end=True))  # still ends the speech
    ws.respond(_results(".", final=True))  # the full stop that the server sends late
    events = [e.type for e in await _finish(stream)]

    assert events == [Type.START_OF_SPEECH, Type.FINAL_TRANSCRIPT, Type.END_OF_SPEECH]


async def test_a_language_list_takes_the_language_of_the_result(session: _Session) -> None:
    stream, ws = await _open(session, language=["en", "hi"])
    params = session.requests[0][1]["params"]
    assert (params["language"], params["languages"]) == ("multi", "en,hi")

    spans = [{"language": "hi", "transcript": "नमस्ते,"}, {"language": "en", "transcript": "hi"}]
    ws.respond(_results("नमस्ते, hi", final=True, languages=["hi", "en"], language_spans=spans))
    events = await _finish(stream)

    data = events[1].alternatives[0]
    assert (data.language, data.source_languages, data.source_texts) == (
        "hi",
        ["hi", "en"],
        ["नमस्ते,", "hi"],
    )


async def test_a_bad_event_does_not_end_the_stream_or_log_text(
    session: _Session, caplog: pytest.LogCaptureFixture
) -> None:
    stream, ws = await _open(session)

    ws.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, "not json", ""))
    for event in ([], {}, {"type": "SpeechStopped"}, {"type": "Results"}):
        ws.respond(event)
    ws.respond({"type": "Results", "channel": {"alternatives": ["my secret"]}})
    ws.respond(_results("ok", final=True))
    events = await _finish(stream)

    assert [e.type for e in events][1] == Type.FINAL_TRANSCRIPT
    assert "failed to process" in caplog.text
    assert "secret" not in str([record.__dict__ for record in caplog.records])


async def test_audio_is_sent_in_chunks_and_billed_by_the_metadata(session: _Session) -> None:
    stream, ws = await _open(session)

    stream.push_frame(SECOND)
    stream.flush()
    events = await _finish(stream)

    assert [len(m) for m in ws.sent if isinstance(m, bytes)] == [1600] * 20
    controls = [json.loads(m)["type"] for m in ws.sent if isinstance(m, str)]
    assert controls == ["Finalize", "Finalize", "CloseStream"]  # end_input() flushes too
    assert [e.recognition_usage.audio_duration for e in events if e.recognition_usage] == [1.5]


async def test_an_aclose_reports_the_audio_sent(session: _Session) -> None:
    stream, ws = await _open(session)
    usage: list[float] = []
    stream._stt.on("metrics_collected", lambda m: usage.append(m.audio_duration))

    stream.push_frame(SECOND)
    await wait_until(lambda: len(ws.sent) == 20)
    await stream.aclose()

    assert sum(usage) == pytest.approx(1.0)
    assert ws.closed


async def test_keepalive_every_five_seconds(session: _Session) -> None:
    stream, ws = await _open(session)

    await asyncio.sleep(11)

    assert ws.sent == [json.dumps({"type": "KeepAlive"})] * 2
    await stream.aclose()


@pytest.mark.parametrize("code", [1000, 1013, None])
async def test_a_dropped_stream_reconnects(session: _Session, code: int | None) -> None:
    stream, ws = await _open(session, conn_options=RETRY)

    ws.close_with(code)
    await wait_until(lambda: len(session.sockets) == 2)
    session.sockets[1].respond(_results("back", final=True))
    events = await _finish(stream)

    assert events[1].alternatives[0].text == "back"


async def test_a_dropped_connection_ends_the_speech(session: _Session) -> None:
    stream, ws = await _open(session, conn_options=RETRY)

    ws.respond({"type": "SpeechStarted"})
    await wait_until(lambda: ws.incoming.empty())
    ws.close_with(1013)
    await wait_until(lambda: len(session.sockets) == 2)
    session.sockets[1].respond({"type": "SpeechStarted"})
    events = [e.type for e in await _finish(stream) if e.type != Type.RECOGNITION_USAGE]

    assert events == [
        Type.START_OF_SPEECH,
        Type.END_OF_SPEECH,
        Type.START_OF_SPEECH,
        Type.END_OF_SPEECH,
    ]


@pytest.mark.parametrize(
    ("error", "code", "sockets"),
    [
        (None, 1008, 1),
        ({"status_code": 400, "code": "invalid_request"}, 1011, 1),
        ({"status_code": 402, "code": "insufficient_balance"}, 1000, 1),
        ({"status_code": 503, "code": "at_capacity"}, 1013, 2),
    ],
)
async def test_a_refused_stream_raises_and_one_at_capacity_is_retried_once(
    session: _Session, error: dict | None, code: int, sockets: int
) -> None:
    stream, ws = await _open(session, conn_options=RETRY)

    def fail(ws: _Socket) -> None:
        if error:
            ws.respond({"type": "error", "message": "no", "api_id": "a1", **error})
        ws.close_with(code)

    fail(ws)
    if sockets == 2:
        await wait_until(lambda: len(session.sockets) == 2)
        fail(session.sockets[1])
    with pytest.raises(APIConnectionError if sockets == 2 or not error else APIStatusError) as e:
        async for _ in stream:
            pass

    assert len(session.sockets) == sockets
    if error and sockets == 1:
        assert (e.value.status_code, e.value.request_id) == (error["status_code"], "a1")


async def test_a_refused_handshake_raises_its_status(session: _Session) -> None:
    session.refuse = 401
    stream = _stt(session).stream(conn_options=RETRY)

    with pytest.raises(APIStatusError) as e:
        await stream.__anext__()

    assert (e.value.status_code, e.value.request_id, len(session.requests)) == (401, "a1", 1)
    assert "HTTP 401" in e.value.message


async def test_a_handshake_that_hangs_times_out_and_can_be_cancelled(session: _Session) -> None:
    session.hang = True
    stream = _stt(session).stream(conn_options=APIConnectOptions(max_retry=0, timeout=3))
    with pytest.raises(APITimeoutError):
        await stream.__anext__()

    stream = _stt(session).stream()
    await wait_until(lambda: len(session.requests) == 2)
    async with asyncio.timeout(1):
        await stream.aclose()


async def test_recognize_posts_a_wav_file(session: _Session) -> None:
    word = {"word": "Hi", "start": 0.1, "end": 0.3}
    channel = {"transcript": "Hi", "confidence": 0.8, "words": [word]}
    session.body = json.dumps(
        {"request_id": "r2", "duration": 1.0, "language": "en", "channels": [channel]}
    )

    await _stt(session, language=["en", "ta"]).recognize(SECOND)
    params = session.requests.pop()[1]["params"]
    assert params == {"model": "mayna-v1", "language": "multi", "languages": "en,ta"}

    event = await _stt(session).recognize(SECOND, language="en-IN")

    url, options = session.requests[0]
    assert url == "https://api.plivo.com/v1/Account/MA1/STT/"
    assert options["params"] == {"model": "mayna-v1", "language": "en-IN"}
    assert options["headers"] == {**HEADERS, "Content-Type": "audio/wav"}
    assert options["data"].startswith(b"RIFF")
    data = event.alternatives[0]
    assert (event.request_id, data.text, data.words, data.end_time) == ("r2", "Hi", ["Hi"], 1.0)


@pytest.mark.parametrize(("status", "body"), [(503, "<html>"), (429, '["slow down"]'), (400, "{}")])
async def test_recognize_errors_keep_the_status(session: _Session, status: int, body: str) -> None:
    session.status, session.body = status, body

    with pytest.raises(APIStatusError) as e:
        await _stt(session)._recognize_impl(SECOND, conn_options=APIConnectOptions())

    assert (e.value.status_code, e.value.request_id) == (status, "a1")
    assert "None" not in e.value.message


async def test_recognize_with_no_time_left_sends_nothing(session: _Session) -> None:
    with pytest.raises(APITimeoutError):
        await _stt(session)._recognize_impl(SECOND, conn_options=APIConnectOptions(timeout=0))

    assert not session.requests


async def test_keyterms_are_sent_on_streams_and_recognize(session: _Session) -> None:
    speech_to_text = _stt(session, keyterms=["Siobhan", "Koramangala"])
    stream = speech_to_text.stream()
    await wait_until(lambda: len(session.sockets) == 1)
    assert session.requests[0][1]["params"]["keyterm"] == "Siobhan,Koramangala"

    speech_to_text.update_options(keyterms="Velachery")
    await wait_until(lambda: len(session.sockets) == 2)
    assert session.requests[1][1]["params"]["keyterm"] == "Velachery"
    await stream.aclose()

    session.body = json.dumps({"language": "en", "channels": [{"transcript": "Hi"}]})
    await speech_to_text.recognize(SECOND)
    assert session.requests[2][1]["params"]["keyterm"] == "Velachery"


@pytest.mark.parametrize("language", [[], ["en", "hi", "ta", "te", "kn"], "multi", ["multi"]])
def test_a_language_list_takes_one_to_four_languages(session: _Session, language: Any) -> None:
    with pytest.raises(ValueError, match="up to 4"):
        _stt(session, language=language)
    speech_to_text = _stt(session, language="hi")
    with pytest.raises(ValueError, match="up to 4"):
        speech_to_text.update_options(model="other", language=language)
    assert (speech_to_text.model, speech_to_text._opts.languages) == ("mayna-v1", ["hi"])


async def test_recognize_of_a_list_takes_its_first_language_for_multi(session: _Session) -> None:
    session.body = json.dumps({"language": "multi", "channels": [{"transcript": "Hi"}]})

    event = await _stt(session, language=["ta", "en"]).recognize(SECOND)

    assert event.alternatives[0].language == "ta"


async def test_leading_punctuation_leaves_the_text_and_its_words(session: _Session) -> None:
    stream, ws = await _open(session)
    words = [{"word": ","}, {"word": "hello"}]

    ws.respond(_results(", hello", final=True, words=words))
    data = (await _finish(stream))[1].alternatives[0]

    assert (data.text, data.words) == ("hello", ["hello"])
