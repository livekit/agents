import asyncio
import base64
import json
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    stt as agents_stt,
)
from livekit.plugins import klassifier
from livekit.plugins.klassifier import stt as klassifier_stt
from livekit.plugins.klassifier.stt import _parse_transcript, _SegmentTracker

from .conftest import make_frame

NO_RETRY = APIConnectOptions(max_retry=0, retry_interval=0, timeout=5)
EV = agents_stt.SpeechEventType


@pytest.fixture
async def http():
    async with aiohttp.ClientSession() as session:
        yield session


# ---------------------------------------------------------------- batch


async def test_recognize_posts_wav_form(http):
    seen = {}

    async def handler(request: web.Request) -> web.Response:
        seen["key"] = request.headers.get("NEV-API-KEY")
        seen["accept"] = request.headers.get("Accept")
        form = await request.post()
        seen["fields"] = {k: v for k, v in form.items() if k != "audioFile"}
        audio = form["audioFile"]
        seen["audio_head"] = audio.file.read(4)
        seen["filename"] = audio.filename
        return web.json_response(
            {
                "language": "tr",
                "segments": [
                    {
                        "start": 0.1,
                        "end": 1.2,
                        "speaker": "SPEAKER_00",
                        "text": " Merhaba",
                        "words": [{"word": "Merhaba", "score": 0.9}],
                    },
                    {
                        "start": 1.3,
                        "end": 2.0,
                        "speaker": "SPEAKER_00",
                        "text": "nasılsın?",
                        "words": [{"word": "nasılsın?", "score": 0.7}],
                    },
                ],
                "word_segments": [],
            }
        )

    app = web.Application()
    app.router.add_post("/klassifier/tts/file-transcribe", handler)
    server = TestServer(app)
    await server.start_server()
    try:
        stt = klassifier.STT(
            language="tr",
            api_key="test-key",
            base_url=str(server.make_url("/klassifier")),
            http_session=http,
        )
        ev = await stt.recognize([make_frame(0.5, 16000)], conn_options=NO_RETRY)
    finally:
        await server.close()

    assert seen["key"] == "test-key"
    assert seen["accept"] == "application/json"
    assert seen["audio_head"] == b"RIFF"
    assert seen["filename"] == "audio.wav"
    assert seen["fields"]["language"] == "tr"
    assert seen["fields"]["modelName"] == "large-v2"
    assert seen["fields"]["fileExtension"] == "audio/wav"
    assert seen["fields"]["diarization"] == "false"
    assert ev.type == EV.FINAL_TRANSCRIPT
    alt = ev.alternatives[0]
    assert alt.text == "Merhaba nasılsın?"
    assert alt.language == "tr"
    assert (alt.start_time, alt.end_time) == (0.1, 2.0)
    assert alt.confidence == pytest.approx(0.8)
    assert alt.speaker_id == "SPEAKER_00"


async def test_recognize_client_error(http):
    async def handler(request: web.Request) -> web.Response:
        return web.Response(status=401, text="bad key")

    app = web.Application()
    app.router.add_post("/klassifier/tts/file-transcribe", handler)
    server = TestServer(app)
    await server.start_server()
    try:
        stt = klassifier.STT(
            api_key="k", base_url=str(server.make_url("/klassifier")), http_session=http
        )
        with pytest.raises(APIStatusError) as err:
            await stt.recognize([make_frame(0.1, 16000)], conn_options=NO_RETRY)
    finally:
        await server.close()
    assert err.value.status_code == 401


def test_parse_documented_xml():
    xml = """<AudioTranscriptDTO><language>en</language><segments><segments>
        <start>14.375</start><end>18.495</end><speaker>SPEAKER_00</speaker>
        <text> Lagos State</text></segments></segments></AudioTranscriptDTO>"""
    data = _parse_transcript(xml)
    assert data["language"] == "en"
    assert data["segments"][0]["text"] == " Lagos State"


# ---------------------------------------------------------------- streaming


class FakeSocket:
    """Stands in for socketio.AsyncClient and plays the Klassifier server."""

    instances: list["FakeSocket"] = []
    script: str = "ok"

    def __init__(self, **kwargs):
        self.handlers = {}
        self.emitted: list[tuple[str, object]] = []
        self.connected = False
        self.url = None
        self.transports = None
        self.pcm_chunks = 0
        # the Engine.IO client: no read loop, as if the transport stayed open
        self.eio = SimpleNamespace(read_loop_task=None, ws=None)
        FakeSocket.instances.append(self)

    def on(self, event, handler):
        self.handlers[event] = handler

    async def connect(self, url, transports=None, wait_timeout=1, **kwargs):
        if FakeSocket.script == "unreachable":
            raise klassifier_stt.socketio.exceptions.ConnectionError("refused")
        self.url, self.transports, self.connected = url, transports, True

    def get_sid(self, namespace=None):
        return "abc123"

    def _fire(self, event, data):
        asyncio.get_running_loop().call_soon(
            lambda: asyncio.ensure_future(self.handlers[event](data))
        )

    def _transcript(self, segments):
        self._fire(
            "solo.transcript",
            {
                "originalText": json.dumps({"segments": segments}),
                "roomId": "solo_abc123",
                "totalTime": "00:01",
            },
        )

    async def emit(self, event, data=None):
        self.emitted.append((event, data))
        if event == "join.room":
            if FakeSocket.script == "no_credit":
                self._fire("room.error", {"code": 402, "error": "Insufficient credit"})
            else:
                self._fire("room.status", {"status": "ready"})
        elif event == "solo.audio.pcm":
            self.pcm_chunks += 1
            if self.pcm_chunks == 3:
                self._transcript([{"start": 0.0, "end": 0.3, "text": "Hello", "completed": False}])
            elif self.pcm_chunks == 6:
                self._transcript(
                    [
                        {"start": 0.0, "end": 0.5, "text": "Hello there.", "completed": True},
                        {"start": 0.5, "end": 0.6, "text": "How", "completed": False},
                    ]
                )
            elif self.pcm_chunks == 9:
                self._transcript(
                    [
                        {"start": 0.0, "end": 0.5, "text": "Hello there.", "completed": True},
                        {"start": 0.5, "end": 0.9, "text": "How are you?", "completed": True},
                    ]
                )

    async def call(self, event, data=None, timeout=60):
        # leave.room asks for the server's acknowledgement
        self.emitted.append((event, data))

    async def disconnect(self):
        self.connected = False


@pytest.fixture
def fake_socket(monkeypatch):
    FakeSocket.instances = []
    FakeSocket.script = "ok"
    monkeypatch.setattr(klassifier_stt.socketio, "AsyncClient", FakeSocket)
    return FakeSocket


async def _collect(stream):
    events = []
    async for ev in stream:
        events.append(ev)
    return events


async def test_stream_sends_base64_pcm_and_emits_events(fake_socket):
    stt = klassifier.STT(language="en", api_key="secret", final_timeout=0.2)
    stream = stt.stream(conn_options=NO_RETRY)
    collector = asyncio.create_task(_collect(stream))
    for _ in range(10):  # 1 s of 48 kHz audio, resampled to 16 kHz by the stream
        stream.push_frame(make_frame(0.1, 48000))
        await asyncio.sleep(0.01)
    stream.end_input()
    events = await asyncio.wait_for(collector, 5)
    await stream.aclose()

    sock = fake_socket.instances[0]
    assert sock.url == "https://api.klassifier.com:9092?apiKey=secret"
    assert sock.transports == ["websocket"]

    name, join = sock.emitted[0]
    assert name == "join.room"
    assert join["roomId"] == "solo_abc123"
    assert join["connectionOptions"] == {
        "language": "en",
        "task": "transcribe",
        "multilingual": False,
        "use_vad": True,
    }

    pcm = [data for name, data in sock.emitted if name == "solo.audio.pcm"]
    assert all(isinstance(p, str) for p in pcm)  # never binary
    sizes = [len(base64.b64decode(p)) for p in pcm]
    assert all(s == 3200 for s in sizes[:-1])  # 100 ms of 16 kHz 16-bit mono
    assert sum(sizes) == pytest.approx(32000, abs=3200)

    assert sock.emitted[-1] == ("leave.room", {"roomId": "solo_abc123"})
    assert not sock.connected

    speech = [(e.type, e.alternatives[0].text if e.alternatives else None) for e in events]
    speech = [s for s in speech if s[0] != EV.RECOGNITION_USAGE]
    assert speech == [
        (EV.START_OF_SPEECH, None),
        (EV.INTERIM_TRANSCRIPT, "Hello"),
        (EV.FINAL_TRANSCRIPT, "Hello there."),
        (EV.INTERIM_TRANSCRIPT, "How"),
        (EV.FINAL_TRANSCRIPT, "How are you?"),
        (EV.END_OF_SPEECH, None),
    ]
    usage = [e for e in events if e.type == EV.RECOGNITION_USAGE]
    assert sum(e.recognition_usage.audio_duration for e in usage) == pytest.approx(1.0, abs=0.1)
    finals = [e for e in events if e.type == EV.FINAL_TRANSCRIPT]
    assert all(e.alternatives[0].language == "en" for e in finals)


async def test_stream_refused_room_raises_status_error(fake_socket):
    fake_socket.script = "no_credit"
    stt = klassifier.STT(api_key="secret")
    stream = stt.stream(conn_options=NO_RETRY)
    stream.push_frame(make_frame(0.1, 16000))
    with pytest.raises(APIStatusError) as err:
        await asyncio.wait_for(_collect(stream), 5)
    await stream.aclose()
    assert err.value.status_code == 402
    assert not err.value.retryable
    assert fake_socket.instances[0].emitted[-1][0] == "leave.room"


async def test_stream_connect_failure_is_retried_then_raised(fake_socket):
    fake_socket.script = "unreachable"
    stt = klassifier.STT(api_key="secret")
    stream = stt.stream(conn_options=APIConnectOptions(max_retry=1, retry_interval=0, timeout=5))
    stream.push_frame(make_frame(0.1, 16000))
    with pytest.raises(APIConnectionError):
        await asyncio.wait_for(_collect(stream), 5)
    await stream.aclose()
    assert len(fake_socket.instances) == 2  # one retry


def test_segment_tracker_reports_each_completed_segment_once():
    tracker = _SegmentTracker()
    finals, interim = tracker.update(
        [
            {"start": 0, "end": 1, "text": "One.", "completed": True},
            {"start": 1, "end": 2, "text": "Tw", "completed": False},
        ]
    )
    assert [s.text for s in finals] == ["One."]
    assert [s.text for s in interim] == ["Tw"]
    # resent array: the completed segment again (server keys by raw_start + text)
    finals, interim = tracker.update(
        [
            {"start": 0, "end": 1, "text": "One.", "completed": True, "raw_start": 0.2},
            {"start": 1, "end": 2.5, "text": "Two.", "completed": True},
        ]
    )
    assert [s.text for s in finals] == ["Two."]
    assert interim == []
