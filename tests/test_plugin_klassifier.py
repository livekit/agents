"""Klassifier STT and TTS against local fakes: no network calls to Klassifier."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import wave
from types import SimpleNamespace

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    Plugin,
    stt as agents_stt,
)
from livekit.plugins import klassifier
from livekit.plugins.klassifier import stt as klassifier_stt
from livekit.plugins.klassifier.stt import _parse_transcript, _SegmentTracker
from livekit.plugins.klassifier.tts import _sniff_mime_type

pytestmark = pytest.mark.unit

NO_RETRY = APIConnectOptions(max_retry=0, retry_interval=0, timeout=5)
EV = agents_stt.SpeechEventType


@pytest.fixture(autouse=True)
def _no_env_key(monkeypatch):
    monkeypatch.delenv("KLASSIFIER_API_KEY", raising=False)


@pytest.fixture
async def http():
    async with aiohttp.ClientSession() as session:
        yield session


def make_frame(seconds: float, sample_rate: int = 48000, freq: float = 440.0) -> rtc.AudioFrame:
    n = int(seconds * sample_rate)
    t = np.arange(n) / sample_rate
    samples = (np.sin(2 * np.pi * freq * t) * 8000).astype(np.int16)
    return rtc.AudioFrame(
        data=samples.tobytes(), sample_rate=sample_rate, num_channels=1, samples_per_channel=n
    )


def make_wav(seconds: float, sample_rate: int = 16000, streaming_header: bool = False) -> bytes:
    frame = make_frame(seconds, sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(frame.data.tobytes())
    data = bytearray(buf.getvalue())
    if streaming_header:
        # streamed WAV: sizes unknown up front
        data[4:8] = b"\xff\xff\xff\xff"
        data[40:44] = b"\xff\xff\xff\xff"
    return bytes(data)


async def _serve(path: str, handler) -> TestServer:
    app = web.Application()
    app.router.add_post(path, handler)
    server = TestServer(app)
    await server.start_server()
    return server


# ---------------------------------------------------------------- plugin


def test_plugin_registered():
    names = [p.package for p in Plugin.registered_plugins]
    assert "livekit.plugins.klassifier" in names


def test_api_key_required(monkeypatch):
    with pytest.raises(ValueError, match="KLASSIFIER_API_KEY"):
        klassifier.TTS()
    with pytest.raises(ValueError, match="KLASSIFIER_API_KEY"):
        klassifier.STT()
    monkeypatch.setenv("KLASSIFIER_API_KEY", "env-key")
    assert klassifier.TTS()._api_key == "env-key"
    stt = klassifier.STT()
    assert stt._api_key == "env-key"
    assert stt.capabilities.streaming and stt.capabilities.interim_results
    assert stt.provider == "Klassifier"


# ---------------------------------------------------------------- batch STT


async def test_recognize_posts_wav_form_and_keeps_speakers(http):
    seen = {}

    async def handler(request: web.Request) -> web.Response:
        seen["key"] = request.headers.get("NEV-API-KEY")
        seen["accept"] = request.headers.get("Accept")
        form = await request.post()
        seen["fields"] = {k: v for k, v in form.items() if k != "audioFile"}
        seen["audio_head"] = form["audioFile"].file.read(4)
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
                        "speaker": "SPEAKER_01",
                        "text": "nasılsın?",
                        "words": [{"word": "nasılsın?", "score": 0.7}],
                    },
                ],
            }
        )

    server = await _serve("/klassifier/tts/file-transcribe", handler)
    try:
        stt = klassifier.STT(
            language="tr-TR",
            diarization=True,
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
    assert seen["fields"]["language"] == "tr"  # the base code reaches the wire
    assert seen["fields"]["modelName"] == "large-v2"
    assert seen["fields"]["diarization"] == "true"
    assert ev.type == EV.FINAL_TRANSCRIPT
    alt = ev.alternatives[0]
    assert alt.text == "Merhaba nasılsın?"
    assert alt.language == "tr"
    assert (alt.start_time, alt.end_time) == (0.1, 2.0)
    assert alt.confidence == pytest.approx(0.8)
    assert alt.speaker_id is None  # two speakers: one id cannot describe them
    assert [(str(w), w.speaker_id, w.start_time, w.end_time) for w in alt.words] == [
        ("Merhaba", "SPEAKER_00", 0.1, 1.2),
        ("nasılsın?", "SPEAKER_01", 1.3, 2.0),
    ]


async def test_recognize_client_error(http):
    async def handler(request: web.Request) -> web.Response:
        return web.Response(status=401, text="bad key")

    server = await _serve("/klassifier/tts/file-transcribe", handler)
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


# ---------------------------------------------------------------- streaming STT


class FakeSocket:
    """Stands in for socketio.AsyncClient and plays the Klassifier server."""

    instances: list[FakeSocket] = []
    script: str = "ok"
    # "late_final": the final that arrives while leave.room is acknowledged; None: none does
    late_text: str | None = None
    # "slow_ack": seconds until leave.room is acknowledged
    ack_delay: float = 0.0

    def __init__(self, **kwargs):
        self.handlers = {}
        self.emitted: list[tuple[str, object]] = []
        self.connected = False
        self.url = None
        self.transports = None
        self.pcm_chunks = 0
        self.leave_acknowledged = False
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

    @staticmethod
    def _payload(segments) -> dict:
        return {"originalText": json.dumps({"segments": segments}), "roomId": "solo_abc123"}

    def _transcript(self, segments):
        self._fire("solo.transcript", self._payload(segments))

    async def emit(self, event, data=None):
        self.emitted.append((event, data))
        if event == "join.room":
            if FakeSocket.script == "no_credit":
                self._fire("room.error", {"code": 402, "error": "Insufficient credit"})
            else:
                self._fire("room.status", {"status": "ready"})
        elif event == "solo.audio.pcm":
            self.pcm_chunks += 1
            if FakeSocket.script == "garbled" and self.pcm_chunks == 2:
                self._fire("solo.transcript", {"originalText": '{"segments": [SECRET-WORDS'})
            elif (
                FakeSocket.script in ("late_final", "slow_ack", "dropped_while_leaving")
                and self.pcm_chunks == 2
            ):
                self._transcript(
                    [{"start": 0.0, "end": 0.4, "text": "Set a timer", "completed": False}]
                )
            elif FakeSocket.script == "ok":
                self._script_ok()

    def _script_ok(self):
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
        if event != "leave.room":
            return
        if FakeSocket.script == "late_final" and FakeSocket.late_text is not None:
            await asyncio.sleep(0.01)  # the acknowledgement is still awaited
            await self.handlers["solo.transcript"](
                self._payload(
                    [{"start": 0.0, "end": 0.9, "text": FakeSocket.late_text, "completed": True}]
                )
            )
        elif FakeSocket.script == "slow_ack":
            await asyncio.sleep(FakeSocket.ack_delay)
            # past the deadline: these words have been reported already
            await self.handlers["solo.transcript"](
                self._payload(
                    [{"start": 0.0, "end": 0.9, "text": "Set a timer", "completed": True}]
                )
            )
            self.leave_acknowledged = True
        elif FakeSocket.script == "dropped_while_leaving":
            self.connected = False
            await self.handlers["disconnect"]("transport error")
            raise klassifier_stt.socketio.exceptions.TimeoutError()

    async def disconnect(self):
        self.connected = False


@pytest.fixture
def fake_socket(monkeypatch):
    FakeSocket.instances = []
    FakeSocket.script = "ok"
    FakeSocket.late_text = None
    FakeSocket.ack_delay = 0.0
    monkeypatch.setattr(klassifier_stt.socketio, "AsyncClient", FakeSocket)
    return FakeSocket


async def _collect(stream):
    return [ev async for ev in stream]


def _speech(events):
    return [
        (e.type, e.alternatives[0].text if e.alternatives else None)
        for e in events
        if e.type != EV.RECOGNITION_USAGE
    ]


async def _run_stream(stream, frames: int = 10):
    collector = asyncio.create_task(_collect(stream))
    for _ in range(frames):  # 100 ms each, resampled to 16 kHz by the stream
        stream.push_frame(make_frame(0.1, 48000))
        await asyncio.sleep(0.01)
    stream.end_input()
    events = await asyncio.wait_for(collector, 5)
    await stream.aclose()
    return events


async def test_stream_sends_base64_pcm_and_emits_events(fake_socket):
    stt = klassifier.STT(language="en_us", api_key="secret", final_timeout=0.2)
    events = await _run_stream(stt.stream(conn_options=NO_RETRY))

    sock = fake_socket.instances[0]
    assert sock.url == "https://api.klassifier.com:9092?apiKey=secret"
    assert sock.transports == ["websocket"]
    name, join = sock.emitted[0]
    assert name == "join.room"
    assert join["roomId"] == "solo_abc123"
    assert join["connectionOptions"] == {
        "language": "en",  # "en_us" normalized, then its base code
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

    assert _speech(events) == [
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
    assert all(e.alternatives[0].language == "en-US" for e in finals)
    # live segments carry no scores: the default, not a made-up certainty
    assert all(e.alternatives[0].confidence == 0.0 for e in finals)


async def test_stream_refused_room_raises_status_error(fake_socket):
    fake_socket.script = "no_credit"
    stream = klassifier.STT(api_key="secret").stream(conn_options=NO_RETRY)
    stream.push_frame(make_frame(0.1, 16000))
    with pytest.raises(APIStatusError) as err:
        await asyncio.wait_for(_collect(stream), 5)
    await stream.aclose()
    assert err.value.status_code == 402
    assert not err.value.retryable
    assert fake_socket.instances[0].emitted[-1][0] == "leave.room"


async def test_stream_connect_failure_is_retried_then_raised(fake_socket):
    fake_socket.script = "unreachable"
    stream = klassifier.STT(api_key="secret").stream(
        conn_options=APIConnectOptions(max_retry=1, retry_interval=0, timeout=5)
    )
    stream.push_frame(make_frame(0.1, 16000))
    with pytest.raises(APIConnectionError):
        await asyncio.wait_for(_collect(stream), 5)
    await stream.aclose()
    assert len(fake_socket.instances) == 2  # one retry


async def test_unparsable_transcript_is_logged_without_its_text(fake_socket, caplog):
    # regression: the warning carried the raw payload, i.e. the user's words
    fake_socket.script = "garbled"
    stt = klassifier.STT(api_key="secret", final_timeout=0.1)
    with caplog.at_level(logging.DEBUG, logger="livekit.plugins.klassifier"):
        await _run_stream(stt.stream(conn_options=NO_RETRY), frames=4)
    warnings = [r for r in caplog.records if "unparsable" in r.getMessage()]
    assert warnings
    for record in caplog.records:
        assert "SECRET-WORDS" not in record.getMessage()
        assert "SECRET-WORDS" not in repr(vars(record))


@pytest.mark.parametrize(
    ("late_text", "expected"),
    [
        pytest.param("Set a timer", "Set a timer", id="identical"),
        pytest.param(
            "Set a timer for ten minutes", "Set a timer for ten minutes", id="with more words"
        ),
        pytest.param(None, "Set a timer", id="no final"),
    ],
)
async def test_final_while_leaving_replaces_the_pending_words(fake_socket, late_text, expected):
    # regression: a provider final arriving while leave.room is acknowledged was dropped (its
    # additional words were lost), or repeated the words already promoted to final
    fake_socket.script = "late_final"
    fake_socket.late_text = late_text
    stt = klassifier.STT(api_key="secret", final_timeout=0.1)
    events = await _run_stream(stt.stream(conn_options=NO_RETRY), frames=4)
    assert _speech(events) == [
        (EV.START_OF_SPEECH, None),
        (EV.INTERIM_TRANSCRIPT, "Set a timer"),
        (EV.FINAL_TRANSCRIPT, expected),
        (EV.END_OF_SPEECH, None),
    ]


async def test_slow_leave_acknowledgement_does_not_delay_the_final(fake_socket):
    # regression: the acknowledgement got a fresh timeout after the drain had used up
    # final_response_timeout, so the pending words were reported late
    fake_socket.script = "slow_ack"
    fake_socket.ack_delay = 1.0
    stream = klassifier.STT(api_key="secret", final_timeout=5.0).stream(
        conn_options=APIConnectOptions(
            max_retry=0, retry_interval=0, timeout=5, final_response_timeout=0.3
        )
    )
    events = []
    acknowledged_at_final = []

    async def collect() -> None:
        async for ev in stream:
            events.append(ev)
            if ev.type == EV.FINAL_TRANSCRIPT:
                acknowledged_at_final.append(fake_socket.instances[0].leave_acknowledged)

    collector = asyncio.create_task(collect())
    for _ in range(4):
        stream.push_frame(make_frame(0.1, 48000))
        await asyncio.sleep(0.01)
    stream.end_input()
    await asyncio.wait_for(collector, 5)
    await stream.aclose()

    assert acknowledged_at_final == [False]  # once, without waiting for the acknowledgement
    assert fake_socket.instances[0].leave_acknowledged  # the room is still left cleanly
    assert _speech(events) == [
        (EV.START_OF_SPEECH, None),
        (EV.INTERIM_TRANSCRIPT, "Set a timer"),
        (EV.FINAL_TRANSCRIPT, "Set a timer"),
        (EV.END_OF_SPEECH, None),
    ]


async def test_connection_dropped_while_leaving_is_not_a_failure(fake_socket):
    fake_socket.script = "dropped_while_leaving"
    stt = klassifier.STT(api_key="secret", final_timeout=0.1)
    events = await _run_stream(stt.stream(conn_options=NO_RETRY), frames=4)
    assert _speech(events)[-2:] == [
        (EV.FINAL_TRANSCRIPT, "Set a timer"),
        (EV.END_OF_SPEECH, None),
    ]
    assert len(fake_socket.instances) == 1
    leaves = [e for e in fake_socket.instances[0].emitted if e[0] == "leave.room"]
    assert len(leaves) == 1


async def test_update_options_reconnect_restarts_the_provider_clock(fake_socket):
    # regression: the new room's timeline was offset from the first room's start
    stt = klassifier.STT(api_key="secret", final_timeout=0.1)
    stream = stt.stream(conn_options=NO_RETRY)
    restarts = 0
    restart = stream._input_ch.restart_provider_clock

    def counting_restart() -> None:
        nonlocal restarts
        restarts += 1
        restart()

    stream._input_ch.restart_provider_clock = counting_restart
    collector = asyncio.create_task(_collect(stream))
    for i in range(8):
        if i == 4:
            stt.update_options(language="tr")
        stream.push_frame(make_frame(0.1, 48000))
        await asyncio.sleep(0.02)
    stream.end_input()
    await asyncio.wait_for(collector, 5)
    await stream.aclose()

    assert len(fake_socket.instances) == 2
    assert fake_socket.instances[1].emitted[0][1]["connectionOptions"]["language"] == "tr"
    assert restarts == 2  # once per room


def test_segment_tracker_reports_each_completed_segment_once():
    tracker = _SegmentTracker()
    finals, interim = tracker.update(
        [
            {"start": 0, "end": 1, "text": "One.", "completed": True, "raw_start": 0.2},
            {"start": 1, "end": 2, "text": "Tw", "completed": False},
        ]
    )
    assert [s.text for s in finals] == ["One."]
    assert [s.text for s in interim] == ["Tw"]
    # resent array: the completed segment again (keyed by the rounded raw_start + text)
    finals, interim = tracker.update(
        [
            {"start": 0, "end": 1, "text": "One.", "completed": True, "raw_start": 0.4},
            {"start": 1, "end": 2.5, "text": "Two.", "completed": True},
        ]
    )
    assert [s.text for s in finals] == ["Two."]
    assert interim == []


def test_segment_tracker_keeps_a_phrase_repeated_within_a_second():
    # regression: without raw_start the start was rounded to the second, so the second
    # "No." (0.58 s and 1.30 s both round to 1) was dropped
    tracker = _SegmentTracker()
    segments = [
        {"start": 0.58, "end": 0.9, "text": "No.", "completed": True},
        {"start": 1.30, "end": 1.6, "text": "No.", "completed": True},
    ]
    finals, _ = tracker.update(segments)
    assert [(s.start, s.text) for s in finals] == [(0.58, "No."), (1.30, "No.")]
    finals, _ = tracker.update(segments)  # replayed: reported once only
    assert finals == []


# ---------------------------------------------------------------- TTS


async def test_synthesize_streamed_wav_is_resampled(http):
    seen = {}
    wav = make_wav(0.5, sample_rate=16000, streaming_header=True)

    async def handler(request: web.Request) -> web.StreamResponse:
        seen["key"] = request.headers.get("NEV-API-KEY")
        seen["body"] = await request.json()
        resp = web.StreamResponse(headers={"Content-Type": "application/octet-stream"})
        await resp.prepare(request)
        for i in range(0, len(wav), 1000):  # chunked, header split across writes
            await resp.write(wav[i : i + 1000])
        await resp.write_eof()
        return resp

    server = await _serve("/klassifier/tts/generate-stream", handler)
    try:
        tts = klassifier.TTS(
            voice="sarah",
            language="en_us",
            speed=1.1,
            api_key="test-key",
            base_url=str(server.make_url("/klassifier")),
            http_session=http,
        )
        frame = await tts.synthesize("hello. how are you?", conn_options=NO_RETRY).collect()
    finally:
        await server.close()

    assert seen["key"] == "test-key"
    assert seen["body"] == {
        "text": "hello. how are you?",
        "voice": "sarah",
        "target_language": "en-US",  # normalized
        "tts_type": "voicifier",
        "speed": 1.1,
    }
    assert frame.sample_rate == 24000
    assert frame.num_channels == 1
    assert frame.duration == pytest.approx(0.5, abs=0.03)


async def test_tts_client_error_is_not_retried_and_server_error_is(http):
    calls = 0
    wav = make_wav(0.2)

    async def handler(request: web.Request) -> web.Response:
        nonlocal calls
        calls += 1
        body = await request.json()
        if body["text"] == "no credit":
            return web.Response(status=402, text="no credit")
        if calls == 2:
            return web.Response(status=500, text="boom")
        return web.Response(body=wav, content_type="application/octet-stream")

    server = await _serve("/klassifier/tts/generate-stream", handler)
    retry = APIConnectOptions(max_retry=2, retry_interval=0)
    try:
        tts = klassifier.TTS(
            api_key="k", base_url=str(server.make_url("/klassifier")), http_session=http
        )
        with pytest.raises(APIStatusError) as err:
            await tts.synthesize("no credit", conn_options=retry).collect()
        assert err.value.status_code == 402
        assert not err.value.retryable
        assert calls == 1
        frame = await tts.synthesize("hi", conn_options=retry).collect()
    finally:
        await server.close()
    assert calls == 3  # the 500 was retried
    assert frame.duration == pytest.approx(0.2, abs=0.03)


async def test_tts_empty_answer_is_a_connection_error(http):
    async def handler(request: web.Request) -> web.Response:
        return web.Response(body=b"", content_type="application/octet-stream")

    server = await _serve("/klassifier/tts/generate-stream", handler)
    try:
        tts = klassifier.TTS(
            api_key="k", base_url=str(server.make_url("/klassifier")), http_session=http
        )
        with pytest.raises(APIConnectionError):
            await tts.synthesize("hi", conn_options=NO_RETRY).collect()
    finally:
        await server.close()


def test_sniff_mime_type():
    assert _sniff_mime_type(make_wav(0.01)[:12]) == "audio/wav"
    assert _sniff_mime_type(b"ID3\x04\x00\x00\x00\x00\x00\x00\x00\x00") == "audio/mpeg"
    assert _sniff_mime_type(b"\xff\xfb\x90\x64" + b"\x00" * 8) == "audio/mpeg"
    assert _sniff_mime_type(b"OggS" + b"\x00" * 8) == "audio/ogg"
    assert _sniff_mime_type(b"\x00" * 12, "audio/aac") == "audio/aac"
    assert _sniff_mime_type(b"\x00" * 12, "application/octet-stream") == "application/octet-stream"


def test_tts_update_options():
    tts = klassifier.TTS(api_key="k")
    tts.update_options(voice="john", language="tr_tr", speed=0.9)
    assert (tts._opts.voice, tts._opts.language, tts._opts.speed) == ("john", "tr-TR", 0.9)
