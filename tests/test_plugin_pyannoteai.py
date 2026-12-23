"""Unit tests for the pyannoteAI plugin: ``DiarizationAdapter`` against a local scripted Live-1
server, with batch and streaming-only wrapped STTs and ``MultiSpeakerAdapter``."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import aiohttp
import numpy as np
import pytest
import pytest_asyncio
from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    stt,
)
from livekit.agents.metrics import STTMetrics
from livekit.agents.utils import AudioBuffer
from livekit.plugins import pyannoteai
from livekit.plugins.pyannoteai.diarization import DiarizationStream

pytestmark = [pytest.mark.unit, pytest.mark.plugin("pyannoteai")]

CHUNK_BYTES = 6400  # 100 ms of 16 kHz float32
FAST = APIConnectOptions(max_retry=0, retry_interval=0.0, timeout=5.0)
Turn = tuple[str, float, float]


class FakeLive1:
    """A scripted Live-1: reports each (speaker, start, end) turn once enough audio has arrived,
    sends heartbeats, and closes idle sockets like the real service."""

    def __init__(
        self,
        turns: list[Turn],
        idle_timeout: float | None = None,
        drop_first_after: int | None = None,
        stall_first_after: int | None = None,
        first_turns: list[Turn] | None = None,
        error_first: str | None = None,
        close_at_end: bool = True,
    ) -> None:
        self.turns = turns
        self.idle_timeout = idle_timeout
        self.drop_first_after = drop_first_after  # first socket: close after this many chunks
        self.stall_first_after = stall_first_after  # first socket: go silent, without closing
        self.first_turns = first_turns or []  # what a first socket that fails reports before it
        self.error_first = error_first  # every socket: send this error event first
        self.close_at_end = close_at_end  # close the socket after end_of_stream, like Live-1
        self.chunks = 0  # audio chunks received, keepalive silence included
        self.sockets = 0
        self.reconnected = asyncio.Event()
        self.bad_chunks = 0
        self.closed_idle = False
        self.created: list[dict[str, Any]] = []
        self.fail_with: int | None = None

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/v1/live", self._create)
        app.router.add_get("/ws", self._ws)
        return app

    async def _create(self, request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == "Bearer test-key"
        if self.fail_with:
            return web.json_response({"message": "nope"}, status=self.fail_with)
        self.created.append(await request.json())
        return web.json_response({"id": "s1", "url": f"ws://{request.host}/ws"})

    async def _ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.sockets += 1
        if self.error_first:
            await ws.send_str(json.dumps({"type": "error", "message": self.error_first}))
        fail_after = (
            (self.drop_first_after or self.stall_first_after) if self.sockets == 1 else None
        )
        if self.sockets > 1:
            self.reconnected.set()
        turns = self.first_turns if fail_after else self.turns
        events = sorted(
            [(s, "diarization_speaker_start", spk) for spk, s, _ in turns]
            + [(e, "diarization_speaker_end", spk) for spk, _, e in turns]
        )
        audio_t, next_heartbeat, chunks = 0.0, 0.5, 0

        async def send(t: float, kind: str, speaker: str) -> None:
            await ws.send_str(
                json.dumps({"type": kind, "data": {"timestamp": t, "speaker": speaker}})
            )

        while True:
            try:
                msg = await ws.receive(timeout=self.idle_timeout)
            except asyncio.TimeoutError:
                self.closed_idle = True
                await ws.close()
                break
            if msg.type == WSMsgType.BINARY:
                self.bad_chunks += len(msg.data) != CHUNK_BYTES
                self.chunks += 1
                chunks += 1
                audio_t += 0.1
                while events and events[0][0] <= audio_t - 0.2:  # reported 0.2 s late
                    await send(*events.pop(0))
                if audio_t >= next_heartbeat:
                    data = {"stream_duration": audio_t, "last_predicted_timestamp": audio_t - 0.2}
                    await ws.send_str(json.dumps({"type": "heartbeat", "data": data}))
                    next_heartbeat += 0.5
                if chunks == fail_after:
                    if self.stall_first_after:  # nothing is read, sent or answered, even pings
                        await self.reconnected.wait()
                    else:
                        await ws.close()  # like a network drop: no end-of-stream
                    break
            elif msg.type == WSMsgType.TEXT and json.loads(msg.data)["type"] == "end_of_stream":
                for event in events:
                    await send(*event)
                if self.close_at_end:
                    await ws.close()
                else:
                    await ws.receive()  # stays open until the client closes it
                break
            else:
                break
        return ws


class DurationSTT(stt.STT):
    """A batch STT that transcribes a turn as its duration, so tests can check the cut."""

    def __init__(self, delay: float = 0.0) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        self.delay = delay  # how long a request takes

    async def _recognize_impl(
        self, buffer: AudioBuffer, *, language: Any, conn_options: APIConnectOptions
    ) -> stt.SpeechEvent:
        await asyncio.sleep(self.delay)
        frame = rtc.combine_audio_frames(buffer)
        seconds = frame.samples_per_channel / frame.sample_rate
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language="en", text=f"{seconds:.1f}s")],
        )


class LoudnessSTT(stt.STT):
    """A batch STT that says whether the turn it got is speech or silence, to check the cut."""

    def __init__(self, fail_first: bool = False) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        self.fail_first = fail_first
        self.calls = 0

    async def _recognize_impl(
        self, buffer: AudioBuffer, *, language: Any, conn_options: APIConnectOptions
    ) -> stt.SpeechEvent:
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise RuntimeError("STT failed")
        frame = rtc.combine_audio_frames(buffer)
        loud = np.abs(np.frombuffer(frame.data, dtype=np.int16)).mean() > 1000
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language="en", text="speech" if loud else "silence")],
        )


class SpokenSTT(stt.STT):
    """A batch STT that transcribes a turn as the seconds of non-silent audio it got, to check
    that other speakers' audio is left out of it."""

    def __init__(self) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))

    async def _recognize_impl(
        self, buffer: AudioBuffer, *, language: Any, conn_options: APIConnectOptions
    ) -> stt.SpeechEvent:
        frame = rtc.combine_audio_frames(buffer)
        spoken = np.count_nonzero(np.frombuffer(frame.data, dtype=np.int16)) / frame.sample_rate
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language="en", text=f"{spoken:.3f}")],
        )


class StreamingOnlySTT(stt.STT):
    """A streaming-only STT (like LiveKit Inference): one final per 0.5 s of audio pushed."""

    def __init__(self) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True, interim_results=False, offline_recognize=False
            )
        )

    async def _recognize_impl(
        self, buffer: AudioBuffer, *, language: Any, conn_options: APIConnectOptions
    ) -> stt.SpeechEvent:
        raise NotImplementedError

    def stream(
        self, *, language: Any = None, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> stt.RecognizeStream:
        return _CountingStream(stt=self, conn_options=conn_options)


class _CountingStream(stt.RecognizeStream):
    def __init__(self, *, stt: stt.STT, conn_options: APIConnectOptions) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=16000)

    async def _run(self) -> None:
        samples = 0
        async for item in self._input_ch:
            if isinstance(item, rtc.AudioFrame):
                samples += item.samples_per_channel
        for i in range(max(1, round(samples / 8000))):
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                    alternatives=[stt.SpeechData(language="en", text=f"part{i}", confidence=0.9)],
                )
            )


@pytest_asyncio.fixture
async def http() -> AsyncIterator[aiohttp.ClientSession]:
    async with aiohttp.ClientSession() as session:
        yield session


async def transcribe(
    live1: FakeLive1,
    http: aiohttp.ClientSession,
    *,
    wrapped: stt.STT | None = None,
    wrap: Any = None,
    seconds: float = 6.0,
    gap_at: float | None = None,
    gap: float = 0.0,
    silent_until: float = 0.0,
    conn_options: APIConnectOptions = FAST,
    **options: Any,
) -> list[stt.SpeechData]:
    server = TestServer(live1.app())
    await server.start_server()
    try:
        adapter = pyannoteai.DiarizationAdapter(
            stt=wrapped or DurationSTT(),
            api_key="test-key",
            base_url=str(server.make_url("/v1/live")),
            http_session=http,
            **{"merge_gap": 0.0, "pad": 0.0, **options},
        )
        model = wrap(adapter) if wrap else adapter
        stream = model.stream(conn_options=conn_options)
        rate = 48000
        tone = (np.sin(np.arange(int(seconds * rate)) / 7) * 8000).astype(np.int16)
        tone[: int(silent_until * rate)] = 0
        step = rate // 50  # 20 ms frames, like a LiveKit track
        for i in range(0, len(tone), step):
            if gap_at is not None and i == int(gap_at * rate):
                await asyncio.sleep(gap)  # no audio at all, like a muted track
            frame = tone[i : i + step]
            stream.push_frame(rtc.AudioFrame(frame.tobytes(), rate, 1, len(frame)))
            await asyncio.sleep(0)
        stream.end_input()
        events = [ev async for ev in stream]
        await stream.aclose()
    finally:
        await server.close()
    return [
        e.alternatives[0]
        for e in events
        if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT and e.alternatives[0].text
    ]


async def test_transcripts_carry_live1_speaker_labels(http: aiohttp.ClientSession) -> None:
    live1 = FakeLive1(
        [("SPEAKER_00", 0.2, 1.6), ("SPEAKER_01", 1.8, 3.4), ("SPEAKER_00", 4.0, 5.5)]
    )
    finals = await transcribe(live1, http)
    assert [(f.speaker_id, f.text) for f in finals] == [
        ("SPEAKER_00", "1.4s"),
        ("SPEAKER_01", "1.6s"),
        ("SPEAKER_00", "1.5s"),
    ]
    assert live1.bad_chunks == 0  # 48 kHz frames re-chunked into exact 100 ms at 16 kHz
    assert live1.created == [{"heartbeat": {"enabled": True, "interval": 500}}]


async def test_a_speaker_resuming_within_merge_gap_continues_the_turn(
    http: aiohttp.ClientSession,
) -> None:
    live1 = FakeLive1(
        [("SPEAKER_00", 0.5, 1.5), ("SPEAKER_00", 1.8, 2.0), ("SPEAKER_01", 3.0, 4.0)]
    )
    finals = await transcribe(live1, http, merge_gap=1.0)
    assert [(f.speaker_id, f.text) for f in finals] == [
        ("SPEAKER_00", "1.5s"),
        ("SPEAKER_01", "1.0s"),
    ]


async def test_short_turns_are_not_transcribed(http: aiohttp.ClientSession) -> None:
    live1 = FakeLive1([("SPEAKER_00", 0.2, 1.6), ("SPEAKER_01", 2.0, 2.1)])
    finals = await transcribe(live1, http)
    assert [f.speaker_id for f in finals] == ["SPEAKER_00"]


async def test_streaming_only_stt_gets_one_stream_per_turn(http: aiohttp.ClientSession) -> None:
    live1 = FakeLive1([("SPEAKER_00", 0.5, 2.0), ("SPEAKER_01", 3.0, 4.0)])
    finals = await transcribe(live1, http, wrapped=StreamingOnlySTT())
    assert [(f.speaker_id, f.text) for f in finals] == [
        ("SPEAKER_00", "part0 part1 part2"),
        ("SPEAKER_01", "part0 part1"),
    ]


async def test_works_with_multispeaker_adapter(http: aiohttp.ClientSession) -> None:
    live1 = FakeLive1([("SPEAKER_00", 0.2, 2.0), ("SPEAKER_01", 2.5, 4.0)])

    def wrap(adapter: pyannoteai.DiarizationAdapter) -> stt.MultiSpeakerAdapter:
        return stt.MultiSpeakerAdapter(stt=adapter, background_format="[bg {speaker_id}] {text}")

    finals = await transcribe(live1, http, wrap=wrap)
    assert finals[0].speaker_id == "SPEAKER_00" and finals[0].is_primary_speaker is True
    assert finals[-1].speaker_id == "SPEAKER_01" and finals[-1].text.startswith("[bg SPEAKER_01]")


async def test_silence_keeps_the_session_open_while_no_audio_arrives(
    http: aiohttp.ClientSession,
) -> None:
    # The scripted server closes after 0.08 s without audio (Live-1: 5 s); the input pauses 0.12 s.
    live1 = FakeLive1([("SPEAKER_00", 0.2, 1.6), ("SPEAKER_01", 2.5, 3.5)], idle_timeout=0.08)
    finals = await transcribe(
        live1, http, seconds=4.0, gap_at=2.0, gap=0.12, keepalive_interval=0.02
    )
    assert not live1.closed_idle
    assert [f.speaker_id for f in finals] == ["SPEAKER_00", "SPEAKER_01"]


async def test_live1_error_events_are_logged_not_fatal(http: aiohttp.ClientSession) -> None:
    live1 = FakeLive1([("SPEAKER_00", 0.2, 1.6)], error_first="something went wrong")
    finals = await transcribe(live1, http, seconds=2.0)
    assert [f.speaker_id for f in finals] == ["SPEAKER_00"]


async def test_a_failed_turn_is_skipped_and_the_stream_goes_on(
    http: aiohttp.ClientSession,
) -> None:
    live1 = FakeLive1([("SPEAKER_00", 0.2, 1.6), ("SPEAKER_01", 1.8, 3.4)])
    finals = await transcribe(live1, http, wrapped=LoudnessSTT(fail_first=True), seconds=4.0)
    assert [f.speaker_id for f in finals] == ["SPEAKER_01"]


async def test_turns_are_cut_from_the_right_audio_after_a_reconnect(
    http: aiohttp.ClientSession,
) -> None:
    # The first socket drops after 2 s of (silent) audio; the retry's Live-1 clock starts at 0,
    # so its turn at 0.5-2.0 s is speech that comes after the drop, not the silence before it.
    live1 = FakeLive1([("SPEAKER_00", 0.5, 2.0)], drop_first_after=20)
    retry_once = APIConnectOptions(max_retry=1, retry_interval=0.0, timeout=5.0)
    finals = await transcribe(
        live1, http, wrapped=LoudnessSTT(), seconds=5.0, silent_until=2.0, conn_options=retry_once
    )
    assert live1.sockets == 2
    assert [(f.speaker_id, f.text) for f in finals] == [("SPEAKER_00", "speech")]


class RetryAtOnce(APIConnectOptions):
    def _interval_for_retry(self, num_retries: int) -> float:
        return 0.0  # the default waits 0.1 s before the first retry


@pytest.mark.parametrize(
    ("failure", "ana_stops"),
    [("drop_first_after", 9.0), ("drop_first_after", 1.7), ("stall_first_after", 9.0)],
    ids=["dropped_while_talking", "dropped_just_after", "stalled"],
)
async def test_a_turn_cut_off_by_a_failed_connection_is_transcribed(
    http: aiohttp.ClientSession, failure: str, ana_stops: float
) -> None:
    # Live-1 fails 2 s in, before Ana's turn is committed: it closes, or goes silent without
    # closing. Her request is still running when the next connection reports Ben, and her
    # transcript still comes out, before his.
    live1 = FakeLive1([("BEN", 0.5, 2.0)], first_turns=[("ANA", 0.5, ana_stops)], **{failure: 20})
    options = RetryAtOnce(max_retry=1, timeout=5.0, liveness_timeout=0.03)
    stalled = failure == "stall_first_after"
    finals = await asyncio.wait_for(
        transcribe(
            live1,
            http,
            wrapped=DurationSTT(delay=0.03),
            conn_options=options,
            gap_at=2.2 if stalled else None,  # the rest of the input comes once it was noticed
            gap=0.15,
        ),
        3.0,
    )
    assert live1.sockets == 2
    ana, ben = finals
    assert (ana.speaker_id, ben.speaker_id, ben.text) == ("ANA", "BEN", "1.5s")
    assert ana.start_time == pytest.approx(0.5, abs=1e-3)
    assert ana.end_time >= min(ana_stops, 2.0) - 1e-3
    assert ben.start_time >= 2.5 - 1e-3  # counted from the start of the input, not the reconnect


async def test_a_turn_is_transcribed_when_the_last_retry_fails(
    http: aiohttp.ClientSession,
) -> None:
    live1 = FakeLive1([], first_turns=[("ANA", 0.5, 9.0)], drop_first_after=20)
    server = TestServer(live1.app())
    await server.start_server()
    events: list[stt.SpeechEvent] = []
    try:
        adapter = pyannoteai.DiarizationAdapter(
            stt=DurationSTT(delay=0.02),
            api_key="test-key",
            base_url=str(server.make_url("/v1/live")),
            http_session=http,
            keepalive_interval=0.01,  # keeps writing, so the drop is noticed at once
        )
        stream = adapter.stream(conn_options=FAST)  # no retries
        for _ in range(30):
            stream.push_frame(rtc.AudioFrame(bytes(3200), 16000, 1, 1600))
        with pytest.raises(APIConnectionError):
            async for ev in stream:
                events.append(ev)
        await stream.aclose()
    finally:
        await server.close()
    speech = [ev for ev in events if ev.type != stt.SpeechEventType.RECOGNITION_USAGE]
    assert [ev.type for ev in speech] == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.END_OF_SPEECH,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
    ]
    assert speech[-1].alternatives[0].speaker_id == "ANA"


async def test_reports_usage_of_live1_and_of_the_wrapped_stt(http: aiohttp.ClientSession) -> None:
    metrics: list[STTMetrics] = []

    def collect(adapter: pyannoteai.DiarizationAdapter) -> stt.STT:
        adapter.on("metrics_collected", metrics.append)
        return adapter

    live1 = FakeLive1([("SPEAKER_00", 0.2, 1.6), ("SPEAKER_01", 1.8, 3.4)])
    await transcribe(live1, http, wrap=collect)
    seconds: dict[str, float] = {}
    for m in metrics:
        provider = m.label.rpartition(".")[2]
        seconds[provider] = seconds.get(provider, 0.0) + m.audio_duration
    # Live-1 got the whole input, the wrapped STT only the two turns
    assert seconds == pytest.approx({"DiarizationAdapter": 6.0, "DurationSTT": 1.4 + 1.6}, abs=0.01)
    assert (
        sum(m.label.endswith("DiarizationAdapter") for m in metrics) == 3
    )  # per turn, and the end


async def test_closing_the_stream_reports_the_audio_sent(http: aiohttp.ClientSession) -> None:
    live1 = FakeLive1([])
    server = TestServer(live1.app())
    await server.start_server()
    wrapped = DurationSTT()
    metrics: list[STTMetrics] = []
    try:
        adapter = pyannoteai.DiarizationAdapter(
            stt=wrapped,
            api_key="test-key",
            base_url=str(server.make_url("/v1/live")),
            http_session=http,
        )
        adapter.on("metrics_collected", metrics.append)
        stream = adapter.stream(conn_options=FAST)
        for _ in range(10):
            stream.push_frame(rtc.AudioFrame(bytes(3200), 16000, 1, 1600))
        while live1.chunks < 10:
            await asyncio.sleep(0.001)
        await stream.aclose()
        assert sum(m.audio_duration for m in metrics) == pytest.approx(1.0)

        await adapter.aclose()
        metrics.clear()
        await wrapped.recognize(rtc.AudioFrame(bytes(3200), 16000, 1, 1600))
        assert metrics == []  # a closed adapter no longer listens to the STT it wrapped
    finally:
        await server.close()


async def test_padding_leaves_out_the_neighbouring_speaker(http: aiohttp.ClientSession) -> None:
    # Ben starts 0.1 s after Ana stops, inside the 0.25 s padding of both turns.
    live1 = FakeLive1([("ANA", 0.2, 1.5), ("BEN", 1.6, 3.0)])
    finals = await transcribe(live1, http, wrapped=SpokenSTT(), seconds=4.0, pad=0.25)
    spoken = {f.speaker_id: float(f.text) for f in finals}
    assert spoken["ANA"] == pytest.approx(1.6, abs=0.01)  # 0-1.75 s, less Ben's 1.6-1.75 s
    assert spoken["BEN"] == pytest.approx(1.75, abs=0.01)  # 1.35-3.25 s, less Ana's 1.35-1.5 s


async def test_a_merged_turn_leaves_out_an_interjection(http: aiohttp.ClientSession) -> None:
    # Ana pauses for 0.5 s, Ben says something short, and Ana carries on: one turn for Ana.
    live1 = FakeLive1([("ANA", 0.2, 1.0), ("BEN", 1.1, 1.45), ("ANA", 1.5, 2.5)])
    finals = await transcribe(live1, http, wrapped=SpokenSTT(), seconds=3.5, merge_gap=0.6)
    spoken = {f.speaker_id: float(f.text) for f in finals}
    assert spoken["ANA"] == pytest.approx(2.3 - 0.35, abs=0.01)
    assert spoken["BEN"] == pytest.approx(0.35, abs=0.01)


async def test_the_short_end_of_a_long_turn_is_transcribed(http: aiohttp.ClientSession) -> None:
    # Split at max_turn, the last piece is shorter than min_turn but is not dropped.
    live1 = FakeLive1([("SPEAKER_00", 0.2, 1.5)])
    finals = await transcribe(live1, http, seconds=2.5, max_turn=1.0, min_turn=0.3)
    assert len(finals) == 2
    assert finals[1].end_time - finals[1].start_time < 0.3


async def test_the_pieces_of_a_long_turn_do_not_overlap(http: aiohttp.ClientSession) -> None:
    # Padded only where the speaker starts and stops: 0-1.75 s once, split in two pieces.
    live1 = FakeLive1([("SPEAKER_00", 0.2, 1.5)])
    finals = await transcribe(live1, http, wrapped=SpokenSTT(), seconds=2.5, max_turn=1.0, pad=0.25)
    assert len(finals) == 2
    assert sum(float(f.text) for f in finals) == pytest.approx(1.75, abs=0.02)


async def test_a_speaker_starting_after_a_split_is_left_out(http: aiohttp.ClientSession) -> None:
    # Ana's turn is split at 1.3 s, before Live-1 has reported Ben, who starts at 1.35 s.
    live1 = FakeLive1([("ANA", 0.2, 1.32), ("BEN", 1.35, 2.5)])
    finals = await transcribe(live1, http, wrapped=SpokenSTT(), seconds=3.5, max_turn=1.0, pad=0.25)
    ana = sum(float(f.text) for f in finals if f.speaker_id == "ANA")
    assert ana == pytest.approx(1.35, abs=0.02)  # 0-1.35 s: her speech and the gap before Ben


async def test_keepalive_silence_is_left_out_of_transcript_times(
    http: aiohttp.ClientSession,
) -> None:
    # The input pauses at 2.0 s; Live-1 gets silence meanwhile, so its clock runs ahead of the
    # input audio, which is what MultiSpeakerAdapter measures loudness on.
    live1 = FakeLive1([("SPEAKER_00", 0.2, 1.6), ("SPEAKER_01", 2.8, 3.8)])
    finals = await transcribe(
        live1, http, seconds=4.0, gap_at=2.0, gap=0.1, keepalive_interval=0.02
    )
    # silence Live-1 got: during the pause, plus under 0.1 s padding the last chunk (after both
    # turns, so not taken out of their times)
    silence = live1.chunks * 0.1 - 4.0
    first, second = finals
    assert (first.start_time, first.end_time) == pytest.approx((0.2, 1.6), abs=1e-3)
    assert 2.8 - silence <= second.start_time < 2.8 - silence + 0.1
    assert second.end_time - second.start_time == pytest.approx(1.0, abs=1e-3)


async def test_the_stream_ends_when_live1_does_not_close(http: aiohttp.ClientSession) -> None:
    live1 = FakeLive1([("SPEAKER_00", 0.2, 1.6)], close_at_end=False)
    quick = APIConnectOptions(
        max_retry=0, retry_interval=0.0, timeout=5.0, final_response_timeout=0.1
    )
    finals = await asyncio.wait_for(transcribe(live1, http, seconds=2.0, conn_options=quick), 3.0)
    assert [f.speaker_id for f in finals] == ["SPEAKER_00"]


async def test_a_chunk_that_failed_to_send_is_not_kept() -> None:
    # After a failed write, the retry's Live-1 clock starts at the next chunk sent: the stored
    # audio must not keep the failed one, or every cut after the retry is 100 ms off.
    class FlakySocket:
        def __init__(self) -> None:
            self.writes = 0

        async def send_bytes(self, data: bytes) -> None:
            self.writes += 1
            if self.writes == 2:
                raise ConnectionResetError

    stream: Any = SimpleNamespace(
        _audio=np.zeros(0, dtype=np.int16),
        _audio_start=0,
        _sent=0,
        _synthetic=[],
        _synthetic_at=[],
    )
    ws = FlakySocket()
    send = DiarizationStream._send_chunk
    a, b, c = (np.full(1600, n, dtype=np.int16) for n in (1, 2, 3))
    await send(stream, ws, a)  # type: ignore[arg-type]
    with pytest.raises(ConnectionResetError):
        await send(stream, ws, b)  # type: ignore[arg-type]
    await send(stream, ws, c)  # type: ignore[arg-type]
    assert stream._sent == 3200
    assert np.array_equal(stream._audio, np.concatenate([a, c]))


async def test_stream_creation_errors_are_api_status_errors(http: aiohttp.ClientSession) -> None:
    live1 = FakeLive1([])
    live1.fail_with = 402  # no active pyannoteAI subscription
    server = TestServer(live1.app())
    await server.start_server()
    try:
        adapter = pyannoteai.DiarizationAdapter(
            stt=DurationSTT(),
            api_key="test-key",
            base_url=str(server.make_url("/v1/live")),
            http_session=http,
        )
        stream = adapter.stream(conn_options=FAST)
        with pytest.raises(APIStatusError) as exc:
            async for _ in stream:
                pass
        assert exc.value.status_code == 402
        await stream.aclose()
    finally:
        await server.close()


def test_api_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYANNOTE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="PYANNOTE_API_KEY"):
        pyannoteai.DiarizationAdapter(stt=DurationSTT())


def test_reports_diarization_and_names_both_models() -> None:
    adapter = pyannoteai.DiarizationAdapter(stt=DurationSTT(), api_key="test-key")
    assert adapter.capabilities.diarization and adapter.capabilities.streaming
    assert adapter.provider == "pyannoteAI"
    assert adapter.model.startswith("live-1+")
