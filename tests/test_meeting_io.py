from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from unittest.mock import MagicMock

import numpy as np
import pytest

from livekit import rtc
from livekit.agents import utils
from livekit.agents.beta.meeting import (
    MeetingAudioFormat,
    MeetingChatMessage,
    MeetingConnection,
    MeetingEndedEvent,
    MeetingIO,
    MeetingParticipant,
    ParticipantAudio,
)
from livekit.agents.beta.meeting._audio import _MeetingAudioInput, _MeetingAudioOutput

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

LEAD = 0.2


class FakeMeetingConnection(MeetingConnection):
    def __init__(self, *, sample_rate: int = 16000, self_id: str | None = None) -> None:
        super().__init__()
        self._fmt = MeetingAudioFormat(sample_rate=sample_rate)
        self._self_id = self_id
        self.audio_ch = utils.aio.Chan[ParticipantAudio]()
        self.played: list[tuple[float, rtc.AudioFrame]] = []
        self.cleared = 0
        self.chats: list[tuple[str, MeetingParticipant | None]] = []
        self.connected = False
        self.closed = False

    @property
    def output_format(self) -> MeetingAudioFormat:
        return self._fmt

    @property
    def self_participant_id(self) -> str | None:
        return self._self_id

    async def connect(self) -> None:
        self.connected = True

    def participant_audio(self) -> AsyncIterator[ParticipantAudio]:
        return self.audio_ch.__aiter__()

    async def play_audio(self, frame: rtc.AudioFrame) -> None:
        self.played.append((asyncio.get_running_loop().time(), frame))

    async def clear_audio(self) -> None:
        self.cleared += 1

    async def send_chat(self, text: str, *, to: MeetingParticipant | None = None) -> None:
        self.chats.append((text, to))

    async def aclose(self) -> None:
        self.closed = True
        self.audio_ch.close()

    @property
    def played_duration(self) -> float:
        return sum(f.duration for _, f in self.played)


def _frame(value: int, *, sample_rate: int = 16000, ms: int = 20) -> rtc.AudioFrame:
    n = sample_rate * ms // 1000
    return rtc.AudioFrame(
        data=np.full(n, value, dtype=np.int16).tobytes(),
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=n,
    )


async def _speak(
    value: int, count: int, *, sample_rate: int = 16000, ms: int = 20
) -> AsyncIterator[rtc.AudioFrame]:
    for _ in range(count):
        yield _frame(value, sample_rate=sample_rate, ms=ms)
        await asyncio.sleep(ms / 1000)


def _samples(frame: rtc.AudioFrame) -> np.ndarray:
    return np.frombuffer(frame.data, dtype=np.int16)


async def _next(inp: _MeetingAudioInput) -> rtc.AudioFrame:
    return await asyncio.wait_for(inp.__anext__(), 1.0)


# -- audio in --


async def test_input_mixes_participants_and_leaves_out_the_app() -> None:
    conn = FakeMeetingConnection(self_id="app")
    inp = _MeetingAudioInput(conn, sample_rate=16000, exclude={"app"})
    inp.start()
    for pid, value in (("alice", 100), ("bob", 50), ("app", 1000)):
        conn.audio_ch.send_nowait(ParticipantAudio(MeetingParticipant(pid), _speak(value, 10)))

    frames = [await _next(inp) for _ in range(8)]

    assert all(f.sample_rate == 16000 and f.samples_per_channel == 320 for f in frames)
    assert np.all(_samples(frames[4]) == 150)
    await inp.aclose()


async def test_input_resamples_and_downmixes() -> None:
    conn = FakeMeetingConnection()
    inp = _MeetingAudioInput(conn, sample_rate=16000, exclude=set())
    inp.start()

    async def _stereo_48k() -> AsyncIterator[rtc.AudioFrame]:
        for _ in range(20):
            data = np.tile(np.array([200, 0], dtype=np.int16), 480)
            yield rtc.AudioFrame(
                data=data.tobytes(), sample_rate=48000, num_channels=2, samples_per_channel=480
            )
            await asyncio.sleep(0.01)

    conn.audio_ch.send_nowait(ParticipantAudio(MeetingParticipant("alice"), _stereo_48k()))
    frames = [await _next(inp) for _ in range(6)]

    assert all(f.sample_rate == 16000 and f.num_channels == 1 for f in frames)
    assert abs(int(np.median(_samples(frames[5]))) - 100) <= 2
    await inp.aclose()


async def test_input_keeps_time_moving_after_everyone_stops() -> None:
    conn = FakeMeetingConnection()
    inp = _MeetingAudioInput(conn, sample_rate=16000, exclude=set())
    inp.start()
    conn.audio_ch.send_nowait(ParticipantAudio(MeetingParticipant("alice"), _speak(100, 3)))

    loop = asyncio.get_running_loop()
    frames = [await _next(inp) for _ in range(3)]
    silence = [await _next(inp)]  # waits out the jitter window for the late speaker
    t = loop.time()
    silence += [await _next(inp) for _ in range(10)]

    assert all(np.all(_samples(f) == 100) for f in frames)
    assert all(not np.any(_samples(f)) for f in silence)
    # silence comes out in real time, not as a burst
    assert loop.time() - t == pytest.approx(0.2, abs=0.005)
    await inp.aclose()


async def test_input_waits_for_nobody_before_the_first_audio() -> None:
    conn = FakeMeetingConnection()
    inp = _MeetingAudioInput(conn, sample_rate=16000, exclude=set())
    inp.start()
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(inp.__anext__(), 0.5)
    await inp.aclose()


# -- audio out --


async def _capture(out: _MeetingAudioOutput, seconds: float) -> None:
    for _ in range(round(seconds / 0.1)):
        await out.capture_frame(_frame(1000, ms=100))


async def test_output_paces_within_the_lead_and_reports_full_playback() -> None:
    conn = FakeMeetingConnection()
    out = _MeetingAudioOutput(conn, lead=LEAD)
    out.start()
    loop = asyncio.get_running_loop()
    t0 = loop.time()

    await _capture(out, 1.0)
    out.flush()
    ev = await out.wait_for_playout()

    assert not ev.interrupted
    assert ev.playback_position == pytest.approx(1.0)
    assert loop.time() - t0 == pytest.approx(1.0, abs=0.03)
    sent = 0.0
    for t, f in conn.played:
        assert sent - (t - t0) <= LEAD + 1e-6
        sent += f.duration
    await out.aclose()


async def test_output_interrupt_stops_sending_and_reports_what_played() -> None:
    conn = FakeMeetingConnection()
    out = _MeetingAudioOutput(conn, lead=LEAD)
    out.start()

    await _capture(out, 2.0)
    out.flush()
    await asyncio.sleep(0.5)
    out.clear_buffer()
    ev = await out.wait_for_playout()
    sent_at_clear = conn.played_duration
    await asyncio.sleep(0.5)

    assert ev.interrupted
    assert 0.5 - LEAD - 0.03 <= ev.playback_position <= 0.5 + 0.001
    assert conn.played_duration == sent_at_clear <= 0.5 + LEAD + 0.02
    assert conn.cleared == 1
    await out.aclose()


async def test_output_interrupt_before_flush_reports_once() -> None:
    conn = FakeMeetingConnection()
    out = _MeetingAudioOutput(conn, lead=LEAD)
    out.start()
    finished = []
    out.on("playback_finished", finished.append)

    await _capture(out, 1.0)
    await asyncio.sleep(0.3)
    out.clear_buffer()
    await _capture(out, 0.5)  # the rest of the interrupted reply is dropped
    out.flush()
    await out.wait_for_playout()
    await asyncio.sleep(0.5)

    assert len(finished) == 1 and finished[0].interrupted
    assert conn.played_duration <= 0.3 + LEAD + 0.02
    await out.aclose()


async def test_output_next_reply_plays_normally_after_an_interrupt() -> None:
    conn = FakeMeetingConnection()
    out = _MeetingAudioOutput(conn, lead=LEAD)
    out.start()

    await _capture(out, 1.0)
    out.flush()
    await asyncio.sleep(0.3)
    out.clear_buffer()
    await out.wait_for_playout()

    await _capture(out, 0.4)
    out.flush()
    ev = await out.wait_for_playout()

    assert not ev.interrupted
    assert ev.playback_position == pytest.approx(0.4)
    await out.aclose()


async def test_output_clear_with_nothing_playing_is_a_no_op() -> None:
    conn = FakeMeetingConnection()
    out = _MeetingAudioOutput(conn, lead=LEAD)
    out.start()
    out.clear_buffer()
    await asyncio.sleep(0)
    assert conn.cleared == 0
    await out.aclose()


# -- MeetingIO --


def _session() -> MagicMock:
    session = MagicMock()
    session.input.audio = None
    session.output.audio = None
    return session


async def test_meeting_io_attaches_audio_and_closes_with_the_connection() -> None:
    conn = FakeMeetingConnection()
    session = _session()
    meeting_io = MeetingIO(session, conn)
    await meeting_io.start()

    assert conn.connected
    assert isinstance(session.input.audio, _MeetingAudioInput)
    assert isinstance(session.output.audio, _MeetingAudioOutput)

    await meeting_io.aclose()
    assert conn.closed
    assert session.input.audio is None and session.output.audio is None


async def test_meeting_io_answers_chat_with_the_senders_name() -> None:
    conn = FakeMeetingConnection()
    session = _session()
    meeting_io = MeetingIO(session, conn)
    await meeting_io.start()

    conn.emit("chat_message", MeetingChatMessage("hi", sender=MeetingParticipant("u1", "Alice")))
    conn.emit("chat_message", MeetingChatMessage("   ", sender=MeetingParticipant("u1", "Alice")))

    session.generate_reply.assert_called_once_with(user_input="Alice: hi")
    await meeting_io.send_chat("hello all")
    assert conn.chats == [("hello all", None)]
    await meeting_io.aclose()


async def test_meeting_io_shuts_the_session_down_when_the_meeting_ends() -> None:
    conn = FakeMeetingConnection()
    session = _session()
    meeting_io = MeetingIO(session, conn)
    await meeting_io.start()

    conn.emit("ended", MeetingEndedEvent(reason="meeting.rtms_stopped"))

    session.shutdown.assert_called_once_with(drain=False)
    await meeting_io.aclose()
