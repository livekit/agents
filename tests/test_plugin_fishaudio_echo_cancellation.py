"""Tests for the Fish Audio plugin's echo cancellation, on made-up calls with a known echo."""

from __future__ import annotations

import asyncio
import time
import types
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from livekit import rtc
from livekit.agents import AgentSession, utils
from livekit.agents.voice.io import AudioInput
from livekit.agents.voice.room_io._output import _ParticipantAudioOutput
from livekit.plugins.fishaudio import echo_cancellation, enable_echo_cancellation
from livekit.plugins.fishaudio.echo_cancellation import _PlayedVoice

from .fake_io import FakeAudioInput, FakeAudioOutput

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

SAMPLE_RATE = 24000
FRAME_S = 0.05


def make_speech(duration: float, *, seed: int, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Noise that swells and fades like syllables, different for every seed."""
    rng = np.random.default_rng(seed)
    samples = int(duration * sample_rate)
    syllables = rng.uniform(0.1, 1.0, int(duration * 8) + 2)
    envelope = np.interp(np.arange(samples) / sample_rate * 8, range(len(syllables)), syllables)
    noise = np.convolve(rng.normal(size=samples), np.ones(12) / 12, mode="same")
    return noise * envelope * 12000


def load_speech() -> np.ndarray:
    """Almost three seconds of real speech."""
    parts = []
    for name in ("weather_question.wav", "hello_world.wav"):
        with wave.open(str(Path(__file__).parent / "test_realtime" / name)) as recording:
            assert recording.getframerate() == SAMPLE_RATE
            data = recording.readframes(recording.getnframes())
        parts.append(np.frombuffer(data, dtype=np.int16))
    speech = np.concatenate(parts)
    return speech[: int(2.85 * SAMPLE_RATE)]


def delayed(samples: np.ndarray, delay_ms: int, *, gain: float) -> np.ndarray:
    silence = np.zeros(SAMPLE_RATE * delay_ms // 1000)
    return np.concatenate([silence, samples])[: len(samples)] * gain


def make_frame(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> rtc.AudioFrame:
    data = samples.astype(np.int16).tobytes()
    return rtc.AudioFrame(data, sample_rate, 1, len(samples))


class RecordedOutput(FakeAudioOutput):
    """Keeps what it was told to do."""

    def __init__(self, *, sample_rate: int = SAMPLE_RATE, can_pause: bool = True) -> None:
        super().__init__(sample_rate=sample_rate, can_pause=can_pause)
        self.calls: list[object] = []

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        self.calls.append(frame)

    def flush(self) -> None:
        super().flush()
        self.calls.append("flush")

    def clear_buffer(self) -> None:
        super().clear_buffer()
        self.calls.append("clear_buffer")

    def pause(self) -> None:
        super().pause()
        self.calls.append("pause")

    def resume(self) -> None:
        super().resume()
        self.calls.append("resume")


def make_session(*, output_sample_rate: int = SAMPLE_RATE) -> AgentSession:
    session: AgentSession = AgentSession()
    session.input.audio = FakeAudioInput()
    session.output.audio = FakeAudioOutput(sample_rate=output_sample_rate, can_pause=True)
    return session


async def run_call(
    agent: np.ndarray,
    user: np.ndarray,
    *,
    agent_sample_rate: int = SAMPLE_RATE,
    user_sample_rate: int = SAMPLE_RATE,
    muted: tuple[float, float] = (0.0, 0.0),
    session: AgentSession | None = None,
) -> np.ndarray:
    """Play the agent's voice while the user's audio comes in, and return what is heard of it.

    No user audio comes in while the user is muted.
    """
    if session is None:
        session = make_session(output_sample_rate=agent_sample_rate)
    microphone = session.input.audio
    assert isinstance(microphone, FakeAudioInput)
    enable_echo_cancellation(session)
    assert session.input.audio is not None and session.output.audio is not None

    # the agent's audio comes faster than it plays
    await session.output.audio.capture_frame(make_frame(agent, agent_sample_rate))
    session.output.audio.flush()

    heard = []
    frame_samples = int(FRAME_S * SAMPLE_RATE)
    upsampling = user_sample_rate // SAMPLE_RATE
    for start in range(0, len(user), frame_samples):
        await asyncio.sleep(FRAME_S)
        samples = user[start : start + frame_samples]
        if muted[0] <= start / SAMPLE_RATE < muted[1]:
            heard.append(np.zeros(len(samples)))
            continue
        microphone.push(make_frame(np.repeat(samples, upsampling), user_sample_rate))
        frame = await session.input.audio.__anext__()
        assert frame.sample_rate == user_sample_rate
        heard.append(np.frombuffer(frame.data, dtype=np.int16)[::upsampling])
    return np.concatenate(heard).astype(np.float64)


def level_db(samples: np.ndarray, start: float, end: float) -> float:
    part = samples[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
    return float(20 * np.log10(np.sqrt(np.mean(part**2)) + 1))


@pytest.mark.parametrize("delay_ms", [350, 500])
async def test_echo_is_removed(delay_ms: int):
    agent = make_speech(4.0, seed=1)
    echo = delayed(agent, delay_ms, gain=0.1)

    heard = await run_call(agent, echo)

    # turning down what is left of the echo takes off 30 dB, the rest is the canceller's work
    assert level_db(echo, 2.5, 4.0) - level_db(heard, 2.5, 4.0) > 35


async def test_late_echo_is_found_and_the_agent_voice_held_back_for_it():
    agent = make_speech(4.0, seed=1)
    echo = delayed(agent, 900, gain=0.1)
    session = make_session()

    heard = await run_call(agent, echo, session=session)

    canceller = session.input.audio._canceller  # type: ignore[union-attr]
    trail_ms = 900 - canceller._hold_ms
    assert trail_ms == pytest.approx(echo_cancellation._TRAIL_AFTER_CHANGE_MS, abs=5)
    # also in the moment the hold changed
    for start in np.arange(1.5, 4.0, 0.25):
        assert level_db(echo, start, start + 0.25) - level_db(heard, start, start + 0.25) > 20


async def test_echo_is_kept_down_while_a_new_delay_is_learned():
    agent = make_speech(4.0, seed=1)
    echo = delayed(agent, 400, gain=0.1)
    moved_at = 3 * SAMPLE_RATE
    echo[moved_at:] = delayed(agent, 500, gain=0.1)[moved_at:]

    heard = await run_call(agent, echo)

    assert level_db(echo, 3.0, 3.25) - level_db(heard, 3.0, 3.25) > 25


async def test_echo_is_removed_when_the_agent_audio_has_another_sample_rate():
    agent = make_speech(4.0, seed=1, sample_rate=48000)
    echo = delayed(agent[::2], 400, gain=0.1)

    heard = await run_call(agent, echo, agent_sample_rate=48000)

    assert level_db(echo, 2.5, 4.0) - level_db(heard, 2.5, 4.0) > 25


async def test_echo_is_removed_when_the_user_audio_has_another_sample_rate():
    """The rate is known only once user audio arrives, when the agent can be speaking already."""
    agent = make_speech(4.0, seed=1)
    echo = delayed(agent, 400, gain=0.1)

    heard = await run_call(agent, echo, user_sample_rate=48000)

    for start in np.arange(0.5, 4.0, 0.5):
        assert level_db(echo, start, start + 0.5) - level_db(heard, start, start + 0.5) > 25


async def test_echo_is_removed_right_after_the_user_unmutes():
    agent = make_speech(4.0, seed=1)
    echo = delayed(agent, 400, gain=0.1)

    heard = await run_call(agent, echo, muted=(1.5, 2.5))

    # it takes one frame to tell what the first of the audio is
    for start in np.arange(2.55, 3.75, 0.2):
        assert level_db(echo, start, start + 0.2) - level_db(heard, start, start + 0.2) > 25


async def test_echo_that_starts_late_in_a_call_is_removed():
    """A user can switch to the speakerphone after the line was found to have no echo."""
    agent = make_speech(6.0, seed=1)
    echo = delayed(agent, 400, gain=0.1)
    echo[: 4 * SAMPLE_RATE] = make_speech(4.0, seed=2) * 0.1

    heard = await run_call(agent, echo)

    assert level_db(echo, 3.0, 4.0) - level_db(heard, 3.0, 4.0) < 1
    for start in np.arange(4.5, 6.0, 0.25):
        assert level_db(echo, start, start + 0.25) - level_db(heard, start, start + 0.25) > 25


async def test_user_is_heard_over_the_echo():
    """A user who talks over the agent on a line that echoes is not turned down with the echo."""
    agent = make_speech(4.0, seed=1)
    user = make_speech(4.0, seed=2) * 0.7
    user[: 2 * SAMPLE_RATE] = 0

    heard = await run_call(agent, user + delayed(agent, 400, gain=0.1))

    assert abs(level_db(heard, 2.5, 4.0) - level_db(user, 2.5, 4.0)) < 3


async def test_user_who_answers_as_the_echo_ends_is_heard_from_the_start():
    agent = make_speech(5.0, seed=1)
    agent[int(2.6 * SAMPLE_RATE) :] = 0
    # the last of the echo comes in at 3.0
    echo = delayed(agent, 400, gain=0.1)
    user = make_speech(5.0, seed=2) * 0.2
    user[: 3 * SAMPLE_RATE] = 0

    heard = await run_call(agent, user + echo)

    assert level_db(echo, 2.0, 2.9) - level_db(heard, 2.0, 2.9) > 25
    assert abs(level_db(heard, 3.1, 3.3) - level_db(user, 3.1, 3.3)) < 3


@pytest.mark.parametrize("extra_samples", [3, 12, 21])
async def test_echo_that_is_not_whole_milliseconds_late_is_removed_to_its_end(extra_samples: int):
    """The last few samples are compared with the voice they echo, not the silence after it."""
    agent = make_speech(3.0, seed=1)
    ends_at = 2 * SAMPLE_RATE
    agent[ends_at - 24 : ends_at] = 12000
    agent[ends_at:] = 0
    late = np.zeros(SAMPLE_RATE * 400 // 1000 + extra_samples)
    echo = np.concatenate([late, agent])[: len(agent)] * 0.5

    heard = await run_call(agent, echo)

    assert level_db(echo, 2.0, 2.4) - level_db(heard, 2.0, 2.4) > 25


async def test_echo_of_the_next_reply_is_removed_after_the_user_talked_over_the_first():
    """Talking over the greeting hides its echo, and must not make the line pass for clean."""
    agent = make_speech(7.0, seed=1)
    # the user cut the greeting short, and is answered
    agent[2 * SAMPLE_RATE : 4 * SAMPLE_RATE] = 0
    user = make_speech(7.0, seed=2) * 0.7
    user[: 1 * SAMPLE_RATE] = 0
    user[3 * SAMPLE_RATE :] = 0
    echo = delayed(agent, 400, gain=0.1)

    heard = await run_call(agent, user + echo)

    for start in np.arange(4.75, 7.0, 0.25):
        assert level_db(echo, start, start + 0.25) - level_db(heard, start, start + 0.25) > 20


async def test_line_without_echo_is_left_alone():
    """Once the line is known to have no echo, the user's audio is passed on bit for bit."""
    agent = make_speech(4.0, seed=1)
    user = make_speech(4.0, seed=2)

    heard = await run_call(agent, user)

    last_second = slice(3 * SAMPLE_RATE, None)
    assert np.array_equal(heard[last_second], user[last_second].astype(np.int16))


async def test_voice_that_sounds_like_the_agent_is_not_taken_for_an_echo():
    """Real voices are alike for a moment now and then, and more so when it is the same voice."""
    agent = np.tile(load_speech(), 2)
    # later than any echo that is looked for
    user = np.roll(agent, int(2.2 * SAMPLE_RATE))
    user[: 1 * SAMPLE_RATE] = 0

    heard = await run_call(agent, user)

    after_deciding = slice(3 * SAMPLE_RATE, None)
    unchanged = heard[after_deciding] == user[after_deciding].astype(np.int16)
    assert np.mean(unchanged) > 0.9


async def test_moments_that_sound_like_the_agent_are_not_taken_for_an_echo():
    """An echo keeps its delay, and two voices that are alike by chance do not."""
    agent = make_speech(7.0, seed=1)
    user = make_speech(7.0, seed=2)
    for start, delay_ms in ((2.0, 300), (3.2, 700), (4.4, 1100)):
        moment = slice(int(start * SAMPLE_RATE), int((start + 0.8) * SAMPLE_RATE))
        user[moment] = delayed(agent, delay_ms, gain=0.5)[moment]

    heard = await run_call(agent, user)

    last_second = slice(6 * SAMPLE_RATE, None)
    assert np.array_equal(heard[last_second], user[last_second].astype(np.int16))


async def test_phone_calls_start_with_the_agent_voice_held_back_longer(
    monkeypatch: pytest.MonkeyPatch,
):
    user = types.SimpleNamespace(kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP)
    room_io = types.SimpleNamespace(linked_participant=user)
    monkeypatch.setattr(AgentSession, "room_io", property(lambda _: room_io))
    session = make_session()
    microphone = session.input.audio
    assert isinstance(microphone, FakeAudioInput)
    enable_echo_cancellation(session)

    microphone.push(make_frame(np.zeros(1200)))
    assert session.input.audio is not None
    await session.input.audio.__anext__()

    canceller = session.input.audio._canceller  # type: ignore[attr-defined]
    assert canceller._hold_ms == echo_cancellation._START_HOLD_PHONE_MS


async def test_audio_it_cannot_cancel_is_passed_on(caplog: pytest.LogCaptureFixture):
    session = make_session()
    microphone = session.input.audio
    assert isinstance(microphone, FakeAudioInput)
    enable_echo_cancellation(session)
    assert session.input.audio is not None

    for _ in range(2):
        frame = make_frame(np.ones(2205), sample_rate=44100)
        microphone.push(frame)
        assert await session.input.audio.__anext__() is frame

    assert caplog.text.count("echo is not cancelled") == 1


async def test_needs_a_session_with_audio():
    session: AgentSession = AgentSession()
    with pytest.raises(RuntimeError, match="after session.start"):
        enable_echo_cancellation(session)


async def test_enabling_it_again_does_nothing():
    """Every agent of a session can enable it in on_enter."""
    session = make_session()
    enable_echo_cancellation(session)
    # another plugin can have wrapped the input since
    wrapped = AudioInput(label="wrapper", source=session.input.audio)
    session.input.audio = wrapped
    output = session.output.audio

    enable_echo_cancellation(session)

    assert session.input.audio is wrapped
    assert session.output.audio is output


async def test_warns_when_the_agent_is_already_replying(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    enable_echo_cancellation(make_session())
    assert "is not removed" not in caplog.text

    monkeypatch.setattr(AgentSession, "current_speech", property(lambda _: object()))
    enable_echo_cancellation(make_session())
    assert "the echo of this reply is not removed" in caplog.text


async def test_agent_audio_and_controls_reach_the_output():
    session = make_session()
    recorded = RecordedOutput(sample_rate=48000)
    session.output.audio = recorded
    enable_echo_cancellation(session)
    output = session.output.audio
    assert output is not None and output is not recorded

    frame = make_frame(np.ones(480), 48000)
    await output.capture_frame(frame)
    output.pause()
    output.resume()
    output.flush()
    output.clear_buffer()

    assert recorded.calls == [frame, "pause", "resume", "flush", "clear_buffer"]
    assert output.sample_rate == 48000
    assert output.can_pause


async def test_output_that_cannot_pause_still_cannot():
    session = make_session()
    session.output.audio = RecordedOutput(can_pause=False)
    enable_echo_cancellation(session)
    assert session.output.audio is not None
    assert not session.output.audio.can_pause


async def test_user_audio_keeps_its_userdata():
    session = make_session()
    microphone = session.input.audio
    assert isinstance(microphone, FakeAudioInput)
    enable_echo_cancellation(session)

    frame = make_frame(np.ones(1200))
    frame.userdata["speaker"] = "alice"
    microphone.push(frame)
    assert session.input.audio is not None
    heard = await session.input.audio.__anext__()

    assert heard is not frame
    assert heard.userdata == {"speaker": "alice"}


# -- the agent's voice as it plays --


def numbered(first: int, last: int) -> rtc.AudioFrame:
    """One value for each 10 ms step, so that a step tells its place."""
    values = np.repeat(np.arange(first, last + 1), SAMPLE_RATE // 100)
    return make_frame(values)


def read_values(voice: _PlayedVoice, steps: int) -> list[int]:
    values = []
    for _ in range(steps):
        step = np.frombuffer(voice.read_step(), dtype=np.int16)
        assert len(step) == SAMPLE_RATE // 100
        values.append(int(step[0]))
    return values


async def test_played_voice_is_followed_by_silence():
    voice = _PlayedVoice()
    voice.add(numbered(1, 3))
    assert read_values(voice, 5) == [1, 2, 3, 0, 0]


async def test_interrupted_audio_is_not_played():
    session = make_session()
    enable_echo_cancellation(session)
    output = session.output.audio
    assert output is not None
    voice = output._played  # type: ignore[attr-defined]

    await output.capture_frame(numbered(1, 100))
    assert read_values(voice, 2) == [1, 2]
    output.clear_buffer()
    assert read_values(voice, 2) == [0, 0]


async def test_paused_audio_waits_and_loses_what_the_output_had_queued():
    session = make_session()
    enable_echo_cancellation(session)
    output = session.output.audio
    assert output is not None
    voice = output._played  # type: ignore[attr-defined]

    await output.capture_frame(numbered(1, 100))
    assert read_values(voice, 2) == [1, 2]
    output.pause()
    await asyncio.sleep(2)
    assert read_values(voice, 2) == [0, 0]
    output.resume()
    # the room output drops the 225 ms or so it had queued
    assert read_values(voice, 2) == [25, 26]


class _PlayingSource:
    """Plays what it is given, and makes the giver wait while more than its limit is queued."""

    def __init__(self, sample_rate: int, num_channels: int, *, queue_size_ms: int) -> None:
        self._limit_s = queue_size_ms / 1000
        self._dry_at = 0.0

    @property
    def queued_duration(self) -> float:
        return max(self._dry_at - time.time(), 0.0)

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        self._dry_at = time.time() + self.queued_duration + frame.duration
        await asyncio.sleep(max(self.queued_duration - self._limit_s, 0.0))

    def clear_queue(self) -> None:
        self._dry_at = 0.0


def make_room_output() -> _ParticipantAudioOutput:
    with patch("livekit.rtc.AudioSource", _PlayingSource):
        room_output = _ParticipantAudioOutput(
            rtc.Room(),
            sample_rate=SAMPLE_RATE,
            num_channels=1,
            track_publish_options=rtc.TrackPublishOptions(),
        )
    room_output._subscribed_fut.set_result(None)
    return room_output


@pytest.mark.parametrize("ahead_s", [3.0, 0.1], ids=["full queue", "partly filled queue"])
@pytest.mark.parametrize("pause_at", [0.51, 0.525, 0.54, 0.555])
async def test_voice_goes_on_from_where_the_room_output_does_after_a_pause(
    ahead_s: float, pause_at: float
):
    room_output = make_room_output()
    forwarding = asyncio.create_task(room_output._forward_audio())
    session = make_session()
    session.output.audio = room_output
    enable_echo_cancellation(session)
    output = session.output.audio
    assert output is not None
    voice = output._played  # type: ignore[attr-defined]

    async def speak() -> None:
        # frames of 50 ms, each step of 10 ms with its own value
        for index in range(60):
            if index * FRAME_S > ahead_s:
                await asyncio.sleep(FRAME_S)
            await output.capture_frame(numbered(index * 5 + 1, index * 5 + 5))

    async def read() -> None:
        while True:
            await asyncio.sleep(FRAME_S)
            read_values(voice, 5)

    speaking = asyncio.create_task(speak())
    reading = asyncio.create_task(read())
    await asyncio.sleep(pause_at)
    output.pause()
    await asyncio.sleep(1)
    output.resume()
    next_value = read_values(voice, 1)[0]
    await utils.aio.cancel_and_wait(speaking, reading, forwarding)

    room_goes_on_at_ms = room_output._source_pushed_duration * 1000
    voice_goes_on_at_ms = (next_value - 1) * 10
    # a value tells the place to 10 ms
    assert voice_goes_on_at_ms == pytest.approx(room_goes_on_at_ms, abs=40)


@pytest.mark.parametrize("more_comes", [False, True])
async def test_end_of_a_reply_plays_on_through_a_pause(more_comes: bool):
    """The room output drops what it has queued only when it is given more while paused."""
    room_output = make_room_output()
    forwarding = asyncio.create_task(room_output._forward_audio())
    session = make_session()
    session.output.audio = room_output
    enable_echo_cancellation(session)
    output = session.output.audio
    assert output is not None
    voice = output._played  # type: ignore[attr-defined]

    await output.capture_frame(numbered(1, 20))
    await asyncio.sleep(0.05)
    assert read_values(voice, 5) == [1, 2, 3, 4, 5]
    output.pause()
    assert read_values(voice, 2) == [6, 7]
    if more_comes:
        await output.capture_frame(numbered(21, 40))
        await asyncio.sleep(0.02)
        assert room_output._audio_source.queued_duration == 0
        assert read_values(voice, 2) == [0, 0]
        output.resume()
        assert read_values(voice, 2) == [21, 22]
    else:
        assert room_output._audio_source.queued_duration == pytest.approx(0.15, abs=0.01)
        output.resume()
        assert read_values(voice, 2) == [8, 9]
    await utils.aio.cancel_and_wait(forwarding)


async def test_voice_skips_ahead_when_user_audio_stops():
    """A muted track sends nothing, and the agent's voice plays on in the meantime."""
    voice = _PlayedVoice()
    voice.add(numbered(1, 200))
    assert read_values(voice, 1) == [1]
    await asyncio.sleep(1.0)
    # resuming an output that was not paused changes nothing
    voice.resume()
    # the user audio that has just arrived is from up to 50 ms ago
    assert read_values(voice, 2) == [pytest.approx(96, abs=1), pytest.approx(97, abs=1)]

    skipped = [int(np.frombuffer(step, dtype=np.int16)[0]) for step in voice.take_skipped_steps()]
    assert skipped == list(range(2, 2 + len(skipped)))
    assert len(skipped) == pytest.approx(94, abs=1)
    assert voice.take_skipped_steps() == []


async def test_voice_that_played_before_an_interruption_is_skipped_not_lost():
    voice = _PlayedVoice()
    voice.add(numbered(1, 200))
    await asyncio.sleep(1.0)
    voice.drop_unplayed()
    assert len(voice.take_skipped_steps()) == pytest.approx(95, abs=1)


async def test_voice_waits_while_late_user_audio_comes_in_a_burst():
    voice = _PlayedVoice()
    voice.add(numbered(1, 200))
    await asyncio.sleep(0.5)
    burst = read_values(voice, 50)
    # the first tenth of a second is within what frames are late by anyway
    assert burst[:2] == [pytest.approx(46, abs=1), pytest.approx(47, abs=1)]
    assert burst[17:] == [0] * 33

    await asyncio.sleep(0.5)
    assert read_values(voice, 1) == [pytest.approx(62, abs=1)]


async def test_end_of_resampled_audio_is_not_lost():
    session = make_session()
    enable_echo_cancellation(session)
    output = session.output.audio
    assert output is not None
    voice = output._played  # type: ignore[attr-defined]

    await output.capture_frame(make_frame(np.full(4800, 1000), 48000))
    output.flush()
    # 100 ms, of which the resampler holds back the end until the segment is over
    values = read_values(voice, 11)
    assert values[1:10] == [pytest.approx(1000, abs=5)] * 9
    assert values[10] == 0


async def test_speech_that_played_unread_does_not_delay_the_next():
    voice = _PlayedVoice()
    voice.add(numbered(1, 100))
    await asyncio.sleep(5)
    voice.add(numbered(201, 300))
    assert read_values(voice, 2) == [201, 202]
