from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterable, AsyncIterator

import pytest

from livekit import rtc
from livekit.agents import Agent, APIError, tokenize, tts
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions, TimedString
from livekit.agents.voice import io
from livekit.agents.voice.agent_activity import _aligned_transcript_or_text
from livekit.agents.voice.agent_session import SessionConnectOptions
from livekit.agents.voice.events import (
    CloseEvent,
    CloseReason,
    ConversationItemAddedEvent,
    ErrorEvent,
)
from livekit.agents.voice.transcription._speaking_rate import SpeakingRateDetector
from livekit.agents.voice.transcription.synchronizer import (
    TranscriptSynchronizer,
    _SegmentSynchronizerImpl,
    _SyncedAudioOutput,
    _TextSyncOptions,
)

from .fake_io import FakeAudioOutput, FakeTextOutput
from .fake_session import FakeActions, create_session, run_session
from .fake_tts import FakeTTS

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

SAMPLE_RATE = 16000


class _Collector(io.TextOutput):
    def __init__(self) -> None:
        super().__init__(label="collector", next_in_chain=None)
        self.words: list[str] = []

    @property
    def text(self) -> str:
        return "".join(self.words)

    async def capture_text(self, text: str) -> None:
        self.words.append(str(text))

    def flush(self) -> None:
        pass


def _silent_frames(duration: float) -> list[rtc.AudioFrame]:
    samples = SAMPLE_RATE // 100  # 10 ms
    frame = rtc.AudioFrame(
        data=b"\x00\x00" * samples,
        sample_rate=SAMPLE_RATE,
        num_channels=1,
        samples_per_channel=samples,
    )
    return [frame] * int(duration * 100)


@pytest.fixture
async def segment() -> AsyncIterator[tuple[_SegmentSynchronizerImpl, _Collector]]:
    collector = _Collector()
    opts = _TextSyncOptions(
        speed=1.0,
        hyphenate_word=tokenize.basic.hyphenate_word,
        word_tokenizer=tokenize.basic.WordTokenizer(
            retain_format=True, ignore_punctuation=False, split_character=True
        ),
        speaking_rate_detector=SpeakingRateDetector(),
    )
    impl = _SegmentSynchronizerImpl(opts, next_in_chain=collector)
    try:
        yield impl, collector
    finally:
        await impl.aclose()


async def _await_text(collector: _Collector, expected: str) -> str:
    deadline = time.monotonic() + 3.0
    while collector.text != expected and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    return collector.text


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


async def test_markup_fragments_add_no_pacing_delay(segment) -> None:
    """Expressive markup is forwarded verbatim but paced as zero spoken words."""
    impl, collector = segment
    # ~10 visible hyphens of speech against ~40 hyphens of markup fragments
    marked_up = (
        '<expr type="expression" label="speak with warm surprise and bright energy"/> '
        "Hello there my friend! "
        '<expr type="sound" label="laugh"/> '
        '<expr type="expression" label="speak calmly and evenly, unhurried"/> '
        "How are you today?"
    )
    for frame in _silent_frames(3.0):
        impl.push_audio(frame)
    impl.end_audio_input()
    impl.push_text(marked_up)
    impl.end_text_input()

    start = time.monotonic()
    impl.on_playback_started(time.time())
    await impl._main_atask
    await impl._capture_atask

    assert collector.text == marked_up
    # paced as speech, the markup alone would take over 12s
    assert time.monotonic() - start < 6.0


async def test_markup_only_turn_keeps_nonzero_speed(segment) -> None:
    impl, collector = segment
    markup_only = '<expr type="sound" label="laugh"/>'
    for frame in _silent_frames(1.0):
        impl.push_audio(frame)
    impl.end_audio_input()
    impl.push_text(markup_only)
    impl.end_text_input()

    impl.on_playback_started(time.time())
    await impl._main_atask
    await impl._capture_atask

    assert impl._speed > 0
    # no visible syllables to estimate from, so the speaking-unit speed stays unset
    assert impl._speed_on_speaking_unit is None
    assert collector.text == markup_only


@pytest.mark.parametrize(
    "fragments",
    [
        [("It is", 0.0, 0.2), (" sunny", 0.2, 0.4)],
        # a span ending mid-word is split across two deltas the output concatenates
        [("It is curren", 0.0, 0.2), ("tly sunny", 0.2, 0.4)],
    ],
)
async def test_timed_fragments_forward_the_last_word_while_the_segment_is_open(
    segment, fragments: list[tuple[str, float, float]]
) -> None:
    impl, collector = segment
    for frame in _silent_frames(0.4):
        impl.push_audio(frame)
    impl.end_audio_input()
    impl.on_playback_started(time.time())

    for text, start_time, end_time in fragments:
        impl.push_text(io.TimedString(text, start_time=start_time, end_time=end_time))

    expected = "".join(text for text, _, _ in fragments)
    assert await _await_text(collector, expected) == expected


async def test_speaking_rate_stream_end_input_twice_does_not_raise() -> None:
    stream = SpeakingRateDetector().stream()
    try:
        for frame in _silent_frames(0.5):
            stream.push_frame(frame)
        stream.end_input()
        stream.end_input()
        stream.flush()
        async for _ in stream:
            pass
    finally:
        await stream.aclose()


async def test_segment_end_audio_input_twice_keeps_speed_and_still_forwards(
    segment, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="livekit.agents")
    impl, collector = segment
    text = "Hello there my friend!"
    for frame in _silent_frames(1.0):
        impl.push_audio(frame)
    impl.push_text(text)
    impl.end_text_input()
    impl.end_audio_input()
    speed, speed_on_unit = impl._speed, impl._speed_on_speaking_unit

    impl.end_audio_input()

    assert (impl._speed, impl._speed_on_speaking_unit) == (speed, speed_on_unit)
    impl.on_playback_started(time.time())
    assert await _await_text(collector, text) == text
    assert not _warnings(caplog)


async def test_synced_audio_output_flushed_twice_after_frames(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A wrapper flushes a segment early, then the end of the reply flushes it again."""
    caplog.set_level(logging.INFO, logger="livekit.agents")
    sync = TranscriptSynchronizer(
        next_in_chain_audio=FakeAudioOutput(sample_rate=SAMPLE_RATE),
        next_in_chain_text=FakeTextOutput(),
    )
    try:
        await sync.text_output.capture_text("hello")
        sync.text_output.flush()
        for frame in _silent_frames(0.5):
            await sync.audio_output.capture_frame(frame)

        sync.audio_output.flush()
        sync.audio_output.flush()

        sync.audio_output.on_playback_finished(playback_position=0.5, interrupted=False)
        await sync.barrier()
        assert not _warnings(caplog)
    finally:
        await sync.aclose()


async def test_barrier_cancellation_does_not_cancel_segment_rotation() -> None:
    sync = TranscriptSynchronizer(
        next_in_chain_text=FakeTextOutput(), next_in_chain_audio=FakeAudioOutput()
    )
    release = asyncio.Event()
    rotation = asyncio.create_task(release.wait())
    sync._rotate_segment_atask = rotation
    waiter = asyncio.create_task(sync.barrier())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert not rotation.cancelled()
    release.set()
    await sync.barrier()
    await sync.aclose()


async def test_cancelled_close_does_not_replace_closed_segment() -> None:
    sync = TranscriptSynchronizer(
        next_in_chain_text=FakeTextOutput(), next_in_chain_audio=FakeAudioOutput()
    )
    release = asyncio.Event()
    original_impl = sync._impl

    async def delayed_close() -> None:
        await release.wait()

    original_impl.aclose = delayed_close  # type: ignore[method-assign]
    sync.rotate_segment()
    close = asyncio.create_task(sync.aclose())
    await asyncio.sleep(0)
    close.cancel()
    with pytest.raises(asyncio.CancelledError):
        await close
    release.set()
    await sync.barrier()

    assert sync._impl is original_impl
    del original_impl.aclose
    await original_impl.aclose()


class _CaptionSpeaker(io.AudioOutput):
    def __init__(self, *, pause_discarded_duration: float = 0.0) -> None:
        super().__init__(
            label="caption-speaker",
            capabilities=io.AudioOutputCapabilities(pause=True),
            next_in_chain=None,
        )
        self._started = False
        self._discarded = pause_discarded_duration

    @property
    def _pause_discarded_duration(self) -> float:
        return self._discarded

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        if not self._started:
            self._started = True
            self.on_playback_started(created_at=time.time())

    def flush(self) -> None:
        super().flush()

    def clear_buffer(self) -> None:
        pass


class _Captioning:
    def __init__(self, speaker: _CaptionSpeaker | None = None) -> None:
        self.speaker = speaker or _CaptionSpeaker()
        self.captions = _Collector()
        self.sync = TranscriptSynchronizer(
            next_in_chain_audio=self.speaker, next_in_chain_text=self.captions
        )
        self.duration = 0.0

    async def audio(self, seconds: float) -> None:
        samples = round(seconds * SAMPLE_RATE)
        await self.sync.audio_output.capture_frame(
            rtc.AudioFrame(bytes(samples * 2), SAMPLE_RATE, 1, samples)
        )
        self.duration += seconds

    async def say(self, text: str, seconds: float, *, complete: bool = True) -> None:
        start_time = self.duration
        await self.audio(seconds)
        await self.sync.text_output.capture_text(TimedString(text, start_time=start_time))
        if complete:
            await self.sync.text_output.capture_text(TimedString("", end_time=self.duration))
        await asyncio.sleep(0)

    async def finish(self, *, playback_position: float, interrupted: bool) -> str:
        self.sync.audio_output.flush()
        self.sync.text_output.flush()
        await asyncio.sleep(0)
        self.speaker.on_playback_finished(
            playback_position=playback_position, interrupted=interrupted
        )
        result = (await self.sync.audio_output.wait_for_playout()).synchronized_transcript
        await self.sync.aclose()
        assert result is not None
        return result


async def _play(seconds: float) -> None:
    for _ in range(round(seconds * 100)):
        await asyncio.sleep(0.01)


async def test_captions_hold_queued_words_while_audio_runs_dry() -> None:
    captioning = _Captioning()
    stalled = "The quick brown fox jumps over the lazy dog and runs away. "
    await captioning.say(stalled, 0.4, complete=False)
    await _play(0.75)
    before = captioning.captions.text
    await _play(3.0)

    assert before.startswith("The")
    assert captioning.captions.text == before
    assert await captioning.finish(playback_position=0.4, interrupted=True) == before


async def test_captions_continue_queued_words_when_more_audio_arrives() -> None:
    captioning = _Captioning()
    stalled = "The quick brown fox jumps over the lazy dog and runs away. "
    await captioning.say(stalled, 0.4, complete=False)
    await _play(3.0)
    await captioning.audio(3.0)
    await _play(0.8)
    await captioning.finish(playback_position=1.2, interrupted=True)

    assert captioning.captions.text.startswith("The quick brown fox")
    assert "dog" not in captioning.captions.text


async def test_captions_resume_at_spoken_word_after_gap_between_pieces() -> None:
    captioning = _Captioning()
    first = "Hello there. "
    await captioning.say(first, 0.4)
    await _play(1.4)
    await captioning.say(
        "This sentence is only spoken once the silence has ended, word by word. ", 2.0
    )
    await _play(0.5)
    transcript = await captioning.finish(playback_position=0.9, interrupted=True)

    assert captioning.captions.text.startswith(f"{first}This sentence")
    assert "spoken" not in captioning.captions.text
    assert transcript == captioning.captions.text


async def test_captions_do_not_race_through_slow_piece_after_brisk_opener() -> None:
    captioning = _Captioning()
    first = "Okay, quick recap now. "
    await captioning.say(first, 0.8)
    await _play(0.8)
    await captioning.say(
        "The little horse is walking slowly down the road to the farm beside the red barn and "
        "into the field. ",
        0.1,
        complete=False,
    )
    for _ in range(1, 25):
        await _play(0.1)
        await captioning.audio(0.1)
    await _play(0.09)
    transcript = await captioning.finish(playback_position=3.29, interrupted=True)

    assert captioning.captions.text.startswith(f"{first}The little horse is walking")
    assert "road" not in captioning.captions.text
    assert transcript == captioning.captions.text


async def test_captions_keep_to_slow_voice_before_next_end_mark() -> None:
    captioning = _Captioning()
    first = "The little horse is walking slowly down the road. "
    await captioning.say(first, 6.0)
    await _play(6.0)
    await captioning.say("The old farmer is waiting beside the red barn. ", 6.0, complete=False)
    await _play(3.0)
    transcript = await captioning.finish(playback_position=9.0, interrupted=True)

    assert captioning.captions.text.startswith(f"{first}The old farmer is waiting")
    assert "red" not in captioning.captions.text
    assert transcript == captioning.captions.text


async def test_captions_keep_word_shown_just_before_interruption() -> None:
    captioning = _Captioning()
    await captioning.say("Yes, I can help.", 0.1, complete=False)
    await _play(0.1)
    await captioning.audio(0.1)
    await _play(0.08)

    assert captioning.captions.text == "Yes,"
    assert await captioning.finish(playback_position=0.18, interrupted=True) == "Yes,"


async def test_captions_keep_pacing_when_pause_clears_no_audio() -> None:
    captioning = _Captioning()
    stalled = "The quick brown fox jumps over the lazy dog and runs away. "
    await captioning.say(stalled, 2.0, complete=False)
    await _play(0.3)
    captioning.sync.audio_output.pause()
    before = captioning.captions.text
    await _play(0.1)
    captioning.sync.audio_output.resume()
    await _play(1.0)
    after = captioning.captions.text
    await captioning.finish(playback_position=1.4, interrupted=True)

    assert len(after) > len(before)


async def test_captions_drop_audio_cleared_by_pause_from_clock() -> None:
    captioning = _Captioning(_CaptionSpeaker(pause_discarded_duration=0.15))
    await captioning.say("Yes, I can help you with your homework today.", 0.45, complete=False)
    await _play(0.3)
    captioning.sync.audio_output.pause()
    before_pause = captioning.captions.text
    await _play(2.0)
    assert captioning.captions.text == before_pause
    captioning.sync.audio_output.resume()
    await captioning.audio(0.1)
    await _play(0.25)
    await captioning.audio(0.5)
    await _play(0.01)
    transcript = await captioning.finish(playback_position=0.41, interrupted=True)

    assert captioning.captions.text == "Yes, I"
    assert transcript == captioning.captions.text


async def test_captions_deliver_remaining_words_when_playback_completes() -> None:
    captioning = _Captioning()
    text = "The quick brown fox."
    await captioning.say(text, 0.4)
    await _play(0.4)

    assert await captioning.finish(playback_position=0.4, interrupted=False) == text
    assert captioning.captions.text == text


# --- aligned transcript fallback ---


async def _stream(*items: str) -> AsyncIterable[str]:
    for item in items:
        yield item


async def _collect(source: AsyncIterable[str]) -> list[str]:
    return [chunk async for chunk in source]


async def test_aligned_transcript_is_forwarded_when_it_arrives() -> None:
    timed = _stream(
        TimedString("hello ", start_time=0.0, end_time=0.5),
        TimedString("there", start_time=0.5, end_time=1.0),
    )
    text = _stream("hello there")

    forwarded = await _collect(_aligned_transcript_or_text(timed, text))

    assert forwarded == ["hello ", "there"]
    assert all(isinstance(chunk, TimedString) for chunk in forwarded)
    assert await _collect(text) == ["hello there"]


async def test_falls_back_to_the_spoken_text_when_no_timings_arrive(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="livekit.agents"):
        forwarded = await _collect(
            _aligned_transcript_or_text(_stream(), _stream("hello ", "there"))
        )

    assert forwarded == ["hello ", "there"]
    assert any("no aligned transcript" in record.message for record in caplog.records)


async def test_partial_alignment_is_not_duplicated(caplog: pytest.LogCaptureFixture) -> None:
    # one timed word proves the provider aligns, so the spoken text is not replayed on top
    timed = _stream(TimedString("hello", start_time=0.0, end_time=0.5))

    with caplog.at_level(logging.WARNING, logger="livekit.agents"):
        forwarded = await _collect(_aligned_transcript_or_text(timed, _stream("hello there")))

    assert forwarded == ["hello"]
    assert not [r for r in caplog.records if "no aligned transcript" in r.message]


async def test_turn_keeps_its_transcript_when_the_tts_sends_no_timings() -> None:
    """A TTS that claims alignment but sends audio only still yields an agent transcript."""
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.0, "Hello, how are you?", stt_delay=0.1)
    actions.add_llm("I'm doing well, thank you!", ttft=0.1, duration=0.2)
    actions.add_tts(2.0, ttfb=0.2, duration=0.2)

    session = create_session(actions, extra_kwargs={"use_tts_aligned_transcript": True})
    assert isinstance(session.tts, FakeTTS)
    session.tts._capabilities.aligned_transcript = True

    conversation: list[ConversationItemAddedEvent] = []
    session.on("conversation_item_added", conversation.append)

    await asyncio.wait_for(run_session(session, Agent(instructions="test")), timeout=30)

    agent_messages = [
        ev.item for ev in conversation if ev.item.type == "message" and ev.item.role == "assistant"
    ]
    assert agent_messages and agent_messages[0].text_content


class _FailingAlignedTTS(tts.TTS):
    """An aligned TTS that sends no word timings and fails with a non-retryable error."""

    def __init__(self, *, audio_before_error: float) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True, aligned_transcript=True),
            sample_rate=SAMPLE_RATE,
            num_channels=1,
        )
        self.audio_before_error = audio_before_error

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        raise NotImplementedError

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.SynthesizeStream:
        return _FailingAlignedStream(tts=self, conn_options=conn_options)


class _FailingAlignedStream(tts.SynthesizeStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        assert isinstance(self._tts, _FailingAlignedTTS)
        output_emitter.initialize(
            request_id="failing",
            sample_rate=SAMPLE_RATE,
            num_channels=1,
            mime_type="audio/pcm",
            stream=True,
        )
        async for data in self._input_ch:
            if isinstance(data, str) and data.strip():
                break  # fail once there is text to speak

        self._mark_started()
        if self._tts.audio_before_error > 0:
            output_emitter.start_segment(segment_id="failing")
            output_emitter.push(b"\x00\x00" * int(SAMPLE_RATE * self._tts.audio_before_error))
            output_emitter.flush()
            await asyncio.sleep(0.2)  # let the audio reach the output before failing

        raise APIError("tts failed", retryable=False)


@pytest.mark.parametrize("audio_before_error", [0.0, 0.5], ids=["before_audio", "after_audio"])
async def test_failed_synthesis_does_not_forward_the_generated_text(
    audio_before_error: float, caplog: pytest.LogCaptureFixture
) -> None:
    """A TTS that fails before sending timings must not caption or commit unspoken text."""
    reply = "I'm doing well, thank you!"
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.0, "Hello, how are you?", stt_delay=0.1)
    actions.add_llm(reply, ttft=0.1, duration=0.2)

    session = create_session(
        actions,
        extra_kwargs={
            "use_tts_aligned_transcript": True,
            # keep the session alive after the tts error, so the turn runs to its end
            "conn_options": SessionConnectOptions(max_unrecoverable_errors=3),
        },
    )
    # replace the synchronized outputs that create_session wired in
    synced_audio = session.output.audio
    assert isinstance(synced_audio, _SyncedAudioOutput)
    captions = FakeTextOutput()
    session.output.audio = FakeAudioOutput()
    session.output.transcription = captions  # not synchronized with the audio

    conversation: list[ConversationItemAddedEvent] = []
    session.on("conversation_item_added", conversation.append)
    tts_errors: list[ErrorEvent] = []
    session.on("error", tts_errors.append)
    closes: list[CloseEvent] = []
    session.on("close", closes.append)

    agent = Agent(
        instructions="test", tts=_FailingAlignedTTS(audio_before_error=audio_before_error)
    )
    try:
        with caplog.at_level(logging.WARNING, logger="livekit.agents"):
            await asyncio.wait_for(run_session(session, agent), timeout=30)
    finally:
        await synced_audio._synchronizer.aclose()

    assert tts_errors, "the tts should have failed"
    assert all(ev.reason != CloseReason.ERROR for ev in closes)
    captioned = captions._pushed_text + "".join(captions._messages)
    assert "doing well" not in captioned
    agent_texts = [
        ev.item.text_content or ""
        for ev in conversation
        if ev.item.type == "message" and ev.item.role == "assistant"
    ]
    assert not any("doing well" in text for text in agent_texts)
    assert not [r for r in caplog.records if "no aligned transcript" in r.message]
