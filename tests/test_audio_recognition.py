from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections.abc import AsyncIterable
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, call

import pytest

from livekit import rtc
from livekit.agents import AMD, Agent, AgentSession, AMDLifecycle
from livekit.agents.inference.eot.base import (
    PREFIX_PADDING,
    TurnDetectorOptions,
    _BaseStreamingTurnDetectorStream,
)
from livekit.agents.stt.clock import _ConnectionClock, _SessionClock
from livekit.agents.telemetry.trace_types import ATTR_ERROR_TYPE
from livekit.agents.utils import aio
from livekit.agents.vad import VADEvent, VADEventType
from livekit.agents.voice.agent import ModelSettings
from livekit.agents.voice.agent_activity import AgentActivity
from livekit.agents.voice.audio_recognition import AudioRecognition, _STTPipeline
from livekit.agents.voice.turn import _StreamingTurnDetector

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]


def _closable_recognition() -> AudioRecognition:
    ar = object.__new__(AudioRecognition)
    ar._session = MagicMock()
    ar._session._root_span_context = None
    ar._hooks = MagicMock()
    ar._closing = asyncio.Event()
    ar._tasks = set()
    ar._stt_consumer_atask = None
    ar._stt_pipeline = None
    ar._vad_atask = None
    ar._interruption_atask = None
    ar._turn_detector_stream = None
    ar._commit_user_turn_atask = None
    ar._end_of_turn_task = None
    ar._vad_ch = None
    ar._interruption_ch = None
    ar._audio_input_atask = None
    ar._backchannel_boundary_timer = None
    ar._AudioRecognition__stt_context = None
    ar._user_turn_span = None
    ar._held_user_turns = []
    ar._realtime_transcription = False
    ar._stt_events = []
    ar._user_turn_start = None
    ar._eou_wait_span = None
    ar._eou_wait_started_at_ns = None
    ar._eou_wait_rearms = 0
    ar._eou_wait_floor_ns = None
    ar._eou_wait_not_committed = 0
    ar._user_turn_resumes = 0
    ar._eou_detection_span = None
    ar._transcription_timeout_handle = None
    return ar


async def test_aclose_handles_precancelled_tasks() -> None:
    ar = _closable_recognition()
    ar._commit_user_turn_atask = asyncio.create_task(asyncio.sleep(10))
    ar._end_of_turn_task = asyncio.create_task(asyncio.sleep(10))
    ar._commit_user_turn_atask.cancel()
    ar._end_of_turn_task.cancel()
    await asyncio.sleep(0)

    await ar._aclose()

    assert ar._closing.is_set()
    assert ar._commit_user_turn_atask.done()
    assert ar._end_of_turn_task.done()


@pytest.mark.parametrize("task_attr", ["_commit_user_turn_atask", "_end_of_turn_task"])
async def test_aclose_waits_for_pending_turn_task(task_attr: str) -> None:
    ar = _closable_recognition()
    release = asyncio.Event()
    task = asyncio.create_task(release.wait())
    await asyncio.sleep(0)
    setattr(ar, task_attr, task)

    close_task = asyncio.create_task(ar._aclose())
    await asyncio.sleep(0)
    assert not close_task.done()
    assert not task.cancelled()

    release.set()
    await close_task
    assert task.done()


@pytest.mark.parametrize("task_attr", ["_commit_user_turn_atask", "_end_of_turn_task"])
async def test_aclose_propagates_cancellation_while_waiting_for_turn_task(task_attr: str) -> None:
    ar = _closable_recognition()
    task = asyncio.create_task(asyncio.Event().wait())
    await asyncio.sleep(0)
    setattr(ar, task_attr, task)

    close_task = asyncio.create_task(ar._aclose())
    await asyncio.sleep(0)
    close_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await close_task
    assert task.cancelled()


@pytest.mark.parametrize(
    ("task_attr", "warning"),
    [
        ("_commit_user_turn_atask", "failed to commit the final user turn while closing"),
        ("_end_of_turn_task", "failed to complete the final user turn while closing"),
    ],
)
async def test_aclose_logs_failed_turn_task(
    task_attr: str, warning: str, caplog: pytest.LogCaptureFixture
) -> None:
    ar = _closable_recognition()

    async def failed_task() -> None:
        raise RuntimeError("turn task failed")

    setattr(ar, task_attr, asyncio.create_task(failed_task()))

    with caplog.at_level(logging.WARNING, logger="livekit.agents"):
        await ar._aclose()

    [record] = [r for r in caplog.records if r.getMessage() == warning]
    assert record.exc_info is None
    assert record.__dict__[ATTR_ERROR_TYPE] == "RuntimeError"


@pytest.mark.parametrize(("is_recording", "expected_end_count"), [(True, 1), (False, 0)])
async def test_aclose_finalizes_user_turn_span(is_recording: bool, expected_end_count: int) -> None:
    ar = _closable_recognition()
    span = MagicMock()
    span.is_recording.return_value = is_recording
    ar._user_turn_span = span
    ar._user_turn_start = 123.0

    await ar._aclose()

    assert span.end.call_count == expected_end_count
    assert ar._user_turn_span is None
    assert ar._user_turn_start is None


async def test_aclose_ends_user_turn_span_when_teardown_raises() -> None:
    ar = _closable_recognition()
    span = MagicMock()
    span.is_recording.return_value = True
    ar._user_turn_span = span
    ar._user_turn_start = 123.0
    ar._transcription_timeout_handle = MagicMock()
    ar._stt_pipeline = MagicMock()
    ar._stt_pipeline.aclose = AsyncMock(side_effect=RuntimeError("vendor stream teardown failed"))
    timeout_handle = ar._transcription_timeout_handle

    with pytest.raises(RuntimeError, match="vendor stream teardown failed"):
        await ar._aclose()

    span.end.assert_called_once()
    timeout_handle.cancel.assert_called_once()
    assert ar._user_turn_span is None


def _frame(byte: int = 0x11, sample_rate: int = 16000) -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=bytes([byte, byte]) * 160,
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=160,
    )


@pytest.fixture
def push_recognition() -> AudioRecognition:
    ar = object.__new__(AudioRecognition)
    ar._sample_rate = None
    ar._stt_pipeline = MagicMock()
    ar._stt_pipeline.input_started_at = None
    ar._vad_ch = MagicMock()
    ar._interruption_ch = MagicMock()
    ar._session = MagicMock()
    ar._turn_detector_stream = None
    return ar


@pytest.mark.parametrize("substitute", [False, True])
def test_push_audio_routes_frame_to_every_consumer(
    push_recognition: AudioRecognition, substitute: bool
) -> None:
    ar = push_recognition
    real = _frame(byte=0x11)
    silence = _frame(byte=0x00)

    ar._push_audio(real, stt_frame=silence if substitute else None)

    # only the STT path sees the substitute frame
    ar._stt_pipeline.audio_ch.send_nowait.assert_called_once_with(silence if substitute else real)
    ar._vad_ch.send_nowait.assert_called_once_with(real)
    ar._interruption_ch.send_nowait.assert_called_once_with(real)


def test_push_audio_skips_optional_consumers_when_unset(push_recognition: AudioRecognition) -> None:
    ar = push_recognition
    ar._stt_pipeline = None
    ar._vad_ch = None
    ar._interruption_ch = None

    ar._push_audio(_frame())


def test_push_audio_records_sample_rate_and_input_start(
    push_recognition: AudioRecognition,
) -> None:
    push_recognition._push_audio(_frame(sample_rate=24000))

    assert push_recognition._sample_rate == 24000
    assert push_recognition._input_started_at is not None


def _amd_activity() -> AgentActivity:
    activity = object.__new__(AgentActivity)
    activity._started = True
    activity._session = AgentSession(vad=None)
    activity._session._agent_state = "listening"
    activity._session._amd = MagicMock(_blocks_session_audio=False)
    activity._session._turn_hooks = activity._session._amd._turn_hooks
    activity._current_speech = None
    activity._rt_session = MagicMock()
    activity._audio_recognition = MagicMock()
    return activity


@pytest.mark.parametrize(
    "lifecycle", [AMDLifecycle.INITIALIZED, AMDLifecycle.PENDING, AMDLifecycle.ACTIVE]
)
def test_amd_pre_answer_gate_discards_audio_for_all_consumers(lifecycle: AMDLifecycle) -> None:
    activity = _amd_activity()
    amd = AMD(activity._session, llm=None, stt=None)
    amd._lifecycle = lifecycle
    amd._run = resources = MagicMock()
    activity._session._amd = amd
    activity._session._turn_hooks = amd._turn_hooks
    frame = _frame()
    activity.push_audio(frame)

    if lifecycle is AMDLifecycle.ACTIVE:
        resources.stt.push_audio.assert_called_once_with(frame)
    else:
        resources.stt.push_audio.assert_not_called()

    if lifecycle in {AMDLifecycle.INITIALIZED, AMDLifecycle.PENDING}:
        activity._audio_recognition._push_audio.assert_not_called()
        activity._rt_session.push_audio.assert_not_called()
    else:
        activity._audio_recognition._push_audio.assert_called_once_with(frame, stt_frame=None)
        activity._rt_session.push_audio.assert_called_once_with(frame)


@pytest.mark.parametrize("guard", ["aec_warmup", "uninterruptible"])
def test_activity_preserves_amd_audio_when_session_stt_is_muted(guard: str) -> None:
    activity = _amd_activity()
    if guard == "aec_warmup":
        activity._session._agent_state = "speaking"
        activity._session._aec_warmup_remaining = 1
        activity._session._aec_warmup_timer = object()
    else:
        activity._current_speech = SimpleNamespace(
            done=lambda: False, interrupted=False, allow_interruptions=False
        )
        activity._session.options.interruption["discard_audio_if_uninterruptible"] = True
    frame = _frame()
    activity.push_audio(frame)
    activity._session.amd.push_audio.assert_called_once_with(frame)
    muted = activity._audio_recognition._push_audio.call_args.kwargs["stt_frame"]
    assert bytes(muted.data) == bytes(len(frame.data) * frame.data.itemsize)
    activity._audio_recognition._push_audio.assert_called_once_with(frame, stt_frame=muted)
    activity._rt_session.push_audio.assert_called_once_with(muted)


def _activity(agent: Agent, stt: object, turn_detection: object = None) -> MagicMock:
    act = MagicMock(spec=AgentActivity)
    act.agent = agent
    act._audio_recognition = MagicMock()
    act._audio_recognition._detach_stt = AsyncMock(return_value=MagicMock())
    act._audio_recognition._detach_turn_detector = MagicMock(return_value=MagicMock())
    type(act).stt = PropertyMock(return_value=stt)
    act._turn_detection = turn_detection
    act._rt_session = None
    type(act).llm = PropertyMock(return_value=None)
    type(act).tools = PropertyMock(return_value=[])
    return act


class _CustomNodeAgent(Agent):
    def stt_node(self, audio: AsyncIterable[rtc.AudioFrame], model_settings: ModelSettings) -> None:
        return None


class _OtherCustomNodeAgent(Agent):
    def stt_node(self, audio: AsyncIterable[rtc.AudioFrame], model_settings: ModelSettings) -> None:
        return None


class _InheritedNodeAgent(_CustomNodeAgent):
    pass


class _OverriddenNodeAgent(_CustomNodeAgent):
    def stt_node(  # type: ignore[override]
        self, audio: AsyncIterable[rtc.AudioFrame], model_settings: ModelSettings
    ) -> None:
        return None


async def test_stt_pipeline_reused_for_same_stt_and_default_node() -> None:
    stt = MagicMock()
    old = _activity(Agent(instructions="a"), stt)

    resources = await AgentActivity._detach_reusable_resources(
        old, _activity(Agent(instructions="b"), stt)
    )

    assert resources.stt_pipeline is not None
    old._audio_recognition._detach_stt.assert_awaited_once()


_SHARED_STT = MagicMock()


@pytest.mark.parametrize(
    ("old_agent", "old_stt", "new_agent", "new_stt"),
    [
        pytest.param(Agent, MagicMock(), Agent, MagicMock(), id="different-stt"),
        pytest.param(Agent, None, Agent, _SHARED_STT, id="no-stt"),
        pytest.param(_CustomNodeAgent, _SHARED_STT, _OtherCustomNodeAgent, _SHARED_STT, id="nodes"),
        # a custom node is bound to the old agent and may touch its torn-down session
        pytest.param(
            _CustomNodeAgent, _SHARED_STT, _InheritedNodeAgent, _SHARED_STT, id="inherited-node"
        ),
        pytest.param(
            _CustomNodeAgent, _SHARED_STT, _OverriddenNodeAgent, _SHARED_STT, id="overridden-node"
        ),
    ],
)
async def test_stt_pipeline_not_reused(
    old_agent: type[Agent], old_stt: object, new_agent: type[Agent], new_stt: object
) -> None:
    resources = await AgentActivity._detach_reusable_resources(
        _activity(old_agent(instructions="a"), old_stt),
        _activity(new_agent(instructions="b"), new_stt),
    )
    assert resources.stt_pipeline is None


async def test_stt_pipeline_not_reused_without_audio_recognition() -> None:
    old = _activity(Agent(instructions="a"), _SHARED_STT)
    old._audio_recognition = None

    resources = await AgentActivity._detach_reusable_resources(
        old, _activity(Agent(instructions="b"), _SHARED_STT)
    )
    assert resources.stt_pipeline is None


@pytest.mark.parametrize("new_detector", ["same", "other", None])
async def test_turn_detector_stream_reused_only_for_same_detector(
    new_detector: str | None,
) -> None:
    detector = MagicMock(spec=_StreamingTurnDetector)
    old = _activity(Agent(instructions="a"), MagicMock(), turn_detection=detector)
    new = _activity(
        Agent(instructions="b"),
        MagicMock(),
        turn_detection={
            "same": detector,
            "other": MagicMock(spec=_StreamingTurnDetector),
            None: None,
        }[new_detector],
    )

    resources = await AgentActivity._detach_reusable_resources(old, new)

    reused = new_detector == "same"
    assert (resources.turn_detector_stream is not None) is reused
    assert old._audio_recognition._detach_turn_detector.called is reused


@pytest.mark.parametrize("step", [3600.0, -3600.0])
def test_pipeline_session_start_survives_a_wall_clock_step(
    step: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    wall_offset = 950.0
    monkeypatch.setattr(time, "time", lambda: 50.0 + wall_offset)
    monkeypatch.setattr(time, "perf_counter", lambda: 50.0)
    pipeline = object.__new__(_STTPipeline)
    pipeline.input_started_at = 990.0
    session_start = pipeline.session_start
    assert session_start is not None
    assert (session_start.monotonic_timestamp, session_start.wall_timestamp) == (40.0, 990.0)

    wall_offset += step
    # assigning the wall-clock start it already has must not re-pair it with the stepped clock
    pipeline.input_started_at = 990.0
    assert pipeline.session_start is session_start
    with pytest.raises(dataclasses.FrozenInstanceError):
        session_start.wall_timestamp += step  # type: ignore[misc]

    # a stream that continues the session reads the same start on both clocks
    session_clock = _SessionClock()
    session_clock.session_start = session_start
    assert session_clock.session_start is session_start
    assert _ConnectionClock(session_clock, 0.0).start_time_offset == 10.0


async def test_reused_stt_pipeline_keeps_input_anchor_and_rebinds_node() -> None:
    # stt end times are relative to the original stream start, so the anchor must carry over
    reused = object.__new__(_STTPipeline)
    reused.input_started_at = 1000.0
    reused._stt_node = MagicMock(name="previous_agent_node")
    ch = aio.Chan()  # type: ignore[var-annotated]
    ch.close()
    reused._event_ch = ch
    ar = object.__new__(AudioRecognition)
    ar._stt_consumer_atask = None
    ar._stt_pipeline = None
    ar._transcript_buffer = MagicMock()
    new_node = MagicMock(name="current_agent_node")

    ar._update_stt(new_node, pipeline=reused)

    assert ar._input_started_at == 1000.0
    # the previous agent's node is torn down; recreating through it would leave the agent deaf
    assert reused._stt_node is new_node
    if ar._stt_consumer_atask is not None:
        await ar._stt_consumer_atask


def _vad_event(type_: VADEventType, *, speech_duration: float = 0.0) -> VADEvent:
    return VADEvent(
        type=type_,
        samples_index=0,
        timestamp=time.time(),
        speech_duration=speech_duration,
        silence_duration=0.6 if type_ == VADEventType.END_OF_SPEECH else 0.0,
    )


def _vad_recognition() -> AudioRecognition:
    """An ``AudioRecognition`` with only the state its VAD events touch."""
    ar = AudioRecognition.__new__(AudioRecognition)
    ar._speech_start_time = None
    ar._vad_speech_started = False
    ar._user_silence_ev = asyncio.Event()
    ar._speaking = False
    ar._agent_speaking = False
    ar._turn_detector_stream = None
    ar._end_of_turn_task = None
    ar._user_turn_span = None
    ar._held_user_turns = []
    ar._realtime_transcription = False
    ar._user_turn_start = None
    ar._eou_wait_span = None
    ar._eou_wait_started_at_ns = None
    ar._eou_wait_rearms = 0
    ar._eou_wait_floor_ns = None
    ar._eou_wait_not_committed = 0
    ar._user_turn_resumes = 0
    ar._eou_detection_span = None
    ar._user_turn_committed = False
    # no end-of-turn detection: only the VAD-driven state is under test
    ar._vad_base_turn_detection = False
    ar._turn_detection_mode = None
    ar._stt = None
    ar._stt_pipeline = None
    ar._stt_model = None
    ar._stt_provider = None
    ar._audio_transcript = ""
    ar._audio_interim_transcript = ""
    ar._last_speaking_time = None
    ar._transcription_timeout_handle = None
    ar._active_vad_speech_started_at = None
    ar._turn_speech_duration = 0.0
    ar._hooks = MagicMock()
    ar._session = MagicMock()
    ar._session._root_span_context = None
    ar._session._room_io = None
    ar._session.options.transcription_timeout = None
    # agent speech hooks, with backchannel boundaries and adaptive interruption off
    ar._agent_speech_started_at = None
    ar._endpointing = MagicMock()
    ar._backchannel_boundary = None
    ar._backchannel_boundary_timer = None
    ar._backchannel_boundary_callback = None
    ar._interruption_enabled = False
    ar._interruption_ch = None
    ar._transcript_gate_active = False
    ar._overlap_open = False
    ar._flush_held_transcripts = MagicMock()  # type: ignore[method-assign]
    return ar


async def test_user_turn_start_persists_across_vad_bursts_in_one_turn() -> None:
    """The turn starts at its first burst; only the per-burst speech start moves."""
    ar = _vad_recognition()

    first_sos_at = time.time()
    await ar._on_vad_event(_vad_event(VADEventType.START_OF_SPEECH, speech_duration=5.0))
    turn_start = ar._user_turn_start
    first_burst_start = ar._speech_start_time
    assert turn_start == pytest.approx(first_sos_at - 5.0, abs=0.01)

    await ar._on_vad_event(_vad_event(VADEventType.END_OF_SPEECH, speech_duration=5.0))
    await asyncio.sleep(0.05)
    await ar._on_vad_event(_vad_event(VADEventType.START_OF_SPEECH))

    assert ar._user_turn_start == turn_start
    assert first_burst_start is not None and ar._speech_start_time is not None
    assert ar._speech_start_time > first_burst_start


async def test_turn_detector_hears_every_start_of_speech() -> None:
    """The first burst opens the turn; later bursts reach the detector with their own onset.
    ``_user_turn_start`` stays at the first burst."""
    ar = _vad_recognition()
    stream = MagicMock()
    ar._turn_detector_stream = stream

    await ar._on_vad_event(_vad_event(VADEventType.START_OF_SPEECH, speech_duration=5.0))
    turn_start = ar._user_turn_start
    await ar._on_vad_event(_vad_event(VADEventType.END_OF_SPEECH, speech_duration=5.0))
    await asyncio.sleep(0.05)
    await ar._on_vad_event(_vad_event(VADEventType.START_OF_SPEECH))

    assert ar._user_turn_start == turn_start
    assert stream.on_start_of_user_speech.call_args_list == [
        call(turn_start, new_turn=True),
        call(ar._speech_start_time, new_turn=False),
    ]


async def test_turn_detector_hears_agent_speech() -> None:
    """Agent speech reaches the detector."""
    ar = _vad_recognition()
    stream = MagicMock()
    ar._turn_detector_stream = stream

    ar._on_start_of_agent_speech(started_at=10.0)
    ar._on_end_of_agent_speech(ended_at=12.0)

    stream.on_start_of_agent_speech.assert_called_once_with(10.0)
    stream.on_end_of_agent_speech.assert_called_once_with(12.0)


@pytest.mark.parametrize("agent_speaking", [True, False])
async def test_detaching_the_turn_detector_ends_agent_speech(agent_speaking: bool) -> None:
    """A handoff detaches the stream; agent speech still playing ends there, because the
    adopting recognition never reports its end."""
    ar = _vad_recognition()
    stream = MagicMock()
    ar._turn_detector_stream = stream
    if agent_speaking:
        ar._on_start_of_agent_speech(started_at=10.0)

    assert ar._detach_turn_detector() is stream

    assert stream.on_end_of_agent_speech.called is agent_speaking


async def test_handoff_during_agent_speech_keeps_one_turn() -> None:
    """End to end: the old recognition hands the stream over while its agent speaks. The new
    recognition's user pauses and speaks again with no agent speech between: one turn."""
    old, transport = _recognition_with_detector()
    old._on_start_of_agent_speech(started_at=time.time())
    new = _vad_recognition()
    new._turn_detector_stream = old._detach_turn_detector()
    await asyncio.sleep(1.0)
    await new._on_vad_event(_vad_event(VADEventType.START_OF_SPEECH, speech_duration=0.3))
    await asyncio.sleep(0.8)
    await new._on_vad_event(_vad_event(VADEventType.END_OF_SPEECH))
    await asyncio.sleep(1.0)
    await new._on_vad_event(_vad_event(VADEventType.START_OF_SPEECH, speech_duration=0.3))

    assert await _turn_starts_through(new, transport) == [pytest.approx(0.3 + PREFIX_PADDING)]


async def test_turn_detector_hears_the_user_end_of_speech_back_dated() -> None:
    """The user's end of speech reaches the detector, back-dated from the VAD report."""
    ar = _vad_recognition()
    stream = MagicMock()
    ar._turn_detector_stream = stream

    await ar._on_vad_event(_vad_event(VADEventType.START_OF_SPEECH, speech_duration=0.5))
    reported_at = time.time()
    await ar._on_vad_event(_vad_event(VADEventType.END_OF_SPEECH, speech_duration=0.5))

    stream.on_end_of_user_speech.assert_called_once()
    ended_at = stream.on_end_of_user_speech.call_args.args[0]
    assert reported_at - ended_at == pytest.approx(0.6, abs=1e-3)  # the silence_duration


class _TurnStartTransport:
    """Records each turn start the stream hands its transport, in seconds before the end of
    the audio queued so far."""

    def __init__(self) -> None:
        self.turn_starts: list[float] = []

    def attach(self, stream: object) -> None:
        self._stream = stream

    async def run(self) -> None:
        await self._stream._drain_audio_channel()  # type: ignore[attr-defined]

    def run_inference(self, request_id: str, *, chat_ctx: object = None) -> None: ...
    def push_frame(self, frame: object) -> None: ...
    def flush(self) -> None: ...
    def detach(self) -> None: ...

    def on_start_of_turn(self, elapsed: float) -> None:
        self.turn_starts.append(elapsed)


async def _turn_starts_through(ar: AudioRecognition, transport: _TurnStartTransport) -> list[float]:
    stream = ar._turn_detector_stream
    assert isinstance(stream, _BaseStreamingTurnDetectorStream)
    stream.end_input()
    await stream._task
    return [round(t, 3) for t in transport.turn_starts]


def _recognition_with_detector() -> tuple[AudioRecognition, _TurnStartTransport]:
    ar = _vad_recognition()
    transport = _TurnStartTransport()
    detector = MagicMock()
    opts = TurnDetectorOptions(sample_rate=16000, thresholds=MagicMock())
    ar._turn_detector_stream = _BaseStreamingTurnDetectorStream(
        detector=detector, opts=opts, transport=transport, model="turn-detector-v1-mini"
    )
    return ar, transport


async def test_reply_after_a_backchannel_starts_the_turn_again() -> None:
    """End to end: a backchannel during agent speech opens the turn; the agent finishes, so
    the reply starts the turn again, PREFIX_PADDING before its onset."""
    ar, transport = _recognition_with_detector()

    ar._on_start_of_agent_speech(started_at=time.time())
    await asyncio.sleep(2.0)
    await ar._on_vad_event(_vad_event(VADEventType.START_OF_SPEECH, speech_duration=0.3))
    await asyncio.sleep(0.6)  # "mm-hm" ends 0.6 s before VAD reports it
    await ar._on_vad_event(_vad_event(VADEventType.END_OF_SPEECH))
    await asyncio.sleep(1.0)
    ar._on_end_of_agent_speech(ended_at=time.time())
    await asyncio.sleep(1.5)
    await ar._on_vad_event(_vad_event(VADEventType.START_OF_SPEECH, speech_duration=0.3))

    assert await _turn_starts_through(ar, transport) == [
        pytest.approx(0.3 + PREFIX_PADDING),  # the backchannel
        pytest.approx(0.3 + PREFIX_PADDING),  # the reply
    ]


async def test_reply_started_over_the_agent_keeps_its_start() -> None:
    """End to end: the user starts replying 0.3 s before the agent finishes and pauses; the
    next burst continues the reply, so the turn keeps its start."""
    ar, transport = _recognition_with_detector()

    ar._on_start_of_agent_speech(started_at=time.time())
    await asyncio.sleep(2.0)
    await ar._on_vad_event(_vad_event(VADEventType.START_OF_SPEECH, speech_duration=0.1))
    await asyncio.sleep(0.2)
    ar._on_end_of_agent_speech(ended_at=time.time())
    await asyncio.sleep(1.4)  # still speaking 0.8 s past the agent end, then silence
    await ar._on_vad_event(_vad_event(VADEventType.END_OF_SPEECH))
    await asyncio.sleep(1.0)
    await ar._on_vad_event(_vad_event(VADEventType.START_OF_SPEECH, speech_duration=0.3))

    assert await _turn_starts_through(ar, transport) == [pytest.approx(0.1 + PREFIX_PADDING)]


async def test_turn_without_a_known_start_keeps_the_detector_count() -> None:
    """A turn opened by end of speech (its start of speech fell in the previous turn) has no
    known start: the turn detector keeps counting from its last flush instead of hearing a
    start of now."""
    ar = _vad_recognition()
    stream = MagicMock()
    ar._turn_detector_stream = stream

    await ar._on_vad_event(_vad_event(VADEventType.END_OF_SPEECH, speech_duration=3.0))

    assert ar._user_turn_start is not None
    stream.on_start_of_user_speech.assert_not_called()
