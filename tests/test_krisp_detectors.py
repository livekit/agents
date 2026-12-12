"""Hermetic tests for the Krisp turn-taking and interruption-prediction streams.

The Krisp SDK is replaced by a scripted session pair, so these exercise only the
LiveKit-facing logic: when a ``predict()`` resolves, and which overlap verdicts
are emitted. They do not import or require the ``krisp_audio`` wheel.
"""

from __future__ import annotations

import asyncio
import enum
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from livekit import rtc
from livekit.agents.inference import (
    AgentSpeechEndedEvent,
    AgentSpeechStartedEvent,
    InterruptionDetectionError,
    OverlappingSpeechEvent,
    OverlapSpeechEndedEvent,
    OverlapSpeechStartedEvent,
)
from livekit.plugins.krisp import _krisp, _sdk, interruption, turn_detector

pytestmark = pytest.mark.unit

FRAME_SAMPLES = 320  # 20 ms at 16 kHz

# (voice, probability) per frame, given (frame index, bot_speaking)
Script = Callable[[int, bool], tuple[bool, float]]


class _ScriptedPair:
    def __init__(self, script: Script) -> None:
        self.frame_samples = FRAME_SAMPLES
        self.script = script
        self.calls: list[bool] = []  # bot_speaking per processed frame
        self.closed = False
        self.created_in: threading.Thread | None = None
        self.closed_in: threading.Thread | None = None

    def process(self, frame: np.ndarray, bot_speaking: bool) -> tuple[bool, float]:
        self.calls.append(bot_speaking)
        return self.script(len(self.calls) - 1, bot_speaking)

    def close(self) -> None:
        self.closed = True
        self.closed_in = threading.current_thread()


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("tt.kef", "ip.kef", "vad.kef"):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setenv("KRISP_VIVA_TT_MODEL_PATH", str(tmp_path / "tt.kef"))
    monkeypatch.setenv("KRISP_VIVA_IP_MODEL_PATH", str(tmp_path / "ip.kef"))
    monkeypatch.setenv("KRISP_VIVA_VAD_MODEL_PATH", str(tmp_path / "vad.kef"))
    return tmp_path


def _install(monkeypatch: pytest.MonkeyPatch, module: object, script: Script) -> _ScriptedPair:
    pair = _ScriptedPair(script)

    def factory(**_: object) -> _ScriptedPair:
        pair.created_in = threading.current_thread()
        return pair

    monkeypatch.setattr(module, "_SessionPair", factory)
    return pair


def _install_failing(monkeypatch: pytest.MonkeyPatch, module: object) -> None:
    def factory(**_: object) -> _ScriptedPair:
        raise RuntimeError("bad model")

    monkeypatch.setattr(module, "_SessionPair", factory)


def _frames(n: int) -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=np.zeros(n * FRAME_SAMPLES, dtype=np.int16).tobytes(),
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=n * FRAME_SAMPLES,
    )


def _samples(n: int) -> rtc.AudioFrame:
    """``n`` samples of 16 kHz silence, which need not make whole frames."""
    return rtc.AudioFrame(
        data=np.zeros(n, dtype=np.int16).tobytes(),
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=n,
    )


def _stereo_frames(n: int, *, left: int = 0, right: int = 0) -> rtc.AudioFrame:
    """``n`` frames of 16 kHz stereo audio, each channel at a constant level."""
    interleaved = np.empty(n * FRAME_SAMPLES * 2, dtype=np.int16)
    interleaved[0::2] = left
    interleaved[1::2] = right
    return rtc.AudioFrame(
        data=interleaved.tobytes(),
        sample_rate=16000,
        num_channels=2,
        samples_per_channel=n * FRAME_SAMPLES,
    )


async def _drain() -> None:
    for _ in range(20):
        await asyncio.sleep(0)
    await asyncio.sleep(0.05)  # lets the worker-thread calls (model load, processing) finish


# region: turn detector


def _speech_then_silence(speech: int, *, ready_after: int = 10) -> Script:
    """Voice for ``speech`` frames, then silence whose TT result is ready after ``ready_after``."""

    def script(i: int, bot_speaking: bool) -> tuple[bool, float]:
        if i < speech:
            return True, 0.0
        silent = i - speech
        return False, 0.0 if silent < ready_after else 0.9 + silent / 1000

    return script


async def test_predict_waits_for_fresh_result(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, turn_detector, _speech_then_silence(5))
    stream = turn_detector.TurnDetector().stream()

    stream.push_audio(_frames(5 + 3))  # speech plus a short pause, no result yet
    fut = stream.predict()
    await _drain()
    assert not fut.done()

    stream.push_audio(_frames(10))  # result becomes ready during this pause
    await _drain()
    assert fut.done()
    # resolved with the first fresh value (silent frame 10), not a later one
    assert fut.result().end_of_turn_probability == pytest.approx(0.910)
    await stream.aclose()


async def test_predict_resolves_immediately_when_ready(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, turn_detector, _speech_then_silence(5))
    stream = turn_detector.TurnDetector().stream()

    stream.push_audio(_frames(5 + 15))
    await _drain()
    fut = stream.predict()
    await _drain()
    assert fut.done()
    # resolved with the latest value of the pause (silent frame 14)
    assert fut.result().end_of_turn_probability == pytest.approx(0.914)
    await stream.aclose()


async def test_cancel_inference_resolves_with_zero(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, turn_detector, _speech_then_silence(5))
    stream = turn_detector.TurnDetector().stream()

    stream.push_audio(_frames(5))
    fut = stream.predict()
    stream.cancel_inference()
    assert fut.result().end_of_turn_probability == 0.0
    await stream.aclose()


async def test_new_speech_invalidates_previous_result(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def script(i: int, bot_speaking: bool) -> tuple[bool, float]:
        if i < 5 or 20 <= i < 25:
            return True, 0.0
        return False, 0.0 if (5 <= i < 15 or 25 <= i < 35) else 0.8

    _install(monkeypatch, turn_detector, script)
    stream = turn_detector.TurnDetector().stream()

    stream.push_audio(_frames(27))  # first turn ready, then speech again, short pause
    fut = stream.predict()
    await _drain()
    assert not fut.done()  # the earlier result belongs to the previous pause
    await stream.aclose()


async def test_flush_resets_tt_with_bot_speaking(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pair = _install(monkeypatch, turn_detector, _speech_then_silence(2))
    stream = turn_detector.TurnDetector().stream()

    stream.push_audio(_frames(3))
    stream.flush(reason="turn committed")
    stream.push_audio(_frames(3))
    await _drain()
    assert pair.calls == [False, False, False, True, False, False]
    await stream.aclose()
    assert pair.closed


async def test_flush_drops_the_ended_turns_partial_frame(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pair = _install(monkeypatch, turn_detector, _speech_then_silence(10))
    stream = turn_detector.TurnDetector().stream()

    stream.push_audio(_samples(FRAME_SAMPLES * 3 // 2))  # one frame, half a frame left over
    stream.flush(reason="turn committed")  # the turn ends between two Krisp frames
    stream.push_audio(_samples(FRAME_SAMPLES // 2))  # must not complete the stale half frame
    await _drain()
    assert pair.calls == [False]

    stream.push_audio(_samples(FRAME_SAMPLES // 2))  # the new turn's first whole frame
    await _drain()
    assert pair.calls == [False, True]  # it carries the reset
    await stream.aclose()


def _pause_rising(speech: int, *, start: float, step: float) -> Script:
    """Voice for ``speech`` frames, then a pause whose TT result (ready after 10 frames)
    starts at ``start`` and rises by ``step`` per frame."""

    def script(i: int, bot_speaking: bool) -> tuple[bool, float]:
        if i < speech:
            return True, 0.0
        silent = i - speech
        return False, 0.0 if silent < 10 else start + step * (silent - 10)

    return script


async def test_predict_waits_for_threshold_crossing(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, turn_detector, _pause_rising(5, start=0.2, step=0.02))
    stream = turn_detector.TurnDetector().stream()

    stream.push_audio(_frames(5 + 12))  # first fresh values (0.20, 0.22) are below 0.5
    fut = stream.predict()
    await _drain()
    assert not fut.done()

    stream.push_audio(_frames(20))
    await _drain()
    assert fut.done()
    # resolved on the first frame at or above the threshold (silent frame 25)
    assert fut.result().end_of_turn_probability == pytest.approx(0.5)
    await stream.aclose()


async def test_predict_answers_latest_value_after_budget(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, turn_detector, _pause_rising(5, start=0.2, step=0.001))
    stream = turn_detector.TurnDetector(max_prediction_delay=0.2).stream()  # 10 frames

    stream.push_audio(_frames(5 + 12))
    fut = stream.predict()
    stream.push_audio(_frames(9))
    await _drain()
    assert not fut.done()

    stream.push_audio(_frames(5))
    await _drain()
    assert fut.done()
    # budget ends on the 10th frame after the request (silent frame 21)
    assert fut.result().end_of_turn_probability == pytest.approx(0.211)
    await stream.aclose()


async def test_tt_models_load_and_close_off_the_event_loop(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pair = _install(monkeypatch, turn_detector, _speech_then_silence(0))
    stream = turn_detector.TurnDetector().stream()
    assert pair.created_in is None  # stream() returns without loading the models

    await _drain()
    assert pair.created_in is not None
    assert pair.created_in is not threading.main_thread()
    await stream.aclose()
    assert pair.closed
    assert pair.closed_in is not threading.main_thread()  # the last close destroys the SDK


async def test_tt_cancelled_close_releases_the_pair(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()

    def script(i: int, bot_speaking: bool) -> tuple[bool, float]:
        release.wait(5)  # holds the worker inside the SDK, so aclose() has to wait for it
        return True, 0.0

    pair = _install(monkeypatch, turn_detector, script)
    stream = turn_detector.TurnDetector().stream()
    stream.push_audio(_frames(1))
    await _drain()

    closing = asyncio.create_task(stream.aclose())
    await asyncio.sleep(0.05)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    release.set()
    assert pair.closed


async def test_tt_load_failure_commits_turns(models: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_failing(monkeypatch, turn_detector)
    stream = turn_detector.TurnDetector().stream()
    await _drain()

    stream.push_audio(_frames(3))  # ignored, no error
    fut = stream.predict()
    assert fut.result().end_of_turn_probability == 1.0
    await stream.aclose()


async def test_tt_processing_failure_answers_immediately(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def script(i: int, bot_speaking: bool) -> tuple[bool, float]:
        if i >= 3:
            raise RuntimeError("native failure")
        return True, 0.0

    _install(monkeypatch, turn_detector, script)
    stream = turn_detector.TurnDetector().stream()

    stream.push_audio(_frames(2))
    pending = stream.predict()
    stream.push_audio(_frames(2))  # the 4th frame fails
    await _drain()

    # the request in flight and every later one answer at once, instead of timing out
    assert pending.result().end_of_turn_probability == 1.0
    later = stream.predict()
    assert later.result().end_of_turn_probability == 1.0
    stream.push_audio(_frames(1))  # ignored, no error
    await stream.aclose()


async def test_detector_satisfies_streaming_protocol(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from livekit.agents.voice.turn import _StreamingTurnDetector, _StreamingTurnDetectorStream

    _install(monkeypatch, turn_detector, _speech_then_silence(0))
    detector = turn_detector.TurnDetector()
    stream = detector.stream()
    assert isinstance(detector, _StreamingTurnDetector)
    assert isinstance(stream, _StreamingTurnDetectorStream)
    await stream.aclose()


# endregion

# region: interruption detector


async def _collect(stream: interruption.InterruptionDetectorStream) -> list[OverlappingSpeechEvent]:
    events: list[OverlappingSpeechEvent] = []

    async def _read() -> None:
        async for ev in stream:
            events.append(ev)

    task = asyncio.create_task(_read())
    await _drain()
    task.cancel()
    return events


def _ip_script(probabilities: list[float]) -> Script:
    def script(i: int, bot_speaking: bool) -> tuple[bool, float]:
        p = probabilities[i] if i < len(probabilities) else 0.0
        return p > 0.0, p if bot_speaking else 0.0

    return script


async def test_interruption_detected_during_overlap(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pair = _install(monkeypatch, interruption, _ip_script([0.0, 0.2, 0.4, 0.7, 0.9]))
    detector = interruption.InterruptionDetector()
    emitted: list[OverlappingSpeechEvent] = []
    detector.on("overlapping_speech", emitted.append)
    stream = detector.stream()

    stream.push_frame(AgentSpeechStartedEvent())
    stream.push_frame(OverlapSpeechStartedEvent(speech_duration=0.0, started_at=1.0))
    stream.push_frame(_frames(5))
    stream.push_frame(OverlapSpeechEndedEvent(ended_at=2.0))
    events = await _collect(stream)

    assert [ev.is_interruption for ev in events] == [True]  # one verdict per overlap
    assert events[0].probability == pytest.approx(0.7)
    assert emitted == events
    assert pair.calls == [True] * 5
    await stream.aclose()


async def test_stereo_audio_is_scored_during_an_overlap(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pair = _install(monkeypatch, interruption, _ip_script([0.9]))
    stream = interruption.InterruptionDetector().stream()

    stream.push_frame(AgentSpeechStartedEvent())
    stream.push_frame(OverlapSpeechStartedEvent(speech_duration=0.0, started_at=1.0))
    stream.push_frame(_stereo_frames(1))
    stream.push_frame(OverlapSpeechEndedEvent(ended_at=2.0))
    events = await _collect(stream)

    # stereo frames used to be skipped, so every overlap ended as a backchannel
    assert pair.calls == [True]
    assert [ev.is_interruption for ev in events] == [True]
    await stream.aclose()


async def test_backchannel_reported_when_overlap_ends(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, interruption, _ip_script([0.1, 0.2, 0.1]))
    stream = interruption.InterruptionDetector().stream()

    stream.push_frame(AgentSpeechStartedEvent())
    stream.push_frame(OverlapSpeechStartedEvent(speech_duration=0.0, started_at=1.0))
    stream.push_frame(_frames(3))
    stream.push_frame(OverlapSpeechEndedEvent(ended_at=1.5, agent_ended=False))
    events = await _collect(stream)

    assert len(events) == 1
    assert events[0].is_interruption is False
    assert events[0].detection_delay == pytest.approx(0.5)
    await stream.aclose()


async def test_no_verdict_without_agent_speech(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pair = _install(monkeypatch, interruption, _ip_script([0.9, 0.9]))
    stream = interruption.InterruptionDetector().stream()

    stream.push_frame(AgentSpeechEndedEvent())  # no agent turn to end: nothing to reset
    stream.push_frame(OverlapSpeechStartedEvent(speech_duration=0.0, started_at=1.0))
    stream.push_frame(_frames(2))
    stream.push_frame(OverlapSpeechEndedEvent(ended_at=2.0))
    events = await _collect(stream)

    assert events == []
    assert pair.calls == []  # Krisp IP idles while the agent is silent, so it isn't called
    await stream.aclose()


async def test_agent_speech_end_resets_krisp_once(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pair = _install(monkeypatch, interruption, _ip_script([0.1] * 4))
    stream = interruption.InterruptionDetector().stream()

    stream.push_frame(AgentSpeechStartedEvent())
    stream.push_frame(_frames(2))
    stream.push_frame(AgentSpeechEndedEvent())
    stream.push_frame(_frames(2))  # the agent is silent: skipped
    stream.push_frame(AgentSpeechStartedEvent())
    stream.push_frame(_frames(1))
    await _collect(stream)

    # one silent botSpeaking=False frame lets Krisp reset IP between the two agent turns
    assert pair.calls == [True, True, False, True]
    await stream.aclose()


async def test_quick_agent_restart_still_resets_krisp(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pair = _install(monkeypatch, interruption, _ip_script([0.1] * 3))
    stream = interruption.InterruptionDetector().stream()

    stream.push_frame(AgentSpeechStartedEvent())
    stream.push_frame(_frames(1))
    stream.push_frame(AgentSpeechEndedEvent())
    stream.push_frame(AgentSpeechStartedEvent())  # no audio in between
    stream.push_frame(_frames(1))
    await _collect(stream)

    assert pair.calls == [True, False, True]
    await stream.aclose()


async def test_audio_before_a_gap_is_not_glued_to_the_next_turn(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pair = _install(monkeypatch, interruption, _ip_script([0.1] * 3))
    stream = interruption.InterruptionDetector().stream()

    stream.push_frame(AgentSpeechStartedEvent())
    stream.push_frame(_samples(FRAME_SAMPLES * 3 // 2))  # one frame, half a frame left over
    stream.push_frame(AgentSpeechEndedEvent())
    stream.push_frame(AgentSpeechStartedEvent())
    stream.push_frame(_samples(FRAME_SAMPLES // 2))  # would complete the stale half frame
    await _collect(stream)

    assert pair.calls == [True, False]  # the leftover half frame was dropped
    await stream.aclose()


async def test_ip_load_failure_emits_unrecoverable_error(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_failing(monkeypatch, interruption)
    detector = interruption.InterruptionDetector()
    errors: list[InterruptionDetectionError] = []
    detector.on("error", errors.append)
    stream = detector.stream()

    stream.push_frame(AgentSpeechStartedEvent())
    stream.push_frame(_frames(2))  # still accepted after the failure
    await _drain()

    assert len(errors) == 1
    assert errors[0].recoverable is False
    await stream.aclose()


async def test_new_overlap_does_not_reuse_previous_score(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, interruption, _ip_script([0.8, 0.8, 0.1, 0.1]))
    stream = interruption.InterruptionDetector().stream()

    stream.push_frame(AgentSpeechStartedEvent())
    stream.push_frame(OverlapSpeechStartedEvent(speech_duration=0.0, started_at=1.0))
    stream.push_frame(_frames(2))  # 0.8: interruption
    stream.push_frame(OverlapSpeechEndedEvent(ended_at=1.5))
    # a second overlap must not be judged on the first one's 0.8
    stream.push_frame(OverlapSpeechStartedEvent(speech_duration=0.0, started_at=2.0))
    stream.push_frame(_frames(2))  # 0.1
    stream.push_frame(OverlapSpeechEndedEvent(ended_at=2.5))
    events = await _collect(stream)

    assert [ev.is_interruption for ev in events] == [True, False]
    await stream.aclose()


async def test_ip_processing_failure_emits_unrecoverable_error(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def script(i: int, bot_speaking: bool) -> tuple[bool, float]:
        if i >= 1:
            raise RuntimeError("native failure")
        return True, 0.1

    _install(monkeypatch, interruption, script)
    detector = interruption.InterruptionDetector()
    errors: list[InterruptionDetectionError] = []
    detector.on("error", errors.append)
    stream = detector.stream()

    stream.push_frame(AgentSpeechStartedEvent())
    stream.push_frame(_frames(2))  # the 2nd frame fails
    await _drain()
    stream.push_frame(_frames(1))  # still accepted until the session detaches the stream
    await _drain()

    assert len(errors) == 1
    assert errors[0].recoverable is False
    await stream.aclose()


async def test_ip_closes_off_the_event_loop(models: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pair = _install(monkeypatch, interruption, _ip_script([]))
    stream = interruption.InterruptionDetector().stream()
    await _drain()
    await stream.aclose()

    assert pair.closed
    assert pair.closed_in is not threading.main_thread()  # the last close destroys the SDK


async def test_pair_loaded_after_close_is_closed_off_the_event_loop(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded = threading.Event()
    pair = _ScriptedPair(_ip_script([]))

    def factory(**_: object) -> _ScriptedPair:
        loaded.wait(5)
        return pair

    monkeypatch.setattr(interruption, "_SessionPair", factory)
    stream = interruption.InterruptionDetector().stream()
    await _drain()
    await stream.aclose()  # while the models are still loading
    assert not pair.closed

    loaded.set()
    await _drain()
    assert pair.closed
    assert pair.closed_in is not threading.main_thread()


async def test_load_cancelled_by_job_shutdown_closes_the_pair_off_the_event_loop() -> None:
    started = threading.Event()
    loaded = threading.Event()
    pair = _ScriptedPair(_ip_script([]))

    def factory() -> _ScriptedPair:
        started.set()
        loaded.wait(5)
        return pair

    before = asyncio.all_tasks()
    task = asyncio.create_task(_sdk.open_in_thread(factory))
    assert await asyncio.to_thread(started.wait, 5)  # the models are loading
    # a job shutdown cancels every pending task, including any the load started itself
    for pending in asyncio.all_tasks() - before:
        pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    loaded.set()
    await _drain()
    assert pair.closed
    assert pair.closed_in is not threading.main_thread()


async def test_pair_loaded_but_not_taken_is_closed_off_the_event_loop() -> None:
    pair = _ScriptedPair(_ip_script([]))
    ready = threading.Event()

    def factory() -> _ScriptedPair:
        ready.set()
        return pair

    task = asyncio.create_task(_sdk.open_in_thread(factory))
    await asyncio.sleep(0)
    assert ready.wait(5)
    time.sleep(0.1)  # the pair is loaded, but the task hasn't resumed to take it yet
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await _drain()
    assert pair.closed
    assert pair.closed_in is not threading.main_thread()


class _LicensingError(enum.Enum):
    """Stands in for ``krisp_audio.LicensingError``."""

    LicenseExpired = 1
    NetworkError = 9


async def test_ip_license_failure_emits_unrecoverable_error(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _sdk._KrispLicenseSDKManager
    monkeypatch.setattr(manager, "_license_error", None)
    _install(monkeypatch, interruption, _ip_script([]))
    detector = interruption.InterruptionDetector()
    errors: list[InterruptionDetectionError] = []
    detector.on("error", errors.append)
    stream = detector.stream()
    stream.push_frame(AgentSpeechStartedEvent())

    # Krisp keeps processing through transient errors during its grace period
    manager._licensing_error_callback(_LicensingError.NetworkError, "offline")
    stream.push_frame(_frames(1))
    await _drain()
    assert errors == []

    # from here on Krisp passes audio through, and IP would score every frame 0
    manager._licensing_error_callback(_LicensingError.LicenseExpired, "expired")
    stream.push_frame(_frames(1))
    await _drain()

    assert len(errors) == 1
    assert errors[0].recoverable is False
    await stream.aclose()


async def test_tt_license_failure_ends_turns_on_vad_timing(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _sdk._KrispLicenseSDKManager
    monkeypatch.setattr(manager, "_license_error", None)
    pair = _install(monkeypatch, turn_detector, _speech_then_silence(1))
    stream = turn_detector.TurnDetector().stream()

    # Krisp keeps processing through transient errors during its grace period
    manager._licensing_error_callback(_LicensingError.NetworkError, "offline")
    stream.push_audio(_frames(1))
    await _drain()
    assert len(pair.calls) == 1

    # from here on Krisp passes audio through, and TT would answer 0 for every pause
    manager._licensing_error_callback(_LicensingError.LicenseExpired, "expired")
    pending = stream.predict()
    stream.push_audio(_frames(1))
    await _drain()

    assert len(pair.calls) == 1  # the pass-through frame is not scored
    # TT is off: the request in flight and every later one answer 1.0, so turns end on VAD timing
    assert pending.result().end_of_turn_probability == 1.0
    assert stream.predict().result().end_of_turn_probability == 1.0
    await stream.aclose()
    assert pair.closed  # a switched-off stream still releases the SDK


# endregion

# region: shared runtime


class _BlockingSession:
    """Krisp session whose process() blocks until released, to hold a call in flight."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def process(self, frame: np.ndarray, voice: bool, bot_speaking: bool) -> float:
        self.entered.set()
        self.release.wait(5)
        return 0.5


class _ConstantVad:
    def process(self, frame: np.ndarray) -> float:
        return 1.0


def test_close_waits_for_in_flight_process(monkeypatch: pytest.MonkeyPatch) -> None:
    released: list[bool] = []
    monkeypatch.setattr(_sdk._KrispLicenseSDKManager, "release", lambda: released.append(True))
    session = _BlockingSession()
    pair = object.__new__(_sdk._SessionPair)
    pair._lock = threading.Lock()
    pair._released = False
    pair._vad_threshold = 0.5
    pair._vad = _ConstantVad()
    pair._session = session
    frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)

    worker = threading.Thread(target=pair.process, args=(frame, True))
    worker.start()
    assert session.entered.wait(5)

    closer = threading.Thread(target=pair.close)
    closer.start()
    closer.join(0.2)
    assert closer.is_alive()  # close() waits while process() is inside the SDK
    assert released == []

    session.release.set()
    worker.join(5)
    closer.join(5)
    assert not closer.is_alive()
    assert released == [True]  # the SDK reference is released only afterwards
    assert pair.process(frame, True) == (False, 0.0)  # a late call is a no-op


def _install_krisp_audio(
    monkeypatch: pytest.MonkeyPatch, *, licensing: bool = True
) -> SimpleNamespace:
    """Install a stand-in ``krisp_audio`` wheel and start from an unused SDK manager.

    The module's ``inits`` collects the arguments of each ``globalInit`` call, and its
    ``destroys`` grows by one with each ``globalDestroy`` call.
    """
    sessions = SimpleNamespace(create=lambda cfg: object())
    module = SimpleNamespace(
        inits=[],
        destroys=[],
        getVersion=lambda: SimpleNamespace(major=9, minor=23, patch=0),
        LogLevel=SimpleNamespace(Off="off"),
        SamplingRate=SimpleNamespace(
            Sr8000Hz=8000,
            Sr16000Hz=16000,
            Sr24000Hz=24000,
            Sr32000Hz=32000,
            Sr44100Hz=44100,
            Sr48000Hz=48000,
        ),
        FrameDuration=SimpleNamespace(Fd10ms=10, Fd15ms=15, Fd20ms=20, Fd30ms=30, Fd32ms=32),
        ModelInfo=SimpleNamespace,
        VadSessionConfig=SimpleNamespace,
        TtSessionConfig=SimpleNamespace,
        IpSessionConfig=SimpleNamespace,
        VadFloat=sessions,
        TtFloat=sessions,
        IpFloat=sessions,
    )
    module.globalInit = lambda *args: module.inits.append(args)
    module.globalDestroy = lambda: module.destroys.append(True)
    if licensing:
        module.LicensingError = _LicensingError  # only UAR builds expose it
    monkeypatch.setitem(sys.modules, "krisp_audio", module)
    manager = _sdk._KrispLicenseSDKManager
    monkeypatch.setattr(manager, "_reference_count", 0)
    for state in ("_module", "_sample_rates", "_frame_durations", "_license_key", "_license_error"):
        monkeypatch.setattr(manager, state, None)
    return module


@pytest.mark.parametrize("licensing", [True, False], ids=["uar-build", "regular-build"])
def test_sdk_init_matches_the_krisp_build(monkeypatch: pytest.MonkeyPatch, licensing: bool) -> None:
    module = _install_krisp_audio(monkeypatch, licensing=licensing)
    calls = module.inits
    manager = _sdk._KrispLicenseSDKManager

    assert manager.acquire("api-key") is module
    if licensing:
        manager._licensing_error_callback(_LicensingError.LicenseExpired, "expired")
        assert manager.license_error() is not None
    manager.release()

    # UAR builds take the API key and a licensing callback; regular builds take neither
    assert len(calls) == 1
    if licensing:
        assert calls[0][:2] == ("", "api-key")
        assert len(calls[0]) == 5
    else:
        assert calls[0][0] == ""
        assert "api-key" not in calls[0]
        assert len(calls[0]) == 3

    if licensing:
        # a later job initializes Krisp again: the old SDK's license error must not switch
        # off that job's TT and IP
        manager.acquire("api-key")
        assert manager.license_error() is None
        manager.release()


def test_uar_build_without_a_key_names_the_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[object, ...]] = []
    module = SimpleNamespace(
        globalInit=lambda *args: calls.append(args), LicensingError=_LicensingError
    )
    monkeypatch.setitem(sys.modules, "krisp_audio", module)
    manager = _sdk._KrispLicenseSDKManager
    monkeypatch.setattr(manager, "_reference_count", 0)
    monkeypatch.setattr(manager, "_module", None)
    monkeypatch.setattr(manager, "_license_error", None)

    with pytest.raises(RuntimeError, match="KRISP_VIVA_SDK_LICENSE_KEY"):
        manager.acquire("")

    assert calls == []  # Krisp itself is never started
    assert manager._reference_count == 0


def test_second_license_key_is_rejected_while_krisp_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _install_krisp_audio(monkeypatch)
    manager = _sdk._KrispLicenseSDKManager
    manager.acquire("key-a")

    # Krisp would report this caller's usage under key-a
    with pytest.raises(RuntimeError, match="different license key") as rejected:
        manager.acquire("key-b")
    assert "key-a" not in str(rejected.value) and "key-b" not in str(rejected.value)
    # whoever runs under key-a is untouched
    assert manager._reference_count == 1
    assert [init[1] for init in module.inits] == ["key-a"]
    assert module.destroys == []

    manager.acquire("key-a")  # the same key shares the SDK
    manager.acquire("")  # and so does a caller with no key of its own
    for _ in range(2):
        manager.release()
    # one reference is left: Krisp still runs under key-a
    with pytest.raises(RuntimeError, match="different license key"):
        manager.acquire("key-b")
    manager.release()
    assert module.destroys == [True]
    assert manager._license_key is None  # the key is not kept once Krisp is shut down

    # the process can then start Krisp under another key
    manager.acquire("key-b")
    assert [init[1] for init in module.inits] == ["key-a", "key-b"]
    manager.release()


def test_regular_build_never_compares_license_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _install_krisp_audio(monkeypatch, licensing=False)
    manager = _sdk._KrispLicenseSDKManager

    # regular builds have no licensing, so the keys never reach Krisp
    manager.acquire("key-a")
    manager.acquire("key-b")
    manager.release()
    manager.release()

    assert len(module.inits) == 1
    assert module.destroys == [True]


async def test_tt_with_a_second_license_key_ends_turns_on_vad_timing(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _install_krisp_audio(monkeypatch)
    manager = _sdk._KrispLicenseSDKManager
    manager.acquire("key-a")  # e.g. a Krisp noise filter already running in this process

    same_key = turn_detector.TurnDetector(license_key="key-a").stream()
    other_key = turn_detector.TurnDetector(license_key="key-b").stream()
    await _drain()

    # TT starts under the key Krisp runs with. Under another key it does not: it is off,
    # so its turns end on VAD timing
    assert manager._reference_count == 2
    assert other_key.predict().result().end_of_turn_probability == 1.0
    await same_key.aclose()
    await other_key.aclose()
    assert manager._reference_count == 1  # the running component keeps its SDK
    assert module.destroys == []
    manager.release()


async def test_ip_with_a_second_license_key_emits_unrecoverable_error(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _install_krisp_audio(monkeypatch)
    manager = _sdk._KrispLicenseSDKManager
    manager.acquire("key-a")

    errors: dict[str, list[InterruptionDetectionError]] = {"key-a": [], "key-b": []}
    streams: list[interruption.InterruptionDetectorStream] = []
    for key, seen in errors.items():
        detector = interruption.InterruptionDetector(license_key=key)
        detector.on("error", seen.append)
        streams.append(detector.stream())
    await _drain()

    # IP starts under the key Krisp runs with. Under another key it does not, and its
    # unrecoverable error makes the session fall back to VAD interruption
    assert manager._reference_count == 2
    assert errors["key-a"] == []
    assert [error.recoverable for error in errors["key-b"]] == [False]
    for stream in streams:
        await stream.aclose()
    assert manager._reference_count == 1  # the running component keeps its SDK
    assert module.destroys == []
    manager.release()


def test_noise_filter_with_a_second_license_key_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _install_krisp_audio(monkeypatch)
    manager = _sdk._KrispLicenseSDKManager
    manager.acquire("key-a")

    # built in two steps, to keep hold of the filter its constructor rejects
    noise_filter = object.__new__(_krisp._KrispLicenseFrameProcessor)
    with pytest.raises(RuntimeError, match="different license key"):
        _krisp._KrispLicenseFrameProcessor.__init__(
            noise_filter, license_key="key-b", model_path="nc.kef"
        )
    noise_filter.__del__()  # finalizing it gives back no SDK reference: it never got one

    assert manager._reference_count == 1
    assert module.destroys == []
    manager.release()


def test_chunker_drops_buffered_samples_on_rate_change() -> None:
    chunker = _sdk._FrameChunker(FRAME_SAMPLES)
    n48 = 480  # 10 ms at 48 kHz, resampled to fewer than FRAME_SAMPLES samples
    chunker.push(
        rtc.AudioFrame(
            data=np.full(n48, 1000, dtype=np.int16).tobytes(),
            sample_rate=48000,
            num_channels=1,
            samples_per_channel=n48,
        )
    )
    frames = chunker.push(
        rtc.AudioFrame(
            data=np.full(FRAME_SAMPLES, 3000, dtype=np.int16).tobytes(),
            sample_rate=16000,
            num_channels=1,
            samples_per_channel=FRAME_SAMPLES,
        )
    )
    assert len(frames) == 1
    np.testing.assert_allclose(frames[0], 3000 / 32768.0)  # no 48 kHz leftovers mixed in


def test_chunker_downmixes_stereo() -> None:
    chunker = _sdk._FrameChunker(FRAME_SAMPLES)
    frames = chunker.push(_stereo_frames(1, left=1000, right=3000))
    assert len(frames) == 1
    np.testing.assert_allclose(frames[0], 2000 / 32768.0)  # the average of both channels


@pytest.mark.parametrize("sample_rate", [16000, 24000, 48000])
@pytest.mark.parametrize("channels", [2, 3])
def test_chunker_downmixes_before_resampling(sample_rate: int, channels: int) -> None:
    n = sample_rate // 10  # 100 ms
    levels = [1000 * (c + 1) for c in range(channels)]
    multi = rtc.AudioFrame(
        data=np.tile(np.array(levels, dtype=np.int16), n).tobytes(),
        sample_rate=sample_rate,
        num_channels=channels,
        samples_per_channel=n,
    )
    mono = rtc.AudioFrame(
        data=np.full(n, sum(levels) // channels, dtype=np.int16).tobytes(),
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=n,
    )
    from_multi = _sdk._FrameChunker(FRAME_SAMPLES).push(multi)
    from_mono = _sdk._FrameChunker(FRAME_SAMPLES).push(mono)

    # the chunker's resampler is mono: the audio must be downmixed before it, or it comes
    # out twice as long. Downmixed audio matches its mono average. Each resampler dithers
    # its own int16 output, so two of them agree to within a few steps, not sample for sample.
    assert len(from_multi) == len(from_mono) > 0
    np.testing.assert_allclose(np.stack(from_multi), np.stack(from_mono), rtol=0, atol=4 / 32768.0)


# endregion
