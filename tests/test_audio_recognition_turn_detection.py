"""AudioRecognition policy for streaming turn detection: requests, dedup, timeouts."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from livekit.agents import LanguageCode, llm, stt, vad
from livekit.agents.telemetry import trace_types
from livekit.agents.utils import aio
from livekit.agents.voice.audio_recognition import AudioRecognition
from livekit.agents.voice.endpointing import BaseEndpointing, GradedEndpointing
from livekit.agents.voice.turn import (
    TurnDetectionEvent,
    _StreamingTurnDetector,
    _StreamingTurnDetectorStream,
)

pytestmark = [pytest.mark.audio_eot, pytest.mark.virtual_time, pytest.mark.no_concurrent]

# ---------------------------------------------------------------------------
# Resumed-speech handling during the endpointing window
# ---------------------------------------------------------------------------


def _make_full_recognition_for_eou() -> AudioRecognition:
    """Wire enough of AudioRecognition to drive `_run_eou_detection`."""
    ar = AudioRecognition.__new__(AudioRecognition)
    ar._session = MagicMock()
    ar._session._root_span_context = None
    ar._hooks = MagicMock()
    ar._hooks.on_end_of_turn.return_value = False  # don't commit
    ar._stt = None
    ar._stt_pipeline = None
    ar._stt_flush_requested = False
    ar._stt_turn_ended = False
    ar._audio_interim_transcript = ""
    ar._audio_preflight_transcript = ""
    ar._turn_backchannel_over_agent = False
    ar._transcription_timeout_handle = None
    ar._active_vad_speech_started_at = None
    ar._audio_transcript = ""
    ar._turn_detection_mode = "vad"

    # turn_detector must be an _StreamingTurnDetector for the speaking-guard
    # variant to be chosen.
    ar._turn_detector = MagicMock(spec=_StreamingTurnDetector)

    # spec= on _StreamingTurnDetectorStream so the runtime_checkable isinstance
    # narrowing in audio_recognition's streaming branch sees the mock as the
    # streaming flavor.
    stream_mock = MagicMock(spec=_StreamingTurnDetectorStream)
    stream_mock.supports_language = AsyncMock(return_value=True)
    stream_mock.unlikely_threshold = AsyncMock(return_value=0.5)
    # backchannel disabled by default (server sent no thresholds); the
    # backchannel-emit tests override this with a positive threshold.
    stream_mock.backchannel_threshold = AsyncMock(return_value=None)
    # each call hands out a fresh pending future, mirroring the real
    # predict; tests install resolved/pending futures directly on
    # ar._turn_detector_prediction_fut to model cached/awaiting predictions
    stream_mock.predict = MagicMock(side_effect=lambda **kwargs: asyncio.Future())
    stream_mock.flush = MagicMock()
    stream_mock.cancel_inference = MagicMock()
    stream_mock.prediction_timeout = 0.01
    ar._turn_detector_stream = stream_mock
    ar._turn_detector_prediction_fut = None
    ar._turn_detector_flushed = False
    ar._turn_detector_late_prediction_warned = False
    ar._agent_speaking = False
    ar._interruption_enabled = False
    ar._interruption_ch = None
    ar._vad_base_turn_detection = False

    endpointing = MagicMock()
    endpointing.min_delay = 0.01
    endpointing.max_delay = 0.5  # long enough for the guard to fire mid-sleep
    endpointing.delay_for = MagicMock(
        side_effect=lambda probability, threshold: (
            endpointing.max_delay if probability < threshold else endpointing.min_delay
        )
    )
    ar._endpointing = endpointing

    ar._ensure_user_turn_span = MagicMock(  # type: ignore[method-assign]
        return_value=MagicMock(is_recording=MagicMock(return_value=False))
    )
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
    ar._user_silence_ev = asyncio.Event()
    ar._speaking = False
    ar._final_transcript_confidence = []
    ar._stt_request_ids = []
    ar._stt_events = []
    ar._last_speaking_time = None
    ar._last_final_transcript_time = None
    ar._speech_start_time = None
    ar._vad_speech_started = False
    ar._end_of_turn_task = None
    ar._user_turn_committed = False
    ar._vad = None
    ar._last_language = None
    ar._last_emitted_prediction = None
    ar._closing = asyncio.Event()
    return ar


def _make_chat_ctx_stub() -> MagicMock:
    """ChatContext stub for the calls `_run_eou_detection` makes."""
    ctx = MagicMock()
    ctx.copy = MagicMock(return_value=ctx)
    ctx.add_message = MagicMock()
    ctx.items = []
    return ctx


class TestLanguageTracking:
    def test_non_specific_language_does_not_replace_concrete_language(self) -> None:
        ar = AudioRecognition.__new__(AudioRecognition)
        ar._last_language = LanguageCode("en")

        ar._update_last_language(LanguageCode("multi"), "ambiguous phrase")

        assert ar._last_language == LanguageCode("en")

    def test_non_specific_language_does_not_initialize_language(self) -> None:
        ar = AudioRecognition.__new__(AudioRecognition)
        ar._last_language = None

        ar._update_last_language(LanguageCode("multi"), "we")

        assert ar._last_language is None

    def test_concrete_language_still_updates_after_long_transcript(self) -> None:
        ar = AudioRecognition.__new__(AudioRecognition)
        ar._last_language = LanguageCode("en")

        ar._update_last_language(LanguageCode("fr"), "bonjour")

        assert ar._last_language == LanguageCode("fr")


def _resolved_prediction(
    probability: float,
    *,
    inference_duration: float | None = None,
    detection_delay: float | None = None,
    backchannel_probability: float | None = None,
) -> tuple[asyncio.Future[TurnDetectionEvent], TurnDetectionEvent]:
    """A resolved prediction future, as if the transport already answered."""
    event = TurnDetectionEvent(
        type="eot_prediction",
        last_speaking_time=time.time(),
        end_of_turn_probability=probability,
        inference_duration=inference_duration,
        detection_delay=detection_delay,
        backchannel_probability=backchannel_probability,
    )
    fut: asyncio.Future[TurnDetectionEvent] = asyncio.Future()
    fut.set_result(event)
    return fut, event


class TestResumedSpeechAbortsCommit:
    async def test_sos_during_bounce_cancels_commit(self) -> None:
        """Speech starting during the endpointing delay cancels the pending commit."""
        ar = _make_full_recognition_for_eou()
        chat_ctx = _make_chat_ctx_stub()
        # sub-threshold prediction (0.2 < 0.5) extends endpointing to max_delay
        ar._turn_detector_prediction_fut, _ = _resolved_prediction(0.2)

        ar._run_eou_detection(chat_ctx, trigger="vad")
        task = ar._end_of_turn_task
        assert task is not None

        # The bounce is parked in the ~0.5 s endpointing sleep. Resumed speech
        # well inside that window tears the bounce down (audio_recognition's
        # SOS handler cancels ``_end_of_turn_task``).
        await asyncio.sleep(0.05)
        await ar._on_vad_event(_start_of_speech())

        with contextlib.suppress(asyncio.CancelledError):
            await task
        assert task.cancelled()
        ar._hooks.on_end_of_turn.assert_not_called()


class TestGradedEndpointing:
    @staticmethod
    async def _wait_before_commit(endpointing: BaseEndpointing, probability: float) -> float:
        ar = _make_full_recognition_for_eou()  # the detector's threshold is 0.5
        ar._endpointing = endpointing
        ar._last_speaking_time = started_at = time.time()
        ar._turn_detector_prediction_fut, _ = _resolved_prediction(probability)

        ar._run_eou_detection(_make_chat_ctx_stub(), trigger="vad")
        assert ar._end_of_turn_task is not None
        await ar._end_of_turn_task
        ar._hooks.on_end_of_turn.assert_called_once()
        return time.time() - started_at

    async def test_near_miss_replies_sooner_than_fixed(self) -> None:
        fixed = BaseEndpointing(min_delay=0.3, max_delay=2.5)
        graded = GradedEndpointing(min_delay=0.3, max_delay=2.5)

        assert await self._wait_before_commit(fixed, 0.45) == pytest.approx(2.5, abs=0.01)
        assert await self._wait_before_commit(graded, 0.45) == pytest.approx(
            graded.delay_for(0.45, 0.5), abs=0.01
        )
        assert graded.delay_for(0.45, 0.5) < 1.0

    async def test_confident_predictions_match_fixed(self) -> None:
        graded = GradedEndpointing(min_delay=0.3, max_delay=2.5)

        assert await self._wait_before_commit(graded, 0.99) == pytest.approx(0.3, abs=0.01)
        assert await self._wait_before_commit(graded, 0.001) == pytest.approx(2.5, abs=0.01)


def _inference_done(*, raw_speech: float, raw_silence: float = 0.0) -> vad.VADEvent:
    """An INFERENCE_DONE event with accumulated speech and silence."""
    return vad.VADEvent(
        type=vad.VADEventType.INFERENCE_DONE,
        samples_index=0,
        timestamp=0.0,
        speech_duration=0.0,
        silence_duration=0.0,
        raw_accumulated_speech=raw_speech,
        raw_accumulated_silence=raw_silence,
    )


def _start_of_speech() -> vad.VADEvent:
    return vad.VADEvent(
        type=vad.VADEventType.START_OF_SPEECH,
        samples_index=0,
        timestamp=0.0,
        speech_duration=0.5,
        silence_duration=0.0,
    )


def _end_of_speech() -> vad.VADEvent:
    return vad.VADEvent(
        type=vad.VADEventType.END_OF_SPEECH,
        samples_index=0,
        timestamp=0.0,
        speech_duration=0.0,
        silence_duration=0.3,
    )


class TestSubThresholdSpeakingSpike:
    """A noise spike raises accumulated speech without a START_OF_SPEECH."""

    async def test_stale_spike_does_not_block_next_commit(self) -> None:
        ar = _make_full_recognition_for_eou()

        # spike crosses the activation threshold then subsides before
        # min_speech_duration: no SOS, no EOS.
        await ar._on_vad_event(_inference_done(raw_speech=0.1))
        await ar._on_vad_event(_inference_done(raw_speech=0.0))

        chat_ctx = _make_chat_ctx_stub()
        ar._run_eou_detection(chat_ctx, trigger="vad")
        assert ar._end_of_turn_task is not None
        await ar._end_of_turn_task

        ar._hooks.on_end_of_turn.assert_called_once()


class TestEotPredictionDedup:
    """VAD and STT triggers in one turn read the same prediction future."""

    async def test_vad_then_stt_emits_eot_prediction_once(self) -> None:
        """A second bounce reading the same prediction does not emit it again."""
        ar = _make_full_recognition_for_eou()
        chat_ctx = _make_chat_ctx_stub()

        # One prediction per inference request — both triggers read this event
        # by reference from the held future.
        fut, cached = _resolved_prediction(
            0.2,  # below 0.5 threshold → endpointing max_delay
            inference_duration=0.05,
            detection_delay=0.1,
        )
        ar._turn_detector_prediction_fut = fut

        # vad trigger: bounce emits, then parks in the ~0.5s endpointing sleep.
        ar._run_eou_detection(chat_ctx, trigger="vad")
        for _ in range(5):
            await asyncio.sleep(0)
        await asyncio.sleep(0.02)
        assert ar._hooks.on_eot_prediction.call_count == 1

        # stt trigger: cancels the parked vad bounce and runs a fresh one that
        # reads the same resolved future. Dedup must suppress a second emit.
        ar._run_eou_detection(chat_ctx, trigger="stt")
        for _ in range(5):
            await asyncio.sleep(0)
        await asyncio.sleep(0.02)

        assert ar._hooks.on_eot_prediction.call_count == 1
        assert ar._last_emitted_prediction is cached

        if ar._end_of_turn_task is not None:
            await aio.cancel_and_wait(ar._end_of_turn_task)

    async def test_text_detector_emits_every_bounce(self) -> None:
        """A text detector emits a prediction on every bounce."""
        ar = _make_full_recognition_for_eou()
        # Swap the audio detector for a text one and give it a transcript so
        # ``_run_eou_detection`` selects the text detector.
        text_detector = MagicMock()  # not an _StreamingTurnDetector
        text_detector.supports_language = AsyncMock(return_value=True)
        text_detector.predict_end_of_turn = AsyncMock(return_value=0.2)
        text_detector.unlikely_threshold = AsyncMock(return_value=0.5)
        ar._turn_detector = text_detector
        ar._turn_detector_stream = None
        ar._audio_transcript = "hello there"
        chat_ctx = _make_chat_ctx_stub()

        ar._run_eou_detection(chat_ctx, trigger="vad")
        for _ in range(5):
            await asyncio.sleep(0)
        await asyncio.sleep(0.02)
        assert ar._hooks.on_eot_prediction.call_count == 1

        ar._run_eou_detection(chat_ctx, trigger="stt")
        for _ in range(5):
            await asyncio.sleep(0)
        await asyncio.sleep(0.02)
        assert ar._hooks.on_eot_prediction.call_count == 2

        if ar._end_of_turn_task is not None:
            await aio.cancel_and_wait(ar._end_of_turn_task)

    async def test_clear_user_turn_allows_next_turn_to_emit(self) -> None:
        """clear_user_turn lets the next turn's first prediction emit."""
        ar = _make_full_recognition_for_eou()
        prev = TurnDetectionEvent(
            type="eot_prediction",
            last_speaking_time=time.time(),
            end_of_turn_probability=0.2,
        )
        ar._last_emitted_prediction = prev

        # Wire only the bits ``clear_user_turn`` touches beyond the eou helper.
        ar._audio_interim_transcript = ""
        ar._audio_preflight_transcript = ""
        ar._stt_request_ids = []
        ar._turn_detector_stream.flush = MagicMock()
        ar._update_stt = MagicMock()  # type: ignore[method-assign]
        ar._user_turn_start = 123.0

        ar._clear_user_turn()

        assert ar._last_emitted_prediction is None
        assert ar._user_turn_start is None


class TestBackchannelOpportunityEmit:
    """A backchannel above threshold fires with the end-of-turn probability and threshold."""

    @staticmethod
    async def _drive(ar: AudioRecognition, chat_ctx: MagicMock) -> None:
        ar._run_eou_detection(chat_ctx, trigger="vad")
        for _ in range(5):
            await asyncio.sleep(0)
        await asyncio.sleep(0.02)
        if ar._end_of_turn_task is not None:
            await aio.cancel_and_wait(ar._end_of_turn_task)

    async def test_emits_with_eot_context_when_turn_continues(self) -> None:
        ar = _make_full_recognition_for_eou()
        ar._turn_detector_stream.backchannel_threshold = AsyncMock(return_value=0.5)
        ar._last_language = "en"
        chat_ctx = _make_chat_ctx_stub()
        # eot 0.2 < unlikely 0.5 → turn continues; backchannel 0.8 >= 0.5 → emit
        ar._turn_detector_prediction_fut, _ = _resolved_prediction(0.2, backchannel_probability=0.8)

        await self._drive(ar, chat_ctx)

        ar._hooks.on_agent_backchannel_opportunity.assert_called_once()
        ev = ar._hooks.on_agent_backchannel_opportunity.call_args.args[0]
        assert ev.probability == pytest.approx(0.8)
        assert ev.threshold == pytest.approx(0.5)
        assert ev.language == "en"
        assert ev.end_of_turn_probability == pytest.approx(0.2)
        assert ev.end_of_turn_threshold == pytest.approx(0.5)

    async def test_emits_with_eot_context_when_turn_ends(self) -> None:
        """A backchannel above threshold also fires at end of turn, with the EOT context."""
        ar = _make_full_recognition_for_eou()
        ar._turn_detector_stream.backchannel_threshold = AsyncMock(return_value=0.5)
        chat_ctx = _make_chat_ctx_stub()
        # eot 0.9 >= unlikely 0.5 → turn ends; backchannel 0.8 >= 0.5 → still emits
        ar._turn_detector_prediction_fut, _ = _resolved_prediction(0.9, backchannel_probability=0.8)

        await self._drive(ar, chat_ctx)

        ar._hooks.on_agent_backchannel_opportunity.assert_called_once()
        ev = ar._hooks.on_agent_backchannel_opportunity.call_args.args[0]
        assert ev.end_of_turn_probability == pytest.approx(0.9)
        assert ev.end_of_turn_threshold == pytest.approx(0.5)

    async def test_no_emit_below_threshold(self) -> None:
        ar = _make_full_recognition_for_eou()
        ar._turn_detector_stream.backchannel_threshold = AsyncMock(return_value=0.7)
        chat_ctx = _make_chat_ctx_stub()
        # backchannel 0.4 < 0.7 → no emit (turn continues at eot 0.2)
        ar._turn_detector_prediction_fut, _ = _resolved_prediction(0.2, backchannel_probability=0.4)

        await self._drive(ar, chat_ctx)

        ar._hooks.on_agent_backchannel_opportunity.assert_not_called()

    async def test_no_emit_when_backchannel_disabled(self) -> None:
        ar = _make_full_recognition_for_eou()
        # default helper threshold is None (server sent no backchannel defaults)
        chat_ctx = _make_chat_ctx_stub()
        ar._turn_detector_prediction_fut, _ = _resolved_prediction(0.2, backchannel_probability=0.9)

        await self._drive(ar, chat_ctx)

        ar._hooks.on_agent_backchannel_opportunity.assert_not_called()

    async def test_no_emit_for_text_detector(self) -> None:
        """A text detector has no backchannel probability to act on."""
        ar = _make_full_recognition_for_eou()
        text_detector = MagicMock()  # not an _StreamingTurnDetector
        text_detector.supports_language = AsyncMock(return_value=True)
        text_detector.predict_end_of_turn = AsyncMock(return_value=0.2)
        text_detector.unlikely_threshold = AsyncMock(return_value=0.5)
        ar._turn_detector = text_detector
        ar._turn_detector_stream = None
        ar._audio_transcript = "hello there"
        chat_ctx = _make_chat_ctx_stub()

        await self._drive(ar, chat_ctx)

        ar._hooks.on_agent_backchannel_opportunity.assert_not_called()


class TestPredictionFutureLifecycle:
    """Prediction requests follow the silence tick, resumed speech and the flushed-turn flag."""

    async def test_silence_tick_starts_request_once(self) -> None:
        ar = _make_full_recognition_for_eou()
        ar._speaking = True
        chat_ctx = llm.ChatContext()
        chat_ctx.add_message(role="assistant", content="How can I help?")
        ar._hooks.retrieve_chat_ctx.return_value = chat_ctx

        await ar._on_vad_event(_inference_done(raw_speech=0.0, raw_silence=0.3))
        await ar._on_vad_event(_inference_done(raw_speech=0.0, raw_silence=0.4))

        ar._turn_detector_stream.predict.assert_called_once_with(chat_ctx=chat_ctx)
        assert ar._turn_detector_prediction_fut is not None

    async def test_resumed_speech_without_sos_rearms_next_pause(self) -> None:
        """A short intra-segment pause can resolve a prediction before Silero emits EOS."""
        ar = _make_full_recognition_for_eou()
        ar._speaking = True

        await ar._on_vad_event(_inference_done(raw_speech=0.0, raw_silence=0.3))
        first_fut = ar._turn_detector_prediction_fut
        assert first_fut is not None
        first_fut.set_result(
            TurnDetectionEvent(
                type="eot_prediction",
                last_speaking_time=time.time(),
                end_of_turn_probability=0.1,
            )
        )

        await ar._on_vad_event(_inference_done(raw_speech=0.1, raw_silence=0.0))

        ar._turn_detector_stream.cancel_inference.assert_called_once_with()
        assert ar._turn_detector_prediction_fut is None

        await ar._on_vad_event(_inference_done(raw_speech=0.0, raw_silence=0.3))

        assert ar._turn_detector_stream.predict.call_count == 2
        assert ar._turn_detector_prediction_fut is not None
        assert ar._turn_detector_prediction_fut is not first_fut

    async def test_silence_tick_starts_request_while_agent_speaking(self) -> None:
        """The silence tick warms a prediction even while the agent speaks."""
        ar = _make_full_recognition_for_eou()
        ar._speaking = True
        ar._agent_speaking = True

        await ar._on_vad_event(_inference_done(raw_speech=0.0, raw_silence=0.3))

        assert ar._turn_detector_stream.predict.call_count == 1
        assert ar._turn_detector_prediction_fut is not None

    async def test_eos_consumes_silence_tick_request_without_predicting(self) -> None:
        """EOS starts no inference request; the silence tick owns that."""
        ar = _make_full_recognition_for_eou()
        ar._speaking = True
        ar._vad_base_turn_detection = True
        fut, _ = _resolved_prediction(0.9)
        ar._turn_detector_prediction_fut = fut

        await ar._on_vad_event(_end_of_speech())

        assert ar._turn_detector_stream.predict.call_count == 0
        assert ar._turn_detector_prediction_fut is fut
        assert ar._end_of_turn_task is not None
        await ar._end_of_turn_task
        ar._hooks.on_eot_prediction.assert_called_once()

    async def test_eos_runs_eou_even_while_agent_speaking(self) -> None:
        """The end-of-speech bounce runs while the agent speaks."""
        ar = _make_full_recognition_for_eou()
        ar._speaking = True
        ar._agent_speaking = True
        ar._vad_base_turn_detection = True
        fut, _ = _resolved_prediction(0.9)
        ar._turn_detector_prediction_fut = fut

        await ar._on_vad_event(_end_of_speech())

        assert ar._turn_detector_stream.predict.call_count == 0
        assert ar._end_of_turn_task is not None
        await ar._end_of_turn_task
        ar._hooks.on_eot_prediction.assert_called_once()

    async def test_sos_tears_down_request_and_rearms(self) -> None:
        ar = _make_full_recognition_for_eou()
        ar._turn_detector_prediction_fut = asyncio.Future()
        ar._turn_detector_flushed = True

        await ar._on_vad_event(_start_of_speech())

        ar._turn_detector_stream.cancel_inference.assert_called_once_with()
        assert ar._turn_detector_prediction_fut is None
        assert ar._turn_detector_flushed is False

    async def test_eos_never_starts_request(self) -> None:
        """Inference requests start exclusively on the silence tick."""
        ar = _make_full_recognition_for_eou()

        await ar._on_vad_event(_end_of_speech())
        assert ar._turn_detector_stream.predict.call_count == 0
        assert ar._turn_detector_prediction_fut is None

        fut, _ = _resolved_prediction(0.9)
        ar._turn_detector_prediction_fut = fut
        await ar._on_vad_event(_end_of_speech())
        assert ar._turn_detector_stream.predict.call_count == 0
        assert ar._turn_detector_prediction_fut is fut

    async def test_late_stt_final_after_flush_short_circuits(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A late STT final after a flush starts no request and warns once."""
        caplog.set_level(logging.WARNING, logger="livekit.agents")
        ar = _make_full_recognition_for_eou()
        ar._turn_detector_flushed = True
        chat_ctx = _make_chat_ctx_stub()

        for _ in range(2):
            ar._run_eou_detection(chat_ctx, trigger="stt")
            assert ar._end_of_turn_task is not None
            await ar._end_of_turn_task

        assert ar._turn_detector_stream.predict.call_count == 0
        ar._hooks.on_eot_prediction.assert_not_called()
        flush_warnings = [
            r for r in caplog.records if "after turn has been committed" in r.getMessage()
        ]
        assert len(flush_warnings) == 1

    async def test_predict_timeout_signals_fallback_and_drops_future(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A prediction timeout commits without a prediction and reports the timeout."""
        ar = _make_full_recognition_for_eou()
        ar._turn_detector_prediction_fut = asyncio.Future()
        chat_ctx = _make_chat_ctx_stub()
        stream = ar._turn_detector_stream
        stream.model = "turn-detector-v1"
        stream.provider = "livekit"
        stream.cancel_inference.side_effect = lambda **_: setattr(
            stream, "model", "turn-detector-v1-mini"
        )

        with caplog.at_level(logging.DEBUG, logger="livekit.agents"):
            ar._run_eou_detection(chat_ctx, trigger="vad")
            assert ar._end_of_turn_task is not None
            await ar._end_of_turn_task

        [prediction_log] = [r for r in caplog.records if r.message == "eot prediction"]
        assert prediction_log.__dict__[trace_types.ATTR_EOU_MODEL] == "turn-detector-v1"
        assert prediction_log.__dict__[trace_types.ATTR_EOU_PROVIDER] == "livekit"

        ar._turn_detector_stream.cancel_inference.assert_called_once_with(timed_out=True)
        assert ar._turn_detector_prediction_fut is None
        ar._hooks.on_eot_prediction.assert_not_called()
        ar._turn_detector_stream.unlikely_threshold.assert_not_called()
        ar._hooks.on_end_of_turn.assert_called_once()

    async def test_commit_flushes_stream_and_marks_turn_flushed(self) -> None:
        ar = _make_full_recognition_for_eou()
        ar._hooks.on_end_of_turn.return_value = True  # commit
        fut, _ = _resolved_prediction(0.9)  # confident → no max_delay extension
        ar._turn_detector_prediction_fut = fut
        chat_ctx = _make_chat_ctx_stub()

        ar._run_eou_detection(chat_ctx, trigger="vad")
        assert ar._end_of_turn_task is not None
        await ar._end_of_turn_task

        ar._turn_detector_stream.flush.assert_called_once_with(reason="turn committed")
        assert ar._turn_detector_prediction_fut is None
        assert ar._turn_detector_flushed is True


class _FakeVad:
    """VAD stand-in exposing min_silence_duration."""

    def __init__(self, min_silence_duration: float | None) -> None:
        self._min_silence_duration = min_silence_duration

    @property
    def min_silence_duration(self) -> float | None:
        return self._min_silence_duration


def _make_recognition_for_validation() -> AudioRecognition:
    """Minimal AudioRecognition wired for the VAD-silence validation — no tasks."""
    ar = AudioRecognition.__new__(AudioRecognition)
    ar._vad = None
    ar._turn_detector = None
    ar._turn_detector_stream = None
    return ar


class TestVadMinSilenceRequirement:
    """TurnDetector rejects a VAD that ends speech before ~200ms of silence."""

    def test_low_min_silence_with_audio_detector_raises(self) -> None:
        ar = _make_recognition_for_validation()
        ar._vad = _FakeVad(min_silence_duration=0.1)
        ar._turn_detector = MagicMock(spec=_StreamingTurnDetector)

        with pytest.raises(ValueError, match="min_silence_duration"):
            ar._check_vad_silence_requirement()

    def test_adequate_min_silence_passes(self) -> None:
        ar = _make_recognition_for_validation()
        ar._vad = _FakeVad(min_silence_duration=0.5)
        ar._turn_detector = MagicMock(spec=_StreamingTurnDetector)

        ar._check_vad_silence_requirement()  # must not raise

    def test_non_audio_detector_skips(self) -> None:
        ar = _make_recognition_for_validation()
        ar._vad = _FakeVad(min_silence_duration=0.05)
        ar._turn_detector = MagicMock()  # not an _StreamingTurnDetector

        ar._check_vad_silence_requirement()  # must not raise

    def test_no_vad_skips(self) -> None:
        ar = _make_recognition_for_validation()
        ar._vad = None
        ar._turn_detector = MagicMock(spec=_StreamingTurnDetector)

        ar._check_vad_silence_requirement()  # must not raise

    def test_vad_without_min_silence_knob_skips(self) -> None:
        """A VAD without min_silence_duration is allowed."""
        ar = _make_recognition_for_validation()
        ar._vad = MagicMock(spec=[])  # no min_silence_duration attribute
        ar._turn_detector = MagicMock(spec=_StreamingTurnDetector)

        ar._check_vad_silence_requirement()  # must not raise

    def test_update_turn_detector_validates_pairing(self) -> None:
        """Attaching an audio detector over a too-low VAD raises before building a stream."""
        ar = _make_recognition_for_validation()
        ar._tasks = set()
        ar._vad = _FakeVad(min_silence_duration=0.1)

        detector = MagicMock(spec=_StreamingTurnDetector)

        with pytest.raises(ValueError, match="min_silence_duration"):
            ar._update_turn_detector(detector)

        # Aborted before building a stream — and without calling .stream().
        assert ar._turn_detector_stream is None
        detector.stream.assert_not_called()


class TestSTTFlushAtEOT:
    def _recognition(self, probability: float = 0.9) -> AudioRecognition:
        ar = _make_full_recognition_for_eou()
        ar._stt = MagicMock()
        ar._stt_pipeline = MagicMock(manual_flush=True)
        ar._stt_pipeline.flush.return_value = True
        ar._vad_base_turn_detection = True
        ar._audio_interim_transcript = "hello there"
        ar._last_speaking_time = time.time()
        ar._turn_detector_prediction_fut, _ = _resolved_prediction(probability)
        return ar

    async def test_positive_eot_flushes_before_final_and_does_not_commit_empty_turn(self) -> None:
        ar = self._recognition()
        ar._run_eou_detection(_make_chat_ctx_stub(), trigger="vad")
        await ar._end_of_turn_task
        ar._stt_pipeline.flush.assert_called_once_with()
        ar._hooks.on_end_of_turn.assert_not_called()

        ar._audio_transcript = "hello there"
        ar._audio_interim_transcript = ""
        ar._run_eou_detection(_make_chat_ctx_stub(), trigger="stt")
        await ar._end_of_turn_task
        ar._hooks.on_end_of_turn.assert_called_once()
        ar._stt_pipeline.flush.assert_called_once_with()

    async def test_negative_eot_flushes_before_maximum_delay(self) -> None:
        ar = self._recognition(0.1)
        ar._endpointing.max_delay = 0.3
        flushed = asyncio.Event()
        ar._stt_pipeline.flush.side_effect = lambda: (flushed.set(), True)[1]
        ar._run_eou_detection(_make_chat_ctx_stub(), trigger="vad")
        await asyncio.sleep(0.05)
        ar._stt_pipeline.flush.assert_not_called()
        await asyncio.wait_for(flushed.wait(), 0.2)
        assert not ar._end_of_turn_task.done()
        ar._hooks.on_end_of_turn.assert_not_called()

        # A final re-enters EOT detection but keeps the same maximum deadline.
        ar._audio_transcript = "hello there"
        ar._audio_interim_transcript = ""
        ar._run_eou_detection(_make_chat_ctx_stub(), trigger="stt")
        await ar._end_of_turn_task
        ar._stt_pipeline.flush.assert_called_once_with()
        ar._hooks.on_end_of_turn.assert_called_once()

    async def test_resumed_speech_cancels_fallback_flush(self) -> None:
        ar = self._recognition(0.1)
        ar._endpointing.max_delay = 0.1
        ar._run_eou_detection(_make_chat_ctx_stub(), trigger="vad")
        await asyncio.sleep(0)
        pending = ar._end_of_turn_task
        await ar._on_vad_event(_start_of_speech())
        await aio.cancel_and_wait(pending)
        ar._stt_pipeline.flush.assert_not_called()
        ar._hooks.on_end_of_turn.assert_not_called()

    async def test_text_detector_uses_only_final_text(self) -> None:
        ar = self._recognition()
        ar._turn_detector = MagicMock()
        ar._turn_detector.supports_language = AsyncMock(return_value=True)
        ar._turn_detector.predict_end_of_turn = AsyncMock(return_value=0.9)
        ar._turn_detector.unlikely_threshold = AsyncMock(return_value=0.5)
        ar._audio_transcript = "first sentence"
        chat_ctx = _make_chat_ctx_stub()
        ar._run_eou_detection(chat_ctx, trigger="vad")
        await ar._end_of_turn_task
        chat_ctx.add_message.assert_called_once_with(role="user", content="first sentence")
        ar._turn_detector.predict_end_of_turn.assert_awaited_once()
        ar._stt_pipeline.flush.assert_called_once_with()

    @pytest.mark.parametrize("interim", ["", "ghost interim"])
    async def test_missing_final_flushes_without_committing_interim(self, interim) -> None:
        ar = self._recognition()
        ar._turn_detector = MagicMock()
        ar._audio_interim_transcript = interim
        ar._endpointing.max_delay = 6.0
        ar._run_eou_detection(_make_chat_ctx_stub(), trigger="vad")
        try:
            await asyncio.wait_for(ar._end_of_turn_task, 0.1)
        finally:
            await aio.cancel_and_wait(ar._end_of_turn_task)
        ar._turn_detector.predict_end_of_turn.assert_not_called()
        ar._stt_pipeline.flush.assert_called_once_with()
        ar._hooks.on_end_of_turn.assert_not_called()

    async def test_unsupported_stt_waits_for_transcript(self) -> None:
        ar = self._recognition()
        ar._stt_pipeline.manual_flush = False
        ar._run_eou_detection(_make_chat_ctx_stub(), trigger="vad")
        assert ar._end_of_turn_task is None
        ar._stt_pipeline.flush.assert_not_called()

    async def test_fallback_is_anchored_to_speech_end(self) -> None:
        ar = self._recognition(0.1)
        ar._endpointing.max_delay = 6.0
        ar._last_speaking_time = time.time() - 2.8
        flushed = asyncio.Event()
        ar._stt_pipeline.flush.side_effect = lambda: (flushed.set(), True)[1]
        ar._run_eou_detection(_make_chat_ctx_stub(), trigger="vad")
        try:
            await asyncio.sleep(0.05)
            ar._stt_pipeline.flush.assert_not_called()
            await asyncio.wait_for(flushed.wait(), 0.3)
            assert not ar._end_of_turn_task.done()
            ar._hooks.on_end_of_turn.assert_not_called()
        finally:
            await aio.cancel_and_wait(ar._end_of_turn_task)

    async def test_close_cancels_fallback_flush(self) -> None:
        ar = self._recognition(0.1)
        ar._run_eou_detection(_make_chat_ctx_stub(), trigger="vad")
        await asyncio.sleep(0)
        ar._closing.set()
        await ar._end_of_turn_task
        ar._stt_pipeline.flush.assert_not_called()
        ar._hooks.on_end_of_turn.assert_not_called()

    @pytest.mark.parametrize(
        "unavailable", ["timeout", "missing", "language", "threshold", "error"]
    )
    async def test_unavailable_prediction_keeps_minimum_endpointing(self, unavailable) -> None:
        ar = self._recognition()
        ar._audio_transcript = "hello there"
        ar._audio_interim_transcript = ""
        ar._endpointing.max_delay = 6.0
        if unavailable == "timeout":
            ar._turn_detector_prediction_fut = asyncio.Future()
        elif unavailable == "missing":
            ar._turn_detector_prediction_fut = None
        elif unavailable == "language":
            ar._turn_detector_stream.supports_language.return_value = False
        elif unavailable == "threshold":
            ar._turn_detector_stream.unlikely_threshold.return_value = None
        else:
            ar._turn_detector = MagicMock()
            ar._turn_detector.supports_language = AsyncMock(return_value=True)
            ar._turn_detector.predict_end_of_turn = AsyncMock(
                side_effect=RuntimeError("test failure")
            )

        ar._run_eou_detection(_make_chat_ctx_stub(), trigger="vad")
        try:
            await asyncio.wait_for(ar._end_of_turn_task, 0.1)
        finally:
            await aio.cancel_and_wait(ar._end_of_turn_task)
        ar._stt_pipeline.flush.assert_called_once_with()
        ar._hooks.on_end_of_turn.assert_called_once()

    @pytest.mark.parametrize(
        "event_type",
        [stt.SpeechEventType.INTERIM_TRANSCRIPT, stt.SpeechEventType.PREFLIGHT_TRANSCRIPT],
    )
    @pytest.mark.parametrize("audio_detector", [True, False])
    async def test_interim_text_does_not_restart_eot(self, event_type, audio_detector) -> None:
        ar = self._recognition(0.1)
        if not audio_detector:
            ar._turn_detector = MagicMock()
        ar._run_eou_detection = MagicMock()
        ar._process_stt_event(
            stt.SpeechEvent(
                type=event_type,
                alternatives=[stt.SpeechData(language="en", text="hello there")],
            )
        )
        ar._run_eou_detection.assert_not_called()
