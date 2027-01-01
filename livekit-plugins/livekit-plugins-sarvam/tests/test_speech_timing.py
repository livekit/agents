from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from livekit.agents import NOT_GIVEN, stt
from livekit.plugins.sarvam.stt import SpeechStream

pytestmark = pytest.mark.unit


def _make_stream_under_test(
    *, eos_fallback_timeout: float = 0.01
) -> tuple[SpeechStream, list[Any]]:
    instance = SpeechStream.__new__(SpeechStream)
    captured: list[Any] = []
    event_ch = MagicMock()
    event_ch.send_nowait = captured.append

    instance._event_ch = event_ch  # type: ignore[attr-defined]
    instance._logger = MagicMock()  # type: ignore[attr-defined]
    instance._build_log_context = lambda: {}  # type: ignore[attr-defined]
    instance._server_request_id = "req-session"  # type: ignore[attr-defined]
    instance._opts = SimpleNamespace(language="en-IN", sample_rate=16000)  # type: ignore[attr-defined]
    instance._speaking = False  # type: ignore[attr-defined]
    instance._should_flush = False  # type: ignore[attr-defined]
    instance._input_ch = SimpleNamespace(start_time_offset=0.0)  # type: ignore[attr-defined]
    instance._utterance_speech_start_wall = None  # type: ignore[attr-defined]
    instance._utterance_speech_end_wall = None  # type: ignore[attr-defined]
    instance._pending_final_data = None  # type: ignore[attr-defined]
    instance._pending_eos = False  # type: ignore[attr-defined]
    instance._eos_fallback_task = None  # type: ignore[attr-defined]
    instance._eos_fallback_timeout = eos_fallback_timeout  # type: ignore[attr-defined]
    instance._final_received_for_utterance = False  # type: ignore[attr-defined]
    instance._eos_emitted_for_utterance = False  # type: ignore[attr-defined]
    instance._utterance_settled = asyncio.Event()  # type: ignore[attr-defined]
    instance._utterance_settled.set()
    instance._utterance_resolved = asyncio.Event()  # type: ignore[attr-defined]
    instance._pending_keyterms = NOT_GIVEN  # type: ignore[attr-defined]
    instance._settling_for_reconnect = False  # type: ignore[attr-defined]
    instance._sent_samples = 0  # type: ignore[attr-defined]
    instance._end_speech_sample = None  # type: ignore[attr-defined]
    instance._release_at_end_speech = False  # type: ignore[attr-defined]
    instance._connection_offset = None  # type: ignore[attr-defined]
    instance._recent_audio = bytearray()  # type: ignore[attr-defined]
    return instance, captured


def _event(signal_type: str, *, occurred_at: float | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {"signal_type": signal_type, "request_id": "req-test"}
    if occurred_at is not None:
        data["occurred_at"] = occurred_at
    return {"type": "events", "data": data}


def _ws_message(**transcript_overrides: Any) -> dict[str, Any]:
    transcript_data: dict[str, Any] = {
        "transcript": "नमस्ते",
        "language_code": "hi-IN",
        "speech_start": 0.0,
        "speech_end": 0.0,
        "metrics": {"audio_duration": 1.2},
        "request_id": "req-test",
    }
    transcript_data.update(transcript_overrides)
    return {"type": "data", "data": transcript_data}


def _events_of_type(captured: list[Any], event_type: stt.SpeechEventType) -> list[stt.SpeechEvent]:
    return [ev for ev in captured if ev.type == event_type]


async def test_start_speech_sets_speech_start_time() -> None:
    instance, captured = _make_stream_under_test()

    await instance._handle_events(_event("START_SPEECH"))

    start_events = _events_of_type(captured, stt.SpeechEventType.START_OF_SPEECH)
    assert len(start_events) == 1
    assert start_events[0].speech_start_time is not None
    assert start_events[0].request_id == "req-session"


async def test_end_speech_emits_bare_end_of_speech() -> None:
    # Like every other STT plugin, END_OF_SPEECH carries no alternatives/timing.
    instance, captured = _make_stream_under_test()

    await instance._handle_events(_event("START_SPEECH"))
    await instance._handle_events(_event("END_SPEECH"))
    await asyncio.sleep(0.05)

    end_events = _events_of_type(captured, stt.SpeechEventType.END_OF_SPEECH)
    assert len(end_events) == 1
    assert end_events[0].alternatives == []
    assert end_events[0].request_id == "req-session"


async def test_end_of_speech_carries_speech_end_wall_clock() -> None:
    # speech_end_time is the wall-clock moment the plugin received END_SPEECH, not
    # the later moment the EOS fallback task emits the event.
    instance, captured = _make_stream_under_test()

    await instance._handle_events(_event("START_SPEECH"))
    await instance._handle_events(_event("END_SPEECH"))
    await asyncio.sleep(0.05)

    end_events = _events_of_type(captured, stt.SpeechEventType.END_OF_SPEECH)
    assert len(end_events) == 1
    speech_end = end_events[0].speech_end_time
    assert speech_end is not None
    # The fallback task emits EOS one timeout after END_SPEECH; an anchor taken at
    # emission would match created_at instead.
    assert end_events[0].created_at - speech_end >= instance._eos_fallback_timeout


async def test_speech_end_wall_clock_resets_on_new_utterance() -> None:
    # A stale anchor from the previous utterance must not leak into the next
    # turn: _reset_utterance_state clears it on START_SPEECH.
    instance, captured = _make_stream_under_test()

    await instance._handle_events(_event("START_SPEECH"))
    await instance._handle_events(_event("END_SPEECH"))
    await asyncio.sleep(0.05)  # let the EOS fallback task fire
    first_end = _events_of_type(captured, stt.SpeechEventType.END_OF_SPEECH)[0]
    assert first_end.speech_end_time is not None

    await instance._handle_events(_event("START_SPEECH"))
    assert instance._utterance_speech_end_wall is None  # type: ignore[attr-defined]


async def test_final_end_time_is_zero_when_provider_omits_timing() -> None:
    # Sarvam streaming exposes no word timestamps and a null speech_end, so the
    # canonical fallback is 0.0 (the voice pipeline then uses wall-clock), never a
    # fabricated send-clock value.
    instance, captured = _make_stream_under_test()

    await instance._handle_events(_event("START_SPEECH"))
    await instance._handle_events(_event("END_SPEECH"))
    await instance._handle_transcript_data(_ws_message(speech_start=0.0, speech_end=0.0))

    final = _events_of_type(captured, stt.SpeechEventType.FINAL_TRANSCRIPT)[0]
    assert final.alternatives[0].start_time == 0.0
    assert final.alternatives[0].end_time == 0.0


async def test_final_end_time_uses_speech_end_when_present() -> None:
    # If Sarvam ever populates the documented speech_start/speech_end fields over
    # the socket, they flow through to the final transcript's timing.
    instance, captured = _make_stream_under_test()

    await instance._handle_events(_event("START_SPEECH"))
    await instance._handle_transcript_data(_ws_message(speech_start=0.5, speech_end=1.7))

    final = _events_of_type(captured, stt.SpeechEventType.FINAL_TRANSCRIPT)[0]
    assert final.alternatives[0].start_time == pytest.approx(0.5)
    assert final.alternatives[0].end_time == pytest.approx(1.7)


async def test_final_timing_includes_start_time_offset() -> None:
    # Provider times are stream-relative; the base class accrues start_time_offset
    # across reconnects, so present speech_start/speech_end must be shifted by it.
    instance, captured = _make_stream_under_test()
    instance._input_ch = SimpleNamespace(start_time_offset=2.0)  # type: ignore[attr-defined]

    await instance._handle_events(_event("START_SPEECH"))
    await instance._handle_transcript_data(_ws_message(speech_start=0.5, speech_end=1.7))

    final = _events_of_type(captured, stt.SpeechEventType.FINAL_TRANSCRIPT)[0]
    assert final.alternatives[0].start_time == pytest.approx(2.5)
    assert final.alternatives[0].end_time == pytest.approx(3.7)


async def test_commit_order_final_before_eos() -> None:
    instance, captured = _make_stream_under_test()

    await instance._handle_events(_event("START_SPEECH"))
    await instance._handle_transcript_data(_ws_message())
    await instance._handle_events(_event("END_SPEECH"))

    event_order = [
        ev.type
        for ev in captured
        if ev.type
        in {
            stt.SpeechEventType.FINAL_TRANSCRIPT,
            stt.SpeechEventType.END_OF_SPEECH,
        }
    ]
    assert event_order == [
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]


async def test_commit_order_final_before_eos_when_speech_end_arrives_first() -> None:
    instance, captured = _make_stream_under_test()

    await instance._handle_events(_event("START_SPEECH"))
    await instance._handle_events(_event("END_SPEECH"))
    await instance._handle_transcript_data(_ws_message())

    event_order = [
        ev.type
        for ev in captured
        if ev.type
        in {
            stt.SpeechEventType.FINAL_TRANSCRIPT,
            stt.SpeechEventType.END_OF_SPEECH,
        }
    ]
    assert event_order == [
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]


async def test_late_transcript_after_eos_fallback_is_emitted_after_eos() -> None:
    instance, captured = _make_stream_under_test()

    await instance._handle_events(_event("START_SPEECH"))
    await instance._handle_events(_event("END_SPEECH"))
    await asyncio.sleep(0.05)
    await instance._handle_transcript_data(_ws_message())

    event_order = [
        ev.type
        for ev in captured
        if ev.type
        in {
            stt.SpeechEventType.FINAL_TRANSCRIPT,
            stt.SpeechEventType.END_OF_SPEECH,
        }
    ]
    assert event_order == [
        stt.SpeechEventType.END_OF_SPEECH,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
    ]


async def test_final_emits_immediately_without_speech_end() -> None:
    instance, captured = _make_stream_under_test()

    await instance._handle_events(_event("START_SPEECH"))
    await instance._handle_transcript_data(_ws_message())

    final_events = _events_of_type(captured, stt.SpeechEventType.FINAL_TRANSCRIPT)
    assert len(final_events) == 1
    assert final_events[0].alternatives[0].end_time == 0.0


async def test_multiple_transcripts_emit_multiple_finals() -> None:
    instance, captured = _make_stream_under_test()

    await instance._handle_events(_event("START_SPEECH"))
    await instance._handle_transcript_data(_ws_message(transcript="first"))
    await instance._handle_transcript_data(_ws_message(transcript="second"))

    final_events = _events_of_type(captured, stt.SpeechEventType.FINAL_TRANSCRIPT)
    assert [ev.alternatives[0].text for ev in final_events] == ["first", "second"]


async def test_aclose_cancels_pending_eos_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _noop_parent_aclose(self: object) -> None:
        return None

    monkeypatch.setattr(stt.SpeechStream, "aclose", _noop_parent_aclose)
    instance, captured = _make_stream_under_test(eos_fallback_timeout=0.05)
    instance._connection_lock = asyncio.Lock()  # type: ignore[attr-defined]
    instance._audio_task = None  # type: ignore[attr-defined]
    instance._message_task = None  # type: ignore[attr-defined]
    instance._ws = None  # type: ignore[attr-defined]
    instance._session = SimpleNamespace(closed=True)  # type: ignore[attr-defined]
    instance._client_request_id = "client"  # type: ignore[attr-defined]
    instance._stt = SimpleNamespace(_streams={instance})

    await instance._handle_events(_event("START_SPEECH"))
    await instance._handle_events(_event("END_SPEECH"))
    fallback_task = instance._eos_fallback_task  # type: ignore[attr-defined]

    assert fallback_task is not None
    await instance.aclose()
    await asyncio.sleep(0.1)

    assert fallback_task.cancelled()
    assert not _events_of_type(captured, stt.SpeechEventType.END_OF_SPEECH)


async def test_occurred_at_is_ignored() -> None:
    # `occurred_at` is a wall-clock epoch, not an audio-relative offset, so it is
    # never used: EOS stays bare and the final's end_time falls back to 0.0, even
    # when END_SPEECH arrives before the final transcript.
    instance, captured = _make_stream_under_test()

    await instance._handle_events(_event("START_SPEECH"))
    await instance._handle_events(_event("END_SPEECH", occurred_at=1_700_000_000.0))
    await instance._handle_transcript_data(_ws_message(speech_start=0.0, speech_end=0.0))

    final = _events_of_type(captured, stt.SpeechEventType.FINAL_TRANSCRIPT)[0]
    end = _events_of_type(captured, stt.SpeechEventType.END_OF_SPEECH)[0]
    assert final.alternatives[0].end_time == 0.0
    assert end.alternatives == []
    # The wall-clock anchor still rides on the EOS event itself.
    assert end.speech_end_time is not None
