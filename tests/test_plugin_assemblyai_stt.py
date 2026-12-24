"""Tests for AssemblyAI STT plugin configuration options."""

from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from livekit.agents.stt import SpeechEventType
from livekit.agents.types import NOT_GIVEN

pytestmark = pytest.mark.plugin("assemblyai")


async def test_vad_threshold_default():
    """Test vad_threshold is not set by default."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key")
    assert stt._opts.vad_threshold is NOT_GIVEN


async def test_vad_threshold_set():
    """Test vad_threshold can be set in constructor."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", vad_threshold=0.3)
    assert stt._opts.vad_threshold == 0.3


async def test_vad_threshold_boundary_values():
    """Test vad_threshold accepts boundary values (0 and 1)."""
    from livekit.plugins.assemblyai import STT

    stt_low = STT(api_key="test-key", vad_threshold=0.0)
    assert stt_low._opts.vad_threshold == 0.0

    stt_high = STT(api_key="test-key", vad_threshold=1.0)
    assert stt_high._opts.vad_threshold == 1.0


async def test_vad_threshold_update():
    """Test vad_threshold can be updated dynamically."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", vad_threshold=0.5)
    stt.update_options(vad_threshold=0.7)
    assert stt._opts.vad_threshold == 0.7


async def test_vad_threshold_update_from_default():
    """Test vad_threshold can be set via update_options when not initially set."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key")
    assert stt._opts.vad_threshold is NOT_GIVEN

    stt.update_options(vad_threshold=0.4)
    assert stt._opts.vad_threshold == 0.4


async def test_vad_threshold_with_other_options():
    """Test vad_threshold works alongside other options."""
    from livekit.plugins.assemblyai import STT

    stt = STT(
        api_key="test-key",
        vad_threshold=0.6,
        end_of_turn_confidence_threshold=0.8,
        max_turn_silence=1000,
    )
    assert stt._opts.vad_threshold == 0.6
    assert stt._opts.end_of_turn_confidence_threshold == 0.8
    assert stt._opts.max_turn_silence == 1000


async def test_vad_threshold_partial_update():
    """Test updating vad_threshold doesn't affect other options."""
    from livekit.plugins.assemblyai import STT

    stt = STT(
        api_key="test-key",
        vad_threshold=0.5,
        max_turn_silence=500,
    )
    stt.update_options(vad_threshold=0.8)

    assert stt._opts.vad_threshold == 0.8
    assert stt._opts.max_turn_silence == 500


# ---------------------------------------------------------------------------
# SpeechStarted → speech_start_time conversion
#
# The server emits SpeechStarted with a `timestamp` in ms of audio received by
# the connection. The plugin emits it in seconds on that clock, and the event
# channel places it on the wall clock from when the audio was captured.
# ---------------------------------------------------------------------------


def _make_stream_for_unit_test(stt=None):
    """Construct a SpeechStream without triggering the _main_task WebSocket
    loop. Patches asyncio.create_task during __init__ so the stream doesn't
    try to open a real connection; also closes the coroutines that would
    otherwise be scheduled, to avoid un-awaited coroutine warnings."""
    from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS
    from livekit.plugins.assemblyai import STT
    from livekit.plugins.assemblyai.stt import SpeechStream

    if stt is None:
        stt = STT(api_key="test-key")

    def _fake_create_task(coro, *args, **kwargs):
        # Close the coroutine so we don't get RuntimeWarning about it never
        # being awaited. Return a benign mock so callers that chain
        # add_done_callback / cancel don't break.
        coro.close()
        task = MagicMock()
        return task

    with patch("livekit.agents.stt.stt.asyncio.create_task", side_effect=_fake_create_task):
        stream = SpeechStream(
            stt=stt,
            opts=stt._opts,
            conn_options=DEFAULT_API_CONNECT_OPTIONS,
            api_key="test-key",
            http_session=MagicMock(),
            base_url="wss://streaming.assemblyai.com",
        )
    return stream


def _read_first_audio(stream, monkeypatch, captured_at: float) -> None:
    """The connection reads its first frame, captured from ``captured_at`` (wall clock)."""
    from livekit import rtc

    frame = rtc.AudioFrame.create(16000, 1, 1600)
    monkeypatch.setattr(time, "time", lambda: captured_at + frame.duration)
    # the input clock measures elapsed time on the monotonic clock
    monkeypatch.setattr(time, "perf_counter", lambda: captured_at + frame.duration)
    stream._input_ch.send_nowait(frame)
    stream._input_ch.recv_nowait()


async def test_speech_started_uses_start_time_anchor(monkeypatch):
    """Map server onset timestamps to wall time using the first audio frame's
    capture time."""
    stream = _make_stream_for_unit_test()

    anchor = 1_700_000_000.0
    _read_first_audio(stream, monkeypatch, anchor)

    # Simulate the server sending a SpeechStarted message 500ms into the stream.
    stream._process_stream_event({"type": "SpeechStarted", "timestamp": 500})

    ev = stream._event_ch.recv_nowait()
    assert ev.type == SpeechEventType.START_OF_SPEECH
    assert ev.speech_start_time == pytest.approx(anchor + 0.5, abs=1e-6)


async def test_speech_started_timestamp_zero_still_anchored(monkeypatch):
    """A timestamp of 0 is a valid onset at stream start (not treated as
    'missing field'). Tests the earlier fix for the `is not None` check."""
    stream = _make_stream_for_unit_test()

    anchor = 1_700_000_000.0
    _read_first_audio(stream, monkeypatch, anchor)
    stream._process_stream_event({"type": "SpeechStarted", "timestamp": 0})

    ev = stream._event_ch.recv_nowait()
    assert ev.type == SpeechEventType.START_OF_SPEECH
    assert ev.speech_start_time == pytest.approx(anchor, abs=1e-6)


async def test_speech_started_follows_the_audio_after_an_input_gap(monkeypatch):
    """Preserve speech onset and word timing after an input gap."""
    from livekit import rtc

    now = 1_700_000_000.0
    monkeypatch.setattr(time, "time", lambda: now)
    # the input clock measures elapsed time on the monotonic clock
    monkeypatch.setattr(time, "perf_counter", lambda: now)
    stream = _make_stream_for_unit_test()
    stream.start_time_offset = 30.0
    frame = rtc.AudioFrame.create(16000, 1, 1600)

    def push_audio(captured_from: float, duration: float) -> None:
        nonlocal now
        for i in range(round(duration / frame.duration)):
            now = captured_from + (i + 1) * frame.duration
            stream._input_ch.send_nowait(frame)
            stream._input_ch.recv_nowait()

    anchor = now
    push_audio(anchor, 1.0)
    push_audio(anchor + 6.0, 1.0)  # the input paused for 5s

    stream._process_stream_event({"type": "SpeechStarted", "timestamp": 1500})
    stream._process_stream_event(
        {
            "type": "Turn",
            "words": [{"text": "hello", "start": 1500, "end": 1800, "confidence": 0.9}],
            "end_of_turn": False,
        }
    )

    started = stream._event_ch.recv_nowait()
    # compared from the anchor: a relative tolerance on an epoch time is minutes wide
    assert started.speech_start_time - anchor == pytest.approx(6.5)
    interim = stream._event_ch.recv_nowait()
    assert interim.alternatives[0].start_time == pytest.approx(30.0 + 6.5)
    assert interim.alternatives[0].end_time == pytest.approx(30.0 + 6.8)


async def test_speech_that_starts_with_the_audio_after_an_input_gap(monkeypatch):
    """Place onsets after a gap and endpoints before it at the same stream position."""
    from livekit import rtc

    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    # the input clock measures elapsed time on the monotonic clock
    monkeypatch.setattr(time, "perf_counter", lambda: now)
    stream = _make_stream_for_unit_test()
    stream.start_time_offset = 0.0
    frame = rtc.AudioFrame.create(16000, 1, 2000)  # 125 ms

    for captured_from in (1000.0, 1006.0):  # the input paused for 5s
        for i in range(8):
            now = captured_from + (i + 1) * frame.duration
            stream._input_ch.send_nowait(frame)
            stream._input_ch.recv_nowait()

    stream._process_stream_event({"type": "SpeechStarted", "timestamp": 1000})
    stream._process_stream_event(
        {
            "type": "Turn",
            "words": [
                {"text": "bye", "start": 700, "end": 1000, "confidence": 0.9},
                {"text": "hello", "start": 1000, "end": 1300, "confidence": 0.9},
            ],
            "end_of_turn": False,
        }
    )

    started = stream._event_ch.recv_nowait()
    assert started.speech_start_time == pytest.approx(1006.0, rel=0, abs=1e-6)
    words = stream._event_ch.recv_nowait().alternatives[0].words
    assert (words[0].start_time, words[0].end_time) == pytest.approx((0.7, 1.0))
    assert (words[1].start_time, words[1].end_time) == pytest.approx((6.0, 6.3))


async def test_speech_started_without_timestamp_leaves_field_none():
    """If the server omits `timestamp` entirely, the plugin should emit
    START_OF_SPEECH with speech_start_time=None so the framework falls back
    to message-arrival time (pre-PR behavior)."""
    stream = _make_stream_for_unit_test()

    # Server sends SpeechStarted with no timestamp field.
    stream._process_stream_event({"type": "SpeechStarted"})

    ev = stream._event_ch.recv_nowait()
    assert ev.type == SpeechEventType.START_OF_SPEECH
    assert ev.speech_start_time is None


async def test_preflight_bounds_restart_with_the_connection_clock():
    """A retry restarts the provider's clock, so an unfinished turn's preflight end
    must not bound the next connection's preflight."""
    import json

    import aiohttp

    from livekit.agents import APIConnectionError

    def turn(utterance: str, *words: tuple[str, int, int]) -> MagicMock:
        data = {
            "type": "Turn",
            "utterance": utterance,
            "end_of_turn": False,
            "words": [
                {"text": text, "start": start, "end": end, "confidence": 0.9}
                for text, start, end in words
            ],
        }
        return MagicMock(type=aiohttp.WSMsgType.TEXT, data=json.dumps(data))

    def connection(message: MagicMock) -> MagicMock:
        # the connection drops after its message, before the turn ends
        closed = MagicMock(type=aiohttp.WSMsgType.CLOSED, data=None, extra=None)
        ws = MagicMock(close_code=1006)
        ws.receive = AsyncMock(side_effect=[message, closed])
        ws.close = AsyncMock()
        return ws

    stream = _make_stream_for_unit_test()
    connections = [
        connection(turn("hello there", ("hello", 7000, 7400), ("there", 7500, 8000))),
        connection(turn("again now", ("again", 100, 400), ("now", 500, 1000))),
    ]
    stream._connect_ws = AsyncMock(side_effect=connections)

    preflights = []
    for _ in connections:
        with pytest.raises(APIConnectionError):
            await stream._run()
        stream._restart_connection_clock()  # as the retry loop does
        while not stream._event_ch.empty():
            event = stream._event_ch.recv_nowait()
            if event.type == SpeechEventType.PREFLIGHT_TRANSCRIPT:
                preflights.append(event.alternatives[0])

    first, second = preflights
    assert (first.start_time, first.end_time) == pytest.approx((7.0, 8.0))
    assert (second.text, second.start_time, second.end_time) == (
        "again now",
        pytest.approx(0.1),
        pytest.approx(1.0),
    )
    assert [str(word) for word in second.words] == ["again", "now"]


async def test_preflight_bounds_continue_within_a_turn_and_reset_after_it():
    """Each preflight starts where the previous one ended, until the turn ends."""
    stream = _make_stream_for_unit_test()

    def turn(utterance: str, end_of_turn: bool, *words: tuple[str, int, int]) -> dict:
        return {
            "type": "Turn",
            "utterance": utterance,
            "transcript": " ".join(text for text, _, _ in words),
            "end_of_turn": end_of_turn,
            "words": [
                {"text": text, "start": start, "end": end, "confidence": 0.9}
                for text, start, end in words
            ],
        }

    hello, there = ("hello", 7000, 7400), ("there", 7500, 8000)
    stream._speech_duration = 1.0  # audio was sent during the turn
    stream._process_stream_event(turn("hello", False, hello))
    stream._process_stream_event(turn("there", True, hello, there))
    stream._process_stream_event(turn("again", False, ("again", 9000, 9400)))

    preflights = []
    while not stream._event_ch.empty():
        event = stream._event_ch.recv_nowait()
        if event.type == SpeechEventType.PREFLIGHT_TRANSCRIPT:
            preflights.append(event.alternatives[0])
    assert [(p.start_time, p.end_time, [str(w) for w in p.words]) for p in preflights] == [
        (pytest.approx(7.0), pytest.approx(7.4), ["hello"]),
        (pytest.approx(7.4), pytest.approx(8.0), ["there"]),
        (pytest.approx(9.0), pytest.approx(9.4), ["again"]),
    ]


async def test_start_time_has_default_before_plugin_override():
    """Without any plugin override, ``start_time`` is the base-class default
    (time.time() seeded in __init__)."""
    stream = _make_stream_for_unit_test()

    # start_time should already be a recent wall-clock value from the base
    # class __init__, without any explicit override.
    assert time.time() - stream.start_time < 5.0


async def test_continuous_partials_default():
    """Test continuous_partials is not set by default so AssemblyAI's server defaults
    apply (enabled, except when speaker_labels is on)."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="universal-streaming-english")
    assert stt._opts.continuous_partials is NOT_GIVEN


async def test_continuous_partials_set():
    """Test continuous_partials can be set in constructor with u3-rt-pro."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro", continuous_partials=True)
    assert stt._opts.continuous_partials is True


async def test_continuous_partials_requires_u3_rt_pro():
    """Test continuous_partials raises ValueError when used with a non-u3-rt-pro model."""
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="continuous_partials"):
        STT(api_key="test-key", model="universal-streaming-english", continuous_partials=True)


async def test_continuous_partials_with_u3_pro_alias():
    """continuous_partials works with the deprecated 'u3-pro' alias (rewritten to
    assemblyai-stt-3-7-realtime-agent)."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-pro", continuous_partials=True)
    assert stt._opts.continuous_partials is True
    assert stt._opts.speech_model == "assemblyai-stt-3-7-realtime-agent"


async def test_u3_pro_deprecated_rewrites_to_stt_3_7_realtime_agent():
    """The deprecated 'u3-pro' alias warns and is rewritten to the recommended
    default model 'assemblyai-stt-3-7-realtime-agent'."""
    from livekit.plugins.assemblyai import STT

    with patch("livekit.plugins.assemblyai.stt.logger") as mock_logger:
        stt = STT(api_key="test-key", model="u3-pro")

    assert stt._opts.speech_model == "assemblyai-stt-3-7-realtime-agent"
    mock_logger.warning.assert_called_once()
    assert "assemblyai-stt-3-7-realtime-agent" in mock_logger.warning.call_args.args[0]


@pytest.mark.parametrize(
    "model",
    ["universal-streaming-english", "universal-streaming-multilingual", "universal-3-5-pro"],
)
async def test_retiring_models_warn_but_keep_working(model):
    from livekit.plugins.assemblyai import STT

    with patch("livekit.plugins.assemblyai.stt.logger") as mock_logger:
        stt = STT(api_key="test-key", model=model)

    assert stt._opts.speech_model == model
    mock_logger.warning.assert_called_once()
    extra = mock_logger.warning.call_args.kwargs["extra"]
    assert extra["speech_model"] == model
    assert extra["retirement_date"] == "2027-02-01"
    assert extra["replacement_model"] == "assemblyai-stt-3-7-realtime-agent"


async def test_default_model_does_not_warn():
    from livekit.plugins.assemblyai import STT

    with patch("livekit.plugins.assemblyai.stt.logger") as mock_logger:
        stt = STT(api_key="test-key")

    assert stt._opts.speech_model == "assemblyai-stt-3-7-realtime-agent"
    mock_logger.warning.assert_not_called()


async def test_continuous_partials_update():
    """Test continuous_partials can be updated dynamically via update_options."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro", continuous_partials=False)
    stt.update_options(continuous_partials=True)
    assert stt._opts.continuous_partials is True


async def test_continuous_partials_unset_by_default_for_u3_rt_pro():
    """continuous_partials is left unset for u3-rt-pro so AssemblyAI's server defaults
    apply (enabled, but disabled by the server when speaker_labels is on)."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro")
    assert stt._opts.continuous_partials is NOT_GIVEN


async def test_continuous_partials_explicit_false():
    """Test explicit continuous_partials=False is preserved."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro", continuous_partials=False)
    assert stt._opts.continuous_partials is False


async def test_continuous_partials_update_from_default():
    """Test continuous_partials can be set via update_options when unset at construction."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro")
    assert stt._opts.continuous_partials is NOT_GIVEN

    stt.update_options(continuous_partials=False)
    assert stt._opts.continuous_partials is False


async def test_interruption_delay_update():
    """Test interruption_delay can be updated dynamically via update_options."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro", interruption_delay=200)
    stt.update_options(interruption_delay=750)
    assert stt._opts.interruption_delay == 750


async def test_interruption_delay_update_from_default():
    """Test interruption_delay can be set via update_options when not initially set."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro")
    assert stt._opts.interruption_delay is NOT_GIVEN

    stt.update_options(interruption_delay=300)
    assert stt._opts.interruption_delay == 300


async def test_interruption_delay_default():
    """Test interruption_delay is not set by default."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key")
    assert stt._opts.interruption_delay is NOT_GIVEN


async def test_interruption_delay_set():
    """Test interruption_delay can be set in constructor with u3-rt-pro."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro", interruption_delay=200)
    assert stt._opts.interruption_delay == 200


async def test_interruption_delay_requires_u3_rt_pro():
    """Test interruption_delay raises ValueError when used with a non-u3-rt-pro model."""
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="interruption_delay"):
        STT(api_key="test-key", model="universal-streaming-english", interruption_delay=200)


# ---------------------------------------------------------------------------
# agent_context
#
# agent_context carries "what the agent said" so the model can use it to bias
# transcription of the user's reply. It is threaded through STTOptions, the
# constructor, and both update_options paths, and is sent over the live
# websocket as an UpdateConfiguration message.
# ---------------------------------------------------------------------------


async def test_agent_context_default():
    """Test agent_context is not set by default."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key")
    assert stt._opts.agent_context is NOT_GIVEN


async def test_agent_context_set():
    """Test agent_context can be set in the constructor (u3-rt-pro only)."""
    from livekit.plugins.assemblyai import STT

    stt = STT(
        api_key="test-key",
        model="u3-rt-pro",
        agent_context="The agent asked for a booking date.",
    )
    assert stt._opts.agent_context == "The agent asked for a booking date."


async def test_agent_context_update():
    """Test agent_context can be updated dynamically via update_options."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key")
    assert stt._opts.agent_context is NOT_GIVEN

    stt.update_options(agent_context="What is your account number?")
    assert stt._opts.agent_context == "What is your account number?"

    # A subsequent update overwrites (most-recent-turn semantics).
    stt.update_options(agent_context="Thanks, and your zip code?")
    assert stt._opts.agent_context == "Thanks, and your zip code?"


async def test_agent_context_stream_sends_update_configuration():
    """SpeechStream.update_options enqueues an UpdateConfiguration message
    containing agent_context, even when it's the only field updated (the
    len(config_msg) > 1 guard)."""
    stream = _make_stream_for_unit_test()

    stream.update_options(agent_context="The agent confirmed the order.")

    assert stream._opts.agent_context == "The agent confirmed the order."
    msg = stream._config_update_queue.get_nowait()
    assert msg["type"] == "UpdateConfiguration"
    assert msg["agent_context"] == "The agent confirmed the order."


async def test_agent_context_propagates_from_stt_to_active_stream():
    """STT.update_options(agent_context=...) propagates to an already-active
    stream and sends it over that stream's websocket queue."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", http_session=MagicMock())

    def _fake_create_task(coro, *args, **kwargs):
        coro.close()
        return MagicMock()

    with patch("livekit.agents.stt.stt.asyncio.create_task", side_effect=_fake_create_task):
        stream = stt.stream()

    stt.update_options(agent_context="The agent greeted the caller.")

    assert stt._opts.agent_context == "The agent greeted the caller."
    assert stream._opts.agent_context == "The agent greeted the caller."
    msg = stream._config_update_queue.get_nowait()
    assert msg["type"] == "UpdateConfiguration"
    assert msg["agent_context"] == "The agent greeted the caller."


# ---------------------------------------------------------------------------
# u3-rt-pro-beta-1 model + u3-pro param family
#
# u3-rt-pro-beta-1 shares all u3-rt-pro behavior, so the u3-pro-gated params
# (prompt, agent_context, previous_context_n_turns, continuous_partials,
# interruption_delay) are accepted with it.
# ---------------------------------------------------------------------------


async def test_u3_rt_pro_beta_1_accepted():
    """u3-rt-pro-beta-1 is a valid model and gets the u3-rt-pro defaults."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro-beta-1")
    assert stt._opts.speech_model == "u3-rt-pro-beta-1"
    # continuous_partials is left unset so AssemblyAI's server defaults apply
    assert stt._opts.continuous_partials is NOT_GIVEN


async def test_u3_rt_pro_beta_1_accepts_u3_pro_params():
    """The u3-pro-gated params are accepted with u3-rt-pro-beta-1."""
    from livekit.plugins.assemblyai import STT

    stt = STT(
        api_key="test-key",
        model="u3-rt-pro-beta-1",
        prompt="medical dictation",
        agent_context="The agent asked for the patient's name.",
        previous_context_n_turns=10,
        interruption_delay=300,
    )
    assert stt._opts.prompt == "medical dictation"
    assert stt._opts.agent_context == "The agent asked for the patient's name."
    assert stt._opts.previous_context_n_turns == 10
    assert stt._opts.interruption_delay == 300


# ---------------------------------------------------------------------------
# agent_context is u3-rt-pro-only
# ---------------------------------------------------------------------------


async def test_agent_context_requires_u3_rt_pro():
    """agent_context in the constructor raises for non-u3-rt-pro models."""
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="agent_context"):
        STT(api_key="test-key", model="universal-streaming-english", agent_context="hello")


async def test_agent_context_allowed_for_u3_rt_pro_models():
    """agent_context is accepted for both u3-rt-pro and u3-rt-pro-beta-1."""
    from livekit.plugins.assemblyai import STT

    for model in ("u3-rt-pro", "u3-rt-pro-beta-1"):
        stt = STT(api_key="test-key", model=model, agent_context="ctx")
        assert stt._opts.agent_context == "ctx"


# ---------------------------------------------------------------------------
# previous_context_n_turns (u3-rt-pro only, connect-only)
# ---------------------------------------------------------------------------


async def test_previous_context_n_turns_set():
    """previous_context_n_turns can be set for u3-rt-pro models."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro", previous_context_n_turns=5)
    assert stt._opts.previous_context_n_turns == 5


async def test_previous_context_n_turns_default_unset():
    """previous_context_n_turns is unset by default (server default applies)."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro")
    assert stt._opts.previous_context_n_turns is NOT_GIVEN


async def test_previous_context_n_turns_requires_u3_rt_pro():
    """previous_context_n_turns raises for non-u3-rt-pro models."""
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="previous_context_n_turns"):
        STT(api_key="test-key", model="universal-streaming-english", previous_context_n_turns=5)


async def test_previous_context_n_turns_zero_is_forwarded():
    """0 is a meaningful value (disable carryover), distinct from unset, and must
    be sent in the connect config rather than dropped."""
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    stt = STT(api_key="test-key", model="u3-rt-pro", previous_context_n_turns=0)
    assert stt._opts.previous_context_n_turns == 0

    stream = _make_stream_for_unit_test(stt)
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()

    query = parse_qs(urlparse(captured["url"]).query)
    assert query["previous_context_n_turns"] == ["0"]


# ---------------------------------------------------------------------------
# universal-3-5-pro: u3-rt-pro parameter family
#
# universal-3-5-pro belongs to the u3-rt-pro parameter family, so it accepts
# the u3-pro-gated params (prompt, agent_context, previous_context_n_turns,
# continuous_partials, interruption_delay) and inherits the family's
# connect-time defaults.
# ---------------------------------------------------------------------------


async def test_universal_3_5_pro_accepts_u3_pro_params():
    """universal-3-5-pro shares the u3-rt-pro parameter family."""
    from livekit.plugins.assemblyai import STT

    stt = STT(
        api_key="test-key",
        model="universal-3-5-pro",
        prompt="medical dictation",
        agent_context="The agent asked for the patient's name.",
        previous_context_n_turns=10,
        interruption_delay=300,
    )
    assert stt._opts.speech_model == "universal-3-5-pro"
    assert stt._opts.prompt == "medical dictation"
    assert stt._opts.agent_context == "The agent asked for the patient's name."
    assert stt._opts.previous_context_n_turns == 10
    assert stt._opts.interruption_delay == 300


async def test_universal_3_5_pro_leaves_continuous_partials_unset():
    """continuous_partials is left unset for universal-3-5-pro so AssemblyAI's server
    defaults apply (enabled, but disabled by the server when speaker_labels is on)."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="universal-3-5-pro")
    assert stt._opts.continuous_partials is NOT_GIVEN


# ---------------------------------------------------------------------------
# universal-3-6-pro: u3-rt-pro parameter family
#
# universal-3-6-pro is the U3 Pro release after universal-3-5-pro:
# server-side it has the same parameter support as universal-3-5-pro and
# differs only in which ASR deployment serves the session. So it accepts the u3-pro-gated params and inherits the family's
# connect-time defaults.
# ---------------------------------------------------------------------------


async def test_universal_3_6_pro_is_accepted():
    """universal-3-6-pro is a valid model selection."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="universal-3-6-pro")
    assert stt.model == "universal-3-6-pro"
    assert stt._opts.speech_model == "universal-3-6-pro"


async def test_universal_3_6_pro_accepts_u3_pro_params():
    """universal-3-6-pro shares the u3-rt-pro parameter family."""
    from livekit.plugins.assemblyai import STT

    stt = STT(
        api_key="test-key",
        model="universal-3-6-pro",
        prompt="medical dictation",
        agent_context="The agent asked for the patient's name.",
        previous_context_n_turns=10,
        interruption_delay=300,
        voice_focus="near-field",
        mode="max_accuracy",
        language_codes=["en", "es"],
    )
    assert stt._opts.speech_model == "universal-3-6-pro"
    assert stt._opts.prompt == "medical dictation"
    assert stt._opts.agent_context == "The agent asked for the patient's name."
    assert stt._opts.previous_context_n_turns == 10
    assert stt._opts.interruption_delay == 300
    assert stt._opts.voice_focus == "near-field"
    assert stt._opts.mode == "max_accuracy"
    assert stt._opts.language_codes == ["en", "es"]


async def test_universal_3_6_pro_connect_config_uses_u3_pro_defaults():
    """The connect query names universal-3-6-pro and applies the U3 Pro family's
    connect-time defaults (100ms min/max turn silence, language detection on)."""
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    stt = STT(api_key="test-key", model="universal-3-6-pro")
    stream = _make_stream_for_unit_test(stt)
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()

    query = parse_qs(urlparse(captured["url"]).query)
    assert query["speech_model"] == ["universal-3-6-pro"]
    assert query["min_turn_silence"] == ["100"]
    assert query["max_turn_silence"] == ["100"]
    assert query["language_detection"] == ["true"]


# ---------------------------------------------------------------------------
# assemblyai-stt-3-7-realtime-agent: default model + u3-rt-pro parameter family
#
# assemblyai-stt-3-7-realtime-agent is the 3.7 voice-agent streaming model and
# the plugin's default model.
# Server-side it is in the U3 Pro family (`SpeechModel.is_u3_pro`) with the
# same parameter support as universal-3-6-pro, so it accepts the u3-pro-gated
# params and inherits the family's connect-time defaults.
# ---------------------------------------------------------------------------


async def test_default_model_is_stt_3_7_realtime_agent():
    """The plugin defaults to assemblyai-stt-3-7-realtime-agent."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key")
    assert stt.model == "assemblyai-stt-3-7-realtime-agent"
    assert stt._opts.speech_model == "assemblyai-stt-3-7-realtime-agent"


async def test_stt_3_7_realtime_agent_is_accepted():
    """assemblyai-stt-3-7-realtime-agent is a valid model selection."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="assemblyai-stt-3-7-realtime-agent")
    assert stt.model == "assemblyai-stt-3-7-realtime-agent"
    assert stt._opts.speech_model == "assemblyai-stt-3-7-realtime-agent"


async def test_stt_3_7_realtime_agent_accepts_u3_pro_params():
    """assemblyai-stt-3-7-realtime-agent shares the u3-rt-pro parameter family."""
    from livekit.plugins.assemblyai import STT

    stt = STT(
        api_key="test-key",
        model="assemblyai-stt-3-7-realtime-agent",
        prompt="medical dictation",
        agent_context="The agent asked for the patient's name.",
        previous_context_n_turns=10,
        continuous_partials=True,
        interruption_delay=300,
        voice_focus="near-field",
        voice_focus_threshold=0.5,
        mode="max_accuracy",
        language_codes=["en", "es"],
    )
    assert stt._opts.speech_model == "assemblyai-stt-3-7-realtime-agent"
    assert stt._opts.prompt == "medical dictation"
    assert stt._opts.agent_context == "The agent asked for the patient's name."
    assert stt._opts.previous_context_n_turns == 10
    assert stt._opts.continuous_partials is True
    assert stt._opts.interruption_delay == 300
    assert stt._opts.voice_focus == "near-field"
    assert stt._opts.voice_focus_threshold == 0.5
    assert stt._opts.mode == "max_accuracy"
    assert stt._opts.language_codes == ["en", "es"]


async def test_stt_3_7_realtime_agent_connect_config_uses_u3_pro_defaults():
    """The connect query names assemblyai-stt-3-7-realtime-agent and applies the
    U3 Pro family's connect-time defaults (100ms min/max turn silence, language
    detection on)."""
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    stt = STT(api_key="test-key", model="assemblyai-stt-3-7-realtime-agent")
    stream = _make_stream_for_unit_test(stt)
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()

    query = parse_qs(urlparse(captured["url"]).query)
    assert query["speech_model"] == ["assemblyai-stt-3-7-realtime-agent"]
    assert query["min_turn_silence"] == ["100"]
    assert query["max_turn_silence"] == ["100"]
    assert query["language_detection"] == ["true"]


# ---------------------------------------------------------------------------
# voice_focus / voice_focus_threshold
#
# Voice Focus isolates the primary voice and suppresses background noise.
# voice_focus is a string enum ("near-field" / "far-field"); voice_focus_threshold
# is a float in [0, 1]. Both are u3-rt-pro-family-only and connect-time only
# (not exposed via update_options).
# ---------------------------------------------------------------------------


async def test_voice_focus_default():
    """voice_focus and voice_focus_threshold are unset by default."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key")
    assert stt._opts.voice_focus is NOT_GIVEN
    assert stt._opts.voice_focus_threshold is NOT_GIVEN


async def test_voice_focus_set():
    """voice_focus accepts the documented near-field / far-field values."""
    from livekit.plugins.assemblyai import STT

    near = STT(api_key="test-key", voice_focus="near-field")
    assert near._opts.voice_focus == "near-field"

    far = STT(api_key="test-key", voice_focus="far-field")
    assert far._opts.voice_focus == "far-field"


async def test_voice_focus_threshold_set():
    """voice_focus_threshold is stored on the options."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", voice_focus="near-field", voice_focus_threshold=0.7)
    assert stt._opts.voice_focus_threshold == 0.7


async def test_voice_focus_requires_u3_pro_family():
    """voice_focus raises ValueError when used with a non-u3-rt-pro-family model."""
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="voice_focus"):
        STT(api_key="test-key", model="universal-streaming-english", voice_focus="near-field")


async def test_voice_focus_threshold_requires_u3_pro_family():
    """voice_focus_threshold raises ValueError when used with a non-u3-rt-pro-family model."""
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="voice_focus_threshold"):
        STT(
            api_key="test-key",
            model="universal-streaming-english",
            voice_focus_threshold=0.5,
        )


async def test_voice_focus_in_connect_config():
    """voice_focus and voice_focus_threshold are sent in the connect config query."""
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    stt = STT(
        api_key="test-key",
        model="universal-3-5-pro",
        voice_focus="far-field",
        voice_focus_threshold=0.8,
    )
    stream = _make_stream_for_unit_test(stt)
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()

    query = parse_qs(urlparse(captured["url"]).query)
    assert query["voice_focus"] == ["far-field"]
    assert query["voice_focus_threshold"] == ["0.8"]


async def test_voice_focus_absent_from_connect_config_when_unset():
    """voice_focus keys are omitted from the connect config when not set."""
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    stt = STT(api_key="test-key", model="universal-3-5-pro")
    stream = _make_stream_for_unit_test(stt)
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()

    query = parse_qs(urlparse(captured["url"]).query)
    assert "voice_focus" not in query
    assert "voice_focus_threshold" not in query


async def test_voice_focus_connect_time_only():
    """voice_focus is connect-time only — not exposed via update_options."""
    import inspect

    from livekit.plugins.assemblyai import STT
    from livekit.plugins.assemblyai.stt import SpeechStream

    assert "voice_focus" not in inspect.signature(STT.update_options).parameters
    assert "voice_focus_threshold" not in inspect.signature(STT.update_options).parameters
    assert "voice_focus" not in inspect.signature(SpeechStream.update_options).parameters


async def test_voice_focus_threshold_zero_is_forwarded():
    """0.0 is a meaningful threshold (minimum suppression), distinct from unset, and must
    be sent in the connect config rather than dropped by a truthiness filter."""
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    stt = STT(api_key="test-key", voice_focus="near-field", voice_focus_threshold=0.0)
    assert stt._opts.voice_focus_threshold == 0.0

    stream = _make_stream_for_unit_test(stt)
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()

    query = parse_qs(urlparse(captured["url"]).query)
    assert query["voice_focus_threshold"] == ["0.0"]


async def test_voice_focus_allowed_for_all_u3_pro_family_models():
    """voice_focus is accepted for every u3-rt-pro-family model, not just the default."""
    from livekit.plugins.assemblyai import STT

    for model in (
        "u3-rt-pro",
        "u3-rt-pro-beta-1",
        "universal-3-5-pro",
        "universal-3-6-pro",
        "assemblyai-stt-3-7-realtime-agent",
    ):
        stt = STT(api_key="test-key", model=model, voice_focus="far-field")
        assert stt._opts.voice_focus == "far-field"


async def test_default_model_leaves_continuous_partials_unset():
    """A bare STT() (relying on the default model) leaves continuous_partials unset so
    AssemblyAI's server defaults apply (enabled, but disabled by the server when
    speaker_labels is on)."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key")
    assert stt._opts.continuous_partials is NOT_GIVEN


# ---------------------------------------------------------------------------
# mode (latency/accuracy preset)
#
# `mode` selects the u3-pro accuracy/latency tradeoff: "min_latency",
# "balanced" (server default), or "max_accuracy". It is forwarded to the
# u3-pro ASR server, which applies its own per-mode tuning, so it is
# u3-rt-pro-family-only and connect-time only (not exposed via update_options,
# matching the official AssemblyAI SDK, where `mode` lives on the connect-time
# parameters and not on UpdateConfiguration).
# ---------------------------------------------------------------------------


async def test_mode_default():
    """mode is unset by default (server default of 'balanced' applies)."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key")
    assert stt._opts.mode is NOT_GIVEN


async def test_mode_set():
    """mode accepts each documented value."""
    from livekit.plugins.assemblyai import STT

    for value in ("min_latency", "balanced", "max_accuracy"):
        stt = STT(api_key="test-key", model="u3-rt-pro", mode=value)
        assert stt._opts.mode == value


async def test_mode_requires_u3_pro_family():
    """mode raises ValueError when used with a non-u3-rt-pro-family model."""
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="mode"):
        STT(api_key="test-key", model="universal-streaming-english", mode="max_accuracy")


async def test_mode_allowed_for_all_u3_pro_family_models():
    """mode is accepted for every u3-rt-pro-family model, not just the default."""
    from livekit.plugins.assemblyai import STT

    for model in (
        "u3-rt-pro",
        "u3-rt-pro-beta-1",
        "universal-3-5-pro",
        "universal-3-6-pro",
        "assemblyai-stt-3-7-realtime-agent",
    ):
        stt = STT(api_key="test-key", model=model, mode="min_latency")
        assert stt._opts.mode == "min_latency"


async def test_mode_in_connect_config():
    """mode is sent in the connect config query."""
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    stt = STT(api_key="test-key", model="universal-3-5-pro", mode="max_accuracy")
    stream = _make_stream_for_unit_test(stt)
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()

    query = parse_qs(urlparse(captured["url"]).query)
    assert query["mode"] == ["max_accuracy"]


async def test_mode_absent_from_connect_config_when_unset():
    """mode key is omitted from the connect config when not set."""
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    stt = STT(api_key="test-key", model="universal-3-5-pro")
    stream = _make_stream_for_unit_test(stt)
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()

    query = parse_qs(urlparse(captured["url"]).query)
    assert "mode" not in query


async def test_mode_omits_silence_defaults_when_unset():
    """When `mode` is set but min/max turn silence aren't explicitly provided,
    the plugin must NOT inject its default 100ms windows. Sending explicit
    silence values would override the mode preset's own silence tuning
    server-side, defeating the purpose of selecting a mode."""
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    for mode in ("min_latency", "balanced", "max_accuracy"):
        stt = STT(api_key="test-key", model="universal-3-5-pro", mode=mode)
        stream = _make_stream_for_unit_test(stt)
        stream._session.ws_connect = _fake_ws_connect
        await stream._connect_ws()

        query = parse_qs(urlparse(captured["url"]).query)
        assert query["mode"] == [mode]
        assert "min_turn_silence" not in query
        assert "max_turn_silence" not in query


async def test_mode_with_explicit_silence_still_sent():
    """Explicit min/max turn silence override the mode preset and are sent even
    when `mode` is set."""
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    stt = STT(
        api_key="test-key",
        model="universal-3-5-pro",
        mode="max_accuracy",
        min_turn_silence=400,
        max_turn_silence=2000,
    )
    stream = _make_stream_for_unit_test(stt)
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()

    query = parse_qs(urlparse(captured["url"]).query)
    assert query["mode"] == ["max_accuracy"]
    assert query["min_turn_silence"] == ["400"]
    assert query["max_turn_silence"] == ["2000"]


async def test_silence_defaults_injected_without_mode():
    """Without `mode`, the plugin still injects its latency-optimized 100ms
    min/max turn silence defaults (the LiveKit default behavior)."""
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    stt = STT(api_key="test-key", model="universal-3-5-pro")
    stream = _make_stream_for_unit_test(stt)
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()

    query = parse_qs(urlparse(captured["url"]).query)
    assert "mode" not in query
    assert query["min_turn_silence"] == ["100"]
    assert query["max_turn_silence"] == ["100"]


async def test_mode_connect_time_only():
    """mode is connect-time only — not exposed via update_options."""
    import inspect

    from livekit.plugins.assemblyai import STT
    from livekit.plugins.assemblyai.stt import SpeechStream

    assert "mode" not in inspect.signature(STT.update_options).parameters
    assert "mode" not in inspect.signature(SpeechStream.update_options).parameters


# ---------------------------------------------------------------------------
# language_code / language_codes (language steering)
#
# `language_codes` biases transcription toward one or more expected languages
# (e.g. ["en", "es"]) instead of automatic detection/code-switching across all
# supported languages. `language_code` is shorthand for a one-element list;
# both normalize into `_opts.language_codes`. Steering is only applied by the
# u3-pro ASR, so — like `mode` and the context/voice-focus params — both are
# u3-rt-pro-family-only at construction. `language_codes` (unlike the
# singular) can also be re-steered mid-session via update_options, matching
# the AssemblyAI streaming API's UpdateConfiguration; an empty list clears
# steering back to the model default.
# ---------------------------------------------------------------------------


async def test_language_codes_default():
    """language_codes is unset by default (automatic detection applies)."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key")
    assert stt._opts.language_codes is NOT_GIVEN


async def test_language_code_set():
    """The singular language_code is stored as a one-element language_codes list."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro", language_code="es")
    assert stt._opts.language_codes == ["es"]


async def test_language_codes_set():
    """language_codes can be set in the constructor."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro", language_codes=["en", "es"])
    assert stt._opts.language_codes == ["en", "es"]


async def test_language_code_normalized_to_iso_639_1():
    """language_code is normalized to a bare ISO 639-1 code regardless of input format."""
    from livekit.plugins.assemblyai import STT

    for raw, expected in (
        ("es", "es"),
        ("es-ES", "es"),
        ("Spanish", "es"),
        ("en-US", "en"),
        ("english", "en"),
        ("pt-BR", "pt"),
    ):
        stt = STT(api_key="test-key", model="u3-rt-pro", language_code=raw)
        assert stt._opts.language_codes == [expected]


async def test_language_codes_normalized_and_deduped():
    """Each entry is normalized; duplicates after normalization are dropped,
    preserving first-seen order."""
    from livekit.plugins.assemblyai import STT

    stt = STT(
        api_key="test-key",
        model="u3-rt-pro",
        language_codes=["en-US", "en-GB", "Spanish", "es"],
    )
    assert stt._opts.language_codes == ["en", "es"]


async def test_language_code_and_language_codes_mutually_exclusive():
    """Passing both spellings raises — they fill the same server field."""
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="mutually exclusive"):
        STT(api_key="test-key", model="u3-rt-pro", language_code="en", language_codes=["es"])


async def test_language_codes_max_10():
    """More than 10 codes after normalization/dedup raises (server limit)."""
    from livekit.plugins.assemblyai import STT

    codes = ["en", "es", "fr", "de", "it", "pt", "nl", "pl", "ru", "ja", "ko"]
    with pytest.raises(ValueError, match="at most 10"):
        STT(api_key="test-key", model="u3-rt-pro", language_codes=codes)


async def test_language_codes_max_10_on_universal_3_6_pro():
    """Universal-3.6 Pro is capped at 10 codes like other U3 Pro models."""
    from livekit.plugins.assemblyai import STT

    codes = ["en", "es", "fr", "de", "it", "pt", "nl", "pl", "ru", "ja", "ko"]
    with pytest.raises(ValueError, match="at most 10"):
        STT(api_key="test-key", model="universal-3-6-pro", language_codes=codes)

    stt = STT(api_key="test-key", model="universal-3-6-pro")
    with pytest.raises(ValueError, match="at most 10"):
        stt.update_options(language_codes=codes)


async def test_language_codes_max_10_on_stt_3_7_realtime_agent():
    """assemblyai-stt-3-7-realtime-agent keeps the server's 10-code cap."""
    from livekit.plugins.assemblyai import STT

    codes = ["en", "es", "fr", "de", "it", "pt", "nl", "pl", "ru", "ja", "ko"]
    with pytest.raises(ValueError, match="at most 10"):
        STT(api_key="test-key", model="assemblyai-stt-3-7-realtime-agent", language_codes=codes)


async def test_language_codes_max_10_applies_after_dedup():
    """11 raw entries that dedup to 10 codes are accepted — the client is never
    stricter than what it actually sends to the server."""
    from livekit.plugins.assemblyai import STT

    codes = ["en-US", "en-GB", "es", "fr", "de", "it", "pt", "nl", "pl", "ru", "ja"]
    stt = STT(api_key="test-key", model="u3-rt-pro", language_codes=codes)
    assert stt._opts.language_codes == [
        "en",
        "es",
        "fr",
        "de",
        "it",
        "pt",
        "nl",
        "pl",
        "ru",
        "ja",
    ]


async def test_language_codes_multi_cannot_be_combined():
    """'multi' routes to the unsteered multilingual model and must be sent alone."""
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="multi"):
        STT(api_key="test-key", model="u3-rt-pro", language_codes=["multi", "en"])


async def test_language_codes_multi_alone_is_allowed():
    """'multi' by itself is valid and passes through un-mangled."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro", language_codes=["multi"])
    assert stt._opts.language_codes == ["multi"]


async def test_language_code_requires_u3_pro_family():
    """language_code raises ValueError when used with a non-u3-rt-pro-family model."""
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="language_code"):
        STT(api_key="test-key", model="universal-streaming-multilingual", language_code="es")


async def test_language_codes_requires_u3_pro_family():
    """language_codes raises ValueError when used with a non-u3-rt-pro-family model."""
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="language_codes"):
        STT(
            api_key="test-key",
            model="universal-streaming-multilingual",
            language_codes=["es"],
        )


async def test_language_codes_allowed_for_all_u3_pro_family_models():
    """language_codes is accepted for every u3-rt-pro-family model, not just the default."""
    from livekit.plugins.assemblyai import STT

    for model in (
        "u3-rt-pro",
        "u3-rt-pro-beta-1",
        "universal-3-5-pro",
        "universal-3-6-pro",
        "assemblyai-stt-3-7-realtime-agent",
    ):
        stt = STT(api_key="test-key", model=model, language_codes=["en", "es"])
        assert stt._opts.language_codes == ["en", "es"]


async def test_language_codes_in_connect_config():
    """language_codes is sent as a JSON array in the connect config query."""
    import json
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    stt = STT(api_key="test-key", model="universal-3-5-pro", language_codes=["en", "es"])
    stream = _make_stream_for_unit_test(stt)
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()

    query = parse_qs(urlparse(captured["url"]).query)
    assert json.loads(query["language_codes"][0]) == ["en", "es"]


async def test_language_code_singular_in_connect_config():
    """A singular language_code is sent as a one-element language_codes JSON
    array — the server aliases both names to the same field."""
    import json
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    stt = STT(api_key="test-key", model="universal-3-5-pro", language_code="es")
    stream = _make_stream_for_unit_test(stt)
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()

    query = parse_qs(urlparse(captured["url"]).query)
    assert json.loads(query["language_codes"][0]) == ["es"]
    assert "language_code" not in query


async def test_language_codes_absent_from_connect_config_when_unset():
    """language_codes key is omitted from the connect config when not set."""
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    stt = STT(api_key="test-key", model="universal-3-5-pro")
    stream = _make_stream_for_unit_test(stt)
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()

    query = parse_qs(urlparse(captured["url"]).query)
    assert "language_codes" not in query
    assert "language_code" not in query


async def test_language_codes_stream_sends_update_configuration():
    """SpeechStream.update_options enqueues an UpdateConfiguration message
    containing language_codes."""
    stream = _make_stream_for_unit_test()

    stream.update_options(language_codes=["en", "es"])

    assert stream._opts.language_codes == ["en", "es"]
    msg = stream._config_update_queue.get_nowait()
    assert msg["type"] == "UpdateConfiguration"
    assert msg["language_codes"] == ["en", "es"]


async def test_language_codes_update_normalizes_input():
    """Mid-session updates get the same normalization/dedup as the constructor."""
    stream = _make_stream_for_unit_test()

    stream.update_options(language_codes=["en-US", "Spanish"])

    msg = stream._config_update_queue.get_nowait()
    assert msg["language_codes"] == ["en", "es"]


async def test_language_codes_update_validates_input():
    """Mid-session updates get the same fail-fast validation as the constructor."""
    stream = _make_stream_for_unit_test()

    with pytest.raises(ValueError, match="multi"):
        stream.update_options(language_codes=["multi", "en"])


async def test_language_codes_empty_list_clears_steering():
    """An explicit empty list is forwarded (the server's documented 'clear
    steering back to model default' form), not dropped by a truthiness check."""
    stream = _make_stream_for_unit_test()

    stream.update_options(language_codes=[])

    assert stream._opts.language_codes == []
    msg = stream._config_update_queue.get_nowait()
    assert msg["type"] == "UpdateConfiguration"
    assert msg["language_codes"] == []


async def test_language_codes_propagates_from_stt_to_active_stream():
    """STT.update_options(language_codes=...) propagates to an already-active
    stream and sends it over that stream's websocket queue."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", http_session=MagicMock())

    def _fake_create_task(coro, *args, **kwargs):
        coro.close()
        return MagicMock()

    with patch("livekit.agents.stt.stt.asyncio.create_task", side_effect=_fake_create_task):
        stream = stt.stream()

    stt.update_options(language_codes=["en", "es"])

    assert stt._opts.language_codes == ["en", "es"]
    assert stream._opts.language_codes == ["en", "es"]
    msg = stream._config_update_queue.get_nowait()
    assert msg["type"] == "UpdateConfiguration"
    assert msg["language_codes"] == ["en", "es"]


async def test_cleared_language_codes_omitted_on_reconnect():
    """After clearing ([]), a (re)connect omits the language_codes param —
    consistent with the cleared state."""
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **kwargs):
        captured["url"] = url
        return MagicMock()

    stt = STT(api_key="test-key", model="universal-3-5-pro", language_codes=["en", "es"])
    stream = _make_stream_for_unit_test(stt)
    stream.update_options(language_codes=[])
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()

    query = parse_qs(urlparse(captured["url"]).query)
    assert "language_codes" not in query


async def test_language_codes_update_requires_u3_pro_family():
    """update_options mirrors the constructor's family gate for language_codes."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="universal-streaming-english")
    with pytest.raises(ValueError, match="language_codes"):
        stt.update_options(language_codes=["es"])

    stream = _make_stream_for_unit_test(stt)
    with pytest.raises(ValueError, match="language_codes"):
        stream.update_options(language_codes=["es"])
    assert stream._config_update_queue.empty()


async def test_language_codes_empty_list_at_construction_is_unset():
    """An explicit [] at construction equals unset — even on non-U3-Pro models."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="universal-streaming-english", language_codes=[])
    assert stt._opts.language_codes is NOT_GIVEN

    stt_pro = STT(api_key="test-key", model="u3-rt-pro", language_codes=[])
    assert stt_pro._opts.language_codes is NOT_GIVEN


async def test_language_codes_accepts_bare_string():
    """language_codes accepts a single code directly, normalized like a list entry."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-rt-pro", language_codes="es")
    assert stt._opts.language_codes == ["es"]

    stt_norm = STT(api_key="test-key", model="u3-rt-pro", language_codes="Spanish")
    assert stt_norm._opts.language_codes == ["es"]


async def test_language_codes_empty_string_at_construction_is_unset():
    """An explicit "" at construction equals unset, like []."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="universal-streaming-english", language_codes="")
    assert stt._opts.language_codes is NOT_GIVEN


async def test_language_code_singular_logs_deprecation_warning(caplog):
    """The singular language_code still works but logs a deprecation warning."""
    import logging

    from livekit.plugins.assemblyai import STT

    with caplog.at_level(logging.WARNING):
        stt = STT(api_key="test-key", model="u3-rt-pro", language_code="es")

    assert stt._opts.language_codes == ["es"]
    assert "'language_code' is deprecated" in caplog.text


async def test_language_codes_no_deprecation_warning(caplog):
    """The plural spelling does not trigger the deprecation warning."""
    import logging

    from livekit.plugins.assemblyai import STT

    with caplog.at_level(logging.WARNING):
        STT(api_key="test-key", model="u3-rt-pro", language_codes=["es"])

    assert "deprecated" not in caplog.text


async def test_language_codes_update_accepts_bare_string():
    """update_options accepts a single code directly and sends it as a list."""
    stream = _make_stream_for_unit_test()

    stream.update_options(language_codes="en-US")

    assert stream._opts.language_codes == ["en"]
    msg = stream._config_update_queue.get_nowait()
    assert msg["type"] == "UpdateConfiguration"
    assert msg["language_codes"] == ["en"]


async def test_language_codes_update_empty_string_clears_steering():
    """An explicit "" mid-session clears steering, same as []."""
    stream = _make_stream_for_unit_test()

    stream.update_options(language_codes="")

    assert stream._opts.language_codes == []
    msg = stream._config_update_queue.get_nowait()
    assert msg["language_codes"] == []


async def test_language_code_singular_not_in_update_options():
    """The singular language_code is constructor-only; mid-session re-steering
    goes through language_codes."""
    import inspect

    from livekit.plugins.assemblyai import STT
    from livekit.plugins.assemblyai.stt import SpeechStream

    assert "language_code" not in inspect.signature(STT.update_options).parameters
    assert "language_code" not in inspect.signature(SpeechStream.update_options).parameters
    assert "language_codes" in inspect.signature(STT.update_options).parameters
    assert "language_codes" in inspect.signature(SpeechStream.update_options).parameters


# ---------------------------------------------------------------------------
# agent_context server cap (1750 chars) + agent_context_carryover deprecation
#
# The server rejects `agent_context` longer than 1750 chars, and an invalid
# UpdateConfiguration cancels the whole streaming session — so the plugin
# enforces the cap client-side. The auto-carryover path truncates (keeping the
# tail: the end of the agent's reply is what the user responds to); explicit
# developer input fails fast with ValueError instead of being silently
# mangled.
# ---------------------------------------------------------------------------


def _assistant_item_event(text: str):
    from livekit.agents.llm import ChatMessage
    from livekit.agents.voice.events import ConversationItemAddedEvent

    return ConversationItemAddedEvent(item=ChatMessage(role="assistant", content=[text]))


async def test_agent_context_at_cap_accepted():
    """agent_context of exactly 1750 chars is accepted everywhere."""
    from livekit.plugins.assemblyai import STT

    text = "x" * 1750
    stt = STT(api_key="test-key", agent_context=text)
    assert stt._opts.agent_context == text

    stt.update_options(agent_context=text)
    assert stt._opts.agent_context == text


async def test_agent_context_over_cap_raises_in_constructor():
    """Explicit oversize agent_context fails fast instead of killing the session later."""
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="agent_context"):
        STT(api_key="test-key", agent_context="x" * 1751)


async def test_agent_context_over_cap_raises_in_stt_update_options():
    """STT.update_options rejects oversize agent_context without mutating any option."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", vad_threshold=0.5)
    with pytest.raises(ValueError, match="agent_context"):
        stt.update_options(vad_threshold=0.9, agent_context="x" * 1751)

    # the same call must not have applied its other updates (no partial update)
    assert stt._opts.vad_threshold == 0.5
    assert stt._opts.agent_context is NOT_GIVEN


async def test_agent_context_over_cap_raises_in_stream_update_options():
    """SpeechStream.update_options rejects oversize agent_context without
    mutating options or enqueuing an UpdateConfiguration."""
    stream = _make_stream_for_unit_test()

    with pytest.raises(ValueError, match="agent_context"):
        stream.update_options(vad_threshold=0.9, agent_context="x" * 1751)

    assert stream._opts.agent_context is NOT_GIVEN
    assert stream._opts.vad_threshold is NOT_GIVEN
    assert stream._config_update_queue.empty()


async def test_carryover_forwards_short_reply_verbatim():
    """_push_conversation_item forwards assistant text within the cap unchanged."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key")
    stt._push_conversation_item(_assistant_item_event("Your room is booked for Tuesday."))
    assert stt._opts.agent_context == "Your room is booked for Tuesday."


async def test_carryover_truncates_oversize_reply_keeping_tail():
    """_push_conversation_item truncates oversize replies to the last 1750 chars."""
    from livekit.plugins.assemblyai import STT

    text = "a" * 2000 + "b" * 1750
    stt = STT(api_key="test-key")
    stt._push_conversation_item(_assistant_item_event(text))
    assert stt._opts.agent_context == "b" * 1750


async def test_carryover_ignores_non_assistant_items():
    """_push_conversation_item ignores user messages and textless assistant items
    — the shapes it receives when carryover is enabled."""
    from livekit.agents.llm import ChatMessage
    from livekit.agents.voice.events import ConversationItemAddedEvent
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key")

    stt._push_conversation_item(
        ConversationItemAddedEvent(item=ChatMessage(role="user", content=["hi there"]))
    )
    assert stt._opts.agent_context is NOT_GIVEN

    stt._push_conversation_item(
        ConversationItemAddedEvent(item=ChatMessage(role="assistant", content=[]))
    )
    assert stt._opts.agent_context is NOT_GIVEN


async def test_carryover_ignores_agent_handoff_items():
    """_push_conversation_item ignores non-message items (e.g. AgentHandoff),
    which have `.type != "message"` and no `text_content`."""
    from livekit.agents.llm import AgentHandoff
    from livekit.agents.voice.events import ConversationItemAddedEvent
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key")

    stt._push_conversation_item(
        ConversationItemAddedEvent(item=AgentHandoff(new_agent_id="agent-2"))
    )
    assert stt._opts.agent_context is NOT_GIVEN


async def test_carryover_on_by_default_for_u3_pro_family():
    """chat_context carryover is on by default on models that support it."""
    from livekit.plugins.assemblyai import STT

    for model in (
        "u3-rt-pro",
        "u3-rt-pro-beta-1",
        "universal-3-5-pro",
        "universal-3-6-pro",
        "assemblyai-stt-3-7-realtime-agent",
        "u3-pro",
    ):
        stt = STT(api_key="test-key", model=model)
        assert stt.capabilities.chat_context is True


async def test_carryover_default_does_not_warn(caplog):
    """Not passing the deprecated flag produces no deprecation warning."""
    import logging

    from livekit.plugins.assemblyai import STT

    with caplog.at_level(logging.WARNING):
        stt = STT(api_key="test-key", model="universal-3-6-pro")

    assert stt.capabilities.chat_context is True
    assert "deprecated" not in caplog.text


async def test_carryover_explicit_true_still_enables_and_warns(caplog):
    """The deprecated agent_context_carryover=True still enables, and warns to migrate."""
    import logging

    from livekit.plugins.assemblyai import STT

    with caplog.at_level(logging.WARNING):
        stt = STT(api_key="test-key", model="universal-3-5-pro", agent_context_carryover=True)

    assert stt.capabilities.chat_context is True
    assert "deprecated" in caplog.text


async def test_carryover_defaults_off_for_unsupported_models_without_warning(caplog):
    """On non-U3-Pro models the default is silently off — no 'ignoring' warning."""
    import logging

    from livekit.plugins.assemblyai import STT

    with caplog.at_level(logging.WARNING):
        stt = STT(api_key="test-key", model="universal-streaming-english")

    assert stt.capabilities.chat_context is False
    assert "agent_context_carryover" not in caplog.text


async def test_carryover_explicit_true_on_unsupported_model_warns(caplog):
    """Explicitly enabling carryover on an unsupported model keeps today's warning."""
    import logging

    from livekit.plugins.assemblyai import STT

    with caplog.at_level(logging.WARNING):
        stt = STT(
            api_key="test-key",
            model="universal-streaming-english",
            agent_context_carryover=True,
        )

    assert stt.capabilities.chat_context is False
    assert "agent_context_carryover" in caplog.text


async def test_carryover_explicit_false_disables(caplog):
    """The deprecated agent_context_carryover=False opts out on a supported model, and warns."""
    import logging

    from livekit.plugins.assemblyai import STT

    with caplog.at_level(logging.WARNING):
        stt = STT(api_key="test-key", agent_context_carryover=False)

    assert stt.capabilities.chat_context is False
    assert "deprecated" in caplog.text


async def test_carryover_explicit_true_wins_over_n_turns_zero():
    """agent_context_carryover=True enables carryover regardless of previous_context_n_turns."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", previous_context_n_turns=0, agent_context_carryover=True)
    assert stt.capabilities.chat_context is True


# ---------------------------------------------------------------------------
# end_of_turn_confidence surfaced on SpeechData.metadata
#
# The server reports a per-Turn `end_of_turn_confidence`. On Universal-3.5 Pro
# (and later) this rises from 0 toward 1 across the partials emitted while a
# turn is held open between min_turn_silence and max_turn_silence, and is 1.0 on
# the final. The plugin surfaces it on SpeechData.metadata so callers can
# threshold it (e.g. to trigger preemptive/eager LLM generation) from a
# SpeechEvent / stt_node / UserInputTranscribedEvent without subclassing the
# stream. It's only attached when the message carries the field, so models that
# never emit it are unaffected.
# ---------------------------------------------------------------------------


def _drain_events(stream):
    from livekit.agents.utils.aio.channel import ChanEmpty

    events = []
    while True:
        try:
            events.append(stream._event_ch.recv_nowait())
        except ChanEmpty:
            break
    return events


def _turn_message(**overrides):
    """A minimal server Turn message with a single timed word."""
    msg = {
        "type": "Turn",
        "words": [{"text": "hello", "start": 0, "end": 480, "confidence": 0.9}],
        "end_of_turn": False,
        "transcript": "",
    }
    msg.update(overrides)
    return msg


@pytest.mark.parametrize(
    ("turn_is_formatted", "expected_types"),
    [
        (True, [SpeechEventType.FINAL_TRANSCRIPT, SpeechEventType.END_OF_SPEECH]),
        (False, [SpeechEventType.INTERIM_TRANSCRIPT]),
    ],
)
async def test_turn_end_skips_interim_only_when_final_is_emitted(turn_is_formatted, expected_types):
    from livekit.plugins.assemblyai import STT

    stream = _make_stream_for_unit_test(STT(api_key="test-key", format_turns=True))
    stream._process_stream_event(
        _turn_message(
            end_of_turn=True,
            turn_is_formatted=turn_is_formatted,
            transcript="Hello.",
        )
    )

    events = _drain_events(stream)
    assert [event.type for event in events] == expected_types
    assert events[0].alternatives[0].end_time == pytest.approx(0.48)


@pytest.mark.parametrize("offset", [0.0, 8.5])
async def test_eos_uses_last_word_end_time(offset):
    stream = _make_stream_for_unit_test()
    stream.start_time_offset = offset
    stream._process_stream_event(_turn_message(end_of_turn=True, transcript="hello"))

    endpoints = [e for e in _drain_events(stream) if e.type == SpeechEventType.END_OF_SPEECH]
    assert len(endpoints) == 1
    assert endpoints[0].alternatives[0].end_time == pytest.approx(offset + 0.48)


@pytest.mark.parametrize("words", [[], [{"text": "hello", "confidence": 0.9}]])
async def test_eos_without_word_timing_does_not_use_stream_offset(words):
    stream = _make_stream_for_unit_test()
    stream.start_time_offset = 8.5
    stream._process_stream_event(_turn_message(end_of_turn=True, transcript="hello", words=words))

    endpoints = [e for e in _drain_events(stream) if e.type == SpeechEventType.END_OF_SPEECH]
    assert len(endpoints) == 1
    assert endpoints[0].alternatives == []


async def test_end_of_turn_confidence_surfaced_on_interim_metadata():
    """A held-turn partial carries its end_of_turn_confidence on interim metadata."""
    stream = _make_stream_for_unit_test()
    stream._process_stream_event(_turn_message(end_of_turn_confidence=0.55))

    interim = [e for e in _drain_events(stream) if e.type == SpeechEventType.INTERIM_TRANSCRIPT]
    assert interim
    assert interim[0].alternatives[0].metadata == {"end_of_turn_confidence": 0.55}


async def test_end_of_turn_confidence_surfaced_on_final_metadata():
    """The final transcript carries end_of_turn_confidence (1.0) on its metadata."""
    stream = _make_stream_for_unit_test()
    stream._process_stream_event(
        _turn_message(end_of_turn=True, transcript="hello", end_of_turn_confidence=1.0)
    )

    final = [e for e in _drain_events(stream) if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert final
    assert final[0].alternatives[0].metadata == {"end_of_turn_confidence": 1.0}


async def test_end_of_turn_confidence_zero_is_surfaced():
    """0.0 on an early partial is a real value (turn just started), not 'absent',
    so it must still surface — mirrors the value seen before the ramp climbs."""
    stream = _make_stream_for_unit_test()
    stream._process_stream_event(_turn_message(end_of_turn_confidence=0.0))

    interim = [e for e in _drain_events(stream) if e.type == SpeechEventType.INTERIM_TRANSCRIPT]
    assert interim
    assert interim[0].alternatives[0].metadata == {"end_of_turn_confidence": 0.0}


async def test_end_of_turn_confidence_absent_leaves_metadata_none():
    """A model/message that doesn't include end_of_turn_confidence leaves metadata
    unset, so existing consumers are unaffected."""
    stream = _make_stream_for_unit_test()
    stream._process_stream_event(_turn_message())  # no end_of_turn_confidence key

    interim = [e for e in _drain_events(stream) if e.type == SpeechEventType.INTERIM_TRANSCRIPT]
    assert interim
    assert interim[0].alternatives[0].metadata is None


# ---------------------------------------------------------------------------
# language_confidence surfaced on SpeechData.metadata
#
# When `language_detection` is enabled (the plugin's default for U3 Pro and
# multilingual models) Turn messages carry `language_code` alongside a
# `language_confidence` between 0 and 1 scoring it. Both are populated only when
# an utterance is complete or the turn is final, so a plain interim carries
# neither. The plugin passes the score through on SpeechData.metadata untouched.
# ---------------------------------------------------------------------------


async def test_language_confidence_surfaced_on_final_metadata():
    """A final turn carries the detected language's confidence on its metadata."""
    stream = _make_stream_for_unit_test()
    stream._process_stream_event(
        _turn_message(end_of_turn=True, transcript="hola", language_confidence=0.92)
    )

    final = [e for e in _drain_events(stream) if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert final
    assert final[0].alternatives[0].metadata == {"language_confidence": 0.92}


async def test_language_confidence_surfaced_on_preflight_metadata():
    """An utterance-carrying turn surfaces the confidence on its preflight event."""
    stream = _make_stream_for_unit_test()
    stream._process_stream_event(_turn_message(utterance="hola", language_confidence=0.81))

    preflight = [e for e in _drain_events(stream) if e.type == SpeechEventType.PREFLIGHT_TRANSCRIPT]
    assert preflight
    assert preflight[0].alternatives[0].metadata == {"language_confidence": 0.81}


async def test_language_confidence_absent_on_plain_interim():
    """The server omits language_confidence on a plain partial, so metadata stays
    unset rather than carrying a fabricated score."""
    stream = _make_stream_for_unit_test()
    stream._process_stream_event(_turn_message())  # no language_confidence key

    interim = [e for e in _drain_events(stream) if e.type == SpeechEventType.INTERIM_TRANSCRIPT]
    assert interim
    assert interim[0].alternatives[0].metadata is None


async def test_language_confidence_zero_is_surfaced():
    """0 is the bottom of the documented 0-to-1 range, so it is a real score
    rather than an absent one and must not be dropped as falsy -- a truthiness
    check here would silently discard the least confident detections."""
    stream = _make_stream_for_unit_test()
    stream._process_stream_event(
        _turn_message(end_of_turn=True, transcript="hello", language_confidence=0.0)
    )

    final = [e for e in _drain_events(stream) if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert final
    assert final[0].alternatives[0].metadata == {"language_confidence": 0.0}


async def test_language_confidence_coexists_with_end_of_turn_confidence():
    """Both scores ride the same metadata dict when the turn carries both."""
    stream = _make_stream_for_unit_test()
    stream._process_stream_event(
        _turn_message(
            end_of_turn=True,
            transcript="hola",
            end_of_turn_confidence=1.0,
            language_confidence=0.92,
        )
    )

    final = [e for e in _drain_events(stream) if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert final
    assert final[0].alternatives[0].metadata == {
        "end_of_turn_confidence": 1.0,
        "language_confidence": 0.92,
    }


# ---------------------------------------------------------------------------
# mode="manual"
#
# Manual mode turns off AssemblyAI's turn detection so LiveKit ends every turn.
# The STT advertises manual_flush, and a flush sends the buffered audio and
# then a ForceEndpoint, which AssemblyAI answers with exactly one final (empty
# if nothing was said). Only assemblyai-stt-3-7-realtime-agent supports it; the
# server closes any other model's connection with code 3006.
# ---------------------------------------------------------------------------

_MANUAL_MODEL = "assemblyai-stt-3-7-realtime-agent"
_FORCE_ENDPOINT = {"type": "ForceEndpoint"}


async def test_mode_manual_accepted_on_stt_3_7_realtime_agent():
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model=_MANUAL_MODEL, mode="manual")
    assert stt._opts.mode == "manual"
    assert stt.capabilities.manual_flush is True


async def test_mode_manual_accepted_with_deprecated_u3_pro_alias():
    """'u3-pro' is rewritten to the 3.7 agent model, which supports manual mode."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", model="u3-pro", mode="manual")
    assert stt._opts.speech_model == _MANUAL_MODEL
    assert stt.capabilities.manual_flush is True


@pytest.mark.parametrize(
    "model", ["u3-rt-pro", "u3-rt-pro-beta-1", "universal-3-5-pro", "universal-3-6-pro"]
)
async def test_mode_manual_rejected_on_other_u3_pro_models(model):
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="manual"):
        STT(api_key="test-key", model=model, mode="manual")


async def test_mode_manual_rejected_on_universal_streaming():
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="mode"):
        STT(api_key="test-key", model="universal-streaming-english", mode="manual")


async def test_mode_manual_rejects_speaker_labels():
    """With speaker labels on, the server uses its speaker-label turn defaults
    instead of manual mode and would end turns LiveKit hasn't ended."""
    from livekit.plugins.assemblyai import STT

    with pytest.raises(ValueError, match="speaker_labels"):
        STT(api_key="test-key", mode="manual", speaker_labels=True)


async def test_speaker_labels_still_allowed_outside_manual_mode():
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", mode="balanced", speaker_labels=True)
    assert stt._opts.speaker_labels is True


@pytest.mark.parametrize("mode", [NOT_GIVEN, "min_latency", "balanced", "max_accuracy"])
async def test_manual_flush_off_outside_manual_mode(mode):
    """The framework only flushes when the flush ends the turn on AssemblyAI's side."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", mode=mode)
    assert stt.capabilities.manual_flush is False


async def _manual_connect_query(**kwargs):
    from urllib.parse import parse_qs, urlparse

    from livekit.plugins.assemblyai import STT

    captured: dict = {}

    async def _fake_ws_connect(url, **_):
        captured["url"] = url
        return MagicMock()

    stt = STT(api_key="test-key", model=_MANUAL_MODEL, mode="manual", **kwargs)
    stream = _make_stream_for_unit_test(stt)
    stream._session.ws_connect = _fake_ws_connect
    await stream._connect_ws()
    return parse_qs(urlparse(captured["url"]).query)


async def test_mode_manual_leaves_turn_silence_to_the_server():
    """No 100 ms defaults: max_turn_silence is manual mode's fallback turn end
    (10000 ms by default), and 100 ms would end turns on every short pause."""
    query = await _manual_connect_query()
    assert query["mode"] == ["manual"]
    assert "min_turn_silence" not in query
    assert "max_turn_silence" not in query


async def test_mode_manual_does_not_copy_min_turn_silence_into_max():
    query = await _manual_connect_query(min_turn_silence=400)
    assert query["min_turn_silence"] == ["400"]
    assert "max_turn_silence" not in query


async def test_mode_manual_sends_explicit_max_turn_silence():
    query = await _manual_connect_query(max_turn_silence=5000)
    assert query["max_turn_silence"] == ["5000"]


async def test_empty_final_still_emits_final_transcript():
    """A ForceEndpoint with nothing to end gets an empty final. It must still reach
    the framework as a FINAL_TRANSCRIPT, which releases a commit waiting on it."""
    stream = _make_stream_for_unit_test()
    stream._process_stream_event(_turn_message(end_of_turn=True, transcript="", words=[]))

    finals = [e for e in _drain_events(stream) if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert len(finals) == 1
    assert finals[0].alternatives[0].text == ""


class _FakeWS:
    """Records what the stream sends. receive() parks so recv_task stays alive."""

    def __init__(self) -> None:
        self.sent: list[bytes | dict] = []
        self._never = asyncio.Event()

    async def send_bytes(self, data: bytes) -> None:
        self.sent.append(data)

    async def send_str(self, data: str) -> None:
        self.sent.append(json.loads(data))

    async def receive(self):
        await self._never.wait()

    async def close(self) -> None:
        pass


def _live_stream(ws: _FakeWS, **kwargs):
    """A real SpeechStream running its real _run loop against a fake socket."""
    from livekit.plugins.assemblyai import STT

    stt = STT(api_key="test-key", http_session=MagicMock(), **kwargs)
    stream = stt.stream()

    async def _fake_connect():
        return ws

    # patched before the _run task gets its first tick, so no real socket is opened
    stream._connect_ws = _fake_connect
    return stream


def _frame(ms: int, sample: bytes = b"\x01\x00"):
    from livekit import rtc

    samples = 16000 * ms // 1000
    return rtc.AudioFrame(
        data=sample * samples, sample_rate=16000, num_channels=1, samples_per_channel=samples
    )


def _ms(chunk: bytes) -> int:
    return len(chunk) // 32  # 16-bit samples at 16 kHz


async def _wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for the stream to send"
        await asyncio.sleep(0.01)


async def test_manual_flush_sends_force_endpoint_after_the_buffered_audio():
    """The tail of the turn reaches AssemblyAI before the ForceEndpoint, so the
    final covers all of it."""
    ws = _FakeWS()
    stream = _live_stream(ws, mode="manual")
    try:
        stream.push_frame(_frame(130))  # two full 50 ms chunks and a 30 ms tail
        stream.flush()
        await _wait_until(lambda: len(ws.sent) == 4)

        assert [_ms(msg) for msg in ws.sent[:3]] == [50, 50, 30]
        assert ws.sent[3] == _FORCE_ENDPOINT
    finally:
        await stream.aclose()


async def test_manual_flush_sends_force_endpoint_when_no_audio_is_left():
    """A flush on a whole number of chunks has no tail to send, and must still end
    the turn: the caller is waiting on its final."""
    ws = _FakeWS()
    stream = _live_stream(ws, mode="manual")
    try:
        stream.push_frame(_frame(100))
        await _wait_until(lambda: len(ws.sent) == 2)

        stream.flush()
        await _wait_until(lambda: len(ws.sent) == 3)
        assert ws.sent[2] == _FORCE_ENDPOINT
    finally:
        await stream.aclose()


async def test_flush_holds_a_tail_under_20ms_for_the_next_chunk():
    """AssemblyAI rejects audio chunks under 20 ms (close code 3007), and a turn
    flush can leave a shorter tail. It goes out at the start of the next chunk:
    padding it would insert audio and shift every later word timestamp."""
    ws = _FakeWS()
    stream = _live_stream(ws, mode="manual")
    try:
        stream.push_frame(_frame(10, b"\x01\x00"))
        stream.flush()
        await _wait_until(lambda: ws.sent == [_FORCE_ENDPOINT])

        stream.push_frame(_frame(40, b"\x02\x00"))
        await _wait_until(lambda: len(ws.sent) == 2)

        # one full chunk: the held 10 ms, then the next 40 ms, with nothing inserted
        assert ws.sent[1] == b"\x01\x00" * 160 + b"\x02\x00" * 640
    finally:
        await stream.aclose()


async def test_end_input_pads_a_tail_under_20ms():
    """No audio follows the last tail, so it's padded with silence instead."""
    ws = _FakeWS()
    stream = _live_stream(ws, mode="manual")
    try:
        stream.push_frame(_frame(10))
        stream.end_input()
        await _wait_until(lambda: {"type": "Terminate"} in ws.sent)

        (audio,) = [msg for msg in ws.sent if isinstance(msg, bytes)]
        assert audio == b"\x01\x00" * 160 + b"\x00" * 320  # 10 ms, padded to 20 ms
    finally:
        await stream.aclose()


async def test_flush_outside_manual_mode_does_not_end_the_turn():
    ws = _FakeWS()
    stream = _live_stream(ws, mode="balanced")
    try:
        stream.push_frame(_frame(130))
        stream.flush()
        stream.push_frame(_frame(50))
        await _wait_until(lambda: len(ws.sent) == 4)

        assert all(isinstance(msg, bytes) for msg in ws.sent)
    finally:
        await stream.aclose()


async def test_manual_end_input_terminates_without_force_endpoint():
    """Terminate finalizes the open turn, so ending input sends no ForceEndpoint."""
    ws = _FakeWS()
    stream = _live_stream(ws, mode="manual")
    try:
        stream.push_frame(_frame(130))
        stream.end_input()
        await _wait_until(lambda: {"type": "Terminate"} in ws.sent)

        assert _FORCE_ENDPOINT not in ws.sent
        assert [_ms(msg) for msg in ws.sent if isinstance(msg, bytes)] == [50, 50, 30]
    finally:
        await stream.aclose()


@pytest.mark.usefixtures("job_process")
async def test_unexpected_close_reports_session_and_close_code(monkeypatch, caplog):
    from livekit.agents import APIStatusError
    from tests.stt_harness.discovery import provider_by_name
    from tests.stt_harness.drivers import make_audio_segments, open_stream, push_audio

    config = provider_by_name("assemblyai")
    async with open_stream(config, monkeypatch) as (stream, collector, server, _, _):
        push_audio(stream, config, make_audio_segments(config)[0])
        await asyncio.wait_for(server.wait_for_audio(1), 1)
        with caplog.at_level("WARNING", logger="livekit.plugins.assemblyai"):
            # an application close code, such as an expired session
            await server.connections[0].ws.close(code=4008, message=b"session expired")
            with pytest.raises(APIStatusError) as exc_info:
                await asyncio.wait_for(collector, 1)

    assert exc_info.value.status_code == 4008
    assert "session expired" in str(exc_info.value.body)
    assert "session=test-session code=4008" in caplog.text


@pytest.mark.usefixtures("job_process")
async def test_standard_close_code_keeps_retry_policy(monkeypatch):
    from livekit.agents.utils.aio.websocket import WebSocketCloseError
    from tests.stt_harness.discovery import provider_by_name
    from tests.stt_harness.drivers import make_audio_segments, open_stream, push_audio

    config = provider_by_name("assemblyai")
    async with open_stream(config, monkeypatch) as (stream, collector, server, _, _):
        push_audio(stream, config, make_audio_segments(config)[0])
        await asyncio.wait_for(server.wait_for_audio(1), 1)
        # the WebSocket monitor raises for standard close codes
        await server.connections[0].ws.close(code=1011, message=b"internal error")
        with pytest.raises(WebSocketCloseError) as exc_info:
            await asyncio.wait_for(collector, 1)

    assert exc_info.value.close_code == 1011
    assert exc_info.value.body == "internal error"
    assert exc_info.value.retryable
