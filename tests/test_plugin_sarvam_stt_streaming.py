from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from livekit.agents import APIStatusError
from livekit.agents.utils.aio.websocket import WebSocketCloseError
from livekit.plugins import sarvam
from livekit.plugins.sarvam import _utils, stt_streaming, tts

from .fake_sarvam_ws import SarvamServer, sarvam_server, until
from .fake_stt import attach_provider_audio_channels

pytestmark = pytest.mark.plugin("sarvam")


class _FakeEventChannel:
    def __init__(self) -> None:
        self.events = []

    def send_nowait(self, event: object) -> None:
        self.events.append(event)


def _make_stream(
    *,
    endpointing: str = "vad",
) -> stt_streaming.RealtimeSpeechStream:
    stream = object.__new__(stt_streaming.RealtimeSpeechStream)
    stream._num_retries = 0
    stream._on_provider_progress = None
    stream._request_id = ""
    stream._session_id = ""
    stream._session_ended = False
    stream._drain_started = asyncio.Event()
    stream._utterance_idx = None
    stream._utterance_in_progress = False
    stream._finals_due = []
    stream._active_endpointing = endpointing
    stream._pending_endpointing = None
    stream._endpointing_update_acknowledged = False
    stream._pending_config_update = None
    stream._total_reported_audio_duration = 0.0
    stream._local_audio_duration = 0.0
    stream._server_audio_duration_reported = False
    stream._conn_options = stt_streaming.DEFAULT_API_CONNECT_OPTIONS
    stream._opts = stt_streaming.RealtimeSTTOptions(
        language="hi-IN",
        api_key="sk_test",
        endpointing=endpointing,
    )
    stream._logger = stt_streaming.logger.getChild("RealtimeSpeechStream")
    stream._build_log_context = stt_streaming.RealtimeSpeechStream._build_log_context.__get__(
        stream, stt_streaming.RealtimeSpeechStream
    )
    stream._pending_final_data = None
    stream._utterance_start_audio_pos = 0.0
    stream._utterance_speech_end_audio_pos = None
    stream._utterance_speech_end_wall = None
    attach_provider_audio_channels(stream)
    stream._final_received_for_utterance = False
    stream._eos_emitted_for_utterance = False
    stream._manual_speech_started = False
    stream._flush_observed = False
    stream._stream_started_at = stt_streaming.time.time()
    stream._audio_position = 0.0
    stream._keepalive_silence = []
    stream._last_audio_sent_at = stt_streaming.time.monotonic()
    stream._unsent = stt_streaming.deque()
    stream._connected_at = 0.0
    stream._session_limit_error = None
    stream._audio_duration_collector = stt_streaming.PeriodicCollector(
        callback=stt_streaming.RealtimeSpeechStream._on_audio_duration_report.__get__(
            stream, stt_streaming.RealtimeSpeechStream
        ),
        duration=5.0,
    )
    return stream


@pytest.mark.parametrize("event", ["vad.speech_start", "vad.speech_end"])
async def test_provider_turn_events_reset_retries_without_a_transcript(event: str) -> None:
    stream = _make_stream()
    stream._num_retries = 2
    await stream._handle_message({"event": event})
    assert stream._num_retries == 0


@pytest.mark.parametrize("event", ["session.begin", "config.updated", "pong", "unknown"])
async def test_provider_control_events_do_not_reset_retries(event: str) -> None:
    stream = _make_stream()
    stream._num_retries = 2
    await stream._handle_message({"event": event})
    assert stream._num_retries == 2


async def _flush_pending_config_update(
    stream: stt_streaming.RealtimeSpeechStream,
) -> list[dict[str, object]]:
    """Send the queued config update the way the audio pump does."""
    sent: list[dict[str, object]] = []
    ws = SimpleNamespace(
        closed=False,
        send_str=lambda payload: asyncio.sleep(0, result=sent.append(json.loads(payload))),
    )
    await stream._send_pending_config_update(ws)
    return sent


def _parse_ws_url(url: str) -> dict[str, str]:
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    return {key: value[0] for key, value in qs.items()}


def test_realtime_stt_exports_and_legacy_aliases() -> None:
    assert sarvam.STTRealtime is stt_streaming.STTRealtime
    assert sarvam.RealtimeSpeechStream is stt_streaming.RealtimeSpeechStream
    assert sarvam.STTStreaming is sarvam.STTRealtime
    assert sarvam.StreamingSpeechStream is sarvam.RealtimeSpeechStream
    assert "STTStreaming" in sarvam.__all__
    assert "StreamingSpeechStream" in sarvam.__all__
    assert stt_streaming.StreamingSTTOptions is stt_streaming.RealtimeSTTOptions


def test_streaming_disables_connection_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class _CapturedStream:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(
        stt_streaming,
        "RealtimeSpeechStream",
        _CapturedStream,
    )
    stt = stt_streaming.STTRealtime(
        api_key="sk_test",
        http_session=object(),  # type: ignore[arg-type]
    )
    conn_options = stt_streaming.APIConnectOptions(
        max_retry=3,
        retry_interval=1.5,
        timeout=12.0,
    )

    stt.stream(conn_options=conn_options)

    stream_conn_options = captured["conn_options"]
    assert isinstance(
        stream_conn_options,
        stt_streaming.APIConnectOptions,
    )
    assert stream_conn_options.max_retry == 0
    assert stream_conn_options.retry_interval == 1.5
    assert stream_conn_options.timeout == 12.0


def test_streaming_selects_saaras_v4(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class _CapturedStream:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(stt_streaming, "RealtimeSpeechStream", _CapturedStream)
    stt = stt_streaming.STTRealtime(
        api_key="sk_test",
        model="saaras:v4",
        http_session=object(),  # type: ignore[arg-type]
    )
    stt.update_options(language="hi-IN")
    stt.stream()

    assert stt.model == "saaras:v4"
    opts = captured["opts"]
    assert isinstance(opts, stt_streaming.RealtimeSTTOptions)
    assert opts.model == "saaras:v4"
    params = _parse_ws_url(
        stt_streaming._build_realtime_ws_url(stt_streaming.SARVAM_STT_REALTIME_URL, opts)
    )
    assert params["model"] == "saaras:v4"


def test_streaming_defaults_to_v3_realtime_and_rejects_unknown_models() -> None:
    assert stt_streaming.STTRealtime(api_key="sk_test").model == "saaras:v3-realtime"
    with pytest.raises(ValueError, match="model must be one of"):
        stt_streaming.STTRealtime(api_key="sk_test", model="saaras:v3")


def test_realtime_ws_url_includes_core_and_vad_params() -> None:
    opts = stt_streaming.RealtimeSTTOptions(
        language="hi-IN",
        api_key="sk_test",
        stream_type="fast",
        endpointing="vad",
        sample_rate=16000,
        vad_sot_threshold=0.4,
        vad_min_speech_ms=300,
        vad_min_silence_ms=800,
    )

    url = stt_streaming._build_realtime_ws_url(stt_streaming.SARVAM_STT_REALTIME_URL, opts)

    assert url.startswith(stt_streaming.SARVAM_STT_REALTIME_URL)
    assert _parse_ws_url(url) == {
        "language_code": "hi-IN",
        "stream_type": "fast",
        "endpointing": "vad",
        "encoding": "linear16",
        "sample_rate": "16000",
        "model": "saaras:v3-realtime",
        "mode": "transcribe",
        "return_timestamps": "false",
        "threshold": "0.4",
        "min_speech_duration_ms": "300",
        "silence_duration_ms": "800",
    }


def test_realtime_ws_url_omits_vad_params_for_manual_endpointing() -> None:
    opts = stt_streaming.RealtimeSTTOptions(
        language="en-IN",
        api_key="sk_test",
        endpointing="manual",
        vad_sot_threshold=0.4,
        vad_min_speech_ms=300,
    )

    url = stt_streaming._build_realtime_ws_url(stt_streaming.SARVAM_STT_REALTIME_URL, opts)

    params = _parse_ws_url(url)
    assert params["endpointing"] == "manual"
    assert "threshold" not in params
    assert "min_speech_duration_ms" not in params


def test_realtime_ws_url_includes_prompt_and_timestamp_controls() -> None:
    opts = stt_streaming.RealtimeSTTOptions(
        language="en-IN",
        api_key="sk_test",
        prompt="LiveKit terminology",
        return_timestamps=True,
    )

    params = _parse_ws_url(
        stt_streaming._build_realtime_ws_url(stt_streaming.SARVAM_STT_REALTIME_URL, opts)
    )

    assert params["prompt"] == "LiveKit terminology"
    assert params["return_timestamps"] == "true"


def test_realtime_ws_url_includes_connection_only_vad_controls() -> None:
    opts = stt_streaming.RealtimeSTTOptions(
        language="auto",
        api_key="sk_test",
        vad_prefix_padding_ms=320,
    )

    params = _parse_ws_url(
        stt_streaming._build_realtime_ws_url(stt_streaming.SARVAM_STT_REALTIME_URL, opts)
    )

    assert params["prefix_padding_ms"] == "320"


def test_realtime_ws_url_omits_prefix_padding_for_manual_endpointing() -> None:
    opts = stt_streaming.RealtimeSTTOptions(
        language="en-IN",
        api_key="sk_test",
        endpointing="manual",
        vad_prefix_padding_ms=320,
    )

    params = _parse_ws_url(
        stt_streaming._build_realtime_ws_url(stt_streaming.SARVAM_STT_REALTIME_URL, opts)
    )

    assert "prefix_padding_ms" not in params


def test_streaming_options_validate_realtime_contract() -> None:
    with pytest.raises(ValueError, match="sample_rate must be one of"):
        stt_streaming.RealtimeSTTOptions(language="hi-IN", api_key="sk_test", sample_rate=44100)

    with pytest.raises(ValueError, match="language od-IN is not supported"):
        stt_streaming.RealtimeSTTOptions(language="od-IN", api_key="sk_test")

    with pytest.raises(ValueError, match="vad_prefix_padding_ms"):
        stt_streaming.RealtimeSTTOptions(
            language="hi-IN",
            api_key="sk_test",
            vad_prefix_padding_ms=-1,
        )

    with pytest.raises(ValueError, match="mode must be one of"):
        stt_streaming.RealtimeSTTOptions(
            language="hi-IN",
            api_key="sk_test",
            mode="indic-en",
        )


def test_streaming_options_reject_server_tuned_vad_smoothing() -> None:
    with pytest.raises(TypeError, match="vad_smoothing_alpha"):
        stt_streaming.RealtimeSTTOptions(
            language="hi-IN",
            api_key="sk_test",
            vad_smoothing_alpha=0.5,
        )


@pytest.mark.parametrize("encoding", ["linear16", "linear32", "mulaw", "alaw"])
def test_streaming_options_accept_all_contract_encodings(encoding: str) -> None:
    opts = stt_streaming.RealtimeSTTOptions(
        language="hi-IN",
        api_key="sk_test",
        encoding=encoding,
    )

    assert opts.encoding == encoding


@pytest.mark.parametrize("encoding", ["mulaw", "alaw"])
def test_realtime_pcm_telephony_encoders_round_trip(encoding: str) -> None:
    pcm = np.array([-30000, -1000, 0, 1000, 30000], dtype="<i2").tobytes()

    encoded = stt_streaming._encode_pcm_for_wire(encoding, pcm)
    decoded = np.frombuffer(tts._decode_telephony(encoding, encoded), dtype="<i2")

    assert len(encoded) == 5
    assert np.max(np.abs(decoded.astype(np.int32) - np.frombuffer(pcm, dtype="<i2"))) < 1500


def test_realtime_pcm_linear32_encoder_preserves_full_scale() -> None:
    pcm = np.array([-32768, -1, 0, 1, 32767], dtype="<i2").tobytes()

    encoded = stt_streaming._encode_pcm_for_wire("linear32", pcm)

    assert np.frombuffer(encoded, dtype="<i4").tolist() == [
        -2147483648,
        -65536,
        0,
        65536,
        2147418112,
    ]


@pytest.mark.asyncio
async def test_session_begin_records_resolved_config() -> None:
    stream = _make_stream()
    resolved_config = {
        "encoding": "mulaw",
        "sample_rate": 8000,
        "prefix_padding_ms": 320,
    }

    await stream._handle_message(
        {
            "event": "session.begin",
            "request_id": "req_123",
            "config": resolved_config,
        }
    )
    resolved_config["sample_rate"] = 16000

    assert stream.resolved_config == {
        "encoding": "mulaw",
        "sample_rate": 8000,
        "prefix_padding_ms": 320,
    }


@pytest.mark.parametrize("endpointing", ["vad", "manual"])
def test_auto_language_is_valid_for_all_contract_endpointing_modes(endpointing: str) -> None:
    opts = stt_streaming.RealtimeSTTOptions(
        language="auto",
        api_key="sk_test",
        stream_type="fast",
        endpointing=endpointing,
    )

    params = _parse_ws_url(
        stt_streaming._build_realtime_ws_url(stt_streaming.SARVAM_STT_REALTIME_URL, opts)
    )

    assert params["language_code"] == "auto"
    assert params["endpointing"] == endpointing


def test_simulated_streaming_allows_auto_language_and_mode() -> None:
    opts = stt_streaming.RealtimeSTTOptions(
        language="auto",
        api_key="sk_test",
        stream_type="simulated",
        mode="translate",
    )

    params = _parse_ws_url(
        stt_streaming._build_realtime_ws_url(stt_streaming.SARVAM_STT_REALTIME_URL, opts)
    )

    assert params["language_code"] == "auto"
    assert params["stream_type"] == "simulated"
    assert params["mode"] == "translate"


def test_streaming_option_update_uses_in_band_contract_config_message() -> None:
    stream = _make_stream()
    stream._ws = None

    stream.update_options(
        language="en-IN",
        stream_type="fast",
        mode="translate",
        endpointing="vad",
        prompt="LiveKit",
        vad_sot_threshold=0.6,
    )

    assert stream._pending_config_update == {
        "event": "config.update",
        "language_code": "en-IN",
        "stream_type": "fast",
        "mode": "translate",
        "prompt": "LiveKit",
        "threshold": 0.6,
    }


def test_active_stream_keeps_connection_only_options_on_update(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stream = _make_stream()
    stream._pending_config_update = None

    with caplog.at_level(logging.WARNING, logger=stt_streaming.logger.name):
        stream.update_options(
            sample_rate=8000,
            return_timestamps=True,
            prompt="LiveKit",
        )

    assert stream._opts.sample_rate == 16000
    assert stream._opts.return_timestamps is False
    assert stream._pending_config_update == {
        "event": "config.update",
        "prompt": "LiveKit",
    }
    assert "only apply to new streams" in caplog.text


def test_streaming_option_updates_merge_before_the_next_audio_frame() -> None:
    stream = _make_stream()
    stream._pending_config_update = None
    stream.update_options(prompt="LiveKit")
    stream.update_options(prompt="LiveKit", mode="translate")

    assert stream._pending_config_update == {
        "event": "config.update",
        "prompt": "LiveKit",
        "mode": "translate",
    }


def test_streaming_option_update_clears_prompt_with_empty_string() -> None:
    previous = stt_streaming.RealtimeSTTOptions(
        language="hi-IN",
        api_key="sk_test",
        prompt="LiveKit",
    )
    current = stt_streaming.RealtimeSTTOptions(
        language="hi-IN",
        api_key="sk_test",
        prompt=None,
    )

    assert stt_streaming.RealtimeSpeechStream._config_update_payload(previous, current) == {
        "event": "config.update",
        "prompt": "",
    }


@pytest.mark.asyncio
async def test_instance_update_preserves_per_stream_language_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unrelated instance-level update must not clobber a per-stream override.

    ``stream(language=...)`` is a per-stream override, so pushing the instance
    defaults wholesale would silently reset it and queue a server-side language
    change the caller never asked for.
    """

    async def _idle_run(self: object) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(stt_streaming.RealtimeSpeechStream, "_run", _idle_run)

    stt_impl = stt_streaming.STTRealtime(
        api_key="sk_test",
        language="hi-IN",
        http_session=object(),  # type: ignore[arg-type]
    )
    stream = stt_impl.stream(language="ta-IN")

    stt_impl.update_options(prompt="LiveKit")

    assert stream._opts.language == "ta-IN"
    assert stt_impl._opts.language == "hi-IN"
    assert stream._pending_config_update == {
        "event": "config.update",
        "prompt": "LiveKit",
    }

    await stream.aclose()
    await stt_impl.aclose()


def test_update_options_switches_model_for_new_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[stt_streaming.RealtimeSTTOptions] = []

    class _CapturedStream:
        def __init__(self, **kwargs: object) -> None:
            opts = kwargs["opts"]
            assert isinstance(opts, stt_streaming.RealtimeSTTOptions)
            captured.append(opts)

        def update_options(self, **kwargs: object) -> None:
            assert "model" not in kwargs  # open streams keep their connection's model

    monkeypatch.setattr(stt_streaming, "RealtimeSpeechStream", _CapturedStream)
    stt = stt_streaming.STTRealtime(api_key="sk_test", http_session=object())  # type: ignore[arg-type]
    stt.stream()

    stt.update_options(model="saaras:v4")
    stt.stream()

    assert stt.model == "saaras:v4"
    assert [opts.model for opts in captured] == ["saaras:v3-realtime", "saaras:v4"]
    with pytest.raises(ValueError, match="model must be one of"):
        stt.update_options(model="saaras:v3")
    assert stt.model == "saaras:v4"


def test_stream_update_options_without_arguments_is_a_no_op() -> None:
    stream = _make_stream()
    stream._pending_config_update = None

    stream.update_options()

    assert stream._pending_config_update is None
    assert stream._opts.language == "hi-IN"


@pytest.mark.asyncio
async def test_active_stream_defers_endpointing_until_config_acknowledgement() -> None:
    stream = _make_stream()
    stream._active_endpointing = "vad"
    stream._utterance_in_progress = True
    stream._pending_endpointing = None
    stream._endpointing_update_acknowledged = False
    stream._pending_config_update = None
    stream.update_options(endpointing="manual")

    assert stream._active_endpointing == "vad"
    assert stream._pending_endpointing == "manual"

    assert await _flush_pending_config_update(stream) == [
        {"event": "config.update", "endpointing": "manual"}
    ]
    stream._handle_config_updated({"applied": ["endpointing=manual"]})
    assert stream._active_endpointing == "vad"

    stream._utterance_in_progress = False
    stream._apply_pending_endpointing()
    assert stream._active_endpointing == "manual"


@pytest.mark.asyncio
async def test_endpointing_ignores_ack_for_an_update_not_yet_sent() -> None:
    """An earlier update's acknowledgement must not promote a still-queued switch.

    The payload is only flushed on the next audio frame, so a ``config.updated`` for a
    previous change can arrive first. Promoting on it would put the client in manual
    mode, sending client-delimited boundaries, while the server is still in ``vad``.
    """
    stream = _make_stream()
    # An earlier prompt update that has already been sent and is awaiting its ack.
    stream.update_options(prompt="LiveKit")
    await _flush_pending_config_update(stream)
    # The endpointing switch is queued but not yet on the wire.
    stream.update_options(endpointing="manual")
    assert stream._pending_config_update == {
        "event": "config.update",
        "endpointing": "manual",
    }

    await stream._handle_message({"event": "config.updated", "applied": ["prompt=LiveKit"]})

    assert stream._active_endpointing == "vad"
    assert stream._pending_endpointing == "manual"
    assert stream._endpointing_update_acknowledged is False

    # Once it is actually sent and acknowledged, the switch promotes.
    await _flush_pending_config_update(stream)
    await stream._handle_message({"event": "config.updated", "applied": ["endpointing=manual"]})
    assert stream._active_endpointing == "manual"


@pytest.mark.asyncio
async def test_endpointing_ignores_ack_that_does_not_list_endpointing() -> None:
    """Acks are per message, so a later unrelated ack can arrive after ours is sent."""
    stream = _make_stream()
    stream.update_options(endpointing="manual")
    await _flush_pending_config_update(stream)

    await stream._handle_message({"event": "config.updated", "applied": ["mode=translate"]})

    assert stream._active_endpointing == "vad"
    assert stream._pending_endpointing == "manual"

    # A multi-key ack that does include endpointing is accepted.
    await stream._handle_message(
        {"event": "config.updated", "applied": ["mode=translate", "endpointing=manual"]}
    )
    assert stream._active_endpointing == "manual"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "applied",
    [None, "endpointing=manual", [42]],
    ids=["missing", "not_a_list", "non_string_entries"],
)
async def test_endpointing_falls_back_when_applied_list_is_unusable(
    applied: object,
) -> None:
    """An unexpected `applied` shape must not stall the switch forever."""
    stream = _make_stream()
    stream.update_options(endpointing="manual")
    await _flush_pending_config_update(stream)

    payload: dict[str, object] = {"event": "config.updated"}
    if applied is not None:
        payload["applied"] = applied
    await stream._handle_message(payload)

    assert stream._active_endpointing == "manual"


@pytest.mark.asyncio
async def test_deferred_endpointing_ack_is_accepted() -> None:
    """The server suffixes the entry when it defers to the next utterance boundary."""
    stream = _make_stream()
    stream.update_options(endpointing="manual")
    await _flush_pending_config_update(stream)

    await stream._handle_message(
        {
            "event": "config.updated",
            "applied": ["endpointing=manual (pending: applies next boundary)"],
        }
    )

    assert stream._active_endpointing == "manual"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "final_payload",
    [
        None,
        {"event": "transcript.final", "utterance_idx": 0, "text": ""},
        {"event": "transcript.final", "utterance_idx": 0, "text": "   "},
    ],
    ids=["no_final", "empty_final", "whitespace_final"],
)
async def test_speech_end_promotes_pending_endpointing_without_a_valid_final(
    final_payload: dict[str, object] | None,
) -> None:
    """A turn with no usable final must still count as an utterance boundary.

    Otherwise `_utterance_in_progress` stays set, `_apply_pending_endpointing` refuses
    to promote, and the stream is stranded in ``vad`` while the server has already
    acknowledged the switch to ``manual`` and stopped sending ``vad.*`` events.
    """
    stream = _make_stream()
    stream.update_options(endpointing="manual")
    await stream._handle_message({"event": "vad.speech_start", "utterance_idx": 0})
    await _flush_pending_config_update(stream)
    await stream._handle_message({"event": "config.updated", "applied": ["endpointing=manual"]})

    assert stream._utterance_in_progress is True
    assert stream._active_endpointing == "vad"

    if final_payload is not None:
        await stream._handle_message(final_payload)
    await stream._handle_message({"event": "vad.speech_end", "utterance_idx": 0})

    assert stream._utterance_in_progress is False
    assert stream._active_endpointing == "manual"
    assert stream._pending_endpointing is None


@pytest.mark.asyncio
@pytest.mark.parametrize("endpointing", ["vad", "manual"])
@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
async def test_blank_final_transcript_is_not_emitted(endpointing: str, text: str) -> None:
    """A blank final has no words, so committing it would trigger a reply on nothing."""
    stream = _make_stream(endpointing=endpointing)
    stream._audio_position = 1.0

    await stream._handle_message({"event": "transcript.final", "utterance_idx": 0, "text": text})

    finals = [
        event
        for event in stream._event_ch.events
        if event.type == stt_streaming.stt.SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == []
    assert stream._pending_final_data is None


@pytest.mark.asyncio
async def test_repeated_speech_end_still_completes_the_utterance() -> None:
    stream = _make_stream()
    stream.update_options(endpointing="manual")
    await stream._handle_message({"event": "vad.speech_start", "utterance_idx": 0})
    await _flush_pending_config_update(stream)
    await stream._handle_message({"event": "config.updated", "applied": ["endpointing=manual"]})
    await stream._handle_message({"event": "vad.speech_end", "utterance_idx": 0})
    # A duplicate speech end takes the already-emitted branch; it must not reopen or
    # strand the utterance.
    stream._utterance_in_progress = True
    await stream._handle_message({"event": "vad.speech_end", "utterance_idx": 0})

    assert stream._utterance_in_progress is False
    eos_events = [
        event
        for event in stream._event_ch.events
        if event.type == stt_streaming.stt.SpeechEventType.END_OF_SPEECH
    ]
    assert len(eos_events) == 1


@pytest.mark.asyncio
async def test_streaming_event_mapping_emits_speech_and_transcript_events() -> None:
    stream = _make_stream()
    stream._audio_position = 1.25

    await stream._handle_message(
        {
            "event": "session.begin",
            "session_id": "sess_123",
            "request_id": "20260608_31c9dc1d-3435-4e76-ae51-05de31025a68",
        }
    )
    await stream._handle_message({"event": "vad.speech_start", "utterance_idx": 0})
    await stream._handle_message(
        {
            "event": "transcript.partial",
            "utterance_idx": 0,
            "text": "नमस्ते",
            "confidence": 0.91,
        }
    )
    await stream._handle_message(
        {
            "event": "transcript.final",
            "utterance_idx": 0,
            "text": "नमस्ते आप कैसे हैं",
            "language": "hi-IN",
            "language_confidence": 0.99,
        }
    )

    assert [event.type for event in stream._event_ch.events] == [
        stt_streaming.stt.SpeechEventType.START_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.INTERIM_TRANSCRIPT,
    ]

    stream._audio_position = 1.75
    await stream._handle_message({"event": "vad.speech_end", "utterance_idx": 0})

    event_types = [event.type for event in stream._event_ch.events]
    assert event_types == [
        stt_streaming.stt.SpeechEventType.START_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.INTERIM_TRANSCRIPT,
        stt_streaming.stt.SpeechEventType.END_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.FINAL_TRANSCRIPT,
    ]
    final_event = stream._event_ch.events[3]
    assert stream._session_id == "sess_123"
    assert stream._request_id == "20260608_31c9dc1d-3435-4e76-ae51-05de31025a68"
    assert final_event.request_id == "20260608_31c9dc1d-3435-4e76-ae51-05de31025a68"
    assert final_event.alternatives[0].text == "नमस्ते आप कैसे हैं"
    assert final_event.alternatives[0].language == "hi-IN"
    # The endpoint sends no recognition confidence, so it falls back to 1.0 and the
    # language-identification score stays in metadata.
    assert final_event.alternatives[0].confidence == 1.0
    assert final_event.alternatives[0].metadata["language_confidence"] == 0.99
    assert final_event.alternatives[0].end_time == 1.75

    eos_event = stream._event_ch.events[2]
    assert eos_event.alternatives == []
    assert final_event.alternatives[0].metadata["speech_end_wall_time"] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload_confidence", "expected"),
    [
        ({"confidence": 0.42}, 0.42),
        ({}, 1.0),
        ({"confidence": None}, 1.0),
        ({"confidence": "high"}, 1.0),
        # bool is a subclass of int; False must not read as zero confidence.
        ({"confidence": False}, 1.0),
    ],
)
async def test_transcript_confidence_uses_recognition_score_with_absent_fallback(
    payload_confidence: dict[str, object],
    expected: float,
) -> None:
    """`language_confidence` is a language-ID score and must not stand in for it.

    An absent value falls back to 1.0 rather than 0.0, matching `_extract_confidence`
    in stt.py, so livekit-agents' confidence averaging is not dragged toward zero.
    """
    stream = _make_stream(endpointing="manual")

    await stream._handle_message(
        {
            "event": "transcript.final",
            "utterance_idx": 0,
            "text": "नमस्ते",
            "language": "hi-IN",
            "language_confidence": 0.2,
            **payload_confidence,
        }
    )

    final_event = stream._event_ch.events[0]
    assert final_event.alternatives[0].confidence == expected
    assert final_event.alternatives[0].metadata["language_confidence"] == 0.2


@pytest.mark.asyncio
async def test_streaming_session_begin_captures_server_request_id() -> None:
    stream = _make_stream()

    await stream._handle_message(
        {
            "event": "session.begin",
            "request_id": "20260608_31c9dc1d-3435-4e76-ae51-05de31025a68",
        }
    )

    assert stream._session_id == ""
    assert stream._request_id == "20260608_31c9dc1d-3435-4e76-ae51-05de31025a68"


@pytest.mark.asyncio
async def test_streaming_request_id_stores_raw_value_without_format_assumptions() -> None:
    stream = _make_stream()

    await stream._handle_message(
        {
            "event": "session.begin",
            "request_id": "srv_custom-id_v9",
        }
    )

    assert stream._session_id == ""
    assert stream._request_id == "srv_custom-id_v9"


@pytest.mark.asyncio
async def test_streaming_session_begin_without_request_id_leaves_request_id_empty() -> None:
    stream = _make_stream()

    await stream._handle_message({"event": "session.begin"})

    assert stream._session_id == ""
    assert stream._request_id == ""


@pytest.mark.asyncio
async def test_streaming_emits_end_of_speech_before_final_transcript() -> None:
    stream = _make_stream()

    await stream._handle_message({"event": "vad.speech_start", "utterance_idx": 0})
    await stream._handle_message({"event": "vad.speech_end", "utterance_idx": 0})

    assert [event.type for event in stream._event_ch.events] == [
        stt_streaming.stt.SpeechEventType.START_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.END_OF_SPEECH,
    ]

    await stream._handle_message(
        {
            "event": "transcript.final",
            "utterance_idx": 0,
            "text": "नमस्ते आप कैसे हैं",
            "language": "hi-IN",
            "language_confidence": 0.99,
        }
    )

    assert [event.type for event in stream._event_ch.events] == [
        stt_streaming.stt.SpeechEventType.START_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.END_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.FINAL_TRANSCRIPT,
    ]


@pytest.mark.asyncio
async def test_streaming_final_after_speech_end_includes_audio_end_time() -> None:
    stream = _make_stream()
    stream._audio_position = 1.25

    await stream._handle_message({"event": "vad.speech_start", "utterance_idx": 0})
    stream._audio_position = 1.75
    await stream._handle_message({"event": "vad.speech_end", "utterance_idx": 0})
    await stream._handle_message(
        {
            "event": "transcript.final",
            "utterance_idx": 0,
            "text": "नमस्ते आप कैसे हैं",
            "language": "hi-IN",
            "language_confidence": 0.99,
        }
    )

    eos_event = stream._event_ch.events[1]
    final_event = stream._event_ch.events[2]
    assert final_event.alternatives[0].end_time == 1.75
    assert eos_event.alternatives == []
    assert final_event.alternatives[0].metadata["speech_end_wall_time"] > 0


@pytest.mark.asyncio
async def test_streaming_final_transcript_waits_for_speech_end_for_end_time() -> None:
    stream = _make_stream()
    stream._audio_position = 1.25

    await stream._handle_message(
        {
            "event": "transcript.final",
            "utterance_idx": 0,
            "text": "नमस्ते आप कैसे हैं",
            "language": "hi-IN",
            "language_confidence": 0.99,
        }
    )

    assert stream._event_ch.events == []

    stream._audio_position = 2.0
    await stream._handle_message({"event": "vad.speech_end", "utterance_idx": 0})

    eos_event = stream._event_ch.events[0]
    final_event = stream._event_ch.events[1]
    assert final_event.alternatives[0].end_time == 2.0
    assert eos_event.alternatives == []


@pytest.mark.asyncio
async def test_streaming_final_transcript_uses_current_audio_position_without_vad() -> None:
    stream = _make_stream(endpointing="manual")
    stream._audio_position = 1.25

    await stream._handle_message(
        {
            "event": "transcript.final",
            "utterance_idx": 0,
            "text": "नमस्ते आप कैसे हैं",
            "language": "hi-IN",
            "language_confidence": 0.99,
        }
    )

    final_event = stream._event_ch.events[0]
    assert final_event.alternatives[0].end_time == 1.25


@pytest.mark.asyncio
async def test_streaming_final_transcript_uses_contract_timestamps_when_present() -> None:
    stream = _make_stream(endpointing="manual")

    await stream._handle_message(
        {
            "event": "transcript.final",
            "utterance_idx": 0,
            "text": "hello",
            "language": "en-IN",
            "language_confidence": 0.99,
            "start_s": 0.7,
            "end_s": 1.2,
        }
    )

    final_event = stream._event_ch.events[0]
    assert final_event.alternatives[0].start_time == 0.7
    assert final_event.alternatives[0].end_time == 1.2


@pytest.mark.asyncio
async def test_streaming_logs_include_server_request_id_after_session_begin(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stream = _make_stream()

    with caplog.at_level(logging.DEBUG, logger=stt_streaming.logger.name):
        await stream._handle_message(
            {
                "event": "session.begin",
                "session_id": "sess_4594d4503cd4",
                "request_id": "srv_custom-id_v9",
            }
        )
        await stream._handle_message(
            {
                "event": "transcript.partial",
                "utterance_idx": 0,
                "text": "नमस्ते",
                "confidence": 0.91,
            }
        )

    partial_records = [
        record
        for record in caplog.records
        if record.getMessage() == "Sarvam realtime STT transcript.partial"
    ]
    assert len(partial_records) == 1
    assert partial_records[0].request_id == "srv_custom-id_v9"
    assert partial_records[0].session_id == "sess_4594d4503cd4"
    assert getattr(partial_records[0], "lk.pii.event_payload")["text"] == "नमस्ते"


@pytest.mark.asyncio
async def test_streaming_logs_partial_and_final_transcripts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stream = _make_stream()
    stream._audio_position = 1.0

    with caplog.at_level(logging.DEBUG, logger=stt_streaming.logger.name):
        await stream._handle_message(
            {
                "event": "transcript.partial",
                "utterance_idx": 0,
                "text": "नमस्ते",
                "confidence": 0.91,
            }
        )
        await stream._handle_message(
            {
                "event": "transcript.final",
                "utterance_idx": 0,
                "text": "नमस्ते आप कैसे हैं",
                "language": "hi-IN",
                "language_confidence": 0.99,
            }
        )

    messages = [record.getMessage() for record in caplog.records]
    assert "Sarvam realtime STT transcript.partial" in messages
    assert any(
        record.getMessage() == "received a Sarvam realtime STT event"
        and record.event == "transcript.final"
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_streaming_info_logs_essential_data_without_raw_payload(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stream = _make_stream(endpointing="manual")
    final_payload = {
        "event": "transcript.final",
        "utterance_idx": 0,
        "text": "hello",
        "language": "en-IN",
        "language_confidence": 0.99,
    }

    with caplog.at_level(logging.INFO, logger=stt_streaming.logger.name):
        await stream._handle_message(final_payload)

    info_records = [
        record
        for record in caplog.records
        if record.getMessage() == "received a Sarvam realtime STT event"
        and record.event == "transcript.final"
    ]
    assert len(info_records) == 1
    assert not hasattr(info_records[0], "text")
    assert info_records[0].text_length == len("hello")
    assert info_records[0].language == "en-IN"
    assert not hasattr(info_records[0], "raw_data")

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=stt_streaming.logger.name):
        await stream._handle_message(final_payload)

    debug_records = [
        record
        for record in caplog.records
        if record.getMessage() == "Sarvam realtime STT raw event"
    ]
    assert len(debug_records) == 1
    assert getattr(debug_records[0], "lk.pii.event_payload") == final_payload
    assert getattr(debug_records[0], "lk.pii.event_payload")["text"] == "hello"


@pytest.mark.asyncio
async def test_streaming_emits_end_of_speech_when_final_never_arrives() -> None:
    """Speech end is reported immediately, without waiting on a final transcript."""
    stream = _make_stream()

    await stream._handle_message({"event": "vad.speech_start", "utterance_idx": 0})
    await stream._handle_message({"event": "vad.speech_end", "utterance_idx": 0})

    assert [event.type for event in stream._event_ch.events] == [
        stt_streaming.stt.SpeechEventType.START_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.END_OF_SPEECH,
    ]
    assert stream._eos_emitted_for_utterance is True


@pytest.mark.asyncio
async def test_new_speech_start_emits_pending_end_of_speech_for_previous_utterance() -> None:
    stream = _make_stream()
    stream._audio_position = 1.0

    await stream._handle_message({"event": "vad.speech_start", "utterance_idx": 0})
    stream._audio_position = 1.5
    await stream._handle_message({"event": "vad.speech_end", "utterance_idx": 0})
    stream._audio_position = 2.0
    await stream._handle_message({"event": "vad.speech_start", "utterance_idx": 1})

    assert [event.type for event in stream._event_ch.events] == [
        stt_streaming.stt.SpeechEventType.START_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.END_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.START_OF_SPEECH,
    ]
    eos_event = stream._event_ch.events[1]
    assert eos_event.alternatives == []
    assert stream._eos_emitted_for_utterance is False
    assert stream._utterance_start_audio_pos == 2.0


@pytest.mark.asyncio
async def test_streaming_safe_send_str_reports_a_failed_write() -> None:
    stream = _make_stream()
    calls = []

    closed_ws = SimpleNamespace(closed=True, send_str=lambda payload: calls.append(payload))
    with pytest.raises(stt_streaming.APIConnectionError):
        await stream._safe_send_str(closed_ws, {"event": "end"})

    assert calls == []

    async def _raise_reset(payload: str) -> None:
        raise stt_streaming.aiohttp.ClientConnectionResetError("Cannot write to closing transport")

    closing_ws = SimpleNamespace(closed=False, send_str=_raise_reset)
    with pytest.raises(stt_streaming.APIConnectionError):
        await stream._safe_send_str(closing_ws, {"event": "end"})


@pytest.mark.asyncio
async def test_streaming_usage_metrics_emit_server_authoritative_session_end() -> None:
    stream = _make_stream()
    stream._request_id = "sess_123"

    stream._on_audio_duration_report(1.5)
    await stream._handle_message(
        {
            "event": "session.end",
            "session_id": "sess_123",
            "audio_duration_s": 2.25,
        }
    )

    usage_events = [
        event
        for event in stream._event_ch.events
        if event.type == stt_streaming.stt.SpeechEventType.RECOGNITION_USAGE
    ]
    # The 1.5s already billed incrementally is topped up to the server total of 2.25s.
    assert [event.recognition_usage.audio_duration for event in usage_events] == [1.5, 0.75]
    assert sum(event.recognition_usage.audio_duration for event in usage_events) == 2.25
    assert all(event.request_id == "sess_123" for event in usage_events)
    assert stream._session_ended is True
    assert stream._server_audio_duration_reported is True


@pytest.mark.asyncio
async def test_streaming_session_end_falls_back_to_local_duration_without_server_usage() -> None:
    stream = _make_stream()
    stream._request_id = "req_123"
    stream._on_audio_duration_report(1.5)

    await stream._handle_message({"event": "session.end", "request_id": "req_123"})
    await stream._handle_message({"event": "session.end", "request_id": "req_123"})

    usage_events = [
        event
        for event in stream._event_ch.events
        if event.type == stt_streaming.stt.SpeechEventType.RECOGNITION_USAGE
    ]
    assert [event.recognition_usage.audio_duration for event in usage_events] == [1.5]
    assert stream._server_audio_duration_reported is False
    assert stream._session_ended is True


@pytest.mark.asyncio
async def test_streaming_usage_accepts_server_duration_smaller_than_local_estimate() -> None:
    stream = _make_stream()

    stream._on_audio_duration_report(5.0)
    await stream._handle_message(
        {
            "event": "session.end",
            "session_id": "sess_123",
            "audio_duration_s": 2.25,
        }
    )
    await stream._handle_message(
        {
            "event": "session.end",
            "session_id": "sess_123",
            "audio_duration_s": 2.25,
        }
    )

    usage_events = [
        event
        for event in stream._event_ch.events
        if event.type == stt_streaming.stt.SpeechEventType.RECOGNITION_USAGE
    ]
    # 5.0s was already billed incrementally, so a smaller server total adds nothing
    # rather than double counting or emitting a negative delta.
    assert [event.recognition_usage.audio_duration for event in usage_events] == [5.0]


@pytest.mark.asyncio
async def test_streaming_usage_falls_back_to_local_duration_on_clean_close() -> None:
    stream = _make_stream()

    stream._on_audio_duration_report(1.5)
    stream._emit_local_usage_fallback()
    stream._emit_local_usage_fallback()

    usage_events = [
        event
        for event in stream._event_ch.events
        if event.type == stt_streaming.stt.SpeechEventType.RECOGNITION_USAGE
    ]
    assert [event.recognition_usage.audio_duration for event in usage_events] == [1.5]


@pytest.mark.asyncio
async def test_streaming_usage_event_is_converted_to_livekit_stt_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _idle_run(self: object) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(stt_streaming.RealtimeSpeechStream, "_run", _idle_run)
    stt_impl = stt_streaming.STTRealtime(api_key="sk_test")
    metrics = []
    stt_impl.on("metrics_collected", metrics.append)
    stream = stt_impl.stream()

    stream._event_ch.send_nowait(
        stt_streaming.stt.SpeechEvent(
            type=stt_streaming.stt.SpeechEventType.RECOGNITION_USAGE,
            request_id="sess_123",
            recognition_usage=stt_streaming.stt.RecognitionUsage(audio_duration=3.0),
        )
    )
    await asyncio.sleep(0)
    await stream.aclose()
    await stt_impl.aclose()

    assert len(metrics) == 1
    assert metrics[0].request_id == "sess_123"
    assert metrics[0].audio_duration == 3.0
    assert metrics[0].streamed is True
    assert metrics[0].metadata.model_name == "saaras:v3-realtime"
    assert metrics[0].metadata.model_provider == "Sarvam"


@pytest.mark.asyncio
async def test_streaming_error_handling_distinguishes_fatal_and_non_fatal() -> None:
    stream = _make_stream()
    stream._request_id = "sess_123"

    await stream._handle_message(
        {
            "event": "error",
            "code": "chunk_too_large",
            "message": "chunk too large",
            "is_fatal": False,
        }
    )

    with pytest.raises(APIStatusError) as excinfo:
        await stream._handle_message(
            {
                "event": "error",
                "code": "model_unavailable",
                "message": "backend saturated",
                "is_fatal": True,
                "status_code": 503,
            }
        )

    assert excinfo.value.status_code == 503
    assert excinfo.value.body["code"] == "model_unavailable"
    assert excinfo.value.retryable is True


@pytest.mark.asyncio
async def test_streaming_error_logs_protect_provider_text_and_payload(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stream = _make_stream()
    stream._request_id = "req_123"
    raw_error = {
        "event": "error",
        "code": "invalid_subscription_key",
        "message": "Invalid subscription key",
        "is_fatal": True,
        "status_code": 1003,
    }

    with caplog.at_level(logging.DEBUG, logger=stt_streaming.logger.name):
        with pytest.raises(APIStatusError) as caught:
            await stream._handle_message(raw_error)
    assert caught.value.status_code == 1003
    assert caught.value.request_id == "req_123"

    info_records = [
        record
        for record in caplog.records
        if record.getMessage() == "received a Sarvam realtime STT error"
    ]
    assert len(info_records) == 1
    assert info_records[0].error_code == "invalid_subscription_key"
    assert info_records[0].status_code == 1003
    assert not hasattr(info_records[0], "raw_data")

    raw_records = [
        record
        for record in caplog.records
        if record.getMessage() == "Sarvam realtime STT raw event"
    ]
    assert len(raw_records) == 1
    assert getattr(raw_records[0], "lk.pii.event_payload") == raw_error

    assert getattr(info_records[0], "lk.pii.error") == raw_error["message"]
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)


@pytest.mark.asyncio
async def test_streaming_process_messages_raises_on_realtime_rejection_close() -> None:
    stream = _make_stream()

    ws = SimpleNamespace(
        receive=lambda: asyncio.sleep(
            0,
            result=SimpleNamespace(
                type=stt_streaming.aiohttp.WSMsgType.CLOSE,
                data=4000,
                extra="beta access denied",
            ),
        ),
        close_code=4000,
    )

    with pytest.raises(WebSocketCloseError) as excinfo:
        await stream._process_messages(ws)

    assert excinfo.value.close_code == 4000
    assert str(excinfo.value) == "Sarvam realtime STT rejected the session: beta access denied"


@pytest.mark.asyncio
async def test_streaming_process_messages_explains_a_standard_close_code() -> None:
    stream = _make_stream()

    ws = SimpleNamespace(
        receive=lambda: asyncio.sleep(
            0,
            result=SimpleNamespace(
                type=stt_streaming.aiohttp.WSMsgType.CLOSE,
                data=1003,
                extra="invalid key",
            ),
        ),
        close_code=1003,
    )

    with pytest.raises(WebSocketCloseError) as excinfo:
        await stream._process_messages(ws)

    assert excinfo.value.close_code == 1003
    assert excinfo.value.message == "Sarvam realtime STT authentication, quota, or rate limit error"


@pytest.mark.asyncio
async def test_streaming_process_messages_stops_after_session_end() -> None:
    stream = _make_stream()

    class _SessionEndWS:
        close_code = None

        def __init__(self) -> None:
            self.receive_count = 0

        async def receive(self) -> SimpleNamespace:
            self.receive_count += 1
            if self.receive_count > 1:
                raise AssertionError("process_messages should stop after session.end")
            return SimpleNamespace(
                type=stt_streaming.aiohttp.WSMsgType.TEXT,
                data=json.dumps(
                    {
                        "event": "session.end",
                        "request_id": "req_123",
                        "audio_duration_s": 1.25,
                    }
                ),
            )

    ws = _SessionEndWS()

    await stream._process_messages(ws)

    assert ws.receive_count == 1
    usage_events = [
        event
        for event in stream._event_ch.events
        if event.type == stt_streaming.stt.SpeechEventType.RECOGNITION_USAGE
    ]
    assert [event.recognition_usage.audio_duration for event in usage_events] == [1.25]


@pytest.mark.asyncio
async def test_streaming_process_messages_logs_realtime_rejection_close(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stream = _make_stream()
    ws = SimpleNamespace(
        receive=lambda: asyncio.sleep(
            0,
            result=SimpleNamespace(
                type=stt_streaming.aiohttp.WSMsgType.CLOSE,
                data=4000,
                extra="beta access denied",
            ),
        ),
        close_code=4000,
    )

    with caplog.at_level(logging.ERROR, logger=stt_streaming.logger.name):
        with pytest.raises(WebSocketCloseError):
            await stream._process_messages(ws)

    close_records = [
        record
        for record in caplog.records
        if record.getMessage() == "Sarvam realtime STT WebSocket closed unexpectedly"
    ]
    assert len(close_records) == 1
    assert close_records[0].close_code == 4000
    assert close_records[0].close_reason == "beta access denied"


@pytest.mark.asyncio
async def test_streaming_connect_propagates_handshake_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stream = _make_stream()
    response_error = stt_streaming.aiohttp.ClientResponseError(
        request_info=None,
        history=(),
        status=403,
        message="Forbidden",
    )

    async def _raise_response_error(*args: object, **kwargs: object) -> None:
        raise response_error

    stream._session = SimpleNamespace(ws_connect=_raise_response_error)

    with caplog.at_level(logging.ERROR, logger=stt_streaming.logger.name):
        with pytest.raises(stt_streaming.aiohttp.ClientResponseError) as caught:
            await stream._connect_ws()

    assert caught.value.status == 403
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)


@pytest.mark.asyncio
async def test_session_end_commits_final_buffered_without_speech_end() -> None:
    stream = _make_stream()
    stream._audio_position = 3.5

    await stream._handle_message({"event": "vad.speech_start", "utterance_idx": 0})
    await stream._handle_message(
        {
            "event": "transcript.final",
            "utterance_idx": 0,
            "text": "नमस्ते आप कैसे हैं",
            "language": "hi-IN",
            "language_confidence": 0.99,
        }
    )

    assert [event.type for event in stream._event_ch.events] == [
        stt_streaming.stt.SpeechEventType.START_OF_SPEECH,
    ]

    await stream._handle_message(
        {
            "event": "session.end",
            "request_id": "req_123",
            "audio_duration_s": 3.5,
        }
    )

    assert [event.type for event in stream._event_ch.events] == [
        stt_streaming.stt.SpeechEventType.START_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.END_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt_streaming.stt.SpeechEventType.RECOGNITION_USAGE,
    ]
    final_event = stream._event_ch.events[2]
    assert final_event.alternatives[0].text == "नमस्ते आप कैसे हैं"
    assert final_event.alternatives[0].end_time == 3.5
    assert stream._pending_final_data is None


@pytest.mark.asyncio
async def test_clean_close_commits_final_buffered_without_speech_end() -> None:
    stream = _make_stream()
    stream._input_ch = SimpleNamespace(closed=True, start_time_offset=0.0)
    stream._audio_position = 2.0
    ws = SimpleNamespace(
        receive=lambda: asyncio.sleep(
            0,
            result=SimpleNamespace(
                type=stt_streaming.aiohttp.WSMsgType.CLOSE,
                data=1000,
                extra=None,
            ),
        ),
        close_code=1000,
    )

    await stream._handle_message({"event": "vad.speech_start", "utterance_idx": 0})
    await stream._handle_message(
        {
            "event": "transcript.final",
            "utterance_idx": 0,
            "text": "hello",
            "language": "en-IN",
            "language_confidence": 0.99,
        }
    )

    await stream._process_messages(ws)

    assert [event.type for event in stream._event_ch.events] == [
        stt_streaming.stt.SpeechEventType.START_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.END_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.FINAL_TRANSCRIPT,
    ]
    assert stream._event_ch.events[2].alternatives[0].end_time == 2.0


@pytest.mark.asyncio
async def test_terminal_flush_is_idempotent_across_session_end_and_close() -> None:
    stream = _make_stream()
    stream._audio_position = 1.0

    await stream._handle_message({"event": "vad.speech_start", "utterance_idx": 0})
    await stream._handle_message(
        {
            "event": "transcript.final",
            "utterance_idx": 0,
            "text": "hello",
            "language": "en-IN",
        }
    )
    await stream._handle_message({"event": "session.end", "request_id": "req_123"})
    stream._flush_terminal_utterance()

    finals = [
        event
        for event in stream._event_ch.events
        if event.type == stt_streaming.stt.SpeechEventType.FINAL_TRANSCRIPT
    ]
    eos_events = [
        event
        for event in stream._event_ch.events
        if event.type == stt_streaming.stt.SpeechEventType.END_OF_SPEECH
    ]
    assert len(finals) == 1
    assert len(eos_events) == 1


@pytest.mark.asyncio
async def test_audio_duration_collector_emits_usage_incrementally() -> None:
    stream = _make_stream()

    stream._on_audio_duration_report(5.0)
    stream._on_audio_duration_report(5.0)

    usage_events = [
        event
        for event in stream._event_ch.events
        if event.type == stt_streaming.stt.SpeechEventType.RECOGNITION_USAGE
    ]
    assert [event.recognition_usage.audio_duration for event in usage_events] == [5.0, 5.0]
    assert stream._total_reported_audio_duration == 10.0
    assert stream._local_audio_duration == 10.0


@pytest.mark.asyncio
async def test_session_end_tops_up_pending_collector_audio_to_server_total() -> None:
    stream = _make_stream()
    stream._audio_duration_collector.push(1.0)

    await stream._handle_message(
        {
            "event": "session.end",
            "request_id": "req_123",
            "audio_duration_s": 2.5,
        }
    )

    usage_events = [
        event
        for event in stream._event_ch.events
        if event.type == stt_streaming.stt.SpeechEventType.RECOGNITION_USAGE
    ]
    assert [event.recognition_usage.audio_duration for event in usage_events] == [1.0, 1.5]
    assert stream._total_reported_audio_duration == 2.5


@pytest.mark.asyncio
async def test_aclose_flushes_pending_audio_duration_into_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _idle_run(self: object) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(stt_streaming.RealtimeSpeechStream, "_run", _idle_run)

    stt_impl = stt_streaming.STTRealtime(
        api_key="sk_test",
        http_session=object(),  # type: ignore[arg-type]
    )
    metrics = []
    stt_impl.on("metrics_collected", metrics.append)
    stream = stt_impl.stream()
    stream._request_id = "req_123"
    stream._audio_duration_collector.push(1.75)

    await stream.aclose()
    await stt_impl.aclose()

    assert [metric.audio_duration for metric in metrics] == [1.75]
    assert metrics[0].request_id == "req_123"


@pytest.mark.asyncio
async def test_aclose_skips_usage_flush_when_stream_already_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _failing_run(self: object) -> None:
        raise APIStatusError("boom", status_code=1006)

    monkeypatch.setattr(stt_streaming.RealtimeSpeechStream, "_run", _failing_run)

    stt_impl = stt_streaming.STTRealtime(
        api_key="sk_test",
        http_session=object(),  # type: ignore[arg-type]
    )
    stream = stt_impl.stream()
    stream._audio_duration_collector.push(1.0)

    with pytest.raises(APIStatusError):
        async for _ in stream:
            pass

    # The event channel closes with the failed run, so the flush must not raise.
    await stream.aclose()
    await stt_impl.aclose()


@pytest.mark.asyncio
async def test_manual_endpointing_emits_boundary_events_and_resets_each_turn() -> None:
    stream = _make_stream(endpointing="manual")
    sent: list[dict[str, object]] = []
    ws = SimpleNamespace(
        closed=False,
        send_str=lambda payload: asyncio.sleep(0, result=sent.append(json.loads(payload))),
        send_bytes=lambda payload: asyncio.sleep(0),
    )
    frame = stt_streaming.rtc.AudioFrame(
        data=bytes(16000),
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=8000,
    )

    async def _input() -> object:
        yield frame
        yield stream._FlushSentinel()
        yield frame
        yield stream._FlushSentinel()

    stream._input_ch = _input()
    stream._FlushSentinel = stt_streaming.stt.RecognizeStream._FlushSentinel

    async def _run_turns() -> None:
        await stream._process_audio(ws)

    await _run_turns()

    assert [payload["event"] for payload in sent] == [
        "speech_start",
        "speech_end",
        "speech_start",
        "speech_end",
        "end",
    ]
    # The collector is flushed before the turn boundary is sent, so usage lands
    # between the speech events of each turn.
    assert [event.type for event in stream._event_ch.events] == [
        stt_streaming.stt.SpeechEventType.START_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.RECOGNITION_USAGE,
        stt_streaming.stt.SpeechEventType.END_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.START_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.RECOGNITION_USAGE,
        stt_streaming.stt.SpeechEventType.END_OF_SPEECH,
    ]
    # A second end-of-speech only appears because the turn reset cleared
    # _eos_emitted_for_utterance; without it _emit_end_of_speech returns early.
    first_eos, second_eos = (
        stream._event_ch.events[2],
        stream._event_ch.events[5],
    )
    assert first_eos.alternatives == []
    assert second_eos.alternatives == []
    # The speech-end position is re-anchored to the second turn.
    assert stream._utterance_speech_end_audio_pos == pytest.approx(1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("switch_to_vad", [False, True], ids=["manual", "manual_to_vad"])
async def test_manual_eos_precedes_final_received_during_send(switch_to_vad: bool) -> None:
    stream = _make_stream(endpointing="manual")
    # a separate input channel: this audio does not move the stream's clocks
    stream._input_ch = stt_streaming.stt.RecognizeStream._InputChan(
        on_audio_enqueued=lambda *_: None, on_audio_dequeued=lambda _: None
    )
    stream._input_ch.send_nowait(stt_streaming.rtc.AudioFrame.create(16000, 1, 8000))
    stream._input_ch.send_nowait(stream._FlushSentinel())
    stream._input_ch.close()
    switch_requested = False

    async def send_bytes(payload: bytes) -> None:
        nonlocal switch_requested
        if not switch_to_vad or switch_requested:
            return
        switch_requested = True
        stream.update_options(endpointing="vad")
        await stream._send_pending_config_update(ws)
        await stream._handle_message(
            {
                "event": "config.updated",
                "applied": ["endpointing=vad (pending: applies next boundary)"],
            }
        )
        assert stream._active_endpointing == "manual"

    async def send_str(payload: str) -> None:
        if json.loads(payload)["event"] == "speech_end":
            assert stream._active_endpointing == ("vad" if switch_to_vad else "manual")
            assert stream._utterance_speech_end_audio_pos == pytest.approx(0.5)
            # A socket send can yield to the receive task before it returns.
            await stream._handle_message(
                {
                    "event": "transcript.final",
                    "utterance_idx": 0,
                    "text": "hello",
                    "start_s": 0.1,
                    "end_s": 0.4,
                }
            )
            assert stream._pending_final_data is None

    ws = SimpleNamespace(
        closed=False,
        send_str=send_str,
        send_bytes=send_bytes,
    )
    await stream._process_audio(ws)

    events = [
        event
        for event in stream._event_ch.events
        if event.type != stt_streaming.stt.SpeechEventType.RECOGNITION_USAGE
    ]
    assert [event.type for event in events] == [
        stt_streaming.stt.SpeechEventType.START_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.END_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.FINAL_TRANSCRIPT,
    ]
    assert events[1].alternatives == []
    assert events[1].speech_end_time is None
    assert events[2].alternatives[0].end_time == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_manual_final_uses_current_turn_timings_after_first_turn() -> None:
    stream = _make_stream(endpointing="manual")
    stream._audio_position = 4.0
    stream._utterance_speech_end_audio_pos = 1.0
    stream._utterance_speech_end_wall = 100.0
    stream._eos_emitted_for_utterance = True

    stream._begin_manual_utterance()
    stream._audio_position = 6.0
    stream._end_manual_utterance()
    await stream._handle_message(
        {
            "event": "transcript.final",
            "utterance_idx": 1,
            "text": "second turn",
            "language": "en-IN",
        }
    )

    assert [event.type for event in stream._event_ch.events] == [
        stt_streaming.stt.SpeechEventType.START_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.END_OF_SPEECH,
        stt_streaming.stt.SpeechEventType.FINAL_TRANSCRIPT,
    ]
    final_event = stream._event_ch.events[2]
    assert final_event.alternatives[0].end_time == 6.0
    assert final_event.alternatives[0].metadata["speech_end_wall_time"] > 100.0


@pytest.mark.asyncio
@pytest.mark.parametrize("endpointing", ["vad", "manual"])
async def test_end_of_speech_is_emitted_as_a_bare_pipeline_sentinel(endpointing: str) -> None:
    """END_OF_SPEECH must carry no alternatives.

    livekit-agents treats an event without alternatives as a sentinel it holds until a
    concrete transcript releases it (``_should_hold_stt_event``) and always flushes from
    (``_flush_held_transcripts``). An alternative with ``start_time == 0`` would bypass
    the hold check and be timestamp-compared like a transcript instead.
    """
    stream = _make_stream(endpointing=endpointing)
    stream._audio_position = 2.0
    stream._utterance_speech_end_audio_pos = 2.0
    stream._utterance_speech_end_wall = stt_streaming.time.time()

    stream._emit_end_of_speech()

    eos_events = [
        event
        for event in stream._event_ch.events
        if event.type == stt_streaming.stt.SpeechEventType.END_OF_SPEECH
    ]
    assert len(eos_events) == 1
    assert eos_events[0].alternatives == []
    assert eos_events[0].request_id == stream._request_id


@pytest.mark.parametrize("endpointing", ["vad", "manual"])
@pytest.mark.parametrize("end_s", [0.4, 0.0, None])
async def test_final_transcript_timing_includes_session_offset(endpointing, end_s):
    stream = _make_stream(endpointing=endpointing)
    stream.start_time_offset = 7.0
    await stream._handle_message({"event": "vad.speech_start"})
    await stream._handle_message({"event": "transcript.final", "text": "hello", "end_s": end_s})
    await stream._handle_message({"event": "vad.speech_end"})
    final = next(
        event
        for event in stream._event_ch.events
        if event.type == stt_streaming.stt.SpeechEventType.FINAL_TRANSCRIPT
    )
    assert final.alternatives[0].end_time == pytest.approx(7.4 if end_s else 0.0)


@pytest.mark.asyncio
async def test_streaming_safe_send_bytes_reports_a_failed_write() -> None:
    stream = _make_stream()
    calls = []

    closed_ws = SimpleNamespace(closed=True, send_bytes=lambda payload: calls.append(payload))
    with pytest.raises(stt_streaming.APIConnectionError):
        await stream._safe_send_bytes(closed_ws, b"\x00\x01")

    assert calls == []

    async def _raise_reset(payload: bytes) -> None:
        raise stt_streaming.aiohttp.ClientConnectionResetError("Cannot write to closing transport")

    closing_ws = SimpleNamespace(closed=False, send_bytes=_raise_reset)
    with pytest.raises(stt_streaming.APIConnectionError):
        await stream._safe_send_bytes(closing_ws, b"\x00\x01")


@pytest.mark.asyncio
async def test_process_audio_stops_pumping_after_session_end() -> None:
    """The audio pump must end cleanly once the server has closed the session.

    ``_run`` gathers the audio and message pumps, so an exception here would fail the
    whole stream rather than letting it finish.
    """
    stream = _make_stream()
    stream._session_ended = True
    sent: list[object] = []

    async def _raise_reset(payload: object) -> None:
        raise stt_streaming.aiohttp.ClientConnectionResetError("Cannot write to closing transport")

    ws = SimpleNamespace(
        closed=False,
        send_str=lambda payload: asyncio.sleep(0, result=sent.append(payload)),
        send_bytes=_raise_reset,
    )
    frame = stt_streaming.rtc.AudioFrame(
        data=bytes(16000),
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=8000,
    )

    async def _input() -> object:
        yield frame
        yield frame

    stream._input_ch = _input()
    stream._FlushSentinel = stt_streaming.stt.RecognizeStream._FlushSentinel

    await stream._process_audio(ws)

    # No audio was written and no redundant "end" was sent for an ended session.
    assert sent == []
    assert stream._audio_position == 0.0


@pytest.mark.asyncio
async def test_process_audio_reports_a_reset_before_completion() -> None:
    """A reset is a failure until the server confirms session completion."""
    stream = _make_stream()
    sent: list[str] = []

    async def _raise_reset(payload: object) -> None:
        raise stt_streaming.aiohttp.ClientConnectionResetError("Cannot write to closing transport")

    ws = SimpleNamespace(
        closed=False,
        send_str=lambda payload: asyncio.sleep(0, result=sent.append(payload)),
        send_bytes=_raise_reset,
    )
    frame = stt_streaming.rtc.AudioFrame(
        data=bytes(16000),
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=8000,
    )

    async def _input() -> object:
        yield frame
        yield frame

    stream._input_ch = _input()
    stream._FlushSentinel = stt_streaming.stt.RecognizeStream._FlushSentinel

    with pytest.raises(stt_streaming.APIConnectionError):
        await stream._process_audio(ws)

    assert sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_type", ["fast", "balanced"])
async def test_process_audio_forwards_small_frames_regardless_of_stream_type(
    stream_type: str,
) -> None:
    """Audio must reach the server in small frames.

    ``stream_type`` is the server's flush profile, not a client send cadence, so
    buffering 500-1000 ms locally would delay server VAD boundaries and partials by
    that much.
    """
    stream = _make_stream()
    stream._opts = stt_streaming.replace(stream._opts, stream_type=stream_type)
    sent: list[bytes] = []

    ws = SimpleNamespace(
        closed=False,
        send_str=lambda payload: asyncio.sleep(0),
        send_bytes=lambda payload: asyncio.sleep(0, result=sent.append(payload)),
    )
    # One second of 16 kHz mono audio.
    frame = stt_streaming.rtc.AudioFrame(
        data=bytes(32000),
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=16000,
    )

    async def _input() -> object:
        yield frame

    stream._input_ch = _input()
    stream._FlushSentinel = stt_streaming.stt.RecognizeStream._FlushSentinel

    await stream._process_audio(ws)

    expected_bytes = int(16000 * stt_streaming.AUDIO_CHUNK_MS / 1000) * 2
    assert stt_streaming.AUDIO_CHUNK_MS <= 100
    assert len(sent) == 1000 // stt_streaming.AUDIO_CHUNK_MS
    assert {len(payload) for payload in sent} == {expected_bytes}


# ---------------------------------------------------------------------------
# Keyterms (saaras:v4)
# ---------------------------------------------------------------------------


KEYTERMS = ["Sarvam", "New Delhi", "Vistaar"]


def _url_query(url: str) -> dict[str, str]:
    return {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}


def _capture_realtime_streams(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    captured: list[Any] = []

    class _CapturedStream:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs["opts"])

    monkeypatch.setattr(stt_streaming, "RealtimeSpeechStream", _CapturedStream)
    return captured


def test_realtime_sends_keyterms_on_the_connection_url(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_realtime_streams(monkeypatch)
    stt = stt_streaming.STTRealtime(
        api_key="sk_test",
        model="saaras:v4",
        keyterms=KEYTERMS,
        http_session=object(),  # type: ignore[arg-type]
    )
    assert stt.capabilities.keyterms

    stt.stream()

    url = stt_streaming._build_realtime_ws_url(stt_streaming.SARVAM_STT_REALTIME_URL, captured[0])
    assert json.loads(_url_query(url)["keyterms"]) == KEYTERMS


def test_realtime_omits_keyterms_when_unset() -> None:
    opts = stt_streaming.RealtimeSTTOptions(language="hi-IN", api_key="sk_test")
    url = stt_streaming._build_realtime_ws_url(stt_streaming.SARVAM_STT_REALTIME_URL, opts)
    assert "keyterms" not in _url_query(url)


def test_realtime_rejects_keyterms_on_v3_realtime() -> None:
    with pytest.raises(ValueError, match="only supported by saaras:v4"):
        stt_streaming.STTRealtime(api_key="sk_test", keyterms=KEYTERMS)


def test_realtime_merges_session_keyterms_into_new_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_realtime_streams(monkeypatch)
    stt = stt_streaming.STTRealtime(
        api_key="sk_test",
        model="saaras:v4",
        keyterms=["Sarvam"],
        http_session=object(),  # type: ignore[arg-type]
    )

    stt._update_session_keyterms(["Vistaar", "Sarvam"])
    stt.stream()
    stt.update_options(keyterms=["Bulbul"])
    stt.stream()

    assert captured[0].keyterms == ["Sarvam", "Vistaar"]
    assert captured[1].keyterms == ["Bulbul", "Vistaar", "Sarvam"]
    assert stt._opts.keyterms == ["Bulbul"]  # session terms never leak into user terms


def _v4_stream(keyterms: list[str] | None = None) -> stt_streaming.RealtimeSpeechStream:
    stream = _make_stream()
    stream._opts = stt_streaming.RealtimeSTTOptions(
        language="hi-IN", api_key="sk_test", model="saaras:v4", keyterms=keyterms
    )
    return stream


async def test_realtime_sends_session_keyterms_to_open_streams_in_band() -> None:
    stt = stt_streaming.STTRealtime(
        api_key="sk_test",
        model="saaras:v4",
        keyterms=["Sarvam"],
        http_session=object(),  # type: ignore[arg-type]
    )
    stream = _v4_stream(["Sarvam"])
    stt._streams.add(stream)

    stt._update_session_keyterms(["Vistaar", "Sarvam"])

    assert stream._opts.keyterms == ["Sarvam", "Vistaar"]
    assert await _flush_pending_config_update(stream) == [
        {"event": "config.update", "keyterms": ["Sarvam", "Vistaar"]}
    ]

    stt._update_session_keyterms(["Vistaar", "Sarvam"])  # unchanged: nothing sent
    assert stream._pending_config_update is None


def test_realtime_user_keyterm_update_reaches_open_streams() -> None:
    stt = stt_streaming.STTRealtime(
        api_key="sk_test",
        model="saaras:v4",
        http_session=object(),  # type: ignore[arg-type]
    )
    stream = _v4_stream()
    stt._streams.add(stream)
    stt._update_session_keyterms(["Vistaar"])

    stt.update_options(keyterms=["Bulbul"])
    assert stream._pending_config_update == {
        "event": "config.update",
        "keyterms": ["Bulbul", "Vistaar"],
    }

    stream._pending_config_update = None
    stt._update_session_keyterms([])
    stt.update_options(keyterms=None)
    assert stream._opts.keyterms is None
    assert stream._pending_config_update == {"event": "config.update", "keyterms": ""}


async def test_config_updated_log_keeps_applied_values_under_a_pii_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stream = _v4_stream()
    with caplog.at_level(logging.INFO, logger=stt_streaming.logger.name):
        await stream._handle_message(
            {"event": "config.updated", "applied": ["keyterms=['Vistaar']", "mode=translate"]}
        )
    record = next(r for r in caplog.records if getattr(r, "event", None) == "config.updated")
    assert not hasattr(record, "applied")
    assert getattr(record, "lk.pii.applied") == ["keyterms=['Vistaar']", "mode=translate"]
    assert record.applied_keys == ["keyterms", "mode"]


def test_realtime_skips_keyterm_updates_on_a_v3_connection() -> None:
    stream = _make_stream()
    stream._update_keyterms(["Sarvam"], ["Vistaar"])
    assert stream._opts.keyterms is None
    assert stream._pending_config_update is None


def test_realtime_on_v3_warns_that_session_keyterms_are_unsupported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stt = stt_streaming.STTRealtime(api_key="sk_test")
    with caplog.at_level(logging.WARNING):
        stt._update_session_keyterms(["Vistaar"])
    assert "keyterms are not supported by this STT" in caplog.text
    assert stt._session_keyterms == []


def test_realtime_keyterms_capability_follows_the_model() -> None:
    assert not stt_streaming.STTRealtime(api_key="sk_test").capabilities.keyterms
    stt = stt_streaming.STTRealtime(api_key="sk_test", model="saaras:v4")
    assert stt.capabilities.keyterms
    stt.update_options(model="saaras:v3-realtime")
    assert not stt.capabilities.keyterms
    with pytest.raises(ValueError, match="only supported by saaras:v4"):
        stt_streaming.STTRealtime(
            api_key="sk_test", model="saaras:v4", keyterms=["Sarvam"]
        ).update_options(model="saaras:v3-realtime")


def test_realtime_manual_flush_capability_follows_endpointing() -> None:
    # The agent session flushes the stream at end of speech only when the STT reports
    # manual_flush, and in manual endpointing only that flush ends Sarvam's utterance.
    assert not stt_streaming.STTRealtime(api_key="sk_test").capabilities.manual_flush
    stt = stt_streaming.STTRealtime(api_key="sk_test", endpointing="manual")
    assert stt.capabilities.manual_flush
    stt.update_options(endpointing="vad")
    assert not stt.capabilities.manual_flush
    stt.update_options(endpointing="manual")
    assert stt.capabilities.manual_flush
    stt.update_options(language="en-IN")  # an unrelated update keeps it
    assert stt.capabilities.manual_flush


@pytest.mark.parametrize(
    "options",
    [{}, {"language": "en-IN"}, {"prompt": "EMI reminder"}, {"stream_type": "balanced"}],
)
def test_realtime_unrelated_updates_preserve_manual_flush_opt_out(options: dict[str, Any]) -> None:
    # A buffering stt_node turns manual_flush off; only an endpointing change may move it.
    stt = stt_streaming.STTRealtime(api_key="sk_test", endpointing="manual")
    stt.capabilities.manual_flush = False
    stt.update_options(**options)
    assert stt.capabilities.manual_flush is False


def _manual_stream(stt: stt_streaming.STTRealtime) -> stt_streaming.RealtimeSpeechStream:
    stream = _make_stream(endpointing="manual")
    stream._stt = stt
    stream._realtime_stt = stt
    return stream


def test_realtime_stream_honours_manual_flush_opt_out() -> None:
    stt = stt_streaming.STTRealtime(api_key="sk_test", endpointing="manual")
    stream = _manual_stream(stt)
    assert stream.manual_flush
    stt.capabilities.manual_flush = False
    assert not stream.manual_flush


async def test_realtime_stream_keeps_manual_flush_until_it_leaves_manual() -> None:
    # Switching the STT to vad mid-turn reaches the open stream only at the next utterance
    # boundary. Until then the session must keep flushing, or the open manual utterance never
    # gets speech_end and neither the turn nor the switch completes.
    stt = stt_streaming.STTRealtime(api_key="sk_test", endpointing="manual")
    stream = _manual_stream(stt)
    stream._utterance_in_progress = True  # the caller is mid-turn

    stt._streams.add(stream)

    stt.update_options(endpointing="vad")
    assert not stt.capabilities.manual_flush  # new streams start in vad
    assert stream._active_endpointing == "manual"
    assert stream.manual_flush

    assert await _flush_pending_config_update(stream) == [
        {"event": "config.update", "endpointing": "vad"}
    ]
    stream._handle_config_updated({"applied": ["endpointing=vad"]})
    assert stream._active_endpointing == "manual"  # acknowledged, still waiting for the boundary
    assert stream.manual_flush

    stream._utterance_in_progress = False  # the session's flush closed the utterance
    stream._apply_pending_endpointing()
    assert stream._active_endpointing == "vad"
    assert not stream.manual_flush


async def test_realtime_stream_keeps_node_opt_out_until_it_leaves_manual() -> None:
    # A buffering stt_node flushes the stream itself, so the session must not flush it either
    # during a mid-turn manual to vad switch, or it can cut off the node's buffered audio.
    stt = stt_streaming.STTRealtime(api_key="sk_test", endpointing="manual")
    stream = _manual_stream(stt)
    stream._utterance_in_progress = True
    stt._streams.add(stream)
    stt.capabilities.manual_flush = False  # the node's opt-out

    stt.update_options(endpointing="vad")
    assert stream._active_endpointing == "manual"
    assert not stream.manual_flush

    await _flush_pending_config_update(stream)
    stream._handle_config_updated({"applied": ["endpointing=vad"]})
    assert not stream.manual_flush

    stream._utterance_in_progress = False
    stream._apply_pending_endpointing()
    assert stream._active_endpointing == "vad"
    assert not stream.manual_flush


async def test_realtime_stream_in_vad_asks_for_no_flush_until_manual_lands() -> None:
    # After a mid-turn vad to manual switch the STT already reports manual, but the stream is
    # still in vad and Sarvam would never answer a flush, so commit_user_turn must not wait.
    stt = stt_streaming.STTRealtime(api_key="sk_test", endpointing="vad")
    stream = _make_stream(endpointing="vad")
    stream._stt = stt
    stream._realtime_stt = stt
    stream._utterance_in_progress = True
    stt._streams.add(stream)

    stt.update_options(endpointing="manual")
    assert stt.capabilities.manual_flush
    assert stream._active_endpointing == "vad"
    assert not stream.manual_flush

    await _flush_pending_config_update(stream)
    stream._handle_config_updated({"applied": ["endpointing=manual"]})
    stream._utterance_in_progress = False
    stream._apply_pending_endpointing()
    assert stream._active_endpointing == "manual"
    assert stream.manual_flush


def _keepalive_ws() -> tuple[SimpleNamespace, list[bytes], list[str]]:
    audio: list[bytes] = []
    events: list[str] = []

    async def _send_bytes(payload: bytes) -> None:
        audio.append(payload)

    async def _send_str(payload: str) -> None:
        events.append(json.loads(payload)["event"])

    return SimpleNamespace(closed=False, send_bytes=_send_bytes, send_str=_send_str), audio, events


def _keepalive_stream(endpointing: str = "vad") -> stt_streaming.RealtimeSpeechStream:
    stream = _make_stream(endpointing=endpointing)
    stream._input_ch = stt_streaming.utils.aio.Chan()
    stream._FlushSentinel = stt_streaming.stt.RecognizeStream._FlushSentinel
    return stream


@pytest.mark.virtual_time
@pytest.mark.parametrize("endpointing", ["vad", "manual"])
async def test_keepalive_sends_silence_when_input_goes_idle(endpointing: str) -> None:
    stream = _keepalive_stream(endpointing)
    ws, audio, events = _keepalive_ws()
    task = asyncio.create_task(stream._process_audio(ws))

    await asyncio.sleep(stt_streaming.KEEPALIVE_INTERVAL_S - 1)
    assert audio == []  # not idle long enough yet

    await asyncio.sleep(2)
    chunk_samples = int(16000 * stt_streaming.AUDIO_CHUNK_MS / 1000)
    assert audio == [bytes(chunk_samples * 2)]
    assert stream._audio_position == pytest.approx(chunk_samples / 16000)
    # between utterances the silence opens no manual utterance
    assert "speech_start" not in events

    stream._input_ch.close()
    await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.virtual_time
async def test_keepalive_sends_pending_config_and_buffered_audio_first() -> None:
    stream = _keepalive_stream()
    ws, audio, events = _keepalive_ws()
    order: list[str] = []
    ws.send_bytes = lambda payload: asyncio.sleep(0, result=order.append(f"audio:{len(payload)}"))
    ws.send_str = lambda payload: asyncio.sleep(
        0, result=order.append(json.loads(payload)["event"])
    )
    task = asyncio.create_task(stream._process_audio(ws))

    tail = stt_streaming.rtc.AudioFrame(
        data=bytes(960), sample_rate=16000, num_channels=1, samples_per_channel=480
    )  # 30 ms, short of a 50 ms chunk, so it waits in the buffer
    stream._input_ch.send_nowait(tail)
    await asyncio.sleep(0)
    stream._pending_config_update = {"event": "config.update", "prompt": "LiveKit"}
    await asyncio.sleep(stt_streaming.KEEPALIVE_INTERVAL_S + 1)

    chunk_bytes = int(16000 * stt_streaming.AUDIO_CHUNK_MS / 1000) * 2
    assert order == ["config.update", "audio:960", f"audio:{chunk_bytes}"]
    stream._input_ch.close()
    await asyncio.wait_for(task, timeout=1.0)


def _second_of_audio() -> stt_streaming.rtc.AudioFrame:
    # enqueued now, a frame covers the second before it
    return stt_streaming.rtc.AudioFrame(
        data=bytes(32000), sample_rate=16000, num_channels=1, samples_per_channel=16000
    )


@pytest.mark.virtual_time
async def test_final_without_end_s_ends_before_the_keepalive_silence() -> None:
    stream = _make_stream(endpointing="manual")
    ws, _, _ = _keepalive_ws()
    task = asyncio.create_task(stream._process_audio(ws))
    await asyncio.sleep(1)
    stream._input_ch.send_nowait(_second_of_audio())
    await asyncio.sleep(stt_streaming.KEEPALIVE_INTERVAL_S + 1)
    assert stream._audio_position == pytest.approx(1.05)  # the input plus one silence chunk

    await stream._handle_message(
        {"event": "transcript.final", "text": "hello", "language": "en-IN"}
    )

    final = stream._event_ch.events[-1]
    assert final.type == stt_streaming.stt.SpeechEventType.FINAL_TRANSCRIPT
    assert final.alternatives[0].end_time == pytest.approx(1.0, abs=1e-3)
    stream._input_ch.close()
    await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.virtual_time
@pytest.mark.parametrize("server_times", [True, False])
async def test_transcript_times_leave_out_the_keepalive_silence(server_times: bool) -> None:
    """Sarvam counts the silence; times after it land on the input that followed the gap."""
    stream = _make_stream()
    ws, _, _ = _keepalive_ws()
    task = asyncio.create_task(stream._process_audio(ws))
    await asyncio.sleep(1)
    stream._input_ch.send_nowait(_second_of_audio())
    await asyncio.sleep(stt_streaming.KEEPALIVE_INTERVAL_S + 1)
    input_ends = asyncio.get_running_loop().time()
    stream._input_ch.send_nowait(_second_of_audio())
    await asyncio.sleep(0)
    assert stream._audio_position == pytest.approx(2.05)

    await stream._handle_message({"event": "vad.speech_start", "utterance_idx": 0})
    await stream._handle_message({"event": "vad.speech_end", "utterance_idx": 0})
    final: dict[str, Any] = {"event": "transcript.final", "text": "hello", "language": "en-IN"}
    if server_times:
        final |= {"start_s": 1.25, "end_s": 2.05}
    await stream._handle_message(final)

    speech = stream._event_ch.events[-1].alternatives[0]
    if server_times:
        # input time 1.2 is 0.2 s into the second of input after the gap
        assert speech.start_time == pytest.approx(input_ends - 0.8, abs=1e-3)
    assert speech.end_time == pytest.approx(input_ends, abs=1e-3)
    stream._input_ch.close()
    await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.virtual_time
async def test_keepalive_stays_quiet_while_audio_flows() -> None:
    stream = _keepalive_stream()
    ws, audio, _ = _keepalive_ws()
    task = asyncio.create_task(stream._process_audio(ws))
    frame = stt_streaming.rtc.AudioFrame(
        data=bytes(1600), sample_rate=16000, num_channels=1, samples_per_channel=800
    )
    for _ in range(6):
        stream._input_ch.send_nowait(frame)
        await asyncio.sleep(stt_streaming.KEEPALIVE_INTERVAL_S / 2)

    assert bytes(1600) * 6 == b"".join(audio)  # only the pushed audio, no extra silence
    stream._input_ch.close()
    await asyncio.wait_for(task, timeout=1.0)


class _ClockWS:
    """Scripted Sarvam socket whose clock is the seconds of audio it has received."""

    def __init__(self, send_delay: float = 0.0) -> None:
        self.closed = False
        self.close_code: int | None = None
        self.received = 0.0
        self._send_delay = send_delay
        self._inbox: asyncio.Queue[Any] = asyncio.Queue()

    async def send_bytes(self, payload: bytes) -> None:
        if self._send_delay:
            await asyncio.sleep(self._send_delay)
        self.received += len(payload) / 2 / 16000

    async def send_str(self, payload: str) -> None:
        return None

    async def receive(self) -> Any:
        return await self._inbox.get()

    async def ping(self, *_: object) -> None:
        self._inbox.put_nowait(
            stt_streaming.aiohttp.WSMessage(stt_streaming.aiohttp.WSMsgType.PONG, b"", None)
        )

    async def pong(self, *_: object) -> None:
        return None

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._inbox.put_nowait(
                stt_streaming.aiohttp.WSMessage(stt_streaming.aiohttp.WSMsgType.CLOSED, None, None)
            )

    def emit(self, **event: Any) -> None:
        self._inbox.put_nowait(
            stt_streaming.aiohttp.WSMessage(
                stt_streaming.aiohttp.WSMsgType.TEXT, json.dumps(event), None
            )
        )

    def emit_utterance(
        self, start_s: float | None, end_s: float | None, *, final_first: bool = False
    ) -> None:
        """Script one utterance, with Sarvam's times when given."""
        final: dict[str, Any] = {"event": "transcript.final", "utterance_idx": 0, "text": "हाँ"}
        if start_s is not None and end_s is not None:
            final.update(start_s=start_s, end_s=end_s)
        self.emit(event="vad.speech_start", utterance_idx=0)
        if final_first:
            self.emit(**final)
        self.emit(event="vad.speech_end", utterance_idx=0)
        if not final_first:
            self.emit(**final)


class _ClockSession:
    def __init__(self, send_delay: float = 0.0, connect_delay: float = 0.0) -> None:
        self.sockets: list[_ClockWS] = []
        self._send_delay = send_delay
        self._connect_delay = connect_delay

    async def ws_connect(self, *_: object, **__: object) -> _ClockWS:
        await asyncio.sleep(self._connect_delay)
        ws = _ClockWS(self._send_delay)
        self.sockets.append(ws)
        return ws


def _speech_frame(ms: int = 20) -> stt_streaming.rtc.AudioFrame:
    samples = 16 * ms
    return stt_streaming.rtc.AudioFrame(
        data=np.full(samples, 1000, dtype=np.int16).tobytes(),
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=samples,
    )


async def _speak(stream: stt_streaming.RealtimeSpeechStream, seconds: float) -> None:
    """Push audio the way a live track does: each 20 ms frame right after it is captured."""
    for _ in range(round(seconds / 0.02)):
        await asyncio.sleep(0.02)
        stream.push_frame(_speech_frame())


async def _until(predicate: Callable[[], bool]) -> None:
    for _ in range(100_000):
        if predicate():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("condition never became true")


@contextlib.asynccontextmanager
async def _clock_stream(
    session: _ClockSession, *, stt: stt_streaming.STTRealtime | None = None
) -> AsyncIterator[tuple[stt_streaming.RealtimeSpeechStream, list[Any]]]:
    if stt is None:
        stt = stt_streaming.STTRealtime(api_key="sk_test", model="saaras:v4", language="hi-IN")
        stt._session = session  # type: ignore[assignment]
    stream = stt.stream()
    events: list[Any] = []

    async def _collect() -> None:
        async for ev in stream:
            events.append(ev)

    collector = asyncio.create_task(_collect())
    try:
        yield stream, events
    finally:
        await stream.aclose()
        collector.cancel()
        with contextlib.suppress(BaseException):
            await collector


async def _final_speech(events: list[Any]) -> Any:
    def _finals() -> list[Any]:
        return [e for e in events if e.type == stt_streaming.stt.SpeechEventType.FINAL_TRANSCRIPT]

    await _until(lambda: bool(_finals()))
    return _finals()[0].alternatives[0]


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("start_s", "end_s", "start", "end"),
    [
        # speech after keepalive silence: Sarvam's times include it, the input doesn't
        (1.1, 2.1, 71.0, 72.0),
        # an end Sarvam places inside the silence is where the input stopped
        (0.5, 1.05, 0.5, 1.0),
        # a start Sarvam places inside it (VAD pre-roll) is where the input resumed
        (1.07, 2.1, 71.0, 72.0),
    ],
    ids=["after_keepalive", "end_in_keepalive", "start_in_keepalive"],
)
async def test_keepalive_silence_is_removed_from_speech_times(
    start_s: float, end_s: float, start: float, end: float
) -> None:
    # The mute itself isn't on Sarvam's clock either: the base class places the 70 s
    # input gap on the session timeline, so speech after it starts at 71 s.
    session = _ClockSession()
    async with _clock_stream(session) as (stream, events):
        await _speak(stream, 1.0)
        await asyncio.sleep(70.0)  # two keepalives go out during the mute
        await _speak(stream, 1.0)
        ws = session.sockets[0]
        await _until(lambda: ws.received >= 2.1 - 1e-9)
        assert ws.received == pytest.approx(2.1)  # 2 s of input and 0.1 s of keepalive

        ws.emit_utterance(start_s, end_s)
        speech = await _final_speech(events)

        assert speech.start_time == pytest.approx(start, abs=0.03)
        assert speech.end_time == pytest.approx(end, abs=0.03)


@pytest.mark.virtual_time
async def test_keepalive_silence_is_removed_from_the_speech_end_fallback() -> None:
    session = _ClockSession()
    async with _clock_stream(session) as (stream, events):
        await _speak(stream, 1.0)
        await asyncio.sleep(70.0)
        await _speak(stream, 1.0)
        ws = session.sockets[0]
        await _until(lambda: ws.received >= 2.1 - 1e-9)

        ws.emit_utterance(None, None)  # no start_s/end_s: the end is the audio sent
        speech = await _final_speech(events)

        assert speech.end_time == pytest.approx(72.0, abs=0.03)


def test_input_audio_time_skips_keepalive_silence() -> None:
    stream = _make_stream()
    # a keepalive before the first frame, then one after 1 s of input
    stream._keepalive_silence = [(0.0, 0.05), (1.05, 0.05)]

    assert stream._input_audio_time(0.0) == 0.0
    assert stream._input_audio_time(0.03) == pytest.approx(0.0)
    assert stream._input_audio_time(0.55) == pytest.approx(0.5)
    assert stream._input_audio_time(1.05) == pytest.approx(1.0)
    assert stream._input_audio_time(1.08) == pytest.approx(1.0)
    assert stream._input_audio_time(2.1) == pytest.approx(2.0)


# Sarvam's 2-hour session limit (close code 1008)


class _LimitStream:
    """An STTRealtime stream on the local server, with everything it reported."""

    def __init__(self, server: SarvamServer, session: stt_streaming.aiohttp.ClientSession) -> None:
        self.stt = stt_streaming.STTRealtime(
            api_key="sk_test",
            model="saaras:v4",
            language="hi-IN",
            base_url=server.url,
            http_session=session,
        )
        self.errors: list[Any] = []
        self.stt.on("error", self.errors.append)
        self.stream = self.stt.stream()
        self.events: list[Any] = []
        self.done = asyncio.create_task(self._collect())

    async def _collect(self) -> None:
        async for event in self.stream:
            self.events.append(event)

    def types(self) -> list[str]:
        return [e.type.value for e in self.events if e.type.value != "recognition_usage"]

    def usage(self) -> float:
        return sum(
            e.recognition_usage.audio_duration
            for e in self.events
            if e.type.value == "recognition_usage"
        )

    def finals(self) -> list[Any]:
        return [e for e in self.events if e.type.value == "final_transcript"]


@pytest.fixture
async def limit(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[SarvamServer, _LimitStream]]:
    # the tests close connections within milliseconds
    monkeypatch.setattr(_utils, "MIN_SESSION_LIMIT_AGE_S", 0.0)
    async with sarvam_server() as server, stt_streaming.aiohttp.ClientSession() as session:
        opened = _LimitStream(server, session)
        yield server, opened
        opened.done.cancel()
        await asyncio.gather(opened.done, return_exceptions=True)
        await opened.stt.aclose()


def _session_begin(name: str) -> dict[str, Any]:
    return {"event": "session.begin", "session_id": f"s-{name}", "request_id": f"r-{name}"}


def _speech_start(idx: int = 0) -> dict[str, Any]:
    return {"event": "vad.speech_start", "utterance_idx": idx}


def _speech_end(idx: int = 0) -> dict[str, Any]:
    return {"event": "vad.speech_end", "utterance_idx": idx}


def _final(text: str, idx: int = 0, **data: Any) -> dict[str, Any]:
    return {"event": "transcript.final", "utterance_idx": idx, "text": text, **data}


# 100 ms, two full chunks: 3200 bytes
CHUNKS = 3200


async def test_session_limit_while_idle_opens_a_new_session(limit) -> None:
    server, opened = limit
    first = await server.connection(0)
    await first.send(_session_begin("one"))
    opened.stream.push_frame(_speech_frame(100))
    await until(lambda: len(first.audio) == CHUNKS)
    await first.send(_speech_start(), _final("हाँ", start_s=0.0, end_s=0.1), _speech_end())
    await until(lambda: len(opened.types()) == 3)

    await first.close()
    second = await server.connection(1)
    await second.send(_session_begin("two"))
    opened.stream.push_frame(_speech_frame(100))
    await until(lambda: len(second.audio) == CHUNKS)
    await second.send(_speech_start(), _final("नमस्ते", start_s=0.02, end_s=0.1), _speech_end())
    await until(lambda: len(opened.types()) == 6)

    turn = ["start_of_speech", "end_of_speech", "final_transcript"]
    assert opened.types() == turn * 2
    assert [final.request_id for final in opened.finals()] == ["r-one", "r-two"]
    # Sarvam's clock restarted; the times stay on the stream's timeline
    speech = opened.finals()[1].alternatives[0]
    assert speech.end_time == pytest.approx(opened.stream.start_time_offset + 0.1)

    await second.send({"event": "session.end", "audio_duration_s": 0.1})
    await until(lambda: opened.stream._server_audio_duration_reported)
    await until(lambda: opened.usage() > 0.15)
    assert opened.usage() == pytest.approx(0.2)  # each session's audio is counted once
    assert opened.errors == []
    assert len(server.connections) == 2


async def test_session_limit_mid_utterance_ends_the_turn_once(limit) -> None:
    server, opened = limit
    first = await server.connection(0)
    await first.send(_speech_start())
    await until(lambda: opened.types() == ["start_of_speech"])

    await first.close()
    second = await server.connection(1)
    await second.send(_speech_start(), _speech_end(), _final("नमस्ते"))
    await until(lambda: len(opened.types()) == 5)
    turn = ["start_of_speech", "end_of_speech"]
    assert opened.types() == turn + turn + ["final_transcript"]
    assert opened.errors == []


async def test_session_limit_during_the_last_write_sends_it_on_a_new_session(limit) -> None:
    server, opened = limit
    first = await server.connection(0)
    send = opened.stream._safe_send_bytes
    stalled = asyncio.Event()

    async def stall_on_first_session(ws: Any, payload: bytes) -> bool:
        if len(server.connections) == 1:
            stalled.set()
            await asyncio.Event().wait()
        return await send(ws, payload)

    opened.stream._safe_send_bytes = stall_on_first_session
    opened.stream.push_frame(_speech_frame(30))
    opened.stream.end_input()
    await asyncio.wait_for(stalled.wait(), timeout=2)

    await first.close()
    second = await server.connection(1)
    await until(lambda: {"event": "end"} in second.events)
    assert len(second.audio) == 960
    # the new session's clock starts at the unsent audio, not after it
    assert opened.stream._connection_clock._start_position == pytest.approx(0.0)
    assert opened.errors == []


async def test_session_limit_before_the_last_final_is_an_error(limit) -> None:
    server, opened = limit
    first = await server.connection(0)
    await first.send(_speech_start(), _speech_end())  # the final follows the speech end
    await until(lambda: opened.types() == ["start_of_speech", "end_of_speech"])
    opened.stream.end_input()
    await until(lambda: {"event": "end"} in first.events)

    # the final is lost with the session, so the stream can't end as if it were complete
    await first.close()
    with pytest.raises(WebSocketCloseError, match="Session time limit exceeded"):
        await asyncio.wait_for(opened.done, timeout=2)
    assert [error.recoverable for error in opened.errors] == [False]


async def test_session_limit_with_only_an_earlier_final_is_an_error(limit) -> None:
    server, opened = limit
    first = await server.connection(0)
    # the first turn's final comes after the second turn has started
    await first.send(_speech_start(0), _speech_end(0), _speech_start(1), _final("हाँ", 0))
    await first.send(_speech_end(1))
    await until(lambda: opened.types().count("end_of_speech") == 2)
    opened.stream.end_input()
    await until(lambda: {"event": "end"} in first.events)

    await first.close()
    with pytest.raises(WebSocketCloseError, match="Session time limit exceeded"):
        await asyncio.wait_for(opened.done, timeout=2)
    assert [error.recoverable for error in opened.errors] == [False]


@pytest.mark.parametrize("answered", [1, 2])
async def test_session_limit_counts_each_manual_turns_final(limit, answered: int) -> None:
    server, opened = limit
    first = await server.connection(0)
    opened.stream._active_endpointing = opened.stream._opts.endpointing = "manual"
    for _ in range(2):  # the second turn starts before the first one's final
        opened.stream.push_frame(_speech_frame(100))
        opened.stream.flush()
    opened.stream.end_input()
    await until(lambda: {"event": "end"} in first.events)
    for idx in range(answered):
        await first.send(_final("हाँ", idx))
    await until(lambda: len(opened.finals()) == answered)

    await first.close()
    if answered == 2:
        await asyncio.wait_for(opened.done, timeout=2)
        assert opened.errors == []
    else:
        with pytest.raises(WebSocketCloseError, match="Session time limit exceeded"):
            await asyncio.wait_for(opened.done, timeout=2)


async def test_session_end_before_a_manual_turns_first_frame_keeps_the_frame(limit) -> None:
    server, opened = limit
    first = await server.connection(0)
    await until(lambda: opened.stream._ws is not None)
    opened.stream._active_endpointing = opened.stream._opts.endpointing = "manual"
    send = opened.stream._safe_send_str

    async def end_session_during_speech_start(ws: Any, payload: dict[str, Any]) -> bool:
        sent = await send(ws, payload)
        if payload == {"event": "speech_start"} and len(server.connections) == 1:
            await first.send({"event": "session.end", "audio_duration_s": 0.0})
            await until(lambda: opened.stream._session_ended)
        return sent

    opened.stream._safe_send_str = end_session_during_speech_start
    opened.stream.push_frame(_speech_frame(100))
    await until(lambda: opened.stream._session_ended)
    await first.close()

    second = await server.connection(1)
    await until(lambda: len(second.audio) == CHUNKS)
    assert first.audio == b""
    assert opened.errors == []


async def test_session_limit_after_the_last_final_ends_cleanly(limit) -> None:
    server, opened = limit
    first = await server.connection(0)
    await first.send(_speech_start(), _speech_end(), _final(""))  # an empty final settles it too
    await until(lambda: opened.types() == ["start_of_speech", "end_of_speech"])
    opened.stream.end_input()
    await until(lambda: {"event": "end"} in first.events)

    await first.close()
    await asyncio.wait_for(opened.done, timeout=2)
    assert opened.errors == []
    assert len(server.connections) == 1


async def test_another_1008_close_is_still_an_error(limit) -> None:
    server, opened = limit
    await (await server.connection(0)).close("No audio received for 60 seconds")
    with pytest.raises(WebSocketCloseError) as excinfo:
        await asyncio.wait_for(opened.done, timeout=2)
    assert excinfo.value.close_code == 1008
    assert [error.recoverable for error in opened.errors] == [False]
    assert len(server.connections) == 1


async def test_session_limit_on_a_new_session_is_an_error(
    limit, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_utils, "MIN_SESSION_LIMIT_AGE_S", 10.0)
    server, opened = limit
    first = await server.connection(0)
    await until(lambda: opened.stream._connected_at > 0)
    opened.stream._connected_at -= 7200  # only the first session is 2 hours old
    server.close_at_once = True
    await first.close()

    with pytest.raises(WebSocketCloseError, match="Session time limit exceeded"):
        await asyncio.wait_for(opened.done, timeout=2)
    assert [error.recoverable for error in opened.errors] == [False]
    assert len(server.connections) == 2
