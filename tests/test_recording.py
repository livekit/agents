from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import ssl
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from google.rpc import error_details_pb2, status_pb2

from livekit.agents import Agent, AgentSession
from livekit.agents.llm import (
    AgentHandoff,
    ChatContext,
    ChatMessage,
    FunctionCall,
    FunctionCallOutput,
)
from livekit.agents.metrics import LLMModelUsage
from livekit.agents.observability import Tagger
from livekit.agents.telemetry import session_context
from livekit.agents.telemetry.traces import _upload_session_report
from livekit.agents.voice.agent_session import (
    _RECORDING_ALL_OFF,
    _RECORDING_ALL_ON,
    RecordingOptions,
)
from livekit.agents.voice.events import CloseEvent, CloseReason, ConversationItemAddedEvent
from livekit.agents.voice.report import SessionReport
from livekit.protocol import metrics as proto_metrics

from .fake_io import FakeAudioInput, FakeAudioOutput, FakeTextOutput
from .fake_llm import FakeLLM
from .fake_stt import FakeSTT
from .fake_tts import FakeTTS
from .fake_vad import FakeVAD

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_AGENT_SESSION_MOD = "livekit.agents.voice.agent_session"
_TRACES_MOD = "livekit.agents.telemetry.traces"


class SimpleAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You are a test agent.")


def _create_simple_session() -> AgentSession:
    """Create a minimal AgentSession without TranscriptSynchronizer to avoid leaked tasks."""
    session = AgentSession[None](
        vad=FakeVAD(fake_user_speeches=[], min_silence_duration=0.5, min_speech_duration=0.05),
        stt=FakeSTT(fake_user_speeches=[]),
        llm=FakeLLM(fake_responses=[]),
        tts=FakeTTS(fake_responses=[]),
    )
    session.input.audio = FakeAudioInput()
    session.output.audio = FakeAudioOutput()
    session.output.transcription = FakeTextOutput()
    return session


async def _cleanup(session: AgentSession) -> None:
    """Drain and close a session, suppressing errors from missing context."""
    with contextlib.suppress(RuntimeError):
        await session.drain()
    await session.aclose()


def _make_mock_job_ctx(enable_recording: bool = True) -> MagicMock:
    """Build a mock JobContext with the fields that agent_session.start() accesses."""
    mock_ctx = MagicMock()
    mock_ctx.job.enable_recording = enable_recording
    mock_ctx.job.id = "test-job-id"
    mock_ctx.job.room.sid = "test-room-sid"
    mock_ctx.job.agent_name = "test-agent"
    mock_ctx.room.name = "test-room"
    mock_ctx._primary_agent_session = None
    mock_ctx._redaction_enabled = False
    mock_ctx.session_directory = Path("/tmp/test-session")
    return mock_ctx


@contextlib.contextmanager
def _patch_job_ctx(
    mock_ctx: MagicMock, *, patch_recorder: bool = False
) -> Iterator[MagicMock | None]:
    """Patch get_job_context and optionally RecorderIO.

    Yields the mocked RecorderIO class when patch_recorder=True (so a test can assert on its
    constructor args via mock_cls.call_args), otherwise None.
    """
    with patch(f"{_AGENT_SESSION_MOD}.get_job_context", return_value=mock_ctx):
        if patch_recorder:
            with patch(f"{_AGENT_SESSION_MOD}.RecorderIO") as mock_cls:
                recorder = MagicMock()
                recorder.record_input.side_effect = lambda x: x
                recorder.record_output.side_effect = lambda x: x
                recorder.start = AsyncMock()
                recorder.aclose = AsyncMock()
                # as a real one reads once aclose() has finished
                recorder.recording = False
                mock_cls.return_value = recorder
                yield mock_cls
        else:
            yield None


def _make_mock_report(recording_options: RecordingOptions | None = None) -> MagicMock:
    """Create a minimal mock SessionReport for upload tests."""
    report = MagicMock()
    report.job_id = "job-1"
    report.room_id = "room-1"
    report.room = "test-room"
    report.events = []
    report.chat_history.items = []
    report.chat_history.to_dict.return_value = {"items": []}
    report.audio_recording_path = None
    report.audio_recording_started_at = None
    report.duration = 10.0
    report.sdk_version = "1.0.0"
    report.started_at = 1000.0
    report.timestamp = 1010.0
    report.options = MagicMock()
    report.options.recording_options = recording_options or _RECORDING_ALL_ON.copy()
    # a fresh dict per call: the session summary edits the one it gets
    report.to_dict.side_effect = lambda **_: {
        "job_id": "job-1",
        "audio_recording_path": None,
        "usage": None,
    }
    return report


def _make_mock_tagger(
    *, evaluations: list | None = None, outcome_reason: str | None = None
) -> MagicMock:
    mock = MagicMock()
    mock.evaluations = evaluations or []
    mock.outcome_reason = outcome_reason
    mock.tags = set()
    mock._tags = {}
    mock.outcome = "pass" if outcome_reason else None
    return mock


def _make_mock_http() -> MagicMock:
    """Create a mock aiohttp.ClientSession with async post."""
    mock_resp = AsyncMock()
    mock_resp.status = 200
    mock_resp.raise_for_status = MagicMock()
    mock_http = MagicMock(spec=aiohttp.ClientSession)
    mock_post_cm = AsyncMock()
    mock_post_cm.__aenter__.return_value = mock_resp
    mock_http.post.return_value = mock_post_cm
    return mock_http


def _observability_endpoint_arg(func: Any) -> dict[str, str]:
    """Build endpoint kwargs for old/new telemetry function signatures."""
    if "observability_url" in inspect.signature(func).parameters:
        return {"observability_url": "https://test.livekit.cloud"}
    return {"cloud_hostname": "test.livekit.cloud"}


def _stub_access_token(mock_at: MagicMock) -> None:
    """Make a patched api.AccessToken produce a fixed JWT."""
    mock_token = MagicMock()
    mock_token.with_observability_grants.return_value = mock_token
    mock_token.with_ttl.return_value = mock_token
    mock_token.to_jwt.return_value = "test-jwt"
    mock_at.return_value = mock_token


@contextlib.contextmanager
def _patch_upload_deps() -> Iterator[MagicMock]:
    """Patch OTel logger provider and AccessToken. Yields the mock logger for assertions."""
    mock_logger = MagicMock()
    with (
        patch(f"{_TRACES_MOD}.get_logger_provider") as mock_glp,
        patch(f"{_TRACES_MOD}.api.AccessToken") as mock_at,
    ):
        provider = mock_glp.return_value
        provider.get_logger.return_value = mock_logger
        mock_logger.provider = provider
        _stub_access_token(mock_at)
        yield mock_logger


@contextlib.contextmanager
def _fresh_telemetry_state() -> Iterator[None]:
    """Swap in a fresh _CloudTelemetry and restore process-wide telemetry state.

    _setup_cloud_tracer / _shutdown_telemetry mutate process-lifetime state (the
    singleton, the _DynamicTracer provider slot, the root logger); tests must not
    leak it into each other.
    """
    from livekit.agents.telemetry import traces as traces_mod

    prev_cloud = traces_mod._cloud
    prev_provider = traces_mod.tracer._tracer_provider
    traces_mod._cloud = traces_mod._CloudTelemetry()
    try:
        yield
    finally:
        if (handler := traces_mod._cloud.log_handler) is not None:
            logging.getLogger().removeHandler(handler)
        traces_mod._cloud = prev_cloud
        traces_mod.tracer.set_provider(prev_provider)


@contextlib.contextmanager
def _stub_cloud_tracer_deps() -> Iterator[SimpleNamespace]:
    """Fresh telemetry state with auth, the OTLP exporters, the batch processors,
    and the set-once OTel logger/meter globals stubbed out, so tests never touch
    the network or the real process globals."""
    from opentelemetry.metrics._internal import _ProxyMeterProvider

    # stateful stand-ins for the set-once OTel globals; tests can pre-seed these
    # with an "integrator" provider
    meter_state: dict[str, Any] = {"provider": _ProxyMeterProvider()}
    logger_state: dict[str, Any] = {"provider": MagicMock()}  # not an SDK LoggerProvider

    with (
        _fresh_telemetry_state(),
        patch(f"{_TRACES_MOD}.api.AccessToken") as mock_at,
        patch(f"{_TRACES_MOD}.OTLPSpanExporter") as mock_span_exporter,
        patch(f"{_TRACES_MOD}.OTLPLogExporter") as mock_log_exporter,
        patch(f"{_TRACES_MOD}.OTLPMetricExporter") as mock_metric_exporter,
        patch(f"{_TRACES_MOD}.BatchSpanProcessor") as mock_span_batch,
        patch(f"{_TRACES_MOD}.BatchLogRecordProcessor") as mock_log_batch,
        patch(f"{_TRACES_MOD}.PeriodicExportingMetricReader"),
        patch(f"{_TRACES_MOD}.SdkMeterProvider") as mock_meter_provider_cls,
        patch(
            f"{_TRACES_MOD}.get_logger_provider",
            side_effect=lambda: logger_state["provider"],
        ),
        patch(
            f"{_TRACES_MOD}.set_logger_provider",
            side_effect=lambda p: logger_state.__setitem__("provider", p),
        ) as mock_set_logger_provider,
        patch(
            f"{_TRACES_MOD}.metrics_api.get_meter_provider",
            side_effect=lambda: meter_state["provider"],
        ),
        patch(
            f"{_TRACES_MOD}.metrics_api.set_meter_provider",
            side_effect=lambda p: meter_state.__setitem__("provider", p),
        ) as mock_set_meter_provider,
        patch(f"{_TRACES_MOD}.atexit"),
    ):
        _stub_access_token(mock_at)
        yield SimpleNamespace(
            span_exporter=mock_span_exporter,
            log_exporter=mock_log_exporter,
            metric_exporter=mock_metric_exporter,
            span_batch=mock_span_batch,
            log_batch=mock_log_batch,
            meter_provider_cls=mock_meter_provider_cls,
            set_logger_provider=mock_set_logger_provider,
            set_meter_provider=mock_set_meter_provider,
            meter_state=meter_state,
            logger_state=logger_state,
        )


def _setup_cloud_tracer_for_job(job_id: str = "job-1", **kwargs: Any) -> None:
    from livekit.agents.telemetry.traces import _setup_cloud_tracer

    params: dict[str, Any] = {
        "room_id": "room-1",
        "job_id": job_id,
        **_observability_endpoint_arg(_setup_cloud_tracer),
        "enable_traces": True,
        "enable_logs": True,
    }
    params.update(kwargs)
    _setup_cloud_tracer(**params)


async def _call_upload(
    report: MagicMock,
    *,
    tagger: MagicMock | None = None,
    http_session: MagicMock | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Call _upload_session_report with sensible defaults."""
    await _upload_session_report(
        agent_name="test-agent",
        **_observability_endpoint_arg(_upload_session_report),
        report=report,
        tagger=tagger or _make_mock_tagger(),
        http_session=http_session or _make_mock_http(),
        metadata=metadata,
    )


def _get_multipart_part_names(mp_writer: aiohttp.MultipartWriter) -> list[str]:
    """Extract part names from a MultipartWriter."""
    names = []
    for payload, _enc, _te in mp_writer._parts:
        cd = payload.headers.get("Content-Disposition", "")
        for name in ("header", "chat_history", "audio"):
            if f'name="{name}"' in cd:
                names.append(name)
    return names


def _get_multipart_parts(mp_writer: aiohttp.MultipartWriter) -> dict[str, Any]:
    parts = {}
    for payload, _enc, _te in mp_writer._parts:
        cd = payload.headers.get("Content-Disposition", "")
        for name in ("header", "chat_history", "audio"):
            if f'name="{name}"' in cd:
                parts[name] = payload
    return parts


def _retry_info_body(delay_seconds: int = 0) -> bytes:
    retry_info = error_details_pb2.RetryInfo()
    retry_info.retry_delay.seconds = delay_seconds
    status = status_pb2.Status()
    status.details.add().Pack(retry_info)
    return status.SerializeToString()


# ---------------------------------------------------------------------------
# Group 1: RecordingOptions normalization (no JobContext)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "record, expected",
    [
        pytest.param(True, _RECORDING_ALL_ON, id="record=True"),
        pytest.param(False, _RECORDING_ALL_OFF, id="record=False"),
        pytest.param(
            {"audio": False},
            {
                "audio": False,
                "traces": True,
                "logs": True,
                "transcript": True,
                "redaction": False,
            },
            id="partial",
        ),
        pytest.param(
            {"redaction": True},
            {
                "audio": True,
                "traces": True,
                "logs": True,
                "transcript": True,
                "redaction": True,
            },
            id="redaction",
        ),
    ],
)
async def test_record_normalization(
    record: bool | RecordingOptions, expected: RecordingOptions
) -> None:
    session = _create_simple_session()
    await session.start(SimpleAgent(), record=record)
    assert session.options.recording_options == expected
    await _cleanup(session)


async def test_record_not_given_without_job_ctx() -> None:
    """When record is omitted and no JobContext is available, all options should be False."""
    session = _create_simple_session()
    await session.start(SimpleAgent())
    assert session.options.recording_options == _RECORDING_ALL_OFF
    await _cleanup(session)


# ---------------------------------------------------------------------------
# Group 2: init_recording() interaction with mock JobContext
# ---------------------------------------------------------------------------


async def test_init_recording_called_with_options() -> None:
    """init_recording should be called with the correct RecordingOptions."""
    session = _create_simple_session()
    mock_ctx = _make_mock_job_ctx()
    custom: RecordingOptions = {
        "audio": True,
        "traces": True,
        "logs": False,
        "transcript": True,
        "redaction": True,
    }

    with _patch_job_ctx(mock_ctx, patch_recorder=True):
        await session.start(SimpleAgent(), record=custom)

    # _resolve_recording_options merges with defaults, so the result should match
    mock_ctx._init_recording.assert_called_once()
    assert mock_ctx._init_recording.call_args[0][0] == {
        "audio": True,
        "traces": True,
        "logs": False,
        "transcript": True,
        "redaction": True,
    }
    await _cleanup(session)


@pytest.mark.parametrize("job_redaction", [False, True])
@pytest.mark.parametrize("session_redaction", [False, True])
async def test_session_redaction_uses_resolved_job_state(
    job_redaction: bool, session_redaction: bool
) -> None:
    session = _create_simple_session()
    mock_ctx = _make_mock_job_ctx()
    mock_ctx.job.enable_redaction = True
    mock_ctx._redaction_enabled = job_redaction

    with _patch_job_ctx(mock_ctx):
        await session.start(
            SimpleAgent(), record={**_RECORDING_ALL_OFF, "redaction": session_redaction}
        )

    assert session._redaction_enabled is (job_redaction or session_redaction)
    await _cleanup(session)


async def test_init_recording_called_even_when_all_false() -> None:
    """init_recording is always called when job context exists (evals need OTel infrastructure)."""
    session = _create_simple_session()
    mock_ctx = _make_mock_job_ctx()

    with _patch_job_ctx(mock_ctx):
        await session.start(SimpleAgent(), record=False)

    mock_ctx._init_recording.assert_called_once()
    assert mock_ctx._init_recording.call_args[0][0] == _RECORDING_ALL_OFF
    await _cleanup(session)


async def test_init_recording_defers_to_job_enable_recording() -> None:
    """When record= is omitted, the value should come from job.enable_recording."""
    session = _create_simple_session()
    mock_ctx = _make_mock_job_ctx(enable_recording=True)

    with _patch_job_ctx(mock_ctx, patch_recorder=True):
        await session.start(SimpleAgent())

    mock_ctx._init_recording.assert_called_once()
    assert mock_ctx._init_recording.call_args[0][0] == _RECORDING_ALL_ON
    await _cleanup(session)


async def test_init_recording_called_when_job_recording_disabled() -> None:
    """init_recording should be called even when job.enable_recording=False (evals need it)."""
    session = _create_simple_session()
    mock_ctx = _make_mock_job_ctx(enable_recording=False)

    with _patch_job_ctx(mock_ctx):
        await session.start(SimpleAgent())

    mock_ctx._init_recording.assert_called_once()
    assert session.options.recording_options == _RECORDING_ALL_OFF
    await _cleanup(session)


# ---------------------------------------------------------------------------
# Group 3: _upload_session_report() conditional upload
# ---------------------------------------------------------------------------


async def test_upload_returns_early_when_none() -> None:
    """When all options are False, no HTTP request and no session report log should be made."""
    report = _make_mock_report(
        {"audio": False, "traces": False, "logs": False, "transcript": False, "redaction": True}
    )
    mock_http = MagicMock(spec=aiohttp.ClientSession)
    mock_http.post = MagicMock()

    with _patch_upload_deps() as mock_logger:
        await _call_upload(report, http_session=mock_http)

    mock_http.post.assert_not_called()
    for call in mock_logger.emit.call_args_list:
        assert call.kwargs.get("body") != "session report"


async def test_upload_transcript_only() -> None:
    """When transcript=True and audio=False, upload should include header + chat_history."""
    report = _make_mock_report({"audio": False, "traces": False, "logs": False, "transcript": True})
    mock_http = _make_mock_http()

    with _patch_upload_deps():
        await _call_upload(report, http_session=mock_http)

    mock_http.post.assert_called_once()
    mp_writer = mock_http.post.call_args.kwargs.get("data") or mock_http.post.call_args[1]["data"]
    part_names = _get_multipart_part_names(mp_writer)
    assert "header" in part_names
    assert "chat_history" in part_names
    assert "audio" not in part_names


@pytest.fixture
def job_token_source(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The observability token of the job, as telemetry reads it in token mode."""
    tokens: dict[str, str] = {"token": "job-token"}
    monkeypatch.setattr(
        f"{_TRACES_MOD}._job_token_sources", {"AJ_job": lambda: tokens.get("token")}
    )
    return tokens


@pytest.mark.usefixtures("job_token_source")
@pytest.mark.parametrize("token_mode", [True, False], ids=["token_mode", "key_mode"])
async def test_upload_authorization(token_mode: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Token mode sends the job's token; with a key and secret the upload signs one."""
    monkeypatch.setenv("LIVEKIT_TOKEN", "worker-token")
    monkeypatch.setenv("LIVEKIT_API_KEY", "" if token_mode else "devkey")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "" if token_mode else "secret")
    report = _make_mock_report({"audio": False, "traces": False, "logs": False, "transcript": True})
    mock_http = _make_mock_http()

    with _patch_upload_deps():
        if token_mode:
            # nothing is signed: an AccessToken without a key and secret may raise
            with patch(f"{_TRACES_MOD}.api.AccessToken", side_effect=ValueError):
                await _call_upload(report, http_session=mock_http)
        else:
            await _call_upload(report, http_session=mock_http)

    authorization = mock_http.post.call_args.kwargs["headers"]["Authorization"]
    assert authorization == ("Bearer job-token" if token_mode else "Bearer test-jwt")


@pytest.mark.usefixtures("job_token_source")
@pytest.mark.parametrize("token_mode", [True, False], ids=["token_mode", "key_mode"])
def test_telemetry_auth_header(token_mode: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.agents.telemetry.traces import _AuthHeaderProvider

    monkeypatch.setenv("LIVEKIT_TOKEN", "worker-token")
    monkeypatch.setenv("LIVEKIT_API_KEY", "" if token_mode else "devkey")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "" if token_mode else "secret")
    with patch(f"{_TRACES_MOD}.api.AccessToken") as mock_at:
        _stub_access_token(mock_at)
        headers = _AuthHeaderProvider()()

    assert headers == {"Authorization": "Bearer job-token" if token_mode else "Bearer test-jwt"}


def test_telemetry_auth_header_follows_the_job_token(
    job_token_source: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A token the job renewed after the provider was created is sent on the next export,
    and the worker token never is."""
    from livekit.agents.telemetry.traces import _AuthHeaderProvider

    monkeypatch.setenv("LIVEKIT_TOKEN", "worker-token")
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)
    provider = _AuthHeaderProvider()
    assert provider() == {"Authorization": "Bearer job-token"}

    job_token_source["token"] = "renewed-job-token"
    assert provider() == {"Authorization": "Bearer renewed-job-token"}

    job_token_source.clear()
    with pytest.raises(RuntimeError, match="no observability token"):
        provider()


async def test_upload_uses_extended_timeout() -> None:
    report = _make_mock_report({"audio": False, "traces": False, "logs": False, "transcript": True})
    mock_http = _make_mock_http()

    with _patch_upload_deps():
        await _call_upload(report, http_session=mock_http)

    timeout = mock_http.post.call_args.kwargs["timeout"]
    assert timeout.total == 900
    assert timeout.sock_connect == 30


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(aiohttp.ConnectionTimeoutError("connect timed out"), id="connect-timeout"),
        pytest.param(
            aiohttp.ClientConnectorError(MagicMock(), OSError("connection failed")),
            id="connector-error",
        ),
    ],
)
async def test_upload_retries_connection_failure(error: Exception) -> None:
    report = _make_mock_report({"audio": False, "traces": False, "logs": False, "transcript": True})
    failure_cm = AsyncMock()
    failure_cm.__aenter__.side_effect = error

    success_resp = AsyncMock()
    success_resp.status = 200
    success_cm = AsyncMock()
    success_cm.__aenter__.return_value = success_resp

    mock_http = MagicMock(spec=aiohttp.ClientSession)
    mock_http.post.side_effect = [failure_cm, success_cm]

    with (
        _patch_upload_deps(),
        patch(f"{_TRACES_MOD}._recording_upload_retry_delay", return_value=0.0),
    ):
        await _call_upload(report, http_session=mock_http)

    assert mock_http.post.call_count == 2


async def test_upload_retries_response_with_retry_info() -> None:
    report = _make_mock_report({"audio": False, "traces": False, "logs": False, "transcript": True})
    retry_resp = AsyncMock()
    retry_resp.status = 503
    retry_resp.read.return_value = _retry_info_body()
    retry_cm = AsyncMock()
    retry_cm.__aenter__.return_value = retry_resp

    success_resp = AsyncMock()
    success_resp.status = 200
    success_cm = AsyncMock()
    success_cm.__aenter__.return_value = success_resp

    mock_http = MagicMock(spec=aiohttp.ClientSession)
    mock_http.post.side_effect = [retry_cm, success_cm]

    with _patch_upload_deps():
        await _call_upload(report, http_session=mock_http)

    assert mock_http.post.call_count == 2


async def test_upload_does_not_retry_response_without_retry_info() -> None:
    report = _make_mock_report({"audio": False, "traces": False, "logs": False, "transcript": True})
    response_error = aiohttp.ClientResponseError(
        MagicMock(), (), status=503, message="service unavailable"
    )
    response = AsyncMock()
    response.status = 503
    response.read.return_value = b""
    response.raise_for_status = MagicMock(side_effect=response_error)
    response_cm = AsyncMock()
    response_cm.__aenter__.return_value = response
    mock_http = MagicMock(spec=aiohttp.ClientSession)
    mock_http.post.return_value = response_cm

    with _patch_upload_deps(), pytest.raises(aiohttp.ClientResponseError) as exc_info:
        await _call_upload(report, http_session=mock_http)

    assert exc_info.value.status == 503
    assert mock_http.post.call_count == 1


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(asyncio.TimeoutError("upload timed out"), id="total-timeout"),
        pytest.param(aiohttp.ServerDisconnectedError("response lost"), id="disconnected"),
        pytest.param(
            aiohttp.ClientConnectorSSLError(MagicMock(), ssl.SSLError("TLS failed")),
            id="tls-error",
        ),
    ],
)
async def test_upload_does_not_retry_ambiguous_or_tls_failure(error: Exception) -> None:
    report = _make_mock_report({"audio": False, "traces": False, "logs": False, "transcript": True})
    failure_cm = AsyncMock()
    failure_cm.__aenter__.side_effect = error
    mock_http = MagicMock(spec=aiohttp.ClientSession)
    mock_http.post.return_value = failure_cm

    with _patch_upload_deps(), pytest.raises(type(error)):
        await _call_upload(report, http_session=mock_http)

    assert mock_http.post.call_count == 1


async def test_upload_stops_after_connection_retries_are_exhausted() -> None:
    report = _make_mock_report({"audio": False, "traces": False, "logs": False, "transcript": True})
    timeout_cm = AsyncMock()
    timeout_cm.__aenter__.side_effect = aiohttp.ConnectionTimeoutError("connect timed out")
    mock_http = MagicMock(spec=aiohttp.ClientSession)
    mock_http.post.return_value = timeout_cm

    with (
        _patch_upload_deps(),
        patch(f"{_TRACES_MOD}._recording_upload_retry_delay", return_value=0.0),
        pytest.raises(aiohttp.ConnectionTimeoutError, match="connect timed out"),
    ):
        await _call_upload(report, http_session=mock_http)

    assert mock_http.post.call_count == 4


async def test_upload_session_report_sent_without_transcript() -> None:
    """Session report log should be emitted even when transcript=False, if other options are on."""
    report = _make_mock_report({"audio": True, "traces": True, "logs": False, "transcript": False})
    mock_http = _make_mock_http()

    with _patch_upload_deps() as mock_logger:
        await _call_upload(report, http_session=mock_http)

    bodies = [c.kwargs.get("body") for c in mock_logger.emit.call_args_list]
    assert "session report" in bodies
    assert "chat item" not in bodies


async def test_upload_session_report_marks_stt_keyterms_as_pii() -> None:
    report = _make_mock_report({"audio": False, "traces": True, "logs": False, "transcript": False})
    stt_context_options = {
        "keyterms": ["Acme Corp"],
        "keyterm_detection": {"enabled": False},
        "forward_chat_context": True,
    }
    report.options.stt_context_options = stt_context_options

    with _patch_upload_deps() as mock_logger:
        await _call_upload(report)

    session_report_call = next(
        c for c in mock_logger.emit.call_args_list if c.kwargs.get("body") == "session report"
    )
    serialized_stt_options = session_report_call.kwargs["attributes"]["session.options"][
        "stt_context_options"
    ]
    assert serialized_stt_options["lk.pii.keyterms"] == ["Acme Corp"]
    assert "keyterms" not in serialized_stt_options
    assert stt_context_options["keyterms"] == ["Acme Corp"]


async def test_upload_session_report_with_tool_call() -> None:
    # livekit-protocol 1.1.28 added FunctionCall.extra, and agents 1.7.0-1.8.8 copied the
    # SDK's nested extra into it: every report with a tool call failed to upload
    report = _make_mock_report({"audio": False, "traces": False, "logs": False, "transcript": True})
    call = FunctionCall(
        call_id="call-1",
        name="lookup",
        arguments="{}",
        extra={"google": {"thought_signature": b"sig"}, "__livekit_agents_tool_non_blocking": True},
    )
    output = FunctionCallOutput(call_id="call-1", name="lookup", output="ok", is_error=False)
    report.chat_history.items = [call, output]

    with _patch_upload_deps() as mock_logger:
        await _call_upload(report, http_session=_make_mock_http())

    items = [
        c.kwargs["attributes"]["chat.item"]
        for c in mock_logger.emit.call_args_list
        if c.kwargs.get("body") == "chat item"
    ]
    assert items[0]["function_call"]["name"] == "lookup"
    assert items[1]["function_call_output"]["output"] == "ok"


def test_session_report_constructor_includes_recording_options_in_options() -> None:
    from livekit.agents.voice.report import SessionReport

    recording_options: RecordingOptions = {
        "audio": False,
        "traces": True,
        "logs": False,
        "transcript": False,
        "redaction": True,
    }
    session = _create_simple_session()
    session.options.recording_options = recording_options
    report = SessionReport(
        job_id="job-1",
        room_id="room-1",
        room="test-room",
        options=session.options,
        events=[],
        chat_history=session.history,
    )

    assert report.options.recording_options == recording_options
    serialized_recording_options = report.to_dict()["options"]["recording_options"]
    assert serialized_recording_options == recording_options

    serialized_recording_options["audio"] = True
    assert report.options.recording_options["audio"] is False


def test_make_session_report_duration_without_audio_recording() -> None:
    from livekit.agents.job import JobContext

    session = _create_simple_session()
    session._started_at = time.time() - 5.0

    ctx = object.__new__(JobContext)
    ctx._info = SimpleNamespace(job=_make_mock_job_ctx().job)
    ctx._tagger = Tagger()
    report = ctx.make_session_report(session)

    assert report.audio_recording_started_at is None
    assert report.duration is not None
    assert report.duration > 0


async def test_upload_audio_only_no_file() -> None:
    """When transcript=False, audio=True but no audio file exists, no upload is made."""
    report = _make_mock_report({"audio": True, "traces": False, "logs": False, "transcript": False})
    report.audio_recording_path = None
    mock_http = _make_mock_http()

    with _patch_upload_deps():
        await _call_upload(report, http_session=mock_http)

    mock_http.post.assert_not_called()


async def test_upload_evaluations_emitted_without_logs() -> None:
    """Evaluations should be emitted even when logs=False, as long as something is recorded."""
    report = _make_mock_report({"audio": True, "traces": False, "logs": False, "transcript": False})
    tagger = _make_mock_tagger(
        evaluations=[{"name": "test-eval", "verdict": "pass"}],
        outcome_reason="all good",
    )

    with _patch_upload_deps() as mock_logger:
        await _call_upload(report, tagger=tagger)

    bodies = [c.kwargs.get("body") for c in mock_logger.emit.call_args_list]
    assert bodies.count("evaluation") == 1
    assert bodies.count("outcome") == 1


async def test_upload_session_report_includes_simulation_metadata() -> None:
    report = _make_mock_report({"audio": False, "traces": True, "logs": False, "transcript": False})
    metadata = {
        "lk.simulation.enabled": True,
    }

    with _patch_upload_deps() as mock_logger:
        await _call_upload(report, metadata=metadata)

    attrs = mock_logger.provider.get_logger.call_args_list[0].kwargs["attributes"]
    assert attrs["lk.simulation.enabled"] is True
    session_report_call = next(
        c for c in mock_logger.emit.call_args_list if c.kwargs.get("body") == "session report"
    )
    assert "session.simulation" not in session_report_call.kwargs["attributes"]


async def test_upload_session_report_includes_redaction_metadata() -> None:
    report = _make_mock_report({"audio": False, "traces": True, "logs": False, "transcript": False})

    with _patch_upload_deps() as mock_logger:
        await _call_upload(report, metadata={"lk.redaction.enabled": True})

    attrs = mock_logger.provider.get_logger.call_args_list[0].kwargs["attributes"]
    assert attrs["lk.redaction.enabled"] is True


async def test_upload_multipart_header_carries_simulation_redaction() -> None:
    report = _make_mock_report({"audio": False, "traces": False, "logs": False, "transcript": True})
    metadata = {
        "lk.simulation.enabled": True,
        "lk.redaction.enabled": True,
    }
    mock_http = _make_mock_http()

    with _patch_upload_deps():
        await _call_upload(report, http_session=mock_http, metadata=metadata)

    mp_writer = mock_http.post.call_args.kwargs.get("data") or mock_http.post.call_args[1]["data"]
    parts = _get_multipart_parts(mp_writer)
    header = proto_metrics.MetricsRecordingHeader.FromString(parts["header"]._value)
    assert header.simulated is True
    assert header.redaction_enabled is True


def _make_report(**kwargs: Any) -> SessionReport:
    """Create a real SessionReport so the summary sees real ``to_dict`` output."""
    options = AgentSession().options
    options.recording_options = {"audio": False, "traces": False, "logs": False, "transcript": True}
    return SessionReport(
        job_id="job-1",
        room_id="room-1",
        room="test-room",
        options=options,
        events=kwargs.pop("events", []),
        chat_history=ChatContext(kwargs.pop("chat_items", [])),
        duration=12.5,
        started_at=1000.0,
        timestamp=1010.0,
        sdk_version="1.0.0",
        **kwargs,
    )


async def _upload_and_read_header(
    report: SessionReport | MagicMock,
) -> proto_metrics.MetricsRecordingHeader:
    mock_http = _make_mock_http()
    with _patch_upload_deps():
        await _call_upload(report, http_session=mock_http)

    mp_writer = mock_http.post.call_args.kwargs.get("data") or mock_http.post.call_args[1]["data"]
    parts = _get_multipart_parts(mp_writer)
    return proto_metrics.MetricsRecordingHeader.FromString(parts["header"]._value)


def _expected_summary(report: SessionReport) -> dict[str, Any]:
    return report.to_dict(include_chat_history=False, include_events=False)


async def test_upload_header_carries_session_summary() -> None:
    report = _make_report(
        agent_name="support",
        tags=["vip"],
        chat_items=[ChatMessage(role="user", content=["hi"])],
        model_usage=[LLMModelUsage(provider="openai", model="gpt-4o", input_tokens=10)],
        events=[CloseEvent(reason=CloseReason.PARTICIPANT_DISCONNECTED)],
    )

    header = await _upload_and_read_header(report)

    summary = json.loads(header.session_summary)
    assert summary == _expected_summary(report)
    assert "chat_history" not in summary
    assert "events" not in summary
    assert header.duration == 12500


async def test_session_summary_empty_session() -> None:
    report = _make_report()

    header = await _upload_and_read_header(report)

    assert json.loads(header.session_summary) == _expected_summary(report)


def test_job_context_otel_metadata_includes_redaction_option() -> None:
    from livekit.agents.job import JobContext

    ctx = object.__new__(JobContext)
    ctx.simulation_context = MagicMock(return_value=None)

    assert ctx._otel_metadata({"redaction": True}) == {"lk.redaction.enabled": True}


def _make_simulation_context(*, run_id: str, job_id: str) -> object:
    from livekit.agents.simulation import SimulationContext
    from livekit.protocol import agent_simulation as sim_pb

    dispatch = sim_pb.SimulationDispatch(simulation_run_id=run_id, job_id=job_id)
    return SimulationContext(dispatch, MagicMock())


@pytest.mark.parametrize("redaction", [False, True])
def test_job_context_otel_metadata_includes_simulation_identity(redaction: bool) -> None:
    from livekit.agents.job import JobContext

    ctx = object.__new__(JobContext)
    sim = _make_simulation_context(run_id="run_abc", job_id="job_def")
    ctx.simulation_context = MagicMock(return_value=sim)

    assert ctx._otel_metadata({"redaction": redaction}, redaction_enabled=redaction) == {
        "lk.simulation.enabled": True,
        "lk.simulation.run_id": "run_abc",
        "lk.simulation.job_id": "job_def",
        **({"lk.redaction.enabled": True} if redaction else {}),
    }


def test_job_context_otel_metadata_omits_blank_simulation_ids() -> None:
    """A dispatch with no ids must not stamp empty ones: downstream reads an absent
    attribute as "not a simulation" and an empty one as a run named ""."""
    from livekit.agents.job import JobContext

    ctx = object.__new__(JobContext)
    sim = _make_simulation_context(run_id="", job_id="")
    ctx.simulation_context = MagicMock(return_value=sim)

    assert ctx._otel_metadata() == {"lk.simulation.enabled": True}


@pytest.mark.parametrize("simulation", [False, True])
@pytest.mark.parametrize("project_redaction", [False, True])
@pytest.mark.parametrize("session_redaction", [False, True])
def test_job_context_init_recording_resolves_redaction(
    simulation: bool, project_redaction: bool, session_redaction: bool
) -> None:
    from livekit.agents.job import JobContext

    ctx = object.__new__(JobContext)
    ctx._info = SimpleNamespace(
        job=SimpleNamespace(enable_redaction=project_redaction),
        url="",
    )
    ctx._recording_initialized = False
    ctx._redaction_enabled = False
    ctx._early_log_handler = None
    ctx.simulation_context = MagicMock(return_value=object() if simulation else None)

    ctx.init_recording(
        {
            "audio": False,
            "traces": False,
            "logs": False,
            "transcript": False,
            "redaction": session_redaction,
        }
    )

    assert ctx._redaction_enabled is (session_redaction or (project_redaction and not simulation))


@pytest.mark.parametrize(
    ("project_redaction", "session_redaction"),
    [
        pytest.param(True, False, id="project-redaction"),
        pytest.param(False, True, id="session-redaction"),
    ],
)
@pytest.mark.parametrize("simulation", [False, True])
def test_job_context_init_recording_rejects_audio_without_transcript_when_redacted(
    project_redaction: bool, session_redaction: bool, simulation: bool
) -> None:
    from livekit.agents.job import JobContext

    ctx = object.__new__(JobContext)
    ctx._info = SimpleNamespace(
        job=SimpleNamespace(enable_redaction=project_redaction),
        url="",
    )
    ctx._recording_initialized = False
    ctx._redaction_enabled = project_redaction
    ctx._early_log_handler = None
    ctx.simulation_context = MagicMock(return_value=object() if simulation else None)

    redaction_enabled = session_redaction or (project_redaction and not simulation)
    with (
        pytest.raises(
            ValueError, match="audio upload requires transcript upload when redaction is enabled"
        )
        if redaction_enabled
        else contextlib.nullcontext()
    ):
        ctx.init_recording(
            {
                "audio": True,
                "traces": False,
                "logs": False,
                "transcript": False,
                "redaction": session_redaction,
            }
        )


async def test_upload_session_report_omits_simulation_metadata_for_normal_session() -> None:
    report = _make_mock_report({"audio": False, "traces": True, "logs": False, "transcript": False})

    with _patch_upload_deps() as mock_logger:
        await _call_upload(report)

    attrs = mock_logger.provider.get_logger.call_args_list[0].kwargs["attributes"]
    assert not any(k.startswith("lk.simulation.") for k in attrs)
    session_report_call = next(
        c for c in mock_logger.emit.call_args_list if c.kwargs.get("body") == "session report"
    )
    assert "session.simulation" not in session_report_call.kwargs["attributes"]


def test_setup_cloud_tracer_logger_provider_always_created() -> None:
    """LoggerProvider should be set up even when enable_logs=False."""
    with (
        _stub_cloud_tracer_deps() as stubs,
        patch(f"{_TRACES_MOD}._resource") as mock_resource,
    ):
        _setup_cloud_tracer_for_job(
            enable_traces=False,
            enable_logs=False,
            metadata={"lk.simulation.enabled": True},
        )

    stubs.set_logger_provider.assert_called_once()
    service_resource_calls = [
        call.args[0] for call in mock_resource.call_args_list if "service.name" in call.args[0]
    ]
    assert service_resource_calls
    assert not any(k.startswith("lk.simulation.") for k in service_resource_calls[0])
    # OTLP exporter should NOT be created when enable_logs=False
    stubs.log_exporter.assert_not_called()
    stubs.log_batch.assert_not_called()


def _resource_attrs_for_env(env: dict[str, str]) -> dict[str, Any]:
    """Run _setup_cloud_tracer under the given os.environ and return the dict
    passed to _resource."""
    with (
        patch.dict("os.environ", env, clear=True),
        _stub_cloud_tracer_deps(),
        patch(f"{_TRACES_MOD}._resource") as mock_resource,
    ):
        _setup_cloud_tracer_for_job(enable_traces=False, enable_logs=False)
    # _resource also builds the LoggerProvider's resource from an empty dict,
    # so select the call that built the tracing resource (the one
    # carrying service.name) rather than relying on call ordering.
    for call in mock_resource.call_args_list:
        attrs = call.args[0]
        if "service.name" in attrs:
            return attrs
    raise AssertionError("_resource was not called with the service resource")


def test_setup_cloud_tracer_adds_identity_from_env() -> None:
    """LIVEKIT_AGENT_ID / LIVEKIT_AGENT_DEPLOYMENT become
    lk.cloud_agent_id / lk.deployment_id on the tracing resource."""
    attrs = _resource_attrs_for_env(
        {"LIVEKIT_AGENT_ID": "CA_test123", "LIVEKIT_AGENT_DEPLOYMENT": "canary"}
    )
    assert attrs["lk.cloud_agent_id"] == "CA_test123"
    assert attrs["lk.deployment_id"] == "canary"


def test_setup_cloud_tracer_omits_identity_when_env_unset() -> None:
    """Neither identity attr is set when the env vars are absent."""
    attrs = _resource_attrs_for_env({})
    assert "lk.cloud_agent_id" not in attrs
    assert "lk.deployment_id" not in attrs


def test_setup_cloud_tracer_omits_empty_deployment() -> None:
    """An empty LIVEKIT_AGENT_DEPLOYMENT is omitted rather than emitted."""
    attrs = _resource_attrs_for_env(
        {"LIVEKIT_AGENT_ID": "CA_test123", "LIVEKIT_AGENT_DEPLOYMENT": ""}
    )
    assert attrs["lk.cloud_agent_id"] == "CA_test123"
    assert "lk.deployment_id" not in attrs


# ---------------------------------------------------------------------------
# Group 3.5: telemetry ownership & process reuse (_CloudTelemetry)
# ---------------------------------------------------------------------------


def test_shutdown_telemetry_keeps_integrator_providers_alive() -> None:
    """Providers the integrator configured at process start (Langfuse per the
    tracing docs, Logfire, dd-trace) must survive per-job teardown: worker
    processes are reused across jobs, so shutting them down would kill the
    integrator's export for every later job."""
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk.metrics import MeterProvider as SdkMeterProvider
    from opentelemetry.sdk.trace import TracerProvider as SdkTracerProvider

    from livekit.agents.telemetry import traces as traces_mod
    from livekit.agents.telemetry.traces import _shutdown_telemetry, set_tracer_provider

    integrator_tracer = MagicMock(spec=SdkTracerProvider)
    integrator_logger = MagicMock(spec=LoggerProvider)
    integrator_meter = MagicMock(spec=SdkMeterProvider)

    with _stub_cloud_tracer_deps() as stubs:
        set_tracer_provider(integrator_tracer)
        stubs.logger_state["provider"] = integrator_logger
        stubs.meter_state["provider"] = integrator_meter

        _setup_cloud_tracer_for_job()

        # sanity: the framework adopted the integrator's providers and attached
        # its own processors to them
        assert traces_mod.tracer._tracer_provider is integrator_tracer
        integrator_tracer.add_span_processor.assert_called()
        integrator_logger.add_log_record_processor.assert_called()

        _shutdown_telemetry("job-1")

        # per-job teardown flushes the framework's own exporters...
        stubs.span_batch.return_value.force_flush.assert_called_once()
        stubs.log_batch.return_value.force_flush.assert_called_once()

    # ...but never shuts down anything the integrator owns
    integrator_tracer.shutdown.assert_not_called()
    integrator_logger.shutdown.assert_not_called()
    integrator_meter.shutdown.assert_not_called()
    # the framework did not build a competing meter provider either (there is no
    # API to attach a reader to the integrator's)
    stubs.meter_provider_cls.assert_not_called()


def test_framework_created_providers_live_for_the_process() -> None:
    """Providers the framework creates are reused by the next job in the process
    (the OTel logger/meter globals are set-once) and shut down only at process
    exit — never per job: the set-once OTel globals cannot be replaced, so a
    per-job shutdown would leave every later job on dead providers."""
    from opentelemetry.trace import NoOpTracerProvider

    from livekit.agents.telemetry import traces as traces_mod
    from livekit.agents.telemetry.traces import _shutdown_telemetry, set_tracer_provider

    with _stub_cloud_tracer_deps() as stubs:
        set_tracer_provider(NoOpTracerProvider())

        # job 1
        _setup_cloud_tracer_for_job(job_id="job-1")
        created = traces_mod.tracer._tracer_provider
        from opentelemetry.sdk.trace import TracerProvider as SdkTracerProvider

        assert isinstance(created, SdkTracerProvider)

        with patch.object(created, "shutdown") as mock_tracer_shutdown:
            _shutdown_telemetry("job-1")

            # job 2 in the same process: everything is reused, nothing rebuilt
            _setup_cloud_tracer_for_job(job_id="job-2")
            assert traces_mod.tracer._tracer_provider is created
            _shutdown_telemetry("job-2")

            stubs.span_exporter.assert_called_once()
            stubs.log_exporter.assert_called_once()
            stubs.set_logger_provider.assert_called_once()
            stubs.set_meter_provider.assert_called_once()

            # per-job teardown never shut anything down...
            mock_tracer_shutdown.assert_not_called()
            stubs.meter_provider_cls.return_value.shutdown.assert_not_called()
            # ...but flushed the exporters at the end of each job
            assert stubs.span_batch.return_value.force_flush.call_count == 2
            assert stubs.meter_provider_cls.return_value.force_flush.call_count == 2

        # process exit shuts down everything the framework created, exactly once
        with patch(f"{_TRACES_MOD}._run_bounded") as mock_run_bounded:
            traces_mod._cloud.shutdown_at_exit()
        target_fns = [fn for _, fn in mock_run_bounded.call_args.args[1]]
        assert created.shutdown in target_fns
        assert stubs.meter_provider_cls.return_value.shutdown in target_fns
        assert target_fns.count(created.shutdown) == 1


def test_slot_metadata_follows_job_lifecycle() -> None:
    """The fallback stamp for out-of-job-context telemetry is set while a job is
    running and cleared when the last job releases — unstamped records between
    jobs are then dropped by the stamp-gated exporters."""
    from livekit.agents.telemetry import traces as traces_mod
    from livekit.agents.telemetry.traces import _shutdown_telemetry

    with _stub_cloud_tracer_deps():
        _setup_cloud_tracer_for_job(job_id="job-1")
        cloud = traces_mod._cloud
        assert cloud._span_metadata_processor is not None
        assert cloud._span_metadata_processor._fallback_metadata["job_id"] == "job-1"
        assert cloud._log_metadata_processor is not None
        assert cloud._log_metadata_processor._metadata["job_id"] == "job-1"

        _shutdown_telemetry("job-1")
        assert cloud._span_metadata_processor._fallback_metadata == {}
        assert cloud._log_metadata_processor._metadata == {}


def test_exporters_only_upload_records_of_registered_jobs() -> None:
    """Cloud export is registry-gated: a record uploads only while its stamped
    job_id is in the exportable-jobs registry, and only for the signals that
    job enabled. Attribution is never stripped from any record — upload policy
    and attributes are independent."""
    from opentelemetry.sdk._logs.export import LogRecordExportResult
    from opentelemetry.sdk.trace.export import SpanExportResult

    from livekit.agents.telemetry.traces import (
        _GatedLogExporter,
        _GatedSpanExporter,
        _JobTelemetry,
    )

    export_jobs = {
        "job-on": _JobTelemetry(attributes={}, traces_enabled=True, logs_enabled=True),
        "job-off": _JobTelemetry(attributes={}, traces_enabled=False, logs_enabled=False),
    }

    recorded = SimpleNamespace(attributes={"room_id": "room-1", "job_id": "job-on"})
    disabled = SimpleNamespace(attributes={"room_id": "room-2", "job_id": "job-off"})
    released = SimpleNamespace(attributes={"room_id": "room-3", "job_id": "job-gone"})
    unstamped = SimpleNamespace(attributes={"some": "attr"})

    inner = MagicMock()
    gate = _GatedSpanExporter(inner, export_jobs)
    assert gate.export([disabled, released, unstamped]) is SpanExportResult.SUCCESS
    inner.export.assert_not_called()
    gate.export([disabled, recorded, released, unstamped])
    inner.export.assert_called_once_with([recorded])

    def _rec(attrs: dict[str, Any] | None) -> SimpleNamespace:
        return SimpleNamespace(log_record=SimpleNamespace(attributes=attrs))

    inner = MagicMock()
    log_gate = _GatedLogExporter(inner, export_jobs)
    assert (
        log_gate.export([_rec({"job_id": "job-off"}), _rec(None)]) is LogRecordExportResult.SUCCESS
    )
    inner.export.assert_not_called()
    recorded_rec = _rec({"room_id": "room-1", "job_id": "job-on"})
    log_gate.export([_rec({"job_id": "job-gone"}), recorded_rec])
    inner.export.assert_called_once_with([recorded_rec])


def test_span_gate_holds_spans_of_undecided_jobs() -> None:
    """A job's first spans end before session.start() decides whether it records. The gate
    holds them while the job is open, uploads them when the job registers with traces on,
    drops them when it registers with traces off or ends without registering."""
    from opentelemetry.sdk.trace.export import SpanExportResult

    from livekit.agents.telemetry.traces import (
        _MAX_PENDING_SPANS_PER_JOB,
        _GatedSpanExporter,
        _JobTelemetry,
    )

    export_jobs: dict[str, _JobTelemetry] = {}
    inner = MagicMock()
    requeue = MagicMock()  # the batch processor's on_end
    gate = _GatedSpanExporter(inner, export_jobs, requeue=requeue)

    def _span(job_id: str, name: str = "room_connect") -> SimpleNamespace:
        return SimpleNamespace(name=name, attributes={"job_id": job_id})

    # not open, not registered: dropped as before
    assert gate.export([_span("job-unknown")]) is SpanExportResult.SUCCESS
    inner.export.assert_not_called()

    # open and undecided: held, oldest first, bounded
    gate.open_job("job-1")
    early = [_span("job-1", f"early-{i}") for i in range(3)]
    assert gate.export(early) is SpanExportResult.SUCCESS
    inner.export.assert_not_called()
    gate.export([_span("job-1", "overflow") for _ in range(_MAX_PENDING_SPANS_PER_JOB)])
    assert len(gate._pending["job-1"]) == _MAX_PENDING_SPANS_PER_JOB
    assert gate._pending["job-1"][:3] == early

    # the decision: traces on -> everything held goes back on the processor's queue, in
    # order, and nothing is exported on the (event loop) thread that decided
    export_jobs["job-1"] = _JobTelemetry(attributes={}, traces_enabled=True, logs_enabled=True)
    gate.job_registered("job-1", traces_enabled=True)
    inner.export.assert_not_called()
    flushed = [c.args[0] for c in requeue.call_args_list]
    assert flushed[:3] == early and len(flushed) == _MAX_PENDING_SPANS_PER_JOB
    assert "job-1" not in gate._pending
    # the processor's export thread brings them back; the job is registered now
    gate.export(flushed)
    inner.export.assert_called_once_with(flushed)
    # and later spans of the registered job pass straight through
    inner.reset_mock()
    requeue.reset_mock()
    late = _span("job-1", "agent_turn")
    gate.export([late])
    inner.export.assert_called_once_with([late])

    # traces off -> dropped
    inner.reset_mock()
    gate.open_job("job-2")
    gate.export([_span("job-2")])
    export_jobs["job-2"] = _JobTelemetry(attributes={}, traces_enabled=False, logs_enabled=True)
    gate.job_registered("job-2", traces_enabled=False)
    inner.export.assert_not_called()
    requeue.assert_not_called()
    assert "job-2" not in gate._pending

    # never registered -> dropped at close, and no longer held afterwards
    gate.open_job("job-3")
    gate.export([_span("job-3")])
    gate.close_job("job-3")
    assert "job-3" not in gate._pending
    gate.export([_span("job-3")])
    inner.export.assert_not_called()


def test_gate_redacts_held_spans_when_the_job_registers_redacted() -> None:
    """A span that ended before session.start() decided on redaction went through the PII
    processor with redaction off. If the session then enables redaction, the held span is
    stripped before it is released, whatever the processor left in it."""
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.trace import SpanContext, Status, StatusCode

    from livekit.agents.telemetry import trace_types
    from livekit.agents.telemetry.traces import _GatedSpanExporter, _JobTelemetry

    export_jobs: dict[str, _JobTelemetry] = {}
    requeue = MagicMock()
    gate = _GatedSpanExporter(MagicMock(), export_jobs, requeue=requeue)
    gate.open_job("job-1")
    held = ReadableSpan(
        name="rpc_handler",
        context=SpanContext(trace_id=1, span_id=2, is_remote=False),
        attributes={
            "job_id": "job-1",
            "lk.pii.rpc.payload": "the caller's private payload",
            "lk.rpc.method": "test_call",
            trace_types.ATTR_EXCEPTION_MESSAGE: "failed on 'private text'",
        },
        status=Status(StatusCode.ERROR, "failed on 'private text'"),
    )
    gate.export([held])
    requeue.assert_not_called()

    export_jobs["job-1"] = _JobTelemetry(attributes={}, traces_enabled=True, logs_enabled=True)
    gate.job_registered("job-1", traces_enabled=True, redacted=True)
    (released,), _ = requeue.call_args
    attrs = released.attributes or {}
    assert "lk.pii.rpc.payload" not in attrs
    assert attrs["lk.rpc.method"] == "test_call"
    assert attrs[trace_types.ATTR_EXCEPTION_MESSAGE] != "failed on 'private text'"
    assert released.status.description != "failed on 'private text'"


def test_prepare_cloud_tracer_holds_early_spans_until_the_job_registers() -> None:
    """The pipeline is prepared when the job starts, so its first spans record; they are
    uploaded once init_recording registers the job, or dropped if the job never does."""
    from livekit.agents.telemetry import traces as traces_mod
    from livekit.agents.telemetry.traces import _discard_cloud_tracer, _prepare_cloud_tracer

    with _stub_cloud_tracer_deps() as stubs:
        _prepare_cloud_tracer(
            room_id="room-1", job_id="job-1", observability_url="https://obs.example.com"
        )
        gate = traces_mod._cloud._span_gate
        assert gate is not None and "job-1" in gate._open_jobs
        assert "job-1" not in traces_mod._cloud._export_jobs  # prepared, not registered

        held = SimpleNamespace(name="job_entrypoint", attributes={"job_id": "job-1"})
        gate.export([held])
        inner = stubs.span_exporter.return_value
        inner.export.assert_not_called()

        # registering (on the event loop) re-queues the held span on the batch processor
        # instead of exporting inline; the processor's thread then exports it
        _setup_cloud_tracer_for_job("job-1")
        processor = stubs.span_batch.return_value
        processor.on_end.assert_called_once_with(held)
        inner.export.assert_not_called()
        gate.export([held])
        inner.export.assert_called_once_with([held])

        # a second job in the same process: same pipeline, its own hold
        _prepare_cloud_tracer(
            room_id="room-2", job_id="job-2", observability_url="https://obs.example.com"
        )
        assert traces_mod._cloud._span_gate is gate and "job-2" in gate._open_jobs
        gate.export([SimpleNamespace(name="room_connect", attributes={"job_id": "job-2"})])
        _discard_cloud_tracer("job-2")  # recording never enabled: cleanup drops it
        assert "job-2" not in gate._pending and "job-2" not in gate._open_jobs
        assert inner.export.call_count == 1


def test_shutdown_telemetry_is_idempotent_and_safe_without_setup() -> None:
    """_on_cleanup runs for every job, including ones that never initialized
    recording; and a second teardown must not double-flush."""
    from livekit.agents.telemetry.traces import _shutdown_telemetry

    with _stub_cloud_tracer_deps() as stubs:
        _shutdown_telemetry("job-1")  # no configure ran — must be a no-op

        _setup_cloud_tracer_for_job()
        _shutdown_telemetry("job-1")
        _shutdown_telemetry("job-1")
        assert stubs.span_batch.return_value.force_flush.call_count == 1


def test_concurrent_jobs_keep_exporting_until_the_last_release() -> None:
    """THREAD-mode workers run multiple jobs in one process: the first job's
    cleanup must not turn off export or detach the log handler while another
    job is still running."""
    from livekit.agents.telemetry import traces as traces_mod
    from livekit.agents.telemetry.traces import _shutdown_telemetry

    with _stub_cloud_tracer_deps():
        _setup_cloud_tracer_for_job(job_id="job-a")
        _setup_cloud_tracer_for_job(job_id="job-b")
        cloud = traces_mod._cloud
        root = logging.getLogger()

        _shutdown_telemetry("job-a")  # job A ends; job B is still running
        assert cloud._span_metadata_processor is not None
        assert cloud._span_metadata_processor._fallback_metadata  # slot still stamped
        assert cloud.log_handler is not None and cloud.log_handler in root.handlers

        _shutdown_telemetry("job-b")  # job B ends
        assert cloud._span_metadata_processor._fallback_metadata == {}
        assert cloud.log_handler not in root.handlers


def test_shutdown_telemetry_leaves_foreign_log_handlers_attached() -> None:
    """Only the framework's own OTLP handler is detached from the root logger."""
    from opentelemetry.sdk._logs import LoggingHandler

    from livekit.agents.telemetry import traces as traces_mod
    from livekit.agents.telemetry.traces import _shutdown_telemetry

    foreign_handler = LoggingHandler(logger_provider=MagicMock())
    root = logging.getLogger()
    root.addHandler(foreign_handler)
    try:
        with _stub_cloud_tracer_deps():
            _setup_cloud_tracer_for_job()
            ours = traces_mod._cloud.log_handler
            assert ours is not None and ours in root.handlers

            _shutdown_telemetry("job-1")
            assert ours not in root.handlers
        assert foreign_handler in root.handlers
    finally:
        root.removeHandler(foreign_handler)


def test_flush_early_log_buffer_replays_into_framework_handler() -> None:
    """Buffered crash logs replay into the framework's own OTLP handler — not
    into an integrator's LoggingHandler that was installed on root first."""
    from opentelemetry.sdk._logs import LoggingHandler

    from livekit.agents.job import JobContext
    from livekit.agents.telemetry.traces import _BufferingHandler

    ctx = object.__new__(JobContext)
    buffering = _BufferingHandler()
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "boom", None, None)
    buffering.buffer.append(record)
    ctx._early_log_handler = buffering

    foreign_handler = MagicMock(spec=LoggingHandler)
    framework_handler = MagicMock()
    root = logging.getLogger()
    root.addHandler(foreign_handler)  # like an integrator handler, installed first
    root.addHandler(buffering)
    root.addHandler(framework_handler)
    try:
        with patch("livekit.agents.job._cloud_log_handler", return_value=framework_handler):
            ctx._flush_early_log_buffer(replay=True)
    finally:
        root.removeHandler(foreign_handler)
        root.removeHandler(framework_handler)

    framework_handler.emit.assert_called_once_with(record)
    foreign_handler.emit.assert_not_called()
    assert buffering not in root.handlers


def test_meter_provider_skipped_when_integrator_set_a_custom_one() -> None:
    """A non-SDK meter provider set by the integrator is left alone, and no
    orphan reader is built (set_meter_provider would silently refuse ours)."""
    with _stub_cloud_tracer_deps() as stubs:
        stubs.meter_state["provider"] = MagicMock()  # custom, not Proxy/NoOp/SDK

        _setup_cloud_tracer_for_job()

    stubs.meter_provider_cls.assert_not_called()
    stubs.set_meter_provider.assert_not_called()


def test_meter_provider_resource_carries_no_job_identity() -> None:
    """The meter provider outlives the job (set-once global), so its resource
    must not carry the first job's room_id/job_id — per-job identity rides on
    each measurement instead (otel_metrics._job_identity_attrs)."""
    with _stub_cloud_tracer_deps() as stubs:
        _setup_cloud_tracer_for_job(agent_name="test-agent")

    resource = stubs.meter_provider_cls.call_args.kwargs["resource"]
    assert "room_id" not in resource.attributes
    assert "job_id" not in resource.attributes
    # process-stable identity is kept
    assert resource.attributes["service.name"] == "livekit-agents"
    assert resource.attributes["lk.agent_name"] == "test-agent"


def test_metric_measurements_carry_job_identity() -> None:
    """Usage metrics are stamped with the job's identity and session metadata —
    the same per-job fields that ride on spans and logs."""
    from livekit.agents.job import _JobContextVar
    from livekit.agents.metrics.base import LLMMetrics
    from livekit.agents.telemetry import otel_metrics
    from livekit.agents.telemetry.traces import _JobTelemetry

    mock_ctx = MagicMock()
    mock_ctx.job.id = "job-42"
    mock_ctx.job.room.sid = "room-42"
    # what init_recording() stashes: identity + session metadata
    mock_ctx._telemetry_state = _JobTelemetry(
        attributes={"room_id": "room-42", "job_id": "job-42", "lk.simulation.enabled": True},
        traces_enabled=True,
        logs_enabled=True,
    )

    ev = MagicMock(spec=LLMMetrics)
    ev.metadata = None
    ev.prompt_tokens = 5
    ev.prompt_cached_tokens = 0
    ev.completion_tokens = 0
    # also read by the GenAI semconv instruments (gen_ai.client.operation.duration,
    # gen_ai.client.operation.time_to_first_chunk)
    ev.duration = 0.0
    ev.ttft = -1.0

    with patch.object(otel_metrics, "_llm_input_tokens") as mock_counter:
        token = _JobContextVar.set(mock_ctx)
        try:
            otel_metrics.collect_usage(ev)
        finally:
            _JobContextVar.reset(token)

    attrs = mock_counter.add.call_args.kwargs["attributes"]
    assert attrs["room_id"] == "room-42"
    assert attrs["job_id"] == "job-42"
    assert attrs["lk.simulation.enabled"] is True

    # recording never initialized (disabled / crash path): identity still stamped
    mock_ctx._telemetry_state = None
    with patch.object(otel_metrics, "_llm_input_tokens") as mock_counter:
        token = _JobContextVar.set(mock_ctx)
        try:
            otel_metrics.collect_usage(ev)
        finally:
            _JobContextVar.reset(token)
    attrs = mock_counter.add.call_args.kwargs["attributes"]
    assert attrs == {"room_id": "room-42", "job_id": "job-42"}

    # outside a job context the attributes are simply absent, never wrong
    with patch.object(otel_metrics, "_llm_input_tokens") as mock_counter:
        otel_metrics.collect_usage(ev)
    attrs = mock_counter.add.call_args.kwargs["attributes"]
    assert "room_id" not in attrs and "job_id" not in attrs


def test_provider_swap_keeps_the_old_pipeline_and_shuts_both_down_at_exit() -> None:
    """If the integrator replaces a framework-created tracer provider mid-process (a
    ``set_tracer_provider`` in the entrypoint), the old batch processor must stay alive:
    spans still open on the old provider, the job's root among them, end there. Both
    pipelines share one gate and both are shut down at process exit; the integrator's
    provider itself never is."""
    from opentelemetry.sdk.trace import TracerProvider as SdkTracerProvider
    from opentelemetry.trace import NoOpTracerProvider

    from livekit.agents.telemetry import traces as traces_mod
    from livekit.agents.telemetry.traces import _shutdown_telemetry, set_tracer_provider

    with _stub_cloud_tracer_deps() as stubs:
        batch_instances: list[MagicMock] = []
        stubs.span_batch.side_effect = lambda *a, **k: (
            batch_instances.append(MagicMock()) or batch_instances[-1]
        )

        # job 1: no integrator provider — the framework creates its own
        set_tracer_provider(NoOpTracerProvider())
        _setup_cloud_tracer_for_job(job_id="job-1")
        owned = traces_mod.tracer._tracer_provider
        assert isinstance(owned, SdkTracerProvider) and len(batch_instances) == 1
        gate = traces_mod._cloud._span_gate
        _shutdown_telemetry("job-1")

        # the integrator replaces the provider mid-process
        integrator = MagicMock(spec=SdkTracerProvider)
        set_tracer_provider(integrator)

        # job 2: a second pipeline on the integrator's provider, the old one kept
        _setup_cloud_tracer_for_job(job_id="job-2")
        assert len(batch_instances) == 2
        old_batch, new_batch = batch_instances
        integrator.add_span_processor.assert_any_call(new_batch)
        old_batch.shutdown.assert_not_called()
        assert traces_mod._cloud._span_gate is gate  # one gate, one exporter, shared
        assert gate._requeue == new_batch.on_end  # held spans go to the live pipeline
        # releasing a job flushes both pipelines
        _shutdown_telemetry("job-2")
        old_batch.force_flush.assert_called()
        new_batch.force_flush.assert_called()

        # exit shuts down the owned provider and both processors, never the integrator's
        # provider itself
        with patch(f"{_TRACES_MOD}._run_bounded") as mock_run_bounded:
            traces_mod._cloud.shutdown_at_exit()
        target_fns = [fn for _, fn in mock_run_bounded.call_args.args[1]]
        assert owned.shutdown in target_fns
        assert old_batch.shutdown in target_fns
        assert new_batch.shutdown in target_fns
        assert integrator.shutdown not in target_fns


def _make_telemetry_job_ctx(
    *,
    room_id: str,
    job_id: str,
    initialized: bool = True,
    traces: bool = True,
    logs: bool = True,
    metadata: dict[str, Any] | None = None,
) -> MagicMock:
    """A JobContext stand-in carrying the per-record telemetry state that
    init_recording() stashes."""
    from livekit.agents.telemetry.traces import _JobTelemetry

    ctx = MagicMock()
    ctx.job.id = job_id
    ctx.job.room.sid = room_id
    ctx._telemetry_state = (
        _JobTelemetry(
            attributes={"room_id": room_id, "job_id": job_id, **(metadata or {})},
            traces_enabled=traces,
            logs_enabled=logs,
        )
        if initialized
        else None
    )
    return ctx


@contextlib.contextmanager
def _job_ctx_active(ctx: MagicMock) -> Iterator[None]:
    from livekit.agents.job import _JobContextVar

    token = _JobContextVar.set(ctx)
    try:
        yield
    finally:
        _JobContextVar.reset(token)


async def test_unconfigured_job_cleanup_does_not_release_telemetry() -> None:
    """_on_cleanup runs for every job, including ones that never configured
    telemetry (recording disabled, no observability URL). Such a job must not
    release a concurrent recorded job's registration — in THREAD mode that would
    turn export off underneath it."""
    from livekit.agents.job import JobContext
    from livekit.agents.telemetry.traces import _JobTelemetry

    def _make_ctx(configured: bool) -> JobContext:
        ctx = object.__new__(JobContext)
        ctx._info = SimpleNamespace(job=SimpleNamespace(id="job-x"))
        ctx._early_log_handler = None
        ctx._recording_initialized = True
        ctx._telemetry_state = (
            _JobTelemetry(attributes={}, traces_enabled=True, logs_enabled=True)
            if configured
            else None
        )
        ctx._tempdir = MagicMock()
        ctx._handlers_with_filter = []
        ctx._log_filter = MagicMock()
        return ctx

    with patch("livekit.agents.job._shutdown_telemetry") as mock_shutdown:
        await _make_ctx(configured=False)._on_cleanup()
    mock_shutdown.assert_not_called()

    with patch("livekit.agents.job._shutdown_telemetry") as mock_shutdown:
        await _make_ctx(configured=True)._on_cleanup()
    mock_shutdown.assert_called_once_with("job-x")


def test_spans_of_a_job_that_disabled_traces_are_not_uploaded() -> None:
    """Concurrent THREAD-mode jobs share the provider and the exporter: a
    recorded job must not cause a disabled job's spans to upload. The disabled
    job's spans keep their full attribution for the integrator's exporters on
    the same provider — Cloud upload is denied by the exportable-jobs registry,
    not by stripping attributes."""
    from livekit.agents.telemetry.traces import (
        _GatedSpanExporter,
        _JobTelemetry,
        _MetadataSpanProcessor,
    )

    processor = _MetadataSpanProcessor()
    disabled_ctx = _make_telemetry_job_ctx(room_id="room-b", job_id="job-b", traces=False)
    span = MagicMock()
    with _job_ctx_active(disabled_ctx):
        processor.on_start(span)
    # attribution is unconditional — the integrator's copy keeps room/job ids
    span.set_attributes.assert_called_once_with({"room_id": "room-b", "job_id": "job-b"})

    export_jobs = {
        "job-a": _JobTelemetry(attributes={}, traces_enabled=True, logs_enabled=True),
        "job-b": _JobTelemetry(attributes={}, traces_enabled=False, logs_enabled=True),
    }
    inner = MagicMock()
    gate = _GatedSpanExporter(inner, export_jobs)

    disabled_span = SimpleNamespace(attributes={"room_id": "room-b", "job_id": "job-b"})
    recorded_span = SimpleNamespace(attributes={"room_id": "room-a", "job_id": "job-a"})

    gate.export([disabled_span])
    inner.export.assert_not_called()

    gate.export([disabled_span, recorded_span])
    inner.export.assert_called_once_with([recorded_span])


def test_concurrent_jobs_stamp_their_own_identity_on_spans() -> None:
    """Span metadata resolves from the originating job's context, not from the
    shared last-configured slot — concurrent jobs must not inherit each other's
    room/job identity."""
    from livekit.agents.telemetry.traces import _MetadataSpanProcessor

    processor = _MetadataSpanProcessor()
    # a second job configured after the first: the shared slot holds job B's data
    processor.set_metadata({"room_id": "room-b", "job_id": "job-b"})

    ctx_a = _make_telemetry_job_ctx(
        room_id="room-a", job_id="job-a", metadata={"lk.simulation.enabled": True}
    )
    span = MagicMock()
    with _job_ctx_active(ctx_a):
        processor.on_start(span)
    span.set_attributes.assert_called_once_with(
        {"room_id": "room-a", "job_id": "job-a", "lk.simulation.enabled": True}
    )

    # outside any job context, the slot is still the fallback
    span = MagicMock()
    processor.on_start(span)
    span.set_attributes.assert_called_once_with({"room_id": "room-b", "job_id": "job-b"})


def test_logs_of_a_job_that_disabled_logs_are_not_uploaded() -> None:
    """Log counterpart: records keep their full attribution for every
    destination; Cloud upload is denied by the exportable-jobs registry."""
    from livekit.agents.telemetry.traces import (
        _GatedLogExporter,
        _JobTelemetry,
        _MetadataLogProcessor,
    )

    processor = _MetadataLogProcessor()

    def _emit(ctx: MagicMock) -> dict[str, Any]:
        log_data = MagicMock()
        log_data.log_record.attributes = {}
        log_data.instrumentation_scope = None
        with _job_ctx_active(ctx):
            processor.on_emit(log_data)
        return log_data.log_record.attributes

    # attribution is unconditional, recording options notwithstanding
    disabled_ctx = _make_telemetry_job_ctx(room_id="room-b", job_id="job-b", logs=False)
    attrs = _emit(disabled_ctx)
    assert attrs["room_id"] == "room-b" and attrs["job_id"] == "job-b"

    export_jobs = {
        "job-a": _JobTelemetry(attributes={}, traces_enabled=True, logs_enabled=True),
        "job-b": _JobTelemetry(attributes={}, traces_enabled=True, logs_enabled=False),
    }
    inner = MagicMock()
    gate = _GatedLogExporter(inner, export_jobs)
    disabled = SimpleNamespace(log_record=SimpleNamespace(attributes=attrs))
    recorded = SimpleNamespace(
        log_record=SimpleNamespace(attributes={"room_id": "room-a", "job_id": "job-a"})
    )

    gate.export([disabled])
    inner.export.assert_not_called()
    gate.export([recorded, disabled])
    inner.export.assert_called_once_with([recorded])


# ---------------------------------------------------------------------------
# Group 4: RecorderIO conditional creation
# ---------------------------------------------------------------------------


async def test_recorder_io_created_when_audio_true() -> None:
    """RecorderIO should be created when recording_options.audio=True and job context exists."""
    session = _create_simple_session()
    mock_ctx = _make_mock_job_ctx()

    with _patch_job_ctx(mock_ctx, patch_recorder=True):
        await session.start(SimpleAgent(), record=True)
        assert session._recorder_io is not None
        await _cleanup(session)


async def test_recorder_io_not_created_when_audio_false() -> None:
    """RecorderIO should NOT be created when recording_options.audio=False."""
    session = _create_simple_session()
    mock_ctx = _make_mock_job_ctx()

    with _patch_job_ctx(mock_ctx):
        await session.start(SimpleAgent(), record={"audio": False})

    assert session._recorder_io is None
    await _cleanup(session)


async def test_recorder_io_receives_bit_rate_options_from_record_dict() -> None:
    """Ensure session.start forwards recorder options to RecorderIO."""
    session = _create_simple_session()
    mock_ctx = _make_mock_job_ctx()

    with _patch_job_ctx(mock_ctx, patch_recorder=True) as mock_cls:
        assert mock_cls is not None
        await session.start(
            SimpleAgent(),
            record={"audio": True, "bit_rate": 32000, "constant_bit_rate": True},
        )
        assert mock_cls.call_args.kwargs["bit_rate"] == 32000
        assert mock_cls.call_args.kwargs["constant_bit_rate"] is True
        await _cleanup(session)


async def test_recorder_io_defaults() -> None:
    """record=True should leave bit rate defaults (None, False) to RecorderIO."""
    session = _create_simple_session()
    mock_ctx = _make_mock_job_ctx()

    with _patch_job_ctx(mock_ctx, patch_recorder=True) as mock_cls:
        assert mock_cls is not None
        await session.start(SimpleAgent(), record=True)
        assert mock_cls.call_args.kwargs["bit_rate"] is None
        assert mock_cls.call_args.kwargs["constant_bit_rate"] is False
        await _cleanup(session)


@pytest.mark.parametrize("audio", [True, False])
async def test_invalid_recorder_bit_rate_rejected(audio: bool) -> None:
    """Invalid recorder options must fail before session startup creates room tasks."""
    session = _create_simple_session()
    mock_ctx = _make_mock_job_ctx()

    with _patch_job_ctx(mock_ctx):
        with pytest.raises(ValueError, match="bit_rate"):
            await session.start(SimpleAgent(), record={"audio": audio, "bit_rate": 1_000_000})

    assert mock_ctx._primary_agent_session is None
    assert session._room_io is None
    assert not session._started


async def test_a_failed_start_closes_its_recorder_and_ivr_and_gives_way_as_primary() -> None:
    """A start that fails after bring-up releases what it took from the job."""
    from .fake_realtime import FakeRealtimeModel

    model = FakeRealtimeModel()
    model.bring_up_error = RuntimeError("cannot start")
    session = AgentSession(llm=model, ivr_detection=True)
    session.input.audio = FakeAudioInput()
    session.output.audio = FakeAudioOutput()
    session.output.transcription = FakeTextOutput()
    tools_before = list(session._tools)
    mock_ctx = _make_mock_job_ctx()

    with _patch_job_ctx(mock_ctx, patch_recorder=True) as mock_cls:
        assert mock_cls is not None
        with pytest.raises(RuntimeError, match="cannot start"):
            await session.start(SimpleAgent(), record=True)

        mock_cls.return_value.aclose.assert_awaited_once()
        # closed, and kept for the job's report of this session
        assert session._recorder_io is mock_cls.return_value
        assert session._ivr_activity is None
        assert session._tools == tools_before
        # still the job's primary, for its session report, until another session starts
        assert mock_ctx._primary_agent_session is session

        # which takes it over, else it would refuse record=True

        fresh = _create_simple_session()
        await fresh.start(SimpleAgent(), record=True)
        assert mock_ctx._primary_agent_session is fresh
        await _cleanup(fresh)


async def test_a_cancelled_start_closes_its_recorder_and_ivr_and_gives_way_as_primary() -> None:
    """A start cancelled mid bring-up (e.g. job shutdown) releases what it took from the job."""
    from .fake_realtime import FakeRealtimeModel

    model = FakeRealtimeModel()
    model.block_bring_up = asyncio.Event()
    session = AgentSession(llm=model, ivr_detection=True)
    session.input.audio = FakeAudioInput()
    session.output.audio = FakeAudioOutput()
    session.output.transcription = FakeTextOutput()
    tools_before = list(session._tools)
    mock_ctx = _make_mock_job_ctx()

    with _patch_job_ctx(mock_ctx, patch_recorder=True) as mock_cls:
        assert mock_cls is not None
        start = asyncio.create_task(session.start(SimpleAgent(), record=True))
        while not model.created_sessions:
            await asyncio.sleep(0)
        await model.active_session.update_entered.wait()
        # mid bring-up, the start holds the recorder, the IVR tools and the primary slot
        mock_cls.return_value.start.assert_awaited_once()
        assert session._ivr_activity is not None
        assert mock_ctx._primary_agent_session is session

        start.cancel()
        with pytest.raises(asyncio.CancelledError):
            await start

        assert model.active_session.closed
        mock_cls.return_value.aclose.assert_awaited_once()
        # closed, and kept for the job's report of this session
        assert session._recorder_io is mock_cls.return_value
        assert session._ivr_activity is None
        assert session._tools == tools_before
        assert mock_ctx._primary_agent_session is session

        fresh = _create_simple_session()
        await fresh.start(SimpleAgent(), record=True)
        assert mock_ctx._primary_agent_session is fresh
        await _cleanup(fresh)


async def test_the_job_still_reports_a_session_whose_start_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no session started after it, the failed one is the session the job reports at its
    end, and the one ctx.primary_session gives a shutdown callback."""
    from livekit.agents import JobContext

    from .fake_realtime import FakeRealtimeModel
    from .test_startup_spans import _info, _mock_room

    ctx = JobContext(
        proc=MagicMock(),
        info=_info(),
        room=_mock_room(),
        on_connect=lambda: None,
        on_shutdown=lambda reason: None,
        inference_executor=MagicMock(),
    )
    monkeypatch.setattr(f"{_AGENT_SESSION_MOD}.get_job_context", lambda **_: ctx)
    model = FakeRealtimeModel()
    model.bring_up_error = RuntimeError("cannot start")
    session = AgentSession(llm=model)
    with pytest.raises(RuntimeError, match="cannot start"):
        await session.start(SimpleAgent(), record=False)

    assert ctx.primary_session is session
    # nor is it the parent of what the job traces next: its span has ended
    assert session_context.session_root_context(ctx) is None
    report = ctx.make_session_report()
    assert report.job_id == "AJ_1"
    # what the session got to before failing, e.g. its handoff, is there to debug it with
    handoffs = [ev.item for ev in report.events if isinstance(ev, ConversationItemAddedEvent)]
    assert [h.new_agent_id for h in handoffs if isinstance(h, AgentHandoff)] == ["simple_agent"]


async def test_the_job_reports_the_audio_a_failed_start_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rollback closes the recorder, which finalizes its file, and keeps it as aclose()
    does: the job's report of the failed session includes that audio."""
    from livekit.agents import JobContext

    from .fake_realtime import FakeRealtimeModel
    from .test_startup_spans import _info, _mock_room

    ctx = JobContext(
        proc=MagicMock(),
        info=_info(),
        room=_mock_room(),
        on_connect=lambda: None,
        on_shutdown=lambda reason: None,
        inference_executor=MagicMock(),
    )
    monkeypatch.setattr(ctx, "_init_recording", MagicMock())
    monkeypatch.setattr(f"{_AGENT_SESSION_MOD}.get_job_context", lambda **_: ctx)
    model = FakeRealtimeModel()
    model.bring_up_error = RuntimeError("cannot start")
    session = AgentSession(llm=model)
    session.input.audio = FakeAudioInput()
    session.output.audio = FakeAudioOutput()

    with patch(f"{_AGENT_SESSION_MOD}.RecorderIO") as mock_cls:
        recorder = mock_cls.return_value
        recorder.record_input.side_effect = lambda x: x
        recorder.record_output.side_effect = lambda x: x
        recorder.start = AsyncMock()
        recorder.aclose = AsyncMock()
        recorder.recording = False
        recorder.output_path = Path("/tmp/test-session/audio.ogg")
        recorder.recording_started_at = 1_700_000_000.0
        with pytest.raises(RuntimeError, match="cannot start"):
            await session.start(SimpleAgent(), record=True)

    recorder.aclose.assert_awaited_once()
    report = ctx.make_session_report()
    assert report.audio_recording_path == Path("/tmp/test-session/audio.ogg")
    assert report.audio_recording_started_at == 1_700_000_000.0


async def test_a_recorder_that_does_not_finish_closing_is_not_kept_for_the_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recorder whose close timed out still counts as recording: kept, job end would wait on
    it again with no limit. The job reports the failed session without its audio instead."""
    from livekit.agents import JobContext

    from .fake_realtime import FakeRealtimeModel
    from .test_startup_spans import _info, _mock_room

    ctx = JobContext(
        proc=MagicMock(),
        info=_info(),
        room=_mock_room(),
        on_connect=lambda: None,
        on_shutdown=lambda reason: None,
        inference_executor=MagicMock(),
    )
    monkeypatch.setattr(ctx, "_init_recording", MagicMock())
    monkeypatch.setattr(f"{_AGENT_SESSION_MOD}.get_job_context", lambda **_: ctx)
    model = FakeRealtimeModel()
    model.bring_up_error = RuntimeError("cannot start")
    session = AgentSession(llm=model)
    session.input.audio = FakeAudioInput()
    session.output.audio = FakeAudioOutput()

    async def encoder_stuck() -> None:
        await asyncio.Event().wait()

    with patch(f"{_AGENT_SESSION_MOD}.RecorderIO") as mock_cls:
        recorder = mock_cls.return_value
        recorder.record_input.side_effect = lambda x: x
        recorder.record_output.side_effect = lambda x: x
        recorder.start = AsyncMock()
        recorder.aclose = encoder_stuck
        recorder.recording = True
        with pytest.raises(RuntimeError, match="cannot start"):
            await session.start(SimpleAgent(), record=True)

    assert session._recorder_io is None
    report = ctx.make_session_report()
    assert report.audio_recording_path is None


async def test_a_close_that_fails_in_the_rollback_does_not_leave_the_rest_open(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each part a failed start opened is closed on its own: one that raises is logged."""
    from livekit.agents.voice.agent_activity import AgentActivity

    from .fake_realtime import FakeRealtimeModel

    model = FakeRealtimeModel()
    model.bring_up_error = RuntimeError("cannot start")
    session = AgentSession(llm=model, ivr_detection=True)
    session.input.audio = FakeAudioInput()
    session.output.audio = FakeAudioOutput()
    session.output.transcription = FakeTextOutput()
    mock_ctx = _make_mock_job_ctx()
    real_aclose = AgentActivity.aclose

    async def aclose_then_raise(activity: AgentActivity) -> None:
        await real_aclose(activity)
        raise RuntimeError("close failed")

    with (
        _patch_job_ctx(mock_ctx, patch_recorder=True) as mock_cls,
        patch.object(AgentActivity, "aclose", aclose_then_raise),
        caplog.at_level(logging.ERROR, logger="livekit.agents"),
    ):
        assert mock_cls is not None
        # the start's own error, not the close's
        with pytest.raises(RuntimeError, match="cannot start"):
            await session.start(SimpleAgent(), record=True)

    assert any("failed to close part of a failed" in m for m in caplog.messages)
    mock_cls.return_value.aclose.assert_awaited_once()
    assert session._ivr_activity is None
    assert session._start_failed
    assert session._session_span is None
    assert session._session_ctx_token is None


async def test_a_start_that_fails_before_bring_up_still_gives_way_as_primary() -> None:
    """A failure before start() sets anything up to roll back (here invalid recording options
    for the job) must not keep the primary designation from the next session."""
    session = _create_simple_session()
    mock_ctx = _make_mock_job_ctx()
    mock_ctx._init_recording.side_effect = ValueError("audio upload requires transcript upload")

    with _patch_job_ctx(mock_ctx, patch_recorder=True):
        with pytest.raises(ValueError, match="requires transcript"):
            await session.start(SimpleAgent(), record=True)
        assert session._start_failed
        assert session._session_span is None
        assert session._session_ctx_token is None

        mock_ctx._init_recording.side_effect = None
        fresh = _create_simple_session()
        await fresh.start(SimpleAgent(), record=True)
        assert mock_ctx._primary_agent_session is fresh
        await _cleanup(fresh)


async def test_taking_over_from_a_failed_primary_refuses_a_record_it_cannot_honor() -> None:
    """The job set its recording up once, for the session that failed: a takeover passing other
    `record` options would silently not get them, so it is refused, as a second primary is."""
    from .fake_realtime import FakeRealtimeModel

    model = FakeRealtimeModel()
    model.bring_up_error = RuntimeError("cannot start")
    mock_ctx = _make_mock_job_ctx()
    mock_ctx._recording_initialized = True

    with _patch_job_ctx(mock_ctx, patch_recorder=True):
        failed = AgentSession(llm=model)
        with pytest.raises(RuntimeError, match="cannot start"):
            await failed.start(SimpleAgent(), record=False)

        fresh = _create_simple_session()
        with pytest.raises(RuntimeError, match="recording was already set up"):
            await fresh.start(SimpleAgent(), record=True)
        # refused before claiming anything: the failed one is still the job's primary
        assert mock_ctx._primary_agent_session is failed
        assert not fresh._start_failed


async def test_taking_over_from_a_failed_primary_without_record_warns_its_recording_stays(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without `record`, the takeover goes ahead with the job's recording, which it adopts, so
    its recorder and report upload match what the job set up, and says so."""
    from .fake_realtime import FakeRealtimeModel

    model = FakeRealtimeModel()
    model.bring_up_error = RuntimeError("cannot start")
    mock_ctx = _make_mock_job_ctx()
    mock_ctx._recording_initialized = True

    with (
        _patch_job_ctx(mock_ctx, patch_recorder=True),
        caplog.at_level(logging.WARNING, logger="livekit.agents"),
    ):
        failed = AgentSession(llm=model)
        with pytest.raises(RuntimeError, match="cannot start"):
            await failed.start(SimpleAgent(), record=False)

        fresh = _create_simple_session()
        await fresh.start(SimpleAgent())
        assert mock_ctx._primary_agent_session is fresh
        assert fresh._opts.recording_options == failed._opts.recording_options
        # the job's recording uploads no audio, so no recorder is made for it either
        assert fresh._recorder_io is None
        await _cleanup(fresh)

    assert any("taking over as primary" in m for m in caplog.messages)


async def test_a_failed_start_keeps_a_tool_the_developer_also_gave_ivr() -> None:
    """IVR appends its own send_dtmf_events: the rollback removes that copy, not the one the
    developer passed in tools."""
    from livekit.agents.beta.tools.send_dtmf import send_dtmf_events

    from .fake_realtime import FakeRealtimeModel

    model = FakeRealtimeModel()
    model.bring_up_error = RuntimeError("cannot start")
    session = AgentSession(llm=model, tools=[send_dtmf_events], ivr_detection=True)
    session.input.audio = FakeAudioInput()
    session.output.audio = FakeAudioOutput()
    session.output.transcription = FakeTextOutput()
    tools_before = list(session._tools)
    assert send_dtmf_events in tools_before

    with _patch_job_ctx(_make_mock_job_ctx(), patch_recorder=True):
        with pytest.raises(RuntimeError, match="cannot start"):
            await session.start(SimpleAgent(), record=True)

    assert session._tools == tools_before


async def test_a_restart_refused_before_claiming_primary_keeps_the_job_reporting_its_run() -> None:
    """A session that ran and closed is still the session the job reports: a restart of it
    refused before it claims anything must not hand that to the next session."""
    mock_ctx = _make_mock_job_ctx()
    with _patch_job_ctx(mock_ctx, patch_recorder=True):
        ran = _create_simple_session()
        await ran.start(SimpleAgent(), record=True)
        await _cleanup(ran)
        assert mock_ctx._primary_agent_session is ran

        with pytest.raises(ValueError, match="bit_rate"):
            await ran.start(SimpleAgent(), record={"audio": True, "bit_rate": 1_000_000})
        assert not ran._start_failed

        other = _create_simple_session()
        await other.start(SimpleAgent(), record=False)
        assert mock_ctx._primary_agent_session is ran
        await _cleanup(other)


async def test_taking_over_does_not_warn_when_the_failed_start_set_no_recording_up(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """If the failed start never got to set the job's recording up, this session's `record`
    is the one the job applies: nothing to warn about."""
    from .fake_realtime import FakeRealtimeModel

    model = FakeRealtimeModel()
    model.bring_up_error = RuntimeError("cannot start")
    mock_ctx = _make_mock_job_ctx()
    mock_ctx._recording_initialized = False

    with (
        _patch_job_ctx(mock_ctx, patch_recorder=True),
        caplog.at_level(logging.WARNING, logger="livekit.agents"),
    ):
        with pytest.raises(RuntimeError, match="cannot start"):
            await AgentSession(llm=model).start(SimpleAgent(), record=False)

        fresh = _create_simple_session()
        await fresh.start(SimpleAgent(), record=True)
        assert mock_ctx._primary_agent_session is fresh
        await _cleanup(fresh)

    assert not any("taking over as primary" in m for m in caplog.messages)


def test_telemetry_token_comes_from_a_job_that_still_has_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Jobs that run in threads share the pipeline: when the job that started last ends and
    its token expires, the exports use the token of a job that still renews its own."""
    from livekit.agents.telemetry import traces

    monkeypatch.setattr(traces, "_job_token_sources", {})
    monkeypatch.setattr(traces, "_ended_token_jobs", set())
    tokens: dict[str, str | None] = {"AJ_a": "token-a", "AJ_b": "token-b"}
    traces._set_job_token_source("AJ_a", lambda: tokens["AJ_a"])
    traces._set_job_token_source("AJ_b", lambda: tokens["AJ_b"])

    assert traces._job_observability_token() == "token-b"
    assert traces._job_observability_token("AJ_a") == "token-a"  # a job's own upload

    traces._end_job_token_source("AJ_b")
    tokens["AJ_b"] = None  # the job ended and its last token expired
    assert traces._job_observability_token() == "token-a"
    assert traces._job_observability_token("AJ_b") == "token-a"

    traces._set_job_token_source("AJ_c", lambda: "token-c")
    assert list(traces._job_token_sources) == ["AJ_a", "AJ_c"]


def test_telemetry_token_source_of_a_running_job_is_kept_while_it_has_no_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job that still runs can be without a token for a moment, while it waits to ask
    again: another job that starts then must not drop its source."""
    from livekit.agents.telemetry import traces

    monkeypatch.setattr(traces, "_job_token_sources", {})
    monkeypatch.setattr(traces, "_ended_token_jobs", set())
    tokens: dict[str, str | None] = {"AJ_a": None, "AJ_b": "token-b"}
    traces._set_job_token_source("AJ_a", lambda: tokens["AJ_a"])
    traces._set_job_token_source("AJ_b", lambda: tokens["AJ_b"])
    assert list(traces._job_token_sources) == ["AJ_a", "AJ_b"]

    tokens["AJ_a"] = "token-a"  # the retry got it
    traces._end_job_token_source("AJ_b")
    tokens["AJ_b"] = None
    assert traces._job_observability_token() == "token-a"


def test_telemetry_token_source_is_set_while_another_job_sets_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Jobs in threads register at the same time: a source added during another job's
    registration must not make that one fail."""
    from livekit.agents.telemetry import traces

    monkeypatch.setattr(traces, "_job_token_sources", {})
    monkeypatch.setattr(traces, "_ended_token_jobs", set())

    def _source_a() -> str:
        traces._job_token_sources.setdefault("AJ_c", lambda: "token-c")  # the other thread
        return "token-a"

    traces._set_job_token_source("AJ_a", _source_a)
    traces._end_job_token_source("AJ_a")  # its source is read when the next job starts
    traces._set_job_token_source("AJ_b", lambda: "token-b")
    assert list(traces._job_token_sources) == ["AJ_a", "AJ_c", "AJ_b"]


def test_setup_cloud_tracer_skips_the_log_handler_after_the_hand_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from livekit.agents import _hosted_logs
    from livekit.agents.telemetry import traces as traces_mod

    monkeypatch.setattr(_hosted_logs, "_handed_off", True)
    with _stub_cloud_tracer_deps():
        _setup_cloud_tracer_for_job()
        cloud = traces_mod._cloud
        assert cloud._log_batch_processor is not None
        assert cloud.log_handler is None or cloud.log_handler not in logging.getLogger().handlers
