"""Unit tests for shared LiveKit Inference request metadata."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import aiohttp
import httpx2 as httpx
import openai
import pytest
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

import livekit.agents.inference._utils as inference_utils
import livekit.agents.job as job_module
from livekit import api
from livekit.agents import inference
from livekit.agents.inference._utils import (
    HEADER_SESSION_ID,
    _resolve_region_restrictions,
    create_access_token,
    create_api_error_from_response,
    create_inference_request_id,
    extract_quota_usage,
    get_inference_headers,
)
from livekit.agents.inference.llm import LLMStream
from livekit.agents.inference.responses import LLM as ResponsesLLM

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("status", "headers", "retryable", "message"),
    [
        (429, {}, True, "Invalid response status"),
        (429, {"x-should-retry": "false"}, False, "Invalid response status"),
        (401, {}, False, "Invalid response status"),
        (
            429,
            {"x-livekit-inference-quota-message": "STT concurrent connection limit reached."},
            True,
            "STT concurrent connection limit reached.",
        ),
    ],
)
def test_handshake_error_preserves_retry_policy(
    status: int, headers: dict[str, str], retryable: bool, message: str
) -> None:
    url = URL("https://example.livekit.cloud/v1/stt")
    error = aiohttp.WSServerHandshakeError(
        request_info=aiohttp.RequestInfo(url, "GET", CIMultiDictProxy(CIMultiDict()), url),
        history=(),
        status=status,
        message="Invalid response status",
        headers=CIMultiDict(headers),
    )
    result = create_api_error_from_response(error)

    assert message in result.message
    assert result.status_code == status
    assert result.retryable is retryable
    assert result.body is None


def test_inference_class_has_public_import() -> None:
    assert inference.InferenceClass is inference_utils.InferenceClass


@pytest.mark.parametrize(
    ("value", "resolved"),
    [(None, None), ("eu", "eu"), (["eu"], "eu"), (["us", "us"], "us")],
)
def test_region_restrictions_resolve_to_one_region(value: object, resolved: str | None) -> None:
    assert _resolve_region_restrictions(value) == resolved  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ("", "region_restrictions is empty"),
        ([], "region_restrictions is empty"),
        ("EU", "unsupported region_restrictions"),
        (["eu", "mars"], "unsupported region_restrictions"),
        ("japan", "use one of .'us', 'eu', 'india'."),
        (["us", "eu"], "one region per model"),
    ],
)
def test_region_restrictions_the_gateway_cannot_enforce_raise(value: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        inference.LLM(
            "openai/gpt-4.1",
            api_key="key",
            api_secret="secret",
            region_restrictions=value,  # type: ignore[arg-type]
        )


_GATEWAY = "agent-gateway.livekit.cloud/v1"
_STAGING = "agent-gateway.staging.livekit.cloud/v1"
_STAGING_ENV = {"LIVEKIT_URL": "wss://project.staging.livekit.cloud"}
_CUSTOM_ENV = {"LIVEKIT_INFERENCE_URL": "https://custom.example/v1"}
_HOSTED_ENV = {"LIVEKIT_INFERENCE_URL": "http://nearby/v1", "LIVEKIT_REMOTE_EOT_URL": "http://eot"}


@pytest.mark.parametrize(
    ("region", "env", "expected"),
    [
        (None, {}, f"https://{_GATEWAY}"),
        ("us", {}, f"https://us.{_GATEWAY}"),
        ("eu", {}, f"https://eu.{_GATEWAY}"),
        ("india", {}, f"https://india.{_GATEWAY}"),
        ("us", _STAGING_ENV, f"https://us.{_STAGING}"),
        ("india", _STAGING_ENV, f"https://india.{_STAGING}"),
        # LIVEKIT_INFERENCE_URL always wins, also when LiveKit Cloud sets it on hosted agents
        ("eu", _CUSTOM_ENV, "https://custom.example/v1"),
        (None, _HOSTED_ENV, "http://nearby/v1"),
        ("eu", _HOSTED_ENV, "http://nearby/v1"),
        ("eu", _STAGING_ENV | _CUSTOM_ENV, "https://custom.example/v1"),
    ],
)
def test_region_restriction_selects_the_regional_gateway(
    monkeypatch: pytest.MonkeyPatch, region: str | None, env: dict[str, str], expected: str
) -> None:
    for name in ("LIVEKIT_INFERENCE_URL", "LIVEKIT_URL", "LIVEKIT_REMOTE_EOT_URL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert inference_utils.get_default_inference_url(region) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("region", "url", "warns"),
    [
        ("eu", "http://nearby/v1", True),
        ("eu", f"https://us.{_GATEWAY}", True),
        ("eu", f"https://eu.{_GATEWAY}", False),
        (None, "http://nearby/v1", False),
        ("eu", "", False),
    ],
)
def test_region_restriction_warns_when_a_set_url_keeps_the_gateway(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    region: str | None,
    url: str,
    warns: bool,
) -> None:
    monkeypatch.delenv("LIVEKIT_URL", raising=False)
    monkeypatch.setenv("LIVEKIT_INFERENCE_URL", url)

    with caplog.at_level("WARNING", logger="livekit.agents"):
        inference_utils.get_default_inference_url(region)  # type: ignore[arg-type]

    assert ("pass its URL as base_url" in caplog.text) is warns


def test_region_without_a_staging_gateway_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LIVEKIT_INFERENCE_URL", raising=False)
    for name, value in _STAGING_ENV.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match="staging has no gateway in 'eu'"):
        inference_utils.get_default_inference_url("eu")


@pytest.mark.parametrize(
    ("model_cls", "args", "url"),
    [
        (inference.LLM, ("openai/gpt-4.1",), lambda m: m._opts.base_url),
        (ResponsesLLM, ("openai/gpt-4.1",), lambda m: m._opts.base_url),
        (inference.STT, ("deepgram/nova-3",), lambda m: m._opts.base_url),
        (inference.TTS, ("cartesia/sonic-3",), lambda m: m._opts.base_url),
        (inference.DecisionModel, (), lambda m: m._base_url),
        (inference.RealtimeModel, ("openai/gpt-realtime",), lambda m: m._opts.base_url),
        (inference.RealtimeModel, ("meta/muse-realtime-voice-1.0",), lambda m: m._opts.url),
        (inference.DuplexModel, ("openai/gpt-live-1",), lambda m: m._opts.base_url),
        (
            inference.GeminiLiveDuplexModel,
            ("google/gemini-live-duplex-1",),
            lambda m: m._opts.base_url,
        ),
    ],
)
def test_models_use_the_regional_gateway_unless_given_a_base_url(
    monkeypatch: pytest.MonkeyPatch, model_cls: Any, args: tuple[str, ...], url: Any
) -> None:
    for name in ("LIVEKIT_INFERENCE_URL", "LIVEKIT_URL", "LIVEKIT_REMOTE_EOT_URL"):
        monkeypatch.delenv(name, raising=False)
    options = {"region_restrictions": "eu", "api_key": "key", "api_secret": "secret"}

    assert URL(url(model_cls(*args, **options))).host == "eu.agent-gateway.livekit.cloud"
    custom = model_cls(*args, base_url="https://custom.example/v1", **options)
    assert URL(url(custom)).host == "custom.example"


def test_public_inference_exports_resolve() -> None:
    for name in inference.__all__:
        assert getattr(inference, name) is not None


def test_inference_session_id_is_omitted_without_job_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _no_job_context() -> None:
        raise RuntimeError("no job context")

    monkeypatch.setattr(job_module, "get_job_context", _no_job_context)

    assert HEADER_SESSION_ID not in get_inference_headers()


def test_inference_session_id_is_fresh_and_sdk_owned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    room = SimpleNamespace(sid="RM_test", isconnected=lambda: False)
    ctx = SimpleNamespace(
        job=SimpleNamespace(id="job_test", room=room),
        room=room,
        inference_headers={HEADER_SESSION_ID: "caller_value"},
    )
    suffixes = iter(("first", "second"))

    monkeypatch.setattr(job_module, "get_job_context", lambda: ctx)
    monkeypatch.setattr(
        inference_utils,
        "shortuuid",
        lambda prefix="": prefix + next(suffixes),
    )

    first = get_inference_headers()
    second = get_inference_headers()

    assert first[HEADER_SESSION_ID] == "inference_first"
    assert second[HEADER_SESSION_ID] == "inference_second"


def test_inference_request_id_links_to_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        inference_utils,
        "shortuuid",
        lambda prefix="": prefix + "suffix",
    )

    assert create_inference_request_id("inference_parent", "tts") == "inference_parent_tts_suffix"
    assert (
        create_inference_request_id(None, "eot", fallback_prefix="turn_request_")
        == "turn_request_suffix"
    )


def test_extract_quota_usage_returns_all_stamped_dimensions() -> None:
    """Every quota header the gateway stamps maps to its log-friendly field."""
    headers = {
        "X-LiveKit-Inference-RPM-Limit": "100",
        "X-LiveKit-Inference-RPM-Used": "101",
        "X-LiveKit-Inference-TPM-Limit": "50000",
        "X-LiveKit-Inference-TPM-Used": "48000",
        "X-LiveKit-Inference-Credits-Limit": "1000000",
        "X-LiveKit-Inference-Credits-Used": "999999",
    }

    usage = extract_quota_usage(headers)

    assert usage == {
        "rpm_limit": "100",
        "rpm_used": "101",
        "tpm_limit": "50000",
        "tpm_used": "48000",
        "credits_limit": "1000000",
        "credits_used": "999999",
    }


def test_extract_quota_usage_omits_missing_dimensions() -> None:
    """A dimension the gateway didn't stamp (not enforced) is left out entirely."""
    headers = {
        "X-LiveKit-Inference-RPM-Limit": "100",
        "X-LiveKit-Inference-RPM-Used": "101",
    }

    usage = extract_quota_usage(headers)

    assert usage == {"rpm_limit": "100", "rpm_used": "101"}


def test_extract_quota_usage_empty_when_no_quota_headers() -> None:
    """A response with no quota telemetry yields an empty dict."""
    assert extract_quota_usage({}) == {}
    assert extract_quota_usage({"Content-Type": "application/json"}) == {}


def test_extract_quota_usage_case_insensitive_with_httpx_headers() -> None:
    """HTTP/2 lowercases field names on the wire; httpx.Headers lookup still matches."""
    headers = httpx.Headers(
        {
            "x-livekit-inference-rpm-limit": "100",
            "x-livekit-inference-rpm-used": "42",
        }
    )

    usage = extract_quota_usage(headers)

    assert usage == {"rpm_limit": "100", "rpm_used": "42"}


def test_llm_stream_logs_quota_on_429(caplog: pytest.LogCaptureFixture) -> None:
    """A 429 from the gateway logs a warning carrying the quota snapshot."""
    response = httpx.Response(
        429,
        headers={
            "x-request-id": "req_123",
            "X-LiveKit-Inference-RPM-Limit": "100",
            "X-LiveKit-Inference-RPM-Used": "101",
        },
        request=httpx.Request("POST", "https://agent-gateway.livekit.cloud/v1/chat/completions"),
    )
    err = openai.APIStatusError("rate limited", response=response, body=None)

    # bypass __init__: it spawns the request task; _log_rate_limited only needs _model
    stream = LLMStream.__new__(LLMStream)
    stream._model = "openai/gpt-4o"

    with caplog.at_level(logging.WARNING, logger="livekit.agents"):
        stream._log_rate_limited(err)

    record = next(
        r for r in caplog.records if r.message == "LLM request rate limited by inference gateway"
    )
    assert record.model == "openai/gpt-4o"
    assert record.request_id == "req_123"
    assert record.rpm_limit == "100"
    assert record.rpm_used == "101"
    assert not hasattr(record, "tpm_limit")


def test_llm_stream_logs_429_without_quota_headers(caplog: pytest.LogCaptureFixture) -> None:
    """A 429 with no quota telemetry still logs, just without quota fields."""
    response = httpx.Response(
        429,
        request=httpx.Request("POST", "https://agent-gateway.livekit.cloud/v1/chat/completions"),
    )
    err = openai.APIStatusError("rate limited", response=response, body=None)

    stream = LLMStream.__new__(LLMStream)
    stream._model = "openai/gpt-4o"

    with caplog.at_level(logging.WARNING, logger="livekit.agents"):
        stream._log_rate_limited(err)

    record = next(
        r for r in caplog.records if r.message == "LLM request rate limited by inference gateway"
    )
    assert record.model == "openai/gpt-4o"
    assert not hasattr(record, "rpm_limit")
    assert not hasattr(record, "rpm_used")


@pytest.fixture
def token_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """LIVEKIT_TOKEN without an API key and secret."""
    for name in (
        "LIVEKIT_API_KEY",
        "LIVEKIT_API_SECRET",
        "LIVEKIT_INFERENCE_API_KEY",
        "LIVEKIT_INFERENCE_API_SECRET",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LIVEKIT_TOKEN", "worker-token")


@pytest.mark.usefixtures("token_mode")
def test_inference_sends_the_job_token_in_token_mode() -> None:
    from livekit.agents._token_mode import INFERENCE_CLAIMS
    from livekit.agents.job import _JobContextVar

    assert inference_utils.resolve_credentials(None, None) == ("", "")
    stt = inference.STT("deepgram/nova-3")

    tokens = {INFERENCE_CLAIMS: "inference-token"}
    ctx_token = _JobContextVar.set(MagicMock(_job_token=tokens.get))
    try:
        assert create_access_token("", "") == "inference-token"
        assert create_access_token(stt._opts.api_key, stt._opts.api_secret) == "inference-token"

        # the job has no token yet: never the worker token
        tokens.clear()
        with pytest.raises(RuntimeError, match="needs a running job"):
            create_access_token("", "")
    finally:
        _JobContextVar.reset(ctx_token)

    # outside a job
    with pytest.raises(RuntimeError, match="needs a running job"):
        create_access_token("", "")


@pytest.mark.usefixtures("token_mode")
async def test_inference_llm_is_constructed_before_the_job_in_token_mode() -> None:
    """Process setup can construct a model for its job: no token is needed until a request."""
    from livekit.agents.inference import responses

    llm = inference.LLM("openai/gpt-4.1-mini")
    http_llm = responses.LLM("openai/gpt-4.1-mini", use_websocket=False)
    try:
        assert llm._client.api_key == inference_utils._NO_JOB_TOKEN
        assert (
            http_llm._client is not None
            and http_llm._client.api_key == inference_utils._NO_JOB_TOKEN
        )
        with pytest.raises(RuntimeError, match="needs a running job"):
            await llm._prewarm_impl()
        # prewarm runs once, so it must stay available for the job
        llm.prewarm()
        http_llm.prewarm()
        assert llm._prewarm_task is None and http_llm._prewarm_task is None
    finally:
        await llm.aclose()
        await http_llm.aclose()


def test_inference_signs_with_key_and_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_TOKEN", "worker-token")
    token = create_access_token("devkey", "secret" * 6)

    claims = api.TokenVerifier("devkey", "secret" * 6).verify(token)
    assert claims.inference is not None and claims.inference.perform


def test_inference_without_credentials_still_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LIVEKIT_API_KEY", "LIVEKIT_INFERENCE_API_KEY", "LIVEKIT_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="api_key is required"):
        inference_utils.resolve_credentials(None, None)
