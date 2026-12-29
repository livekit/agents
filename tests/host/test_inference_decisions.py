"""Unit tests for livekit.agents.inference.DecisionModel.

Covers credential resolution, the gateway request (URL, minted token, headers,
SystemOne body), answer decoding including the gateway's ``refusal`` answer,
the request id header, and error mapping for the gateway's error body.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

import jwt
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from multidict import CIMultiDict

from livekit.agents import APIError, APIStatusError, APITimeoutError, _core
from livekit.agents.inference import DecisionModel
from livekit.agents.llm import ChatContext, decisions
from livekit.agents.metrics import DecisionMetrics
from livekit.agents.types import APIConnectOptions

HEADER_CLIENT_FEATURE = "X-LiveKit-Client-Feature"
HEADER_USER_AGENT = "User-Agent"
QUESTIONS: dict[str, decisions.Decision] = {
    "human": decisions.Probability("The caller wants a human."),
    "intent": decisions.Choice("Intent?", options={"booking": "Reservation", "other": "Other"}),
    "frustration": decisions.Score("Frustration?", levels=["Calm", "Annoyed", "Angry"]),
}


def response_body() -> dict[str, Any]:
    return {
        "model": "jev-1.13.0",
        "answers": {
            "human": {"type": "noul", "noul": 0.9},
            "intent": {
                "type": "choice",
                "choice": "booking",
                "probabilities": {"booking": 0.8, "other": 0.2},
                "confidence": 0.5,
            },
            "frustration": {
                "type": "score",
                "score": 1.4,
                "probabilities": {"0": 0.1, "1": 0.4, "2": 0.5},
                "legend": {"0": "Calm", "1": "Annoyed", "2": "Angry"},
                "confidence": 0.1,
            },
        },
        "usage": {"input_tokens": 50, "output_tokens": 0},
    }


@contextlib.asynccontextmanager
async def _gateway(handler):  # type: ignore[no-untyped-def]
    app = web.Application()
    app.router.add_post("/v1/decisions", handler)
    server = TestServer(app)
    await server.start_server()
    try:
        yield str(server.make_url("/v1"))
    finally:
        await server.close()


def _model(base_url: str, **kwargs: Any) -> DecisionModel:
    defaults: dict[str, Any] = {
        "api_key": "test-key",
        "api_secret": "test-secret-for-inference-decisions",
        "base_url": base_url,
    }
    defaults.update(kwargs)
    return DecisionModel(**defaults)


def _json_handler(body: dict[str, Any], status: int = 200, captured: dict[str, Any] | None = None):  # type: ignore[no-untyped-def]
    async def handler(request: web.Request) -> web.Response:
        if captured is not None:
            captured["headers"] = request.headers.copy()
            captured["body"] = await request.json()
            captured["calls"] = captured.get("calls", 0) + 1
        return web.json_response(body, status=status, headers={"X-LiveKit-Request-Id": "req-1"})

    return handler


class TestCredentials:
    async def test_env_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("LIVEKIT_INFERENCE_API_KEY", raising=False)
        monkeypatch.delenv("LIVEKIT_INFERENCE_API_SECRET", raising=False)
        monkeypatch.setenv("LIVEKIT_API_KEY", "env-key")
        secret = "test-environment-secret-for-inference-decisions"
        monkeypatch.setenv("LIVEKIT_API_SECRET", secret)
        captured: dict[str, Any] = {}
        async with _gateway(_json_handler(response_body(), captured=captured)) as url:
            await DecisionModel(base_url=url).evaluate(input="hi", decisions=QUESTIONS)
        token = captured["headers"]["Authorization"].removeprefix("Bearer ")
        assert jwt.decode(token, secret, algorithms=["HS256"])["iss"] == "env-key"

    def test_missing_key_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for var in (
            "LIVEKIT_INFERENCE_API_KEY",
            "LIVEKIT_API_KEY",
            "LIVEKIT_INFERENCE_API_SECRET",
            "LIVEKIT_API_SECRET",
        ):
            monkeypatch.delenv(var, raising=False)
        with pytest.raises(ValueError):
            DecisionModel(base_url="https://x/v1")

    def test_model_identity(self) -> None:
        model = DecisionModel(api_key="k", api_secret="s", base_url="https://x/v1")
        assert model.model == "openai/gpt-6-luna-decisions"
        assert model.provider == "livekit"
        assert model.capabilities.decision_kinds == ["probability", "choice", "score"]


async def test_request_targets_gateway_with_minted_token() -> None:
    captured: dict[str, Any] = {}
    async with _gateway(_json_handler(response_body(), captured=captured)) as url:
        model = _model(url)
        context = ChatContext.empty()
        context.add_message(role="user", content="Please book a table.")
        response = await model.evaluate(input=context, decisions=QUESTIONS)

    headers = captured["headers"]
    scheme, token = headers["Authorization"].split(" ", 1)
    assert scheme == "Bearer"
    claims = jwt.decode(token, "test-secret-for-inference-decisions", algorithms=["HS256"])
    assert claims["iss"] == "test-key"
    assert claims["inference"] == {"perform": True}
    assert headers[HEADER_USER_AGENT].startswith("LiveKit Agents/")
    assert headers["Content-Type"] == "application/json"

    body = captured["body"]
    assert body == {
        "model": "openai/gpt-6-luna-decisions",
        "state": "user: Please book a table.",
        "questions": {
            "human": {"type": "noul", "instructions": "The caller wants a human."},
            "intent": {
                "type": "choice",
                "instructions": "Intent?",
                "criteria": {"booking": "Reservation", "other": "Other"},
            },
            "frustration": {
                "type": "score",
                "instructions": "Frustration?",
                "criteria": ["Calm", "Annoyed", "Angry"],
            },
        },
    }

    assert response.results["human"].value == 0.9
    assert response.results["intent"].value == "booking"
    assert response.results["intent"].provider_data["confidence"] == 0.5
    score = response.results["frustration"]
    assert score.kind == "score"
    assert score.value == 1.4
    assert score.probabilities == {0: 0.1, 1: 0.4, 2: 0.5}
    assert score.levels == ["Calm", "Annoyed", "Angry"]
    assert response.errors == {}
    assert response.model == "jev-1.13.0"
    assert response.provider == "livekit"
    assert response.input_tokens == 50
    assert response.output_tokens == 0


async def test_extra_headers_go_out_below_the_sdk_headers_on_that_call_only() -> None:
    headers: list[CIMultiDict[str]] = []

    async def handler(request: web.Request) -> web.Response:
        headers.append(request.headers.copy())
        return web.json_response(response_body())

    async with _gateway(handler) as url:
        model = _model(url)
        await model.evaluate(
            input="",
            decisions=QUESTIONS,
            extra_headers={
                HEADER_CLIENT_FEATURE: "AMD",
                HEADER_USER_AGENT: "caller",
                "authorization": "caller",
            },
        )
        await model.evaluate(input="", decisions=QUESTIONS)

    tagged, untagged = headers
    assert tagged[HEADER_CLIENT_FEATURE] == "AMD"
    assert tagged[HEADER_USER_AGENT].startswith("LiveKit Agents/")
    assert tagged["Authorization"].startswith("Bearer ")
    assert len(tagged.getall("authorization")) == 1
    assert HEADER_CLIENT_FEATURE not in untagged


async def test_region_restriction_is_sent_with_the_request() -> None:
    captured: dict[str, Any] = {}
    async with _gateway(_json_handler(response_body(), captured=captured)) as url:
        await _model(url, region_restrictions="eu").evaluate(input="", decisions=QUESTIONS)

    assert captured["headers"]["X-LiveKit-Deployment-Tags"] == "eu"


@pytest.mark.parametrize(
    ("region", "expected"),
    [
        (None, "openai/gpt-6-luna-decisions"),
        ("us", "openai-us/gpt-6-luna-decisions"),
        ("eu", "openai-eu/gpt-6-luna-decisions"),
    ],
)
def test_default_model_is_served_in_the_region(region: Any, expected: str) -> None:
    credentials = {"api_key": "test-key", "api_secret": "test-secret-for-inference-decisions"}
    assert DecisionModel(region_restrictions=region, **credentials).model == expected
    named = DecisionModel("microsoft-eu/decision-1", region_restrictions=region, **credentials)
    assert named.model == "microsoft-eu/decision-1"


def test_region_without_a_default_model_needs_one_named() -> None:
    with pytest.raises(ValueError, match="no default decision model"):
        DecisionModel(region_restrictions="india", api_key="k", api_secret="s")


async def test_request_id_comes_from_gateway_header() -> None:
    async with _gateway(_json_handler(response_body())) as url:
        response = await _model(url).evaluate(input="", decisions=QUESTIONS)
    assert response.request_id == "req-1"


async def test_model_falls_back_to_configured_model() -> None:
    body = response_body()
    del body["model"]
    async with _gateway(_json_handler(body)) as url:
        model = _model(url, model="livekit/clef-omni")
        response = await model.evaluate(input="", decisions=QUESTIONS)
    assert response.model == "livekit/clef-omni"


@pytest.mark.parametrize(
    ("fallback", "sent"),
    [
        ("typesafe/jev", [{"model": "typesafe/jev"}]),
        (
            ["typesafe/jev", "livekit/clef-omni"],
            [{"model": "typesafe/jev"}, {"model": "livekit/clef-omni"}],
        ),
        ([], []),  # turns off the gateway's default fallback
    ],
)
async def test_fallback_models_are_sent_to_the_gateway(
    fallback: str | list[str], sent: list[dict[str, str]]
) -> None:
    captured: dict[str, Any] = {}
    async with _gateway(_json_handler(response_body(), captured=captured)) as url:
        await _model(url, fallback=fallback).evaluate(input="", decisions=QUESTIONS)
    assert captured["body"]["fallback"] == {"models": sent}


@pytest.mark.parametrize(
    ("body_model", "reported"), [("jev-1.13.0", "jev-1.13.0"), (None, "typesafe/jev")]
)
async def test_response_names_the_fallback_model_that_answered(
    body_model: str | None, reported: str
) -> None:
    body = response_body()
    if body_model is None:
        del body["model"]

    async def handler(request: web.Request) -> web.Response:
        return web.json_response(
            body, headers={"X-Livekit-Inference-Decisions-Model-Fallback": "typesafe/jev"}
        )

    async with _gateway(handler) as url:
        response = await _model(url).evaluate(input="", decisions=QUESTIONS)
    assert response.model == reported


async def test_positional_legend_is_accepted() -> None:
    # The gateway's OpenAI adapter sends the legend as an array, not keyed by index.
    body = response_body()
    body["answers"]["frustration"]["legend"] = ["Calm", "Annoyed", "Angry"]
    async with _gateway(_json_handler(body)) as url:
        response = await _model(url).evaluate(input="", decisions=QUESTIONS)
    assert response.errors == {}
    score = response.results["frustration"]
    assert score.kind == "score"
    assert score.levels == ["Calm", "Annoyed", "Angry"]


@pytest.mark.parametrize("legend", [["Calm", "Annoyed"], ["Angry", "Annoyed", "Calm"]])
async def test_positional_legend_must_match_levels(legend: list[str]) -> None:
    body = response_body()
    body["answers"]["frustration"]["legend"] = legend
    async with _gateway(_json_handler(body)) as url:
        response = await _model(url).evaluate(input="", decisions=QUESTIONS)
    assert set(response.errors) == {"frustration"}


async def test_refusal_is_a_per_decision_error() -> None:
    body = response_body()
    body["answers"]["intent"] = {"type": "refusal"}
    async with _gateway(_json_handler(body)) as url:
        response = await _model(url).evaluate(input="", decisions=QUESTIONS)
    assert set(response.results) == {"human", "frustration"}
    assert "declined" in response.errors["intent"]


@pytest.mark.parametrize("failure", ["missing", "malformed", "wrong_kind", "unknown_label"])
async def test_invalid_answer_is_reported_without_dropping_the_batch(failure: str) -> None:
    body = response_body()
    if failure == "missing":
        del body["answers"]["intent"]
    elif failure == "malformed":
        body["answers"]["intent"] = {"type": "choice"}
    elif failure == "wrong_kind":
        body["answers"]["intent"] = {"type": "noul", "noul": 0.5}
    else:
        body["answers"]["intent"]["choice"] = "invented"
    captured: dict[str, Any] = {}
    async with _gateway(_json_handler(body, captured=captured)) as url:
        response = await _model(url).evaluate(input="", decisions=QUESTIONS)
    assert set(response.results) == {"human", "frustration"}
    assert set(response.errors) == {"intent"}
    assert captured["calls"] == 1


async def test_gateway_error_body_is_surfaced_and_not_retried() -> None:
    body = {
        "type": "not_enabled",
        "error": "decisions are not enabled for this project",
        "hint": "",
    }
    captured: dict[str, Any] = {}
    async with _gateway(_json_handler(body, status=403, captured=captured)) as url:
        with pytest.raises(APIStatusError) as error:
            await _model(url).evaluate(
                input="",
                decisions=QUESTIONS,
                conn_options=APIConnectOptions(max_retry=2, retry_interval=0),
            )
    assert error.value.status_code == 403
    assert "not enabled" in error.value.message
    assert error.value.request_id == "req-1"
    assert error.value.body == body
    assert captured["calls"] == 1


async def test_capacity_error_is_retried() -> None:
    body = {"type": "provider_capacity", "error": "shared capacity", "hint": "retry later"}
    captured: dict[str, Any] = {}
    async with _gateway(_json_handler(body, status=503, captured=captured)) as url:
        with pytest.raises(APIStatusError) as error:
            await _model(url).evaluate(
                input="",
                decisions=QUESTIONS,
                conn_options=APIConnectOptions(max_retry=1, retry_interval=0),
            )
    assert error.value.status_code == 503
    assert captured["calls"] == 2


async def test_non_json_success_response_is_not_retried() -> None:
    calls = {"n": 0}

    async def handler(request: web.Request) -> web.Response:
        calls["n"] += 1
        return web.Response(text="<html>", content_type="text/html")

    async with _gateway(handler) as url:
        with pytest.raises(APIError) as error:
            await _model(url).evaluate(
                input="",
                decisions=QUESTIONS,
                conn_options=APIConnectOptions(max_retry=2, retry_interval=0),
            )
    assert not error.value.retryable
    assert calls["n"] == 1


async def test_unknown_answer_rejects_the_batch() -> None:
    body = response_body()
    body["answers"]["unexpected"] = {"type": "noul", "noul": 0.5}
    async with _gateway(_json_handler(body)) as url:
        with pytest.raises(APIError):
            await _model(url).evaluate(input="", decisions=QUESTIONS)


@pytest.mark.parametrize("regions", [[], ["us", "eu"], "unknown", ""])
def test_invalid_regions_cannot_lift_the_restriction(regions: Any) -> None:
    with pytest.raises(ValueError, match="region_restrictions"):
        DecisionModel(region_restrictions=regions, api_key="k", api_secret="s")


def test_regional_gateway_and_explicit_overrides(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("LIVEKIT_INFERENCE_URL", raising=False)
    monkeypatch.delenv("LIVEKIT_URL", raising=False)

    def model(**options: Any) -> DecisionModel:
        return DecisionModel(
            region_restrictions=["eu", "eu"], api_key="k", api_secret="s", **options
        )

    assert model()._core_base_url == "https://eu.agent-gateway.livekit.cloud/v1"
    monkeypatch.setenv("LIVEKIT_URL", "wss://test.staging.livekit.cloud")
    with pytest.raises(ValueError, match="staging"):
        model()
    monkeypatch.setenv("LIVEKIT_INFERENCE_URL", "https://override/v1")
    assert model()._core_base_url == "https://override/v1"
    assert "LIVEKIT_INFERENCE_URL" in caplog.text
    assert "eu" in caplog.text
    caplog.clear()
    assert model(base_url="https://explicit/v1")._core_base_url == "https://explicit/v1"
    monkeypatch.setenv("LIVEKIT_INFERENCE_URL", "https://eu.agent-gateway.livekit.cloud/v1")
    assert model()._core_base_url == "https://eu.agent-gateway.livekit.cloud/v1"
    assert "LIVEKIT_INFERENCE_URL" not in caplog.text


async def test_gateway_uses_native_transport_and_emits_metrics_through_fallback() -> None:
    from livekit.agents.llm import DecisionModelFallbackAdapter

    async with _gateway(_json_handler(response_body())) as url:
        model = _model(url)
        adapter = DecisionModelFallbackAdapter([model])
        metrics: list[DecisionMetrics] = []
        adapter.on("metrics_collected", metrics.append)
        try:
            response = await adapter.evaluate(input="hello", decisions=QUESTIONS)
            assert response.request_id == "req-1"
            [usage] = metrics
            assert usage.request_id == "req-1"
            assert usage.label == model.label
            assert usage.input_tokens == 50
        finally:
            await adapter.aclose()
            await model.aclose()


async def test_guardrail_uses_gateway_without_a_host_http_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from livekit.agents import Agent, VoiceSession
    from livekit.agents.beta import BlockResponse, DecisionGuardrail, GuardrailDecisionEvent
    from tests.fakes import FakeLLM

    captured: dict[str, Any] = {}
    async with _gateway(_json_handler(response_body(), captured=captured)) as url:
        monkeypatch.setenv("LIVEKIT_INFERENCE_URL", url)
        monkeypatch.setenv("LIVEKIT_INFERENCE_API_KEY", "test-key")
        monkeypatch.setenv("LIVEKIT_INFERENCE_API_SECRET", "test-secret-for-inference-decisions")
        session = VoiceSession(llm=FakeLLM(["Unchecked."]))
        guard = DecisionGuardrail(session, model="openai/gpt-6-luna-decisions")

        @guard.on_user_turn(decisions=QUESTIONS, eager=False)
        def check(ev: GuardrailDecisionEvent) -> BlockResponse | None:
            return BlockResponse("Booking.") if ev.get("intent") == "booking" else None

        async with session:
            await session.start(Agent(instructions="Help."))
            await session.generate_reply(user_input="Book a table.")

    assert captured["calls"] == 1
    assert captured["body"]["state"] == "Book a table."
    assert [m.text_content for m in session.history.messages()] == ["Book a table.", "Booking."]


async def test_slow_gateway_obeys_the_decision_deadline() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def handler(request: web.Request) -> web.Response:
        started.set()
        await release.wait()
        return web.json_response(response_body())

    async with _gateway(handler) as url:
        task = asyncio.create_task(
            _model(url).evaluate(
                input="hi",
                decisions=QUESTIONS,
                conn_options=APIConnectOptions(max_retry=0, read_timeout=10),
            )
        )
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            _core.skip_host_time(10)
            with pytest.raises(APITimeoutError):
                await asyncio.wait_for(task, timeout=2)
        finally:
            release.set()
