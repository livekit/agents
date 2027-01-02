"""OpenAI Chat Completions against a local HTTP peer."""

from __future__ import annotations

from typing import Any, TypedDict

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import NOT_GIVEN, llm
from livekit.agents.inference.llm import drop_unsupported_params
from livekit.plugins.openai import LLM


class _Request(TypedDict, total=False):
    model: str
    reasoning_effort: str
    temperature: float
    tools: list[dict[str, dict[str, str]]]


@pytest.mark.parametrize("model_name", [None, "gpt-4.1"])
async def test_chat_model_with_function_tools(model_name: str | None) -> None:
    requests: list[_Request] = []

    async def complete(request: web.Request) -> web.Response:
        requests.append(await request.json())
        return web.Response(text="data: [DONE]\n\n", content_type="text/event-stream")

    @llm.function_tool
    async def ping() -> str:
        """Ping."""
        return "pong"

    app = web.Application()
    app.router.add_post("/v1/chat/completions", complete)
    async with TestServer(app) as server:
        url = str(server.make_url("/v1"))
        if model_name is None:
            model = LLM(api_key="test", base_url=url)
        else:
            model = LLM(api_key="test", base_url=url, model=model_name)
        ctx = llm.ChatContext.empty()
        ctx.add_message(role="user", content="hi")
        try:
            async with model.chat(chat_ctx=ctx, tools=[ping]) as stream:
                async for _ in stream:
                    pass
        finally:
            await model.aclose()

    [body] = requests
    assert body.get("model") == (model_name or "gpt-5.4")
    assert [tool["function"]["name"] for tool in body.get("tools", [])] == ["ping"]
    assert body.get("reasoning_effort") is None


async def test_chat_wire_default_model() -> None:
    requests: list[_Request] = []

    async def complete(request: web.Request) -> web.Response:
        requests.append(await request.json())
        return web.Response(text="data: [DONE]\n\n", content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", complete)
    async with TestServer(app) as server:
        model = LLM(api_key="test", base_url=str(server.make_url("/v1")))
        ctx = llm.ChatContext.empty()
        ctx.add_message(role="user", content="hi")
        try:
            async with model.chat(chat_ctx=ctx) as stream:
                async for _ in stream:
                    pass
        finally:
            await model.aclose()

    [body] = requests
    assert body.get("model") == "gpt-5.4"
    assert body.get("reasoning_effort") == "none"


@pytest.mark.parametrize(
    ("model_name", "use_tools", "extra_body", "expected_temp", "expected_effort"),
    [
        (None, False, None, 0.7, "none"),
        (None, True, None, 0.7, None),
        (None, True, {"reasoning_effort": "medium"}, None, "medium"),
        (None, True, {"model": "gpt-5.2"}, 0.7, None),
        ("gpt-5.4-mini", True, None, None, None),
    ],
)
async def test_chat_wire_sampling_follows_effective_effort(
    model_name: str | None,
    use_tools: bool,
    extra_body: dict[str, Any] | None,
    expected_temp: float | None,
    expected_effort: str | None,
) -> None:
    requests: list[_Request] = []

    async def complete(request: web.Request) -> web.Response:
        requests.append(await request.json())
        return web.Response(text="data: [DONE]\n\n", content_type="text/event-stream")

    @llm.function_tool
    async def ping() -> str:
        """Ping."""
        return "pong"

    app = web.Application()
    app.router.add_post("/v1/chat/completions", complete)
    async with TestServer(app) as server:
        url = str(server.make_url("/v1"))
        extra = extra_body if extra_body is not None else NOT_GIVEN
        if model_name is None:
            model = LLM(api_key="test", base_url=url, temperature=0.7, extra_body=extra)
        else:
            model = LLM(
                api_key="test", base_url=url, model=model_name, temperature=0.7, extra_body=extra
            )
        ctx = llm.ChatContext.empty()
        ctx.add_message(role="user", content="hi")
        try:
            async with model.chat(chat_ctx=ctx, tools=[ping] if use_tools else []) as stream:
                async for _ in stream:
                    pass
        finally:
            await model.aclose()

    [body] = requests
    assert body.get("temperature") == expected_temp
    assert body.get("reasoning_effort") == expected_effort


def test_drop_unsupported_params_reasoning_and_extra_body() -> None:
    kept = drop_unsupported_params("gpt-5.4", {"temperature": 0.7, "reasoning": {"effort": "none"}})
    assert kept == {"temperature": 0.7, "reasoning": {"effort": "none"}}

    stripped = drop_unsupported_params(
        "gpt-5.4", {"temperature": 0.7, "reasoning": {"effort": "low"}}
    )
    assert stripped == {"reasoning": {"effort": "low"}}

    with_tools = drop_unsupported_params(
        "gpt-5.4",
        {
            "temperature": 0.7,
            "reasoning_effort": "none",
            "extra_body": {"reasoning_effort": "high"},
        },
        tools=[object()],
    )
    assert with_tools == {"extra_body": {"reasoning_effort": "high"}}

    with_model_override = drop_unsupported_params(
        "gpt-5.4",
        {"temperature": 0.7, "reasoning_effort": "none", "extra_body": {"model": "gpt-5.2"}},
        tools=[object()],
    )
    assert with_model_override == {"extra_body": {"model": "gpt-5.2"}}
