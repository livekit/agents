"""Moss plugin: the project key, model and options on the wire, and non-strict tools."""

from __future__ import annotations

import json
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import Agent, RunContext, llm
from livekit.plugins.moss import LLM

# Any: decoded wire JSON, indexed by the provider's documented shape
Wire = dict[str, Any]


def _sse(delta: Wire, finish_reason: str) -> bytes:
    events = [
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "moss/fastlane-beta",
            "choices": [{"index": 0, "delta": d, "finish_reason": reason}],
        }
        for d, reason in ((delta, None), ({}, finish_reason))
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return (body + "data: [DONE]\n\n").encode()


@pytest.fixture(autouse=True)
def _credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOSS_PROJECT_ID", "env-id")
    monkeypatch.setenv("MOSS_PROJECT_KEY", "env-key\n")


async def test_request_carries_the_project_key_model_and_options() -> None:
    # Catches: the key not joined as project_id:project_key, an argument losing to the
    # environment, or an option missing from the request body.
    received: list[tuple[str, Wire]] = []

    async def complete(request: web.Request) -> web.Response:
        received.append((request.headers.get("Authorization", ""), await request.json()))
        body = _sse({"role": "assistant", "content": "ok"}, "stop")
        return web.Response(body=body, content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", complete)
    async with TestServer(app) as server:
        model = LLM(
            project_id="id",
            project_key="key",
            base_url=str(server.make_url("/v1")),
            user="caller",
            temperature=0.3,
            parallel_tool_calls=False,
        )
        chat_ctx = llm.ChatContext()
        chat_ctx.add_message(role="user", content="hi")
        try:
            async with model.chat(chat_ctx=chat_ctx) as stream:
                async for _ in stream:
                    pass
        finally:
            await model.aclose()

    assert len(received) == 1
    authorization, payload = received[0]
    assert authorization == "Bearer id:key"
    assert payload["model"] == "moss/fastlane-beta"
    assert payload["user"] == "caller"
    assert payload["temperature"] == 0.3
    assert payload["parallel_tool_calls"] is False


async def test_tools_go_out_non_strict_with_optional_arguments_left_optional() -> None:
    # Catches: strict tool schemas, which mark every argument required, so the model fills an
    # optional one in or asks the user for it.
    received: list[tuple[str, Wire]] = []
    call = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "weather", "arguments": '{"city": "Lisbon"}'},
    }

    async def complete(request: web.Request) -> web.Response:
        received.append((request.headers.get("Authorization", ""), await request.json()))
        if len(received) == 1:
            body = _sse({"role": "assistant", "tool_calls": [call]}, "tool_calls")
        else:
            body = _sse({"role": "assistant", "content": "It is sunny."}, "stop")
        return web.Response(body=body, content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", complete)
    async with TestServer(app) as server:
        model = LLM(base_url=str(server.make_url("/v1")))
        agent = Agent(instructions="Answer weather questions.", llm=model)

        @agent.tool
        def weather(ctx: RunContext, city: str, unit: str | None = None) -> str:
            """Get the current weather for a city."""
            return "sunny"

        try:
            result = await agent.run("What's the weather in Lisbon?")
        finally:
            await model.aclose()

    assert result.status == "completed"
    assert result.output == "It is sunny."
    authorization, payload = received[0]
    assert authorization == "Bearer env-id:env-key"
    function = payload["tools"][0]["function"]
    assert function["name"] == "weather"
    assert function.get("strict") is not True
    assert function["parameters"]["required"] == ["city"]


@pytest.mark.parametrize(("project_id", "project_key"), [("", "key"), ("id", " ")])
def test_empty_credentials_raise(project_id: str, project_key: str) -> None:
    with pytest.raises(ValueError, match="MOSS_PROJECT_ID"):
        LLM(project_id=project_id, project_key=project_key)


def test_missing_credentials_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MOSS_PROJECT_KEY")
    with pytest.raises(ValueError, match="MOSS_PROJECT_KEY"):
        LLM()
