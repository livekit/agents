"""OpenAI Chat Completions against a local HTTP peer."""

from __future__ import annotations

from typing import TypedDict

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import llm
from livekit.plugins.openai import LLM


class _Request(TypedDict, total=False):
    model: str
    reasoning_effort: str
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
    assert body["model"] == (model_name or "gpt-6-luna")
    assert [tool["function"]["name"] for tool in body["tools"]] == ["ping"]
    assert body.get("reasoning_effort") == ("none" if model_name is None else None)
