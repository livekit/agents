from __future__ import annotations

import json
from typing import Any

import httpx2 as httpx
import openai
import pytest

from livekit.agents.llm import ChatContext
from livekit.plugins import groq

pytestmark = pytest.mark.unit

_SSE = (
    'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
    '"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},'
    '"finish_reason":null}]}\n\n'
    'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
    '"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
)


async def _request_body(
    llm: groq.LLM, client: openai.AsyncClient, captured: dict[str, Any]
) -> dict[str, Any]:
    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="hi")
    stream = llm.chat(chat_ctx=chat_ctx)
    try:
        async for _ in stream:
            pass
    finally:
        await stream.aclose()
        await llm.aclose()
        await client.close()
    return captured


def _client(captured: dict[str, Any]) -> openai.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_SSE)

    return openai.AsyncClient(
        api_key="test-key", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )


async def test_default_model_uses_gpt_oss_with_low_reasoning_effort() -> None:
    captured: dict[str, Any] = {}
    llm = groq.LLM(api_key="test-key")
    assert str(llm._client.base_url) == "https://api.groq.com/openai/v1/"
    await llm._client.close()

    client = _client(captured)
    llm._client = client

    body = await _request_body(llm, client, captured)

    assert llm.model == "openai/gpt-oss-120b"
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["reasoning_effort"] == "low"


async def test_explicit_legacy_model_is_kept_without_reasoning_effort() -> None:
    captured: dict[str, Any] = {}
    client = _client(captured)
    llm = groq.LLM(model="llama-3.3-70b-versatile", api_key="test-key", client=client)

    body = await _request_body(llm, client, captured)

    assert llm.model == "llama-3.3-70b-versatile"
    assert body["model"] == "llama-3.3-70b-versatile"
    assert "reasoning_effort" not in body
