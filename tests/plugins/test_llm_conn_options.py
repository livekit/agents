"""Model defaults and per-call overrides through the plugins' real HTTP clients."""

from collections.abc import Callable
from functools import partial

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import APIConnectOptions, APIError, llm
from livekit.plugins import (
    anthropic,
    azure,
    baseten,
    cerebras,
    google,
    groq,
    openai,
    perplexity,
    sarvam,
    xai,
)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(anthropic.LLM, id="anthropic"),
        pytest.param(baseten.LLM, id="baseten"),
        pytest.param(cerebras.LLM, id="cerebras"),
        pytest.param(groq.LLM, id="groq"),
        pytest.param(openai.LLM, id="openai"),
        pytest.param(partial(openai.responses.LLM, use_websocket=False), id="openai.responses"),
        pytest.param(sarvam.LLM, id="sarvam"),
        pytest.param(perplexity.LLM, id="perplexity"),
        pytest.param(perplexity.responses.LLM, id="perplexity.responses"),
        pytest.param(xai.responses.LLM, id="xai.responses"),
        pytest.param(partial(azure.responses.LLM, api_version="v1"), id="azure.responses"),
        pytest.param(partial(openai.LLM.with_azure, api_version="v1"), id="with_azure"),
        openai.LLM.with_cerebras,
        openai.LLM.with_sambanova,
        openai.LLM.with_fireworks,
        openai.LLM.with_x_ai,
        openai.LLM.with_openrouter,
        openai.LLM.with_deepseek,
        openai.LLM.with_cometapi,
        openai.LLM.with_octo,
        openai.LLM.with_ollama,
        openai.LLM.with_ovhcloud,
        openai.LLM.with_perplexity,
        openai.LLM.with_together,
        openai.LLM.with_telnyx,
        openai.LLM.with_nebius,
        pytest.param(partial(openai.LLM.with_letta, agent_id="agent-test"), id="with_letta"),
        google.AIPlatformLLM,
    ],
)
async def test_chat_uses_the_model_retry_budget_unless_overridden(
    factory: Callable[..., llm.LLM],
) -> None:
    requests = 0

    async def busy(request: web.Request) -> web.Response:
        nonlocal requests
        requests += 1
        return web.json_response({"error": {"message": "busy"}}, status=503)

    app = web.Application()
    app.router.add_post("/{path:.*}", busy)
    async with TestServer(app) as server:
        url = str(server.make_url("/v1"))
        options = APIConnectOptions(max_retry=1, retry_interval=0)
        if factory is google.AIPlatformLLM:
            model = factory(
                endpoint_url=url,
                project="test",
                endpoint_id="1",
                access_token="k",
                conn_options=options,
            )
        elif factory is openai.LLM.with_ollama:
            model = factory(base_url=url, conn_options=options)
        else:
            model = factory(base_url=url, api_key="k", conn_options=options)
        async with model:
            ctx = llm.ChatContext.empty()
            ctx.add_message(role="user", content="Hi")
            with pytest.raises(APIError):
                await model.chat(chat_ctx=ctx).collect()
            assert requests == 2
            with pytest.raises(APIError):
                await model.chat(
                    chat_ctx=ctx, conn_options=APIConnectOptions(max_retry=0)
                ).collect()
            assert requests == 3
