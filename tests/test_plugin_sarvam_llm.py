from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import httpx2 as httpx
import openai
import pytest

from livekit.agents import APIStatusError
from livekit.agents.inference.llm import LLMStream as InferenceLLMStream
from livekit.agents.llm import (
    ChatContext,
    FunctionCall,
    FunctionCallOutput,
    ImageContent,
    function_tool,
)
from livekit.agents.types import NOT_GIVEN
from livekit.agents.utils import is_given
from livekit.plugins.sarvam.llm import client as sarvam_llm_client
from livekit.plugins.sarvam.llm.client import (
    LLM as SarvamLLM,
    SARVAM_LLM_BASE_URL_V1,
    SARVAM_LLM_BASE_URL_V2,
    USER_AGENT,
)

pytestmark = pytest.mark.unit

_CONVERSATIONS = "sarvam-105b-conversations"
_V2_REASONING_DEFAULT_OFF_MODELS = (
    "sarvam-105b",
    "deepseekv4.1-flash-1017",
    "deepseekv4.1-flash-1017-interactive",
    "deepseekv4.1-flash-1214",
    "qwen38-27b",
)
_V2_REASONING_ON_MODELS = ("glm5.3", "glm5.3-flash")
_V2_REASONING_MODELS = ("gemma4", *_V2_REASONING_DEFAULT_OFF_MODELS, *_V2_REASONING_ON_MODELS)
_VISION_MODELS = (
    "gemma4",
    "glm5.3-flash",
    "deepseekv4.1-flash-1017",
    "deepseekv4.1-flash-1017-interactive",
    "deepseekv4.1-flash-1214",
    "qwen38-27b",
)
_NON_VISION_MODELS = ("sarvam-105b", "glm5.3", _CONVERSATIONS)
_ALL_MODELS = (*_V2_REASONING_MODELS, _CONVERSATIONS)


def _llm(**kwargs: Any) -> SarvamLLM:
    return SarvamLLM(api_key="sk_test", client=cast(openai.AsyncClient, MagicMock()), **kwargs)


def _chat_ctx(text: str = "hello") -> ChatContext:
    ctx = ChatContext.empty()
    ctx.add_message(role="user", content=text)
    return ctx


def _image_ctx() -> ChatContext:
    ctx = ChatContext.empty()
    ctx.add_message(
        role="user",
        content=["describe this image", ImageContent(image="data:image/png;base64,iVBORw0KGgo=")],
    )
    return ctx


@function_tool
def get_weather(city: str) -> str:
    return "sunny"


async def _sent_body(llm: SarvamLLM, **chat_kwargs: Any) -> dict[str, Any]:
    """The JSON body of the request a turn puts on the wire."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        chunk = (
            '{"id": "1", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices":'
            ' [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason":'
            ' "stop"}]}'
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {chunk}\n\ndata: [DONE]\n\n".encode(),
        )

    original = llm._client
    llm._client = original.with_options(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await original.close()
    if "chat_ctx" not in chat_kwargs:
        chat_kwargs["chat_ctx"] = _chat_ctx()
    async with llm.chat(**chat_kwargs) as stream:
        async for _ in stream:
            pass
    await llm._client.close()

    (request,) = requests
    return cast(dict[str, Any], json.loads(request.content))


@pytest.mark.parametrize("model", ["sarvam-unknown", "sarvam-30b", "glm5.2"])
def test_unsupported_model_is_rejected(model: str) -> None:
    with pytest.raises(ValueError, match="Unsupported Sarvam model"):
        _llm(model=model)


@pytest.mark.parametrize("model", _ALL_MODELS)
def test_supported_models_are_accepted(model: str) -> None:
    assert _llm(model=model).model == model
    assert _llm().model == "sarvam-105b"


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SARVAM_API_KEY is required"):
        SarvamLLM(client=cast(openai.AsyncClient, MagicMock()))


def test_sarvam_headers_override_caller_headers() -> None:
    headers = _llm(
        extra_headers={"api-subscription-key": "x", "User-Agent": "x", "X-Custom": "kept"}
    )._opts.extra_headers

    assert headers["api-subscription-key"] == "sk_test"
    assert headers["User-Agent"] == USER_AGENT
    assert headers["X-Custom"] == "kept"


def _set_job(monkeypatch: pytest.MonkeyPatch, job_id: str | None) -> None:
    ctx = SimpleNamespace(job=SimpleNamespace(id=job_id)) if job_id else None
    monkeypatch.setattr(sarvam_llm_client, "get_job_context", lambda *, required=True: ctx)


async def _sent_session_affinity(llm: SarvamLLM) -> list[str]:
    """Every ``x-session-affinity`` value on the request a turn puts on the wire."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        chunk = (
            '{"id": "1", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices":'
            ' [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason":'
            ' "stop"}]}'
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {chunk}\n\ndata: [DONE]\n\n".encode(),
        )

    original = llm._client
    llm._client = original.with_options(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await original.close()
    async with llm.chat(chat_ctx=_chat_ctx()) as stream:
        async for _ in stream:
            pass
    await llm._client.close()

    (request,) = requests
    return request.headers.get_list("x-session-affinity")


@pytest.mark.parametrize(
    ("kwargs", "job_id", "expected"),
    [
        ({}, "AJ_job", ["AJ_job"]),
        ({}, None, []),
        ({"extra_headers": {"X-Session-Affinity": "header"}}, "AJ_job", ["header"]),
        ({"session_affinity": "arg"}, "AJ_job", ["arg"]),
        ({"session_affinity": "arg"}, None, ["arg"]),
        (
            {"session_affinity": "arg", "extra_headers": {"X-Session-Affinity": "header"}},
            "AJ_job",
            ["arg"],
        ),
    ],
)
async def test_session_affinity_precedence(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any], job_id: str | None, expected: list[str]
) -> None:
    _set_job(monkeypatch, job_id)
    assert await _sent_session_affinity(SarvamLLM(api_key="sk_test", **kwargs)) == expected


@pytest.mark.parametrize("header", ["x-session-affinity", "X-Session-Affinity"])
@pytest.mark.parametrize(
    ("kwargs", "new_model", "expected"),
    [
        ({}, None, ["client"]),
        ({}, _CONVERSATIONS, ["client"]),
        ({"extra_headers": {"x-session-affinity": "header"}}, None, ["header"]),
        ({"session_affinity": "arg"}, None, ["arg"]),
    ],
)
async def test_session_affinity_from_the_callers_client(
    monkeypatch: pytest.MonkeyPatch,
    header: str,
    kwargs: dict[str, Any],
    new_model: str | None,
    expected: list[str],
) -> None:
    _set_job(monkeypatch, "AJ_job")
    client = openai.AsyncClient(
        api_key="sk_test", base_url=SARVAM_LLM_BASE_URL_V2, default_headers={header: "client"}
    )
    llm = SarvamLLM(api_key="sk_test", model="gemma4", client=client, **kwargs)
    if new_model:
        llm.update_options(model=new_model)
    assert await _sent_session_affinity(llm) == expected


@pytest.mark.parametrize(
    ("model", "new_model"),
    [("gemma4", "sarvam-105b"), (_CONVERSATIONS, "gemma4"), ("gemma4", _CONVERSATIONS)],
)
async def test_session_affinity_survives_model_switches(
    monkeypatch: pytest.MonkeyPatch, model: str, new_model: str
) -> None:
    _set_job(monkeypatch, "AJ_job")
    llm = SarvamLLM(api_key="sk_test", model=model)
    llm.update_options(model=new_model)
    assert await _sent_session_affinity(llm) == ["AJ_job"]


@pytest.mark.parametrize(
    ("kwargs", "base_url"),
    [
        ({}, SARVAM_LLM_BASE_URL_V2),
        *[({"model": m}, SARVAM_LLM_BASE_URL_V2) for m in _V2_REASONING_MODELS],
        ({"model": _CONVERSATIONS}, SARVAM_LLM_BASE_URL_V1),
        ({"base_url": "https://custom.sarvam.ai/v2"}, "https://custom.sarvam.ai/v2"),
        (
            {"model": _CONVERSATIONS, "base_url": "https://custom.sarvam.ai/v1"},
            "https://custom.sarvam.ai/v1",
        ),
    ],
)
async def test_base_url_routing(kwargs: dict[str, Any], base_url: str) -> None:
    llm = SarvamLLM(api_key="sk_test", **kwargs)
    assert str(llm._client._base_url).rstrip("/") == base_url.rstrip("/")
    await llm.aclose()


@pytest.mark.parametrize("model", _V2_REASONING_DEFAULT_OFF_MODELS)
async def test_reasoning_is_off_by_default_for_toggleable_reasoning_models(model: str) -> None:
    stream = _llm(model=model).chat(chat_ctx=_chat_ctx())
    assert stream._extra_kwargs["reasoning_effort"] == "none"
    await stream.aclose()


@pytest.mark.parametrize(
    ("kwargs", "chat_kwargs", "expected"),
    [
        ({"reasoning_effort": "low"}, {}, "low"),
        ({"reasoning_effort": None}, {}, None),  # explicit None: the endpoint's default
        ({}, {"extra_kwargs": {"reasoning_effort": "high"}}, "high"),
    ],
)
async def test_sarvam_105b_keeps_an_explicit_reasoning_effort(
    kwargs: dict[str, Any], chat_kwargs: dict[str, Any], expected: str | None
) -> None:
    stream = _llm(model="sarvam-105b", **kwargs).chat(chat_ctx=_chat_ctx(), **chat_kwargs)
    assert stream._extra_kwargs["reasoning_effort"] == expected
    await stream.aclose()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "gemma4"},
        {"model": "glm5.3"},
        {"model": "glm5.3-flash"},
        {"model": "sarvam-105b", "base_url": "https://api.sarvam.ai/v1"},
        {"model": "sarvam-105b", "base_url": "https://proxy.example/sarvam/v1/"},
    ],
)
async def test_no_reasoning_default_otherwise(kwargs: dict[str, Any]) -> None:
    stream = _llm(**kwargs).chat(chat_ctx=_chat_ctx())
    assert "reasoning_effort" not in stream._extra_kwargs
    await stream.aclose()


@pytest.mark.parametrize(
    "base_url",
    ["https://api.sarvam.ai/v2", "https://proxy.example/sarvam/v2", "https://proxy.example"],
)
async def test_reasoning_default_with_a_pinned_non_v1_base_url(base_url: str) -> None:
    stream = _llm(model="sarvam-105b", base_url=base_url).chat(chat_ctx=_chat_ctx())
    assert stream._extra_kwargs["reasoning_effort"] == "none"
    await stream.aclose()


async def test_reasoning_default_follows_model_switches() -> None:
    llm = _llm(model="gemma4")
    for model in _V2_REASONING_DEFAULT_OFF_MODELS:
        llm.update_options(model=model)
        stream = llm.chat(chat_ctx=_chat_ctx())
        assert stream._extra_kwargs["reasoning_effort"] == "none"
        await stream.aclose()

    for model in ("gemma4", *_V2_REASONING_ON_MODELS):
        llm.update_options(model="deepseekv4.1-flash-1214")
        llm.update_options(model=model)
        stream = llm.chat(chat_ctx=_chat_ctx())
        assert "reasoning_effort" not in stream._extra_kwargs
        await stream.aclose()


def test_explicit_base_url_survives_model_switch() -> None:
    llm = _llm(model="gemma4", base_url="https://example.invalid/v2")
    client = llm._client
    # gemma4 is on /v2 and sarvam-105b-conversations on /v1: without the explicit
    # base_url this switch would rebuild the client on the auto-resolved /v1 URL
    llm.update_options(model=_CONVERSATIONS)
    assert llm._client is client
    assert llm.model == _CONVERSATIONS


def test_request_fields_are_forwarded_and_unsupported_ones_dropped() -> None:
    llm = _llm(
        temperature=0.7,
        top_p=0.9,
        max_tokens=512,
        stop=["END"],
        n=2,
        seed=42,
        frequency_penalty=0.5,
        presence_penalty=0.3,
        wiki_grounding=True,
        extra_body={"service_tier": "flex", "unknown_field": "drop-me"},
    )

    assert (llm._opts.temperature, llm._opts.top_p) == (0.7, 0.9)
    assert llm._opts.extra_body == {
        "max_tokens": 512,
        "stop": ["END"],
        "n": 2,
        "seed": 42,
        "frequency_penalty": 0.5,
        "presence_penalty": 0.3,
    }
    assert repr(NOT_GIVEN) not in repr(llm._opts.extra_body) + repr(llm._opts.extra_headers)


@pytest.mark.parametrize("model", ["gemma4", _CONVERSATIONS])
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"top_k": 20, "repetition_penalty": 1.1}, {"top_k": 20, "repetition_penalty": 1.1}),
        (
            {"extra_body": {"top_k": 20, "repetition_penalty": 1.1}},
            {"top_k": 20, "repetition_penalty": 1.1},
        ),
        ({"top_k": 5, "extra_body": {"top_k": 20}}, {"top_k": 5}),
        ({}, {}),
    ],
)
async def test_sampling_fields_are_sent(
    model: str, kwargs: dict[str, Any], expected: dict[str, Any]
) -> None:
    body = await _sent_body(SarvamLLM(api_key="sk_test", model=model, **kwargs))
    assert {k: body[k] for k in ("top_k", "repetition_penalty") if k in body} == expected


@pytest.mark.parametrize(
    ("kwargs", "chat_kwargs", "expected"),
    [
        ({"parallel_tool_calls": False}, {}, False),
        ({"parallel_tool_calls": False}, {"parallel_tool_calls": True}, True),
        ({}, {"parallel_tool_calls": False}, False),
        ({}, {}, None),
    ],
)
async def test_parallel_tool_calls_is_sent(
    kwargs: dict[str, Any], chat_kwargs: dict[str, Any], expected: bool | None
) -> None:
    llm = SarvamLLM(api_key="sk_test", **kwargs)
    body = await _sent_body(llm, tools=[get_weather], **chat_kwargs)
    assert body.get("parallel_tool_calls") is expected


@pytest.mark.parametrize("tools", [None, []])
@pytest.mark.parametrize("chat_kwargs", [{}, {"parallel_tool_calls": False}])
async def test_parallel_tool_calls_is_not_sent_without_tools(
    chat_kwargs: dict[str, Any], tools: list[Any] | None
) -> None:
    llm = SarvamLLM(api_key="sk_test", parallel_tool_calls=False)
    body = await _sent_body(llm, tools=tools, **chat_kwargs)
    assert "parallel_tool_calls" not in body


def test_optional_fields_omitted_when_unset() -> None:
    llm = _llm()
    assert not is_given(llm._opts.extra_body) or "wiki_grounding" not in llm._opts.extra_body
    assert not is_given(llm._opts.reasoning_effort)


@pytest.mark.parametrize("model", _V2_REASONING_MODELS)
def test_reasoning_effort_is_kept_on_reasoning_models(model: str) -> None:
    assert _llm(model=model, reasoning_effort="high")._opts.reasoning_effort == "high"


@pytest.mark.parametrize("model", _V2_REASONING_ON_MODELS)
@pytest.mark.parametrize("effort", ["none", "medium", "minimal", "xhigh"])
async def test_unsupported_reasoning_effort_dropped_for_glm_models(model: str, effort: str) -> None:
    llm = _llm(model=model, reasoning_effort=effort)
    assert not is_given(llm._opts.reasoning_effort)

    body = await _sent_body(SarvamLLM(api_key="sk_test", model=model, reasoning_effort=effort))
    assert "reasoning_effort" not in body

    body = await _sent_body(
        SarvamLLM(api_key="sk_test", model=model),
        extra_kwargs={"reasoning_effort": effort},
    )
    assert "reasoning_effort" not in body

    caller_body = {"reasoning_effort": effort, "max_tokens": 64}
    body = await _sent_body(
        SarvamLLM(api_key="sk_test", model=model),
        extra_kwargs={"extra_body": caller_body},
    )
    assert "reasoning_effort" not in body
    assert body["max_tokens"] == 64
    assert caller_body == {"reasoning_effort": effort, "max_tokens": 64}


@pytest.mark.parametrize("model", _V2_REASONING_ON_MODELS)
@pytest.mark.parametrize("effort", ["low", "high", "max", None])
async def test_supported_reasoning_effort_kept_for_glm_models(
    model: str, effort: str | None
) -> None:
    body = await _sent_body(SarvamLLM(api_key="sk_test", model=model, reasoning_effort=effort))
    assert body["reasoning_effort"] == effort


@pytest.mark.parametrize(
    ("start_model", "effort", "target_model"),
    [
        ("sarvam-105b", "none", "glm5.3"),
        ("sarvam-105b", "none", "glm5.3-flash"),
        ("sarvam-105b", "medium", "glm5.3"),
        ("deepseekv4.1-flash-1214", "medium", "glm5.3-flash"),
        ("sarvam-105b", "high", _CONVERSATIONS),
    ],
)
async def test_explicit_reasoning_effort_follows_model_switches(
    start_model: str, effort: str, target_model: str
) -> None:
    llm = SarvamLLM(api_key="sk_test", model=start_model, reasoning_effort=effort)
    assert llm._opts.reasoning_effort == effort

    llm.update_options(model=target_model)
    assert not is_given(llm._opts.reasoning_effort)
    body = await _sent_body(llm)
    assert "reasoning_effort" not in body

    llm = SarvamLLM(api_key="sk_test", model=start_model, reasoning_effort=effort)
    llm.update_options(model=target_model)
    llm.update_options(model=start_model)
    assert llm._opts.reasoning_effort == effort
    body = await _sent_body(llm)
    assert body["reasoning_effort"] == effort


async def test_reasoning_effort_none_not_restored_onto_pinned_v1() -> None:
    llm = SarvamLLM(
        api_key="sk_test",
        model=_CONVERSATIONS,
        base_url="https://api.sarvam.ai/v1",
        reasoning_effort="none",
    )
    llm.update_options(model="sarvam-105b")
    assert not is_given(llm._opts.reasoning_effort)
    body = await _sent_body(llm)
    assert "reasoning_effort" not in body


@pytest.mark.parametrize("model", _ALL_MODELS)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"wiki_grounding": True},
        {"wiki_grounding": False},
        {"extra_body": {"wiki_grounding": True}},
        {"wiki_grounding": True, "extra_body": {"max_tokens": 64}},
    ],
)
def test_wiki_grounding_dropped_for_all_models(model: str, kwargs: dict[str, Any]) -> None:
    llm = _llm(model=model, **kwargs)
    if "max_tokens" in kwargs.get("extra_body", {}):
        assert llm._opts.extra_body == {"max_tokens": 64}
    else:
        assert not is_given(llm._opts.extra_body)


async def test_wiki_grounding_dropped_from_chat_extra_body() -> None:
    body = {"wiki_grounding": True}
    stream = _llm(model="glm5.3").chat(chat_ctx=_chat_ctx(), extra_kwargs={"extra_body": body})
    assert "extra_body" not in stream._extra_kwargs
    assert body == {"wiki_grounding": True}
    await stream.aclose()

    mixed = {"wiki_grounding": True, "max_tokens": 64}
    stream = _llm(model="glm5.3").chat(chat_ctx=_chat_ctx(), extra_kwargs={"extra_body": mixed})
    assert stream._extra_kwargs["extra_body"] == {"max_tokens": 64}
    assert mixed == {"wiki_grounding": True, "max_tokens": 64}
    await stream.aclose()


async def test_conversations_drops_unsupported_options() -> None:
    llm = _llm(model=_CONVERSATIONS, reasoning_effort="high", wiki_grounding=True)
    assert not is_given(llm._opts.reasoning_effort)
    assert not is_given(llm._opts.extra_body) or "wiki_grounding" not in llm._opts.extra_body

    stream = llm.chat(chat_ctx=_chat_ctx())
    for field in ("reasoning_effort", "stream_options", "max_completion_tokens", "service_tier"):
        assert field not in stream._extra_kwargs
    await stream.aclose()


@pytest.mark.parametrize("model, role", [("qwen38-27b", "system"), ("glm5.3", "developer")])
@pytest.mark.parametrize("with_tools", [False, True])
async def test_only_qwen_sends_developer_messages_as_system(
    model: str, role: str, with_tools: bool
) -> None:
    ctx = ChatContext.empty()
    ctx.add_message(role="developer", content="Be concise.")
    ctx.add_message(role="user", content="Hello")
    ctx.add_message(role="developer", content="Answer in Hindi.")

    body = await _sent_body(
        SarvamLLM(api_key="sk_test", model=model),
        chat_ctx=ctx,
        tools=[get_weather] if with_tools else [],
    )
    assert body["messages"] == [
        {"role": role, "content": "Be concise."},
        {"role": "user", "content": "Hello"},
        {"role": role, "content": "Answer in Hindi."},
    ]
    assert [msg.role for msg in ctx.messages()] == ["developer", "user", "developer"]


@pytest.mark.parametrize("model", _NON_VISION_MODELS)
def test_image_rejected_on_non_vision_model(model: str) -> None:
    with pytest.raises(ValueError, match="Image input is not supported") as excinfo:
        _llm(model=model).chat(chat_ctx=_image_ctx())
    message = str(excinfo.value)
    for vision_model in _VISION_MODELS:
        assert f"'{vision_model}'" in message


@pytest.mark.parametrize("model", _VISION_MODELS)
async def test_vision_check_accepts_images_and_non_message_items(model: str) -> None:
    ctx = _image_ctx()
    ctx.insert(FunctionCallOutput(call_id="call", output="result", is_error=False))
    await _llm(model=model).chat(chat_ctx=ctx).aclose()


def test_tool_choice_without_tools_raises() -> None:
    with pytest.raises(ValueError, match="tool_choice requires a non-empty tools array"):
        _llm().chat(chat_ctx=_chat_ctx(), tool_choice="required")


@pytest.mark.parametrize(
    ("model", "tools", "tool_choice"),
    [
        ("sarvam-105b", [], "none"),
        ("sarvam-105b", [], "auto"),
        ("sarvam-105b", [get_weather], "auto"),
        (_CONVERSATIONS, [get_weather], "auto"),
    ],
)
async def test_tool_choice_accepted(model: str, tools: list[Any], tool_choice: Any) -> None:
    await (
        _llm(model=model).chat(chat_ctx=_chat_ctx(), tools=tools, tool_choice=tool_choice).aclose()
    )


@pytest.mark.parametrize("with_tools", [False, True])
async def test_tool_history_kept_only_when_turn_has_tools(with_tools: bool) -> None:
    """Sarvam rejects tool messages sent without a `tools` array."""
    ctx = _chat_ctx("weather?")
    ctx.insert(
        [
            FunctionCall(call_id="call_1", name="get_weather", arguments='{"city": "Bengaluru"}'),
            FunctionCallOutput(
                call_id="call_1", name="get_weather", output="sunny", is_error=False
            ),
        ]
    )
    tools = [get_weather] if with_tools else []
    stream = _llm().chat(chat_ctx=ctx, tools=tools, tool_choice="none" if with_tools else NOT_GIVEN)

    messages, _ = stream._chat_ctx.to_provider_format(format="openai")
    has_tool_messages = any(m.get("role") == "tool" or "tool_calls" in m for m in messages)
    assert has_tool_messages is with_tools
    await stream.aclose()


async def test_native_status_error_is_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run(self: object) -> None:
        raise APIStatusError("native", status_code=422, body={"error": "bad"}, retryable=False)

    monkeypatch.setattr(InferenceLLMStream, "_run", run)
    stream = _llm().chat(chat_ctx=_chat_ctx())
    try:
        with pytest.raises(APIStatusError) as excinfo:
            await stream._run()
    finally:
        await stream.aclose()

    assert (excinfo.value.status_code, excinfo.value.body) == (422, {"error": "bad"})
