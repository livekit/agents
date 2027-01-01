from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx2 as httpx
import pytest

from livekit.agents import APIConnectOptions, APIStatusError
from livekit.agents.llm import ChatContext, ToolChoice, function_tool
from livekit.plugins.anthropic import LLM

pytestmark = pytest.mark.unit

_STREAM_RESPONSE = (
    b"event: message_start\n"
    b'data: {"type":"message_start","message":{"id":"msg_test","type":"message",'
    b'"role":"assistant","model":"claude","content":[],"stop_reason":null,'
    b'"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
    b"event: message_stop\n"
    b'data: {"type":"message_stop"}\n\n'
)


@function_tool
async def get_weather(city: str) -> str:
    """Look up the weather."""
    return city


_NAMED: ToolChoice = {"type": "function", "function": {"name": "get_weather"}}


def _make_llm(model: str, requests: list[dict[str, Any]], **kwargs: Any) -> LLM:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_STREAM_RESPONSE
        )

    client = anthropic.AsyncClient(
        api_key="sk-ant-test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return LLM(model=model, api_key="sk-ant-test", client=client, **kwargs)


async def _tool_choice(model: str, tool_choice: ToolChoice, **kwargs: Any) -> dict[str, Any]:
    requests: list[dict[str, Any]] = []
    instance = _make_llm(model, requests)
    await instance.chat(
        chat_ctx=ChatContext(), tools=[get_weather], tool_choice=tool_choice, **kwargs
    ).collect()
    return requests[0]["tool_choice"]


async def test_forced_tool_choice_sent_as_auto_only_for_rejecting_models() -> None:
    for model in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-mythos-5-1"):
        assert await _tool_choice(model, "required") == {"type": "auto"}
        assert await _tool_choice(model, _NAMED) == {"type": "auto"}

    assert await _tool_choice("claude-sonnet-5-5", "required", parallel_tool_calls=False) == {
        "type": "auto",
        "disable_parallel_tool_use": True,
    }

    # Opus 5, Sonnet 5, Fable 5 and Haiku 5.5 still accept a forced choice
    for model in ("claude-opus-5", "claude-sonnet-5", "claude-fable-5", "claude-haiku-5-5"):
        assert await _tool_choice(model, "required") == {"type": "any"}
        assert await _tool_choice(model, _NAMED) == {"type": "tool", "name": "get_weather"}


async def test_forced_tool_choice_warning_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    requests: list[dict[str, Any]] = []
    instance = _make_llm("claude-sonnet-5-5", requests, tool_choice="required")
    with caplog.at_level("WARNING"):
        for _ in range(3):
            await instance.chat(chat_ctx=ChatContext(), tools=[get_weather]).collect()

    warnings = [r for r in caplog.records if "forced tool_choice" in r.getMessage()]
    assert len(warnings) == 1
    assert [r["tool_choice"] for r in requests] == [{"type": "auto"}] * 3


async def _request(**kwargs: Any) -> dict[str, Any]:
    requests: list[dict[str, Any]] = []
    llm_kwargs = kwargs.pop("llm_kwargs", {})
    instance = _make_llm("claude-sonnet-5", requests, **llm_kwargs)
    await instance.chat(chat_ctx=ChatContext(), **kwargs).collect()
    return requests[0]


async def test_parallel_tool_calls_sent_without_tool_choice() -> None:
    # passed to chat()
    request = await _request(tools=[get_weather], parallel_tool_calls=False)
    assert request["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}

    request = await _request(tools=[get_weather], parallel_tool_calls=True)
    assert request["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": False}

    # set on the LLM
    request = await _request(tools=[get_weather], llm_kwargs={"parallel_tool_calls": False})
    assert request["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}

    # chat() overrides the LLM option
    request = await _request(
        tools=[get_weather],
        parallel_tool_calls=True,
        llm_kwargs={"parallel_tool_calls": False},
    )
    assert request["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": False}


async def test_tool_choice_unchanged_without_parallel_tool_calls() -> None:
    assert "tool_choice" not in await _request(tools=[get_weather])
    # no tools: nothing to send, even with parallel_tool_calls set
    request = await _request(parallel_tool_calls=False)
    assert "tool_choice" not in request and "tools" not in request
    # an explicit "none" still drops the tools and sends no tool_choice
    request = await _request(tools=[get_weather], tool_choice="none", parallel_tool_calls=False)
    assert "tool_choice" not in request
    assert request.get("tools", []) == []
    # explicit choices keep their type and still carry the flag
    request = await _request(tools=[get_weather], tool_choice="required", parallel_tool_calls=False)
    assert request["tool_choice"] == {"type": "any", "disable_parallel_tool_use": True}
    request = await _request(tools=[get_weather], tool_choice=_NAMED, parallel_tool_calls=False)
    assert request["tool_choice"] == {
        "type": "tool",
        "name": "get_weather",
        "disable_parallel_tool_use": True,
    }


async def test_user_sent_as_metadata_user_id() -> None:
    for extra_kwargs in ({}, {"metadata": anthropic.omit}):
        request = await _request(llm_kwargs={"user": "user-123"}, extra_kwargs=extra_kwargs)
        assert request["metadata"] == {"user_id": "user-123"}

    metadata = {"user_id": "caller", "trace_id": "abc"}
    request = await _request(llm_kwargs={"user": "user-123"}, extra_kwargs={"metadata": metadata})
    assert request["metadata"] == {"user_id": "user-123", "trace_id": "abc"}
    assert metadata == {"user_id": "caller", "trace_id": "abc"}


async def test_effort_sent_as_output_config() -> None:
    assert "output_config" not in await _request()

    request = await _request(llm_kwargs={"effort": "low"})
    assert request["output_config"] == {"effort": "low"}

    # an output_config passed to chat() is kept, and its own effort wins
    output_config = {"format": {"type": "json_schema", "schema": {"type": "object"}}}
    request = await _request(
        llm_kwargs={"effort": "low"}, extra_kwargs={"output_config": output_config}
    )
    assert request["output_config"] == {"effort": "low", **output_config}
    assert "effort" not in output_config

    request = await _request(
        llm_kwargs={"effort": "low"}, extra_kwargs={"output_config": {"effort": "high"}}
    )
    assert request["output_config"] == {"effort": "high"}


async def test_sampling_params_in_extra_kwargs_sent_in_the_body() -> None:
    # messages.create() takes no temperature/top_p/top_k since anthropic 1.0, and the evals
    # judges pass temperature=0.0 through extra_kwargs. claude-sonnet-4-6 accepts them.
    requests: list[dict[str, Any]] = []
    instance = _make_llm("claude-sonnet-4-6", requests)
    await instance.chat(chat_ctx=ChatContext(), extra_kwargs={"temperature": 0.0}).collect()
    assert requests[0]["temperature"] == 0.0

    # they override the LLM options; the other extra_kwargs are sent as before
    extra_kwargs = {"temperature": 0.2, "top_p": 0.9, "metadata": {"trace_id": "abc"}}
    instance = _make_llm("claude-sonnet-4-6", requests, temperature=0.7, top_k=3)
    await instance.chat(chat_ctx=ChatContext(), extra_kwargs=extra_kwargs).collect()
    request = requests[1]
    assert (request["temperature"], request["top_p"], request["top_k"]) == (0.2, 0.9, 3)
    assert request["metadata"] == {"trace_id": "abc"}
    assert extra_kwargs == {"temperature": 0.2, "top_p": 0.9, "metadata": {"trace_id": "abc"}}


def _sse(*events: dict[str, Any]) -> bytes:
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)


def _message_start(usage: dict[str, int]) -> dict[str, Any]:
    message = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": usage,
    }
    return {"type": "message_start", "message": message}


@pytest.mark.parametrize(
    ("start_usage", "delta_usage", "prompt_tokens", "completion_tokens"),
    [
        # the counts on message_delta are cumulative totals, not increments
        ({"input_tokens": 25, "output_tokens": 1}, {"output_tokens": 15}, 25, 15),
        # server tools add input tokens, which message_delta reports
        (
            {"input_tokens": 400, "output_tokens": 3},
            {"input_tokens": 9200, "output_tokens": 310},
            9200,
            310,
        ),
        (
            {"input_tokens": 10, "output_tokens": 1, "cache_read_input_tokens": 100},
            {"output_tokens": 20, "cache_read_input_tokens": 300},
            310,
            20,
        ),
    ],
)
async def test_usage_takes_the_cumulative_message_delta_counts(
    start_usage: dict[str, int],
    delta_usage: dict[str, int],
    prompt_tokens: int,
    completion_tokens: int,
) -> None:
    body = _sse(
        _message_start(start_usage),
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": delta_usage,
        },
        {"type": "message_stop"},
    )
    client = anthropic.AsyncClient(
        api_key="sk-ant-test",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=body
                )
            )
        ),
    )
    instance = LLM(model="claude-sonnet-4-6", api_key="sk-ant-test", client=client)

    response = await instance.chat(chat_ctx=ChatContext()).collect()

    assert response.usage is not None
    assert response.usage.prompt_tokens == prompt_tokens
    assert response.usage.completion_tokens == completion_tokens


def _streaming_llm(body: bytes) -> LLM:
    client = anthropic.AsyncClient(
        api_key="sk-ant-test",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=body
                )
            )
        ),
    )
    return LLM(model="claude-sonnet-4-6", api_key="sk-ant-test", client=client)


def _tool_use_block(index: int, call_id: str, partial_json: str) -> list[dict[str, Any]]:
    return [
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {
                "type": "tool_use",
                "id": call_id,
                "name": "get_weather",
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": partial_json},
        },
        {"type": "content_block_stop", "index": index},
    ]


def _tool_use_body(stop_reason: str, *blocks: list[dict[str, Any]]) -> bytes:
    return _sse(
        _message_start({"input_tokens": 10, "output_tokens": 1}),
        *(event for block in blocks for event in block),
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 1024},
        },
        {"type": "message_stop"},
    )


async def test_tool_calls_emitted_when_the_turn_ends_normally() -> None:
    body = _tool_use_body(
        "tool_use",
        _tool_use_block(0, "call_1", '{"city": "Paris"}'),
        _tool_use_block(1, "call_2", '{"city": "Rome"}'),
    )

    response = (
        await _streaming_llm(body).chat(chat_ctx=ChatContext(), tools=[get_weather]).collect()
    )

    assert [(c.call_id, c.arguments) for c in response.tool_calls] == [
        ("call_1", '{"city": "Paris"}'),
        ("call_2", '{"city": "Rome"}'),
    ]


async def test_tool_call_cut_off_by_max_tokens_raises_instead_of_running() -> None:
    body = _tool_use_body(
        "max_tokens",
        _tool_use_block(0, "call_1", '{"city": "Paris"}'),
        _tool_use_block(1, "call_2", '{"city": "Ro'),
    )
    stream = _streaming_llm(body).chat(
        chat_ctx=ChatContext(),
        tools=[get_weather],
        conn_options=APIConnectOptions(max_retry=0),
    )

    tool_calls = []
    with pytest.raises(APIStatusError, match="stop_reason=max_tokens") as exc_info:
        async for chunk in stream:
            if chunk.delta is not None:
                tool_calls.extend(chunk.delta.tool_calls)

    # the complete call before the cut-off still goes through, the truncated one never does
    assert [c.call_id for c in tool_calls] == ["call_1"]
    assert not exc_info.value.retryable


async def test_text_cut_off_by_max_tokens_logs_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    body = _sse(
        _message_start({"input_tokens": 10, "output_tokens": 1}),
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Your order is"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "max_tokens", "stop_sequence": None},
            "usage": {"output_tokens": 1024},
        },
        {"type": "message_stop"},
    )

    response = await _streaming_llm(body).chat(chat_ctx=ChatContext()).collect()

    assert response.text == "Your order is"
    assert "stop_reason=max_tokens" in caplog.text


async def test_tool_call_cut_off_by_the_context_window_raises() -> None:
    body = _tool_use_body("model_context_window_exceeded", _tool_use_block(0, "call_1", '{"ci'))
    stream = _streaming_llm(body).chat(
        chat_ctx=ChatContext(), tools=[get_weather], conn_options=APIConnectOptions(max_retry=0)
    )

    with pytest.raises(APIStatusError, match="stop_reason=model_context_window_exceeded"):
        await stream.collect()


async def test_retry_after_a_dropped_stream_does_not_replay_a_held_tool_call() -> None:
    # the first attempt drops right after a finished tool_use block, before the stop_reason
    # arrives, so the call was held and never sent: the retry must not emit it a second time
    first = _sse(
        _message_start({"input_tokens": 10, "output_tokens": 1}),
        *_tool_use_block(0, "call_stale", '{"city": "Paris"}'),
        {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
    )
    second = _tool_use_body("tool_use", _tool_use_block(0, "call_1", '{"city": "Rome"}'))
    bodies = [first, second]

    client = anthropic.AsyncClient(
        api_key="sk-ant-test",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=bodies.pop(0)
                )
            )
        ),
    )
    instance = LLM(model="claude-sonnet-4-6", api_key="sk-ant-test", client=client)

    response = await instance.chat(
        chat_ctx=ChatContext(),
        tools=[get_weather],
        conn_options=APIConnectOptions(max_retry=1, retry_interval=0),
    ).collect()

    assert not bodies
    assert [c.call_id for c in response.tool_calls] == ["call_1"]


async def test_error_event_after_output_is_not_retried() -> None:
    # a retry would say the text again and run the first tool a second time
    body = _sse(
        _message_start({"input_tokens": 10, "output_tokens": 1}),
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Let me check."},
        },
        {"type": "content_block_stop", "index": 0},
        *_tool_use_block(1, "call_1", '{"city": "Paris"}'),
        *_tool_use_block(2, "call_2", '{"city": "Rome"}'),
        {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
    )
    stream = _streaming_llm(body).chat(
        chat_ctx=ChatContext(),
        tools=[get_weather],
        conn_options=APIConnectOptions(max_retry=1, retry_interval=0),
    )

    text = ""
    tool_calls = []
    with pytest.raises(APIStatusError, match="overloaded_error") as exc_info:
        async for chunk in stream:
            if chunk.delta is not None:
                text += chunk.delta.content or ""
                tool_calls.extend(chunk.delta.tool_calls)

    assert text == "Let me check."
    # the second call was still held when the error arrived
    assert [c.call_id for c in tool_calls] == ["call_1"]
    assert not exc_info.value.retryable


async def test_error_event_after_an_empty_chunk_is_still_retried() -> None:
    # the end of a hidden <thinking> block goes out as an empty chunk: nothing was said yet
    first = _sse(
        _message_start({"input_tokens": 10, "output_tokens": 1}),
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        *(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            }
            for text in ("<thinking>", "plan", "</thinking>")
        ),
        {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
    )
    second = _tool_use_body("tool_use", _tool_use_block(0, "call_1", '{"city": "Paris"}'))
    bodies = [first, second]

    client = anthropic.AsyncClient(
        api_key="sk-ant-test",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=bodies.pop(0)
                )
            )
        ),
    )
    instance = LLM(model="claude-sonnet-4-6", api_key="sk-ant-test", client=client)

    response = await instance.chat(
        chat_ctx=ChatContext(),
        tools=[get_weather],
        conn_options=APIConnectOptions(max_retry=1, retry_interval=0),
    ).collect()

    assert [c.call_id for c in response.tool_calls] == ["call_1"]


async def test_usage_only_delta_before_the_stop_reason_keeps_the_tool_call_held() -> None:
    # several message_delta events may arrive and stop_reason is optional on each: a delta
    # carrying only usage must not release a call that the next delta reports as cut off
    body = _sse(
        _message_start({"input_tokens": 10, "output_tokens": 1}),
        *_tool_use_block(0, "call_1", '{"city": "Ro'),
        {
            "type": "message_delta",
            "delta": {"stop_reason": None, "stop_sequence": None},
            "usage": {"output_tokens": 1000},
        },
        {
            "type": "message_delta",
            "delta": {"stop_reason": "max_tokens", "stop_sequence": None},
            "usage": {"output_tokens": 1024},
        },
        {"type": "message_stop"},
    )
    stream = _streaming_llm(body).chat(
        chat_ctx=ChatContext(), tools=[get_weather], conn_options=APIConnectOptions(max_retry=0)
    )

    tool_calls = []
    with pytest.raises(APIStatusError, match="stop_reason=max_tokens"):
        async for chunk in stream:
            if chunk.delta is not None:
                tool_calls.extend(chunk.delta.tool_calls)

    assert tool_calls == []


async def test_usage_only_delta_before_a_normal_stop_emits_the_tool_call() -> None:
    body = _sse(
        _message_start({"input_tokens": 10, "output_tokens": 1}),
        *_tool_use_block(0, "call_1", '{"city": "Rome"}'),
        {
            "type": "message_delta",
            "delta": {"stop_reason": None, "stop_sequence": None},
            "usage": {"output_tokens": 20},
        },
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 25},
        },
        {"type": "message_stop"},
    )

    response = (
        await _streaming_llm(body).chat(chat_ctx=ChatContext(), tools=[get_weather]).collect()
    )

    assert [(c.call_id, c.arguments) for c in response.tool_calls] == [
        ("call_1", '{"city": "Rome"}')
    ]
    assert response.usage is not None
    assert response.usage.completion_tokens == 25
