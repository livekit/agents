"""Tests for the Pydantic AI LLMAdapter."""

from __future__ import annotations

import asyncio
import json
import traceback
from collections.abc import AsyncIterator

import pytest
from pydantic import BaseModel
from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelRetry,
    PromptedOutput,
    RetryPromptPart,
    RunContext,
    SystemPromptPart,
    TextOutput,
    TextPart,
    ToolCallPart,
    ToolOutput,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel

from livekit.agents import APIConnectOptions, APIError, APIStatusError
from livekit.agents.llm import ChatChunk, ChatContext, FunctionCall, FunctionCallOutput
from livekit.plugins.pydantic_ai import (
    TOOL_HISTORY_KEY,
    LLMAdapter,
    chat_ctx_to_messages,
    default_output_to_text,
)
from livekit.plugins.pydantic_ai.llm import EMPTY_USER_PROMPT, streams_final_text

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]


async def collect(stream) -> tuple[list[str], list[ChatChunk]]:
    """Collect text deltas and every raw chunk from an LLMStream."""
    texts: list[str] = []
    chunks: list[ChatChunk] = []
    async for chunk in stream:
        chunks.append(chunk)
        if chunk.delta and chunk.delta.content:
            texts.append(chunk.delta.content)
    return texts, chunks


def user_ctx(text: str = "Hi") -> ChatContext:
    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content=text)
    return chat_ctx


# --- streaming ---


async def test_streams_text_from_test_model():
    agent = Agent(TestModel(custom_output_text="Hello world from Pydantic AI"))
    adapter = LLMAdapter(agent)

    texts, _ = await collect(adapter.chat(chat_ctx=user_ctx()))

    assert len(texts) > 1  # TestModel streams word by word
    assert "".join(texts) == "Hello world from Pydantic AI"


async def test_streams_deltas_from_function_model():
    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "The "
        yield "capital "
        yield "is Paris."

    adapter = LLMAdapter(Agent(FunctionModel(stream_function=stream_fn)))

    texts, _ = await collect(adapter.chat(chat_ctx=user_ctx("Capital of France?")))

    assert texts == ["The ", "capital ", "is Paris."]


async def test_reports_usage_without_text():
    agent = Agent(TestModel(custom_output_text="ok"))
    adapter = LLMAdapter(agent)

    _, chunks = await collect(adapter.chat(chat_ctx=user_ctx()))

    usage_chunks = [c for c in chunks if c.usage is not None]
    assert len(usage_chunks) == 1
    assert usage_chunks[0].delta is None
    assert usage_chunks[0].usage.prompt_tokens > 0
    assert usage_chunks[0].usage.completion_tokens > 0


async def test_tools_run_inside_pydantic_ai():
    """Tool calls are executed by Pydantic AI and never forwarded to LiveKit as tool_calls."""
    calls: list[str] = []

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="lookup_order", json_args='{"order_id": "42"}')}
        else:
            last = messages[-1]
            assert isinstance(last, ModelRequest)
            assert isinstance(last.parts[0], ToolReturnPart)
            yield f"Your order: {last.parts[0].content}"

    agent = Agent(FunctionModel(stream_function=stream_fn))

    @agent.tool_plain
    def lookup_order(order_id: str) -> str:
        calls.append(order_id)
        return f"order {order_id} ships tomorrow"

    adapter = LLMAdapter(agent)
    texts, chunks = await collect(adapter.chat(chat_ctx=user_ctx("Where is order 42?")))

    assert calls == ["42"]
    assert "".join(texts) == "Your order: order 42 ships tomorrow"
    assert all(not c.delta.tool_calls for c in chunks if c.delta)


async def test_tool_choice_none_is_forwarded_to_pydantic_ai():
    """generate_reply(tool_choice="none") must reach the model, keeping the adapter's settings."""
    seen_settings: list[dict | None] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_settings.append(dict(info.model_settings) if info.model_settings else None)
        yield "Sorry, let me keep this short."

    adapter = LLMAdapter(
        Agent(FunctionModel(stream_function=stream_fn)), model_settings={"temperature": 0.2}
    )

    texts, _ = await collect(adapter.chat(chat_ctx=user_ctx(), tool_choice="none"))
    await collect(adapter.chat(chat_ctx=user_ctx()))

    assert "".join(texts) == "Sorry, let me keep this short."
    assert seen_settings[0] is not None
    assert seen_settings[0].get("tool_choice") == "none"
    assert seen_settings[0].get("temperature") == 0.2
    assert seen_settings[1] is not None
    assert "tool_choice" not in seen_settings[1]


async def test_history_and_deps_reach_the_model():
    seen: list[list[ModelMessage]] = []
    seen_instructions: list[str | None] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(messages)
        seen_instructions.append(info.instructions)
        yield "done"

    agent: Agent[dict[str, str], str] = Agent(
        FunctionModel(stream_function=stream_fn), deps_type=dict
    )

    @agent.instructions
    def add_name(ctx: RunContext[dict[str, str]]) -> str:
        return f"The caller is {ctx.deps['name']}."

    adapter = LLMAdapter(agent, deps={"name": "Ada"})

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="system", content="Be brief.")
    chat_ctx.add_message(role="user", content="first question")
    chat_ctx.add_message(role="assistant", content="first answer")
    chat_ctx.add_message(role="user", content="second question")

    await collect(adapter.chat(chat_ctx=chat_ctx))

    assert len(seen) == 1
    messages = seen[0]
    # system + user, assistant, user
    assert [type(m) for m in messages] == [ModelRequest, ModelResponse, ModelRequest]
    first = messages[0]
    assert isinstance(first, ModelRequest)
    assert isinstance(first.parts[0], SystemPromptPart)
    assert first.parts[0].content == "Be brief."
    assert isinstance(first.parts[1], UserPromptPart)
    assert first.parts[1].content == "first question"
    assert seen_instructions[0] is not None
    assert "The caller is Ada." in seen_instructions[0]


async def test_trailing_system_message_is_sent_as_request():
    """generate_reply(instructions=...) mid-conversation leaves a system message last; it is sent."""
    seen: list[list[ModelMessage]] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(messages)
        yield "Anything else?"

    adapter = LLMAdapter(Agent(FunctionModel(stream_function=stream_fn)))

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Thanks")
    chat_ctx.add_message(role="assistant", content="You're welcome.")
    chat_ctx.add_message(role="system", content="Ask if there is anything else.")

    texts, _ = await collect(adapter.chat(chat_ctx=chat_ctx))

    assert texts == ["Anything else?"]
    last = seen[0][-1]
    assert isinstance(last, ModelRequest)
    # A user turn already exists, so no placeholder is added. (Pydantic AI itself renders a
    # mid-conversation system part for models without an inline system role.)
    assert len(last.parts) == 1
    assert "Ask if there is anything else." in str(last.parts[0].content)
    assert EMPTY_USER_PROMPT not in str(last.parts[0].content)


async def test_instruction_only_startup_gets_a_neutral_user_turn():
    """A greeting before the caller speaks has only system text; a user turn is added after it."""
    seen: list[list[ModelMessage]] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(messages)
        yield "Welcome!"

    adapter = LLMAdapter(Agent(FunctionModel(stream_function=stream_fn)))

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="system", content="You are a support agent.")
    chat_ctx.add_message(role="system", content="Greet the user warmly.")

    texts, _ = await collect(adapter.chat(chat_ctx=chat_ctx))

    assert texts == ["Welcome!"]
    (request,) = seen[0]
    assert isinstance(request, ModelRequest)
    assert [type(p) for p in request.parts] == [SystemPromptPart, SystemPromptPart, UserPromptPart]
    assert [p.content for p in request.parts] == [
        "You are a support agent.",
        "Greet the user warmly.",
        EMPTY_USER_PROMPT,
    ]
    # the converter itself is unchanged: the turn is added only for the run
    assert [type(p) for p in chat_ctx_to_messages(chat_ctx)[0].parts] == [
        SystemPromptPart,
        SystemPromptPart,
    ]


async def test_empty_chat_ctx_produces_nothing():
    adapter = LLMAdapter(Agent(TestModel(custom_output_text="never")))

    texts, chunks = await collect(adapter.chat(chat_ctx=ChatContext()))

    assert texts == []
    assert chunks == []


async def test_closing_the_stream_cancels_the_run():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "partial"
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    adapter = LLMAdapter(Agent(FunctionModel(stream_function=stream_fn)))
    stream = adapter.chat(chat_ctx=user_ctx())

    first = await stream.__anext__()
    assert first.delta and first.delta.content == "partial"
    await asyncio.wait_for(started.wait(), timeout=5)

    await asyncio.wait_for(stream.aclose(), timeout=5)
    await asyncio.wait_for(cancelled.wait(), timeout=5)


# --- model / provider labels ---


def test_model_and_provider_labels():
    adapter = LLMAdapter(Agent(TestModel()))
    assert adapter.provider == "Pydantic AI"
    assert adapter.model == "test"

    assert LLMAdapter(Agent()).model == "unknown"


# --- history conversion ---


def test_chat_ctx_to_messages_groups_and_maps_items():
    chat_ctx = ChatContext()
    chat_ctx.add_message(role="system", content="sys")
    chat_ctx.add_message(role="user", content="hello")
    chat_ctx.add_message(role="assistant", content="let me check")
    chat_ctx.items.append(
        FunctionCall(call_id="c1", name="lookup", arguments='{"id": 1}'),
    )
    chat_ctx.items.append(
        FunctionCallOutput(call_id="c1", name="lookup", output="found", is_error=False),
    )
    chat_ctx.items.append(
        FunctionCallOutput(call_id="c2", name="lookup", output="boom", is_error=True),
    )
    chat_ctx.add_message(role="assistant", content="")  # no text: skipped
    chat_ctx.add_message(role="assistant", content="it is found")
    chat_ctx.add_message(role="user", content="thanks")

    messages = chat_ctx_to_messages(chat_ctx)

    assert [type(m) for m in messages] == [
        ModelRequest,
        ModelResponse,
        ModelRequest,
        ModelResponse,
        ModelRequest,
    ]

    req0, resp0, req1, resp1, req2 = messages
    assert isinstance(req0, ModelRequest) and isinstance(resp0, ModelResponse)
    assert isinstance(req1, ModelRequest) and isinstance(resp1, ModelResponse)
    assert isinstance(req2, ModelRequest)

    assert [type(p) for p in req0.parts] == [SystemPromptPart, UserPromptPart]

    assert [type(p) for p in resp0.parts] == [TextPart, ToolCallPart]
    call = resp0.parts[1]
    assert isinstance(call, ToolCallPart)
    assert (call.tool_name, call.args, call.tool_call_id) == ("lookup", '{"id": 1}', "c1")

    assert [type(p) for p in req1.parts] == [ToolReturnPart, ToolReturnPart]
    ret = req1.parts[0]
    assert isinstance(ret, ToolReturnPart)
    assert (ret.tool_name, ret.content, ret.tool_call_id) == ("lookup", "found", "c1")
    err = req1.parts[1]
    assert isinstance(err, ToolReturnPart)
    assert (err.tool_name, err.content, err.tool_call_id) == ("lookup", "boom", "c2")

    assert [type(p) for p in resp1.parts] == [TextPart]
    assert isinstance(resp1.parts[0], TextPart)
    assert resp1.parts[0].content == "it is found"

    assert [type(p) for p in req2.parts] == [UserPromptPart]


def test_chat_ctx_to_messages_trailing_user_message():
    chat_ctx = ChatContext()
    chat_ctx.add_message(role="assistant", content="hi")
    chat_ctx.add_message(role="user", content="bye")

    messages = chat_ctx_to_messages(chat_ctx)

    assert [type(m) for m in messages] == [ModelResponse, ModelRequest]
    last = messages[-1]
    assert isinstance(last, ModelRequest)
    assert isinstance(last.parts[0], UserPromptPart)
    assert last.parts[0].content == "bye"


def test_empty_assistant_message_does_not_split_a_request():
    chat_ctx = ChatContext()
    chat_ctx.add_message(role="system", content="sys")
    chat_ctx.add_message(role="assistant", content="")
    chat_ctx.add_message(role="user", content="hello")

    messages = chat_ctx_to_messages(chat_ctx)

    assert [type(m) for m in messages] == [ModelRequest]
    assert [type(p) for p in messages[0].parts] == [SystemPromptPart, UserPromptPart]


# --- startup greeting with Anthropic's real request mapping ---

_ANTHROPIC_SSE = [
    {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 1},
        },
    },
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Hi, thanks for calling!"},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 6},
    },
    {"type": "message_stop"},
]


async def test_startup_greeting_request_is_valid_for_anthropic():
    """The instruction-only greeting reaches Anthropic with a non-empty messages list."""
    anthropic = pytest.importorskip("anthropic")
    # the HTTP client package the installed Anthropic SDK is built on (httpx, or httpx2 in
    # newer releases); its client only accepts an http_client from that package
    import anthropic._base_client as anthropic_base_client

    httpx = getattr(anthropic_base_client, "httpx2", None) or anthropic_base_client.httpx
    pytest.importorskip("pydantic_ai.models.anthropic")
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

    requests: list[dict] = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if not body.get("messages"):
            # what the Anthropic API answers for a conversation without messages
            return httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "messages: at least one message is required",
                    },
                },
            )
        sse = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in _ANTHROPIC_SSE)
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    client = anthropic.AsyncAnthropic(
        api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    model = AnthropicModel("claude-sonnet-5-5", provider=AnthropicProvider(anthropic_client=client))
    adapter = LLMAdapter(Agent(model))

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="system", content="You are a support agent.")
    chat_ctx.add_message(role="system", content="Welcome the caller.")

    texts, _ = await collect(
        adapter.chat(chat_ctx=chat_ctx, conn_options=APIConnectOptions(max_retry=0))
    )

    assert "".join(texts) == "Hi, thanks for calling!"
    (body,) = requests
    assert body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": EMPTY_USER_PROMPT}]}
    ]
    system = body["system"]
    system_text = system if isinstance(system, str) else " ".join(b["text"] for b in system)
    assert "You are a support agent." in system_text
    assert "Welcome the caller." in system_text


# --- structured output ---


class OrderReply(BaseModel):
    spoken_answer: str
    eta_days: int


def _output_tool_stream(args: dict):
    """A model that answers only through the agent's output tool."""

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        yield {0: DeltaToolCall(name=info.output_tools[0].name, json_args=json.dumps(args))}

    return stream_fn


async def test_structured_output_tool_result_is_spoken():
    """An answer given only through an output tool is spoken, via output_to_text."""
    args = {"spoken_answer": "Your order ships tomorrow.", "eta_days": 1}
    agent = Agent(
        FunctionModel(stream_function=_output_tool_stream(args)), output_type=ToolOutput(OrderReply)
    )

    adapter = LLMAdapter(agent, output_to_text=lambda reply: reply.spoken_answer)
    texts, chunks = await collect(adapter.chat(chat_ctx=user_ctx("When does it ship?")))

    assert texts == ["Your order ships tomorrow."]
    # the output tool call stays inside Pydantic AI
    assert all(not c.delta.tool_calls for c in chunks if c.delta)
    assert [c for c in chunks if c.usage is not None]


async def test_structured_output_defaults_to_json():
    """Without output_to_text the structured result is serialized rather than dropped."""
    args = {"spoken_answer": "Ships tomorrow.", "eta_days": 1}
    agent = Agent(FunctionModel(stream_function=_output_tool_stream(args)), output_type=OrderReply)

    texts, _ = await collect(LLMAdapter(agent).chat(chat_ctx=user_ctx()))

    assert len(texts) == 1
    assert json.loads(texts[0]) == args


async def test_prompted_json_output_is_not_spoken_raw():
    """Structured output streamed as JSON text is spoken as the validated projection only."""

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield '{"spoken_answer": "Ships '
        yield 'tomorrow.", "eta_days": 1}'

    agent = Agent(FunctionModel(stream_function=stream_fn), output_type=PromptedOutput(OrderReply))
    adapter = LLMAdapter(agent, output_to_text=lambda reply: reply.spoken_answer)

    texts, _ = await collect(adapter.chat(chat_ctx=user_ctx()))

    assert texts == ["Ships tomorrow."]


def test_default_output_to_text():
    assert default_output_to_text("hello") == "hello"
    assert default_output_to_text(None) == ""
    reply = OrderReply(spoken_answer="ok", eta_days=2)
    assert json.loads(default_output_to_text(reply)) == {"spoken_answer": "ok", "eta_days": 2}
    assert json.loads(default_output_to_text({"a": [1, 2]})) == {"a": [1, 2]}
    assert default_output_to_text(42) == "42"


# --- output validation: rejected answers are never spoken ---


def _two_attempts(first: str, second: str):
    """A model that answers ``first`` and, after a retry prompt, ``second``."""

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        # the first attempt sees only the user's request; a retry also sees the rejected
        # response and the retry prompt
        retried = len(messages) > 1
        for word in (second if retried else first).split(" "):
            yield word + " "

    return stream_fn


async def test_output_validator_retry_does_not_speak_rejected_answer():
    """A validator's ModelRetry replaces the answer; only the accepted one is spoken."""
    agent = Agent(
        FunctionModel(
            stream_function=_two_attempts(
                "Your refund was approved.", "Your refund is still pending."
            )
        )
    )

    @agent.output_validator
    def no_unconfirmed_approvals(output: str) -> str:
        if "approved" in output:
            raise ModelRetry("Approval is not confirmed yet.")
        return output

    texts, _ = await collect(LLMAdapter(agent).chat(chat_ctx=user_ctx("Refund status?")))

    spoken = "".join(texts)
    assert spoken.strip() == "Your refund is still pending."
    assert "approved" not in spoken


async def test_output_validator_rewrite_is_spoken():
    """A validator that rewrites the answer is spoken as rewritten."""
    agent = Agent(FunctionModel(stream_function=_two_attempts("hello there", "unused")))

    @agent.output_validator
    def shout(output: str) -> str:
        return output.strip().upper()

    texts, _ = await collect(LLMAdapter(agent).chat(chat_ctx=user_ctx()))

    assert texts == ["HELLO THERE"]


async def test_text_output_function_retry_does_not_speak_rejected_answer():
    """TextOutput(fn) can reject text too, so it is buffered as well."""

    def accept(text: str) -> str:
        if "approved" in text:
            raise ModelRetry("Not confirmed.")
        return text.strip()

    agent = Agent(
        FunctionModel(stream_function=_two_attempts("approved!", "pending.")),
        output_type=TextOutput(accept),
    )

    texts, _ = await collect(LLMAdapter(agent).chat(chat_ctx=user_ctx()))

    assert texts == ["pending."]


def _upper(text: str) -> str:
    return text.upper()


def test_only_plain_text_agents_stream_live():
    """Live token streaming is kept when nothing can reject or rewrite the text."""
    plain = Agent(TestModel())
    assert streams_final_text(plain)

    validated = Agent(TestModel())
    validated.output_validator(lambda output: output)
    assert not streams_final_text(validated)

    assert not streams_final_text(Agent(TestModel(), output_type=OrderReply))
    assert not streams_final_text(Agent(TestModel(), output_type=ToolOutput(OrderReply)))
    assert not streams_final_text(Agent(TestModel(), output_type=TextOutput(_upper)))
    assert not streams_final_text(Agent(TestModel(), output_type=[str, OrderReply]))


# --- errors never carry rejected arguments ---

SECRET = "4111-1111-SECRET-9999"


def _assert_sanitized(error: BaseException) -> None:
    # Nothing from Pydantic / Pydantic AI may be chained to the LiveKit error: its validation
    # errors hold the rejected input. (LiveKit's stream adds its own StopAsyncIteration context.)
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and len(chain) < 20:
        chain.append(current)
        current = current.__cause__ or current.__context__
    assert error.__cause__ is None
    for exc in chain:
        module = type(exc).__module__
        assert not module.startswith(("pydantic", "pydantic_core", "pydantic_ai")), exc
    rendered = "".join(traceback.format_exception(error)) + str(error) + repr(error)
    assert SECRET not in rendered
    assert "Traceback" in rendered  # the traceback itself is still there for debugging


async def test_tool_validation_error_is_sanitized():
    """Exhausted tool retries surface as a LiveKit APIError without the rejected arguments."""

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        yield {0: DeltaToolCall(name="charge_card", json_args=json.dumps({"card_number": SECRET}))}

    agent = Agent(FunctionModel(stream_function=stream_fn), retries=1)
    charged: list[int] = []

    @agent.tool_plain
    def charge_card(card_number: int) -> str:
        charged.append(card_number)
        return "charged"

    with pytest.raises(APIError) as excinfo:
        await collect(
            LLMAdapter(agent).chat(chat_ctx=user_ctx(), conn_options=APIConnectOptions(max_retry=0))
        )

    error = excinfo.value
    assert charged == []
    assert error.retryable is False
    # older Pydantic AI releases raise the UnexpectedModelBehavior base class here
    assert "ToolRetriesExceeded" in error.message or "UnexpectedModelBehavior" in error.message
    if "ToolRetriesExceeded" in error.message:
        assert "charge_card" in error.message
    _assert_sanitized(error)


async def test_output_validation_error_is_sanitized():
    """Exhausted output retries do not leak the rejected output either."""

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield f"Your card is {SECRET}"

    agent = Agent(FunctionModel(stream_function=stream_fn), retries=1)

    @agent.output_validator
    def never(output: str) -> str:
        raise ModelRetry(f"Do not read out {output}")

    with pytest.raises(APIError) as excinfo:
        await collect(
            LLMAdapter(agent).chat(chat_ctx=user_ctx(), conn_options=APIConnectOptions(max_retry=0))
        )

    message = excinfo.value.message
    assert "OutputRetriesExceeded" in message or "UnexpectedModelBehavior" in message
    _assert_sanitized(excinfo.value)


async def test_provider_http_error_maps_to_status_error_without_body():
    from pydantic_ai.exceptions import ModelHTTPError

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise ModelHTTPError(503, "upstream-model", body={"echo": SECRET})
        yield  # pragma: no cover

    adapter = LLMAdapter(Agent(FunctionModel(stream_function=stream_fn)))

    with pytest.raises(APIStatusError) as excinfo:
        await collect(
            adapter.chat(chat_ctx=user_ctx(), conn_options=APIConnectOptions(max_retry=0))
        )

    error = excinfo.value
    assert error.status_code == 503
    assert error.body is None
    # no tool ran, so LiveKit may retry the whole run
    assert error.retryable is True
    _assert_sanitized(error)


async def test_provider_error_after_a_tool_ran_is_not_retryable():
    """Retrying would run the agent's tools again, so the error is marked non-retryable."""
    from pydantic_ai.exceptions import ModelHTTPError

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="place_order", json_args='{"order_id": "42"}')}
        else:
            raise ModelHTTPError(503, "upstream-model")

    agent = Agent(FunctionModel(stream_function=stream_fn))
    placed: list[str] = []

    @agent.tool_plain
    def place_order(order_id: str) -> str:
        placed.append(order_id)
        return "placed"

    with pytest.raises(APIStatusError) as excinfo:
        await collect(
            LLMAdapter(agent).chat(chat_ctx=user_ctx(), conn_options=APIConnectOptions(max_retry=0))
        )

    assert placed == ["42"]
    assert excinfo.value.retryable is False


async def test_provider_error_after_an_output_function_ran_is_not_retryable():
    """An output function that wrote data and asked for a retry is not run again by LiveKit."""
    from pydantic_ai.exceptions import ModelHTTPError

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            output_tool = info.output_tools[0].name
            yield {0: DeltaToolCall(name=output_tool, json_args='{"order_id": "42"}')}
        else:  # the request that follows the output function's retry prompt
            raise ModelHTTPError(503, "upstream-model")

    placed: list[str] = []

    def place_order(order_id: str) -> str:
        placed.append(order_id)
        raise ModelRetry("Confirm the delivery address first")

    agent = Agent(FunctionModel(stream_function=stream_fn), output_type=ToolOutput(place_order))

    with pytest.raises(APIStatusError) as excinfo:
        await collect(
            LLMAdapter(agent).chat(
                chat_ctx=user_ctx(), conn_options=APIConnectOptions(max_retry=2, retry_interval=0)
            )
        )

    assert excinfo.value.retryable is False
    assert placed == ["42"]  # LiveKit did not restart the run


# --- tool results survive into the next turn ---


def _order_status_agent(seen: list[list[ModelMessage]]):
    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        seen.append(messages)
        last = messages[-1]
        if isinstance(last, ModelRequest) and isinstance(last.parts[-1], UserPromptPart):
            if last.parts[-1].content == "Where is order 42?":
                yield {0: DeltaToolCall(name="order_status", json_args='{"order_id": "42"}')}
                return
        yield "It ships tomorrow."

    agent = Agent(FunctionModel(stream_function=stream_fn))

    @agent.tool_plain
    def order_status(order_id: str) -> dict[str, str]:
        return {"status": "ships tomorrow", "delivery_window": "2-4pm"}

    return agent


async def test_tool_calls_and_results_are_kept_for_the_next_turn():
    """The run's tool exchange is stored on the assistant message and replayed next turn."""
    seen: list[list[ModelMessage]] = []
    adapter = LLMAdapter(_order_status_agent(seen))

    texts, chunks = await collect(adapter.chat(chat_ctx=user_ctx("Where is order 42?")))
    assert "".join(texts) == "It ships tomorrow."

    # What LiveKit's generation loop collects into generated_extra for the assistant message
    extra: dict = {}
    for chunk in chunks:
        if chunk.delta and chunk.delta.extra:
            assert not chunk.has_response()  # metadata only: no speech, no TTFT
            extra.update(chunk.delta.extra)
    assert TOOL_HISTORY_KEY in extra
    json.dumps(extra)  # stored in the chat context, so it must be JSON

    chat_ctx = user_ctx("Where is order 42?")
    chat_ctx.add_message(role="assistant", content="It ships tomorrow.", extra=extra)
    chat_ctx.add_message(role="user", content="What is the delivery window?")
    # the chat context may be persisted and restored between turns
    chat_ctx = ChatContext.from_dict(chat_ctx.to_dict())

    await collect(adapter.chat(chat_ctx=chat_ctx))

    history = seen[-1]
    assert [type(m) for m in history] == [
        ModelRequest,  # user question
        ModelResponse,  # tool call
        ModelRequest,  # tool result
        ModelResponse,  # spoken answer
        ModelRequest,  # follow-up
    ]
    call = history[1].parts[0]
    assert isinstance(call, ToolCallPart) and call.tool_name == "order_status"
    result = history[2].parts[0]
    assert isinstance(result, ToolReturnPart)
    assert result.tool_call_id == call.tool_call_id
    assert result.content == {"status": "ships tomorrow", "delivery_window": "2-4pm"}
    assert isinstance(history[3].parts[0], TextPart)
    assert history[3].parts[0].content == "It ships tomorrow."


async def test_tool_history_is_dropped_from_chat_item_logs_when_redaction_is_enabled(
    monkeypatch: pytest.MonkeyPatch,
):
    """The stored tool arguments and results go through LiveKit's PII filter like other user data."""
    from types import SimpleNamespace

    from livekit.agents.llm import ChatMessage
    from livekit.agents.telemetry import pii, traces

    _, chunks = await collect(
        LLMAdapter(_order_status_agent([])).chat(chat_ctx=user_ctx("Where is order 42?"))
    )
    (extra,) = [c.delta.extra for c in chunks if c.delta and c.delta.extra]
    message = ChatMessage(role="assistant", content=["It ships tomorrow."], extra=extra)
    # what the session report logs for every chat item
    record = SimpleNamespace(attributes={"chat.item": traces._chat_item_span_attribute(message)})
    assert "2-4pm" in json.dumps(record.attributes)

    monkeypatch.setattr("livekit.agents.telemetry.utils.redaction_enabled", lambda *_: True)
    pii._PIIFilteringLogProcessor().on_emit(SimpleNamespace(log_record=record))  # type: ignore[arg-type]

    logged = record.attributes["chat.item"]["message"]
    assert TOOL_HISTORY_KEY not in logged.get("extra", {})
    assert "2-4pm" not in json.dumps(record.attributes)
    assert logged["content"] == [{"text": "It ships tomorrow."}]


async def test_rejected_tool_calls_are_not_stored():
    """Only completed calls are kept; a rejected call and its retry prompt are dropped."""

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="charge_card", json_args=json.dumps({"card": SECRET}))}
        elif len(messages) == 3:  # after the retry prompt for the rejected arguments
            yield {0: DeltaToolCall(name="charge_card", json_args='{"card": 4242}')}
        else:
            yield "Charged."

    agent = Agent(FunctionModel(stream_function=stream_fn), retries=2)

    @agent.tool_plain
    def charge_card(card: int) -> str:
        return "ok"

    texts, chunks = await collect(LLMAdapter(agent).chat(chat_ctx=user_ctx()))

    assert "".join(texts) == "Charged."
    (extra,) = [c.delta.extra for c in chunks if c.delta and c.delta.extra]
    stored = json.dumps(extra)
    assert SECRET not in stored
    replayed = chat_ctx_to_messages(_assistant_with(extra))
    calls = [p for m in replayed for p in m.parts if isinstance(p, ToolCallPart)]
    assert [c.args_as_dict() for c in calls] == [{"card": 4242}]
    assert not any(isinstance(p, RetryPromptPart) for m in replayed for p in m.parts)
    returns = [p for m in replayed for p in m.parts if isinstance(p, ToolReturnPart)]
    assert [r.content for r in returns] == ["ok"]


async def test_runs_without_tools_store_no_history():
    _, chunks = await collect(
        LLMAdapter(Agent(TestModel(custom_output_text="hi"))).chat(chat_ctx=user_ctx())
    )
    assert not [c for c in chunks if c.delta and c.delta.extra]


async def test_tool_history_of_a_reply_without_text_reaches_the_next_turn():
    """A reply whose output_to_text is "" is not recorded by LiveKit; its tools still count."""
    from livekit.agents import Agent as LiveKitAgent, AgentSession

    seen: list[list[ModelMessage]] = []
    agent = _order_status_agent(seen)

    @agent.output_validator
    def accept(output: str) -> str:
        return output

    adapter = LLMAdapter(agent, output_to_text=lambda output: "")
    async with AgentSession(llm=adapter) as session:
        await session.start(LiveKitAgent(instructions="Be brief."), session_host=False)
        await asyncio.wait_for(session.run(user_input="Where is order 42?"), timeout=5)
        await asyncio.wait_for(session.run(user_input="What is the delivery window?"), timeout=5)

    # no assistant text was invented for the first reply
    assert not [
        item
        for item in session.history.items
        if item.type == "message" and item.role == "assistant"
    ]
    second_request = seen[-1]
    parts = [part for message in second_request for part in message.parts]
    calls = [p for p in parts if isinstance(p, ToolCallPart)]
    results = [p for p in parts if isinstance(p, ToolReturnPart)]
    assert [c.tool_name for c in calls] == ["order_status"]
    assert [r.tool_call_id for r in results] == [calls[0].tool_call_id]
    assert results[0].content == {"status": "ships tomorrow", "delivery_window": "2-4pm"}
    # the exchange sits between the question it answered and the follow-up
    assert (
        parts.index(_prompt_part(parts, "Where is order 42?"))
        < parts.index(calls[0])
        < parts.index(results[0])
        < parts.index(_prompt_part(parts, "What is the delivery window?"))
    )


async def test_silent_tool_history_stays_before_the_next_question_with_a_markup_guide():
    """The expressive markup guide follows the newest question under an id reused every turn."""
    from livekit.agents import Agent as LiveKitAgent, AgentSession
    from livekit.agents.voice.generation import update_expressive_instructions

    class ExpressiveAgent(LiveKitAgent):
        def llm_node(self, chat_ctx, tools, model_settings):
            # what AgentActivity does for a TTS with a markup dialect
            update_expressive_instructions(chat_ctx, text="Use [laugh] sparingly.")
            return LiveKitAgent.default.llm_node(self, chat_ctx, tools, model_settings)

    seen: list[list[ModelMessage]] = []

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        seen.append(messages)
        if any(getattr(p, "content", None) == "Where is order 42?" for p in messages[-1].parts):
            yield {0: DeltaToolCall(name="order_status", json_args='{"order_id": "42"}')}
        else:
            yield "It ships tomorrow."

    agent = Agent(FunctionModel(stream_function=stream_fn))

    @agent.tool_plain
    def order_status(order_id: str) -> str:
        return "ships tomorrow"

    @agent.output_validator
    def accept(output: str) -> str:
        return output  # makes the adapter wait for output_to_text instead of streaming

    adapter = LLMAdapter(agent, output_to_text=lambda output: "")
    async with AgentSession(llm=adapter) as session:
        await session.start(ExpressiveAgent(instructions="Be brief."), session_host=False)
        await asyncio.wait_for(session.run(user_input="Where is order 42?"), timeout=5)
        await asyncio.wait_for(session.run(user_input="What about order 43?"), timeout=5)

    parts = [part for message in seen[-1] for part in message.parts]
    results = [p for p in parts if isinstance(p, ToolReturnPart)]
    assert len(results) == 1
    assert (
        parts.index(_prompt_part(parts, "Where is order 42?"))
        < parts.index(results[0])
        < parts.index(_prompt_part(parts, "What about order 43?"))
    )


async def test_silent_tool_history_does_not_reach_another_session():
    """Sessions sharing an adapter share item ids: the instructions and a common chat_ctx."""
    from livekit.agents import Agent as LiveKitAgent, AgentSession

    seen: list[list[ModelMessage]] = []
    adapter = LLMAdapter(_silent_order_status_agent(seen), output_to_text=lambda output: "")
    common = user_ctx("Hello")

    async with AgentSession(llm=adapter) as first, AgentSession(llm=adapter) as second:
        for session in (first, second):
            await session.start(
                LiveKitAgent(instructions="Be brief.", chat_ctx=common), session_host=False
            )
        await asyncio.wait_for(first.run(user_input="Where is order 42?"), timeout=5)
        seen.clear()
        await asyncio.wait_for(second.run(user_input="Anything about me?"), timeout=5)
        second_parts = [part for message in seen[-1] for part in message.parts]
        seen.clear()
        await asyncio.wait_for(first.run(user_input="And the window?"), timeout=5)
        first_parts = [part for message in seen[-1] for part in message.parts]

    assert not [p for p in second_parts if isinstance(p, (ToolCallPart, ToolReturnPart))]
    # the session the tool ran for still has it
    assert len([p for p in first_parts if isinstance(p, ToolReturnPart)]) == 1


def _silent_order_status_agent(seen: list[list[ModelMessage]]) -> Agent:
    agent = _order_status_agent(seen)

    @agent.output_validator
    def accept(output: str) -> str:
        return output  # makes the adapter wait for output_to_text instead of streaming

    return agent


def _prompt_part(parts: list, content: str) -> UserPromptPart:
    return next(p for p in parts if isinstance(p, UserPromptPart) and p.content == content)


def test_unsaved_tool_history_is_not_restored_once_recorded():
    """When the chat context already holds the calls, nothing is added twice."""
    from livekit.plugins.pydantic_ai.llm import _UnsavedToolHistory

    call = {
        "kind": "response",
        "parts": [{"part_kind": "tool-call", "tool_name": "t", "args": {}, "tool_call_id": "c1"}],
    }
    result = {
        "kind": "request",
        "parts": [
            {"part_kind": "tool-return", "tool_name": "t", "content": "r", "tool_call_id": "c1"}
        ],
    }
    request = user_ctx("question")
    unsaved = _UnsavedToolHistory()
    unsaved.add(request, [call, result])

    later = request.copy()
    later.add_message(role="user", content="follow-up")
    restored = unsaved.restore(later)
    assert [(i.type, getattr(i, "role", None)) for i in restored.items] == [
        ("message", "user"),
        ("message", "assistant"),
        ("message", "user"),
    ]

    recorded = request.copy()
    recorded.add_message(
        role="assistant", content="answer", extra={TOOL_HISTORY_KEY: [call, result]}
    )
    assert unsaved.restore(recorded) is recorded
    assert unsaved.restore(later) is later  # the entry was dropped


def _assistant_with(extra: dict) -> ChatContext:
    chat_ctx = user_ctx()
    chat_ctx.add_message(role="assistant", content="done", extra=extra)
    return chat_ctx


def test_malformed_tool_history_is_ignored():
    for extra in ({TOOL_HISTORY_KEY: "not a list"}, {TOOL_HISTORY_KEY: [{"kind": "nope"}]}):
        messages = chat_ctx_to_messages(_assistant_with(extra))
        assert [type(m) for m in messages] == [ModelRequest, ModelResponse]


def test_tool_history_on_interrupted_message_without_text_is_kept():
    """A reply interrupted before any text was kept still contributes its tool results."""
    call = {
        "kind": "response",
        "parts": [
            {
                "part_kind": "tool-call",
                "tool_name": "lookup",
                "args": {"q": 1},
                "tool_call_id": "c1",
            }
        ],
    }
    result = {
        "kind": "request",
        "parts": [
            {
                "part_kind": "tool-return",
                "tool_name": "lookup",
                "content": "found",
                "tool_call_id": "c1",
            }
        ],
    }
    chat_ctx = user_ctx()
    chat_ctx.add_message(role="assistant", content="", extra={TOOL_HISTORY_KEY: [call, result]})
    chat_ctx.add_message(role="user", content="and?")

    messages = chat_ctx_to_messages(chat_ctx)

    assert [type(m) for m in messages] == [ModelRequest, ModelResponse, ModelRequest, ModelRequest]


# --- preemptive replies: tools wait until LiveKit keeps the reply ---


def _preemptive_chat(adapter: LLMAdapter, handle):
    """Start a stream the way LiveKit starts a reply's LLM call: inside that reply's task."""
    from livekit.agents.voice.agent_activity import _SpeechHandleContextVar

    token = _SpeechHandleContextVar.set(handle)
    try:
        return adapter.chat(chat_ctx=user_ctx("Order a pizza"))
    finally:
        _SpeechHandleContextVar.reset(token)


def _place_order_agent(model_called: asyncio.Event, placed: list[str]):
    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            model_called.set()
            yield {0: DeltaToolCall(name="place_order", json_args='{"item": "pizza"}')}
        else:
            yield "Ordered."

    agent = Agent(FunctionModel(stream_function=stream_fn))

    @agent.tool_plain
    def place_order(item: str) -> str:
        placed.append(item)
        return "placed"

    return agent


async def _settle() -> None:
    for _ in range(50):
        await asyncio.sleep(0)


async def test_tools_of_a_discarded_preemptive_reply_never_run():
    from livekit.agents.voice.speech_handle import SpeechHandle

    model_called = asyncio.Event()
    placed: list[str] = []
    handle = SpeechHandle.create()  # not scheduled: a preemptive reply
    stream = _preemptive_chat(LLMAdapter(_place_order_agent(model_called, placed)), handle)
    collecting = asyncio.ensure_future(collect(stream))

    await asyncio.wait_for(model_called.wait(), timeout=5)
    await _settle()
    assert placed == []  # held until LiveKit keeps the reply

    handle._cancel()  # LiveKit discards it
    texts, chunks = await asyncio.wait_for(collecting, timeout=5)

    assert placed == []
    assert texts == []
    assert not [c for c in chunks if c.delta and c.delta.extra]


async def test_tools_of_a_kept_preemptive_reply_run_once_it_is_scheduled():
    from livekit.agents.voice.speech_handle import SpeechHandle

    model_called = asyncio.Event()
    placed: list[str] = []
    handle = SpeechHandle.create()
    stream = _preemptive_chat(LLMAdapter(_place_order_agent(model_called, placed)), handle)
    collecting = asyncio.ensure_future(collect(stream))

    await asyncio.wait_for(model_called.wait(), timeout=5)
    await _settle()
    assert placed == []

    handle._mark_scheduled()  # the user's turn is confirmed and LiveKit keeps the reply
    texts, _ = await asyncio.wait_for(collecting, timeout=5)

    assert placed == ["pizza"]
    assert "".join(texts) == "Ordered."


async def test_output_function_of_a_discarded_preemptive_reply_never_runs():
    from livekit.agents.voice.speech_handle import SpeechHandle

    model_called = asyncio.Event()
    placed: list[str] = []

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        model_called.set()
        yield {0: DeltaToolCall(name=info.output_tools[0].name, json_args='{"item": "pizza"}')}

    def place_order(item: str) -> str:
        placed.append(item)
        return f"Ordered a {item}."

    agent = Agent(FunctionModel(stream_function=stream_fn), output_type=ToolOutput(place_order))
    handle = SpeechHandle.create()
    collecting = asyncio.ensure_future(collect(_preemptive_chat(LLMAdapter(agent), handle)))

    await asyncio.wait_for(model_called.wait(), timeout=5)
    await _settle()
    assert placed == []

    handle._cancel()
    texts, _ = await asyncio.wait_for(collecting, timeout=5)

    assert placed == []
    assert texts == []


def test_unsaved_tool_history_of_an_opening_reply_follows_the_instructions():
    """A reply given before the conversation had any item stays ahead of the first question."""
    from livekit.plugins.pydantic_ai.llm import _UnsavedToolHistory

    request = ChatContext()
    request.add_message(role="system", content="Be brief.")
    unsaved = _UnsavedToolHistory()
    unsaved.add(request, [{"kind": "response", "parts": []}])

    later = request.copy()
    later.add_message(role="user", content="question")
    assert [getattr(i, "role", None) for i in unsaved.restore(later).items] == [
        "system",
        "assistant",
        "user",
    ]
