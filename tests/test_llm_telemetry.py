from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF
from opentelemetry.trace import StatusCode
from opentelemetry.util.types import AttributeValue

from livekit.agents import APIConnectionError, llm
from livekit.agents.telemetry import (
    gen_ai,
    set_tracer_provider,
    trace_types,
    tracer,
    utils as telemetry_utils,
)
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.voice import generation
from livekit.agents.voice.io import LLMNode, ModelSettings

pytestmark = [pytest.mark.unit, pytest.mark.no_concurrent]


class _UsageLLM(llm.LLM):
    @property
    def model(self) -> str:
        return "test-model"

    @property
    def provider(self) -> str:
        return "test-provider"

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> llm.LLMStream:
        return _UsageLLMStream(
            self,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
        )


class _UsageLLMStream(llm.LLMStream):
    _response_content: str = "hello"

    async def _run(self) -> None:
        self._event_ch.send_nowait(
            llm.ChatChunk(
                id="request-id",
                delta=llm.ChoiceDelta.model_construct(
                    role="assistant", content=self._response_content
                ),
            )
        )
        self._event_ch.send_nowait(
            llm.ChatChunk(
                id="request-id",
                usage=llm.CompletionUsage(
                    prompt_tokens=100,
                    prompt_cached_tokens=80,
                    completion_tokens=5,
                    total_tokens=105,
                ),
            )
        )


class _CaptureToggleLLMStream(_UsageLLMStream):
    capture_content_during_run: bool = False

    async def _run(self) -> None:
        gen_ai.set_capture_content(self.capture_content_during_run)
        await super()._run()


class _ResponseContentProbe(str):
    was_accumulated: bool = False

    def __radd__(self, other: object) -> str:
        self.was_accumulated = True
        return f"{other}{self}"


def _custom_llm_node(
    chat_ctx: llm.ChatContext,
    tools: list[llm.Tool],
    model_settings: ModelSettings,
) -> str:
    return "hello"


@pytest.fixture
def span_exporter() -> Iterator[InMemorySpanExporter]:
    original_provider = tracer._tracer_provider
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_tracer_provider(provider)
    try:
        yield exporter
    finally:
        set_tracer_provider(original_provider)
        provider.shutdown()


@pytest.fixture
def nonrecording_tracer_provider() -> Iterator[None]:
    original_provider = tracer._tracer_provider
    provider = TracerProvider(sampler=ALWAYS_OFF)
    set_tracer_provider(provider)
    try:
        yield
    finally:
        set_tracer_provider(original_provider)
        provider.shutdown()


def _forbid_content_builders(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_builder(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("content payload builder was called")

    for name in (
        "to_system_instructions",
        "to_input_messages",
        "to_output_messages",
        "to_tool_definitions",
    ):
        monkeypatch.setattr(gen_ai, name, unexpected_builder)


@pytest.mark.parametrize("with_fallback", [False, True], ids=["direct", "fallback"])
async def test_llm_span_reports_cached_input_tokens(
    span_exporter: InMemorySpanExporter,
    with_fallback: bool,
) -> None:
    model: llm.LLM = _UsageLLM()
    if with_fallback:
        model = llm.FallbackAdapter([model])
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="hello")

    async with model:
        response = await model.chat(chat_ctx=chat_ctx).collect()

    assert response.usage is not None
    assert response.usage.prompt_cached_tokens == 80
    finished_spans = span_exporter.get_finished_spans()
    inference_spans = [
        span
        for span in finished_spans
        if (span.attributes or {}).get(trace_types.ATTR_GEN_AI_OPERATION_NAME) == "chat"
    ]
    assert [span.name for span in inference_spans] == ["llm_request"]
    usage_spans = [
        span
        for span in finished_spans
        if any(key.startswith("gen_ai.usage.") for key in (span.attributes or {}))
    ]
    assert usage_spans == inference_spans
    spans = [span for span in finished_spans if span.name == "llm_request"]
    assert len(spans) == 1
    assert spans[0].attributes["gen_ai.usage.input_tokens"] == 100
    assert spans[0].attributes["gen_ai.usage.cache_read.input_tokens"] == 80
    # both spellings: the registry one for the convention, and the unofficial one Langfuse
    # and Datadog key on. The realtime path emits both, so the two paths now agree.
    assert spans[0].attributes["gen_ai.usage.input_cached_tokens"] == 80
    assert json.loads(spans[0].attributes["gen_ai.input.messages"]) == [
        {"role": "user", "parts": [{"type": "text", "content": "hello"}]}
    ]
    assert json.loads(spans[0].attributes["gen_ai.output.messages"]) == [
        {
            "role": "assistant",
            "parts": [{"type": "text", "content": "hello"}],
            "finish_reason": "stop",
        }
    ]


@pytest.mark.parametrize(
    ("capture_at_start", "capture_during_run"),
    [
        (False, True),
        (True, False),
    ],
)
async def test_llm_stream_capture_requires_enablement_at_start_and_completion(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    capture_at_start: bool,
    capture_during_run: bool,
) -> None:
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="hello")
    gen_ai.set_capture_content(capture_at_start)
    try:
        monkeypatch.setattr(
            _CaptureToggleLLMStream, "capture_content_during_run", capture_during_run
        )
        stream = _CaptureToggleLLMStream(
            _UsageLLM(),
            chat_ctx=chat_ctx,
            tools=[],
            conn_options=DEFAULT_API_CONNECT_OPTIONS,
        )
        response = await stream.collect()
    finally:
        gen_ai.set_capture_content(True)

    assert response.text == "hello"
    spans = [span for span in span_exporter.get_finished_spans() if span.name == "llm_request"]
    assert len(spans) == 1
    assert (trace_types.ATTR_GEN_AI_INPUT_MESSAGES in spans[0].attributes) is capture_at_start
    assert (trace_types.ATTR_GEN_AI_OUTPUT_MESSAGES in spans[0].attributes) is (
        capture_at_start and capture_during_run
    )


async def test_llm_stream_skips_content_builders_when_capture_is_disabled(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_content_builders(monkeypatch)
    gen_ai.set_capture_content(False)
    try:
        content = _ResponseContentProbe("hello")
        monkeypatch.setattr(_UsageLLMStream, "_response_content", content)
        response = await _UsageLLM().chat(chat_ctx=llm.ChatContext.empty()).collect()
    finally:
        gen_ai.set_capture_content(True)

    assert not content.was_accumulated
    assert response.text == "hello"
    assert response.usage is not None
    assert response.usage.prompt_tokens == 100
    spans = [span for span in span_exporter.get_finished_spans() if span.name == "llm_request"]
    assert len(spans) == 1
    assert spans[0].attributes[trace_types.ATTR_GEN_AI_REQUEST_MODEL] == "test-model"
    assert spans[0].attributes[trace_types.ATTR_GEN_AI_USAGE_INPUT_TOKENS] == 100
    assert trace_types.ATTR_GEN_AI_INPUT_MESSAGES not in spans[0].attributes
    assert trace_types.ATTR_GEN_AI_OUTPUT_MESSAGES not in spans[0].attributes


async def test_llm_stream_skips_content_builders_for_nonrecording_span(
    nonrecording_tracer_provider: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_content_builders(monkeypatch)

    content = _ResponseContentProbe("hello")
    monkeypatch.setattr(_UsageLLMStream, "_response_content", content)
    response = await _UsageLLM().chat(chat_ctx=llm.ChatContext.empty()).collect()

    assert not content.was_accumulated
    assert response.text == "hello"
    assert response.usage is not None
    assert response.usage.prompt_tokens == 100


@pytest.mark.parametrize(
    "node_kind", ["sync", "coroutine", "stream_start", "stream", "provider", "close"]
)
@pytest.mark.parametrize("redacted", [False, True])
async def test_llm_node_records_exceptions(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    node_kind: str,
    redacted: bool,
) -> None:
    monkeypatch.setattr(telemetry_utils, "redaction_enabled", lambda *_: redacted)
    failure = RuntimeError("private failure details")
    closed = False

    def sync_node(
        chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> str:
        raise failure

    async def coroutine_node(
        chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> str:
        raise failure

    async def stream_node(
        chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> AsyncIterator[str]:
        nonlocal closed
        try:
            if node_kind == "stream":
                yield "partial response"
            raise failure
        finally:
            closed = True

    class FailingCloseStream:
        def __aiter__(self) -> AsyncIterator[str]:
            return self

        async def __anext__(self) -> str:
            raise StopAsyncIteration

        async def aclose(self) -> None:
            raise failure

    def close_node(
        chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> FailingCloseStream:
        return FailingCloseStream()

    async def fail_provider(stream: _UsageLLMStream) -> None:
        raise failure

    monkeypatch.setattr(_UsageLLMStream, "_run", fail_provider)
    async with _UsageLLM() as model:

        def provider_node(
            chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
        ) -> llm.LLMStream:
            return model.chat(chat_ctx=chat_ctx, tools=tools)

        nodes: dict[str, LLMNode] = {
            "sync": sync_node,
            "coroutine": coroutine_node,
            "stream_start": stream_node,
            "stream": stream_node,
            "provider": provider_node,
            "close": close_node,
        }
        task, _ = generation.perform_llm_inference(
            node=nodes[node_kind],
            chat_ctx=llm.ChatContext.empty(),
            tool_ctx=llm.ToolContext([]),
            model_settings=ModelSettings(),
        )
        with pytest.raises(RuntimeError) as raised:
            await task
        assert raised.value is failure

    if node_kind in ("stream_start", "stream"):
        assert closed
    [span] = [span for span in span_exporter.get_finished_spans() if span.name == "llm_node"]
    attrs = span.attributes or {}
    assert attrs[trace_types.ATTR_ERROR_TYPE] == "RuntimeError"
    assert span.status.status_code is StatusCode.ERROR
    [exception] = [event for event in span.events if event.name == "exception"]
    expected_message = telemetry_utils.REDACTED_EXCEPTION_MESSAGE if redacted else str(failure)
    assert span.status.description == expected_message
    assert exception.attributes[trace_types.ATTR_EXCEPTION_MESSAGE] == expected_message
    if redacted:
        assert str(failure) not in span.to_json()
    if node_kind in ("sync", "coroutine", "close", "provider"):
        assert trace_types.ATTR_GEN_AI_OPERATION_NAME not in attrs
    if node_kind == "provider":
        [attempt] = [
            span for span in span_exporter.get_finished_spans() if span.name == "llm_request_run"
        ]
        [event] = [event for event in attempt.events if event.name == "exception"]
        assert event.attributes[trace_types.ATTR_EXCEPTION_MESSAGE] == expected_message


@pytest.mark.parametrize("streaming", [False, True], ids=["coroutine", "stream"])
@pytest.mark.parametrize("redacted", [False, True])
async def test_llm_node_cancellation_does_not_record_an_exception(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
    redacted: bool,
) -> None:
    monkeypatch.setattr(telemetry_utils, "redaction_enabled", lambda *_: redacted)
    started = asyncio.Event()
    blocked = asyncio.Event()
    closed = False

    async def coroutine_node(
        chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> str:
        nonlocal closed
        started.set()
        try:
            await blocked.wait()
            return ""
        finally:
            closed = True

    async def stream_node(
        chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> AsyncIterator[str]:
        yield await coroutine_node(chat_ctx, tools, model_settings)

    task, _ = generation.perform_llm_inference(
        node=stream_node if streaming else coroutine_node,
        chat_ctx=llm.ChatContext.empty(),
        tool_ctx=llm.ToolContext([]),
        model_settings=ModelSettings(),
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed
    [span] = [span for span in span_exporter.get_finished_spans() if span.name == "llm_node"]
    assert span.status.status_code is StatusCode.UNSET
    assert not [event for event in span.events if event.name == "exception"]


@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
async def test_llm_node_preserves_model_identity(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    fails: bool,
) -> None:
    if fails:

        async def fail(stream: _UsageLLMStream) -> None:
            raise APIConnectionError("provider unavailable")

        monkeypatch.setattr(_UsageLLMStream, "_run", fail)

    async with _UsageLLM() as model:

        async def node(
            chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
        ) -> AsyncIterator[llm.ChatChunk]:
            with tracer.start_as_current_span("custom_llm_wrapper"):
                async with model.chat(
                    chat_ctx=chat_ctx, tools=tools, conn_options=APIConnectOptions(max_retry=0)
                ) as stream:
                    async for chunk in stream:
                        yield chunk

        task, _ = generation.perform_llm_inference(
            node=node,
            chat_ctx=llm.ChatContext.empty(),
            tool_ctx=llm.ToolContext([]),
            model_settings=ModelSettings(),
            model=model.model,
            provider=model.provider,
        )
        if fails:
            with pytest.raises(APIConnectionError):
                await task
        else:
            assert await task is True

    [span] = [span for span in span_exporter.get_finished_spans() if span.name == "llm_node"]
    assert span.attributes[trace_types.ATTR_GEN_AI_REQUEST_MODEL] == model.model
    assert span.attributes[trace_types.ATTR_GEN_AI_PROVIDER_NAME] == model.provider
    assert trace_types.ATTR_GEN_AI_OPERATION_NAME not in span.attributes
    assert trace_types.ATTR_GEN_AI_USAGE_INPUT_TOKENS not in span.attributes


async def test_llm_node_skips_payloads_for_nonrecording_span(
    nonrecording_tracer_provider: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_content_builders(monkeypatch)

    def unexpected_to_dict(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("chat context was serialized")

    monkeypatch.setattr(llm.ChatContext, "to_dict", unexpected_to_dict)

    task, data = generation.perform_llm_inference(
        node=_custom_llm_node,
        chat_ctx=llm.ChatContext.empty(),
        tool_ctx=llm.ToolContext([]),
        model_settings=ModelSettings(),
    )

    assert await task is True
    assert data.generated_text == "hello"


async def test_llm_node_preserves_noncontent_attributes_when_capture_is_disabled(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_content_builders(monkeypatch)
    gen_ai.set_capture_content(False)
    try:
        task, _ = generation.perform_llm_inference(
            node=_custom_llm_node,
            chat_ctx=llm.ChatContext.empty(),
            tool_ctx=llm.ToolContext([]),
            model_settings=ModelSettings(),
            model="unused-model",
            provider="unused-provider",
        )
        assert await task is True
    finally:
        gen_ai.set_capture_content(True)

    spans = [span for span in span_exporter.get_finished_spans() if span.name == "llm_node"]
    assert len(spans) == 1
    assert trace_types.ATTR_CHAT_CTX in spans[0].attributes
    assert spans[0].attributes[trace_types.ATTR_GEN_AI_OPERATION_NAME] == "chat"
    assert trace_types.ATTR_GEN_AI_INPUT_MESSAGES not in spans[0].attributes
    assert trace_types.ATTR_GEN_AI_OUTPUT_MESSAGES not in spans[0].attributes
    assert trace_types.ATTR_GEN_AI_REQUEST_MODEL not in spans[0].attributes
    assert trace_types.ATTR_GEN_AI_PROVIDER_NAME not in spans[0].attributes


@pytest.mark.parametrize("with_fallback", [False, True], ids=["direct", "fallback"])
async def test_llm_node_sets_attributes_on_llm_request_span(
    span_exporter: InMemorySpanExporter,
    with_fallback: bool,
) -> None:
    model: llm.LLM = _UsageLLM()
    if with_fallback:
        model = llm.FallbackAdapter([model])
    prompt_attributes: dict[str, AttributeValue] = {
        "langfuse.observation.prompt.name": "support-agent",
        "langfuse.observation.prompt.version": 3,
    }

    def make_node(annotate: bool) -> LLMNode:
        async def node(
            chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
        ) -> AsyncIterator[llm.ChatChunk]:
            if annotate:
                # repeated calls merge, the later value winning
                gen_ai.set_llm_request_attributes(
                    {"langfuse.observation.prompt.name": "draft-agent", "lk.test.extra": 1}
                )
                gen_ai.set_llm_request_attributes(prompt_attributes)
            async with model.chat(chat_ctx=chat_ctx, tools=tools) as stream:
                async for chunk in stream:
                    yield chunk

        return node

    async with model:
        # the second node sets nothing, and must not inherit the first node's attributes
        for annotate in (True, False):
            task, _ = generation.perform_llm_inference(
                node=make_node(annotate),
                chat_ctx=llm.ChatContext.empty(),
                tool_ctx=llm.ToolContext([]),
                model_settings=ModelSettings(),
            )
            assert await task is True

    spans = span_exporter.get_finished_spans()
    request_spans = [span for span in spans if span.name == "llm_request"]
    assert len(request_spans) == 2
    for key, value in prompt_attributes.items():
        assert request_spans[0].attributes[key] == value
    assert request_spans[0].attributes["lk.test.extra"] == 1
    # only the provider call: not llm_node, its attempt span, or a fallback adapter span
    annotated = [
        span for span in spans if any(key in (span.attributes or {}) for key in prompt_attributes)
    ]
    assert annotated == [request_spans[0]]


class _FlakyLLM(_UsageLLM):
    """Fails its first request, then succeeds (a fallback's recovery probe)."""

    def __init__(self) -> None:
        super().__init__()
        self.requests = 0

    @property
    def model(self) -> str:
        return "flaky-model"

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> llm.LLMStream:
        self.requests += 1
        return _FlakyLLMStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class _FlakyLLMStream(_UsageLLMStream):
    async def _run(self) -> None:
        assert isinstance(self._llm, _FlakyLLM)
        if self._llm.requests == 1:
            raise APIConnectionError("provider unavailable")
        await super()._run()


async def test_fallback_recovery_probe_does_not_inherit_llm_request_attributes(
    span_exporter: InMemorySpanExporter,
) -> None:
    primary = _FlakyLLM()
    adapter = llm.FallbackAdapter([primary, _UsageLLM()])
    prompt_attributes: dict[str, AttributeValue] = {"langfuse.observation.prompt.name": "agent"}

    async def node(
        chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> AsyncIterator[llm.ChatChunk]:
        gen_ai.set_llm_request_attributes(prompt_attributes)
        async with adapter.chat(chat_ctx=chat_ctx, tools=tools) as stream:
            async for chunk in stream:
                yield chunk

    async with adapter:
        task, _ = generation.perform_llm_inference(
            node=node,
            chat_ctx=llm.ChatContext.empty(),
            tool_ctx=llm.ToolContext([]),
            model_settings=ModelSettings(),
        )
        assert await task is True
        recovering_task = adapter._status[0].recovering_task
        assert recovering_task is not None
        await asyncio.wait_for(recovering_task, timeout=5)
    assert primary.requests == 2

    request_spans = [s for s in span_exporter.get_finished_spans() if s.name == "llm_request"]
    [probe] = [s for s in request_spans if s.attributes.get(trace_types.ATTR_FALLBACK_RECOVERY)]
    [failed, served] = [s for s in request_spans if s is not probe]
    assert failed.attributes[trace_types.ATTR_GEN_AI_REQUEST_MODEL] == "flaky-model"
    assert served.attributes[trace_types.ATTR_GEN_AI_REQUEST_MODEL] == "test-model"
    # the turn's own attempts carry them; the background probe is never served
    assert failed.attributes["langfuse.observation.prompt.name"] == "agent"
    assert served.attributes["langfuse.observation.prompt.name"] == "agent"
    assert "langfuse.observation.prompt.name" not in probe.attributes
    # only the attributes are dropped: the probe still nests beside the turn's attempts
    assert probe.parent is not None and probe.parent == served.parent


def test_video_content_is_reported_without_its_media() -> None:
    message = llm.ChatMessage(
        role="user",
        content=[llm.VideoContent(video=b"\x00video", mime_type="video/mp4"), "What happens?"],
    )

    assert gen_ai._message_parts(message) == [
        {"type": "blob", "modality": "video", "content": "", "mime_type": "video/mp4"},
        {"type": "text", "content": "What happens?"},
    ]
