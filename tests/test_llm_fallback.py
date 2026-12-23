from __future__ import annotations

import asyncio
import random
from collections import deque
from typing import Any

import pytest

from livekit.agents import APIConnectionError, APIError, APIStatusError, APITimeoutError
from livekit.agents.llm import (
    ChatChunk,
    ChatContext,
    ChoiceDelta,
    CompletionUsage,
    FallbackAdapter,
    FunctionToolCall,
    LLMError,
    LLMStream,
    Tool,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

from .fake_llm import FakeLLM, FakeLLMResponse

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


class _RetryLLM(FakeLLM):
    def __init__(
        self,
        chunk: ChatChunk | None,
        error: Exception | None,
        *,
        success_chunk: ChatChunk | None = None,
    ) -> None:
        super().__init__()
        self.chunk = chunk
        self.error = error
        self.success_chunk = success_chunk or chunk or _TEXT_CHUNK
        self.requests = 0
        self.attempts = 0

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        **kwargs: Any,
    ) -> LLMStream:
        self.requests += 1
        return _RetryLLMStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class _RetryLLMStream(LLMStream):
    async def _run(self) -> None:
        assert isinstance(self._llm, _RetryLLM)
        self._llm.attempts += 1
        if self._llm.attempts == 1:
            if self._llm.chunk is not None:
                self._event_ch.send_nowait(self._llm.chunk)
            if self._llm.error is not None:
                raise self._llm.error
        else:
            self._event_ch.send_nowait(self._llm.success_chunk)


async def _close_retry_adapter(adapter: FallbackAdapter) -> None:
    await asyncio.gather(
        *(status.recovering_task for status in adapter._status if status.recovering_task)
    )
    await adapter.aclose()


_TEXT_CHUNK = ChatChunk(id="text", delta=ChoiceDelta(content="The answer."))
_TOOL_CHUNK = ChatChunk(
    id="tool",
    delta=ChoiceDelta(
        tool_calls=[FunctionToolCall(call_id="call-1", name="transfer_call", arguments="{}")]
    ),
)


# Based on @dtran26's diagnosis and reproducer: livekit/agents-js#2477.
@pytest.mark.parametrize("chunk", [_TEXT_CHUNK, _TOOL_CHUNK], ids=["text", "tool"])
@pytest.mark.parametrize("with_fallback", [False, True], ids=["outer", "fallback"])
@pytest.mark.parametrize("error_kind", ["timeout", "status", "nonretryable", "unexpected"])
@pytest.mark.parametrize("child_retries", [0, 1])
@pytest.mark.parametrize("sticky", [False, True])
async def test_no_retry_after_output(
    chunk: ChatChunk, with_fallback: bool, error_kind: str, child_retries: int, sticky: bool
) -> None:
    error: Exception
    if error_kind == "status":
        error = APIStatusError("After output", status_code=503, request_id="request-1")
    elif error_kind == "unexpected":
        error = ValueError("After output")
    else:
        error = APITimeoutError("After output", retryable=error_kind != "nonretryable")
    primary = _RetryLLM(chunk, error)
    fallback = _RetryLLM(chunk, None)
    adapter = FallbackAdapter(
        [primary, fallback] if with_fallback else [primary],
        max_retry_per_llm=child_retries,
        sticky=sticky,
    )
    errors: list[LLMError] = []
    adapter.on("error", errors.append)
    chunks: list[ChatChunk] = []
    try:
        with pytest.raises(type(error)) as exc_info:
            async with adapter.chat(
                chat_ctx=ChatContext.empty(),
                conn_options=APIConnectOptions(max_retry=3, retry_interval=0),
            ) as stream:
                async for result in stream:
                    chunks.append(result)

        assert chunks == [chunk]
        assert primary.requests == primary.attempts == 1
        assert fallback.requests == 0
        assert exc_info.value is error
        assert len(errors) == 1
        assert errors[0].error is error
        assert not errors[0].recoverable
        if isinstance(error, APIError):
            assert not error.retryable
    finally:
        await _close_retry_adapter(adapter)


@pytest.mark.parametrize(
    "chunk",
    [
        None,
        ChatChunk(id="role", delta=ChoiceDelta(role="assistant")),
        ChatChunk(id="empty", delta=ChoiceDelta(content="")),
        ChatChunk(
            id="usage",
            usage=CompletionUsage(completion_tokens=0, prompt_tokens=1, total_tokens=1),
        ),
    ],
    ids=["no-output", "role", "empty-text", "usage"],
)
@pytest.mark.parametrize("retry_path", ["child", "fallback", "outer"])
async def test_retries_before_output(chunk: ChatChunk | None, retry_path: str) -> None:
    error = APITimeoutError("Before output")
    primary = _RetryLLM(chunk, error, success_chunk=_TEXT_CHUNK)
    fallback = _RetryLLM(_TEXT_CHUNK, None)
    adapter = FallbackAdapter(
        [primary, fallback] if retry_path == "fallback" else [primary],
        max_retry_per_llm=1 if retry_path == "child" else 0,
        retry_interval=0,
    )
    errors: list[LLMError] = []
    adapter.on("error", errors.append)
    try:
        async with adapter.chat(
            chat_ctx=ChatContext.empty(),
            conn_options=APIConnectOptions(
                max_retry=3 if retry_path == "outer" else 0, retry_interval=0
            ),
        ) as stream:
            chunks = [result async for result in stream]

        expected = ([chunk] if chunk is not None else []) + [_TEXT_CHUNK]
        assert chunks == expected
        assert error.retryable
        if retry_path == "child":
            assert primary.requests == 1
            assert primary.attempts == 2
        elif retry_path == "fallback":
            assert fallback.requests == 1
        else:
            assert primary.requests >= 2
        assert len(errors) == (1 if retry_path == "outer" else 0)
        assert all(event.recoverable for event in errors)
    finally:
        await _close_retry_adapter(adapter)


@pytest.mark.parametrize("chunk", [_TEXT_CHUNK, _TOOL_CHUNK], ids=["text", "tool"])
@pytest.mark.parametrize("with_fallback", [False, True], ids=["outer", "fallback"])
@pytest.mark.parametrize("child_retries", [0, 1])
async def test_retry_after_output_when_enabled(
    chunk: ChatChunk, with_fallback: bool, child_retries: int
) -> None:
    error = APITimeoutError("After output")
    primary = _RetryLLM(chunk, error)
    fallback = _RetryLLM(chunk, None)
    adapter = FallbackAdapter(
        [primary, fallback] if with_fallback else [primary],
        retry_on_chunk_sent=True,
        max_retry_per_llm=child_retries,
    )
    errors: list[LLMError] = []
    adapter.on("error", errors.append)
    try:
        async with adapter.chat(
            chat_ctx=ChatContext.empty(),
            conn_options=APIConnectOptions(max_retry=3, retry_interval=0),
        ) as stream:
            chunks = [result async for result in stream]

        assert chunks == [chunk, chunk]
        assert error.retryable
        assert len(errors) == (0 if with_fallback or child_retries else 1)
        assert all(event.recoverable for event in errors)
        if child_retries:
            assert primary.requests == 1
            assert primary.attempts == 2
            assert fallback.requests == 0
        elif with_fallback:
            assert fallback.requests == 1
        else:
            assert primary.requests >= 2
    finally:
        await _close_retry_adapter(adapter)


@pytest.mark.parametrize("chunk", [_TEXT_CHUNK, _TOOL_CHUNK], ids=["text", "tool"])
async def test_direct_provider_retries_after_output(chunk: ChatChunk) -> None:
    provider = _RetryLLM(chunk, APITimeoutError("After output"))
    try:
        async with provider.chat(
            chat_ctx=ChatContext.empty(), conn_options=APIConnectOptions(max_retry=1)
        ) as stream:
            chunks = [result async for result in stream]
        assert chunks == [chunk, chunk]
        assert provider.requests == 1
        assert provider.attempts == 2
    finally:
        await provider.aclose()


class PrewarmableLLM(FakeLLM):
    """FakeLLM that opts into prewarming by overriding ``_prewarm_impl``."""

    def __init__(self) -> None:
        super().__init__()
        self.prewarmed = asyncio.Event()

    async def _prewarm_impl(self) -> None:
        self.prewarmed.set()


class RecordingLLM(FakeLLM):
    """FakeLLM that records the event loop it was asked to prewarm on."""

    def __init__(self) -> None:
        super().__init__()
        self.prewarm_loop: asyncio.AbstractEventLoop | None = None

    def prewarm(self, *, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self.prewarm_loop = loop


async def test_prewarm_forwarded_to_primary_llm() -> None:
    primary = PrewarmableLLM()
    fallback = PrewarmableLLM()

    fallback_adapter = FallbackAdapter([primary, fallback])
    try:
        fallback_adapter.prewarm()

        await asyncio.wait_for(primary.prewarmed.wait(), timeout=5)
        assert not fallback.prewarmed.is_set(), (
            "expected only the primary LLM to be prewarmed, the fallbacks should stay cold"
        )
    finally:
        await fallback_adapter.aclose()
        await primary.aclose()
        await fallback.aclose()


class _NamedLLM(FakeLLM):
    """FakeLLM with a configurable model/provider so tests can tell instances apart."""

    def __init__(self, *, model: str, provider: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._model_name = model
        self._provider_name = provider

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return self._provider_name


class _ScriptedLLM(_NamedLLM):
    def __init__(self, model: str, responses: list[str | Exception | None]) -> None:
        super().__init__(model=model, provider=f"{model}-provider")
        self.responses = deque(responses)
        self.requests = 0
        self.finish: asyncio.Event | None = None
        self.keepalives = 0

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        **kwargs: Any,
    ) -> LLMStream:
        self.requests += 1
        response = self.responses.popleft() if self.responses else self.model
        return _ScriptedLLMStream(
            self,
            response=response,
            keepalives=self.keepalives,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
        )


class _ScriptedLLMStream(LLMStream):
    def __init__(
        self,
        llm: _ScriptedLLM,
        *,
        response: str | Exception | None,
        keepalives: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(llm, **kwargs)
        self._response = response
        self._keepalives = keepalives
        self._finish = llm.finish

    async def _run(self) -> None:
        if isinstance(self._response, Exception):
            raise self._response
        if self._response is not None:
            self._event_ch.send_nowait(
                ChatChunk(id=self._llm.model, delta=ChoiceDelta(content=self._response))
            )
        # a usage-only chunk per second stands in for a provider's SSE keep-alives
        for _ in range(self._keepalives):
            await asyncio.sleep(1)
            self._event_ch.send_nowait(
                ChatChunk(
                    id=self._llm.model,
                    usage=CompletionUsage(completion_tokens=0, prompt_tokens=1, total_tokens=1),
                )
            )
        if self._finish is not None:
            await self._finish.wait()


async def _wait_for_recovery(adapter: FallbackAdapter) -> None:
    await asyncio.wait_for(
        asyncio.gather(
            *(status.recovering_task for status in adapter._status if status.recovering_task)
        ),
        timeout=5,
    )


@pytest.mark.parametrize("sticky", [None, False, True], ids=["default", "priority", "sticky"])
async def test_recovered_primary_routing(sticky: bool | None) -> None:
    primary = _ScriptedLLM("primary", [APITimeoutError(), "recovery"])
    fallback = _ScriptedLLM("fallback", [])
    adapter = FallbackAdapter(
        [primary, fallback], **({"sticky": sticky} if sticky is not None else {})
    )
    try:
        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == "fallback"
        await _wait_for_recovery(adapter)
        assert adapter._status[0].available
        assert primary.requests == 2
        assert adapter.metrics_metadata == fallback.metrics_metadata

        expected = fallback if sticky else primary
        assert adapter.model == expected.model
        assert adapter.provider == expected.provider
        for _ in range(2):
            response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
            assert response.text == expected.model
        assert primary.requests == (2 if sticky else 4)
        assert fallback.requests == (3 if sticky else 1)
    finally:
        await _close_retry_adapter(adapter)


@pytest.mark.parametrize("primary_recovers", [False, True])
async def test_sticky_model_failure_uses_remaining_priority_order(primary_recovers: bool) -> None:
    primary = _ScriptedLLM(
        "primary",
        [APITimeoutError()] + ([] if primary_recovers else [APITimeoutError()] * 3),
    )
    fallback = _ScriptedLLM("fallback", ["fallback", APITimeoutError()])
    last = _ScriptedLLM("last", [])
    adapter = FallbackAdapter([primary, fallback, last], sticky=True)
    try:
        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == "fallback"
        await _wait_for_recovery(adapter)

        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        expected = primary if primary_recovers else last
        assert response.text == expected.model
        await _wait_for_recovery(adapter)
        assert fallback.requests == 3  # served, failed, recovered
        assert last.requests == (0 if primary_recovers else 1)
        assert adapter.model == expected.model
        assert adapter.provider == expected.provider
        assert adapter.metrics_metadata == expected.metrics_metadata

        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == expected.model
    finally:
        await _close_retry_adapter(adapter)


async def test_sticky_retries_from_primary_when_all_models_are_unavailable() -> None:
    primary = _ScriptedLLM("primary", [APITimeoutError()] * 5)
    fallback = _ScriptedLLM("fallback", ["fallback"] + [APITimeoutError()] * 5)
    adapter = FallbackAdapter([primary, fallback], sticky=True)
    try:
        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == "fallback"
        await _wait_for_recovery(adapter)

        with pytest.raises(APIConnectionError):
            await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        await _wait_for_recovery(adapter)
        assert all(not status.available for status in adapter._status)

        primary.responses.clear()
        fallback.responses.clear()
        fallback_requests = fallback.requests
        assert adapter.model == "primary"
        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == "primary"
        assert fallback.requests == fallback_requests
    finally:
        await _close_retry_adapter(adapter)


async def test_sticky_keeps_model_that_succeeds_after_all_models_failed() -> None:
    primary = _ScriptedLLM("primary", [APITimeoutError()] * 3 + ["recovery"])
    fallback = _ScriptedLLM("fallback", [APITimeoutError()] * 2)
    adapter = FallbackAdapter([primary, fallback], sticky=True, recovery_delay=0)
    try:
        with pytest.raises(APIConnectionError):
            await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        await _wait_for_recovery(adapter)
        assert all(not status.available for status in adapter._status)

        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == "fallback"
        await _wait_for_recovery(adapter)
        assert adapter._status[0].available

        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == "fallback"
        assert primary.requests == 4
    finally:
        await _close_retry_adapter(adapter)


@pytest.mark.parametrize("primary_recovers_first", [False, True])
async def test_sticky_success_overrides_concurrent_failed_attempt(
    primary_recovers_first: bool,
) -> None:
    primary = _ScriptedLLM(
        "primary", [APITimeoutError(), "recovery", APITimeoutError(), "recovery"]
    )
    fallback = _ScriptedLLM(
        "fallback", ["fallback", "fallback", APITimeoutError(), APITimeoutError()]
    )
    adapter = FallbackAdapter([primary, fallback], sticky=True)
    fallback_finish = asyncio.Event()
    primary_recovery_finish = asyncio.Event()
    try:
        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == "fallback"
        await _wait_for_recovery(adapter)

        fallback.finish = fallback_finish
        async with adapter.chat(chat_ctx=ChatContext.empty()) as stream:
            chunk = await asyncio.wait_for(anext(stream), timeout=5)
            assert chunk.delta is not None and chunk.delta.content == "fallback"
            fallback.finish = None
            primary.finish = primary_recovery_finish

            with pytest.raises(APIConnectionError):
                await adapter.chat(chat_ctx=ChatContext.empty()).collect()

            if primary_recovers_first:
                primary_recovery_finish.set()
                await _wait_for_recovery(adapter)

            fallback_finish.set()
            await stream.collect()

        primary_recovery_finish.set()
        await _wait_for_recovery(adapter)
        assert adapter.model == "fallback"
        assert adapter.provider == "fallback-provider"

        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == "fallback"
        assert primary.requests == 4
        assert fallback.requests == 5
    finally:
        fallback_finish.set()
        primary_recovery_finish.set()
        await _close_retry_adapter(adapter)


@pytest.mark.parametrize("older_finishes_first", [False, True])
async def test_sticky_older_success_preserves_newer_successful_failover(
    older_finishes_first: bool,
) -> None:
    primary = _ScriptedLLM("primary", [APITimeoutError(), "recovery", "primary"])
    fallback = _ScriptedLLM("fallback", ["fallback", "fallback", APITimeoutError(), "recovery"])
    adapter = FallbackAdapter([primary, fallback], sticky=True)
    fallback_finish = asyncio.Event()
    primary_finish = asyncio.Event()
    try:
        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == "fallback"
        await _wait_for_recovery(adapter)

        fallback.finish = fallback_finish
        async with adapter.chat(chat_ctx=ChatContext.empty()) as older_stream:
            chunk = await asyncio.wait_for(anext(older_stream), timeout=5)
            assert chunk.delta is not None and chunk.delta.content == "fallback"
            fallback.finish = None
            primary.finish = primary_finish

            async with adapter.chat(chat_ctx=ChatContext.empty()) as newer_stream:
                chunk = await asyncio.wait_for(anext(newer_stream), timeout=5)
                assert chunk.delta is not None and chunk.delta.content == "primary"
                await _wait_for_recovery(adapter)

                if older_finishes_first:
                    fallback_finish.set()
                    await older_stream.collect()

                primary_finish.set()
                await newer_stream.collect()

            if not older_finishes_first:
                fallback_finish.set()
                await older_stream.collect()

        assert adapter.model == "primary"
        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == "primary"
        assert primary.requests == fallback.requests == 4
    finally:
        fallback_finish.set()
        primary_finish.set()
        await _close_retry_adapter(adapter)


@pytest.mark.parametrize("newer_recovers", [False, True])
async def test_sticky_older_success_replaces_failed_newer_selection(newer_recovers: bool) -> None:
    primary = _ScriptedLLM("primary", [APITimeoutError()] * 3 + ["recovery"])
    middle = _ScriptedLLM("middle", ["middle", "middle"] + [APITimeoutError()] * 3)
    last = _ScriptedLLM(
        "last", ["last", APITimeoutError(), "recovery" if newer_recovers else APITimeoutError()]
    )
    adapter = FallbackAdapter([primary, middle, last], sticky=True, recovery_delay=0)
    finish = asyncio.Event()
    try:
        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == "middle"
        await _wait_for_recovery(adapter)

        middle.finish = finish
        async with adapter.chat(chat_ctx=ChatContext.empty()) as older_stream:
            chunk = await asyncio.wait_for(anext(older_stream), timeout=5)
            assert chunk.delta is not None and chunk.delta.content == "middle"
            middle.finish = None

            response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
            assert response.text == "last"
            await _wait_for_recovery(adapter)

            with pytest.raises(APIConnectionError):
                await adapter.chat(chat_ctx=ChatContext.empty()).collect()
            await _wait_for_recovery(adapter)
            assert [status.available for status in adapter._status] == [
                True,
                False,
                newer_recovers,
            ]

            finish.set()
            await older_stream.collect()

        assert adapter.model == "middle"
        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == "middle"
    finally:
        finish.set()
        await _close_retry_adapter(adapter)


@pytest.mark.parametrize("empty_response", [False, True])
async def test_sticky_model_survives_stream_close(empty_response: bool) -> None:
    primary = _ScriptedLLM("primary", [APITimeoutError()])
    fallback = _ScriptedLLM("fallback", [None] if empty_response else [])
    finish = asyncio.Event()
    if not empty_response:
        fallback.finish = finish
    adapter = FallbackAdapter([primary, fallback], sticky=True)
    try:
        async with adapter.chat(chat_ctx=ChatContext.empty()) as stream:
            if empty_response:
                assert [chunk async for chunk in stream] == []
            else:
                chunk = await asyncio.wait_for(anext(stream), timeout=5)
                assert chunk.delta is not None and chunk.delta.content == "fallback"
            await _wait_for_recovery(adapter)
        finish.set()

        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == "fallback"
        assert primary.requests == 2
        assert adapter.model == "fallback"
        assert adapter.provider == "fallback-provider"
    finally:
        finish.set()
        await _close_retry_adapter(adapter)


@pytest.mark.parametrize("first_token", [None, "primary"], ids=["stalled", "answered"])
async def test_first_token_timeout(first_token: str | None) -> None:
    """Keep-alives without output fail over; once output started, they no longer count."""
    primary = _ScriptedLLM("primary", [first_token])
    primary.keepalives = 5
    fallback = _ScriptedLLM("fallback", [])
    adapter = FallbackAdapter([primary, fallback], first_token_timeout=2.0)
    try:
        response = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert response.text == (first_token or "fallback")
    finally:
        await _close_retry_adapter(adapter)


class _FailingLLMStream(LLMStream):
    async def _run(self) -> None:
        raise APIConnectionError("failing llm")


class _FailingLLM(_NamedLLM):
    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        **kwargs: Any,
    ) -> LLMStream:
        return _FailingLLMStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


async def test_reports_active_instance_model_and_provider() -> None:
    primary = _FailingLLM(model="primary-model", provider="primary")
    fallback = _NamedLLM(
        model="fallback-model",
        provider="fallback",
        fake_responses=[
            FakeLLMResponse(input="hello", content="hi there", ttft=0.01, duration=0.02)
        ],
    )

    fallback_adapter = FallbackAdapter([primary, fallback])
    try:
        # before any traffic, the primary is reported
        assert fallback_adapter.metrics_metadata == {
            "model_name": "primary-model",
            "model_provider": "primary",
        }

        chat_ctx = ChatContext.empty()
        chat_ctx.add_message(role="user", content="hello")
        async with fallback_adapter.chat(chat_ctx=chat_ctx) as stream:
            async for _ in stream:
                pass

        # the fallback served the request, so metrics must be labeled with it
        assert fallback_adapter.metrics_metadata == {
            "model_name": "fallback-model",
            "model_provider": "fallback",
        }
        # model and provider follow the instance that serves next, so spans and metrics name
        # the model that answered rather than the adapter; the label stays the adapter's own
        assert fallback_adapter.model == "fallback-model"
        assert fallback_adapter.provider == "fallback"
        assert "FallbackAdapter" in fallback_adapter.label
        # once the primary recovers (its recovery task flips it back to available) the next
        # request goes to it first, so that is what model and provider report
        fallback_adapter._status[0].available = True
        assert fallback_adapter.model == "primary-model"
        assert fallback_adapter.provider == "primary"
    finally:
        await fallback_adapter.aclose()


async def test_prewarm_forwards_event_loop() -> None:
    primary = RecordingLLM()

    fallback_adapter = FallbackAdapter([primary])
    # a loop distinct from the running one, so the assertion fails if `loop` is dropped
    # and the wrapped LLM falls back to the running loop
    supplied_loop = asyncio.new_event_loop()
    try:
        fallback_adapter.prewarm(loop=supplied_loop)

        assert primary.prewarm_loop is supplied_loop, (
            "expected the provided event loop to be forwarded to the primary LLM"
        )
    finally:
        supplied_loop.close()
        await fallback_adapter.aclose()


def _loop_time() -> float:
    return asyncio.get_running_loop().time()


@pytest.mark.parametrize("option", ["recovery_delay", "max_recovery_delay"])
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_recovery_delays_must_be_finite_and_not_negative(option: str, value: float) -> None:
    kwargs: dict[str, Any] = {option: value}
    with pytest.raises(ValueError, match=option):
        FallbackAdapter([FakeLLM()], **kwargs)


@pytest.mark.parametrize(
    ("delay", "max_delay", "expected"),
    [
        (1.0, 30.0, [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]),
        (0.5, 4.0, [0.5, 1.0, 2.0, 4.0, 4.0]),
        (5.0, 2.0, [2.0, 2.0]),
        (0.0, 30.0, [0.0, 0.0]),
    ],
)
def test_recovery_backoff_progression_cap_and_overflow_safety(
    delay: float, max_delay: float, expected: list[float]
) -> None:
    adapter = FallbackAdapter([FakeLLM()], recovery_delay=delay, max_recovery_delay=max_delay)
    seen: list[float] = []
    window = 0.0
    for _ in expected:
        window = adapter._next_recovery_window(window)
        seen.append(window)
    assert seen == expected

    # Prolonged outage (> 1,024 failures) never overflows and remains saturated at cap.
    for _ in range(2_000):
        window = adapter._next_recovery_window(window)
    assert window == (0.0 if delay == 0.0 else max_delay)


def test_recovery_backoff_equal_jitter_bounds() -> None:
    adapter = FallbackAdapter([FakeLLM()], recovery_delay=1.0, max_recovery_delay=30.0)
    adapter._random = lambda: 0.0
    assert adapter._jittered(16.0) == 8.0
    adapter._random = lambda: 0.5
    assert adapter._jittered(16.0) == 12.0
    adapter._random = lambda: 1.0
    assert adapter._jittered(16.0) == 16.0

    adapter._random = random.random
    samples = [adapter._jittered(8.0) for _ in range(1_000)]
    assert all(4.0 <= sample < 8.0 for sample in samples)


async def test_recovery_backoff_exponential_progression_and_cap() -> None:
    primary = _ScriptedLLM("primary", [APITimeoutError()] * 10)
    fallback = _ScriptedLLM("fallback", [])
    adapter = FallbackAdapter(
        [primary, fallback],
        recovery_delay=1.0,
        max_recovery_delay=4.0,
    )
    adapter._random = lambda: 1.0
    status = adapter._status[0]
    try:
        # Turn 1: primary fails, fallback answers, immediate probe 1 fails -> window=1.0s.
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        await _wait_for_recovery(adapter)
        assert not status.available
        assert primary.requests == 2
        assert status.recovery_window == 1.0
        assert status.next_check_at == pytest.approx(_loop_time() + 1.0, abs=0.01)

        # Inside 1.0s window: turns skip recovery probes completely.
        await asyncio.sleep(0.5)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        assert primary.requests == 2

        # After 1.0s elapses: probe 2 runs and fails -> window doubles to 2.0s.
        await asyncio.sleep(0.6)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.requests == 3
        assert status.recovery_window == 2.0
        assert status.next_check_at == pytest.approx(_loop_time() + 2.0, abs=0.01)

        # Inside 2.0s window: still skipped.
        await asyncio.sleep(1.5)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        assert primary.requests == 3

        # After 2.0s elapses: probe 3 runs and fails -> window caps at 4.0s.
        await asyncio.sleep(0.6)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.requests == 4
        assert status.recovery_window == 4.0

        # After 4.0s elapses: probe 4 runs and fails -> remains capped at 4.0s.
        await asyncio.sleep(4.1)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.requests == 5
        assert status.recovery_window == 4.0

        # Time passing with no traffic starts no probes on its own.
        await asyncio.sleep(10.0)
        assert primary.requests == 5
    finally:
        await _close_retry_adapter(adapter)


async def test_recovery_backoff_resets_after_recovery() -> None:
    primary = _ScriptedLLM(
        "primary",
        [
            APITimeoutError(),  # turn 1 fails
            APITimeoutError(),  # probe 1 fails -> 1.0s
            APITimeoutError(),  # probe 2 fails -> 2.0s
            "recovered",  # probe 3 succeeds -> resets backoff
            APITimeoutError(),  # later failure
            "recovered-again",  # immediate probe succeeds (not blocked by old 2.0s window)
        ],
    )
    fallback = _ScriptedLLM("fallback", [])
    adapter = FallbackAdapter([primary, fallback], recovery_delay=1.0, max_recovery_delay=30.0)
    adapter._random = lambda: 1.0
    status = adapter._status[0]
    try:
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        await _wait_for_recovery(adapter)
        assert status.recovery_window == 1.0

        await asyncio.sleep(1.1)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        await _wait_for_recovery(adapter)
        assert status.recovery_window == 2.0

        await asyncio.sleep(2.1)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        await _wait_for_recovery(adapter)
        assert status.available
        assert (status.recovery_window, status.next_check_at) == (0.0, 0.0)
        assert primary.requests == 4

        # Subsequent failure probes immediately because backoff was reset.
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        await _wait_for_recovery(adapter)
        assert status.available
        assert primary.requests == 6
    finally:
        await _close_retry_adapter(adapter)


async def test_recovery_delay_zero_disables_exponential_backoff() -> None:
    primary = _ScriptedLLM(
        "primary",
        [APITimeoutError(), APITimeoutError(), APITimeoutError(), "recovered"],
    )
    fallback = _ScriptedLLM("fallback", [])
    adapter = FallbackAdapter([primary, fallback], recovery_delay=0)
    try:
        for expected_requests in (2, 3, 4):
            res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
            assert res.text == "fallback"
            await _wait_for_recovery(adapter)
            assert primary.requests == expected_requests
        assert adapter._status[0].available
    finally:
        await _close_retry_adapter(adapter)


@pytest.mark.parametrize("status_code", [429, 503])
async def test_recovery_honors_retry_after_on_initial_failure_and_probe(status_code: int) -> None:
    primary = _ScriptedLLM(
        "primary",
        [
            APIStatusError("rate limited", status_code=status_code, retry_after=5.0),
            APIStatusError("still busy", status_code=status_code, retry_after=10.0),
            "recovered",
        ],
    )
    fallback = _ScriptedLLM("fallback", [])
    adapter = FallbackAdapter([primary, fallback], recovery_delay=1.0, max_recovery_delay=4.0)
    adapter._random = lambda: 1.0
    status = adapter._status[0]
    try:
        # Turn 1 fails with Retry-After=5.0 -> initial probe is deferred (not run immediately).
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        assert not status.available
        assert primary.requests == 1

        # At +2.0s (past recovery_delay=1.0, before Retry-After=5.0): still skipped.
        await asyncio.sleep(2.0)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        assert primary.requests == 1

        # Past +5.0s: probe 1 runs and fails with Retry-After=10.0, overriding max_recovery_delay=4.0.
        await asyncio.sleep(3.1)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.requests == 2

        # At +6.0s (past max_recovery_delay=4.0, before Retry-After=10.0): still skipped.
        await asyncio.sleep(6.0)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        assert primary.requests == 2

        # Past +10.0s: probe 2 runs and recovers.
        await asyncio.sleep(4.1)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        await _wait_for_recovery(adapter)
        assert status.available
        assert (status.recovery_window, status.next_check_at) == (0.0, 0.0)
        assert primary.requests == 3
    finally:
        await _close_retry_adapter(adapter)


async def test_smaller_retry_after_does_not_shorten_backoff() -> None:
    primary = _ScriptedLLM(
        "primary",
        [
            APITimeoutError(),  # turn 1 fails
            APITimeoutError(),  # probe 1 fails -> 2.0s
            APIStatusError("busy", status_code=429, retry_after=1.0),  # probe 2 -> backoff is 4.0s
            "recovered",
        ],
    )
    fallback = _ScriptedLLM("fallback", [])
    adapter = FallbackAdapter([primary, fallback], recovery_delay=2.0, max_recovery_delay=10.0)
    adapter._random = lambda: 1.0
    try:
        await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        await _wait_for_recovery(adapter)
        assert primary.requests == 2

        await asyncio.sleep(2.1)
        await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        await _wait_for_recovery(adapter)
        assert primary.requests == 3

        # Retry-After=1.0 is shorter than the 4.0s backoff window -> must wait full 4.0s.
        await asyncio.sleep(2.0)
        await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert primary.requests == 3

        await asyncio.sleep(2.1)
        await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        await _wait_for_recovery(adapter)
        assert adapter._status[0].available
        assert primary.requests == 4
    finally:
        await _close_retry_adapter(adapter)


async def test_retry_after_honored_through_wrapped_retry_exhaustion() -> None:
    """When max_retry_per_llm > 0, LLMStream wraps exhausted errors in APIConnectionError from e."""
    rate_limited_1 = APIStatusError("rate limited", status_code=429, retry_after=8.0)
    rate_limited_2 = APIStatusError("still rate limited", status_code=429, retry_after=6.0)
    # _ScriptedLLM consumes one response per chat() call (internal retries re-run the same stream).
    primary = _ScriptedLLM("primary", [rate_limited_1, rate_limited_2, "recovered"])
    fallback = _ScriptedLLM("fallback", [])
    adapter = FallbackAdapter(
        [primary, fallback],
        max_retry_per_llm=1,
        retry_interval=0.0,
        recovery_delay=0.0,  # isolate Retry-After from exponential backoff
    )
    try:
        # Turn 1 tries primary twice (initial + 1 retry) -> wrapped APIConnectionError from 429.
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        assert primary.requests == 1

        # Inside the 8.0s Retry-After window: no recovery probe runs despite recovery_delay=0.
        await asyncio.sleep(4.0)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        assert primary.requests == 1

        # Past 8.0s: probe 1 runs (2 internal retries -> wrapped 429 with Retry-After=6.0).
        await asyncio.sleep(4.1)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        await _wait_for_recovery(adapter)
        assert not adapter._status[0].available
        assert primary.requests == 2

        # Inside probe 1's 6.0s Retry-After window: skipped.
        await asyncio.sleep(3.0)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        assert primary.requests == 2

        # Past 6.0s: probe 2 runs and recovers.
        await asyncio.sleep(3.1)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        await _wait_for_recovery(adapter)
        assert adapter._status[0].available
        assert primary.requests == 3
    finally:
        await _close_retry_adapter(adapter)


async def test_recovery_probe_is_non_blocking_and_per_provider_independent() -> None:
    slow_primary = _ScriptedLLM(
        "primary",
        [APIStatusError("429", status_code=429, retry_after=30.0), "primary-ok"],
    )
    secondary = _ScriptedLLM("secondary", [APITimeoutError(), "secondary-ok"])
    tertiary = _ScriptedLLM("tertiary", [])
    probe_gate = asyncio.Event()
    adapter = FallbackAdapter(
        [slow_primary, secondary, tertiary],
        recovery_delay=1.0,
        max_recovery_delay=30.0,
    )
    try:
        # Turn 1: primary fails with 30s Retry-After (deferred), secondary fails and launches
        # a background probe blocked on probe_gate; turn returns immediately from tertiary.
        secondary.finish = probe_gate
        t0 = _loop_time()
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "tertiary"
        assert _loop_time() - t0 < 0.1
        assert slow_primary.requests == 1
        assert secondary.requests == 2  # failed request + in-flight probe

        # While secondary's probe is still blocked, another turn still completes immediately
        # without launching a duplicate probe or waiting on secondary.
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "tertiary"
        assert slow_primary.requests == 1
        assert secondary.requests == 2

        # Unblock secondary's probe: secondary recovers independently of primary's 30s backoff.
        secondary.finish = None
        probe_gate.set()
        await _wait_for_recovery(adapter)
        assert not adapter._status[0].available
        assert adapter._status[1].available
    finally:
        probe_gate.set()
        await _close_retry_adapter(adapter)


async def test_all_unavailable_does_not_stall_during_backoff_and_resets_on_success() -> None:
    primary = _ScriptedLLM(
        "primary",
        [
            APIStatusError("429", status_code=429, retry_after=60.0),
            "recovered",
        ],
    )
    fallback = _ScriptedLLM(
        "fallback",
        [
            APIStatusError("503", status_code=503, retry_after=60.0),
            APITimeoutError(),
        ],
    )
    adapter = FallbackAdapter([primary, fallback], recovery_delay=60.0, max_recovery_delay=60.0)
    try:
        with pytest.raises(APIConnectionError):
            await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert all(not status.available for status in adapter._status)
        assert adapter._status[0].next_check_at > _loop_time()

        # Even inside the 60s Retry-After/backoff window, all-down still tries providers.
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "recovered"
        assert adapter._status[0].available
        assert (adapter._status[0].recovery_window, adapter._status[0].next_check_at) == (0.0, 0.0)
    finally:
        await _close_retry_adapter(adapter)


async def test_all_unavailable_priority_fallback_restores_availability_without_probe() -> None:
    primary = _ScriptedLLM(
        "primary",
        [
            APIStatusError("503", status_code=503, retry_after=30.0),
            APIStatusError("503", status_code=503, retry_after=30.0),
            "primary-probe-ok",
            "primary-serving",
        ],
    )
    fallback = _ScriptedLLM(
        "fallback",
        [
            APIStatusError("503", status_code=503, retry_after=30.0),
            "fallback-1",
            "fallback-2",
            "fallback-3",
        ],
    )
    adapter = FallbackAdapter([primary, fallback], recovery_delay=1.0, max_recovery_delay=30.0)
    events: list[tuple[str, bool]] = []
    adapter.on("llm_availability_changed", lambda ev: events.append((ev.llm.model, ev.available)))
    try:
        # Turn 1: both fail with 30s Retry-After, so no recovery probes start.
        with pytest.raises(APIConnectionError):
            await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert all(not status.available for status in adapter._status)
        assert all(status.recovering_task is None for status in adapter._status)

        # Turn 2: all-down tries primary (still fails), then fallback succeeds and becomes available.
        await asyncio.sleep(5.0)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback-1"
        assert not adapter._status[0].available
        assert adapter._status[1].available
        assert (adapter._status[1].recovery_window, adapter._status[1].next_check_at) == (0.0, 0.0)
        assert ("fallback", True) in events
        primary_requests_after_turn_2 = primary.requests

        # Turn 3 (still inside primary's 30s cooldown): routes directly to healthy fallback
        # without attempting the failing primary.
        await asyncio.sleep(5.0)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback-2"
        assert primary.requests == primary_requests_after_turn_2

        # Turn 4 (after primary's 30s Retry-After expires): fallback answers and primary is probed.
        await asyncio.sleep(26.0)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback-3"
        await _wait_for_recovery(adapter)
        assert adapter._status[0].available

        # Priority mode switches back to primary once it recovers.
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "primary-serving"
    finally:
        await _close_retry_adapter(adapter)


async def test_all_unavailable_success_restores_availability_and_guards_stale_probe() -> None:
    primary = _ScriptedLLM(
        "primary",
        [
            APITimeoutError(),
            "stale-probe-ok",
            "all-down-ok",
            APIStatusError("429", status_code=429, retry_after=30.0),
        ],
    )
    fallback = _ScriptedLLM("fallback", [APITimeoutError(), APITimeoutError()])
    probe_gate = asyncio.Event()
    adapter = FallbackAdapter([primary, fallback], recovery_delay=1.0, max_recovery_delay=30.0)
    try:
        # Turn 1: primary fails and launches a background probe held on probe_gate;
        # fallback also fails so all LLMs are unavailable.
        primary.finish = probe_gate
        with pytest.raises(APIConnectionError):
            await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        primary.finish = None
        probe_task = adapter._status[0].recovering_task
        assert probe_task is not None and not probe_task.done()

        # Turn 2: all-down request succeeds on primary -> immediately restores availability
        # and advances recovery_generation.
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "all-down-ok"
        assert adapter._status[0].available

        # Turn 3: primary fails again in a new outage while Turn 1's probe is still in flight.
        with pytest.raises(APIConnectionError):
            await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert not adapter._status[0].available

        # Unblocking Turn 1's stale probe must NOT override Turn 3's newer outage.
        probe_gate.set()
        await _wait_for_recovery(adapter)
        assert not adapter._status[0].available
    finally:
        probe_gate.set()
        await _close_retry_adapter(adapter)


async def test_sticky_probes_deferred_primary_after_cooldown_and_recovers_on_failover() -> None:
    primary = _ScriptedLLM(
        "primary",
        [
            APIStatusError("429", status_code=429, retry_after=5.0),
            "primary-probe-ok",
            "primary-answered",
        ],
    )
    fallback = _ScriptedLLM(
        "fallback",
        ["fallback-1", "fallback-2", "fallback-3", APITimeoutError()],
    )
    adapter = FallbackAdapter([primary, fallback], sticky=True, recovery_delay=1.0)
    try:
        # Turn 1: primary fails with Retry-After=5s (probe deferred), fallback answers.
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback-1"
        assert not adapter._status[0].available
        assert primary.requests == 1

        # Turn 2 (inside 5s cooldown): sticky fallback answers; primary stays unprobed.
        await asyncio.sleep(2.0)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback-2"
        assert primary.requests == 1

        # Turn 3 (past 5s cooldown): sticky fallback still serves the turn, while a background
        # recovery probe checks the unvisited primary and restores it.
        await asyncio.sleep(4.0)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback-3"
        await _wait_for_recovery(adapter)
        assert adapter._status[0].available
        assert primary.requests == 2
        assert adapter.model == "fallback"

        # Turn 4: sticky fallback times out -> fails over to the recovered primary instead of
        # failing the turn.
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "primary-answered"
        assert primary.requests == 3
    finally:
        await _close_retry_adapter(adapter)


class _AttemptScriptedLLM(_NamedLLM):
    """Pops one response per LLMStream._run attempt (including internal retries)."""

    def __init__(self, model: str, responses: list[str | Exception]) -> None:
        super().__init__(model=model, provider=f"{model}-provider")
        self.responses = deque(responses)
        self.attempts = 0

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        **kwargs: Any,
    ) -> LLMStream:
        return _AttemptScriptedLLMStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class _AttemptScriptedLLMStream(LLMStream):
    async def _run(self) -> None:
        assert isinstance(self._llm, _AttemptScriptedLLM)
        self._llm.attempts += 1
        response = self._llm.responses.popleft() if self._llm.responses else self._llm.model
        if isinstance(response, Exception):
            raise response
        self._event_ch.send_nowait(
            ChatChunk(id=self._llm.model, delta=ChoiceDelta(content=response))
        )


async def test_recovery_probe_ignores_max_retry_per_llm_and_preserves_retry_after() -> None:
    primary = _AttemptScriptedLLM(
        "primary",
        [
            APITimeoutError(),  # Turn 1 attempt 1
            APITimeoutError(),  # Turn 1 attempt 2 (internal retry)
            APIStatusError("429", status_code=429, retry_after=30.0),  # Probe 1 attempt 1
            APITimeoutError(),  # Would mask Retry-After if Probe 1 retried internally
            "recovered",
        ],
    )
    fallback = _ScriptedLLM("fallback", [])
    adapter = FallbackAdapter(
        [primary, fallback],
        max_retry_per_llm=1,
        retry_interval=0.1,
        recovery_delay=1.0,
        max_recovery_delay=4.0,
    )
    try:
        # Turn 1 exhausts internal retries (2 attempts), fails over, and launches Probe 1.
        # Probe 1 must make only 1 attempt and honor Retry-After=30s immediately.
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        await _wait_for_recovery(adapter)
        assert not adapter._status[0].available
        assert primary.attempts == 3

        # Well past local backoff (1s) and retry_interval (0.1s), still inside 30s cooldown:
        # no retry or probe may hit primary.
        await asyncio.sleep(20.0)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        assert primary.attempts == 3

        # Past the 30s Retry-After: next probe runs (consuming the remaining timeout), then
        # after local backoff recovers.
        await asyncio.sleep(11.0)
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.attempts == 4
    finally:
        await _close_retry_adapter(adapter)


async def test_aclose_cancels_in_flight_recovery_probe_and_blocks_new_ones() -> None:
    primary = _ScriptedLLM("primary", [APITimeoutError(), "recovered"])
    fallback = _ScriptedLLM("fallback", [])
    hold = asyncio.Event()
    adapter = FallbackAdapter([primary, fallback], recovery_delay=0.0)
    try:
        primary.finish = hold
        res = await adapter.chat(chat_ctx=ChatContext.empty()).collect()
        assert res.text == "fallback"
        task = adapter._status[0].recovering_task
        assert task is not None and not task.done()

        await adapter.aclose()
        assert task.done()
        assert not adapter._status[0].available

        # Calling _try_recovery after aclose does not schedule a new probe.
        stream = adapter.chat(chat_ctx=ChatContext.empty())
        stream._try_recovery(primary)  # type: ignore[attr-defined]
        assert adapter._status[0].recovering_task is task
        await stream.aclose()
    finally:
        hold.set()
        await adapter.aclose()
