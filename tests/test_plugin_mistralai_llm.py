from __future__ import annotations

import types
from collections.abc import Callable
from typing import Any

import httpx2 as httpx
import pytest
from mistralai.client.errors import (
    HTTPValidationError,
    HTTPValidationErrorData,
    SDKError,
)
from mistralai.client.models import TextChunk, ThinkChunk
from mistralai.client.types import UNSET

from livekit.agents import APIStatusError, llm
from livekit.agents.types import APIConnectOptions
from livekit.plugins.mistralai.llm import LLM

pytestmark = pytest.mark.plugin("mistralai")


def _chunk_event(
    *,
    chunk_id: str = "chunk_1",
    content: Any = UNSET,
    tool_calls: Any = UNSET,
    finish_reason: str | None = None,
    usage: Any = None,
) -> object:
    delta = types.SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = types.SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return types.SimpleNamespace(
        data=types.SimpleNamespace(id=chunk_id, choices=[choice], usage=usage)
    )


class _FakeEventStream:
    def __init__(self, events: Any) -> None:
        self._events = events

    async def __aenter__(self) -> _FakeEventStream:
        return self

    async def __aexit__(self, *_: object) -> None:
        if hasattr(self._events, "aclose"):
            await self._events.aclose()

    def __aiter__(self) -> Any:
        return self._events.__aiter__()


class _FakeChat:
    def __init__(self, handler: Callable[[int], object]) -> None:
        self._handler = handler
        self.calls = 0
        self.requests: list[dict[str, object]] = []

    async def stream_async(self, **kwargs: object) -> object:
        self.calls += 1
        self.requests.append(kwargs)
        result = self._handler(self.calls)
        if isinstance(result, BaseException):
            raise result
        return _FakeEventStream(result)


def _model(chat: _FakeChat | None = None, **kwargs: Any) -> LLM:
    client = types.SimpleNamespace(
        chat=chat or _FakeChat(lambda _: (_ for _ in ())),
    )
    return LLM(client=client, model="test-model", **kwargs)  # type: ignore[arg-type]


async def _no_events():
    return
    yield


async def _run(model: LLM, **chat_kwargs: Any) -> None:
    async with model.chat(chat_ctx=llm.ChatContext.empty(), **chat_kwargs) as stream:
        async for _ in stream:
            pass


def _sdk_error(status_code: int) -> SDKError:
    body = '{"message":"provider error"}'
    response = httpx.Response(
        status_code,
        headers={"content-type": "application/json", "x-request-id": "req_test"},
        content=body,
        request=httpx.Request("POST", "https://api.mistral.ai/v1/chat/completions"),
    )
    return SDKError("provider error", response, body)


def _validation_error() -> HTTPValidationError:
    body = '{"detail":[{"msg":"invalid request"}]}'
    response = httpx.Response(
        422,
        headers={"content-type": "application/json", "x-request-id": "req_validation"},
        content=body,
        request=httpx.Request("POST", "https://api.mistral.ai/v1/chat/completions"),
    )
    return HTTPValidationError(HTTPValidationErrorData(), response, body)


class TestLLMErrorHandling:
    @pytest.mark.asyncio
    async def test_client_error_is_not_retried(self) -> None:
        chat = _FakeChat(lambda _: _sdk_error(400))
        model = _model(chat=chat)
        errors: list[llm.LLMError] = []
        model.on("error", errors.append)

        try:
            with pytest.raises(APIStatusError) as excinfo:
                async with model.chat(
                    chat_ctx=llm.ChatContext.empty(),
                    conn_options=APIConnectOptions(max_retry=3, retry_interval=0.0, timeout=1.0),
                ) as stream:
                    async for _ in stream:
                        pass

            error = excinfo.value
            assert chat.calls == 1
            assert error.status_code == 400
            assert error.request_id == "req_test"
            assert error.body == '{"message":"provider error"}'
            assert error.retryable is False
            assert len(errors) == 1
            assert errors[0].error is error
            assert errors[0].recoverable is False
        finally:
            await model.aclose()

    @pytest.mark.asyncio
    async def test_validation_error_is_not_retried(self) -> None:
        chat = _FakeChat(lambda _: _validation_error())
        model = _model(chat=chat)

        try:
            with pytest.raises(APIStatusError) as excinfo:
                async with model.chat(
                    chat_ctx=llm.ChatContext.empty(),
                    conn_options=APIConnectOptions(max_retry=3, retry_interval=0.0, timeout=1.0),
                ) as stream:
                    async for _ in stream:
                        pass

            error = excinfo.value
            assert chat.calls == 1
            assert error.status_code == 422
            assert error.request_id == "req_validation"
            assert error.body == '{"detail":[{"msg":"invalid request"}]}'
            assert error.retryable is False
        finally:
            await model.aclose()

    @pytest.mark.asyncio
    async def test_status_error_after_output_is_not_retried(self) -> None:
        async def _events():
            yield _chunk_event(chunk_id="msg_1", content="partial")
            raise _sdk_error(500)

        chat = _FakeChat(lambda _: _events())
        model = _model(chat=chat)
        errors: list[llm.LLMError] = []
        model.on("error", errors.append)
        chunks: list[llm.ChatChunk] = []

        try:
            with pytest.raises(APIStatusError) as excinfo:
                async with model.chat(
                    chat_ctx=llm.ChatContext.empty(),
                    conn_options=APIConnectOptions(max_retry=3, retry_interval=0.0, timeout=1.0),
                ) as stream:
                    async for chunk in stream:
                        chunks.append(chunk)

            assert [chunk.delta.content for chunk in chunks if chunk.delta] == ["partial"]
            assert chat.calls == 1
            assert excinfo.value.status_code == 500
            assert excinfo.value.retryable is False
            assert len(errors) == 1
            assert errors[0].recoverable is False
        finally:
            await model.aclose()


class TestReasoningEffort:
    @pytest.mark.asyncio
    async def test_reasoning_effort_is_not_sent_by_default(self) -> None:
        chat = _FakeChat(lambda _: _no_events())
        model = _model(chat=chat)

        try:
            await _run(model)
            assert "reasoning_effort" not in chat.requests[0]
        finally:
            await model.aclose()

    @pytest.mark.asyncio
    async def test_reasoning_effort_is_sent(self) -> None:
        chat = _FakeChat(lambda _: _no_events())
        model = _model(chat=chat, reasoning_effort="none")

        try:
            await _run(model)
            assert chat.requests[0]["reasoning_effort"] == "none"
        finally:
            await model.aclose()

    @pytest.mark.asyncio
    async def test_update_options_changes_reasoning_effort(self) -> None:
        chat = _FakeChat(lambda _: _no_events())
        model = _model(chat=chat)

        try:
            model.update_options(reasoning_effort="none")
            await _run(model)
            model.update_options(reasoning_effort="high")
            await _run(model)
            assert [request["reasoning_effort"] for request in chat.requests] == ["none", "high"]
        finally:
            await model.aclose()

    @pytest.mark.asyncio
    async def test_reasoning_effort_is_sent_with_other_options(self) -> None:
        chat = _FakeChat(lambda _: _no_events())
        model = _model(chat=chat, temperature=0.2, reasoning_effort="high")

        try:
            await _run(model)
            assert chat.requests[0]["temperature"] == 0.2
            assert chat.requests[0]["reasoning_effort"] == "high"
        finally:
            await model.aclose()

    @pytest.mark.asyncio
    async def test_thinking_chunks_are_not_emitted(self) -> None:
        async def _events():
            yield _chunk_event(
                chunk_id="msg_1",
                content=[ThinkChunk(thinking=[TextChunk(text="let me think")])],
            )
            yield _chunk_event(chunk_id="msg_1", content="Hello")

        chat = _FakeChat(lambda _: _events())
        model = _model(chat=chat, reasoning_effort="high")
        chunks: list[llm.ChatChunk] = []

        try:
            async with model.chat(chat_ctx=llm.ChatContext.empty()) as stream:
                async for chunk in stream:
                    chunks.append(chunk)

            assert [chunk.delta.content for chunk in chunks if chunk.delta] == ["Hello"]
        finally:
            await model.aclose()

    @pytest.mark.asyncio
    async def test_extra_kwargs_take_precedence(self) -> None:
        chat = _FakeChat(lambda _: _no_events())
        model = _model(chat=chat, temperature=0.2, reasoning_effort="high")

        try:
            await _run(model, extra_kwargs={"reasoning_effort": "none", "max_tokens": 50})
            assert chat.requests[0]["reasoning_effort"] == "none"
            assert chat.requests[0]["max_tokens"] == 50
            assert chat.requests[0]["temperature"] == 0.2
        finally:
            await model.aclose()
