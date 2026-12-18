from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncGenerator
from typing import Any, Protocol, cast

import aiohttp
import httpx2 as httpx
import openai
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseErrorEvent,
    ResponseFailedEvent,
    ResponseFunctionToolCall,
    ResponseIncompleteEvent,
    ResponseInputParam,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseTextDeltaEvent,
    ToolParam,
)
from openai.types.responses.response_stream_event import ResponseStreamEvent
from openai.types.shared_params import ResponsesModel
from yarl import URL

from .. import llm, utils
from .._exceptions import APIConnectionError, APIError, APIStatusError, APITimeoutError
from ..inference.llm import drop_unsupported_params
from ..log import logger
from ..types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from .tool_context import Tool

_OPENAI_HOST = "api.openai.com"
OPENAI_RESPONSES_WS_URL = f"wss://{_OPENAI_HOST}/v1/responses"

# ws ping interval; keeps idle pooled sockets warm and lets aiohttp detect dead peers
_WS_HEARTBEAT = 30.0
# a hosted video read returns its frames as data URLs, past aiohttp's 4 MiB default; this is
# the API's own cap on inline media in a request
_WS_MAX_MSG_SIZE = 512 * 1024 * 1024
# max connections to try when a reused socket is stale, before the outer retry takes over
_WS_SEND_MAX_ATTEMPTS = 6


# models that read audio parts and the video_read tool in the Responses API; the gateway
# prefixes the provider
_AUDIO_VIDEO_INPUT_MODELS: frozenset[str] = frozenset({"gpt-6.3-astra"})


def _reads_audio_and_video(model: str) -> bool:
    # exact names, like the other per-model capabilities in the openai plugin's models.py
    return model.rsplit("/", 1)[-1] in _AUDIO_VIDEO_INPUT_MODELS


# the least silence a request with VideoRead waits for between Responses events, when
# stream_idle_timeout isn't set
_VIDEO_READ_IDLE_TIMEOUT = 120.0

# models already warned that they were sent a request without VideoRead
_warned_video_read: set[str] = set()
_warned_video_upload: set[str] = set()


def _without_video_read_choice(extra_kwargs: dict[str, Any], *, has_tools: bool) -> dict[str, Any]:
    """Drop video_read from the tool_choice of a request sent without the tool."""
    choice = extra_kwargs.get("tool_choice")
    if choice is None:
        return extra_kwargs
    if isinstance(choice, dict) and choice.get("type") == "allowed_tools":
        allowed = [t for t in choice.get("tools", []) if t.get("type") != "video_read"]
        choice = {**choice, "tools": allowed} if allowed else None
    elif isinstance(choice, dict) and choice.get("type") == "video_read":
        choice = None
    if choice is None or not has_tools:
        # a tool_choice naming no tool the request carries (e.g. "required") is rejected
        return {k: v for k, v in extra_kwargs.items() if k != "tool_choice"}
    return {**extra_kwargs, "tool_choice": choice}


# the input-item schema of each replayed video item, as (required, optional) fields; an
# output item can leave out a required one or carry extras the input rejects
_VIDEO_REPLAY_FIELDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "video_read_call": (
        (
            "id",
            "call_id",
            "type",
            "status",
            "execution",
            "start_seconds",
            "end_seconds",
            "modalities",
        ),
        ("compression", "file_id", "frames", "video_id"),
    ),
    "video_read_call_output": (
        ("call_id", "type", "status", "execution", "output"),
        ("id",),
    ),
    "video_metadata_call": (("id", "call_id", "type", "execution"), ("file_id", "video_id")),
    "video_metadata_call_output": (("call_id", "type", "output"), ("id", "execution")),
}


def _held_prefix_len(items: list[dict[str, Any]], held: list[dict[str, Any]]) -> int | None:
    """How many of ``items`` the server already holds as ``held``, or None if they differ.

    Video reads are left out of the comparison: the server holds them either way, and a
    caller that saved only the answer text (not the replay metadata in its ``extra``)
    would otherwise never chain a follow-up.
    """

    def _is_video(it: dict[str, Any]) -> bool:
        return it.get("type") in _VIDEO_REPLAY_FIELDS

    want = [it for it in held if not _is_video(it)]
    seen = 0
    for i, it in enumerate(items):
        if seen == len(want):
            return i
        if _is_video(it):
            continue
        if it != want[seen]:
            return None
        seen += 1
    return len(items) if seen == len(want) else None


def _replayable_video_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The video calls of a response that can be replayed as input items, with their results.

    A history resent in full (``store=False``, or after an interrupted reply) carries
    them ahead of the answer they produced. Only a completed call with its completed
    result can be replayed; one without the other is rejected.
    """

    def _media_complete(it: dict[str, Any]) -> bool:
        # output media may leave out a url or timestamp that replayed input requires
        if it["type"] != "video_read_call_output":
            return True
        media = it.get("output")
        if isinstance(media, str):
            return True  # a completed read can return a diagnostic instead of media
        if not isinstance(media, dict):
            return False
        audio = media.get("audio")
        return all(
            "image_url" in f and "timestamp_seconds" in f for f in media.get("frames") or []
        ) and (audio is None or ("audio_url" in audio and "start_seconds" in audio))

    done = {
        (it["type"], it.get("call_id"))
        for it in items
        if it["type"] in _VIDEO_REPLAY_FIELDS
        and it.get("status", "completed") == "completed"
        and all(k in it for k in _VIDEO_REPLAY_FIELDS[it["type"]][0])
        and _media_complete(it)
    }

    def _paired(it: dict[str, Any]) -> bool:
        call = it["type"].removesuffix("_output")
        return {(call, it.get("call_id")), (f"{call}_output", it.get("call_id"))} <= done

    return [
        {k: v for k, v in it.items() if k in {*required, *optional}}
        for it in items
        if _paired(it)
        for required, optional in [_VIDEO_REPLAY_FIELDS[it["type"]]]
    ]


def check_idle_timeout(timeout: float | None) -> float | None:
    if timeout is not None and not (math.isfinite(timeout) and timeout > 0):
        raise ValueError("stream_idle_timeout must be a finite number greater than 0")
    return timeout


class ResponsesWebsocket:
    def __init__(
        self,
        api_key: str | None,
        timeout: float | None,
        model: str,
        base_url: str | None = None,
        max_session_duration: float = 3600,
    ) -> None:
        self._api_key = api_key
        self._timeout = timeout or DEFAULT_API_CONNECT_OPTIONS.timeout
        url = URL(base_url if base_url else OPENAI_RESPONSES_WS_URL)
        if url.scheme in ("http", "https"):
            url = url.with_scheme("ws" if url.scheme == "http" else "wss")
        if url.host != _OPENAI_HOST:
            # OpenAI's native endpoint takes the model in the response.create
            # payload; gateways need it on the upgrade URL to route the
            # connection before the first frame.
            url = url.update_query(model=model)
        self._base_url = str(url)

        self._session: aiohttp.ClientSession | None = None

        self._pool = utils.ConnectionPool[aiohttp.ClientWebSocketResponse](
            connect_cb=self._create_ws,
            close_cb=self._close_ws,
            max_session_duration=max_session_duration,
            connect_timeout=self._timeout,
        )

    def _ensure_http_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = utils.http_context.http_session()
        return self._session

    async def _create_ws(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        try:
            return await asyncio.wait_for(
                self._ensure_http_session().ws_connect(
                    self._base_url,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    heartbeat=_WS_HEARTBEAT,
                    max_msg_size=_WS_MAX_MSG_SIZE,
                ),
                timeout,
            )
        except aiohttp.ClientError as e:
            raise APIConnectionError("failed to connect to OpenAI Responses WebSocket") from e
        except asyncio.TimeoutError as e:
            raise APIConnectionError("timed out connecting to OpenAI Responses WebSocket") from e

    async def _close_ws(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        await ws.close()

    async def aclose(self) -> None:
        await self._pool.aclose()

    async def generate_response(
        self,
        msg: dict,
        *,
        receive_timeout: float | None = None,
        connect_timeout: float | None = None,
    ) -> AsyncGenerator[dict, None]:
        def _default(o: object) -> object:
            if isinstance(o, openai.BaseModel):
                # exclude_none is load-bearing, not cosmetic. This hand-rolled WS
                # transport serializes request models itself instead of going
                # through the openai SDK (which omits unset fields). Without
                # exclude_none, every Optional field the model defaults to None
                # is emitted as an explicit `null` on the wire. The Responses API
                # rejects explicit nulls on fields that expect an enum: e.g. after
                # openai-python added `Reasoning.mode` (default None), a plain
                # `Reasoning(effort=...)` began serializing `"mode": null`, which
                # the API 400s with "Invalid type for 'reasoning.mode': expected
                # one of 'standard' or 'pro', but got null instead." Omitting None
                # mirrors the SDK's on-the-wire shape and is forward-compatible
                # with future Optional additions to these models.
                return o.model_dump(mode="json", exclude_none=True)
            raise TypeError(f"unexpected type {type(o)}")

        try:
            data = json.dumps(msg, default=_default)
        except TypeError as e:
            raise APIConnectionError(f"failed to serialize request: {e}") from e

        ws = await self._acquire_and_send(data, connect_timeout)
        completed = False
        loop = asyncio.get_running_loop()
        deadline = _next_deadline(loop, receive_timeout)
        try:
            while True:
                raw_msg = await _receive_before(loop, ws, deadline)
                if raw_msg.type == aiohttp.WSMsgType.ERROR:
                    exc = raw_msg.data
                    status_code = exc.status if isinstance(exc, aiohttp.ClientResponseError) else -1
                    raise APIStatusError(
                        str(exc), status_code=status_code, retryable=False
                    ) from exc
                if raw_msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    raise APIStatusError(
                        "OpenAI Responses WebSocket connection closed unexpectedly",
                        status_code=raw_msg.data or -1,
                        body=f"{raw_msg.data=} {raw_msg.extra=}",
                    )
                if raw_msg.type != aiohttp.WSMsgType.TEXT:
                    continue

                event = json.loads(raw_msg.data)
                yield event
                # restart once the consumer asks for more, so its own time doesn't count
                deadline = _next_deadline(loop, receive_timeout)
                if event["type"] in [
                    "response.completed",
                    "response.failed",
                    "response.incomplete",
                    "error",
                ]:
                    completed = True
                    return
        finally:
            # only a cleanly completed exchange is safe to reuse; discard on any error
            if completed:
                self._pool.put(ws)
            else:
                self._pool.remove(ws)

    async def _acquire_and_send(
        self, data: str, connect_timeout: float | None = None
    ) -> aiohttp.ClientWebSocketResponse:
        # a socket closed while idle surfaces only as a send failure on reuse
        last_exc: Exception | None = None
        for _ in range(_WS_SEND_MAX_ATTEMPTS):
            ws = await self._pool.get(
                timeout=self._timeout if connect_timeout is None else connect_timeout
            )
            reused = self._pool.last_connection_reused
            try:
                await ws.send_str(data)
                return ws
            except Exception as e:
                self._pool.remove(ws)  # discard the failed socket
                last_exc = e
                if not reused:
                    break  # a fresh connection failing to send is a real error, not staleness
            except BaseException:
                self._pool.remove(ws)  # cancellation: discard the socket, don't leak it
                raise
        raise APIConnectionError("failed to send request over WebSocket") from last_exc


def _next_deadline(loop: asyncio.AbstractEventLoop, timeout: float | None) -> float | None:
    return None if timeout is None else loop.time() + timeout


async def _receive_before(
    loop: asyncio.AbstractEventLoop,
    ws: aiohttp.ClientWebSocketResponse,
    deadline: float | None,
) -> aiohttp.WSMessage:
    # receive(timeout=...) restarts its timer on every frame, including the heartbeat
    # pongs it consumes internally, so it can't bound the silence between events
    if deadline is None:
        return await ws.receive()
    try:
        return await asyncio.wait_for(ws.receive(), max(deadline - loop.time(), 0))
    except asyncio.TimeoutError as e:
        raise APITimeoutError("timed out waiting for a Responses WebSocket event") from e


class _ResponsesOptions(Protocol):
    @property
    def use_websocket(self) -> bool: ...


class ResponsesLLMHost(Protocol):
    """State that ResponsesLLMStream reads from the LLM that created it."""

    _opts: _ResponsesOptions
    _ws: ResponsesWebsocket | None
    _provider_tool_type: type[llm.ProviderTool]
    _active_streams: int
    _parallel_generation: bool
    _prev_resp_id: str
    _prev_resp_items: list[dict[str, Any]] | None
    _stream_idle_timeout: float | None


class ResponsesLLMStream(llm.LLMStream):
    _llm: ResponsesLLMHost  # type: ignore[assignment]

    def __init__(
        self,
        llm: llm.LLM,
        *,
        model: str | ResponsesModel,
        strict_tool_schema: bool,
        client: openai.AsyncClient | None,
        chat_ctx: llm.ChatContext,
        tools: list[Tool],
        conn_options: APIConnectOptions,
        extra_kwargs: dict[str, Any],
        prev_resp: tuple[str, list[dict[str, Any]]] | None,
        prompt_cache_breakpoints: bool,
    ) -> None:
        super().__init__(llm, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._prompt_cache_breakpoints = prompt_cache_breakpoints
        self._model = model
        self._strict_tool_schema = strict_tool_schema
        self._response_id: str = ""
        self._response_completed: bool = False
        self._commentary_ids: set[str] = set()
        self._held_commentary: list[str] = []
        self._answer_started = False
        self._phase: str | None = None
        self._video_items: list[dict[str, Any]] = []
        self._reads_video = False
        self._text_sent = False
        self._prev_resp = prev_resp
        self._input_items: list[dict[str, Any]] = []

        self._client = client
        self._llm = cast(ResponsesLLMHost, llm)
        # bound at construction: a gateway transport routes by the model on its URL, so a
        # turn must keep the transport matching the model it sends, across retries
        self._ws = self._llm._ws
        self._extra_kwargs = drop_unsupported_params(model, extra_kwargs)

    def _idle_timeout(self) -> float:
        # only text frames reset this; transport pings and pongs don't
        if self._llm._stream_idle_timeout is not None:
            return self._llm._stream_idle_timeout
        if self._reads_video:
            # a read's frames arrive as one message of many megabytes, and response.completed
            # repeats them; the deadline only resets once a whole message is in
            return max(self._conn_options.timeout, _VIDEO_READ_IDLE_TIMEOUT)
        return self._conn_options.timeout

    async def _upload_videos(self) -> dict[str, str]:
        """The Files API id of each user video, uploading the ones not uploaded yet."""
        videos = {
            c.id: c
            for item in self._chat_ctx.items
            if item.type == "message" and item.role == "user"
            for c in item.content
            if isinstance(c, llm.VideoContent)
        }
        if not videos:
            return {}
        upload = getattr(self._llm, "_upload_video", None)
        if upload is None:
            # e.g. the inference gateway, which has no file store to upload to
            if type(self._llm).__name__ not in _warned_video_upload:
                _warned_video_upload.add(type(self._llm).__name__)
                logger.warning(
                    "this LLM can't upload videos; sending requests without them",
                    extra={"llm": type(self._llm).__name__},
                )
            return {}
        file_ids = await asyncio.gather(*(upload(video) for video in videos.values()))
        return dict(zip(videos, file_ids, strict=True))

    async def _run(self) -> None:
        if self._llm._active_streams > 0:
            self._llm._parallel_generation = True
        self._llm._active_streams += 1
        try:
            await self._run_impl()
        finally:
            self._llm._active_streams -= 1
            if self._llm._active_streams == 0 and self._llm._parallel_generation:
                self._llm._prev_resp_id = ""
                self._llm._prev_resp_items = None
                self._llm._parallel_generation = False

    async def _run_impl(self) -> None:
        self._response_completed = False
        self._commentary_ids = set()
        self._held_commentary = []
        self._answer_started = False
        self._phase = None
        self._video_items = []
        self._text_sent = False
        self._tool_ctx = llm.ToolContext(self.tools)
        tool_schemas = cast(
            list[ToolParam],
            self._tool_ctx.parse_function_tools(
                "openai.responses",
                strict=self._strict_tool_schema,
                provider_tool_type=self._llm._provider_tool_type,
            ),
        )
        extra_kwargs = self._extra_kwargs
        reads_media = _reads_audio_and_video(str(self._model))
        video_read = any(t.get("type") == "video_read" for t in tool_schemas)
        if video_read and not reads_media:
            # e.g. a FallbackAdapter backup handed the primary model's tools; once per model,
            # not every turn
            if str(self._model) not in _warned_video_read:
                _warned_video_read.add(str(self._model))
                logger.warning(
                    "model can't read video; sending requests without openai.tools.VideoRead",
                    extra={
                        "model": str(self._model),
                        "hint": "use gpt-6.3-astra for video, or remove VideoRead from its tools",
                    },
                )
            tool_schemas = [t for t in tool_schemas if t.get("type") != "video_read"]
            video_read = False
            extra_kwargs = _without_video_read_choice(extra_kwargs, has_tools=bool(tool_schemas))
        if video_read and any(t.get("type") == "function" for t in tool_schemas):
            # the hint goes in the message: APIError's str() shows only the message
            raise APIError(
                "openai.tools.VideoRead can't be combined with function tools; use an agent "
                "without function tools for video, or hand off to one",
                retryable=False,
            )
        self._reads_video = video_read
        chat_ctx, _ = self._chat_ctx.to_provider_format(
            format="openai.responses",
            prompt_cache_breakpoints=self._prompt_cache_breakpoints,
            audio_input=reads_media,
            # a video reference without the tool that reads it is rejected
            video_files=await self._upload_videos() if video_read else None,
        )
        # the phase of an assistant message is not compared: the agent merges a response's
        # messages into one, whose phase may differ from any single one the server holds
        self._input_items = [{k: v for k, v in it.items() if k != "phase"} for it in chat_ctx]
        if self._prev_resp is not None:
            prev_resp_id, prev_items = self._prev_resp
            # the server already holds these items, so send only what follows them;
            # any difference (e.g. an interrupted reply) resends everything
            if (held := _held_prefix_len(self._input_items, prev_items)) is not None:
                chat_ctx = chat_ctx[held:]
                extra_kwargs = {**extra_kwargs, "previous_response_id": prev_resp_id}

        if self._llm._opts.use_websocket is not False:
            retryable = True
            try:
                if self._ws is None:
                    raise RuntimeError("use_websocket is True but _ws is None")

                payload = {
                    "type": "response.create",
                    "model": self._model,
                    "input": chat_ctx,
                    "tools": tool_schemas,
                    **extra_kwargs,
                }
                async for raw_event in self._ws.generate_response(
                    payload,
                    receive_timeout=self._idle_timeout(),
                    connect_timeout=self._conn_options.timeout,
                ):
                    parsed_ev = self._parse_ws_event(raw_event)
                    chunk = self._process_event(parsed_ev)
                    if chunk is not None and chunk.has_response():
                        retryable = False

                if not self._response_completed:
                    raise APIConnectionError(retryable=True)
            except (APIConnectionError, APIStatusError, APITimeoutError) as e:
                if not retryable:
                    e.retryable = False  # text already reached the caller; a retry repeats it
                raise
            except Exception as e:
                raise APIConnectionError(retryable=retryable) from e

        else:
            self._oai_stream: openai.AsyncStream[ResponseStreamEvent] | None = None
            retryable = True
            try:
                self._oai_stream = stream = cast(
                    openai.AsyncStream[ResponseStreamEvent],
                    await self._client.responses.create(  # type: ignore
                        model=self._model,
                        tools=tool_schemas,
                        input=cast(str | ResponseInputParam | openai.Omit, chat_ctx),
                        stream=True,
                        timeout=httpx.Timeout(
                            self._conn_options.timeout, read=self._idle_timeout()
                        ),
                        **extra_kwargs,
                    ),
                )

                async with stream:
                    async for event in stream:
                        chunk = self._process_event(event)
                        if chunk is not None and chunk.has_response():
                            retryable = False

                if not self._response_completed:
                    # the body ended without response.completed/failed/incomplete
                    raise APIConnectionError(retryable=True)

            except openai.APITimeoutError:
                raise APITimeoutError(retryable=retryable)  # noqa: B904
            except openai.APIStatusError as e:
                raise APIStatusError(  # noqa: B904
                    e.message,
                    status_code=e.status_code,
                    request_id=e.request_id,
                    body=e.body,
                    retryable=retryable,
                )
            except (APIConnectionError, APIStatusError, APITimeoutError) as e:
                if not retryable:
                    e.retryable = False  # text already reached the caller; a retry repeats it
                raise
            except Exception as e:
                raise APIConnectionError(retryable=retryable) from e

    def _parse_ws_event(self, event: dict) -> ResponseStreamEvent | None:
        # Strip prompt_cache_retention from any response object before validation:
        # the OpenAI SDK Pydantic type doesn't match actual API values (e.g. "in_memory"
        # vs "in-memory"). We don't use this field so dropping it is safe.
        if (
            isinstance(event.get("response"), dict)
            and "prompt_cache_retention" in event["response"]
        ):
            event = {
                **event,
                "response": {
                    k: v for k, v in event["response"].items() if k != "prompt_cache_retention"
                },
            }

        event_type = event.get("type", "")
        if event_type == "error":
            # Top-level protocol error frames (e.g. a request-validation 400) do
            # NOT carry `sequence_number`, which ResponseErrorEvent marks required.
            # Validating them as-is raises a pydantic ValidationError that masks
            # the real API message ("... 1 validation error ... sequence_number
            # Field required ..."). Default the field so the genuine error
            # surfaces as a clean APIStatusError via _handle_error instead.
            merged = {"sequence_number": -1, **event.get("error", {}), **event}
            return ResponseErrorEvent.model_validate(merged)
        elif event_type == "response.created":
            return ResponseCreatedEvent.model_validate(event)
        elif event_type == "response.output_item.added":
            return ResponseOutputItemAddedEvent.model_validate(event)
        elif event_type == "response.output_item.done":
            return ResponseOutputItemDoneEvent.model_validate(event)
        elif event_type == "response.output_text.delta":
            return ResponseTextDeltaEvent.model_validate(event)
        elif event_type == "response.completed":
            return ResponseCompletedEvent.model_validate(event)
        elif event_type == "response.failed":
            return ResponseFailedEvent.model_validate(event)
        elif event_type == "response.incomplete":
            return ResponseIncompleteEvent.model_validate(event)
        return None

    def _process_event(self, event: ResponseStreamEvent | None) -> llm.ChatChunk | None:
        """Handle one stream event, returning the chunk it sent to the caller, if any."""
        if event is None:
            return None
        chunk = None
        if isinstance(event, ResponseErrorEvent):
            self._handle_error(event)
        if isinstance(event, ResponseCreatedEvent):
            self._handle_response_created(event)
        if (
            isinstance(event, ResponseOutputItemAddedEvent)
            and isinstance(event.item, ResponseOutputMessage)
            and event.item.phase == "commentary"
        ):
            self._commentary_ids.add(event.item.id)
        if isinstance(event, ResponseOutputItemDoneEvent):
            chunk = self._handle_output_items_done(event)
        if isinstance(event, ResponseTextDeltaEvent):
            chunk = self._handle_response_output_text_delta(event)
        if isinstance(event, ResponseCompletedEvent):
            chunk = self._handle_response_completed(event)
            if self._held_commentary:
                # no final answer text came, so the commentary is the reply; it is returned
                # with the usage so the caller sees text was sent and never retries it
                chunk = llm.ChatChunk(
                    id=self._response_id,
                    delta=llm.ChoiceDelta(content="".join(self._held_commentary), role="assistant"),
                    usage=chunk.usage if chunk else None,
                )
                self._held_commentary = []
        if isinstance(event, ResponseFailedEvent):
            self._handle_response_failed(event)
        if isinstance(event, ResponseIncompleteEvent):
            self._handle_response_incomplete(event)
        if chunk is not None and chunk.delta and chunk.delta.content and not self._text_sent:
            # the reads go on the reply with its first text: past it the stream neither retries
            # nor falls back, so they can't outlive the attempt that made them
            self._text_sent = True
            if self._video_items:
                chunk.delta.extra = {**(chunk.delta.extra or {}), **self._openai_extra()}
        if chunk is not None:
            self._event_ch.send_nowait(chunk)
        return chunk

    def _handle_error(self, event: ResponseErrorEvent) -> None:
        error_code = -1
        try:
            error_code = int(event.code) if event.code else -1
        except ValueError:
            pass
        raise APIStatusError(event.message, status_code=error_code, retryable=False)

    def _handle_response_failed(self, event: ResponseFailedEvent) -> None:
        err = event.response.error
        raise APIStatusError(
            err.message if err else "response.failed",
            status_code=-1,
            retryable=False,
        )

    def _handle_response_incomplete(self, event: ResponseIncompleteEvent) -> None:
        details = event.response.incomplete_details
        reason = details.reason if details else None
        raise APIStatusError(
            f"response incomplete: {reason or 'reason unavailable'}",
            status_code=-1,
            retryable=False,
        )

    def _handle_response_created(self, event: ResponseCreatedEvent) -> None:
        self._response_id = event.response.id

    def _handle_response_completed(self, event: ResponseCompletedEvent) -> llm.ChatChunk | None:
        for item in event.response.output:
            # Every item.type is a discriminator of openai's ResponseOutputItem union.
            # Of those, only these are produced/consumed by the agent itself; all other
            # members of the union are tools the Responses API runs server-side (e.g.
            # openai web_search, xAI web_search and x_search's custom_tool_call subcalls),
            # so anything not in this set is a provider-executed tool.
            if item.type not in ("message", "reasoning", "function_call", "function_call_output"):
                # a hosted video read carries its frames and audio as data URLs, megabytes a
                # turn. getattr: core's openai floor predates the video item classes
                result = (
                    {"call_id": getattr(item, "call_id", None)}
                    if item.type.startswith("video_")
                    else item.model_dump(exclude_none=True)
                )
                logger.info(
                    "provider tool executed",
                    extra={"tool_type": item.type, "lk.pii.result": result},
                )

        self._response_completed = True
        video_items = _replayable_video_items(
            [
                it.model_dump(exclude_none=True)
                for it in event.response.output
                if it.type.startswith("video_")
            ]
        )

        def _output_wire_items() -> list[dict[str, Any]]:
            # the output as the agent stores it: the spoken text as one assistant message,
            # then the function calls; reasoning and provider tools stay server-side
            output = event.response.output

            def _join(commentary: bool) -> str:
                return "".join(
                    part.text
                    for item in output
                    if isinstance(item, ResponseOutputMessage)
                    and (item.phase == "commentary") == commentary
                    for part in item.content
                    if part.type == "output_text"
                )

            text = _join(commentary=False) or _join(commentary=True)
            items: list[dict[str, Any]] = (
                [*video_items, {"role": "assistant", "content": text}] if text else []
            )
            items.extend(
                {
                    "call_id": item.call_id,
                    "type": "function_call",
                    "name": item.name,
                    "arguments": item.arguments,
                }
                for item in output
                if isinstance(item, ResponseFunctionToolCall)
            )
            return items

        self._llm._prev_resp_items = [*self._input_items, *_output_wire_items()]
        self._llm._prev_resp_id = self._response_id

        chunk = None
        if usage := event.response.usage:
            chunk = llm.ChatChunk(
                id=self._response_id,
                usage=llm.CompletionUsage(
                    completion_tokens=usage.output_tokens,
                    prompt_tokens=usage.input_tokens,
                    prompt_cached_tokens=usage.input_tokens_details.cached_tokens
                    if usage.input_tokens_details
                    and usage.input_tokens_details.cached_tokens is not None
                    else 0,
                    cache_creation_tokens=usage.input_tokens_details.cache_write_tokens
                    if usage.input_tokens_details
                    and usage.input_tokens_details.cache_write_tokens is not None
                    else 0,
                    reasoning_tokens=usage.output_tokens_details.reasoning_tokens
                    if usage.output_tokens_details
                    and usage.output_tokens_details.reasoning_tokens is not None
                    else 0,
                    total_tokens=usage.total_tokens,
                    service_tier=getattr(event.response, "service_tier", None),
                ),
            )
        return chunk

    def _handle_output_items_done(self, event: ResponseOutputItemDoneEvent) -> llm.ChatChunk | None:
        chunk = None
        if event.item.type == "function_call":
            # output_item.done also closes a call that was cut off (e.g. by
            # max_output_tokens), with truncated arguments. response.incomplete follows,
            # but a call sent here is already on its way to the tool executor.
            # Items without a status (some compatible providers) are sent as before.
            if event.item.status not in (None, "completed"):
                logger.debug(
                    "ignoring function call that did not complete",
                    extra={"function": event.item.name, "status": event.item.status},
                )
                return None
            chunk = llm.ChatChunk(
                id=self._response_id,
                delta=llm.ChoiceDelta(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        llm.FunctionToolCall(
                            arguments=event.item.arguments,
                            name=event.item.name,
                            call_id=event.item.call_id,
                        )
                    ],
                ),
            )
        elif isinstance(event.item, ResponseOutputMessage) and event.item.phase is not None:
            # Models like gpt-5.3-codex label assistant messages as intermediate
            # `commentary` or the `final_answer`
            self._phase = event.item.phase
            chunk = llm.ChatChunk(
                id=self._response_id,
                delta=llm.ChoiceDelta(role="assistant", content=None, extra=self._openai_extra()),
            )
        elif event.item.type.startswith("video_"):
            # stored on the assistant message, so a resent history replays the reads, even
            # after a reply interrupted before response.completed
            self._video_items.append(event.item.model_dump(exclude_none=True))
            if self._text_sent:
                chunk = llm.ChatChunk(
                    id=self._response_id,
                    delta=llm.ChoiceDelta(role="assistant", extra=self._openai_extra()),
                )
        return chunk

    def _openai_extra(self) -> dict[str, Any]:
        # extra merges shallowly, so every chunk carries all of extra["openai"]
        extra: dict[str, Any] = {}
        if self._phase is not None:
            extra["phase"] = self._phase
        if self._text_sent and (video_items := _replayable_video_items(self._video_items)):
            extra["video_items"] = video_items
        return {"openai": extra}

    def _handle_response_output_text_delta(
        self, event: ResponseTextDeltaEvent
    ) -> llm.ChatChunk | None:
        # a response can hold a `commentary` message and then a `final_answer`, often with
        # the same text, so commentary is held and spoken only if no final answer text comes
        if event.item_id in self._commentary_ids:
            if not self._answer_started:
                self._held_commentary.append(event.delta)
            return None
        if event.delta:
            self._answer_started = True
            self._held_commentary = []
        return llm.ChatChunk(
            id=self._response_id,
            delta=llm.ChoiceDelta(content=event.delta, role="assistant"),
        )
