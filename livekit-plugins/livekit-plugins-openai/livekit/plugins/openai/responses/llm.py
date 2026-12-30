from __future__ import annotations

import asyncio
import mimetypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx2 as httpx
from yarl import URL

import openai
from livekit.agents import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    llm,
)
from livekit.agents.inference.llm import (
    PromptCacheOptions,
    supports_prompt_cache_breakpoints,
)
from livekit.agents.llm import ToolChoice
from livekit.agents.llm._responses_engine import (
    _OPENAI_HOST,
    _WS_HEARTBEAT,  # noqa: F401
    OPENAI_RESPONSES_WS_URL,  # noqa: F401
    ResponsesLLMStream as LLMStream,
    ResponsesWebsocket as _ResponsesWebsocket,
    check_idle_timeout as _check_idle_timeout,
)
from livekit.agents.llm.chat_context import ChatContext
from livekit.agents.llm.tool_context import (
    Tool,
)
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given
from openai.types import Reasoning
from openai.types.responses import (
    response_create_params,
)
from openai.types.shared_params import ResponsesModel

from ..log import logger
from ..models import (
    _REASONING_EFFORT_LOW_MODELS,
    _REASONING_EFFORT_NONE_MODELS,
    _supports_reasoning_effort,
)
from ..tools import OpenAITool

ServiceTier = Literal["auto", "default", "flex", "scale", "priority", "ultrafast"]
Verbosity = Literal["low", "medium", "high"]


@dataclass
class _LLMOptions:
    model: str | ResponsesModel
    user: NotGivenOr[str]
    temperature: NotGivenOr[float]
    parallel_tool_calls: NotGivenOr[bool]
    tool_choice: NotGivenOr[ToolChoice | Literal["auto", "required", "none"]]
    store: NotGivenOr[bool]
    reasoning: NotGivenOr[Reasoning]
    metadata: NotGivenOr[dict[str, str]]
    service_tier: NotGivenOr[ServiceTier]
    verbosity: NotGivenOr[Verbosity]
    max_output_tokens: NotGivenOr[int]
    use_websocket: bool
    prompt_cache_options: NotGivenOr[PromptCacheOptions]
    prompt_cache_breakpoints: bool | Literal["auto"]


class LLM(llm.LLM):
    # the plugin's ProviderTool subclass; subclasses (e.g. xAI) override this so server-side
    # provider tools are recognized when serializing the request. See to_responses_fnc_ctx.
    _provider_tool_type: type[llm.ProviderTool] = OpenAITool

    def __init__(
        self,
        *,
        model: str | ResponsesModel = "gpt-6-luna",
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        client: openai.AsyncClient | None = None,
        use_websocket: bool = True,
        user: NotGivenOr[str] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        reasoning: NotGivenOr[Reasoning] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice | Literal["auto", "required", "none"]] = NOT_GIVEN,
        store: NotGivenOr[bool] = NOT_GIVEN,
        metadata: NotGivenOr[dict[str, str]] = NOT_GIVEN,
        service_tier: NotGivenOr[ServiceTier] = NOT_GIVEN,
        verbosity: NotGivenOr[Verbosity] = NOT_GIVEN,
        max_output_tokens: NotGivenOr[int] = NOT_GIVEN,
        timeout: httpx.Timeout | None = None,
        prompt_cache_options: NotGivenOr[PromptCacheOptions] = NOT_GIVEN,
        prompt_cache_breakpoints: bool | Literal["auto"] = "auto",
        stream_idle_timeout: float | None = None,
    ) -> None:
        """
        Create a new instance of OpenAI Responses LLM.

        ``api_key`` must be set to your OpenAI API key, either using the argument or by setting the
        ``OPENAI_API_KEY`` environmental variable.

        ``prompt_cache_breakpoints`` sends each :class:`livekit.agents.llm.CacheBreakpoint` in the
        chat context as an OpenAI ``prompt_cache_breakpoint``. ``"auto"`` sends them only against
        api.openai.com and only for GPT-5.6 and later. ``True`` sends them anyway, for a custom host
        that accepts the field; ``False`` never sends them. Models before GPT-5.6 reject the field
        with HTTP 400, so ``True`` cannot add support to them.

        ``prompt_cache_options`` is forwarded as given on every request; it is not gated like the
        breakpoints, and models before GPT-5.6 reject it the same way.

        ``stream_idle_timeout`` bounds the silence between Responses events once a request is
        sent, over both WebSocket and HTTP; WebSocket pings don't count as events. ``None`` uses
        ``conn_options.timeout``; raise it for models that reason or run hosted tools for long
        stretches without emitting events.
        """
        super().__init__()

        if not is_given(reasoning) and _supports_reasoning_effort(model):
            if model in _REASONING_EFFORT_NONE_MODELS:
                reasoning = Reasoning(effort="none")
            elif model in _REASONING_EFFORT_LOW_MODELS:
                reasoning = Reasoning(effort="low")
            else:
                reasoning = Reasoning(effort="minimal")

        if client is not None and use_websocket:
            logger.warning("use_websocket is ignored when a custom client is provided, disabling")
            use_websocket = False

        self._opts = _LLMOptions(
            model=model,
            user=user,
            temperature=temperature,
            parallel_tool_calls=parallel_tool_calls,
            tool_choice=tool_choice,
            store=store,
            metadata=metadata,
            reasoning=reasoning,
            service_tier=service_tier,
            verbosity=verbosity,
            max_output_tokens=max_output_tokens,
            use_websocket=use_websocket,
            prompt_cache_options=prompt_cache_options,
            prompt_cache_breakpoints=prompt_cache_breakpoints,
        )
        self._client = client
        self._owns_client = client is None
        self._ws: _ResponsesWebsocket | None = None
        # videos uploaded to the Files API, by VideoContent id; deleted on aclose
        self._video_uploads: dict[str, asyncio.Task[str]] = {}
        self._files_client: openai.AsyncClient | None = None
        self._api_key: str | None = api_key if is_given(api_key) else None
        self._stream_idle_timeout = _check_idle_timeout(stream_idle_timeout)

        self._active_streams: int = 0
        self._parallel_generation: bool = False
        self._prev_resp_id = ""
        # the input and output the server holds under _prev_resp_id, as wire items
        self._prev_resp_items: list[dict[str, Any]] | None = None

        if use_websocket:
            resolved_api_key = api_key if is_given(api_key) else os.environ.get("OPENAI_API_KEY")
            if not resolved_api_key:
                raise ValueError(
                    "OpenAI API key is required, either as argument or set"
                    " OPENAI_API_KEY environment variable"
                )
            self._api_key = resolved_api_key
            self._ws = _ResponsesWebsocket(
                api_key=resolved_api_key,
                timeout=timeout.connect if timeout is not None else None,
                model=str(model),
                base_url=base_url if is_given(base_url) else None,
            )

        else:
            self._client = client or openai.AsyncClient(
                api_key=api_key if is_given(api_key) else None,
                base_url=base_url if is_given(base_url) else None,
                max_retries=0,
                http_client=httpx.AsyncClient(
                    timeout=timeout
                    if timeout
                    else httpx.Timeout(connect=15.0, read=5.0, write=5.0, pool=5.0),
                    follow_redirects=True,
                    limits=httpx.Limits(
                        max_connections=50,
                        max_keepalive_connections=50,
                        keepalive_expiry=120,
                    ),
                ),
            )

    async def _prewarm_impl(self) -> None:
        if self._ws is not None:
            self._ws._pool.prewarm()
        elif self._client is not None:
            await self._client.models.list()

    async def aclose(self) -> None:
        await super().aclose()
        await self._delete_uploaded_videos()
        if self._ws:
            await self._ws.aclose()
        if self._owns_client and self._client:
            await self._client.close()
        if self._files_client is not None:
            await self._files_client.close()

    async def _upload_video(self, video: llm.VideoContent) -> str:
        """The Files API id of a video, uploading it the first time it is sent."""
        task = self._video_uploads.get(video.id)
        if task is None or (task.done() and (task.cancelled() or task.exception() is not None)):
            task = asyncio.create_task(self._create_video_file(video))
            self._video_uploads[video.id] = task
        # shared by every stream sending this video; one stream's cancellation mustn't end it
        return await asyncio.shield(task)

    async def _create_video_file(self, video: llm.VideoContent) -> str:
        if isinstance(video.video, bytes):
            data = video.video
            mime_type = video.mime_type or "video/mp4"
            name = "video" + (mimetypes.guess_extension(mime_type) or ".mp4")
        else:
            path = Path(video.video)
            try:
                data = await asyncio.to_thread(path.read_bytes)
            except OSError as e:
                raise APIError(f"can't read video file {path}: {e}", retryable=False) from e
            name = path.name
            mime_type = video.mime_type or mimetypes.guess_type(name)[0] or "video/mp4"
        try:
            uploaded = await self._get_files_client().files.create(
                file=(name, data, mime_type), purpose="user_data"
            )
        except openai.APITimeoutError:
            raise APITimeoutError() from None
        except openai.APIStatusError as e:
            raise APIStatusError(  # noqa: B904
                f"uploading video failed: {e.message}",
                status_code=e.status_code,
                request_id=e.request_id,
                body=e.body,
            )
        except openai.APIConnectionError as e:
            raise APIConnectionError() from e
        logger.debug(
            "uploaded video to the Files API",
            extra={"file_id": uploaded.id, "bytes": len(data), "mime_type": mime_type},
        )
        return uploaded.id

    def _get_files_client(self) -> openai.AsyncClient:
        if self._client is not None:
            return self._client
        if self._files_client is None:
            base_url = None
            if self._ws is not None and URL(self._ws._base_url).host != _OPENAI_HOST:
                # the REST base that serves the WebSocket, e.g. wss://host/v1/responses
                ws_url = URL(self._ws._base_url)
                http_url = ws_url.with_scheme("https" if ws_url.scheme == "wss" else "http")
                base_url = str(http_url.with_path(http_url.path.removesuffix("/responses")))
            self._files_client = openai.AsyncClient(
                api_key=self._api_key, base_url=base_url, max_retries=0
            )
        return self._files_client

    async def _delete_uploaded_videos(self) -> None:
        uploads, self._video_uploads = self._video_uploads, {}
        file_ids = []
        for task in uploads.values():
            if not task.done():
                task.cancel()
            elif not task.cancelled() and task.exception() is None:
                file_ids.append(task.result())
        if not file_ids:
            return
        client = self._get_files_client()
        results = await asyncio.gather(
            *(client.files.delete(file_id) for file_id in file_ids), return_exceptions=True
        )
        for file_id, result in zip(file_ids, results, strict=True):
            if isinstance(result, BaseException):
                logger.warning("failed to delete an uploaded video", extra={"file_id": file_id})

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        if self._opts.use_websocket and self._ws is not None:
            from urllib.parse import urlparse

            return urlparse(self._ws._base_url).netloc
        if self._client is not None:
            return self._client._base_url.netloc.decode("utf-8")
        return ""

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> LLMStream:
        extra = {}

        if is_given(extra_kwargs):
            extra.update(extra_kwargs)

        if is_given(self._opts.metadata):
            extra["metadata"] = self._opts.metadata

        if is_given(self._opts.user):
            extra["user"] = self._opts.user

        if is_given(self._opts.temperature):
            extra["temperature"] = self._opts.temperature

        if is_given(self._opts.store):
            extra["store"] = self._opts.store

        if is_given(self._opts.reasoning):
            extra["reasoning"] = self._opts.reasoning

        if is_given(self._opts.service_tier):
            extra["service_tier"] = self._opts.service_tier

        if is_given(self._opts.verbosity):
            text_cfg = extra.get("text") or {}
            extra["text"] = {**text_cfg, "verbosity": self._opts.verbosity}

        if is_given(self._opts.max_output_tokens):
            extra["max_output_tokens"] = self._opts.max_output_tokens

        if is_given(self._opts.prompt_cache_options):
            extra["prompt_cache_options"] = self._opts.prompt_cache_options

        parallel_tool_calls = (
            parallel_tool_calls if is_given(parallel_tool_calls) else self._opts.parallel_tool_calls
        )
        if is_given(parallel_tool_calls):
            extra["parallel_tool_calls"] = parallel_tool_calls

        tool_choice = tool_choice if is_given(tool_choice) else self._opts.tool_choice
        if is_given(tool_choice):
            oai_tool_choice: response_create_params.ToolChoice
            if isinstance(tool_choice, dict):
                oai_tool_choice = {
                    "type": "function",
                    "name": tool_choice["function"]["name"],
                }
                extra["tool_choice"] = oai_tool_choice
            elif tool_choice in ("auto", "required", "none"):
                oai_tool_choice = tool_choice
                extra["tool_choice"] = oai_tool_choice

        # snapshot now: another stream may complete before this one is serialized
        prev_resp = None
        if (
            self._opts.store is not False
            and self._active_streams == 0
            and self._prev_resp_items is not None
            and self._prev_resp_id
        ):
            prev_resp = (self._prev_resp_id, self._prev_resp_items)
        return LLMStream(
            self,
            model=self._opts.model,
            strict_tool_schema=True,
            client=self._client if self._client else None,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
            extra_kwargs=extra,
            prev_resp=prev_resp,
            prompt_cache_breakpoints=self._resolve_prompt_cache_breakpoints(),
        )

    def _resolve_prompt_cache_breakpoints(self) -> bool:
        setting = self._opts.prompt_cache_breakpoints
        if isinstance(setting, bool):
            return setting
        # subclasses (xAI) and custom base URLs reach hosts not verified to accept the field
        return self._host() == _OPENAI_HOST and supports_prompt_cache_breakpoints(
            str(self._opts.model)
        )

    def _host(self) -> str:
        # the hostname, not the netloc: an explicit port or a trailing dot is still OpenAI
        if self._opts.use_websocket and self._ws is not None:
            host = URL(self._ws._base_url).host
        elif self._client is not None:
            host = self._client._base_url.host
        else:
            host = None
        return (host or "").rstrip(".").lower()
