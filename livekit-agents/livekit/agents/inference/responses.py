"""Responses API LLM served by the LiveKit inference gateway."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import aiohttp
import httpx2 as httpx
import openai
from openai.types import Reasoning
from openai.types.responses import (
    ResponseErrorEvent,
    ResponseIncludable,
    ResponseStreamEvent,
    ResponseTextConfigParam,
    response_create_params,
)
from openai.types.responses.response_create_params import PromptCacheOptions
from openai.types.shared_params import Metadata
from typing_extensions import TypedDict
from yarl import URL

from .. import llm
from .._exceptions import APIConnectionError, APIStatusError, APITimeoutError
from ..llm import ToolChoice, utils as llm_utils
from ..llm._responses_engine import (
    _WS_HEARTBEAT,
    _WS_MAX_MSG_SIZE,
    ResponsesLLMStream,
    ResponsesWebsocket,
)
from ..llm.chat_context import ChatContext
from ..llm.tool_context import Tool
from ..log import logger
from ..types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGiven,
    NotGivenOr,
)
from ..utils import is_given
from ._utils import (
    HEADER_INFERENCE_PROVIDER,
    InferenceClass,
    RegionRestriction,
    _resolve_provider,
    _resolve_region_restrictions,
    _terminal_denial,
    access_token_available,
    create_access_token,
    create_api_error_from_response,
    create_client_access_token,
    extract_quota_usage,
    get_default_inference_url,
    get_inference_headers,
    resolve_credentials,
)
from .llm import (
    LLMModels,
    ReasoningSetting,
    _reasoning_fields,
    _warn_if_below_min_effort,
    min_reasoning_effort,
    supports_prompt_cache_breakpoints,
)

# the gateway closes a socket 60 minutes after the upgrade (WSConnectionMaxLifetime) and the
# pool checks age only at get(), so leave room for a turn to finish before that
_GATEWAY_WS_MAX_SESSION = 50 * 60

# status and retryability per gateway.error code; agent-gateway's GatewayErrCode* constants.
# upstream_timeout (the gateway's upstream stall bound, agent-gateway#1823) is not here:
# _handle_error raises it as a retryable APITimeoutError instead of a status error
_GATEWAY_ERROR_STATUS: dict[str, tuple[int, bool | None]] = {
    "upstream_connect_failed": (502, True),
    "quota_exceeded": (429, None),
    "model_mismatch": (400, False),
    "invalid_event": (400, False),
    "tool_not_allowed": (400, False),  # hosted tools other than web search (agent-gateway#1790)
    "unknown_model": (400, False),
    "no_ws_deployments": (400, False),
    "no_ws_tag_match": (400, False),
    "no_hipaa_compliant_deployment": (400, False),
    "engine_unsupported": (400, False),
    "moderation_blocked": (400, False),
    "in_flight_response": (400, False),
}


class ResponsesOptions(TypedDict, total=False):
    include: list[ResponseIncludable] | None
    instructions: str | None
    max_output_tokens: int | None
    max_tool_calls: int | None
    metadata: Metadata | None
    parallel_tool_calls: bool | None
    prompt_cache_options: PromptCacheOptions
    reasoning: Reasoning | dict[str, Any] | None
    temperature: float | None
    text: ResponseTextConfigParam
    top_p: float | None
    truncation: Literal["auto", "disabled"] | None
    user: str

    # livekit-typed argument
    tool_choice: ToolChoice


@dataclass
class _LLMOptions:
    model: LLMModels | str
    provider: str | None
    base_url: str
    api_key: str
    api_secret: str
    inference_class: InferenceClass | None
    extra_kwargs: dict[str, Any]
    prompt_cache_breakpoints: bool | Literal["auto"]
    use_websocket: bool = False
    # Responses reasoning fields; empty when set to None
    reasoning: NotGivenOr[dict[str, Any]] = NOT_GIVEN
    region_restriction: RegionRestriction | None = None


class LLM(llm.LLM):
    """Responses API LLM routed through the LiveKit inference gateway.

    Credentials and gateway URL resolve the same way as ``inference.LLM``. REST is the
    default. With ``use_websocket=True`` turns stream over ``/v1/responses`` on pooled
    sockets, so ``inference_class`` and the other upgrade headers are fixed per connection.

    Conversation state is client-side. The gateway strips ``previous_response_id`` and
    forces ``store=false``, so every turn sends the full context.

    Web search is the only hosted tool the gateway accepts. Any other hosted tool is
    rejected with HTTP 400, or a ``gateway.error`` over WebSocket.

    ``prompt_cache_options`` (including ``ttl``) is forwarded as given.

    ``reasoning`` takes an effort such as ``"low"``, or the whole Responses object such as
    ``{"effort": "low", "summary": "auto"}``. It overrides ``extra_kwargs["reasoning"]``,
    and a ``chat()`` call's own ``extra_kwargs["reasoning"]`` overrides it for that turn.
    Left unset, with no ``extra_kwargs["reasoning"]`` either, it defaults to the lowest effort
    the model supports (:func:`min_reasoning_effort`), so a voice turn doesn't wait on
    reasoning; models without an effort control get none. ``None`` sends no reasoning, for the
    provider's default.

    Each read waits ``conn_options.timeout`` for the next event. REST streams get gateway
    keepalives while a model reasons silently; over WebSocket they are rolling out behind a
    gateway flag, so until then raise ``conn_options.timeout`` for models that reason silently
    for longer than it.
    """

    _provider_tool_type: type[llm.ProviderTool] = llm.ProviderTool

    def __init__(
        self,
        model: LLMModels | str,
        *,
        provider: NotGivenOr[str | None] = NOT_GIVEN,
        base_url: str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        inference_class: InferenceClass | None = None,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        extra_kwargs: ResponsesOptions | dict[str, Any] | None = None,
        prompt_cache_breakpoints: bool | Literal["auto"] = "auto",
        use_websocket: bool = False,
        reasoning: NotGivenOr[ReasoningSetting] = NOT_GIVEN,
    ) -> None:
        """
        Args:
            provider: Deprecated. Provider pinning will no longer be supported on
                March 1, 2027. Omit this argument to let LiveKit route requests and
                use fallback providers.
            region_restrictions: Region whose provider endpoints may serve this model, such as
                ``"eu"``. It also covers fallback models. A request that no endpoint there
                can serve fails. See :data:`RegionRestriction`.
        """
        super().__init__()

        region_restriction = _resolve_region_restrictions(region_restrictions)
        lk_api_key, lk_api_secret = resolve_credentials(api_key, api_secret)
        self._opts = _LLMOptions(
            model=model,
            provider=_resolve_provider(provider=provider),
            base_url=base_url if base_url else get_default_inference_url(region_restriction),
            api_key=lk_api_key,
            api_secret=lk_api_secret,
            inference_class=inference_class,
            extra_kwargs=_copy_kwargs(extra_kwargs or {}),
            prompt_cache_breakpoints=prompt_cache_breakpoints,
            use_websocket=use_websocket,
            reasoning=_reasoning_fields(reasoning) if is_given(reasoning) else NOT_GIVEN,
            region_restriction=region_restriction,
        )
        self._check_reasoning()
        self._ws: ResponsesWebsocket | None = None
        self._retired_ws: set[_GatewayResponsesWebsocket] = set()
        self._ws_close_tasks: set[asyncio.Task[None]] = set()
        self._closed = False
        # the gateway bounds upstream silence, so reads only need to outlast its keepalives
        self._stream_idle_timeout: float | None = None
        self._active_streams: int = 0
        self._parallel_generation: bool = False
        self._prev_resp_id = ""
        self._prev_resp_items: list[dict[str, Any]] | None = None
        self._client: openai.AsyncClient | None = None
        if use_websocket:
            self._ws = self._make_ws()
        else:
            self._client = self._make_client()

    def _make_ws(self) -> _GatewayResponsesWebsocket:
        return _GatewayResponsesWebsocket(
            base_url=self._opts.base_url,
            model=self._opts.model,
            api_key=self._opts.api_key,
            api_secret=self._opts.api_secret,
            provider=self._opts.provider,
            inference_class=self._opts.inference_class,
            region_restriction=self._opts.region_restriction,
            extra_headers=lambda: dict(self._opts.extra_kwargs.get("extra_headers") or {}),
            timeout=None,
        )

    def _make_client(self) -> openai.AsyncClient:
        return openai.AsyncClient(
            api_key=create_client_access_token(self._opts.api_key, self._opts.api_secret),
            base_url=self._opts.base_url,
            max_retries=0,
            http_client=httpx.AsyncClient(
                timeout=httpx.Timeout(connect=15.0, read=5.0, write=5.0, pool=5.0),
                follow_redirects=True,
                limits=httpx.Limits(
                    max_connections=50, max_keepalive_connections=50, keepalive_expiry=120
                ),
            ),
        )

    def prewarm(self, *, loop: asyncio.AbstractEventLoop | None = None) -> None:
        # prewarm runs once: without a token yet (token mode, before the job) leave it
        # for the call that the job makes
        if access_token_available(self._opts.api_key, self._opts.api_secret):
            super().prewarm(loop=loop)

    async def _prewarm_impl(self) -> None:
        if self._ws is not None:
            self._ws._pool.prewarm()
        elif self._client is not None:
            self._client.api_key = create_access_token(self._opts.api_key, self._opts.api_secret)
            await self._client.models.list()

    async def aclose(self) -> None:
        self._closed = True
        await super().aclose()
        if self._ws is not None:
            await self._ws.aclose()
        # clear before awaiting: a turn finishing mid-close then finds its transport
        # already gone instead of mutating the set or closing it twice
        retired = list(self._retired_ws)
        self._retired_ws.clear()
        await asyncio.gather(*(ws.aclose() for ws in retired), return_exceptions=True)
        if self._ws_close_tasks:
            await asyncio.gather(*self._ws_close_tasks, return_exceptions=True)
        if self._client is not None:
            await self._client.close()

    def update_options(
        self,
        *,
        model: NotGivenOr[LLMModels | str] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[ResponsesOptions | dict[str, Any]] = NOT_GIVEN,
        prompt_cache_breakpoints: NotGivenOr[bool | Literal["auto"]] = NOT_GIVEN,
        reasoning: NotGivenOr[ReasoningSetting] = NOT_GIVEN,
    ) -> None:
        """Update LLM configuration options.

        Each option is read on the next ``chat()`` call. ``extra_kwargs`` *replaces* the
        persistent kwargs dict rather than merging; pass ``{}`` to clear it. ``reasoning``
        changes only reasoning and leaves ``extra_kwargs`` as is; ``None`` clears it. Over
        WebSocket a new ``model`` gets a new pool and new ``extra_headers`` invalidate it, since
        both are bound to the socket at the upgrade. A turn created before a model swap keeps
        the old model's pool, so its retries dial the model it sends.
        """
        # read first, so a rejected setting changes nothing
        reasoning_fields = _reasoning_fields(reasoning) if is_given(reasoning) else NOT_GIVEN
        if is_given(model) and model != self._opts.model:
            self._opts.model = model
            if isinstance(self._ws, _GatewayResponsesWebsocket):
                self._retire_ws(self._ws)
                self._ws = self._make_ws()
                self._prewarm_swapped_ws(self._ws)
        if is_given(extra_kwargs):
            old_headers = self._opts.extra_kwargs.get("extra_headers")
            self._opts.extra_kwargs = _copy_kwargs(extra_kwargs)
            # headers ride on the upgrade, so pooled sockets carry the old ones
            if self._ws is not None and extra_kwargs.get("extra_headers") != old_headers:
                self._ws._pool.invalidate()
        # isinstance rather than is_given: mypy cannot narrow the bool | Literal union through it
        if not isinstance(prompt_cache_breakpoints, NotGiven):
            self._opts.prompt_cache_breakpoints = prompt_cache_breakpoints
        if is_given(reasoning_fields):
            self._opts.reasoning = reasoning_fields
        if is_given(model) or is_given(extra_kwargs) or is_given(reasoning):
            self._check_reasoning()

    def _check_reasoning(self) -> None:
        """Warn about a reasoning setting that is unlikely to do what the caller meant.

        Logs when it overrides a different ``extra_kwargs["reasoning"]``, or its effort is
        below the model's lowest. It only warns; nothing it checks is changed.
        """
        reasoning = self._opts.reasoning
        if not is_given(reasoning) or not reasoning:
            return
        configured = self._opts.extra_kwargs.get("reasoning")
        if configured is not None and _reasoning_fields(configured) != reasoning:
            logger.warning(
                "reasoning overrides extra_kwargs['reasoning']",
                extra={"reasoning": reasoning, "configured": _reasoning_fields(configured)},
            )
        _warn_if_below_min_effort(self._opts.model, reasoning.get("effort"))

    def _prewarm_swapped_ws(self, ws: _GatewayResponsesWebsocket) -> None:
        # prewarm dials a socket, so only replace a warm pool with a warm one, and never
        # after aclose(), which nothing would follow to close it
        if self._closed or self._prewarm_task is None:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        ws._pool.prewarm()

    def _retire_ws(self, ws: _GatewayResponsesWebsocket) -> None:
        ws._pool.invalidate()
        self._retired_ws.add(ws)
        self._close_retired_ws(ws)

    def _release_ws(self, ws: _GatewayResponsesWebsocket) -> None:
        ws._holders -= 1
        self._close_retired_ws(ws)

    def _close_retired_ws(self, ws: _GatewayResponsesWebsocket) -> None:
        if ws not in self._retired_ws or ws._holders > 0:
            return
        try:
            task = asyncio.get_running_loop().create_task(ws.aclose())
        except RuntimeError:
            return  # no loop to close on; aclose() closes it
        self._retired_ws.discard(ws)
        self._ws_close_tasks.add(task)
        task.add_done_callback(self._ws_close_tasks.discard)

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "livekit"

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        response_format: NotGivenOr[type[llm_utils.ResponseFormatT] | dict[str, Any]] = NOT_GIVEN,
        inference_class: NotGivenOr[InferenceClass] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> ResponsesLLMStream:
        extra: dict[str, Any] = dict(self._opts.extra_kwargs)
        if (reasoning := self._resolve_reasoning()) is not None:
            extra["reasoning"] = reasoning
        # after reasoning: a turn's own extra_kwargs override the LLM's settings
        if is_given(extra_kwargs):
            extra.update(extra_kwargs)

        if is_given(response_format):
            text = dict(extra.get("text") or {})
            text["format"] = _to_text_format(response_format)
            extra["text"] = text

        if is_given(parallel_tool_calls):
            extra["parallel_tool_calls"] = parallel_tool_calls

        merged_tool_choice = extra.pop("tool_choice", None)
        oai_tool_choice = _to_responses_tool_choice(
            tool_choice if is_given(tool_choice) else merged_tool_choice
        )
        # the API rejects a tool_choice with no tools
        if oai_tool_choice is not None and tools:
            extra["tool_choice"] = oai_tool_choice

        if self._client is not None:
            effective_inference_class = (
                inference_class if is_given(inference_class) else self._opts.inference_class
            )
            headers = {
                **extra.get("extra_headers", {}),
                **get_inference_headers(
                    inference_class=effective_inference_class,
                    region_restriction=self._opts.region_restriction,
                ),
            }
            if self._opts.provider:
                headers[HEADER_INFERENCE_PROVIDER] = self._opts.provider
            extra["extra_headers"] = headers
            self._client.api_key = create_access_token(self._opts.api_key, self._opts.api_secret)
        else:
            # headers ride on the upgrade, so only the LLM's own extra_headers reach the
            # gateway; the payload must not carry them
            extra.pop("extra_headers", None)
            if is_given(extra_kwargs) and "extra_headers" in extra_kwargs:
                logger.warning(
                    "extra_headers cannot change per request over WebSocket; "
                    "using the LLM's extra_kwargs headers"
                )
            if is_given(inference_class) and inference_class != self._opts.inference_class:
                logger.warning(
                    "inference_class cannot change per request over WebSocket; "
                    "using the LLM's value",
                    extra={
                        "requested": inference_class,
                        "configured": self._opts.inference_class,
                    },
                )

        stream = _GatewayResponsesLLMStream(
            self,
            model=self._opts.model,
            strict_tool_schema=True,
            client=self._client,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
            extra_kwargs=extra,
            prev_resp=None,
            prompt_cache_breakpoints=self._resolve_prompt_cache_breakpoints(),
        )
        if isinstance(self._ws, _GatewayResponsesWebsocket):
            ws = self._ws
            ws._holders += 1
            stream._task.add_done_callback(lambda _: self._release_ws(ws))
        return stream

    def _resolve_reasoning(self) -> dict[str, Any] | None:
        """Return the ``reasoning`` fields this LLM sends, or None to send none.

        ``reasoning=`` wins; an ``extra_kwargs["reasoning"]`` is sent as part of the
        kwargs instead; otherwise the model's lowest effort is the default. Called per
        ``chat()`` so ``update_options(model=...)`` re-evaluates the default.
        """
        reasoning = self._opts.reasoning
        if is_given(reasoning):
            return dict(reasoning) if reasoning else None
        if "reasoning" in self._opts.extra_kwargs:
            return None
        effort = min_reasoning_effort(self._opts.model)
        return {"effort": effort} if effort is not None else None

    def _resolve_prompt_cache_breakpoints(self) -> bool:
        setting = self._opts.prompt_cache_breakpoints
        if isinstance(setting, bool):
            return setting
        return supports_prompt_cache_breakpoints(self._opts.model)


def _copy_kwargs(kwargs: ResponsesOptions | dict[str, Any]) -> dict[str, Any]:
    # a caller mutating their dict must not change ours behind update_options' header diff
    copied: dict[str, Any] = dict(kwargs)
    if isinstance(copied.get("extra_headers"), dict):
        copied["extra_headers"] = dict(copied["extra_headers"])
    return copied


def _to_responses_tool_choice(tool_choice: Any) -> response_create_params.ToolChoice | None:
    # livekit names a function as {"type": "function", "function": {"name": ...}};
    # a dict already in the Responses shape passes through
    if isinstance(tool_choice, dict) and "function" in tool_choice:
        return {"type": "function", "name": tool_choice["function"]["name"]}
    if isinstance(tool_choice, dict) or tool_choice in ("auto", "required", "none"):
        return cast(response_create_params.ToolChoice, tool_choice)
    return None


def _to_text_format(response_format: Any) -> dict[str, Any]:
    if isinstance(response_format, dict):
        return _dict_to_text_format(response_format)
    chat_format = llm_utils.to_openai_response_format(response_format)
    schema = chat_format["json_schema"]
    return {
        "type": "json_schema",
        "name": schema["name"],
        "schema": schema["schema"],
        "strict": schema["strict"],
    }


def _dict_to_text_format(response_format: dict[str, Any]) -> dict[str, Any]:
    # accepts the Chat Completions shape, with the schema nested under "json_schema", or
    # a dict already in the Responses text.format shape
    fmt_type = response_format.get("type")
    if fmt_type in ("text", "json_object"):
        return dict(response_format)
    if fmt_type != "json_schema":
        raise TypeError(f"unsupported response_format type: {fmt_type!r}")
    schema = response_format.get("json_schema", response_format)
    if not isinstance(schema, dict) or "name" not in schema or "schema" not in schema:
        raise TypeError("a json_schema response_format needs a name and a schema")
    text_format = {"type": "json_schema", "name": schema["name"], "schema": schema["schema"]}
    for key in ("strict", "description"):
        if key in schema:
            text_format[key] = schema[key]
    return text_format


class _GatewayResponsesWebsocket(ResponsesWebsocket):
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        api_secret: str,
        provider: str | None,
        inference_class: InferenceClass | None,
        region_restriction: RegionRestriction | None,
        extra_headers: Callable[[], dict[str, str]],
        timeout: float | None,
    ) -> None:
        super().__init__(
            api_key="",
            timeout=timeout,
            model=model,
            base_url=f"{base_url.rstrip('/')}/responses",
            max_session_duration=_GATEWAY_WS_MAX_SESSION,
        )
        self._lk_api_key = api_key
        self._lk_api_secret = api_secret
        self._provider = provider
        self._inference_class = inference_class
        self._region_restriction = region_restriction
        self._extra_headers = extra_headers
        # streams bound to this transport that have not finished
        self._holders = 0

    async def _create_ws(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        token = create_access_token(self._lk_api_key, self._lk_api_secret)
        headers = {
            **self._extra_headers(),
            **get_inference_headers(
                inference_class=self._inference_class,
                region_restriction=self._region_restriction,
            ),
            "Authorization": f"Bearer {token}",
        }
        if self._provider:
            headers[HEADER_INFERENCE_PROVIDER] = self._provider
        try:
            return await asyncio.wait_for(
                self._ensure_http_session().ws_connect(
                    self._base_url,
                    headers=headers,
                    heartbeat=_WS_HEARTBEAT,
                    max_msg_size=_WS_MAX_MSG_SIZE,
                ),
                timeout,
            )
        except aiohttp.WSServerHandshakeError as e:
            if e.status == 429:
                self._log_rate_limited(e)
            raise create_api_error_from_response(e) from e
        except aiohttp.ClientError as e:
            raise APIConnectionError("failed to connect to inference gateway WebSocket") from e
        except asyncio.TimeoutError as e:
            raise APIConnectionError("timed out connecting to inference gateway WebSocket") from e

    def _log_rate_limited(self, e: aiohttp.WSServerHandshakeError) -> None:
        extra: dict[str, Any] = {"model": URL(self._base_url).query.get("model")}
        extra.update(extract_quota_usage(e.headers or {}))
        logger.warning("LLM request rate limited by inference gateway", extra=extra)


class _GatewayResponsesLLMStream(ResponsesLLMStream):
    def _parse_ws_event(self, event: dict) -> ResponseStreamEvent | None:
        event_type = event.get("type")
        if event_type == "gateway.error":
            # the openai model allows extra fields, so category and should_retry
            # reach _handle_error through model_extra
            return ResponseErrorEvent.model_validate(
                {
                    "type": "error",
                    "sequence_number": -1,
                    "code": event.get("code"),
                    "message": event.get("message", "gateway error"),
                    "param": None,
                    "category": event.get("category"),
                    "should_retry": event.get("should_retry"),
                }
            )
        if event_type in ("gateway.connected", "gateway.session_expiring", "gateway.keepalive"):
            return None
        return super()._parse_ws_event(event)

    def _handle_error(self, event: ResponseErrorEvent) -> None:
        if event.code == "upstream_timeout":
            raise APITimeoutError(f"{event.message} ({event.code})", retryable=True)
        mapped = _GATEWAY_ERROR_STATUS.get(event.code or "")
        if mapped is None:
            super()._handle_error(event)
            return
        status_code, retryable = mapped
        extra = event.model_extra or {}
        label = event.code
        if extra.get("category"):
            label = f"{event.code}, {extra['category']}"
        if extra.get("should_retry") is False:
            retryable = False  # absent on gateways older than should_retry: stays retryable
        raise APIStatusError(
            f"{event.message} ({label})", status_code=status_code, retryable=retryable
        )

    async def _run_impl(self) -> None:
        try:
            await super()._run_impl()
        except APIStatusError as e:
            # the engine raises without `from`, so __context__ holds the openai error
            if e.status_code == 429 and isinstance(e.__context__, openai.APIStatusError):
                self._log_rate_limited(e.__context__)
                if _terminal_denial(e.__context__.response.headers):
                    e.retryable = False
            raise

    def _log_rate_limited(self, e: openai.APIStatusError) -> None:
        extra: dict[str, Any] = {"model": self._model, "request_id": e.request_id}
        extra.update(extract_quota_usage(e.response.headers))
        logger.warning("LLM request rate limited by inference gateway", extra=extra)
