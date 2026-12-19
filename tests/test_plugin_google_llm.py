from __future__ import annotations

from importlib import import_module
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai import types

from livekit.agents import llm
from livekit.agents.llm import ChatContext, function_tool
from livekit.agents.types import APIConnectOptions
from livekit.plugins.google.llm import LLM, LONG_DECODE_HTTP_TIMEOUT_MS, LLMStream
from livekit.plugins.google.realtime.realtime_api import RealtimeModel, RealtimeSession
from livekit.plugins.google.tools import GoogleSearch

_llms: list[LLM] = []


@pytest.fixture(autouse=True)
async def _close_llms(monkeypatch: pytest.MonkeyPatch):
    # PR #7994: forced httpx transport makes genai's httpx client close nondeterministically at GC; close here.
    orig = LLM.__init__

    def _tracking_init(self: LLM, *args: object, **kwargs: object) -> None:
        orig(self, *args, **kwargs)
        _llms.append(self)

    monkeypatch.setattr(LLM, "__init__", _tracking_init)
    yield
    for model in _llms:
        await model.aclose()
    _llms.clear()


pytestmark = pytest.mark.plugin("google")


@pytest.fixture
def llm_stream():
    mock_llm = MagicMock()
    mock_llm._thought_signatures = {}

    with patch.object(LLMStream, "__init__", lambda self, *a, **kw: None):
        stream = LLMStream.__new__(LLMStream)
        stream._llm = mock_llm
        stream._model = "gemini-2.0-flash"
    return stream


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "selection"),
    [
        ("httpx2", "default"),
        ("httpx", "environment"),
        ("httpx", "sync_client"),
        ("httpx2", "async_client"),
        ("httpx2", "transport"),
    ],
)
async def test_stream_uses_transport_from_selected_http_backend(
    monkeypatch: pytest.MonkeyPatch, backend: str, selection: str
) -> None:
    monkeypatch.delenv("GOOGLE_GENAI_HTTP_CLIENT", raising=False)
    if selection == "environment":
        monkeypatch.setenv("GOOGLE_GENAI_HTTP_CLIENT", backend)

    http = pytest.importorskip(backend)
    core = import_module("httpcore2" if backend == "httpx2" else "httpcore")
    requests = []

    async def handle_request(self, request):
        requests.append(request)
        return core.Response(
            200,
            headers=[(b"content-type", b"text/event-stream")],
            content=(
                b'data: {"candidates":[{"content":{"role":"model",'
                b'"parts":[{"text":"hello"}]}}]}\n\n'
            ),
        )

    monkeypatch.setattr(core.AsyncConnectionPool, "handle_async_request", handle_request)
    http_options = types.HttpOptions()
    if selection == "async_client":
        http_options.httpx_async_client = http.AsyncClient(transport=http.AsyncHTTPTransport())
    elif selection == "transport":
        http_options.async_client_args = {"transport": http.AsyncHTTPTransport()}
    if selection == "sync_client":
        http_options.httpx_client = http.Client()

    original_async_args = dict(http_options.async_client_args or {})
    model = LLM(api_key="test", http_options=http_options)
    chat_ctx = ChatContext.empty()
    chat_ctx.add_message(role="user", content="hi")
    stream = model.chat(
        chat_ctx=chat_ctx,
        conn_options=APIConnectOptions(max_retry=0),
    )
    async with stream:
        chunks = [chunk async for chunk in stream]

    assert len(requests) == 1
    assert any(chunk.delta and chunk.delta.content == "hello" for chunk in chunks)
    assert (http_options.async_client_args or {}) == original_async_args


class TestParsePartFunctionCall:
    def test_function_call_with_text_returns_none_content(self, llm_stream: LLMStream):
        part = types.Part(
            function_call=types.FunctionCall(name="get_weather", args={"city": "Paris"}),
            text="get_weather",
        )

        chunk = llm_stream._parse_part("test-id", part)

        assert chunk is not None
        assert chunk.delta.content is None
        assert chunk.delta.tool_calls is not None
        assert len(chunk.delta.tool_calls) == 1
        tool_call = chunk.delta.tool_calls[0]
        assert tool_call.name == "get_weather"
        assert '"city": "Paris"' in tool_call.arguments

    def test_function_call_without_text_returns_none_content(self, llm_stream: LLMStream):
        part = types.Part(
            function_call=types.FunctionCall(name="get_weather", args={"city": "Paris"}),
        )

        chunk = llm_stream._parse_part("test-id", part)

        assert chunk is not None
        assert chunk.delta.content is None
        assert len(chunk.delta.tool_calls) == 1

    def test_text_only_part_returns_text_content(self, llm_stream: LLMStream):
        part = types.Part(text="Hello world")

        chunk = llm_stream._parse_part("test-id", part)

        assert chunk is not None
        assert chunk.delta.content == "Hello world"
        assert not chunk.delta.tool_calls

    def test_empty_text_part_returns_none(self, llm_stream: LLMStream):
        part = types.Part(text="")

        chunk = llm_stream._parse_part("test-id", part)

        assert chunk is None

    def test_thought_summary_part_returns_none(self, llm_stream: LLMStream):
        # include_thoughts streams reasoning back as parts flagged thought=True; these
        # must be dropped so TTS never speaks the model's internal reasoning.
        part = types.Part(
            text="**Calculating Refill Dates** I'm processing the timeline", thought=True
        )

        chunk = llm_stream._parse_part("test-id", part)

        assert chunk is None


def _sse_llm(monkeypatch: pytest.MonkeyPatch, *responses: list[str]) -> LLM:
    """An LLM whose requests get these streamed responses in turn, each a list of parts."""
    httpx = pytest.importorskip("httpx")
    bodies = [
        "".join(
            f'data: {{"candidates":[{{"content":{{"role":"model","parts":[{p}]}}}}]}}\n\n'
            for p in parts
        )
        for parts in responses
    ]

    async def handle_async_request(self, request):
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=bodies.pop(0).encode()
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async_request)
    transport = {"transport": httpx.AsyncHTTPTransport()}
    return LLM(api_key="test", http_options=types.HttpOptions(async_client_args=transport))


def _user_ctx() -> ChatContext:
    chat_ctx = ChatContext.empty()
    chat_ctx.add_message(role="user", content="hi")
    return chat_ctx


@pytest.mark.asyncio
@pytest.mark.parametrize("signature_first", [False, True])
async def test_text_reply_keeps_thought_signature(
    monkeypatch: pytest.MonkeyPatch, signature_first: bool
) -> None:
    parts = ['{"text":"hello"}', '{"text":"","thoughtSignature":"c2ln"}']
    model = _sse_llm(monkeypatch, parts[::-1] if signature_first else parts)

    async with model.chat(chat_ctx=_user_ctx(), conn_options=APIConnectOptions(max_retry=0)) as s:
        response = await s.collect()

    assert response.text == "hello"
    assert response.extra == {"google": {"thought_signature": "c2ln"}}


@pytest.mark.asyncio
async def test_signature_only_attempt_is_retried_and_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _sse_llm(monkeypatch, ['{"text":"","thoughtSignature":"c2ln"}'], ['{"text":"hello"}'])
    conn_options = APIConnectOptions(max_retry=1, retry_interval=0)

    async with model.chat(chat_ctx=_user_ctx(), conn_options=conn_options) as s:
        response = await s.collect()

    assert response.text == "hello"
    assert not response.extra


class TestCachedContentOption:
    """Verify the ``cached_content`` constructor option propagates from
    ``LLM.__init__`` through ``_LLMOptions`` and into the keyword
    arguments handed to ``GenerateContentConfig`` for every request.

    The propagation tests are ``async def`` because ``LLM.chat()`` builds
    an ``LLMStream`` whose constructor schedules a metrics-monitoring
    task on the running event loop. A sync test would raise
    ``RuntimeError: no running event loop`` before reaching the
    assertion.
    """

    @pytest.mark.asyncio
    async def test_cached_content_propagates_to_extra_kwargs(self) -> None:
        llm = LLM(model="gemini-2.5-flash", api_key="test", cached_content="cachedContents/abc123")

        stream = llm.chat(chat_ctx=ChatContext.empty())
        try:
            assert stream._extra_kwargs.get("cached_content") == "cachedContents/abc123"
        finally:
            await stream.aclose()

    @pytest.mark.asyncio
    async def test_cached_content_omitted_when_not_set(self) -> None:
        """Backward compatibility: callers that don't pass
        ``cached_content`` must produce a request config without the
        field, so existing behaviour is unchanged."""
        llm = LLM(model="gemini-2.5-flash", api_key="test")

        stream = llm.chat(chat_ctx=ChatContext.empty())
        try:
            assert "cached_content" not in stream._extra_kwargs
        finally:
            await stream.aclose()

    def test_cached_content_stored_on_opts(self) -> None:
        llm = LLM(
            model="gemini-2.5-flash",
            api_key="test",
            cached_content="projects/p/locations/us-central1/cachedContents/xyz",
        )

        assert llm._opts.cached_content == "projects/p/locations/us-central1/cachedContents/xyz"


class TestCachedContentRequestSuppression:
    """Gemini's API rejects ``generateContent`` requests that pass
    ``cached_content`` together with ``system_instruction``, ``tools``,
    or ``tool_config`` — those fields belong inside the CachedContent
    resource. The plugin therefore strips them off the outgoing request
    whenever a cache is attached. These tests run the LLMStream against
    a stubbed ``generate_content_stream`` and assert on the
    ``GenerateContentConfig`` it received.
    """

    @staticmethod
    async def _single_response_async_iter():
        """Emit one minimal-but-valid GenerateContentResponse so the
        retry layer in livekit.agents.LLM doesn't treat the stream as
        empty and re-issue the request three more times."""
        yield types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text="ok")],
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ],
        )

    @classmethod
    def _patched_stream_capture(cls) -> tuple[AsyncMock, dict]:
        captured: dict = {}

        async def fake_stream(**kwargs):
            captured["model"] = kwargs.get("model")
            captured["contents"] = kwargs.get("contents")
            captured["config"] = kwargs.get("config")
            return cls._single_response_async_iter()

        return AsyncMock(side_effect=fake_stream), captured

    @pytest.mark.asyncio
    async def test_request_omits_system_instruction_when_cached_content_set(self) -> None:
        """With a cache attached, the outgoing request must carry
        ``system_instruction=None`` — the system prompt lives in the
        cache resource and re-sending it would make Gemini return 400."""
        llm = LLM(
            model="gemini-2.5-flash",
            api_key="test",
            cached_content="cachedContents/abc123",
        )

        chat_ctx = ChatContext.empty()
        chat_ctx.add_message(role="system", content="system prompt that lives in cache")
        chat_ctx.add_message(role="user", content="hi")

        fake, captured = self._patched_stream_capture()
        with patch.object(llm._client.aio.models, "generate_content_stream", fake):
            stream = llm.chat(chat_ctx=chat_ctx)
            try:
                async for _ in stream:
                    pass
            finally:
                await stream.aclose()

        config = captured["config"]
        assert config.system_instruction is None
        assert config.cached_content == "cachedContents/abc123"

    @pytest.mark.asyncio
    async def test_dynamic_instructions_become_a_turn_when_cached_content_set(self) -> None:
        """The static prompt lives in the cache, so ``Instructions.dynamic`` has to
        reach the model as a turn: folded into the dropped system_instruction it
        would never be seen."""
        from livekit.agents.llm.chat_context import Instructions
        from livekit.agents.voice.generation import update_instructions

        llm = LLM(
            model="gemini-2.5-flash",
            api_key="test",
            cached_content="cachedContents/abc123",
        )

        chat_ctx = ChatContext.empty()
        update_instructions(
            chat_ctx,
            instructions=Instructions("system prompt that lives in cache", dynamic="Caller: Alex"),
            add_if_missing=True,
        )
        chat_ctx.add_message(role="user", content="hi")

        fake, captured = self._patched_stream_capture()
        with patch.object(llm._client.aio.models, "generate_content_stream", fake):
            stream = llm.chat(chat_ctx=chat_ctx)
            try:
                async for _ in stream:
                    pass
            finally:
                await stream.aclose()

        assert captured["config"].system_instruction is None
        texts = [part.text for content in captured["contents"] for part in content.parts]
        assert texts == ["<instructions>\nCaller: Alex\n</instructions>", "hi"]

    @pytest.mark.asyncio
    async def test_request_omits_tools_when_cached_content_set(self) -> None:
        """With a cache attached, the outgoing request must NOT include
        ``tools`` even if the LLMStream was constructed with function
        tools — the tool schemas belong inside the cache resource."""

        @function_tool
        async def example_tool(query: str) -> str:
            """Look something up."""
            return query

        llm = LLM(
            model="gemini-2.5-flash",
            api_key="test",
            cached_content="cachedContents/abc123",
        )

        fake, captured = self._patched_stream_capture()
        with patch.object(llm._client.aio.models, "generate_content_stream", fake):
            stream = llm.chat(chat_ctx=ChatContext.empty(), tools=[example_tool])
            try:
                async for _ in stream:
                    pass
            finally:
                await stream.aclose()

        config = captured["config"]
        assert config.tools is None
        assert config.tool_config is None
        assert config.cached_content == "cachedContents/abc123"

    @pytest.mark.asyncio
    async def test_request_includes_system_instruction_and_tools_when_no_cache(self) -> None:
        """Backward compatibility: without ``cached_content``, the
        request still carries ``system_instruction`` and ``tools`` as
        before. Suppression is gated strictly on the cache being set."""

        @function_tool
        async def example_tool(query: str) -> str:
            """Look something up."""
            return query

        llm = LLM(model="gemini-2.5-flash", api_key="test")

        chat_ctx = ChatContext.empty()
        chat_ctx.add_message(role="system", content="system prompt sent on every request")
        chat_ctx.add_message(role="user", content="hi")

        fake, captured = self._patched_stream_capture()
        with patch.object(llm._client.aio.models, "generate_content_stream", fake):
            stream = llm.chat(chat_ctx=chat_ctx, tools=[example_tool])
            try:
                async for _ in stream:
                    pass
            finally:
                await stream.aclose()

        config = captured["config"]
        assert config.system_instruction is not None
        assert config.tools is not None and len(config.tools) >= 1

    @pytest.mark.asyncio
    async def test_request_merges_timeout_into_caller_http_options(self) -> None:
        caller_http_options = types.HttpOptions(headers={"X-Vertex-Test": "1"})
        llm = LLM(
            model="gemini-2.5-flash",
            api_key="test",
            http_options=caller_http_options,
        )

        fake, captured = self._patched_stream_capture()
        with patch.object(llm._client.aio.models, "generate_content_stream", fake):
            stream = llm.chat(
                chat_ctx=ChatContext.empty(),
                conn_options=APIConnectOptions(timeout=7.5),
            )
            try:
                async for _ in stream:
                    pass
            finally:
                await stream.aclose()

        config = captured["config"]
        assert config.http_options.timeout == 7500
        assert config.http_options.headers["X-Vertex-Test"] == "1"
        assert "livekit-agents/" in config.http_options.headers["x-goog-api-client"]
        assert caller_http_options.timeout is None
        assert caller_http_options.headers == {"X-Vertex-Test": "1"}

    @pytest.mark.asyncio
    async def test_timeout_is_read_timeout_not_whole_request_deadline(self) -> None:
        """#7987: genai turns the ms timeout into aiohttp ClientTimeout(total=...) and an
        X-Server-Timeout header, both of which Vertex enforces as a WHOLE-REQUEST deadline:
        a healthy Gemini answer streaming for longer than the read timeout is killed
        mid-sentence with a 504 or a CancelledError. The other plugins pass
        conn_options.timeout to httpx, where it bounds the silence between chunks. The
        client must (a) force httpx at CLIENT level (genai reads
        the transport choice from client options only, see google.genai._api_client._use_aiohttp)
        so the timeout keeps read-timeout semantics, and (b) preset X-Server-Timeout with
        the long-decode ceiling so the header does not re-introduce a server-side deadline
        derived from the read timeout."""
        llm = LLM(model="gemini-2.5-flash", api_key="test")

        fake, captured = self._patched_stream_capture()
        with patch.object(llm._client.aio.models, "generate_content_stream", fake):
            stream = llm.chat(
                chat_ctx=ChatContext.empty(),
                conn_options=APIConnectOptions(timeout=5.5),
            )
            try:
                async for _ in stream:
                    pass
            finally:
                await stream.aclose()

        http_options = captured["config"].http_options
        # timeout stays the read timeout in ms
        assert http_options.timeout == 5500
        # server deadline no longer derived from the read timeout
        assert http_options.headers["X-Server-Timeout"] == str(LONG_DECODE_HTTP_TIMEOUT_MS // 1000)

    @pytest.mark.asyncio
    async def test_user_http_options_timeout_keeps_the_server_deadline_untouched(self) -> None:
        """A user-set http_options.timeout is their whole-request choice; no header preset."""
        llm = LLM(
            model="gemini-2.5-flash",
            api_key="test",
            http_options=types.HttpOptions(timeout=30000),
        )

        fake, captured = self._patched_stream_capture()
        with patch.object(llm._client.aio.models, "generate_content_stream", fake):
            stream = llm.chat(chat_ctx=ChatContext.empty())
            try:
                async for _ in stream:
                    pass
            finally:
                await stream.aclose()

        http_options = captured["config"].http_options
        assert http_options.timeout == 30000
        assert "X-Server-Timeout" not in http_options.headers


class TestMediaResolution:
    def test_llm_media_resolution_is_passed_to_stream_kwargs(self):
        model = LLM(
            api_key="test-api-key",
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW,
        )

        with patch.object(
            LLMStream,
            "__init__",
            lambda self, *a, **kw: self.__dict__.update(_extra_kwargs=kw["extra_kwargs"]),
        ):
            stream = model.chat(chat_ctx=llm.ChatContext.empty())

        assert (
            stream._extra_kwargs["media_resolution"] == types.MediaResolution.MEDIA_RESOLUTION_LOW
        )

    def test_llm_media_resolution_is_omitted_by_default(self):
        model = LLM(api_key="test-api-key")

        with patch.object(
            LLMStream,
            "__init__",
            lambda self, *a, **kw: self.__dict__.update(_extra_kwargs=kw["extra_kwargs"]),
        ):
            stream = model.chat(chat_ctx=llm.ChatContext.empty())

        assert "media_resolution" not in stream._extra_kwargs

    def test_realtime_media_resolution_is_passed_to_connect_config(self):
        model = RealtimeModel(
            api_key="test-api-key",
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW,
        )
        session = RealtimeSession.__new__(RealtimeSession)
        session._opts = model._opts
        session._tools = llm.ToolContext.empty()
        session._realtime_model = model
        session._session_resumption_handle = None

        config = session._build_connect_config()

        assert config.generation_config
        assert (
            config.generation_config.media_resolution == types.MediaResolution.MEDIA_RESOLUTION_LOW
        )

    def test_realtime_media_resolution_is_unset_by_default(self):
        model = RealtimeModel(api_key="test-api-key")
        session = RealtimeSession.__new__(RealtimeSession)
        session._opts = model._opts
        session._tools = llm.ToolContext.empty()
        session._realtime_model = model
        session._session_resumption_handle = None

        config = session._build_connect_config()

        assert config.generation_config
        assert config.generation_config.media_resolution is None


class TestMixedToolsRequestConstruction:
    """Combining built-in (provider) tools with function tools is only supported on the
    Gemini 3 Developer API (not Vertex). These tests drive ``chat()`` against a stubbed
    ``generate_content_stream`` and assert on the resulting request config."""

    @staticmethod
    async def _single_response_async_iter():
        yield types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(role="model", parts=[types.Part(text="ok")]),
                    finish_reason=types.FinishReason.STOP,
                )
            ],
        )

    @classmethod
    async def _capture_config(cls, llm_: LLM, **chat_kwargs):
        captured: dict = {}

        async def fake_stream(**kwargs):
            captured["config"] = kwargs.get("config")
            return cls._single_response_async_iter()

        fake = AsyncMock(side_effect=fake_stream)
        with patch.object(llm_._client.aio.models, "generate_content_stream", fake):
            stream = llm_.chat(chat_ctx=ChatContext.empty(), **chat_kwargs)
            try:
                async for _ in stream:
                    pass
            finally:
                await stream.aclose()
        return captured["config"]

    @staticmethod
    def _weather_tool():
        @function_tool
        async def get_weather(city: str) -> str:
            """Look up the weather."""
            return city

        return get_weather

    @staticmethod
    def _has_google_search(config) -> bool:
        return bool(config.tools) and any(getattr(t, "google_search", None) for t in config.tools)

    @staticmethod
    def _has_function_declarations(config) -> bool:
        return bool(config.tools) and any(t.function_declarations for t in config.tools)

    @staticmethod
    def _server_side_enabled(config) -> bool:
        return bool(config.tool_config and config.tool_config.include_server_side_tool_invocations)

    @pytest.mark.asyncio
    async def test_dev_api_enables_server_side_invocations(self) -> None:
        """Gemini 3 Developer API: both tool types are sent and the circulation flag is set."""
        llm_ = LLM(model="gemini-3-flash-preview", api_key="test")
        config = await self._capture_config(llm_, tools=[self._weather_tool(), GoogleSearch()])

        assert self._server_side_enabled(config)
        assert self._has_function_declarations(config)
        assert self._has_google_search(config)

    @pytest.mark.asyncio
    async def test_auto_mode_kept_for_mixed_tools(self) -> None:
        """``tool_choice='auto'`` is passed through as AUTO alongside the circulation flag.
        Verified live against the Gemini 3 Developer API: AUTO + built-in tools is accepted,
        so no VALIDATED upgrade is applied."""
        llm_ = LLM(model="gemini-3-flash-preview", api_key="test")
        config = await self._capture_config(
            llm_, tools=[self._weather_tool(), GoogleSearch()], tool_choice="auto"
        )

        assert self._server_side_enabled(config)
        assert (
            config.tool_config.function_calling_config.mode == types.FunctionCallingConfigMode.AUTO
        )

    @pytest.mark.asyncio
    async def test_non_gemini_3_drops_provider_tool(self) -> None:
        """Below Gemini 3 the provider tool is dropped and no flag is set."""
        llm_ = LLM(model="gemini-2.5-flash", api_key="test")
        config = await self._capture_config(llm_, tools=[self._weather_tool(), GoogleSearch()])

        assert not self._server_side_enabled(config)
        assert self._has_function_declarations(config)
        assert not self._has_google_search(config)

    @pytest.mark.asyncio
    async def test_vertex_gemini_3_drops_provider_tool(self) -> None:
        """Vertex AI does not support mixing, even on Gemini 3: provider tool is dropped."""
        from google.auth.credentials import AnonymousCredentials

        llm_ = LLM(
            model="gemini-3-flash-preview",
            vertexai=True,
            project="test-project",
            location="us-central1",
            credentials=AnonymousCredentials(),
        )
        assert llm_._client.vertexai is True

        config = await self._capture_config(llm_, tools=[self._weather_tool(), GoogleSearch()])

        assert not self._server_side_enabled(config)
        assert self._has_function_declarations(config)
        assert not self._has_google_search(config)

    @pytest.mark.asyncio
    async def test_provider_only_does_not_set_flag(self) -> None:
        """The circulation flag requires BOTH function and provider tools; a provider tool
        alone is sent without it."""
        llm_ = LLM(model="gemini-3-flash-preview", api_key="test")
        config = await self._capture_config(llm_, tools=[GoogleSearch()])

        assert not self._server_side_enabled(config)
        assert self._has_google_search(config)

    @pytest.mark.asyncio
    async def test_cached_content_via_extra_kwargs_suppresses_tools(self) -> None:
        """cached_content passed through ``extra_kwargs`` (not just the constructor) must
        still skip building tools/tool_config, so the request isn't rejected for combining
        them with a cache."""
        llm_ = LLM(model="gemini-3-flash-preview", api_key="test")
        config = await self._capture_config(
            llm_,
            tools=[self._weather_tool(), GoogleSearch()],
            extra_kwargs={"cached_content": "cachedContents/abc123"},
        )

        assert config.cached_content == "cachedContents/abc123"
        assert config.tools is None
        assert config.tool_config is None

    @pytest.mark.asyncio
    async def test_cached_content_strips_raw_tools_from_extra_kwargs(self) -> None:
        """Raw ``tools``/``tool_config`` placed directly in ``extra_kwargs`` must also be
        stripped when a cache is active — otherwise Gemini rejects the request for
        combining them with cached_content."""
        llm_ = LLM(
            model="gemini-3-flash-preview", api_key="test", cached_content="cachedContents/abc"
        )
        config = await self._capture_config(
            llm_,
            extra_kwargs={
                "tools": [types.Tool(google_search=types.GoogleSearch())],
                "tool_config": types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode=types.FunctionCallingConfigMode.AUTO
                    )
                ),
            },
        )

        assert config.cached_content == "cachedContents/abc"
        assert config.tools is None
        assert config.tool_config is None


class TestThinkingConfigRequestConstruction:
    """Gemini 3 and Gemma 4 configure thinking with ``thinking_level``, every other model with
    ``thinking_budget``. These tests drive ``chat()`` against a stubbed
    ``generate_content_stream`` and assert on the ``ThinkingConfig`` it received."""

    @staticmethod
    async def _single_response_async_iter():
        yield types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(role="model", parts=[types.Part(text="ok")]),
                    finish_reason=types.FinishReason.STOP,
                )
            ],
        )

    @classmethod
    async def _capture_thinking_config(
        cls, model: str, thinking_config: types.ThinkingConfigOrDict
    ) -> types.ThinkingConfig | None:
        captured: dict = {}

        async def fake_stream(**kwargs):
            captured["config"] = kwargs.get("config")
            return cls._single_response_async_iter()

        llm_ = LLM(model=model, api_key="test", thinking_config=thinking_config)
        fake = AsyncMock(side_effect=fake_stream)
        with patch.object(llm_._client.aio.models, "generate_content_stream", fake):
            stream = llm_.chat(chat_ctx=ChatContext.empty())
            try:
                async for _ in stream:
                    pass
            finally:
                await stream.aclose()
        return captured["config"].thinking_config

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["gemma-4-31b-it", "models/gemma-4-31b-it"])
    @pytest.mark.parametrize("level", [types.ThinkingLevel.MINIMAL, types.ThinkingLevel.HIGH])
    async def test_gemma_4_level_reaches_the_request(
        self, model: str, level: types.ThinkingLevel
    ) -> None:
        """Gemma 4 takes the level it documents, under a bare or a qualified model name."""
        thinking_config = await self._capture_thinking_config(
            model, types.ThinkingConfig(thinking_level=level)
        )

        assert thinking_config is not None
        assert thinking_config.thinking_level == level

    @pytest.mark.parametrize("level", [types.ThinkingLevel.LOW, types.ThinkingLevel.MEDIUM])
    def test_gemma_4_rejects_undocumented_levels(self, level: types.ThinkingLevel) -> None:
        """Gemma 4 answers 'low' and 'medium' with 400 INVALID_ARGUMENT, so the session fails at
        construction instead of on the first turn."""
        with pytest.raises(ValueError, match="only supports thinking_level"):
            LLM(
                model="gemma-4-31b-it",
                api_key="test",
                thinking_config=types.ThinkingConfig(thinking_level=level),
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["gemini-3-pro-preview", "gemma-4-31b-it"])
    async def test_include_thoughts_survives_the_level_branch(self, model: str) -> None:
        thinking_config = await self._capture_thinking_config(
            model, {"thinking_level": "high", "include_thoughts": True}
        )

        assert thinking_config is not None
        assert thinking_config.thinking_level == types.ThinkingLevel.HIGH
        assert thinking_config.include_thoughts is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model,expected_level",
        [
            ("gemini-3-flash-preview", types.ThinkingLevel.MINIMAL),
            ("models/gemini-3-flash-preview", types.ThinkingLevel.MINIMAL),
            ("gemini-3-pro-preview", types.ThinkingLevel.LOW),
            # no default is invented for a model whose accepted levels are unknown
            ("gemma-4-31b-it", None),
        ],
    )
    async def test_default_level_only_for_gemini_3(
        self, model: str, expected_level: types.ThinkingLevel | None
    ) -> None:
        thinking_config = await self._capture_thinking_config(
            model, types.ThinkingConfig(include_thoughts=False)
        )

        assert thinking_config is not None
        assert thinking_config.thinking_level == expected_level
        assert thinking_config.include_thoughts is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["gemini-3-pro-preview", "gemma-4-31b-it"])
    async def test_budget_alone_is_dropped_on_level_models(self, model: str) -> None:
        """A budget on a level model is ignored with a warning, on Gemini 3 and Gemma 4 alike."""
        thinking_config = await self._capture_thinking_config(
            model, types.ThinkingConfig(thinking_budget=0)
        )

        assert thinking_config is not None
        assert thinking_config.thinking_budget is None

    @pytest.mark.asyncio
    async def test_budget_still_reaches_gemini_2_5(self) -> None:
        thinking_config = await self._capture_thinking_config(
            "gemini-2.5-flash", types.ThinkingConfig(thinking_budget=1024)
        )

        assert thinking_config is not None
        assert thinking_config.thinking_budget == 1024
        assert thinking_config.thinking_level is None


def test_default_model_is_not_a_retired_one():
    # gemini-2.5-* stopped being served on Vertex AI on 2026-10-20
    retired = {"gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash", "gemini-2.0-flash-001"}

    assert LLM(api_key="test-key").model not in retired
