from __future__ import annotations

from typing import Any, get_type_hints

import pytest

from livekit.agents.llm.async_toolset import AsyncToolset
from livekit.agents.llm.mcp import (
    MCPServer,
    MCPServerHTTP,
    MCPToolOptions,
    MCPToolset,
    _resolve_tool_options,
)
from livekit.agents.llm.tool_context import ToolFlag, is_raw_function_tool
from livekit.agents.llm.utils import is_context_type
from livekit.agents.voice.tool_executor import has_cancellable_tool

pytestmark = pytest.mark.unit


class _FakeToolDesc:
    def __init__(self, name: str) -> None:
        self.name = name
        self.description = "echo back"
        self.input_schema: dict[str, Any] = {"type": "object", "properties": {}}
        self.meta = None


class _FakeListToolsResult:
    def __init__(self, names: list[str]) -> None:
        self.tools = [_FakeToolDesc(n) for n in names]


class _FakeClient:
    def __init__(self, names: list[str]) -> None:
        self._names = names
        self.list_tools_calls = 0

    async def list_tools(self) -> _FakeListToolsResult:
        self.list_tools_calls += 1
        return _FakeListToolsResult(self._names)


class _FakeMCPServer(MCPServer):
    """Minimal MCPServer with a fake client — no real streams or network."""

    def __init__(self, tool_names: list[str] | None = None) -> None:
        super().__init__(client_session_timeout_seconds=5)
        self._client = _FakeClient(tool_names or ["echo"])  # type: ignore[assignment]

    def client_streams(self):  # type: ignore[no-untyped-def]  # not used in these tests
        raise NotImplementedError


def _has_run_context_param(tool: object) -> bool:
    hints = get_type_hints(tool)
    return any(is_context_type(h, allow_subclasses=True) for h in hints.values())


def _build_mcp_tool(server: _FakeMCPServer, options: MCPToolOptions):
    return server._make_function_tool(
        name="echo",
        description="echo back",
        input_schema={"type": "object", "properties": {}},
        meta=None,
        options=_resolve_tool_options(options),
    )


def test_mcp_toolset_is_async_toolset_subclass() -> None:
    assert issubclass(MCPToolset, AsyncToolset)


def test_default_options_build_a_plain_blocking_tool() -> None:
    tool = _build_mcp_tool(_FakeMCPServer(), MCPToolOptions())

    assert is_raw_function_tool(tool)
    assert not _has_run_context_param(tool)
    assert tool.info.flags == ToolFlag.NONE
    assert tool.info.on_duplicate == "allow"


def test_report_progress_adds_run_context_param() -> None:
    blocking = _build_mcp_tool(_FakeMCPServer(), MCPToolOptions(report_progress=False))
    progress = _build_mcp_tool(_FakeMCPServer(), MCPToolOptions(report_progress=True))

    assert not _has_run_context_param(blocking)
    assert _has_run_context_param(progress)


def test_flags_and_on_duplicate_pass_through_independently() -> None:
    # flags / on_duplicate are decoupled from report_progress
    tool = _build_mcp_tool(
        _FakeMCPServer(),
        MCPToolOptions(
            flags=ToolFlag.CANCELLABLE | ToolFlag.IGNORE_ON_ENTER,
            on_duplicate="reject",
            report_progress=False,
        ),
    )

    assert ToolFlag.CANCELLABLE in tool.info.flags
    assert ToolFlag.IGNORE_ON_ENTER in tool.info.flags
    assert tool.info.on_duplicate == "reject"
    # cancellable but still blocking — no ctx param
    assert not _has_run_context_param(tool)


@pytest.mark.asyncio
async def test_list_tools_applies_named_options_else_blocking() -> None:
    server = _FakeMCPServer(["get_weather", "book_flight"])
    tools = await server.list_tools(
        tool_options={
            "book_flight": MCPToolOptions(flags=ToolFlag.CANCELLABLE, report_progress=True),
        }
    )

    by_name = {t.info.name: t for t in tools}
    assert ToolFlag.CANCELLABLE in by_name["book_flight"].info.flags
    assert _has_run_context_param(by_name["book_flight"])
    # unlisted tools fall back to a plain blocking call
    assert by_name["get_weather"].info.flags == ToolFlag.NONE
    assert not _has_run_context_param(by_name["get_weather"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed_tools", "expected"),
    [(None, ["a", "b"]), (["a"], ["a"]), ([], [])],
)
async def test_http_server_allowed_tools_filter(
    allowed_tools: list[str] | None, expected: list[str]
) -> None:
    server = MCPServerHTTP("https://example.com/mcp", allowed_tools=allowed_tools)
    server._client = _FakeClient(["a", "b"])  # type: ignore[assignment]

    tools = await server.list_tools()

    assert [t.info.name for t in tools] == expected


@pytest.mark.asyncio
async def test_setup_applies_per_tool_options() -> None:
    ts = MCPToolset(
        id="m",
        mcp_server=_FakeMCPServer(["get_weather", "book_flight"]),
        tool_options={
            "book_flight": MCPToolOptions(
                flags=ToolFlag.CANCELLABLE, on_duplicate="confirm", report_progress=True
            ),
        },
    )
    await ts.setup()

    by_name = {t.info.name: t for t in ts._tools}
    assert ToolFlag.CANCELLABLE in by_name["book_flight"].info.flags
    assert by_name["book_flight"].info.on_duplicate == "confirm"
    assert _has_run_context_param(by_name["book_flight"])

    assert by_name["get_weather"].info.flags == ToolFlag.NONE
    assert not _has_run_context_param(by_name["get_weather"])

    assert has_cancellable_tool(ts.tools)


@pytest.mark.asyncio
async def test_setup_default_is_all_blocking() -> None:
    ts = MCPToolset(id="m", mcp_server=_FakeMCPServer(["get_weather", "book_flight"]))
    await ts.setup()

    assert len(ts._tools) == 2
    assert not has_cancellable_tool(ts.tools)


@pytest.mark.asyncio
async def test_list_tools_caches_raw_fetch() -> None:
    server = _FakeMCPServer(["echo"])

    await server.list_tools()
    await server.list_tools()
    assert server._client.list_tools_calls == 1  # raw descriptors cached

    server.invalidate_cache()
    await server.list_tools()
    assert server._client.list_tools_calls == 2  # re-fetched after invalidation


@pytest.mark.asyncio
async def test_list_tools_rebuilds_per_options() -> None:
    server = _FakeMCPServer(["echo"])

    blocking = await server.list_tools()
    cancellable = await server.list_tools(
        tool_options={"echo": MCPToolOptions(flags=ToolFlag.CANCELLABLE, report_progress=True)}
    )

    assert blocking[0] is not cancellable[0]
    assert ToolFlag.CANCELLABLE not in blocking[0].info.flags
    assert ToolFlag.CANCELLABLE in cancellable[0].info.flags


@pytest.mark.asyncio
async def test_a_connect_nobody_waits_for_is_stopped_rather_than_finished(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling the caller of initialize() used to cancel the connect's own future, and the
    connect then failed setting a result on it."""
    import asyncio
    import contextlib

    from livekit.agents.llm import mcp as mcp_module

    handshaking = asyncio.Event()
    answer = asyncio.Event()

    class _SlowSession:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> _SlowSession:
            return self

        async def __aexit__(self, *exc: Any) -> None:
            pass

        async def initialize(self) -> None:
            handshaking.set()
            # the server answers regardless of whether anyone is still waiting
            await asyncio.shield(answer.wait())

    class _Server(MCPServer):
        def __init__(self) -> None:
            super().__init__(client_session_timeout_seconds=5)

        @contextlib.asynccontextmanager
        async def client_streams(self):  # type: ignore[no-untyped-def,override]
            yield (None, None)

    monkeypatch.setattr(mcp_module, "ClientSession", _SlowSession)
    server = _Server()
    connecting = asyncio.create_task(server.initialize())
    await asyncio.wait_for(handshaking.wait(), timeout=5)
    connecting.cancel()
    answer.set()
    with contextlib.suppress(asyncio.CancelledError):
        await connecting

    client_task = server._client_task
    assert client_task is not None
    await asyncio.wait([client_task], timeout=5)
    assert client_task.cancelled() or client_task.exception() is None
    assert not server.initialized


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", ["first", "second"])
async def test_a_caller_giving_up_leaves_the_connect_to_the_one_still_waiting(
    monkeypatch: pytest.MonkeyPatch, cancelled: str
) -> None:
    """Two callers share one connect, so cancelling either must not fail the other."""
    import asyncio
    import contextlib

    from livekit.agents.llm import mcp as mcp_module

    handshaking = asyncio.Event()
    answer = asyncio.Event()

    class _SlowSession:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> _SlowSession:
            return self

        async def __aexit__(self, *exc: Any) -> None:
            pass

        async def initialize(self) -> None:
            handshaking.set()
            await answer.wait()

    class _Server(MCPServer):
        def __init__(self) -> None:
            super().__init__(client_session_timeout_seconds=5)

        @contextlib.asynccontextmanager
        async def client_streams(self):  # type: ignore[no-untyped-def,override]
            yield (None, None)

    monkeypatch.setattr(mcp_module, "ClientSession", _SlowSession)
    server = _Server()
    first = asyncio.create_task(server.initialize())
    await asyncio.wait_for(handshaking.wait(), timeout=5)
    second = asyncio.create_task(server.initialize())
    await asyncio.sleep(0)

    gives_up, stays = (first, second) if cancelled == "first" else (second, first)
    gives_up.cancel()
    with pytest.raises(asyncio.CancelledError):
        await gives_up

    answer.set()
    await asyncio.wait_for(stays, timeout=5)
    assert server.initialized
    await server.aclose()


@pytest.mark.asyncio
async def test_a_cancelled_call_propagates() -> None:
    """Cancelling a tool call raises CancelledError.

    MCP SDK 2 sends ``notifications/cancelled`` when the task awaiting
    ``ClientSession.call_tool`` is cancelled. This wrapper used to synthesize
    that notification from the private ``_request_id`` attribute, which v2 removed.
    """
    import asyncio

    calling = asyncio.Event()
    sent: list[Any] = []

    class _HangingClient(_FakeClient):
        async def call_tool(self, name: str, arguments: Any, **kwargs: Any) -> Any:
            calling.set()
            await asyncio.Event().wait()

        async def send_notification(self, notification: Any) -> None:
            sent.append(notification)

    server = _FakeMCPServer()
    server._client = _HangingClient(["echo"])  # type: ignore[assignment]
    tool = _build_mcp_tool(server, MCPToolOptions())

    call = asyncio.create_task(tool({}))
    await asyncio.wait_for(calling.wait(), timeout=5)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call

    assert sent == []


@pytest.mark.asyncio
async def test_list_tools_follows_pagination_cursors() -> None:
    """MCPServer._list_raw_tools follows next_cursor until exhausted and caches all pages."""
    import mcp.types

    pages: dict[str | None, tuple[list[str], str | None]] = {
        None: (["get_weather"], "page-2"),
        "page-2": (["get_time"], "page-3"),
        "page-3": (["get_news"], None),
    }

    class _PagedClient:
        def __init__(self) -> None:
            self.requested_cursors: list[str | None] = []

        async def list_tools(
            self,
            *,
            params: mcp.types.PaginatedRequestParams | None = None,
        ) -> Any:
            cursor = params.cursor if params is not None else None
            self.requested_cursors.append(cursor)
            names, next_cursor = pages[cursor]
            result = _FakeListToolsResult(names)
            result.next_cursor = next_cursor  # type: ignore[attr-defined]
            return result

    server = _FakeMCPServer()
    client = _PagedClient()
    server._client = client  # type: ignore[assignment]

    tools = await server.list_tools()
    assert [t.info.name for t in tools] == ["get_weather", "get_time", "get_news"]
    assert client.requested_cursors == [None, "page-2", "page-3"]

    # Second call uses cached full list without re-paginating
    tools_cached = await server.list_tools()
    assert [t.info.name for t in tools_cached] == ["get_weather", "get_time", "get_news"]
    assert len(client.requested_cursors) == 3

    # MCPToolset.setup() exposes tools from all pages
    server.invalidate_cache()
    ts = MCPToolset(id="paged", mcp_server=server)
    await ts.setup()
    assert [t.info.name for t in ts.tools] == ["get_weather", "get_time", "get_news"]


@pytest.mark.asyncio
async def test_list_tools_treats_empty_string_cursor_as_continuation() -> None:
    """An empty-string next_cursor is a valid opaque MCP cursor; only None terminates."""
    import mcp.types

    pages: dict[str | None, tuple[list[str], str | None]] = {
        None: (["first_tool"], ""),
        "": (["second_tool"], None),
    }

    class _EmptyCursorClient:
        def __init__(self) -> None:
            self.requested_cursors: list[str | None] = []

        async def list_tools(
            self,
            *,
            params: mcp.types.PaginatedRequestParams | None = None,
        ) -> Any:
            cursor = params.cursor if params is not None else None
            self.requested_cursors.append(cursor)
            names, next_cursor = pages[cursor]
            result = _FakeListToolsResult(names)
            result.next_cursor = next_cursor  # type: ignore[attr-defined]
            return result

    server = _FakeMCPServer()
    client = _EmptyCursorClient()
    server._client = client  # type: ignore[assignment]

    tools = await server.list_tools()
    assert [t.info.name for t in tools] == ["first_tool", "second_tool"]
    assert client.requested_cursors == [None, ""]


@pytest.mark.asyncio
async def test_list_tools_stops_on_repeated_pagination_cursor() -> None:
    """A misbehaving MCP server repeating a cursor must not cause an infinite loop."""
    import mcp.types

    class _LoopingClient:
        def __init__(self) -> None:
            self.calls = 0

        async def list_tools(
            self,
            *,
            params: mcp.types.PaginatedRequestParams | None = None,
        ) -> Any:
            self.calls += 1
            result = _FakeListToolsResult([f"tool_{self.calls}"])
            result.next_cursor = "same-cursor"  # type: ignore[attr-defined]
            return result

    server = _FakeMCPServer()
    client = _LoopingClient()
    server._client = client  # type: ignore[assignment]

    tools = await server.list_tools()
    assert [t.info.name for t in tools] == ["tool_1", "tool_2"]
    assert client.calls == 2


@pytest.mark.asyncio
async def test_list_tools_does_not_cache_partial_pages_on_error() -> None:
    """If fetching a subsequent page fails, the cache remains dirty for retry."""
    import mcp.types

    class _FlakyPagedClient:
        def __init__(self) -> None:
            self.failed_once = False

        async def list_tools(
            self,
            *,
            params: mcp.types.PaginatedRequestParams | None = None,
        ) -> Any:
            cursor = params.cursor if params is not None else None
            if cursor is None:
                result = _FakeListToolsResult(["page1_tool"])
                result.next_cursor = "page-2"  # type: ignore[attr-defined]
                return result
            if not self.failed_once:
                self.failed_once = True
                raise RuntimeError("transient page 2 failure")
            result = _FakeListToolsResult(["page2_tool"])
            result.next_cursor = None  # type: ignore[attr-defined]
            return result

    server = _FakeMCPServer()
    server._client = _FlakyPagedClient()  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="transient page 2 failure"):
        await server.list_tools()

    tools = await server.list_tools()
    assert [t.info.name for t in tools] == ["page1_tool", "page2_tool"]


@pytest.mark.asyncio
async def test_list_tools_pagination_over_real_mcp_session() -> None:
    """End-to-end check against a real mcp.server.lowlevel.Server with paginated tools/list."""
    import contextlib

    import anyio
    import mcp.types as mcp_types
    from mcp.server.lowlevel import Server

    page_map: dict[str | None, tuple[str, str | None]] = {
        None: ("get_weather", "page-2"),
        "page-2": ("get_time", "page-3"),
        "page-3": ("get_news", None),
    }

    async def handle_list_tools(ctx: Any, params: Any) -> mcp_types.ListToolsResult:
        cursor = params.cursor if params else None
        name, next_cursor = page_map[cursor]
        tool = mcp_types.Tool(
            name=name,
            description=name,
            input_schema={"type": "object", "properties": {}},
        )
        return mcp_types.ListToolsResult(tools=[tool], next_cursor=next_cursor)

    lowlevel_server = Server("paged-test", on_list_tools=handle_list_tools)

    class _InMemoryMCPServer(MCPServer):
        def __init__(self) -> None:
            super().__init__(client_session_timeout_seconds=5)

        @contextlib.asynccontextmanager
        async def client_streams(self):  # type: ignore[no-untyped-def,override]
            c2s_send, c2s_recv = anyio.create_memory_object_stream[Any](16)
            s2c_send, s2c_recv = anyio.create_memory_object_stream[Any](16)
            async with anyio.create_task_group() as tg:

                async def _run_server() -> None:
                    await lowlevel_server.run(
                        c2s_recv,
                        s2c_send,
                        lowlevel_server.create_initialization_options(),
                    )

                tg.start_soon(_run_server)
                try:
                    yield (s2c_recv, c2s_send)
                finally:
                    await c2s_send.aclose()
                    await s2c_recv.aclose()
                    tg.cancel_scope.cancel()

    server = _InMemoryMCPServer()
    await server.initialize()
    try:
        tools = await server.list_tools()
        assert [t.info.name for t in tools] == ["get_weather", "get_time", "get_news"]
    finally:
        await server.aclose()
