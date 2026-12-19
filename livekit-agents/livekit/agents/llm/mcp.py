# mypy: disable-error-code=unused-ignore

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from typing_extensions import Self, TypedDict

from ..log import logger

try:
    import httpx2
    import mcp.types
    from mcp import ClientSession, stdio_client
    from mcp.client._transport import TransportStreams
    from mcp.client.sse import sse_client
    from mcp.client.stdio import StdioServerParameters
    from mcp.client.streamable_http import streamable_http_client
    from mcp.shared.dispatcher import ProgressFnT
    from mcp.shared.exceptions import MCPError
except ImportError as e:
    raise ImportError(
        "The 'mcp' package is required to run the MCP server integration but is not installed.\n"
        "To fix this, install the optional dependency: pip install 'livekit-agents[mcp]'"
    ) from e


from ..voice.events import RunContext
from .async_toolset import AsyncToolset
from .tool_context import (
    DuplicateMode,
    DuplicateScope,
    RawFunctionTool,
    ToolError,
    ToolFlag,
    function_tool,
    get_function_info,
    get_raw_function_info,
    is_function_tool,
    is_raw_function_tool,
)

MCPTool = RawFunctionTool


class MCPToolOptions(TypedDict, total=False):
    """Per-tool behavior for MCP tools exposed by an :class:`MCPToolset`."""

    flags: ToolFlag
    """Flags passed to the @function_tool decorator, e.g. ToolFlag.CANCELLABLE."""

    on_duplicate: DuplicateMode
    """Behavior when a tool is called multiple times in the same context."""

    duplicate_scope: DuplicateScope
    """What counts as a duplicate, e.g. ``"name_and_args"`` to compare arguments too."""

    report_progress: bool
    """Whether to forward the tool's progress notifications to ctx.update()."""


# default for tools not listed in tool_options
_DEFAULT_TOOL_OPTIONS: MCPToolOptions = {
    "flags": ToolFlag.NONE,
    "on_duplicate": "allow",
    "duplicate_scope": "name",
    "report_progress": False,
}


def _resolve_tool_options(config: MCPToolOptions | None = None) -> MCPToolOptions:
    """Fill in defaults for missing keys."""
    if config is None:
        return MCPToolOptions(**_DEFAULT_TOOL_OPTIONS)
    return MCPToolOptions(**{**_DEFAULT_TOOL_OPTIONS, **config})


@dataclass
class MCPToolResultContext:
    """Context passed to an MCPToolResultResolver callback."""

    tool_name: str
    arguments: dict[str, Any]
    result: mcp.types.CallToolResult


MCPToolResultResolver = Callable[[MCPToolResultContext], Any | Awaitable[Any]]


def _default_tool_result_resolver(ctx: MCPToolResultContext) -> str:
    # TODO(theomonnom): handle images & binary messages
    if len(ctx.result.content) == 1:
        return str(ctx.result.content[0].model_dump_json(by_alias=True))
    elif len(ctx.result.content) > 1:
        return json.dumps(
            [item.model_dump(by_alias=True) for item in ctx.result.content], ensure_ascii=False
        )

    raise ToolError(
        f"Tool '{ctx.tool_name}' completed without producing a result. "
        "This might indicate an issue with internal processing."
    )


class MCPServer(ABC):
    def __init__(
        self,
        *,
        client_session_timeout_seconds: float,
        tool_result_resolver: MCPToolResultResolver | None = None,
    ) -> None:
        self._client: ClientSession | None = None
        self._read_timeout = client_session_timeout_seconds
        self._tool_result_resolver: MCPToolResultResolver = (
            tool_result_resolver or _default_tool_result_resolver
        )

        self._cache_dirty = True
        self._raw_tools: list[mcp.types.Tool] | None = None

        self._client_task: asyncio.Task[None] | None = None
        self._closing_ev = asyncio.Event()
        self._ready_fut: asyncio.Future[None] | None = None
        self._ready_waiters = 0

    @property
    def initialized(self) -> bool:
        return self._client is not None

    def invalidate_cache(self) -> None:
        self._cache_dirty = True

    async def initialize(self) -> None:
        # a detected disconnect clears `_client` at once, but `_run_client` still has to wake and
        # unwind. Its `_ready_fut` already succeeded, so joining it would report a connection that
        # does not exist. Wait for that cleanup and connect afresh instead.
        while (
            self._client_task
            and self._ready_fut
            and self._client is None
            and self._ready_fut.done()
            and not self._client_task.done()
        ):
            await asyncio.wait([self._client_task])

        if self._client_task and self._ready_fut and not self._client_task.done():
            logger.warning("MCPServer is already initializing")
        else:
            self._ready_fut = asyncio.Future[None]()
            self._client_task = asyncio.create_task(
                self._run_client(self._ready_fut), name=f"{type(self).__name__}._run_client"
            )
            self._ready_waiters = 0

        ready_fut, client_task = self._ready_fut, self._client_task
        self._ready_waiters += 1
        try:
            # shielded, so a caller that gives up doesn't cancel the future the others wait on
            await asyncio.shield(ready_fut)
        except asyncio.CancelledError:
            # stop the connect only once the last caller waiting for it has given up
            if self._ready_waiters == 1 and not ready_fut.done():
                client_task.cancel()
            raise
        finally:
            # a caller of an earlier attempt must not touch the count of the current one
            if ready_fut is self._ready_fut:
                self._ready_waiters -= 1

    async def _run_client(self, ready_fut: asyncio.Future[None]) -> None:
        try:
            async with self.client_streams() as streams:
                receive_stream, send_stream = streams[0], streams[1]
                async with ClientSession(
                    receive_stream,
                    send_stream,
                    read_timeout_seconds=self._read_timeout or None,
                ) as client:
                    await client.initialize()
                    self._client = client
                    if not ready_fut.done():
                        ready_fut.set_result(None)

                    await self._closing_ev.wait()
        except BaseException as e:
            if not ready_fut.done():
                if isinstance(e, asyncio.CancelledError):
                    ready_fut.cancel()  # nobody is waiting for it any more
                else:
                    ready_fut.set_exception(e)  # raising from `await initialize()`
            else:
                if isinstance(e, Exception):
                    logger.exception("MCP client connection failed with unexpected error")
                raise
        finally:
            self._client = None
            self._raw_tools = None
            self._closing_ev.clear()

    def _on_connection_closed(self, client: ClientSession) -> None:
        """Record that the transport behind ``client`` is gone (e.g. the server process exited).

        Stops reporting as initialized and wakes ``_run_client``, which is parked waiting for a
        close request and would otherwise never notice, so it unwinds and cleans up.

        Only the first caller to see the death does this. A later failure from a call that was
        already in flight must not touch a newer connection, nor leave ``_closing_ev`` set for the
        next ``initialize()`` to trip over.
        """
        if self._client is not client:
            return

        self._client = None
        self._raw_tools = None
        self._closing_ev.set()

    async def _list_raw_tools(self) -> list[mcp.types.Tool]:
        client = self._client
        if client is None:
            raise RuntimeError("MCPServer isn't initialized")

        if not self._cache_dirty and self._raw_tools is not None:
            return self._raw_tools

        try:
            result = await client.list_tools()
        except MCPError as e:
            if e.code != mcp.types.CONNECTION_CLOSED:
                raise
            self._on_connection_closed(client)
            raise RuntimeError(
                "MCPServer connection closed: internal service is unavailable. "
                "Please check that the MCPServer is still running."
            ) from None
        self._raw_tools = result.tools
        self._cache_dirty = False
        return self._raw_tools

    async def list_tools(
        self, *, tool_options: dict[str, MCPToolOptions] | None = None
    ) -> list[MCPTool]:
        options = tool_options or {}
        return [
            self._make_function_tool(
                tool.name,
                tool.description,
                tool.input_schema,
                tool.meta,
                options=_resolve_tool_options(options.get(tool.name)),
            )
            for tool in await self._list_raw_tools()
        ]

    def _make_function_tool(
        self,
        name: str,
        description: str | None,
        input_schema: dict[str, Any],
        meta: dict[str, Any] | None,
        *,
        options: MCPToolOptions,
    ) -> MCPTool:
        async def _resolve(
            tool_result: mcp.types.CallToolResult, raw_arguments: dict[str, Any]
        ) -> Any:
            if tool_result.is_error:
                error_str = "\n".join(
                    part.text if hasattr(part, "text") else str(part)
                    for part in tool_result.content
                )
                raise ToolError(error_str)

            ctx = MCPToolResultContext(tool_name=name, arguments=raw_arguments, result=tool_result)
            resolved = self._tool_result_resolver(ctx)
            if asyncio.iscoroutine(resolved):
                resolved = await resolved
            return resolved

        if options["report_progress"]:
            # forward MCP progress as ctx.update(); the first update frees the reply loop
            async def _tool_called_nonblocking(
                ctx: RunContext, raw_arguments: dict[str, Any]
            ) -> Any:
                if self._client is None:
                    raise ToolError(
                        "Tool invocation failed: internal service is unavailable. "
                        "Please check that the MCPServer is still running."
                    )

                async def _on_progress(
                    progress: float, total: float | None, message: str | None
                ) -> None:
                    if not message:
                        return
                    logger.debug(
                        "MCPTool progress",
                        extra={
                            "tool_name": name,
                            "progress": progress,
                            "total": total,
                            "lk.pii.progress_message": message,
                        },
                    )
                    await ctx.update(message)

                tool_result = await self._call_tool(
                    name, raw_arguments, progress_callback=_on_progress
                )
                return await _resolve(tool_result, raw_arguments)

            impl: Callable[..., Awaitable[Any]] = _tool_called_nonblocking
        else:

            async def _tool_called(raw_arguments: dict[str, Any]) -> Any:
                # in case the tool is called after the MCPServer aclose.
                if self._client is None:
                    raise ToolError(
                        "Tool invocation failed: internal service is unavailable. "
                        "Please check that the MCPServer is still running."
                    )

                tool_result = await self._call_tool(name, raw_arguments)
                return await _resolve(tool_result, raw_arguments)

            impl = _tool_called

        raw_schema = {
            "name": name,
            "description": description,
            "parameters": input_schema,
        }
        if meta:
            raw_schema["meta"] = meta

        return function_tool(
            impl,
            raw_schema=raw_schema,
            flags=options["flags"],
            on_duplicate=options["on_duplicate"],
            duplicate_scope=options["duplicate_scope"],
        )

    async def _call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        progress_callback: ProgressFnT | None = None,
    ) -> mcp.types.CallToolResult:
        """Call a tool.

        Cancelling the task awaiting ``call_tool`` is enough: MCP SDK 2 sends
        ``notifications/cancelled`` for that request itself. v1 did not, and the
        private ``ClientSession._request_id`` used to synthesize the notification
        is gone.
        """
        client = self._client
        assert client is not None
        try:
            result = await client.call_tool(name, arguments, progress_callback=progress_callback)
        except MCPError as e:
            if e.code != mcp.types.CONNECTION_CLOSED:
                raise
            self._on_connection_closed(client)
            raise ToolError(
                "Tool invocation failed: internal service is unavailable. "
                "Please check that the MCPServer is still running."
            ) from None
        if not isinstance(result, mcp.types.CallToolResult):
            raise ToolError(
                f"Tool '{name}' returned an unexpected MCP result ({type(result).__name__})."
            )
        return result

    async def aclose(self) -> None:
        self._closing_ev.set()
        try:
            if self._client_task:
                await self._client_task
                self._client_task = None
        finally:
            self._closing_ev.clear()

    @abstractmethod
    def client_streams(self) -> AbstractAsyncContextManager[TransportStreams]: ...


class MCPServerHTTP(MCPServer):
    """
    HTTP-based MCP server with configurable transport type and tool filtering.

    Args:
        url: The URL of the MCP server
        transport_type: Explicit transport type - "sse" or "streamable_http".
            If None, transport type is auto-detected from URL path:
            - URLs ending with 'sse' use Server-Sent Events (SSE) transport
            - URLs ending with 'mcp' use streamable HTTP transport
            - For other URLs, defaults to SSE transport for backward compatibility
        allowed_tools: Optional list of tool names to filter. If provided, only
            tools whose names are in this list will be available, and an empty list
            makes none available. If None, all tools from the server will be available.
        headers: Optional HTTP headers to include in requests
        timeout: Connection timeout in seconds (default: 5)
        sse_read_timeout: SSE read timeout in seconds (default: 300)
        client_session_timeout_seconds: Client session timeout in seconds (default: 5)

    Note: SSE transport is being deprecated in favor of streamable HTTP transport.
    See: https://github.com/modelcontextprotocol/modelcontextprotocol/pull/206
    """

    def __init__(
        self,
        url: str,
        transport_type: Literal["sse", "streamable_http"] | None = None,
        allowed_tools: list[str] | None = None,
        headers: dict[str, Any] | None = None,
        timeout: float = 5,
        sse_read_timeout: float = 60 * 5,
        client_session_timeout_seconds: float = 5,
        *,
        tool_result_resolver: MCPToolResultResolver | None = None,
    ) -> None:
        super().__init__(
            client_session_timeout_seconds=client_session_timeout_seconds,
            tool_result_resolver=tool_result_resolver,
        )
        self.url = url
        self._headers = headers or {}
        self._timeout = timeout
        self._sse_read_timeout = sse_read_timeout
        self._allowed_tools = set(allowed_tools) if allowed_tools is not None else None

        # Determine transport type: explicit > URL-based detection
        if transport_type is not None:
            if transport_type not in ("sse", "streamable_http"):
                raise ValueError(
                    f"transport_type must be 'sse' or 'streamable_http', got '{transport_type}'"
                )
            self._use_streamable_http = transport_type == "streamable_http"
        else:
            # Fall back to URL-based detection for backward compatibility
            self._use_streamable_http = self._should_use_streamable_http(url)

        self._http_client: httpx2.AsyncClient | None = None

    @property
    def headers(self) -> dict[str, Any]:
        return self._headers

    @headers.setter
    def headers(self, headers: dict[str, Any]) -> None:
        self._headers = headers
        if self._http_client is not None:
            self._http_client.headers = headers

    def _create_http_client(
        self,
        headers: dict[str, Any] | None = None,
        timeout: httpx2.Timeout | None = None,
        auth: httpx2.Auth | None = None,
    ) -> httpx2.AsyncClient:
        # MCP 2 transports take an httpx2 client. Redirects are followed by the
        # transport itself, so follow_redirects stays off, matching
        # mcp.shared._httpx_utils.create_mcp_http_client.
        kwargs: dict[str, Any] = {
            "timeout": timeout
            if timeout is not None
            else httpx2.Timeout(self._timeout, read=self._sse_read_timeout),
            "headers": headers if headers is not None else self._headers,
        }
        if auth is not None:
            kwargs["auth"] = auth
        self._http_client = httpx2.AsyncClient(**kwargs)
        return self._http_client

    def _should_use_streamable_http(self, url: str) -> bool:
        """
        Determine transport type based on URL path (for backward compatibility).

        Returns True for streamable HTTP if URL ends with 'mcp',
        False for SSE if URL ends with 'sse' or for backward compatibility.
        """
        parsed_url = urlparse(url)
        path_lower = parsed_url.path.lower().rstrip("/")
        return path_lower.endswith("/mcp")

    def client_streams(self) -> AbstractAsyncContextManager[TransportStreams]:
        if self._use_streamable_http:

            @asynccontextmanager
            async def _streamable_http_with_client():  # type: ignore[no-untyped-def]
                async with self._create_http_client() as http_client:
                    async with streamable_http_client(
                        url=self.url, http_client=http_client
                    ) as streams:
                        yield streams

            return _streamable_http_with_client()
        else:
            return sse_client(  # type: ignore[no-any-return]
                url=self.url,
                headers=self._headers,
                timeout=self._timeout,
                sse_read_timeout=self._sse_read_timeout,
                httpx_client_factory=self._create_http_client,
            )

    async def list_tools(
        self, *, tool_options: dict[str, MCPToolOptions] | None = None
    ) -> list[MCPTool]:
        """
        List tools from the MCP server, filtered by allowed_tools if specified.
        """
        all_tools = await super().list_tools(tool_options=tool_options)

        # If no filter is set, return all tools
        if self._allowed_tools is None:
            return all_tools

        # Filter tools by name
        return self._filter_tools(all_tools)

    def _filter_tools(self, tools: list[MCPTool]) -> list[MCPTool]:
        """
        Filter tools by allowed_tools if specified.
        """
        if self._allowed_tools is None:
            return tools

        filtered_tools: list[MCPTool] = []
        for tool in tools:
            # Get tool name based on tool type
            if is_function_tool(tool):
                tool_name = get_function_info(tool).name
            elif is_raw_function_tool(tool):
                tool_name = get_raw_function_info(tool).name
            else:
                # Fallback: skip tools we can't identify
                continue

            if tool_name in self._allowed_tools:
                filtered_tools.append(tool)  # type: ignore[arg-type]

        return filtered_tools

    def __repr__(self) -> str:
        transport_type = "streamable_http" if self._use_streamable_http else "sse"
        allowed_str = (
            f", allowed_tools={list(self._allowed_tools)}"
            if self._allowed_tools is not None
            else ""
        )
        return f"MCPServerHTTP(url={self.url}, transport={transport_type}{allowed_str})"


class MCPServerStdio(MCPServer):
    def __init__(
        self,
        command: str,
        args: list[str],
        env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
        client_session_timeout_seconds: float = 5,
        *,
        tool_result_resolver: MCPToolResultResolver | None = None,
    ) -> None:
        super().__init__(
            client_session_timeout_seconds=client_session_timeout_seconds,
            tool_result_resolver=tool_result_resolver,
        )
        self.command = command
        self.args = args
        self.env = env
        self.cwd = cwd

    def client_streams(self) -> AbstractAsyncContextManager[TransportStreams]:
        return stdio_client(  # type: ignore[no-any-return]
            StdioServerParameters(command=self.command, args=self.args, env=self.env, cwd=self.cwd)
        )

    def __repr__(self) -> str:
        return f"MCPServerStdio(command={self.command}, args={self.args}, cwd={self.cwd})"


class MCPToolset(AsyncToolset):
    """A toolset that exposes tools from a Model Context Protocol (MCP) server.

    Wraps an ``MCPServer`` and makes its tools available to an ``Agent``; ``setup()``
    connects to the server and fetches the tools. Per-tool behavior is set with
    :class:`MCPToolOptions` via ``tool_options`` (keyed by tool name); unlisted tools
    are plain blocking calls.

    Example::

        MCPToolset(
            id="mcp",
            mcp_server=MCPServerHTTP(url="...", client_session_timeout_seconds=120),
            tool_options={
                "book_flight": MCPToolOptions(
                    flags=ToolFlag.CANCELLABLE, on_duplicate="confirm", report_progress=True
                ),
            },
        )
    """

    def __init__(
        self,
        *,
        id: str,
        mcp_server: MCPServer,
        tool_options: dict[str, MCPToolOptions] | None = None,
    ) -> None:
        super().__init__(id=id)
        self._mcp_server = mcp_server
        self._tool_options = dict(tool_options or {})
        self._initialized = False
        self._lock = asyncio.Lock()

    async def setup(self, *, reload: bool = False) -> Self:
        """Initialize the MCP server connection and fetch available tools.

        If the MCP server is not yet connected, this will call
        ``MCPServer.initialize()``. Subsequent calls are no-ops unless
        ``reload=True``.

        Args:
            reload: If ``True``, invalidate the tool cache and re-fetch
                tools from the MCP server even if already initialized.
        """
        await super().setup()
        async with self._lock:
            if not reload and self._initialized:
                return self

            if not self._mcp_server.initialized:
                await self._mcp_server.initialize()
            elif reload:
                self._mcp_server.invalidate_cache()

            tools = await self._mcp_server.list_tools(tool_options=self._tool_options)
            self._tools = list(tools)
            self._initialized = True
            return self

    def filter_tools(self, filter_fn: Callable[[MCPTool], bool]) -> Self:
        """Filter the toolset's tools in-place using a predicate."""
        self._tools = [
            tool for tool in self._tools if isinstance(tool, MCPTool) and filter_fn(tool)
        ]
        return self

    async def aclose(self) -> None:
        try:
            await super().aclose()
            await self._mcp_server.aclose()
        finally:
            self._initialized = False
            self._tools = []
