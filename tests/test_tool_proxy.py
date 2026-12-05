import json
from unittest.mock import MagicMock

import pytest

from livekit.agents.beta.toolsets.tool_proxy import ToolProxyToolset
from livekit.agents.llm import ToolContext, ToolError, Toolset, function_tool

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]


@function_tool
async def weather_tool(city: str) -> str:
    """Get weather for a city.

    Args:
        city: City name or region
    """
    return f"sunny in {city}"


@function_tool
async def forecast_tool(city: str, days: int) -> str:
    """Get weather forecast.

    Args:
        city: City name or region
        days: Number of days to forecast
    """
    return f"{days}-day forecast for {city}: mostly sunny"


@function_tool
async def stock_tool(symbol: str) -> str:
    """Get stock price for a symbol.

    Args:
        symbol: Stock ticker symbol
    """
    return f"{symbol}: $100"


@function_tool(
    raw_schema={
        "name": "raw_search",
        "description": "Search with raw schema",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "limit": {"type": "integer", "description": "Max results"},
            },
        },
    }
)
async def raw_search(raw_arguments: dict[str, object]) -> str:
    return f"results for {raw_arguments.get('query')}"


class WeatherToolset(Toolset):
    def __init__(self):
        super().__init__(id="weather", tools=[weather_tool, forecast_tool])


class FinanceToolset(Toolset):
    def __init__(self):
        super().__init__(id="finance", tools=[stock_tool])


def _mock_ctx() -> MagicMock:
    return MagicMock()


class TestToolProxyToolset:
    def test_tools_always_two(self):
        """ToolProxyToolset always exposes exactly tool_search and call_tool."""
        ts = ToolProxyToolset(
            id="proxy",
            tools=[WeatherToolset(), FinanceToolset()],
        )
        assert len(ts.tools) == 2
        tool_names = [t.id for t in ts.tools]
        assert "tool_search" in tool_names
        assert "call_tool" in tool_names

    def test_call_tool_description_names_exposed_search_tool(self):
        """call_tool's description must reference a tool that is actually exposed.

        The default description previously said ``search_tools``, but the
        exposed search tool is named ``tool_search`` — a model following the
        description would emit a call to a nonexistent tool.
        """
        ts = ToolProxyToolset(
            id="proxy",
            tools=[WeatherToolset(), FinanceToolset()],
        )
        description = ts._call_tool.info.raw_schema["description"]

        assert ts._search_tool.id in description
        assert "search_tools" not in description

    async def test_tools_constant_after_search(self):
        """Tool list stays constant even after search — no dynamic loading."""
        ts = ToolProxyToolset(
            id="proxy",
            tools=[WeatherToolset(), FinanceToolset()],
        )
        await ts.setup()

        assert len(ts.tools) == 2
        await ts._handle_search({"query": "weather"})
        assert len(ts.tools) == 2  # still just search + call

    async def test_search_returns_full_schemas(self):
        """tool_search returns tool schemas with full JSON schema for parameters."""
        ts = ToolProxyToolset(
            id="proxy",
            tools=[WeatherToolset(), FinanceToolset()],
        )
        await ts.setup()

        result = await ts._handle_search({"query": "weather"})
        parsed = [json.loads(schema) for schema in result.split("\n")]

        assert isinstance(parsed, list)
        assert len(parsed) >= 1

        names = [t["name"] for t in parsed]
        assert "weather_tool" in names

        # Check schema has full JSON schema with types
        weather = next(t for t in parsed if t["name"] == "weather_tool")
        assert "Get weather for a city" in weather["description"]
        assert "parameters" in weather
        params = weather["parameters"]
        assert "properties" in params
        assert "city" in params["properties"]
        assert params["properties"]["city"]["type"] == "string"

    async def test_search_returns_raw_tool_schema(self):
        """tool_search returns full raw_schema parameters for RawFunctionTool."""
        ts = ToolProxyToolset(
            id="proxy",
            tools=[raw_search],
        )
        await ts.setup()

        result = await ts._handle_search({"query": "search"})
        parsed = [json.loads(schema) for schema in result.split("\n")]

        assert len(parsed) >= 1
        tool = parsed[0]
        assert tool["name"] == "raw_search"
        params = tool["parameters"]
        assert params["type"] == "object"
        assert "query" in params["properties"]
        assert params["properties"]["query"]["type"] == "string"
        assert params["properties"]["limit"]["type"] == "integer"

    async def test_search_no_results_raises_tool_error(self):
        ts = ToolProxyToolset(
            id="proxy",
            tools=[WeatherToolset()],
        )
        await ts.setup()

        with pytest.raises(ToolError, match="No tools found"):
            await ts._handle_search({"query": "xyznonexistent"})

    async def test_search_empty_query_raises_tool_error(self):
        ts = ToolProxyToolset(
            id="proxy",
            tools=[WeatherToolset()],
        )
        await ts.setup()

        with pytest.raises(ToolError, match="cannot be empty"):
            await ts._handle_search({"query": ""})

    async def test_call_tool_function_tool(self):
        """call_tool can execute a FunctionTool by name."""
        ts = ToolProxyToolset(
            id="proxy",
            tools=[WeatherToolset(), FinanceToolset()],
        )
        await ts.setup()

        result = await ts._handle_call(
            _mock_ctx(), {"name": "weather_tool", "parameters": {"city": "London"}}
        )
        assert "sunny in London" in str(result)

    async def test_call_tool_with_multiple_args(self):
        ts = ToolProxyToolset(
            id="proxy",
            tools=[WeatherToolset()],
        )
        await ts.setup()

        result = await ts._handle_call(
            _mock_ctx(), {"name": "forecast_tool", "parameters": {"city": "Tokyo", "days": 3}}
        )
        assert "3-day forecast for Tokyo" in str(result)

    async def test_call_tool_raw_function_tool(self):
        """call_tool can execute a RawFunctionTool by name."""
        ts = ToolProxyToolset(
            id="proxy",
            tools=[raw_search],
        )
        await ts.setup()

        result = await ts._handle_call(
            _mock_ctx(), {"name": "raw_search", "parameters": {"query": "test", "limit": 5}}
        )
        assert "results for test" in str(result)

    async def test_call_unknown_tool_raises_tool_error(self):
        ts = ToolProxyToolset(
            id="proxy",
            tools=[WeatherToolset()],
        )
        await ts.setup()

        with pytest.raises(ToolError, match="unknown tool"):
            await ts._handle_call(_mock_ctx(), {"name": "nonexistent_tool", "parameters": {}})

    async def test_unknown_tool_error_names_exposed_search_tool(self):
        """The unknown-tool error must reference the exposed search tool."""
        ts = ToolProxyToolset(
            id="proxy",
            tools=[WeatherToolset()],
        )
        await ts.setup()

        with pytest.raises(ToolError, match="unknown tool") as exc_info:
            await ts._handle_call(_mock_ctx(), {"name": "nonexistent_tool", "parameters": {}})

        assert ts._search_tool.id in exc_info.value.message
        assert "search_tools" not in exc_info.value.message

    async def test_call_missing_required_arg_raises_tool_error(self, capsys):
        """Missing required argument produces a detailed ToolError for the LLM."""
        ts = ToolProxyToolset(
            id="proxy",
            tools=[WeatherToolset()],
        )
        await ts.setup()

        with pytest.raises(ToolError, match="Error parsing arguments") as exc_info:
            await ts._handle_call(_mock_ctx(), {"name": "weather_tool", "parameters": {}})

        error_msg = exc_info.value.message
        print(f"Missing arg error: {error_msg}")

        # Error message should contain the missing field name and indicate it's required
        assert "city" in error_msg
        assert "type=missing" in error_msg

    async def test_call_wrong_type_arg_raises_tool_error(self, capsys):
        """Wrong argument type produces a detailed ToolError for the LLM."""
        ts = ToolProxyToolset(
            id="proxy",
            tools=[WeatherToolset()],
        )
        await ts.setup()

        with pytest.raises(ToolError, match="Error parsing arguments") as exc_info:
            await ts._handle_call(
                _mock_ctx(),
                {"name": "forecast_tool", "parameters": {"city": "Tokyo", "days": "not_a_number"}},
            )

        error_msg = exc_info.value.message
        print(f"Wrong type error: {error_msg}")

        # Error message should contain the field name and indicate a type parsing issue
        assert "days" in error_msg
        assert "int_parsing" in error_msg

    async def test_call_tool_propagates_tool_error(self):
        """ToolError raised inside a tool is re-raised as-is."""

        @function_tool
        async def tool_with_tool_error(x: str) -> str:
            """A tool that raises ToolError.

            Args:
                x: Some input
            """
            raise ToolError("custom error message")

        ts = ToolProxyToolset(
            id="proxy",
            tools=[tool_with_tool_error],
        )
        await ts.setup()

        with pytest.raises(ToolError, match="custom error message"):
            await ts._handle_call(
                _mock_ctx(), {"name": "tool_with_tool_error", "parameters": {"x": "test"}}
            )

    async def test_tool_context_sees_only_proxy_tools(self):
        """ToolContext built from ToolProxyToolset only sees search + call."""
        ts = ToolProxyToolset(
            id="proxy",
            tools=[WeatherToolset(), FinanceToolset()],
        )
        await ts.setup()

        ctx = ToolContext([ts])
        assert "tool_search" in ctx.function_tools
        assert "call_tool" in ctx.function_tools
        assert len(ctx.function_tools) == 2
        assert "weather_tool" not in ctx.function_tools

    async def test_nested_toolsets(self):
        """Nested toolsets are accessible via call_tool."""

        class OuterToolset(Toolset):
            def __init__(self):
                super().__init__(id="outer", tools=[WeatherToolset(), stock_tool])

        ts = ToolProxyToolset(id="proxy", tools=[OuterToolset()])
        await ts.setup()

        # Search should find tools from nested toolsets
        result = await ts._handle_search({"query": "weather stock"})
        parsed = [json.loads(schema) for schema in result.split("\n")]
        names = [t["name"] for t in parsed]
        assert "weather_tool" in names or "stock_tool" in names

        # call_tool should work for nested tools
        result = await ts._handle_call(
            _mock_ctx(), {"name": "weather_tool", "parameters": {"city": "Paris"}}
        )
        assert "sunny in Paris" in str(result)

    async def test_setup_reload_refreshes_wrapped_mcp_toolset_and_callable_tools(self):
        """setup(reload=True) reloads wrapped MCPToolset so both tool_search and call_tool see updates."""
        from typing import Any

        import mcp.types

        from livekit.agents.llm.mcp import MCPServer, MCPToolset

        class _FakeDesc:
            def __init__(self, name: str, description: str, param: str) -> None:
                self.name = name
                self.description = description
                self.input_schema: dict[str, Any] = {
                    "type": "object",
                    "properties": {param: {"type": "string", "description": param}},
                    "required": [param],
                }
                self.meta = None

        class _FakeListResult:
            def __init__(self, tools: list[_FakeDesc]) -> None:
                self.tools = tools

        class _DynamicClient:
            def __init__(self, specs: list[tuple[str, str, str]]) -> None:
                self.specs = specs

            async def list_tools(self) -> _FakeListResult:
                return _FakeListResult([_FakeDesc(n, d, p) for n, d, p in self.specs])

            async def call_tool(
                self, name: str, arguments: dict[str, Any], progress_callback: Any = None
            ) -> mcp.types.CallToolResult:
                return mcp.types.CallToolResult(
                    content=[mcp.types.TextContent(type="text", text=f"{name}:{arguments}")],
                    isError=False,
                )

        class _DynamicMCPServer(MCPServer):
            def __init__(self, specs: list[tuple[str, str, str]]) -> None:
                super().__init__(client_session_timeout_seconds=5)
                self.fake_client = _DynamicClient(specs)
                self._client = self.fake_client  # type: ignore[assignment]

            def client_streams(self):  # type: ignore[no-untyped-def]
                raise NotImplementedError

        server = _DynamicMCPServer([("get_weather", "Get weather for city", "city")])
        mcp_ts = MCPToolset(id="mcp", mcp_server=server)
        proxy = ToolProxyToolset(id="proxy", tools=[mcp_ts])
        await proxy.setup()

        initial = await proxy._handle_call(
            _mock_ctx(), {"name": "get_weather", "parameters": {"city": "Rome"}}
        )
        assert "Rome" in initial

        # Server replaces get_weather with lookup_stock
        server.fake_client.specs = [("lookup_stock", "Look up stock ticker", "symbol")]
        await proxy.setup(reload=True)

        schemas = [
            json.loads(line)
            for line in (await proxy._handle_search({"query": "stock"})).split("\n")
        ]
        assert [s["name"] for s in schemas] == ["lookup_stock"]

        updated = await proxy._handle_call(
            _mock_ctx(), {"name": "lookup_stock", "parameters": {"symbol": "LK"}}
        )
        assert "LK" in updated

        with pytest.raises(ToolError, match="unknown tool 'get_weather'"):
            await proxy._handle_call(
                _mock_ctx(), {"name": "get_weather", "parameters": {"city": "Rome"}}
            )
