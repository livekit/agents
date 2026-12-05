import pytest

from livekit.agents.beta.toolsets.tool_search import (
    BM25SearchStrategy,
    KeywordSearchStrategy,
    SearchItem,
    SearchStrategy,
    ToolSearchToolset,
    _get_tool_params,
)
from livekit.agents.llm import Tool, ToolContext, Toolset, function_tool

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]


@function_tool
async def weather_tool(city: str) -> str:
    """Get weather for a city"""
    return f"sunny in {city}"


@function_tool
async def forecast_tool(city: str) -> str:
    """Get weather forecast for a city"""
    return f"rain in {city}"


@function_tool
async def stock_tool(symbol: str) -> str:
    """Get stock price for a symbol"""
    return f"{symbol}: $100"


@function_tool
async def search_papers(query: str) -> str:
    """Search academic papers on arxiv"""
    return f"papers about {query}"


@function_tool
async def calculator(expression: str) -> str:
    """Calculate a math expression"""
    return "42"


class WeatherToolset(Toolset):
    def __init__(self):
        super().__init__(id="weather")

    @property
    def tools(self) -> list[Tool | Toolset]:
        return [weather_tool, forecast_tool]


class FinanceToolset(Toolset):
    def __init__(self):
        super().__init__(id="finance")

    @property
    def tools(self) -> list[Tool | Toolset]:
        return [stock_tool]


class AcademicToolset(Toolset):
    def __init__(self):
        super().__init__(id="academic")

    @property
    def tools(self) -> list[Tool | Toolset]:
        return [search_papers]


def _make_items() -> list[SearchItem]:
    return [
        SearchItem(
            name="get_weather",
            description="Get current weather for a city",
            parameters={"city": "City name"},
            source=weather_tool,
        ),
        SearchItem(
            name="get_forecast",
            description="Get weather forecast for upcoming days",
            parameters={"city": "City name", "days": "Number of days"},
            source=forecast_tool,
        ),
        SearchItem(
            name="get_stock_price",
            description="Get stock price for a symbol",
            parameters={"symbol": "Stock ticker symbol"},
            source=stock_tool,
        ),
        SearchItem(
            name="search_papers",
            description="Search academic papers on arxiv",
            parameters={"query": "Search query"},
            source=search_papers,
        ),
        SearchItem(
            name="calculator",
            description="Calculate a math expression",
            parameters={"expression": "Math expression"},
            source=calculator,
        ),
    ]


STRATEGIES = [KeywordSearchStrategy(), BM25SearchStrategy()]


@pytest.mark.parametrize("strategy", STRATEGIES)
class TestSearchStrategies:
    """Tests that apply to all SearchStrategy implementations."""

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("weather", ("get_weather", "get_forecast")),
            ("academic", ("search_papers",)),
            ("ticker symbol", ("get_stock_price",)),
            # a name match outranks description-only matches
            ("calculator", ("calculator",)),
        ],
        ids=["name", "description", "parameter", "name-weighted-higher"],
    )
    def test_top_match(self, strategy: SearchStrategy, query: str, expected: tuple[str, ...]):
        items = _make_items()
        strategy.build_index(items)
        results = strategy.search(query, items, 5)
        assert results[0].name in expected
        assert results[0].index_data is not None

    # index and query text get the same normalization: underscores, punctuation and hyphens
    # never stop a match
    @pytest.mark.parametrize(
        ("description", "parameters", "query"),
        [
            ("Fetch the user's checking_balance from the ledger", {}, "checking_balance"),
            ("Fetch the user's checking_balance from the ledger", {}, "checking balance"),
            (
                "Fetch ledger records",
                {"filter": "One of: pending_refunds only, all"},
                "pending_refunds",
            ),
            (
                "Fetch ledger records",
                {"filter": "One of: pending_refunds only, all"},
                "pending refunds",
            ),
            ("Fetch the ledger, then the balance.", {}, "balance"),
            ("Fetch the ledger, then the balance.", {}, "ledger"),
            ("Track ledger, journal and receipts", {}, "ledger"),
            ("Get real-time balance updates", {}, "real"),
            ("Get real-time balance updates", {}, "time"),
            ("Fetch account balance", {}, "the balance."),
            ("Fetch account balance", {}, "balance?"),
            ("Fetch ledger records", {"filter": "Only include settled refunds."}, "refunds"),
        ],
    )
    def test_text_normalization(
        self, strategy: SearchStrategy, description: str, parameters: dict, query: str
    ):
        items = [
            SearchItem(
                name="get_records",
                description=description,
                parameters=parameters,
                source=calculator,
            ),
            SearchItem(
                name="get_stock_price",
                description="Get stock price for a symbol",
                parameters={"symbol": "Stock ticker symbol"},
                source=stock_tool,
            ),
        ]
        strategy.build_index(items)
        assert [r.name for r in strategy.search(query, items, 5)] == ["get_records"]

    def test_max_results_limit(self, strategy: SearchStrategy):
        items = _make_items()
        strategy.build_index(items)
        assert len(strategy.search("get", items, 2)) == 2

    @pytest.mark.parametrize("query", ["xyznonexistent", ""])
    def test_no_matches(self, strategy: SearchStrategy, query: str):
        items = _make_items()
        strategy.build_index(items)
        assert strategy.search(query, items, 5) == []


class TestKeywordSpecific:
    """Tests specific to keyword (regex) behavior."""

    def test_regex_query_keeps_matching_rules(self):
        """Regex syntax in a keyword query must keep its matching rules: the
        anchored query matches only the exact name, not every tool containing
        the same words. The forecast tool is indexed first so an anchor-stripping
        regression that ties both tools returns the wrong one."""
        items = [
            SearchItem(
                name="get_weather_forecast",
                description="Get the weather forecast for a city",
                parameters={"city": "City name"},
                source=forecast_tool,
            ),
            SearchItem(
                name="get_weather",
                description="Get current weather for a city",
                parameters={"city": "City name"},
                source=weather_tool,
            ),
        ]
        strategy = KeywordSearchStrategy()
        strategy.build_index(items)
        results = strategy.search("^get_weather$", items, 1)
        assert len(results) == 1
        assert results[0].name == "get_weather"


class TestBM25Specific:
    """Tests specific to BM25 behavior."""

    def test_specific_term_ranks_higher_than_common(self):
        """Rare terms (high IDF) should rank higher than common ones."""
        strategy = BM25SearchStrategy()
        items = _make_items()
        strategy.build_index(items)

        results = strategy.search("academic papers arxiv", items, 5)
        assert len(results) >= 1
        assert results[0].name == "search_papers"

    @pytest.mark.parametrize(
        ("query", "expected"),
        [("c++", "compile_cpp"), ("c#", "compile_csharp")],
    )
    def test_programming_language_terms_stay_distinct(self, query: str, expected: str):
        """Punctuation-bearing terms like c++ and c# must not collapse to the
        same token, or the wrong-language tool can be returned. The C# tool is
        indexed first so a token collision returns it for both queries."""
        items = [
            SearchItem(
                name="compile_csharp",
                description="Compile C# code",
                parameters={"source": "C# source file"},
                source=calculator,
            ),
            SearchItem(
                name="compile_cpp",
                description="Compile C++ code",
                parameters={"source": "C++ source file"},
                source=stock_tool,
            ),
        ]
        strategy = BM25SearchStrategy()
        strategy.build_index(items)
        results = strategy.search(query, items, 1)
        assert len(results) == 1
        assert results[0].name == expected

    def test_cleanup_clears_state(self):
        strategy = BM25SearchStrategy()
        items = _make_items()
        strategy.build_index(items)
        assert len(strategy._idf) > 0

        strategy.cleanup()
        assert len(strategy._idf) == 0


class TestToolSearchToolset:
    def test_initial_tools_only_search(self):
        ts = ToolSearchToolset(
            id="search",
            tools=[WeatherToolset(), FinanceToolset()],
        )
        assert len(ts.tools) == 1
        assert ts.tools[0].id == "tool_search"

    async def test_setup_indexes_tools(self):
        ts = ToolSearchToolset(
            id="search",
            tools=[WeatherToolset(), FinanceToolset()],
        )
        await ts.setup()
        assert len(ts.tools) == 1  # still only tool_search
        # Each function tool is its own SearchItem: weather_tool, forecast_tool, stock_tool
        assert len(ts._search_items) == 3

    async def test_search_loads_matching_toolset(self):
        ts = ToolSearchToolset(
            id="search",
            tools=[WeatherToolset(), FinanceToolset(), AcademicToolset()],
        )
        await ts.setup()

        await ts._handle_search({"query": "weather"})

        # Verify via ToolContext that the loaded tools are accessible
        ctx = ToolContext([ts])
        assert "tool_search" in ctx.function_tools
        assert "weather_tool" in ctx.function_tools
        assert "forecast_tool" in ctx.function_tools
        assert "stock_tool" not in ctx.function_tools

    async def test_toolset_is_atomic_unit(self):
        """If a toolset matches, ALL its tools are loaded (not just the matching one)."""
        ts = ToolSearchToolset(id="search", tools=[WeatherToolset(), FinanceToolset()])
        await ts.setup()

        # "forecast" isn't in the toolset id, but forecast_tool is in WeatherToolset
        await ts._handle_search({"query": "weather"})
        ctx = ToolContext([ts])
        assert "weather_tool" in ctx.function_tools
        assert "forecast_tool" in ctx.function_tools  # loaded atomically
        assert "stock_tool" not in ctx.function_tools

    async def test_toolset_loads_once_even_if_multiple_tools_match(self):
        """If multiple tools from the same Toolset match, the Toolset is loaded only once."""
        ts = ToolSearchToolset(
            id="search",
            tools=[WeatherToolset(), FinanceToolset()],
        )
        await ts.setup()

        # Both weather_tool and forecast_tool match "weather", but WeatherToolset loads once
        await ts._handle_search({"query": "weather"})
        assert len(ts._loaded_tools) == 1  # only one unique source (WeatherToolset)

    async def test_standalone_tools(self):
        ts = ToolSearchToolset(
            id="search",
            tools=[calculator, WeatherToolset()],
        )
        await ts.setup()

        # calculator + weather_tool + forecast_tool = 3 SearchItems
        assert len(ts._search_items) == 3

        await ts._handle_search({"query": "math calculate"})
        ctx = ToolContext([ts])
        assert "calculator" in ctx.function_tools
        assert "weather_tool" not in ctx.function_tools

    async def test_nested_toolsets(self):
        """A toolset containing another toolset should be handled correctly."""

        class OuterToolset(Toolset):
            def __init__(self):
                super().__init__(id="outer")

            @property
            def tools(self) -> list[Tool | Toolset]:
                return [WeatherToolset(), calculator]

        ts = ToolSearchToolset(id="search", tools=[OuterToolset(), FinanceToolset()])
        await ts.setup()

        await ts._handle_search({"query": "weather forecast calculator"})
        ctx = ToolContext([ts])
        # OuterToolset loaded atomically — includes its nested WeatherToolset + calculator
        assert "weather_tool" in ctx.function_tools
        assert "forecast_tool" in ctx.function_tools
        assert "calculator" in ctx.function_tools

    async def test_duplicate_search_is_idempotent(self):
        ts = ToolSearchToolset(
            id="search",
            tools=[WeatherToolset(), FinanceToolset()],
        )
        await ts.setup()

        await ts._handle_search({"query": "weather"})
        count = len(ts.tools)
        await ts._handle_search({"query": "weather"})
        assert len(ts.tools) == count

    async def test_custom_search_strategy(self):
        """Users can provide a custom SearchStrategy (e.g. embedding-based)."""

        class MockStrategy:
            def __init__(self):
                self.indexed = False

            def build_index(self, items: list[SearchItem]) -> None:
                self.indexed = True
                for item in items:
                    item.index_data = f"embedding_for_{item.name}"

            def search(
                self, query: str, items: list[SearchItem], max_results: int
            ) -> list[SearchItem]:
                # Always return items that have "weather" in their data
                return [i for i in items if i.index_data and "weather" in str(i.index_data)][
                    :max_results
                ]

        strategy = MockStrategy()
        ts = ToolSearchToolset(
            id="search",
            tools=[WeatherToolset(), FinanceToolset()],
            search_strategy=strategy,
        )
        await ts.setup()
        assert strategy.indexed

        await ts._handle_search({"query": "anything"})
        ctx = ToolContext([ts])
        assert "weather_tool" in ctx.function_tools
        assert "stock_tool" not in ctx.function_tools

    async def test_async_search_strategy(self):
        """SearchStrategy methods can be async."""

        class AsyncStrategy:
            def __init__(self):
                self.indexed = False

            async def build_index(self, items: list[SearchItem]) -> None:
                self.indexed = True

            async def search(
                self, query: str, items: list[SearchItem], max_results: int
            ) -> list[SearchItem]:
                return [i for i in items if query.lower() in i.name.lower()][:max_results]

        strategy = AsyncStrategy()
        ts = ToolSearchToolset(
            id="search",
            tools=[WeatherToolset(), FinanceToolset()],
            search_strategy=strategy,
        )
        await ts.setup()
        assert strategy.indexed

        await ts._handle_search({"query": "weather"})
        ctx = ToolContext([ts])
        assert "weather_tool" in ctx.function_tools

    async def test_setup_reload_propagates_to_wrapped_and_nested_mcp_toolsets(self):
        """setup(reload=True) refreshes wrapped MCPToolsets (including inside container Toolsets)
        and prunes loaded sources that no longer expose any tools."""
        from typing import Any

        from livekit.agents.llm.mcp import MCPServer, MCPToolset

        class _FakeDesc:
            def __init__(self, name: str, description: str) -> None:
                self.name = name
                self.description = description
                self.input_schema: dict[str, Any] = {"type": "object", "properties": {}}
                self.meta = None

        class _FakeResult:
            def __init__(self, tools: list[_FakeDesc]) -> None:
                self.tools = tools

        class _DynamicClient:
            def __init__(self, specs: list[tuple[str, str]]) -> None:
                self.specs = specs
                self.list_tools_calls = 0

            async def list_tools(self) -> _FakeResult:
                self.list_tools_calls += 1
                return _FakeResult([_FakeDesc(n, d) for n, d in self.specs])

        class _DynamicMCPServer(MCPServer):
            def __init__(self, specs: list[tuple[str, str]]) -> None:
                super().__init__(client_session_timeout_seconds=5)
                self.fake_client = _DynamicClient(specs)
                self._client = self.fake_client  # type: ignore[assignment]

            def client_streams(self):  # type: ignore[no-untyped-def]
                raise NotImplementedError

        primary_server = _DynamicMCPServer([("get_weather", "Get current weather")])
        ephemeral_server = _DynamicMCPServer([("temp_alert", "Temporary weather alert")])
        primary_mcp = MCPToolset(id="primary_mcp", mcp_server=primary_server)
        ephemeral_mcp = MCPToolset(id="ephemeral_mcp", mcp_server=ephemeral_server)

        class OuterToolset(Toolset):
            def __init__(self) -> None:
                super().__init__(id="outer", tools=[primary_mcp])

        outer = OuterToolset()
        ts = ToolSearchToolset(id="search", tools=[outer, ephemeral_mcp])
        await ts.setup()
        assert primary_server.fake_client.list_tools_calls == 1
        assert ephemeral_server.fake_client.list_tools_calls == 1

        # Load both toolsets via search
        await ts._handle_search({"query": "weather"})
        assert outer in ts._loaded_tools
        assert ephemeral_mcp in ts._loaded_tools

        # Repeat setup(reload=False) must be a no-op
        await ts.setup()
        assert primary_server.fake_client.list_tools_calls == 1

        # Update MCP servers: primary swaps tool, ephemeral removes all tools
        primary_server.fake_client.specs = [("lookup_stock", "Look up stock ticker price")]
        ephemeral_server.fake_client.specs = []

        await ts.setup(reload=True)
        assert primary_server.fake_client.list_tools_calls == 2
        assert ephemeral_server.fake_client.list_tools_calls == 2
        assert [item.name for item in ts._search_items] == ["lookup_stock"]
        assert ephemeral_mcp not in ts._loaded_tools

        ctx = ToolContext([ts])
        assert "lookup_stock" in ctx.function_tools
        assert "get_weather" not in ctx.function_tools
        assert "temp_alert" not in ctx.function_tools


class TestToolSearchWithToolContext:
    async def test_tool_context_sees_search_tool(self):
        ts = ToolSearchToolset(
            id="search",
            tools=[WeatherToolset(), FinanceToolset()],
        )
        await ts.setup()

        ctx = ToolContext([ts])
        assert "tool_search" in ctx.function_tools
        assert len(ctx.function_tools) == 1

    async def test_tool_context_updates_after_search(self):
        ts = ToolSearchToolset(
            id="search",
            tools=[WeatherToolset(), FinanceToolset()],
        )
        await ts.setup()

        ctx = ToolContext([ts])
        assert len(ctx.function_tools) == 1

        await ts._handle_search({"query": "weather"})

        # Re-building ToolContext picks up new tools (this is what generation.py does)
        ctx2 = ToolContext([ts])
        assert "tool_search" in ctx2.function_tools
        assert "weather_tool" in ctx2.function_tools
        assert "forecast_tool" in ctx2.function_tools

    async def test_mixed_with_regular_tools(self):
        ts = ToolSearchToolset(
            id="search",
            tools=[WeatherToolset(), FinanceToolset()],
        )
        await ts.setup()

        ctx = ToolContext([calculator, ts])
        assert "calculator" in ctx.function_tools
        assert "tool_search" in ctx.function_tools
        assert len(ctx.function_tools) == 2


class TestGetToolParams:
    def test_function_tool_params(self):
        """FunctionTool params extracted from signature + docstring."""
        params = _get_tool_params(weather_tool)
        assert "city" in params

    def test_function_tool_with_descriptions(self):
        """FunctionTool param descriptions come from docstring."""

        @function_tool
        async def detailed_tool(name: str, age: int) -> str:
            """A tool with documented params.

            Args:
                name: The user's full name
                age: The user's age in years
            """
            return f"{name} is {age}"

        params = _get_tool_params(detailed_tool)
        assert params == {"name": "The user's full name", "age": "The user's age in years"}

    def test_function_tool_no_params(self):
        """FunctionTool with no parameters returns empty dict."""

        @function_tool
        async def no_params() -> str:
            """A tool with no params."""
            return "done"

        params = _get_tool_params(no_params)
        assert params == {}

    def test_raw_function_tool_params(self):
        """RawFunctionTool params extracted from raw_schema properties."""

        @function_tool(
            raw_schema={
                "name": "raw_with_params",
                "description": "A raw tool with params",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City or region name",
                        },
                        "unit": {
                            "type": "string",
                            "description": "Temperature unit (celsius or fahrenheit)",
                        },
                    },
                },
            }
        )
        async def raw_with_params(raw_arguments: dict[str, object]) -> str:
            return str(raw_arguments)

        params = _get_tool_params(raw_with_params)
        assert params == {
            "location": "City or region name",
            "unit": "Temperature unit (celsius or fahrenheit)",
        }

    def test_raw_function_tool_no_descriptions(self):
        """RawFunctionTool properties without description field get empty string."""

        @function_tool(
            raw_schema={
                "name": "raw_no_desc",
                "description": "A raw tool",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                },
            }
        )
        async def raw_no_desc(raw_arguments: dict[str, object]) -> str:
            return str(raw_arguments)

        params = _get_tool_params(raw_no_desc)
        assert params == {"query": "", "limit": ""}

    def test_raw_function_tool_empty_properties(self):
        """RawFunctionTool with no properties returns empty dict."""

        @function_tool(
            raw_schema={
                "name": "raw_empty",
                "description": "A raw tool with no params",
                "parameters": {"type": "object", "properties": {}},
            }
        )
        async def raw_empty(raw_arguments: dict[str, object]) -> str:
            return "done"

        params = _get_tool_params(raw_empty)
        assert params == {}

    def test_raw_function_tool_no_properties_key(self):
        """RawFunctionTool with no 'properties' key in parameters returns empty dict."""

        @function_tool(
            raw_schema={
                "name": "raw_no_props",
                "description": "A raw tool",
                "parameters": {"type": "object"},
            }
        )
        async def raw_no_props(raw_arguments: dict[str, object]) -> str:
            return "done"

        params = _get_tool_params(raw_no_props)
        assert params == {}
