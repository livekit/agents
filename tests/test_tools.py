import asyncio
import copy
import enum
import json
from typing import Annotated, Any, Literal
from unittest.mock import MagicMock

import jsonschema
import pytest
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PositiveInt,
    TypeAdapter,
    ValidationError,
)
from pydantic.dataclasses import dataclass as pydantic_dataclass
from typing_extensions import TypeAliasType

from livekit.agents import Agent
from livekit.agents.llm import (
    ProviderTool,
    Tool,
    ToolContext,
    ToolError,
    ToolFlag,
    ToolResult,
    Toolset,
    function_tool,
)
from livekit.agents.llm._strict import (
    _ensure_strict_json_schema,
    resolve_ref,
    to_strict_json_schema,
)
from livekit.agents.llm.utils import (
    _json_schema_allows_null,
    build_legacy_openai_schema,
    build_strict_openai_schema,
    function_arguments_to_pydantic_model,
    prepare_function_arguments,
)

from .fake_realtime import run_realtime_tool_turn

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]


class MockOption(str, enum.Enum):
    A = "a"
    B = "b"
    C = "c"


@function_tool
async def mock_tool_1(arg1: str, opt_arg2: str | None = None) -> dict[str, str | None]:
    """Test tool 1
    Args:
        arg1: The first argument
        opt_arg2: The optional second argument
    """
    return {"arg1": arg1, "opt_arg2": opt_arg2}


@function_tool
async def mock_tool_2(arg1: MockOption) -> str:
    """Test tool 2"""
    return arg1.value


@function_tool
async def mock_tool_3() -> str:
    """Test tool 3"""
    return "tool3"


@function_tool(
    raw_schema={
        "name": "raw_tool_1",
        "description": "A raw tool",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    }
)
async def raw_tool_1() -> str:
    """Raw test tool 1"""
    return "raw1"


@function_tool(
    raw_schema={
        "name": "raw_tool_2",
        "description": "Another raw tool",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    }
)
async def raw_tool_2() -> str:
    """Raw test tool 2"""
    return "raw2"


class DummyAgent(Agent):
    def __init__(self):
        super().__init__(instructions="You are a dummy agent.")

    @function_tool
    async def mock_tool_in_agent(
        self, arg1: str, opt_arg2: str | None = None
    ) -> dict[str, str | None]:
        """Mock tool in agent

        Args:
            arg1: The first argument
            opt_arg2: The optional second argument
        """
        return {"arg1": arg1, "opt_arg2": opt_arg2}

    @function_tool(
        raw_schema={
            "name": "raw_tool_in_agent",
            "description": "A raw tool in agent",
            "parameters": {
                "type": "object",
                "properties": {"arg1": {"type": "string", "description": "The first argument"}},
            },
        }
    )
    async def raw_tool_in_agent(self, raw_arguments: dict[str, object]) -> str:
        """Raw tool in agent"""
        assert "arg1" in raw_arguments
        return raw_arguments["arg1"]


class DummyProviderTool(ProviderTool):
    def __init__(self, id: str):
        super().__init__(id=id)


class MockToolset1(Toolset):
    def __init__(self):
        super().__init__(id="mock_toolset_1")

    @property
    def tools(self) -> list[Tool]:
        return [mock_tool_1, mock_tool_2]


class MockToolset2(Toolset):
    def __init__(self):
        super().__init__(id="mock_toolset_2")

    @property
    def tools(self) -> list[Tool]:
        return [mock_tool_2, DummyProviderTool("provider1")]


_P1, _P2, _P3 = (DummyProviderTool(f"provider{i}") for i in (1, 2, 3))


class TestToolContext:
    @pytest.mark.parametrize(
        ("left", "right", "equal"),
        [
            ([], [], True),
            ([mock_tool_1, mock_tool_2], [mock_tool_1, mock_tool_2], True),
            ([mock_tool_1, mock_tool_2], [mock_tool_2, mock_tool_1], True),
            ([mock_tool_1, mock_tool_2], [mock_tool_1, mock_tool_3], False),
            ([mock_tool_1, _P1, _P2], [mock_tool_1, _P1, _P3], False),
            ([mock_tool_1, _P1, _P2], [mock_tool_1, _P2, _P1], True),
            ([mock_tool_1, _P1], [mock_tool_1], False),
        ],
        ids=[
            "empty",
            "same-tools",
            "order-insensitive",
            "different-tools",
            "different-provider-tools",
            "provider-tools-order-insensitive",
            "missing-provider-tool",
        ],
    )
    def test_equality(self, left: list, right: list, equal: bool):
        assert (ToolContext(left) == ToolContext(right)) is equal

    def test_copy_equals_original(self):
        ctx1 = ToolContext([mock_tool_1, mock_tool_2])
        assert ctx1 == ctx1.copy()

    def test_openai_responses_raw_schema_does_not_mutate_tool_schema(self):
        ctx = ToolContext([raw_tool_1])
        raw_schema = raw_tool_1.info.raw_schema.copy()

        responses_tools = ctx.parse_function_tools("openai.responses")

        assert responses_tools[0]["type"] == "function"
        assert raw_tool_1.info.raw_schema == raw_schema
        assert "type" not in raw_tool_1.info.raw_schema

        chat_tools = ctx.parse_function_tools("openai")
        assert chat_tools[0] == {
            "type": "function",
            "function": raw_tool_1.info.raw_schema,
        }
        assert "type" not in chat_tools[0]["function"]

    def test_update_tools_changes_equality(self):
        ctx1 = ToolContext([mock_tool_1])
        ctx2 = ToolContext([mock_tool_1])
        assert ctx1 == ctx2

        ctx1.update_tools([mock_tool_1, mock_tool_2])
        assert ctx1 != ctx2

    def test_not_equals_same_name_different_implementation(self):
        @function_tool
        async def duplicate_name() -> str:
            """First implementation"""
            return "first"

        @function_tool
        async def duplicate_name() -> str:  # noqa: F811
            """Second implementation"""
            return "second"

        ctx1 = ToolContext([mock_tool_1])
        ctx1._fnc_tools_map["duplicate_name"] = duplicate_name

        @function_tool
        async def duplicate_name() -> str:  # noqa: F811
            """Third implementation"""
            return "third"

        ctx2 = ToolContext([mock_tool_1])
        ctx2._fnc_tools_map["duplicate_name"] = duplicate_name

        assert ctx1 != ctx2

    def test_all_tools_returns_combined_list(self):
        provider1 = DummyProviderTool("provider1")
        provider2 = DummyProviderTool("provider2")

        ctx = ToolContext([mock_tool_1, mock_tool_2, provider1, provider2])
        all_tools = ctx.flatten()

        assert len(all_tools) == 4
        assert mock_tool_1 in all_tools
        assert mock_tool_2 in all_tools
        assert provider1 in all_tools
        assert provider2 in all_tools

    def test_toolset_with_regular_tools(self):
        toolset = MockToolset1()  # contains mock_tool_1, mock_tool_2
        ctx = ToolContext([toolset, mock_tool_3])

        all_tools = ctx.flatten()
        assert mock_tool_1 in all_tools
        assert mock_tool_2 in all_tools
        assert mock_tool_3 in all_tools
        assert len(ctx.function_tools) == 3
        assert toolset in ctx.toolsets

        # copy should preserve toolsets
        ctx_copy = ctx.copy()
        assert ctx == ctx_copy
        assert toolset in ctx_copy.toolsets

    def test_toolset_same_instance_dedup(self):
        # same instance appearing in multiple places is allowed (deduplication)
        toolset = MockToolset1()  # contains mock_tool_1, mock_tool_2
        ToolContext([toolset, mock_tool_1])  # same mock_tool_1 instance, no conflict
        ToolContext([mock_tool_1, toolset])
        ToolContext([MockToolset1(), MockToolset2()])  # same mock_tool_2 instance

    def test_toolset_duplicate_name_conflict(self):
        toolset = MockToolset1()  # contains mock_tool_1, mock_tool_2

        # different instances with the same name should raise
        @function_tool
        async def mock_tool_1() -> str:
            """Duplicate name, different instance"""
            return ""

        with pytest.raises(ValueError, match="duplicate function name"):
            ToolContext([toolset, mock_tool_1])

    def test_toolset_equality(self):
        toolset = MockToolset1()

        # same toolset instance -> equal
        ctx1 = ToolContext([toolset, mock_tool_3])
        ctx2 = ToolContext([mock_tool_3, toolset])  # different order
        assert ctx1 == ctx2

        # different toolset instances -> not equal
        ctx3 = ToolContext([MockToolset1()])
        ctx4 = ToolContext([MockToolset1()])
        assert ctx3 != ctx4

        # toolset vs expanded tools -> not equal
        ctx5 = ToolContext([toolset])
        ctx6 = ToolContext([mock_tool_1, mock_tool_2])
        assert ctx5 != ctx6

    def test_exclude_hides_toolset_member_but_keeps_toolset(self):
        toolset = MockToolset1()  # contains mock_tool_1, mock_tool_2
        ctx = ToolContext([toolset, mock_tool_3])

        ctx._exclude([mock_tool_1])

        # the excluded member is no longer callable / no longer visible to the LLM
        assert "mock_tool_1" not in ctx.function_tools
        assert mock_tool_1 not in ctx.flatten()
        # its sibling and the top-level tool remain callable
        assert "mock_tool_2" in ctx.function_tools
        assert "mock_tool_3" in ctx.function_tools
        # the toolset itself stays so executor routing and lifecycle are unaffected
        assert toolset in ctx.toolsets

    def test_exclude_empty_is_noop(self):
        ctx = ToolContext([mock_tool_1, mock_tool_2])
        ctx._exclude([])
        assert set(ctx.function_tools) == {"mock_tool_1", "mock_tool_2"}


def test_end_call_tool_ignore_on_enter_flag():
    from livekit.agents.beta import EndCallTool

    (tool,) = EndCallTool().tools  # defaults to ignore_on_enter=False
    assert not (tool.info.flags & ToolFlag.IGNORE_ON_ENTER)

    (tool,) = EndCallTool(ignore_on_enter=True).tools
    assert tool.info.flags & ToolFlag.IGNORE_ON_ENTER


@pytest.mark.parametrize(
    "end_instructions, output",
    [
        (None, None),
        ("say goodbye to the user", "say goodbye to the user"),
        ("say goodbye to the user", None),  # cleared by on_tool_completed
    ],
)
async def test_end_call_tool_waits_for_a_reply_only_if_it_asks_for_one(
    monkeypatch, end_instructions, output
):
    # a None result asks for no reply; GPT-Live answers it anyway, and when the answer
    # was silent the call stayed open for the 5 s tool reply timeout
    from livekit.agents.beta import EndCallTool
    from livekit.agents.beta.tools import end_call

    monkeypatch.setattr(end_call, "get_job_context", MagicMock)
    called = asyncio.Event()

    async def on_tool_called(_: Toolset.ToolCalledEvent) -> None:
        called.set()

    async def on_tool_completed(ev: Toolset.ToolCompletedEvent) -> None:
        ev.output = output

    tool = EndCallTool(
        end_instructions=end_instructions,
        on_tool_called=on_tool_called,
        on_tool_completed=on_tool_completed,
    )
    agent = Agent(instructions="test", tools=tool.tools)
    events: list[str] = []

    def on_session(session: Any) -> None:
        shutdown = session.shutdown
        session.shutdown = lambda **kw: (events.append("shutdown"), shutdown(**kw))
        session.on("close", lambda _: events.append("close"))

    await run_realtime_tool_turn(agent, tool_executed=called, on_session=on_session)
    # a tool that asked for a reply is still waiting for it when the session closes
    assert events[0] == ("shutdown" if output is None else "close")


class TestToolExecution:
    def test_function_arguments_to_pydantic_model(self):
        schema1 = function_arguments_to_pydantic_model(mock_tool_1)
        assert schema1.model_json_schema() == {
            "properties": {
                "arg1": {"description": "The first argument", "title": "Arg1", "type": "string"},
                "opt_arg2": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                    "description": "The optional second argument",
                    "title": "Opt Arg2",
                },
            },
            "required": ["arg1"],
            "title": "MockTool1Args",
            "type": "object",
        }

        schema2 = function_arguments_to_pydantic_model(mock_tool_2)
        assert schema2.model_json_schema() == {
            "$defs": {
                "MockOption": {"enum": ["a", "b", "c"], "title": "MockOption", "type": "string"}
            },
            "properties": {"arg1": {"$ref": "#/$defs/MockOption"}},
            "required": ["arg1"],
            "title": "MockTool2Args",
            "type": "object",
        }

        agent = DummyAgent()
        schema3 = function_arguments_to_pydantic_model(agent.mock_tool_in_agent)
        assert schema3.model_json_schema() == {
            "properties": {
                "arg1": {"description": "The first argument", "title": "Arg1", "type": "string"},
                "opt_arg2": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                    "description": "The optional second argument",
                    "title": "Opt Arg2",
                },
            },
            "required": ["arg1"],
            "title": "MockToolInAgentArgs",
            "type": "object",
        }

        schema4 = function_arguments_to_pydantic_model(agent.raw_tool_in_agent)
        assert schema4.model_json_schema() == {
            "properties": {
                "raw_arguments": {
                    "additionalProperties": True,
                    "title": "Raw Arguments",
                    "type": "object",
                }
            },
            "required": ["raw_arguments"],
            "title": "RawToolInAgentArgs",
            "type": "object",
        }

    def test_field_constraints_preserved(self):
        # Field(...) constraints (ge/le/pattern/...) live in FieldInfo.metadata,
        # not its attributes; they must survive the signature -> pydantic model
        # conversion so the model both advertises and enforces them.
        @function_tool
        async def book(count: Annotated[int, Field(ge=1, le=10, description="how many")]) -> str:
            """Book a thing."""
            return "ok"

        model = function_arguments_to_pydantic_model(book)
        prop = model.model_json_schema()["properties"]["count"]
        assert prop["minimum"] == 1
        assert prop["maximum"] == 10
        assert prop["description"] == "how many"

        model(count=5)  # within bounds
        for bad in (0, 11):
            with pytest.raises(ValidationError):
                model(count=bad)

    @pytest.mark.parametrize("with_field", [False, True])
    def test_annotated_type_constraints_preserved(self, with_field: bool):
        annotation = (
            Annotated[PositiveInt, Field(description="how many")] if with_field else PositiveInt
        )

        @function_tool
        async def book(count: annotation) -> str:
            """Book a thing."""
            return str(count)

        model = function_arguments_to_pydantic_model(book)
        assert model.model_json_schema()["properties"]["count"]["exclusiveMinimum"] == 0
        for bad in (0, -1):
            with pytest.raises(ValidationError):
                model(count=bad)
        assert prepare_function_arguments(fnc=book, json_arguments='{"count": 2}')[0] == (2,)

    @pytest.mark.parametrize("with_field", [False, True])
    async def test_annotated_validators_run_in_order(self, with_field: bool):
        calls: list[str] = []

        def before(value: str) -> str:
            calls.append("before")
            return value.strip()

        def after(value: str) -> str:
            calls.append("after")
            return value.upper()

        annotation = Annotated[
            str,
            BeforeValidator(before),
            AfterValidator(after),
        ]
        if with_field:
            annotation = Annotated[annotation, Field(description="label")]

        @function_tool
        async def label(value: annotation) -> str:
            """Normalize a label."""
            return value

        args, kwargs = prepare_function_arguments(
            fnc=label, json_arguments='{"value": "  hello  "}'
        )
        assert await label(*args, **kwargs) == "HELLO"
        assert calls == ["before", "after"]

    def test_annotated_field_constraint_runs_after_validator(self):
        @function_tool
        async def label(
            value: Annotated[str, AfterValidator(lambda value: ""), Field(min_length=1)],
        ) -> str:
            """Require a nonempty normalized label."""
            return value

        model = function_arguments_to_pydantic_model(label)
        with pytest.raises(ValidationError, match="at least 1"):
            model(value="hello")

    def test_annotated_field_attributes_and_defaults_preserved(self):
        metadata = Field(default="ready", description="status", alias="status")

        @function_tool
        async def label(value: Annotated[str, metadata] = "fallback") -> str:
            """Label a thing."""
            return value

        model = function_arguments_to_pydantic_model(label)
        assert model().value == "ready"
        assert model(status="done").value == "done"
        assert model.model_json_schema()["properties"]["status"]["description"] == "status"
        assert metadata.default == "ready"
        assert metadata.description == "status"

    def test_annotated_field_default_factory_preserved(self):
        @function_tool
        async def label(value: Annotated[list[str], Field(default_factory=list)]) -> list[str]:
            """Label a thing."""
            return value

        model = function_arguments_to_pydantic_model(label)
        first = model()
        first.value.append("one")
        assert model().value == []

    def test_annotated_field_docstring_and_default_fallbacks(self):
        metadata = Field(gt=0)

        @function_tool
        async def book(count: Annotated[int, metadata] = 2) -> str:
            """Book items.

            Args:
                count: Number of items.
            """
            return str(count)

        for _ in range(2):
            model = function_arguments_to_pydantic_model(book)
            assert model().count == 2
            prop = model.model_json_schema()["properties"]["count"]
            assert prop["description"] == "Number of items."
            assert prop["exclusiveMinimum"] == 0
        assert metadata.is_required()
        assert metadata.description is None

    async def test_tool_execution(self):
        args, kwargs = prepare_function_arguments(
            fnc=mock_tool_1, json_arguments='{"arg1": "test", "opt_arg2": "test2"}'
        )
        assert args == ("test", "test2")
        assert kwargs == {}
        output = await mock_tool_1(*args, **kwargs)
        assert output == {"arg1": "test", "opt_arg2": "test2"}

        args, kwargs = prepare_function_arguments(fnc=mock_tool_2, json_arguments='{"arg1": "a"}')
        assert args == ("a",)
        assert kwargs == {}
        output = await mock_tool_2(*args, **kwargs)
        assert output == "a"

        agent = DummyAgent()
        args, kwargs = prepare_function_arguments(
            fnc=agent.mock_tool_in_agent, json_arguments='{"arg1": "test", "opt_arg2": "test2"}'
        )
        assert args == ("test", "test2")
        assert kwargs == {}
        output = await agent.mock_tool_in_agent(*args, **kwargs)
        assert output == {"arg1": "test", "opt_arg2": "test2"}

    async def test_raw_function_tool_execution(self):
        agent = DummyAgent()
        args, kwargs = prepare_function_arguments(
            fnc=agent.raw_tool_in_agent, json_arguments='{"arg1": "test"}'
        )
        assert args == ({"arg1": "test"},)
        assert kwargs == {}
        output = await agent.raw_tool_in_agent(*args, **kwargs)
        assert output == "test"

    async def test_tool_execution_with_default_value(self):
        args, kwargs = prepare_function_arguments(
            fnc=mock_tool_1, json_arguments='{"arg1": "test"}'
        )
        assert args == ("test", None)
        assert kwargs == {}
        output = await mock_tool_1(*args, **kwargs)
        assert output == {"arg1": "test", "opt_arg2": None}

        agent = DummyAgent()
        args, kwargs = prepare_function_arguments(
            fnc=agent.mock_tool_in_agent, json_arguments='{"arg1": "test"}'
        )
        assert args == ("test", None)
        output = await agent.mock_tool_in_agent(*args, **kwargs)
        assert output == {"arg1": "test", "opt_arg2": None}

    async def test_null_uses_default_for_non_optional_param(self):
        @function_tool
        async def tool(arg1: str, count: int = 5) -> int:
            """Tool with a defaulted non-optional parameter"""
            return count

        args, kwargs = prepare_function_arguments(
            fnc=tool, json_arguments='{"arg1": "test", "count": null}'
        )
        assert args == ("test", 5)
        assert kwargs == {}

    async def test_null_uses_default_in_nested_model_arg(self):
        class Preferences(BaseModel):
            color: str = "red"
            note: str | None = None

        @function_tool
        async def set_prefs(prefs: Preferences) -> str:
            """Tool with a nested model argument"""
            return prefs.color

        args, kwargs = prepare_function_arguments(
            fnc=set_prefs, json_arguments='{"prefs": {"color": null, "note": null}}'
        )
        assert args == (Preferences(color="red", note=None),)
        assert kwargs == {}

    def test_unexpected_arguments(self):
        with pytest.raises(ToolError, match="validation error"):
            prepare_function_arguments(fnc=mock_tool_1, json_arguments='{"opt_arg2": "test2"}')

        # a null for a required parameter with no default stays null and is
        # rejected by pydantic validation
        with pytest.raises(ToolError, match="validation error"):
            prepare_function_arguments(fnc=mock_tool_2, json_arguments='{"arg1": null}')

        with pytest.raises(ToolError, match="validation error"):
            prepare_function_arguments(fnc=mock_tool_2, json_arguments='{"arg1": "d"}')

        agent = DummyAgent()
        with pytest.raises(ToolError, match="validation error"):
            prepare_function_arguments(
                fnc=agent.mock_tool_in_agent, json_arguments='{"opt_arg2": "test2"}'
            )

    def test_repairs_malformed_json_arguments(self):
        """LLMs occasionally emit syntactically invalid JSON for tool calls.
        We should recover via json_repair instead of giving up immediately."""
        # Missing closing brace.
        args, kwargs = prepare_function_arguments(
            fnc=mock_tool_1, json_arguments='{"arg1": "hi", "opt_arg2": "yo"'
        )
        assert args == ("hi", "yo")

        # Unquoted-style payload (json_repair handles loose forms).
        args, kwargs = prepare_function_arguments(fnc=mock_tool_1, json_arguments="{arg1: 'hi'}")
        assert args == ("hi", None)

    def test_unrepairable_json_arguments_raise(self):
        """If json_repair can't recover anything meaningful, the error should
        be surfaced as a ToolError so the LLM can self-correct on the next turn."""
        with pytest.raises(ToolError, match="could not parse"):
            prepare_function_arguments(fnc=mock_tool_1, json_arguments="not json at all")

    def test_repairs_gemma_template_token_leak(self):
        """Gemma chat-template tokens (<|...|>) sometimes leak into function-call
        arguments, producing unparseable JSON. The repair pass should both fix
        the JSON shape AND strip the leaked tokens so the original payload
        (an order id, here) survives the round-trip cleanly."""

        @function_tool
        async def remove_order_item(order_id: list[str]) -> str:
            return ",".join(order_id)

        # Real failing payload captured from a Gemma 4 deployment. The model
        # tried to emit `{"order_id": ["O_WAAB70"]}` but `<|"|"` template
        # tokens leaked around the value, breaking the JSON (the string is
        # never properly closed before `]}`).
        leaked = '{"order_id": ["<|\\"|\\"O_WAAB70<|\\"|\\"]}'

        args, kwargs = prepare_function_arguments(fnc=remove_order_item, json_arguments=leaked)
        assert args == (["O_WAAB70"],), f"expected order_id=['O_WAAB70'], got {args}"

    def test_strip_template_tokens_leaves_clean_strings_alone(self):
        """Token stripping should only kick in on the repair path; well-formed
        arguments that happen to contain `<|...|>` substrings should pass through
        unmodified (we only run the strip pass when json_repair was triggered)."""
        args, _ = prepare_function_arguments(fnc=mock_tool_1, json_arguments='{"arg1": "<|safe|>"}')
        assert args == ("<|safe|>", None)

    def test_parse_function_arguments_strict(self):
        """parse_function_arguments should accept valid JSON unchanged."""
        from livekit.agents.llm.utils import parse_function_arguments

        assert parse_function_arguments('{"a": 1, "b": [2, 3]}') == {"a": 1, "b": [2, 3]}
        # Empty/None payloads normalize to {}.
        assert parse_function_arguments("{}") == {}
        assert parse_function_arguments("null") == {}

    def test_parse_function_arguments_non_dict_raises(self):
        """parse_function_arguments must reject non-dict shapes (the caller
        always expects a kwarg-style mapping)."""
        from livekit.agents.llm.utils import parse_function_arguments

        with pytest.raises(ValueError, match="expected dict"):
            parse_function_arguments("[1, 2, 3]")
        # Bare JSON strings hit the Nova-Sonic double-encoded unwrap path,
        # which raises a more specific error.
        with pytest.raises(ValueError, match="non-JSON string"):
            parse_function_arguments('"just a string"')

    def test_prepare_function_arguments_accepts_pre_parsed_dict(self):
        """Callers that already parsed the JSON (e.g. _execute_tools_task after
        canonicalizing fnc_call.arguments) can pass the dict directly. Must
        behave the same as passing the equivalent JSON string."""
        from_string = prepare_function_arguments(
            fnc=mock_tool_1, json_arguments='{"arg1": "hi", "opt_arg2": "yo"}'
        )
        from_dict = prepare_function_arguments(
            fnc=mock_tool_1, json_arguments={"arg1": "hi", "opt_arg2": "yo"}
        )
        assert from_string == from_dict == (("hi", "yo"), {})

    @pytest.mark.asyncio
    async def test_execute_function_call_preserves_valid_argument_structure(self):
        """Already-valid JSON stays exactly as the model wrote it, so providers that
        chain on their own output (OpenAI Responses) see the same arguments."""
        from livekit.agents.llm.llm import FunctionToolCall
        from livekit.agents.llm.utils import execute_function_call

        tool_ctx = ToolContext([mock_tool_1])
        original_args = '{"arg1":"hello","opt_arg2":"world"}'
        tool_call = FunctionToolCall(
            name="mock_tool_1", arguments=original_args, call_id="call-valid-1"
        )

        result = await execute_function_call(tool_call, tool_ctx)
        assert result.fnc_call_out is not None
        assert result.fnc_call_out.is_error is False

        assert result.fnc_call.arguments == original_args

    @pytest.mark.asyncio
    async def test_execute_function_call_canonicalizes_repaired_arguments(self):
        """After a successful repair, the FunctionCall's `arguments` should be
        rewritten to canonical JSON so the next LLM turn doesn't see the
        broken string in conversation history (which would fail re-serialization
        and cause 5xx from providers like Vertex)."""
        from livekit.agents.llm.llm import FunctionToolCall
        from livekit.agents.llm.utils import execute_function_call

        @function_tool
        async def remove_order_item(order_id: list[str]) -> str:
            return ",".join(order_id)

        tool_ctx = ToolContext([remove_order_item])
        raw_broken = '{"order_id": ["<|\\"|\\"O_WAAB70<|\\"|\\"]}'
        tool_call = FunctionToolCall(
            name="remove_order_item",
            arguments=raw_broken,
            call_id="call-canon-1",
        )

        result = await execute_function_call(tool_call, tool_ctx)
        assert result.fnc_call_out is not None
        assert result.fnc_call_out.is_error is False
        assert result.fnc_call_out.output == "O_WAAB70"

        # The arguments stored on the FunctionCall should now be valid JSON
        # that re-serializes cleanly to the repaired payload — so subsequent
        # LLM turns don't choke on broken syntax in the history.
        assert result.fnc_call.arguments != raw_broken
        parsed = json.loads(result.fnc_call.arguments)
        assert parsed == {"order_id": ["O_WAAB70"]}

    @pytest.mark.asyncio
    async def test_execute_function_call_canonicalizes_when_validation_fails(self):
        """When JSON parses (possibly via repair) but pydantic validation then
        fails, fnc_call.arguments must STILL be canonicalized — otherwise the
        broken raw payload propagates into chat history and the next LLM turn
        gets a 5xx from providers that re-serialize."""
        from livekit.agents.llm.llm import FunctionToolCall
        from livekit.agents.llm.utils import execute_function_call

        @function_tool
        async def take_int(arg1: int) -> str:
            return str(arg1)

        tool_ctx = ToolContext([take_int])
        # malformed JSON that json_repair can fix, but the value is the wrong
        # type for pydantic validation (string where int is required)
        raw_broken = '{arg1: "not_an_int"}'
        tool_call = FunctionToolCall(
            name="take_int", arguments=raw_broken, call_id="call-validate-fail"
        )

        result = await execute_function_call(tool_call, tool_ctx)

        # Validation failed
        assert result.fnc_call_out is not None
        assert result.fnc_call_out.is_error is True

        # But fnc_call.arguments was canonicalized despite the validation error
        assert result.fnc_call.arguments != raw_broken
        parsed = json.loads(result.fnc_call.arguments)
        assert parsed == {"arg1": "not_an_int"}


class TestNoParametersSchema:
    """Test that functions with no parameters generate valid JSON schema."""

    def test_legacy_schema_no_parameters_has_no_required(self):
        """Legacy schema for no-param function must not include 'required'."""
        params = build_legacy_openai_schema(mock_tool_3)["function"]["parameters"]
        assert "properties" in params
        assert params["properties"] == {}
        assert "required" not in params

    def test_strict_schema_no_parameters_has_no_required(self):
        """Strict schema for no-param function must not include 'required'."""
        params = build_strict_openai_schema(mock_tool_3)["function"]["parameters"]
        assert "properties" in params
        assert params["properties"] == {}
        assert "required" not in params


class _NullableEnumModel(BaseModel):
    status: Literal["active", "inactive"] | None = Field(None)


class _NullableBoolModel(BaseModel):
    flag: bool | None = Field(None)


class _NonNullableEnumModel(BaseModel):
    status: Literal["active", "inactive"] = Field(...)


class _Color(str, enum.Enum):
    RED = "red"
    GREEN = "green"


class _SharedEnumModel(BaseModel):
    required: _Color
    first: Annotated[_Color, Field(description="first")] | None
    second: Annotated[_Color, Field(description="second")] | None


class TestStrictJsonSchema:
    def test_nullable_enum_does_not_add_null_to_the_shared_definition(self):
        # each nullable use expands the same `$defs` entry; the null it adds must not
        # reach that entry, the required field that refs it, or the other nullable use
        schema = to_strict_json_schema(_SharedEnumModel)
        assert schema["$defs"]["_Color"]["enum"] == ["red", "green"]
        assert schema["properties"]["first"]["enum"] == ["red", "green", None]
        assert schema["properties"]["second"]["enum"] == ["red", "green", None]

    def test_nullable_enum_includes_null_in_enum(self):
        schema = to_strict_json_schema(_NullableEnumModel)
        status = schema["properties"]["status"]
        assert None in status["enum"], f"enum should contain None: {status}"
        assert "null" in status["type"], f"type should contain 'null': {status}"

    def test_nullable_bool_has_null_type(self):
        schema = to_strict_json_schema(_NullableBoolModel)
        flag = schema["properties"]["flag"]
        assert "enum" not in flag, f"bool field should not have enum: {flag}"
        assert "null" in flag["type"], f"type should contain 'null': {flag}"

    def test_non_nullable_enum_excludes_null(self):
        schema = to_strict_json_schema(_NonNullableEnumModel)
        status = schema["properties"]["status"]
        assert None not in status["enum"], f"enum should not contain None: {status}"
        assert "null" not in status.get("type", []), f"type should not contain 'null': {status}"


class _RecursiveStep(BaseModel):
    name: str
    next: Annotated["_RecursiveStep", Field(description="next step")] | None = None


class _RecursiveItem(BaseModel):
    name: str
    children: list[Annotated["_RecursiveItem", Field(description="child item")]]


class _RequiredRecursiveNode(BaseModel):
    name: str
    child: Annotated["_RequiredRecursiveNode", Field(description="required child")]


class _MutualNodeA(BaseModel):
    name: str
    b: Annotated["_MutualNodeB", Field(description="node b")] | None = None


class _MutualNodeB(BaseModel):
    name: str
    a: Annotated[_MutualNodeA, Field(description="node a")] | None = None


_MutualNodeA.model_rebuild()


class _MutualListA(BaseModel):
    label: str
    bs: list[Annotated["_MutualListB", Field(description="list of b")]]


class _MutualListB(BaseModel):
    label: str
    as_: list[Annotated[_MutualListA, Field(description="list of a")]]


_MutualListA.model_rebuild()


class _CycleA(BaseModel):
    b: Annotated["_CycleB", Field(description="to b")] | None = None


class _CycleB(BaseModel):
    c: Annotated["_CycleC", Field(description="to c")] | None = None


class _CycleC(BaseModel):
    a: Annotated[_CycleA, Field(description="back to a")] | None = None


_CycleA.model_rebuild()
_CycleB.model_rebuild()


class _MultiBranchRecursive(BaseModel):
    name: str
    nxt: Annotated["_MultiBranchRecursive", Field(description="next branch")] | int | None = None


class _BothDescsRecursive(BaseModel):
    name: str
    nxt: Annotated["_BothDescsRecursive", Field(description="inner desc")] | None = Field(
        default=None, description="outer desc"
    )


class _MultiSiblingRecursive(BaseModel):
    name: str
    nxt: (
        Annotated[
            "_MultiSiblingRecursive",
            Field(
                description="multi sibling",
                title="CustomTitle",
                examples=[{"name": "leaf", "nxt": None}],
            ),
        ]
        | None
    ) = None


class _ReversedNullableRecursive(BaseModel):
    name: str
    nxt: None | Annotated["_ReversedNullableRecursive", Field(description="reversed next")] = None


class _KeywordNamedFieldsA(BaseModel):
    default: Annotated["_KeywordNamedFieldsB", Field(description="default field")] | None = None


class _KeywordNamedFieldsB(BaseModel):
    enum: Annotated[_KeywordNamedFieldsA, Field(description="enum field")] | None = None


_KeywordNamedFieldsA.model_rebuild()


class _NonRecursiveLeaf(BaseModel):
    value: int


class _DiamondNonRecursive(BaseModel):
    first: Annotated[_NonRecursiveLeaf, Field(description="first leaf")]
    second: Annotated[_NonRecursiveLeaf, Field(description="second leaf")]


class _MiddleHoldingRecursive(BaseModel):
    items: list[Annotated[_RecursiveItem, Field(description="middle item")]]


class _OuterHoldingMiddle(BaseModel):
    middle: Annotated[_MiddleHoldingRecursive, Field(description="outer middle")]


@pydantic_dataclass
class _RecursiveDataclassNode:
    val: int
    next: Annotated["_RecursiveDataclassNode", Field(description="next dc node")] | None = None


_OPENAI_STRICT_FORBIDDEN_KEYWORDS = frozenset(
    {
        "allOf",
        "oneOf",
        "not",
        "if",
        "then",
        "else",
        "dependentRequired",
        "dependentSchemas",
        "dependencies",
        "patternProperties",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
        "default",
        "title",
        "discriminator",
    }
)


def _assert_valid_strict_schema(schema: dict[str, Any]) -> None:
    """Assert OpenAI strict JSON Schema invariants and JSON serializability."""
    # Must serialize with zero Python reference cycles.
    json.dumps(schema)
    # Must be a valid Draft 2020-12 JSON Schema.
    jsonschema.Draft202012Validator.check_schema(schema)

    assert schema.get("type") == "object", f"root must be object: {schema}"
    assert "$ref" not in schema, f"root must not have $ref: {schema}"
    assert "anyOf" not in schema, f"root must not have anyOf: {schema}"

    def _walk(node: object, path: str = "$") -> None:
        if isinstance(node, dict):
            if "$ref" in node:
                assert len(node) == 1, f"$ref has disallowed siblings at {path}: {sorted(node)}"
                ref = node["$ref"]
                assert isinstance(ref, str)
                target = resolve_ref(root=schema, ref=ref)
                assert isinstance(target, dict), f"$ref target missing at {path}: {ref}"
            for forbidden in _OPENAI_STRICT_FORBIDDEN_KEYWORDS:
                assert forbidden not in node, f"{forbidden} not allowed at {path}: {node}"
            assert node != {}, f"empty schema not allowed at {path}"

            typ = node.get("type")
            is_obj = typ == "object" or (isinstance(typ, list) and "object" in typ)
            if is_obj:
                assert node.get("additionalProperties") is False, (
                    f"object missing additionalProperties=false at {path}: {node}"
                )
                props = node.get("properties")
                if isinstance(props, dict) and props:
                    assert node.get("required") == list(props.keys()), (
                        f"required must match properties at {path}: {node}"
                    )

            for k, v in node.items():
                if k in ("examples", "enum", "const"):
                    continue
                if k in ("properties", "$defs", "definitions") and isinstance(v, dict):
                    for child_name, child_schema in v.items():
                        _walk(child_schema, f"{path}.{k}.{child_name}")
                else:
                    _walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _walk(item, f"{path}[{i}]")

    _walk(schema)


class TestRecursiveStrictJsonSchema:
    @pytest.mark.parametrize("null_sentinel", [False, True])
    def test_nullable_recursive_field_with_description(self, null_sentinel: bool):
        schema = to_strict_json_schema(_RecursiveStep, null_sentinel_for_defaults=null_sentinel)
        _assert_valid_strict_schema(schema)

        next_prop = schema["properties"]["next"]
        assert next_prop == {
            "anyOf": [{"$ref": "#/$defs/_RecursiveStep"}, {"type": "null"}],
            "description": "next step",
        }
        assert schema["$defs"]["_RecursiveStep"]["properties"]["next"] == next_prop
        assert _json_schema_allows_null(next_prop, root=schema)

        validator = jsonschema.Draft202012Validator(schema)
        validator.validate({"name": "a", "next": None})
        validator.validate({"name": "a", "next": {"name": "b", "next": None}})
        with pytest.raises(jsonschema.ValidationError):
            validator.validate({"name": "a", "next": {"name": "b", "extra": 1, "next": None}})

    @pytest.mark.parametrize("null_sentinel", [False, True])
    def test_list_recursive_field_with_description(self, null_sentinel: bool):
        schema = to_strict_json_schema(_RecursiveItem, null_sentinel_for_defaults=null_sentinel)
        _assert_valid_strict_schema(schema)

        items_schema = schema["properties"]["children"]["items"]
        assert items_schema == {
            "anyOf": [{"$ref": "#/$defs/_RecursiveItem"}],
            "description": "child item",
        }
        assert schema["$defs"]["_RecursiveItem"]["properties"]["children"]["items"] == items_schema

        validator = jsonschema.Draft202012Validator(schema)
        validator.validate({"name": "root", "children": []})
        validator.validate(
            {
                "name": "root",
                "children": [{"name": "c1", "children": [{"name": "c2", "children": []}]}],
            }
        )
        with pytest.raises(jsonschema.ValidationError):
            validator.validate({"name": "root", "children": [{"name": "missing_children"}]})

    def test_required_recursive_field_with_description(self):
        schema = to_strict_json_schema(_RequiredRecursiveNode)
        _assert_valid_strict_schema(schema)

        child_prop = schema["properties"]["child"]
        assert child_prop == {
            "anyOf": [{"$ref": "#/$defs/_RequiredRecursiveNode"}],
            "description": "required child",
        }

    def test_mutual_recursion_nullable_with_descriptions(self):
        schema = to_strict_json_schema(_MutualNodeA)
        _assert_valid_strict_schema(schema)

        assert schema["properties"]["b"] == {
            "anyOf": [{"$ref": "#/$defs/_MutualNodeB"}, {"type": "null"}],
            "description": "node b",
        }
        assert schema["$defs"]["_MutualNodeA"]["properties"]["b"] == {
            "anyOf": [{"$ref": "#/$defs/_MutualNodeB"}, {"type": "null"}],
            "description": "node b",
        }
        assert schema["$defs"]["_MutualNodeB"]["properties"]["a"] == {
            "anyOf": [{"$ref": "#/$defs/_MutualNodeA"}, {"type": "null"}],
            "description": "node a",
        }

        validator = jsonschema.Draft202012Validator(schema)
        validator.validate({"name": "a1", "b": {"name": "b1", "a": {"name": "a2", "b": None}}})

    def test_mutual_recursion_list_with_descriptions(self):
        schema = to_strict_json_schema(_MutualListA)
        _assert_valid_strict_schema(schema)

        assert schema["$defs"]["_MutualListA"]["properties"]["bs"]["items"] == {
            "anyOf": [{"$ref": "#/$defs/_MutualListB"}],
            "description": "list of b",
        }
        assert schema["$defs"]["_MutualListB"]["properties"]["as_"]["items"] == {
            "anyOf": [{"$ref": "#/$defs/_MutualListA"}],
            "description": "list of a",
        }

    def test_three_way_mutual_recursion_with_descriptions(self):
        schema = to_strict_json_schema(_CycleA)
        _assert_valid_strict_schema(schema)

        assert schema["$defs"]["_CycleA"]["properties"]["b"]["description"] == "to b"
        assert schema["$defs"]["_CycleB"]["properties"]["c"]["description"] == "to c"
        assert schema["$defs"]["_CycleC"]["properties"]["a"]["description"] == "back to a"

    def test_multi_branch_union_preserves_branch_description(self):
        schema = to_strict_json_schema(_MultiBranchRecursive)
        _assert_valid_strict_schema(schema)

        nxt = schema["properties"]["nxt"]
        assert "description" not in nxt
        assert nxt["anyOf"] == [
            {"anyOf": [{"$ref": "#/$defs/_MultiBranchRecursive"}], "description": "next branch"},
            {"type": "integer"},
            {"type": "null"},
        ]

        validator = jsonschema.Draft202012Validator(schema)
        validator.validate({"name": "a", "nxt": 42})
        validator.validate({"name": "a", "nxt": None})
        validator.validate({"name": "a", "nxt": {"name": "b", "nxt": None}})

    def test_colliding_outer_and_inner_descriptions_both_preserved(self):
        schema = to_strict_json_schema(_BothDescsRecursive)
        _assert_valid_strict_schema(schema)

        nxt = schema["properties"]["nxt"]
        assert nxt == {
            "description": "outer desc",
            "anyOf": [
                {"anyOf": [{"$ref": "#/$defs/_BothDescsRecursive"}], "description": "inner desc"},
                {"type": "null"},
            ],
        }

    def test_multiple_siblings_and_reversed_nullable_union(self):
        schema = to_strict_json_schema(_MultiSiblingRecursive)
        _assert_valid_strict_schema(schema)

        nxt = schema["properties"]["nxt"]
        assert nxt == {
            "anyOf": [{"$ref": "#/$defs/_MultiSiblingRecursive"}, {"type": "null"}],
            "description": "multi sibling",
            "examples": [{"name": "leaf", "nxt": None}],
        }

        rev_schema = to_strict_json_schema(_ReversedNullableRecursive)
        _assert_valid_strict_schema(rev_schema)
        assert rev_schema["properties"]["nxt"] == {
            "anyOf": [{"$ref": "#/$defs/_ReversedNullableRecursive"}, {"type": "null"}],
            "description": "reversed next",
        }

        # Raw schema with {"type": "null"} placed first preserves variant order.
        raw_null_first: dict[str, Any] = {
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "nxt": {
                            "anyOf": [
                                {"type": "null"},
                                {"$ref": "#/$defs/Node", "description": "null-first next"},
                            ]
                        }
                    },
                }
            },
            "$ref": "#/$defs/Node",
        }
        strict_null_first = _ensure_strict_json_schema(
            raw_null_first, path=(), root=raw_null_first, null_sentinel_for_defaults=False
        )
        _assert_valid_strict_schema(strict_null_first)
        assert strict_null_first["properties"]["nxt"] == {
            "anyOf": [{"type": "null"}, {"$ref": "#/$defs/Node"}],
            "description": "null-first next",
        }

    def test_mutual_recursion_with_schema_keyword_property_names(self):
        # Property names matching JSON Schema keywords ("default", "enum") must still be
        # traversed when detecting mutual recursion cycles.
        schema = to_strict_json_schema(_KeywordNamedFieldsA)
        _assert_valid_strict_schema(schema)
        assert schema["$defs"]["_KeywordNamedFieldsA"]["properties"]["default"] == {
            "anyOf": [{"$ref": "#/$defs/_KeywordNamedFieldsB"}, {"type": "null"}],
            "description": "default field",
        }
        assert schema["$defs"]["_KeywordNamedFieldsB"]["properties"]["enum"] == {
            "anyOf": [{"$ref": "#/$defs/_KeywordNamedFieldsA"}, {"type": "null"}],
            "description": "enum field",
        }

    def test_non_recursive_ref_with_description_inlines_without_aliasing(self):
        schema = to_strict_json_schema(_DiamondNonRecursive)
        _assert_valid_strict_schema(schema)

        first = schema["properties"]["first"]
        second = schema["properties"]["second"]
        assert first["type"] == "object"
        assert first["description"] == "first leaf"
        assert second["type"] == "object"
        assert second["description"] == "second leaf"
        assert first["properties"] is not second["properties"]
        assert first["properties"] is not schema["$defs"]["_NonRecursiveLeaf"]["properties"]
        assert first["properties"]["value"] is not second["properties"]["value"]
        assert (
            first["properties"]["value"]
            is not schema["$defs"]["_NonRecursiveLeaf"]["properties"]["value"]
        )

    def test_non_recursive_wrapper_chain_around_recursive_model(self):
        schema = to_strict_json_schema(_OuterHoldingMiddle)
        _assert_valid_strict_schema(schema)

        middle = schema["properties"]["middle"]
        assert middle["type"] == "object"
        assert middle["description"] == "outer middle"
        # Inside the inlined _RecursiveItem, the recursive children.items must stay a ref wrapper
        # rather than being unwrapped and re-inlined on the outer pass.
        item_schema = middle["properties"]["items"]["items"]
        assert item_schema["type"] == "object"
        assert item_schema["description"] == "middle item"
        assert item_schema["properties"]["children"]["items"] == {
            "anyOf": [{"$ref": "#/$defs/_RecursiveItem"}],
            "description": "child item",
        }

    def test_recursive_type_adapter_dataclass(self):
        schema = to_strict_json_schema(TypeAdapter(_RecursiveDataclassNode))
        _assert_valid_strict_schema(schema)
        assert schema["properties"]["next"] == {
            "anyOf": [{"$ref": "#/$defs/_RecursiveDataclassNode"}, {"type": "null"}],
            "description": "next dc node",
        }

    def test_function_tool_with_recursive_described_models(self):
        @function_tool
        async def run_workflow(step: _RecursiveStep, item: _RecursiveItem) -> str:
            """Run a recursive workflow.

            Args:
                step: The starting step.
                item: The root item.
            """
            return f"{step.name}:{item.name}"

        tool_schema = build_strict_openai_schema(run_workflow)
        params = tool_schema["function"]["parameters"]
        _assert_valid_strict_schema(params)

        assert params["properties"]["step"]["description"] == "The starting step."
        assert params["properties"]["step"]["properties"]["next"] == {
            "anyOf": [{"$ref": "#/$defs/_RecursiveStep"}, {"type": "null"}],
            "description": "next step",
        }
        assert params["properties"]["item"]["description"] == "The root item."
        assert params["properties"]["item"]["properties"]["children"]["items"] == {
            "anyOf": [{"$ref": "#/$defs/_RecursiveItem"}],
            "description": "child item",
        }

        args, _ = prepare_function_arguments(
            fnc=run_workflow,
            json_arguments=json.dumps(
                {
                    "step": {"name": "s1", "next": {"name": "s2", "next": None}},
                    "item": {"name": "i1", "children": [{"name": "i2", "children": []}]},
                }
            ),
        )
        assert isinstance(args[0], _RecursiveStep)
        assert args[0].next is not None and args[0].next.name == "s2"
        assert isinstance(args[1], _RecursiveItem)
        assert args[1].children[0].name == "i2"

    def test_raw_allof_and_open_anyof_recursive_refs_and_idempotency(self):
        # allOf single-element wrapper around recursive $ref + description
        allof_raw: dict[str, Any] = {
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "next": {
                            "allOf": [{"$ref": "#/$defs/Node"}],
                            "description": "via allOf",
                        },
                        "open_next": {
                            "anyOf": [{"$ref": "#/$defs/Node"}, {}],
                            "description": "via open anyOf",
                        },
                    },
                }
            },
            "$ref": "#/$defs/Node",
        }
        strict = _ensure_strict_json_schema(
            allof_raw, path=(), root=allof_raw, null_sentinel_for_defaults=False
        )
        _assert_valid_strict_schema(strict)
        assert strict["properties"]["next"] == {
            "anyOf": [{"$ref": "#/$defs/Node"}],
            "description": "via allOf",
        }
        assert strict["properties"]["open_next"] == {
            "anyOf": [{"$ref": "#/$defs/Node"}],
            "description": "via open anyOf",
        }

        # Re-running _ensure_strict_json_schema must be idempotent.
        again_input = copy.deepcopy(strict)
        again = _ensure_strict_json_schema(
            again_input, path=(), root=again_input, null_sentinel_for_defaults=False
        )
        assert again == strict

    def test_constraining_sibling_not_hoisted_onto_nullable_union(self):
        # If a single-ref anyOf branch carries a constraining keyword (not pure annotation),
        # flattening it onto the enclosing nullable union would break nullability.
        raw: dict[str, Any] = {
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "next": {
                            "anyOf": [
                                {
                                    "anyOf": [{"$ref": "#/$defs/Node"}],
                                    "type": "object",
                                    "additionalProperties": False,
                                },
                                {"type": "null"},
                            ]
                        },
                    },
                }
            },
            "$ref": "#/$defs/Node",
        }
        strict = _ensure_strict_json_schema(
            raw, path=(), root=raw, null_sentinel_for_defaults=False
        )
        _assert_valid_strict_schema(strict)
        assert _json_schema_allows_null(strict["properties"]["next"], root=strict)
        validator = jsonschema.Draft202012Validator(strict)
        validator.validate({"name": "a", "next": None})

    @pytest.mark.parametrize(
        ("sibling_constraints", "null_sentinel"),
        [
            (
                {
                    "description": "allowed child node",
                    "anyOf": [
                        {"properties": {"label": {"const": "leaf_a"}}},
                        {"properties": {"label": {"const": "leaf_b"}}},
                    ],
                },
                False,
            ),
            (
                {
                    "oneOf": [
                        {"properties": {"label": {"const": "leaf_a"}}},
                        {"properties": {"label": {"const": "leaf_b"}}},
                    ],
                },
                False,
            ),
            (
                {
                    "allOf": [
                        {"properties": {"label": {"const": "leaf_a"}}},
                        {"required": ["label"]},
                    ],
                },
                False,
            ),
            (
                {
                    "default": None,
                    "anyOf": [
                        {"properties": {"label": {"const": "leaf_a"}}},
                        {"properties": {"label": {"const": "leaf_b"}}},
                    ],
                },
                True,
            ),
            ({"properties": {"label": {"const": "leaf_a"}}}, False),
        ],
        ids=["anyOf", "oneOf", "allOf", "anyOf-with-default", "direct-properties"],
    )
    def test_recursive_ref_with_constraining_siblings_raises_instead_of_emitting_allof(
        self, sibling_constraints: dict[str, Any], null_sentinel: bool
    ):
        # OpenAI strict mode forbids both `$ref` siblings and `allOf`, so intersecting a
        # recursive `$ref` with constraining siblings must fail loudly rather than emit `allOf`.
        raw: dict[str, Any] = {
            "$defs": {
                "Tree": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "children": {
                            "type": "array",
                            "items": {"$ref": "#/$defs/Tree", **sibling_constraints},
                        },
                    },
                    "required": ["label", "children"],
                }
            },
            "$ref": "#/$defs/Tree",
        }
        with pytest.raises(ValueError, match="allOf"):
            _ensure_strict_json_schema(
                raw, path=(), root=raw, null_sentinel_for_defaults=null_sentinel
            )

    def test_defaulted_tool_field_preserves_stricter_bounds_across_ref_merge(self):
        ShortStr = TypeAliasType("ShortStr", Annotated[str, Field(max_length=3)])
        LongStr = TypeAliasType("LongStr", Annotated[str, Field(max_length=10)])

        @function_tool
        async def tag_item(
            ref_stricter: Annotated[ShortStr, Field(json_schema_extra={"maxLength": 5})] = "ok",
            sib_stricter: Annotated[LongStr, Field(json_schema_extra={"maxLength": 4})] = "ok",
        ) -> str:
            """Tag an item."""
            return f"{ref_stricter}:{sib_stricter}"

        params = build_strict_openai_schema(tag_item)["function"]["parameters"]
        _assert_valid_strict_schema(params)
        assert params["properties"]["ref_stricter"]["maxLength"] == 3
        assert params["properties"]["sib_stricter"]["maxLength"] == 4
        assert _json_schema_allows_null(params["properties"]["ref_stricter"], root=params)
        assert _json_schema_allows_null(params["properties"]["sib_stricter"], root=params)

        validator = jsonschema.Draft202012Validator(params)
        validator.validate({"ref_stricter": None, "sib_stricter": None})
        validator.validate({"ref_stricter": "abc", "sib_stricter": "abcd"})
        with pytest.raises(jsonschema.ValidationError):
            validator.validate({"ref_stricter": "abcd", "sib_stricter": "ok"})
        with pytest.raises(jsonschema.ValidationError):
            validator.validate({"ref_stricter": "ok", "sib_stricter": "abcde"})

        # Decode pipeline matches the wire schema: null uses defaults, "abcd" fails pydantic.
        args, _ = prepare_function_arguments(
            fnc=tag_item, json_arguments='{"ref_stricter": null, "sib_stricter": null}'
        )
        assert args == ("ok", "ok")
        with pytest.raises(ToolError):
            prepare_function_arguments(
                fnc=tag_item, json_arguments='{"ref_stricter": "abcd", "sib_stricter": "ok"}'
            )

    @pytest.mark.parametrize("null_sentinel", [False, True])
    def test_ref_merge_intersects_bounds_types_and_enums(self, null_sentinel: bool):
        raw: dict[str, Any] = {
            "$defs": {
                "StrB": {"type": "string", "minLength": 2, "maxLength": 4},
                "NumInc": {"type": "number", "minimum": 1, "maximum": 10},
                "NumExc": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 10},
                "ArrB": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 2,
                    "maxItems": 4,
                },
                "ObjB": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}},
                    "minProperties": 1,
                    "maxProperties": 3,
                },
                "IntEnum": {"type": "integer", "enum": [1, 2, 3]},
                "StrEnum": {"type": "string", "enum": ["a", "bb", "cccc"]},
                "ConstOne": {"const": 1},
            },
            "type": "object",
            "properties": {
                "s": {"$ref": "#/$defs/StrB", "minLength": 1, "maxLength": 8, "default": "ab"},
                "n_tie": {
                    "$ref": "#/$defs/NumInc",
                    "exclusiveMinimum": 1,
                    "exclusiveMaximum": 10,
                    "default": 5,
                },
                "n_inc_tighter": {
                    "$ref": "#/$defs/NumExc",
                    "minimum": 2,
                    "maximum": 5,
                    "default": 3,
                },
                "n_narrow_int": {"$ref": "#/$defs/NumInc", "type": "integer", "default": 5},
                "arr": {"$ref": "#/$defs/ArrB", "minItems": 1, "maxItems": 9, "default": [1, 2]},
                "obj": {
                    "$ref": "#/$defs/ObjB",
                    "minProperties": 0,
                    "maxProperties": 9,
                    "default": {"a": 1},
                },
                "bool_not_int": {"$ref": "#/$defs/IntEnum", "enum": [True, 2]},
                "filtered_enum": {"$ref": "#/$defs/StrEnum", "maxLength": 2, "default": "a"},
                "int_float_const": {"$ref": "#/$defs/ConstOne", "const": 1.0},
                "constrained_anyof": {
                    "type": "string",
                    "default": "ok",
                    "anyOf": [{"minLength": 2}, {"const": "x"}],
                },
            },
        }
        strict = _ensure_strict_json_schema(
            raw, path=(), root=raw, null_sentinel_for_defaults=null_sentinel
        )
        _assert_valid_strict_schema(strict)
        p = strict["properties"]

        assert (p["s"]["minLength"], p["s"]["maxLength"]) == (2, 4)
        assert p["n_tie"]["exclusiveMinimum"] == 1 and "minimum" not in p["n_tie"]
        assert p["n_tie"]["exclusiveMaximum"] == 10 and "maximum" not in p["n_tie"]
        assert p["n_inc_tighter"]["minimum"] == 2 and "exclusiveMinimum" not in p["n_inc_tighter"]
        assert p["n_inc_tighter"]["maximum"] == 5 and "exclusiveMaximum" not in p["n_inc_tighter"]
        assert p["n_narrow_int"]["type"] == (["integer", "null"] if null_sentinel else "integer")
        assert (p["arr"]["minItems"], p["arr"]["maxItems"]) == (2, 4)
        assert (p["obj"]["minProperties"], p["obj"]["maxProperties"]) == (1, 3)
        # True != 1 in JSON Schema, so only 2 survives intersection.
        assert p["bool_not_int"]["enum"] == [2]
        assert p["filtered_enum"]["enum"] == (["a", "bb", None] if null_sentinel else ["a", "bb"])
        assert p["int_float_const"]["const"] in (1, 1.0)

        validator = jsonschema.Draft202012Validator(strict)
        valid: dict[str, Any] = {
            "s": "ab",
            "n_tie": 5,
            "n_inc_tighter": 5,
            "n_narrow_int": 5,
            "arr": [1, 2],
            "obj": {"a": 1},
            "bool_not_int": 2,
            "filtered_enum": "a",
            "int_float_const": 1,
            "constrained_anyof": "ok",
        }
        validator.validate(valid)
        with pytest.raises(jsonschema.ValidationError):
            validator.validate({**valid, "n_tie": 10})
        with pytest.raises(jsonschema.ValidationError):
            validator.validate({**valid, "n_tie": 1})
        with pytest.raises(jsonschema.ValidationError):
            validator.validate({**valid, "constrained_anyof": "a"})
        if null_sentinel:
            validator.validate(
                {**valid, "s": None, "constrained_anyof": None, "filtered_enum": None}
            )

    @pytest.mark.parametrize(
        ("def_schema", "sibling"),
        [
            ({"type": "string", "maxLength": 3}, {"minLength": 5}),
            ({"type": "number", "exclusiveMinimum": 5}, {"maximum": 5}),
            ({"type": "integer", "exclusiveMinimum": 5}, {"exclusiveMaximum": 6}),
            ({"type": "string"}, {"type": "integer"}),
            ({"type": "string", "enum": ["a", "b"]}, {"enum": ["c", "d"]}),
            ({"const": "a"}, {"const": "b"}),
            ({"const": True}, {"const": 1}),
            ({"const": None}, {"type": "string"}),
            ({"type": "string", "const": "hello"}, {"maxLength": 3}),
            ({"type": "string", "pattern": "^[a-z]+$"}, {"pattern": "^a.*$"}),
            ({"type": "string", "format": "email"}, {"format": "uuid"}),
            ({"type": "integer", "multipleOf": 2}, {"multipleOf": 3}),
            ({"type": "string", "maxLength": 3}, {"maxLength": True}),
        ],
        ids=[
            "min-gt-max-length",
            "exclusive-min-eq-max",
            "empty-int-interval",
            "disjoint-types",
            "disjoint-enums",
            "conflicting-const",
            "bool-vs-int-const",
            "null-const-vs-string",
            "const-violates-max-length",
            "conflicting-pattern",
            "conflicting-format",
            "conflicting-multiple-of",
            "bool-max-length",
        ],
    )
    def test_ref_merge_conflicting_constraints_raise(
        self, def_schema: dict[str, Any], sibling: dict[str, Any]
    ):
        raw: dict[str, Any] = {
            "$defs": {"Target": def_schema},
            "type": "object",
            "properties": {"x": {"$ref": "#/$defs/Target", **sibling}},
        }
        with pytest.raises(ValueError):
            _ensure_strict_json_schema(raw, path=(), root=raw, null_sentinel_for_defaults=True)

    def test_non_constraining_custom_extensions_override_and_survive_recursion(self):
        class Card(BaseModel):
            model_config = ConfigDict(json_schema_extra={"x-ui": "card", "x-keep": {"k": 1}})
            v: int

        default_card = Card(v=1)

        @function_tool
        async def show_cards(
            a: Annotated[Card, Field(json_schema_extra={"x-ui": "row"})],
            b: Annotated[Card, Field(json_schema_extra={"x-ui": False})],
            c: Annotated[Card, Field(json_schema_extra={"x-ui": "defaulted"})] = default_card,
        ) -> str:
            """Show cards."""
            return f"{a.v}:{b.v}:{c.v}"

        params = build_strict_openai_schema(show_cards)["function"]["parameters"]
        _assert_valid_strict_schema(params)
        assert params["properties"]["a"]["x-ui"] == "row"
        assert params["properties"]["a"]["x-keep"] == {"k": 1}
        assert params["properties"]["a"]["x-keep"] is not params["$defs"]["Card"]["x-keep"]
        assert params["properties"]["b"]["x-ui"] is False
        assert params["properties"]["c"]["x-ui"] == "defaulted"
        assert _json_schema_allows_null(params["properties"]["c"], root=params)

        # Constraining `additionalProperties: True` on the field must still be rejected.
        @function_tool
        async def bad_extra(
            a: Annotated[Card, Field(json_schema_extra={"additionalProperties": True})],
        ) -> str:
            """Bad extra."""
            return str(a.v)

        with pytest.raises(ValueError, match="additionalProperties"):
            build_strict_openai_schema(bad_extra)

        # Custom non-constraining metadata on recursive $refs must be preserved without error.
        class XNode(BaseModel):
            name: str
            children: list[Annotated["XNode", Field(json_schema_extra={"x-ui": "tree"})]]
            nxt: Annotated["XNode", Field(json_schema_extra={"x-ui": "link"})] | None = None
            colliding: Annotated["XNode", Field(json_schema_extra={"x-ui": "inner"})] | None = (
                Field(default=None, json_schema_extra={"x-ui": "outer"})
            )

        schema = to_strict_json_schema(XNode)
        _assert_valid_strict_schema(schema)
        assert schema["properties"]["children"]["items"] == {
            "x-ui": "tree",
            "anyOf": [{"$ref": "#/$defs/XNode"}],
        }
        assert schema["properties"]["nxt"] == {
            "x-ui": "link",
            "anyOf": [{"$ref": "#/$defs/XNode"}, {"type": "null"}],
        }
        assert schema["properties"]["colliding"] == {
            "x-ui": "outer",
            "anyOf": [
                {"x-ui": "inner", "anyOf": [{"$ref": "#/$defs/XNode"}]},
                {"type": "null"},
            ],
        }
        again = _ensure_strict_json_schema(
            copy.deepcopy(schema),
            path=(),
            root=copy.deepcopy(schema),
            null_sentinel_for_defaults=False,
        )
        assert again == schema

    def test_ref_merge_unions_required_lists_and_rejects_undeclared(self):
        class Options(BaseModel):
            name: str = "default"
            count: int = 1

        class StrictPair(BaseModel):
            name: str
            count: int

        class Empty(BaseModel):
            pass

        default_options = Options()
        default_empty = Empty()

        @function_tool
        async def run_options(
            empty_req: Annotated[Options, Field(json_schema_extra={"required": []})],
            subset_req: Annotated[Options, Field(json_schema_extra={"required": ["name"]})],
            both_req_subset: Annotated[StrictPair, Field(json_schema_extra={"required": ["name"]})],
            defaulted_subset: Annotated[
                Options, Field(json_schema_extra={"required": ["count"]})
            ] = default_options,
            empty_model: Annotated[
                Empty, Field(json_schema_extra={"required": []})
            ] = default_empty,
        ) -> str:
            """Run options."""
            return f"{empty_req.name}:{subset_req.name}:{both_req_subset.name}:{defaulted_subset.name}:{empty_model}"

        params = build_strict_openai_schema(run_options)["function"]["parameters"]
        _assert_valid_strict_schema(params)
        for key in ("empty_req", "subset_req", "both_req_subset", "defaulted_subset"):
            assert params["properties"][key]["required"] == ["name", "count"]
        assert _json_schema_allows_null(params["properties"]["defaulted_subset"], root=params)
        assert params["properties"]["empty_model"]["required"] == []

        # Requiring an undeclared property on a non-nullable object must raise.
        @function_tool
        async def bad_required(
            opts: Annotated[Options, Field(json_schema_extra={"required": ["ghost"]})],
        ) -> str:
            """Bad required."""
            return opts.name

        with pytest.raises(ValueError, match="ghost"):
            build_strict_openai_schema(bad_required)

        # Invalid non-list / non-string `required` values must raise.
        for invalid_req in ("name", [123]):
            raw_invalid: dict[str, Any] = {
                "$defs": {"O": {"type": "object", "properties": {"name": {"type": "string"}}}},
                "type": "object",
                "properties": {"o": {"$ref": "#/$defs/O", "required": invalid_req}},
            }
            with pytest.raises(ValueError, match="required"):
                _ensure_strict_json_schema(
                    raw_invalid, path=(), root=raw_invalid, null_sentinel_for_defaults=False
                )

        # On a nullable object, an undeclared required property eliminates only the object branch.
        raw_nullable_obj: dict[str, Any] = {
            "$defs": {
                "O": {
                    "type": ["object", "null"],
                    "properties": {"a": {"type": "integer"}},
                    "required": ["a"],
                    "additionalProperties": False,
                }
            },
            "type": "object",
            "properties": {"o": {"$ref": "#/$defs/O", "required": ["ghost"]}},
        }
        strict_nullable = _ensure_strict_json_schema(
            raw_nullable_obj, path=(), root=raw_nullable_obj, null_sentinel_for_defaults=False
        )
        _assert_valid_strict_schema(strict_nullable)
        assert strict_nullable["properties"]["o"] == {"type": "null"}
        validator = jsonschema.Draft202012Validator(strict_nullable)
        validator.validate({"o": None})
        with pytest.raises(jsonschema.ValidationError):
            validator.validate({"o": {"a": 1}})

    def test_recursive_array_ref_preserves_array_bounds_on_typed_wrapper(self):
        Tree = TypeAliasType(
            "Tree",
            list[
                str
                | Annotated[
                    "Tree",
                    Field(json_schema_extra={"minItems": 1, "maxItems": 3, "description": "sub"}),
                ]
            ],
        )

        @function_tool
        async def process_tree(tree: Tree) -> str:
            """Process a nested tree.

            Args:
                tree: Root tree (may be empty).
            """
            return str(tree)

        params = build_strict_openai_schema(process_tree)["function"]["parameters"]
        _assert_valid_strict_schema(params)
        nested_branch = params["$defs"]["Tree"]["items"]["anyOf"][1]
        assert nested_branch == {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "description": "sub",
            "anyOf": [{"$ref": "#/$defs/Tree"}],
        }

        # Root accepts [] and >3 elements; nested subtrees require 1..3 elements.
        validator = jsonschema.Draft202012Validator(params)
        validator.validate({"tree": []})
        validator.validate({"tree": ["a", "b", "c", "d"]})
        validator.validate({"tree": ["a", ["b", ["c"]]]})
        for invalid in ([[]], ["a", []], [["a", []]], [["a", "b", "c", "d"]]):
            with pytest.raises(jsonschema.ValidationError):
                validator.validate({"tree": invalid})

        # Idempotent on re-normalization.
        again = _ensure_strict_json_schema(
            copy.deepcopy(params),
            path=(),
            root=copy.deepcopy(params),
            null_sentinel_for_defaults=True,
        )
        assert again == params

        # Mutually recursive defaulted array & chained alias also preserve bounds cleanly.
        raw_mutual: dict[str, Any] = {
            "$defs": {
                "Alias": {"description": "alias", "anyOf": [{"$ref": "#/$defs/T"}]},
                "T": {"type": "array", "maxItems": 4, "items": {"$ref": "#/$defs/Holder"}},
                "Holder": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "sub": {"$ref": "#/$defs/Alias", "minItems": 1, "default": []},
                    },
                },
            },
            "type": "object",
            "properties": {"root": {"$ref": "#/$defs/Holder"}},
        }
        strict_mutual = _ensure_strict_json_schema(
            raw_mutual, path=(), root=raw_mutual, null_sentinel_for_defaults=True
        )
        _assert_valid_strict_schema(strict_mutual)
        v_mut = jsonschema.Draft202012Validator(strict_mutual)
        v_mut.validate({"root": {"name": "r", "sub": None}})
        v_mut.validate({"root": {"name": "r", "sub": [{"name": "c", "sub": None}]}})
        with pytest.raises(jsonschema.ValidationError):
            v_mut.validate({"root": {"name": "r", "sub": []}})

        # Unsupported or invalid siblings on recursive array $ref and minItems on object $ref raise.
        for bad_sib in (
            {"minItems": 5},
            {"minItems": True},
            {"minItems": -1},
            {"minItems": 1, "uniqueItems": True},
            {"minItems": 1, "items": {"type": "string"}},
            {"type": "string", "minItems": 1},
        ):
            raw_bad: dict[str, Any] = {
                "$defs": {
                    "T": {
                        "type": "array",
                        "maxItems": 4,
                        "items": {"$ref": "#/$defs/T", **bad_sib},
                    }
                },
                "type": "object",
                "properties": {"t": {"$ref": "#/$defs/T"}},
            }
            with pytest.raises(ValueError):
                _ensure_strict_json_schema(
                    raw_bad, path=(), root=raw_bad, null_sentinel_for_defaults=False
                )

        raw_obj_min_items: dict[str, Any] = {
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {"nxt": {"$ref": "#/$defs/Node", "minItems": 1}},
                }
            },
            "$ref": "#/$defs/Node",
        }
        with pytest.raises(ValueError, match="allOf"):
            _ensure_strict_json_schema(
                raw_obj_min_items,
                path=(),
                root=raw_obj_min_items,
                null_sentinel_for_defaults=False,
            )

    def test_multi_type_enum_with_default_null_sentinel(self):
        Mode = TypeAliasType("Mode", Literal["auto", 1])

        @function_tool
        async def set_mode(
            mode: Annotated[
                Mode, Field(json_schema_extra={"type": ["string", "integer"]})
            ] = "auto",
        ) -> str:
            """Set mode."""
            return str(mode)

        params = build_strict_openai_schema(set_mode)["function"]["parameters"]
        _assert_valid_strict_schema(params)
        assert params["properties"]["mode"] == {
            "type": ["string", "integer", "null"],
            "enum": ["auto", 1, None],
        }
        validator = jsonschema.Draft202012Validator(params)
        for valid_val in ("auto", 1, None):
            validator.validate({"mode": valid_val})
        for invalid_val in ("other", 2, True, 1.5):
            with pytest.raises(jsonschema.ValidationError):
                validator.validate({"mode": invalid_val})

        args, _ = prepare_function_arguments(fnc=set_mode, json_arguments='{"mode": null}')
        assert args == ("auto",)

        # Raw schema: multi-type $ref + default, non-enum multi-type union, and already-nullable.
        raw: dict[str, Any] = {
            "$defs": {"Mode": {"enum": ["auto", 1]}},
            "type": "object",
            "properties": {
                "mode": {
                    "$ref": "#/$defs/Mode",
                    "type": ["string", "integer"],
                    "default": "auto",
                },
                "multi": {"anyOf": [{"type": ["string", "integer"]}, {"type": "null"}]},
                "already_null": {
                    "anyOf": [
                        {"type": ["string", "null"], "enum": ["a", None]},
                        {"type": "null"},
                    ]
                },
            },
        }
        strict = _ensure_strict_json_schema(raw, path=(), root=raw, null_sentinel_for_defaults=True)
        _assert_valid_strict_schema(strict)
        assert strict["properties"]["mode"] == {
            "type": ["string", "integer", "null"],
            "enum": ["auto", 1, None],
        }
        assert strict["properties"]["multi"] == {"type": ["string", "integer", "null"]}
        assert strict["properties"]["already_null"] == {
            "type": ["string", "null"],
            "enum": ["a", None],
        }
        v_raw = jsonschema.Draft202012Validator(strict)
        v_raw.validate({"mode": None, "multi": None, "already_null": None})
        v_raw.validate({"mode": "auto", "multi": 1, "already_null": "a"})
        v_raw.validate({"mode": 1, "multi": "ok", "already_null": None})

    def test_crossed_type_specific_bounds_preserve_surviving_nullable_types(self):
        ShortCode = TypeAliasType("ShortCode", Annotated[str, Field(max_length=3)] | None)

        @function_tool
        async def use_codes(
            valid_code: Annotated[ShortCode, Field(description="still nullable short code")],
            crossed_code: Annotated[ShortCode, Field(json_schema_extra={"minLength": 4})],
            defaulted_crossed: Annotated[
                ShortCode, Field(json_schema_extra={"minLength": 4})
            ] = None,
        ) -> str:
            """Use short codes."""
            return f"{valid_code}:{crossed_code}:{defaulted_crossed}"

        params = build_strict_openai_schema(use_codes)["function"]["parameters"]
        _assert_valid_strict_schema(params)
        assert params["properties"]["valid_code"] == {
            "type": ["string", "null"],
            "maxLength": 3,
            "description": "still nullable short code",
        }
        assert params["properties"]["crossed_code"] == {"type": "null"}
        assert params["properties"]["defaulted_crossed"] == {"type": "null"}

        v_tool = jsonschema.Draft202012Validator(params)
        v_tool.validate({"valid_code": "abc", "crossed_code": None, "defaulted_crossed": None})
        v_tool.validate({"valid_code": None, "crossed_code": None, "defaulted_crossed": None})
        for bad_str in ("", "a", "abc", "abcd"):
            with pytest.raises(jsonschema.ValidationError):
                v_tool.validate(
                    {"valid_code": None, "crossed_code": bad_str, "defaulted_crossed": None}
                )

        # Cover array, object, number, integer, multi-type, and nullable-enum crossed bounds.
        raw: dict[str, Any] = {
            "$defs": {
                "NullArr": {
                    "anyOf": [
                        {"type": "array", "items": {"type": "integer"}, "maxItems": 2},
                        {"type": "null"},
                    ]
                },
                "NullObj": {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}},
                            "required": ["a"],
                            "additionalProperties": False,
                            "maxProperties": 1,
                        },
                        {"type": "null"},
                    ]
                },
                "NullNum": {"anyOf": [{"type": "number", "maximum": 5}, {"type": "null"}]},
                "NullInt": {
                    "anyOf": [{"type": "integer", "exclusiveMaximum": 6}, {"type": "null"}]
                },
                "NullNumOpen": {
                    "anyOf": [{"type": "number", "exclusiveMaximum": 6}, {"type": "null"}]
                },
                "StrOrInt": {"type": ["string", "integer"], "maxLength": 3, "minimum": 0},
                "NullStrEnum": {"type": ["string", "null"], "maxLength": 3, "enum": ["ab", None]},
            },
            "type": "object",
            "properties": {
                "arr": {"$ref": "#/$defs/NullArr", "minItems": 3},
                "obj": {"$ref": "#/$defs/NullObj", "minProperties": 2},
                "num": {"$ref": "#/$defs/NullNum", "exclusiveMinimum": 5},
                "int_": {"$ref": "#/$defs/NullInt", "exclusiveMinimum": 5},
                "num_open": {"$ref": "#/$defs/NullNumOpen", "exclusiveMinimum": 5},
                "str_or_int": {"$ref": "#/$defs/StrOrInt", "minLength": 4},
                "null_enum": {"$ref": "#/$defs/NullStrEnum", "minLength": 4},
            },
        }
        strict = _ensure_strict_json_schema(
            raw, path=(), root=raw, null_sentinel_for_defaults=False
        )
        _assert_valid_strict_schema(strict)
        p = strict["properties"]
        assert p["arr"] == {"type": "null"}
        assert p["obj"] == {"type": "null"}
        assert p["num"] == {"type": "null"}
        assert p["int_"] == {"type": "null"}
        assert p["num_open"] == {
            "type": ["number", "null"],
            "exclusiveMinimum": 5,
            "exclusiveMaximum": 6,
        }
        assert p["str_or_int"] == {"type": "integer", "minimum": 0}
        assert p["null_enum"] == {"type": "null", "enum": [None]}

        v = jsonschema.Draft202012Validator(strict)
        ok_doc = {
            "arr": None,
            "obj": None,
            "num": None,
            "int_": None,
            "num_open": 5.5,
            "str_or_int": 0,
            "null_enum": None,
        }
        v.validate(ok_doc)
        v.validate({**ok_doc, "num_open": None})
        for field, bad_val in (
            ("arr", []),
            ("obj", {"a": 1}),
            ("num", 5),
            ("int_", 5),
            ("int_", 5.5),
            ("num_open", 5),
            ("str_or_int", "ab"),
            ("null_enum", "ab"),
        ):
            with pytest.raises(jsonschema.ValidationError):
                v.validate({**ok_doc, field: bad_val})

        # Global impossibility still raises when every branch (or every enum value) is eliminated.
        for impossible_raw in (
            {
                "$defs": {"SI": {"type": ["string", "integer"], "maxLength": 3, "maximum": 5}},
                "type": "object",
                "properties": {"x": {"$ref": "#/$defs/SI", "minLength": 4, "minimum": 10}},
            },
            {
                "$defs": {"SE": {"type": ["string", "null"], "maxLength": 3, "enum": ["a", "bb"]}},
                "type": "object",
                "properties": {"x": {"$ref": "#/$defs/SE", "minLength": 4}},
            },
        ):
            with pytest.raises(ValueError):
                _ensure_strict_json_schema(
                    impossible_raw, path=(), root=impossible_raw, null_sentinel_for_defaults=False
                )


class _SentinelChildModel(BaseModel):
    x: int = 1


class _DefaultedFieldsModel(BaseModel):
    count: int = 5
    label: Literal["a", "b"] = "a"
    value: int | str = 5
    child: _SentinelChildModel = _SentinelChildModel()


class _DefaultedConstModel(BaseModel):
    tag: Literal["only"] = "only"


class TestNullSentinelForDefaults:
    """Tool schemas advertise null for defaulted fields — the tool-args pipeline
    resolves the sentinel in _prepare_function_arguments. Without the flag,
    defaults are dropped and fields stay required and non-nullable."""

    def test_sentinel_flag_advertises_null_for_all_defaulted_shapes(self):
        schema = to_strict_json_schema(_DefaultedFieldsModel, null_sentinel_for_defaults=True)
        for field in ("count", "label", "value", "child"):
            prop = schema["properties"][field]
            assert _json_schema_allows_null(prop, root=schema), f"{field}: {prop}"
            assert "default" not in prop

    def test_const_field_gets_no_sentinel(self):
        # a const has one legal value, which the model can always produce; a null branch
        # would contradict it and lose the only information the field carries
        schema = to_strict_json_schema(_DefaultedConstModel, null_sentinel_for_defaults=True)
        prop = schema["properties"]["tag"]
        assert prop == {"const": "only", "type": "string"}
        assert not _json_schema_allows_null(prop, root=schema)

    def test_no_flag_keeps_defaulted_fields_required_and_non_nullable(self):
        schema = to_strict_json_schema(_DefaultedFieldsModel)
        assert schema["required"] == ["count", "label", "value", "child"]
        for field in ("count", "label", "value", "child"):
            prop = schema["properties"][field]
            assert not _json_schema_allows_null(prop, root=schema), f"{field}: {prop}"
            assert "default" not in prop

    def test_described_ref_default_keeps_ref_free_of_siblings(self):
        # a documented tool param whose type is a nested model and that has a
        # default arrives as {"$ref", "default", "description"}; strict mode
        # forbids siblings on $ref, so the description must stay on the wrapper
        @function_tool
        async def tool_with_documented_model_arg(
            query: str,
            config: _SentinelChildModel = _SentinelChildModel(),  # noqa: B008
        ) -> str:
            """Does a thing.

            Args:
                query: What to search for.
                config: Optional configuration for the search.
            """
            return "ok"

        schema = build_strict_openai_schema(tool_with_documented_model_arg)["function"][
            "parameters"
        ]

        def assert_no_ref_siblings(node, path="$"):
            if isinstance(node, dict):
                if "$ref" in node:
                    assert len(node) == 1, f"$ref with siblings at {path}: {sorted(node)}"
                for key, value in node.items():
                    assert_no_ref_siblings(value, f"{path}.{key}")
            elif isinstance(node, list):
                for i, value in enumerate(node):
                    assert_no_ref_siblings(value, f"{path}[{i}]")

        assert_no_ref_siblings(schema)

        config = schema["properties"]["config"]
        assert config["description"] == "Optional configuration for the search."
        assert _json_schema_allows_null(config, root=schema)


class _CarModel(BaseModel):
    vehicle: Literal["Car"]
    brand: str
    color: str


class _BikeModel(BaseModel):
    vehicle: Literal["Bike"]
    brand: str
    color: str


class _DiscriminatedUnionModel(BaseModel):
    item: Annotated[_CarModel | _BikeModel, Field(discriminator="vehicle")]


class _NestedDiscriminatedUnionModel(BaseModel):
    items: list[Annotated[_CarModel | _BikeModel, Field(discriminator="vehicle")]]


# tags carrying a default, i.e. how discriminated unions are usually written
class _DefaultedTagCelsius(BaseModel):
    unit: Literal["celsius"] = "celsius"
    value: float


class _DefaultedTagFahrenheit(BaseModel):
    unit: Literal["fahrenheit"] = "fahrenheit"
    value: float


def _has_one_of(schema: object) -> bool:
    """Recursively check if any dict in the schema tree contains 'oneOf'."""
    if isinstance(schema, dict):
        if "oneOf" in schema:
            return True
        return any(_has_one_of(v) for v in schema.values())
    if isinstance(schema, list):
        return any(_has_one_of(v) for v in schema)
    return False


class TestDiscriminatedUnionSchema:
    """Test that discriminated unions use anyOf instead of oneOf in strict schema."""

    def test_discriminated_union_uses_anyof_not_oneof(self):
        """Pydantic emits oneOf for discriminated unions, but OpenAI strict mode
        rejects oneOf. Ensure to_strict_json_schema converts oneOf to anyOf."""
        schema = to_strict_json_schema(_DiscriminatedUnionModel)
        assert not _has_one_of(schema), (
            f"schema should not contain oneOf: {json.dumps(schema, indent=2)}"
        )
        item = schema["properties"]["item"]
        assert "anyOf" in item, f"item should have anyOf: {json.dumps(item, indent=2)}"
        assert len(item["anyOf"]) == 2, f"item should have 2 variants: {json.dumps(item, indent=2)}"

    def test_nested_discriminated_union_uses_anyof_not_oneof(self):
        """Nested discriminated unions should also convert oneOf to anyOf."""
        schema = to_strict_json_schema(_NestedDiscriminatedUnionModel)
        assert not _has_one_of(schema), (
            f"nested schema should not contain oneOf: {json.dumps(schema, indent=2)}"
        )

    def test_discriminated_union_build_strict_openai_schema(self):
        """End-to-end: build_strict_openai_schema should not produce oneOf for
        a function tool with a discriminated union parameter."""

        @function_tool
        async def lookup_vehicle(
            item: Annotated[_CarModel | _BikeModel, Field(discriminator="vehicle")],
        ) -> str:
            """Look up a vehicle."""
            return str(item)

        schema = build_strict_openai_schema(lookup_vehicle)
        schema_str = json.dumps(schema)
        assert '"oneOf"' not in schema_str, (
            f"strict openai schema should not contain oneOf: {json.dumps(schema, indent=2)}"
        )

    def test_defaulted_tag_stays_pinned_and_resolves_to_its_variant(self):
        """`discriminator` is unsupported by strict mode, so the per-variant tag const is
        all that resolves the variant. A nulled tag makes variants that differ only in
        their tag collide, and the first one silently wins."""

        @function_tool
        async def set_thermostat(
            temp: Annotated[
                _DefaultedTagCelsius | _DefaultedTagFahrenheit, Field(discriminator="unit")
            ],
        ) -> str:
            """Set the thermostat."""
            return str(temp)

        schema = build_strict_openai_schema(set_thermostat)["function"]["parameters"]
        for name, tag in (
            ("_DefaultedTagCelsius", "celsius"),
            ("_DefaultedTagFahrenheit", "fahrenheit"),
        ):
            unit = schema["$defs"][name]["properties"]["unit"]
            assert unit == {"const": tag, "type": "string"}
            assert not _json_schema_allows_null(unit, root=schema)
            assert "unit" in schema["$defs"][name]["required"]

        args, _ = prepare_function_arguments(
            fnc=set_thermostat,
            json_arguments=json.dumps({"temp": {"unit": "fahrenheit", "value": 70.0}}),
        )
        assert isinstance(args[0], _DefaultedTagFahrenheit)


class _OpenEnumModel(BaseModel):
    """Simulates a codegen'd "open enum" pattern (e.g. Fern Python SDK).
    Union[Literal["a", "b"], Any] produces an anyOf with a bare {} entry."""

    preference: Literal["a", "b"] | Any | None = None


class _NestedOpenEnumModel(BaseModel):
    items: list[_OpenEnumModel]


def _has_empty_schema(schema: object) -> bool:
    """Recursively check if any dict in the schema tree is an empty {}."""
    if isinstance(schema, dict):
        if schema == {}:
            return True
        return any(_has_empty_schema(v) for v in schema.values())
    if isinstance(schema, list):
        return any(_has_empty_schema(v) for v in schema)
    return False


class TestEmptySchemaStripping:
    """Test that empty {} entries are stripped from anyOf/oneOf."""

    def test_open_enum_strips_empty_anyof(self):
        schema = to_strict_json_schema(_OpenEnumModel)
        assert not _has_empty_schema(schema), (
            f"schema should not contain empty {{}}: {json.dumps(schema, indent=2)}"
        )

    def test_nested_open_enum_strips_empty_anyof(self):
        schema = to_strict_json_schema(_NestedOpenEnumModel)
        assert not _has_empty_schema(schema), (
            f"nested schema should not contain empty {{}}: {json.dumps(schema, indent=2)}"
        )

    def test_single_variant_after_strip_is_unwrapped(self):
        """When stripping {} leaves a single variant, anyOf should be unwrapped."""
        schema = to_strict_json_schema(_OpenEnumModel)
        pref = schema["properties"]["preference"]
        # After stripping {}, the union should be simplified (no single-element anyOf)
        any_of = pref.get("anyOf")
        if any_of is not None:
            assert len(any_of) != 1, (
                f"single-element anyOf should be unwrapped: {json.dumps(pref, indent=2)}"
            )


class TestExecuteFunctionCallToolResult:
    @pytest.mark.parametrize("reply_required", [True, False])
    @pytest.mark.parametrize(
        "output, expected_output",
        [("ok", "ok"), ({"sent": "1"}, "{'sent': '1'}"), (None, "")],
    )
    async def test_tool_result_preserves_output_and_reply_required(
        self, output: Any, expected_output: str, reply_required: bool
    ) -> None:
        from livekit.agents.llm import FunctionToolCall, execute_function_call

        tool_result = ToolResult(output, reply_required=reply_required)

        @function_tool
        async def send_dtmf() -> ToolResult:
            """Send DTMF events."""
            return tool_result

        result = await execute_function_call(
            FunctionToolCall(name="send_dtmf", arguments="{}", call_id="dtmf-1"),
            ToolContext([send_dtmf]),
        )

        assert result.fnc_call_out.call_id == "dtmf-1"
        assert result.fnc_call_out.output == expected_output
        assert result.fnc_call_out.reply_required is reply_required
        assert not result.fnc_call_out.is_error
        assert result.raw_output is tool_result
        assert result.raw_exception is None

    @pytest.mark.parametrize("reply_required", [True, False])
    async def test_invalid_wrapped_output_preserves_reply_required(
        self, reply_required: bool
    ) -> None:
        from livekit.agents.llm import FunctionToolCall, execute_function_call

        tool_result = ToolResult(object(), reply_required=reply_required)

        @function_tool
        async def invalid_output() -> ToolResult:
            """Return an invalid output."""
            return tool_result

        result = await execute_function_call(
            FunctionToolCall(name="invalid_output", arguments="{}", call_id="invalid-1"),
            ToolContext([invalid_output]),
        )

        assert result.fnc_call_out.is_error
        assert result.fnc_call_out.output == "the tool returned an invalid output"
        assert result.fnc_call_out.reply_required is reply_required
        assert result.raw_output is tool_result
        assert result.raw_exception is None


class TestExecuteFunctionCallValidationErrors:
    """Test that argument validation errors are surfaced to the LLM."""

    @pytest.mark.asyncio
    async def test_missing_required_arg_surfaces_error(self):
        """When the LLM omits a required argument, the error details should be
        returned as a ToolError (is_error=True) instead of 'An internal error occurred'."""
        from livekit.agents.llm.llm import FunctionToolCall
        from livekit.agents.llm.utils import execute_function_call

        tool_ctx = ToolContext([mock_tool_1])
        tool_call = FunctionToolCall(
            name="mock_tool_1",
            arguments="{}",  # missing required 'arg1'
            call_id="test-call-1",
        )

        result = await execute_function_call(tool_call, tool_ctx)

        assert result.fnc_call_out is not None
        assert result.fnc_call_out.is_error is True
        # The error message should contain details about what went wrong,
        # NOT the generic "An internal error occurred"
        assert "An internal error occurred" not in result.fnc_call_out.output
        assert "arg1" in result.fnc_call_out.output

    @pytest.mark.asyncio
    async def test_wrong_type_arg_surfaces_error(self):
        """When the LLM provides an argument with the wrong type, the validation
        error details should be surfaced."""
        from livekit.agents.llm.llm import FunctionToolCall
        from livekit.agents.llm.utils import execute_function_call

        tool_ctx = ToolContext([mock_tool_2])
        tool_call = FunctionToolCall(
            name="mock_tool_2",
            arguments='{"arg1": 12345}',  # should be a MockOption string, not int
            call_id="test-call-2",
        )

        result = await execute_function_call(tool_call, tool_ctx)

        assert result.fnc_call_out is not None
        assert result.fnc_call_out.is_error is True
        assert "An internal error occurred" not in result.fnc_call_out.output

    @pytest.mark.asyncio
    async def test_valid_args_still_work(self):
        """Verify that valid arguments still execute successfully."""
        from livekit.agents.llm.llm import FunctionToolCall
        from livekit.agents.llm.utils import execute_function_call

        tool_ctx = ToolContext([mock_tool_1])
        tool_call = FunctionToolCall(
            name="mock_tool_1",
            arguments='{"arg1": "hello"}',
            call_id="test-call-3",
        )

        result = await execute_function_call(tool_call, tool_ctx)

        assert result.fnc_call_out is not None
        assert result.fnc_call_out.is_error is False
        assert "arg1" in result.fnc_call_out.output

    @pytest.mark.asyncio
    async def test_invalid_json_surfaces_error(self):
        """When the LLM provides invalid JSON, the error should be surfaced."""
        from livekit.agents.llm.llm import FunctionToolCall
        from livekit.agents.llm.utils import execute_function_call

        tool_ctx = ToolContext([mock_tool_1])
        tool_call = FunctionToolCall(
            name="mock_tool_1",
            arguments="{not valid json}",
            call_id="test-call-4",
        )

        result = await execute_function_call(tool_call, tool_ctx)

        assert result.fnc_call_out is not None
        assert result.fnc_call_out.is_error is True
        # Should contain error details, not generic message
        assert "An internal error occurred" not in result.fnc_call_out.output


class TestAsyncToolsetDedup:
    def test_same_id_no_conflict(self):
        """Two AsyncToolsets with the same id and different tools should not raise."""
        from livekit.agents.llm.async_toolset import AsyncToolset

        ts1 = AsyncToolset(id="same_id", tools=[mock_tool_1])
        ts2 = AsyncToolset(id="same_id", tools=[mock_tool_2])

        ctx = ToolContext([ts1, ts2])

        names = [t.id for t in ctx.flatten() if hasattr(t, "id")]
        assert "mock_tool_1" in names
        assert "mock_tool_2" in names


class TestConfirmDuplicateSchema:
    """Schema injection for @function_tool(on_duplicate='confirm')."""

    @staticmethod
    @function_tool(on_duplicate="confirm")
    async def _confirm_tool(origin: str, destination: str) -> dict[str, str]:
        """Book a flight.

        Args:
            origin: where to fly from
            destination: where to fly to
        """
        return {"origin": origin, "destination": destination}

    @staticmethod
    @function_tool(
        raw_schema={
            "name": "raw_confirm_tool",
            "description": "raw tool",
            "parameters": {
                "type": "object",
                "properties": {"gate_id": {"type": "string"}},
                "required": ["gate_id"],
            },
        },
        on_duplicate="confirm",
    )
    async def _raw_confirm_tool(raw_arguments: dict[str, Any]) -> dict[str, Any]:
        return raw_arguments

    def test_legacy_schema_has_confirm_param(self):
        params = build_legacy_openai_schema(self._confirm_tool)["function"]["parameters"]
        assert "lk_agents_confirm_duplicate" in params["properties"]
        # legacy: not in required, has a default
        assert "lk_agents_confirm_duplicate" not in params.get("required", [])
        assert params["properties"]["lk_agents_confirm_duplicate"]["default"] is False

    def test_strict_schema_has_confirm_param(self):
        params = build_strict_openai_schema(self._confirm_tool)["function"]["parameters"]
        assert "lk_agents_confirm_duplicate" in params["properties"]
        # strict: in required, nullable type for optionality
        assert "lk_agents_confirm_duplicate" in params["required"]
        prop_type = params["properties"]["lk_agents_confirm_duplicate"]["type"]
        assert "null" in prop_type and "boolean" in prop_type

    def test_raw_schema_has_confirm_param(self):
        params = self._raw_confirm_tool.info.raw_schema["parameters"]
        assert "lk_agents_confirm_duplicate" in params["properties"]
        assert "lk_agents_confirm_duplicate" in params["required"]
        prop_type = params["properties"]["lk_agents_confirm_duplicate"]["type"]
        assert "null" in prop_type and "boolean" in prop_type

    def test_plain_tool_has_no_confirm_param(self):
        params = build_strict_openai_schema(mock_tool_1)["function"]["parameters"]
        assert "lk_agents_confirm_duplicate" not in params.get("properties", {})

    @pytest.mark.asyncio
    async def test_direct_call_with_typed_args(self):
        # Wrapper preserves direct invocation with the original signature.
        result = await self._confirm_tool(origin="NYC", destination="Tokyo")
        assert result == {"origin": "NYC", "destination": "Tokyo"}

    @pytest.mark.asyncio
    async def test_wrapper_drops_confirm_kwarg(self):
        # The wrapper pops lk_agents_confirm_duplicate before calling the user fn.
        result = await self._confirm_tool(
            origin="NYC", destination="Tokyo", lk_agents_confirm_duplicate=True
        )
        assert result == {"origin": "NYC", "destination": "Tokyo"}


class TestAsyncToolOptions:
    """``AsyncToolOptions`` resolution, override layering, and routing."""

    def test_resolve_defaults_filled(self):
        from livekit.agents.voice.tool_executor import (
            _ASYNC_TOOL_OPTIONS_DEFAULTS,
            _resolve_async_tool_options,
        )

        # None → all defaults
        resolved = _resolve_async_tool_options(None)
        assert resolved == _ASYNC_TOOL_OPTIONS_DEFAULTS

    def test_resolve_partial_fills_missing_with_defaults(self):
        from livekit.agents.voice.tool_executor import (
            _ASYNC_TOOL_OPTIONS_DEFAULTS,
            _resolve_async_tool_options,
        )

        resolved = _resolve_async_tool_options({"update_template": "custom-update"})
        assert resolved["update_template"] == "custom-update"
        # other keys retain the module default
        assert (
            resolved["duplicate_reject_template"]
            == _ASYNC_TOOL_OPTIONS_DEFAULTS["duplicate_reject_template"]
        )
        assert (
            resolved["reply_at_tail_template"]
            == _ASYNC_TOOL_OPTIONS_DEFAULTS["reply_at_tail_template"]
        )

    def test_executor_uses_resolved_options(self):
        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor(async_tool_options={"duplicate_reject_template": "rejected!"})
        assert executor._tool_options["duplicate_reject_template"] == "rejected!"
        # unspecified key falls back to default, NOT to anything else
        assert "{function_name}" in executor._tool_options["update_template"]

    @staticmethod
    def _mock_scope(session_update: str = "session", agent_update: str | None = None):
        # minimal stand-ins for what AsyncToolset._attach_activity reads from
        from livekit.agents.types import NOT_GIVEN
        from livekit.agents.voice.tool_executor import _resolve_async_tool_options

        class _Session:
            _async_tool_options = _resolve_async_tool_options({"update_template": session_update})

        class _Agent:
            _async_tool_options = (
                {"update_template": agent_update} if agent_update is not None else NOT_GIVEN
            )

        class _Activity:
            _agent = _Agent()

        return _Session(), _Activity()

    def test_toolset_own_override_wins(self):
        from livekit.agents.llm.async_toolset import AsyncToolset

        ts = AsyncToolset(
            id="t",
            tools=[mock_tool_1],
            tool_handling={"async_options": {"update_template": "toolset-own"}},
        )
        session, activity = self._mock_scope(agent_update="agent")
        ts._attach_activity(activity=activity, session=session)
        assert ts._executor._tool_options["update_template"] == "toolset-own"

    def test_toolset_inherits_agent_when_no_override(self):
        from livekit.agents.llm.async_toolset import AsyncToolset

        ts = AsyncToolset(id="t", tools=[mock_tool_1])
        session, activity = self._mock_scope(agent_update="agent")
        ts._attach_activity(activity=activity, session=session)
        # whole-value override: only `update_template` was given on agent, the rest fall
        # back to module defaults (NOT to session options)
        assert ts._executor._tool_options["update_template"] == "agent"

    def test_toolset_inherits_session_when_no_agent_no_override(self):
        from livekit.agents.llm.async_toolset import AsyncToolset

        ts = AsyncToolset(id="t", tools=[mock_tool_1])
        session, activity = self._mock_scope()
        ts._attach_activity(activity=activity, session=session)
        assert ts._executor._tool_options["update_template"] == "session"

    def test_session_scoped_toolset_skips_agent(self):
        # _attach_activity(activity=None) marks the toolset as session-scoped;
        # agent options are ignored even if present.
        from livekit.agents.llm.async_toolset import AsyncToolset

        ts = AsyncToolset(id="t", tools=[mock_tool_1])
        session, _activity = self._mock_scope(agent_update="agent-should-be-ignored")
        ts._attach_activity(activity=None, session=session)
        assert ts._executor._tool_options["update_template"] == "session"
        assert ts._executor._owning_activity is None

    def test_build_executor_map_routes_toolset_tools(self):
        from livekit.agents.llm.async_toolset import AsyncToolset
        from livekit.agents.voice.tool_executor import _build_executor_map, _ToolExecutor

        ts = AsyncToolset(id="async-1", tools=[mock_tool_1])
        default = _ToolExecutor()
        mapping = _build_executor_map(toolsets=[ts], default=default)

        # tool inside AsyncToolset routes to that toolset's executor
        assert mapping["mock_tool_1"] is ts._executor
        # tools not in the map fall back to default at the call site
        assert mapping.get("not_in_map") is None

    def test_build_executor_map_nested_async_toolset_wins(self):
        from livekit.agents.llm.async_toolset import AsyncToolset
        from livekit.agents.llm.tool_context import Toolset
        from livekit.agents.voice.tool_executor import _build_executor_map, _ToolExecutor

        inner = AsyncToolset(id="inner", tools=[mock_tool_2])
        outer_async = AsyncToolset(id="outer", tools=[mock_tool_1, inner])

        # routing keeps inner's executor for inner's tools, outer's for outer's
        mapping = _build_executor_map(toolsets=[outer_async], default=_ToolExecutor())
        assert mapping["mock_tool_1"] is outer_async._executor
        assert mapping["mock_tool_2"] is inner._executor

        # plain Toolset doesn't change executor; its tools route to the surrounding default
        plain = Toolset(id="plain", tools=[mock_tool_3])
        default = _ToolExecutor()
        mapping2 = _build_executor_map(toolsets=[plain], default=default)
        assert mapping2["mock_tool_3"] is default

    def test_session_stores_resolved_options(self):
        # session-level options are resolved and stored at __init__; the actual
        # wiring onto toolset executors happens later at activity start (so
        # toolsets added after session.__init__ are picked up).
        from livekit.agents.voice.agent_session import AgentSession

        session = AgentSession(tool_handling={"async_options": {"update_template": "from-session"}})
        assert session._async_tool_options["update_template"] == "from-session"
        # other keys fall back to defaults, not to anything else
        assert "{function_name}" in session._async_tool_options["duplicate_reject_template"]

    def test_agent_stores_raw_options(self):
        from livekit.agents.utils.misc import is_given
        from livekit.agents.voice.agent import Agent

        agent = Agent(
            instructions="x",
            tool_handling={"async_options": {"update_template": "from-agent"}},
        )
        assert is_given(agent._async_tool_options)
        assert agent._async_tool_options["update_template"] == "from-agent"


# --- helpers for executor / RunContext tests ----------------------------------


def _make_run_context(
    call_id: str = "call_1",
    name: str = "test_tool",
    arguments: str = "{}",
    extra: dict[str, Any] | None = None,
    allow_interruptions: bool = True,
):
    """Build a minimal RunContext — only what the executor and update() actually read."""
    from unittest.mock import MagicMock

    from livekit.agents.llm import FunctionCall
    from livekit.agents.voice.events import RunContext

    speech_handle = MagicMock()
    speech_handle.num_steps = 1
    speech_handle.allow_interruptions = allow_interruptions

    fnc_call = FunctionCall(
        call_id=call_id,
        name=name,
        arguments=arguments,
        extra=extra if extra is not None else {},
    )
    return RunContext(
        session=MagicMock(),
        speech_handle=speech_handle,
        function_call=fnc_call,
    )


@pytest.fixture(autouse=False)
def _clear_running_tasks():
    """Wipe the module-level registry between tests to avoid cross-test bleed."""
    from livekit.agents.voice.tool_executor import _RunningTasks

    _RunningTasks.clear()
    yield
    _RunningTasks.clear()


class TestRunContextUpdate:
    """RunContext.update() — call_id suffix, extra-dict isolation, ordering."""

    @pytest.mark.asyncio
    async def test_first_update_keeps_original_call_id(self):
        """First update reuses the original call_id (so realtime/response models can
        match it server-side); later updates get an ``_update_N`` suffix."""
        ctx = _make_run_context(call_id="orig")
        await ctx.update("msg1")
        await ctx.update("msg2")

        assert ctx._updates[0][0].call_id == "orig"
        assert ctx._updates[1][0].call_id == "orig_update_1"

    @pytest.mark.asyncio
    async def test_synthesized_pair_extra_is_copy(self):
        """Each synthesized pair gets its own ``extra`` dict so later mutation doesn't leak back."""
        ctx = _make_run_context(call_id="orig", extra={"k": "v"})
        await ctx.update("msg1")

        ctx.function_call.extra["leaked"] = True

        assert "leaked" not in ctx._updates[0][0].extra
        assert ctx._updates[0][0].extra == {"k": "v"}

    @pytest.mark.asyncio
    async def test_updates_recorded_without_executor(self):
        """With no executor attached, update() just appends to ``_updates`` and returns."""
        ctx = _make_run_context()
        await ctx.update("first")
        await ctx.update("second")
        assert len(ctx._updates) == 2
        assert "first" in ctx._updates[0][1].output
        assert "second" in ctx._updates[1][1].output

    @pytest.mark.asyncio
    async def test_update_accepts_callable_template(self):
        """``template=`` may be a callable receiving the placeholder dict."""
        ctx = _make_run_context(call_id="orig", name="fn")
        await ctx.update(
            "hello", template=lambda c: f"[{c['function_name']}/{c['call_id']}] {c['message']}"
        )
        assert ctx._updates[0][1].output == "[fn/orig] hello"


class TestAsyncToolOptionsRendering:
    """``_render`` dispatches between ``str.format`` and callable templates."""

    def test_render_string(self):
        from livekit.agents.voice.tool_executor import _render

        assert _render("hi {name}", {"name": "world"}) == "hi world"

    def test_render_callable(self):
        from livekit.agents.voice.tool_executor import _render

        assert _render(lambda c: f"hi {c['name']}", {"name": "world"}) == "hi world"


class TestExecuteFunctionCallWithUpdate:
    """execute_function_call wires ctx.update() into FunctionCallResult.fnc_call_updates."""

    @pytest.mark.asyncio
    async def test_fnc_call_updates_populated(self):
        from livekit.agents.llm.llm import FunctionToolCall
        from livekit.agents.llm.utils import execute_function_call
        from livekit.agents.voice.events import RunContext

        @function_tool
        async def progress_tool(ctx: RunContext, query: str) -> str:
            """Look up something.

            Args:
                query: the query string
            """
            await ctx.update("searching...")
            return f"result for {query}"

        tool_ctx = ToolContext([progress_tool])
        run_ctx = _make_run_context(call_id="probe", name="progress_tool")
        tool_call = FunctionToolCall(
            name="progress_tool", arguments='{"query": "x"}', call_id="probe"
        )

        result = await execute_function_call(tool_call, tool_ctx, call_ctx=run_ctx)

        assert result.fnc_call_out is not None
        assert "result for x" in result.fnc_call_out.output
        assert len(result.fnc_call_updates) == 1
        assert "searching" in result.fnc_call_updates[0][1].output


class TestHasCancellableTool:
    """`has_cancellable_tool` decides whether AgentActivity auto-exposes
    cancel_task / get_running_tasks."""

    def test_plain_tools_not_cancellable(self):
        from livekit.agents.voice.tool_executor import has_cancellable_tool

        assert has_cancellable_tool([mock_tool_1, mock_tool_2]) is False

    def test_one_cancellable_tool_returns_true(self):
        from livekit.agents.voice.tool_executor import has_cancellable_tool

        @function_tool(flags=ToolFlag.CANCELLABLE)
        async def long_running() -> str:
            return "done"

        assert has_cancellable_tool([mock_tool_1, long_running]) is True

    def test_recurses_into_toolsets(self):
        from livekit.agents.llm.async_toolset import AsyncToolset
        from livekit.agents.voice.tool_executor import has_cancellable_tool

        @function_tool(flags=ToolFlag.CANCELLABLE)
        async def long_running() -> str:
            return "done"

        ts = AsyncToolset(id="t", tools=[long_running])
        assert has_cancellable_tool([mock_tool_1, ts]) is True


@function_tool(
    raw_schema={
        "name": "_key_probe",
        "description": "Argument sink for key-derivation tests.",
        "parameters": {"type": "object", "properties": {}},
    }
)
async def _key_probe(raw_arguments: dict[str, object]) -> str:
    return ""


def _key(
    name: str, args: dict[str, Any] | None = None, *, fnc: Any = _key_probe
) -> tuple[str, str | None]:
    """Derive a duplicate key the same way the executor does, so these tests can't
    drift from production canonicalization. ``args=None`` → name-scoped key.

    Defaults to a raw tool, whose arguments are keyed as sent; pass ``fnc`` to key
    against a typed tool's validated arguments.
    """
    from livekit.agents.voice.tool_executor import _duplicate_key

    return _duplicate_key(
        fnc=fnc,
        fnc_name=name,
        scope="name_and_args" if args is not None else "name",
        raw_arguments=args or {},
    )


def _register_fake(
    executor,
    call_id: str,
    name: str,
    *,
    allow_cancellation: bool,
    allow_interruptions: bool = True,
    args: dict[str, Any] | None = None,
):
    """Stub a _RunningTask into the executor so policy methods can be tested
    without choreographing real execute() lifetimes. Caller must clean up the
    returned task via _cleanup_fakes. ``args`` registers the task under an
    argument-scoped key, mirroring scope="name_and_args"."""
    import asyncio as _asyncio

    from livekit.agents.voice.tool_executor import _RunningTask

    async def _runner():
        try:
            await _asyncio.Event().wait()
        except _asyncio.CancelledError:
            return

    exe_task = _asyncio.create_task(_runner(), name=f"fake_{call_id}")
    run_ctx = _make_run_context(call_id=call_id, name=name, allow_interruptions=allow_interruptions)
    executor._running_tasks[call_id] = _RunningTask(
        ctx=run_ctx,
        exe_task=exe_task,
        executor=executor,
        allow_cancellation=allow_cancellation,
        duplicate_key=_key(name, args),
    )
    return exe_task


async def _cleanup_fakes(*exe_tasks):
    import asyncio as _asyncio

    for t in exe_tasks:
        if not t.done():
            t.cancel()
    await _asyncio.gather(*exe_tasks, return_exceptions=True)


class TestCheckDuplicate:
    """_check_duplicate policy decisions, exercised with a pre-populated registry."""

    @pytest.mark.asyncio
    async def test_allow_returns_none(self):
        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor()
        t = _register_fake(executor, "a", "tool_x", allow_cancellation=True)
        try:
            assert (
                await executor._check_duplicate(
                    _key("tool_x"), on_duplicate="allow", confirm_duplicate=None
                )
                is None
            )
        finally:
            await _cleanup_fakes(t)

    @pytest.mark.asyncio
    async def test_reject_returns_message(self):
        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor()
        t = _register_fake(executor, "a", "tool_x", allow_cancellation=True)
        try:
            result = await executor._check_duplicate(
                _key("tool_x"), on_duplicate="reject", confirm_duplicate=None
            )
            assert isinstance(result, str) and "already running" in result
            assert "lk_agents_cancel_task" in result
        finally:
            await _cleanup_fakes(t)

    @pytest.mark.asyncio
    async def test_reject_omits_cancel_when_not_cancellable(self):
        """Docs example: on_duplicate=reject without CANCELLABLE must not name a missing tool."""
        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor()
        t = _register_fake(executor, "a", "tool_x", allow_cancellation=False)
        try:
            result = await executor._check_duplicate(
                _key("tool_x"), on_duplicate="reject", confirm_duplicate=None
            )
            assert isinstance(result, str) and "already running" in result
            assert "lk_agents_cancel_task" not in result
        finally:
            await _cleanup_fakes(t)

    @pytest.mark.asyncio
    async def test_confirm_omits_cancel_when_not_cancellable(self):
        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor()
        t = _register_fake(executor, "a", "tool_x", allow_cancellation=False)
        try:
            result = await executor._check_duplicate(
                _key("tool_x"), on_duplicate="confirm", confirm_duplicate=False
            )
            assert isinstance(result, str) and "confirm duplicate" in result.lower()
            assert "lk_agents_cancel_task" not in result
        finally:
            await _cleanup_fakes(t)

    @pytest.mark.asyncio
    async def test_confirm_blocks_without_param(self):
        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor()
        t = _register_fake(executor, "a", "tool_x", allow_cancellation=True)
        try:
            result = await executor._check_duplicate(
                _key("tool_x"), on_duplicate="confirm", confirm_duplicate=False
            )
            assert isinstance(result, str) and "confirm duplicate" in result.lower()
            # with confirm=True, the policy lets the new call through
            assert (
                await executor._check_duplicate(
                    _key("tool_x"), on_duplicate="confirm", confirm_duplicate=True
                )
                is None
            )
        finally:
            await _cleanup_fakes(t)

    @pytest.mark.asyncio
    async def test_replace_cancels_when_cancellable(self):
        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor()
        t = _register_fake(executor, "a", "tool_x", allow_cancellation=True)
        try:
            assert (
                await executor._check_duplicate(
                    _key("tool_x"), on_duplicate="replace", confirm_duplicate=None
                )
                is None
            )
            assert t.cancelled() or t.done()
        finally:
            await _cleanup_fakes(t)

    @pytest.mark.asyncio
    async def test_replace_raises_when_non_cancellable(self):
        """replace must honor allow_cancellation, not bypass it."""
        from livekit.agents.llm.tool_context import ToolError
        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor()
        t = _register_fake(executor, "a", "tool_x", allow_cancellation=False)
        try:
            with pytest.raises(ToolError, match="not cancellable"):
                await executor._check_duplicate(
                    _key("tool_x"), on_duplicate="replace", confirm_duplicate=None
                )
            assert not t.cancelled()  # the running tool was left alone
        finally:
            await _cleanup_fakes(t)

    @pytest.mark.asyncio
    async def test_args_scope_rejects_same_args(self):
        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor()
        t = _register_fake(executor, "a", "tool_x", allow_cancellation=True, args={"order_id": "5"})
        try:
            result = await executor._check_duplicate(
                _key("tool_x", {"order_id": "5"}), on_duplicate="reject", confirm_duplicate=None
            )
            assert isinstance(result, str) and "already running" in result
        finally:
            await _cleanup_fakes(t)

    @pytest.mark.asyncio
    async def test_args_scope_allows_different_args(self):
        """The whole point: a concurrent call of the same tool with different
        arguments is not a duplicate."""
        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor()
        t = _register_fake(executor, "a", "tool_x", allow_cancellation=True, args={"order_id": "5"})
        try:
            for mode in ("reject", "replace", "confirm"):
                assert (
                    await executor._check_duplicate(
                        _key("tool_x", {"order_id": "7"}),
                        on_duplicate=mode,
                        confirm_duplicate=False,
                    )
                    is None
                )
            assert not t.cancelled()  # replace left the unrelated call alone
        finally:
            await _cleanup_fakes(t)

    @pytest.mark.asyncio
    async def test_args_scope_is_key_order_insensitive(self):
        """Providers don't guarantee argument emission order; the same arguments
        must produce the same key regardless."""
        assert _key("tool_x", {"a": 1, "b": {"c": 2, "d": 3}}) == _key(
            "tool_x", {"b": {"d": 3, "c": 2}, "a": 1}
        )

    def test_args_scope_never_collides_across_tools(self):
        assert _key("tool_x", {"order_id": "5"}) != _key("tool_y", {"order_id": "5"})

    def test_args_scope_keys_on_validated_arguments(self):
        """Arguments are compared post-validation, so how the LLM spelled an optional
        parameter doesn't split one call into two. Keying on the raw arguments made
        every pair below distinct."""

        @function_tool(on_duplicate="reject", duplicate_scope="name_and_args")
        async def check_order(order_id: str, qty: float = 1.0, locale: str | None = None) -> str:
            """Check an order.

            Args:
                order_id: the order to check
                qty: how many
                locale: optional locale
            """
            return "done"

        def key(args: dict[str, Any]) -> tuple[str, str | None]:
            return _key("check_order", args, fnc=check_order)

        # an omitted optional parameter carries its default, so these are one call
        assert key({"order_id": "5"}) == key({"order_id": "5", "locale": None})
        assert key({"order_id": "5"}) == key({"order_id": "5", "qty": 1.0})
        # ...as are equal numbers spelled differently for a float parameter
        assert key({"order_id": "5", "qty": 1}) == key({"order_id": "5", "qty": 1.0})
        # genuinely different arguments stay distinct
        assert key({"order_id": "5"}) != key({"order_id": "6"})
        # invalid arguments fail open here rather than raising — the call itself is what
        # reports the error to the LLM
        assert key({"order_id": "5", "qty": "nope"})[1] is not None
        # raw tools have no per-parameter schema, so their arguments are keyed as sent
        assert _key("raw", {"order_id": "5"}) != _key("raw", {"order_id": "5", "qty": 1})

    @pytest.mark.asyncio
    async def test_args_scope_replace_cancels_only_matching_call(self):
        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor()
        same = _register_fake(
            executor, "a", "tool_x", allow_cancellation=True, args={"order_id": "5"}
        )
        other = _register_fake(
            executor, "b", "tool_x", allow_cancellation=True, args={"order_id": "7"}
        )
        try:
            assert (
                await executor._check_duplicate(
                    _key("tool_x", {"order_id": "5"}),
                    on_duplicate="replace",
                    confirm_duplicate=None,
                )
                is None
            )
            assert same.cancelled() or same.done()
            assert not other.cancelled()
        finally:
            await _cleanup_fakes(same, other)

    @pytest.mark.asyncio
    async def test_name_scope_ignores_args(self):
        """Default scope is unchanged: any in-flight call of the tool collides."""
        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor()
        t = _register_fake(executor, "a", "tool_x", allow_cancellation=True)
        try:
            result = await executor._check_duplicate(
                _key("tool_x"), on_duplicate="reject", confirm_duplicate=None
            )
            assert isinstance(result, str) and "already running" in result
        finally:
            await _cleanup_fakes(t)

    @pytest.mark.asyncio
    async def test_duplicate_check_lock_serializes(self):
        """Holding the executor's lock blocks any concurrent _check_duplicate."""
        import asyncio as _asyncio

        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor()
        t = _register_fake(executor, "a", "tool_x", allow_cancellation=True)
        try:
            await executor._duplicate_check_lock.acquire()
            pending = _asyncio.create_task(
                executor._check_duplicate(
                    _key("tool_x"), on_duplicate="reject", confirm_duplicate=None
                )
            )
            await _asyncio.sleep(0)
            assert not pending.done()  # blocked on the lock
            executor._duplicate_check_lock.release()
            result = await pending
            assert isinstance(result, str) and "already running" in result
        finally:
            await _cleanup_fakes(t)


class TestDuplicateScopeThroughExecute:
    """scope="name_and_args" driven through execute(), where the key derivation
    order relative to the CONFIRM_DUPLICATE_PARAM pop matters."""

    @pytest.mark.asyncio
    async def test_confirm_param_excluded_from_key(self, _clear_running_tasks):
        """The confirm flag is harness state, not a tool argument. Were the key
        derived before the pop, a re-call carrying the flag would key differently
        from the call it confirms and the guard would silently never match."""
        import asyncio as _asyncio

        from livekit.agents.llm.tool_context import CONFIRM_DUPLICATE_PARAM
        from livekit.agents.voice.tool_executor import _ToolExecutor

        gate = _asyncio.Event()

        @function_tool(on_duplicate="confirm", duplicate_scope="name_and_args")
        async def check_order(order_id: str) -> str:
            """Check an order.

            Args:
                order_id: the order to check
            """
            await gate.wait()
            return "done"

        executor = _ToolExecutor()
        first = _asyncio.create_task(
            executor.execute(
                tool=check_order,
                run_ctx=_make_run_context(call_id="c1", name="check_order"),
                raw_arguments={"order_id": "5"},
            )
        )
        try:
            await _asyncio.sleep(0)  # let the first call register
            assert "c1" in executor._running_tasks

            # identical args with the confirm flag present-but-false is still a
            # duplicate. wait_for so a regression fails instead of hanging on the gate.
            blocked = await _asyncio.wait_for(
                executor.execute(
                    tool=check_order,
                    run_ctx=_make_run_context(call_id="c2", name="check_order"),
                    raw_arguments={"order_id": "5", CONFIRM_DUPLICATE_PARAM: False},
                ),
                timeout=5,
            )
            assert isinstance(blocked, str) and "already running" in blocked
            assert "c2" not in executor._running_tasks
        finally:
            gate.set()
            await _asyncio.gather(first, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_different_args_run_concurrently(self, _clear_running_tasks):
        import asyncio as _asyncio

        from livekit.agents.voice.tool_executor import _ToolExecutor

        gate = _asyncio.Event()

        @function_tool(on_duplicate="reject", duplicate_scope="name_and_args")
        async def check_order(order_id: str) -> str:
            """Check an order.

            Args:
                order_id: the order to check
            """
            await gate.wait()
            return f"done {order_id}"

        executor = _ToolExecutor()
        calls = [
            _asyncio.create_task(
                executor.execute(
                    tool=check_order,
                    run_ctx=_make_run_context(call_id=cid, name="check_order"),
                    raw_arguments={"order_id": oid},
                )
            )
            for cid, oid in (("c1", "5"), ("c2", "7"))
        ]
        try:
            await _asyncio.sleep(0)
            # both admitted — neither was treated as a duplicate of the other
            assert set(executor._running_tasks) == {"c1", "c2"}
            gate.set()
            assert sorted(await _asyncio.gather(*calls)) == ["done 5", "done 7"]
        finally:
            gate.set()
            await _asyncio.gather(*calls, return_exceptions=True)


class TestCancelAll:
    """cancel_all / drain semantics, exercised with a pre-populated registry."""

    @pytest.mark.asyncio
    async def test_cancellable_only_cancels_flagged(self):
        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor()
        cancellable = _register_fake(executor, "c", "tool_c", allow_cancellation=True)
        non_cancellable = _register_fake(executor, "nc", "tool_nc", allow_cancellation=False)
        try:
            # drain cancels the cancellable but awaits the non-cancellable
            import asyncio as _asyncio

            drain_task = _asyncio.create_task(executor.drain())
            await cancellable
            assert cancellable.done()
            assert not drain_task.done()
            assert not non_cancellable.done()
        finally:
            non_cancellable.cancel()
            await _cleanup_fakes(cancellable, non_cancellable)
            await drain_task

    @pytest.mark.asyncio
    async def test_cancel_raises_when_interruptions_disallowed(self):
        """cancel() refuses when the speech handle has ``allow_interruptions=False`` —
        the same predicate gates drain and LLM-driven cancel."""
        from livekit.agents.llm.tool_context import ToolError
        from livekit.agents.voice.tool_executor import _ToolExecutor

        executor = _ToolExecutor()
        t = _register_fake(
            executor, "a", "tool_x", allow_cancellation=True, allow_interruptions=False
        )
        try:
            with pytest.raises(ToolError, match="interruptions are disallowed"):
                await executor.cancel("a")
        finally:
            await _cleanup_fakes(t)

    @pytest.mark.asyncio
    async def test_cancel_task_companion_misses_non_cancellable(self):
        """The LLM-facing ``cancel_task`` raises ToolError for tools registered with
        ``allow_cancellation=False``."""
        from livekit.agents.llm.tool_context import ToolError
        from livekit.agents.voice.tool_executor import _RunningTasks, _ToolExecutor, cancel_task

        executor = _ToolExecutor()
        t = _register_fake(executor, "a", "tool_x", allow_cancellation=False)
        # cancel_task reads from the module-level registry, keyed by session
        run_ctx = executor._running_tasks["a"].ctx
        _RunningTasks[run_ctx.session] = executor._running_tasks
        try:
            with pytest.raises(ToolError, match="not cancellable"):
                await cancel_task(run_ctx, "a")
            assert not t.cancelled()
        finally:
            _RunningTasks.pop(run_ctx.session, None)
            await _cleanup_fakes(t)


class TestToolExecutorLifecycle:
    pytestmark = pytest.mark.usefixtures("_clear_running_tasks")

    @pytest.mark.asyncio
    async def test_run_context_back_refs_cleared_on_finish(self):
        """RunContext drops its executor refs once the tool finishes — a stashed
        ctx can't drive the executor post-completion."""
        import asyncio as _asyncio

        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool
        async def quick_tool() -> str:
            """q"""
            return "ok"

        executor = _ToolExecutor()
        run_ctx = _make_run_context(call_id="a", name="quick_tool")
        result = await executor.execute(tool=quick_tool, run_ctx=run_ctx, raw_arguments={})
        assert result == "ok"

        await _asyncio.sleep(0)  # let _on_done fire
        assert run_ctx._executor is None
        assert run_ctx._first_update_fut is None


class TestAgentSessionWaitForIdle:
    def test_raises_runtime_error_when_no_activity(self):
        """wait_for_idle raises instead of spinning when no activity has started."""
        import asyncio as _asyncio

        from livekit.agents.voice.agent_session import AgentSession

        session = AgentSession()
        with pytest.raises(RuntimeError, match="no active AgentActivity"):
            _asyncio.get_event_loop().run_until_complete(session.wait_for_idle())


# --- tool status events ---------------------------------------------------------


def _emitted_items(session: Any) -> list[Any]:
    """Updates carried by tool_execution_updated events reported on a mocked session."""
    from livekit.agents.voice.events import ToolExecutionUpdatedEvent

    items = []
    for call in session._tool_execution_updated.call_args_list:
        (ev,) = call.args
        assert isinstance(ev, ToolExecutionUpdatedEvent)
        items.append(ev.update)
    return items


async def _drain_executor(executor: Any) -> None:
    """Yield until in-flight tool tasks settle, so their terminal events are emitted."""
    import asyncio as _asyncio

    while executor.has_running_tasks:
        await _asyncio.sleep(0)


def _make_fake_speech():
    """A SpeechHandle stand-in that lets tests fire the done callbacks manually."""
    from unittest.mock import MagicMock

    from livekit.agents.voice import SpeechHandle

    speech = MagicMock(spec=SpeechHandle)
    speech.id = "speech_1"
    speech.interrupted = False
    speech.chat_items = ["said something"]
    callbacks: list[Any] = []
    speech.add_done_callback.side_effect = callbacks.append
    speech.fire_done = lambda: [cb(speech) for cb in list(callbacks)]
    return speech


def _make_reply_session(speech: Any) -> Any:
    """A session mock with just enough surface for _enqueue_reply/_deliver_reply."""
    from unittest.mock import AsyncMock, MagicMock

    from livekit.agents.llm import ChatContext

    session = MagicMock()
    agent = MagicMock()
    agent.chat_ctx = ChatContext.empty()
    agent.update_chat_ctx = AsyncMock()
    session.current_agent = agent
    session._global_run_state = None
    activity = MagicMock()
    activity.agent = agent
    activity.scheduling_paused = False
    session.wait_for_idle = AsyncMock(return_value=activity)
    session.generate_reply = MagicMock(return_value=speech)
    session._turn_hooks = None
    return session


def _make_run_context_with_session(session: Any, call_id: str, name: str):
    from unittest.mock import MagicMock

    from livekit.agents.llm import FunctionCall
    from livekit.agents.voice.events import RunContext

    speech_handle = MagicMock()
    speech_handle.num_steps = 1
    speech_handle.allow_interruptions = True
    return RunContext(
        session=session,
        speech_handle=speech_handle,
        function_call=FunctionCall(call_id=call_id, name=name, arguments="{}"),
    )


class TestReplyToolChoice:
    """One reply step answering several tool outputs honours a single shared request."""

    def test_a_shared_request_is_honoured(self):
        from livekit.agents.voice.tool_executor import _reply_tool_choice

        assert _reply_tool_choice(["none", "none"]) == "none"

    def test_a_result_leaves_the_model_on_its_default(self):
        """A real return carries no request: it is something to act on."""
        from livekit.agents.voice.tool_executor import _reply_tool_choice

        assert _reply_tool_choice([None]) is None

    def test_one_result_among_reports_is_enough(self):
        from livekit.agents.voice.tool_executor import _reply_tool_choice

        assert _reply_tool_choice(["none", None]) is None

    def test_requests_that_disagree_constrain_nothing(self):
        from livekit.agents.voice.tool_executor import _reply_tool_choice

        assert _reply_tool_choice(["none", "auto"]) is None

    def test_a_named_tool_is_a_request_like_any_other(self):
        """A ToolChoice naming a function is a dict, which does not go into a set."""
        from livekit.agents.voice.tool_executor import _reply_tool_choice

        named = {"type": "function", "function": {"name": "look_up"}}
        assert _reply_tool_choice([named, dict(named)]) == named
        assert _reply_tool_choice([named, "none"]) is None


class TestToolCallEvents:
    """tool_execution_updated emission across the executor lifecycle."""

    pytestmark = pytest.mark.usefixtures("_clear_running_tasks")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "output, message",
        [
            ("ok", "ok"),
            (ToolResult("ok", reply_required=True), "ok"),
            (ToolResult("ok", reply_required=False), "ok"),
            (ToolResult(None, reply_required=False), None),
        ],
    )
    async def test_sync_tool_started_then_done(self, output: Any, message: str | None):
        from livekit.agents.voice.events import ToolCallEnded, ToolCallStarted
        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool
        async def quick_tool() -> Any:
            """q"""
            return output

        executor = _ToolExecutor()
        run_ctx = _make_run_context(call_id="c1", name="quick_tool")
        result = await executor.execute(tool=quick_tool, run_ctx=run_ctx, raw_arguments={})
        assert result is output
        await _drain_executor(executor)

        items = _emitted_items(run_ctx.session)
        assert isinstance(items[0], ToolCallStarted)
        assert items[0].function_call.call_id == "c1"
        assert items[1] == ToolCallEnded(id="c1", call_id="c1", message=message, status="done")

    @pytest.mark.asyncio
    async def test_error_before_update_uses_plain_call_id(self):
        from livekit.agents.voice.events import ToolCallEnded, ToolCallStarted
        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool
        async def boom() -> str:
            """b"""
            raise RuntimeError("nope")

        executor = _ToolExecutor()
        run_ctx = _make_run_context(call_id="c2", name="boom")
        with pytest.raises(RuntimeError, match="nope"):
            await executor.execute(tool=boom, run_ctx=run_ctx, raw_arguments={})
        await _drain_executor(executor)

        items = _emitted_items(run_ctx.session)
        assert isinstance(items[0], ToolCallStarted)
        assert items[1] == ToolCallEnded(id="c2", call_id="c2", message="nope", status="error")

    @pytest.mark.asyncio
    async def test_cancelled_tool(self):
        import asyncio as _asyncio

        from livekit.agents.voice.events import ToolCallEnded
        from livekit.agents.voice.tool_executor import _ToolExecutor

        running = _asyncio.Event()

        @function_tool(flags=ToolFlag.CANCELLABLE)
        async def long_tool() -> str:
            """l"""
            running.set()
            await _asyncio.sleep(3600)
            return "never"

        executor = _ToolExecutor()
        run_ctx = _make_run_context(call_id="c3", name="long_tool")
        exec_task = _asyncio.create_task(
            executor.execute(tool=long_tool, run_ctx=run_ctx, raw_arguments={})
        )
        await running.wait()
        assert await executor.cancel("c3")
        assert await exec_task is None

        items = _emitted_items(run_ctx.session)
        assert items[-1] == ToolCallEnded(id="c3", call_id="c3", message=None, status="cancelled")

    @pytest.mark.asyncio
    async def test_cancel_before_first_step_releases_dispatch(self):
        """A cancel landing before the exe task ever runs must still resolve
        execute() and report the cancellation (the handler never gets to run)."""
        import asyncio as _asyncio

        from livekit.agents.voice.events import ToolCallEnded
        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool(flags=ToolFlag.CANCELLABLE)
        async def long_tool() -> str:
            """l"""
            await _asyncio.sleep(3600)
            return "never"

        executor = _ToolExecutor()
        run_ctx = _make_run_context(call_id="c3b", name="long_tool")
        exec_task = _asyncio.create_task(
            executor.execute(tool=long_tool, run_ctx=run_ctx, raw_arguments={})
        )
        # registration happens synchronously inside execute(); the exe task has not
        # run a single step yet when cancel() fires
        while "c3b" not in executor._running_tasks:
            await _asyncio.sleep(0)
        assert await executor.cancel("c3b")
        assert await _asyncio.wait_for(exec_task, timeout=5) is None

        items = _emitted_items(run_ctx.session)
        assert items[-1] == ToolCallEnded(id="c3b", call_id="c3b", message=None, status="cancelled")

    @pytest.mark.asyncio
    async def test_internal_tools_tracked(self):
        from livekit.agents.voice.events import ToolCallEnded, ToolCallStarted
        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool(name="lk_agents_test_tool")
        async def internal_tool() -> str:
            """i"""
            return "ok"

        executor = _ToolExecutor()
        run_ctx = _make_run_context(call_id="c4", name="lk_agents_test_tool")
        await executor.execute(tool=internal_tool, run_ctx=run_ctx, raw_arguments={})
        await _drain_executor(executor)

        items = _emitted_items(run_ctx.session)
        assert isinstance(items[0], ToolCallStarted)
        assert items[1] == ToolCallEnded(id="c4", call_id="c4", message="ok", status="done")

    @pytest.mark.asyncio
    async def test_updates_and_deferred_result_with_reply_lifecycle(self):
        from livekit.agents.voice.events import (
            RunContext,
            ToolCallEnded,
            ToolCallStarted,
            ToolCallUpdated,
            ToolReplyUpdated,
        )
        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool
        async def progress_tool(ctx: RunContext) -> str:
            """p"""
            await ctx.update("step one")
            await ctx.update("step two")
            return "all done"

        import asyncio as _asyncio

        speech = _make_fake_speech()
        session = _make_reply_session(speech)
        # hold the session busy until the tool has buffered everything, so the
        # deferred reply coalesces the second update and the final result
        idle_event = _asyncio.Event()
        activity = session.wait_for_idle.return_value

        async def _wait_for_idle():
            await idle_event.wait()
            return activity

        session.wait_for_idle = _wait_for_idle

        executor = _ToolExecutor()
        run_ctx = _make_run_context_with_session(session, call_id="c5", name="progress_tool")

        first = await executor.execute(tool=progress_tool, run_ctx=run_ctx, raw_arguments={})
        assert "step one" in first
        while executor.has_running_tasks:
            await _asyncio.sleep(0)
        idle_event.set()
        assert executor._reply_task is not None
        await executor._reply_task

        items = _emitted_items(session)
        assert isinstance(items[0], ToolCallStarted)
        # first update is inline (plain call_id), the second is buffered
        assert items[1] == ToolCallUpdated(id="c5", call_id="c5", message="step one")
        assert items[2] == ToolCallUpdated(id="c5_update_1", call_id="c5", message="step two")
        # the final return is deferred through the coalescer
        assert items[3] == ToolCallEnded(
            id="c5_final", call_id="c5", message="all done", status="done"
        )
        # the deferred reply covering the buffered ids was scheduled
        reply = items[4]
        assert isinstance(reply, ToolReplyUpdated)
        assert reply.status == "scheduled"
        assert reply.update_ids == ["c5_update_1", "c5_final"]

        speech.fire_done()
        completed = _emitted_items(session)[-1]
        assert isinstance(completed, ToolReplyUpdated)
        assert completed.status == "completed"
        assert completed.update_ids == ["c5_update_1", "c5_final"]

    @pytest.mark.asyncio
    async def test_deferred_reply_is_dropped_while_amd_runs(self):
        from livekit.agents.voice.events import RunContext, ToolReplyUpdated
        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool
        async def progress_tool(ctx: RunContext) -> str:
            """p"""
            await ctx.update("step one")
            return "all done"

        import asyncio as _asyncio

        session = _make_reply_session(_make_fake_speech())
        # AMD rejects direct replies; its next reply sees the updates in the chat context
        session._turn_hooks = MagicMock(gates_replies=True)
        executor = _ToolExecutor()
        run_ctx = _make_run_context_with_session(session, call_id="c9", name="progress_tool")
        await executor.execute(tool=progress_tool, run_ctx=run_ctx, raw_arguments={})
        while executor.has_running_tasks:
            await _asyncio.sleep(0)
        assert executor._reply_task is not None
        await executor._reply_task

        session.generate_reply.assert_not_called()
        assert not executor._pending_updates
        assert not any(isinstance(i, ToolReplyUpdated) for i in _emitted_items(session))

    @pytest.mark.parametrize("reply_flags", [(False,), (True,), (False, True), (True, False)])
    @pytest.mark.parametrize(
        "output, expected_output",
        [("Sent", "Sent"), (object(), "the tool returned an invalid output")],
    )
    async def test_deferred_tool_results_honor_reply_required(
        self, reply_flags: tuple[bool, ...], output: Any, expected_output: str
    ) -> None:
        import asyncio

        from livekit.agents.llm import ChatContext
        from livekit.agents.voice.events import RunContext, ToolReplyUpdated
        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool
        async def send_dtmf(ctx: RunContext, reply_required: bool) -> ToolResult:
            """Send DTMF events."""
            await ctx.update("Sending digits")
            return ToolResult(output, reply_required=reply_required)

        session = _make_reply_session(_make_fake_speech())
        agent = Agent(instructions="test", tools=[send_dtmf])
        session.current_agent = agent
        session.history = ChatContext.empty()
        activity = session.wait_for_idle.return_value
        activity.agent = agent
        idle = asyncio.Event()

        async def wait_for_idle():
            await idle.wait()
            return activity

        session.wait_for_idle = wait_for_idle
        executor = _ToolExecutor()
        try:
            for index, reply_required in enumerate(reply_flags):
                ctx = _make_run_context_with_session(session, call_id=str(index), name="send_dtmf")
                first = await executor.execute(
                    tool=send_dtmf, run_ctx=ctx, raw_arguments={"reply_required": reply_required}
                )
                assert "Sending digits" in first

            await _drain_executor(executor)
            idle.set()
            if executor._reply_task is not None:
                await executor._reply_task

            for chat_ctx in (agent.chat_ctx, session.history):
                calls = [item.call_id for item in chat_ctx.items if item.type == "function_call"]
                assert set(calls) == {f"{index}_final" for index in range(len(reply_flags))}
                outputs = {
                    item.call_id: (item.output, item.reply_required)
                    for item in chat_ctx.items
                    if item.type == "function_call_output"
                }
                assert outputs == {
                    f"{index}_final": (expected_output, flag)
                    for index, flag in enumerate(reply_flags)
                }

            replies = [
                item for item in _emitted_items(session) if isinstance(item, ToolReplyUpdated)
            ]
            if any(reply_flags):
                session.generate_reply.assert_called_once()
                assert len(replies) == 1
                assert replies[0].status == "scheduled"
                assert set(replies[0].update_ids) == {
                    f"{index}_final" for index, flag in enumerate(reply_flags) if flag
                }
            else:
                session.generate_reply.assert_not_called()
                assert not replies
        finally:
            await executor.aclose()

    @pytest.mark.asyncio
    async def test_silent_update_is_recorded_but_never_replied_to(self):
        from livekit.agents.voice.events import (
            RunContext,
            ToolCallEnded,
            ToolCallUpdated,
            ToolReplyUpdated,
        )
        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool
        async def progress_tool(ctx: RunContext) -> str:
            """p"""
            await ctx.update("step one")
            await ctx.update("step two", silent=True)
            return "all done"

        import asyncio as _asyncio

        speech = _make_fake_speech()
        session = _make_reply_session(speech)
        idle_event = _asyncio.Event()
        activity = session.wait_for_idle.return_value

        async def _wait_for_idle():
            await idle_event.wait()
            return activity

        session.wait_for_idle = _wait_for_idle

        executor = _ToolExecutor()
        run_ctx = _make_run_context_with_session(session, call_id="c6", name="progress_tool")
        await executor.execute(tool=progress_tool, run_ctx=run_ctx, raw_arguments={})
        while executor.has_running_tasks:
            await _asyncio.sleep(0)
        idle_event.set()
        assert executor._reply_task is not None
        await executor._reply_task

        items = _emitted_items(session)
        assert items[1] == ToolCallUpdated(id="c6", call_id="c6", message="step one")
        # the silent update is still reported, flagged, and recorded on the agent
        assert items[2] == ToolCallUpdated(
            id="c6_update_1", call_id="c6", message="step two", silent=True
        )
        recorded = [
            item.call_id
            for call in session.current_agent.update_chat_ctx.await_args_list
            for item in call.args[0].items
        ]
        assert recorded == ["c6_update_1", "c6_update_1", "c6_final", "c6_final"]
        # realtime providers read reply_required to decide whether the output starts a turn
        silent_out = next(
            item
            for call in session.current_agent.update_chat_ctx.await_args_list
            for item in call.args[0].items
            if item.type == "function_call_output" and item.call_id == "c6_update_1"
        )
        assert silent_out.reply_required is False
        assert items[3] == ToolCallEnded(
            id="c6_final", call_id="c6", message="all done", status="done"
        )
        # only the final return is voiced; the silent update carries no reply of its own
        reply = items[4]
        assert isinstance(reply, ToolReplyUpdated)
        assert reply.update_ids == ["c6_final"]

    @pytest.mark.asyncio
    async def test_silent_first_update_suppresses_the_tool_reply(self):
        from livekit.agents.voice.events import RunContext, ToolCallUpdated
        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool
        async def progress_tool(ctx: RunContext) -> str:
            """p"""
            await ctx.update("on it", silent=True)
            return "done"

        speech = _make_fake_speech()
        session = _make_reply_session(speech)
        executor = _ToolExecutor()
        run_ctx = _make_run_context_with_session(session, call_id="c7", name="progress_tool")

        first = await executor.execute(tool=progress_tool, run_ctx=run_ctx, raw_arguments={})
        assert "on it" in first
        # the release happened, and generation reads this to drop the output's reply
        assert run_ctx._suppress_reply is True

        items = _emitted_items(session)
        assert items[1] == ToolCallUpdated(id="c7", call_id="c7", message="on it", silent=True)

        await _drain_executor(executor)

    @pytest.mark.asyncio
    async def test_a_reply_covering_only_reports_may_not_call(self):
        from livekit.agents.voice.events import RunContext
        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool
        async def progress_tool(ctx: RunContext) -> None:
            """p"""
            await ctx.update("on it")
            await ctx.update("still on it")

        import asyncio as _asyncio

        speech = _make_fake_speech()
        session = _make_reply_session(speech)
        idle_event = _asyncio.Event()
        activity = session.wait_for_idle.return_value

        async def _wait_for_idle():
            await idle_event.wait()
            return activity

        session.wait_for_idle = _wait_for_idle

        executor = _ToolExecutor()
        run_ctx = _make_run_context_with_session(session, call_id="c20", name="progress_tool")
        await executor.execute(tool=progress_tool, run_ctx=run_ctx, raw_arguments={})
        while executor.has_running_tasks:
            await _asyncio.sleep(0)
        idle_event.set()
        assert executor._reply_task is not None
        await executor._reply_task

        # a None return files no result, so everything buffered asked for "none"
        assert session.generate_reply.call_args.kwargs["tool_choice"] == "none"

    @pytest.mark.asyncio
    async def test_a_result_reply_uses_the_default_tool_choice(self):
        """The final return is a result to act on, so its reply may call tools."""
        from livekit.agents.types import NOT_GIVEN
        from livekit.agents.voice.events import RunContext
        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool
        async def progress_tool(ctx: RunContext) -> str:
            """p"""
            await ctx.update("on it")
            return "three matches"

        import asyncio as _asyncio

        speech = _make_fake_speech()
        session = _make_reply_session(speech)
        idle_event = _asyncio.Event()
        activity = session.wait_for_idle.return_value

        async def _wait_for_idle():
            await idle_event.wait()
            return activity

        session.wait_for_idle = _wait_for_idle

        executor = _ToolExecutor()
        run_ctx = _make_run_context_with_session(session, call_id="c22", name="progress_tool")
        await executor.execute(tool=progress_tool, run_ctx=run_ctx, raw_arguments={})
        while executor.has_running_tasks:
            await _asyncio.sleep(0)
        idle_event.set()
        assert executor._reply_task is not None
        await executor._reply_task

        assert session.generate_reply.call_args.kwargs["tool_choice"] is NOT_GIVEN

    @pytest.mark.asyncio
    async def test_interrupted_and_skipped_reply_outcomes(self):
        from livekit.agents.voice.events import RunContext, ToolReplyUpdated
        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool
        async def progress_tool(ctx: RunContext) -> str:
            """p"""
            await ctx.update("working")
            return "done"

        for interrupted, chat_items, expected in [
            (True, ["partial"], "interrupted"),
            (False, [], "skipped"),
        ]:
            speech = _make_fake_speech()
            speech.interrupted = interrupted
            speech.chat_items = chat_items
            session = _make_reply_session(speech)
            executor = _ToolExecutor()
            run_ctx = _make_run_context_with_session(session, call_id="c6", name="progress_tool")

            await executor.execute(tool=progress_tool, run_ctx=run_ctx, raw_arguments={})
            while executor._reply_task is None:
                import asyncio as _asyncio

                await _asyncio.sleep(0)
            await executor._reply_task

            speech.fire_done()
            last = _emitted_items(session)[-1]
            assert isinstance(last, ToolReplyUpdated)
            assert last.status == expected

    @pytest.mark.asyncio
    async def test_error_after_update_is_deferred_with_final_id(self):
        from livekit.agents.voice.events import RunContext, ToolCallEnded
        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool
        async def update_then_boom(ctx: RunContext) -> str:
            """u"""
            await ctx.update("starting")
            raise RuntimeError("late failure")

        speech = _make_fake_speech()
        session = _make_reply_session(speech)
        executor = _ToolExecutor()
        run_ctx = _make_run_context_with_session(session, call_id="c7", name="update_then_boom")

        await executor.execute(tool=update_then_boom, run_ctx=run_ctx, raw_arguments={})
        while executor._reply_task is None:
            import asyncio as _asyncio

            await _asyncio.sleep(0)
        await executor._reply_task

        items = _emitted_items(session)
        terminal = next(i for i in items if isinstance(i, ToolCallEnded))
        assert terminal == ToolCallEnded(
            id="c7_final", call_id="c7", message="late failure", status="error"
        )

    @pytest.mark.asyncio
    async def test_reply_spans_multiple_executions(self):
        import asyncio as _asyncio

        from livekit.agents.voice.events import RunContext, ToolReplyUpdated
        from livekit.agents.voice.tool_executor import _ToolExecutor

        @function_tool
        async def progress_tool(ctx: RunContext) -> str:
            """p"""
            await ctx.update("working")
            return "done"

        speech = _make_fake_speech()
        session = _make_reply_session(speech)
        # hold the session busy until both executions have buffered their results
        idle_event = _asyncio.Event()
        activity = session.wait_for_idle.return_value

        async def _wait_for_idle():
            await idle_event.wait()
            return activity

        session.wait_for_idle = _wait_for_idle

        executor = _ToolExecutor()
        ctx_a = _make_run_context_with_session(session, call_id="a", name="progress_tool")
        ctx_b = _make_run_context_with_session(session, call_id="b", name="progress_tool")

        await executor.execute(tool=progress_tool, run_ctx=ctx_a, raw_arguments={})
        await executor.execute(tool=progress_tool, run_ctx=ctx_b, raw_arguments={})
        while executor.has_running_tasks:
            await _asyncio.sleep(0)
        idle_event.set()
        assert executor._reply_task is not None
        await executor._reply_task

        scheduled = [i for i in _emitted_items(session) if isinstance(i, ToolReplyUpdated)]
        assert len(scheduled) == 1
        assert scheduled[0].status == "scheduled"
        assert set(scheduled[0].update_ids) == {"a_final", "b_final"}
