from __future__ import annotations

from typing import Any

import pytest

from livekit.agents import llm
from livekit.plugins.ultravox.utils import parse_tools

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "parameters",
    [
        # the two forms the MCP spec gives for a tool with no parameters
        {"type": "object", "additionalProperties": False},
        {"type": "object"},
        {},
    ],
)
def test_parse_tools_accepts_a_raw_tool_without_properties(parameters: dict[str, Any]) -> None:
    @llm.function_tool(
        raw_schema={
            "name": "get_current_time",
            "description": "Returns the current server time",
            "parameters": parameters,
        }
    )
    async def get_current_time(raw_arguments: dict[str, Any]) -> None: ...

    @llm.function_tool
    async def hang_up() -> None:
        """End the call"""

    raw_tool, function_tool = parse_tools([get_current_time, hang_up])

    assert raw_tool["temporaryTool"]["modelToolName"] == "get_current_time"
    # same as a function tool that takes no arguments
    assert raw_tool["temporaryTool"]["dynamicParameters"] == []
    assert function_tool["temporaryTool"]["dynamicParameters"] == []


def test_parse_tools_keeps_the_properties_of_a_raw_tool() -> None:
    @llm.function_tool(
        raw_schema={
            "name": "get_weather",
            "description": "Get the weather for a location",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["location"],
            },
        }
    )
    async def get_weather(raw_arguments: dict[str, Any]) -> None: ...

    (tool,) = parse_tools([get_weather])

    assert tool["temporaryTool"]["dynamicParameters"] == [
        {
            "name": "location",
            "location": "PARAMETER_LOCATION_BODY",
            "schema": {"type": "string"},
            "required": True,
        },
        {
            "name": "unit",
            "location": "PARAMETER_LOCATION_BODY",
            "schema": {"type": "string"},
            "required": False,
        },
    ]
