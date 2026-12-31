import copy
import datetime
from enum import IntEnum
from typing import Any, Literal

import pytest
from google.genai import types
from pydantic import BaseModel, Field, create_model

from livekit.agents import llm
from livekit.agents.llm import function_tool
from livekit.plugins.google import utils

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]

#  Gemini Schema Tests


# Test for inlining $ref definitions
async def test_json_def_replaced():
    class Location(BaseModel):
        lat: float
        lng: float = 1.1

    class Locations(BaseModel):
        locations: list[Location]

    json_schema = Locations.model_json_schema()
    # Original schema with $defs as produced by Pydantic.
    expected_schema = {
        "$defs": {
            "Location": {
                "properties": {
                    "lat": {"title": "Lat", "type": "number"},
                    "lng": {"default": 1.1, "title": "Lng", "type": "number"},
                },
                "required": ["lat"],
                "title": "Location",
                "type": "object",
            }
        },
        "properties": {
            "locations": {
                "items": {"$ref": "#/$defs/Location"},
                "title": "Locations",
                "type": "array",
            }
        },
        "required": ["locations"],
        "title": "Locations",
        "type": "object",
    }
    assert json_schema == expected_schema

    gemini_schema = utils._GeminiJsonSchema(json_schema).simplify()

    expected_gemini_schema = {
        "properties": {
            "locations": {
                "items": {
                    "properties": {
                        "lat": {"type": types.Type.NUMBER},
                        "lng": {"type": types.Type.NUMBER},
                    },
                    "property_ordering": ["lat", "lng"],
                    "required": ["lat"],
                    "type": types.Type.OBJECT,
                },
                "type": types.Type.ARRAY,
            }
        },
        "property_ordering": ["locations"],
        "required": ["locations"],
        "type": types.Type.OBJECT,
    }
    assert gemini_schema == expected_gemini_schema


# Test for handling anyOf (optional field)
async def test_json_def_replaced_any_of():
    class Location(BaseModel):
        lat: float
        lng: float

    class Locations(BaseModel):
        op_location: Location | None = None

    json_schema = Locations.model_json_schema()

    gemini_schema = utils._GeminiJsonSchema(json_schema).simplify()

    # The anyOf containing the Location ref and {"type": "null"} is merged,
    # so op_location becomes the inlined Location with "nullable": True.
    expected_gemini_schema = {
        "properties": {
            "op_location": {
                "properties": {
                    "lat": {"type": types.Type.NUMBER},
                    "lng": {"type": types.Type.NUMBER},
                },
                "property_ordering": ["lat", "lng"],
                "required": ["lat", "lng"],
                "type": types.Type.OBJECT,
                "nullable": True,
            }
        },
        "property_ordering": ["op_location"],
        "type": types.Type.OBJECT,
    }
    assert gemini_schema == expected_gemini_schema


# Test for recursive $ref – should raise ValueError
async def test_json_def_recursive():
    class Location(BaseModel):
        lat: float
        lng: float
        nested_locations: list["Location"]

    Location.model_rebuild()
    json_schema = Location.model_json_schema()
    expected_schema = {
        "$defs": {
            "Location": {
                "properties": {
                    "lat": {"title": "Lat", "type": "number"},
                    "lng": {"title": "Lng", "type": "number"},
                    "nested_locations": {
                        "items": {"$ref": "#/$defs/Location"},
                        "title": "Nested Locations",
                        "type": "array",
                    },
                },
                "required": ["lat", "lng", "nested_locations"],
                "title": "Location",
                "type": "object",
            }
        },
        "$ref": "#/$defs/Location",
    }
    assert json_schema == expected_schema

    with pytest.raises(
        ValueError,
        match=r"Recursive `\$ref`s in JSON Schema are not supported by Gemini",
    ):
        utils._GeminiJsonSchema(json_schema).simplify()


# Test for preserving format, and description on string fields
async def test_json_def_date():
    class FormattedStringFields(BaseModel):
        d: datetime.date
        dt: datetime.datetime
        t: datetime.time = Field(description="")
        td: datetime.timedelta = Field(description="my timedelta")

    json_schema = FormattedStringFields.model_json_schema()
    expected_schema = {
        "properties": {
            "d": {"format": "date", "title": "D", "type": "string"},
            "dt": {"format": "date-time", "title": "Dt", "type": "string"},
            "t": {"format": "time", "title": "T", "type": "string", "description": ""},
            "td": {
                "format": "duration",
                "title": "Td",
                "type": "string",
                "description": "my timedelta",
            },
        },
        "required": ["d", "dt", "t", "td"],
        "title": "FormattedStringFields",
        "type": "object",
    }
    assert json_schema == expected_schema

    gemini_schema = utils._GeminiJsonSchema(json_schema).simplify()
    expected_gemini_schema = {
        "properties": {
            "d": {"format": "date", "type": types.Type.STRING},
            "dt": {"format": "date-time", "type": types.Type.STRING},
            "t": {
                "format": "time",
                "type": types.Type.STRING,
                "description": "",
            },
            "td": {
                "format": "duration",
                "type": types.Type.STRING,
                "description": "my timedelta",
            },
        },
        "property_ordering": ["d", "dt", "t", "td"],
        "required": ["d", "dt", "t", "td"],
        "type": types.Type.OBJECT,
    }
    assert gemini_schema == expected_gemini_schema


#  FunctionTool: Gemini FunctionDeclaration tests


@function_tool
async def save_contact(fields: dict[str, str]) -> None:
    """Save the contact fields gathered in the conversation (free-form keys)."""


@function_tool
async def ping() -> None:
    """A tool without parameters."""


class DecisionDetails(BaseModel):
    zeta: str
    alpha: str


@function_tool
async def decide(reasoning: str, answer: Literal["a", "b"], details: DecisionDetails) -> None:
    """Reason first, then answer."""


# Test for Gemini Text API. It should emit parameters_json_schema
async def test_function_tool_uses_parameters_json_schema_on_text_api():
    [schema] = llm.ToolContext([save_contact]).parse_function_tools("google")

    assert "parameters" not in schema
    fields = schema["parameters_json_schema"]["properties"]["fields"]
    assert fields["type"] == "object"
    assert fields["additionalProperties"] == {"type": "string"}
    assert schema["parameters_json_schema"]["required"] == ["fields"]

    decl = types.FunctionDeclaration.model_validate(schema)
    assert decl.parameters is None
    assert decl.parameters_json_schema is not None


# Test for Gemini Live API. It should keep the simplified legacy parameters
async def test_function_tool_uses_legacy_parameters_on_live_api():
    [schema] = llm.ToolContext([save_contact]).parse_function_tools(
        "google", use_parameters_json_schema=False
    )

    assert "parameters_json_schema" not in schema
    assert schema["parameters"] == {
        "type": types.Type.OBJECT,
        "properties": {"fields": {"type": types.Type.OBJECT}},
        "required": ["fields"],
        "property_ordering": ["fields"],
    }
    types.FunctionDeclaration.model_validate(schema)


async def test_function_tool_orders_live_api_parameters_as_declared():
    tools, _ = utils.create_tools_config(
        llm.ToolContext([decide]), use_parameters_json_schema=False
    )

    declarations = tools[0].function_declarations
    assert declarations is not None
    parameters = declarations[0].parameters
    assert parameters is not None
    assert parameters.property_ordering == ["reasoning", "answer", "details"]
    assert parameters.properties is not None
    assert parameters.properties["details"].property_ordering == ["zeta", "alpha"]


@pytest.mark.parametrize("key", ["propertyOrdering", "property_ordering"])
async def test_raw_tool_keeps_explicit_property_ordering_on_live_api(key: str):
    @function_tool(
        raw_schema={
            "name": "order",
            "description": "A raw tool with an explicit property order.",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                key: ["b", "a"],
            },
        }
    )
    async def order(raw_arguments: dict[str, object]) -> None: ...

    tools, _ = utils.create_tools_config(llm.ToolContext([order]), use_parameters_json_schema=False)

    declarations = tools[0].function_declarations
    assert declarations is not None
    parameters = declarations[0].parameters
    assert parameters is not None
    assert parameters.property_ordering == ["b", "a"]


# Test for a FunctionTool with no parameters. Both APIs should omit the schema
async def test_function_tool_without_parameters():
    [text_schema] = llm.ToolContext([ping]).parse_function_tools("google")
    assert text_schema["parameters_json_schema"] is None
    assert "parameters" not in text_schema

    [live_schema] = llm.ToolContext([ping]).parse_function_tools(
        "google", use_parameters_json_schema=False
    )
    assert live_schema["parameters"] is None
    assert "parameters_json_schema" not in live_schema


# Test for RawFunctionTool and FunctionTool matching on the text API
async def test_raw_function_tool_matches_function_tool_on_text_api():
    raw = function_tool(
        lambda raw_arguments: None,
        raw_schema={
            "name": "save_contact",
            "description": "Save the contact fields gathered in the conversation (free-form keys).",
            "parameters": {
                "type": "object",
                "properties": {
                    "fields": {"type": "object", "additionalProperties": {"type": "string"}}
                },
                "required": ["fields"],
            },
        },
    )
    [raw_schema] = llm.ToolContext([raw]).parse_function_tools("google")
    [fnc_schema] = llm.ToolContext([save_contact]).parse_function_tools("google")

    raw_fields = raw_schema["parameters_json_schema"]["properties"]["fields"]
    fnc_fields = fnc_schema["parameters_json_schema"]["properties"]["fields"]
    assert fnc_fields["additionalProperties"] == raw_fields["additionalProperties"]
    assert fnc_schema["parameters_json_schema"]["required"] == ["fields"]


# Test for create_tools_config emitting parameters_json_schema
async def test_create_tools_config_emits_parameters_json_schema():
    tools, _ = utils.create_tools_config(llm.ToolContext([save_contact]))

    [tool] = tools
    assert tool.function_declarations is not None
    [decl] = tool.function_declarations
    assert decl.parameters is None
    assert decl.parameters_json_schema is not None
    assert decl.parameters_json_schema["properties"]["fields"]["additionalProperties"] == {
        "type": "string"
    }


# #7349: JSON Schema annotation keywords that a real MCP server emits are legal input
# but reach types.FunctionDeclaration, whose Schema model is declared extra="forbid".


async def test_unknown_schema_keywords_are_dropped():
    schema = {
        "type": "object",
        "properties": {
            "view": {
                "type": "string",
                "enum": ["THREAD_VIEW_UNSPECIFIED", "THREAD_VIEW_MINIMAL"],
                "x-google-enum-descriptions": ["a", "b"],
            },
            "limit": {"type": "integer", "readOnly": True, "deprecated": True},
        },
        "required": ["view"],
    }
    params = utils._GeminiJsonSchema(schema).simplify()
    assert "x-google-enum-descriptions" not in params["properties"]["view"]
    types.FunctionDeclaration.model_validate(
        {"name": "search_threads", "description": "", "parameters": params}
    )


async def test_unknown_keyword_inside_ref_definition_is_dropped():
    schema = {
        "type": "object",
        "properties": {
            "attachments": {"type": "array", "items": {"$ref": "#/$defs/Attachment"}},
        },
        "$defs": {
            "Attachment": {
                "type": "object",
                "properties": {"id": {"type": "string", "readOnly": True}},
            }
        },
    }
    params = utils._GeminiJsonSchema(schema).simplify()
    types.FunctionDeclaration.model_validate(
        {"name": "create_draft", "description": "", "parameters": params}
    )


# `const` is not a types.Schema field either, but unlike the keywords above the
# transformer itself consumes it: it converts a literal into the single-value `enum`
# Gemini does support. Dropping it before that conversion would silently widen the
# parameter to any value of its type.
async def test_const_becomes_a_single_value_enum():
    schema = {
        "type": "object",
        "properties": {
            "mode": {"type": "string", "const": "only", "readOnly": True},
        },
        "required": ["mode"],
    }
    params = utils._GeminiJsonSchema(schema).simplify()
    assert params["properties"]["mode"] == {"type": types.Type.STRING, "enum": ["only"]}
    types.FunctionDeclaration.model_validate(
        {"name": "run", "description": "", "parameters": params}
    )


class Priority(IntEnum):
    LOW = 1
    HIGH = 2


def _integer(description: str, **extra: Any) -> dict:
    return {"type": types.Type.INTEGER, "description": description, **extra}


# Gemini only has string enums, so the values of a number enum go into the description
@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (Literal[1, 2], _integer("Allowed values: 1, 2")),
        (Literal[3], _integer("Allowed values: 3")),
        (Priority, _integer("Allowed values: 1, 2")),
        (Literal[1, None], _integer("Allowed values: 1", nullable=True)),
        (Literal[1, 2] | None, _integer("Allowed values: 1, 2", nullable=True)),
        (Literal[None, "a"], {"type": types.Type.STRING, "enum": ["a"], "nullable": True}),
    ],
)
async def test_enum_is_valid_for_gemini(annotation: Any, expected: dict):
    # both fields share the $defs entry of Priority, which is then simplified twice
    model = create_model("Rating", value=(annotation, ...), other=(annotation, ...))
    schema = utils.to_response_format(model)
    assert schema["properties"] == {"value": expected, "other": expected}
    types.Schema.model_validate(schema)


@pytest.mark.parametrize("annotation", [Literal[1, 2], Literal[1, 2] | None, Priority])
async def test_number_enum_keeps_the_field_description(annotation: Any):
    model = create_model("Rating", value=(annotation, Field(description="How urgent it is")))
    schema = utils.to_response_format(model)
    assert schema["properties"]["value"]["description"] == "How urgent it is\nAllowed values: 1, 2"


# an example is literal data, a number enum inside it is not a schema to rewrite
async def test_number_enum_inside_example_is_left_alone():
    example = {"type": "integer", "enum": [1, 2]}
    params = utils._GeminiJsonSchema(
        {
            "type": "object",
            "properties": {
                "level": {"type": "integer", "enum": [1, 2]},
                "filter": {"type": "object", "example": example},
            },
        }
    ).simplify()
    assert params["properties"]["filter"]["example"] == example
    assert params["properties"]["level"] == _integer("Allowed values: 1, 2")
    types.Schema.model_validate(params)


class DocumentedPriority(IntEnum):
    """Standard priority scale"""

    LOW = 1
    HIGH = 2


# the docstring of the enum lives in $defs and must not replace the field's own description
@pytest.mark.parametrize(
    ("annotation", "default"), [(DocumentedPriority, ...), (DocumentedPriority | None, None)]
)
async def test_documented_number_enum_keeps_the_field_description(annotation: Any, default: Any):
    model = create_model(
        "Escalation",
        urgency=(annotation, Field(default, description="Urgency of the escalation")),
    )
    description = utils.to_response_format(model)["properties"]["urgency"]["description"]
    assert "Urgency of the escalation" in description
    assert "Allowed values: 1, 2" in description


class Ticket(BaseModel):
    priority: Priority


# number enums nested in lists, optional lists, unions and referenced models are rewritten too
async def test_nested_number_enums_are_valid_for_gemini():
    model = create_model(
        "Queue",
        levels=(list[Priority] | None, None),
        tickets=(list[Ticket], ...),
        mixed=(Priority | str | None, None),
    )
    schema = utils.to_response_format(model)
    properties = schema["properties"]
    assert properties["levels"]["items"] == _integer("Allowed values: 1, 2")
    assert properties["tickets"]["items"]["properties"]["priority"] == _integer(
        "Allowed values: 1, 2"
    )
    assert properties["mixed"]["any_of"][0] == _integer("Allowed values: 1, 2")
    types.Schema.model_validate(schema)


# the second schema has no type, so it is inferred from all the values
@pytest.mark.parametrize("speed", [{"type": "number", "enum": [1, 0.5]}, {"enum": [1, 0.5]}])
async def test_float_enum_is_valid_for_gemini(speed: dict):
    params = utils._GeminiJsonSchema({"type": "object", "properties": {"speed": speed}}).simplify()
    assert params["properties"]["speed"] == {
        "type": types.Type.NUMBER,
        "description": "Allowed values: 1, 0.5",
    }


async def test_integer_literal_tool_argument_on_live_api():
    @function_tool
    async def rate(stars: Literal[1, 2, 3]) -> None:
        """Rate the call."""

    [tool], _ = utils.create_tools_config(llm.ToolContext([rate]), use_parameters_json_schema=False)
    stars = tool.function_declarations[0].parameters.properties["stars"]
    assert (stars.type, stars.description) == (types.Type.INTEGER, "Allowed values: 1, 2, 3")


async def test_union_with_several_types_stays_nullable():
    class Model(BaseModel):
        value: int | str | None

    schema = types.Schema.model_validate(utils.to_response_format(Model))
    value = schema.properties["value"]
    assert [s.type for s in value.any_of] == [types.Type.INTEGER, types.Type.STRING]
    assert value.nullable is True


def _raw_tool(name: str, parameters: dict) -> llm.RawFunctionTool:
    return function_tool(
        lambda raw_arguments: None,
        raw_schema={"name": name, "description": "d", "parameters": parameters},
    )


# Test that a declaration Gemini rejects names the tool it came from
async def test_rejected_tool_names_itself():
    # minLength is a Schema field, so it reaches validation whatever the transformer drops
    bad = _raw_tool(
        "bad", {"type": "object", "properties": {"a": {"type": "string", "minLength": "many"}}}
    )

    with pytest.raises(ValueError, match="tool bad has a schema Gemini rejected"):
        utils.create_tools_config(llm.ToolContext([bad]), use_parameters_json_schema=False)


_EXAMPLE = {"type": "integer", "enum": [1, 2]}
_UNION = [{"type": "integer", "enum": [1, 2], "example": _EXAMPLE}, {"type": "string"}]


# `_simplify` leaves Gemini-native `defs` and untyped objects as written, so a union in
# them keeps the JSON Schema spelling `anyOf`
@pytest.mark.parametrize(
    ("parameters", "path"),
    [
        (
            {
                "type": "object",
                "properties": {"choice": {"ref": "#/defs/Choice"}},
                "defs": {"Choice": {"anyOf": _UNION}},
            },
            ("defs", "Choice"),
        ),
        ({"properties": {"choice": {"anyOf": _UNION}}}, ("properties", "choice")),
    ],
)
@pytest.mark.parametrize(
    ("branch", "type_"),
    [
        (_UNION[0], types.Type.INTEGER),
        ({"enum": [1, 2], "example": _EXAMPLE}, types.Type.INTEGER),
        ({"enum": [1, 0.5], "example": _EXAMPLE}, types.Type.NUMBER),
    ],
)
async def test_number_enum_in_camel_case_union_of_raw_tool(
    parameters: dict, path: tuple, branch: dict, type_: types.Type
):
    parameters = copy.deepcopy(parameters)
    container = parameters[path[0]][path[1]]
    container["anyOf"] = [dict(branch), *container["anyOf"][1:]]
    tool = _raw_tool("pick", parameters)

    [gemini_tool], _ = utils.create_tools_config(
        llm.ToolContext([tool]), use_parameters_json_schema=False
    )
    params = gemini_tool.function_declarations[0].parameters
    integer = getattr(params, path[0])[path[1]].any_of[0]
    values = ", ".join(map(str, branch["enum"]))
    assert (integer.enum, integer.type, integer.description) == (
        None,
        type_,
        f"Allowed values: {values}",
    )
    assert integer.example == _EXAMPLE
