from __future__ import annotations

import re
from collections.abc import Set
from copy import deepcopy
from typing import Any, ClassVar

from pydantic import TypeAdapter, ValidationError
from pydantic.alias_generators import to_camel

from google.genai import types
from livekit.agents import llm
from livekit.agents.llm import utils as llm_utils
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from .log import logger
from .tools import GeminiTool

__all__ = ["create_tools_config"]


def create_tools_config(
    tool_ctx: llm.ToolContext,
    *,
    tool_behavior: NotGivenOr[types.Behavior] = NOT_GIVEN,
    use_parameters_json_schema: bool = True,
    allow_mixed_tools: bool = True,
) -> tuple[list[types.Tool], bool]:
    """Build the Gemini tools list.

    Returns ``(tools, mixed)`` where ``mixed`` is True when both function tools and
    provider (built-in) tools were emitted together — the single source of truth the
    caller uses to enable ``include_server_side_tool_invocations``.
    """
    gemini_tools: list[types.Tool] = []

    function_tools: list[types.FunctionDeclaration] = []
    for schema in tool_ctx.parse_function_tools(
        "google",
        tool_behavior=tool_behavior.value if tool_behavior else None,
        use_parameters_json_schema=use_parameters_json_schema,
    ):
        try:
            function_tools.append(types.FunctionDeclaration.model_validate(schema))
        except ValidationError as e:
            raise ValueError(f"tool {schema.get('name')} has a schema Gemini rejected") from e
    if function_tools:
        gemini_tools.append(types.Tool(function_declarations=function_tools))

    provider_tools = [tool for tool in tool_ctx.provider_tools if isinstance(tool, GeminiTool)]
    # generateContent only supports combining built-in tools with function tools on the
    # Gemini 3 Developer API: https://ai.google.dev/gemini-api/docs/tool-combination
    if function_tools and provider_tools and not allow_mixed_tools:
        logger.warning(
            "ignoring provider tools; combining them with function tools requires the "
            "Gemini 3 Developer API (Vertex AI is not supported)"
        )
        return gemini_tools, False

    # only convert tools we actually send, so a dropped tool can't break the request
    gemini_tools.extend(tool.to_tool_config() for tool in provider_tools)
    return gemini_tools, bool(function_tools and provider_tools)


def create_function_response(
    output: llm.FunctionCallOutput,
    *,
    vertexai: bool = False,
    tool_response_scheduling: NotGivenOr[types.FunctionResponseScheduling] = NOT_GIVEN,
    send_id: bool = True,
) -> types.FunctionResponse:
    # the id is sent on both APIs: gemini-3.8-live on Vertex AI silently drops a response to a
    # BLOCKING call that carries no id, and never replies. it is left out when the server issued
    # no id for the call, since one we made up locally would name a call the server never made
    res = types.FunctionResponse(
        id=output.call_id if send_id else None,
        name=output.name,
        response={"error": output.output} if output.is_error else {"output": output.output},
    )
    # vertexai does not support scheduling; the gemini api defaults it to WHEN_IDLE
    if not vertexai and is_given(tool_response_scheduling):
        res.scheduling = tool_response_scheduling
    return res


def get_tool_results_for_realtime(
    chat_ctx: llm.ChatContext,
    *,
    vertexai: bool = False,
    tool_response_scheduling: NotGivenOr[types.FunctionResponseScheduling] = NOT_GIVEN,
    supports_silent_scheduling: bool = False,
    synthetic_call_ids: Set[str] = frozenset(),
) -> types.LiveClientToolResponse | None:
    """Build the tool responses, SILENT for outputs that want no reply.

    SILENT is claimed only where the session honours it; see `_RealtimeOptions.tool_behavior`.
    Calls in `synthetic_call_ids` had no server-issued id, so their responses carry none.
    """
    function_responses = [
        create_function_response(
            msg,
            vertexai=vertexai,
            tool_response_scheduling=(
                types.FunctionResponseScheduling.SILENT
                if supports_silent_scheduling and not msg.reply_required
                else tool_response_scheduling
            ),
            send_id=msg.call_id not in synthetic_call_ids,
        )
        for msg in chat_ctx.items
        if msg.type == "function_call_output"
    ]
    return (
        types.LiveClientToolResponse(function_responses=function_responses)
        if function_responses
        else None
    )


def to_response_format(response_format: type | dict) -> types.SchemaUnion:
    _, json_schema_type = llm_utils.to_response_format_param(response_format)
    if isinstance(json_schema_type, TypeAdapter):
        schema = json_schema_type.json_schema()
    else:
        schema = json_schema_type.model_json_schema()

    return _GeminiJsonSchema(schema).simplify()


class _GeminiJsonSchema:
    """
    Transforms the JSON Schema from Pydantic to be suitable for Gemini.
    based on pydantic-ai implementation
    https://github.com/pydantic/pydantic-ai/blob/085a9542a7360b7e388ce575323ce189b397d7ad/pydantic_ai_slim/pydantic_ai/models/gemini.py#L809
    """

    # Type mapping from JSON Schema to Gemini Schema
    TYPE_MAPPING: dict[str, types.Type] = {
        "string": types.Type.STRING,
        "number": types.Type.NUMBER,
        "integer": types.Type.INTEGER,
        "boolean": types.Type.BOOLEAN,
        "array": types.Type.ARRAY,
        "object": types.Type.OBJECT,
    }

    def __init__(self, schema: dict[str, Any]):
        self.schema = deepcopy(schema)
        self.defs = self.schema.pop("$defs", {})

    def simplify(self) -> dict[str, Any] | None:
        self._simplify(self.schema, refs_stack=())
        self._describe_number_enums(self.schema)
        # If the schema is an OBJECT with no properties, return None.
        if self.schema.get("type") == types.Type.OBJECT and not self.schema.get("properties"):
            return None
        return self.schema

    # every key types.Schema accepts (field name plus its camelCase alias), together with
    # the JSON Schema keywords this transformer still has to read itself. types.Schema is
    # declared extra="forbid", so any other keyword -- readOnly, deprecated, $comment,
    # x-google-* and other vendor extensions -- survives simplify() only to fail
    # validation later when the FunctionDeclaration is built. `const` is kept because the
    # conversion below turns it into the single-value `enum` Gemini does support.
    _ALLOWED_KEYS: ClassVar[frozenset[str]] = frozenset(
        set(types.Schema.model_fields)
        | {to_camel(name) for name in types.Schema.model_fields}
        | {"anyOf", "$ref", "prefixItems", "const"}
    )

    def _simplify(self, schema: dict[str, Any], refs_stack: tuple[str, ...]) -> None:
        for key in [k for k in schema if k not in self._ALLOWED_KEYS]:
            logger.debug("dropped unsupported JSON Schema keyword", extra={"keyword": key})
            schema.pop(key, None)

        schema.pop("title", None)
        schema.pop("default", None)
        schema.pop("additionalProperties", None)
        schema.pop("$schema", None)

        if (const := schema.pop("const", None)) is not None:
            # Gemini doesn't support const, but it does support enum with a single value
            schema["enum"] = [const]

        schema.pop("discriminator", None)
        schema.pop("examples", None)

        if ref := schema.pop("$ref", None):
            key = re.sub(r"^#/\$defs/", "", ref)
            if key in refs_stack:
                raise ValueError("Recursive `$ref`s in JSON Schema are not supported by Gemini")
            refs_stack += (key,)
            schema_def = self.defs[key]
            self._simplify(schema_def, refs_stack)
            self._merge_keeping_description(schema, schema_def)
            return

        if enum := schema.get("enum"):
            values = [v for v in enum if v is not None]
            if values and len(values) < len(enum):
                # Literal["a", None] lists null as a value, Gemini takes it as a flag
                schema["enum"] = values
                schema["nullable"] = True

            if "type" not in schema:
                # one float makes the whole enum a number
                sample = next((v for v in values if isinstance(v, float)), schema["enum"][0])
                schema["type"] = self._infer_type(sample)

        # Convert type value to Gemini format
        if "type" in schema and schema["type"] != "null":
            json_type = schema["type"]
            if json_type in self.TYPE_MAPPING:
                schema["type"] = self.TYPE_MAPPING[json_type]
            elif isinstance(json_type, types.Type):
                schema["type"] = json_type
            else:
                raise ValueError(f"Unsupported type in JSON Schema: {json_type}")

        # Map field names that differ between JSON Schema and Gemini
        self._map_field_names(schema)

        # Handle anyOf - map to any_of
        if any_of := schema.pop("anyOf", None):
            if any_of:
                mapped_any_of = []
                has_null = False
                non_null_schema = None

                for item_schema in any_of:
                    self._simplify(item_schema, refs_stack)
                    if item_schema == {"type": "null"}:
                        has_null = True
                    else:
                        non_null_schema = item_schema
                        mapped_any_of.append(item_schema)

                if has_null and len(any_of) == 2 and non_null_schema:
                    self._merge_keeping_description(schema, non_null_schema)
                    schema["nullable"] = True
                else:
                    schema["any_of"] = mapped_any_of
                    if has_null:
                        schema["nullable"] = True

        type_ = schema.get("type")

        if type_ == types.Type.OBJECT:
            self._object(schema, refs_stack)
        elif type_ == types.Type.ARRAY:
            self._array(schema, refs_stack)

    def _describe_number_enums(self, node: Any) -> None:
        """Move the values of number enums into the description, Gemini only has string enums.

        Sending them as strings would let the model answer "1", which Literal[1, 2] rejects.
        This runs after `_simplify` so that the hint is added to the description a field ends
        up with, instead of replacing it when a `$ref` or an optional type is merged.
        """
        if not isinstance(node, dict):
            return
        values = node.get("enum")
        if isinstance(values, list) and values and all(type(v) in (int, float) for v in values):
            del node["enum"]
            if "type" not in node:  # a branch `_simplify` didn't visit
                is_float = any(isinstance(v, float) for v in values)
                node["type"] = types.Type.NUMBER if is_float else types.Type.INTEGER
            hint = f"Allowed values: {', '.join(map(str, values))}"
            description = node.get("description")
            node["description"] = f"{description}\n{hint}" if description else hint
        # only walk the keys that hold subschemas, `example` and the like are literal data
        for key in ("properties", "defs"):
            children = node.get(key)
            if isinstance(children, dict):
                for child in children.values():
                    self._describe_number_enums(child)
        self._describe_number_enums(node.get("items"))
        # `_simplify` doesn't reach `defs` or untyped objects, so unions there keep `anyOf`
        for key in ("any_of", "anyOf", "prefixItems"):
            children = node.get(key)
            if isinstance(children, list):
                for child in children:
                    self._describe_number_enums(child)

    @staticmethod
    def _merge_keeping_description(schema: dict[str, Any], merged: dict[str, Any]) -> None:
        # pydantic puts the field's description next to the `$ref`/`anyOf`, it beats the
        # docstring of the referenced class
        description = schema.get("description")
        schema.update(merged)
        if description:
            schema["description"] = description

    def _infer_type(self, value: Any) -> str:
        if isinstance(value, int):
            return "integer"
        elif isinstance(value, float):
            return "number"
        elif isinstance(value, str):
            return "string"
        elif isinstance(value, bool):
            return "boolean"
        else:
            raise ValueError(f"Unsupported type in Schema: {type(value)}")

    def _map_field_names(self, schema: dict[str, Any]) -> None:
        """Map JSON Schema field names to Gemini Schema field names."""
        mappings = {
            "minLength": "min_length",
            "maxLength": "max_length",
            "minItems": "min_items",
            "maxItems": "max_items",
            "minProperties": "min_properties",
            "maxProperties": "max_properties",
        }

        for json_name, gemini_name in mappings.items():
            if json_name in schema:
                schema[gemini_name] = schema.pop(json_name)

    def _object(self, schema: dict[str, Any], refs_stack: tuple[str, ...]) -> None:
        if properties := schema.get("properties"):
            for value in properties.values():
                self._simplify(value, refs_stack)
            if "property_ordering" not in schema and "propertyOrdering" not in schema:
                schema["property_ordering"] = list(properties)

    def _array(self, schema: dict[str, Any], refs_stack: tuple[str, ...]) -> None:
        if prefix_items := schema.get("prefixItems"):
            for prefix_item in prefix_items:
                self._simplify(prefix_item, refs_stack)

        if items_schema := schema.get("items"):
            self._simplify(items_schema, refs_stack)
