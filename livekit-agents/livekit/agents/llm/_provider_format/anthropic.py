from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any

from livekit.agents import llm

from .utils import (
    convert_mid_conversation_instructions,
    group_tool_calls,
    parse_tool_call_arguments,
)


@dataclass
class AnthropicFormatData:
    system_messages: list[str] | None


def to_chat_ctx(
    chat_ctx: llm.ChatContext,
    *,
    inject_dummy_user_message: bool = True,
    inject_trailing_user_message: bool = False,
) -> tuple[list[dict], AnthropicFormatData]:
    chat_ctx = convert_mid_conversation_instructions(chat_ctx)

    messages: list[dict[str, Any]] = []
    system_messages: list[str] = []
    current_role: str | None = None
    content: list[dict[str, Any]] = []

    chat_items: list[llm.ChatItem] = []
    for group in group_tool_calls(chat_ctx):
        chat_items.extend(group.flatten())

    for msg in chat_items:
        if (
            msg.type == "message"
            and msg.role in ("system", "developer")
            and (text := msg.raw_text_content)
        ):
            system_messages.append(text)
            continue

        if msg.type == "message":
            role = "assistant" if msg.role == "assistant" else "user"
        elif msg.type == "function_call":
            role = "assistant"
        elif msg.type == "function_call_output":
            role = "user"

        if role != current_role:
            if current_role is not None and content:
                messages.append({"role": current_role, "content": content})
            content = []
            current_role = role

        if msg.type == "message":
            for c in msg.content:
                if isinstance(c, llm.ImageContent):
                    content.append(_to_image_content(c))
                elif isinstance(c, (llm.AudioContent, llm.CacheBreakpoint)):
                    pass
                elif c:
                    # str or Instructions
                    content.append({"text": str(c), "type": "text"})
        elif msg.type == "function_call":
            content.append(
                {
                    "id": msg.call_id,
                    "type": "tool_use",
                    "name": msg.name,
                    "input": parse_tool_call_arguments(msg),
                }
            )
        elif msg.type == "function_call_output":
            result_content: list[Any] | str = msg.output
            try:
                parsed = json.loads(msg.output)
                if isinstance(parsed, list):
                    result_content = parsed
            except (json.JSONDecodeError, TypeError):
                pass
            content.append(
                {
                    "tool_use_id": msg.call_id,
                    "type": "tool_result",
                    "content": result_content,
                    "is_error": msg.is_error,
                }
            )

    if current_role is not None and content:
        messages.append({"role": current_role, "content": content})

    # ensure the messages starts with a "user" message
    if inject_dummy_user_message and (not messages or messages[0]["role"] != "user"):
        messages.insert(
            0,
            {
                "role": "user",
                "content": [{"text": "(empty)", "type": "text"}],
            },
        )

    # Claude 4.6+ does not support prefilling (trailing assistant messages).
    # Append a dummy user message so the request ends with a user turn.
    if inject_trailing_user_message and messages and messages[-1]["role"] == "assistant":
        messages.append({"role": "user", "content": [{"text": ".", "type": "text"}]})

    return messages, AnthropicFormatData(system_messages=system_messages)


def _to_image_content(image: llm.ImageContent) -> dict[str, Any]:
    cache_key = "serialized_image"
    if cache_key not in image._cache:
        image._cache[cache_key] = llm.utils.serialize_image(image)
    img: llm.utils.SerializedImage = image._cache[cache_key]

    if img.external_url:
        return {
            "type": "image",
            "source": {"type": "url", "url": img.external_url},
        }

    assert img.data_bytes is not None
    b64_data = base64.b64encode(img.data_bytes).decode("utf-8")
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "data": b64_data,
            "media_type": img.mime_type,
        },
    }


def to_fnc_ctx(tool_ctx: llm.ToolContext, *, strict: bool = True) -> list[dict[str, Any]]:
    schemas: list[dict[str, Any]] = []
    for tool in tool_ctx.function_tools.values():
        if isinstance(tool, llm.FunctionTool):
            if strict:
                fnc = llm.utils.build_strict_openai_schema(tool)
                function_data = fnc["function"]
                schemas.append(
                    {
                        "name": function_data["name"],
                        "description": function_data.get("description") or "",
                        "input_schema": function_data["parameters"],
                        "strict": True,
                    }
                )
            else:
                fnc = llm.utils.build_legacy_openai_schema(tool, internally_tagged=True)
                schemas.append(
                    {
                        "name": fnc["name"],
                        "description": fnc["description"] or "",
                        "input_schema": fnc["parameters"],
                    }
                )
        elif isinstance(tool, llm.RawFunctionTool):
            info = tool.info
            schemas.append(
                {
                    "name": info.name,
                    "description": info.raw_schema.get("description", ""),
                    "input_schema": info.raw_schema.get("parameters", {}),
                }
            )

    for tool_schema in schemas:
        if tool_schema.get("strict"):
            tool_schema["input_schema"] = _move_unsupported_constraints(tool_schema["input_schema"])

    return schemas


# Strict mode rejects numerical constraints and array constraints beyond `minItems` of 0 or 1
# with a 400. Like the Anthropic SDK's schema transform, they are moved into the description,
# and the tool's pydantic model still validates the arguments against them.
_UNSUPPORTED_STRICT_KEYWORDS = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "maxItems",
        "uniqueItems",
        "prefixItems",
    }
)


def _move_unsupported_constraints(json_schema: dict[str, Any]) -> dict[str, Any]:
    schema: dict[str, Any] = {}
    moved: dict[str, Any] = {}
    for key, value in json_schema.items():
        if key in _UNSUPPORTED_STRICT_KEYWORDS or (key == "minItems" and value > 1):
            moved[key] = value
        elif key in ("properties", "$defs", "definitions") and isinstance(value, dict):
            schema[key] = {name: _move_unsupported_constraints(sub) for name, sub in value.items()}
        elif key == "items" and isinstance(value, dict):
            schema[key] = _move_unsupported_constraints(value)
        elif key in ("anyOf", "allOf") and isinstance(value, list):
            schema[key] = [_move_unsupported_constraints(variant) for variant in value]
        else:
            schema[key] = value

    if moved:
        constraints = "{" + ", ".join(f"{k}: {json.dumps(v)}" for k, v in moved.items()) + "}"
        description = schema.get("description")
        schema["description"] = f"{description}\n\n{constraints}" if description else constraints

    return schema
