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
            content.append(
                {
                    "tool_use_id": msg.call_id,
                    "type": "tool_result",
                    "content": _to_tool_result_content(msg.output),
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


# the block types a tool_result may hold, each with the fields it cannot go without and the
# type each must have (Anthropic's ToolResultBlockParam content)
_TOOL_RESULT_BLOCK_TYPES: dict[str, dict[str, type | tuple[type, ...]]] = {
    "text": {"text": str},
    "image": {"source": dict},
    "document": {"source": dict},
    "search_result": {"source": str, "title": str, "content": list},
    "tool_reference": {"tool_name": str},
    "browser_state": {"tabs": list},
}


# fields the MCP resolver serializes on each content item, which no Anthropic block takes
_MCP_ONLY_FIELDS = ("annotations", "_meta")


def _to_tool_result_content(output: str) -> list[dict[str, Any]] | str:
    """The ``content`` of a tool_result: content blocks when the output is a JSON list of them.

    A tool can answer with content blocks (a screenshot, say) serialized as a JSON list. Any
    other output, including a JSON list of plain data such as ``[{"name": "Pizza"}]`` or
    ``[1, 2]``, is sent as the string it is: Anthropic takes a list here only when it holds
    content blocks, and rejects the request otherwise. The ``annotations`` and ``_meta`` an MCP
    result carries, and fields left null, are left out; every other field is kept as is.
    """
    try:
        parsed = json.loads(output)
    except (json.JSONDecodeError, TypeError):
        return output

    if not isinstance(parsed, list) or not parsed:
        return output

    blocks: list[dict[str, Any]] = []
    for item in parsed:
        block_type = item.get("type") if isinstance(item, dict) else None
        required = _TOOL_RESULT_BLOCK_TYPES.get(block_type) if isinstance(block_type, str) else None
        if required is None or not _has_required_fields(item, required):
            return output
        blocks.append(
            {k: v for k, v in item.items() if v is not None and k not in _MCP_ONLY_FIELDS}
        )

    return blocks


def _has_required_fields(
    block: dict[str, Any], required: dict[str, type | tuple[type, ...]]
) -> bool:
    # Anthropic rejects an empty text block, and a block missing what its type requires
    return all(isinstance(v := block.get(k), t) and v != "" for k, t in required.items())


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

    return schemas
