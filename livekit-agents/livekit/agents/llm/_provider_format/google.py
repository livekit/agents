from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from typing import Any, Literal

from livekit.agents import llm
from livekit.agents.log import logger

from .utils import (
    convert_mid_conversation_instructions,
    group_tool_calls,
    parse_tool_call_arguments,
)


@dataclass
class GoogleFormatData:
    system_messages: list[str] | None


def to_chat_ctx(
    chat_ctx: llm.ChatContext,
    *,
    inject_dummy_user_message: bool = True,
    thought_signatures: dict[str, bytes] | None = None,
    merge_dynamic_instructions: bool = True,
) -> tuple[list[dict], GoogleFormatData]:
    chat_ctx = convert_mid_conversation_instructions(
        chat_ctx, merge_dynamic_instructions=merge_dynamic_instructions
    )

    turns: list[dict] = []
    system_messages: list[str] = []
    current_role: str | None = None
    parts: list[dict] = []
    # Some outputs carry no name (e.g. history converted from OpenAI Realtime), but Gemini
    # requires one on every function_response, so use the name of the matching call.
    call_names: dict[str, str] = {}

    for msg in itertools.chain(*(group.flatten() for group in group_tool_calls(chat_ctx))):
        if (
            msg.type == "message"
            and msg.role in ("system", "developer")
            and (text := msg.raw_text_content)
        ):
            system_messages.append(text)
            continue

        if msg.type == "message":
            role = "model" if msg.role == "assistant" else "user"
        elif msg.type == "function_call":
            role = "model"
        elif msg.type == "function_call_output":
            # tool output shouldn't be mixed with other messages
            role = "tool"

        # if the effective role changed, finalize the previous turn.
        if role != current_role:
            if current_role is not None and parts:
                turns.append({"role": current_role, "parts": parts})
            parts = []
            current_role = role

        if msg.type == "message":
            text_part: dict[str, Any] | None = None
            for content in msg.content:
                if isinstance(content, llm.ImageContent):
                    parts.append(_to_image_part(content))
                elif isinstance(content, (llm.AudioContent, llm.CacheBreakpoint)):
                    pass
                elif content and isinstance(content, dict):
                    parts.append({"text": json.dumps(content)})
                elif content:
                    # str or Instructions
                    text_part = {"text": str(content)}
                    parts.append(text_part)
            # Gemini signs a text reply too; send its signature back on the reply's text
            sig = msg.extra.get("google", {}).get("thought_signature")
            if thought_signatures is not None and msg.role == "assistant" and text_part and sig:
                text_part["thought_signature"] = sig
        elif msg.type == "function_call":
            call_names[msg.call_id] = msg.name
            fc_part: dict[str, Any] = {
                "function_call": {
                    "id": msg.call_id,
                    "name": msg.name,
                    "args": parse_tool_call_arguments(msg),
                }
            }
            # Inject thought_signature if available (Gemini 3 multi-turn function calling)
            if thought_signatures and (sig := thought_signatures.get(msg.call_id)):
                fc_part["thought_signature"] = sig
            parts.append(fc_part)
        elif msg.type == "function_call_output":
            response = {"output": msg.output} if not msg.is_error else {"error": msg.output}
            parts.append(
                {
                    "function_response": {
                        "id": msg.call_id,
                        "name": msg.name or call_names.get(msg.call_id, ""),
                        "response": response,
                    }
                }
            )

    if current_role is not None and parts:
        turns.append({"role": current_role, "parts": parts})

    # convert role tool to user for gemini
    for turn in turns:
        if turn["role"] == "tool":
            turn["role"] = "user"

    # Gemini needs the last serialized turn to be a user turn. An input message
    # with no serializable parts may not have produced a turn.
    if inject_dummy_user_message and (not turns or turns[-1]["role"] != "user"):
        turns.append({"role": "user", "parts": [{"text": "."}]})

    return turns, GoogleFormatData(system_messages=system_messages)


def _to_image_part(image: llm.ImageContent) -> dict[str, Any]:
    cache_key = "serialized_image"
    if cache_key not in image._cache:
        image._cache[cache_key] = llm.utils.serialize_image(image)
    img: llm.utils.SerializedImage = image._cache[cache_key]

    if img.external_url:
        if img.mime_type:
            mime_type = img.mime_type
        else:
            logger.debug("no media type provided for image, defaulting to image/jpeg")
            mime_type = "image/jpeg"
        return {"file_data": {"file_uri": img.external_url, "mime_type": mime_type}}

    return {"inline_data": {"data": img.data_bytes, "mime_type": img.mime_type}}


TOOL_BEHAVIOR = Literal["UNSPECIFIED", "BLOCKING", "NON_BLOCKING"]


def to_fnc_ctx(
    tool_ctx: llm.ToolContext,
    *,
    tool_behavior: TOOL_BEHAVIOR | None = None,
    use_parameters_json_schema: bool = True,
) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for tool in tool_ctx.function_tools.values():
        if isinstance(tool, llm.RawFunctionTool):
            name = tool.info.name
            description = tool.info.raw_schema.get("description", "")
            # a raw schema is author-written and goes through as it is
            json_schema: dict[str, Any] | None = tool.info.raw_schema.get("parameters")
        else:
            fnc = llm.utils.build_legacy_openai_schema(tool, internally_tagged=True)
            name, description = fnc["name"], fnc["description"]
            # this builder always writes an object; an empty one means no arguments
            json_schema = fnc["parameters"] if fnc["parameters"].get("properties") else None

        schema: dict[str, Any] = {"name": name, "description": description}
        if use_parameters_json_schema:
            schema["parameters_json_schema"] = json_schema or None
        else:
            # older Gemini Live models don't support parameters_json_schema, use the simplified
            # JSON Schema instead, see: https://github.com/googleapis/python-genai/issues/1147
            from livekit.plugins.google.utils import _GeminiJsonSchema

            schema["parameters"] = _GeminiJsonSchema(json_schema or {}).simplify() or None

        if tool_behavior is not None:
            schema["behavior"] = tool_behavior
        tools.append(schema)

    return tools
