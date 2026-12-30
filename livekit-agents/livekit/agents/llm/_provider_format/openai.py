from __future__ import annotations

import base64
import hashlib
from collections.abc import Callable, Mapping
from typing import Any, Literal

from livekit import rtc
from livekit.agents import llm
from livekit.agents.log import logger

from .utils import group_tool_calls, merge_dynamic_instructions

_EXTRA_CONTENT_KEYS = ("google", "livekit", "xai")


def _filter_extra(extra: dict[str, Any]) -> dict[str, Any]:
    return {k: extra[k] for k in _EXTRA_CONTENT_KEYS if extra.get(k)}


def to_chat_ctx(
    chat_ctx: llm.ChatContext,
    *,
    inject_dummy_user_message: bool = True,
    prompt_cache_breakpoints: bool = False,
) -> tuple[list[dict], Literal[None]]:
    """Convert to Chat Completions messages.

    With ``prompt_cache_breakpoints``, text before each :class:`llm.CacheBreakpoint`
    is sent as its own part tagged with ``prompt_cache_breakpoint``. Without it the
    markers are dropped and the output matches a context that never had them.
    """
    if not prompt_cache_breakpoints:
        chat_ctx = merge_dynamic_instructions(chat_ctx)
    item_groups = group_tool_calls(chat_ctx)
    messages = []
    for group in item_groups:
        if not group.message and not group.tool_calls and not group.tool_outputs:
            continue

        # one message can contain zero or more tool calls
        msg = (
            _to_chat_item(group.message, prompt_cache_breakpoints=prompt_cache_breakpoints)
            if group.message
            else {"role": "assistant"}
        )
        tool_calls = []
        for tool_call in group.tool_calls:
            tc: dict[str, Any] = {
                "id": tool_call.call_id,
                "type": "function",
                "function": {"name": tool_call.name, "arguments": tool_call.arguments},
            }
            extra_content = _filter_extra(tool_call.extra) if tool_call.extra else {}
            if extra_content:
                tc["extra_content"] = extra_content
            tool_calls.append(tc)
        if tool_calls:
            msg["tool_calls"] = tool_calls  # type: ignore[assignment]
        messages.append(msg)

        # append tool outputs following the tool calls
        for tool_output in group.tool_outputs:
            messages.append(_to_chat_item(tool_output))

    return messages, None


def _to_chat_item(msg: llm.ChatItem, *, prompt_cache_breakpoints: bool = False) -> dict[str, Any]:
    if msg.type == "message":
        parts = _ordered_parts(
            msg,
            breakpoints=prompt_cache_breakpoints,
            to_media=_to_media_content,
            text_type="text",
        )
        result: dict[str, Any] = {
            "role": msg.role,
            "content": _message_content(parts, text_type="text"),
        }

        extra_content = _filter_extra(msg.extra)
        if extra_content:
            result["extra_content"] = extra_content
        return result

    elif msg.type == "function_call":
        tc: dict[str, Any] = {
            "id": msg.call_id,
            "type": "function",
            "function": {
                "name": msg.name,
                "arguments": msg.arguments,
            },
        }
        extra_content = _filter_extra(msg.extra)
        if extra_content:
            tc["extra_content"] = extra_content
        return {
            "role": "assistant",
            "tool_calls": [tc],
        }

    elif msg.type == "function_call_output":
        return {
            "role": "tool",
            "tool_call_id": msg.call_id,
            "content": msg.output,
        }

    raise ValueError(f"unsupported message type: {msg.type}")


def _ordered_parts(
    msg: llm.ChatMessage,
    *,
    breakpoints: bool,
    to_media: Callable[
        [llm.ImageContent | llm.AudioContent | llm.VideoContent], dict[str, Any] | None
    ],
    text_type: str,
) -> list[dict[str, Any]]:
    """Convert the message content to parts, in content order.

    Text is joined exactly as it was before breakpoints existed, so the text parts
    always concatenate to the string a plain request would send. With ``breakpoints``,
    the part right before each CacheBreakpoint is tagged; a breakpoint with nothing
    new before it (leading, or repeated) is ignored. Media for which ``to_media``
    returns None is dropped without splitting the text around it.
    """
    parts: list[dict[str, Any]] = []
    run = ""
    has_text = False
    for content in msg.content:
        if isinstance(content, (llm.ImageContent, llm.AudioContent, llm.VideoContent)):
            part = to_media(content)
            if part is None:
                continue
            if run:
                parts.append({"type": text_type, "text": run})
                run = ""
            parts.append(part)
            continue
        if isinstance(content, llm.CacheBreakpoint):
            if run:
                parts.append({"type": text_type, "text": run})
                run = ""
            if breakpoints and parts and "prompt_cache_breakpoint" not in parts[-1]:
                parts[-1]["prompt_cache_breakpoint"] = {"mode": "explicit"}
            continue
        # str or Instructions
        text = str(content)
        if has_text:
            run += "\n"
        run += text
        has_text = has_text or bool(text)
    if run:
        parts.append({"type": text_type, "text": run})
    return parts


def _message_content(parts: list[dict[str, Any]], *, text_type: str) -> str | list[dict[str, Any]]:
    if any("prompt_cache_breakpoint" in part for part in parts):
        return parts
    # audio and video keep content order, so text labelling a clip stays next to it
    if any(part["type"] in ("input_audio", "input_video_reference") for part in parts):
        return parts
    # no breakpoint: media first, then all text as one part, as before breakpoints existed
    media = [part for part in parts if part["type"] != text_type]
    text = "".join(part["text"] for part in parts if part["type"] == text_type)
    if not media:
        # certain providers require text-only content in a string vs a list.
        # for max-compatibility, we will combine all text content into a single string.
        return text
    return [*media, {"type": text_type, "text": text}] if text else media


def _to_media_content(
    media: llm.ImageContent | llm.AudioContent | llm.VideoContent,
) -> dict[str, Any] | None:
    # Chat Completions sends images only
    return _to_image_content(media) if isinstance(media, llm.ImageContent) else None


def _to_responses_media_content(
    media: llm.ImageContent | llm.AudioContent | llm.VideoContent,
    *,
    audio_input: bool,
    video_files: Mapping[str, str] | None,
) -> dict[str, Any] | None:
    if isinstance(media, llm.ImageContent):
        return _to_responses_image_content(media)
    if isinstance(media, llm.AudioContent):
        return _to_responses_audio_content(media) if audio_input else None
    if video_files is None or (file_id := video_files.get(media.id)) is None:
        return None
    # a hosted read, matching the server execution of openai.tools.VideoRead
    return {"type": "input_video_reference", "execution": "server", "file_id": file_id}


def _to_responses_audio_content(audio: llm.AudioContent) -> dict[str, Any] | None:
    if not audio.frame:
        return None
    # the history is resent every turn; encode each clip once, and again only if its samples
    # change. A frame over bytes can't change, so its identity is its key (the frame itself:
    # an id() of a freed one can be reused); any other is hashed, since its buffer (even
    # behind a read-only view) can be written in place, along with the format the WAV
    # header carries
    key = tuple(
        frame
        if isinstance(frame.data.obj, bytes)
        else (
            hashlib.blake2b(frame.data, digest_size=16).digest(),
            frame.sample_rate,
            frame.num_channels,
            frame.samples_per_channel,
        )
        for frame in audio.frame
    )
    cached_key, url = audio._cache.get("wav_data_url", (None, None))
    if cached_key != key:
        url = None
        try:
            wav = rtc.combine_audio_frames(audio.frame).to_wav_bytes()
        except ValueError as e:
            # mixed sample rates or channel counts; cached, so the clip warns once, not every turn
            logger.warning(
                "failed to encode AudioContent; dropping it",
                extra={"hint": "give every frame the same sample rate and channel count"},
                exc_info=e,
            )
        else:
            url = f"data:audio/wav;base64,{base64.b64encode(wav).decode('utf-8')}"
        audio._cache["wav_data_url"] = (key, url)
    return {"type": "input_audio", "audio_url": url} if url is not None else None


def _to_image_content(image: llm.ImageContent) -> dict[str, Any]:
    img = llm.utils.serialize_image(image)
    if img.external_url:
        return {
            "type": "image_url",
            "image_url": {
                "url": img.external_url,
                "detail": img.inference_detail,
            },
        }
    assert img.data_bytes is not None
    b64_data = base64.b64encode(img.data_bytes).decode("utf-8")
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:{img.mime_type};base64,{b64_data}",
            "detail": img.inference_detail,
        },
    }


def _to_responses_image_content(image: llm.ImageContent) -> dict[str, Any]:
    img = llm.utils.serialize_image(image)
    if img.external_url:
        return {
            "type": "input_image",
            "image_url": img.external_url,
            "detail": img.inference_detail,
        }
    assert img.data_bytes is not None
    b64_data = base64.b64encode(img.data_bytes).decode("utf-8")
    return {
        "type": "input_image",
        "image_url": f"data:{img.mime_type};base64,{b64_data}",
        "detail": img.inference_detail,
    }


def to_responses_chat_ctx(
    chat_ctx: llm.ChatContext,
    *,
    inject_dummy_user_message: bool = True,
    prompt_cache_breakpoints: bool = False,
    audio_input: bool = False,
    video_files: Mapping[str, str] | None = None,
) -> tuple[list[dict], Literal[None]]:
    """Convert to Responses API input items.

    ``prompt_cache_breakpoints`` behaves as in :func:`to_chat_ctx`, except that
    assistant messages never carry one. ``audio_input`` sends each user
    :class:`llm.AudioContent` as ``input_audio``. ``video_files`` maps a
    :class:`llm.VideoContent` id to the Files API id of its upload; each user video in it
    is sent as ``input_video_reference``. Audio without ``audio_input`` and videos not in
    ``video_files`` are dropped, since a model that can't read them (or a request without
    the ``video_read`` tool) rejects the part. With ``video_files``, the completed video
    calls and results of an assistant answer (``extra["openai"]["video_items"]``) go ahead
    of it.
    """
    if not prompt_cache_breakpoints:
        chat_ctx = merge_dynamic_instructions(chat_ctx)
    item_groups = group_tool_calls(chat_ctx)
    items = []
    # the videos referenced so far; a replayed read needs its reference ahead of it
    referenced: set[str] = set()
    for group in item_groups:
        if not group.message and not group.tool_calls and not group.tool_outputs:
            continue

        if group.message:
            if video_files is not None and group.message.role == "user":
                referenced.update(
                    video_files[c.id]
                    for c in group.message.content
                    if isinstance(c, llm.VideoContent) and c.id in video_files
                )
            if video_files is not None and group.message.role == "assistant":
                # the hosted reads behind this answer; a resent history must carry them
                items.extend(
                    _with_references(
                        llm.chat_context._replay_media(group.message.extra), referenced
                    )
                )
            msg = _to_responses_chat_item(
                group.message,
                prompt_cache_breakpoints=prompt_cache_breakpoints,
                audio_input=audio_input,
                video_files=video_files,
            )
            items.append(msg)

        for tool_call in group.tool_calls:
            call = {
                "call_id": tool_call.call_id,
                "type": "function_call",
                "name": tool_call.name,
                "arguments": tool_call.arguments,
            }
            items.append(call)

        for tool_output in group.tool_outputs:
            items.append(_to_responses_chat_item(tool_output))

    return items, None


def _with_references(video_items: list[dict[str, Any]], referenced: set[str]) -> list[dict]:
    """The replayed video calls whose file is still referenced, with their results.

    A call (and its result) for a file no earlier user message references is dropped:
    the request would be rejected, e.g. after a truncation cut the user turn.
    """
    orphaned = {
        it.get("call_id")
        for it in video_items
        if it.get("file_id") is not None and it["file_id"] not in referenced
    }
    return [it for it in video_items if it.get("call_id") not in orphaned]


def _to_responses_chat_item(
    msg: llm.ChatItem,
    *,
    prompt_cache_breakpoints: bool = False,
    audio_input: bool = False,
    video_files: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    if msg.type == "message":
        # audio and video are input parts, which only a user message takes
        user = msg.role == "user"
        parts = _ordered_parts(
            msg,
            # Responses assistant content is output text, which has no prompt_cache_breakpoint
            breakpoints=prompt_cache_breakpoints and msg.role != "assistant",
            to_media=lambda media: _to_responses_media_content(
                media,
                audio_input=audio_input and user,
                video_files=video_files if user else None,
            ),
            text_type="input_text",
        )
        item: dict[str, Any] = {
            "role": msg.role,
            "content": _message_content(parts, text_type="input_text"),
        }

        # Re-attach the assistant message phase (commentary / final_answer) captured from
        # the Responses API. Dropping it on follow-up requests can degrade performance for
        # models like gpt-5.3-codex.
        if msg.role == "assistant":
            phase = msg.extra.get("openai", {}).get("phase")
            if phase is not None:
                item["phase"] = phase

        return item

    elif msg.type == "function_call_output":
        return {
            "type": "function_call_output",
            "call_id": msg.call_id,
            "output": msg.output,
        }

    raise ValueError(f"unsupported message type: {msg.type}")


def to_fnc_ctx(tool_ctx: llm.ToolContext, *, strict: bool = True) -> list[dict[str, Any]]:
    schemas: list[dict[str, Any]] = []
    for tool in tool_ctx.function_tools.values():
        if isinstance(tool, llm.RawFunctionTool):
            schemas.append(
                {
                    "type": "function",
                    "function": tool.info.raw_schema,
                }
            )

        elif isinstance(tool, llm.FunctionTool):
            schema = (
                llm.utils.build_strict_openai_schema(tool)
                if strict
                else llm.utils.build_legacy_openai_schema(tool)
            )
            schemas.append(schema)

    return schemas


def to_responses_fnc_ctx(
    tool_ctx: llm.ToolContext,
    *,
    strict: bool = True,
    provider_tool_type: type[llm.ProviderTool] | None = None,
) -> list[dict[str, Any]]:
    schemas: list[dict[str, Any]] = []
    for tool in tool_ctx.flatten():
        if isinstance(tool, llm.RawFunctionTool):
            schema = {**tool.info.raw_schema, "type": "function"}
            schemas.append(schema)
        elif isinstance(tool, llm.FunctionTool):
            schema = llm.utils.build_legacy_openai_schema(tool, internally_tagged=True)
            schemas.append(schema)
        elif (
            provider_tool_type is not None
            and isinstance(tool, provider_tool_type)
            and hasattr(tool, "to_dict")
        ):
            schemas.append(tool.to_dict())

    return schemas
