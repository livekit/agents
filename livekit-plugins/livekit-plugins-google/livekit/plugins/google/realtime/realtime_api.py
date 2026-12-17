from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import math
import os
import time
import weakref
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar

from pydantic import Field

import google.auth.credentials
from google.auth._default_async import default_async
from google.genai import Client as GenAIClient, types
from google.genai.live import AsyncSession
from livekit import rtc
from livekit.agents import APIConnectionError, APITimeoutError, LanguageCode, llm, utils
from livekit.agents.llm._provider_format.utils import _DEFAULT_INLINE_INSTRUCTIONS_TEMPLATE
from livekit.agents.metrics import RealtimeModelMetrics
from livekit.agents.metrics.base import Metadata
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import audio as audio_utils, images, is_given, resolve_env_int
from livekit.plugins.google.realtime.api_proto import ClientEvents, LiveAPIModels, Voice

from ..log import logger
from ..utils import create_function_response, create_tools_config, get_tool_results_for_realtime
from ..version import __version__
from ._avatar_stream import (
    AvatarStreamDecoder,
    avatar_frame_time,
    is_speech,
    mark_avatar_frame,
)

if TYPE_CHECKING:
    from livekit.agents.inference._realtime_models import GoogleRealtimeModels

    from .avatar import AvatarSession

INPUT_AUDIO_SAMPLE_RATE = 16000
INPUT_AUDIO_CHANNELS = 1
OUTPUT_AUDIO_SAMPLE_RATE = 24000
OUTPUT_AUDIO_CHANNELS = 1
DEFAULT_IMAGE_ENCODE_OPTIONS = images.EncodeOptions(
    format="JPEG",
    quality=75,
    resize_options=images.ResizeOptions(width=1024, height=1024, strategy="scale_aspect_fit"),
)

lk_google_debug = resolve_env_int("LK_GOOGLE_DEBUG")


class _ChatCtxContent(types.LiveClientContent):
    """Client content built from chat ctx items; the ids let the send task mark them sent."""

    item_ids: set[str] = Field(default_factory=set, exclude=True)


class _ChatCtxToolResponse(types.LiveClientToolResponse):
    """Tool responses built from chat ctx items; the ids let the send task mark them sent."""

    item_ids: set[str] = Field(default_factory=set, exclude=True)
    # the answered calls that were open when this was queued
    call_ids: set[str] = Field(default_factory=set, exclude=True)


def _unless_stale(msg: ClientEvents) -> ClientEvents | None:
    """A reply request no one waits for anymore asks for nothing; the user text it carries is
    still input."""
    if not isinstance(msg, _ReplyRequest) or msg.pending:
        return msg
    if not msg.item_ids or not msg.text:
        return None
    return _ChatCtxContent(
        turns=[types.Content(role="user", parts=[types.Part(text=msg.text)])],
        turn_complete=False,
        item_ids=msg.item_ids,
    )


def _user_text(turns: list[types.Content]) -> str | None:
    """The text of user turns made of text alone, or None."""
    if any(content.role != "user" for content in turns):
        return None
    parts = [part for content in turns for part in content.parts or []]
    if not parts:
        return None
    if any(not part.text or part.inline_data or part.file_data for part in parts):
        return None
    return "\n".join(part.text for part in parts if part.text)


class _ReplyRequest(types.LiveClientRealtimeInput):
    """Gemini Live 1's reply request: realtime text the model answers. `item_ids` are the chat
    items whose text it carries; `reply_fut` is the generate_reply waiting on it."""

    item_ids: set[str] = Field(default_factory=set, exclude=True)
    reply_fut: object = Field(default=None, exclude=True)

    @property
    def pending(self) -> bool:
        return isinstance(self.reply_fut, asyncio.Future) and not self.reply_fut.done()


# stop rejecting tool calls after this many in a row to avoid a loop (tool_choice="none")
MAX_TOOL_CALL_REJECTIONS = 3

# How long the avatar stream may stay quiet in an open turn before a reply that only its
# media can end is ended locally. On Vertex the server ends a turn 0.8 to 0.9 s after its
# last speech, and pauses inside a reply stay under 0.7 s
_AVATAR_QUIET_TIMEOUT = 2.0

# How much continuous speech the avatar stream needs before its media alone opens a reply,
# so a click or a breath in the idle stream does not interrupt the agent
_AVATAR_SPEECH_ONSET = 0.1

# On the Gemini API the Live models are served on v1beta (and v1alpha), not on the v1 that
# google-genai uses when no version is given, where the handshake fails with a bare 404.
# Only a fallback: api_version, http_options or GOOGLE_GENAI_API_VERSION still wins.
DEFAULT_GEMINI_API_VERSION = "v1beta"

# LiveKit Inference serves Gemini's own Live protocol under this path of the inference URL.
INFERENCE_GEMINI_PATH = "/gemini"

# UPDATE_ALL_INSTANCES(GEMINI_LIVE_INFERENCE_ALIASES): the STS catalog aliases in
# livekit/cloud-config. The plugin picks per-model defaults by name, so an alias goes in as
# the model it names.
INFERENCE_MODEL_ALIASES: dict[str, str] = {
    "gemini-live": "gemini-3.8-live",
    "gemini-live-extended-thinking": "gemini-3.8-live-extended-thinking",
}

# Google closes this model's session with 1007 when the setup sets no thinking level.
# LOW is what LiveKit Inference's OpenAI-compatible endpoint sends for it.
MODELS_REQUIRING_THINKING_LEVEL: frozenset[str] = frozenset({"gemini-3.8-live-extended-thinking"})

# Known VertexAI models for the Live API
# See: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/live-api
KNOWN_VERTEXAI_MODELS: frozenset[str] = frozenset(
    {
        "gemini-3.8-live",
        "gemini-live-2.5-flash-native-audio",
    }
)

# Known Gemini API models for the Live API
# See: https://ai.google.dev/gemini-api/docs/models#gemini-2.5-flash-live
KNOWN_GEMINI_API_MODELS: frozenset[str] = frozenset(
    {
        "gemini-3.8-live",
        "gemini-3.8-live-extended-thinking",
        "gemini-4-live",
        "gemini-live-1",
        "gemini-3.1-flash-live-preview",
        "gemini-2.5-flash-native-audio-preview-12-2025",
    }
)


# generate_reply() appends a "." user turn so Gemini sees a completed turn. These models
# answer that placeholder with an empty turn instead, so they must not get it, and take
# reply instructions as a user turn instead.
MODELS_WITHOUT_REPLY_PLACEHOLDER: tuple[str, ...] = ("3.1", "3.8", "gemini-4-live")


def _needs_reply_placeholder(model: str) -> bool:
    return not any(tag in model for tag in MODELS_WITHOUT_REPLY_PLACEHOLDER)


# These models declare tools NON_BLOCKING unless the client says otherwise. Sending nothing
# would leave the server async while we still treat the tools as blocking.
MODELS_DEFAULT_NON_BLOCKING: tuple[str, ...] = ("3.8", "gemini-4-live")


def _default_tool_behavior(model: str) -> NotGivenOr[types.Behavior]:
    if any(tag in model for tag in MODELS_DEFAULT_NON_BLOCKING) or _is_gemini_live_1(model):
        return types.Behavior.NON_BLOCKING
    return NOT_GIVEN


# These models fill free-form object arguments only from parameters_json_schema. The 2.5
# native audio models accept it but ignore the schema, so they keep the simplified one.
MODELS_WITH_PARAMETERS_JSON_SCHEMA: tuple[str, ...] = ("3.1", "3.8")


def _default_use_parameters_json_schema(model: str) -> bool:
    return any(tag in model for tag in MODELS_WITH_PARAMETERS_JSON_SCHEMA)


# These models take a context_update (new instructions and tools mid-session) on both APIs.
MODELS_WITH_CONTEXT_UPDATE: tuple[str, ...] = ("gemini-4-live",)


def _supports_context_update(model: str, use_vertexai: bool) -> bool:
    if any(tag in model for tag in MODELS_WITH_CONTEXT_UPDATE):
        return True
    return bool(use_vertexai and "3.8" in model)


# Gemini Live 1 takes no conversation history (no history_config, no model-role turns in
# client content), and above MINIMAL thinking reasons in the background, speaking again
# after generation_complete.
GEMINI_LIVE_1_MODELS: tuple[str, ...] = ("gemini-live-1",)


def _is_gemini_live_1(model: str) -> bool:
    # exact names, so a later model that shares the prefix keeps the default behavior
    return model.rsplit("/", 1)[-1] in GEMINI_LIVE_1_MODELS


def _supports_history(model: str) -> bool:
    return not _is_gemini_live_1(model)


def _has_retrieval_tool(tools: list[types.Tool]) -> bool:
    """Whether `tools` holds a retrieval tool, which a context_update rejects with INVALID_ARGUMENT."""
    return any(tool.retrieval is not None for tool in tools)


def _warn_model_api_mismatch(model: str, use_vertexai: bool) -> None:
    """Warn when a known model may not be available on the selected API."""
    if use_vertexai and model in KNOWN_GEMINI_API_MODELS and model not in KNOWN_VERTEXAI_MODELS:
        logger.warning(
            "Gemini model may be unavailable on Vertex AI; select a Vertex AI model if the connection fails",
            extra={"model": model},
        )

    if not use_vertexai and model in KNOWN_VERTEXAI_MODELS and model not in KNOWN_GEMINI_API_MODELS:
        logger.warning(
            "Gemini model may be unavailable on the Gemini API; select a Gemini API model if the connection fails",
            extra={"model": model},
        )


def _warn_vertex_scheduling_unsupported() -> None:
    logger.warning(
        "tool_response_scheduling is not supported by Vertex AI and will be ignored; "
        "tool responses use the default scheduling there"
    )


# Above MINIMAL thinking, the Gemini API closes these models' sessions (and Gemini Live 1's)
# with 1007 on any tool response that sets `scheduling`, whatever its value (#8911), and
# rejects BLOCKING tools.
MODELS_WITH_BACKGROUND_REASONING: tuple[str, ...] = ("gemini-4-live",)


def _thinks_above_minimal(
    model: str, use_vertexai: bool, thinking_config: NotGivenOr[types.ThinkingConfig]
) -> bool:
    if use_vertexai or not (
        any(tag in model for tag in MODELS_WITH_BACKGROUND_REASONING) or _is_gemini_live_1(model)
    ):
        return False
    if not is_given(thinking_config) or thinking_config.thinking_level is None:
        return False
    return thinking_config.thinking_level not in (
        types.ThinkingLevel.MINIMAL,
        types.ThinkingLevel.THINKING_LEVEL_UNSPECIFIED,
    )


def _warn_blocking_rejected_by_thinking(model: str) -> None:
    logger.warning(
        f"tool_behavior=BLOCKING will be ignored: '{model}' rejects BLOCKING tools when "
        "thinking_level is above MINIMAL."
    )


def _warn_scheduling_rejected_by_thinking(model: str) -> None:
    logger.warning(
        f"tool_response_scheduling will be ignored: '{model}' rejects scheduling on tool "
        "responses when thinking_level is above MINIMAL."
    )


def _merge_inference_headers(
    headers: dict[str, str], inference_headers: dict[str, str]
) -> dict[str, str]:
    """`headers` with `inference_headers` over them, matching names case-insensitively.

    The websocket handshake refuses two user agents that differ only in case, so a caller's
    is folded into the one lower-case `user-agent` that google-genai adds its label to.
    """
    merged = dict(headers)
    for name, value in inference_headers.items():
        for existing in [k for k in merged if k.lower() == name.lower()]:
            given = merged.pop(existing)
            if name.lower() == "user-agent":
                value = f"{value} {given}"
        merged[name] = value
    return merged


@contextlib.asynccontextmanager
async def _bounded_connect(
    connect: contextlib.AbstractAsyncContextManager[AsyncSession], timeout: float | None
) -> AsyncIterator[AsyncSession]:
    """Enter `connect` within `timeout` seconds; the open session itself has no deadline.

    google-genai's own timeouts end at the websocket upgrade, and it then waits for
    setupComplete with none.
    """
    if timeout is None:
        async with connect as session:
            yield session
        return
    async with contextlib.AsyncExitStack() as stack:
        try:
            session = await asyncio.wait_for(stack.enter_async_context(connect), timeout)
        except asyncio.TimeoutError as e:
            raise APITimeoutError(f"Gemini Live did not complete setup within {timeout} s") from e
        yield session


# close codes after which the same connect can succeed: going away, abnormal closure, a
# server error, a restart, try again later, a bad gateway
_RETRYABLE_CLOSE_CODES = frozenset({1001, 1006, 1011, 1012, 1013, 1014})


def _close_code(error: BaseException) -> int | None:
    """The WebSocket close code: websockets carries it in rcvd, google-genai's APIError in code."""
    if hasattr(error, "rcvd"):  # websockets deprecated ConnectionClosed.code
        code = getattr(error.rcvd, "code", None)
    else:
        code = getattr(error, "code", None)
    return code if isinstance(code, int) else None


def _inference_retryable(error: BaseException) -> bool:
    """Whether a failed connect through LiveKit Inference can succeed on a retry.

    Only transient failures qualify: a timeout, a dropped or refused network connection, a
    retryable close code, or a 5xx. A refusal (close 1008, a 4xx on the upgrade) and a local
    failure such as a bad tool schema fail the same way every time.
    """
    if isinstance(error, (APITimeoutError, asyncio.TimeoutError, OSError)):
        return True
    for exc in (error, error.__cause__, error.__context__):
        if exc is None:
            continue
        code = _close_code(exc)
        if code is not None and (code in _RETRYABLE_CLOSE_CODES or 500 <= code < 600):
            return True
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if isinstance(status, int) and 500 <= status < 600:
            return True
    return False


# reconnect this long before a goAway's deadline, so the new session opens before the cut
_GO_AWAY_MARGIN = 1.0


def _parse_duration(value: str | None) -> float | None:
    """Seconds in a protobuf JSON duration such as "50s" or "0.5s"; None if it is not one."""
    if not value or not value.endswith("s"):
        return None
    try:
        return float(value[:-1])
    except ValueError:
        return None


@dataclass
class _Declaration:
    """What declaring a tool tells the server, whatever the tool behavior."""

    tool: llm.Tool
    full: str
    signature: str
    """The name and parameters, what a call's arguments follow; the description left out"""


def _declaration(tool: llm.Tool, *, use_parameters_json_schema: bool) -> _Declaration:
    config, _ = create_tools_config(
        llm.ToolContext([tool]), use_parameters_json_schema=use_parameters_json_schema
    )
    dumped = [t.model_dump(mode="json", exclude_none=True) for t in config]
    return _Declaration(
        tool=tool,
        full=json.dumps(dumped, sort_keys=True),
        signature=json.dumps(_canonical_refs(_without_descriptions(dumped)), sort_keys=True),
    )


_DEFINITION_KEYS = ("$defs", "definitions")


def _canonical_refs(value: Any, *, names: bool = False) -> Any:
    """Name local schema definitions by the order they are used in, so tools whose nested
    models differ only in name compare equal. ``names`` marks a map whose keys are names
    (``properties``), not keywords."""
    if isinstance(value, list):
        return [_canonical_refs(item) for item in value]
    if not isinstance(value, dict):
        return value
    key = (
        None
        if names
        else next((k for k in _DEFINITION_KEYS if isinstance(value.get(k), dict)), None)
    )
    if key is None:
        return {
            k: _canonical_refs(item, names=not names and k in _SCHEMA_NAME_MAPS)
            for k, item in value.items()
        }
    definitions: dict[str, Any] = value[key]
    prefix = f"#/{key}/"
    order: list[str] = []

    def _collect(node: Any, *, names: bool = False) -> None:
        if isinstance(node, list):
            for item in node:
                _collect(item)
        elif isinstance(node, dict):
            ref = None if names else node.get("$ref")
            if isinstance(ref, str) and ref.startswith(prefix):
                name = ref[len(prefix) :]
                if name in definitions and name not in order:
                    order.append(name)
                    _collect(definitions[name])
            for k, item in sorted(node.items()):
                if names or k not in _DEFINITION_KEYS:
                    _collect(item, names=not names and k in _SCHEMA_NAME_MAPS)

    _collect(value)
    order += sorted(name for name in definitions if name not in order)
    labels = {name: f"def{i}" for i, name in enumerate(order)}

    def _rename(node: Any, *, names: bool = False) -> Any:
        if isinstance(node, list):
            return [_rename(item) for item in node]
        if not isinstance(node, dict):
            return node
        renamed: dict[str, Any] = {}
        for k, item in node.items():
            if (
                not names
                and k == "$ref"
                and isinstance(item, str)
                and item[len(prefix) :] in labels
            ):
                renamed[k] = prefix + labels[item[len(prefix) :]]
            else:
                renamed[k] = _rename(item, names=not names and k in _SCHEMA_NAME_MAPS)
        return renamed

    result = {
        k: _rename(item, names=k in _SCHEMA_NAME_MAPS) for k, item in value.items() if k != key
    }
    result[key] = {labels[name]: _rename(schema) for name, schema in definitions.items()}
    return result


# schema keys whose value maps names to schemas, so its keys are names, not keywords
_SCHEMA_NAME_MAPS = frozenset({"properties", "$defs", "definitions", "defs"})


def _without_descriptions(value: Any, *, names: bool = False) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_descriptions(item, names=not names and key in _SCHEMA_NAME_MAPS)
            for key, item in value.items()
            if names or key not in ("description", "title")
        }
    if isinstance(value, list):
        return [_without_descriptions(item) for item in value]
    return value


def _warn_applies_to_new_session(model: str, what: str) -> None:
    logger.warning(
        f"model '{model}' can't change {what} mid-session; the change applies from the next new "
        "session (a resumed one keeps the old ones)"
    )


def _get_1008_error_hint(error_message: str) -> str | None:
    """
    Generate a hint for WebSocket 1008 policy violation errors.

    This provides a generic hint when the connection fails with a 1008 error,
    which often indicates the model name doesn't match the API being used.

    Args:
        error_message: The error message from the WebSocket exception

    Returns:
        A helpful hint string, or None if not a 1008 error
    """
    if "1008" not in error_message and "policy violation" not in error_message.lower():
        return None

    return (
        "\n\nHint: A 1008 policy violation error often indicates that the model name "
        "doesn't match the API being used. VertexAI models typically start with "
        "'gemini-live-', while Gemini API models start with 'gemini-2.' or similar. "
        "Please verify your model name matches your API configuration."
    )


@dataclass
class InputTranscription:
    item_id: str
    transcript: str


@dataclass
class _RealtimeOptions:
    model: LiveAPIModels | str
    api_key: str | None
    voice: Voice | str
    language: NotGivenOr[LanguageCode]
    response_modalities: list[types.Modality]
    vertexai: bool
    project: str | None
    location: str | None
    candidate_count: int
    temperature: NotGivenOr[float]
    max_output_tokens: NotGivenOr[int]
    top_p: NotGivenOr[float]
    top_k: NotGivenOr[int]
    presence_penalty: NotGivenOr[float]
    frequency_penalty: NotGivenOr[float]
    instructions: NotGivenOr[str]
    input_audio_transcription: types.AudioTranscriptionConfig | None
    output_audio_transcription: types.AudioTranscriptionConfig | None
    image_encode_options: NotGivenOr[images.EncodeOptions]
    conn_options: APIConnectOptions
    http_options: NotGivenOr[types.HttpOptions]
    media_resolution: NotGivenOr[types.MediaResolution] = NOT_GIVEN
    enable_affective_dialog: NotGivenOr[bool] = NOT_GIVEN
    proactivity: NotGivenOr[bool] = NOT_GIVEN
    realtime_input_config: NotGivenOr[types.RealtimeInputConfig] = NOT_GIVEN
    context_window_compression: NotGivenOr[types.ContextWindowCompressionConfig] = NOT_GIVEN
    api_version: NotGivenOr[str] = NOT_GIVEN
    tool_behavior: NotGivenOr[types.Behavior] = NOT_GIVEN
    tool_response_scheduling: NotGivenOr[types.FunctionResponseScheduling] = NOT_GIVEN
    use_parameters_json_schema: bool = False
    tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN
    thinking_config: NotGivenOr[types.ThinkingConfig] = NOT_GIVEN
    session_resumption: NotGivenOr[types.SessionResumptionConfig] = NOT_GIVEN
    labels: NotGivenOr[dict[str, str]] = NOT_GIVEN
    avatar_config: NotGivenOr[types.AvatarConfig] = NOT_GIVEN
    credentials: google.auth.credentials.Credentials | None = None
    inference_model: str | None = None
    """The LiveKit Inference model id, set when the session goes through LiveKit Inference."""
    inference_headers: Callable[[], dict[str, str]] | None = None
    """Builds the LiveKit Inference headers, a fresh access token included, for each connect."""


@dataclass
class _ResponseGeneration:
    message_ch: utils.aio.Chan[llm.MessageGeneration]
    function_ch: utils.aio.Chan[llm.FunctionCall]

    input_id: str
    response_id: str
    text_ch: utils.aio.Chan[str]
    audio_ch: utils.aio.Chan[rtc.AudioFrame]

    input_transcription: str = ""
    output_text: str = ""

    _created_timestamp: float = field(default_factory=time.time)
    """The timestamp when the generation is created"""
    _completed_timestamp: float | None = None
    """The timestamp when the generation is completed"""
    _done: bool = False
    """Whether the generation is done (set when the turn is complete)"""
    _extra_content_warned: bool = False
    """Whether we've warned about audio/text arriving after generation completed"""
    message_id: str = ""
    """The message being streamed; a continued turn streams more than one"""
    _segments: list[tuple[str, str]] = field(default_factory=list)
    """Messages finished earlier in the turn, as (message_id, text)"""
    _interrupted: bool = False
    """Whether the server reported a barge-in during this generation"""
    _stopped_locally: bool = False
    """Whether interrupt() stopped this generation's playout"""
    _consumed: bool = False
    """Whether core started reading the generation's output, so an interrupt() may be for it"""

    def messages(self) -> list[tuple[str, str]]:
        """The turn's messages so far, as (message_id, text)."""
        return [*self._segments, (self.message_id, self.output_text)]

    def push_text(self, text: str) -> None:
        if self.text_ch.closed:
            # generation_complete already finalized the output; a turn should not emit
            # more text, so drop it (see _handle_server_content)
            if not self._extra_content_warned:
                self._extra_content_warned = True
                logger.warning("Gemini sent text after generation completed; dropping it")
            return

        if self.output_text:
            self.output_text += text
        else:
            self.output_text = text

        self.text_ch.send_nowait(text)


_T = TypeVar("_T")


class _MarksConsumed(Generic[_T]):
    """A message stream that marks its generation consumed once core starts reading it."""

    def __init__(self, gen: _ResponseGeneration, ch: utils.aio.Chan[_T]) -> None:
        self._gen = gen
        self._ch = ch

    def __aiter__(self) -> AsyncIterator[_T]:
        self._gen._consumed = True
        return self._ch.__aiter__()


class RealtimeModel(llm.RealtimeModel):
    def __init__(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[LiveAPIModels | str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        voice: Voice | str = "Puck",
        language: NotGivenOr[str] = NOT_GIVEN,
        modalities: NotGivenOr[list[types.Modality]] = NOT_GIVEN,
        vertexai: NotGivenOr[bool] = NOT_GIVEN,
        project: NotGivenOr[str] = NOT_GIVEN,
        location: NotGivenOr[str] = NOT_GIVEN,
        candidate_count: int = 1,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        max_output_tokens: NotGivenOr[int] = NOT_GIVEN,
        top_p: NotGivenOr[float] = NOT_GIVEN,
        top_k: NotGivenOr[int] = NOT_GIVEN,
        presence_penalty: NotGivenOr[float] = NOT_GIVEN,
        frequency_penalty: NotGivenOr[float] = NOT_GIVEN,
        input_audio_transcription: NotGivenOr[types.AudioTranscriptionConfig | None] = NOT_GIVEN,
        output_audio_transcription: NotGivenOr[types.AudioTranscriptionConfig | None] = NOT_GIVEN,
        image_encode_options: NotGivenOr[images.EncodeOptions] = NOT_GIVEN,
        enable_affective_dialog: NotGivenOr[bool] = NOT_GIVEN,
        proactivity: NotGivenOr[bool] = NOT_GIVEN,
        realtime_input_config: NotGivenOr[types.RealtimeInputConfig] = NOT_GIVEN,
        context_window_compression: NotGivenOr[types.ContextWindowCompressionConfig] = NOT_GIVEN,
        tool_behavior: NotGivenOr[types.Behavior] = NOT_GIVEN,
        tool_response_scheduling: NotGivenOr[types.FunctionResponseScheduling] = NOT_GIVEN,
        use_parameters_json_schema: NotGivenOr[bool] = NOT_GIVEN,
        session_resumption: NotGivenOr[types.SessionResumptionConfig] = NOT_GIVEN,
        api_version: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        http_options: NotGivenOr[types.HttpOptions] = NOT_GIVEN,
        media_resolution: NotGivenOr[types.MediaResolution] = NOT_GIVEN,
        thinking_config: NotGivenOr[types.ThinkingConfig] = NOT_GIVEN,
        labels: NotGivenOr[dict[str, str]] = NOT_GIVEN,
        avatar_config: NotGivenOr[types.AvatarConfig] = NOT_GIVEN,
        credentials: google.auth.credentials.Credentials | None = None,
    ) -> None:
        """
        Initializes a RealtimeModel instance for interacting with Google's Realtime API.

        Environment Requirements:
        - For VertexAI: Set the `GOOGLE_APPLICATION_CREDENTIALS` environment variable to the path of the service account key file or use any of the other Google Cloud auth methods.
        The Google Cloud project and location can be set via `project` and `location` arguments or the environment variables
        `GOOGLE_CLOUD_PROJECT` and `GOOGLE_CLOUD_LOCATION`. By default, the project is inferred from the service account key file,
        and the location defaults to "us-central1".
        - For Google Gemini API: Set the `api_key` argument or the `GOOGLE_API_KEY` environment variable.

        Args:
            instructions (str, optional): Initial system instructions for the model. Defaults to "".
            api_key (str, optional): Google Gemini API key. If None, will attempt to read from the environment variable GOOGLE_API_KEY.
            modalities (list[Modality], optional): Modalities to use, such as ["TEXT", "AUDIO"]. Defaults to ["AUDIO"].
            model (str, optional): The name of the model to use. Defaults to "gemini-2.5-flash-native-audio-preview-12-2025" or "gemini-live-2.5-flash-native-audio" (vertexai).
            voice (api_proto.Voice, optional): Voice setting for audio outputs. Defaults to "Puck".
            language (str, optional): The language(BCP-47 Code) to use for the API. supported languages - https://ai.google.dev/gemini-api/docs/live#supported-languages
            temperature (float, optional): Sampling temperature for response generation. Defaults to 0.8.
            vertexai (bool, optional): Whether to use VertexAI for the API. Defaults to False.
                project (str, optional): The project id to use for the API. Defaults to None. (for vertexai)
                location (str, optional): The location to use for the API. Defaults to None. (for vertexai)
            candidate_count (int, optional): The number of candidate responses to generate. Defaults to 1.
            top_p (float, optional): The top-p value for response generation
            top_k (int, optional): The top-k value for response generation
            presence_penalty (float, optional): The presence penalty for response generation
            frequency_penalty (float, optional): The frequency penalty for response generation
            input_audio_transcription (AudioTranscriptionConfig | None, optional): The configuration for input audio transcription. Defaults to None.)
            output_audio_transcription (AudioTranscriptionConfig | None, optional): The configuration for output audio transcription. Defaults to AudioTranscriptionConfig().
            image_encode_options (images.EncodeOptions, optional): The configuration for image encoding. Defaults to DEFAULT_ENCODE_OPTIONS.
            media_resolution (MediaResolution, optional): The media resolution for the session. Defaults to None.
            enable_affective_dialog (bool, optional): Whether to enable affective dialog. Defaults to False.
            proactivity (bool, optional): Whether to enable proactive audio. Defaults to False.
            realtime_input_config (RealtimeInputConfig, optional): The configuration for realtime input. Defaults to None.
            context_window_compression (ContextWindowCompressionConfig, optional): The configuration for context window compression. Defaults to None.
            tool_behavior (Behavior, optional): The behavior for tool call. Defaults to NON_BLOCKING on models that declare it by default (Gemini 3.8 Live, Gemini 4 Live, Gemini Live 1), and to the server default (BLOCKING) elsewhere. gemini-4-live and gemini-live-1 reject BLOCKING when thinking_level is above MINIMAL.
            tool_response_scheduling (FunctionResponseScheduling, optional): The scheduling for tool response. Default scheduling is WHEN_IDLE.
            use_parameters_json_schema (bool, optional): Whether to declare function tools with `parameters_json_schema` instead of the simplified Gemini schema in `parameters`. The JSON schema keeps keywords the simplified one drops, such as `additionalProperties` on free-form object arguments. Defaults to True on Gemini 3.1 Flash Live and Gemini 3.8 Live, and to False elsewhere.
            session_resumption (SessionResumptionConfig, optional): The configuration for session resumption. Defaults to None.
            thinking_config (ThinkingConfig, optional): Native audio thinking configuration.
                thinking_level is not supported by gemini-3.8-live on the Gemini API.
                On gemini-4-live and gemini-live-1 above MINIMAL, tool responses carry no
                scheduling, so a result that wants no reply still gets a spoken answer.
                gemini-live-1 does not support thinking_budget.
            labels (dict[str, str], optional): Custom labels to attach to the Vertex AI request. Defaults to None.
            avatar_config (AvatarConfig, optional): Live Avatar configuration (Gemini 3.8 Live on
                VertexAI). The model renders a talking-head video along with its speech, and
                modalities default to ["VIDEO"]. Publish it with `AvatarSession`.
            conn_options (APIConnectOptions, optional): The configuration for the API connection. Defaults to DEFAULT_API_CONNECT_OPTIONS.

        Raises:
            ValueError: If the API key or VertexAI project is missing, thinking_level is unsupported, thinking_budget is set on gemini-live-1, tool_behavior is BLOCKING on gemini-4-live or gemini-live-1 above MINIMAL thinking, or avatar_config and the VIDEO modality are not set together.
        """  # noqa: E501
        if not is_given(input_audio_transcription):
            input_audio_transcription = types.AudioTranscriptionConfig()
        if not is_given(output_audio_transcription):
            output_audio_transcription = types.AudioTranscriptionConfig()

        server_turn_detection = True
        if (
            is_given(realtime_input_config)
            and realtime_input_config.automatic_activity_detection
            and realtime_input_config.automatic_activity_detection.disabled
        ):
            server_turn_detection = False
        if not is_given(modalities):
            modalities = (
                [types.Modality.VIDEO] if is_given(avatar_config) else [types.Modality.AUDIO]
            )
        if is_given(avatar_config) and types.Modality.VIDEO not in modalities:
            raise ValueError("avatar_config requires the VIDEO modality")
        if types.Modality.VIDEO in modalities and not is_given(avatar_config):
            raise ValueError("the VIDEO modality requires avatar_config")
        use_vertexai = (
            vertexai
            if is_given(vertexai)
            else os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "0").lower() in ["true", "1"]
        )
        if use_vertexai and is_given(tool_response_scheduling):
            _warn_vertex_scheduling_unsupported()
        if not is_given(model):
            model = (
                "gemini-live-2.5-flash-native-audio"
                if use_vertexai
                else "gemini-2.5-flash-native-audio-preview-12-2025"
            )

        super().__init__(
            capabilities=llm.RealtimeCapabilities(
                message_truncation=False,
                turn_detection=server_turn_detection,
                user_transcription=input_audio_transcription is not None,
                auto_tool_reply_generation=True,
                audio_output=types.Modality.AUDIO in modalities
                or types.Modality.VIDEO in modalities,
                manual_function_calls=False,
                mutable_chat_context=_supports_history(model),
                # on the Gemini API, new instructions go out as a model-role turn
                mutable_instructions=use_vertexai or _supports_history(model),
                mutable_tools=_supports_context_update(model, use_vertexai),
                per_response_tool_choice=False,
            )
        )

        gemini_api_key = api_key if is_given(api_key) else os.environ.get("GOOGLE_API_KEY")
        gcp_project = project if is_given(project) else os.environ.get("GOOGLE_CLOUD_PROJECT")
        gcp_location: str | None = (
            location
            if is_given(location)
            else os.environ.get("GOOGLE_CLOUD_LOCATION") or "us-central1"
        )

        if use_vertexai:
            if not gcp_project:
                _, gcp_project = default_async(  # type: ignore
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
            if not gcp_project or not gcp_location:
                raise ValueError(
                    "Project is required for VertexAI via project kwarg or GOOGLE_CLOUD_PROJECT environment variable"  # noqa: E501
                )
            gemini_api_key = None  # VertexAI does not require an API key
        else:
            gcp_project = None
            gcp_location = None
            if credentials is not None:
                logger.warning(
                    "'credentials' is only applicable to VertexAI and will be ignored for the Gemini API"
                )
                credentials = None
            if not gemini_api_key:
                raise ValueError(
                    "API key is required for Google API either via api_key or GOOGLE_API_KEY environment variable"  # noqa: E501
                )

        _warn_model_api_mismatch(model, use_vertexai)

        if (
            not use_vertexai
            and model.removeprefix("models/") == "gemini-3.8-live"
            and is_given(thinking_config)
            and thinking_config.thinking_level is not None
        ):
            raise ValueError(
                f"Model '{model}' does not support thinking_level on the Gemini API. "
                "Omit thinking_level or use 'gemini-3.8-live-extended-thinking'."
            )

        if (
            _is_gemini_live_1(model)
            and is_given(thinking_config)
            and thinking_config.thinking_budget is not None
        ):
            # the server closes the session with 1007 on connect
            raise ValueError(
                f"Model '{model}' does not support thinking_budget. Use thinking_level instead."
            )

        if _thinks_above_minimal(model, use_vertexai, thinking_config):
            if tool_behavior == types.Behavior.BLOCKING:
                raise ValueError(
                    f"Model '{model}' does not support tool_behavior=BLOCKING when thinking_level "
                    "is above MINIMAL. Use NON_BLOCKING or lower thinking_level to MINIMAL."
                )
            if is_given(tool_response_scheduling):
                _warn_scheduling_rejected_by_thinking(model)

        if _is_gemini_live_1(model):
            dropped_options = [
                name
                for name, value in (
                    ("enable_affective_dialog", enable_affective_dialog),
                    ("proactivity", proactivity),
                )
                if is_given(value)
            ]
            if dropped_options:
                logger.warning(
                    f"Model '{model}' does not support {', '.join(dropped_options)}; ignoring"
                )
                enable_affective_dialog = NOT_GIVEN
                proactivity = NOT_GIVEN

        self._opts = _RealtimeOptions(
            model=model,
            api_key=gemini_api_key,
            voice=voice,
            response_modalities=modalities,
            vertexai=use_vertexai,
            project=gcp_project,
            location=gcp_location,
            candidate_count=candidate_count,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            instructions=instructions,
            input_audio_transcription=input_audio_transcription,
            output_audio_transcription=output_audio_transcription,
            language=LanguageCode(language) if isinstance(language, str) else language,
            image_encode_options=image_encode_options,
            enable_affective_dialog=enable_affective_dialog,
            proactivity=proactivity,
            realtime_input_config=realtime_input_config,
            context_window_compression=context_window_compression,
            api_version=api_version,
            tool_behavior=tool_behavior
            if is_given(tool_behavior)
            else _default_tool_behavior(model),
            tool_response_scheduling=tool_response_scheduling,
            use_parameters_json_schema=use_parameters_json_schema
            if is_given(use_parameters_json_schema)
            else _default_use_parameters_json_schema(model),
            conn_options=conn_options,
            http_options=http_options,
            media_resolution=media_resolution,
            thinking_config=thinking_config,
            session_resumption=session_resumption,
            labels=labels,
            avatar_config=avatar_config,
            credentials=credentials,
        )

        self._sessions = weakref.WeakSet[RealtimeSession]()
        self._resumption_handle_taken = False
        self._avatar_session: AvatarSession | None = None

    @property
    def model(self) -> str:
        return self._opts.inference_model or self._opts.model

    @property
    def provider(self) -> str:
        if self._opts.inference_headers is not None:
            return "livekit"
        if self._opts.vertexai:
            return "Vertex AI"
        else:
            return "Gemini"

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        # Gemini drives manual turns via activity_start/activity_end, not commit_audio/clear_audio,
        # so the pipeline can't gatekeep turns yet; keep can_disable_turn_detection=False for now
        sess = RealtimeSession(self)
        self._sessions.add(sess)
        if self._avatar_session:
            self._avatar_session._on_model_session_opened()
        return sess

    def update_options(
        self,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        tool_behavior: NotGivenOr[types.Behavior] = NOT_GIVEN,
        tool_response_scheduling: NotGivenOr[types.FunctionResponseScheduling] = NOT_GIVEN,
    ) -> None:
        """
        Update the options for the RealtimeModel.

        Args:
            voice (str, optional): The voice to use for the session.
            temperature (float, optional): The temperature to use for the session.
            tools (list[LLMTool], optional): The tools to use for the session.
        """
        if is_given(voice):
            self._opts.voice = voice

        if is_given(temperature):
            self._opts.temperature = temperature

        if is_given(tool_behavior):
            if tool_behavior == types.Behavior.BLOCKING and _thinks_above_minimal(
                self._opts.model, self._opts.vertexai, self._opts.thinking_config
            ):
                _warn_blocking_rejected_by_thinking(self._opts.model)
            else:
                self._opts.tool_behavior = tool_behavior

        if is_given(tool_response_scheduling):
            self._opts.tool_response_scheduling = tool_response_scheduling

        for sess in self._sessions:
            sess.update_options(
                voice=self._opts.voice,
                temperature=self._opts.temperature,
                tool_behavior=self._opts.tool_behavior,
                tool_response_scheduling=self._opts.tool_response_scheduling,
            )

    async def aclose(self) -> None:
        pass


class GeminiRealtime(RealtimeModel):
    """Gemini Live through LiveKit Inference, on Gemini's own Live protocol.

    LiveKit Inference relays the session to Google, so it needs LiveKit credentials and no
    Google API key. This is ``livekit.agents.inference.GeminiRealtime``, and
    ``llm="google/<model>"`` resolves to it when this plugin is installed.
    """

    def __init__(
        self,
        model: GoogleRealtimeModels | str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Args:
            model (str): The LiveKit Inference model id, for example ``google/gemini-4-live``.
            base_url (str, optional): The LiveKit Inference URL, which must be https. Defaults
                to ``LIVEKIT_INFERENCE_URL``, or LiveKit Cloud.
            api_key (str, optional): The LiveKit API key. Defaults to ``LIVEKIT_API_KEY``.
            api_secret (str, optional): The LiveKit API secret. Defaults to
                ``LIVEKIT_API_SECRET``.
            **kwargs: Any other :class:`RealtimeModel` argument except ``vertexai``,
                ``project``, ``location`` and ``credentials``.
        """
        # lazily, so the rest of the plugin still imports against an older livekit-agents
        from livekit.agents.inference._utils import (
            create_access_token,
            get_default_inference_url,
            get_inference_headers,
            resolve_credentials,
        )

        if not model.startswith("google/"):
            raise ValueError(f"GeminiRealtime runs google/ models, got {model!r}")
        for name in ("vertexai", "project", "location", "credentials"):
            if kwargs.get(name) not in (None, NOT_GIVEN, False):
                raise ValueError(f"'{name}' does not apply to LiveKit Inference")
            kwargs.pop(name, None)

        model_id = model.removeprefix("google/")
        model_id = INFERENCE_MODEL_ALIASES.get(model_id, model_id)
        thinking_config = kwargs.get("thinking_config", NOT_GIVEN)
        # Gemini refuses a config that sets both thinking_budget and thinking_level
        if model_id in MODELS_REQUIRING_THINKING_LEVEL and (
            not is_given(thinking_config)
            or (thinking_config.thinking_level is None and thinking_config.thinking_budget is None)
        ):
            kwargs["thinking_config"] = (
                thinking_config.model_copy(update={"thinking_level": types.ThinkingLevel.LOW})
                if is_given(thinking_config)
                else types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
            )

        inference_url = (base_url or get_default_inference_url()).rstrip("/")
        if not inference_url.startswith("https://"):
            # google-genai dials wss:// whatever the scheme, which a plain-HTTP server refuses
            raise ValueError(
                f"Gemini Live through LiveKit Inference needs an https:// URL, got {inference_url}"
            )

        lk_api_key, lk_api_secret = resolve_credentials(api_key, api_secret)
        http_options = kwargs.pop("http_options", NOT_GIVEN)
        http_options = http_options.model_copy() if is_given(http_options) else types.HttpOptions()
        http_options.base_url = inference_url + INFERENCE_GEMINI_PATH
        if not http_options.api_version and not kwargs.get("api_version"):
            # LiveKit Inference serves v1beta and v1alpha only: GOOGLE_GENAI_API_VERSION, read
            # when no version is set, must not move it. Affective dialog still takes v1alpha
            http_options.api_version = DEFAULT_GEMINI_API_VERSION
        if http_options.timeout is None:
            conn_options = kwargs.get("conn_options", DEFAULT_API_CONNECT_OPTIONS)
            http_options.timeout = int(conn_options.timeout * 1000)

        def inference_headers() -> dict[str, str]:
            headers = get_inference_headers()
            headers["Authorization"] = f"Bearer {create_access_token(lk_api_key, lk_api_secret)}"
            # google-genai adds its own lower-case user-agent, and a second User-Agent fails
            # the handshake; given under its key, ours is kept and genai's label prepended
            if user_agent := headers.pop("User-Agent", None):
                headers["user-agent"] = user_agent
            return headers

        super().__init__(
            model=model_id,
            # google-genai opens no Gemini API socket without a key; LiveKit Inference
            # authenticates the bearer token and ignores this one
            api_key="livekit-inference",
            vertexai=False,
            http_options=http_options,
            **kwargs,
        )
        self._opts.inference_model = model
        self._opts.inference_headers = inference_headers


class RealtimeSession(llm.RealtimeSession):
    # set in __init__; the default keeps a session built without it on the default path
    _live1 = False

    def __init__(self, realtime_model: RealtimeModel) -> None:
        super().__init__(realtime_model)
        self._gemini_model = realtime_model
        # a copy, so the session can tell which model-level updates need a new connection
        self._opts = replace(realtime_model._opts)
        self._tools = llm.ToolContext.empty()
        self._chat_ctx = llm.ChatContext.empty()
        self._msg_ch = utils.aio.Chan[ClientEvents]()
        self._input_resampler: rtc.AudioResampler | None = None

        # 50ms chunks
        self._bstream = audio_utils.AudioByteStream(
            INPUT_AUDIO_SAMPLE_RATE,
            INPUT_AUDIO_CHANNELS,
            samples_per_channel=INPUT_AUDIO_SAMPLE_RATE // 20,
        )

        self._client = self._new_client()
        self._connect_attempted = False
        self._reconnect_when_quiet = False
        self._go_away_timer: asyncio.TimerHandle | None = None

        self._main_atask = asyncio.create_task(self._main_task(), name="gemini-realtime-session")

        self._current_generation: _ResponseGeneration | None = None
        self._active_session: AsyncSession | None = None
        self._avatar_decoder: AvatarStreamDecoder | None = None
        self._avatar_speaking_gen: _ResponseGeneration | None = None
        self._avatar_interrupted_gen: _ResponseGeneration | None = None
        # the generation opened by avatar speech alone, for replies made only of media
        self._avatar_media_gen: _ResponseGeneration | None = None
        # a server turn is open from its first avatar speech until every frame received
        # before its turn_complete was dispatched; speech in an open turn
        # belongs to that turn, even after its generation ended or was interrupted locally
        self._avatar_turn_open = False
        # where the last closed turn ends in the avatar stream, in seconds: the codec can
        # still emit that turn's last samples after the turn closed, and they start before
        self._avatar_turn_end = -math.inf
        # the generation the open turn's speech belongs to, and the one whose turn the server
        # ended while frames received before that end are still decoding
        self._avatar_turn_gen: _ResponseGeneration | None = None
        self._avatar_closing_gen: _ResponseGeneration | None = None
        # the generation that called a tool, whose sentence is still being delivered: the
        # server ends its turn after that sentence, and answers the results in a new turn
        self._avatar_tool_gen: _ResponseGeneration | None = None
        # quiet decoded since the open turn's last speech, in seconds
        self._avatar_quiet = 0.0
        # speech decoded outside a turn that has not yet lasted long enough to open a reply
        self._avatar_onset: list[rtc.AudioFrame] = []
        # the tool generation whose turn the server ended with generation_complete alone;
        # its turn stays open until turn_complete, which may never come
        self._avatar_ended_tool_gen: _ResponseGeneration | None = None
        # a new generation interrupts the playout before it, from inside its own opening
        self._opening_generation = False
        # indicates if the underlying session should end
        self._session_should_close = asyncio.Event()
        self._response_created_futures: dict[str, asyncio.Future[llm.GenerationCreatedEvent]] = {}
        self._pending_generation_fut: asyncio.Future[llm.GenerationCreatedEvent] | None = None
        # number of tool calls rejected in the current tool_choice="none" turn; non-zero also
        # means we're draining that turn's trailing events (which have no generation to attach
        # to). reset when the next generation starts.
        self._rejected_tool_calls = 0
        # call ids we made up for tool calls the server sent without one; their responses must
        # not carry an id, since the server never issued it. kept for the session's lifetime: a
        # resumption can replay a response long after it was first queued
        self._synthetic_call_ids: set[str] = set()
        # server-issued calls whose response has not been sent yet
        self._open_call_ids: set[str] = set()
        # a config change happened, so the next connect must not resume the old session
        self._fresh_session_needed = False
        # a context_update changed the instructions/tools of this session. a resumed
        # session keeps the ones it was created with, so they are sent again on resume
        self._context_updated = False
        # 3.x takes tool calls and results as initial history; 2.5 closes with 1007 on them
        # and Vertex is unverified
        self._live1 = _is_gemini_live_1(self._opts.model)
        self._replay_tool_history = (
            not self._opts.vertexai and "2.5" not in self._opts.model and not self._live1
        )

        self._session_id: str | None = None
        self._session_resumption_handle: str | None = (
            self._opts.session_resumption.handle
            if is_given(self._opts.session_resumption)
            else None
        )
        if self._live1 and self._session_resumption_handle is not None:
            # the model's handle resumes its first session only; a handoff starts a new one
            if realtime_model._resumption_handle_taken:
                self._session_resumption_handle = None
            realtime_model._resumption_handle_taken = True
        # chat ctx the handle stands for; None until the first handle arrives
        self._resumption_chat_ctx: llm.ChatContext | None = None
        # chat ctx received while no session is active, synced on the next connect
        self._pending_chat_ctx: llm.ChatContext | None = None
        # ids of chat ctx items queued but not yet sent, so a handle does not claim them
        self._unsent_item_ids: set[str] = set()
        # Gemini Live 1 only, which takes no history: its queue carries over a reconnect, so
        # what a new socket must still receive is tracked by item id
        # - queued: chat ctx items whose event waits in the queue
        # - live input: user messages the server hasn't received, sent on a fresh connect
        self._queued_item_ids: set[str] = set()
        self._live_input_ids: set[str] = set()
        # the first chat ctx is the (dropped) initial history; later user messages are input
        self._history_seeded = False
        self._history_drop_warned = False
        self._model_turns_drop_warned = False
        self._tools_warned = False
        self._has_connected = False
        # chat ctx items and reply requests sent since the last resumption handle, which a
        # resume sends again
        self._sent_since_handle: set[str] = set()
        self._replies_since_handle: list[_ReplyRequest] = []
        # the tools declared to the server, and the ones allowed now (`_tools`), by id
        self._server_tools: dict[str, _Declaration] = {}
        self._allowed_tools: dict[str, _Declaration] = {}
        self._tools_warned_for: set[tuple[str, str]] = set()

        # events taken off a closed socket's queue that the next socket sends first
        self._carried: list[ClientEvents] = []

        self._in_user_activity = False
        self._session_lock = asyncio.Lock()
        self._num_retries = 0
        # error recorded by the recv/send tasks so _main_task can bound retries
        # and surface it through the "error" event
        self._session_error: Exception | None = None

    async def _close_active_session(self) -> None:
        async with self._session_lock:
            if self._active_session:
                try:
                    await self._active_session.close()
                except Exception as e:
                    logger.warning("error closing Gemini session", exc_info=e)
                finally:
                    self._active_session = None

    def _mark_restart_needed(
        self, on_error: bool = False, *, keep_resumption: bool = False
    ) -> None:
        if not self._session_should_close.is_set():
            self._session_should_close.set()
            # reset the msg_ch, do not send messages from previous session
            if self._live1:
                unsent, self._carried = self._carried, []
                while not self._msg_ch.empty():
                    unsent.append(self._msg_ch.recv_nowait())
                for msg in unsent:
                    self._settle_unsent(msg)
            elif not on_error:
                while not self._msg_ch.empty():
                    msg = self._msg_ch.recv_nowait()
                    if isinstance(msg, types.LiveClientContent) and msg.turn_complete is True:
                        logger.warning(
                            "discarding client content for turn completion, may cause generate_reply timeout",
                            extra={"lk.pii.content": str(msg)},
                        )

            self._msg_ch = utils.aio.Chan[ClientEvents]()

        if not on_error and not keep_resumption:
            # a resumed session keeps its old instructions and tools
            self._fresh_session_needed = True

    def _settle_unsent(self, msg: ClientEvents) -> None:
        """An event the server may not have received: the next socket gets its chat items as
        new input and its reply request as is."""
        if isinstance(msg, _ChatCtxContent | _ChatCtxToolResponse | _ReplyRequest):
            self._queued_item_ids -= msg.item_ids
        if isinstance(msg, _ReplyRequest) and msg.pending:
            self._carried.append(msg)
            self._queued_item_ids |= msg.item_ids
        elif isinstance(msg, _ChatCtxContent | _ReplyRequest):
            self._live_input_ids |= msg.item_ids
        elif isinstance(msg, types.LiveClientToolResponse) and not isinstance(
            msg, _ChatCtxToolResponse
        ):
            logger.warning(
                "dropping a tool response the Gemini session never received",
                extra={"function_call_ids": [r.id for r in msg.function_responses or []]},
            )

    def update_options(
        self,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN,
        tool_behavior: NotGivenOr[types.Behavior] = NOT_GIVEN,
        tool_response_scheduling: NotGivenOr[types.FunctionResponseScheduling] = NOT_GIVEN,
    ) -> None:
        should_restart = False
        if is_given(voice) and self._opts.voice != voice:
            self._opts.voice = voice
            should_restart = True

        if is_given(temperature) and self._opts.temperature != temperature:
            self._opts.temperature = temperature if is_given(temperature) else NOT_GIVEN
            should_restart = True

        if is_given(tool_behavior) and self._opts.tool_behavior != tool_behavior:
            if tool_behavior == types.Behavior.BLOCKING and self._above_minimal_thinking():
                _warn_blocking_rejected_by_thinking(self._opts.model)
            else:
                self._opts.tool_behavior = tool_behavior
                should_restart = True

        if (
            is_given(tool_response_scheduling)
            and self._opts.tool_response_scheduling != tool_response_scheduling
        ):
            self._opts.tool_response_scheduling = tool_response_scheduling
            if self._opts.vertexai:
                _warn_vertex_scheduling_unsupported()
            elif _thinks_above_minimal(
                self._opts.model, self._opts.vertexai, self._opts.thinking_config
            ):
                _warn_scheduling_rejected_by_thinking(self._opts.model)
            # no need to restart

        if is_given(tool_choice):
            # no per-response tool_choice on Gemini; "none" is emulated by rejecting any tool
            # call emitted during the turn (see _reject_tool_calls).
            self._opts.tool_choice = tool_choice
            if tool_choice == "none":
                logger.warning(
                    "the Google Realtime API has no tool_choice='none'; tool calls emitted "
                    "this turn will be rejected so the model replies directly"
                )
            elif tool_choice not in (None, "auto"):
                logger.warning(
                    "Google Realtime API does not support this tool choice, using auto",
                    extra={"tool_choice": tool_choice},
                )

        if should_restart:
            if self._defers_config_changes:
                _warn_applies_to_new_session(
                    self._opts.model, "voice, temperature or tool_behavior"
                )
            else:
                self._mark_restart_needed()

    @property
    def _defers_config_changes(self) -> bool:
        # a new session would start without the conversation Gemini Live 1 can't take back
        return self._live1 and self._has_connected

    async def update_instructions(self, instructions: str) -> None:
        if not is_given(self._opts.instructions) or self._opts.instructions != instructions:
            self._opts.instructions = instructions

            async with self._session_lock:
                if not self._realtime_model.capabilities.mutable_instructions and (
                    self._active_session or self._defers_config_changes
                ):
                    _warn_applies_to_new_session(self._opts.model, "instructions")
                    return

                if not self._active_session:
                    # No active session yet — restart will pick up new instructions via _build_connect_config
                    self._mark_restart_needed(keep_resumption=self._live1)
                    return

                if _supports_context_update(self._opts.model, self._opts.vertexai):
                    logger.debug("updating instructions mid-session via context_update")
                    self._context_updated = True
                    self._send_client_event(
                        types.LiveClientContextUpdate(
                            system_instruction=types.Content(parts=[types.Part(text=instructions)])
                        )
                    )
                    return

            # Active session exists — send mid-session system instruction update (no reconnect needed)
            logger.debug("updating instructions mid-session")
            self._send_client_event(
                types.LiveClientContent(
                    turns=[
                        types.Content(
                            parts=[types.Part(text=instructions)],
                            # On Vertex AI, role="system" replaces the session's system
                            # instruction (see "Update system instructions during a session"
                            # in the Vertex AI Live API docs). role="model" is only appended
                            # as a model turn, so the previous instructions stay in effect.
                            # The Gemini API errors on role="system" (and 3.1/3.8 close with
                            # 1007 on role=None), so it keeps role="model".
                            role="system" if self._opts.vertexai else "model",
                        )
                    ],
                    turn_complete=False,
                )
            )

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        # Check for system/developer messages that will be dropped
        system_msg_count = sum(
            1 for msg in chat_ctx.messages() if msg.role in ("system", "developer")
        )
        if system_msg_count > 0:
            logger.warning(
                "dropped unsupported system and developer messages from Gemini chat history",
                extra={"model": self._opts.model, "dropped_message_count": system_msg_count},
            )

        chat_ctx = chat_ctx.copy(
            exclude_handoff=True,
            exclude_instructions=True,
            exclude_empty_message=True,
            exclude_config_update=True,
        )
        async with self._session_lock:
            if not self._live1:
                if not self._active_session:
                    self._pending_chat_ctx = chat_ctx
                    return
            elif not self._has_connected:
                # until the first connect takes the pending context; after it, an update
                # queues even while reconnecting: the queue carries over to the next socket
                if self._history_seeded:
                    base = (
                        self._pending_chat_ctx
                        if self._pending_chat_ctx is not None
                        else self._chat_ctx
                    )
                    known = {item.id for item in base.items}
                    self._live_input_ids |= {
                        item.id
                        for item in chat_ctx.items
                        if item.type == "message" and item.role == "user" and item.id not in known
                    }
                self._history_seeded = True
                self._pending_chat_ctx = chat_ctx
                return

        if self._live1 and not self._history_seeded:
            # history that arrives once connected is dropped too, not sent as new input
            self._history_seeded = True
            self._warn_history_dropped(len(chat_ctx.items), initial=True)
            self._chat_ctx = chat_ctx
            return

        self._sync_chat_ctx(chat_ctx)

    def _above_minimal_thinking(self) -> bool:
        return _thinks_above_minimal(
            self._opts.model, self._opts.vertexai, self._opts.thinking_config
        )

    def _supports_silent_scheduling(self) -> bool:
        # vertex drops `scheduling`, and Gemini reads it only on NON_BLOCKING tools
        return (
            not self._opts.vertexai
            and self._opts.tool_behavior == types.Behavior.NON_BLOCKING
            and not self._above_minimal_thinking()
        )

    def _tool_response_scheduling(self) -> NotGivenOr[types.FunctionResponseScheduling]:
        if self._above_minimal_thinking():
            return NOT_GIVEN
        return self._opts.tool_response_scheduling

    def _sync_ahead_of_queue(self, chat_ctx: llm.ChatContext, *, known: llm.ChatContext) -> None:
        """Sync on connect: what the server missed came before anything queued since."""
        backlog, self._msg_ch = self._msg_ch, utils.aio.Chan[ClientEvents]()
        self._sync_chat_ctx(chat_ctx, known=known)
        carried, self._carried = self._carried, []
        for msg in carried:
            self._msg_ch.send_nowait(msg)
        while not backlog.empty():
            self._msg_ch.send_nowait(backlog.recv_nowait())

    def _sync_chat_ctx(
        self, chat_ctx: llm.ChatContext, *, known: llm.ChatContext | None = None
    ) -> None:
        """Queue the items missing from `known` and adopt `chat_ctx` as the known state."""
        diff_ops = llm.utils.compute_chat_ctx_diff(
            known if known is not None else self._chat_ctx, chat_ctx
        )

        if diff_ops.to_remove:
            logger.warning("Gemini Live does not support removing messages")

        append_ctx = llm.ChatContext.empty()
        for _, item_id in diff_ops.to_create:
            item = chat_ctx.get_by_id(item_id)
            if item and not (
                # a result for a call this session doesn't know would be refused
                self._live1
                and item.type == "function_call_output"
                and item.call_id not in self._open_call_ids
            ):
                append_ctx.items.append(item)

        if append_ctx.items:
            supports_silent_scheduling = self._supports_silent_scheduling()
            if not supports_silent_scheduling and (
                silenced := [
                    item.name
                    for item in append_ctx.items
                    if item.type == "function_call_output" and not item.reply_required
                ]
            ):
                hint = (
                    "lower thinking_level to MINIMAL"
                    if self._above_minimal_thinking()
                    else "pass tool_behavior=NON_BLOCKING"
                )
                logger.warning(
                    "a tool result wants no reply, but Gemini will answer it anyway; "
                    "sending it to avoid blocking the session",
                    extra={"functions": silenced, "hint": hint},
                )

            tool_results = get_tool_results_for_realtime(
                append_ctx,
                vertexai=self._opts.vertexai,
                tool_response_scheduling=self._tool_response_scheduling(),
                supports_silent_scheduling=supports_silent_scheduling,
                synthetic_call_ids=self._synthetic_call_ids,
            )
            turns: list[types.Content] = []
            sendable = append_ctx.copy(exclude_function_call=True)
            dropped: set[str] = set()
            if self._live1:
                # no model-role turns, but new user input still goes out
                dropped = {
                    item.id
                    for item in sendable.items
                    if not (item.type == "message" and item.role == "user")
                }
                if dropped:
                    if not self._model_turns_drop_warned:
                        self._model_turns_drop_warned = True
                        logger.warning(
                            f"model '{self._opts.model}' takes no conversation history; "
                            "only new user messages are sent",
                            extra={"dropped_item_ids": sorted(dropped)},
                        )
                    sendable = llm.ChatContext(
                        [item for item in sendable.items if item.id not in dropped]
                    )
            turns_dict, _ = sendable.to_provider_format(
                format="google", inject_dummy_user_message=False
            )
            turns = [types.Content.model_validate(turn) for turn in turns_dict]
            if turns:
                item_ids = {
                    item.id
                    for item in append_ctx.items
                    if item.type != "function_call_output"
                    and item.id not in dropped
                    and not (self._live1 and item.type == "function_call")
                }
                self._unsent_item_ids |= item_ids
                self._send_client_event(
                    _ChatCtxContent(turns=turns, turn_complete=False, item_ids=item_ids)
                )
            if tool_results:
                item_ids = {
                    item.id for item in append_ctx.items if item.type == "function_call_output"
                }
                self._unsent_item_ids |= item_ids
                self._send_client_event(
                    _ChatCtxToolResponse(
                        function_responses=tool_results.function_responses,
                        item_ids=item_ids,
                        call_ids={
                            item.call_id
                            for item in append_ctx.items
                            if item.type == "function_call_output"
                            and item.call_id in self._open_call_ids
                        },
                    )
                )

        # since we don't have a view of the history on the server side, we'll assume
        # the current state is accurate. this isn't perfect because removals aren't done.
        self._chat_ctx = chat_ctx

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        tool_ctx = llm.ToolContext(tools)
        if self._tools == tool_ctx:
            return

        if self._live1:
            self._allow_live_1_tools(tool_ctx)
            return

        had_retrieval = _has_retrieval_tool(self._tools_config())
        self._tools = tool_ctx
        if not self._realtime_model.capabilities.mutable_tools:
            self._mark_restart_needed()
            return

        tools_config = self._tools_config()
        if had_retrieval or _has_retrieval_tool(tools_config):
            # the server rejects retrieval tools (e.g. VertexRAGRetrieval) in a context_update,
            # and a context_update can't drop one either, so start a fresh session instead
            self._mark_restart_needed()
            return

        async with self._session_lock:
            if not self._active_session:
                self._mark_restart_needed()
                return

            logger.debug("updating tools mid-session via context_update")
            self._context_updated = True
            self._send_client_event(
                types.LiveClientContextUpdate(
                    tools=types.LiveClientContextUpdateTools(tools=tools_config)
                )
            )

    def _allow_live_1_tools(self, tool_ctx: llm.ToolContext) -> None:
        """Gemini Live 1 can't change tools mid-session, and a new session would lose the
        conversation. Function tools seen before the first connect are all declared, and
        `_tools` is the set allowed now: calls to the others are refused. A tool the server
        doesn't have as currently defined is declared on the next new session."""
        if tool_ctx.flatten() and not self._above_minimal_thinking() and not self._tools_warned:
            self._tools_warned = True
            logger.warning(
                f"Model '{self._opts.model}' calls tools only with thinking_level LOW, MEDIUM "
                "or HIGH; at MINIMAL (or unset) it answers without them."
            )
        self._tools = tool_ctx
        self._allowed_tools = {
            tool.id: self._known_declaration(tool)
            or _declaration(tool, use_parameters_json_schema=self._opts.use_parameters_json_schema)
            for tool in tool_ctx.flatten()
        }
        if not self._has_connected:
            before = {tool_id: d.full for tool_id, d in self._server_tools.items()}
            self._declare_allowed_tools(keep_function_tools=True)
            if {tool_id: d.full for tool_id, d in self._server_tools.items()} != before:
                self._mark_restart_needed(keep_resumption=True)
            return

        undeclared = [
            tool_id
            for tool_id, current in self._allowed_tools.items()
            if (declared := self._server_tools.get(tool_id)) is None
            or declared.signature != current.signature
        ]
        if undeclared:
            self._warn_tools_once(
                "changed",
                undeclared,
                f"model '{self._opts.model}' can't change tools mid-session; the change applies "
                "from the next new session (a resumed one keeps the old ones)",
            )
        elif any(
            self._server_tools[tool_id].full != current.full
            for tool_id, current in self._allowed_tools.items()
        ):
            logger.debug(
                "tool descriptions changed; the session keeps the old ones until a new session"
            )
        if dropped := [
            tool_id
            for tool_id, declared in self._server_tools.items()
            if isinstance(declared.tool, llm.ProviderTool) and tool_id not in self._allowed_tools
        ]:
            self._warn_tools_once(
                "provider",
                dropped,
                f"model '{self._opts.model}' can't drop provider tools mid-session; they stay "
                "active until the next new session",
            )

    def _known_declaration(self, tool: llm.Tool) -> _Declaration | None:
        for declarations in (self._allowed_tools, self._server_tools):
            if (known := declarations.get(tool.id)) is not None and known.tool is tool:
                return known
        return None

    def _warn_tools_once(self, reason: str, tool_ids: list[str], message: str) -> None:
        new = [tool_id for tool_id in tool_ids if (reason, tool_id) not in self._tools_warned_for]
        self._tools_warned_for |= {(reason, tool_id) for tool_id in tool_ids}
        (logger.warning if new else logger.debug)(message, extra={"tools": tool_ids})

    def _declare_allowed_tools(self, *, keep_function_tools: bool) -> None:
        """Declare the tools allowed now; function tools declared before stay declared too
        when `keep_function_tools`, so a narrowing can be restored."""
        kept = {
            tool_id: declared
            for tool_id, declared in self._server_tools.items()
            if keep_function_tools and not isinstance(declared.tool, llm.ProviderTool)
        }
        self._server_tools = {**kept, **self._allowed_tools}

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return (self._pending_chat_ctx or self._chat_ctx).copy()

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools.copy()

    @property
    def _manual_activity_detection(self) -> bool:
        if (
            is_given(self._opts.realtime_input_config)
            and self._opts.realtime_input_config.automatic_activity_detection is not None
            and self._opts.realtime_input_config.automatic_activity_detection.disabled
        ):
            return True
        return False

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def session_resumption_handle(self) -> str | None:
        return self._session_resumption_handle

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        for f in self._resample_audio(frame):
            for nf in self._bstream.write(f.data.tobytes()):
                realtime_input = types.LiveClientRealtimeInput(
                    audio=types.Blob(
                        data=nf.data.tobytes(),
                        mime_type=f"audio/pcm;rate={INPUT_AUDIO_SAMPLE_RATE}",
                    )
                )
                self._send_client_event(realtime_input)

    def push_video(self, frame: rtc.VideoFrame) -> None:
        encoded_data = images.encode(
            frame, self._opts.image_encode_options or DEFAULT_IMAGE_ENCODE_OPTIONS
        )
        realtime_input = types.LiveClientRealtimeInput(
            video=types.Blob(data=encoded_data, mime_type="image/jpeg")
        )
        self._send_client_event(realtime_input)

    def _send_client_event(self, event: ClientEvents) -> None:
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            self._msg_ch.send_nowait(event)
            if self._live1 and isinstance(
                event, _ChatCtxContent | _ChatCtxToolResponse | _ReplyRequest
            ):
                self._queued_item_ids |= event.item_ids

    def _reply_request(
        self, fut: asyncio.Future[llm.GenerationCreatedEvent], instructions: NotGivenOr[str]
    ) -> _ReplyRequest:
        """Gemini Live 1 answers realtime text. With instructions, they're the text; otherwise
        a user message still waiting in the queue is (it's the turn being answered), or '.'."""
        if is_given(instructions):
            text = _DEFAULT_INLINE_INSTRUCTIONS_TEMPLATE.format(content=instructions)
            return _ReplyRequest(text=text, reply_fut=fut)

        queued: list[ClientEvents] = []
        while not self._msg_ch.empty():
            queued.append(self._msg_ch.recv_nowait())
        turn = next(
            (
                msg
                for msg in reversed(queued)
                if isinstance(msg, _ChatCtxContent | _ChatCtxToolResponse)
            ),
            None,
        )
        turn_text = _user_text(turn.turns or []) if isinstance(turn, _ChatCtxContent) else None
        if turn_text and isinstance(turn, _ChatCtxContent):
            queued.remove(turn)
            self._queued_item_ids -= turn.item_ids
        for msg in queued:
            self._msg_ch.send_nowait(msg)
        if turn_text and isinstance(turn, _ChatCtxContent):
            return _ReplyRequest(text=turn_text, item_ids=turn.item_ids, reply_fut=fut)

        # not sent yet and not queued: input the next connect would send
        ctx = self._pending_chat_ctx if self._pending_chat_ctx is not None else self._chat_ctx
        newest = ctx.items[-1] if ctx.items else None
        if (
            turn is None
            and isinstance(newest, llm.ChatMessage)
            and newest.role == "user"
            and newest.id in self._live_input_ids
            and all(isinstance(c, str) for c in newest.content)
            and (newest_text := newest.text_content)
        ):
            self._live_input_ids.discard(newest.id)
            self._unsent_item_ids.add(newest.id)
            return _ReplyRequest(text=newest_text, item_ids={newest.id}, reply_fut=fut)
        return _ReplyRequest(text=".", reply_fut=fut)

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        if is_given(tools):
            logger.warning("per-response tools is not supported by Google Realtime API, ignoring")
        if self._pending_generation_fut and not self._pending_generation_fut.done():
            logger.warning(
                "generate_reply called while another generation is pending, cancelling previous"
            )
            # clear the slot before cancelling so the done callback doesn't treat it
            # as an external cancellation and signal the server.
            old_fut = self._pending_generation_fut
            self._pending_generation_fut = None
            old_fut.cancel("Superseded by new generate_reply call")

        fut = asyncio.Future[llm.GenerationCreatedEvent]()
        if self._live1 and self._msg_ch.closed:
            fut.set_exception(llm.RealtimeError("generate_reply called on a closed session"))
            return fut
        self._pending_generation_fut = fut

        if self._in_user_activity:
            self._send_client_event(
                types.LiveClientRealtimeInput(
                    activity_end=types.ActivityEnd(),
                )
            )
            self._in_user_activity = False

        if self._live1:
            self._send_client_event(self._reply_request(fut, instructions))
        else:
            turns = []
            placeholder = _needs_reply_placeholder(self._opts.model)
            if is_given(instructions):
                if placeholder:
                    turns.append(types.Content(parts=[types.Part(text=instructions)], role="model"))
                else:
                    # a trailing model turn is continued: these models speak their reasoning
                    # or stay silent. Unwrapped, they later quote it back as the user's words.
                    text = _DEFAULT_INLINE_INSTRUCTIONS_TEMPLATE.format(content=instructions)
                    turns.append(types.Content(parts=[types.Part(text=text)], role="user"))
            if placeholder:
                turns.append(types.Content(parts=[types.Part(text=".")], role="user"))
            self._send_client_event(types.LiveClientContent(turns=turns, turn_complete=True))

        def _on_timeout() -> None:
            if not fut.done():
                fut.set_exception(
                    llm.RealtimeError(
                        "generate_reply timed out waiting for generation_created event."
                    )
                )
                if self._pending_generation_fut is fut:
                    self._pending_generation_fut = None

        timeout_handle = asyncio.get_event_loop().call_later(5.0, _on_timeout)

        def _on_fut_done(f: asyncio.Future[llm.GenerationCreatedEvent]) -> None:
            timeout_handle.cancel()
            is_current = self._pending_generation_fut is fut
            if is_current:
                self._pending_generation_fut = None
            if f.cancelled() and is_current:
                # external cancel: signal interrupt to Gemini via activity_start
                if self._live1:
                    # the reply never started, so the generation in flight is not the one
                    # stopped
                    self._signal_interrupt()
                else:
                    self.interrupt()
            # a request that never started a reply no longer holds off a goAway's reconnect
            self._reconnect_if_quiet()

        fut.add_done_callback(_on_fut_done)

        return fut

    def start_user_activity(self) -> None:
        if not self._manual_activity_detection:
            return

        if not self._in_user_activity:
            self._in_user_activity = True
            self._send_client_event(
                types.LiveClientRealtimeInput(
                    activity_start=types.ActivityStart(),
                )
            )

    def interrupt(self) -> None:
        gen = self._current_generation
        if gen is not None and not gen._done and not self._opening_generation:
            # the session muted the avatar for this reply, and the server may not send
            # `interrupted` for it; its first speech frame must not lift that mute
            self._avatar_interrupted_gen = gen
        if self._live1 and gen and gen._consumed:
            # only a generation core is playing can be the one it stops: what the server
            # streams of it after generation_complete is then not more of stopped speech
            gen._stopped_locally = True
        self._signal_interrupt()

    @property
    def _no_interruption(self) -> bool:
        return bool(
            self._opts.realtime_input_config
            and self._opts.realtime_input_config.activity_handling
            == types.ActivityHandling.NO_INTERRUPTION
        )

    def _signal_interrupt(self) -> None:
        # Gemini Live treats activity start as interruption, so we rely on start_user_activity
        # notifications to handle it
        if self._no_interruption:
            return
        self.start_user_activity()

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        logger.warning("truncate is not supported by the Google Realtime API")
        pass

    async def aclose(self) -> None:
        self._msg_ch.close()
        self._session_should_close.set()

        if self._main_atask:
            await utils.aio.cancel_and_wait(self._main_atask)

        await self._close_avatar_decoder()
        await self._close_active_session()

        avatar = self._gemini_model._avatar_session
        if avatar and not any(not s._msg_ch.closed for s in self._gemini_model._sessions):
            avatar._on_model_sessions_closed()

        if self._pending_generation_fut and not self._pending_generation_fut.done():
            self._pending_generation_fut.cancel("Session closed")

        for fut in self._response_created_futures.values():
            if not fut.done():
                fut.set_exception(llm.RealtimeError("Session closed before response created"))
        self._response_created_futures.clear()

        if self._current_generation:
            self._mark_current_generation_done()

        # release the genai http clients owned by this session. Without this
        # they stay open until the garbage collector runs `AsyncClient.__del__`,
        # which schedules `aclose()` on whatever event loop happens to be
        # running at that moment.
        try:
            await self._client.aio.aclose()
        except Exception:
            logger.warning("failed to close the genai client", exc_info=True)

    def _new_client(self) -> GenAIClient:
        api_version = self._opts.api_version
        if (
            not api_version
            and (self._opts.enable_affective_dialog or self._opts.proactivity)
            and not self._opts.vertexai
        ):
            api_version = "v1alpha"

        http_options = (
            self._opts.http_options.model_copy()
            if self._opts.http_options
            else types.HttpOptions(timeout=int(self._opts.conn_options.timeout * 1000))
        )
        if api_version:
            http_options.api_version = api_version
        elif not self._opts.vertexai and not http_options.api_version:
            # google-genai reads GOOGLE_GENAI_API_VERSION only when http_options has no
            # version, and lets any value that isn't None override it, a blank one included.
            # So a blank version counts as none: leave the variable to the SDK when it is set,
            # and fall back to v1beta when it isn't.
            http_options.api_version = (
                None if os.environ.get("GOOGLE_GENAI_API_VERSION") else DEFAULT_GEMINI_API_VERSION
            )
        http_options.headers = dict(http_options.headers or {})
        if self._opts.inference_headers is not None:
            http_options.headers = _merge_inference_headers(
                http_options.headers, self._opts.inference_headers()
            )
        http_options.headers["x-goog-api-client"] = f"livekit-agents/{__version__}"

        return GenAIClient(
            api_key=self._opts.api_key,
            vertexai=self._opts.vertexai,
            project=self._opts.project,
            location=self._opts.location,
            credentials=self._opts.credentials,
            http_options=http_options,
        )

    @utils.log_exceptions(logger=logger)
    async def _main_task(self) -> None:
        max_retries = self._opts.conn_options.max_retry

        while not self._msg_ch.closed:
            # previous session might not be closed yet, we'll do it here.
            await self._close_active_session()

            self._session_should_close.clear()
            self._reconnect_when_quiet = False
            if self._go_away_timer is not None:
                self._go_away_timer.cancel()
                self._go_away_timer = None
            if self._fresh_session_needed:
                # cleared only now, after the old receive task can no longer store a handle
                self._fresh_session_needed = False
                self._context_updated = False
                self._session_resumption_handle = None
                self._resumption_chat_ctx = None
            session = None
            if self._live1 and self._session_resumption_handle is None:
                # the first session also keeps the function tools seen before it; a later
                # new session declares only the tools allowed now
                self._declare_allowed_tools(keep_function_tools=not self._has_connected)
            try:
                if self._opts.inference_headers is not None and self._connect_attempted:
                    # the LiveKit Inference token in the client's headers expires
                    try:
                        await self._client.aio.aclose()
                    except Exception:
                        logger.warning("failed to close the genai client", exc_info=True)
                    self._client = self._new_client()
                self._connect_attempted = True
                config = self._build_connect_config()
                logger.debug("connecting to Gemini Realtime API")
                t0 = time.perf_counter()
                async with _bounded_connect(
                    self._client.aio.live.connect(model=self._opts.model, config=config),
                    self._opts.conn_options.timeout
                    if self._opts.inference_headers is not None
                    else None,
                ) as session:
                    self._report_connection_acquired(time.perf_counter() - t0)
                    self._session_id = session.session_id
                    logger.info(
                        "connected to Gemini Realtime API",
                        extra={"session_id": self._session_id},
                    )
                    if is_given(self._opts.avatar_config):
                        # each connection starts a new stream with its own init segment
                        self._avatar_decoder = AvatarStreamDecoder(
                            on_video=self._on_avatar_video,
                            on_audio=self._on_avatar_audio,
                            on_error=self._on_avatar_decoder_error,
                        )
                        self._avatar_turn_open = False
                        self._avatar_turn_end = -math.inf
                        self._avatar_turn_gen = None
                        self._avatar_closing_gen = None
                        self._avatar_quiet = 0.0
                        self._avatar_onset = []
                        self._avatar_ended_tool_gen = None
                        if self._avatar_tool_gen:
                            # the rest of its sentence went with the old stream
                            self._close_output_streams(self._avatar_tool_gen)
                            self._avatar_tool_gen = None
                        if self._gemini_model._avatar_session:
                            self._gemini_model._avatar_session._on_stream_started()
                    async with self._session_lock:
                        self._active_session = session
                        if self._session_should_close.is_set():
                            # the config changed while connecting; replay into the next session
                            continue

                        if self._session_resumption_handle is not None and self._context_updated:
                            # the handle restores the conversation, but with the
                            # instructions/tools the session had when it was created. a
                            # handle may also predate the last context_update, so the
                            # current ones are sent again rather than trusting it. sent
                            # before the pending chat context is taken, so a failure here
                            # leaves it in place for the retry
                            tools_config = self._tools_config()
                            # a retrieval tool can't go in a context_update. tools holding one
                            # never change by context_update (update_tools starts a fresh
                            # session), so the resumed session already has the current ones
                            resend_tools: types.ToolListUnion | None = (
                                None if _has_retrieval_tool(tools_config) else list(tools_config)
                            )
                            if is_given(self._opts.instructions) or resend_tools is not None:
                                await session.send_context_update(
                                    system_instruction=types.Content(
                                        parts=[types.Part(text=self._opts.instructions)]
                                    )
                                    if is_given(self._opts.instructions)
                                    else None,
                                    tools=resend_tools,
                                )

                        first_connect = not self._has_connected
                        self._has_connected = True
                        handled_live_ids = set(self._live_input_ids)
                        pending_ctx, self._pending_chat_ctx = self._pending_chat_ctx, None
                        if self._live1:
                            await self._connect_without_history(
                                session, pending_ctx, first_connect=first_connect
                            )
                            self._live_input_ids -= handled_live_ids
                        elif self._session_resumption_handle is not None:
                            # the handle restores the conversation; send only what came after it
                            target = pending_ctx if pending_ctx is not None else self._chat_ctx
                            if self._resumption_chat_ctx is None:
                                self._chat_ctx = target
                            else:
                                self._sync_chat_ctx(target, known=self._resumption_chat_ctx)
                        else:
                            if pending_ctx is not None:
                                self._chat_ctx = pending_ctx

                            system_msg_count = sum(
                                1
                                for msg in self._chat_ctx.messages()
                                if msg.role in ("system", "developer")
                            )
                            if system_msg_count > 0:
                                logger.warning(
                                    "dropped unsupported system and developer messages from initial Gemini chat history",
                                    extra={
                                        "model": self._opts.model,
                                        "dropped_message_count": system_msg_count,
                                    },
                                )

                            # results of calls still open go out as tool responses so they get a reply
                            answered = {
                                item.call_id
                                for item in self._chat_ctx.items
                                if item.type == "function_call_output"
                                and item.call_id in self._open_call_ids
                            }
                            turns_dict, _ = (
                                llm.ChatContext(
                                    [
                                        item
                                        for item in self._chat_ctx.items
                                        if not (
                                            item.type in ("function_call", "function_call_output")
                                            and item.call_id in self._open_call_ids
                                        )
                                    ]
                                )
                                .copy(
                                    exclude_function_call=not self._replay_tool_history,
                                    exclude_handoff=True,
                                    exclude_instructions=True,
                                    exclude_empty_message=True,
                                    exclude_config_update=True,
                                )
                                .to_provider_format(
                                    format="google", inject_dummy_user_message=False
                                )
                            )
                            turns = [types.Content.model_validate(turn) for turn in turns_dict]
                            # the formatter drops a call without its result, so the open calls
                            # close the history by hand; their results go out as tool responses,
                            # below or once the tool finishes
                            open_calls = [
                                types.Part(
                                    function_call=types.FunctionCall(
                                        id=item.call_id,
                                        name=item.name,
                                        args=json.loads(item.arguments or "{}"),
                                    )
                                )
                                for item in self._chat_ctx.items
                                if item.type == "function_call"
                                and item.call_id in self._open_call_ids
                            ]
                            if self._replay_tool_history and open_calls:
                                turns.append(types.Content(role="model", parts=open_calls))
                            if turns:
                                await session.send_client_content(
                                    turns=turns,  # type: ignore
                                    # in history mode this closes the history; it starts no reply
                                    turn_complete=self._replay_tool_history,
                                )
                            if tool_results := get_tool_results_for_realtime(
                                llm.ChatContext(
                                    [
                                        item
                                        for item in self._chat_ctx.items
                                        if item.type == "function_call_output"
                                        and item.call_id in answered
                                    ]
                                ),
                                vertexai=self._opts.vertexai,
                                tool_response_scheduling=self._tool_response_scheduling(),
                                supports_silent_scheduling=self._supports_silent_scheduling(),
                                synthetic_call_ids=self._synthetic_call_ids,
                            ):
                                await session.send_tool_response(
                                    function_responses=tool_results.function_responses or []
                                )
                                self._open_call_ids -= answered
                            self._unsent_item_ids.clear()

                        if self._replay_tool_history:
                            # client content counts as history until the first realtime input;
                            # a generate_reply sent before it is absorbed and never answered
                            await session.send_realtime_input(audio_stream_end=True)

                    # queue up existing chat context
                    send_task = asyncio.create_task(
                        self._send_task(session), name="gemini-realtime-send"
                    )
                    recv_task = asyncio.create_task(
                        self._recv_task(session), name="gemini-realtime-recv"
                    )
                    restart_wait_task = asyncio.create_task(
                        self._session_should_close.wait(), name="gemini-restart-wait"
                    )

                    done, pending = await asyncio.wait(
                        [send_task, recv_task, restart_wait_task],
                        return_when=asyncio.FIRST_COMPLETED,
                    )

                    for task in done:
                        if task is not restart_wait_task and task.exception():
                            logger.error(
                                "Gemini realtime task failed",
                                exc_info=task.exception(),
                                extra={"task_name": task.get_name()},
                            )
                            raise task.exception() or Exception(f"{task.get_name()} failed")

                    if restart_wait_task not in done and self._msg_ch.closed:
                        break

                    for task in pending:
                        await utils.aio.cancel_and_wait(task)

                    # the recv/send tasks signal restart by setting _session_should_close
                    # rather than raising. propagate any error they recorded so the handler
                    # below can bound retries and surface it through the "error" event.
                    if self._session_error is not None:
                        err = self._session_error
                        self._session_error = None
                        raise err

            except asyncio.CancelledError:
                break
            except Exception as e:
                # Provide a hint for 1008 errors (often model/API mismatch for unknown models);
                # through LiveKit Inference a 1008 is the gateway's refusal, which names its reason
                inference = self._opts.inference_headers is not None
                hint = None if inference else _get_1008_error_hint(str(e))
                logger.error("Gemini Realtime API error", exc_info=e, extra={"hint": hint})

                if not self._msg_ch.closed:
                    # Gemini Live closes with 1007 ("Request contains an invalid argument")
                    # when the session context is exhausted. Reconnecting replays the same
                    # oversized chat context and fails identically, producing a tight retry
                    # loop, so treat it as fatal to the session instead of retrying.
                    if getattr(e, "code", None) == 1007 or "1007" in str(e):
                        logger.error(
                            "Gemini Live closed the session: context exhausted (1007). "
                            "Reconnecting would replay the same context and fail again; "
                            "terminating the session",
                            exc_info=e,
                        )
                        self._emit_error(e, recoverable=False)
                        raise APIConnectionError(
                            message="Gemini Live session context exhausted (1007)"
                        ) from e

                    # we shouldn't retry when it's not connected, usually this means incorrect
                    # parameters or setup. LiveKit Inference also fails a connect for transient
                    # reasons (no provider available, a draining server), so through it those
                    # are retried and everything else is final
                    if (
                        not session and (not inference or not _inference_retryable(e))
                    ) or max_retries == 0:
                        self._emit_error(e, recoverable=False)
                        error_msg = "Failed to connect to Gemini Live"
                        if hint:
                            error_msg += hint
                        raise APIConnectionError(message=error_msg) from e

                    if self._num_retries == max_retries:
                        self._emit_error(e, recoverable=False)
                        error_msg = f"Failed to connect to Gemini Live after {max_retries} attempts"
                        if hint:
                            error_msg += hint
                        raise APIConnectionError(message=error_msg) from e

                    self._emit_error(e, recoverable=True)
                    retry_interval = self._opts.conn_options._interval_for_retry(self._num_retries)
                    logger.warning(
                        "Gemini Realtime API connection failed, retrying",
                        exc_info=e,
                        extra={
                            "attempt": self._num_retries,
                            "max_retries": max_retries,
                            "retry_interval_s": retry_interval,
                        },
                    )
                    await asyncio.sleep(retry_interval)
                    self._num_retries += 1
            finally:
                await self._close_avatar_decoder()
                await self._close_active_session()

    async def _connect_without_history(
        self,
        session: AsyncSession,
        pending_ctx: llm.ChatContext | None,
        *,
        first_connect: bool,
    ) -> None:
        """Gemini Live 1 takes no history: a connect sends only what the server hasn't received,
        and the queue carried over from the last socket goes out after it."""
        target = pending_ctx if pending_ctx is not None else self._chat_ctx
        if self._session_resumption_handle is not None:
            # the handle restores the conversation as it was, with the calls it had made by
            # then: what went out since is sent again, results of calls it restores included
            restored_calls = (
                {
                    item.call_id
                    for item in self._resumption_chat_ctx.items
                    if item.type == "function_call"
                }
                if self._resumption_chat_ctx is not None
                else set()
            )
            sent, self._sent_since_handle = self._sent_since_handle, set()
            self._carry_pending_replies()
            self._open_call_ids |= {
                item.call_id
                for item in target.items
                if item.type == "function_call_output"
                and item.id in sent
                and item.call_id in restored_calls
            }
            self._drop_unknown_calls(restored_calls)
            new_input = (
                self._live_input_ids
                | {
                    item.id
                    for item in target.items
                    if (item.id in sent and item.type == "message" and item.role == "user")
                    or (item.type == "function_call_output" and item.call_id in self._open_call_ids)
                }
            ) - self._queued_item_ids
            self._sync_ahead_of_queue(
                target,
                known=llm.ChatContext([item for item in target.items if item.id not in new_input]),
            )
            return

        self._chat_ctx = target
        self._sent_since_handle.clear()
        self._carry_pending_replies()
        self._drop_unknown_calls(set())
        live = llm.ChatContext(
            [
                item
                for item in self._chat_ctx.items
                if item.id in self._live_input_ids
                and item.type == "message"
                and item.role == "user"
            ]
        )
        self._warn_history_dropped(
            len(self._chat_ctx.items) - len(live.items), initial=first_connect
        )
        turns_dict, _ = live.to_provider_format(format="google", inject_dummy_user_message=False)
        if turns := [types.Content.model_validate(turn) for turn in turns_dict]:
            # no longer input waiting to go out, so a reply asked for meanwhile can't take it
            live_ids = {item.id for item in live.items}
            self._live_input_ids -= live_ids
            try:
                await session.send_client_content(turns=turns, turn_complete=False)  # type: ignore
            except BaseException:
                self._live_input_ids |= live_ids
                raise
        self._unsent_item_ids &= self._queued_item_ids

    def _carry_pending_replies(self) -> None:
        """A reply request the new session never got, still waited for, is asked again, with
        the text it carries."""
        replies = [reply for reply in self._replies_since_handle if reply.pending]
        self._replies_since_handle = []
        self._carried[:0] = replies
        for reply in replies:
            self._queued_item_ids |= reply.item_ids

    def _warn_history_dropped(self, count: int, *, initial: bool) -> None:
        if not count:
            return
        if not initial:
            logger.warning(
                f"Model '{self._opts.model}' does not support chat history: the new session "
                f"starts without the {count} item(s) of the conversation so far."
            )
        elif not self._history_drop_warned:
            self._history_drop_warned = True
            logger.warning(
                f"Model '{self._opts.model}' does not support initial chat history. "
                f"Dropping {count} item(s) from the chat context."
            )

    def _drop_unknown_calls(self, known_call_ids: set[str]) -> None:
        if lost := self._open_call_ids - known_call_ids:
            logger.warning(
                "the new Gemini session doesn't know these open tool calls; their results "
                "won't reach the model",
                extra={"function_call_ids": sorted(lost)},
            )
            self._open_call_ids &= known_call_ids

    async def _outgoing(self, ch: utils.aio.Chan[ClientEvents]) -> AsyncIterator[ClientEvents]:
        while self._carried:
            if (msg := _unless_stale(self._carried.pop(0))) is not None:
                yield msg
        async for msg in ch:
            if (msg := _unless_stale(msg)) is not None:
                yield msg

    async def _send_task(self, session: AsyncSession) -> None:
        ch = self._msg_ch
        # taken off the queue and not yet sent; settled if this task ends first
        taken: ClientEvents | None = None
        try:
            async for msg in self._outgoing(ch) if self._live1 else ch:
                taken = msg
                async with self._session_lock:
                    if self._session_should_close.is_set() or (
                        not self._active_session or self._active_session != session
                    ):
                        if (
                            self._live1
                            and self._msg_ch is ch
                            and not (isinstance(msg, _ReplyRequest) and not msg.pending)
                        ):
                            # the queue carries over to the next session: so does this event
                            self._carried.insert(0, msg)
                            taken = None
                        break
                if self._live1 and isinstance(
                    msg, _ChatCtxContent | _ChatCtxToolResponse | _ReplyRequest
                ):
                    self._queued_item_ids -= msg.item_ids
                if isinstance(msg, types.LiveClientContent):
                    await session.send_client_content(
                        turns=msg.turns,  # type: ignore
                        turn_complete=msg.turn_complete if msg.turn_complete is not None else True,
                    )
                elif isinstance(msg, types.LiveClientToolResponse) and msg.function_responses:
                    # skip a response the replay of a fresh connect already sent
                    if not (
                        isinstance(msg, _ChatCtxToolResponse)
                        and msg.call_ids
                        and not msg.call_ids & self._open_call_ids
                    ):
                        await session.send_tool_response(function_responses=msg.function_responses)
                    if isinstance(msg, _ChatCtxToolResponse):
                        self._open_call_ids -= msg.call_ids
                elif isinstance(msg, types.LiveClientRealtimeInput):
                    if msg.audio:
                        await session.send_realtime_input(audio=msg.audio)
                    elif msg.video:
                        await session.send_realtime_input(video=msg.video)
                    elif msg.text:
                        await session.send_realtime_input(text=msg.text)
                    elif msg.activity_start:
                        await session.send_realtime_input(activity_start=msg.activity_start)
                    elif msg.activity_end:
                        await session.send_realtime_input(activity_end=msg.activity_end)
                elif isinstance(msg, types.LiveClientContextUpdate):
                    await session.send_context_update(
                        system_instruction=msg.system_instruction,
                        tools=msg.tools.tools if msg.tools is not None else None,
                    )
                else:
                    logger.debug(
                        "ignored an unhandled Gemini message", extra={"message_type": type(msg)}
                    )

                if isinstance(msg, _ChatCtxContent | _ChatCtxToolResponse | _ReplyRequest):
                    self._unsent_item_ids -= msg.item_ids
                    if self._live1:
                        self._sent_since_handle |= msg.item_ids
                if isinstance(msg, _ReplyRequest):
                    self._replies_since_handle.append(msg)
                taken = None
                if lk_google_debug and isinstance(
                    msg,
                    (
                        types.LiveClientContent,
                        types.LiveClientToolResponse,
                        types.LiveClientRealtimeInput,
                        types.LiveClientContextUpdate,
                    ),
                ):
                    if not isinstance(msg, types.LiveClientRealtimeInput) or not (
                        msg.audio or msg.video or msg.text
                    ):
                        logger.debug(
                            "sent a Gemini message",
                            extra={
                                "lk.pii.content": msg.model_dump(exclude_defaults=True),
                                "message_type": type(msg).__name__,
                            },
                        )

        except Exception as e:
            if not self._session_should_close.is_set():
                logger.error("error in send task", exc_info=e)
                self._session_error = e
                self._mark_restart_needed(on_error=True)
        finally:
            if self._live1 and taken is not None:
                self._settle_unsent(taken)
            logger.debug("send task finished")

    async def _recv_task(self, session: AsyncSession) -> None:
        try:
            while True:
                async with self._session_lock:
                    if self._session_should_close.is_set() or (
                        not self._active_session or self._active_session != session
                    ):
                        logger.debug("receive task: Session changed or closed, stopping receive")
                        break

                async for response in session.receive():
                    if self._num_retries > 0 and not is_given(self._opts.avatar_config):
                        # media-only messages skip the rest of this loop
                        self._num_retries = 0
                    # the avatar stream is never audio, even while no decoder takes it
                    if is_given(self._opts.avatar_config) and not self._route_avatar_media(
                        response
                    ):
                        continue

                    if lk_google_debug:
                        resp_copy = response.model_dump(exclude_defaults=True)
                        # remove audio from debugging logs
                        if (
                            (sc := resp_copy.get("server_content"))
                            and (mt := sc.get("model_turn"))
                            and (parts := mt.get("parts"))
                        ):
                            for part in parts:
                                if part and part.get("inline_data"):
                                    part["inline_data"] = "<audio>"
                        logger.debug("<<< received response", extra={"lk.pii.response": resp_copy})

                    if response.tool_call and self._opts.tool_choice == "none":
                        # reject without opening a generation, so the pending generate_reply
                        # stays bound to the model's eventual reply and tools stay suppressed
                        # for the whole turn.
                        self._reject_tool_calls(response.tool_call.function_calls or [])
                        continue

                    if self._live1:
                        if response.tool_call and not self._refuse_unavailable_calls(
                            response.tool_call
                        ):
                            continue
                        self._place_gemini_live_1_speech(response)

                    if not self._current_generation or self._current_generation._done:
                        if (sc := response.server_content) and sc.interrupted:
                            # two cases an interrupted event is sent without an active generation
                            # 1) the generation is done but playout is not finished (turn_complete -> interrupted)
                            # 2) the generation is not started (interrupted -> turn_complete)
                            # for both cases, we interrupt the agent if there is no pending generation from `generate_reply`
                            # for the second case, the pending generation will be stopped by `turn_complete` event coming later
                            if not self._pending_generation_fut:
                                self._handle_input_speech_started()

                            sc.interrupted = None
                            sc_copy = sc.model_dump(exclude_none=True)
                            if not sc_copy:
                                # ignore empty server content
                                response.server_content = None
                                if lk_google_debug:
                                    logger.debug("ignoring empty server content")

                        if self._is_new_generation(response):
                            self._start_new_generation()
                            if lk_google_debug:
                                logger.debug("started a Gemini generation")

                    if response.session_resumption_update:
                        if (
                            response.session_resumption_update.resumable
                            and response.session_resumption_update.new_handle
                        ):
                            self._session_resumption_handle = (
                                response.session_resumption_update.new_handle
                            )
                            self._resumption_chat_ctx = llm.ChatContext(
                                [
                                    item
                                    for item in self._chat_ctx.items
                                    if item.id not in self._unsent_item_ids
                                ]
                            )
                            self._sent_since_handle.clear()
                            self._replies_since_handle.clear()

                    if response.server_content:
                        self._handle_server_content(response.server_content)
                    if response.tool_call:
                        self._handle_tool_calls(response.tool_call)
                    if response.tool_call_cancellation:
                        self._handle_tool_call_cancellation(response.tool_call_cancellation)
                    if response.usage_metadata:
                        self._handle_usage_metadata(response.usage_metadata)
                    if response.go_away:
                        self._handle_go_away(response.go_away)

                # TODO(dz): a server-side turn is complete
        except Exception as e:
            if not self._session_should_close.is_set():
                logger.error("error in receive task", exc_info=e)
                self._session_error = e
                self._mark_restart_needed(on_error=True)
        finally:
            self._mark_current_generation_done()

    def _tools_config(self, tools: llm.ToolContext | None = None) -> list[types.Tool]:
        tools_config, _ = create_tools_config(
            tools if tools is not None else self._tools,
            tool_behavior=self._opts.tool_behavior,
            use_parameters_json_schema=self._opts.use_parameters_json_schema,
        )
        return tools_config

    def _build_connect_config(self) -> types.LiveConnectConfig:
        temp = self._opts.temperature if is_given(self._opts.temperature) else None

        tools_config = (
            self._tools_config(llm.ToolContext([d.tool for d in self._server_tools.values()]))
            if self._live1
            else self._tools_config()
        )
        conf = types.LiveConnectConfig(
            response_modalities=self._opts.response_modalities,
            history_config=(
                types.HistoryConfig(initial_history_in_client_content=True)
                if self._replay_tool_history
                else None
            ),
            generation_config=types.GenerationConfig(
                candidate_count=self._opts.candidate_count,
                temperature=temp,
                max_output_tokens=self._opts.max_output_tokens
                if is_given(self._opts.max_output_tokens)
                else None,
                top_p=self._opts.top_p if is_given(self._opts.top_p) else None,
                top_k=self._opts.top_k if is_given(self._opts.top_k) else None,
                presence_penalty=self._opts.presence_penalty
                if is_given(self._opts.presence_penalty)
                else None,
                frequency_penalty=self._opts.frequency_penalty
                if is_given(self._opts.frequency_penalty)
                else None,
                thinking_config=self._opts.thinking_config
                if is_given(self._opts.thinking_config)
                else None,
                media_resolution=self._opts.media_resolution
                if is_given(self._opts.media_resolution)
                else None,
            ),
            system_instruction=types.Content(parts=[types.Part(text=self._opts.instructions)])
            if is_given(self._opts.instructions)
            else None,
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self._opts.voice)
                ),
                language_code=self._opts.language if is_given(self._opts.language) else None,
            ),
            tools=tools_config,
            input_audio_transcription=self._opts.input_audio_transcription,
            output_audio_transcription=self._opts.output_audio_transcription,
            session_resumption=types.SessionResumptionConfig(
                handle=self._session_resumption_handle
            ),
        )

        if is_given(self._opts.proactivity):
            conf.proactivity = types.ProactivityConfig(proactive_audio=self._opts.proactivity)
        if is_given(self._opts.enable_affective_dialog):
            conf.enable_affective_dialog = self._opts.enable_affective_dialog
        if is_given(self._opts.realtime_input_config):
            conf.realtime_input_config = self._opts.realtime_input_config
        if is_given(self._opts.context_window_compression):
            conf.context_window_compression = self._opts.context_window_compression
        if is_given(self._opts.labels):
            conf.labels = self._opts.labels
        if is_given(self._opts.avatar_config):
            conf.avatar_config = self._opts.avatar_config

        return conf

    @property
    def _forwards_model_text(self) -> bool:
        # with audio output and output transcription on, spoken words arrive through
        # output_transcription; model-turn text is not spoken and must not leak into captions
        return (
            not self._realtime_model.capabilities.audio_output
            or self._opts.output_audio_transcription is None
        )

    def _model_turn_speaks(self, sc: types.LiveServerContent) -> bool:
        return any(
            not part.thought and (part.inline_data or (part.text and self._forwards_model_text))
            for part in (sc.model_turn.parts or [] if sc.model_turn else [])
        )

    def _place_gemini_live_1_speech(self, resp: types.LiveServerMessage) -> None:
        """Gemini Live 1 keeps a server turn open past what core plays as one generation: it
        answers a barge-in right after `interrupted`, and above MINIMAL thinking it speaks again
        after generation_complete (a filler, then the answer). Starts the generation or message
        that speech belongs to."""
        gen = self._current_generation
        if not gen or gen._done:
            return
        after_complete = self._above_minimal_thinking() and gen.text_ch.closed
        if not (gen._interrupted or after_complete):
            return
        sc = resp.server_content
        if sc and sc.interrupted:
            return

        speaks = bool(sc and self._model_turn_speaks(sc))
        if sc and sc.output_transcription and sc.output_transcription.text and not speaks:
            # transcript with no speech of its own is the lagging tail of speech that ended
            # or was cut off, not the start of what comes next
            self._drop_lagging_transcript(gen, sc.output_transcription.text)
            sc.output_transcription = None
        heard = bool(sc and sc.input_transcription and sc.input_transcription.text)

        if gen._interrupted:
            if speaks or heard or resp.tool_call:
                # core stops reading an interrupted generation, so the answer starts a new one
                self._mark_current_generation_done()
                self._start_new_generation()
        elif gen._stopped_locally:
            # core abandoned this turn: until `interrupted` or turn_complete ends it, its speech
            # is its own answer and dropped; a tool call needs a generation core reads to run it
            if resp.tool_call:
                self._mark_current_generation_done()
                self._start_new_generation()
            elif speaks and not gen._extra_content_warned:
                gen._extra_content_warned = True
                logger.warning("Gemini sent the answer of a stopped turn; dropping it")
        elif (
            self._pending_generation_fut
            and not self._pending_generation_fut.done()
            and (speaks or resp.tool_call)
        ):
            # a reply was asked for since: this speech (or tool call) starts it, in a new
            # generation (turn_complete waits for the playout to end, so the turn looks open)
            self._mark_current_generation_done()
            self._start_new_generation()
        elif speaks:
            self._start_next_message()

    def _drop_lagging_transcript(self, gen: _ResponseGeneration, text: str) -> None:
        if gen.text_ch.closed:
            gen.push_text(text)  # warns and drops, as for any text after generation_complete
        elif not gen._extra_content_warned:
            gen._extra_content_warned = True
            logger.warning("Gemini sent transcript of interrupted speech; dropping it")

    def _start_new_generation(self) -> None:
        self._rejected_tool_calls = 0
        if self._current_generation and not self._current_generation._done:
            logger.warning("starting new generation while another is active. Finalizing previous")
            self._mark_current_generation_done()

        response_id = utils.shortuuid("GR_")
        self._current_generation = _ResponseGeneration(
            message_ch=utils.aio.Chan[llm.MessageGeneration](),
            function_ch=utils.aio.Chan[llm.FunctionCall](),
            response_id=response_id,
            input_id=utils.shortuuid("GI_"),
            text_ch=utils.aio.Chan[str](),
            audio_ch=utils.aio.Chan[rtc.AudioFrame](),
            message_id=response_id,
            _created_timestamp=time.time(),
        )
        self._send_message(self._current_generation)

        generation_event = llm.GenerationCreatedEvent(
            message_stream=self._current_generation.message_ch,
            function_stream=self._current_generation.function_ch,
            user_initiated=False,
            response_id=self._current_generation.response_id,
        )

        if self._pending_generation_fut and not self._pending_generation_fut.done():
            generation_event.user_initiated = True
            self._pending_generation_fut.set_result(generation_event)
            self._pending_generation_fut = None
        else:
            # emit input_speech_started event before starting an agent initiated generation
            # to interrupt the previous audio playout if any
            self._opening_generation = True
            try:
                self._handle_input_speech_started()
            finally:
                self._opening_generation = False

        self.emit("generation_created", generation_event)

    def _route_avatar_media(self, response: types.LiveServerMessage) -> bool:
        """Send the avatar stream to the decoder, and strip it from the response.

        The avatar stream is continuous: the server keeps sending idle frames while the
        model listens, so these parts must never open a generation. Returns False when
        nothing else is left in the response.
        """
        sc = response.server_content
        if not sc or not sc.model_turn or not sc.model_turn.parts:
            return True

        parts: list[types.Part] = []
        for part in sc.model_turn.parts:
            blob = part.inline_data
            if blob and blob.mime_type and blob.mime_type.startswith("video/"):
                if self._avatar_decoder and blob.data:
                    self._avatar_decoder.push(blob.data)
            else:
                parts.append(part)

        if parts:
            sc.model_turn.parts = parts
            return True

        sc.model_turn = None
        if not sc.model_dump(exclude_none=True):
            response.server_content = None
        return bool(response.model_dump(exclude_none=True))

    def _on_avatar_video(self, frame: rtc.VideoFrame) -> None:
        # in avatar mode a connection has worked once its stream decodes: one that sends
        # media the decoder cannot read must still count toward the retry limit
        self._num_retries = 0
        if self._gemini_model._avatar_session:
            self._gemini_model._avatar_session._push_frame(frame)

    def _on_avatar_audio(self, frame: rtc.AudioFrame) -> None:
        # the session's audio output tracks playout and transcript timing; the audible
        # audio is published with the video by AvatarSession
        mark_avatar_frame(frame)
        self._num_retries = 0
        avatar = self._gemini_model._avatar_session
        speech = is_speech(frame)
        start = avatar_frame_time(frame)
        if not self._avatar_turn_open and start is not None and start < self._avatar_turn_end:
            # the end of the turn that closed: it opens no reply and feeds none, and plays
            # only if that turn was still audible
            self._avatar_onset.clear()
            if avatar:
                avatar._push_frame(frame)
            return
        if (
            self._avatar_closing_gen is not None
            and self._current_generation is not self._avatar_closing_gen
        ):
            # the rest of a turn the server already ended, decoded after the next reply
            # opened: it belongs to the old reply, and must not feed or unmute the new one
            self._avatar_onset.clear()
            if avatar:
                avatar._push_frame(frame)
            return
        held: list[rtc.AudioFrame] = []
        if not speech and not self._avatar_turn_open:
            self._avatar_onset.clear()
        if speech and not self._avatar_turn_open:
            gen = self._current_generation
            if not gen or (gen._done and gen.audio_ch.closed):
                # with transcription off, a reply can be nothing but avatar media, and the
                # media never opens a generation in the receive loop. Unless the agent asked
                # for a reply, it opens one only after a short run of speech: opening a
                # reply interrupts the agent
                requested = (
                    self._pending_generation_fut is not None
                    and not self._pending_generation_fut.done()
                )
                self._avatar_onset.append(frame)
                if avatar:
                    # the avatar mutes frames as they are pushed, and the run is part of the
                    # reply. With no turn open, nothing of an interrupted reply is left to hide
                    avatar._set_audio_muted(False)
                # in samples: a float sum of the frame durations falls short on Python < 3.12
                onset = sum(f.samples_per_channel for f in self._avatar_onset)
                if not requested and onset < round(_AVATAR_SPEECH_ONSET * frame.sample_rate):
                    if avatar:
                        avatar._push_frame(frame)
                    return
                self._avatar_onset.pop()
                self._start_new_generation()
                self._avatar_media_gen = self._current_generation
            # the run's earlier frames were already published, and belong to the reply, also
            # when its transcript opened it in the meantime
            held, self._avatar_onset = self._avatar_onset, []
            self._avatar_turn_open = True
            self._avatar_turn_gen = self._current_generation
        gen = self._current_generation
        if gen and not gen.audio_ch.closed:
            for f in (*held, frame):
                # the idle stream keeps running until the reply's speech starts; that
                # lead-in is not part of the reply's playout
                if (
                    self._avatar_speaking_gen is not gen
                    and self._avatar_interrupted_gen is not gen
                    and (f is not frame or speech)
                ):
                    self._avatar_speaking_gen = gen
                    if avatar:
                        avatar._set_audio_muted(False)
                if self._avatar_speaking_gen is gen:
                    gen.audio_ch.send_nowait(f)
        if avatar:
            avatar._push_frame(frame)
        # a blocking tool called without a sentence opens no turn, and the server waits for
        # its results, which are sent once its audio ends. A non-blocking call's sentence can
        # still follow after a pause
        tool_waits = (
            self._avatar_tool_gen is not None
            and self._opts.tool_behavior != types.Behavior.NON_BLOCKING
        )
        if speech or not (self._avatar_turn_open or tool_waits):
            self._avatar_quiet = 0.0
            return
        self._avatar_quiet += frame.duration
        if self._avatar_quiet >= _AVATAR_QUIET_TIMEOUT:
            self._end_quiet_avatar_turn(start)

    def _on_avatar_decoder_error(self, error: Exception) -> None:
        # the stream carries the reply's audio too and cannot be picked up mid-way, so the
        # session is mute until a new connection starts a new stream
        if not self._session_should_close.is_set():
            self._session_error = error
            self._mark_restart_needed(on_error=True)

    def _close_avatar_turn(self, media_end: float) -> None:
        self._avatar_turn_open = False
        self._avatar_turn_end = max(self._avatar_turn_end, media_end)
        self._avatar_turn_gen = None
        self._avatar_closing_gen = None
        self._avatar_quiet = 0.0
        self._avatar_onset.clear()
        self._avatar_ended_tool_gen = None

    def _end_quiet_avatar_turn(self, media_time: float | None) -> None:
        # Only the server's markers end a turn, and it sends none for a turn it never
        # started. Ends what nothing else would: a reply opened by media alone, and the
        # speech of a tool call whose turn ended without a marker. A reply its transcript
        # opened is left to the server
        gen = self._current_generation
        media_gen = gen is not None and gen is self._avatar_media_gen and not gen._done
        # a tool turn that ended with generation_complete alone left its turn open, and
        # speech in an open turn opens no reply
        stale_turn = (
            self._avatar_turn_open
            and self._avatar_turn_gen is not None
            and self._avatar_turn_gen is self._avatar_ended_tool_gen
        )
        if not media_gen and self._avatar_tool_gen is None and not stale_turn:
            return
        logger.debug("ending a quiet Gemini avatar turn that the server did not end")
        if self._avatar_tool_gen is not None:
            self._close_output_streams(self._avatar_tool_gen)
            self._avatar_tool_gen = None
        if media_gen:
            # called from the decoder, so every frame before this one was dispatched
            self._mark_current_generation_done(drained=True)
        self._close_avatar_turn(media_time if media_time is not None else self._avatar_turn_end)

    def _close_avatar_turn_when_drained(self) -> None:
        assert self._avatar_decoder is not None
        if self._avatar_turn_open:
            self._avatar_closing_gen = self._avatar_turn_gen
        self._avatar_decoder.call_with_media_end_when_drained(self._close_avatar_turn)

    def _end_avatar_media_turn(self, server_content: types.LiveServerContent) -> None:
        gen = self._current_generation
        if gen is None or gen is not self._avatar_media_gen or gen._done:
            return
        self._handle_server_content(server_content, drained=True)

    async def _close_avatar_decoder(self) -> None:
        if self._avatar_decoder:
            decoder, self._avatar_decoder = self._avatar_decoder, None
            await decoder.aclose()

    def _send_message(self, gen: _ResponseGeneration) -> None:
        if not self._realtime_model.capabilities.audio_output:
            gen.audio_ch.close()

        msg_modalities = asyncio.Future[list[Literal["text", "audio"]]]()
        msg_modalities.set_result(
            ["audio", "text"] if self._realtime_model.capabilities.audio_output else ["text"]
        )
        text_stream: AsyncIterable[str] = gen.text_ch
        audio_stream: AsyncIterable[rtc.AudioFrame] = gen.audio_ch
        if self._live1:
            text_stream = _MarksConsumed(gen, gen.text_ch)
            audio_stream = _MarksConsumed(gen, gen.audio_ch)
        gen.message_ch.send_nowait(
            llm.MessageGeneration(
                message_id=gen.message_id,
                text_stream=text_stream,
                audio_stream=audio_stream,
                modalities=msg_modalities,
            )
        )

    def _start_next_message(self) -> None:
        """Stream more speech of the current turn as a new message of the same generation."""
        gen = self._current_generation
        assert gen is not None
        gen._segments.append((gen.message_id, gen.output_text))
        gen.output_text = ""
        gen._extra_content_warned = False
        gen.message_id = utils.shortuuid("GR_")
        gen.text_ch = utils.aio.Chan[str]()
        gen.audio_ch = utils.aio.Chan[rtc.AudioFrame]()
        self._send_message(gen)

    def _handle_server_content(
        self, server_content: types.LiveServerContent, *, drained: bool = False
    ) -> None:
        """`drained` means every avatar frame received before this content was dispatched."""
        current_gen = self._current_generation
        if (
            self._avatar_decoder
            and self._avatar_tool_gen
            and not drained
            and (server_content.generation_complete or server_content.turn_complete)
        ):
            # the end of the turn that called a tool, after the sentence that announced it
            tool_gen, self._avatar_tool_gen = self._avatar_tool_gen, None
            if not server_content.turn_complete:
                self._avatar_ended_tool_gen = tool_gen
            self._avatar_decoder.call_when_drained(
                functools.partial(self._close_output_streams, tool_gen)
            )
        if (
            self._avatar_decoder
            and (not current_gen or current_gen._done)
            and not self._rejected_tool_calls
            and (server_content.generation_complete or server_content.turn_complete)
        ):
            # a reply made only of avatar media opens its generation once its speech decodes
            self._avatar_decoder.call_when_drained(
                functools.partial(self._end_avatar_media_turn, server_content)
            )
            self._end_avatar_turn(server_content, drained=drained)
            return
        if not current_gen:
            if self._rejected_tool_calls:
                logger.debug(
                    "ignoring server content from a rejected tool call turn",
                    extra={
                        "lk.pii.server_content": server_content.model_dump_json(exclude_none=True)
                    },
                )
            else:
                logger.warning("received server content but no active generation")
            return

        forward_model_text = self._forwards_model_text
        if model_turn := server_content.model_turn:
            for part in model_turn.parts or []:
                if part.thought:
                    # bypass reasoning output
                    continue
                if part.text and forward_model_text:
                    current_gen.push_text(part.text)
                if part.inline_data:
                    if current_gen.audio_ch.closed:
                        # generation_complete already closed the audio stream; a turn
                        # should not emit more audio, so drop any late frame
                        if not current_gen._extra_content_warned:
                            current_gen._extra_content_warned = True
                            logger.warning(
                                "Gemini sent audio after generation completed; dropping it"
                            )
                        continue
                    frame_data = part.inline_data.data
                    try:
                        if not isinstance(frame_data, bytes):
                            raise ValueError("frame_data is not bytes")
                        frame = rtc.AudioFrame(
                            data=frame_data,
                            sample_rate=OUTPUT_AUDIO_SAMPLE_RATE,
                            num_channels=OUTPUT_AUDIO_CHANNELS,
                            samples_per_channel=len(frame_data) // (2 * OUTPUT_AUDIO_CHANNELS),
                        )
                        current_gen.audio_ch.send_nowait(frame)
                    except ValueError as e:
                        logger.error(
                            "failed to create audio frame from Gemini response", exc_info=e
                        )

        if input_transcription := server_content.input_transcription:
            text = input_transcription.text
            if text:
                if current_gen.input_transcription == "":
                    # gemini would start with a space, which doesn't make sense
                    # at beginning of the transcript
                    text = text.lstrip()
                current_gen.input_transcription += text
                self.emit(
                    "input_audio_transcription_completed",
                    llm.InputTranscriptionCompleted(
                        item_id=current_gen.input_id,
                        transcript=current_gen.input_transcription,
                        is_final=False,
                        turn_started_at=current_gen._created_timestamp,
                    ),
                )

        if output_transcription := server_content.output_transcription:
            text = output_transcription.text
            if text:
                current_gen.push_text(text)

        if server_content.generation_complete or server_content.turn_complete:
            current_gen._completed_timestamp = time.time()

        # gemini delays turn_complete until it thinks client-side playback finished, so end
        # the output streams on generation_complete instead
        if server_content.generation_complete:
            if self._avatar_decoder and not drained:
                # the reply's last fragments may still be decoding
                self._avatar_decoder.call_when_drained(
                    functools.partial(self._close_output_streams, current_gen)
                )
            else:
                self._close_output_streams(current_gen)

        if server_content.interrupted:
            self._avatar_interrupted_gen = current_gen
            current_gen._interrupted = True
        if server_content.interrupted and not self._pending_generation_fut:
            # interrupt agent if there is no pending user initiated generation
            self._handle_input_speech_started()

        if server_content.turn_complete:
            self._mark_current_generation_done(drained=drained)

        self._end_avatar_turn(server_content, drained=drained)

    def _end_avatar_turn(self, server_content: types.LiveServerContent, *, drained: bool) -> None:
        # the server sends nothing more of a turn after turn_complete, so the next avatar
        # speech starts a new turn, requested or not. An interrupted turn still ends with
        # turn_complete, and until then the server can still send the speech it rendered before
        # it stopped. A drained call repeats content already seen
        if drained or not self._avatar_decoder:
            return
        if server_content.turn_complete:
            self._close_avatar_turn_when_drained()

    def _mark_current_generation_done(
        self, *, drained: bool = False, close_output: bool = True
    ) -> None:
        if not self._current_generation or self._current_generation._done:
            return

        # emit input_speech_stopped event after the generation is done
        self._handle_input_speech_stopped()

        gen = self._current_generation

        # The only way we'd know that the transcription is complete is by when they are
        # done with generation
        if gen.input_transcription:
            self.emit(
                "input_audio_transcription_completed",
                llm.InputTranscriptionCompleted(
                    item_id=gen.input_id,
                    transcript=gen.input_transcription,
                    is_final=True,
                    turn_started_at=gen._created_timestamp,
                ),
            )

            # since gemini doesn't give us a view of the chat history on the server side,
            # we would handle it manually here
            self._chat_ctx.add_message(
                role="user",
                content=gen.input_transcription,
                id=gen.input_id,
            )

        for message_id, text in gen.messages():
            if text:
                self._chat_ctx.add_message(role="assistant", content=text, id=message_id)

        if not close_output:
            pass
        elif self._avatar_decoder and not drained:
            # the reply's last fragments may still be decoding
            self._avatar_decoder.call_when_drained(
                functools.partial(self._close_output_streams, gen)
            )
        else:
            self._close_output_streams(gen)

        gen.function_ch.close()
        gen.message_ch.close()
        gen._done = True
        if lk_google_debug:
            logger.debug("generation done", extra={"lk.pii.generation": str(gen)})
        self._reconnect_if_quiet()

    def _replying(self) -> bool:
        """Whether a reply is in flight: one being generated, or one requested and not started.

        A reconnect drops both: the request went out on the old socket.
        """
        gen = self._current_generation
        fut = self._pending_generation_fut
        return (gen is not None and not gen._done) or (fut is not None and not fut.done())

    def _reconnect_if_quiet(self) -> None:
        if self._reconnect_when_quiet and not self._replying():
            self._session_should_close.set()

    def _close_output_streams(self, gen: _ResponseGeneration) -> None:
        # ends the audio segment and finalizes the output transcript. called on
        # generation_complete (audio/text are done by then) and again at final teardown.
        if not gen.text_ch.closed:
            if self._opts.output_audio_transcription is None:
                # close the text data of transcription synchronizer
                gen.text_ch.send_nowait("")
            gen.text_ch.close()
        if not gen.audio_ch.closed:
            gen.audio_ch.close()

    def _handle_input_speech_started(self) -> None:
        self.emit("input_speech_started", llm.InputSpeechStartedEvent())

    def _handle_input_speech_stopped(self) -> None:
        self.emit(
            "input_speech_stopped",
            llm.InputSpeechStoppedEvent(user_transcription_enabled=False),
        )

    def _reject_tool_calls(self, function_calls: list[types.FunctionCall]) -> None:
        output = "Tool calls are disabled for this turn, respond to the user directly."
        self._send_error_responses(
            [(fnc_call, output) for fnc_call in function_calls], reason="tool_choice='none'"
        )

    def _send_error_responses(
        self, rejected: list[tuple[types.FunctionCall, str]], *, reason: str
    ) -> None:
        """Answer each call with its error output; one rejection toward the loop limit."""
        if not rejected:
            return

        function_calls = [fnc_call for fnc_call, _ in rejected]

        self._rejected_tool_calls += 1
        extra = {"functions": [fnc_call.name for fnc_call in function_calls]}
        if self._rejected_tool_calls > MAX_TOOL_CALL_REJECTIONS:
            # stop responding to break the loop; the user can still interrupt by voice
            if self._rejected_tool_calls == MAX_TOOL_CALL_REJECTIONS + 1:
                logger.error(
                    "model kept calling rejected tools; stopped rejecting calls",
                    extra={
                        **extra,
                        "reason": reason,
                        "max_tool_call_rejections": MAX_TOOL_CALL_REJECTIONS,
                    },
                )
            return

        logger.warning(f"rejecting tool call requested while {reason}", extra=extra)
        responses = [
            create_function_response(
                llm.FunctionCallOutput(
                    name=fnc_call.name or "",
                    call_id=fnc_call.id or "",
                    output=output,
                    is_error=True,
                ),
                vertexai=self._opts.vertexai,
                tool_response_scheduling=self._tool_response_scheduling(),
                send_id=bool(fnc_call.id),
            )
            for fnc_call, output in rejected
        ]
        self._send_client_event(types.LiveClientToolResponse(function_responses=responses))

    def _refuse_unavailable_calls(self, tool_call: types.LiveServerToolCall) -> bool:
        """Refuses calls to declared tools that aren't allowed now, or whose declared
        parameters aren't the current ones (the call's arguments follow the old schema), and
        keeps the rest; returns whether any are left."""
        calls = tool_call.function_calls or []
        refused: list[tuple[types.FunctionCall, str]] = []
        for call in calls:
            if (declared := self._server_tools.get(call.name or "")) is None:
                continue
            if (current := self._allowed_tools.get(call.name or "")) is None:
                refused.append((call, f"The tool '{call.name}' isn't available right now."))
            elif current.signature != declared.signature:
                refused.append(
                    (call, f"The tool '{call.name}' can't be used until the session restarts.")
                )
        if refused:
            self._send_error_responses(refused, reason="the tool isn't available")
            refused_calls = [call for call, _ in refused]
            tool_call.function_calls = [call for call in calls if call not in refused_calls]
        return bool(tool_call.function_calls)

    def _handle_tool_calls(self, tool_call: types.LiveServerToolCall) -> None:
        if not self._current_generation:
            logger.warning("received tool call but no active generation")
            return

        gen = self._current_generation
        calls: list[tuple[str, str, str]] = []
        for fnc_call in tool_call.function_calls or []:
            arguments = json.dumps(fnc_call.args)
            call_id = fnc_call.id
            if not call_id:
                call_id = utils.shortuuid("fnc-call-")
                self._synthetic_call_ids.add(call_id)
            self._open_call_ids.add(call_id)
            calls.append((call_id, fnc_call.name or "", arguments))

            gen.function_ch.send_nowait(
                llm.FunctionCall(
                    call_id=call_id,
                    name=fnc_call.name,
                    arguments=arguments,
                )
            )
        if self._avatar_decoder:
            # The call arrives while the sentence announcing it is still being delivered (on
            # Vertex about 2 s of it), and the server ends the turn after that sentence. The
            # generation keeps its audio and its turn until then, so that speech is part of
            # it and opens no other reply; the reply to the results comes in a new turn
            if self._avatar_tool_gen and self._avatar_tool_gen is not gen:
                self._close_output_streams(self._avatar_tool_gen)
            self._avatar_tool_gen = gen
            self._mark_current_generation_done(close_output=False)
        else:
            self._mark_current_generation_done()

        # mirror the server history, after the turn's messages added above, so the
        # tool results the framework appends to `chat_ctx` keep their calls
        for call_id, name, arguments in calls:
            self._chat_ctx.insert(llm.FunctionCall(call_id=call_id, name=name, arguments=arguments))

    def _handle_tool_call_cancellation(
        self, tool_call_cancellation: types.LiveServerToolCallCancellation
    ) -> None:
        logger.warning(
            "server cancelled tool calls",
            extra={"function_call_ids": tool_call_cancellation.ids},
        )
        self._open_call_ids -= set(tool_call_cancellation.ids or ())

    def _handle_usage_metadata(self, usage_metadata: types.UsageMetadata) -> None:
        current_gen = self._current_generation
        if not current_gen:
            if self._rejected_tool_calls:
                logger.debug("ignoring usage metadata from a rejected tool call turn")
            else:
                logger.warning("no active generation to report metrics for")
            return

        duration = (
            current_gen._completed_timestamp or time.time()
        ) - current_gen._created_timestamp

        def _token_details_map(
            token_details: list[types.ModalityTokenCount] | None,
        ) -> dict[str, int]:
            token_details_map = {"audio_tokens": 0, "text_tokens": 0, "image_tokens": 0}
            if not token_details:
                return token_details_map

            for token_detail in token_details:
                if not token_detail.token_count:
                    continue

                if token_detail.modality == types.MediaModality.AUDIO:
                    token_details_map["audio_tokens"] += token_detail.token_count
                elif token_detail.modality == types.MediaModality.TEXT:
                    token_details_map["text_tokens"] += token_detail.token_count
                elif token_detail.modality == types.MediaModality.IMAGE:
                    token_details_map["image_tokens"] += token_detail.token_count
            return token_details_map

        metrics = RealtimeModelMetrics(
            label=self._realtime_model.label,
            request_id=current_gen.response_id,
            timestamp=current_gen._created_timestamp,
            duration=duration,
            # Gemini has no response-start event; generation creation can be triggered
            # by an input transcript or by the first output packet.
            ttft=-1,
            cancelled=False,
            input_tokens=usage_metadata.prompt_token_count or 0,
            output_tokens=usage_metadata.response_token_count or 0,
            total_tokens=usage_metadata.total_token_count or 0,
            tokens_per_second=(usage_metadata.response_token_count or 0) / duration
            if duration > 0
            else 0,
            input_token_details=RealtimeModelMetrics.InputTokenDetails(
                **_token_details_map(usage_metadata.prompt_tokens_details),
                cached_tokens=sum(
                    token_detail.token_count or 0
                    for token_detail in usage_metadata.cache_tokens_details or []
                ),
                cached_tokens_details=RealtimeModelMetrics.CachedTokenDetails(
                    **_token_details_map(usage_metadata.cache_tokens_details),
                ),
            ),
            output_token_details=RealtimeModelMetrics.OutputTokenDetails(
                **_token_details_map(usage_metadata.response_tokens_details),
            ),
            metadata=Metadata(
                model_name=self._realtime_model.model, model_provider=self._realtime_model.provider
            ),
        )
        self.emit("metrics_collected", metrics)

    def _handle_go_away(self, go_away: types.LiveServerGoAway) -> None:
        logger.warning("Gemini server will disconnect soon", extra={"time_left": go_away.time_left})
        # TODO(dz): this isn't a seamless reconnection just yet
        time_left = _parse_duration(go_away.time_left)
        if not self._replying() or time_left is None:
            self._session_should_close.set()
            return
        # let the reply in flight finish, then reconnect, but before the server cuts the socket
        self._reconnect_when_quiet = True
        if self._go_away_timer is None:
            self._go_away_timer = asyncio.get_running_loop().call_later(
                max(time_left - _GO_AWAY_MARGIN, 0.0), self._session_should_close.set
            )

    def commit_audio(self) -> None:
        logger.warning("commit_audio is not supported by Gemini Realtime API")

    def clear_audio(self) -> None:
        logger.warning("clear_audio is not supported by Gemini Realtime API")

    def _resample_audio(self, frame: rtc.AudioFrame) -> Iterator[rtc.AudioFrame]:
        if self._input_resampler:
            if frame.sample_rate != self._input_resampler._input_rate:
                # input audio changed to a different sample rate
                self._input_resampler = None

        if self._input_resampler is None and (
            frame.sample_rate != INPUT_AUDIO_SAMPLE_RATE
            or frame.num_channels != INPUT_AUDIO_CHANNELS
        ):
            self._input_resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate,
                output_rate=INPUT_AUDIO_SAMPLE_RATE,
                num_channels=INPUT_AUDIO_CHANNELS,
            )

        if self._input_resampler:
            # TODO(long): flush the resampler when the input source is changed
            yield from self._input_resampler.push(frame)
        else:
            yield frame

    def _emit_error(self, error: Exception, recoverable: bool) -> None:
        self.emit(
            "error",
            llm.RealtimeModelError(
                timestamp=time.time(),
                label=self._realtime_model._label,
                error=error,
                recoverable=recoverable,
            ),
        )

    def _is_new_generation(self, resp: types.LiveServerMessage) -> bool:
        if resp.tool_call:
            return True

        if (sc := resp.server_content) and (
            sc.model_turn
            or (
                sc.output_transcription and sc.output_transcription and sc.output_transcription.text
            )
            or (sc.input_transcription and sc.input_transcription and sc.input_transcription.text)
            # or (sc.generation_complete is not None)
            # or (sc.turn_complete is not None)
        ):
            # Some Gemini models send a `generation_complete` event after tool calls, but others do not.
            # We mark the generation as done after a tool call and need to ignore any empty transcriptions or generation_complete events.
            # This prevents new empty generations from starting and interrupting tool execution.
            return True

        return False
