from __future__ import annotations

import asyncio
import base64
import functools
import json
import os
import time
import typing
import weakref
from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from typing import Literal, TypedDict

import numpy as np

from livekit import rtc
from livekit.agents import llm, utils
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
    TimedString,
)
from livekit.agents.utils import audio as audio_utils, is_given
from phonic import AsyncPhonic
from phonic.conversations.socket_client import (
    AsyncConversationsSocketClient,
)
from phonic.core import RequestOptions
from phonic.requests import (
    ConfigOptionsDataRetentionPolicyParams,
    ResponsesToolDefinitionParams,
)
from phonic.types import (
    AddSystemMessagePayload,
    AudioChunkPayload,
    AudioChunkResponsePayload,
    ConfigOptionsInputFormat,
    ConfigOptionsModel,
    ConfigOptionsOutputFormat,
    ConfigPayload,
    GenerateReplyPayload,
    InputTextPayload,
    ResetPayload,
    SayPayload,
    ToolCallInterruptedPayload,
    ToolCallOutputPayload,
    ToolCallPayload,
)

from ..log import logger

PHONIC_SAMPLE_RATES = {
    "pcm_44100": 44100,
    "pcm_24000": 24000,
    "pcm_16000": 16000,
    "pcm_8000": 8000,
    "mulaw_8000": 8000,
}
PHONIC_NUM_CHANNELS = 1

CONVERSATION_HISTORY_PREFIX = (
    "\n\nThis conversation is being continued from an existing conversation. "
    "You are the assistant speaking to the user. "
    "The following is the conversation history:\n"
)
PHONIC_INPUT_FRAME_MS = 20
WS_CLOSE_NORMAL = 1000
TOOL_CALL_OUTPUT_TIMEOUT_MS = 60000


# Phonic's built-in tools, referenced by name in ``phonic_tools``. A configs_for_tools entry for one of
# these carries its built-in config (below) so it is sent to Phonic as an inline object rather than a name.
_BUILT_IN_TOOL_NAMES = frozenset(
    {"choose_not_to_respond", "keypad_input", "natural_conversation_ending"}
)


class PhonicToolConfig(TypedDict, total=False):
    """Per-tool behavior overrides for ``configs_for_tools`` (see README). ``name`` is required;
    every other field is optional and falls back to the plugin default when omitted."""

    name: str
    require_speech_before_tool_call: bool
    forbid_speech_after_tool_call: bool
    forbid_tool_call_after_speech: bool
    allow_tool_chaining: bool
    execution_mode: Literal["sync", "async"]
    wait_for_response: bool  # async tools only
    uninterruptible: bool  # sync tools only
    can_run_during_user_speech: bool
    tool_call_output_timeout_ms: int
    # Built-in tools only (set on the matching ``phonic_tools`` entry):
    respond_after_sec: float  # choose_not_to_respond: seconds to wait before a follow-up (or omit)
    speech_before_tool_call: (
        str  # keypad_input / natural_conversation_ending: required|optional|suppressed
    )


IntelligenceLevel = Literal["standard", "high"]

ObservabilityIntegration = Literal["braintrust"]

PhonicModel = Literal["phonic_v0_5", "phonic_v1", "phonic_v1_1"]


class PronunciationEntry(TypedDict):
    """A single ``{ word, pronunciation }`` entry of ``pronunciation_dictionary``."""

    word: str
    pronunciation: str


class ConfigurationEndpoint(TypedDict, total=False):
    """Endpoint the agent calls to fetch per-conversation configuration. ``url`` is required;
    ``headers`` and ``timeout_ms`` are optional."""

    url: str
    headers: dict[str, str]
    timeout_ms: int


def _check_tool_configs(configs: NotGivenOr[list[PhonicToolConfig]]) -> None:
    """Raise on per-tool option combinations Phonic rejects, which would otherwise end the session."""
    for cfg in configs if is_given(configs) else []:
        name = cfg["name"]
        mode = cfg.get("execution_mode", "sync")
        if cfg.get("wait_for_response") and mode != "async":
            raise ValueError(f"{name}: wait_for_response requires execution_mode='async'")
        if cfg.get("wait_for_response") and cfg.get("allow_tool_chaining"):
            raise ValueError(
                f"{name}: wait_for_response can't be combined with allow_tool_chaining"
            )
        if cfg.get("uninterruptible") and mode != "sync":
            raise ValueError(f"{name}: uninterruptible requires execution_mode='sync'")


def _encode_mulaw(pcm: bytes) -> bytes:
    """Encode 16-bit PCM as 8-bit G.711 mu-law."""
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.int32)
    magnitude = np.minimum(np.abs(samples) - (samples < 0), 32635) + 0x84
    exponent = np.floor(np.log2(magnitude)).astype(np.int32) - 7
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    sign = np.where(samples < 0, 0x80, 0)
    return bytes((~(sign | (exponent << 4) | mantissa) & 0xFF).astype(np.uint8).tobytes())


def _decode_mulaw(data: bytes) -> bytes:
    """Decode 8-bit G.711 mu-law to 16-bit PCM."""
    encoded = ~np.frombuffer(data, dtype=np.uint8).astype(np.int32)
    magnitude = ((((encoded & 0x0F) << 3) + 0x84) << ((encoded >> 4) & 0x07)) - 0x84
    return bytes(np.where(encoded & 0x80, -magnitude, magnitude).astype("<i2").tobytes())


def _to_phonic_tool_definition(
    tool_schema: dict[str, typing.Any],
) -> ResponsesToolDefinitionParams:
    function = tool_schema["function"]
    return {
        "name": function["name"],
        "description": function.get("description") or "",
        "parameters": function["parameters"],
    }


def to_phonic_tool_definitions(
    tool_context: llm.ToolContext,
) -> list[ResponsesToolDefinitionParams]:
    """Convert LiveKit function tools to Phonic Responses API definitions.

    The returned values contain schemas only; the executable callables remain in
    ``tool_context`` for the caller to invoke when Phonic returns a tool call.
    """

    return [
        _to_phonic_tool_definition(tool_schema)
        for tool_schema in tool_context.parse_function_tools("openai", strict=True)
    ]


# Old names of Phonic models. Phonic still accepts them, but documents only the new names.
_RENAMED_MODELS: dict[str, str] = {
    "phonic_v0_5": "phonic-0.5",
    "phonic_v1": "phonic-1",
    "phonic_v1_1": "phonic-1.1",
}


@functools.cache
def _warn_phonic_model_deprecated() -> None:
    logger.warning(
        "the `phonic_model` parameter is deprecated; use `model` instead. When both are set, "
        "`model` is used"
    )


def _resolve_model(
    model: NotGivenOr[ConfigOptionsModel], phonic_model: NotGivenOr[PhonicModel]
) -> NotGivenOr[ConfigOptionsModel]:
    """Fold the deprecated ``phonic_model`` into ``model`` and map old model names to the new ones.

    Any other name is passed through, so new Phonic models work without a plugin release."""
    if is_given(phonic_model):
        _warn_phonic_model_deprecated()
    requested = model if is_given(model) else phonic_model
    return _RENAMED_MODELS.get(requested, requested) if is_given(requested) else NOT_GIVEN


@dataclass
class _RealtimeOptions:
    api_key: str
    phonic_agent: NotGivenOr[str]
    voice: NotGivenOr[str]
    welcome_message: NotGivenOr[str | None]
    generate_welcome_message: NotGivenOr[bool | None]
    project: NotGivenOr[str | None]
    default_language: NotGivenOr[str]
    additional_languages: NotGivenOr[list[str]]
    multilingual_mode: NotGivenOr[Literal["auto", "request"]]
    audio_speed: NotGivenOr[float]
    phonic_tools: NotGivenOr[list[str]]
    boosted_keywords: NotGivenOr[list[str]]
    min_words_to_interrupt: NotGivenOr[int]
    generate_no_input_poke_text: NotGivenOr[bool]
    no_input_poke_sec: NotGivenOr[float]
    no_input_poke_text: NotGivenOr[str]
    no_input_end_conversation_sec: NotGivenOr[float]
    websocket_timeout_sec: NotGivenOr[int]
    intelligence_level: NotGivenOr[IntelligenceLevel]
    model: NotGivenOr[ConfigOptionsModel]
    is_welcome_message_interruptible: NotGivenOr[bool]
    vad_prebuffer_duration_ms: NotGivenOr[int]
    vad_min_speech_duration_ms: NotGivenOr[int]
    vad_min_silence_duration_ms: NotGivenOr[int]
    vad_threshold: NotGivenOr[float]
    enable_assistant_backchannel: NotGivenOr[bool]
    assistant_backchannel_aggressiveness: NotGivenOr[float]
    pronunciation_dictionary: NotGivenOr[list[PronunciationEntry]]
    template_variables: NotGivenOr[dict[str, str]]
    enable_redaction: NotGivenOr[bool]
    enable_watermarking: NotGivenOr[bool]
    mcp_servers: NotGivenOr[list[str]]
    observability_integrations: NotGivenOr[list[ObservabilityIntegration]]
    configuration_endpoint: NotGivenOr[ConfigurationEndpoint | None]
    additional_params: NotGivenOr[dict[str, typing.Any]]
    external_id: NotGivenOr[str]
    data_retention_policy: NotGivenOr[ConfigOptionsDataRetentionPolicyParams]
    external_storage_policy: NotGivenOr[str | None]
    input_format: ConfigOptionsInputFormat
    output_format: ConfigOptionsOutputFormat
    configs_for_tools: NotGivenOr[list[PhonicToolConfig]]
    forbid_speech_after_tool_call: NotGivenOr[list[str]]
    conn_options: APIConnectOptions
    instructions: NotGivenOr[str] = NOT_GIVEN


@dataclass
class _ResponseGeneration:
    message_ch: utils.aio.Chan[llm.MessageGeneration]
    function_ch: utils.aio.Chan[llm.FunctionCall]
    text_ch: utils.aio.Chan[str]
    audio_ch: utils.aio.Chan[rtc.AudioFrame]

    response_id: str
    input_id: str

    input_transcription: str = ""
    output_text: str = ""

    # Running offset (seconds) into the assistant audio stream, used to stamp each
    # text chunk with the time span of the audio it was delivered alongside.
    audio_cursor_sec: float = 0.0

    _created_timestamp: float = field(default_factory=time.time)
    _done: bool = False

    def push_text(self, text: str) -> None:
        if self.output_text:
            self.output_text += text
        else:
            self.output_text = text

        self.text_ch.send_nowait(text)


class RealtimeModel(llm.RealtimeModel):
    def __init__(
        self,
        *,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        phonic_agent: NotGivenOr[str] = NOT_GIVEN,
        voice: NotGivenOr[str] = NOT_GIVEN,
        welcome_message: NotGivenOr[str | None] = NOT_GIVEN,
        generate_welcome_message: NotGivenOr[bool] = NOT_GIVEN,
        project: NotGivenOr[str | None] = NOT_GIVEN,
        default_language: NotGivenOr[str] = NOT_GIVEN,
        additional_languages: NotGivenOr[list[str]] = NOT_GIVEN,
        multilingual_mode: NotGivenOr[Literal["auto", "request"]] = NOT_GIVEN,
        languages: NotGivenOr[list[str]] = NOT_GIVEN,
        audio_speed: NotGivenOr[float] = NOT_GIVEN,
        phonic_tools: NotGivenOr[list[str]] = NOT_GIVEN,
        boosted_keywords: NotGivenOr[list[str]] = NOT_GIVEN,
        min_words_to_interrupt: NotGivenOr[int] = NOT_GIVEN,
        generate_no_input_poke_text: NotGivenOr[bool] = NOT_GIVEN,
        no_input_poke_sec: NotGivenOr[float] = NOT_GIVEN,
        no_input_poke_text: NotGivenOr[str] = NOT_GIVEN,
        no_input_end_conversation_sec: NotGivenOr[float] = NOT_GIVEN,
        websocket_timeout_sec: NotGivenOr[int] = NOT_GIVEN,
        intelligence_level: NotGivenOr[IntelligenceLevel] = NOT_GIVEN,
        model: NotGivenOr[ConfigOptionsModel] = NOT_GIVEN,
        phonic_model: NotGivenOr[PhonicModel] = NOT_GIVEN,
        is_welcome_message_interruptible: NotGivenOr[bool] = NOT_GIVEN,
        vad_prebuffer_duration_ms: NotGivenOr[int] = NOT_GIVEN,
        vad_min_speech_duration_ms: NotGivenOr[int] = NOT_GIVEN,
        vad_min_silence_duration_ms: NotGivenOr[int] = NOT_GIVEN,
        vad_threshold: NotGivenOr[float] = NOT_GIVEN,
        enable_assistant_backchannel: NotGivenOr[bool] = NOT_GIVEN,
        assistant_backchannel_aggressiveness: NotGivenOr[float] = NOT_GIVEN,
        pronunciation_dictionary: NotGivenOr[list[PronunciationEntry]] = NOT_GIVEN,
        template_variables: NotGivenOr[dict[str, str]] = NOT_GIVEN,
        enable_redaction: NotGivenOr[bool] = NOT_GIVEN,
        enable_watermarking: NotGivenOr[bool] = NOT_GIVEN,
        mcp_servers: NotGivenOr[list[str]] = NOT_GIVEN,
        observability_integrations: NotGivenOr[list[ObservabilityIntegration]] = NOT_GIVEN,
        configuration_endpoint: NotGivenOr[ConfigurationEndpoint | None] = NOT_GIVEN,
        additional_params: NotGivenOr[dict[str, typing.Any]] = NOT_GIVEN,
        external_id: NotGivenOr[str] = NOT_GIVEN,
        data_retention_policy: NotGivenOr[ConfigOptionsDataRetentionPolicyParams] = NOT_GIVEN,
        external_storage_policy: NotGivenOr[str | None] = NOT_GIVEN,
        configs_for_tools: NotGivenOr[list[PhonicToolConfig]] = NOT_GIVEN,
        forbid_speech_after_tool_call: NotGivenOr[list[str]] = NOT_GIVEN,
        modalities: NotGivenOr[list[Literal["text", "audio"]]] = NOT_GIVEN,
        input_format: ConfigOptionsInputFormat = "pcm_24000",
        output_format: ConfigOptionsOutputFormat = "pcm_24000",
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Initialize a RealtimeModel for Phonic's Realtime API.

        Args:
            api_key: Phonic API key. If not provided, reads from PHONIC_API_KEY environment variable.
            phonic_agent: Phonic agent to use for the conversation. Options explicitly set
                here will override the agent's default settings.
            voice: Voice ID for agent audio output.
            welcome_message: Message for the agent to say when the conversation starts.
                Ignored when ``generate_welcome_message`` is True.
            generate_welcome_message: When True, the welcome message is automatically generated
                and ``welcome_message`` is ignored.
            project: Project name to use for the conversation.
            default_language: ISO 639-1 default language for recognition and speech.
            additional_languages: Further ISO 639-1 codes the agent may use (must not include
                ``default_language``).
            multilingual_mode: ``\"auto\"`` to detect language per utterance, ``\"request\"`` to
                switch only when the user asks (recommended).
            languages: Deprecated. Use ``default_language`` and ``additional_languages`` instead.
                When both of those are omitted and this is set, ``languages[0]`` is the default
                language and ``languages[1:]`` are additional languages.
            audio_speed: Audio playback speed multiplier.
            phonic_tools: Phonic tool names available to the assistant.
            boosted_keywords: Keywords to boost in speech recognition.
            min_words_to_interrupt: Minimum number of user words required to interrupt the assistant.
            generate_no_input_poke_text: When True, auto-generate poke text when the user is silent.
            no_input_poke_sec: Seconds of silence before sending a poke message.
            no_input_poke_text: Custom poke message text. Ignored when
                ``generate_no_input_poke_text`` is True.
            no_input_end_conversation_sec: Seconds of silence before ending the conversation.
            websocket_timeout_sec: Seconds of inactivity before the Phonic websocket is closed.
            intelligence_level: Model intelligence level, ``"standard"`` or ``"high"``.
            model: Phonic model to use, e.g. ``"phonic-0.5"``, ``"phonic-1"`` or ``"phonic-1.1"``.
                Defaults to the Phonic agent's model, or to Phonic's default model without one.
            phonic_model: Deprecated. Use ``model`` instead. Ignored when ``model`` is also set.
            is_welcome_message_interruptible: When False, the welcome message cannot be
                interrupted by the user.
            vad_prebuffer_duration_ms: Voice-activity-detection prebuffer duration, in milliseconds.
            vad_min_speech_duration_ms: Minimum speech duration for VAD, in milliseconds.
            vad_min_silence_duration_ms: Minimum silence duration for VAD, in milliseconds.
            vad_threshold: Voice-activity-detection threshold.
            enable_assistant_backchannel: When True, the assistant produces backchannel responses
                (e.g. "mm-hmm", "yeah") while the user is speaking.
            assistant_backchannel_aggressiveness: How aggressively the assistant backchannels.
                Only applies when ``enable_assistant_backchannel`` is True.
            pronunciation_dictionary: List of ``{ word, pronunciation }`` entries; words must be unique.
            template_variables: Variables substituted into the system prompt and welcome message.
            enable_redaction: When True, PII/PHI is redacted from transcripts and bleeped from audio
                after the conversation ends.
            enable_watermarking: When True, embeds an inaudible provenance watermark in the agent's
                generated audio. Adds a very small amount of latency.
            mcp_servers: Names of pre-configured MCP servers to make available to the assistant.
                Names must be unique.
            observability_integrations: Names of observability integrations to forward traces to
                (currently ``"braintrust"``).
            configuration_endpoint: When set, the agent calls this endpoint to fetch per-conversation
                configuration options. Pass None to disable.
            additional_params: Additional runtime parameters forwarded to Phonic.
            external_id: Your own identifier for the conversation (e.g. a call or session ID),
                stored on the Phonic conversation so you can look it up later.
            data_retention_policy: When Phonic deletes the conversation's transcripts and audio:
                ``{"zero_data_retention": True}`` to retain nothing, or
                ``{"zero_data_retention": False, "transcripts": {"delete_after_hours": ...},
                "audio_recordings": {"delete_after_hours": ...}}`` (``None`` hours = never delete).
                Defaults to the Phonic agent's policy.
            external_storage_policy: Name of an external storage policy in the project that the
                conversation's transcripts and audio are delivered to (your own bucket). Requires
                zero data retention. Pass None to disable. Defaults to the Phonic agent's policy.
            configs_for_tools: Per-tool behavior overrides, one ``PhonicToolConfig`` per tool
                (keyed by ``name``); omitted fields fall back to the plugin defaults. See the
                README for the available fields.
            forbid_speech_after_tool_call: Deprecated. Use ``configs_for_tools`` with
                ``forbid_speech_after_tool_call`` per tool instead. When set, each listed tool is
                merged into ``configs_for_tools`` as ``forbid_speech_after_tool_call=True`` (an
                explicit ``configs_for_tools`` entry for the same tool takes precedence).
            modalities: ``["text", "audio"]`` (the default) for a voice conversation, or
                ``["text"]`` for a text conversation: user turns arrive as typed text and the
                agent replies in text only, with no audio in either direction.
            input_format: Format of the audio sent to Phonic: ``"pcm_44100"``, ``"pcm_24000"``
                (the default), ``"pcm_16000"``, ``"pcm_8000"`` or ``"mulaw_8000"``.
            output_format: Format of the audio received from Phonic, one of the same values.
            conn_options: Retry/backoff and connection settings.
        """
        modalities = modalities if is_given(modalities) else ["text", "audio"]
        super().__init__(
            capabilities=llm.RealtimeCapabilities(
                message_truncation=False,
                turn_detection=True,
                user_transcription="audio" in modalities,
                auto_tool_reply_generation=True,
                audio_output="audio" in modalities,
                manual_function_calls=False,
                mutable_chat_context=True,
                mutable_instructions=True,
                mutable_tools=True,
                per_response_tool_choice=False,
                supports_say=True,
            )
        )

        api_key = api_key or os.environ.get("PHONIC_API_KEY", NOT_GIVEN)
        if not is_given(api_key):
            raise ValueError(
                "Phonic API key is required. Provide `api_key` or "
                "set PHONIC_API_KEY environment variable."
            )

        if (
            is_given(languages)
            and not is_given(default_language)
            and not is_given(additional_languages)
        ):
            logger.warning(
                "the `languages` parameter is deprecated; use `default_language` and `additional_languages` instead. When both are omitted, "
                "`languages[0]` is the default language and `languages[1:]` are additional languages"
            )
            if languages:
                default_language = languages[0]
            if len(languages) > 1:
                additional_languages = languages[1:]

        self._opts = _RealtimeOptions(
            api_key=api_key,
            phonic_agent=phonic_agent,
            voice=voice,
            welcome_message=welcome_message,
            generate_welcome_message=generate_welcome_message,
            project=project,
            default_language=default_language,
            additional_languages=additional_languages,
            multilingual_mode=multilingual_mode,
            audio_speed=audio_speed,
            phonic_tools=phonic_tools,
            boosted_keywords=boosted_keywords,
            min_words_to_interrupt=min_words_to_interrupt,
            generate_no_input_poke_text=generate_no_input_poke_text,
            no_input_poke_sec=no_input_poke_sec,
            no_input_poke_text=no_input_poke_text,
            no_input_end_conversation_sec=no_input_end_conversation_sec,
            websocket_timeout_sec=websocket_timeout_sec,
            intelligence_level=intelligence_level,
            model=_resolve_model(model, phonic_model),
            is_welcome_message_interruptible=is_welcome_message_interruptible,
            vad_prebuffer_duration_ms=vad_prebuffer_duration_ms,
            vad_min_speech_duration_ms=vad_min_speech_duration_ms,
            vad_min_silence_duration_ms=vad_min_silence_duration_ms,
            vad_threshold=vad_threshold,
            enable_assistant_backchannel=enable_assistant_backchannel,
            assistant_backchannel_aggressiveness=assistant_backchannel_aggressiveness,
            pronunciation_dictionary=pronunciation_dictionary,
            template_variables=template_variables,
            enable_redaction=enable_redaction,
            enable_watermarking=enable_watermarking,
            mcp_servers=mcp_servers,
            observability_integrations=observability_integrations,
            configuration_endpoint=configuration_endpoint,
            additional_params=additional_params,
            external_id=external_id,
            data_retention_policy=data_retention_policy,
            external_storage_policy=external_storage_policy,
            input_format=input_format,
            output_format=output_format,
            configs_for_tools=configs_for_tools,
            forbid_speech_after_tool_call=forbid_speech_after_tool_call,
            conn_options=conn_options,
        )

        _check_tool_configs(configs_for_tools)
        for fmt in (input_format, output_format):
            if fmt not in PHONIC_SAMPLE_RATES:
                raise ValueError(
                    f"unsupported audio format {fmt!r}, use one of {list(PHONIC_SAMPLE_RATES)}"
                )
        # Phonic rejects this combination at conversation start. A policy inherited from the Phonic
        # agent is only known server-side, so this catches the case where both are passed here.
        if (
            is_given(external_storage_policy)
            and external_storage_policy is not None
            and is_given(data_retention_policy)
            and not data_retention_policy["zero_data_retention"]
        ):
            raise ValueError(
                "external_storage_policy requires data_retention_policy with zero_data_retention=True"
            )

        if is_given(forbid_speech_after_tool_call):
            logger.warning(
                "`forbid_speech_after_tool_call` is deprecated and will be removed in a future "
                "release; set `forbid_speech_after_tool_call` per tool via `configs_for_tools` "
                "instead"
            )

        self._sessions = weakref.WeakSet[RealtimeSession]()

    @property
    def model(self) -> str:
        return self._opts.model if is_given(self._opts.model) else "phonic"

    @property
    def provider(self) -> str:
        return "phonic"

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        # disabling server-side turn detection is unsupported (can_disable_turn_detection=False)
        sess = RealtimeSession(self)
        self._sessions.add(sess)
        return sess

    def update_options(
        self,
        *,
        phonic_agent: NotGivenOr[str] = NOT_GIVEN,
        voice: NotGivenOr[str] = NOT_GIVEN,
        welcome_message: NotGivenOr[str | None] = NOT_GIVEN,
        generate_welcome_message: NotGivenOr[bool | None] = NOT_GIVEN,
        project: NotGivenOr[str | None] = NOT_GIVEN,
        default_language: NotGivenOr[str] = NOT_GIVEN,
        additional_languages: NotGivenOr[list[str]] = NOT_GIVEN,
        multilingual_mode: NotGivenOr[Literal["auto", "request"]] = NOT_GIVEN,
        audio_speed: NotGivenOr[float] = NOT_GIVEN,
        phonic_tools: NotGivenOr[list[str]] = NOT_GIVEN,
        boosted_keywords: NotGivenOr[list[str]] = NOT_GIVEN,
        min_words_to_interrupt: NotGivenOr[int] = NOT_GIVEN,
        generate_no_input_poke_text: NotGivenOr[bool] = NOT_GIVEN,
        no_input_poke_sec: NotGivenOr[float] = NOT_GIVEN,
        no_input_poke_text: NotGivenOr[str] = NOT_GIVEN,
        no_input_end_conversation_sec: NotGivenOr[float] = NOT_GIVEN,
        websocket_timeout_sec: NotGivenOr[int] = NOT_GIVEN,
        intelligence_level: NotGivenOr[IntelligenceLevel] = NOT_GIVEN,
        model: NotGivenOr[ConfigOptionsModel] = NOT_GIVEN,
        phonic_model: NotGivenOr[PhonicModel] = NOT_GIVEN,
        is_welcome_message_interruptible: NotGivenOr[bool] = NOT_GIVEN,
        vad_prebuffer_duration_ms: NotGivenOr[int] = NOT_GIVEN,
        vad_min_speech_duration_ms: NotGivenOr[int] = NOT_GIVEN,
        vad_min_silence_duration_ms: NotGivenOr[int] = NOT_GIVEN,
        vad_threshold: NotGivenOr[float] = NOT_GIVEN,
        enable_assistant_backchannel: NotGivenOr[bool] = NOT_GIVEN,
        assistant_backchannel_aggressiveness: NotGivenOr[float] = NOT_GIVEN,
        pronunciation_dictionary: NotGivenOr[list[PronunciationEntry]] = NOT_GIVEN,
        template_variables: NotGivenOr[dict[str, str]] = NOT_GIVEN,
        enable_redaction: NotGivenOr[bool] = NOT_GIVEN,
        enable_watermarking: NotGivenOr[bool] = NOT_GIVEN,
        mcp_servers: NotGivenOr[list[str]] = NOT_GIVEN,
        observability_integrations: NotGivenOr[list[ObservabilityIntegration]] = NOT_GIVEN,
        configuration_endpoint: NotGivenOr[ConfigurationEndpoint | None] = NOT_GIVEN,
        additional_params: NotGivenOr[dict[str, typing.Any]] = NOT_GIVEN,
        configs_for_tools: NotGivenOr[list[PhonicToolConfig]] = NOT_GIVEN,
        forbid_speech_after_tool_call: NotGivenOr[list[str]] = NOT_GIVEN,
    ) -> None:
        """Change Phonic config fields on the active session(s) mid-conversation (e.g. switch
        ``default_language`` when advancing to the next task). Only the fields you pass are changed;
        each is applied immediately via a Phonic ``reset``.

        When ``default_language`` changes and ``additional_languages`` isn't passed, the previous
        default is rotated into ``additional_languages`` (and the new default removed) so the
        language set stays intact — the API rejects a default that also appears there."""
        _check_tool_configs(configs_for_tools)
        model = _resolve_model(model, phonic_model)
        for sess in self._sessions:
            sess.update_options(
                phonic_agent=phonic_agent,
                voice=voice,
                welcome_message=welcome_message,
                generate_welcome_message=generate_welcome_message,
                project=project,
                default_language=default_language,
                additional_languages=additional_languages,
                multilingual_mode=multilingual_mode,
                audio_speed=audio_speed,
                phonic_tools=phonic_tools,
                boosted_keywords=boosted_keywords,
                min_words_to_interrupt=min_words_to_interrupt,
                generate_no_input_poke_text=generate_no_input_poke_text,
                no_input_poke_sec=no_input_poke_sec,
                no_input_poke_text=no_input_poke_text,
                no_input_end_conversation_sec=no_input_end_conversation_sec,
                websocket_timeout_sec=websocket_timeout_sec,
                intelligence_level=intelligence_level,
                model=model,
                is_welcome_message_interruptible=is_welcome_message_interruptible,
                vad_prebuffer_duration_ms=vad_prebuffer_duration_ms,
                vad_min_speech_duration_ms=vad_min_speech_duration_ms,
                vad_min_silence_duration_ms=vad_min_silence_duration_ms,
                vad_threshold=vad_threshold,
                enable_assistant_backchannel=enable_assistant_backchannel,
                assistant_backchannel_aggressiveness=assistant_backchannel_aggressiveness,
                pronunciation_dictionary=pronunciation_dictionary,
                template_variables=template_variables,
                enable_redaction=enable_redaction,
                enable_watermarking=enable_watermarking,
                mcp_servers=mcp_servers,
                observability_integrations=observability_integrations,
                configuration_endpoint=configuration_endpoint,
                additional_params=additional_params,
                configs_for_tools=configs_for_tools,
                forbid_speech_after_tool_call=forbid_speech_after_tool_call,
            )

    async def aclose(self) -> None:
        pass


class RealtimeSession(llm.RealtimeSession):
    def __init__(self, realtime_model: RealtimeModel) -> None:
        super().__init__(realtime_model)
        self._opts = realtime_model._opts
        self._tools = llm.ToolContext.empty()
        self._chat_ctx = llm.ChatContext.empty()

        self._input_sample_rate = PHONIC_SAMPLE_RATES[self._opts.input_format]
        self._output_sample_rate = PHONIC_SAMPLE_RATES[self._opts.output_format]
        self._bstream = audio_utils.AudioByteStream(
            sample_rate=self._input_sample_rate,
            num_channels=PHONIC_NUM_CHANNELS,
            samples_per_channel=self._input_sample_rate * PHONIC_INPUT_FRAME_MS // 1000,
        )
        self._input_resampler: rtc.AudioResampler | None = None
        self._input_resampler_rate: int | None = None

        self._client = AsyncPhonic(
            api_key=self._opts.api_key,
            # resume the same conversation after an abnormal disconnect (1006/1012)
            reconnect_conversation_on_abnormal_disconnect=True,
        )

        self._socket: AsyncConversationsSocketClient | None = None
        self._socket_ctx: typing.AsyncContextManager[AsyncConversationsSocketClient] | None = None
        self._send_ch = utils.aio.Chan[AudioChunkPayload]()
        self._main_atask = asyncio.create_task(self._main_task(), name="phonic-realtime-session")

        self._current_generation: _ResponseGeneration | None = None
        self._conversation_id: str | None = None

        self._session_should_close = asyncio.Event()
        self._session_lock = asyncio.Lock()

        self._generate_reply_task: asyncio.Task[None] | None = None
        self._options_reset_task: asyncio.Task[None] | None = None
        self._pending_generate_reply_fut: asyncio.Future[llm.GenerationCreatedEvent] | None = None
        self._instructions_ready = asyncio.Event()
        self._tools_ready = asyncio.Event()
        self._ready_to_start = asyncio.Event()
        self._config_sent = False
        self._pending_tool_call_ids: set[str] = set()
        self._tool_definitions: list[dict] = []
        self._configs_for_tools: dict[str, PhonicToolConfig] = {}
        self._system_prompt_postfix: str = ""
        self._pending_user_text: str | None = None

    async def _close_active_session(self) -> None:
        async with self._session_lock:
            if self._socket_ctx:
                try:
                    await self._socket_ctx.__aexit__(None, None, None)
                except Exception as e:
                    logger.warning("failed to close Phonic socket", exc_info=e)
                finally:
                    self._socket = None
                    self._socket_ctx = None

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._chat_ctx.copy()

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools.copy()

    async def update_instructions(self, instructions: str) -> None:
        if self._config_sent:
            logger.warning(
                "update_instructions called after config was already sent. "
                "Phonic does not support updating instructions mid-session"
            )
            return
        self._opts.instructions = instructions
        self._instructions_ready.set()

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        if not self._config_sent:
            messages = [
                item
                for item in chat_ctx.items
                if isinstance(item, llm.ChatMessage)
                and item.raw_text_content
                and item.raw_text_content.strip()
            ]
            if messages:
                turn_history = self._build_turn_history(chat_ctx)
                if turn_history:
                    logger.debug(
                        "update_chat_ctx called with messages prior to config being sent to "
                        "Phonic. Including conversation state in system instructions"
                    )
                    self._system_prompt_postfix = CONVERSATION_HISTORY_PREFIX + turn_history
                self._chat_ctx = chat_ctx.copy()
            return

        diff_ops = llm.utils.compute_chat_ctx_diff(self._chat_ctx, chat_ctx)
        sent_tool_call_output = False
        sent_system_message = False
        forbid_speech = False
        open_reply_turn = False
        buffered_user_text = False
        last_item_id = chat_ctx.items[-1].id if chat_ctx.items else None

        for _, item_id in diff_ops.to_create:
            item = chat_ctx.get_by_id(item_id)
            if item is None:
                continue

            if (
                isinstance(item, llm.FunctionCallOutput)
                and item.call_id in self._pending_tool_call_ids
            ):
                self._pending_tool_call_ids.remove(item.call_id)
                logger.info(
                    "sending tool call output",
                    extra={"tool_name": item.name, "call_id": item.call_id},
                )
                if self._socket:
                    await self._socket.send_tool_call_output(
                        ToolCallOutputPayload(
                            tool_call_id=item.call_id,
                            output=str(item.output),
                        )
                    )
                    sent_tool_call_output = True
                    cfg = self._configs_for_tools.get(item.name or "", {})
                    # the tool forbids speech after its call, or the result wants no reply
                    if cfg.get("forbid_speech_after_tool_call", False) or not item.reply_required:
                        forbid_speech = True
                    # Only a sync tool's reply starts right away. The agent may still be talking
                    # when an async tool's output arrives, and opening a turn now would cut it off,
                    # so that reply's turn opens on assistant_started_speaking.
                    if cfg.get("execution_mode", "sync") == "sync":
                        open_reply_turn = True

            if isinstance(item, llm.ChatMessage) and item.role in ("system", "developer"):
                text = item.raw_text_content
                if text:
                    logger.debug(
                        "sending add system message", extra={"lk.pii.system_message": text}
                    )
                    if self._socket:
                        await self._socket.send_add_system_message(
                            AddSystemMessagePayload(system_message=text)
                        )
                        sent_system_message = True

            # Only treat a user message as text input when it's appended at the tail of the context.
            if (
                isinstance(item, llm.ChatMessage)
                and item.role == "user"
                and item_id == last_item_id
            ):
                text = item.raw_text_content
                if text:
                    logger.info("received user text input", extra={"lk.pii.text": text})
                    self._pending_user_text = text
                    buffered_user_text = True

        self._chat_ctx = chat_ctx.copy()

        if not sent_tool_call_output and not sent_system_message and not buffered_user_text:
            logger.warning(
                "update_chat_ctx called but no new tool call outputs to send. "
                "Phonic does not support general chat context updates"
            )
        # Skip opening a new assistant turn when the tool forbids speech after its call:
        # Phonic will not speak, so the generation would otherwise dangle open (never
        # receiving audio nor a finished-speaking event) until the handoff reset / aclose.
        if open_reply_turn and not forbid_speech:
            self._start_new_assistant_turn()

    def _serialize_tools(self) -> list[dict]:
        tool_definitions: list[dict] = []
        for tool_schema in self._tools.parse_function_tools("openai", strict=True):
            cfg = self._configs_for_tools.get(tool_schema["function"]["name"], {})
            tool_definitions.append(
                {
                    "type": "custom_websocket",
                    "tool_schema": tool_schema,
                    "execution_mode": cfg.get("execution_mode", "sync"),
                    "wait_for_response": cfg.get("wait_for_response", False),
                    "tool_call_output_timeout_ms": cfg.get(
                        "tool_call_output_timeout_ms", TOOL_CALL_OUTPUT_TIMEOUT_MS
                    ),
                    # fixed, not configurable: the plugin does not support tool calls during
                    # agent speech
                    "wait_for_speech_before_tool_call": True,
                    "require_speech_before_tool_call": cfg.get(
                        "require_speech_before_tool_call", False
                    ),
                    "allow_tool_chaining": cfg.get("allow_tool_chaining", False),
                    "forbid_speech_after_tool_call": cfg.get(
                        "forbid_speech_after_tool_call", False
                    ),
                    "forbid_tool_call_after_speech": cfg.get(
                        "forbid_tool_call_after_speech", False
                    ),
                    "uninterruptible": cfg.get("uninterruptible", False),
                    "can_run_during_user_speech": cfg.get("can_run_during_user_speech", False),
                }
            )
        return tool_definitions

    def _rebuild_tool_definitions(self) -> None:
        """Rebuild the per-tool config map and serialized tool definitions from the current options
        and tools. Call after tools or tool-related config (configs_for_tools /
        forbid_speech_after_tool_call / phonic_tools) change."""
        self._configs_for_tools = {
            c["name"]: c
            for c in (
                self._opts.configs_for_tools if is_given(self._opts.configs_for_tools) else []
            )
        }
        # Deprecated: fold forbid_speech_after_tool_call (list of tool names) into the per-tool
        # configs; an explicit configs_for_tools entry for the same tool wins.
        if is_given(self._opts.forbid_speech_after_tool_call):
            for name in self._opts.forbid_speech_after_tool_call:
                cfg = self._configs_for_tools.get(name)
                if cfg is None:
                    self._configs_for_tools[name] = {
                        "name": name,
                        "forbid_speech_after_tool_call": True,
                    }
                elif "forbid_speech_after_tool_call" not in cfg:
                    self._configs_for_tools[name] = typing.cast(
                        PhonicToolConfig, {**cfg, "forbid_speech_after_tool_call": True}
                    )
        self._tool_definitions = self._serialize_tools()

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        if self._config_sent:
            logger.warning(
                "update_tools called after config was already sent. "
                "Phonic does not support updating tools mid-session"
            )
            return

        self._tools = llm.ToolContext(tools)
        self._rebuild_tool_definitions()
        self._tools_ready.set()

    async def _update_session(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        chat_ctx: NotGivenOr[llm.ChatContext] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> None:
        # Before the initial config is sent, fall back to the default per-field
        # dispatch (update_instructions / update_chat_ctx / update_tools) so the
        # first config is assembled the usual way.
        if not self._config_sent:
            await super()._update_session(instructions=instructions, chat_ctx=chat_ctx, tools=tools)
            return

        await self._ready_to_start.wait()
        if self._session_should_close.is_set():
            return

        # Close any active generation before swapping in the new context so a partial
        # response from the outgoing agent isn't appended to the new chat_ctx. A reset also
        # starts a fresh turn on the (reused) connection. Drop any buffered user text too so
        # it doesn't leak into a generate_reply under the new agent's config.
        self._close_current_generation(interrupted=True)
        self._pending_user_text = None

        if is_given(instructions):
            self._opts.instructions = instructions
        if is_given(tools):
            self._tools = llm.ToolContext(tools)
            self._tool_definitions = self._serialize_tools()
        if is_given(chat_ctx):
            self._chat_ctx = chat_ctx.copy()

        await self._send_mid_session_reset()

    async def _send_mid_session_reset(self) -> None:
        """Rebuild the Phonic config from the current options, instructions, tools and conversation
        history and send a ``reset`` so a mid-session change (an Agent handoff via
        :meth:`_update_session` or a config change via :meth:`update_options`) takes effect. No-op if
        the socket isn't open yet."""
        system_prompt = self._opts.instructions if is_given(self._opts.instructions) else ""
        turn_history = self._build_turn_history(self._chat_ctx)
        if turn_history:
            system_prompt += CONVERSATION_HISTORY_PREFIX + turn_history

        if self._socket:
            logger.info("sending mid-session reset to Phonic")
            config_options = self._build_config_options(
                system_prompt=system_prompt,
                tools_payload=self._build_tools_payload(),
            )
            await self._socket.send_reset(ResetPayload(config=config_options))

    def _serialize_phonic_tool(self, name: str) -> dict | str:
        """A phonic_tools entry: an inline built-in object when it's a built-in with a config in
        configs_for_tools (so respond_after_sec / speech_before_tool_call reach Phonic), else the bare
        name (which uses the tool's default config)."""
        if name not in _BUILT_IN_TOOL_NAMES:
            return name
        cfg = self._configs_for_tools.get(name, {})
        if name == "choose_not_to_respond":
            if "respond_after_sec" not in cfg:
                return name
            tool_config: dict = {"respond_after_sec": cfg["respond_after_sec"]}
        else:  # keypad_input, natural_conversation_ending
            if "speech_before_tool_call" not in cfg:
                return name
            tool_config = {"speech_before_tool_call": cfg["speech_before_tool_call"]}
        return {"type": "built_in", "name": name, "tool_config": tool_config}

    def _build_tools_payload(self) -> list[dict | str]:
        tools_payload: list[dict | str] = []
        if is_given(self._opts.phonic_tools) and self._opts.phonic_tools:
            tools_payload.extend(
                self._serialize_phonic_tool(name) for name in self._opts.phonic_tools
            )
        tools_payload.extend(self._tool_definitions)
        return tools_payload

    def _build_turn_history(self, chat_ctx: llm.ChatContext) -> str:
        messages = [
            item
            for item in chat_ctx.items
            if isinstance(item, llm.ChatMessage)
            and item.raw_text_content
            and item.raw_text_content.strip()
        ]
        return "\n".join(f"{m.role}: {m.raw_text_content}" for m in messages)

    def _build_config_options(
        self, *, system_prompt: str, tools_payload: list[dict | str]
    ) -> dict[str, typing.Any]:
        options = {
            "agent": self._opts.phonic_agent,
            "project": self._opts.project,
            "welcome_message": self._opts.welcome_message,
            "generate_welcome_message": self._opts.generate_welcome_message,
            "system_prompt": system_prompt,
            "voice_id": self._opts.voice,
            "input_format": self._opts.input_format,
            "output_format": self._opts.output_format,
            "stream_ahead_of_real_time": True,
            "default_language": self._opts.default_language,
            "additional_languages": self._opts.additional_languages,
            "multilingual_mode": self._opts.multilingual_mode,
            "audio_speed": self._opts.audio_speed,
            "tools": tools_payload if len(tools_payload) > 0 else NOT_GIVEN,
            "boosted_keywords": self._opts.boosted_keywords,
            "min_words_to_interrupt": self._opts.min_words_to_interrupt,
            "generate_no_input_poke_text": self._opts.generate_no_input_poke_text,
            "no_input_poke_sec": self._opts.no_input_poke_sec,
            "no_input_poke_text": self._opts.no_input_poke_text,
            "no_input_end_conversation_sec": self._opts.no_input_end_conversation_sec,
            "websocket_timeout_sec": self._opts.websocket_timeout_sec,
            "intelligence_level": self._opts.intelligence_level,
            "model": self._opts.model,
            "is_welcome_message_interruptible": self._opts.is_welcome_message_interruptible,
            "vad_prebuffer_duration_ms": self._opts.vad_prebuffer_duration_ms,
            "vad_min_speech_duration_ms": self._opts.vad_min_speech_duration_ms,
            "vad_min_silence_duration_ms": self._opts.vad_min_silence_duration_ms,
            "vad_threshold": self._opts.vad_threshold,
            "enable_assistant_backchannel": self._opts.enable_assistant_backchannel,
            "assistant_backchannel_aggressiveness": self._opts.assistant_backchannel_aggressiveness,
            "pronunciation_dictionary": self._opts.pronunciation_dictionary,
            "template_variables": self._opts.template_variables,
            "enable_redaction": self._opts.enable_redaction,
            "enable_watermarking": self._opts.enable_watermarking,
            "mcp_servers": self._opts.mcp_servers,
            "observability_integrations": self._opts.observability_integrations,
            "configuration_endpoint": self._opts.configuration_endpoint,
            "additional_params": self._opts.additional_params,
            "external_id": self._opts.external_id,
            "data_retention_policy": self._opts.data_retention_policy,
            "external_storage_policy": self._opts.external_storage_policy,
        }
        modality = "speech" if self._realtime_model.capabilities.audio_output else "text"
        options["input_modality"] = modality
        options["output_modality"] = modality
        # Filter out NOT_GIVEN values
        return {k: v for k, v in options.items() if v is not NOT_GIVEN}

    def update_options(
        self,
        *,
        tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN,
        phonic_agent: NotGivenOr[str] = NOT_GIVEN,
        voice: NotGivenOr[str] = NOT_GIVEN,
        welcome_message: NotGivenOr[str | None] = NOT_GIVEN,
        generate_welcome_message: NotGivenOr[bool | None] = NOT_GIVEN,
        project: NotGivenOr[str | None] = NOT_GIVEN,
        default_language: NotGivenOr[str] = NOT_GIVEN,
        additional_languages: NotGivenOr[list[str]] = NOT_GIVEN,
        multilingual_mode: NotGivenOr[Literal["auto", "request"]] = NOT_GIVEN,
        audio_speed: NotGivenOr[float] = NOT_GIVEN,
        phonic_tools: NotGivenOr[list[str]] = NOT_GIVEN,
        boosted_keywords: NotGivenOr[list[str]] = NOT_GIVEN,
        min_words_to_interrupt: NotGivenOr[int] = NOT_GIVEN,
        generate_no_input_poke_text: NotGivenOr[bool] = NOT_GIVEN,
        no_input_poke_sec: NotGivenOr[float] = NOT_GIVEN,
        no_input_poke_text: NotGivenOr[str] = NOT_GIVEN,
        no_input_end_conversation_sec: NotGivenOr[float] = NOT_GIVEN,
        websocket_timeout_sec: NotGivenOr[int] = NOT_GIVEN,
        intelligence_level: NotGivenOr[IntelligenceLevel] = NOT_GIVEN,
        model: NotGivenOr[ConfigOptionsModel] = NOT_GIVEN,
        phonic_model: NotGivenOr[PhonicModel] = NOT_GIVEN,
        is_welcome_message_interruptible: NotGivenOr[bool] = NOT_GIVEN,
        vad_prebuffer_duration_ms: NotGivenOr[int] = NOT_GIVEN,
        vad_min_speech_duration_ms: NotGivenOr[int] = NOT_GIVEN,
        vad_min_silence_duration_ms: NotGivenOr[int] = NOT_GIVEN,
        vad_threshold: NotGivenOr[float] = NOT_GIVEN,
        enable_assistant_backchannel: NotGivenOr[bool] = NOT_GIVEN,
        assistant_backchannel_aggressiveness: NotGivenOr[float] = NOT_GIVEN,
        pronunciation_dictionary: NotGivenOr[list[PronunciationEntry]] = NOT_GIVEN,
        template_variables: NotGivenOr[dict[str, str]] = NOT_GIVEN,
        enable_redaction: NotGivenOr[bool] = NOT_GIVEN,
        enable_watermarking: NotGivenOr[bool] = NOT_GIVEN,
        mcp_servers: NotGivenOr[list[str]] = NOT_GIVEN,
        observability_integrations: NotGivenOr[list[ObservabilityIntegration]] = NOT_GIVEN,
        configuration_endpoint: NotGivenOr[ConfigurationEndpoint | None] = NOT_GIVEN,
        additional_params: NotGivenOr[dict[str, typing.Any]] = NOT_GIVEN,
        configs_for_tools: NotGivenOr[list[PhonicToolConfig]] = NOT_GIVEN,
        forbid_speech_after_tool_call: NotGivenOr[list[str]] = NOT_GIVEN,
    ) -> None:
        # tool_choice is the base update_options param (the framework sends it every turn); Phonic
        # does not support it and ignores it. Every other field is an optional config change.
        changes: dict[str, typing.Any] = {
            name: value
            for name, value in (
                ("phonic_agent", phonic_agent),
                ("voice", voice),
                ("welcome_message", welcome_message),
                ("generate_welcome_message", generate_welcome_message),
                ("project", project),
                ("default_language", default_language),
                ("additional_languages", additional_languages),
                ("multilingual_mode", multilingual_mode),
                ("audio_speed", audio_speed),
                ("phonic_tools", phonic_tools),
                ("boosted_keywords", boosted_keywords),
                ("min_words_to_interrupt", min_words_to_interrupt),
                ("generate_no_input_poke_text", generate_no_input_poke_text),
                ("no_input_poke_sec", no_input_poke_sec),
                ("no_input_poke_text", no_input_poke_text),
                ("no_input_end_conversation_sec", no_input_end_conversation_sec),
                ("websocket_timeout_sec", websocket_timeout_sec),
                ("intelligence_level", intelligence_level),
                ("model", _resolve_model(model, phonic_model)),
                ("is_welcome_message_interruptible", is_welcome_message_interruptible),
                ("vad_prebuffer_duration_ms", vad_prebuffer_duration_ms),
                ("vad_min_speech_duration_ms", vad_min_speech_duration_ms),
                ("vad_min_silence_duration_ms", vad_min_silence_duration_ms),
                ("vad_threshold", vad_threshold),
                ("enable_assistant_backchannel", enable_assistant_backchannel),
                ("assistant_backchannel_aggressiveness", assistant_backchannel_aggressiveness),
                ("pronunciation_dictionary", pronunciation_dictionary),
                ("template_variables", template_variables),
                ("enable_redaction", enable_redaction),
                ("enable_watermarking", enable_watermarking),
                ("mcp_servers", mcp_servers),
                ("observability_integrations", observability_integrations),
                ("configuration_endpoint", configuration_endpoint),
                ("additional_params", additional_params),
                ("configs_for_tools", configs_for_tools),
                ("forbid_speech_after_tool_call", forbid_speech_after_tool_call),
            )
            if is_given(value)
        }
        if not changes:
            return
        _check_tool_configs(configs_for_tools)

        # Rotate the previous default into additional_languages when switching default_language so
        # it stays usable (and drop the new default, which the API forbids there), unless the caller
        # set additional_languages explicitly.
        new_default_language = changes.get("default_language")
        if (
            new_default_language is not None
            and new_default_language != self._opts.default_language
            and "additional_languages" not in changes
        ):
            previous_default_language = self._opts.default_language
            merged = (
                [previous_default_language] if is_given(previous_default_language) else []
            ) + (
                list(self._opts.additional_languages)
                if is_given(self._opts.additional_languages)
                else []
            )
            deduped: list[str] = []
            for lang in merged:
                if lang != new_default_language and lang not in deduped:
                    deduped.append(lang)
            changes["additional_languages"] = deduped

        changed = False
        for name, value in changes.items():
            if getattr(self._opts, name) != value:
                setattr(self._opts, name, value)
                changed = True

        if not changed:
            return

        # Tool-related fields are cached in _configs_for_tools/_tool_definitions; rebuild them so the
        # reset carries the new tool behavior rather than the previously-serialized one.
        if changes.keys() & {"configs_for_tools", "forbid_speech_after_tool_call", "phonic_tools"}:
            self._rebuild_tool_definitions()

        if not self._config_sent:
            return

        # update_options is synchronous; coalesce into a single background reset (the options are
        # already applied, so the latest reset carries them).
        if self._options_reset_task and not self._options_reset_task.done():
            self._options_reset_task.cancel()
        self._options_reset_task = asyncio.create_task(
            self._apply_options_reset(), name="phonic-options-reset"
        )

    async def _apply_options_reset(self) -> None:
        await self._ready_to_start.wait()
        if self._session_should_close.is_set():
            return
        self._close_current_generation(interrupted=True)
        self._pending_user_text = None
        await self._send_mid_session_reset()

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        # Audio pushed before the config is sent waits in _send_ch, which _send_task drains right
        # after the config. Phonic queues audio that arrives after the config until the conversation
        # is ready, so nothing the caller says at startup is lost.
        if (
            not self._realtime_model.capabilities.audio_output
            or self._session_should_close.is_set()
            or self._main_atask.done()
        ):
            return

        for f in self._resample_audio(frame):
            for nf in self._bstream.write(f.data.tobytes()):
                audio_bytes = nf.data.tobytes()
                if self._opts.input_format == "mulaw_8000":
                    audio_bytes = _encode_mulaw(audio_bytes)
                b64_audio = base64.b64encode(audio_bytes).decode("utf-8")
                self._send_ch.send_nowait(AudioChunkPayload(audio=b64_audio))

    def push_video(self, frame: rtc.VideoFrame) -> None:
        logger.warning("push_video is not supported by the Phonic realtime model")

    def say(
        self,
        text: str | AsyncIterable[str],
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        if self._generate_reply_task and not self._generate_reply_task.done():
            self._generate_reply_task.cancel()
        self._generate_reply_task = asyncio.create_task(self._send_say(text), name="phonic-say")

        self._close_current_generation(interrupted=False)

        # say() speaks explicit text and never consumes buffered user text, so any
        # text pending from update_chat_ctx is dropped here rather than left to leak
        # into a later generate_reply.
        self._pending_user_text = None

        if self._pending_generate_reply_fut and not self._pending_generate_reply_fut.done():
            self._pending_generate_reply_fut.cancel()

        fut = asyncio.Future[llm.GenerationCreatedEvent]()
        self._pending_generate_reply_fut = fut

        def _on_timeout() -> None:
            if not fut.done():
                fut.set_exception(llm.RealtimeError("say() timed out."))

        handle = asyncio.get_event_loop().call_later(10.0, _on_timeout)
        fut.add_done_callback(lambda _: handle.cancel())
        return fut

    async def _send_say(
        self,
        text: str | AsyncIterable[str],
        *,
        allow_interruptions: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        await self._ready_to_start.wait()
        if self._session_should_close.is_set():
            return

        if isinstance(text, str):
            full_text = text
        else:
            chunks: list[str] = []
            async for chunk in text:
                chunks.append(chunk)
            full_text = "".join(chunks)

        if self._socket:
            await self._socket.send_say(
                SayPayload(
                    text=full_text,
                )
            )

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        if is_given(tools):
            logger.warning("per-response tools is not supported by Phonic Realtime API, ignoring")
        payload = GenerateReplyPayload(
            system_message=instructions if is_given(instructions) else None,
        )
        if self._generate_reply_task and not self._generate_reply_task.done():
            self._generate_reply_task.cancel()
        send_task = asyncio.create_task(self._send_generate_reply(payload))
        self._generate_reply_task = send_task

        self._close_current_generation(interrupted=False)

        if self._pending_generate_reply_fut and not self._pending_generate_reply_fut.done():
            # clear the slot first so the done callback doesn't see this as an
            # external cancellation of the currently-pending generation.
            old_fut = self._pending_generate_reply_fut
            self._pending_generate_reply_fut = None
            old_fut.cancel()

        fut = asyncio.Future[llm.GenerationCreatedEvent]()
        self._pending_generate_reply_fut = fut

        def _on_timeout() -> None:
            if not fut.done():
                fut.set_exception(llm.RealtimeError("generate_reply timed out."))

        handle = asyncio.get_event_loop().call_later(10.0, _on_timeout)

        def _on_fut_done(f: asyncio.Future[llm.GenerationCreatedEvent]) -> None:
            handle.cancel()
            is_current = self._pending_generate_reply_fut is fut
            if is_current:
                self._pending_generate_reply_fut = None
            if f.cancelled() and is_current:
                # external cancel: drop the queued send if it hasn't gone out yet
                if not send_task.done():
                    send_task.cancel()
                self._pending_user_text = None

        fut.add_done_callback(_on_fut_done)
        return fut

    async def _send_generate_reply(self, payload: GenerateReplyPayload) -> None:
        await self._ready_to_start.wait()
        if self._session_should_close.is_set():
            return

        system_message = payload.system_message
        user_message = None
        if self._pending_user_text and not self._realtime_model.capabilities.audio_output:
            user_message = self._pending_user_text
            self._pending_user_text = None
        elif self._pending_user_text:
            user_text_instruction = (
                f'The user sent the following text message: "{self._pending_user_text}". '
                "Please respond to their message."
            )
            system_message = (
                f"{system_message}\n\n{user_text_instruction}"
                if system_message
                else user_text_instruction
            )
            self._pending_user_text = None

        if self._socket:
            await self._socket.send_generate_reply(
                GenerateReplyPayload(system_message=system_message, user_message=user_message)
            )

    def commit_audio(self) -> None:
        logger.warning("commit_audio is not supported by the Phonic realtime model")

    def clear_audio(self) -> None:
        logger.warning("clear_audio is not supported by the Phonic realtime model")

    def interrupt(self) -> None:
        if self._current_generation:
            logger.warning(
                "interrupt() is not supported by Phonic realtime model. "
                "User interruptions are automatically handled by Phonic"
            )

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        logger.warning(
            "truncate is not supported by the Phonic realtime model. "
            "User interruptions are automatically handled by Phonic"
        )

    async def aclose(self) -> None:
        self._session_should_close.set()
        self._send_ch.close()
        self._instructions_ready.set()
        self._tools_ready.set()
        self._ready_to_start.set()

        self._close_current_generation(interrupted=False)

        if self._pending_generate_reply_fut and not self._pending_generate_reply_fut.done():
            self._pending_generate_reply_fut.cancel()
            self._pending_generate_reply_fut = None

        if self._generate_reply_task and not self._generate_reply_task.done():
            await utils.aio.cancel_and_wait(self._generate_reply_task)

        if self._options_reset_task and not self._options_reset_task.done():
            await utils.aio.cancel_and_wait(self._options_reset_task)

        if self._main_atask:
            await utils.aio.cancel_and_wait(self._main_atask)

        await self._close_active_session()

    @utils.log_exceptions(logger=logger)
    async def _main_task(self) -> None:
        try:
            logger.debug("connecting to Phonic Realtime API")
            # The Phonic Python SDK uses an async context manager for connect()
            t0 = time.perf_counter()
            self._socket_ctx = self._client.conversations.connect(
                request_options=RequestOptions(
                    additional_headers={"x-phonic-client": "livekit-agents-py"}
                )
            )
            self._socket = await self._socket_ctx.__aenter__()
            self._report_connection_acquired(time.perf_counter() - t0)

            # Need to wait for instructions and tools before sending config
            await self._instructions_ready.wait()
            await self._tools_ready.wait()

            if self._session_should_close.is_set():
                return

            self._config_sent = True

            if not is_given(self._opts.instructions):
                logger.warning("instructions are not set. Phonic will not start a conversation")
                return

            config_options = self._build_config_options(
                system_prompt=self._opts.instructions + self._system_prompt_postfix,
                tools_payload=self._build_tools_payload(),
            )
            await self._socket.send_config(ConfigPayload(type="config", **config_options))

            recv_task = asyncio.create_task(self._recv_task(self._socket), name="phonic-recv")
            send_task = asyncio.create_task(self._send_task(self._socket), name="phonic-send")
            shutdown_wait_task = asyncio.create_task(
                self._session_should_close.wait(), name="phonic-shutdown-wait"
            )

            done, pending = await asyncio.wait(
                [recv_task, send_task, shutdown_wait_task],
                return_when=asyncio.FIRST_COMPLETED,
            )

            for task in done:
                exception = task.exception()
                if task is not shutdown_wait_task and exception:
                    logger.error("Phonic realtime task failed", exc_info=exception)
                    raise exception

            for task in pending:
                await utils.aio.cancel_and_wait(task)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error("Phonic Realtime API error", exc_info=e)
            self._emit_error(e, recoverable=False)
        finally:
            await self._close_active_session()
            self._close_current_generation(interrupted=False)

    @utils.log_exceptions(logger=logger)
    async def _send_task(self, socket: AsyncConversationsSocketClient) -> None:
        async for payload in self._send_ch:
            await socket.send_audio_chunk(payload)

    @utils.log_exceptions(logger=logger)
    async def _recv_task(self, socket: AsyncConversationsSocketClient) -> None:
        try:
            async for message in socket:
                if self._session_should_close.is_set():
                    break

                msg_type = message.type

                if msg_type == "assistant_started_speaking":
                    self._start_new_assistant_turn()
                elif msg_type == "assistant_finished_speaking":
                    self._close_current_generation(interrupted=False)
                elif msg_type == "audio_chunk":
                    self._handle_audio_chunk(message)
                elif msg_type == "input_text":
                    self._handle_input_text(message)
                elif msg_type == "user_started_speaking":
                    self._handle_input_speech_started()
                elif msg_type == "user_finished_speaking":
                    self._handle_input_speech_stopped()
                elif msg_type == "tool_call":
                    self._handle_tool_call(message)
                elif msg_type == "warning":
                    logger.warning(
                        "Phonic warning", extra={"lk.pii.warning": message.warning.message}
                    )
                elif msg_type == "error":
                    self._emit_error(Exception(message.error.message), recoverable=False)
                elif msg_type == "assistant_ended_conversation":
                    self._emit_error(
                        Exception(
                            "assistant_ended_conversation is not supported by "
                            "the Phonic realtime model with LiveKit Agents."
                        ),
                        recoverable=False,
                    )
                elif msg_type == "conversation_created":
                    self._conversation_id = message.conversation_id
                    logger.info(
                        "started a Phonic conversation",
                        extra={"conversation_id": self._conversation_id},
                    )
                elif msg_type == "tool_call_interrupted":
                    self._handle_tool_call_interrupted(message)
                elif msg_type == "ready_to_start_conversation":
                    self._ready_to_start.set()
        except Exception as e:
            if not self._session_should_close.is_set():
                logger.error("failed to receive Phonic messages", exc_info=e)
                self._emit_error(e, recoverable=True)
                raise e

    def _start_new_assistant_turn(self, user_initiated: bool = False) -> llm.GenerationCreatedEvent:
        if self._current_generation:
            self._close_current_generation(interrupted=True)

        response_id = utils.shortuuid("PS_")
        self._current_generation = _ResponseGeneration(
            message_ch=utils.aio.Chan[llm.MessageGeneration](),
            function_ch=utils.aio.Chan[llm.FunctionCall](),
            text_ch=utils.aio.Chan[str](),
            audio_ch=utils.aio.Chan[rtc.AudioFrame](),
            response_id=response_id,
            input_id=utils.shortuuid("PI_"),
        )
        if not self._realtime_model.capabilities.audio_output:
            self._current_generation.audio_ch.close()

        msg_modalities = asyncio.Future[list[Literal["text", "audio"]]]()
        msg_modalities.set_result(
            ["audio", "text"] if self._realtime_model.capabilities.audio_output else ["text"]
        )

        self._current_generation.message_ch.send_nowait(
            llm.MessageGeneration(
                message_id=response_id,
                text_stream=self._current_generation.text_ch,
                audio_stream=self._current_generation.audio_ch,
                modalities=msg_modalities,
            )
        )

        generation_ev = llm.GenerationCreatedEvent(
            message_stream=self._current_generation.message_ch,
            function_stream=self._current_generation.function_ch,
            user_initiated=user_initiated,
            response_id=response_id,
        )

        if (
            self._pending_generate_reply_fut is not None
            and not self._pending_generate_reply_fut.done()
        ):
            generation_ev.user_initiated = True
            self._pending_generate_reply_fut.set_result(generation_ev)
            self._pending_generate_reply_fut = None

        self.emit("generation_created", generation_ev)
        return generation_ev

    def _close_current_generation(self, interrupted: bool) -> None:
        gen = self._current_generation
        if not gen or gen._done:
            return

        if gen.output_text:
            self._chat_ctx.add_message(
                role="assistant",
                content=gen.output_text,
                id=gen.response_id,
                interrupted=interrupted,
            )

        if not gen.text_ch.closed:
            gen.text_ch.send_nowait("")
            gen.text_ch.close()
        if not gen.audio_ch.closed:
            gen.audio_ch.close()

        gen.function_ch.close()
        gen.message_ch.close()
        gen._done = True
        self._current_generation = None

    def _handle_audio_chunk(self, message: AudioChunkResponsePayload) -> None:
        # In Phonic, audio chunks can come in when assistant isn't explicitly active.
        # We start a generation if text is present to align with the framework pattern.
        if self._current_generation is None and message.text:
            logger.debug("starting new generation due to text in audio chunk")
            self._start_new_assistant_turn()

        gen = self._current_generation
        if gen is None:
            return

        # Phonic delivers the text and the audio it belongs to in the same chunk, so
        # decode the audio first to stamp the text with its exact playback span.
        frame: rtc.AudioFrame | None = None
        audio_duration_sec = 0.0
        if message.audio:
            try:
                audio_bytes = base64.b64decode(message.audio)
                if self._opts.output_format == "mulaw_8000":
                    audio_bytes = _decode_mulaw(audio_bytes)
                sample_count = len(audio_bytes) // 2  # 16-bit PCM = 2 bytes per sample
                if sample_count > 0:
                    frame = rtc.AudioFrame(
                        data=audio_bytes,
                        sample_rate=self._output_sample_rate,
                        num_channels=PHONIC_NUM_CHANNELS,
                        samples_per_channel=sample_count // PHONIC_NUM_CHANNELS,
                    )
                    audio_duration_sec = frame.samples_per_channel / self._output_sample_rate
            except Exception as e:
                logger.error("failed to decode Phonic audio chunk", exc_info=e)

        if message.text:
            gen.push_text(
                TimedString(
                    message.text,
                    start_time=gen.audio_cursor_sec,
                    end_time=gen.audio_cursor_sec + audio_duration_sec,
                )
            )

        if frame is not None:
            gen.audio_ch.send_nowait(frame)
            gen.audio_cursor_sec += audio_duration_sec

    def _handle_input_text(self, message: InputTextPayload) -> None:
        if not self._realtime_model.capabilities.audio_output:
            # A text conversation's only input text echoes a typed message already in the chat context.
            return
        item_id = utils.shortuuid("PI_")
        transcript = message.text

        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=item_id,
                transcript=transcript,
                is_final=True,
            ),
        )

        self._chat_ctx.add_message(
            role="user",
            content=transcript,
            id=item_id,
        )

    def _handle_tool_call(self, message: ToolCallPayload) -> None:
        tool_call_id = message.tool_call_id
        tool_name = message.tool_name
        parameters = message.parameters

        self._pending_tool_call_ids.add(tool_call_id)

        if self._current_generation is None:
            logger.warning("encountered tool call but no active generation. Starting new turn")
            self._start_new_assistant_turn()

        assert self._current_generation is not None, (
            "current_generation should not be None when handling tool call"
        )

        self._current_generation.function_ch.send_nowait(
            llm.FunctionCall(
                call_id=tool_call_id,
                name=tool_name,
                arguments=json.dumps(parameters),
            )
        )

        # Close the generation after the tool call. With allow_tool_chaining enabled, any
        # chained follow-up call arrives as a new generation.
        self._close_current_generation(interrupted=False)

    def _handle_tool_call_interrupted(self, message: ToolCallInterruptedPayload) -> None:
        tool_call_id = message.tool_call_id
        tool_name = message.tool_name

        if tool_call_id in self._pending_tool_call_ids:
            self._pending_tool_call_ids.remove(tool_call_id)

        logger.warning(
            "cancelled tool call after user interruption",
            extra={"tool_name": tool_name, "call_id": tool_call_id},
        )

    def _handle_input_speech_started(self) -> None:
        self.emit("input_speech_started", llm.InputSpeechStartedEvent())
        self._close_current_generation(interrupted=True)

    def _handle_input_speech_stopped(self) -> None:
        self.emit(
            "input_speech_stopped",
            llm.InputSpeechStoppedEvent(user_transcription_enabled=True),
        )

    def _resample_audio(self, frame: rtc.AudioFrame) -> typing.Iterator[rtc.AudioFrame]:
        if self._input_resampler is not None:
            if frame.sample_rate != self._input_resampler_rate:
                self._input_resampler = None
                self._input_resampler_rate = None

        if self._input_resampler is None and (
            frame.sample_rate != self._input_sample_rate
            or frame.num_channels != PHONIC_NUM_CHANNELS
        ):
            self._input_resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate,
                output_rate=self._input_sample_rate,
                num_channels=PHONIC_NUM_CHANNELS,
            )
            self._input_resampler_rate = frame.sample_rate

        if self._input_resampler is not None:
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
