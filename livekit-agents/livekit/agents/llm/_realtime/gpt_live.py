from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import os
import time
from collections.abc import AsyncIterable, Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal, TypedDict
from urllib.parse import urlparse, urlunparse

import aiohttp
from openai.types.responses import EasyInputMessage, ResponseTextConfigParam
from openai.types.responses.response_input_item import FunctionCallOutput
from openai.types.shared_params import Reasoning

from livekit import rtc
from livekit.agents import APIConnectionError, APIError, llm, utils
from livekit.agents.llm.delegation import (
    _DelegatedResponse,
    _resolve_delegation_detection_options,
)
from livekit.agents.log import logger
from livekit.agents.metrics import LLMMetrics, RealtimeModelMetrics
from livekit.agents.metrics.base import Metadata
from livekit.agents.telemetry.trace_types import ATTR_LK_ERROR
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given, resolve_env_int

from . import gpt_live_types as types
from .gpt_live_types import DecisionEventEnvelope as DecisionEventEnvelope

SAMPLE_RATE = 24000
NUM_CHANNELS = 1
DEFAULT_MODEL = "gpt-live-1"
DEFAULT_VOICE = "marin"
DEFAULT_BACKEND_MODEL = "gpt-5.6-luna"
OPENAI_BASE_URL = "https://api.openai.com/v1"

# the service also caps startup history at 8192 tokens and an append at 500; there is no tokenizer
# here, so those two are the service's to enforce
_MAX_INPUT_ITEMS = 128

# measured on the alpha: silence is all zeros bar a 0.4 s tick at connect, and speech starts an
# order of magnitude above, so nothing has to be learned from the stream
_SILENCE_RMS = 0.0006
# long enough that a pause between sentences does not split an utterance in two
_MIN_SILENCE_DURATION = 0.8
_MIN_SILENCE_MS = _MIN_SILENCE_DURATION * 1000
# a caller turn ends after this much of their quiet audio when no transcript shows the pause
_FALLBACK_SILENCE_MS = 2000
# the service rejects an input audio burst over 5 s of audio, whatever its encoding, and audio
# queued before session.started goes out in one burst when the session starts
_MAX_QUEUED_INPUT_AUDIO_SAMPLES = 4 * SAMPLE_RATE

# the asks generate_reply sends as commentary. each ends with the same two sentences, which make
# the model speak now rather than wait for the caller; what precedes them says what to speak
# about: an instruction to follow, a typed message to answer, or nothing beyond replying
_SPEAK_NOW = "Do not wait for the caller to speak first. After that, pause and listen."
_ASK_INSTRUCTED = f"Immediately follow the instruction below. {_SPEAK_NOW}"
_ASK_TYPED = f"Reply to the caller now, don't repeat what they said. {_SPEAK_NOW}"
_ASK_BARE = f"Reply to the caller now. {_SPEAK_NOW}"

# session.closed carries the final usage; the service drains first
_SESSION_CLOSE_TIMEOUT = 5.0
_CLOSING_EVENTS = frozenset({"session.usage.updated", "session.closed", "decision.event"})
_IDLE_DRAIN_EVENTS = _CLOSING_EVENTS | {"error", "session.input_transcript.delta"}
_FATAL_ERROR_CODES = frozenset(
    {
        "insufficient_quota",
        "credit_balance_exhausted",
        "invalid_api_key",
        "account_deactivated",
        "billing_hard_limit_reached",
        "forbidden",
    }
)

Role = Literal["user", "assistant"]
GPTLiveVoices = Literal["beacon", "cedar", "cinder", "marin", "stone", "vesper"]

lk_oai_debug = resolve_env_int("LK_OPENAI_DEBUG")


class ResponsesDelegationOptions(TypedDict, total=False):
    """The backend Responses model delegated work runs on, under ``delegation="responses"``.

    A key left unset is not sent, and the service's own default applies.
    """

    model: str
    """Responses model slug; ``gpt-5.6-luna`` when unset. On Azure, the name of a Responses
    deployment in the same resource, which is required there."""
    instructions: str
    """Instructions for the backend model, distinct from the voice model's."""
    tool_choice: llm.ToolChoice | None
    parallel_tool_calls: bool
    reasoning: Reasoning
    """Responses reasoning settings, for example ``{"effort": "medium"}``."""
    text: ResponseTextConfigParam
    """Responses text settings, for example ``{"verbosity": "low"}``."""
    service_tier: types.ServiceTier
    max_output_tokens: int
    """Upper bound on the tokens one backend response may generate; at least 16."""


class DecisionsOptions(TypedDict, total=False):
    """Decisions model and question definitions, using the upstream Decisions schema."""

    model: str
    questions: list[dict[str, Any]]


class DecisionsTrigger(TypedDict):
    """Evaluate questions when a transcript event occurs."""

    type: Literal["decisions"]
    event_type: str
    decisions: DecisionsOptions


@dataclass(kw_only=True)
class GPTLiveDelegation(llm.DelegationCreatedEvent):
    """A delegation, in either mode; under client delegation it is work handed to the application.

    It carries no task text: the ask is whatever the conversation says, which the agent's chat
    context holds. Answer a client delegation with :meth:`GPTLiveSession.append_commentary`,
    passing this id. On Azure a backend delegation started by ``delegate()`` reports
    ``source="model"``, because Azure does not echo the request's event id.
    """

    mode: Literal["responses", "client"] = "client"
    pending_transcript: str
    """The caller's current turn, not yet in the chat context when the model delegates."""


@dataclass
class _Speech:
    """One speaker's fragments so far: the message they grow into and, for the user, their turn."""

    message_id: str
    text: str = ""
    start_ms: int | None = None
    end_ms: int | None = None
    started_at: float = field(default_factory=time.time)
    quiet_ms: int = 0
    """Input audio pushed since the user's last fragment."""
    delegated: bool = False
    """For the user: a delegation started during the turn, or work running when it began."""


# Responses delegation hands work to a backend Responses model, whose events arrive wrapped in
# response.event. One backend run is a "response":
#
#   response.created ─► response.output_item.done ×N (function calls) ─► response.completed
#
# A response completes with its calls unanswered. Each result is queued with response.item.create,
# and one response.create runs the next response, the continuation, once every call in the session
# has one; a partial batch is rejected. The voice model speaks the continuation's text on its own.


@dataclass
class _LiveOptions:
    model: str
    voice: str | dict[str, Any]
    speech_eagerness: types.SpeechEagerness | None
    delegation: types.DelegationTarget
    responses: ResponsesDelegationOptions
    decisions: DecisionsOptions
    triggers: list[DecisionsTrigger] | None
    delegation_recovery: llm.DelegationDetectionOptions | None
    resend_unheard_results: bool
    service_tier: types.ServiceTier | None
    api_key: str | None
    base_url: str
    conn_options: APIConnectOptions
    max_session_duration: float | None
    is_azure: bool
    entra_token: str | None


class GPTLiveModel(llm.DuplexModel):
    """OpenAI GPT-Live full-duplex voice model, ready to pass to ``AgentSession(llm=)``."""

    _supports_inactivity_pause = False

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        voice: GPTLiveVoices | str | dict[str, Any] = DEFAULT_VOICE,
        speech_eagerness: NotGivenOr[types.SpeechEagerness] = NOT_GIVEN,
        delegation: types.DelegationTarget = "responses",
        responses_options: NotGivenOr[ResponsesDelegationOptions] = NOT_GIVEN,
        decisions_options: NotGivenOr[DecisionsOptions] = NOT_GIVEN,
        triggers: NotGivenOr[list[DecisionsTrigger]] = NOT_GIVEN,
        delegation_recovery: bool | llm.DelegationDetectionOptions = False,
        resend_unheard_results: bool = False,
        service_tier: NotGivenOr[types.ServiceTier] = NOT_GIVEN,
        api_key: str | None = None,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        max_session_duration: NotGivenOr[float | None] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        azure_deployment: str | None = None,
        entra_token: str | None = None,
    ) -> None:
        """
        Args:
            model: GPT-Live voice model slug. Ignored on Azure, where ``azure_deployment`` names
                the model.
            voice: Output voice: a name from :data:`GPTLiveVoices`, another supported name, or
                ``{"id": "voice_..."}`` for an authorized custom voice. Defaults to ``marin``.
                Immutable after the session starts.
            speech_eagerness: How readily the model starts to reply when the caller pauses:
                ``low`` gives the caller more time to finish, ``high`` replies earlier. Unset uses
                the service's default, ``medium``. Immutable after the session starts.
            delegation: Where delegated work goes, fixed for the life of the session.
                ``responses`` runs it on a backend model, so ``@function_tool`` works as usual;
                ``client`` hands it to the application as a ``delegation_created`` event, which
                no framework tool can answer; ``decisions`` evaluates configured questions.
            responses_options: The backend Responses model, under ``delegation="responses"``.
            decisions_options: Model and questions for ``delegation="decisions"``.
            triggers: Decisions configurations evaluated on transcript events, in any mode.
            delegation_recovery: Delegate a turn the model should have and did not. After each
                turn the model left undelegated, once it is quiet, a detector judges the turn and
                starts the delegation itself. ``True`` uses :class:`~livekit.agents.llm.
                DelegationDetector` on LiveKit Inference; a dict sets the detector or the grace
                period. Off by default, since it costs a model call per undelegated turn.
            resend_unheard_results: Resend results the caller did not hear. When the caller
                cuts off or speaks over the speech telling them, or the model answers the caller
                first, the results go back to the model as commentary, until a speech after them
                plays out.
            service_tier: Processing tier the session runs under, sent as the
                ``OpenAI-Service-Tier`` header on the connection, for example ``ultrafast``.
                Unset leaves the header off, and the account's default applies.
            api_key: OpenAI API key. Falls back to ``OPENAI_API_KEY``, or to
                ``AZURE_OPENAI_API_KEY`` on Azure unless ``entra_token`` is given.
            base_url: HTTP base url of the OpenAI API. On Azure, the resource endpoint, falling
                back to ``AZURE_OPENAI_ENDPOINT``.
            http_session: Optional shared HTTP session.
            max_session_duration: Seconds before the connection is recycled.
            conn_options: Retry/backoff and connection settings.
            azure_deployment: Azure OpenAI deployment of the voice model. Giving it or
                ``entra_token`` selects Azure; prefer :meth:`with_azure`.
            entra_token: Microsoft Entra ID token for Azure, instead of ``api_key``.
        """
        is_azure = azure_deployment is not None or entra_token is not None
        super().__init__(
            capabilities=llm.DuplexCapabilities(
                user_transcription=True,
                # the model continues on its own once every tool result reaches the backend
                auto_tool_reply_generation=True,
                # the backend takes each result as it comes and continues once every call has one
                eager_tool_outputs=True,
                mutable_chat_context=False,
                mutable_instructions=False,
                # tools live on the backend model, and a client delegation has none
                mutable_tools=delegation == "responses",
                supports_inactivity_pause=self._supports_inactivity_pause and not is_azure,
            )
        )
        responses = (
            responses_options if is_given(responses_options) else ResponsesDelegationOptions()
        )
        decisions = decisions_options if is_given(decisions_options) else DecisionsOptions()
        if delegation == "decisions" and not decisions.get("model"):
            raise ValueError("decisions delegation requires decisions_options['model']")
        if is_given(decisions_options) and delegation != "decisions":
            raise ValueError(
                "decisions_options requires delegation='decisions'; use triggers otherwise"
            )
        if is_given(responses_options) and delegation != "responses":
            raise ValueError("responses_options requires delegation='responses'")
        if delegation_recovery is not False and delegation == "decisions":
            raise ValueError("delegation_recovery requires delegation='responses' or 'client'")
        if not is_azure:
            api_key = api_key or os.environ.get("OPENAI_API_KEY")
            if api_key is None:
                raise ValueError(
                    "The api_key client option must be set either by passing api_key "
                    "to the client or by setting the OPENAI_API_KEY environment variable"
                )
            resolved_base_url = (
                base_url if is_given(base_url) else os.getenv("OPENAI_BASE_URL", OPENAI_BASE_URL)
            )
        else:
            if not azure_deployment:
                raise ValueError("Azure needs azure_deployment, the voice model's deployment name")
            model = azure_deployment

            if api_key and entra_token:
                raise ValueError("api_key and entra_token are mutually exclusive")
            if entra_token is None:
                api_key = api_key or os.environ.get("AZURE_OPENAI_API_KEY")
                if not api_key:
                    raise ValueError(
                        "Missing Azure credentials. Pass api_key or entra_token, "
                        "or set the AZURE_OPENAI_API_KEY environment variable"
                    )

            endpoint = base_url if is_given(base_url) else os.environ.get("AZURE_OPENAI_ENDPOINT")
            if not endpoint:
                raise ValueError(
                    "Missing Azure endpoint. Pass azure_endpoint or base_url, or set the "
                    "AZURE_OPENAI_ENDPOINT environment variable"
                )
            resolved_base_url = endpoint

            # the service resolves the backend model as a deployment of this resource, where the
            # OpenAI default names nothing: every delegated turn would fail while the voice
            # model keeps promising an answer, so ask for the deployment up front
            if delegation == "responses" and not responses.get("model"):
                raise ValueError(
                    "Azure responses delegation needs responses_options['model'], the name of a "
                    "Responses deployment in the same resource; or use delegation='client'"
                )

        recovery = _resolve_delegation_detection_options(delegation_recovery)
        # a detector the model made is closed with it; one passed in belongs to the caller
        self._owned_detector = (
            recovery["detector"]
            if recovery is not None
            and not (isinstance(delegation_recovery, dict) and "detector" in delegation_recovery)
            else None
        )
        self._opts = _LiveOptions(
            model=model,
            voice=voice,
            speech_eagerness=speech_eagerness if is_given(speech_eagerness) else None,
            delegation=delegation,
            responses=responses,
            decisions=decisions,
            triggers=triggers if is_given(triggers) else None,
            delegation_recovery=recovery,
            resend_unheard_results=resend_unheard_results,
            service_tier=service_tier if is_given(service_tier) else None,
            api_key=api_key,
            base_url=resolved_base_url,
            conn_options=conn_options,
            max_session_duration=max_session_duration if is_given(max_session_duration) else None,
            is_azure=is_azure,
            entra_token=entra_token,
        )
        self._http_session = http_session
        self._http_session_owned = False
        self._provider_label = "OpenAI Live API"

    @classmethod
    def with_azure(
        cls,
        *,
        azure_deployment: str,
        azure_endpoint: str | None = None,
        api_key: str | None = None,
        entra_token: str | None = None,
        base_url: str | None = None,
        voice: GPTLiveVoices | str | dict[str, Any] = DEFAULT_VOICE,
        speech_eagerness: NotGivenOr[types.SpeechEagerness] = NOT_GIVEN,
        delegation: types.DelegationTarget = "responses",
        responses_options: NotGivenOr[ResponsesDelegationOptions] = NOT_GIVEN,
        decisions_options: NotGivenOr[DecisionsOptions] = NOT_GIVEN,
        triggers: NotGivenOr[list[DecisionsTrigger]] = NOT_GIVEN,
        delegation_recovery: bool | llm.DelegationDetectionOptions = False,
        resend_unheard_results: bool = False,
        service_tier: NotGivenOr[types.ServiceTier] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        max_session_duration: NotGivenOr[float | None] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> GPTLiveModel:
        """Create a GPTLiveModel served by Azure OpenAI.

        Args:
            azure_deployment: Deployment name of the GPT-Live voice model.
            azure_endpoint: Resource endpoint, such as ``https://<resource>.openai.azure.com``.
                Falls back to ``AZURE_OPENAI_ENDPOINT``.
            api_key: Azure API key. Falls back to ``AZURE_OPENAI_API_KEY`` unless
                ``entra_token`` is given.
            entra_token: Microsoft Entra ID token, instead of ``api_key``.
            base_url: Explicit base URL, for example a gateway in front of the resource.
                Mutually exclusive with ``azure_endpoint``.
            voice: Output voice, as in :class:`GPTLiveModel`.
            speech_eagerness: As in :class:`GPTLiveModel`.
            delegation: Where delegated work goes, as in :class:`GPTLiveModel`.
            delegation_recovery: As in :class:`GPTLiveModel`.
            resend_unheard_results: As in :class:`GPTLiveModel`.
            responses_options: The backend Responses model under ``delegation="responses"``.
                Its ``model`` is required, and names a deployment in the same resource.
            service_tier: Processing tier, as in :class:`GPTLiveModel`.
            http_session: Optional shared HTTP session.
            max_session_duration: Seconds before the connection is recycled.
            conn_options: Retry/backoff and connection settings.

        Returns:
            GPTLiveModel: A model that connects to the Azure resource.

        Raises:
            ValueError: If the deployment, credentials, or endpoint are missing, if both
                ``api_key`` and ``entra_token`` or both ``base_url`` and ``azure_endpoint`` are
                given, or if responses delegation has no backend deployment.

        Example:
            ```python
            from livekit.plugins.openai.realtime import GPTLiveModel

            model = GPTLiveModel.with_azure(
                azure_deployment="gpt-live-1",
                azure_endpoint="https://<resource>.openai.azure.com",
                api_key="<api-key>",
                responses_options={"model": "<responses-deployment>"},
            )
            ```
        """
        if base_url is not None and azure_endpoint is not None:
            raise ValueError("base_url and azure_endpoint are mutually exclusive")
        endpoint = base_url if base_url is not None else azure_endpoint

        return cls(
            voice=voice,
            speech_eagerness=speech_eagerness,
            delegation=delegation,
            responses_options=responses_options,
            decisions_options=decisions_options,
            triggers=triggers,
            delegation_recovery=delegation_recovery,
            resend_unheard_results=resend_unheard_results,
            service_tier=service_tier,
            api_key=api_key,
            base_url=endpoint if endpoint is not None else NOT_GIVEN,
            http_session=http_session,
            max_session_duration=max_session_duration,
            conn_options=conn_options,
            azure_deployment=azure_deployment,
            entra_token=entra_token,
        )

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return urlparse(self._opts.base_url).netloc

    def _ensure_http_session(self) -> aiohttp.ClientSession:
        if not self._http_session:
            try:
                self._http_session = utils.http_context.http_session()
            except RuntimeError:
                self._http_session = aiohttp.ClientSession()
                self._http_session_owned = True
        return self._http_session

    def audio_gate(self) -> llm.AudioGate:
        return llm.FixedGate(_SILENCE_RMS, min_silence_duration=_MIN_SILENCE_DURATION)

    def _provider_tool_config(self, tool: llm.ProviderTool) -> dict[str, Any] | None:
        """The Responses config of a hosted tool the backend model runs, or None to skip it."""
        return None

    def session(self) -> GPTLiveSession:
        return GPTLiveSession(self)

    async def aclose(self) -> None:
        if self._http_session_owned and self._http_session:
            await self._http_session.close()
        if self._owned_detector is not None:
            await self._owned_detector.aclose()


# Only these SDK updates are already included in the next session.start.
class _SavedInstructions(types.InstructionsAppendEvent): ...


class _SavedThinking(types.ThinkingAppendEvent): ...


class _SavedConfig(types.SessionUpdateEvent): ...


class GPTLiveSession(
    llm.DuplexSession[
        Literal[
            "openai_server_event_received",
            "openai_client_event_queued",
            "delegation_created",
            "decision_event",
        ]
    ]
):
    """A session for the OpenAI GPT-Live API (WebSocket), reached with ``Agent.duplex_session``.

    Exposes these extra events:
    - openai_server_event_received: raw server events
    - openai_client_event_queued: raw client events sent to the server
    - delegation_created: a :class:`GPTLiveDelegation` for every delegation; under client
      delegation the application answers it
    - decision_event: a :class:`types.DecisionEventEnvelope` with answers and usage

    The ``append_*`` methods queue context and return without waiting. Their ``*.appended``
    events arrive at the estimated context-injection end; they do not mean speech has finished.
    """

    def __init__(self, duplex_model: GPTLiveModel) -> None:
        super().__init__(duplex_model)
        self._live_model = duplex_model
        self._opts = replace(duplex_model._opts, responses=duplex_model._opts.responses.copy())
        self._tools = llm.ToolContext.empty()
        # the agent's instructions, set by _update_session before session.start and immutable after
        self._instructions: str | None = None
        self._standing_instructions: list[str] = []
        self._msg_ch = utils.aio.Chan[types.ClientEvent | dict[str, Any]]()
        self._audio_ch = utils.aio.Chan[llm.DuplexAudioFrame]()
        self._input_resampler: rtc.AudioResampler | None = None

        # session.start opens a connection and carries the config that is immutable after it
        self._session_start_sent = False
        # the mute state the app asked for, re-applied to each session a reconnect opens
        self._input_muted = False
        self._writing_input = False
        self._session_started_fut: asyncio.Future[None] = asyncio.Future()
        self._session_closed_fut: asyncio.Future[None] = asyncio.Future()
        self._session_id: str | None = None
        self._num_retries = 0
        # session usage is reported cumulatively; kept to emit per-event deltas
        self._usage_total = types.Usage()

        # everything the model has been told, both speakers' words included, to reseed a
        # reconnect; the framework's chat context is the adapter's, not this
        self._history = llm.ChatContext.empty()
        self._speech: dict[Role, _Speech] = {}
        # model-clock ms where the model began a message or a delegation, infinite when unknown. a
        # caller turn's reply is the first of these after the turn began; the caller's transcript
        # runs behind the model's, so a reply can arrive before the turn it belongs to
        self._reply_times: list[float] = []
        # the model's current delegation and its reply time; the service runs one at a time
        self._delegation: tuple[str, float] | None = None

        # delegation_id -> call_ids of its response that has not completed yet; on completion the
        # call_ids move to the open set, and stay there until each output is sent to the backend.
        # response_pending is set once an output is sent and cleared by the response.create
        self._backend_running_responses: dict[str | None, set[str]] = {}
        self._backend_open_calls: set[str] = set()
        self._backend_response_pending = False
        # delegation ids delegate() made up under client delegation; the service never issued them
        self._local_delegation_ids: set[str] = set()
        self._session_delegation_ids: set[str] = set()

        # the response.create of a delegate() call, until the delegation it starts is created
        self._delegate_request_id: str | None = None
        # the response.create that continues after tool outputs, until its response starts
        self._continuation_request_id: str | None = None

        # the newest history item the last ask was about, so an ask never repeats one
        self._asked_item_id: str | None = None

        self._bstream = utils.audio.AudioByteStream(
            SAMPLE_RATE, NUM_CHANNELS, samples_per_channel=SAMPLE_RATE // 10
        )

        # delegation_id -> the backend response in flight, reported to the framework when it ends
        self._backend_responses: dict[str | None, _DelegatedResponse] = {}

        self._main_atask = asyncio.create_task(self._main_task(), name="GPTLiveSession._main")

    # outbound

    def send_event(self, event: types.ClientEvent | dict[str, Any]) -> None:
        if idle := self._duplex_idle:
            kind = event.get("type", "") if isinstance(event, dict) else event.type
            lifecycle = kind in ("session.start", "session.close")
            if lifecycle or kind.startswith("session.input_audio."):
                if not idle.accepting_audio:
                    return
            elif kind != "session.update":
                idle.wake()
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            self._msg_ch.send_nowait(event)

    @property
    def _input_drained(self) -> bool:
        return not self._writing_input and self._msg_ch.empty()

    def _clear_idle_audio(self) -> None:
        self._bstream.clear()
        self._input_resampler = None
        if idle := self._duplex_idle:
            idle.clear_queued_audio(
                self._msg_ch, lambda msg: isinstance(msg, types.InputAudioAppendEvent)
            )

    def _trim_queued_audio(self) -> None:
        if self._msg_ch.closed:
            return
        queued: list[types.ClientEvent | dict[str, Any]] = []
        while not self._msg_ch.empty():
            queued.append(self._msg_ch.recv_nowait())

        kept: list[types.ClientEvent | dict[str, Any]] = []
        kept_samples = dropped_samples = 0
        for event in reversed(queued):
            if isinstance(event, types.InputAudioAppendEvent):
                samples = len(event.audio) * 3 // 4 // (2 * NUM_CHANNELS)
                if dropped_samples or kept_samples + samples > _MAX_QUEUED_INPUT_AUDIO_SAMPLES:
                    dropped_samples += samples
                    if idle := self._duplex_idle:
                        idle.input_done(event)
                    continue
                kept_samples += samples
            kept.append(event)

        if dropped_samples:
            logger.info(
                "gpt-live dropped queued input audio at session start",
                extra={
                    "dropped_s": dropped_samples / SAMPLE_RATE,
                    "kept_s": kept_samples / SAMPLE_RATE,
                },
            )
        for event in reversed(kept):
            self._msg_ch.send_nowait(event)

    def _build_delegation(self) -> types.Delegation:
        if self._opts.delegation == "client":
            return types.Delegation(type="client")
        if self._opts.delegation == "decisions":
            return types.Delegation(
                type="decisions", decisions=types.DecisionsConfig(**self._opts.decisions)
            )
        opts = self._opts.responses
        return types.Delegation(
            type="responses",
            responses=types.ResponsesConfig(
                model=opts.get("model", DEFAULT_BACKEND_MODEL),
                instructions=opts.get("instructions"),
                tools=_build_delegation_tools(
                    self._tools.flatten(), self._live_model._provider_tool_config
                )
                or None,
                tool_choice=_to_tool_choice(opts["tool_choice"]) if "tool_choice" in opts else None,
                parallel_tool_calls=opts.get("parallel_tool_calls"),
                reasoning=opts.get("reasoning"),
                text=opts.get("text"),
                service_tier=opts.get("service_tier"),
                max_output_tokens=opts.get("max_output_tokens"),
            ),
        )

    def _session_start_event(self) -> types.SessionStartEvent:
        """The whole configuration, composed fresh for each connection."""
        # the conversation so far is startup history, newest first until the cap is reached
        items: list[types.InputItem] = []
        dropped = 0
        for item in reversed(self._history.items):
            if (rendered := _render_item(item)) is None:
                continue
            role, text = rendered
            if len(items) >= _MAX_INPUT_ITEMS:
                dropped += 1
                continue
            part = (
                types.OutputTextPart(text=text)
                if role == "assistant"
                else types.InputTextPart(text=text)
            )
            items.append(types.InputItem(role=role, content=[part]))
        if dropped:
            logger.warning(
                "gpt-live startup history exceeds what a session accepts; dropping the oldest",
                extra={"dropped": dropped, "kept": len(items)},
            )
        items.reverse()

        # Standing rules must outlast the capped conversation history.
        instructions = self._instructions
        if self._standing_instructions:
            instructions = "\n\n".join(filter(None, [instructions, *self._standing_instructions]))

        return types.SessionStartEvent(
            event_id=utils.shortuuid("session_start_"),
            session=types.SessionConfig(
                model=self._opts.model,
                instructions=instructions,
                input=items or None,
                audio=types.AudioConfig(
                    format=types.AudioFormat(type="audio/pcm", rate=SAMPLE_RATE),
                    output=types.AudioOutput(voice=self._opts.voice),
                ),
                speech_eagerness=self._opts.speech_eagerness,
                delegation=self._build_delegation(),
                triggers=[
                    types.DecisionsTrigger(
                        type=trigger["type"],
                        event_type=trigger["event_type"],
                        decisions=types.DecisionsConfig(**trigger["decisions"]),
                    )
                    for trigger in self._opts.triggers
                ]
                if self._opts.triggers is not None
                else None,
            ),
        )

    def _send_delegation_update(self, responses: types.ResponsesConfig) -> None:
        """A sparse session.update: only the backend settings can change once started."""
        if self._opts.delegation != "responses" or not self._session_start_sent:
            return
        update = _SavedConfig if self._duplex_idle else types.SessionUpdateEvent
        self.send_event(
            update(
                event_id=utils.shortuuid("delegation_update_"),
                session=types.SessionUpdateConfig(
                    delegation=types.Delegation(type="responses", responses=responses)
                ),
            )
        )

    # connection loop

    @utils.log_exceptions(logger=logger)
    async def _main_task(self) -> None:
        max_retries = self._opts.conn_options.max_retry
        reconnecting = False

        try:
            while not self._msg_ch.closed:
                try:
                    ws_conn = await self._create_ws_conn()
                    if reconnecting:
                        self._reset_for_reconnect()
                        self.emit("session_reconnected", llm.RealtimeSessionReconnectedEvent())
                    try:
                        await self._run_ws(ws_conn)
                    finally:
                        # what arrives now is history for the next connection, not an append
                        self._session_start_sent = False
                except APIError as e:
                    if max_retries == 0 or not e.retryable:
                        self._emit_error(e, recoverable=False)
                        raise
                    elif self._num_retries == max_retries:
                        self._emit_error(e, recoverable=False)
                        raise APIConnectionError(
                            f"{self._live_model._provider_label} connection failed after "
                            f"{self._num_retries} attempts",
                        ) from e
                    else:
                        self._emit_error(e, recoverable=True)
                        interval = self._opts.conn_options._interval_for_retry(self._num_retries)
                        logger.warning(
                            "realtime provider connection failed; retrying",
                            exc_info=e,
                            extra={
                                "provider": self._live_model._provider_label,
                                "retry_interval_s": interval,
                            },
                        )
                        await asyncio.sleep(interval)
                    self._num_retries += 1
                except Exception as e:
                    logger.error("gpt-live session failed", extra={"error_type": type(e).__name__})
                    error = APIConnectionError("GPT-Live session failed", retryable=False)
                    self._emit_error(error, recoverable=False)
                    raise error from None
                if (idle := self._duplex_idle) is not None and idle.requested.is_set():
                    # A stalled sender may still hold a copy of the wake prefix.
                    self._clear_idle_audio()
                    self._end_speech("user")
                    if not await idle.wait_for_resume():
                        return
                reconnecting = True
        finally:
            self._end_speech("user")
            self._audio_ch.close()

    def _reset_for_reconnect(self) -> None:
        # a new connection is a new session, reseeded from the history; the rest of what the
        # dropped one was carrying never arrives
        self._session_delegation_ids.clear()
        if self._duplex_idle and not self._msg_ch.closed:
            for _ in range(self._msg_ch.qsize()):
                msg = self._msg_ch.recv_nowait()
                if not isinstance(msg, (_SavedInstructions, _SavedThinking, _SavedConfig)):
                    self._msg_ch.send_nowait(msg)
        self._bstream.clear()
        self._input_resampler = None
        self._session_started_fut = asyncio.Future()
        self._session_closed_fut = asyncio.Future()
        self._end_speech("user")
        self._speech.clear()
        self._reply_times.clear()
        self._delegation = None
        self._backend_running_responses.clear()
        self._backend_open_calls.clear()
        self._backend_response_pending = False
        self._continuation_request_id = None
        # the new session continues nothing the dropped one ran, so each response is its last
        for d_id in list(self._backend_responses):
            self._end_backend_response(d_id, error="session_reconnected")
        if not self._paused_for_inactivity:
            self._delegate_request_id = None
        self._usage_total = types.Usage()
        self._session_id = None

    def _create_ws_url_and_headers(self) -> tuple[str, dict[str, str]]:
        headers = {"User-Agent": "LiveKit Agents"}
        if not self._opts.is_azure:
            headers["Authorization"] = f"Bearer {self._opts.api_key}"
        elif self._opts.entra_token:
            headers["Authorization"] = f"Bearer {self._opts.entra_token}"
        elif self._opts.api_key:
            # Azure answers a bearer api key with a redirect to ?api-key=, which aiohttp does not
            # follow for a websocket, so the key goes in its own header
            headers["api-key"] = self._opts.api_key
        if self._opts.service_tier:
            headers["OpenAI-Service-Tier"] = self._opts.service_tier
        return _live_sessions_url(self._opts.base_url, is_azure=self._opts.is_azure), headers

    async def _create_ws_conn(self) -> aiohttp.ClientWebSocketResponse:
        url, headers = self._create_ws_url_and_headers()
        if lk_oai_debug:
            logger.debug("connecting to GPT-Live API", extra={"lk.pii.url": url})

        t0 = time.perf_counter()
        try:
            ws = await asyncio.wait_for(
                self._live_model._ensure_http_session().ws_connect(url=url, headers=headers),
                self._opts.conn_options.timeout,
            )
            self._report_connection_acquired(time.perf_counter() - t0)
            return ws
        except aiohttp.ClientResponseError as e:
            raise self._create_ws_response_error(e) from None
        except (aiohttp.ClientError, asyncio.TimeoutError):
            raise APIConnectionError(
                f"{self._live_model._provider_label} connection error"
            ) from None

    def _create_ws_response_error(self, error: aiohttp.ClientResponseError) -> APIError:
        """Map a refused handshake to a generic provider connection error.

        Transports can override this hook to preserve gateway status and diagnostics.
        """
        return APIConnectionError(f"{self._live_model._provider_label} connection error")

    async def _run_ws(self, ws_conn: aiohttp.ClientWebSocketResponse) -> None:
        closing = False
        idle = self._duplex_idle

        async def _close_ws() -> None:
            nonlocal closing
            deadline = time.perf_counter() + 1
            if not closing:
                closing = True
                if self._session_start_sent:
                    with contextlib.suppress(Exception):
                        send = self._ws_send(ws_conn, types.SessionCloseEvent())
                        await asyncio.wait_for(send, timeout=1 if self._idle_requested else None)
            if idle is not None and idle.requested.is_set():
                # Give final usage one second before speech can shorten the wait.
                wake = asyncio.create_task(idle.wait_for_wake(after=deadline - time.perf_counter()))
                tasks.append(wake)
                await asyncio.wait(
                    [self._session_closed_fut, wake, recv_task],
                    timeout=_SESSION_CLOSE_TIMEOUT,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if recv_task.done():
                    recv_task.result()
                return
            if self._session_started_fut.done() and not self._session_started_fut.cancelled():
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(
                        asyncio.shield(self._session_closed_fut), _SESSION_CLOSE_TIMEOUT
                    )
            await ws_conn.close()

        async def _send_task() -> None:
            nonlocal closing
            # instructions, voice and history are immutable once the session starts
            await self._configured.wait()
            if self._closing:
                # closed before the configuration landed; there is no session to start or drain
                closing = True
                await ws_conn.close()
                return
            start = self._session_start_event()
            self._session_start_sent = True
            await self._ws_send(ws_conn, start)
            muted = self._input_muted
            # the protocol asks for session.started before any audio or command goes out
            started = self._session_started_fut
            timeout = self._opts.conn_options.timeout if self._paused_for_inactivity else None
            await asyncio.wait([started], timeout=timeout)
            if not started.done():
                raise APIConnectionError("GPT-Live session did not start")
            if started.cancelled():
                await _close_ws()
                return
            if self._paused_for_inactivity:
                # Changes during setup do not enter the queue. Recheck after each write.
                applied = False
                while applied != self._input_muted:
                    applied = self._input_muted
                    event = types.InputAudioMuteEvent if applied else types.InputAudioUnmuteEvent
                    await self._ws_send(ws_conn, event(event_id=utils.shortuuid("mute_")))
            elif muted:
                # a new connection is a new session, and a session starts unmuted, so the mute
                # the app asked for is re-applied before this one can hear anything
                await self._ws_send(
                    ws_conn, types.InputAudioMuteEvent(event_id=utils.shortuuid("mute_"))
                )
            if idle is not None:
                idle.connected()
            self._trim_queued_audio()
            async for msg in self._msg_ch:
                self._writing_input = isinstance(msg, types.InputAudioAppendEvent)
                if idle is not None:
                    idle.input_done(msg)
                await self._ws_send(ws_conn, msg)
                self._writing_input = False

            await _close_ws()

        async def _recv_task() -> None:
            while True:
                try:
                    msg = await ws_conn.receive()
                except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError):
                    raise APIConnectionError("GPT-Live receive failed") from None
                if msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    if closing or self._session_closed_fut.done():
                        return
                    raise APIConnectionError(
                        f"{self._live_model._provider_label} connection closed unexpectedly"
                    )
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue

                event = json.loads(msg.data)
                self.emit("openai_server_event_received", event)
                # while closing only the shutdown events matter; the framework has torn down
                if self._closing and event.get("type") not in _CLOSING_EVENTS:
                    continue
                # An idle pause still needs the caller's last words for the next session.
                if self._idle_requested and event.get("type") not in _IDLE_DRAIN_EVENTS:
                    continue
                try:
                    self._handle_event(event)
                except Exception as e:
                    if isinstance(e, APIError) and not e.retryable:
                        raise
                    logger.warning(
                        "failed to handle gpt-live event",
                        extra={"type": event.get("type"), "error_type": type(e).__name__},
                    )

        send_task = asyncio.create_task(_send_task(), name="_send_task")
        recv_task = asyncio.create_task(_recv_task(), name="_recv_task")
        tasks: list[asyncio.Task[Any]] = [recv_task, send_task]
        if idle is not None:
            tasks.append(asyncio.create_task(idle.requested.wait()))
        wait_reconnect_task: asyncio.Task | None = None
        if self._opts.max_session_duration is not None:
            wait_reconnect_task = asyncio.create_task(
                asyncio.sleep(self._opts.max_session_duration), name="_timeout_task"
            )
            tasks.append(wait_reconnect_task)
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if idle is not None:
                idle.disconnected()
            for task in done:
                if task != wait_reconnect_task:
                    task.result()
            if wait_reconnect_task in done or self._idle_requested:
                if self._paused_for_inactivity and not self._session_started_fut.done():
                    raise APIConnectionError("GPT-Live session did not start")
                await utils.aio.cancel_and_wait(send_task)
                await _close_ws()
        except APIConnectionError as e:
            if not self._idle_requested or not e.retryable:
                raise
        finally:
            self._writing_input = False
            await utils.aio.cancel_and_wait(*tasks)
            if self._idle_requested:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(ws_conn.close(), 0.25)
            else:
                await ws_conn.close()

    async def _ws_send(
        self, ws_conn: aiohttp.ClientWebSocketResponse, event: types.ClientEvent | dict[str, Any]
    ) -> None:
        raw = event if isinstance(event, dict) else event.model_dump(exclude_none=True)
        if self._duplex_idle and isinstance(event, types._ContextAppendEvent):
            if event.delegation_id not in self._session_delegation_ids:
                raw["delegation_id"] = None
        self.emit("openai_client_event_queued", raw)
        if lk_oai_debug and raw.get("type") != "session.input_audio.append":
            logger.debug("gpt-live client event", extra={"lk.pii.event": raw})
        try:
            await ws_conn.send_str(json.dumps(raw))
        except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError):
            raise APIConnectionError("GPT-Live send failed") from None

    # inbound events

    def _handle_event(self, event: dict[str, Any]) -> None:
        etype = event.get("type", "")
        if lk_oai_debug and etype != "session.output_audio.delta":
            logger.debug("gpt-live server event", extra={"lk.pii.event": event})

        if etype == "session.started":
            self._handle_session_started(types.SessionStartedEvent.construct(**event))
        elif etype == "session.output_audio.delta":
            self._handle_output_audio_delta(types.OutputAudioDeltaEvent.construct(**event))
        elif etype == "session.output_transcript.delta":
            self._handle_transcript_delta(
                "assistant", types.TranscriptDeltaEvent.construct(**event)
            )
        elif etype == "session.input_transcript.delta":
            self._handle_transcript_delta("user", types.TranscriptDeltaEvent.construct(**event))
        elif etype == "session.delegation.created":
            self._handle_delegation_created(types.SessionDelegationCreatedEvent.construct(**event))
        elif etype == "decision.event":
            self.emit("decision_event", types.DecisionEventEnvelope.construct(**event))
        elif etype == "response.event":
            self._handle_response_event(types.ResponseEventEnvelope.construct(**event))
        elif etype == "session.usage.updated":
            self._handle_session_usage_updated(types.SessionUsageUpdatedEvent.construct(**event))
        elif etype == "session.closed":
            self._handle_session_closed(types.SessionClosedEvent.construct(**event))
        elif etype == "error":
            self._handle_error(types.ErrorEvent.construct(**event).error)
        elif etype in (
            "session.updated",
            "session.input_audio.muted",
            "session.input_audio.unmuted",
            "session.instructions.appended",
            "session.thinking.appended",
            "session.commentary.appended",
        ):
            # Context append receipts arrive at the estimated injection end, not speech end.
            # Nothing waits on these acknowledgments.
            logger.debug(
                "gpt-live acknowledged a command",
                extra={"type": etype, "client_event_id": event.get("client_event_id")},
            )
        elif lk_oai_debug:
            logger.debug("unhandled gpt-live event", extra={"lk.pii.type": etype})

    def _handle_session_started(self, event: types.SessionStartedEvent) -> None:
        self._session_id = event.session.id or self._session_id
        self._num_retries = 0
        if not self._session_started_fut.done():
            self._session_started_fut.set_result(None)

    def _handle_output_audio_delta(self, event: types.OutputAudioDeltaEvent) -> None:
        # every frame is published, silence included: the framework decides what plays
        if not (data := base64.b64decode(event.delta or "")):
            return
        frame = rtc.AudioFrame(
            data=data,
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
            samples_per_channel=len(data) // 2,
        )
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            self._audio_ch.send_nowait(llm.DuplexAudioFrame(frame=frame))

    def _handle_transcript_delta(self, role: Role, event: types.TranscriptDeltaEvent) -> None:
        if not event.delta:
            return
        speech = self._speech.get(role)
        ends = False
        if role == "user":
            # the caller's turn is everything they say until the model replies, however long they
            # pause. a fragment from after the reply starts the next turn if the caller paused
            # there; if they talked through it, the model was talking over them and did not reply
            if (
                speech is not None
                and (reply_time := self._turn_reply_time(speech)) is not None
                and (start_time := event.start_ms) is not None
                and start_time > reply_time
            ):
                ends = speech.end_ms is not None and start_time - speech.end_ms > _MIN_SILENCE_MS
                if not ends:
                    self._reply_times = [t for t in self._reply_times if t >= start_time]
        else:
            # a pause on the model's clock ends its message even when its fragments arrived
            # together, and so does the caller speaking within a silence of the model's
            user = self._speech.get("user")
            ends = (
                speech is not None
                and speech.end_ms is not None
                and event.start_ms is not None
                and (
                    event.start_ms - speech.end_ms > _MIN_SILENCE_MS
                    or (
                        user is not None
                        and user.start_ms is not None
                        and user.end_ms is not None
                        and speech.end_ms <= user.start_ms
                        and user.end_ms <= event.start_ms
                    )
                )
            )
        if ends:
            self._end_speech(role)
            speech = None
        if speech is None:
            speech = self._speech[role] = _Speech(
                message_id=utils.shortuuid("speech_"),
                start_ms=event.start_ms,
                # the service runs one delegation at a time, so work already running covers the
                # turn: the model starts none for it, and it would queue behind the work anyway
                delegated=role == "user" and self.background_work_running,
            )
            if role == "assistant":
                self._reply_times.append(math.inf if event.start_ms is None else event.start_ms)
            elif event.start_ms is not None:
                # a message the model began before this turn did is no reply to it
                start_ms = event.start_ms
                self._reply_times = [t for t in self._reply_times if t > start_ms]
            self._history.insert(
                llm.ChatMessage(
                    id=speech.message_id,
                    role=role,
                    content=[""],
                    # spoken, not typed: what tells transcribed messages from the app's
                    transcript_confidence=1.0 if role == "user" else None,
                )
            )
            if role == "user":
                self.emit(
                    "input_speech_started",
                    llm.InputSpeechStartedEvent(started_at=speech.started_at),
                )
        if role == "assistant" and (user := self._speech.get("user")) is not None:
            # the model's transcript reaching past the caller's pause ends their replied turn: it
            # runs behind the caller's, so their words from before it have arrived already
            if (
                user.end_ms is not None
                and event.start_ms is not None
                and event.start_ms - user.end_ms > _MIN_SILENCE_MS
                and self._turn_reply_time(user) is not None
            ):
                self._end_speech("user")
        speech.text += event.delta
        # the next fragment arrives only once its span ends, so the caller's quiet starts here
        speech.quiet_ms = (
            event.start_ms - event.end_ms
            if event.start_ms is not None and event.end_ms is not None
            else 0
        )
        if event.end_ms is not None:
            speech.end_ms = max(speech.end_ms or 0, event.end_ms)
        if isinstance(message := self._history.get_by_id(speech.message_id), llm.ChatMessage):
            message.content[0] = speech.text

        if role == "user":
            self.emit(
                "input_audio_transcription_completed",
                llm.InputTranscriptionCompleted(
                    item_id=speech.message_id,
                    transcript=speech.text,
                    is_final=False,
                    # the model answers over the caller, so the turn is stamped where it began
                    turn_started_at=speech.started_at,
                ),
            )
        else:
            self.emit(
                "transcript_delta",
                llm.DuplexOutputTranscriptDelta(
                    text=event.delta, start_ms=event.start_ms, end_ms=event.end_ms
                ),
            )

    def _turn_reply_time(self, user: _Speech) -> float | None:
        """The first reply time after the caller's turn began, or None."""
        start_ms = user.start_ms
        return min((t for t in self._reply_times if start_ms is None or t > start_ms), default=None)

    def _end_speech(self, role: Role) -> None:
        """Close a speaker's message; for the user this is the end of their turn."""
        if (speech := self._speech.pop(role, None)) is None or role != "user":
            return
        # the turn's reply is spent, with every earlier or untimed one; later ones await their turn
        if (reply_time := self._turn_reply_time(speech)) is not None:
            self._reply_times = [t for t in self._reply_times if reply_time < t < math.inf]
        # the final transcript goes out first, so nothing waits for one after the stop
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=speech.message_id,
                transcript=speech.text,
                is_final=True,
                turn_started_at=speech.started_at,
                delegated=(
                    speech.delegated or self.background_work_running
                    if self._opts.delegation != "decisions"
                    else None
                ),
            ),
        )
        self.emit(
            "input_speech_stopped", llm.InputSpeechStoppedEvent(user_transcription_enabled=False)
        )

    def _handle_delegation_created(self, event: types.SessionDelegationCreatedEvent) -> None:
        delegation = event.delegation
        if not delegation.id:
            logger.warning("gpt-live delegation has no id; nothing can answer it")
            return
        if self._duplex_idle is not None:
            self._session_delegation_ids.add(delegation.id)
        manual = (
            event.client_event_id is not None and event.client_event_id == self._delegate_request_id
        )
        if not manual:
            # delegating is the model replying to the caller, whether or not it speaks
            reply_time = math.inf if event.offset_ms is None else event.offset_ms
            self._reply_times.append(reply_time)
            self._delegation = (delegation.id, reply_time)
        # Azure never echoes client_event_id, so there any delegation without one ends the wait
        if manual or (self._opts.is_azure and event.client_event_id is None):
            self._delegate_request_id = None
        self._emit_delegation(
            delegation.id,
            source="manual" if manual else "model",
            mode="client" if delegation.target == "client" else "responses",
        )

    def _emit_delegation(
        self,
        delegation_id: str,
        *,
        source: Literal["model", "manual"],
        mode: Literal["responses", "client"],
    ) -> None:
        speech = self._speech.get("user")
        if speech is not None:
            speech.delegated = True
        self.emit(
            "delegation_created",
            GPTLiveDelegation(
                id=delegation_id,
                source=source,
                mode=mode,
                pending_transcript=speech.text if speech else "",
            ),
        )

    def _handle_response_event(self, envelope: types.ResponseEventEnvelope) -> None:
        # the inner event carries no response id, so a delegation's responses are followed in
        # sequence: a continuation is the next response.created under the same delegation, and a
        # response the application started itself has a null delegation
        event = envelope.event
        response = event.response
        d_id = envelope.delegation_id

        if event.type == "response.created":
            self._backend_running_responses[d_id] = set()
            self._continuation_request_id = None
            self._end_backend_response(d_id, error="superseded")
            self._backend_responses[d_id] = _DelegatedResponse(
                delegation_id=d_id,
                provider=self._live_model.provider,
                model=self._opts.responses.get("model", DEFAULT_BACKEND_MODEL),
                instructions=self._opts.responses.get("instructions"),
                started_at=time.time(),
                ended_at=0.0,
            )

        elif event.type == "response.output_item.done":
            # only the completed item carries the name, call id and arguments together
            item = event.item
            if (
                item is not None
                and item.type == "message"
                and item.status == "completed"
                and (backend := self._backend_responses.get(d_id)) is not None
            ):
                for part in item.content or []:
                    # parsed without validation, so a part the service reshapes is skipped
                    if isinstance(part, types.OutputContentPart):
                        backend.text += part.text or part.refusal or ""
            if item is None or item.type != "function_call":
                return
            if item.status != "completed":
                logger.debug(
                    "gpt-live ignoring incomplete function call",
                    extra={"function": item.name, "status": item.status},
                )
                return
            if not item.call_id or not item.name or item.arguments is None:
                logger.warning(
                    "gpt-live dropping function call with missing fields",
                    extra={"call_id": item.call_id, "function": item.name},
                )
                return
            if (calls := self._backend_running_responses.get(d_id)) is None:
                logger.warning(
                    "gpt-live function call outside a known response",
                    extra={"call_id": item.call_id, "function": item.name, "delegation_id": d_id},
                )
                calls = self._backend_open_calls
            if item.call_id in calls:
                return
            calls.add(item.call_id)

            fnc_call = llm.FunctionCall(
                id=item.id or utils.shortuuid("fc_"),
                call_id=item.call_id,
                name=item.name,
                arguments=item.arguments,
            )
            # the tool reads the chat context, so the request it serves is committed first, once.
            # a turn that began after the delegation is not its request
            if (
                (user := self._speech.get("user")) is not None
                and self._delegation is not None
                and self._delegation[0] == d_id
                and (user.start_ms or 0) < self._delegation[1]
            ):
                self._delegation = None
                self._end_speech("user")
            self._history.insert(fnc_call)
            if (backend := self._backend_responses.get(d_id)) is not None:
                backend.function_calls.append(fnc_call)
            self.emit("function_call", fnc_call)

        elif event.type == "response.completed":
            backend = self._backend_responses.get(d_id)
            metrics: LLMMetrics | None = None
            if response is not None and (usage := response.usage) is not None:
                # the voice model is billed by duration; these tokens are the backend's and are
                # reported under its name
                metrics = LLMMetrics(
                    label=self._live_model.label,
                    request_id=response.id or "",
                    timestamp=time.time(),
                    duration=time.time() - backend.started_at if backend else 0,
                    ttft=-1,
                    cancelled=False,
                    prompt_tokens=usage.input_tokens,
                    prompt_cached_tokens=usage.input_tokens_details.cached_tokens,
                    cache_creation_tokens=usage.input_tokens_details.cache_write_tokens,
                    completion_tokens=usage.output_tokens,
                    reasoning_tokens=usage.output_tokens_details.reasoning_tokens,
                    total_tokens=usage.total_tokens,
                    tokens_per_second=0,
                    metadata=Metadata(
                        model_name=response.model
                        or self._opts.responses.get("model", DEFAULT_BACKEND_MODEL),
                        model_provider=self._live_model.provider,
                    ),
                )
                self.emit("metrics_collected", metrics)
            # a response that called a tool is continued once every result is in
            if (calls := self._backend_running_responses.pop(d_id, None)) is not None:
                self._backend_open_calls |= calls
            self._maybe_continue_response()
            self._end_backend_response(d_id, response=response, metrics=metrics)

        elif event.type in ("response.failed", "response.incomplete"):
            logger.warning(
                "gpt-live backend response did not complete",
                extra={
                    "type": event.type,
                    "delegation_id": d_id,
                    ATTR_LK_ERROR: response.error if response else None,
                    "lk.pii.incomplete_details": response.incomplete_details if response else None,
                },
            )
            # a code, never the message: it is free-form and may carry user data
            error = (response.error if response else None) or {}
            incomplete = (response.incomplete_details if response else None) or {}
            # the service discards a failed response's calls: an output for one is refused, so
            # it goes to the voice model as context instead
            self._backend_running_responses.pop(d_id, None)
            # an output sent while the response ran still continues the chain
            self._maybe_continue_response()
            self._end_backend_response(
                d_id,
                response=response,
                error=error.get("code") or incomplete.get("reason") or event.type,
            )

    def _end_backend_response(
        self,
        d_id: str | None,
        *,
        response: types.ResponseSnapshot | None = None,
        metrics: LLMMetrics | None = None,
        error: str | None = None,
    ) -> None:
        if (backend := self._backend_responses.pop(d_id, None)) is None:
            return
        backend.ended_at = time.time()
        backend.metrics = metrics
        backend.error = error
        # the backend continues a delegation only when asked: this response is its last unless
        # another of its responses runs, a call waits for its output, or a continuation is pending
        backend.final = not (
            d_id in self._backend_running_responses
            or self._backend_open_calls
            or self._backend_response_pending
            or self._continuation_request_id
        )
        if response is not None:
            backend.response_id = response.id
            backend.response_model = response.model
        self.emit("_delegated_response", backend)

    def _maybe_continue_response(self) -> None:
        # one response.create continues the chain, and only once nothing is still asking and every
        # call in the conversation has its answer: the service refuses a partial batch
        if (
            self._backend_running_responses
            or self._backend_open_calls
            or not self._backend_response_pending
        ):
            return
        self._backend_response_pending = False
        self._continuation_request_id = utils.shortuuid("response_create_")
        self.send_event(types.ResponseCreateEvent(event_id=self._continuation_request_id))

    @property
    def background_work_running(self) -> bool:
        # client work is the application's, so nothing here knows whether it still runs
        return bool(
            self._backend_running_responses
            or self._backend_open_calls
            or self._backend_response_pending
            or self._continuation_request_id
            or self._delegate_request_id
        )

    # metrics and errors

    def _handle_session_usage_updated(self, event: types.SessionUsageUpdatedEvent) -> None:
        if event.context_window is not None and event.context_window.usage_ratio is not None:
            logger.debug(
                "gpt-live context window utilization",
                extra={"usage_ratio": event.context_window.usage_ratio},
            )
        self._handle_usage(event.usage)

    def _handle_session_closed(self, event: types.SessionClosedEvent) -> None:
        logger.debug(
            "gpt-live session closed",
            extra={"reason": event.reason, "session_id": self._session_id},
        )
        self._handle_usage(event.usage)
        if not self._session_closed_fut.done():
            self._session_closed_fut.set_result(None)

    def _handle_usage(self, usage: types.Usage) -> None:
        # reported cumulatively for the whole session, so only the delta goes to the collectors
        previous, self._usage_total = self._usage_total, usage
        self.emit(
            "metrics_collected",
            RealtimeModelMetrics(
                timestamp=time.time(),
                request_id=self._session_id or "",
                ttft=-1,
                duration=0,
                session_duration=max(0.0, usage.seconds - previous.seconds),
                cancelled=False,
                label=self._live_model.label,
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                tokens_per_second=0,
                input_token_details=RealtimeModelMetrics.InputTokenDetails(),
                output_token_details=RealtimeModelMetrics.OutputTokenDetails(),
                metadata=Metadata(
                    model_name=self._live_model.model, model_provider=self._live_model.provider
                ),
            ),
        )

    def _handle_error(self, error: types.ErrorBody) -> None:
        # a refused response.create starts nothing; on Azure an error may carry no id, so any counts
        azure_no_id = self._opts.is_azure and error.client_event_id is None
        if azure_no_id or error.client_event_id == self._delegate_request_id:
            self._delegate_request_id = None
        if azure_no_id or error.client_event_id == self._continuation_request_id:
            self._continuation_request_id = None
        logger.error(
            "gpt-live returned an error",
            extra={ATTR_LK_ERROR: error.model_dump(exclude_none=True)},
        )
        recoverable = not self._is_fatal_error(error)
        api_error = APIError(
            message="GPT-Live returned an error",
            retryable=recoverable,
        )
        if not recoverable:
            raise api_error
        self._emit_error(api_error, recoverable=True)

    def _is_fatal_error(self, error: types.ErrorBody) -> bool:
        # match either field: OpenAI has changed the code while keeping the type (#7805)
        code, type_ = error.code, error.type
        return (isinstance(code, str) and code in _FATAL_ERROR_CODES) or (
            isinstance(type_, str) and type_ in _FATAL_ERROR_CODES
        )

    def _emit_error(self, error: Exception, recoverable: bool) -> None:
        self.emit(
            "error",
            llm.RealtimeModelError(
                timestamp=time.time(),
                label=self._live_model.label,
                error=error,
                recoverable=recoverable,
            ),
        )

    # DuplexSession interface

    @property
    def session_id(self) -> str | None:
        """The service's id for the current connection."""
        return self._session_id

    @property
    def audio_stream(self) -> AsyncIterable[llm.DuplexAudioFrame]:
        return self._audio_ch

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools.copy()

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if self._duplex_idle is not None:
            if not self._duplex_idle.accepting_audio:
                return
            if self._input_muted:
                frame = utils.audio.silence_frame_like(frame)
        # without a transcript to show the pause, the caller's turn ends on their own audio
        # pushed since their last fragment
        if (speech := self._speech.get("user")) is not None:
            speech.quiet_ms += round(frame.duration * 1000)
            if speech.quiet_ms >= _FALLBACK_SILENCE_MS and self._duplex_idle is None:
                self._end_speech("user")

        if self._input_resampler and frame.sample_rate != self._input_resampler._input_rate:
            self._input_resampler = None
        if self._input_resampler is None and (
            frame.sample_rate != SAMPLE_RATE or frame.num_channels != NUM_CHANNELS
        ):
            self._input_resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate, output_rate=SAMPLE_RATE, num_channels=NUM_CHANNELS
            )
        frames = self._input_resampler.push(frame) if self._input_resampler else [frame]
        for f in frames:
            self._send_audio(self._bstream.write(f.data.tobytes()))
        # A transcript handler may clear or mute input, including this frame.
        if self._duplex_idle and speech and speech.quiet_ms >= _FALLBACK_SILENCE_MS:
            self._end_speech("user")

    def _flush_input(self) -> None:
        if self._input_resampler:
            for frame in self._input_resampler.flush():
                self._send_audio(self._bstream.write(frame.data.tobytes()))
            self._input_resampler = None
        self._send_audio(self._bstream.flush())

    def _send_audio(self, packets: list[rtc.AudioFrame]) -> None:
        for packet in packets:
            msg = types.InputAudioAppendEvent(audio=base64.b64encode(packet.data).decode("utf-8"))
            if idle := self._duplex_idle:
                idle.last_input = msg
            self.send_event(msg)

    def create_decision(self) -> str:
        """Evaluate the Decisions delegation's questions and return the command event id.

        Requires ``delegation="decisions"``; transcript triggers configure automatic
        evaluations only. Results arrive through ``decision_event``. The command id does not correlate
        with upstream decision event ids.
        """
        if self._opts.delegation != "decisions":
            raise ValueError("manual evaluation requires Decisions delegation")
        event_id = utils.shortuuid("decision_")
        self.send_event(types.DecisionCreateEvent(event_id=event_id))
        return event_id

    def append_instructions(self, text: str, *, delegation_id: str | None = None) -> None:
        """Add a standing rule to the model's instructions, capped at 500 tokens."""
        self._append(types.InstructionsAppendEvent, text, delegation_id)

    def append_thinking(self, text: str, *, delegation_id: str | None = None) -> None:
        """Give the model something to know without saying it, capped at 500 tokens."""
        self._append(types.ThinkingAppendEvent, text, delegation_id)

    def append_commentary(self, text: str, *, delegation_id: str | None = None) -> None:
        """Give the model something to say once, in its own words, capped at 500 tokens.

        Under client delegation this answers a :class:`GPTLiveDelegation`; repeated calls with the
        same ``delegation_id`` continue that work.
        """
        self._append(types.CommentaryAppendEvent, text, delegation_id)

    def _append(
        self,
        event_cls: type[types.InstructionsAppendEvent]
        | type[types.ThinkingAppendEvent]
        | type[types.CommentaryAppendEvent],
        text: str,
        delegation_id: str | None,
    ) -> None:
        if delegation_id in self._local_delegation_ids:
            # the service would refuse an id it never issued; without one the model just says it
            delegation_id = None
        if self._duplex_idle and delegation_id is None:
            if event_cls is types.InstructionsAppendEvent:
                self._standing_instructions.append(text)
                event_cls = _SavedInstructions
            elif event_cls is types.ThinkingAppendEvent:
                self._history.add_message(role="developer", content=text)
                event_cls = _SavedThinking
            if event_cls in (_SavedInstructions, _SavedThinking) and (
                not self._session_start_sent or self._idle_requested
            ):
                return
        self.send_event(
            event_cls(
                event_id=utils.shortuuid("append_"), delegation_id=delegation_id, content=text
            )
        )

    def delegate(self, instructions: str | None = None) -> None:
        """Start a delegation on the conversation so far, for a turn the model did not delegate.

        Under ``delegation="responses"`` the backend runs it after any work already running, with
        ``instructions`` as a developer note; it is refused while a function call waits for its
        output or an earlier request has not started yet, so that raises ``RealtimeError``. Under
        client delegation the application answers its ``delegation_created`` like any other.
        """
        if self._opts.delegation == "decisions":
            raise llm.RealtimeError("gpt-live decisions delegation has nothing to delegate to")
        if not self._session_start_sent and not self._paused_for_inactivity:
            raise llm.RealtimeError("gpt-live cannot delegate before the session starts")

        if self._opts.delegation == "client":
            delegation_id = utils.shortuuid("lk_delegation_")
            self._local_delegation_ids.add(delegation_id)
            if instructions:
                self.append_thinking(instructions)
            self._emit_delegation(delegation_id, source="manual", mode="client")
            return

        if self._delegate_request_id is not None:
            raise llm.RealtimeError("gpt-live is still waiting for the last delegate() request")
        # a call counts from its output_item.done, before its response completes
        if self._backend_open_calls or any(self._backend_running_responses.values()):
            raise llm.RealtimeError("gpt-live cannot delegate while a function call is open")
        if instructions:
            self.send_event(
                types.ResponseItemCreateEvent(
                    event_id=utils.shortuuid("delegate_note_"),
                    item=EasyInputMessage(type="message", role="developer", content=instructions),
                )
            )
        # its delegation_created comes back from the service, which echoes this id
        self._delegate_request_id = utils.shortuuid("delegate_")
        self.send_event(types.ResponseCreateEvent(event_id=self._delegate_request_id))

    @property
    def _delegation_detection(self) -> llm.DelegationDetectionOptions | None:
        return self._opts.delegation_recovery

    def mute_input(self) -> None:
        """Replace microphone input with silence; the model keeps generating and speaking.

        The state is remembered and re-applied to any session a reconnect opens.
        """
        self._input_muted = True
        if self._duplex_idle is not None:
            self._duplex_idle.set_muted(True)
        self.send_event(types.InputAudioMuteEvent(event_id=utils.shortuuid("mute_")))

    def unmute_input(self) -> None:
        self._input_muted = False
        if self._duplex_idle is not None:
            self._duplex_idle.set_muted(False)
        self.send_event(types.InputAudioUnmuteEvent(event_id=utils.shortuuid("unmute_")))

    async def aclose(self) -> None:
        closed = await self._release_and_close()
        with contextlib.suppress(asyncio.CancelledError):
            await closed

    async def _release_and_close(self) -> asyncio.Future[None]:
        cancel_wake = self._paused_for_inactivity and not self._session_start_sent
        await super().aclose()
        for d_id in list(self._backend_responses):
            self._end_backend_response(d_id, error="session_closed")
        if not self._session_started_fut.done():
            self._session_started_fut.cancel()
        self._msg_ch.close()
        if cancel_wake:
            return asyncio.create_task(utils.aio.cancel_and_wait(self._main_atask))
        # the main task sends session.close, then waits for the final usage in session.closed
        return self._main_atask

    # framework hooks

    async def _update_instructions(self, instructions: str) -> None:
        if self._session_start_sent and instructions != self._instructions:
            raise llm.RealtimeError(
                "gpt-live voice instructions are immutable after session start; use "
                "append_instructions for a standing rule"
            )
        self._instructions = instructions

    async def _update_tools(self, tools: list[llm.Tool]) -> None:
        self._tools = llm.ToolContext(tools)
        if self._opts.delegation != "responses":
            if tools:
                # dropping them silently leaves an agent whose tools simply never run
                raise llm.RealtimeError(
                    f"gpt-live {self._opts.delegation} delegation has no tool channel, so the model can never call "
                    f"{sorted(tool.id for tool in self._tools.flatten())}. Leave the agent's tools "
                    "empty and answer delegation_created with append_commentary, or pass "
                    'delegation="responses" to run tools on the backend model.'
                )
            return
        self._send_delegation_update(
            types.ResponsesConfig(
                tools=_build_delegation_tools(
                    self._tools.flatten(), self._live_model._provider_tool_config
                )
            )
        )

    def _append_chat(self, text: str, *, instruction: bool) -> None:
        # Chat items already belong to history. An explicit append saves its own context.
        if self._duplex_idle:
            self._append(_SavedInstructions if instruction else _SavedThinking, text, None)
        elif instruction:
            self.append_instructions(text)
        else:
            self.append_thinking(text)

    async def _append_items(self, items: list[llm.ChatItem]) -> None:
        self._history.insert(items)
        if not self._session_start_sent or self._idle_requested:
            return  # startup history, rendered into session.start

        # a system or developer message is a standing rule for the voice model, a tool result
        # answering a call the backend delegated goes back on the backend's channel, and everything
        # else is context for the voice model, as one append
        backend_outputs: list[llm.FunctionCallOutput] = []
        lines: list[str] = []
        for item in items:
            if isinstance(item, llm.ChatMessage) and item.role in ("system", "developer"):
                if text := item.text_content:
                    self._append_chat(text, instruction=True)
            elif isinstance(item, llm.FunctionCallOutput) and (
                item.call_id in self._backend_open_calls
                or any(item.call_id in c for c in self._backend_running_responses.values())
            ):
                backend_outputs.append(item)
            elif (rendered := _render_item(item)) is not None:
                lines.append("{}: {}".format(*rendered))

        if lines:
            self._append_chat("\n".join(lines), instruction=False)

        for output in backend_outputs:
            self.send_event(
                types.ResponseItemCreateEvent(
                    event_id=utils.shortuuid("tool_output_"),
                    item=FunctionCallOutput(
                        type="function_call_output", call_id=output.call_id, output=output.output
                    ),
                )
            )
            self._backend_open_calls.discard(output.call_id)
            for calls in self._backend_running_responses.values():
                calls.discard(output.call_id)
        if backend_outputs:
            if silenced := [o.name or o.call_id for o in backend_outputs if not o.reply_required]:
                logger.warning(
                    "a tool result wants no reply, but GPT Live will answer it anyway: the "
                    "backend has no way to close a call without a spoken continuation, and an "
                    "unanswered call holds every later tool call. Continuing regardless",
                    extra={"functions": silenced},
                )
            self._backend_response_pending = True
            self._maybe_continue_response()

        # TODO: under client delegation, answer a GPTLiveDelegation handled as a tool call with
        # append_commentary(output, delegation_id=...) here; nothing reaches the model for it yet
        # A manual call to append_commentary() is the only way to answer a GPTLiveDelegation for now

    def _send_unheard_results_note(self, note: str) -> None:
        if not self._opts.resend_unheard_results:
            return
        logger.info(
            "gpt-live resending results the caller did not hear", extra={"lk.pii.text": note}
        )
        self.append_commentary(note)

    def _generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> None:
        if is_given(instructions):
            self.append_commentary(f"{_ASK_INSTRUCTED}\n\n{instructions}")
            return
        # a typed message still the newest thing said rides in the ask, once; after speech has
        # moved the conversation on, the ask points at the context instead
        newest = self._history.items[-1] if self._history.items else None
        if self._duplex_idle:
            # Added instructions and notes do not replace a typed question.
            for newest in reversed(self._history.items):
                if newest.type != "message" or newest.role not in ("system", "developer"):
                    break
        typed = (
            newest.text_content
            if isinstance(newest, llm.ChatMessage)
            and newest.role == "user"
            and newest.transcript_confidence is None
            and newest.id != self._asked_item_id
            else None
        )
        self._asked_item_id = newest.id if newest is not None else None
        self.append_commentary(f"{_ASK_TYPED}\n\n{typed}" if typed else _ASK_BARE)

    def _update_options(
        self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN
    ) -> None:
        if is_given(tool_choice):
            self._opts.responses["tool_choice"] = tool_choice
            self._send_delegation_update(
                types.ResponsesConfig(tool_choice=_to_tool_choice(tool_choice))
            )


def _live_sessions_url(base_url: str, *, is_azure: bool) -> str:
    """The websocket URL of the sessions endpoint under ``base_url``, without a query string."""
    parsed = urlparse(base_url)
    scheme = {"http": "ws", "https": "wss"}.get(parsed.scheme, parsed.scheme)
    path = parsed.path.rstrip("/")
    if is_azure and path in ("", "/openai"):
        # Azure serves GPT-Live only on its v1 surface: /openai/live/sessions is a 404
        path = "/openai/v1"
    if not path.endswith("/live/sessions"):
        path = f"{path}/live/sessions"
    return urlunparse((scheme, parsed.netloc, path, "", "", ""))


def _to_tool_choice(tool_choice: llm.ToolChoice | None) -> str | dict[str, Any]:
    if isinstance(tool_choice, str):
        return tool_choice
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        return {"type": "function", "name": tool_choice["function"]["name"]}
    return "auto"


def _build_delegation_tools(
    tools: list[llm.Tool],
    provider_tool_config: Callable[[llm.ProviderTool], dict[str, Any] | None],
) -> list[dict[str, Any]]:
    oai_tools: list[dict[str, Any]] = []
    for tool in tools:
        if isinstance(tool, llm.FunctionTool):
            oai_tools.append(llm.utils.build_legacy_openai_schema(tool, internally_tagged=True))
        elif isinstance(tool, llm.RawFunctionTool):
            schema = dict(tool.info.raw_schema)
            schema.pop("meta", None)
            schema["type"] = "function"
            oai_tools.append(schema)
        elif isinstance(tool, llm.ProviderTool) and (config := provider_tool_config(tool)):
            oai_tools.append(config)
        else:
            logger.debug(
                "gpt-live delegation ignores unsupported tool", extra={"lk.pii.tool": tool}
            )
    return oai_tools


def _render_item(item: llm.ChatItem) -> tuple[types.InputRole, str] | None:
    """A context item as the role and text the Live API carries; tool traffic is narrated."""
    if isinstance(item, llm.ChatMessage):
        if not (text := item.text_content):
            return None
        return ("developer" if item.role == "system" else item.role), text
    if isinstance(item, llm.FunctionCall):
        return "developer", f"Called tool {item.name} with {item.arguments}"
    if isinstance(item, llm.FunctionCallOutput):
        verb = "failed with" if item.is_error else "returned"
        return "developer", f"Tool {item.name or item.call_id} {verb} {item.output}"
    return None
