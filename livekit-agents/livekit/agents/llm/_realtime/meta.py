# Copyright 2023 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Meta Muse Realtime Voice as a LiveKit realtime model.

Muse Realtime Voice is a speech-to-speech model: one WebSocket carries the user's audio in and
the voice model's speech and transcripts out, and the server detects turns. How LiveKit maps
onto it:

* The handshake, the connection's first frame, fixes the instructions, tools and history;
  there is no ``session.update``. The session connects once the agent has configured it, and
  a later change of instructions or tools reconnects (after the reply in progress, if any),
  carrying the whole conversation over as ``preseeded_history``. Sessions end after 60
  minutes and continue the same way. The server takes no user or assistant text items, so
  messages added or removed after a handshake stay in the local chat context and reach the
  server with the next handshake, and typed user input (``generate_reply(user_input=...)``)
  fails: the voice model takes the user's turns as speech.
* The voice model calls no functions itself; it delegates. Agent tools become RESPONSES
  delegation: the server's backend model calls them with ``delegation.tool_call``, their
  outputs go back with ``delegation.item.create`` and ``delegation.response.create``, and the
  voice model speaks the answer on its own. ``WebSearch()`` among the tools, or ``web_search=True``,
  lets the backend search the web too. With CLIENT delegation (an agent whose only tool
  is ``delegate``), the voice model's delegate call becomes a call to that tool, whose output
  is the delegation's result.
* A delegation takes one output per call, and any output ends the call. So a tool's progress
  outputs (a ``ctx.update()``, or the "still in progress" the framework sends when an
  interrupted turn stops waiting for a tool) stay off the wire, and the tool's real result,
  which the framework adds later as ``{call_id}_final``, goes out under the original call id.
  The voice model speaks it, so the reply the framework then asks for is an empty generation.
* ``response.create`` takes no parameters and is refused while a reply is generating, so a
  reply request waits for the active response to finish, and ``generate_reply``
  instructions go in as a developer instruction, which persists across turns; the
  delegation backend reads it too, as a task. A bare
  request gets a short developer instruction too when the conversation is empty (a greeting)
  or ends with an assistant turn (the server needs new context before it replies).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
import uuid
import weakref
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlparse

import aiohttp
import numpy as np

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    llm,
    utils,
)
from livekit.agents.inference._utils import (
    HEADER_INFERENCE_PROVIDER,
    RegionRestriction,
    create_access_token,
    get_inference_headers,
)
from livekit.agents.log import logger
from livekit.agents.metrics import LLMMetrics, RealtimeModelMetrics
from livekit.agents.metrics.base import Metadata
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from . import meta_api as proto
from .meta_tools import WebSearch

DEFAULT_URL = proto.DEFAULT_URL
DEFAULT_MODEL = proto.DEFAULT_MODEL
USER_AGENT = "Meta/1.0 (integration=LiveKit)"
# LiveKit Inference serves Muse's native protocol on its realtime route, under its model id
_INFERENCE_PATH = "/realtime"
_INFERENCE_MODEL_PREFIX = "meta/"
# the gateway replaces the handshake's credential with its own
_INFERENCE_ACCESS_TOKEN = "livekit-inference"

Voice = proto.Voice
TurnDetection = proto.TurnDetection
Delegation = Literal["auto", "responses", "client"]

# how long a sent reply request may wait for its response.created
_REPLY_TIMEOUT = 10.0
# After a push-to-talk commit, the server transcribes the turn before it answers, and ignores a
# response.create sent before then. Reply requests wait for the committed turn's final
# transcript, or this long if none comes (an empty commit).
_COMMIT_SETTLE_TIMEOUT = 5.0
# The server reports speech (speech_started) only once it has processed the audio, so a
# push-to-talk release can come before it. A release with no speech reported waits this long
# for a late speech_started before counting the turn as silent.
_SPEECH_GRACE = 1.0
# A CLIENT delegation can start before its turn's final transcript arrives; the delegate call
# waits this long for it before sending the transcript it has.
_DELEGATION_TRANSCRIPT_WAIT = 2.0
# a session the server closes sooner than this counts toward the retry limit
_MIN_SESSION_DURATION = 30.0
# WebSocket pings detect a connection that has gone away
_HEARTBEAT_INTERVAL = 15.0
# The server drops a connection whose client sends nothing for about 2 minutes, so once no input
# audio has been sent for this long (a muted microphone, push-to-talk between turns), the session
# streams silence in real time until input resumes.
_IDLE_SILENCE_AFTER = 30.0
_SILENCE_CHUNK_SECONDS = 0.1
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_DELEGATION_TYPES: dict[str, proto.DelegationType] = {
    "responses": "RESPONSES",
    "client": "CLIENT",
}
_CLOSED_MSG_TYPES = (
    aiohttp.WSMsgType.CLOSE,
    aiohttp.WSMsgType.CLOSED,
    aiohttp.WSMsgType.CLOSING,
)


@dataclass
class _InferenceOptions:
    api_key: str
    api_secret: str
    provider: str | None
    region_restriction: RegionRestriction | None = None


@dataclass
class _MuseOptions:
    access_token: str
    url: str
    delegation: Delegation | None
    session: proto.SessionConfig
    conn_options: APIConnectOptions
    web_search: bool = False
    inference: _InferenceOptions | None = None


class RealtimeModel(llm.RealtimeModel):
    """Meta Muse Realtime Voice, ready to pass to ``AgentSession(llm=...)`` or ``Agent(llm=...)``.

    The server detects turns and handles barge-in itself, so no VAD or turn detector is needed.
    """

    # Direct Meta connections require wss, except ws on localhost. LiveKit Inference
    # overrides this: hosted agents reach the gateway on an internal http:// URL.
    _allow_insecure_ws_url = False

    def __init__(
        self,
        *,
        api_key: str | None = None,
        access_token: str | None = None,
        model: str = DEFAULT_MODEL,
        url: str = DEFAULT_URL,
        voice: Voice | None = None,
        language: str | None = None,
        turn_detection: TurnDetection = "native_vad",
        endpointing_delay_ms: int | None = None,
        delegation: Delegation | None = "auto",
        responses_model: str | None = None,
        responses_instructions: str | None = None,
        reasoning_effort: str | None = None,
        max_output_tokens: int | None = None,
        backend_description: str | None = None,
        delegation_instructions: str | None = None,
        web_search: bool = False,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """Create a Muse Realtime Voice model.

        Args:
            api_key: Meta Model API key, sent on its own as the handshake's
                ``authorization.access_token``; a leading ``Bearer `` is stripped. Falls back to ``MODEL_API_KEY``, then
                ``META_API_KEY``.
            access_token: A token sent verbatim as the handshake's
                ``authorization.access_token``, instead of the API key.
            model: Muse Realtime Voice model identifier.
            url: Realtime WebSocket endpoint. Must use ``wss://``; ``ws://`` is accepted for
                ``localhost`` only, for local testing.
            voice: Output voice, by its ID in the voice list in Meta's docs, such as ``"rain"``.
                The server checks it, and fails the handshake on an unknown ID. ``None`` uses
                the server's default voice.
            language: Language the voice model replies in, as a code or a name (``"es"``,
                ``"pt-BR"``, ``"japanese"``). The handshake has no language field, so it is
                added to the instructions as a line telling the model to respond only in that
                language. ``None`` (default) lets the model follow the conversation.
            turn_detection: ``"native_vad"`` (the server ends turns) or ``"manual_endpointing"``
                (the client ends turns with ``commit_audio()``). A session switches to manual
                endpointing itself when the AgentSession detects turns client-side.
            endpointing_delay_ms: Silence before the server ends a turn, with ``native_vad`` only:
                200, 400, 600, 800 or 1000.
            delegation: How agent tools run. ``"auto"`` (default) uses RESPONSES delegation
                when the agent has tools (or web search), and CLIENT delegation when
                its only tool is ``delegate``; ``"responses"``, ``"client"`` or ``None`` force
                a mode.
            responses_model: Model of the RESPONSES delegation backend; the server's default
                otherwise. The server calls it with the session's key, which needs access to it.
            responses_instructions: Instructions for the delegation backend.
            reasoning_effort: Reasoning effort of the delegation backend, such as ``"low"``.
            max_output_tokens: Cap on the voice model's output tokens.
            backend_description: CLIENT delegation: what your backend can do, one capability
                per line (``"- Check order status."``) or as a sentence. Defaults to the
                ``delegate`` tool's description. The session sends it as its
                ``delegation_instructions``, in the server's documented template, to tell the
                voice model which requests to hand over.
            delegation_instructions: Your own ``delegation_instructions`` for the session,
                sent verbatim in either delegation mode. By default CLIENT delegation sends
                the template built from ``backend_description``, and RESPONSES delegation
                sends none, since the server writes them from the tools.
            web_search: Let the RESPONSES delegation backend answer from the web with the
                server's built-in ``web_search`` tool, which the backend runs itself, so no
                tool of yours is called. The same as adding ``WebSearch()`` to the agent's
                tools. With ``"auto"`` delegation it turns on RESPONSES delegation even when
                the agent has no tools; with CLIENT delegation it's ignored, with a warning.
            http_session: aiohttp session to use; defaults to the job's shared session.
            conn_options: Connection timeout and retries.
        """
        access_token = _resolve_access_token(api_key, access_token)
        _validate_url(url, allow_ws=self._allow_insecure_ws_url)
        if not model.strip():
            raise ValueError("model must be non-empty")
        if delegation is not None and delegation != "auto" and delegation not in _DELEGATION_TYPES:
            raise ValueError("delegation must be 'auto', 'responses', 'client' or None")
        session = proto.SessionConfig(
            model=model.strip(),
            voice=voice,
            language=_language_name(language) if language is not None else None,
            turn_detection=turn_detection,
            endpointing_delay_ms=endpointing_delay_ms,
            max_output_tokens=max_output_tokens,
            responses_model=responses_model,
            responses_instructions=responses_instructions,
            reasoning_effort=reasoning_effort,
            backend_description=backend_description,
            delegation_instructions=delegation_instructions,
        )
        session.validate()

        super().__init__(
            capabilities=llm.RealtimeCapabilities(
                # the server trims an interrupted reply itself; truncate() trims the plugin's
                # own history, which the next handshake carries, to what the user heard
                message_truncation=True,
                turn_detection=turn_detection == "native_vad",
                user_transcription=True,
                auto_tool_reply_generation=True,  # the voice model speaks the delegation's answer
                audio_output=True,
                manual_function_calls=False,
                can_disable_turn_detection=True,
                mutable_chat_context=True,  # locally; the next handshake carries the changes
                mutable_instructions=True,  # by reconnecting with the history preseeded
                mutable_tools=True,  # likewise
                per_response_tool_choice=False,
            )
        )
        self._opts = _MuseOptions(
            access_token=access_token,
            url=url,
            delegation=delegation,
            session=session,
            conn_options=conn_options,
            web_search=web_search,
        )
        self._http_session = http_session
        self._http_session_owned = False
        self._sessions: weakref.WeakSet[RealtimeSession] = weakref.WeakSet()

    @property
    def model(self) -> str:
        return self._opts.session.model

    @property
    def provider(self) -> str:
        return "livekit" if self._opts.inference is not None else "Meta"

    @classmethod
    def with_livekit_inference(
        cls,
        *,
        api_key: str | None = None,
        api_secret: str | None = None,
        base_url: str | None = None,
        provider: str | None = None,
        **kwargs: Any,
    ) -> RealtimeModel:
        """Muse Realtime Voice served through LiveKit Inference, billed to your LiveKit project.

        Every other option of :class:`RealtimeModel` applies, and goes to the server the same
        way: ``turn_detection``, ``endpointing_delay_ms``, ``delegation`` and the rest. LiveKit
        Inference supplies the Meta credential, so no Meta key is needed.

        Args:
            api_key: LiveKit API key; ``LIVEKIT_INFERENCE_API_KEY``, then ``LIVEKIT_API_KEY``.
            api_secret: LiveKit API secret; ``LIVEKIT_INFERENCE_API_SECRET``, then
                ``LIVEKIT_API_SECRET``.
            base_url: LiveKit Inference URL; ``LIVEKIT_INFERENCE_URL``, or the default for
                your LiveKit project's environment.
            provider: Host that must serve the model, such as ``"meta"``. The session is
                refused if no host in the region matches.
            **kwargs: The :class:`RealtimeModel` options, except ``access_token`` and ``url``.
        """
        # imported lazily: the inference package imports this module
        from ...inference.realtime.meta import RealtimeModel as InferenceRealtimeModel

        return InferenceRealtimeModel(
            kwargs.pop("model", DEFAULT_MODEL),
            api_key=api_key,
            api_secret=api_secret,
            base_url=base_url,
            provider=provider,
            **kwargs,
        )

    def _connection_target(self) -> tuple[str, dict[str, str]]:
        """The URL and headers of a new connection."""
        opts = self._opts
        if opts.inference is None:
            # Meta traces a session by the session_id on its URL, so quote it in a bug report
            session_id = f"lk_{uuid.uuid4().hex}"
            logger.debug("connecting to Muse Realtime Voice", extra={"session_id": session_id})
            return _with_query(opts.url, "session_id", session_id), {"User-Agent": USER_AGENT}
        model = opts.session.model
        if not model.startswith(_INFERENCE_MODEL_PREFIX):
            model = _INFERENCE_MODEL_PREFIX + model
        headers = get_inference_headers(region_restriction=opts.inference.region_restriction)
        # signed per connection, so a reconnect never presents an expired token
        headers["Authorization"] = (
            f"Bearer {create_access_token(opts.inference.api_key, opts.inference.api_secret)}"
        )
        if opts.inference.provider:
            headers[HEADER_INFERENCE_PROVIDER] = opts.inference.provider
        return _with_query(opts.url, "model", model), headers

    def _ensure_http_session(self) -> aiohttp.ClientSession:
        if self._http_session is None:
            try:
                self._http_session = utils.http_context.http_session()
            except RuntimeError:
                self._http_session = aiohttp.ClientSession()
                self._http_session_owned = True
        return self._http_session

    def update_options(self, *, language: NotGivenOr[str | None] = NOT_GIVEN) -> None:
        """Change the reply language; open sessions reconnect with the conversation preseeded.

        Args:
            language: As in :class:`RealtimeModel`; ``None`` drops the language line.
        """
        if is_given(language):
            name = _language_name(language) if language is not None else None
            # check every open session's new handshake first, so a change that would push
            # one past the instructions limit raises here and leaves the connections as they are
            for sess in list(self._sessions):
                replace(sess._session_config(), language=name).validate()
            self._opts.session.language = name
            for sess in list(self._sessions):
                sess._update_language(name)

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        sess = RealtimeSession(self, turn_detection_disabled=turn_detection_disabled)
        self._sessions.add(sess)
        return sess

    async def aclose(self) -> None:
        for sess in list(self._sessions):
            await sess.aclose()
        if self._http_session_owned and self._http_session is not None:
            await self._http_session.close()
            self._http_session = None
            self._http_session_owned = False


@dataclass
class _Generation:
    response_id: str
    event: llm.GenerationCreatedEvent
    message_ch: utils.aio.Chan[llm.MessageGeneration]
    function_ch: utils.aio.Chan[llm.FunctionCall]
    text_ch: utils.aio.Chan[str]
    audio_ch: utils.aio.Chan[rtc.AudioFrame]
    created_at: float
    # False for the generation that only carries a call delegated outside a reply
    from_response: bool = True
    calls: list[llm.FunctionCall] = field(default_factory=list)
    text: str = ""
    first_audio_at: float | None = None
    done: bool = False


@dataclass
class _Delegation:
    """A RESPONSES delegation's current backend step."""

    calls: list[str] = field(default_factory=list)  # this step's calls, in the order made
    # their outputs, held until the step runs. The server pairs outputs with calls in the order
    # they arrive, so they go back together, in call order.
    outputs: dict[str, str] = field(default_factory=dict)
    step_done: bool = False  # delegation.response.done ended this step, which made calls

    @property
    def pending(self) -> list[str]:
        """This step's calls without an output yet."""
        return [call_id for call_id in self.calls if call_id not in self.outputs]


@dataclass(eq=False)
class _ReplyRequest:
    fut: asyncio.Future[llm.GenerationCreatedEvent]
    instructions: str | None
    # the response.create sent for it, once no response was active
    event_id: str | None = None
    timer: asyncio.TimerHandle | None = None
    # cancelled or interrupted after it was sent: its response is cancelled when it arrives
    discarded: bool = False


class RealtimeSession(llm.RealtimeSession):
    """One Muse Realtime Voice conversation, across reconnections."""

    def __init__(
        self, realtime_model: RealtimeModel, *, turn_detection_disabled: bool = False
    ) -> None:
        super().__init__(realtime_model)
        self._model = realtime_model
        self._session_cfg = replace(realtime_model._opts.session)
        if turn_detection_disabled:
            # the client drives turns: the server must neither end turns nor reply on its own
            self._session_cfg.turn_detection = "manual_endpointing"
            self._session_cfg.create_response = False
            self._session_cfg.endpointing_delay_ms = None
        self._instructions: str | None = None
        self._chat_ctx = llm.ChatContext.empty()
        self._tools = llm.ToolContext.empty()

        self._msg_ch = utils.aio.Chan[dict[str, Any]]()
        self._bstream = utils.audio.AudioByteStream(
            proto.SAMPLE_RATE, proto.NUM_CHANNELS, samples_per_channel=proto.SAMPLE_RATE // 20
        )
        self._resampler: rtc.AudioResampler | None = None

        # set once the agent has configured the session (or audio or a reply request arrives
        # without that); the session connects then
        self._configured = asyncio.Event()
        self._reconfigure = asyncio.Event()
        # new settings wait for the active response to end before reconnecting
        self._reconfigure_deferred = False
        self._connected = False
        self._connected_signature: tuple[str, str | None, str, str | None] | None = None
        # event-loop time of the last input audio sent, for the idle silence
        self._last_audio_at = 0.0
        self._closing = False
        # True once a handshake has taken the history: messages added after that stay local
        # until the next handshake carries them
        self._history_taken = False
        # user messages added since then, which the server doesn't have: a reply requested
        # right after one is typed input, refused once per message
        self._typed_turns: set[str] = set()
        # the delegation of the session being connected or served
        self._delegation_mode: proto.DelegationType | None = None

        self._gen: _Generation | None = None
        self._response_active = False
        self._response_id: str | None = None  # of the active response
        self._cancelling = False  # response.cancel sent for the active response
        self._discarding = False  # the active response answers a discarded reply request
        self._cancel_event_ids: deque[str] = deque(maxlen=16)
        # cancels whose response ended otherwise: the server refuses each with an error that
        # names no client event
        self._unacked_cancels = 0
        self._reply_queue: deque[_ReplyRequest] = deque()
        self._commit_pending = False
        self._commit_timer: asyncio.TimerHandle | None = None
        # The server has reported user speech (speech_started) since the last commit. The server
        # fails the session on a commit with no open turn, so commits follow speech_started.
        self._speech_since_commit = False
        # a push-to-talk release before any speech_started: waiting _SPEECH_GRACE for a late one
        self._speech_wait: asyncio.TimerHandle | None = None
        # a push-to-talk release with no speech: the framework still asks for a reply, which
        # would answer nothing, so the next bare reply request gets an empty generation
        self._skip_next_bare_reply = False
        self._reply_inflight: _ReplyRequest | None = None
        # role of the newest conversation item; None while the conversation is empty
        self._last_item_role: str | None = None
        self._transcripts: dict[str | None, str] = {}
        self._turn_started_at: dict[str | None, float] = {}
        # the newest user turn's transcript, final or (until the final arrives) its deltas
        self._last_user_text = ""
        self._last_turn_unheard = False
        # the newest user turn (from speech_started) while its final transcript hasn't arrived
        self._turn_item: str | None = None
        # CLIENT delegations waiting for their turn's final transcript (delegation id, turn
        # item id), and the wait's deadline
        self._delegations_awaiting_text: list[tuple[str, str]] = []
        self._delegation_text_timer: asyncio.TimerHandle | None = None
        # a note on tool results the user didn't hear, until a reply has said it
        self._unheard_note: str | None = None
        # what the user heard of an interrupted reply, by response id, for a reply still open
        self._heard_text: dict[str, str] = {}
        # RESPONSES: call_id -> delegation_id, and each open delegation's step
        self._call_delegation: dict[str, str] = {}
        self._delegations: dict[str, _Delegation] = {}
        # when each delegation's current backend step started, for its usage metrics
        self._delegation_step_at: dict[str, float] = {}
        # the RESPONSES backend's model, from session.created
        self._responses_model: str | None = None
        # CLIENT: delegations surfaced as calls to the `delegate` tool
        self._client_delegations: set[str] = set()
        # calls whose progress output was held back: their real result answers them
        self._held_calls: set[str] = set()
        # the calls handed to LiveKit and not answered yet; the framework marks a call whose
        # first output is a progress update on this object, sometimes before the chat context
        # holds the call (an interrupted turn on a session that is closing)
        self._surfaced_calls: dict[str, llm.FunctionCall] = {}
        # later outputs of held calls the framework will ask a reply for, by call id: the voice
        # model speaks the result on its own, so that reply is an empty generation
        self._absorbed_replies: set[str] = set()
        # calls a result answered before their progress output arrived: it stays off the wire
        self._answered_calls: set[str] = set()
        # calls whose delegation ended unanswered: their late outputs have nowhere to go
        self._orphaned_calls: set[str] = set()
        self._warned: set[str] = set()

        self._main_atask = asyncio.create_task(
            self._main_task(), name="MuseRealtimeSession._main_task"
        )

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._chat_ctx.copy()

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools.copy()

    # ------------------------------------------------------------------ configuration

    async def _update_session(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        chat_ctx: NotGivenOr[llm.ChatContext] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> None:
        # The framework's default applies instructions, history and tools one by one, but the
        # handshake fixes all three: take them together, then connect (or reconnect if the
        # session is running and something changed).
        if is_given(instructions):
            self._instructions = instructions or None
        if is_given(tools):
            self._tools = llm.ToolContext(tools)
        if is_given(chat_ctx):
            await self.update_chat_ctx(chat_ctx)
        if self._configured.is_set():
            self._maybe_reconfigure()
        else:
            self._configured.set()

    async def update_instructions(self, instructions: str) -> None:
        self._instructions = instructions or None
        self._maybe_reconfigure()

    def _update_language(self, language: str | None) -> None:
        self._session_cfg.language = language
        self._maybe_reconfigure()

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        self._tools = llm.ToolContext(tools)
        self._maybe_reconfigure()

    def update_options(self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN) -> None:
        if is_given(tool_choice) and tool_choice not in (None, "auto"):
            self._warn_once("tool_choice", "Muse Realtime Voice has no tool_choice; ignoring it")

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        chat_ctx = chat_ctx.copy(
            exclude_handoff=True,
            exclude_instructions=True,
            exclude_empty_message=True,
            exclude_config_update=True,
        )
        diff = llm.utils.compute_chat_ctx_diff(self._chat_ctx, chat_ctx)
        # The server takes no user or assistant text items and deletes nothing, so added and
        # removed messages change only the local context; the next handshake preseeds the
        # history from it.
        for item_id in diff.to_remove:
            self._typed_turns.discard(item_id)
        for _, item_id in diff.to_create:
            item = chat_ctx.get_by_id(item_id)
            if item is None:
                continue
            if item.type == "function_call_output":
                self._on_tool_output(item, chat_ctx)
            elif item.type == "message" and item.role == "user" and self._history_taken:
                self._typed_turns.add(item.id)
        self._chat_ctx = chat_ctx

    def _on_tool_output(
        self, item: llm.FunctionCallOutput, chat_ctx: llm.ChatContext | None = None
    ) -> None:
        call_id = item.call_id
        base_id, suffix = _split_tool_call_id(call_id)
        if suffix is not None and self._is_progress_call(base_id, chat_ctx):
            # a later output of a call whose first output is a progress update. It can arrive
            # before that update: a tool that returns while the acknowledgement still plays
            if item.reply_required:
                # the framework asks for a reply to it next, naming its call id
                self._absorbed_replies.add(call_id)
            if suffix == "update":
                return  # the call stays open for the result
            if base_id in self._orphaned_calls:
                # its delegation ended (a barge-in superseded it): no call left to answer
                self._orphaned_calls.discard(base_id)
                self._surfaced_calls.pop(base_id, None)
                logger.debug(
                    "dropping the result of an ended delegation", extra={"call_id": call_id}
                )
                return
            # the real result answers the call under its own id
            if base_id in self._held_calls:
                self._held_calls.discard(base_id)
            else:
                self._answered_calls.add(base_id)
            self._surfaced_calls.pop(base_id, None)
            call_id = base_id
        elif suffix is None and call_id in self._answered_calls:
            # the progress output of a call its result already answered
            self._answered_calls.discard(call_id)
            return
        elif suffix is None and call_id in self._orphaned_calls:
            if not self._is_flagged(call_id, chat_ctx):
                # a plain result: no later output follows
                self._orphaned_calls.discard(call_id)
                self._surfaced_calls.pop(call_id, None)
            logger.debug("tool output for an ended delegation", extra={"call_id": call_id})
            return
        elif suffix is None and self._is_pending(call_id) and self._is_flagged(call_id, chat_ctx):
            # a progress output (ctx.update(), or the placeholder of a tool an interrupted turn
            # stopped waiting for): sent, it would be taken as the call's one result
            self._held_calls.add(call_id)
            self._surfaced_calls.pop(call_id, None)
            logger.debug(
                "holding a progress output back, the call stays open for the result",
                extra={"call_id": call_id},
            )
            return
        else:
            self._surfaced_calls.pop(call_id, None)
        if call_id in self._client_delegations:
            self._client_delegations.discard(call_id)
            self._check_item_length("delegate result", item.output)
            self._send(proto.build_delegation_output(call_id, item.output))
            if item.reply_required:
                # the server keeps a response.create sent right after a delegation result, even
                # mid-reply
                self._send(proto.build_response_create())
            return
        delegation_id = self._call_delegation.pop(call_id, None)
        delegation = self._delegations.get(delegation_id) if delegation_id else None
        if delegation_id is None or delegation is None:
            # an output from the history (a handoff, an earlier session) or for a delegation
            # that has ended: a step now would start a new delegation instead
            logger.debug(
                "tool output for a call the server isn't waiting for", extra={"call_id": call_id}
            )
            return
        delegation.outputs[call_id] = item.output
        self._step_delegation(delegation_id)

    def _is_pending(self, call_id: str) -> bool:
        """Whether the server holds this call open, waiting for its output."""
        return call_id in self._client_delegations or call_id in self._call_delegation

    def _is_flagged(self, call_id: str, chat_ctx: llm.ChatContext | None) -> bool:
        """Whether the framework marked the call's first output as a progress update. It marks
        the call the plugin handed it, sometimes before the chat context holds the call."""
        calls = (
            self._surfaced_calls.get(call_id),
            _function_call(chat_ctx, call_id) if chat_ctx is not None else None,
        )
        return any(call is not None and call.extra.get(_NON_BLOCKING_KEY) for call in calls)

    def _is_progress_call(self, call_id: str, chat_ctx: llm.ChatContext | None) -> bool:
        """Whether a later output (``_final``, ``_update_N``) of this call is the plugin's."""
        return (
            call_id in self._held_calls
            or call_id in self._orphaned_calls
            or (self._is_pending(call_id) and self._is_flagged(call_id, chat_ctx))
        )

    def _step_delegation(self, delegation_id: str) -> None:
        """Run the backend's next step once the step that made calls ended and all have outputs."""
        delegation = self._delegations.get(delegation_id)
        if delegation is not None and delegation.step_done and not delegation.pending:
            for call_id in delegation.calls:
                self._send(proto.build_delegation_tool_output(call_id, delegation.outputs[call_id]))
            delegation.calls, delegation.outputs, delegation.step_done = [], {}, False
            self._send(proto.build_delegation_response_create())
            self._delegation_step_at[delegation_id] = time.time()

    def _end_delegation(self, delegation_id: str) -> None:
        self._delegation_step_at.pop(delegation_id, None)
        if (delegation := self._delegations.pop(delegation_id, None)) is not None:
            for call_id in delegation.pending:
                self._call_delegation.pop(call_id, None)
                if call_id in self._answered_calls:
                    continue
                # the tool may still report progress or return: those outputs are dropped,
                # and the reply the framework asks for after them absorbed
                self._held_calls.discard(call_id)
                self._orphaned_calls.add(call_id)

    def _check_item_length(self, kind: str, text: str) -> None:
        if (tokens := proto.estimate_tokens(text)) > proto.MAX_ITEM_TOKENS:
            logger.warning(
                "cutting a %s of about %d tokens to %d for Muse Realtime Voice",
                kind,
                tokens,
                proto.MAX_ITEM_TOKENS,
            )

    def _session_config(self) -> proto.SessionConfig:
        cfg = replace(self._session_cfg)
        cfg.instructions = self._instructions
        schemas = self._tools.parse_function_tools("openai.responses", strict=False)
        web_search = self._model._opts.web_search
        for tool in self._tools.provider_tools:
            if isinstance(tool, WebSearch):
                web_search = True
            else:
                self._warn_once(
                    f"provider_tool:{tool.id}",
                    f"Muse Realtime Voice doesn't support the provider tool {tool.id}; ignoring it",
                )
        cfg.delegation = self._delegation_type(schemas, web_search=web_search)
        if cfg.delegation == "RESPONSES":
            cfg.tools = [t for t in schemas if t["name"] != proto.CLIENT_DELEGATE_TOOL]
            cfg.web_search = web_search
        elif web_search:
            self._warn_once(
                "web_search", "web search needs RESPONSES delegation; ignoring it in this session"
            )
        if cfg.delegation == "CLIENT" and not cfg.backend_description:
            cfg.backend_description = next(
                (
                    t.get("description") or None
                    for t in schemas
                    if t["name"] == proto.CLIENT_DELEGATE_TOOL
                ),
                None,
            )
        cfg.preseeded_history = self._history()
        return cfg

    def _pending_typed_turn(self) -> str | None:
        """The newest message's id if it is a user message the server doesn't have."""
        for item in reversed(self._chat_ctx.items):
            if item.type == "message" and item.role in ("user", "assistant") and item.text_content:
                return item.id if item.id in self._typed_turns else None
        return None

    def _delegation_type(
        self, schemas: list[dict[str, Any]], *, web_search: bool
    ) -> proto.DelegationType | None:
        mode = self._model._opts.delegation
        if mode != "auto":
            return _DELEGATION_TYPES[mode] if mode else None
        names = [t["name"] for t in schemas]
        if names == [proto.CLIENT_DELEGATE_TOOL]:
            return "CLIENT"
        return "RESPONSES" if names or web_search else None

    def _history(self) -> list[tuple[str, str]]:
        history: list[tuple[str, str]] = []
        for item in self._chat_ctx.items:
            if (
                item.type == "message"
                and item.role in ("user", "assistant")
                and (text := item.text_content)
            ):
                history.append((item.role, text))
        return history

    async def _send_unheard_results_note(self, chat_ctx: llm.ChatContext, note: str) -> None:
        # the server takes no system item; a developer instruction tells the voice model what
        # the user didn't hear, for its next reply. Kept until a reply completes
        chat_ctx.add_message(role="system", content=[note])
        self._unheard_note = note
        self._send(proto.build_developer_instruction(note))

    def _maybe_reconfigure(self) -> None:
        if self._connected_signature is None or self._reconfigure.is_set():
            return
        if _signature(self._session_config()) == self._connected_signature:
            self._reconfigure_deferred = False
            return
        if self._response_active:
            # reconnecting now would cut the reply off: it follows the reply's response.done
            self._reconfigure_deferred = True
            return
        self._reconfigure_deferred = False
        logger.info(
            "Muse Realtime Voice settings changed; reconnecting with the conversation preseeded"
        )
        self._reconfigure.set()

    # ------------------------------------------------------------------ audio and turns

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        self._configured.set()
        self._last_audio_at = asyncio.get_running_loop().time()
        for f in self._resample(frame):
            for chunk in self._bstream.write(f.data.tobytes()):
                self._send(proto.build_audio_append(chunk.data.tobytes()))

    def push_video(self, frame: rtc.VideoFrame) -> None:
        self._warn_once("video", "Muse Realtime Voice takes no video; frames are dropped")

    def commit_audio(self) -> None:
        if self._session_cfg.turn_detection != "manual_endpointing":
            self._warn_once(
                "commit",
                "commit_audio needs manual endpointing; with native_vad the server ends turns",
            )
            return
        for chunk in self._bstream.flush():
            self._send(proto.build_audio_append(chunk.data.tobytes()))
        if not self._speech_since_commit:
            # no speech reported yet: the server has no turn to close, and a commit now would
            # fail the session. Speech in the audio just sent is reported late, so wait for it;
            # reply requests wait too.
            if self._speech_wait is not None:
                self._speech_wait.cancel()
            self._speech_wait = asyncio.get_running_loop().call_later(
                _SPEECH_GRACE, self._on_speech_wait_expired
            )
            return
        self._send_commit()

    def _on_speech_wait_expired(self) -> None:
        self._speech_wait = None
        # a push-to-talk release with no speech: there is nothing to transcribe or answer
        logger.debug("not committing: no user speech since the last commit")
        answered = False
        for request in list(self._reply_queue):
            if request.instructions is None and not request.fut.done():
                self._reply_queue.remove(request)
                request.fut.set_result(_empty_generation())
                answered = True
        # a bare reply requested later still answers nothing
        self._skip_next_bare_reply = not answered
        self._pump_replies()

    def _send_commit(self) -> None:
        self._skip_next_bare_reply = False
        self._speech_since_commit = False
        self._send(proto.build_commit())
        # the commit adds the user's turn; replies wait until the server has transcribed it
        self._last_item_role = "user"
        self._commit_pending = True
        if self._commit_timer is not None:
            self._commit_timer.cancel()
        self._commit_timer = asyncio.get_running_loop().call_later(
            _COMMIT_SETTLE_TIMEOUT, self._on_commit_settled
        )

    def _on_commit_settled(self) -> None:
        if self._commit_timer is not None:
            self._commit_timer.cancel()
            self._commit_timer = None
        if self._commit_pending:
            self._commit_pending = False
            self._pump_replies()

    def clear_audio(self) -> None:
        # the server has no input_audio_buffer.clear; drop only what hasn't been sent yet
        self._bstream.clear()

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        # tool_choice and tools per reply aren't supported (per_response_tool_choice is False)
        fut = asyncio.get_running_loop().create_future()
        if self._closing or self._main_atask.done():
            fut.set_exception(llm.RealtimeError("Muse Realtime Voice session is closed"))
            return fut
        if (typed := self._pending_typed_turn()) is not None:
            # e.g. generate_reply(user_input=...) or room text chat: the message stays in the
            # local chat context, but the server takes no user text item to reply to
            self._typed_turns.discard(typed)
            fut.set_exception(
                llm.RealtimeError(
                    "Muse Realtime Voice takes the user's turns as speech; it can't reply to "
                    "typed user input"
                )
            )
            return fut
        has_instructions = is_given(instructions) and bool(instructions)
        if (
            is_given(instructions)
            and instructions
            and (named := {cid for cid in self._absorbed_replies if cid in instructions})
        ):
            # the framework's reply to a held call's result or update: the voice model speaks
            # the result on its own, and has no use for an update
            self._absorbed_replies -= named
            fut.set_result(_empty_generation())
            return fut
        if self._skip_next_bare_reply and not has_instructions:
            # nothing was said in the push-to-talk turn just released: an empty generation
            self._skip_next_bare_reply = False
            fut.set_result(_empty_generation())
            return fut
        self._skip_next_bare_reply = False
        request = _ReplyRequest(
            fut=fut, instructions=instructions if is_given(instructions) and instructions else None
        )
        fut.add_done_callback(lambda _: self._on_reply_request_done(request))
        self._reply_queue.append(request)
        self._configured.set()
        self._pump_replies()
        return fut

    def interrupt(self) -> None:
        self._cancel_response()
        # a reply request not answered yet is dropped; one already sent has its response
        # cancelled when it arrives
        for queued in self._reply_queue:
            if not queued.fut.done():
                queued.fut.set_exception(llm.RealtimeError("generate_reply interrupted"))
        self._reply_queue.clear()
        if (inflight := self._reply_inflight) is not None:
            inflight.discarded = True
            if not inflight.fut.done():
                inflight.fut.set_exception(llm.RealtimeError("generate_reply interrupted"))

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        # the server trims the interrupted reply itself and has no conversation.item.truncate;
        # only the plugin's history, which a reconnection replays, needs what was heard
        if not is_given(audio_transcript):
            return
        if (item := self._chat_ctx.get_by_id(message_id)) is None:
            # the reply is still open: _finish_gen records what was heard
            if self._gen is not None and self._gen.response_id == message_id:
                self._heard_text[message_id] = audio_transcript
            return
        if not audio_transcript:
            self._chat_ctx.items.remove(item)
        elif item.type == "message":
            item.content = [audio_transcript]

    async def aclose(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._configured.set()  # let a session that never started exit
        self._msg_ch.close()
        for timer in (self._speech_wait, self._delegation_text_timer):
            if timer is not None:
                timer.cancel()
        await utils.aio.cancel_and_wait(self._main_atask)
        self._finish_gen("cancelled")
        self._fail_replies("Muse Realtime Voice session closed")

    # ------------------------------------------------------------------ reply requests

    def _pump_replies(self) -> None:
        """Send the next reply request once connected and no response is active."""
        if (
            not self._connected
            or self._response_active
            or self._reply_inflight is not None
            or self._commit_pending
            or self._speech_wait is not None
            # new settings are about to apply: the reply goes to the next session
            or self._reconfigure.is_set()
            or self._reconfigure_deferred
        ):
            return
        while self._reply_queue:
            request = self._reply_queue.popleft()
            if request.fut.done():
                continue
            # response.create takes no parameters, so a developer instruction steers the reply.
            # A bare reply gets one too when the conversation is empty or ends with an assistant
            # turn: the server needs new context since the last assistant turn to reply.
            instruction = request.instructions or proto.reply_nudge(self._last_item_role)
            if instruction:
                self._check_item_length("reply instruction", instruction)
                self._send(proto.build_developer_instruction(instruction))
                self._last_item_role = "developer"
            event = proto.build_response_create()
            request.event_id = event["event_id"]
            self._send(event)
            self._reply_inflight = request
            # the timeout starts now, not while the request waited for the floor
            request.timer = asyncio.get_running_loop().call_later(
                _REPLY_TIMEOUT, self._on_reply_timeout, request
            )
            return

    def _on_reply_timeout(self, request: _ReplyRequest) -> None:
        request.timer = None
        if self._reply_inflight is request:
            # a late response is treated as the voice model's own
            self._reply_inflight = None
        if not request.fut.done():
            request.fut.set_exception(llm.RealtimeError("generate_reply timed out"))
        self._pump_replies()

    def _on_reply_request_done(self, request: _ReplyRequest) -> None:
        if not request.fut.cancelled():
            return
        if request is self._reply_inflight:
            # keep its timer: the slot frees when its response arrives or the timer fires
            request.discarded = True
        elif request in self._reply_queue:
            self._reply_queue.remove(request)

    def _fail_replies(self, message: str) -> None:
        requests = list(self._reply_queue)
        if self._reply_inflight is not None:
            requests.append(self._reply_inflight)
        self._reply_queue.clear()
        self._reply_inflight = None
        for request in requests:
            if request.timer is not None:
                request.timer.cancel()
            if not request.fut.done():
                request.fut.set_exception(llm.RealtimeError(message))

    def _cancel_response(self) -> None:
        if not self._response_active or self._cancelling:
            return
        self._cancelling = True
        # naming the response keeps a cancel that crosses its end off the next response
        event = proto.build_response_cancel(self._response_id)
        self._cancel_event_ids.append(event["event_id"])
        self._send(event)

    # ------------------------------------------------------------------ connection

    @utils.log_exceptions(logger=logger)
    async def _main_task(self) -> None:
        try:
            await self._configured.wait()
            if not self._closing:
                await self._run()
        finally:
            # an ended session answers no more reply requests
            self._fail_replies(
                "Muse Realtime Voice session closed"
                if self._closing
                else "Muse Realtime Voice session failed"
            )

    async def _run(self) -> None:
        conn_options = self._model._opts.conn_options
        failed_attempts = 0
        short_sessions = 0
        reconnecting = False
        while not self._closing:
            self._reconfigure.clear()
            try:
                ws = await self._connect()
            except APIError as e:
                # the next handshake carries what changed meanwhile
                self._history_taken = False
                self._drop_queued_events()
                if not e.retryable or failed_attempts >= conn_options.max_retry:
                    self._emit_error(e, recoverable=False)
                    return
                self._emit_error(e, recoverable=True)
                failed_attempts += 1
                await asyncio.sleep(conn_options._interval_for_retry(failed_attempts - 1))
                continue
            failed_attempts = 0
            started_at = asyncio.get_running_loop().time()
            reconfiguring = await self._run_connection(ws, reconnecting=reconnecting)
            if self._closing:
                return
            reconnecting = True
            if reconfiguring:
                continue
            if asyncio.get_running_loop().time() - started_at >= _MIN_SESSION_DURATION:
                # e.g. the 60-minute session limit: continue in a new session right away
                short_sessions = 0
                logger.info(
                    "Muse Realtime Voice session ended (close code %s); reconnecting",
                    ws.close_code,
                )
                continue
            short_sessions += 1
            if short_sessions > conn_options.max_retry:
                self._emit_error(
                    APIConnectionError(
                        f"Muse Realtime Voice closed {short_sessions} sessions in a row within "
                        f"{_MIN_SESSION_DURATION:.0f}s",
                        retryable=False,
                    ),
                    recoverable=False,
                )
                return
            logger.warning(
                "Muse Realtime Voice closed the session (close code %s); reconnecting",
                ws.close_code,
            )
            await asyncio.sleep(conn_options._interval_for_retry(short_sessions - 1))

    async def _connect(self) -> aiohttp.ClientWebSocketResponse:
        opts = self._model._opts
        cfg = self._session_config()
        try:
            handshake = proto.encode(proto.build_handshake(cfg, opts.access_token))
        except ValueError as e:
            raise APIConnectionError(
                f"invalid Muse Realtime Voice session: {e}", retryable=False
            ) from None
        # The handshake holds the whole history, a pending user turn included. The delegation
        # backend answers only a user turn that is new in the session, so a restored pending
        # turn can't be delegated: the server refuses a delegation for it.
        history = proto.trim_history(cfg.preseeded_history)
        self._last_item_role = history[-1][0] if history else None
        self._typed_turns.clear()
        self._history_taken = True
        self._delegation_mode = cfg.delegation

        url, headers = self._model._connection_target()
        started_at = time.perf_counter()
        try:
            ws = await asyncio.wait_for(
                self._model._ensure_http_session().ws_connect(
                    url,
                    headers=headers,
                    heartbeat=_HEARTBEAT_INTERVAL,
                ),
                opts.conn_options.timeout,
            )
        except asyncio.TimeoutError:
            raise APITimeoutError("Muse Realtime Voice connection timed out") from None
        except aiohttp.WSServerHandshakeError as e:
            # `from None`: the handshake error's repr carries the request
            raise APIStatusError(
                f"Muse Realtime Voice refused the connection (HTTP {e.status})",
                status_code=e.status,
            ) from None
        except Exception as e:
            raise APIConnectionError(
                f"Muse Realtime Voice connection failed ({type(e).__name__})"
            ) from None

        try:
            await ws.send_str(handshake)
            msg = await asyncio.wait_for(
                ws.receive(), min(opts.conn_options.timeout, proto.HANDSHAKE_TIMEOUT)
            )
        except asyncio.CancelledError:
            await _close_quietly(ws)
            raise
        except asyncio.TimeoutError:
            await _close_quietly(ws)
            raise APITimeoutError(
                _with_voice_hint("Muse Realtime Voice handshake timed out", cfg.voice)
            ) from None
        except Exception as e:
            await _close_quietly(ws)
            raise APIConnectionError(
                f"Muse Realtime Voice handshake failed ({type(e).__name__})"
            ) from None

        evt = proto.parse_server_message(msg.data) if msg.type == aiohttp.WSMsgType.TEXT else None
        if not isinstance(evt, proto.SessionStarted):
            await _close_quietly(ws)
            raise _handshake_error(evt, msg, ws.close_code, voice=cfg.voice) from None

        self._connected_signature = _signature(cfg)
        self._responses_model = evt.responses_model or cfg.responses_model
        self._report_connection_acquired(time.perf_counter() - started_at)
        return ws

    async def _run_connection(
        self, ws: aiohttp.ClientWebSocketResponse, *, reconnecting: bool
    ) -> bool:
        """Serve one connection; True when it was closed to apply new settings."""
        self._connected = True
        if reconnecting:
            self.emit("session_reconnected", llm.RealtimeSessionReconnectedEvent())
        # settings changed during the handshake: reconnect first, so a queued reply waits for
        # the next session instead of going out on this one
        self._maybe_reconfigure()
        self._pump_replies()
        self._last_audio_at = asyncio.get_running_loop().time()
        send_task = asyncio.create_task(self._send_task(ws), name="MuseRealtimeSession._send")
        recv_task = asyncio.create_task(self._recv_task(ws), name="MuseRealtimeSession._recv")
        reconfigure_task = asyncio.create_task(
            self._reconfigure.wait(), name="MuseRealtimeSession._reconfigure"
        )
        silence_task = asyncio.create_task(
            self._silence_task(), name="MuseRealtimeSession._silence"
        )
        tasks = [send_task, recv_task, reconfigure_task, silence_task]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            self._connected = False
            await utils.aio.cancel_and_wait(*tasks)
            await _close_quietly(ws)
        for task in (send_task, recv_task):
            if task in done and not task.cancelled() and (exc := task.exception()) is not None:
                if isinstance(exc, (OSError, aiohttp.ClientError)):
                    logger.warning("Muse Realtime Voice connection failed (%s)", type(exc).__name__)
                else:
                    logger.error("Muse Realtime Voice connection task failed", exc_info=exc)
        self._on_disconnected()
        return reconfigure_task in done

    def _on_disconnected(self) -> None:
        self._connected_signature = None
        self._history_taken = False
        self._reconfigure_deferred = False
        self._finish_gen("cancelled")
        self._response_active = False
        self._response_id = None
        self._cancelling = False
        self._discarding = False
        self._unacked_cancels = 0
        self._transcripts.clear()
        self._turn_started_at.clear()
        # a commit the old session never transcribed holds no reply on the next one
        if self._commit_timer is not None:
            self._commit_timer.cancel()
            self._commit_timer = None
        self._commit_pending = False
        self._speech_since_commit = False  # the new session has no open turn
        if self._speech_wait is not None:
            self._speech_wait.cancel()
            self._speech_wait = None
        self._turn_item = None
        # the server session's delegations end with it
        self._call_delegation.clear()
        self._delegations.clear()
        self._delegation_step_at.clear()
        self._client_delegations.clear()
        if self._delegation_text_timer is not None:
            self._delegation_text_timer.cancel()
            self._delegation_text_timer = None
        self._delegations_awaiting_text = []
        # a reply request the old session never answered goes out again on the next one
        if (request := self._reply_inflight) is not None:
            self._reply_inflight = None
            if request.timer is not None:
                request.timer.cancel()
                request.timer = None
            if not request.discarded and not request.fut.done():
                self._reply_queue.appendleft(request)
        self._drop_queued_events()
        if self._unheard_note is not None:
            # not said yet: the next session gets it too
            self._send(proto.build_developer_instruction(self._unheard_note))

    def _drop_queued_events(self) -> None:
        # events queued for an ended (or never opened) session refer to its responses, items
        # and delegations, or are in the next handshake; keep only the user's audio
        audio: list[dict[str, Any]] = []
        with contextlib.suppress(utils.aio.channel.ChanEmpty, utils.aio.channel.ChanClosed):
            while True:
                event = self._msg_ch.recv_nowait()
                if event["type"] == "input_audio_buffer.append":
                    audio.append(event)
        for event in audio:
            self._send(event)

    async def _send_task(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async for event in self._msg_ch:
            await ws.send_str(proto.encode(event))

    async def _silence_task(self) -> None:
        """Stream silence, in real time, while no input audio is being sent.

        The server drops a connection whose client sends nothing for about 2 minutes. Silence
        never starts or ends a turn: the server reports no speech in it, and the session
        commits a push-to-talk turn only after the server has reported speech.
        """
        loop = asyncio.get_running_loop()
        silence = b"\x00\x00" * int(proto.SAMPLE_RATE * _SILENCE_CHUNK_SECONDS)
        idle = False
        while True:
            idle_for = loop.time() - self._last_audio_at
            if idle_for < _IDLE_SILENCE_AFTER:
                idle = False
                await asyncio.sleep(_IDLE_SILENCE_AFTER - idle_for)
                continue
            if not idle:
                idle = True
                # send what's left of the last real audio first
                for chunk in self._bstream.flush():
                    self._send(proto.build_audio_append(chunk.data.tobytes()))
            self._send(proto.build_audio_append(silence))
            await asyncio.sleep(_SILENCE_CHUNK_SECONDS)

    async def _recv_task(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        while True:
            msg = await ws.receive()
            if msg.type in _CLOSED_MSG_TYPES or msg.type == aiohttp.WSMsgType.ERROR:
                return
            if msg.type == aiohttp.WSMsgType.TEXT:
                self._handle(proto.parse_server_message(msg.data))

    # ------------------------------------------------------------------ server events

    def _handle(self, evt: proto.ServerEvent) -> None:
        if isinstance(evt, proto.SpeechStarted):
            self._speech_since_commit = True
            if evt.item_id:
                self._turn_item = evt.item_id
            self._turn_started_at[evt.item_id] = time.time()
            if self._speech_wait is not None:
                # the speech of a push-to-talk turn already released: close the turn now. The
                # agent already ended this turn and asked for its reply, which a speech-start
                # event would interrupt, so it hears of none.
                self._speech_wait.cancel()
                self._speech_wait = None
                self._send_commit()
                return
            # with manual endpointing too, the server stops a reply when the user starts
            # speaking, so the agent hears of it either way
            self.emit("input_speech_started", llm.InputSpeechStartedEvent())
        elif isinstance(evt, proto.SpeechStopped):
            self.emit(
                "input_speech_stopped",
                llm.InputSpeechStoppedEvent(user_transcription_enabled=True),
            )
        elif isinstance(evt, proto.InputTranscript):
            self._on_input_transcript(evt)
        elif isinstance(evt, proto.InputTranscriptFailed):
            self._transcripts.pop(evt.item_id, None)
            if evt.item_id is not None:
                self._release_delegations(evt.item_id, "")
            if evt.item_id is not None and evt.item_id == self._turn_item:
                self._turn_item = None
                # the latest turn went unheard: a delegation that follows mustn't act on the
                # turn before's request
                self._last_turn_unheard = True
            self._on_commit_settled()
        elif isinstance(evt, proto.ItemAdded):
            self._on_item_added(evt)
        elif isinstance(evt, proto.ResponseStarted):
            self._on_response_created(evt.response_id)
        elif isinstance(evt, proto.AudioDelta):
            self._on_audio_delta(evt)
        elif isinstance(evt, proto.OutputTranscriptDelta):
            if evt.delta and not self._discarding:
                gen = self._current_gen(evt.response_id)
                if not gen.text_ch.closed:
                    gen.text += evt.delta
                    gen.text_ch.send_nowait(evt.delta)
        elif isinstance(evt, proto.ResponseDone):
            self._on_response_done(evt)
        elif isinstance(evt, proto.DelegationToolCall):
            self._call_delegation[evt.call_id] = evt.delegation_id
            self._delegations.setdefault(evt.delegation_id, _Delegation()).calls.append(evt.call_id)
            self._surface_call(
                llm.FunctionCall(call_id=evt.call_id, name=evt.name, arguments=evt.arguments)
            )
        elif isinstance(evt, proto.DelegationCreated):
            self._delegation_step_at.setdefault(evt.delegation_id, time.time())
            # with RESPONSES delegation it's information only: the backend runs it, and the
            # server refuses a delegation_output
            if self._delegation_mode != "RESPONSES":
                self._on_client_delegation(evt.delegation_id)
        elif isinstance(evt, proto.DelegationDone):
            self._on_delegation_done(evt)
        elif isinstance(evt, proto.SafetyViolation):
            logger.warning(
                "Muse Realtime Voice safety check blocked the %s",
                evt.violation_type.lower() or "turn",
            )
        elif isinstance(evt, proto.ErrorEvent):
            self._on_error(evt)
        elif (
            isinstance(evt, proto.UnknownEvent)
            and evt.type
            and evt.type not in proto.IGNORED_EVENTS
        ):
            logger.debug("unhandled Muse Realtime Voice event %s", evt.type)

    def _on_input_transcript(self, evt: proto.InputTranscript) -> None:
        # the server pads transcripts with spaces
        if evt.final:
            text = evt.text.strip()
            self._transcripts.pop(evt.item_id, None)
        else:
            accumulated = self._transcripts.get(evt.item_id, "") + evt.text
            self._transcripts[evt.item_id] = accumulated
            text = accumulated.lstrip()
        item_id = evt.item_id or utils.shortuuid("MUSE_IN_")
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=item_id,
                transcript=text,
                is_final=evt.final,
                turn_started_at=self._turn_started_at.get(evt.item_id),
            ),
        )
        if text:
            # the final transcript can come after the voice model has already delegated the turn
            self._last_user_text = text
            self._last_turn_unheard = False
        if evt.final and text:
            started_at = self._turn_started_at.pop(evt.item_id, None)
            if self._chat_ctx.get_by_id(item_id) is None:
                # placed by when the turn started: its answer may already be in the history
                self._chat_ctx.add_message(
                    role="user",
                    content=text,
                    id=item_id,
                    created_at=started_at if started_at is not None else NOT_GIVEN,
                )
        if evt.final:
            if evt.item_id is not None:
                self._release_delegations(evt.item_id, text)
            if evt.item_id is not None and evt.item_id == self._turn_item:
                self._turn_item = None
            self._on_commit_settled()

    def _on_item_added(self, evt: proto.ItemAdded) -> None:
        if evt.role:
            self._last_item_role = evt.role

    def _on_response_created(self, response_id: str) -> None:
        self._response_active = True
        self._response_id = response_id or None
        self._cancelling = False
        request, self._reply_inflight = self._reply_inflight, None
        if request is not None and request.timer is not None:
            request.timer.cancel()
            request.timer = None
        if request is not None and request.discarded:
            # interrupted or cancelled before the server created it: cancel it instead of
            # surfacing it
            self._discarding = True
            self._cancel_response()
            return
        self._discarding = False
        self._start_gen(response_id, request=request)

    def _on_audio_delta(self, evt: proto.AudioDelta) -> None:
        data = evt.audio[: len(evt.audio) - len(evt.audio) % 2]
        if not data or self._discarding:
            return
        gen = self._current_gen(evt.response_id)
        if gen.audio_ch.closed:
            return
        if gen.first_audio_at is None:
            gen.first_audio_at = time.time()
        gen.audio_ch.send_nowait(
            rtc.AudioFrame(
                data=data,
                sample_rate=proto.SAMPLE_RATE,
                num_channels=proto.NUM_CHANNELS,
                samples_per_channel=len(data) // 2,
            )
        )

    def _on_response_done(self, evt: proto.ResponseDone) -> None:
        if self._cancelling and evt.reason != "client_cancelled":
            # the response ended before the cancel reached it: the cancel will be refused
            self._unacked_cancels += 1
        self._response_active = False
        self._response_id = None
        self._cancelling = False
        if self._reconfigure_deferred:
            self._maybe_reconfigure()
        if self._discarding:
            self._discarding = False
        else:
            if evt.status == "failed":
                self._emit_error(
                    llm.RealtimeError(
                        _with_detail("Muse Realtime Voice response failed", evt.error)
                    ),
                    recoverable=True,
                )
            self._finish_gen(evt.status, evt.usage)
        self._pump_replies()

    def _on_delegation_done(self, evt: proto.DelegationDone) -> None:
        self._report_delegation_usage(evt)
        delegation = self._delegations.get(evt.delegation_id)
        if evt.status == "completed" and delegation is not None and delegation.calls:
            # the step made calls (all sent before this): the next one runs once all answered
            delegation.step_done = True
            self._step_delegation(evt.delegation_id)
            return
        # answered (the voice model speaks it), superseded, cancelled or failed: an output that
        # comes later has no step to go to
        self._end_delegation(evt.delegation_id)
        if evt.status == "failed":
            self._emit_error(
                llm.RealtimeError(_with_detail("Muse Realtime Voice delegation failed", evt.error)),
                recoverable=True,
            )

    def _report_delegation_usage(self, evt: proto.DelegationDone) -> None:
        """Report a backend step's usage as LLM metrics under the backend's model.

        The backend bills apart from the voice model (as Responses API usage), and unlike the
        voice model's ``response.done`` it splits input from output, so session usage counts it.
        """
        started = self._delegation_step_at.pop(evt.delegation_id, None)
        usage = evt.usage
        if usage is None or not (usage.input_tokens or usage.output_tokens or usage.total_tokens):
            return
        now = time.time()
        duration = now - started if started is not None else 0.0
        self.emit(
            "metrics_collected",
            LLMMetrics(
                label=self._model.label,
                request_id=evt.delegation_id,
                timestamp=started if started is not None else now,
                duration=duration,
                ttft=-1,  # the backend's tokens aren't streamed to the client
                cancelled=evt.status == "cancelled",
                completion_tokens=usage.output_tokens,
                prompt_tokens=usage.input_tokens,
                prompt_cached_tokens=usage.cached_tokens,
                cache_creation_tokens=usage.cache_write_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                total_tokens=usage.total_tokens or usage.input_tokens + usage.output_tokens,
                tokens_per_second=usage.output_tokens / duration if duration > 0 else 0.0,
                metadata=Metadata(
                    model_name=self._responses_model or "unknown",
                    model_provider=self._model.provider,
                ),
            ),
        )

    def _on_client_delegation(self, delegation_id: str) -> None:
        if proto.CLIENT_DELEGATE_TOOL not in self._tools.function_tools:
            logger.error(
                "Muse Realtime Voice started a CLIENT delegation, but the agent has no "
                "`delegate` tool; answering that no backend is available"
            )
            self._send(proto.build_delegation_output(delegation_id, "No backend is available."))
            self._send(proto.build_response_create())
            return
        self._client_delegations.add(delegation_id)
        if self._turn_item is not None:
            # the turn being delegated isn't fully transcribed yet: its final transcript is the
            # request, not a partial one, nor the turn before's
            self._delegations_awaiting_text.append((delegation_id, self._turn_item))
            if self._delegation_text_timer is None:
                self._delegation_text_timer = asyncio.get_running_loop().call_later(
                    _DELEGATION_TRANSCRIPT_WAIT, self._release_delegations
                )
            return
        if self._last_turn_unheard:
            self._refuse_unheard_delegation(delegation_id)
            return
        self._surface_delegate_call(delegation_id, self._last_user_text)

    def _surface_delegate_call(self, delegation_id: str, request: str) -> None:
        self._surface_call(
            llm.FunctionCall(
                call_id=delegation_id,
                name=proto.CLIENT_DELEGATE_TOOL,
                arguments=json.dumps({"request": request}),
            )
        )

    def _refuse_unheard_delegation(self, delegation_id: str) -> None:
        # nothing of the turn was transcribed: the tool would act on no request, or on
        # another turn's, so the delegation is answered without it
        logger.warning(
            "Muse Realtime Voice delegated a turn with no transcript; not calling `delegate`"
        )
        self._client_delegations.discard(delegation_id)
        self._send(
            proto.build_delegation_output(
                delegation_id,
                "The request wasn't heard clearly, so it wasn't handled. Ask the user to "
                "repeat it.",
            )
        )
        self._send(proto.build_response_create())

    def _release_delegations(
        self, item_id: str | None = None, final_text: str | None = None
    ) -> None:
        """Surface the CLIENT delegations waiting for a transcript: those of ``item_id`` with its
        final transcript, or every one, with its turn's partial transcript, at the deadline."""
        waiting, self._delegations_awaiting_text = self._delegations_awaiting_text, []
        for delegation_id, turn_item in waiting:
            if item_id is not None and turn_item != item_id:
                self._delegations_awaiting_text.append((delegation_id, turn_item))
                continue
            if delegation_id not in self._client_delegations:
                continue
            if final_text is not None and turn_item == item_id:
                request = final_text
            else:
                request = self._transcripts.get(turn_item, "").strip()
            if request:
                self._surface_delegate_call(delegation_id, request)
            else:
                self._refuse_unheard_delegation(delegation_id)
        if not self._delegations_awaiting_text and self._delegation_text_timer is not None:
            self._delegation_text_timer.cancel()
            self._delegation_text_timer = None

    def _on_error(self, evt: proto.ErrorEvent) -> None:
        message = evt.message or evt.type
        if evt.param and evt.param not in message:
            message = f"{evt.param}: {message}"
        if (evt.event_id and evt.event_id in self._cancel_event_ids) or (
            # the server refuses such a cancel without naming it ("No active response to
            # cancel"); it isn't the answer to a reply request
            not evt.event_id and self._unacked_cancels > 0 and "cancel" in message.lower()
        ):
            # a response.cancel that crossed the response's end
            self._unacked_cancels = max(0, self._unacked_cancels - 1)
            logger.debug("Muse Realtime Voice had no response to cancel")
            return
        request = self._reply_inflight
        if request is not None and evt.event_id in (None, request.event_id):
            # a refused response.create (e.g. nothing new since the last assistant turn) gets
            # no response.created: fail it now rather than at the timeout
            self._reply_inflight = None
            if request.timer is not None:
                request.timer.cancel()
                request.timer = None
            if not request.fut.done():
                request.fut.set_exception(llm.RealtimeError(message, code=evt.code))
            self._pump_replies()
        self._emit_error(llm.RealtimeError(message, code=evt.code), recoverable=True)

    # ------------------------------------------------------------------ generations

    def _current_gen(self, response_id: str | None) -> _Generation:
        gen = self._gen
        if gen is not None and (
            gen.response_id == response_id or (not response_id and not gen.done)
        ):
            return gen
        return self._start_gen(response_id)

    def _surface_call(self, call: llm.FunctionCall) -> None:
        """Hand a delegated call to LiveKit: on the reply in progress, or on its own."""
        self._surfaced_calls[call.call_id] = call
        gen = self._gen
        if gen is not None and not gen.done and gen.from_response:
            gen.calls.append(call)
            gen.function_ch.send_nowait(call)
            return
        gen = self._start_gen(utils.shortuuid("MUSE_DLG_"), from_response=False)
        gen.calls.append(call)
        gen.function_ch.send_nowait(call)
        self._finish_gen("completed")

    def _start_gen(
        self,
        response_id: str | None,
        *,
        from_response: bool = True,
        request: _ReplyRequest | None = None,
    ) -> _Generation:
        if self._gen is not None and not self._gen.done:
            self._finish_gen("completed")
        response_id = response_id or utils.shortuuid("MUSE_RESP_")
        message_ch = utils.aio.Chan[llm.MessageGeneration]()
        function_ch = utils.aio.Chan[llm.FunctionCall]()
        event = llm.GenerationCreatedEvent(
            message_stream=message_ch,
            function_stream=function_ch,
            user_initiated=False,
            response_id=response_id,
        )
        gen = _Generation(
            response_id=response_id,
            event=event,
            message_ch=message_ch,
            function_ch=function_ch,
            text_ch=utils.aio.Chan[str](),
            audio_ch=utils.aio.Chan[rtc.AudioFrame](),
            created_at=time.time(),
            from_response=from_response,
        )
        self._gen = gen
        if from_response:
            modalities = asyncio.get_running_loop().create_future()
            modalities.set_result(["audio", "text"])
            message_ch.send_nowait(
                llm.MessageGeneration(
                    message_id=response_id,
                    text_stream=gen.text_ch,
                    audio_stream=gen.audio_ch,
                    modalities=modalities,
                )
            )
        if request is not None and not request.fut.done():
            event.user_initiated = True
            request.fut.set_result(event)
        self.emit("generation_created", event)
        return gen

    def _finish_gen(self, status: str, usage: proto.Usage | None = None) -> None:
        gen = self._gen
        if gen is None or gen.done:
            return
        gen.done = True
        text = self._heard_text.pop(gen.response_id, gen.text)
        if status == "completed" and text and self._unheard_note is not None:
            # a reply was heard in full after the note: the next session doesn't get it, and
            # this one is told it was said, since the server can't delete the note
            self._unheard_note = None
            self._send(proto.build_developer_instruction(proto.UNHEARD_RESULTS_HEARD_INSTRUCTION))
            self._last_item_role = "developer"
        if text and self._chat_ctx.get_by_id(gen.response_id) is None:
            # placed by when the reply started, as user turns are by when they started: a turn
            # that interrupted it, transcribed later, goes after it
            self._chat_ctx.add_message(
                role="assistant", content=text, id=gen.response_id, created_at=gen.created_at
            )
        for call in gen.calls:
            if self._chat_ctx.get_by_id(call.id) is None:
                self._chat_ctx.insert(call)
        for ch in (gen.text_ch, gen.audio_ch, gen.function_ch, gen.message_ch):
            ch.close()
        if not gen.from_response:
            return
        usage = usage or proto.Usage()
        duration = time.time() - gen.created_at
        self.emit(
            "metrics_collected",
            RealtimeModelMetrics(
                label=self._model.label,
                request_id=gen.response_id,
                timestamp=gen.created_at,
                duration=duration,
                ttft=gen.first_audio_at - gen.created_at if gen.first_audio_at else -1,
                cancelled=status == "cancelled",
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                total_tokens=usage.total_tokens,
                tokens_per_second=usage.output_tokens / duration if duration > 0 else 0.0,
                input_token_details=RealtimeModelMetrics.InputTokenDetails(),
                output_token_details=RealtimeModelMetrics.OutputTokenDetails(),
                metadata=Metadata(
                    model_name=self._model.model, model_provider=self._model.provider
                ),
            ),
        )

    # ------------------------------------------------------------------ helpers

    def _send(self, event: dict[str, Any]) -> None:
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            self._msg_ch.send_nowait(event)

    def _resample(self, frame: rtc.AudioFrame) -> Iterator[rtc.AudioFrame]:
        if frame.num_channels != proto.NUM_CHANNELS:
            # the resampler keeps the channel count, so downmix first
            data = np.frombuffer(frame.data, dtype=np.int16).reshape(-1, frame.num_channels)
            mono = data.mean(axis=1).astype(np.int16)
            frame = rtc.AudioFrame(mono.tobytes(), frame.sample_rate, 1, len(mono))
        if self._resampler is not None and frame.sample_rate != self._resampler._input_rate:
            self._resampler = None
        if self._resampler is None and frame.sample_rate != proto.SAMPLE_RATE:
            self._resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate,
                output_rate=proto.SAMPLE_RATE,
                num_channels=proto.NUM_CHANNELS,
            )
        if self._resampler is not None:
            yield from self._resampler.push(frame)
        else:
            yield frame

    def _emit_error(self, error: Exception, *, recoverable: bool) -> None:
        self.emit(
            "error",
            llm.RealtimeModelError(
                timestamp=time.time(),
                label=self._model.label,
                error=error,
                recoverable=recoverable,
            ),
        )

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(message)


def _language_name(language: str) -> str:
    """The name the instructions use for ``language``: ``"Spanish"``, or ``"Spanish (es-MX)"``
    with a region. A value LanguageCode can't name (``"fil"``) is used as given."""
    if not language.strip():
        raise ValueError("language must be non-empty")
    code = LanguageCode(language)
    name = code.to_language_name()
    if name is None:
        return language.strip()
    name = name.title()
    return f"{name} ({code.iso})" if code.region else name


def _resolve_access_token(api_key: str | None, access_token: str | None) -> str:
    """The handshake's ``authorization.access_token``."""
    if access_token is not None:
        if not access_token.strip():
            raise ValueError("access_token must be non-empty")
        return access_token
    if api_key is not None:
        resolved_key = api_key.strip()
    else:
        resolved_key = (
            os.getenv("MODEL_API_KEY", "").strip() or os.getenv("META_API_KEY", "").strip()
        )
    if not resolved_key:
        raise ValueError(
            "Meta Model API key is required. Pass api_key or set MODEL_API_KEY or META_API_KEY"
        )
    return _bare_key(resolved_key)


def _bare_key(api_key: str) -> str:
    """The key as the handshake takes it: on its own, with no ``Bearer`` prefix.

    A leading ``Bearer `` (as in HTTP header examples) is stripped.
    """
    parts = api_key.split(None, 1)
    if parts and parts[0].casefold() == "bearer":
        if len(parts) != 2 or not parts[1].strip():
            raise ValueError("Meta Model API key must include a token after Bearer")
        return parts[1].strip()
    return api_key


def _validate_url(url: str, *, allow_ws: bool = False) -> None:
    parsed = urlparse(url)
    ws_ok = parsed.scheme == "ws" and (allow_ws or parsed.hostname in _LOCAL_HOSTS)
    if (
        not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
        or not (parsed.scheme == "wss" or ws_ok)
    ):
        if allow_ws:
            raise ValueError(
                "url must be an absolute ws:// or wss:// URL without credentials or a fragment"
            )
        raise ValueError(
            "url must be an absolute wss:// URL without credentials or a fragment "
            "(ws:// is accepted for localhost only)"
        )


def _signature(cfg: proto.SessionConfig) -> tuple[str, str | None, str, str | None]:
    """What a session's handshake fixes, apart from the history."""
    tools = json.dumps(proto.responses_tools(cfg), sort_keys=True)
    return (
        proto.session_instructions(cfg),
        cfg.delegation,
        tools,
        proto.delegation_instructions(cfg),
    )


def _handshake_error(
    evt: proto.ServerEvent | None,
    msg: aiohttp.WSMessage,
    close_code: int | None,
    voice: str | None = None,
) -> APIError:
    if isinstance(evt, proto.ErrorEvent):
        # invalid_request_error: a bad handshake or credential, which retrying won't fix;
        # server_error: the server couldn't open the session (then closes with 1011), retried
        message = _with_detail(
            f"Muse Realtime Voice rejected the session ({evt.type})",
            f"{evt.param}: {evt.message}" if evt.param else evt.message,
        )
        return APIConnectionError(
            # a refusal naming its field (an unknown voice lists the valid ones) needs no guess
            message if evt.param else _with_voice_hint(message, voice),
            retryable=evt.type == "server_error",
        )
    if msg.type in _CLOSED_MSG_TYPES:
        code = msg.data if isinstance(msg.data, int) else close_code
        return APIStatusError(
            "Muse Realtime Voice closed the connection during the handshake",
            status_code=code or -1,
            retryable=code != 1008,  # 1008: refused handshake or credential
        )
    return APIConnectionError(
        "Muse Realtime Voice sent an unexpected handshake reply", retryable=False
    )


def _with_voice_hint(message: str, voice: str | None) -> str:
    """A failed handshake's message, with a hint to check the voice the session asked for.

    The server names an unknown voice in its refusal, but a refusal can also come as a generic
    error, or after the handshake has timed out.
    """
    if voice is None or voice in message:
        return message
    return (
        f"{message} (if Muse Realtime Voice doesn't offer voice {voice!r}, the server refuses "
        "the session; check the name)"
    )


def _with_query(url: str, key: str, value: str) -> str:
    parsed = urlparse(url)
    query = [(k, v) for k, v in parse_qsl(parsed.query) if k != key]
    query.append((key, value))
    return parsed._replace(query=urlencode(query)).geturl()


def _inference_url(base_url: str) -> str:
    """The Muse route of a LiveKit Inference base URL, such as ``https://host/v1``."""
    parsed = urlparse(base_url)
    scheme = {"https": "wss", "http": "ws"}.get(parsed.scheme, parsed.scheme)
    return parsed._replace(scheme=scheme, path=parsed.path.rstrip("/") + _INFERENCE_PATH).geturl()


def _with_detail(message: str, detail: str | None) -> str:
    return f"{message}: {detail}" if detail else message


async def _close_quietly(ws: aiohttp.ClientWebSocketResponse) -> None:
    with contextlib.suppress(Exception):
        await ws.close()


# set by the framework on a call whose first output is a progress update, not its result
_NON_BLOCKING_KEY = "__livekit_agents_tool_non_blocking"


def _split_tool_call_id(call_id: str) -> tuple[str, Literal["final", "update"] | None]:
    """``("call_1", "final")`` for ``call_1_final``, ``("call_1", "update")`` for
    ``call_1_update_2``: the ids the framework gives a call's later outputs."""
    if call_id.endswith("_final"):
        return call_id[: -len("_final")], "final"
    head, sep, step = call_id.rpartition("_update_")
    if sep and head and step.isdigit():
        return head, "update"
    return call_id, None


def _function_call(chat_ctx: llm.ChatContext, call_id: str) -> llm.FunctionCall | None:
    for item in reversed(chat_ctx.items):
        if item.type == "function_call" and item.call_id == call_id:
            return item
    return None


def _empty_generation() -> llm.GenerationCreatedEvent:
    """A generation with no messages and no function calls, already complete."""
    message_ch: utils.aio.Chan[llm.MessageGeneration] = utils.aio.Chan()
    function_ch: utils.aio.Chan[llm.FunctionCall] = utils.aio.Chan()
    message_ch.close()
    function_ch.close()
    return llm.GenerationCreatedEvent(
        message_stream=message_ch, function_stream=function_ch, user_initiated=True
    )
