"""Realtime model for the Fish Audio Realtime API.

The Realtime API is a speech-to-speech model that speaks the OpenAI Realtime protocol, so
this builds on the OpenAI plugin and overrides where the two differ:

- Fish Audio settings travel in a ``fish`` block on ``session.update``.
- A tool result continues the reply by itself, with no ``response.create`` after it. That
  next response can start before the one that called the tool has finished speaking.
- A function call is complete on ``response.function_call_arguments.done``.
- The server does not announce the items it adds to the conversation, and confirms the
  client's with ``conversation.item.created``.
- ``response.created`` does not carry the metadata of the ``response.create`` it answers.
- Items cannot be deleted.
- Call ids are longer than OpenAI's 32 characters and must be sent back unchanged.
- Turn detection is always on the server.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, Literal

import aiohttp
from openai.types.realtime import (
    AudioTranscription,
    ConversationItemAdded,
    ConversationItemCreateEvent,
    ConversationItemDeleteEvent,
    RealtimeConversationItemFunctionCall,
    RealtimeSessionCreateRequest,
    ResponseAudioDeltaEvent,
    ResponseAudioDoneEvent,
    ResponseContentPartAddedEvent,
    ResponseCreatedEvent,
    ResponseDoneEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
)
from openai.types.realtime.realtime_audio_input_turn_detection import ServerVad
from openai.types.realtime.session_update_event import SessionUpdateEvent

from livekit.agents import APIConnectionError, APIStatusError, llm
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given, shortuuid
from livekit.plugins import openai
from livekit.plugins.openai.realtime.realtime_model import _DiscardedGeneration

from ..log import logger
from ..models import RealtimeClock, RealtimeModels

FISH_REALTIME_BASE_URL = "wss://api.fish.audio/v1/realtime"

DEFAULT_MODEL: RealtimeModels = "fish-realtime-v1-mini"


class RealtimeModel(openai.realtime.RealtimeModel):
    """Fish Audio Realtime API model, ready to pass to ``AgentSession(llm=)``."""

    def __init__(
        self,
        *,
        model: RealtimeModels | str = DEFAULT_MODEL,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        clock: RealtimeClock = "wall",
        input_transcription: bool = True,
        client_tool_fixes: bool = True,
        api_key: str | None = None,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        max_session_duration: NotGivenOr[float | None] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Initialize a Fish Audio Realtime API client.

        Args:
            model (RealtimeModels | str): Realtime model ID. Defaults to "fish-realtime-v1-mini".
            voice (str | NotGiven): Fish Audio voice ID. Uses the server's default voice when
                not given.
            language (str | NotGiven): ISO 639-1 code of the language the model replies in,
                such as "en" or "ja". When not given, the model chooses, and tends to reply
                in the language of its instructions.
            clock (RealtimeClock): What paces the reply audio. "wall" follows the wall clock.
                "input" follows the caller's audio, so it needs audio pushed without pauses.
                Defaults to "wall".
            input_transcription (bool): Whether to transcribe the user's speech. Defaults to
                True.
            client_tool_fixes (bool): Whether the server validates tool calls against their
                schema and normalizes the arguments. Defaults to True.
            api_key (str | None): Fish Audio API key. If None, read from FISH_API_KEY.
            base_url (str | NotGiven): URL of the Realtime API. Defaults to
                "wss://api.fish.audio/v1/realtime".
            http_session (aiohttp.ClientSession | None): Optional shared HTTP session.
            max_session_duration (float | None | NotGiven): Seconds before recycling the
                connection. Defaults to None (no recycling).
            conn_options (APIConnectOptions): Retry/backoff and connection settings.

        Raises:
            ValueError: If api_key is not provided and FISH_API_KEY is not set.

        Examples:
            ```python
            from livekit.agents import AgentSession
            from livekit.plugins import fishaudio

            session = AgentSession(
                llm=fishaudio.realtime.RealtimeModel(),
            )
            ```
        """
        api_key = api_key or os.environ.get("FISH_API_KEY")
        if api_key is None:
            raise ValueError(
                "The api_key client option must be set either by passing api_key "
                "to the client or by setting the FISH_API_KEY environment variable"
            )

        resolved_base_url = base_url if is_given(base_url) else FISH_REALTIME_BASE_URL
        resolved_voice = voice if is_given(voice) else ""
        resolved_max_session_duration = (
            max_session_duration if is_given(max_session_duration) else None
        )
        # only says whether transcripts are on; the server picks the model
        transcription = AudioTranscription() if input_transcription else None

        super().__init__(
            base_url=resolved_base_url,
            model=model,
            voice=resolved_voice,
            api_key=api_key,
            modalities=["audio", "text"],
            input_audio_transcription=transcription,
            turn_detection=ServerVad(type="server_vad"),
            http_session=http_session,
            max_session_duration=resolved_max_session_duration,
            conn_options=conn_options,
        )
        self._language = language
        self._clock: RealtimeClock = clock
        self._client_tool_fixes = client_tool_fixes
        # the server continues the reply once it has the tool results
        self._capabilities.auto_tool_reply_generation = True
        # tool_choice is ignored by the server
        self._capabilities.per_response_tool_choice = False
        self._capabilities.can_disable_turn_detection = False
        self._provider_label = "Fish Audio Realtime API"

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        # manual turn-taking is unsupported (can_disable_turn_detection=False)
        sess = RealtimeSession(self)
        self._sessions.add(sess)
        return sess


class RealtimeSession(openai.realtime.RealtimeSession):
    """A session on the Fish Audio Realtime API."""

    def __init__(self, realtime_model: RealtimeModel) -> None:
        # set before super().__init__, which builds the first session.update
        self._fish_model: RealtimeModel = realtime_model
        self._delivered_call_ids: set[str] = set()
        # the response being spoken, and the events of the ones that started before it ended
        self._active_response_id: str | None = None
        self._deferred_response_ids: set[str] = set()
        self._deferred_events: list[tuple[Callable[[Any], None], Any]] = []
        super().__init__(realtime_model)
        self.on("openai_server_event_received", self._on_fish_server_event)

    def _reset_input_turn_state(self) -> None:
        super()._reset_input_turn_state()
        # a new connection knows nothing of the old one's responses
        self._active_response_id = None
        self._deferred_response_ids = set()
        self._deferred_events = []

    async def _create_ws_conn(self) -> aiohttp.ClientWebSocketResponse:
        try:
            return await super()._create_ws_conn()
        except APIConnectionError as e:
            handshake_error = e.__cause__
            if not isinstance(handshake_error, aiohttp.WSServerHandshakeError):
                raise
            if handshake_error.status not in (401, 403):
                raise
            # a key that is wrong or lacks access is refused the same way on every attempt
            error_code = None
            if handshake_error.headers is not None:
                error_code = handshake_error.headers.get("x-fish-error-code")
            raise APIStatusError(
                f"Fish Audio Realtime API refused the API key ({error_code})",
                status_code=handshake_error.status,
                body={"code": error_code},
                retryable=False,
            ) from e

    def _wrap_session_update(
        self, event_id: str, session: RealtimeSessionCreateRequest
    ) -> SessionUpdateEvent | dict[str, Any]:
        # the server reads these fields and ignores the rest of the OpenAI session
        given = session.model_dump(by_alias=True, exclude_unset=True, exclude_defaults=False)
        wire: dict[str, Any] = {"type": "realtime"}
        if "instructions" in given:
            wire["instructions"] = given["instructions"]
        if "tools" in given:
            wire["tools"] = given["tools"]

        audio = given.get("audio")
        if audio:
            wire_audio: dict[str, Any] = {}
            audio_input = audio.get("input")
            if audio_input:
                wire_input: dict[str, Any] = {}
                if "format" in audio_input:
                    wire_input["format"] = audio_input["format"]
                if "turn_detection" in audio_input:
                    wire_input["turn_detection"] = audio_input["turn_detection"]
                wire_audio["input"] = wire_input
            audio_output = audio.get("output")
            if audio_output:
                wire_output: dict[str, Any] = {}
                if "format" in audio_output:
                    wire_output["format"] = audio_output["format"]
                if audio_output.get("voice"):
                    wire_output["voice"] = audio_output["voice"]
                wire_audio["output"] = wire_output
            wire["audio"] = wire_audio

        fish: dict[str, Any] = {
            "input_transcription": self._opts.input_audio_transcription is not None,
            "clock": self._fish_model._clock,
            "client_tool_fixes": self._fish_model._client_tool_fixes,
        }
        language = self._fish_model._language
        if is_given(language):
            fish["language"] = language
        wire["fish"] = fish
        return {"type": "session.update", "event_id": event_id, "session": wire}

    def _on_fish_server_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("type")
        if event_type == "session.created":
            session_id = (event.get("session") or {}).get("id")
            logger.debug("Fish Audio realtime session created", extra={"session_id": session_id})
        elif event_type == "response.function_call_arguments.done":
            self._on_function_call_arguments_done(event)
        elif event_type == "input_audio_buffer.committed":
            item_id = event.get("item_id")
            if item_id:
                user_item = {"id": item_id, "type": "message", "role": "user", "content": []}
                self._mirror_item(user_item)
        elif event_type == "conversation.item.created":
            item = event.get("item")
            if item:
                self._mirror_item(item)

    # -- the conversation mirror ----------------------------------------------------------

    def _mirror_item(self, item: dict[str, Any]) -> None:
        """Record an item the server holds, as OpenAI's conversation.item.added would."""
        added = ConversationItemAdded.construct(
            type="conversation.item.added",
            event_id=shortuuid("item_added_"),
            item=item,
            previous_item_id=self._remote_chat_ctx.tail_id,
        )
        self._handle_conversion_item_added(added)

    def _create_update_chat_ctx_events(
        self, chat_ctx: llm.ChatContext
    ) -> list[ConversationItemCreateEvent | ConversationItemDeleteEvent]:
        events = super()._create_update_chat_ctx_events(chat_ctx)
        # the server cannot delete an item, so an item that is gone or changed stays as it was
        deleted_ids: set[str] = set()
        for event in events:
            if isinstance(event, ConversationItemDeleteEvent):
                deleted_ids.add(event.item_id)
        kept: list[ConversationItemCreateEvent | ConversationItemDeleteEvent] = []
        for event in events:
            if isinstance(event, ConversationItemDeleteEvent):
                continue
            if event.item.id is None or event.item.id in deleted_ids:
                continue
            chat_item = chat_ctx.get_by_id(event.item.id)
            if chat_item is not None and chat_item.type in (
                "function_call",
                "function_call_output",
            ):
                # the base shortens call ids to OpenAI's 32 characters; the server's are
                # longer, and a tool result must name its call exactly
                event.item.call_id = chat_item.call_id  # type: ignore[union-attr]
            kept.append(event)
        return kept

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        if "audio" in modalities and audio_end_ms <= 0:
            # the base deletes a reply nobody heard, which the server cannot do
            return
        super().truncate(
            message_id=message_id,
            modalities=modalities,
            audio_end_ms=audio_end_ms,
            audio_transcript=audio_transcript,
        )

    # -- function calls -------------------------------------------------------------------

    def _on_function_call_arguments_done(self, event: dict[str, Any]) -> None:
        if self._defer(event.get("response_id"), self._on_function_call_arguments_done, event):
            return
        generation = self._current_generation
        if generation is None or isinstance(generation, _DiscardedGeneration):
            return
        call_id = event.get("call_id")
        name = event.get("name")
        if not call_id or not name:
            logger.warning("Fish Audio sent a function call without a name or call id")
            return
        item = RealtimeConversationItemFunctionCall.construct(
            type="function_call",
            id=event.get("item_id") or call_id,
            call_id=call_id,
            name=name,
            arguments=event.get("arguments") or "{}",
        )
        self._handle_function_call(item)

    def _handle_function_call(self, item: RealtimeConversationItemFunctionCall) -> None:
        # the call is announced twice (arguments.done and output_item.done): run it once
        call_id = item.call_id or ""
        if call_id in self._delivered_call_ids:
            return
        self._delivered_call_ids.add(call_id)
        super()._handle_function_call(item)

    # -- responses ------------------------------------------------------------------------

    def _defer(self, response_id: str | None, handler: Callable[[Any], None], event: Any) -> bool:
        """Hold an event of a response that started before the one being spoken ended."""
        if response_id is None or response_id not in self._deferred_response_ids:
            return False
        self._deferred_events.append((handler, event))
        return True

    def _replay_deferred(self) -> None:
        events = self._deferred_events
        self._deferred_events = []
        self._deferred_response_ids = set()
        for handler, event in events:
            try:
                handler(event)
            except Exception:
                logger.exception("failed to handle a held Fish Audio event")

    def _handle_response_created(self, event: ResponseCreatedEvent) -> None:
        response_id = event.response.id
        if self._active_response_id is not None and response_id is not None:
            # the reply to a tool result can start while the reply that called the tool is
            # still being spoken; the base tracks one response, so this one waits its turn
            self._deferred_response_ids.add(response_id)
            self._deferred_events.append((self._handle_response_created, event))
            return
        self._active_response_id = response_id

        metadata = event.response.metadata
        client_event_id = None
        if isinstance(metadata, dict):
            client_event_id = metadata.get("client_event_id")
        if client_event_id is None and self._response_created_futures:
            # the server does not echo the metadata of response.create: this response answers
            # the oldest generate_reply() that is still waiting
            oldest_event_id = next(iter(self._response_created_futures))
            event.response.metadata = {"client_event_id": oldest_event_id}
        super()._handle_response_created(event)

    def _handle_response_output_item_added(self, event: ResponseOutputItemAddedEvent) -> None:
        if self._defer(event.response_id, self._handle_response_output_item_added, event):
            return
        item = event.item.model_dump(exclude_unset=True)
        self._mirror_item(item)
        super()._handle_response_output_item_added(event)

    def _handle_response_content_part_added(self, event: ResponseContentPartAddedEvent) -> None:
        if self._defer(event.response_id, self._handle_response_content_part_added, event):
            return
        super()._handle_response_content_part_added(event)

    def _handle_response_audio_transcript_delta(self, event: dict[str, Any]) -> None:
        response_id = event.get("response_id")
        if self._defer(response_id, self._handle_response_audio_transcript_delta, event):
            return
        super()._handle_response_audio_transcript_delta(event)

    def _handle_response_audio_delta(self, event: ResponseAudioDeltaEvent) -> None:
        if self._defer(event.response_id, self._handle_response_audio_delta, event):
            return
        super()._handle_response_audio_delta(event)

    def _handle_response_audio_done(self, event: ResponseAudioDoneEvent) -> None:
        if self._defer(event.response_id, self._handle_response_audio_done, event):
            return
        super()._handle_response_audio_done(event)

    def _handle_response_output_item_done(self, event: ResponseOutputItemDoneEvent) -> None:
        if self._defer(event.response_id, self._handle_response_output_item_done, event):
            return
        super()._handle_response_output_item_done(event)

    def _handle_response_done(self, event: ResponseDoneEvent) -> None:
        if self._defer(event.response.id, self._handle_response_done, event):
            return
        try:
            super()._handle_response_done(event)
        finally:
            self._active_response_id = None
            self._replay_deferred()
