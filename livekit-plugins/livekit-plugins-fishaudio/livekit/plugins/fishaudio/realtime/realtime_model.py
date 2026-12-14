"""Realtime model for the Fish Audio Realtime API.

The Realtime API is a speech-to-speech model that speaks the OpenAI Realtime protocol, so
this builds on the OpenAI plugin and overrides where the two differ:

- Fish Audio settings travel in a ``fish`` block on ``session.update``, and the server
  ignores the OpenAI settings it has no use for.
- A tool result continues the reply by itself, with no ``response.create`` after it. That
  next response can start before the one that called the tool has finished speaking, and
  before the tool has returned.
- ``previous_item_id`` is always null: a new item goes at the end of the conversation.
- Call ids are longer than OpenAI's 32 characters and must be sent back unchanged.
- The server cuts an interrupted reply itself, and cannot delete one that is in progress.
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
    RealtimeClientEvent,
    RealtimeSessionCreateRequest,
    ResponseAudioDeltaEvent,
    ResponseAudioDoneEvent,
    ResponseContentPartAddedEvent,
    ResponseCreatedEvent,
    ResponseDoneEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseTextDeltaEvent,
    ResponseTextDoneEvent,
)
from openai.types.realtime.realtime_audio_input_turn_detection import SemanticVad
from openai.types.realtime.session_update_event import SessionUpdateEvent

from livekit.agents import APIConnectionError, APIError, APIStatusError, LanguageCode, llm, utils
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given
from livekit.plugins import openai

from ..log import logger
from ..models import RealtimeClock, RealtimeModels

FISH_REALTIME_BASE_URL = "wss://api.fish.audio/v1/realtime"

DEFAULT_MODEL: RealtimeModels = "realtime-1-mini"

# the handshake answers that are the same on every attempt
_REFUSALS = {
    401: "the API key is missing or invalid",
    402: "not enough API credit, or the API key reached its spend limit",
    403: "the API key does not have access",
}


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
        turn_detection: NotGivenOr[SemanticVad | None] = NOT_GIVEN,
        api_key: str | None = None,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        max_session_duration: NotGivenOr[float | None] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Initialize a Fish Audio Realtime API client.

        Args:
            model (RealtimeModels | str): Realtime model ID. Defaults to "realtime-1-mini".
            voice (str | NotGiven): Fish Audio voice ID. Uses the server's default voice when
                not given.
            language (str | NotGiven): BCP-47 tag of the language the model speaks in, such
                as "en", "ja" or "es-MX". When not given, the language of each sentence is
                detected as it is spoken.
            clock (RealtimeClock): What paces the reply audio. "wall" follows the wall clock.
                "input" follows the caller's audio, so it needs audio pushed without pauses.
                Defaults to "wall".
            input_transcription (bool): Whether to transcribe the user's speech. Defaults to
                True.
            turn_detection (SemanticVad | None | NotGiven): How the user's turns end. The
                model takes turns by itself by default; of the settings, the server reads
                ``eagerness``, ``create_response`` and ``interrupt_response``. None turns
                it off, for turns the client ends itself.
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
        if not api_key:
            # an empty key would make the base fall back to OPENAI_API_KEY and send it here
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
        resolved_turn_detection: SemanticVad | None = SemanticVad(type="semantic_vad")
        if is_given(turn_detection):
            resolved_turn_detection = turn_detection

        super().__init__(
            base_url=resolved_base_url,
            model=model,
            voice=resolved_voice,
            api_key=api_key,
            modalities=["audio", "text"],
            input_audio_transcription=transcription,
            turn_detection=resolved_turn_detection,
            http_session=http_session,
            max_session_duration=resolved_max_session_duration,
            conn_options=conn_options,
        )
        # the base reads OPENAI_API_VERSION and switches to Azure's URL and key header
        self._opts.is_azure = False
        self._opts.api_version = None
        # fish ignores a tag it can't read, so "en_us" or "english" would be dropped silently
        self._language: NotGivenOr[LanguageCode] = (
            LanguageCode(language) if is_given(language) else NOT_GIVEN
        )
        self._clock: RealtimeClock = clock
        # the server continues the reply once it has the tool results
        self._capabilities.auto_tool_reply_generation = True
        # tool_choice is ignored by the server
        self._capabilities.per_response_tool_choice = False
        # a session may turn the server's turn detection off, unless the caller set it
        self._capabilities.can_disable_turn_detection = not is_given(turn_detection)
        self._provider_label = "Fish Audio Realtime API"

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        sess = RealtimeSession(self, turn_detection_disabled=turn_detection_disabled)
        self._sessions.add(sess)
        return sess


class RealtimeSession(openai.realtime.RealtimeSession):
    """A session on the Fish Audio Realtime API."""

    def __init__(
        self, realtime_model: RealtimeModel, *, turn_detection_disabled: bool = False
    ) -> None:
        # set before super().__init__, which builds the first session.update
        self._fish_model: RealtimeModel = realtime_model
        # the response being spoken, and the events of the ones that started before it ended
        self._active_response_id: str | None = None
        self._deferred_response_ids: set[str] = set()
        self._deferred_events: list[tuple[str, Callable[[Any], None], Any]] = []
        # the tool calls the server is still waiting on a result for
        self._pending_call_ids: set[str] = set()
        # whether the user ended a turn since the last tool call that the server answers
        # itself: the next response answers them, not the tool
        self._user_turn_after_tool_call = False
        # whether each response skips the wait for tool results, decided when the server
        # creates it, so that a replay does not read a later turn
        self._skips_tool_wait: dict[str, bool] = {}
        # the items the client created itself: only a turn the server took from the user's
        # audio is one it answers
        self._client_item_ids: set[str] = set()
        # held responses dropped by an interruption, whose events are thrown away, with the
        # messages they added so far
        self._dropped_replies: dict[str, list[str]] = {}
        # the messages the server cuts itself when the user interrupts: those of the response
        # being spoken, and of one it cancelled
        self._active_item_ids: set[str] = set()
        self._cut_item_ids: set[str] = set()
        # messages of the response being spoken that nobody heard: deleted if it finishes
        # rather than being cut
        self._unheard_item_ids: set[str] = set()
        super().__init__(realtime_model, turn_detection_disabled=turn_detection_disabled)
        self.on("openai_server_event_received", self._on_fish_server_event)

    def _reset_input_turn_state(self) -> None:
        super()._reset_input_turn_state()
        # a new connection knows nothing of the old one's responses
        self._active_response_id = None
        self._deferred_response_ids = set()
        self._deferred_events = []
        self._pending_call_ids = set()
        self._user_turn_after_tool_call = False
        self._skips_tool_wait = {}
        self._client_item_ids = set()
        self._dropped_replies = {}
        self._active_item_ids = set()
        self._cut_item_ids = set()
        self._unheard_item_ids = set()

    def send_event(self, event: RealtimeClientEvent | dict[str, Any]) -> None:
        if isinstance(event, ConversationItemCreateEvent) and event.item.id:
            self._client_item_ids.add(event.item.id)
        super().send_event(event)

    async def _create_ws_conn(self) -> aiohttp.ClientWebSocketResponse:
        try:
            return await super()._create_ws_conn()
        except APIConnectionError as e:
            handshake_error = e.__cause__
            if not isinstance(handshake_error, aiohttp.WSServerHandshakeError):
                raise
            reason = _REFUSALS.get(handshake_error.status)
            if reason is None:
                raise
            error_code = None
            if handshake_error.headers is not None:
                error_code = handshake_error.headers.get("x-fish-error-code")
            raise APIStatusError(
                f"Fish Audio Realtime API refused the connection: {reason} ({error_code})",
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
                if "transcription" in audio_input:
                    wire_input["transcription"] = audio_input["transcription"]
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

        fish: dict[str, Any] = {"clock": self._fish_model._clock}
        language = self._fish_model._language
        if is_given(language):
            fish["language"] = language
        wire["fish"] = fish
        return {"type": "session.update", "event_id": event_id, "session": wire}

    def _on_fish_server_event(self, event: dict[str, Any]) -> None:
        if event.get("type") == "session.created":
            session_id = (event.get("session") or {}).get("id")
            logger.debug("Fish Audio realtime session created", extra={"session_id": session_id})

    # -- the conversation -----------------------------------------------------------------

    def _handle_conversion_item_added(self, event: ConversationItemAdded) -> None:
        if event.previous_item_id is None:
            # the server never says where an item goes, and the base reads that as "first"
            event.previous_item_id = self._remote_chat_ctx.tail_id
        item = event.item
        turn_detection = self._opts.turn_detection
        # with create_response=False the server only ends the turn; the client asks for the
        # reply, and that reply is told apart by its generate_reply()
        server_answers = turn_detection is not None and turn_detection.create_response is not False
        # an item the client sent (a video frame, a chat_ctx update) is not a turn the server
        # answers
        from_client = item.id in self._client_item_ids
        self._client_item_ids.discard(item.id or "")
        if (
            server_answers
            and not from_client
            and self._pending_call_ids
            and item.type == "message"
            and item.role == "user"
        ):
            self._user_turn_after_tool_call = True
        super()._handle_conversion_item_added(event)

    def _create_update_chat_ctx_events(
        self, chat_ctx: llm.ChatContext
    ) -> list[ConversationItemCreateEvent | ConversationItemDeleteEvent]:
        events = super()._create_update_chat_ctx_events(chat_ctx)
        for event in events:
            if isinstance(event, ConversationItemDeleteEvent):
                continue
            if event.item.id is None:
                continue
            chat_item = chat_ctx.get_by_id(event.item.id)
            if chat_item is None:
                continue
            if chat_item.type in ("function_call", "function_call_output"):
                # the base shortens call ids to OpenAI's 32 characters; the server's are
                # longer, and a tool result must name its call exactly
                event.item.call_id = chat_item.call_id  # type: ignore[union-attr]
            if chat_item.type == "function_call_output":
                self._pending_call_ids.discard(chat_item.call_id)
        return events

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        try:
            await super().update_chat_ctx(chat_ctx)
        finally:
            if self._active_response_id is None and not self._pending_call_ids:
                # the tool results are sent: the reply that was waiting for them can start
                try:
                    self._replay_deferred()
                except APIError as e:
                    # a fatal error of a held response ends the session, as in the receive loop
                    self._emit_error(e, recoverable=False)

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        if "audio" in modalities and audio_end_ms <= 0:
            read = is_given(audio_transcript) and bool(audio_transcript)
            if message_id in self._active_item_ids and not read:
                # the cancel may come too late, and the reply finish anyway
                self._unheard_item_ids.add(message_id)
            server_cuts = message_id in self._active_item_ids or message_id in self._cut_item_ids
            self._cut_item_ids.discard(message_id)
            if server_cuts or read:
                # the server cuts an interrupted reply itself, and refuses to delete one in
                # progress. With no audio out, the user may have read some of it
                return
            # one it finished is kept as said, though nobody heard or read it, so the base
            # deletes it
        super().truncate(
            message_id=message_id,
            modalities=modalities,
            audio_end_ms=audio_end_ms,
            audio_transcript=audio_transcript,
        )

    # -- responses ------------------------------------------------------------------------

    @property
    def has_active_generation(self) -> bool:
        # a held reply is in flight too, so interrupt() must cancel it
        return super().has_active_generation or len(self._deferred_response_ids) > 0

    def interrupt(self) -> None:
        super().interrupt()
        if not self._deferred_response_ids:
            return
        # a held reply was never heard: drop it rather than play it after the cut
        dropped = self._deferred_response_ids
        for response_id in dropped:
            self._dropped_replies[response_id] = []
            self._skips_tool_wait.pop(response_id, None)
        held_events = self._deferred_events
        self._deferred_events = [held for held in held_events if held[0] not in dropped]
        self._deferred_response_ids = set()
        for response_id, _handler, event in held_events:
            if response_id in dropped:
                self._drop_event(response_id, event)

    def _drop_event(self, response_id: str, event: Any) -> None:
        """Throw away an event of a dropped reply, and delete the reply once the server
        finished it, since the server keeps a finished reply as said."""
        if isinstance(event, ResponseCreatedEvent):
            self._fail_waiting_reply(event)
        elif isinstance(event, ResponseOutputItemAddedEvent):
            if event.item.type == "message" and event.item.id:
                self._dropped_replies[response_id].append(event.item.id)
        elif isinstance(event, ResponseDoneEvent):
            item_ids = self._dropped_replies.pop(response_id, [])
            if event.response.status == "completed":
                for item_id in item_ids:
                    self._delete_item(item_id)

    def _delete_item(self, item_id: str) -> None:
        """Delete a reply the server finished and keeps as said, though nobody heard it."""
        self.send_event(
            ConversationItemDeleteEvent(
                type="conversation.item.delete",
                item_id=item_id,
                event_id=utils.shortuuid("chat_ctx_delete_"),
            )
        )

    def _fail_waiting_reply(self, event: ResponseCreatedEvent) -> None:
        """End a generate_reply() waiting on a held response that will never play."""
        metadata = event.response.metadata
        if not isinstance(metadata, dict):
            return
        fut = self._response_created_futures.get(metadata.get("client_event_id") or "")
        if fut is None or fut.done():
            return
        # failing it rather than cancelling it keeps the base from sending a second
        # response.cancel, which could cut a reply requested since
        fut.set_exception(llm.RealtimeError("generate_reply interrupted"))
        # nothing may await it once its speech is interrupted
        fut.exception()

    def _defer(self, response_id: str | None, handler: Callable[[Any], None], event: Any) -> bool:
        """Hold an event of a response that started before the one being spoken ended."""
        if response_id is not None and response_id in self._dropped_replies:
            self._drop_event(response_id, event)
            return True
        if response_id is None or response_id not in self._deferred_response_ids:
            return False
        self._deferred_events.append((response_id, handler, event))
        return True

    def _replay_deferred(self) -> None:
        events = self._deferred_events
        self._deferred_events = []
        self._deferred_response_ids = set()
        # a response the server cancelled while it was held was never heard: playing it now
        # would speak after the caller cut it off
        cancelled_ids: set[str] = set()
        for response_id, _handler, event in events:
            if isinstance(event, ResponseDoneEvent) and event.response.status == "cancelled":
                cancelled_ids.add(response_id)
        for response_id in cancelled_ids:
            self._skips_tool_wait.pop(response_id, None)
        failed_ids: set[str] = set()
        for response_id, handler, event in events:
            if response_id in cancelled_ids:
                if isinstance(event, ResponseCreatedEvent):
                    self._fail_waiting_reply(event)
                continue
            try:
                handler(event)
            except Exception as e:
                # a fatal error ends the session, as in the receive loop
                if isinstance(e, APIError) and not e.retryable:
                    raise
                if response_id not in failed_ids:
                    # once per response: a reply has an event per audio chunk
                    failed_ids.add(response_id)
                    logger.exception(
                        "failed to replay a Fish Audio response event; part of the reply may be"
                        " lost",
                        extra={"response_id": response_id},
                    )

    def _handle_response_created(self, event: ResponseCreatedEvent) -> None:
        response_id = event.response.id
        skips_tool_wait = self._skips_tool_wait.get(response_id) if response_id else None
        if skips_tool_wait is None:
            # it answers the user, who spoke while the tool ran, or the client asked for it:
            # either way it does not wait for the tool results
            skips_tool_wait = self._user_turn_after_tool_call or self._answers_generate_reply(event)
            self._user_turn_after_tool_call = False
            if response_id is not None:
                self._skips_tool_wait[response_id] = skips_tool_wait
        waiting_on_tools = len(self._pending_call_ids) > 0 and not skips_tool_wait
        held = self._active_response_id is not None or waiting_on_tools
        if held and response_id is not None:
            # the reply to a tool result can start while the reply that called the tool is
            # still being spoken, and before the tool has returned. The base tracks one
            # response, and the session sends tool results only once nothing is speaking,
            # so this one waits for both.
            self._deferred_response_ids.add(response_id)
            self._deferred_events.append((response_id, self._handle_response_created, event))
            return
        self._active_response_id = response_id
        super()._handle_response_created(event)

    def _answers_generate_reply(self, event: ResponseCreatedEvent) -> bool:
        metadata = event.response.metadata
        if not isinstance(metadata, dict):
            return False
        client_event_id = metadata.get("client_event_id")
        # the server repeats the metadata on the responses that follow a tool call, so it
        # only counts while that generate_reply() is still waiting
        return client_event_id in self._response_created_futures

    def _handle_response_output_item_added(self, event: ResponseOutputItemAddedEvent) -> None:
        if self._defer(event.response_id, self._handle_response_output_item_added, event):
            return
        if (
            event.response_id == self._active_response_id
            and event.item.type == "message"
            and event.item.id
        ):
            self._active_item_ids.add(event.item.id)
        super()._handle_response_output_item_added(event)

    def _handle_response_content_part_added(self, event: ResponseContentPartAddedEvent) -> None:
        if self._defer(event.response_id, self._handle_response_content_part_added, event):
            return
        super()._handle_response_content_part_added(event)

    def _handle_response_text_delta(self, event: ResponseTextDeltaEvent) -> None:
        if self._defer(event.response_id, self._handle_response_text_delta, event):
            return
        super()._handle_response_text_delta(event)

    def _handle_response_text_done(self, event: ResponseTextDoneEvent) -> None:
        if self._defer(event.response_id, self._handle_response_text_done, event):
            return
        super()._handle_response_text_done(event)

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
        if (
            event.item.type == "function_call"
            and event.item.call_id
            and self._forwards_events_of(event.response_id)
        ):
            # only a call the framework runs gets a result; one of a discarded response would
            # hold every later reply
            self._pending_call_ids.add(event.item.call_id)
            self._user_turn_after_tool_call = False
        super()._handle_response_output_item_done(event)

    def _forwards_events_of(self, response_id: str | None) -> bool:
        try:
            return self._generation_for(response_id) is not None
        except RuntimeError:
            return False

    def _handle_response_done(self, event: ResponseDoneEvent) -> None:
        response_id = event.response.id
        if response_id is not None and response_id in self._dropped_replies:
            # an interrupted held reply ended; the tools it waited on may still be running
            self._drop_event(response_id, event)
            return
        if self._defer(response_id, self._handle_response_done, event):
            if self._active_response_id is None and len(self._pending_call_ids) > 0:
                # the server ended a held response without the tool results (it finished, or
                # the caller cut in), so it is no longer waiting for them
                self._pending_call_ids = set()
                self._replay_deferred()
            return
        if response_id is not None:
            self._skips_tool_wait.pop(response_id, None)
        try:
            super()._handle_response_done(event)
        finally:
            # a stray response.done (one can arrive around an interruption) must not end the
            # response being spoken
            if response_id == self._active_response_id:
                self._active_response_id = None
                if event.response.status == "cancelled":
                    self._cut_item_ids = self._active_item_ids
                elif event.response.status == "completed":
                    for item_id in self._unheard_item_ids & self._active_item_ids:
                        self._delete_item(item_id)
                self._active_item_ids = set()
                self._unheard_item_ids = set()
                self._replay_deferred()
