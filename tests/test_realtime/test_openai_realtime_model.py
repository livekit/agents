from __future__ import annotations

import asyncio
import base64
import gc
import logging
from array import array
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast, get_args
from unittest.mock import patch

import pytest
from openai.types.beta.realtime.session import TurnDetection as BetaTurnDetection
from openai.types.realtime import (
    ConversationItemAdded,
    ConversationItemCreateEvent,
    ConversationItemDeletedEvent,
    ConversationItemDeleteEvent,
    ConversationItemInputAudioTranscriptionCompletedEvent,
    ConversationItemTruncateEvent,
    RealtimeErrorEvent,
    ResponseAudioDeltaEvent,
    ResponseContentPartAddedEvent,
    ResponseCreatedEvent,
    ResponseDoneEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    SessionUpdateEvent,
)
from openai.types.realtime.audio_transcription import AudioTranscription
from openai.types.realtime.realtime_audio_input_turn_detection import ServerVad

from livekit import rtc
from livekit.agents import AgentSession, APIConnectOptions, llm, utils
from livekit.agents._exceptions import APIError
from livekit.agents.llm._realtime.openai_types import RealtimeModels as CoreRealtimeModels
from livekit.agents.llm.remote_chat_context import RemoteChatContext
from livekit.agents.log import logger
from livekit.agents.metrics import STTMetrics
from livekit.agents.utils import is_given
from livekit.agents.voice.agent_activity import AgentActivity
from livekit.agents.voice.report import SessionReport
from livekit.plugins.openai.models import RealtimeModels as PluginRealtimeModels
from livekit.plugins.openai.realtime.realtime_model import (
    RealtimeModel,
    RealtimeSession,
    _is_fatal_error,
)
from livekit.plugins.openai.realtime.utils import livekit_item_to_openai_item

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]


def _session_update_payload(model: RealtimeModel) -> dict[str, Any]:
    sess = model.session()
    try:
        event = sess._create_session_update_event()
        if not isinstance(event, dict):
            event = event.model_dump(by_alias=True, exclude_unset=True, exclude_defaults=False)
        session: dict[str, Any] = event["session"]
        return session
    finally:
        sess._msg_ch.close()


async def test_default_model_uses_current_realtime_model() -> None:
    model = RealtimeModel(api_key="fake")
    try:
        assert model.model == "gpt-realtime-2.1"
        assert _session_update_payload(model)["model"] == "gpt-realtime-2.1"
    finally:
        await model.aclose()


async def test_azure_default_model_preserves_existing_session_label() -> None:
    model = RealtimeModel.with_azure(
        azure_deployment="my-deployment",
        api_key="fake",
        base_url="https://example.openai.azure.com/openai",
    )
    try:
        assert model.model == "gpt-realtime"
        assert _session_update_payload(model)["model"] == "gpt-realtime"
    finally:
        await model.aclose()

    direct_model = RealtimeModel(
        azure_deployment="my-deployment",
        api_key="fake",
        base_url="https://example.openai.azure.com/openai",
    )
    try:
        assert direct_model.model == "gpt-realtime"
        assert _session_update_payload(direct_model)["model"] == "gpt-realtime"
    finally:
        await direct_model.aclose()

    legacy_model = RealtimeModel.with_azure(
        azure_deployment="my-deployment",
        api_key="fake",
        base_url="https://example.openai.azure.com/openai",
        api_version="2024-10-01-preview",
    )
    try:
        assert legacy_model.model == "gpt-realtime"
        assert _session_update_payload(legacy_model)["model"] == "gpt-realtime"
    finally:
        await legacy_model.aclose()


def test_explicit_model_id_is_preserved() -> None:
    assert RealtimeModel(model="gpt-realtime", api_key="fake").model == "gpt-realtime"


def test_realtime_models_include_current_model_variants() -> None:
    realtime_models = get_args(CoreRealtimeModels)

    assert "gpt-realtime-2.1" in realtime_models
    assert "gpt-realtime-2.1-mini" in realtime_models


def test_direct_model_preserves_public_label_and_model_types() -> None:
    from livekit.agents import inference
    from livekit.agents.llm._realtime import openai as core

    model = RealtimeModel(api_key="fake")
    azure = RealtimeModel.with_azure(
        azure_deployment="dep", api_key="fake", base_url="https://example.com/openai"
    )

    assert model.label == "livekit.plugins.openai.realtime.realtime_model.RealtimeModel"
    assert type(azure) is RealtimeModel
    assert azure.label == model.label
    assert RealtimeSession is core.RealtimeSession
    assert not issubclass(inference.RealtimeModel, RealtimeModel)
    assert PluginRealtimeModels is CoreRealtimeModels


def test_update_options_only_propagates_given_turn_detection() -> None:
    # an unrelated change must not re-enable server VAD on a session that opted out of it
    class _StubSession:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def update_options(self, **kw: object) -> None:
            self.calls.append(kw)

    model = RealtimeModel(api_key="fake")
    stub = _StubSession()
    model._sessions.add(cast(RealtimeSession, stub))

    model.update_options(voice="verse")
    assert not is_given(stub.calls[-1]["turn_detection"])

    model.update_options(turn_detection=model._opts.turn_detection)
    assert is_given(stub.calls[-1]["turn_detection"])


def test_with_azure_preserves_can_disable_turn_detection() -> None:
    # with_azure's default turn_detection must still let the framework auto-disable it
    default_td = RealtimeModel.with_azure(
        azure_deployment="dep", api_key="fake", base_url="https://example.com/openai"
    )
    assert default_td.capabilities.turn_detection is True
    assert default_td.capabilities.can_disable_turn_detection is True

    explicit_off = RealtimeModel.with_azure(
        azure_deployment="dep",
        api_key="fake",
        base_url="https://example.com/openai",
        turn_detection=None,
    )
    assert explicit_off.capabilities.turn_detection is False
    assert explicit_off.capabilities.can_disable_turn_detection is False


def test_create_response_false_reports_client_side_turn_taking() -> None:
    # server VAD with create_response=False commits and transcribes the audio server-side but
    # leaves the reply to the client, so it must not count as server-side turn detection
    manual_reply = RealtimeModel(
        api_key="fake",
        turn_detection=ServerVad(type="server_vad", create_response=False),
    )
    assert manual_reply.capabilities.turn_detection is False

    auto_reply = RealtimeModel(
        api_key="fake",
        turn_detection=ServerVad(type="server_vad"),
    )
    assert auto_reply.capabilities.turn_detection is True

    assert RealtimeModel(api_key="fake").capabilities.turn_detection is True


def test_create_response_false_warns_when_the_server_still_interrupts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # interrupt_response is a separate switch, left on the server keeps cancelling its response
    # on user speech while the client believes it owns interruptions
    with caplog.at_level(logging.WARNING, logger="livekit.plugins.openai"):
        RealtimeModel(
            api_key="fake",
            turn_detection=ServerVad(type="server_vad", create_response=False),
        )
    assert "pass interrupt_response=False" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="livekit.plugins.openai"):
        RealtimeModel(
            api_key="fake",
            turn_detection=ServerVad(
                type="server_vad", create_response=False, interrupt_response=False
            ),
        )
    assert caplog.text == ""


def test_update_options_keeps_derived_capabilities_in_sync() -> None:
    # a stale capability reports the server owning the turn after the caller handed turn
    # taking to the client, and AgentActivity then rejects allow_interruptions=False
    model = RealtimeModel(api_key="fake", turn_detection=ServerVad(type="server_vad"))
    assert model.capabilities.turn_detection is True
    assert model.capabilities.user_transcription is True

    model.update_options(
        turn_detection=ServerVad(
            type="server_vad", create_response=False, interrupt_response=False
        ),
        input_audio_transcription=None,
    )
    assert model.capabilities.turn_detection is False
    assert model.capabilities.user_transcription is False

    model.update_options(
        turn_detection=ServerVad(type="server_vad"),
        input_audio_transcription=AudioTranscription(model="whisper-1"),
    )
    assert model.capabilities.turn_detection is True
    assert model.capabilities.user_transcription is True


def test_update_options_leaves_derived_capabilities_alone_when_unset() -> None:
    # an unrelated update must not resync a model that opted out of server-side turn taking
    model = RealtimeModel(
        api_key="fake",
        turn_detection=ServerVad(
            type="server_vad", create_response=False, interrupt_response=False
        ),
    )
    model.update_options(voice="marin")
    assert model.capabilities.turn_detection is False


def _capabilities_session(model: RealtimeModel) -> RealtimeSession:
    # only the state update_options touches; a real session would open a websocket
    return cast(
        RealtimeSession,
        SimpleNamespace(
            _opts=replace(model._opts),
            _capabilities=replace(model.capabilities),
            send_event=lambda event: None,
            _wrap_session_update=lambda event_id, session: session,
        ),
    )


def test_session_update_options_keeps_capabilities_on_the_session() -> None:
    # turn detection is per session: one session handing turn taking to the client must not
    # change what the model, or any other session on it, reports
    model = RealtimeModel(api_key="fake", turn_detection=ServerVad(type="server_vad"))
    session = _capabilities_session(model)

    RealtimeSession.update_options(
        session,
        turn_detection=ServerVad(
            type="server_vad", create_response=False, interrupt_response=False
        ),
        input_audio_transcription=None,
    )

    assert session._capabilities.turn_detection is False
    assert session._capabilities.user_transcription is False
    assert model.capabilities.turn_detection is True
    assert model.capabilities.user_transcription is True


def test_legacy_turn_detection_keeps_interrupt_response() -> None:
    # the deprecated session.TurnDetection carries interrupt_response for server_vad too;
    # dropping it silently re-enabled server-side interruption
    model = RealtimeModel(
        api_key="fake",
        turn_detection=BetaTurnDetection(
            type="server_vad", create_response=False, interrupt_response=False
        ),
    )
    assert model._opts.turn_detection == ServerVad(
        type="server_vad", create_response=False, interrupt_response=False
    )


def test_update_chat_ctx_deletes_empty_remote_items() -> None:
    remote_ctx = RemoteChatContext()
    audio_item = llm.ChatMessage(id="audio_item", role="user", content=[])
    kept_item = llm.ChatMessage(id="assistant_item", role="assistant", content=["kept"])
    remote_ctx.insert(None, audio_item)
    remote_ctx.insert(audio_item.id, kept_item)

    session = cast(RealtimeSession, SimpleNamespace(_remote_chat_ctx=remote_ctx))
    events = RealtimeSession._create_update_chat_ctx_events(
        session,
        llm.ChatContext(items=[kept_item]),
    )

    delete_ids = [
        getattr(event, "item_id", None)
        for event in events
        if getattr(event, "type", None) == "conversation.item.delete"
    ]
    assert delete_ids == ["audio_item"]


# --------------------------------------------------------------------------- #
# fatal error classification: a fatal error must break the recv loop so that
# _main_task stops reconnecting (raised as APIError(retryable=False))
# --------------------------------------------------------------------------- #


def test_is_fatal_error_matches_known_codes() -> None:
    assert _is_fatal_error(SimpleNamespace(code="insufficient_quota"))
    assert _is_fatal_error(
        SimpleNamespace(code="credit_balance_exhausted", type="insufficient_quota")
    )
    assert _is_fatal_error(SimpleNamespace(code=None, type="invalid_api_key"))
    assert not _is_fatal_error(SimpleNamespace(code="server_error"))
    assert not _is_fatal_error(SimpleNamespace())
    assert not _is_fatal_error(None)


def test_is_fatal_error_matches_either_code_or_type() -> None:
    # a fatal type is fatal even when the code is one we don't list
    assert _is_fatal_error(SimpleNamespace(code="some_new_code", type="insufficient_quota"))
    assert _is_fatal_error(SimpleNamespace(code="insufficient_quota", type="some_new_type"))
    assert _is_fatal_error(SimpleNamespace(code="", type="insufficient_quota"))
    assert not _is_fatal_error(SimpleNamespace(code="server_error", type="server_error"))
    assert not _is_fatal_error(SimpleNamespace(code="", type=""))
    assert not _is_fatal_error(SimpleNamespace(code=None, type=None))


def _handle_error_session(
    capture: dict[str, object], *, turn_detection: ServerVad | None = None
) -> RealtimeSession:
    return cast(
        RealtimeSession,
        SimpleNamespace(
            _realtime_model=SimpleNamespace(_provider_label="openai"),
            _opts=SimpleNamespace(turn_detection=turn_detection),
            _chat_ctx_event_futures={},
            _response_created_futures={},
            _is_fatal_error=_is_fatal_error,
            _emit_error=lambda error, recoverable: capture.update(recoverable=recoverable),
        ),
    )


def test_handle_error_raises_on_fatal() -> None:
    # a fatal code is raised (not emitted here): the recv loop re-raises it so
    # _main_task emits it once with recoverable=False and stops reconnecting
    captured: dict[str, object] = {}
    session = _handle_error_session(captured)
    event = SimpleNamespace(
        error=SimpleNamespace(event_id=None, message="quota exceeded", code="insufficient_quota")
    )
    with pytest.raises(APIError) as exc_info:
        RealtimeSession._handle_error(session, event)
    assert exc_info.value.retryable is False
    assert captured == {}  # not emitted by the handler; _main_task owns the emit


def test_handle_error_emits_transient_as_recoverable() -> None:
    captured: dict[str, object] = {}
    session = _handle_error_session(captured)
    event = SimpleNamespace(
        error=SimpleNamespace(event_id=None, message="server hiccup", code="server_error")
    )
    RealtimeSession._handle_error(session, event)
    assert captured["recoverable"] is True


def test_handle_error_ignores_cancellation_failed() -> None:
    captured: dict[str, object] = {}
    event = SimpleNamespace(
        error=SimpleNamespace(event_id=None, message="Cancellation failed: no response")
    )
    RealtimeSession._handle_error(_handle_error_session(captured), event)
    assert captured == {}  # early return, nothing emitted


def _empty_commit_event() -> SimpleNamespace:
    return SimpleNamespace(
        error=SimpleNamespace(
            event_id=None,
            message="Error committing input audio buffer: buffer too small.",
            code="input_audio_buffer_commit_empty",
        )
    )


def test_handle_error_ignores_empty_commit_with_server_vad() -> None:
    # our commit raced the server VAD's own; the server owns the buffer, nothing to report
    captured: dict[str, object] = {}
    session = _handle_error_session(captured, turn_detection=ServerVad(type="server_vad"))
    RealtimeSession._handle_error(session, _empty_commit_event())
    assert captured == {}


def test_handle_error_reports_empty_commit_without_server_vad() -> None:
    # nothing else commits the buffer, so an empty commit is a real bug worth surfacing
    captured: dict[str, object] = {}
    RealtimeSession._handle_error(_handle_error_session(captured), _empty_commit_event())
    assert captured["recoverable"] is True


def test_response_done_failed_fatal_raises() -> None:
    captured: dict[str, object] = {}
    session = _handle_error_session(captured)
    event = SimpleNamespace(
        response=SimpleNamespace(
            id="resp_1",
            status="failed",
            status_details=SimpleNamespace(
                error=SimpleNamespace(type="insufficient_quota", code="insufficient_quota")
            ),
        )
    )
    with pytest.raises(APIError) as exc_info:
        RealtimeSession._handle_response_done_but_not_complete(session, event)
    assert exc_info.value.retryable is False
    assert captured == {}


def test_response_done_failed_transient_stays_recoverable() -> None:
    captured: dict[str, object] = {}
    session = _handle_error_session(captured)
    event = SimpleNamespace(
        response=SimpleNamespace(
            id="resp_1",
            status="failed",
            status_details=SimpleNamespace(
                error=SimpleNamespace(type="invalid_request_error", code="rate_limit_exceeded")
            ),
        )
    )
    RealtimeSession._handle_response_done_but_not_complete(session, event)
    assert captured["recoverable"] is True


def _chat_ctx_update_session() -> RealtimeSession:
    """A session mid-update, with the delete and the create of one updated item in flight."""
    session = _handle_error_session({})
    session._item_delete_future = {"item_1": asyncio.Future()}
    session._item_create_future = {"item_1": asyncio.Future()}
    session._chat_ctx_event_futures = {
        "chat_ctx_delete_abc": session._item_delete_future["item_1"],
        "chat_ctx_create_abc": session._item_create_future["item_1"],
    }
    return session


def _rejection(event_id: str, code: str = "invalid_request_error") -> RealtimeErrorEvent:
    return RealtimeErrorEvent.construct(
        type="error",
        event_id=event_id,
        error={
            "message": "Item not found: item_1",
            "type": "invalid_request_error",
            "code": code,
            "event_id": event_id,
        },
    )


async def test_a_rejected_chat_ctx_event_releases_its_waiter() -> None:
    # a rejected delete gets an error instead of conversation.item.deleted, so nothing else
    # settles the future that update_chat_ctx awaits inside the speech
    session = _chat_ctx_update_session()
    waiter = session._item_delete_future["item_1"]

    RealtimeSession._handle_error(session, _rejection("chat_ctx_delete_abc"))

    assert waiter.done(), "update_chat_ctx would wait out its timeout, and the speech with it"
    assert isinstance(waiter.exception(), llm.RealtimeError)


async def test_a_rejected_waiter_is_not_settled_twice() -> None:
    # the waiter stays parked under its item id, where a late reply would set a result on it
    session = _chat_ctx_update_session()
    session._remote_chat_ctx = RemoteChatContext()
    session._input_transcript_accumulators = {}
    session._input_speech_started_at = {}
    waiter = session._item_delete_future["item_1"]
    RealtimeSession._handle_error(session, _rejection("chat_ctx_delete_abc"))

    RealtimeSession._handle_conversion_item_deleted(
        session,
        ConversationItemDeletedEvent.construct(
            type="conversation.item.deleted", event_id="evt", item_id="item_1"
        ),
    )

    assert isinstance(waiter.exception(), llm.RealtimeError)


async def test_an_error_outliving_its_update_is_still_reported() -> None:
    # an error that lands on a waiter the update already retired settles nothing, so it has to
    # go down the ordinary path rather than pass for a rejected item
    session = RealtimeSession.__new__(RealtimeSession)
    session._realtime_model = SimpleNamespace(_provider_label="openai", _label="openai")  # type: ignore[assignment]
    session._opts = SimpleNamespace(turn_detection=None)  # type: ignore[assignment]
    session._update_chat_ctx_lock = asyncio.Lock()
    session._remote_chat_ctx = RemoteChatContext()
    session._item_delete_future = {}
    session._item_create_future = {}
    session._chat_ctx_event_futures = {}
    session._response_created_futures = {}
    sent: list[ConversationItemCreateEvent] = []
    session.send_event = sent.append  # type: ignore[method-assign,assignment]
    errors: list[llm.RealtimeModelError] = []
    session.emit = lambda name, ev: errors.append(ev)  # type: ignore[method-assign,assignment]

    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="hello", id="item_1")
    update = asyncio.create_task(session.update_chat_ctx(chat_ctx))
    await asyncio.sleep(0)  # let it send the create and start waiting on it
    waiter = session._item_create_future.get("item_1")
    assert waiter is not None
    waiter.set_result(None)  # what conversation.item.added does
    await update

    session._handle_error(_rejection(sent[0].event_id))

    assert [e.recoverable for e in errors] == [True], "swallowed by a retired waiter"


async def test_a_duplicate_item_id_settles_its_waiter_as_a_no_op() -> None:
    # the item is already on the conversation, which is all the create asked for; failing the
    # waiter would report a rejection for an update that got what it wanted
    session = _chat_ctx_update_session()
    waiter = session._item_create_future["item_1"]

    RealtimeSession._handle_error(
        session, _rejection("chat_ctx_create_abc", code="item_create_duplicate_item_id")
    )

    assert waiter.done() and waiter.exception() is None


async def test_a_rejection_leaves_its_sibling_event_alone() -> None:
    # an updated item is deleted and created under one id, and the create can still land
    session = _chat_ctx_update_session()
    sibling = session._item_create_future["item_1"]

    RealtimeSession._handle_error(session, _rejection("chat_ctx_delete_abc"))

    assert not sibling.done()
    assert session._item_create_future["item_1"] is sibling


async def test_a_fatal_error_on_a_chat_ctx_event_still_ends_the_session() -> None:
    # the error names the event that drew it, and an exhausted quota must stop the session
    session = _chat_ctx_update_session()
    waiter = session._item_create_future["item_1"]

    with pytest.raises(APIError) as exc_info:
        RealtimeSession._handle_error(
            session, _rejection("chat_ctx_create_abc", code="insufficient_quota")
        )

    assert exc_info.value.retryable is False
    assert isinstance(waiter.exception(), llm.RealtimeError)


# --------------------------------------------------------------------------- #
# a response.create rejected before any response.created (the conversation already
# has an active response) must fail its generate_reply future immediately with the
# provider code, instead of orphaning it until the 10s timeout — while still emitting
# the error event.
# --------------------------------------------------------------------------- #


def _active_response_rejection(event_id: str) -> RealtimeErrorEvent:
    return RealtimeErrorEvent.construct(
        type="error",
        event_id=event_id,
        error={
            "message": "Conversation already has an active response",
            "type": "invalid_request_error",
            "code": "conversation_already_has_active_response",
            "event_id": event_id,
        },
    )


def test_active_response_rejection_fails_generate_reply_future_fast() -> None:
    captured: dict[str, object] = {}
    session = _handle_error_session(captured)
    fut: asyncio.Future[llm.GenerationCreatedEvent] = asyncio.Future()
    session._response_created_futures = {"response_create_1": fut}

    RealtimeSession._handle_error(session, _active_response_rejection("response_create_1"))

    # settled immediately (no 10s timeout), with the typed error and provider code
    assert fut.done()
    err = fut.exception()
    assert isinstance(err, llm.RealtimeError)
    assert err.code == "conversation_already_has_active_response"
    # the future was consumed so nothing else touches it
    assert "response_create_1" not in session._response_created_futures
    # both surfaces: the error is still emitted as a recoverable "error" event
    assert captured["recoverable"] is True


def test_error_with_unknown_event_id_leaves_generate_reply_futures_untouched() -> None:
    # an error naming an event_id we aren't tracking must not disturb a pending future
    captured: dict[str, object] = {}
    session = _handle_error_session(captured)
    fut: asyncio.Future[llm.GenerationCreatedEvent] = asyncio.Future()
    session._response_created_futures = {"response_create_1": fut}

    RealtimeSession._handle_error(session, _active_response_rejection("response_create_other"))

    assert not fut.done()
    assert session._response_created_futures == {"response_create_1": fut}
    # still reported down the ordinary path
    assert captured["recoverable"] is True


def _transcription_metrics_session() -> tuple[RealtimeSession, list[STTMetrics]]:
    model = RealtimeModel(
        api_key="fake", input_audio_transcription=AudioTranscription(model="whisper-1")
    )
    session = RealtimeSession.__new__(RealtimeSession)
    llm.RealtimeSession.__init__(session, model)
    session._opts = replace(model._opts)
    session._capabilities = replace(model.capabilities)
    session._remote_chat_ctx = RemoteChatContext()
    session._input_transcript_accumulators = {}
    session._input_speech_started_at = {}
    collected: list[STTMetrics] = []
    session.on("metrics_collected", collected.append)
    return session, collected


def _completed_event_with_raw_usage(
    usage: dict[str, object] | None,
) -> ConversationItemInputAudioTranscriptionCompletedEvent:
    event = ConversationItemInputAudioTranscriptionCompletedEvent.construct(
        type="conversation.item.input_audio_transcription.completed",
        event_id="evt",
        item_id="item_1",
        content_index=0,
        transcript="hello",
        usage=None,
    )
    event.usage = usage  # type: ignore[assignment]
    return event


def test_raw_duration_usage_emits_stt_metrics() -> None:
    session, collected = _transcription_metrics_session()
    session._handle_conversion_item_input_audio_transcription_completed(
        _completed_event_with_raw_usage({"type": "duration", "seconds": 2.5})
    )

    assert len(collected) == 1
    assert collected[0].audio_duration == 2.5
    assert collected[0].streamed is True
    assert collected[0].metadata is not None
    assert collected[0].metadata.model_name == "whisper-1"


def test_raw_token_usage_emits_stt_metrics() -> None:
    session, collected = _transcription_metrics_session()
    session._handle_conversion_item_input_audio_transcription_completed(
        _completed_event_with_raw_usage(
            {
                "type": "tokens",
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12,
                "input_token_details": {"audio_tokens": 8},
            }
        )
    )

    assert len(collected) == 1
    assert collected[0].input_tokens == 10
    assert collected[0].output_tokens == 2
    assert collected[0].total_tokens == 12
    assert collected[0].input_audio_tokens == 8
    assert collected[0].streamed is True


@pytest.mark.parametrize("usage", [None, {"type": "unknown"}, {"type": "tokens"}])
def test_missing_or_invalid_transcription_usage_preserves_transcript(
    usage: dict[str, object] | None,
) -> None:
    session, collected = _transcription_metrics_session()
    transcripts: list[llm.InputTranscriptionCompleted] = []
    session.on("input_audio_transcription_completed", transcripts.append)
    session._handle_conversion_item_input_audio_transcription_completed(
        _completed_event_with_raw_usage(usage)
    )
    assert collected == []
    assert len(transcripts) == 1
    assert transcripts[0].transcript == "hello"
    assert transcripts[0].is_final is True


def test_transcription_metrics_use_session_model_after_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, collected = _transcription_metrics_session()
    updates: list[SessionUpdateEvent] = []
    monkeypatch.setattr(session, "send_event", updates.append)

    session.update_options(input_audio_transcription=AudioTranscription(model="gpt-4o-transcribe"))
    assert updates[0].session.audio.input.transcription.model == "gpt-4o-transcribe"
    assert session._realtime_model._opts.input_audio_transcription.model == "whisper-1"

    session._handle_conversion_item_input_audio_transcription_completed(
        _completed_event_with_raw_usage({"type": "duration", "seconds": 2.5})
    )

    assert collected[0].metadata is not None
    assert collected[0].metadata.model_name == "gpt-4o-transcribe"


def test_transcription_audio_tokens_reach_session_usage_and_report() -> None:
    realtime_session, _ = _transcription_metrics_session()
    agent_session = AgentSession()
    activity = AgentActivity.__new__(AgentActivity)
    activity._session = agent_session
    realtime_session.on("metrics_collected", activity._on_metrics_collected)

    realtime_session._handle_conversion_item_input_audio_transcription_completed(
        _completed_event_with_raw_usage(
            {
                "type": "tokens",
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12,
                "input_token_details": {"audio_tokens": 8, "text_tokens": 2},
            }
        )
    )

    report = SessionReport(
        job_id="job",
        room_id="room",
        room="test",
        options=agent_session.options,
        events=[],
        chat_history=llm.ChatContext(),
        model_usage=agent_session.usage.model_usage,
    )
    assert report.to_dict()["usage"] == [
        {
            "type": "stt_usage",
            "provider": "api.openai.com",
            "model": "whisper-1",
            "input_tokens": 10,
            "input_audio_tokens": 8,
            "output_tokens": 2,
        }
    ]


# --------------------------------------------------------------------------- #
# a reconnection replays the conversation the server held, tool calls included
# --------------------------------------------------------------------------- #


async def _start_function_call_server(
    arguments: str, *, drop_on_output: bool = False, refuse_first: bool = False
) -> tuple[Any, list[tuple[Any, list[dict]]]]:
    """A realtime server whose response calls `weather`, recording each connection's creates.

    With `drop_on_output`, the first connection closes on the function call output before it
    confirms it. With `refuse_first`, the first handshake gets a 503.
    """
    from aiohttp import WSMsgType, web
    from aiohttp.test_utils import TestServer

    connections: list[tuple[web.WebSocketResponse, list[dict]]] = []
    handshakes = 0

    async def realtime(request: web.Request) -> web.StreamResponse:
        nonlocal handshakes
        handshakes += 1
        if refuse_first and handshakes == 1:
            return web.Response(status=503)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        created: list[dict] = []
        connections.append((ws, created))
        await ws.send_json({"type": "session.created", "event_id": "ev_session", "session": {}})
        previous_item_id = None
        async for msg in ws:
            if msg.type is not WSMsgType.TEXT:
                continue
            event = msg.json()
            if event["type"] == "conversation.item.create":
                item = event["item"]
                created.append(item)
                if (
                    drop_on_output
                    and len(connections) == 1
                    and item["type"] == "function_call_output"
                ):
                    await ws.close()
                    break
                await ws.send_json(
                    {
                        "type": "conversation.item.added",
                        "event_id": f"ev_{item['id']}",
                        "previous_item_id": previous_item_id,
                        "item": item,
                    }
                )
                previous_item_id = item["id"]
            elif event["type"] == "response.create":
                # like the real API, the call is added with empty arguments and only
                # completed by response.output_item.done
                response = {
                    "id": "resp_1",
                    "object": "realtime.response",
                    "status": "in_progress",
                    "output": [],
                    "metadata": event["response"].get("metadata"),
                }
                call = {
                    "id": "item_call",
                    "object": "realtime.item",
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": "call_1",
                    "name": "weather",
                    "arguments": "",
                }
                done_call = {**call, "status": "completed", "arguments": arguments}
                for server_event in (
                    {"type": "response.created", "response": response},
                    {
                        "type": "response.output_item.added",
                        "response_id": "resp_1",
                        "output_index": 0,
                        "item": call,
                    },
                    {
                        "type": "conversation.item.added",
                        "previous_item_id": previous_item_id,
                        "item": call,
                    },
                    {
                        "type": "response.output_item.done",
                        "response_id": "resp_1",
                        "output_index": 0,
                        "item": done_call,
                    },
                    {
                        "type": "response.done",
                        "response": {**response, "status": "completed", "output": [done_call]},
                    },
                ):
                    await ws.send_json({"event_id": f"ev_{server_event['type']}", **server_event})
                previous_item_id = call["id"]
        return ws

    app = web.Application()
    app.router.add_get("/realtime", realtime)
    server = TestServer(app)
    await server.start_server()
    return server, connections


async def _call_weather(session: RealtimeSession, arguments: str) -> llm.ChatContext:
    """Run one response that calls `weather`, returning the context with its output added."""
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="what's the weather in Tokyo?", id="item_user")
    await asyncio.wait_for(session.update_chat_ctx(chat_ctx), 5)

    generation = await asyncio.wait_for(session.generate_reply(), 5)
    calls = [call async for call in generation.function_stream]
    assert [call.arguments for call in calls] == [arguments]

    chat_ctx = session.chat_ctx.copy()
    chat_ctx.items.append(
        llm.FunctionCallOutput(
            id="item_output", call_id="call_1", name="weather", output="sunny", is_error=False
        )
    )
    return chat_ctx


class _NoBackoff(APIConnectOptions):
    # the first retry otherwise always waits 0.1s, whatever retry_interval says
    def _interval_for_retry(self, num_retries: int) -> float:
        return self.retry_interval


def _server_model(server: Any, **kwargs: Any) -> RealtimeModel:
    return RealtimeModel(
        api_key="fake",
        base_url=str(server.make_url("")),
        modalities=["text"],
        conn_options=_NoBackoff(retry_interval=0.0),
        **kwargs,
    )


_REPLAYED_CALL = [
    ("message", None),
    ("function_call", "call_1"),
    ("function_call_output", "call_1"),
]


async def test_reconnect_replays_function_calls_with_their_outputs() -> None:
    # a tool still running across the reconnection sends its output for a call id the
    # new conversation must know, or the server rejects it with invalid_tool_call_id
    arguments = '{"city": "Tokyo"}'
    server, connections = await _start_function_call_server(arguments)
    model = _server_model(server)
    session = model.session()
    try:
        chat_ctx = await _call_weather(session, arguments)
        await asyncio.wait_for(session.update_chat_ctx(chat_ctx), 5)

        await connections[0][0].close()
        for _ in range(500):
            if len(connections) == 2 and len(connections[1][1]) == 3:
                break
            await asyncio.sleep(0.01)

        replayed = connections[1][1]
        assert [(item["type"], item.get("call_id")) for item in replayed] == _REPLAYED_CALL
        assert replayed[1]["arguments"] == arguments
    finally:
        await session.aclose()
        await model.aclose()
        await server.close()


async def test_reconnect_creates_an_item_the_lost_connection_never_confirmed() -> None:
    # the connection drops after the output is sent and before the server confirms it, so
    # the replay of the confirmed items does not carry it
    arguments = '{"city": "Tokyo"}'
    server, connections = await _start_function_call_server(arguments, drop_on_output=True)
    model = _server_model(server)
    session = model.session()
    try:
        chat_ctx = await _call_weather(session, arguments)
        await asyncio.wait_for(session.update_chat_ctx(chat_ctx), 10)

        assert len(connections) == 2
        recreated = connections[1][1]
        assert [(item["type"], item.get("call_id")) for item in recreated] == _REPLAYED_CALL
        assert session.chat_ctx.get_by_id("item_output") is not None
    finally:
        await session.aclose()
        await model.aclose()
        await server.close()


async def test_a_refused_first_handshake_retries_as_a_fresh_connection() -> None:
    # nothing reached the server, so the queued startup events are all it needs; replaying
    # as a reconnection would discard the reply requested during startup
    server, connections = await _start_function_call_server("{}", refuse_first=True)
    model = _server_model(server)
    session = model.session()
    reconnected: list[Any] = []
    session.on("session_reconnected", reconnected.append)
    try:
        generation = await asyncio.wait_for(session.generate_reply(), 5)
        assert [call.name async for call in generation.function_stream] == ["weather"]
        assert len(connections) == 1
        assert reconnected == []
    finally:
        await session.aclose()
        await model.aclose()
        await server.close()


# --------------------------------------------------------------------------- #
# a failed or incomplete response ends its generation without an exception
# --------------------------------------------------------------------------- #

_FAILED = {"type": "failed", "error": {"type": "server_error", "code": None}}
_INCOMPLETE = {"type": "incomplete", "reason": "max_output_tokens"}


async def _start_failing_response_server(
    outcomes: list[tuple[str, dict]], *, delay: float = 0.0
) -> tuple[Any, list[Any]]:
    """A realtime server that ends each response with the next status of `outcomes`.

    With `delay`, it waits that long between response.created and response.done.
    """
    from aiohttp import WSMsgType, web
    from aiohttp.test_utils import TestServer

    connections: list[web.WebSocketResponse] = []

    async def realtime(request: web.Request) -> web.StreamResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        connections.append(ws)
        await ws.send_json({"type": "session.created", "event_id": "ev_session", "session": {}})
        async for msg in ws:
            if msg.type is not WSMsgType.TEXT:
                continue
            event = msg.json()
            if event["type"] != "response.create" or not outcomes:
                continue
            status, details = outcomes.pop(0)
            response = {
                "id": f"resp_{status}",
                "object": "realtime.response",
                "status": "in_progress",
                "output": [],
                "metadata": event["response"].get("metadata"),
            }
            await ws.send_json(
                {"type": "response.created", "event_id": "ev_created", "response": response}
            )
            await asyncio.sleep(delay)
            await ws.send_json(
                {
                    "type": "response.done",
                    "event_id": "ev_done",
                    "response": {**response, "status": status, "status_details": details},
                }
            )
        return ws

    app = web.Application()
    app.router.add_get("/realtime", realtime)
    server = TestServer(app)
    await server.start_server()
    return server, connections


@pytest.mark.no_concurrent  # swaps the loop's exception handler
async def test_a_failed_response_leaves_no_unretrieved_exception() -> None:
    loop = asyncio.get_running_loop()
    reports: list[dict[str, Any]] = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reports.append(context))
    server, _ = await _start_failing_response_server(
        [("failed", _FAILED), ("incomplete", _INCOMPLETE)]
    )
    model = _server_model(server)
    session = model.session()
    done: list[Any] = []
    session.on("metrics_collected", lambda metrics: metrics.request_id and done.append(metrics))
    try:
        for turn in (1, 2):
            await asyncio.wait_for(session.generate_reply(), 5)
            for _ in range(500):
                if len(done) == turn:
                    break
                await asyncio.sleep(0.01)
            assert len(done) == turn
    finally:
        await session.aclose()
        await model.aclose()
        await server.close()
        gc.collect()
        await asyncio.sleep(0)
        loop.set_exception_handler(previous_handler)

    assert [r for r in reports if "never retrieved" in r.get("message", "")] == []


async def test_a_response_failing_during_the_reconnect_wait_reconnects() -> None:
    # max_session_duration expires during the reply, so _run_ws waits for the generation
    # before it reconnects; the failed response must not end the session
    max_session_duration = 0.05
    server, connections = await _start_failing_response_server(
        [("failed", _FAILED)], delay=max_session_duration * 2
    )
    model = _server_model(server, max_session_duration=max_session_duration)
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    reconnected: list[Any] = []
    session.on("error", errors.append)
    session.on("session_reconnected", reconnected.append)
    try:
        await asyncio.wait_for(session.generate_reply(), 5)
        for _ in range(500):
            if reconnected or session._main_atask.done():
                break
            await asyncio.sleep(0.01)
        assert not session._main_atask.done()
        assert len(reconnected) == 1
        assert len(connections) == 2
        assert [error.recoverable for error in errors] == [True]
    finally:
        await session.aclose()
        await model.aclose()
        await server.close()


def _audio_session() -> tuple[RealtimeSession, list[Any]]:
    session = RealtimeSession.__new__(RealtimeSession)
    session._input_resampler = None
    session._bstream = utils.audio.AudioByteStream(24000, 1, samples_per_channel=2400)
    session._pushed_duration_s = 0
    sent: list[Any] = []
    session.send_event = sent.append  # type: ignore[method-assign,assignment]
    return session, sent


def _push(session: RealtimeSession, value: int, ms: int) -> None:
    for _ in range(ms // 10):
        session.push_audio(rtc.AudioFrame(array("h", [value] * 240).tobytes(), 24000, 1, 240))


def _appended(events: list[Any]) -> list[int]:
    data = b"".join(
        base64.b64decode(e.audio) for e in events if e.type == "input_audio_buffer.append"
    )
    return array("h", data).tolist()


def test_commit_sends_the_partial_frame_with_its_turn() -> None:
    session, sent = _audio_session()
    _push(session, 1, 250)
    session.commit_audio()

    commit = next(i for i, e in enumerate(sent) if e.type == "input_audio_buffer.commit")
    assert len(_appended(sent[:commit])) == 6000


def test_clear_drops_buffered_audio() -> None:
    session, sent = _audio_session()
    _push(session, 1, 250)
    session.clear_audio()
    cleared = len(sent)
    _push(session, 2, 200)

    assert set(_appended(sent[cleared:])) == {2}


# --------------------------------------------------------------------------- #
# item ids over the API's 32-char limit
# --------------------------------------------------------------------------- #

_LONG_UUID = "09b67175-054b-4b4a-8716-4b59389b8cae"
_LONG_PREFIXED = "item_6b1619a1-efb7-4790-80c2-acc780dfce50_3"


async def _start_item_id_limit_server() -> tuple[Any, list[tuple[Any, list[dict]]], list[dict]]:
    """A realtime server that, like OpenAI and Azure, rejects item ids over 32 chars and
    creates anchored to an item it does not hold. Returns the server, each connection's
    received client events, and the errors it sent."""
    from aiohttp import WSMsgType, web
    from aiohttp.test_utils import TestServer

    connections: list[tuple[web.WebSocketResponse, list[dict]]] = []
    errors: list[dict] = []

    async def realtime(request: web.Request) -> web.StreamResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        received: list[dict] = []
        connections.append((ws, received))
        await ws.send_json({"type": "session.created", "event_id": "ev_session", "session": {}})
        held: list[str] = []

        async def reject(event: dict, code: str) -> None:
            error = {"type": "invalid_request_error", "code": code, "message": code}
            errors.append(error)
            await ws.send_json(
                {
                    "type": "error",
                    "event_id": "ev_error",
                    "error": {**error, "event_id": event.get("event_id")},
                }
            )

        async for msg in ws:
            if msg.type is not WSMsgType.TEXT:
                continue
            event = msg.json()
            received.append(event)
            if event["type"] == "conversation.item.create":
                item, previous = event["item"], event.get("previous_item_id")
                if len(item.get("id", "")) > 32:
                    await reject(event, "string_above_max_length")
                elif previous not in (None, "root") and previous not in held:
                    await reject(event, "item_create_invalid_previous_item_id")
                else:
                    at = (
                        0
                        if previous == "root"
                        else held.index(previous) + 1
                        if previous
                        else len(held)
                    )
                    held.insert(at, item["id"])
                    await ws.send_json(
                        {
                            "type": "conversation.item.added",
                            "event_id": f"ev_{item['id']}",
                            "previous_item_id": held[at - 1] if at else None,
                            "item": item,
                        }
                    )
            elif event["type"] == "conversation.item.delete":
                if event["item_id"] not in held:
                    await reject(event, "item_delete_invalid_item_id")
                else:
                    held.remove(event["item_id"])
                    await ws.send_json(
                        {
                            "type": "conversation.item.deleted",
                            "event_id": "ev_deleted",
                            "item_id": event["item_id"],
                        }
                    )
        return ws

    app = web.Application()
    app.router.add_get("/realtime", realtime)
    server = TestServer(app)
    await server.start_server()
    return server, connections, errors


def _long_id_chat_ctx() -> llm.ChatContext:
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="first", id=_LONG_UUID)
    chat_ctx.add_message(role="assistant", content="second", id=_LONG_PREFIXED)
    chat_ctx.add_message(role="user", content="third", id="item_short")
    return chat_ctx


async def test_history_with_long_item_ids_reaches_the_conversation() -> None:
    # agents replay history under ids they chose; one over the limit was rejected along with
    # every item after it, and the update retried them all on every turn
    server, connections, errors = await _start_item_id_limit_server()
    model = _server_model(server)
    session = model.session()
    try:
        chat_ctx = _long_id_chat_ctx()
        await asyncio.wait_for(session.update_chat_ctx(chat_ctx), 5)
        received = connections[0][1]

        assert errors == []
        assert [item.id for item in session.chat_ctx.items] == [
            _LONG_UUID,
            _LONG_PREFIXED,
            "item_short",
        ]
        creates = [e for e in received if e["type"] == "conversation.item.create"]
        assert all(len(e["item"]["id"]) <= 32 for e in creates)
        assert creates[-1]["item"]["id"] == "item_short", "conforming ids go out as given"

        await asyncio.wait_for(session.update_chat_ctx(chat_ctx), 5)
        assert len([e for e in received if e["type"] == "conversation.item.create"]) == 3, (
            "an unchanged context must not be sent again"
        )

        chat_ctx.items = [item for item in chat_ctx.items if item.id != _LONG_UUID]
        await asyncio.wait_for(session.update_chat_ctx(chat_ctx), 5)
        assert errors == []
        assert [item.id for item in session.chat_ctx.items] == [_LONG_PREFIXED, "item_short"]
    finally:
        await session.aclose()
        await model.aclose()
        await server.close()


async def test_reconnect_replays_long_item_ids_within_the_limit() -> None:
    server, connections, errors = await _start_item_id_limit_server()
    model = _server_model(server)
    session = model.session()
    try:
        chat_ctx = _long_id_chat_ctx()
        await asyncio.wait_for(session.update_chat_ctx(chat_ctx), 5)

        await connections[0][0].close()
        for _ in range(500):
            if (
                len(connections) == 2
                and len(connections[1][1]) >= 4
                and len(session.chat_ctx.items) == 3
            ):
                break
            await asyncio.sleep(0.01)

        replayed = [e for e in connections[1][1] if e["type"] == "conversation.item.create"]
        assert len(replayed) == 3
        assert errors == []

        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="assistant", content="fourth", id=_LONG_UUID[::-1])
        await asyncio.wait_for(session.update_chat_ctx(chat_ctx), 5)
        assert errors == []
        assert [item.id for item in session.chat_ctx.items] == [
            _LONG_UUID,
            _LONG_PREFIXED,
            "item_short",
            _LONG_UUID[::-1],
        ]
    finally:
        await session.aclose()
        await model.aclose()
        await server.close()


def test_item_id_map_shortens_every_reference_to_a_long_id() -> None:
    from livekit.agents.llm._realtime.openai_utils import _ItemIdMap

    ids = _ItemIdMap()
    create = {
        "type": "conversation.item.create",
        "previous_item_id": _LONG_UUID,
        "item": {"id": _LONG_PREFIXED, "type": "message"},
    }
    truncate = {"type": "conversation.item.truncate", "item_id": _LONG_UUID, "audio_end_ms": 10}
    reference = {
        "type": "response.create",
        "response": {"input": [{"type": "item_reference", "id": _LONG_UUID}]},
    }
    for event in (create, truncate, reference):
        ids.shorten(event)

    short_uuid = create["previous_item_id"]
    assert len(short_uuid) == 32 and len(create["item"]["id"]) == 32
    assert truncate["item_id"] == short_uuid
    assert reference["response"]["input"][0]["id"] == short_uuid

    truncated = {"type": "conversation.item.truncated", "item_id": short_uuid}
    ids.restore(truncated)
    assert truncated["item_id"] == _LONG_UUID

    server_item = {"type": "conversation.item.added", "previous_item_id": None, "item": {"id": "x"}}
    ids.restore(server_item)
    assert server_item == {
        "type": "conversation.item.added",
        "previous_item_id": None,
        "item": {"id": "x"},
    }


# --------------------------------------------------------------------------- #
# chat context sync and truncation, on a session with no connection
# --------------------------------------------------------------------------- #


def _offline_session() -> tuple[RealtimeSession, list[Any]]:
    session = RealtimeSession.__new__(RealtimeSession)
    session._realtime_model = SimpleNamespace(_provider_label="openai")  # type: ignore[assignment]
    session._update_chat_ctx_lock = asyncio.Lock()
    session._remote_chat_ctx = RemoteChatContext()
    session._item_delete_future = {}
    session._item_create_future = {}
    sent: list[Any] = []

    def send_event(event: Any) -> None:
        sent.append(event)
        item = getattr(event, "item", None)
        if item is not None and item.id in session._item_create_future:
            session._item_create_future[item.id].set_result(None)

    session.send_event = send_event  # type: ignore[method-assign,assignment]
    return session, sent


async def test_update_chat_ctx_does_not_send_new_empty_messages() -> None:
    session, sent = _offline_session()
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content=[], id="empty-message")

    await session.update_chat_ctx(chat_ctx)

    assert sent == []


async def test_update_chat_ctx_keeps_existing_remote_empty_messages() -> None:
    session, sent = _offline_session()
    remote_message = llm.ChatMessage(role="user", content=[], id="remote-empty-message")
    session._remote_chat_ctx.insert(None, remote_message)

    await session.update_chat_ctx(llm.ChatContext(items=[remote_message]))

    assert sent == []


@pytest.mark.parametrize(
    "audio_end_ms, event_type",
    [(0, ConversationItemDeleteEvent), (500, ConversationItemTruncateEvent)],
)
def test_truncate_deletes_an_item_until_its_audio_played(
    audio_end_ms: int, event_type: type
) -> None:
    # the API rejects a truncate at 0 ms, and the unplayed message must not stay in context
    session, sent = _offline_session()
    session.truncate(message_id="item_1", modalities=["audio", "text"], audio_end_ms=audio_end_ms)

    assert len(sent) == 1
    assert isinstance(sent[0], event_type)
    assert sent[0].item_id == "item_1"


def test_response_done_handles_string_status_details() -> None:
    session, _ = _offline_session()
    event = SimpleNamespace(
        response=SimpleNamespace(id="resp_1", status="incomplete", status_details="incomplete")
    )
    with patch.object(logger, "debug") as debug:
        session._handle_response_done_but_not_complete(event)  # type: ignore[arg-type]

    assert debug.call_args.args[3:5] == ("incomplete", None)


def test_long_call_id_is_shortened_consistently() -> None:
    # a foreign provider's call_id can exceed OpenAI's 32-char limit; the call and its output
    # must map to the same shortened id so they still pair, and a short id is left alone
    call_id = "function-call-0123456789abcdef0123456789ab"
    call = livekit_item_to_openai_item(
        llm.FunctionCall(id="item_1", call_id=call_id, name="get_weather", arguments="{}")
    )
    output = livekit_item_to_openai_item(
        llm.FunctionCallOutput(id="item_2", call_id=call_id, output="sunny", is_error=False)
    )
    short = livekit_item_to_openai_item(
        llm.FunctionCall(id="item_3", call_id="call_abc", name="get_weather", arguments="{}")
    )

    assert len(call.call_id) <= 32
    assert call.call_id == output.call_id
    assert short.call_id == "call_abc"


async def test_an_item_anchored_to_a_deleted_one_is_appended() -> None:
    # the server sometimes anchors a new item to one it has just confirmed deleting; dropping
    # the item leaves the mirror short of it, and the next update re-creates a duplicate
    session, sent = _offline_session()
    session.emit = lambda name, ev: None  # type: ignore[method-assign,assignment]
    session._remote_chat_ctx.insert(None, llm.ChatMessage(role="user", content=["hi"], id="item_1"))

    session._handle_conversion_item_added(
        ConversationItemAdded.construct(
            type="conversation.item.added",
            event_id="evt",
            previous_item_id="deleted_item",
            item={
                "id": "item_2",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hello"}],
                "status": "completed",
            },
        )
    )
    remote_ctx = session._remote_chat_ctx.to_chat_ctx()
    assert [item.id for item in remote_ctx.items] == ["item_1", "item_2"]

    await session.update_chat_ctx(remote_ctx)

    assert sent == []


# --------------------------------------------------------------------------- #
# overlapping responses: an interrupted response's last events arrive after the next one


def _response_session() -> tuple[RealtimeSession, list[llm.GenerationCreatedEvent], list[Any]]:
    """A session that handles server response events; returns its generations and metrics."""
    model = RealtimeModel(api_key="fake")
    session = RealtimeSession.__new__(RealtimeSession)
    llm.RealtimeSession.__init__(session, model)
    session._opts = replace(model._opts)
    session._capabilities = replace(model.capabilities)
    session._remote_chat_ctx = RemoteChatContext()
    session._current_generation = None
    session._current_response_id = None
    session._superseded_generations = {}
    session._discarded_event_ids = set()
    session._response_created_futures = {}
    session.send_event = lambda event: None  # type: ignore[method-assign,assignment]
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    metrics: list[Any] = []
    session.on("metrics_collected", metrics.append)
    return session, generations, metrics


# the handler and event type the session's receive loop uses for each server event;
# the transcript delta is passed on as the raw dict
_RESPONSE_EVENT_HANDLERS: dict[str, tuple[str, Any]] = {
    "response.created": ("_handle_response_created", ResponseCreatedEvent),
    "response.output_item.added": (
        "_handle_response_output_item_added",
        ResponseOutputItemAddedEvent,
    ),
    "response.content_part.added": (
        "_handle_response_content_part_added",
        ResponseContentPartAddedEvent,
    ),
    "response.output_audio.delta": ("_handle_response_audio_delta", ResponseAudioDeltaEvent),
    "response.output_audio_transcript.delta": ("_handle_response_audio_transcript_delta", None),
    "response.output_item.done": ("_handle_response_output_item_done", ResponseOutputItemDoneEvent),
    "response.done": ("_handle_response_done", ResponseDoneEvent),
}


def _receive(session: RealtimeSession, *events: dict[str, Any]) -> None:
    for event in events:
        handler, event_type = _RESPONSE_EVENT_HANDLERS[event["type"]]
        getattr(session, handler)(event if event_type is None else event_type.construct(**event))


def _created(response_id: str, client_event_id: str | None = None) -> dict[str, Any]:
    metadata = {"client_event_id": client_event_id} if client_event_id else None
    return {
        "type": "response.created",
        "response": {
            "id": response_id,
            "object": "realtime.response",
            "status": "in_progress",
            "output": [],
            "metadata": metadata,
        },
    }


def _message_added(response_id: str, item_id: str) -> dict[str, Any]:
    return {
        "type": "response.output_item.added",
        "response_id": response_id,
        "output_index": 0,
        "item": {
            "id": item_id,
            "object": "realtime.item",
            "type": "message",
            "role": "assistant",
            "status": "in_progress",
            "content": [],
        },
    }


def _audio_part(response_id: str, item_id: str) -> dict[str, Any]:
    return {
        "type": "response.content_part.added",
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
        "part": {"type": "audio"},
    }


def _audio(response_id: str, item_id: str) -> dict[str, Any]:
    return {
        "type": "response.output_audio.delta",
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
        "delta": base64.b64encode(b"\x00\x00" * 240).decode(),
    }


def _transcript(response_id: str, item_id: str, delta: str) -> dict[str, Any]:
    return {
        "type": "response.output_audio_transcript.delta",
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
        "delta": delta,
    }


def _message_done(response_id: str, item_id: str) -> dict[str, Any]:
    return {
        "type": "response.output_item.done",
        "response_id": response_id,
        "output_index": 0,
        "item": {
            "id": item_id,
            "object": "realtime.item",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [],
        },
    }


def _call_done(response_id: str, call_id: str, name: str) -> dict[str, Any]:
    return {
        "type": "response.output_item.done",
        "response_id": response_id,
        "output_index": 1,
        "item": {
            "id": f"item_{call_id}",
            "object": "realtime.item",
            "type": "function_call",
            "status": "completed",
            "call_id": call_id,
            "name": name,
            "arguments": "{}",
        },
    }


def _done(response_id: str, status: str, usage: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "type": "response.done",
        "response": {
            "id": response_id,
            "object": "realtime.response",
            "status": status,
            "output": [],
            "usage": usage,
        },
    }


async def _collect(stream: Any) -> list[Any]:
    return [item async for item in stream]


async def test_an_interrupted_response_does_not_drop_the_next_response() -> None:
    # the user talks over response A and the server starts response B while A's last audio
    # and its response.done are still on the way. Applied to B, they closed it: B's speech
    # and its function call were dropped, the tool never ran and the conversation stalled.
    session, generations, _ = _response_session()

    _receive(
        session,
        _created("resp_a"),
        _message_added("resp_a", "msg_a"),
        _audio_part("resp_a", "msg_a"),
        _audio("resp_a", "msg_a"),
        _created("resp_b"),
        _audio("resp_a", "msg_a"),
        _done("resp_a", "cancelled"),
        _message_added("resp_b", "msg_b"),
        _audio_part("resp_b", "msg_b"),
        _audio("resp_b", "msg_b"),
        _transcript("resp_b", "msg_b", "one moment"),
        _message_done("resp_b", "msg_b"),
        _call_done("resp_b", "call_b", "lookup"),
        _done("resp_b", "completed"),
    )

    first, second = generations
    assert [call.name for call in await _collect(second.function_stream)] == ["lookup"]
    (message,) = await _collect(second.message_stream)
    assert message.message_id == "msg_b"
    assert len(await _collect(message.audio_stream)) == 1
    assert await _collect(message.text_stream) == ["one moment"]

    # A was closed when B started, so its trailing audio went nowhere
    (interrupted,) = await _collect(first.message_stream)
    assert len(await _collect(interrupted.audio_stream)) == 1
    assert await _collect(first.function_stream) == []
    assert session._current_generation is None
    assert session._superseded_generations == {}


def test_a_superseded_response_still_reports_its_usage() -> None:
    session, _, metrics = _response_session()

    _receive(
        session,
        _created("resp_a"),
        _created("resp_b"),
        _done("resp_a", "cancelled", {"input_tokens": 10, "output_tokens": 7, "total_tokens": 17}),
        _done("resp_b", "completed", {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15}),
    )

    assert [(m.request_id, m.cancelled, m.output_tokens) for m in metrics] == [
        ("resp_a", True, 7),
        ("resp_b", False, 3),
    ]


async def test_a_late_discarded_response_leaves_the_streaming_one_alone() -> None:
    # a generate_reply that timed out is created after another response started streaming;
    # it is cancelled, and it must not take the streaming response's place
    session, generations, _ = _response_session()
    session._discarded_event_ids.add("reply_timed_out")
    sent: list[Any] = []
    session.send_event = sent.append  # type: ignore[method-assign,assignment]

    _receive(
        session,
        _created("resp_b"),
        _created("resp_late", client_event_id="reply_timed_out"),
        _message_added("resp_late", "msg_late"),
        _done("resp_late", "cancelled"),
        _call_done("resp_b", "call_b", "lookup"),
        _done("resp_b", "completed"),
    )

    assert [(event.type, event.response_id) for event in sent] == [("response.cancel", "resp_late")]
    (generation,) = generations
    assert [call.name for call in await _collect(generation.function_stream)] == ["lookup"]
    assert await _collect(generation.message_stream) == []


async def test_events_without_a_response_id_reach_the_current_response() -> None:
    # providers that leave response_id out keep the single-response behavior
    session, generations, _ = _response_session()
    events = [
        _message_added("resp_a", "msg_a"),
        _audio("resp_a", "msg_a"),
        _message_done("resp_a", "msg_a"),
        _call_done("resp_a", "call_a", "lookup"),
    ]
    for event in events:
        del event["response_id"]

    _receive(session, _created("resp_a"), *events, _done("resp_a", "completed"))

    (generation,) = generations
    assert [call.name for call in await _collect(generation.function_stream)] == ["lookup"]
    (message,) = await _collect(generation.message_stream)
    assert len(await _collect(message.audio_stream)) == 1


async def _start_interrupted_response_server() -> Any:
    """A realtime server that answers response.create with response A, then starts
    response B (as server VAD does when the user talks over A) before A's last text delta
    and its response.done arrive; B calls `lookup`."""
    from aiohttp import WSMsgType, web
    from aiohttp.test_utils import TestServer

    def text_delta(delta: str) -> dict[str, Any]:
        return {
            "type": "response.output_text.delta",
            "response_id": "resp_a",
            "item_id": "msg_a",
            "output_index": 0,
            "content_index": 0,
            "delta": delta,
        }

    async def realtime(request: web.Request) -> web.StreamResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"type": "session.created", "event_id": "ev_session", "session": {}})
        async for msg in ws:
            if msg.type is not WSMsgType.TEXT:
                continue
            event = msg.json()
            if event["type"] != "response.create":
                continue
            for server_event in (
                _created("resp_a", event["response"]["metadata"]["client_event_id"]),
                _message_added("resp_a", "msg_a"),
                text_delta("Thanks for"),
                _created("resp_b"),
                text_delta(" waiting"),
                _done("resp_a", "cancelled"),
                _call_done("resp_b", "call_b", "lookup"),
                _done("resp_b", "completed"),
            ):
                await ws.send_json({"event_id": f"ev_{server_event['type']}", **server_event})
        return ws

    app = web.Application()
    app.router.add_get("/realtime", realtime)
    server = TestServer(app)
    await server.start_server()
    return server


async def test_the_next_responses_function_call_survives_an_interrupted_response(
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = await _start_interrupted_response_server()
    model = _server_model(server)
    session = model.session()
    created: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", created.append)
    try:
        with caplog.at_level(logging.ERROR, logger="livekit.agents"):
            first = await asyncio.wait_for(session.generate_reply(), 5)
            (message,) = await asyncio.wait_for(_collect(first.message_stream), 5)
            assert await _collect(message.text_stream) == ["Thanks for"]

            for _ in range(500):
                if len(created) == 2:
                    break
                await asyncio.sleep(0.01)
            second = created[1]
            assert not second.user_initiated
            calls = await asyncio.wait_for(_collect(second.function_stream), 5)
            assert [(call.call_id, call.name) for call in calls] == [("call_b", "lookup")]

        assert "failed to handle event" not in caplog.text
    finally:
        await session.aclose()
        await model.aclose()
        await server.close()


def test_a_superseded_response_does_not_record_unplayed_speech() -> None:
    # the transcript of an interrupted response runs ahead of its playout. Recorded in the
    # remote history when its response.done arrives after the next response started, a
    # reconnection would replay speech the user never heard
    session, _, _ = _response_session()
    for item_id in ("msg_a", "msg_b"):
        session._remote_chat_ctx.insert(
            None, llm.ChatMessage(role="assistant", content=[], id=item_id)
        )

    _receive(
        session,
        _created("resp_a"),
        _message_added("resp_a", "msg_a"),
        _transcript("resp_a", "msg_a", "Your booking is"),
        _transcript("resp_a", "msg_a", " Monday at nine"),
        _created("resp_b"),
        _done("resp_a", "cancelled"),
        _message_added("resp_b", "msg_b"),
        _transcript("resp_b", "msg_b", "Sure, one moment."),
        _done("resp_b", "completed"),
    )

    contents = {
        item.id: item.content
        for item in session._remote_chat_ctx.to_chat_ctx().items
        if item.type == "message"
    }
    assert contents == {"msg_a": [], "msg_b": ["Sure, one moment."]}


@pytest.mark.no_concurrent  # patches asyncio.sleep
async def test_a_scheduled_reconnect_waits_for_a_response_created_while_it_waits() -> None:
    # max_session_duration expires while response A streams, so the connection is recycled
    # once A ends. The user interrupts A and the server starts B, which closes A: the
    # recycle must wait for B as well, or B's function call is cut with the old connection
    from aiohttp import WSMsgType, web
    from aiohttp.test_utils import TestServer

    # the session's recycle timer sleeps max_session_duration; that one sleep ends when
    # the test says so, every other sleep is real
    max_session_duration = 3600.25
    expire = asyncio.Event()
    real_sleep = asyncio.sleep

    async def sleep(delay: float, result: Any = None) -> Any:
        if delay == max_session_duration:
            await expire.wait()
            return result
        return await real_sleep(delay, result)

    go, finish = asyncio.Event(), asyncio.Event()
    connections: list[web.WebSocketResponse] = []
    log: list[str] = []

    async def send(ws: web.WebSocketResponse, *events: dict[str, Any]) -> None:
        for event in events:
            await ws.send_json({"event_id": f"ev_{event['type']}", **event})

    async def realtime(request: web.Request) -> web.StreamResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        connections.append(ws)
        await ws.send_json({"type": "session.created", "event_id": "ev_session", "session": {}})
        async for msg in ws:
            if msg.type is not WSMsgType.TEXT or msg.json()["type"] != "response.create":
                continue
            client_event_id = msg.json()["response"]["metadata"]["client_event_id"]
            await send(ws, _created("resp_a", client_event_id), _message_added("resp_a", "msg_a"))
            await go.wait()
            await send(ws, _created("resp_b"))
            await asyncio.sleep(0.02)  # B's call follows a moment after B starts
            await send(ws, _done("resp_a", "cancelled"), _call_done("resp_b", "call_b", "lookup"))
            await finish.wait()
            log.append("resp_b done")
            await send(ws, _done("resp_b", "completed"))
        log.append(f"connection {len(connections)} closed")
        return ws

    app = web.Application()
    app.router.add_get("/realtime", realtime)
    server = TestServer(app)
    await server.start_server()
    model = _server_model(server, max_session_duration=max_session_duration)
    with patch("asyncio.sleep", sleep):
        session = model.session()
        created: list[llm.GenerationCreatedEvent] = []
        session.on("generation_created", created.append)
        await asyncio.wait_for(session.generate_reply(), 5)
    try:
        expire.set()  # the recycle timer expires while A streams
        await real_sleep(0)
        go.set()
        for _ in range(500):
            if len(created) == 2:
                break
            await asyncio.sleep(0.01)

        call = await asyncio.wait_for(created[1].function_stream.recv(), 5)
        assert (call.call_id, call.name) == ("call_b", "lookup")

        session._opts.max_session_duration = None  # keep the next connection open
        finish.set()
        for _ in range(500):
            if len(connections) == 2:
                break
            await asyncio.sleep(0.01)
        assert log == ["resp_b done", "connection 1 closed"]
    finally:
        await session.aclose()
        await model.aclose()
        await server.close()


@pytest.mark.no_concurrent  # patches asyncio.sleep
@pytest.mark.parametrize("interrupted", [False, True], ids=["first_reply", "next_reply"])
async def test_a_scheduled_reconnect_reconnects_when_the_socket_closes_while_it_waits(
    interrupted: bool,
) -> None:
    # max_session_duration expires while a response streams, so the recycle waits for it.
    # The server closes the socket before that response (or the one that interrupted it)
    # is done: the session must reconnect, not wait for a response.done that never comes
    from aiohttp import WSMsgType, web
    from aiohttp.test_utils import TestServer

    max_session_duration = 3600.25
    expire = asyncio.Event()
    real_sleep = asyncio.sleep

    async def sleep(delay: float, result: Any = None) -> Any:
        if delay == max_session_duration:
            await expire.wait()
            return result
        return await real_sleep(delay, result)

    go = asyncio.Event()
    connections: list[web.WebSocketResponse] = []

    async def realtime(request: web.Request) -> web.StreamResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        connections.append(ws)
        await ws.send_json({"type": "session.created", "event_id": "ev_session", "session": {}})
        async for msg in ws:
            if len(connections) > 1:
                continue  # the replacement connection stays open
            if msg.type is not WSMsgType.TEXT or msg.json()["type"] != "response.create":
                continue
            client_event_id = msg.json()["response"]["metadata"]["client_event_id"]
            for event in (_created("resp_a", client_event_id), _message_added("resp_a", "msg_a")):
                await ws.send_json({"event_id": f"ev_{event['type']}", **event})
            await go.wait()
            if interrupted:
                await ws.send_json({"event_id": "ev_created_b", **_created("resp_b")})
            await ws.close()  # no response.done for the response in progress
        return ws

    app = web.Application()
    app.router.add_get("/realtime", realtime)
    server = TestServer(app)
    await server.start_server()
    model = _server_model(server, max_session_duration=max_session_duration)
    with patch("asyncio.sleep", sleep):
        session = model.session()
        created: list[llm.GenerationCreatedEvent] = []
        session.on("generation_created", created.append)
        await asyncio.wait_for(session.generate_reply(), 5)
    try:
        session._opts.max_session_duration = None  # keep the next connection open
        expire.set()  # the recycle timer expires while A streams
        await real_sleep(0.01)
        go.set()
        for _ in range(200):
            if len(connections) == 2:
                break
            await asyncio.sleep(0.01)
        assert len(connections) == 2

        # the response cut by the closed socket is ended, not left open
        assert len(created) == (2 if interrupted else 1)

        async def drain() -> None:
            async for _ in created[-1].function_stream:
                pass

        await asyncio.wait_for(drain(), 5)
    finally:
        await session.aclose()
        await model.aclose()
        await server.close()
