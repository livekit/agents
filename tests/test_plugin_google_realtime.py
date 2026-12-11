from __future__ import annotations

import asyncio
import gc
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from google.auth.credentials import AnonymousCredentials
from google.genai import types

from livekit.agents import APIConnectOptions, llm, utils
from livekit.agents.metrics import RealtimeModelMetrics
from livekit.plugins.google.realtime.api_proto import ClientEvents
from livekit.plugins.google.realtime.realtime_api import (
    RealtimeModel,
    RealtimeSession,
    _needs_reply_placeholder,
)
from livekit.plugins.google.utils import create_function_response

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


@pytest.mark.parametrize(
    ("model", "vertexai", "warns"),
    [
        ("gemini-3.8-live", False, False),
        ("gemini-3.8-live", True, False),
        ("gemini-3.8-live-extended-thinking", False, False),
        ("gemini-3.1-flash-live-preview", False, False),
        ("gemini-4-live", False, False),
        ("gemini-2.5-flash-native-audio-preview-12-2025", False, False),
        ("gemini-live-2.5-flash-native-audio", True, False),
        ("publishers/google/models/gemini-3.8-live", True, False),
        ("future-live-model", False, False),
        ("future-live-model", True, False),
        ("gemini-3.8-live-extended-thinking", True, True),
        ("gemini-3.1-flash-live-preview", True, True),
        ("gemini-4-live", True, True),
        ("gemini-2.5-flash-native-audio-preview-12-2025", True, True),
        ("gemini-live-2.5-flash-native-audio", False, True),
    ],
)
def test_model_api_mismatch_warns(
    model: str, vertexai: bool, warns: bool, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        realtime_model = RealtimeModel(
            model=model,
            vertexai=vertexai,
            api_key="fake-key",
            project="test-project",
            location="eu",
        )
    assert realtime_model.provider == ("Vertex AI" if vertexai else "Gemini")
    records = [r for r in caplog.records if r.name == "livekit.plugins.google"]
    if warns:
        [record] = records
        assert record.model == model
        assert (
            "Vertex AI" in record.getMessage() if vertexai else "Gemini API" in record.getMessage()
        )
    else:
        assert not caplog.records


@pytest.mark.parametrize("vertexai", [False, True])
def test_shared_model_api_from_environment(monkeypatch: pytest.MonkeyPatch, vertexai: bool) -> None:
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", str(vertexai))
    model = RealtimeModel(
        model="gemini-3.8-live", api_key="fake-key", project="test-project", location="eu"
    )
    assert model.provider == ("Vertex AI" if vertexai else "Gemini")


@pytest.mark.parametrize("model", ["gemini-3.8-live", "models/gemini-3.8-live"])
def test_gemini_3_8_live_rejects_thinking_level(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    with pytest.raises(ValueError, match="does not support thinking_level on the Gemini API"):
        RealtimeModel(
            model=model,
            vertexai=False,
            api_key="fake-key",
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        )


@pytest.mark.parametrize(
    ("model", "vertexai"),
    [
        ("gemini-3.8-live", True),
        ("publishers/google/models/gemini-3.8-live", True),
        ("gemini-3.8-live-extended-thinking", False),
        ("models/gemini-3.8-live-extended-thinking", False),
        ("gemini-3.1-flash-live-preview", False),
    ],
)
async def test_thinking_level_reaches_connect_config(
    monkeypatch: pytest.MonkeyPatch, model: str, vertexai: bool
) -> None:
    thinking_config = types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
    async with _make_session(
        monkeypatch,
        model=model,
        vertexai=vertexai,
        project="test-project",
        location="eu",
        credentials=AnonymousCredentials() if vertexai else None,
        thinking_config=thinking_config,
    ) as session:
        config = session._build_connect_config()
        assert config.generation_config is not None
        assert config.generation_config.thinking_config == thinking_config


@pytest.mark.parametrize(
    ("options", "env_version", "expected"),
    [
        # nothing given: v1beta, not google-genai's v1
        ({}, None, "v1beta"),
        ({"http_options": types.HttpOptions(timeout=5000)}, None, "v1beta"),
        # a version the caller gives wins
        ({"api_version": "v1alpha"}, None, "v1alpha"),
        ({"http_options": types.HttpOptions(api_version="v1alpha")}, None, "v1alpha"),
        ({"http_options": types.HttpOptions(api_version="v1beta")}, "v1alpha", "v1beta"),
        # so does GOOGLE_GENAI_API_VERSION, which google-genai parses ("beta" is an alias)
        ({}, "v1alpha", "v1alpha"),
        ({}, "beta", "v1beta"),
        # a blank version is no version, not an override of the environment
        ({"http_options": types.HttpOptions(api_version="")}, "v1alpha", "v1alpha"),
        ({"http_options": types.HttpOptions(api_version="")}, None, "v1beta"),
        # affective dialog keeps its v1alpha
        ({"enable_affective_dialog": True}, None, "v1alpha"),
        # Vertex AI keeps its own default
        (
            {
                "vertexai": True,
                "project": "test-project",
                "location": "us-central1",
                "credentials": AnonymousCredentials(),
            },
            None,
            "v1beta1",
        ),
    ],
)
async def test_the_client_uses_a_version_that_serves_live_models(
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, Any],
    env_version: str | None,
    expected: str,
) -> None:
    """google-genai defaults the Gemini API to v1, where the Live models 404."""
    if env_version is None:
        monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)
    else:
        monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", env_version)
    caller_http_options = options.get("http_options")
    async with _make_session(monkeypatch, model="gemini-4-live", **options) as session:
        # the version the SDK settled on, after reading the environment
        assert session._client._api_client._http_options.api_version == expected
        if caller_http_options is not None:
            # the caller's options are copied, not changed
            assert caller_http_options.headers is None


def test_gemini_3_8_live_allows_empty_thinking_config() -> None:
    RealtimeModel(
        model="gemini-3.8-live",
        vertexai=False,
        api_key="fake-key",
        thinking_config=types.ThinkingConfig(),
    )


def test_gemini_3_8_live_thinking_with_vertex_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    model = RealtimeModel(
        model="gemini-3.8-live",
        project="test-project",
        location="eu",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    )
    assert model.provider == "Vertex AI"


@pytest.fixture(autouse=True, scope="module")
def _quiet_genai_finalizers() -> Iterator[None]:
    """Keep ``AsyncClient.__del__`` from scheduling a second ``aclose()`` on a later test's loop.

    Every session here is closed explicitly; the finalizer would still queue a task on whatever
    loop runs when the collector reaches the client, which then shows up as a leaked task.
    """
    from google.genai.client import AsyncClient

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(AsyncClient, "__del__", lambda self: None)
        yield
        # collect while the finalizer is still silenced
        gc.collect()


# 10ms of silence at the output sample rate (24kHz mono, 16-bit)
_PCM_FRAME = b"\x00\x01" * 240


@asynccontextmanager
async def _make_session(
    monkeypatch: pytest.MonkeyPatch, **options: Any
) -> AsyncIterator[RealtimeSession]:
    """A session whose connect loop is stopped before it reaches the network."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    session = RealtimeModel(**options).session()
    session._msg_ch.close()
    await utils.aio.cancel_and_wait(session._main_atask)
    try:
        yield session
    finally:
        await session.aclose()


def _audio_content(**kwargs: object) -> types.LiveServerContent:
    return types.LiveServerContent(
        model_turn=types.Content(
            parts=[types.Part(inline_data=types.Blob(data=_PCM_FRAME, mime_type="audio/pcm"))]
        ),
        **kwargs,  # type: ignore[arg-type]
    )


async def _drain_generation(
    event: llm.GenerationCreatedEvent,
) -> tuple[str, int, list[str]]:
    text = ""
    audio_frames = 0
    async for message in event.message_stream:
        async for chunk in message.text_stream:
            text += chunk
        async for _frame in message.audio_stream:
            audio_frames += 1

    function_calls = [call.name async for call in event.function_stream]
    return text, audio_frames, function_calls


@pytest.mark.parametrize("vertexai", [False, True])
@pytest.mark.parametrize("with_input_transcript", [False, True])
async def test_ttft_is_unavailable_without_a_response_start_event(
    monkeypatch: pytest.MonkeyPatch, vertexai: bool, with_input_transcript: bool
) -> None:
    async with _make_session(
        monkeypatch,
        model="gemini-3.8-live",
        vertexai=vertexai,
        project="test-project",
        location="us",
        credentials=AnonymousCredentials() if vertexai else None,
    ) as session:
        collected: list[RealtimeModelMetrics] = []
        session.on("metrics_collected", collected.append)
        session._start_new_generation()
        if with_input_transcript:
            session._handle_server_content(
                types.LiveServerContent(input_transcription=types.Transcription(text="Hello"))
            )
        session._handle_server_content(_audio_content())
        session._handle_usage_metadata(
            types.UsageMetadata(prompt_token_count=10, response_token_count=5, total_token_count=15)
        )

        assert len(collected) == 1
        assert collected[0].ttft == -1
        assert collected[0].input_tokens == 10
        assert collected[0].output_tokens == 5
        assert collected[0].duration >= 0


async def test_transcript_contains_only_output_transcription_with_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _make_session(monkeypatch) as session:
        generations: list[llm.GenerationCreatedEvent] = []
        session.on("generation_created", generations.append)
        session._start_new_generation()

        session._handle_server_content(
            types.LiveServerContent(
                model_turn=types.Content(parts=[types.Part(text="call:assetGenerator{context:")])
            )
        )
        session._handle_server_content(_audio_content())
        session._handle_server_content(
            types.LiveServerContent(output_transcription=types.Transcription(text="Tako je!"))
        )
        session._handle_server_content(types.LiveServerContent(generation_complete=True))
        session._handle_server_content(types.LiveServerContent(turn_complete=True))

        assert len(generations) == 1
        assert await _drain_generation(generations[0]) == ("Tako je!", 1, [])


async def test_tool_call_is_delivered_without_written_call_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _make_session(monkeypatch) as session:
        generations: list[llm.GenerationCreatedEvent] = []
        session.on("generation_created", generations.append)
        session._start_new_generation()

        session._handle_server_content(
            types.LiveServerContent(
                model_turn=types.Content(parts=[types.Part(text="call:getWeather{location:")])
            )
        )
        session._handle_tool_calls(
            types.LiveServerToolCall(
                function_calls=[
                    types.FunctionCall(id="fc-1", name="getWeather", args={"location": "Seattle"})
                ]
            )
        )

        assert len(generations) == 1
        assert await _drain_generation(generations[0]) == ("", 0, ["getWeather"])


@pytest.mark.parametrize(
    "options",
    [{"modalities": [types.Modality.TEXT]}, {"output_audio_transcription": None}],
    ids=["text-modality", "no-output-transcription"],
)
async def test_transcript_keeps_model_text_without_audio_transcription(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]
) -> None:
    async with _make_session(monkeypatch, **options) as session:
        generations: list[llm.GenerationCreatedEvent] = []
        session.on("generation_created", generations.append)
        session._start_new_generation()

        session._handle_server_content(
            types.LiveServerContent(
                model_turn=types.Content(parts=[types.Part(text="Hello there.")]),
                turn_complete=True,
            )
        )

        assert len(generations) == 1
        assert await _drain_generation(generations[0]) == ("Hello there.", 0, [])


async def test_output_streams_close_on_generation_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Output streams close on generation_complete; the generation waits for turn_complete.

    Gemini delays turn_complete until it estimates playback has finished.
    """
    async with _make_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None

        session._handle_server_content(
            _audio_content(
                output_transcription=types.Transcription(text="hello"),
                generation_complete=True,
            )
        )

        # audio and text were consumed and both segments ended immediately
        assert bytes(gen.audio_ch.recv_nowait().data) == _PCM_FRAME
        assert gen.output_text == "hello"
        assert gen.audio_ch.closed
        assert gen.text_ch.closed
        # but the generation is still open for trailing input transcription until turn_complete
        assert not gen._done
        assert not gen.message_ch.closed

        session._handle_server_content(types.LiveServerContent(turn_complete=True))

        assert gen._done
        assert gen.message_ch.closed


async def test_late_content_after_generation_complete_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Stray audio/text after generation_complete is dropped (not pushed to a closed stream)."""
    async with _make_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None

        session._handle_server_content(_audio_content(generation_complete=True))
        assert gen.audio_ch.closed and gen.text_ch.closed

        with caplog.at_level(logging.WARNING):
            # must not raise ChanClosed, must not append to the transcript, and must warn
            session._handle_server_content(
                _audio_content(output_transcription=types.Transcription(text="late"))
            )

        assert gen.audio_ch.closed and gen.text_ch.closed
        assert gen.output_text == ""
        assert not gen._done
        assert any("after generation completed" in r.message for r in caplog.records)


async def test_input_transcription_uses_generation_timestamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interim and final transcripts stay on the timeline before the reply they prompted."""
    async with _make_session(monkeypatch) as session:
        transcripts: list[llm.InputTranscriptionCompleted] = []
        session.on("input_audio_transcription_completed", transcripts.append)
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        gen._created_timestamp = 1234.5

        session._handle_server_content(
            types.LiveServerContent(input_transcription=types.Transcription(text="hello"))
        )
        session._handle_server_content(types.LiveServerContent(turn_complete=True))

        assert [(event.is_final, event.turn_started_at) for event in transcripts] == [
            (False, 1234.5),
            (True, 1234.5),
        ]


async def test_session_close_releases_the_genai_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """aclose() releases the genai http clients instead of leaving them to the finalizer."""
    closed = False

    async with _make_session(monkeypatch) as session:
        real_aclose = session._client.aio.aclose

        async def _spy() -> None:
            nonlocal closed
            closed = True
            await real_aclose()

        monkeypatch.setattr(session._client.aio, "aclose", _spy)

    assert closed


def _tool_call(call_id: str | None = "fc_1", name: str = "lookup") -> types.LiveServerToolCall:
    return types.LiveServerToolCall(
        function_calls=[types.FunctionCall(id=call_id, name=name, args={})]
    )


def _tool_output(
    call_id: str = "fc_1", name: str = "lookup", *, reply_required: bool = True
) -> llm.FunctionCallOutput:
    return llm.FunctionCallOutput(
        call_id=call_id,
        name=name,
        output="42",
        is_error=False,
        reply_required=reply_required,
    )


@asynccontextmanager
async def _make_connected_session(
    monkeypatch: pytest.MonkeyPatch, *, non_blocking_tools: bool = False, **options: Any
) -> AsyncIterator[RealtimeSession]:
    """A session that believes it is connected; client events queue in `_msg_ch`."""
    async with _make_session(monkeypatch, **options) as session:
        if non_blocking_tools:
            session._opts.tool_behavior = types.Behavior.NON_BLOCKING
        session._msg_ch = utils.aio.Chan[ClientEvents]()
        session._active_session = object()  # type: ignore[assignment]
        try:
            yield session
        finally:
            # the placeholder has no close(), drop it before aclose() reaches for one
            session._active_session = None


async def _drain_sent(session: RealtimeSession) -> list[object]:
    sent: list[object] = []
    while not session._msg_ch.empty():
        sent.append(session._msg_ch.recv_nowait())
    return sent


@pytest.mark.parametrize(
    "reply_required, scheduling",
    [(False, types.FunctionResponseScheduling.SILENT), (True, None)],
)
async def test_tool_response_scheduling_follows_the_output(
    monkeypatch: pytest.MonkeyPatch,
    reply_required: bool,
    scheduling: types.FunctionResponseScheduling | None,
) -> None:
    """A result owed by an interrupted turn goes out SILENT; a normal one keeps the default."""
    async with _make_connected_session(monkeypatch, non_blocking_tools=True) as session:
        session._start_new_generation()
        session._handle_tool_calls(_tool_call())
        await _drain_sent(session)

        chat_ctx = session.chat_ctx.copy()
        chat_ctx.items.append(_tool_output(reply_required=reply_required))
        await session.update_chat_ctx(chat_ctx)

        sent = await _drain_sent(session)
        responses = [m for m in sent if isinstance(m, types.LiveClientToolResponse)]
        assert len(responses) == 1, f"expected the tool response to be sent, got {sent}"
        assert responses[0].function_responses is not None
        assert responses[0].function_responses[0].id == "fc_1"
        assert responses[0].function_responses[0].scheduling == scheduling


async def test_blocking_tools_send_the_response_and_warn_it_cannot_be_silent(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """BLOCKING calls ignore scheduling, so each response is sent anyway and reported."""
    async with _make_connected_session(monkeypatch) as session:
        session._start_new_generation()
        session._handle_tool_calls(
            types.LiveServerToolCall(
                function_calls=[
                    types.FunctionCall(id="fc_1", name="lookup", args={}),
                    types.FunctionCall(id="fc_2", name="search", args={}),
                ]
            )
        )
        await _drain_sent(session)

        with caplog.at_level(logging.WARNING):
            for call_id, name in (("fc_1", "lookup"), ("fc_2", "search")):
                chat_ctx = session.chat_ctx.copy()
                chat_ctx.items.append(_tool_output(call_id, name, reply_required=False))
                await session.update_chat_ctx(chat_ctx)

        responses = [
            m for m in await _drain_sent(session) if isinstance(m, types.LiveClientToolResponse)
        ]
        assert len(responses) == 2
        assert all(r.function_responses[0].scheduling is None for r in responses)  # type: ignore[index]

        warnings = [r for r in caplog.records if "wants no reply" in r.message]
        assert len(warnings) == 2, "every update reports what it could not keep quiet"
        assert [r.functions for r in warnings] == [["lookup"], ["search"]]  # type: ignore[attr-defined]
        assert [r.__dict__["hint"] for r in warnings] == ["pass tool_behavior=NON_BLOCKING"] * 2


@pytest.mark.parametrize(
    "thinking_level, reply_required, scheduling",
    [
        (None, False, types.FunctionResponseScheduling.SILENT),
        (types.ThinkingLevel.MINIMAL, False, types.FunctionResponseScheduling.SILENT),
        (types.ThinkingLevel.MINIMAL, True, types.FunctionResponseScheduling.WHEN_IDLE),
        (types.ThinkingLevel.LOW, False, None),
        (types.ThinkingLevel.MEDIUM, False, None),
        (types.ThinkingLevel.HIGH, False, None),
        (types.ThinkingLevel.HIGH, True, None),
    ],
)
async def test_gemini_4_live_background_reasoning_sends_no_scheduling(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    thinking_level: types.ThinkingLevel | None,
    reply_required: bool,
    scheduling: types.FunctionResponseScheduling | None,
) -> None:
    """Above MINIMAL thinking, gemini-4-live closes with 1007 on any `scheduling` value."""
    async with _make_connected_session(
        monkeypatch,
        model="gemini-4-live",
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
        tool_response_scheduling=types.FunctionResponseScheduling.WHEN_IDLE,
    ) as session:
        session._start_new_generation()
        session._handle_tool_calls(_tool_call())
        await _drain_sent(session)

        chat_ctx = session.chat_ctx.copy()
        chat_ctx.items.append(_tool_output(reply_required=reply_required))
        await session.update_chat_ctx(chat_ctx)

        responses = [
            m for m in await _drain_sent(session) if isinstance(m, types.LiveClientToolResponse)
        ]
        assert len(responses) == 1
        assert responses[0].function_responses is not None
        assert responses[0].function_responses[0].scheduling == scheduling

        warnings = [r for r in caplog.records if "wants no reply" in r.message]
        if scheduling is None and not reply_required:
            (warning,) = warnings
            assert warning.__dict__["hint"] == "lower thinking_level to MINIMAL"
        else:
            assert not warnings


async def test_gemini_4_live_background_reasoning_rejects_tool_calls_without_scheduling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The error sent back for a call made under tool_choice='none' carries no scheduling either."""
    async with _make_connected_session(
        monkeypatch,
        model="gemini-4-live",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        tool_response_scheduling=types.FunctionResponseScheduling.WHEN_IDLE,
    ) as session:
        session._reject_tool_calls(_tool_call().function_calls or [])

        responses = [
            m for m in await _drain_sent(session) if isinstance(m, types.LiveClientToolResponse)
        ]
        assert len(responses) == 1
        assert responses[0].function_responses is not None
        assert responses[0].function_responses[0].scheduling is None


@pytest.mark.parametrize(
    ("model", "vertexai", "thinking_level", "warns"),
    [
        ("gemini-4-live", False, types.ThinkingLevel.LOW, True),
        ("gemini-4-live", False, types.ThinkingLevel.MINIMAL, False),
        ("gemini-4-live", True, types.ThinkingLevel.LOW, False),
        ("gemini-3.8-live-extended-thinking", False, types.ThinkingLevel.LOW, False),
    ],
)
def test_scheduling_warns_when_background_reasoning_ignores_it(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    model: str,
    vertexai: bool,
    thinking_level: types.ThinkingLevel,
    warns: bool,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "fake-project")
    with caplog.at_level(logging.WARNING):
        RealtimeModel(
            model=model,
            vertexai=vertexai,
            credentials=AnonymousCredentials(),
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
            tool_response_scheduling=types.FunctionResponseScheduling.WHEN_IDLE,
        )

    assert any("rejects scheduling" in r.message for r in caplog.records) == warns


@pytest.mark.parametrize(
    ("thinking_level", "raises"),
    [(types.ThinkingLevel.LOW, True), (types.ThinkingLevel.MINIMAL, False), (None, False)],
)
def test_gemini_4_live_rejects_blocking_tools_above_minimal_thinking(
    monkeypatch: pytest.MonkeyPatch, thinking_level: types.ThinkingLevel | None, raises: bool
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    options: dict[str, Any] = {
        "model": "gemini-4-live",
        "thinking_config": types.ThinkingConfig(thinking_level=thinking_level),
        "tool_behavior": types.Behavior.BLOCKING,
    }

    if raises:
        with pytest.raises(ValueError, match="does not support tool_behavior=BLOCKING"):
            RealtimeModel(**options)
    else:
        RealtimeModel(**options)


async def test_gemini_4_live_ignores_blocking_update_above_minimal_thinking(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async with _make_session(
        monkeypatch,
        model="gemini-4-live",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    ) as session:
        with caplog.at_level(logging.WARNING):
            session._realtime_model.update_options(tool_behavior=types.Behavior.BLOCKING)
            session.update_options(tool_behavior=types.Behavior.BLOCKING)

        assert session._opts.tool_behavior == types.Behavior.NON_BLOCKING
        assert not session._session_should_close.is_set()
        warnings = [
            r for r in caplog.records if "tool_behavior=BLOCKING will be ignored" in r.message
        ]
        assert len(warnings) == 2


@pytest.mark.parametrize("vertexai", [False, True])
def test_function_response_scheduling_only_for_gemini_api(vertexai: bool) -> None:
    """Vertex AI rejects `scheduling`, so it is set only for the Gemini API."""
    res = create_function_response(
        _tool_output(),
        vertexai=vertexai,
        tool_response_scheduling=types.FunctionResponseScheduling.SILENT,
    )

    if vertexai:
        assert res.scheduling is None
    else:
        assert res.scheduling == types.FunctionResponseScheduling.SILENT


@pytest.mark.parametrize("vertexai", [False, True])
async def test_tool_response_carries_the_call_id(
    monkeypatch: pytest.MonkeyPatch, vertexai: bool
) -> None:
    """The response names the call it answers on both APIs."""
    async with _make_connected_session(monkeypatch) as session:
        session._opts.vertexai = vertexai
        session._opts.tool_behavior = types.Behavior.BLOCKING
        session._start_new_generation()
        session._handle_tool_calls(_tool_call())
        await _drain_sent(session)

        chat_ctx = session.chat_ctx.copy()
        chat_ctx.items.append(_tool_output())
        await session.update_chat_ctx(chat_ctx)

        responses = [
            m for m in await _drain_sent(session) if isinstance(m, types.LiveClientToolResponse)
        ]
        assert len(responses) == 1
        assert responses[0].function_responses is not None
        assert responses[0].function_responses[0].id == "fc_1"


@pytest.mark.parametrize("vertexai", [False, True])
async def test_tool_response_omits_a_locally_made_call_id(
    monkeypatch: pytest.MonkeyPatch, vertexai: bool
) -> None:
    """A call the server sent without an id is answered without one."""
    async with _make_connected_session(monkeypatch) as session:
        session._opts.vertexai = vertexai
        session._opts.tool_behavior = types.Behavior.BLOCKING
        session._start_new_generation()
        session._handle_tool_calls(_tool_call(call_id=None))
        await _drain_sent(session)
        assert len(session._synthetic_call_ids) == 1
        (call_id,) = session._synthetic_call_ids

        chat_ctx = session.chat_ctx.copy()
        chat_ctx.items.append(_tool_output(call_id=call_id))
        await session.update_chat_ctx(chat_ctx)

        responses = [
            m for m in await _drain_sent(session) if isinstance(m, types.LiveClientToolResponse)
        ]
        assert len(responses) == 1
        assert responses[0].function_responses is not None
        assert responses[0].function_responses[0].id is None

        # a resumption replays the response from the chat context; it still carries no id
        session._sync_chat_ctx(chat_ctx, known=llm.ChatContext.empty())
        replayed = [
            m for m in await _drain_sent(session) if isinstance(m, types.LiveClientToolResponse)
        ]
        assert len(replayed) == 1
        assert replayed[0].function_responses is not None
        assert replayed[0].function_responses[0].id is None


@pytest.mark.parametrize("vertexai", [False, True])
def test_scheduling_warns_only_on_vertex(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, vertexai: bool
) -> None:
    """Vertex AI drops an explicit scheduling, so it says so instead of ignoring it."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    with caplog.at_level(logging.WARNING):
        RealtimeModel(
            vertexai=vertexai,
            project="p",
            location="us-central1",
            tool_response_scheduling=types.FunctionResponseScheduling.SILENT,
        )

    warned = any("tool_response_scheduling is not supported" in r.message for r in caplog.records)
    assert warned is vertexai


class _FakeLiveSession:
    """Stands in for the genai live session and records what the plugin sends."""

    def __init__(self) -> None:
        self.session_id = "gemini-session-1"
        self.sent: list[tuple[str, object]] = []
        self._closed = asyncio.Event()

    async def send_client_content(self, *, turns: object, turn_complete: bool) -> None:
        self.sent.append(("content", turns))

    async def send_tool_response(self, *, function_responses: object) -> None:
        self.sent.append(("tool_response", function_responses))

    async def send_context_update(
        self, *, system_instruction: object = None, tools: object = None
    ) -> None:
        self.sent.append(("context_update", (system_instruction, tools)))

    async def send_realtime_input(self, **kwargs: object) -> None:
        pass

    async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
        await self._closed.wait()
        return
        yield  # pragma: no cover - makes this an async generator

    async def close(self) -> None:
        self._closed.set()


@asynccontextmanager
async def _connected_session(
    monkeypatch: pytest.MonkeyPatch,
    *,
    handle: str | None,
    known: llm.ChatContext | None = None,
    sent_after_handle: llm.ChatContext | None = None,
    pending: llm.ChatContext | None = None,
    caller_handle: bool = False,
) -> AsyncIterator[tuple[RealtimeSession, _FakeLiveSession]]:
    """Connect once onto a fake socket, resuming `handle` whose state is `known`."""
    from google.genai.live import AsyncLive

    fake = _FakeLiveSession()

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        yield fake

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    if caller_handle:
        session = RealtimeModel(
            session_resumption=types.SessionResumptionConfig(handle=handle)
        ).session()
    else:
        session = RealtimeModel().session()
        session._session_resumption_handle = handle
    if known is not None:
        session._resumption_chat_ctx = known
        session._chat_ctx = sent_after_handle if sent_after_handle is not None else known
    if pending is not None:
        await session.update_chat_ctx(pending)
    try:
        while session._active_session is None:
            await asyncio.sleep(0.01)
        # let the send task drain the queued events onto the fake socket
        await asyncio.sleep(0.05)
        yield session, fake
    finally:
        await session.aclose()


def _texts(sent: list[tuple[str, object]]) -> list[list[str]]:
    return [
        [p.text for c in turns for p in c.parts]  # type: ignore[attr-defined]
        for kind, turns in sent
        if kind == "content"
    ]


async def test_connect_exposes_and_logs_the_gemini_session_id(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="livekit.plugins.google"):
        async with _connected_session(monkeypatch, handle=None) as (session, _):
            assert session.session_id == "gemini-session-1"

    connected = [r for r in caplog.records if r.getMessage() == "connected to Gemini Realtime API"]
    assert [r.session_id for r in connected] == ["gemini-session-1"]


async def test_fresh_session_replays_chat_ctx(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = llm.ChatContext.empty()
    ctx.add_message(role="user", content="hello")
    ctx.add_message(role="assistant", content="hi")

    async with _connected_session(monkeypatch, handle=None, pending=ctx) as (session, fake):
        assert _texts(fake.sent) == [["hello", "hi"]]
        assert session._pending_chat_ctx is None


async def test_resumed_session_skips_chat_ctx_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """The server restored the conversation from the handle; replaying it would duplicate it."""
    ctx = llm.ChatContext.empty()
    ctx.add_message(role="user", content="hello")

    async with _connected_session(monkeypatch, handle="resume-1", known=ctx, pending=ctx) as (
        session,
        fake,
    ):
        assert fake.sent == []
        assert session._pending_chat_ctx is None
        assert [m.text_content for m in session.chat_ctx.messages()] == ["hello"]


async def test_resumed_session_sends_only_the_disconnected_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Items appended during the restart are new to the resumed session; the rest is not."""
    known = llm.ChatContext.empty()
    known.add_message(role="user", content="hello")
    updated = known.copy()
    updated.add_message(role="user", content="one more thing")

    async with _connected_session(monkeypatch, handle="resume-1", known=known, pending=updated) as (
        session,
        fake,
    ):
        assert _texts(fake.sent) == [["one more thing"]]
        assert [m.text_content for m in session.chat_ctx.messages()] == [
            "hello",
            "one more thing",
        ]


async def test_resumed_session_delivers_the_tool_result_from_the_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resumed session still holds the call open, so the result produced meanwhile answers it."""
    known = llm.ChatContext.empty()
    known.add_message(role="user", content="book it")
    known.items.append(llm.FunctionCall(call_id="call-1", name="book", arguments="{}"))
    updated = known.copy()
    updated.items.append(
        llm.FunctionCallOutput(call_id="call-1", name="book", output="done", is_error=False)
    )

    async with _connected_session(monkeypatch, handle="resume-1", known=known, pending=updated) as (
        _,
        fake,
    ):
        assert [kind for kind, _ in fake.sent] == ["tool_response"]
        responses = fake.sent[0][1]
        assert [r.id for r in responses] == ["call-1"]  # type: ignore[attr-defined]


async def test_resumed_session_resends_what_the_handle_missed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A message synced after the last handle is not in the server snapshot; resend it."""
    known = llm.ChatContext.empty()
    known.add_message(role="user", content="hello")
    later = known.copy()
    later.add_message(role="user", content="sent before the socket dropped")

    async with _connected_session(
        monkeypatch, handle="resume-1", known=known, sent_after_handle=later
    ) as (session, fake):
        assert _texts(fake.sent) == [["sent before the socket dropped"]]
        assert session._pending_chat_ctx is None


async def test_caller_provided_handle_adopts_the_history_without_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a handle from the constructor the baseline is unknown; the history is the server's."""
    history = llm.ChatContext.empty()
    history.add_message(role="user", content="from the previous process")
    history.add_message(role="assistant", content="noted")

    async with _connected_session(
        monkeypatch, handle="resume-1", pending=history, caller_handle=True
    ) as (session, fake):
        assert fake.sent == []
        assert [m.text_content for m in session.chat_ctx.messages()] == [
            "from the previous process",
            "noted",
        ]


@llm.function_tool
async def _restart_tool() -> str:
    """Any new tool makes update_tools restart the socket."""
    return ""


async def test_handle_does_not_claim_a_queued_but_unsent_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A handle that lands while a diff is still queued must not cover it; a restart re-sends it."""
    from google.genai.live import AsyncLive

    known = llm.ChatContext.empty()
    known.add_message(role="user", content="hello")
    updated = known.copy()
    updated.add_message(role="user", content="queued behind the handle")

    class _GatedSession(_FakeLiveSession):
        """First socket: the connect-time handle arrives while the send is still blocked."""

        def __init__(self) -> None:
            super().__init__()
            self.gate = asyncio.Event()

        async def send_client_content(self, *, turns: object, turn_complete: bool) -> None:
            await self.gate.wait()
            await super().send_client_content(turns=turns, turn_complete=turn_complete)

        async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
            yield types.LiveServerMessage(
                session_resumption_update=types.LiveServerSessionResumptionUpdate(
                    new_handle="resume-2", resumable=True
                )
            )
            await self._closed.wait()

    sockets: list[_FakeLiveSession] = [_GatedSession(), _FakeLiveSession()]
    opened: list[_FakeLiveSession] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        fake = sockets[len(opened)]
        opened.append(fake)
        yield fake

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel().session()
    session._session_resumption_handle = "resume-1"
    session._resumption_chat_ctx = known
    session._chat_ctx = known
    await session.update_chat_ctx(updated)
    try:
        while session._session_resumption_handle != "resume-2":
            await asyncio.sleep(0.01)
        # the diff is queued but its send is blocked, so the new handle must not cover it
        assert [m.text_content for m in session._resumption_chat_ctx.messages()] == ["hello"]

        # an error restart before the send completes resumes from the handle and drops the
        # queued diff with the old channel
        session._mark_restart_needed(on_error=True)
        while len(opened) < 2:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        assert _texts(opened[1].sent) == [["queued behind the handle"]]
    finally:
        await session.aclose()


@asynccontextmanager
async def _two_sockets(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[RealtimeSession, list[_FakeLiveSession], list[str | None]]]:
    """A session over two fake sockets, recording the resumption handle of each connect."""
    from google.genai.live import AsyncLive

    sockets = [_FakeLiveSession(), _FakeLiveSession()]
    opened: list[_FakeLiveSession] = []
    handles: list[str | None] = []

    @asynccontextmanager
    async def _connect(
        self: AsyncLive, *, config: types.LiveConnectConfig, **kwargs: object
    ) -> AsyncIterator[_FakeLiveSession]:
        handles.append(config.session_resumption.handle if config.session_resumption else None)
        fake = sockets[len(opened)]
        opened.append(fake)
        yield fake

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel().session()
    session._session_resumption_handle = "resume-1"
    try:
        while not opened:
            await asyncio.sleep(0.01)
        yield session, opened, handles
    finally:
        await session.aclose()


async def _wait_for_socket(opened: list[_FakeLiveSession], count: int) -> None:
    while len(opened) < count:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)


def _tool_ctx(output: str = "booked") -> llm.ChatContext:
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="book it")
    chat_ctx.items.append(llm.FunctionCall(call_id="call_1", name="book", arguments="{}"))
    chat_ctx.items.append(
        llm.FunctionCallOutput(call_id="call_1", name="book", output=output, is_error=False)
    )
    return chat_ctx


def _tool_responses(sent: list[tuple[str, object]]) -> list[str | None]:
    return [
        r.id  # type: ignore[attr-defined]
        for kind, responses in sent
        if kind == "tool_response"
        for r in responses  # type: ignore[attr-defined]
    ]


async def test_config_restart_starts_a_fresh_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """A resumed session keeps its old setup, so a config change must not resume."""
    async with _two_sockets(monkeypatch) as (session, opened, handles):
        await session.update_tools([_restart_tool])
        await _wait_for_socket(opened, 2)
        assert handles == ["resume-1", None]


async def test_handle_stored_during_config_restart_is_not_resumed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The old socket can store one more handle before its receive task stops."""
    async with _two_sockets(monkeypatch) as (session, opened, handles):
        await session.update_tools([_restart_tool])
        session._session_resumption_handle = "late"
        await _wait_for_socket(opened, 2)
        assert handles == ["resume-1", None]


async def test_config_change_during_error_restart_starts_a_fresh_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A config change made while an error restart is pending still forbids resuming."""
    async with _two_sockets(monkeypatch) as (session, opened, handles):
        session._mark_restart_needed(on_error=True)
        await session.update_tools([_restart_tool])
        await _wait_for_socket(opened, 2)
        assert handles == ["resume-1", None]


async def test_tool_result_between_sockets_reaches_the_fresh_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A result that arrives with no socket open is answered on the fresh connect."""
    async with _two_sockets(monkeypatch) as (session, opened, handles):
        session._open_call_ids.add("call_1")
        await session.update_tools([_restart_tool])
        session._pending_chat_ctx = _tool_ctx()
        await _wait_for_socket(opened, 2)
        assert _tool_responses(opened[1].sent) == ["call_1"]


async def test_queued_tool_result_survives_config_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A result queued but unsent when a config change drains the channel is still sent once."""
    async with _two_sockets(monkeypatch) as (session, opened, handles):
        session._open_call_ids.add("call_1")
        await session.update_chat_ctx(_tool_ctx())
        await session.update_tools([_restart_tool])
        await _wait_for_socket(opened, 2)
        assert _tool_responses(opened[0].sent) + _tool_responses(opened[1].sent) == ["call_1"]


async def test_tool_result_queued_for_the_new_socket_is_sent_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A result queued while the old socket closes is not sent again after the replay."""
    async with _two_sockets(monkeypatch) as (session, opened, handles):
        session._open_call_ids.add("call_1")
        await session.update_tools([_restart_tool])
        await session.update_chat_ctx(_tool_ctx())
        await _wait_for_socket(opened, 2)
        assert _tool_responses(opened[1].sent) == ["call_1"]


async def test_failed_send_with_a_queued_update_replays_each_item_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error restart drops the queue; the resume diff must be the only thing that re-sends."""
    from google.genai.live import AsyncLive

    known = llm.ChatContext.empty()
    known.add_message(role="user", content="hello")
    first = known.copy()
    first.add_message(role="user", content="first update")

    class _FailingSession(_FakeLiveSession):
        """Blocks the first send until released, then fails it."""

        def __init__(self) -> None:
            super().__init__()
            self.blocked = asyncio.Event()
            self.release = asyncio.Event()

        async def send_client_content(self, *, turns: object, turn_complete: bool) -> None:
            self.blocked.set()
            await self.release.wait()
            raise RuntimeError("socket gone")

    sockets: list[_FakeLiveSession] = [_FailingSession(), _FakeLiveSession()]
    opened: list[_FakeLiveSession] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        fake = sockets[len(opened)]
        opened.append(fake)
        yield fake

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel().session()
    session._session_resumption_handle = "resume-1"
    session._resumption_chat_ctx = known
    session._chat_ctx = known
    await session.update_chat_ctx(first)
    try:
        failing = sockets[0]
        assert isinstance(failing, _FailingSession)
        await asyncio.wait_for(failing.blocked.wait(), timeout=2)
        # a second update queues behind the blocked send
        second = first.copy()
        second.add_message(role="user", content="second update")
        await session.update_chat_ctx(second)
        failing.release.set()

        while len(opened) < 2:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        assert opened[0].sent == []
        assert _texts(opened[1].sent) == [["first update", "second update"]]
        assert session._unsent_item_ids == set()
    finally:
        await session.aclose()


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gemini-3.8-live", types.Behavior.NON_BLOCKING),
        ("gemini-3.8-live-extended-thinking", types.Behavior.NON_BLOCKING),
        ("gemini-4-live", types.Behavior.NON_BLOCKING),
        ("gemini-3.1-flash-live-preview", None),
        ("gemini-2.5-flash-native-audio-preview-12-2025", None),
    ],
)
def test_tool_behavior_default_follows_the_model(
    monkeypatch: pytest.MonkeyPatch, model: str, expected: types.Behavior | None
) -> None:
    """Models that are async by default must be declared async, or SILENT is never claimed."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    behavior = RealtimeModel(model=model)._opts.tool_behavior
    assert (behavior if utils.is_given(behavior) else None) == expected


@pytest.mark.parametrize(
    ("vertexai", "expected_role"),
    [
        (True, "system"),
        (False, "model"),
    ],
)
async def test_update_instructions_role_for_api(
    monkeypatch: pytest.MonkeyPatch, vertexai: bool, expected_role: str
) -> None:
    """Vertex AI replaces the instruction with role="system"; the Gemini API rejects it."""
    async with _make_connected_session(monkeypatch) as session:
        session._opts.vertexai = vertexai
        await session.update_instructions("replacement instructions")

        contents = [m for m in await _drain_sent(session) if isinstance(m, types.LiveClientContent)]
        assert len(contents) == 1
        assert contents[0].turn_complete is False
        assert contents[0].turns is not None
        assert len(contents[0].turns) == 1
        turn = contents[0].turns[0]
        assert turn.role == expected_role
        assert turn.parts is not None
        assert turn.parts[0].text == "replacement instructions"


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gemini-3.8-live", False),
        ("gemini-3.1-flash-live-preview", False),
        ("gemini-4-live", False),
        ("gemini-2.5-flash-native-audio-preview-12-2025", True),
    ],
)
def test_reply_placeholder_follows_the_model(model: str, expected: bool) -> None:
    """Models that answer the "." placeholder with an empty turn must not be sent it."""
    assert _needs_reply_placeholder(model) is expected


async def test_gemini_4_live_updates_instructions_and_tools_by_context_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini 4 Live takes a context_update on the Gemini API, not only on Vertex AI."""
    async with _make_session(monkeypatch, model="gemini-4-live", vertexai=False) as session:
        assert session._realtime_model.capabilities.mutable_tools is True
        session._msg_ch = utils.aio.Chan[ClientEvents]()
        session._active_session = object()  # type: ignore[assignment]
        try:
            await session.update_instructions("replacement instructions")

            @llm.function_tool
            async def lookup() -> str:
                """Look something up."""
                return "found"

            await session.update_tools([lookup])

            sent = await _drain_sent(session)
            assert all(isinstance(m, types.LiveClientContextUpdate) for m in sent)
            assert len(sent) == 2
            instructions_update, tools_update = sent
            assert isinstance(instructions_update, types.LiveClientContextUpdate)
            assert instructions_update.system_instruction is not None
            assert instructions_update.system_instruction.parts is not None
            assert instructions_update.system_instruction.parts[0].text == (
                "replacement instructions"
            )
            assert isinstance(tools_update, types.LiveClientContextUpdate)
            assert tools_update.tools is not None
            assert not session._session_should_close.is_set()
        finally:
            session._active_session = None


def test_explicit_tool_behavior_wins_over_the_model_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(model="gemini-3.8-live", tool_behavior=types.Behavior.BLOCKING)
    assert model._opts.tool_behavior == types.Behavior.BLOCKING


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gemini-3.8-live", [("user", "<instructions>\nGreet the guest.\n</instructions>")]),
        (
            "gemini-3.1-flash-live-preview",
            [("user", "<instructions>\nGreet the guest.\n</instructions>")],
        ),
        (
            "gemini-2.5-flash-native-audio-preview-12-2025",
            [("model", "Greet the guest."), ("user", ".")],
        ),
    ],
)
async def test_reply_instructions_turns_follow_the_model(
    monkeypatch: pytest.MonkeyPatch, model: str, expected: list[tuple[str, str]]
) -> None:
    """Reply instructions take the turn shape each model answers rather than continues."""
    async with _make_connected_session(monkeypatch) as session:
        session._opts.model = model
        fut = session.generate_reply(instructions="Greet the guest.")
        try:
            sent = [m for m in await _drain_sent(session) if isinstance(m, types.LiveClientContent)]
        finally:
            fut.cancel()
        assert len(sent) == 1
        assert sent[0].turn_complete
        assert [(t.role, t.parts[0].text) for t in sent[0].turns or [] if t.parts] == expected


def test_mutable_tools_and_labels_in_connect_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    v38 = RealtimeModel(
        model="gemini-3.8-live",
        vertexai=True,
        project="test-project",
        location="us-central1",
        labels={"env": "prod", "workload": "voice"},
    )
    g38 = RealtimeModel(model="gemini-3.8-live", vertexai=False)
    v25 = RealtimeModel(
        model="gemini-live-2.5-flash-native-audio",
        vertexai=True,
        project="test-project",
        location="us-central1",
    )

    assert v38.capabilities.mutable_tools is True
    assert g38.capabilities.mutable_tools is False
    assert v25.capabilities.mutable_tools is False

    session = object.__new__(RealtimeSession)
    session._opts = v38._opts
    session._realtime_model = v38
    session._tools = llm.ToolContext.empty()
    session._session_resumption_handle = None
    session._replay_tool_history = []
    assert session._build_connect_config().labels == {"env": "prod", "workload": "voice"}


async def test_vertex_gemini_3_8_context_update_order_and_resume_resend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.genai.live import AsyncLive

    class _ContextUpdateSession(_FakeLiveSession):
        def __init__(self) -> None:
            super().__init__()
            self.block_send = asyncio.Event()
            self.block_send.set()
            self.incoming: asyncio.Queue[types.LiveServerMessage | None] = asyncio.Queue()

        async def send_context_update(
            self, *, system_instruction: object = None, tools: object = None
        ) -> None:
            await self.block_send.wait()
            await super().send_context_update(system_instruction=system_instruction, tools=tools)

        async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
            while (msg := await self.incoming.get()) is not None:
                yield msg

        async def close(self) -> None:
            await super().close()
            self.incoming.put_nowait(None)

    sockets = [_ContextUpdateSession(), _ContextUpdateSession()]
    opened: list[_ContextUpdateSession] = []
    handles: list[str | None] = []

    @asynccontextmanager
    async def _connect(
        self: AsyncLive, *, config: types.LiveConnectConfig, **kwargs: object
    ) -> AsyncIterator[_ContextUpdateSession]:
        handles.append(config.session_resumption.handle if config.session_resumption else None)
        fake = sockets[len(opened)]
        opened.append(fake)
        yield fake

    monkeypatch.setattr(AsyncLive, "connect", _connect)
    model = RealtimeModel(
        model="gemini-3.8-live",
        vertexai=True,
        project="test-project",
        location="us-central1",
    )
    session = model.session()
    session._session_resumption_handle = "resume-initial"
    try:
        while not opened or session._active_session is None:
            await asyncio.sleep(0.01)
        assert session._context_updated is False

        # updates go out in order; update_tools([]) sends tools=[] rather than dropping the field
        opened[0].block_send.clear()
        await session.update_instructions("Speak concisely.")
        await session.update_tools([_restart_tool])
        opened[0].block_send.set()
        await session.update_tools([])
        while len(opened[0].sent) < 3:
            await asyncio.sleep(0.01)
        assert session._context_updated is True

        assert [kind for kind, _ in opened[0].sent] == [
            "context_update",
            "context_update",
            "context_update",
        ]
        ctx_0: tuple[Any, Any] = opened[0].sent[0][1]  # type: ignore[assignment]
        assert ctx_0[0].parts[0].text == "Speak concisely."
        assert ctx_0[1] is None

        ctx_1: tuple[Any, Any] = opened[0].sent[1][1]  # type: ignore[assignment]
        assert len(ctx_1[1]) == 1

        ctx_2: tuple[Any, Any] = opened[0].sent[2][1]  # type: ignore[assignment]
        assert ctx_2[1] == []

        # a handle is still accepted after an update: it keeps the spoken conversation
        await opened[0].incoming.put(
            types.LiveServerMessage(
                session_resumption_update=types.LiveServerSessionResumptionUpdate(
                    new_handle="handle-after-update", resumable=True
                )
            )
        )
        while session._session_resumption_handle != "handle-after-update":
            await asyncio.sleep(0.01)

        # a reconnect resumes that handle and re-sends the current instructions and tools
        # before anything else, since the handle may predate the last context_update
        await session.update_tools([_restart_tool])
        while len(opened[0].sent) < 4:
            await asyncio.sleep(0.01)
        session._mark_restart_needed(on_error=True)
        while len(opened) < 2 or session._active_session is None:
            await asyncio.sleep(0.01)
        assert handles == ["resume-initial", "handle-after-update"]
        while len(opened[1].sent) < 1:
            await asyncio.sleep(0.01)
        kind, payload = opened[1].sent[0]
        assert kind == "context_update"
        resent: tuple[Any, Any] = payload  # type: ignore[assignment]
        assert resent[0].parts[0].text == "Speak concisely."
        assert len(resent[1]) == 1
        assert resent[1][0].function_declarations[0].name == _restart_tool.info.name
    finally:
        await session.aclose()


async def test_vertex_gemini_3_8_retrieval_tool_never_goes_in_context_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini rejects retrieval tools in a context_update, so they restart the session instead."""
    from google.genai.live import AsyncLive

    from livekit.plugins.google.tools import VertexRAGRetrieval

    opened: list[_FakeLiveSession] = []
    configs: list[types.LiveConnectConfig] = []

    @asynccontextmanager
    async def _connect(
        self: AsyncLive, *, config: types.LiveConnectConfig, **kwargs: object
    ) -> AsyncIterator[_FakeLiveSession]:
        configs.append(config)
        sock = _FakeLiveSession()
        opened.append(sock)
        yield sock

    monkeypatch.setattr(AsyncLive, "connect", _connect)
    model = RealtimeModel(
        model="gemini-3.8-live",
        vertexai=True,
        project="test-project",
        location="us-central1",
    )
    session = model.session()
    rag = VertexRAGRetrieval(rag_resources=["projects/1/locations/us-central1/ragCorpora/2"])

    def _has_rag(config: types.LiveConnectConfig) -> bool:
        return any(tool.retrieval is not None for tool in config.tools or [])

    try:
        await _wait_for_socket(opened, 1)

        # adding, keeping, or dropping a retrieval tool each start a fresh session that
        # carries the new tools in its connect config
        await session.update_tools([rag])
        await _wait_for_socket(opened, 2)
        await session.update_tools([rag, _restart_tool])
        await _wait_for_socket(opened, 3)
        await session.update_tools([_restart_tool])
        await _wait_for_socket(opened, 4)
        assert [_has_rag(config) for config in configs] == [False, True, True, False]
        assert all(config.session_resumption.handle is None for config in configs[1:])  # type: ignore[union-attr]
        assert not [kind for sock in opened for kind, _ in sock.sent if kind == "context_update"]

        # a resume after an instructions update re-sends the instructions but leaves the
        # tools out, since the resumed session already has its retrieval tool
        await session.update_tools([rag, _restart_tool])
        await _wait_for_socket(opened, 5)
        await session.update_instructions("Cite the corpus.")
        while not opened[4].sent:
            await asyncio.sleep(0.01)
        session._session_resumption_handle = "handle-with-rag"
        session._mark_restart_needed(on_error=True)
        await _wait_for_socket(opened, 6)
        assert configs[5].session_resumption.handle == "handle-with-rag"  # type: ignore[union-attr]
        kind, payload = opened[5].sent[0]
        assert kind == "context_update"
        resent: tuple[Any, Any] = payload  # type: ignore[assignment]
        assert resent[0].parts[0].text == "Cite the corpus."
        assert resent[1] is None
    finally:
        await session.aclose()


async def test_failed_resume_context_update_keeps_pending_chat_ctx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resume that fails while re-sending the context must not drop pending chat context."""
    from google.genai.live import AsyncLive

    class _FailingContextUpdate(_FakeLiveSession):
        async def send_context_update(
            self, *, system_instruction: object = None, tools: object = None
        ) -> None:
            raise RuntimeError("socket closed during resume")

    sockets: list[_FakeLiveSession] = [_FailingContextUpdate(), _FakeLiveSession()]
    opened: list[_FakeLiveSession] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        fake = sockets[len(opened)]
        opened.append(fake)
        yield fake

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(
        conn_options=APIConnectOptions(max_retry=2, retry_interval=0.0)
    ).session()
    session._session_resumption_handle = "resume-me"
    session._context_updated = True
    pending = llm.ChatContext.empty()
    msg = pending.add_message(role="user", content="queued while offline")
    session._pending_chat_ctx = pending
    try:
        while len(opened) < 2 or session._active_session is not opened[1]:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        assert opened[1].sent[0][0] == "context_update"
        assert session._chat_ctx.get_by_id(msg.id) is not None
    finally:
        await session.aclose()


@llm.function_tool
async def save_contact(fields: dict[str, str]) -> None:
    """Save the contact fields gathered in the conversation."""


use_action = llm.function_tool(
    lambda raw_arguments: None,
    raw_schema={
        "name": "use_action",
        "description": "Run a workflow action with its own arguments.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string"},
                "arguments": {"type": "object", "additionalProperties": True},
            },
            "required": ["action"],
        },
    },
)


async def _connect_declarations(
    monkeypatch: pytest.MonkeyPatch, **options: object
) -> dict[str, types.FunctionDeclaration]:
    async with _make_session(monkeypatch, **options) as session:
        session._tools = llm.ToolContext([save_contact, use_action])
        config = session._build_connect_config()
    assert config.tools is not None
    tool = config.tools[0]
    assert isinstance(tool, types.Tool) and tool.function_declarations is not None
    declarations = tool.function_declarations
    return {d.name: d for d in declarations if d.name}


@pytest.mark.parametrize(
    ("model", "vertexai", "expected"),
    [
        ("gemini-3.8-live", False, True),
        ("gemini-3.8-live", True, True),
        ("gemini-3.8-live-extended-thinking", False, True),
        ("gemini-3.1-flash-live-preview", False, True),
        ("gemini-2.5-flash-native-audio-preview-12-2025", False, False),
        ("gemini-live-2.5-flash-native-audio", True, False),
    ],
)
def test_parameters_json_schema_default_follows_the_model(
    monkeypatch: pytest.MonkeyPatch, model: str, vertexai: bool, expected: bool
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    realtime_model = RealtimeModel(
        model=model, vertexai=vertexai, project="test-project", location="us-central1"
    )
    assert realtime_model._opts.use_parameters_json_schema is expected


def test_explicit_parameters_json_schema_wins_over_the_model_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    v38 = RealtimeModel(model="gemini-3.8-live", use_parameters_json_schema=False)
    g25 = RealtimeModel(
        model="gemini-2.5-flash-native-audio-preview-12-2025", use_parameters_json_schema=True
    )
    assert v38._opts.use_parameters_json_schema is False
    assert g25._opts.use_parameters_json_schema is True


async def test_tools_use_the_simplified_schema_on_2_5_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    declarations = await _connect_declarations(
        monkeypatch, model="gemini-2.5-flash-native-audio-preview-12-2025"
    )

    for declaration in declarations.values():
        assert declaration.parameters_json_schema is None
        assert declaration.parameters is not None
    contact = declarations["save_contact"].parameters
    assert contact is not None and contact.properties is not None
    assert contact.properties["fields"].type == types.Type.OBJECT
    assert contact.properties["fields"].properties is None


@pytest.mark.parametrize("model", ["gemini-3.8-live", "gemini-3.1-flash-live-preview"])
async def test_tools_keep_free_form_objects_with_parameters_json_schema(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    declarations = await _connect_declarations(monkeypatch, model=model)

    for declaration in declarations.values():
        assert declaration.parameters is None
    contact = declarations["save_contact"].parameters_json_schema
    assert contact is not None
    assert contact["properties"]["fields"]["additionalProperties"] == {"type": "string"}
    action = declarations["use_action"].parameters_json_schema
    assert action is not None
    assert action["properties"]["arguments"]["additionalProperties"] is True
    assert action["required"] == ["action"]


class _QueuedLiveSession(_FakeLiveSession):
    """A socket whose server messages are fed by the test."""

    def __init__(self) -> None:
        super().__init__()
        self.incoming: asyncio.Queue[types.LiveServerMessage | None] = asyncio.Queue()

    async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
        while (msg := await self.incoming.get()) is not None:
            yield msg

    async def close(self) -> None:
        await super().close()
        self.incoming.put_nowait(None)


async def _speech_starts_for(
    monkeypatch: pytest.MonkeyPatch,
    messages: list[types.LiveServerMessage | Callable[[RealtimeSession], None]],
    *,
    realtime_input_config: types.RealtimeInputConfig | None = None,
) -> int:
    """Feed server messages to a gemini-4-live session and count input_speech_started.

    A callable in `messages` runs against the session once the messages before it are handled.
    """
    from google.genai.live import AsyncLive

    socket = _QueuedLiveSession()

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_QueuedLiveSession]:
        yield socket

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(
        model="gemini-4-live",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        **({"realtime_input_config": realtime_input_config} if realtime_input_config else {}),
    ).session()
    speech_starts = 0

    def _on_speech_started(_ev: llm.InputSpeechStartedEvent) -> None:
        nonlocal speech_starts
        speech_starts += 1

    session.on("input_speech_started", _on_speech_started)
    try:
        while session._active_session is None:
            await asyncio.sleep(0.01)
        for msg in messages:
            if callable(msg):
                while not socket.incoming.empty():
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.05)
                msg(session)
            else:
                await socket.incoming.put(msg)
        while not socket.incoming.empty():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
    finally:
        await session.aclose()
    return speech_starts


def _turn_complete(status: types.InteractionStatus | None) -> types.LiveServerMessage:
    return types.LiveServerMessage(
        server_content=types.LiveServerContent(turn_complete=True, interaction_status=status)
    )


def _model_audio() -> types.LiveServerMessage:
    return types.LiveServerMessage(server_content=_audio_content())


async def test_later_turns_of_a_background_reply_do_not_interrupt_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A filler turn with a tool call and the answer that follows are one reply."""
    speech_starts = await _speech_starts_for(
        monkeypatch,
        [
            _model_audio(),  # the filler: a new agent-initiated reply
            _turn_complete(types.InteractionStatus.IN_PROGRESS),
            types.LiveServerMessage(tool_call=_tool_call()),
            _turn_complete(types.InteractionStatus.IN_PROGRESS),
            _model_audio(),  # the answer, still the same reply
            _turn_complete(types.InteractionStatus.IDLE),
            _model_audio(),  # the next reply
            _turn_complete(types.InteractionStatus.IDLE),
        ],
    )

    # once for each of the two replies, not for each server turn
    assert speech_starts == 2


async def test_a_user_interruption_still_interrupts_the_background_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    speech_starts = await _speech_starts_for(
        monkeypatch,
        [
            _model_audio(),
            _turn_complete(types.InteractionStatus.IN_PROGRESS),
            types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True)),
            _model_audio(),  # a reply to what the user said
            _turn_complete(types.InteractionStatus.IDLE),
        ],
    )

    # the first reply, the user's interruption, and the reply to it
    assert speech_starts == 3


async def test_turns_without_interaction_status_still_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At MINIMAL thinking the server sends no interaction_status: unchanged behaviour."""
    speech_starts = await _speech_starts_for(
        monkeypatch,
        [_model_audio(), _turn_complete(None), _model_audio(), _turn_complete(None)],
    )

    assert speech_starts == 2


async def test_user_speech_during_a_background_reply_is_a_new_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A user transcript opening a generation is the user speaking, whatever the status."""
    speech_starts = await _speech_starts_for(
        monkeypatch,
        [
            _model_audio(),
            _turn_complete(types.InteractionStatus.IN_PROGRESS),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    input_transcription=types.Transcription(text="wait, cancel that")
                )
            ),
            _model_audio(),
            _turn_complete(types.InteractionStatus.IDLE),
        ],
    )

    assert speech_starts == 2


async def test_status_in_the_same_message_applies_to_the_next_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A whole filler turn can arrive in one message; its own start still interrupts."""
    filler = types.LiveServerMessage(
        server_content=_audio_content(
            turn_complete=True, interaction_status=types.InteractionStatus.IN_PROGRESS
        )
    )
    speech_starts = await _speech_starts_for(
        monkeypatch, [filler, _model_audio(), _turn_complete(types.InteractionStatus.IDLE)]
    )

    assert speech_starts == 1


@pytest.mark.parametrize("manual", [True, False])
async def test_the_next_turn_after_an_interrupt_is_a_barge_in_only_with_manual_detection(
    monkeypatch: pytest.MonkeyPatch, manual: bool
) -> None:
    """The app interrupts playout while the caller stays silent. With automatic detection
    the server isn't told, so the answer that follows is still the same reply."""
    speech_starts = await _speech_starts_for(
        monkeypatch,
        [
            _model_audio(),  # the filler
            _turn_complete(types.InteractionStatus.IN_PROGRESS),
            lambda session: session.interrupt(),
            _model_audio(),
            _turn_complete(types.InteractionStatus.IDLE),
        ],
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)
        )
        if manual
        else None,
    )
    assert speech_starts == (2 if manual else 1)


@pytest.mark.parametrize("manual", [True, False])
async def test_interrupt_ends_the_background_reply_only_with_manual_detection(
    monkeypatch: pytest.MonkeyPatch, manual: bool
) -> None:
    """Manual detection sends activity_start, which ends the reply on the server. Automatic
    detection sends nothing, so the server's reply goes on and its next turn isn't a barge-in."""
    async with _make_connected_session(monkeypatch) as session:
        if manual:
            session._opts.realtime_input_config = types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)
            )
        session._interaction_in_progress = True
        session.interrupt()
        sent = await _drain_sent(session)
        assert session._interaction_in_progress is (not manual)
        assert (
            any(isinstance(e, types.LiveClientRealtimeInput) and e.activity_start for e in sent)
            is manual
        )


@pytest.mark.parametrize("resumed", [False, True])
async def test_reconnect_keeps_the_background_reply_only_when_resuming(
    monkeypatch: pytest.MonkeyPatch, resumed: bool
) -> None:
    """A resumed session is still finishing the same reply; a fresh one is not."""
    from google.genai.live import AsyncLive

    sockets = [_QueuedLiveSession(), _QueuedLiveSession()]
    opened: list[_QueuedLiveSession] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_QueuedLiveSession]:
        socket = sockets[len(opened)]
        opened.append(socket)
        yield socket

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(
        model="gemini-4-live",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    ).session()
    try:
        while session._active_session is None:
            await asyncio.sleep(0.01)
        await opened[0].incoming.put(_turn_complete(types.InteractionStatus.IN_PROGRESS))
        while not session._interaction_in_progress:
            await asyncio.sleep(0.01)

        session._session_resumption_handle = "handle" if resumed else None
        session._mark_restart_needed(on_error=True)
        while len(opened) < 2 or session._active_session is None:
            await asyncio.sleep(0.01)

        assert session._interaction_in_progress is resumed
    finally:
        await session.aclose()
