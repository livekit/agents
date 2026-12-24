from __future__ import annotations

import asyncio
import functools
import gc
import io
import logging
import struct
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from fractions import Fraction
from typing import Annotated, Any

import av
import numpy as np
import pytest
from google.auth.credentials import AnonymousCredentials
from google.genai import types
from pydantic import BaseModel, Field

from livekit import rtc
from livekit.agents import APIConnectOptions, llm, utils
from livekit.agents.metrics import RealtimeModelMetrics
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.voice.io import PlaybackFinishedEvent
from livekit.plugins.google.realtime import (
    AvatarSession,
    _avatar_stream,
    avatar as avatar_module,
    realtime_api,
)
from livekit.plugins.google.realtime._avatar_stream import (
    AVATAR_AUDIO_SAMPLE_RATE,
    AvatarStreamDecoder,
)
from livekit.plugins.google.realtime.api_proto import ClientEvents
from livekit.plugins.google.realtime.avatar import _AvatarPlayoutOutput
from livekit.plugins.google.realtime.realtime_api import (
    MAX_TOOL_CALL_REJECTIONS,
    RealtimeModel,
    RealtimeSession,
    _ChatCtxContent,
    _needs_reply_placeholder,
    _ResponseGeneration,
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
        ("gemini-live-1", False, False),
        ("gemini-2.5-flash-native-audio-preview-12-2025", False, False),
        ("gemini-live-2.5-flash-native-audio", True, False),
        ("publishers/google/models/gemini-3.8-live", True, False),
        ("future-live-model", False, False),
        ("future-live-model", True, False),
        ("gemini-3.8-live-extended-thinking", True, True),
        ("gemini-3.1-flash-live-preview", True, True),
        ("gemini-4-live", True, True),
        ("gemini-live-1", True, True),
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


async def _drain_messages(event: llm.GenerationCreatedEvent) -> list[tuple[str, int]]:
    messages = []
    async for message in event.message_stream:
        text = "".join([chunk async for chunk in message.text_stream])
        frames = len([frame async for frame in message.audio_stream])
        messages.append((text, frames))
    return messages


def _scripted_connect(
    monkeypatch: pytest.MonkeyPatch, *scripts: list[types.LiveServerMessage]
) -> list[_FakeLiveSession]:
    """Each connect opens the next socket, which yields its script and then stays open."""
    from google.genai.live import AsyncLive

    class _ScriptedSession(_FakeLiveSession):
        def __init__(self, script: list[types.LiveServerMessage]) -> None:
            super().__init__()
            self.script = script

        async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
            for message in self.script:
                yield message
            await self._closed.wait()

    opened: list[_FakeLiveSession] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        opened.append(_ScriptedSession(scripts[len(opened)] if len(opened) < len(scripts) else []))
        yield opened[-1]

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    return opened


def _thinking_turn(*, handle_mid_turn: bool = False) -> list[types.LiveServerMessage]:
    """A filler, generation_complete, then the answer in the same turn."""
    contents = [
        _audio_content(
            input_transcription=types.Transcription(text="what is"),
            output_transcription=types.Transcription(text="let me think"),
        ),
        types.LiveServerContent(generation_complete=True),
        _audio_content(
            input_transcription=types.Transcription(text=" two plus two"),
            output_transcription=types.Transcription(text="four"),
        ),
        types.LiveServerContent(generation_complete=True, turn_complete=True),
    ]
    messages = [types.LiveServerMessage(server_content=c) for c in contents]
    if handle_mid_turn:
        messages.insert(
            3,
            types.LiveServerMessage(
                session_resumption_update=types.LiveServerSessionResumptionUpdate(
                    new_handle="mid-turn", resumable=True
                )
            ),
        )
    return messages


@pytest.mark.parametrize(
    ("thinking_level", "expected"),
    [
        (types.ThinkingLevel.HIGH, [("let me think", 1), ("four", 1)]),
        # at MINIMAL the model does not speak past generation_complete; stray content is dropped
        (types.ThinkingLevel.MINIMAL, [("let me think", 1)]),
    ],
)
async def test_gemini_live_1_speech_after_generation_complete_is_another_message(
    monkeypatch: pytest.MonkeyPatch,
    thinking_level: types.ThinkingLevel,
    expected: list[tuple[str, int]],
) -> None:
    """Above MINIMAL, gemini-live-1 says a filler, sends generation_complete, then answers in
    the same turn. The answer is a second message of the same generation, so it plays after
    the filler on the same speech handle and the turn's user transcript stays whole."""
    _scripted_connect(monkeypatch, _thinking_turn())
    session = RealtimeModel(
        model="gemini-live-1", thinking_config=types.ThinkingConfig(thinking_level=thinking_level)
    ).session()
    generations: list[llm.GenerationCreatedEvent] = []
    transcripts: list[llm.InputTranscriptionCompleted] = []
    speech_started: list[llm.InputSpeechStartedEvent] = []
    session.on("generation_created", generations.append)
    session.on("input_audio_transcription_completed", transcripts.append)
    session.on("input_speech_started", speech_started.append)
    try:
        await asyncio.sleep(0.1)
        assert len(generations) == 1
        assert await _drain_messages(generations[0]) == expected
        assert len(speech_started) == 1
        if thinking_level == types.ThinkingLevel.HIGH:
            assert [ev.transcript for ev in transcripts if ev.is_final] == ["what is two plus two"]
            assert [(m.role, m.text_content) for m in session.chat_ctx.messages()] == [
                ("user", "what is two plus two"),
                ("assistant", "let me think"),
                ("assistant", "four"),
            ]
    finally:
        await session.aclose()


async def test_gemini_live_1_answer_after_the_filler_belongs_to_the_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The generation generate_reply resolves with carries the answer too, so a run sees it."""
    async with _make_connected_session(
        monkeypatch,
        model="gemini-live-1",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH),
    ) as session:
        fut = session.generate_reply()
        session._start_new_generation()
        assert fut.done() and fut.result().user_initiated

        session._handle_server_content(_audio_content(generation_complete=True))
        answer = types.LiveServerMessage(server_content=_audio_content())
        session._place_gemini_live_1_speech(answer)
        assert answer.server_content is not None
        session._handle_server_content(answer.server_content)
        session._handle_server_content(types.LiveServerContent(turn_complete=True))

        assert session._current_generation is not None
        assert session._current_generation.response_id == fut.result().response_id
        assert [frames for _, frames in await _drain_messages(fut.result())] == [1, 1]


async def test_gemini_live_1_speech_after_the_filler_answers_a_pending_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply asked for while the filler still plays: the next speech is that reply, in a new
    generation, not more of the filler's turn (turn_complete waits for the playout)."""
    from google.genai.live import AsyncLive

    asked = asyncio.Event()

    class _Socket(_FakeLiveSession):
        async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
            yield types.LiveServerMessage(server_content=_audio_content())
            yield types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True)
            )
            await asked.wait()
            yield types.LiveServerMessage(server_content=_audio_content())
            await self._closed.wait()

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        yield _Socket()

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(
        model="gemini-live-1",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH),
    ).session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    try:
        await asyncio.sleep(0.1)
        fut = session.generate_reply()
        asked.set()
        await asyncio.sleep(0.05)
        assert len(generations) == 2
        assert fut.done() and fut.result() is generations[1]
    finally:
        await session.aclose()


async def test_gemini_live_1_speech_after_a_barge_in_is_a_new_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Core stops reading an interrupted generation, so what the server says next can't be
    another message of it."""
    _scripted_connect(
        monkeypatch,
        [
            types.LiveServerMessage(server_content=_audio_content()),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True)
            ),
            types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True)),
            types.LiveServerMessage(
                server_content=_audio_content(
                    output_transcription=types.Transcription(text="sure, go ahead")
                )
            ),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True, turn_complete=True)
            ),
        ],
    )
    session = RealtimeModel(
        model="gemini-live-1",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH),
    ).session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    try:
        await asyncio.sleep(0.1)
        assert len(generations) == 2
        assert await _drain_messages(generations[1]) == [("sure, go ahead", 1)]
    finally:
        await session.aclose()


async def test_gemini_live_1_barge_in_words_start_the_next_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a barge-in in the filler gap, the user's words are the next turn's, not the
    earlier question's."""
    _scripted_connect(
        monkeypatch,
        [
            types.LiveServerMessage(
                server_content=_audio_content(
                    input_transcription=types.Transcription(text="what is two plus two")
                )
            ),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True)
            ),
            types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True)),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    input_transcription=types.Transcription(text="what time is it")
                )
            ),
            types.LiveServerMessage(server_content=_audio_content()),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True, turn_complete=True)
            ),
        ],
    )
    session = RealtimeModel(
        model="gemini-live-1",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH),
    ).session()
    transcripts: list[llm.InputTranscriptionCompleted] = []
    session.on("input_audio_transcription_completed", transcripts.append)
    try:
        await asyncio.sleep(0.1)
        assert [ev.transcript for ev in transcripts if ev.is_final] == [
            "what is two plus two",
            "what time is it",
        ]
    finally:
        await session.aclose()


async def test_gemini_live_1_resume_does_not_resend_heard_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A voice turn that ended after the handle is gone from the resumed server, and a model
    without history can't take it back: its transcript is not sent as typed text."""
    opened = _scripted_connect(monkeypatch, [])
    session = RealtimeModel(model="gemini-live-1").session()
    try:
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _wait_for_socket(opened, 1)
        session._session_resumption_handle = "resume-1"
        session._resumption_chat_ctx = session.chat_ctx.copy()
        # a voice turn the plugin recorded from the server's transcripts
        session._chat_ctx.add_message(role="user", content="where is my order?")
        session._chat_ctx.add_message(role="assistant", content="it shipped")

        session._mark_restart_needed(on_error=True)
        await _wait_for_socket(opened, 2)
        assert _texts(opened[1].sent) == []
    finally:
        await session.aclose()


async def test_barge_in_words_stay_with_the_turn_on_other_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only background reasoning leaves a gap after generation_complete; elsewhere the turn's
    input stays on its generation until turn_complete, as before."""
    _scripted_connect(
        monkeypatch,
        [
            types.LiveServerMessage(server_content=_audio_content(generation_complete=True)),
            types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True)),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    input_transcription=types.Transcription(text="what time is it")
                )
            ),
            types.LiveServerMessage(server_content=types.LiveServerContent(turn_complete=True)),
        ],
    )
    session = RealtimeModel().session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    try:
        await asyncio.sleep(0.1)
        assert len(generations) == 1
    finally:
        await session.aclose()


async def test_gemini_live_1_answer_after_an_interruption_is_the_pending_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live: a question sent mid-reply gets `interrupted`, then its answer in the same server
    turn, with no generation_complete or turn_complete in between."""
    from google.genai.live import AsyncLive

    asked = asyncio.Event()

    class _Socket(_FakeLiveSession):
        async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
            yield types.LiveServerMessage(server_content=_audio_content())
            await asked.wait()
            yield types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True))
            yield types.LiveServerMessage(
                server_content=_audio_content(
                    output_transcription=types.Transcription(text="Paris")
                )
            )
            yield types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True, turn_complete=True)
            )
            await self._closed.wait()

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        yield _Socket()

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(model="gemini-live-1").session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    try:
        await asyncio.sleep(0.1)
        fut = session.generate_reply()
        asked.set()
        await asyncio.sleep(0.05)
        assert len(generations) == 2
        assert fut.done() and fut.result() is generations[1]
        assert await _drain_messages(generations[1]) == [("Paris", 1)]
    finally:
        await session.aclose()


async def test_gemini_live_1_local_stop_keeps_the_rest_of_the_turn_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After interrupt(), speech the server still streams in that turn is neither another
    message of the stopped speech nor a new generation: it's dropped, as before."""
    from google.genai.live import AsyncLive

    stopped = asyncio.Event()

    class _Socket(_FakeLiveSession):
        async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
            yield types.LiveServerMessage(server_content=_audio_content())
            yield types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True)
            )
            await stopped.wait()
            yield types.LiveServerMessage(
                server_content=_audio_content(output_transcription=types.Transcription(text="no"))
            )
            yield types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True, turn_complete=True)
            )
            await self._closed.wait()

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        yield _Socket()

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(
        model="gemini-live-1",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH),
    ).session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    try:
        await asyncio.sleep(0.1)
        drain = asyncio.create_task(_drain_messages(generations[0]))
        await asyncio.sleep(0)
        session.interrupt()
        stopped.set()
        await asyncio.sleep(0.05)
        assert len(generations) == 1
        assert await drain == [("", 1)]
        assert [m.text_content for m in session.chat_ctx.messages()] == []
    finally:
        await session.aclose()


async def test_speech_start_for_a_new_generation_interrupts_the_previous_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Core answers input_speech_started with interrupt(); that must not stop the generation
    the event announces."""
    async with _make_session(monkeypatch, model="gemini-live-1") as session:
        order: list[str] = []
        session.on("input_speech_started", lambda _: (order.append("speech"), session.interrupt()))
        session.on("generation_created", lambda _: order.append("generation"))
        session._start_new_generation()
        previous = session._current_generation
        session._start_new_generation()
        gen = session._current_generation
        assert previous is not None and gen is not None and gen is not previous
        assert previous._done
        assert not gen._stopped_locally and not gen._interrupted
        assert order == ["speech", "generation", "speech", "generation"]


def _call_message(name: str = "lookup") -> types.LiveServerMessage:
    return types.LiveServerMessage(tool_call=_tool_call(call_id=f"fc_{name}", name=name))


@pytest.mark.parametrize("pending", [False, True])
async def test_gemini_live_1_tool_call_after_an_interruption_is_a_new_generation(
    monkeypatch: pytest.MonkeyPatch, pending: bool
) -> None:
    """The model may answer a barge-in with a tool call; core no longer reads the interrupted
    generation's function stream, so the call opens a new generation."""
    from google.genai.live import AsyncLive

    asked = asyncio.Event()

    class _Socket(_FakeLiveSession):
        async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
            yield types.LiveServerMessage(server_content=_audio_content())
            await asked.wait()
            yield types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True))
            yield _call_message()
            await self._closed.wait()

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        yield _Socket()

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(model="gemini-live-1").session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    try:
        await asyncio.sleep(0.1)
        fut = session.generate_reply() if pending else None
        asked.set()
        await asyncio.sleep(0.05)
        assert len(generations) == 2
        assert [c.name async for c in generations[1].function_stream] == ["lookup"]
        if fut is not None:
            assert fut.done() and fut.result() is generations[1]
    finally:
        await session.aclose()


async def test_gemini_live_1_tool_call_in_the_gap_answers_a_pending_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.genai.live import AsyncLive

    asked = asyncio.Event()

    class _Socket(_FakeLiveSession):
        async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
            yield types.LiveServerMessage(server_content=_audio_content())
            yield types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True)
            )
            await asked.wait()
            yield _call_message()
            await self._closed.wait()

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        yield _Socket()

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(
        model="gemini-live-1",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH),
    ).session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    try:
        await asyncio.sleep(0.1)
        fut = session.generate_reply()
        asked.set()
        await asyncio.sleep(0.05)
        assert len(generations) == 2
        assert fut.done() and fut.result() is generations[1]
        assert [c.name async for c in generations[1].function_stream] == ["lookup"]
    finally:
        await session.aclose()


@pytest.mark.parametrize("answered", [False, True])
async def test_gemini_live_1_transcript_alone_after_an_interruption_is_dropped(
    monkeypatch: pytest.MonkeyPatch, answered: bool
) -> None:
    """Transcript alone after `interrupted` is the cut-off speech's lagging tail: it opens no
    generation and doesn't start the answer."""
    script = [
        types.LiveServerMessage(server_content=_audio_content()),
        types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True)),
        types.LiveServerMessage(
            server_content=types.LiveServerContent(
                output_transcription=types.Transcription(text="The capital ")
            )
        ),
    ]
    if answered:
        script.append(
            types.LiveServerMessage(
                server_content=_audio_content(
                    output_transcription=types.Transcription(text="is Paris")
                )
            )
        )
    script.append(
        types.LiveServerMessage(
            server_content=types.LiveServerContent(generation_complete=True, turn_complete=True)
        )
    )
    _scripted_connect(monkeypatch, script)
    session = RealtimeModel(model="gemini-live-1").session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    try:
        await asyncio.sleep(0.1)
        if answered:
            assert len(generations) == 2
            assert await _drain_messages(generations[1]) == [("is Paris", 1)]
        else:
            assert len(generations) == 1
            assert await _drain_messages(generations[0]) == [("", 1)]
    finally:
        await session.aclose()


async def test_handle_taken_mid_turn_covers_the_speech_already_heard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A handle that arrives before the turn ends restores the user's speech; resuming from it
    must not send the turn's transcript again as text."""
    opened = _scripted_connect(monkeypatch, _thinking_turn(handle_mid_turn=True))
    session = RealtimeModel(
        model="gemini-live-1",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH),
    ).session()
    try:
        await asyncio.sleep(0.1)
        assert session._session_resumption_handle == "mid-turn"
        session._mark_restart_needed(on_error=True)
        await _wait_for_socket(opened, 2)
        assert _texts(opened[1].sent) == []
    finally:
        await session.aclose()


async def test_continuation_ignores_model_text_that_is_not_spoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With spoken output, model-turn text isn't forwarded, so it doesn't start a continuation."""
    async with _make_session(
        monkeypatch,
        model="gemini-live-1",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH),
    ) as session:
        session._start_new_generation()
        session._handle_server_content(_audio_content(generation_complete=True))
        gen = session._current_generation
        assert gen is not None
        text_only = types.LiveServerMessage(
            server_content=types.LiveServerContent(
                model_turn=types.Content(parts=[types.Part(text="unspoken")])
            )
        )
        session._place_gemini_live_1_speech(text_only)
        assert len(gen.messages()) == 1
        session._place_gemini_live_1_speech(
            types.LiveServerMessage(server_content=_audio_content())
        )
        assert len(gen.messages()) == 2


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


@pytest.mark.parametrize(
    ("model", "options", "expected"),
    [
        ("gemini-live-1", {}, "v1beta"),
        ("gemini-live-1", {"api_version": "v1alpha"}, "v1alpha"),
        ("gemini-live-1", {"http_options": types.HttpOptions(api_version="v1alpha")}, "v1alpha"),
        # not supported by this model: dropped, so it stays on v1beta
        ("gemini-live-1", {"enable_affective_dialog": True}, "v1beta"),
    ],
)
async def test_connect_api_version_follows_the_model(
    monkeypatch: pytest.MonkeyPatch, model: str, options: dict[str, Any], expected: str | None
) -> None:
    from livekit.plugins.google.realtime import realtime_api

    seen: list[types.HttpOptions] = []
    real_client = realtime_api.GenAIClient

    def _client(**kwargs: Any) -> Any:
        seen.append(kwargs["http_options"])
        return real_client(**kwargs)

    monkeypatch.setattr(realtime_api, "GenAIClient", _client)
    async with _make_session(monkeypatch, model=model, **options):
        pass

    assert seen[0].api_version == expected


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
        session._has_connected = True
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
        session._handle_tool_calls(_lookup_call())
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
        session._handle_tool_calls(_lookup_call())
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
        ("gemini-live-1", False, types.ThinkingLevel.LOW, True),
        ("gemini-live-1", False, types.ThinkingLevel.MINIMAL, False),
        ("gemini-live-1", True, types.ThinkingLevel.LOW, False),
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


@pytest.mark.parametrize(
    "update",
    [{"voice": "Kore"}, {"temperature": 0.2}, {"tool_behavior": types.Behavior.BLOCKING}],
)
async def test_a_model_options_update_reconnects_its_sessions(
    monkeypatch: pytest.MonkeyPatch, update: dict[str, object]
) -> None:
    """The connection holds these options, so a session takes them only by reconnecting."""
    async with _make_session(monkeypatch, tool_behavior=types.Behavior.NON_BLOCKING) as session:
        session._realtime_model.update_options(**update)  # type: ignore[arg-type]

        ((name, value),) = update.items()
        assert getattr(session._opts, name) == value
        assert session._session_should_close.is_set()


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
async def test_gemini_live_1_background_reasoning_sends_no_scheduling(
    monkeypatch: pytest.MonkeyPatch,
    thinking_level: types.ThinkingLevel | None,
    reply_required: bool,
    scheduling: types.FunctionResponseScheduling | None,
) -> None:
    """Above MINIMAL thinking, gemini-live-1 closes with 1007 on any `scheduling` value."""
    async with _make_connected_session(
        monkeypatch,
        model="gemini-live-1",
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
        tool_response_scheduling=types.FunctionResponseScheduling.WHEN_IDLE,
    ) as session:
        # past the initial chat context, which gemini-live-1 drops
        session._history_seeded = True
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


async def test_gemini_live_1_background_reasoning_rejects_tool_calls_without_scheduling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The error sent back for a call made under tool_choice='none' carries no scheduling either."""
    async with _make_connected_session(
        monkeypatch,
        model="gemini-live-1",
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


async def test_model_update_options_warns_when_background_reasoning_ignores_scheduling(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async with _make_session(
        monkeypatch,
        model="gemini-live-1",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH),
    ) as session:
        with caplog.at_level(logging.WARNING):
            session._realtime_model.update_options(
                tool_response_scheduling=types.FunctionResponseScheduling.SILENT
            )

    assert len([r for r in caplog.records if "rejects scheduling" in r.message]) == 1


def test_gemini_live_1_rejects_thinking_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """The server closes the session with 1007 on connect: "use thinking level instead"."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    with pytest.raises(ValueError, match="does not support thinking_budget"):
        RealtimeModel(
            model="gemini-live-1", thinking_config=types.ThinkingConfig(thinking_budget=2048)
        )


@pytest.mark.parametrize(
    ("thinking_level", "raises"),
    [(types.ThinkingLevel.LOW, True), (types.ThinkingLevel.MINIMAL, False), (None, False)],
)
def test_gemini_live_1_rejects_blocking_tools_above_minimal_thinking(
    monkeypatch: pytest.MonkeyPatch, thinking_level: types.ThinkingLevel | None, raises: bool
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    options: dict[str, Any] = {
        "model": "gemini-live-1",
        "thinking_config": types.ThinkingConfig(thinking_level=thinking_level),
        "tool_behavior": types.Behavior.BLOCKING,
    }

    if raises:
        with pytest.raises(ValueError, match="does not support tool_behavior=BLOCKING"):
            RealtimeModel(**options)
    else:
        RealtimeModel(**options)


async def test_gemini_live_1_ignores_blocking_update_above_minimal_thinking(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async with _make_session(
        monkeypatch,
        model="gemini-live-1",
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
        session._handle_tool_calls(_lookup_call())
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


class _ScriptedSocket:
    """Feeds server messages to the receive loop."""

    def __init__(self) -> None:
        self.incoming: asyncio.Queue[types.LiveServerMessage] = asyncio.Queue()

    async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
        while True:
            yield await self.incoming.get()
            # the loop asks for the next message once it has handled this one
            self.incoming.task_done()


@asynccontextmanager
async def _receiving(
    monkeypatch: pytest.MonkeyPatch, behavior: types.Behavior
) -> AsyncIterator[tuple[RealtimeSession, Callable[..., Awaitable[None]]]]:
    """A session reading from a socket; `send(*messages)` returns once they are handled."""
    async with _make_session(monkeypatch, tool_behavior=behavior) as session:
        socket = _ScriptedSocket()
        session._active_session = socket  # type: ignore[assignment]
        task = asyncio.create_task(session._recv_task(socket))  # type: ignore[arg-type]

        async def send(*messages: types.LiveServerMessage) -> None:
            for message in messages:
                socket.incoming.put_nowait(message)
            await asyncio.wait_for(socket.incoming.join(), 1)

        try:
            yield session, send
        finally:
            await utils.aio.cancel_and_wait(task)
            session._active_session = None


def _speech(seconds: float = 0.1, text: str | None = None) -> types.LiveServerMessage:
    pcm = b"\x00\x01" * round(24000 * seconds)
    return types.LiveServerMessage(
        server_content=types.LiveServerContent(
            model_turn=types.Content(
                parts=[types.Part(inline_data=types.Blob(data=pcm, mime_type="audio/pcm"))]
            ),
            output_transcription=types.Transcription(text=text) if text else None,
        )
    )


async def test_speech_after_a_tool_call_stays_in_its_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """gemini-4-live sends the call mid-sentence and the rest of the sentence after it. As a
    generation of its own, that rest would read as a barge-in on the sentence."""
    async with _receiving(monkeypatch, types.Behavior.NON_BLOCKING) as (session, send):
        generations: list[llm.GenerationCreatedEvent] = []
        session.on("generation_created", generations.append)
        await send(_speech(text="You're welcome,"))
        events = _record(session, "input_speech_started", "generation_created")
        await send(
            types.LiveServerMessage(tool_call=_lookup_call()),
            _speech(text=" goodbye!"),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True, turn_complete=True)
            ),
        )

        assert events == []
        assert await _drain_generation(generations[0]) == (
            "You're welcome, goodbye!",
            2,
            ["lookup"],
        )
        message, call = session.chat_ctx.items
        assert message.type == "message" and message.text_content == "You're welcome, goodbye!"
        assert call.type == "function_call" and call.call_id == "call-1"


async def test_a_transcript_tail_after_a_tool_generation_ends_opens_no_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """generation_complete ends a tool call's generation, and the sentence's transcript can
    lag behind it until turn_complete."""
    async with _receiving(monkeypatch, types.Behavior.NON_BLOCKING) as (session, send):
        await send(
            _speech(text="Let me"),
            types.LiveServerMessage(tool_call=_lookup_call()),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True)
            ),
        )
        events = _record(session, "input_speech_started", "generation_created")
        await send(
            types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    output_transcription=types.Transcription(text=" check.")
                )
            ),
            types.LiveServerMessage(server_content=types.LiveServerContent(turn_complete=True)),
        )

        assert events == []


async def test_a_transcript_tail_ends_with_its_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool call's turn left open by a dropped connection sends no more tail, so the next
    connection's transcript opens a reply."""
    async with _make_session(monkeypatch, tool_behavior=types.Behavior.NON_BLOCKING) as session:
        first = _ScriptedSocket()
        session._active_session = first  # type: ignore[assignment]
        task = asyncio.create_task(session._recv_task(first))  # type: ignore[arg-type]
        first.incoming.put_nowait(types.LiveServerMessage(tool_call=_lookup_call()))
        first.incoming.put_nowait(
            types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True)
            )
        )
        await asyncio.wait_for(first.incoming.join(), 1)
        await utils.aio.cancel_and_wait(task)

        events = _record(session, "generation_created")
        second = _ScriptedSocket()
        session._active_session = second  # type: ignore[assignment]
        task = asyncio.create_task(session._recv_task(second))  # type: ignore[arg-type]
        second.incoming.put_nowait(
            types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    output_transcription=types.Transcription(text="I found")
                )
            )
        )
        await asyncio.wait_for(second.incoming.join(), 1)
        await utils.aio.cancel_and_wait(task)
        session._active_session = None

        assert events == ["generation_created"]


async def test_a_call_synced_while_its_generation_is_open_is_kept_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool runs while its sentence plays, so a sync can bring the framework's copy of the
    call before the generation ends."""
    async with _receiving(monkeypatch, types.Behavior.NON_BLOCKING) as (session, send):
        await send(_speech(), types.LiveServerMessage(tool_call=_lookup_call()))
        await session.update_chat_ctx(
            llm.ChatContext([llm.FunctionCall(call_id="call-1", name="lookup", arguments="{}")])
        )
        await send(
            types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True, turn_complete=True)
            )
        )

        calls = [item for item in session.chat_ctx.items if item.type == "function_call"]
        assert [call.call_id for call in calls] == ["call-1"]


@pytest.mark.parametrize("behavior", [types.Behavior.BLOCKING, types.Behavior.NON_BLOCKING])
async def test_a_tool_call_without_a_marker_ends_its_generation_once_its_speech_has_played(
    monkeypatch: pytest.MonkeyPatch, behavior: types.Behavior
) -> None:
    """The server ends a blocking call's turn only after the results, which the agent sends
    once the speech has played. Audio that arrives later plays after the audio before it."""
    async with _receiving(monkeypatch, behavior) as (session, send):
        await send(_speech(1.0), types.LiveServerMessage(tool_call=_lookup_call()))
        gen = session._current_generation
        assert gen is not None
        await asyncio.sleep(1.25)
        await send(_speech(1.0))

        await asyncio.sleep(1.2)
        assert not gen._done
        await asyncio.sleep(0.2)
        assert gen._done and gen.audio_ch.closed

        # the reply to the results opens a generation of its own
        await send(_speech())
        assert session._current_generation is not gen


async def test_a_tool_call_sent_with_the_turn_complete_that_ends_it_is_delivered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _receiving(monkeypatch, types.Behavior.NON_BLOCKING) as (session, send):
        generations: list[llm.GenerationCreatedEvent] = []
        session.on("generation_created", generations.append)
        await send(_speech(text="Bye."))
        await send(
            types.LiveServerMessage(
                tool_call=_lookup_call(),
                server_content=types.LiveServerContent(turn_complete=True),
            )
        )

        assert await _drain_generation(generations[0]) == ("Bye.", 1, ["lookup"])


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
        if kwargs.get("text"):
            self.sent.append(("text", kwargs["text"]))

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
    model: str = "gemini-2.5-flash-native-audio-preview-12-2025",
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
        session = RealtimeModel(model=model).session()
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
    """Text sent as client content turns, or as realtime text (one entry each)."""
    return [
        [p.text for c in turns for p in c.parts]  # type: ignore[attr-defined]
        if kind == "content"
        else [turns]  # type: ignore[list-item]
        for kind, turns in sent
        if kind in ("content", "text")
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


async def test_gemini_live_1_takes_no_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gemini Live 1 has no history_config and rejects model-role turns in client content."""
    async with _make_session(monkeypatch, model="gemini-live-1") as session:
        capabilities = session._realtime_model.capabilities
        assert capabilities.mutable_chat_context is False
        assert capabilities.mutable_instructions is False
        assert session._build_connect_config().history_config is None


async def test_gemini_live_1_drops_the_initial_chat_ctx(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ctx = llm.ChatContext.empty()
    ctx.add_message(role="user", content="hello")
    ctx.add_message(role="assistant", content="hi")

    with caplog.at_level(logging.WARNING):
        async with _connected_session(
            monkeypatch, handle=None, pending=ctx, model="gemini-live-1"
        ) as (
            session,
            fake,
        ):
            assert fake.sent == []
            assert session._pending_chat_ctx is None
    assert any("does not support initial chat history" in r.message for r in caplog.records)


async def test_gemini_live_1_sends_new_user_input_only(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """User input (e.g. generate_reply(user_input=...)) still reaches a model without history."""
    async with _make_connected_session(monkeypatch, model="gemini-live-1") as session:
        history = session.chat_ctx.copy()
        history.add_message(role="user", content="earlier question")
        await session.update_chat_ctx(history)
        assert await _drain_sent(session) == [], "the history is dropped, not sent as input"

        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="assistant", content="earlier answer")
        chat_ctx.add_message(role="user", content="what's the weather?")
        with caplog.at_level(logging.WARNING):
            await session.update_chat_ctx(chat_ctx)

        sent = [m for m in await _drain_sent(session) if isinstance(m, types.LiveClientContent)]
        assert len(sent) == 1
        assert [(t.role, t.parts[0].text) for t in sent[0].turns or [] if t.parts] == [
            ("user", "what's the weather?")
        ]
    assert any("only new user messages are sent" in r.message for r in caplog.records)


class _FailingLiveSession(_FakeLiveSession):
    """A socket that drops on the first client content it's asked to send."""

    async def send_client_content(self, *, turns: object, turn_complete: bool) -> None:
        raise ConnectionError("socket dropped")

    async def send_realtime_input(self, **kwargs: object) -> None:
        if kwargs.get("text"):
            raise ConnectionError("socket dropped")


@asynccontextmanager
async def _live_1_session(
    monkeypatch: pytest.MonkeyPatch, gate: asyncio.Event, *, fail_first_send: bool = False
) -> AsyncIterator[tuple[RealtimeSession, list[_FakeLiveSession]]]:
    """A gemini-live-1 session that opens a new fake socket per connection, once `gate` is set."""
    from google.genai.live import AsyncLive

    sockets: list[_FakeLiveSession] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        await gate.wait()
        sockets.append(
            _FailingLiveSession() if fail_first_send and not sockets else _FakeLiveSession()
        )
        yield sockets[-1]

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(
        model="gemini-live-1", conn_options=APIConnectOptions(retry_interval=0.01)
    ).session()
    try:
        yield session, sockets
    finally:
        await session.aclose()


async def _settle(session: RealtimeSession, sockets: list[_FakeLiveSession], n: int) -> None:
    while len(sockets) < n or session._active_session is not sockets[-1]:
        await asyncio.sleep(0.01)
    # let the send task drain the queued events onto the fake socket
    await asyncio.sleep(0.05)


async def test_gemini_live_1_sends_input_queued_before_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """User input added while the socket opens goes out; the history before it does not."""
    gate = asyncio.Event()
    async with _live_1_session(monkeypatch, gate) as (session, sockets):
        history = llm.ChatContext.empty()
        history.add_message(role="user", content="earlier question")
        history.add_message(role="assistant", content="earlier answer")
        await session.update_chat_ctx(history)

        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        await session.update_chat_ctx(chat_ctx)
        fut = session.generate_reply()

        gate.set()
        await _settle(session, sockets, 1)
        fut.cancel()
        # the reply carries the input it answers, as when connected
        assert _texts(sockets[0].sent) == [["where is my order?"]]


async def test_gemini_live_1_sends_input_a_tool_change_restart_discarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restart before the queued user input is sent: the fresh connection still gets it."""

    gate = asyncio.Event()
    gate.set()
    async with _live_1_session(monkeypatch, gate) as (session, sockets):
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _settle(session, sockets, 1)

        # as the reply task does: the input, the reply's tools, then the reply
        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        await session.update_chat_ctx(chat_ctx)
        session._mark_restart_needed()
        fut = session.generate_reply()

        await _settle(session, sockets, 2)
        fut.cancel()
        assert _texts(sockets[0].sent) == []
        # the reply carries the input it answers
        assert _texts(sockets[1].sent) == [["where is my order?"]]


async def test_gemini_live_1_input_during_a_restart_is_sent_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Input added after a restart is asked for, while the old socket is still open."""

    gate = asyncio.Event()
    gate.set()
    async with _live_1_session(monkeypatch, gate) as (session, sockets):
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _settle(session, sockets, 1)

        session._mark_restart_needed()
        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        await session.update_chat_ctx(chat_ctx)
        fut = session.generate_reply()

        await _settle(session, sockets, 2)
        fut.cancel()
        assert _texts(sockets[0].sent) == []
        # still queued when the reply is asked for, so the reply carries it
        assert _texts(sockets[1].sent) == [["where is my order?"]]


async def test_gemini_live_1_warns_once_about_the_dropped_history(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Each fresh connect drops the conversation so far; the warning is for the first only."""

    gate = asyncio.Event()
    gate.set()
    async with _live_1_session(monkeypatch, gate) as (session, sockets):
        history = llm.ChatContext.empty()
        history.add_message(role="user", content="earlier question")
        with caplog.at_level(logging.WARNING):
            await session.update_chat_ctx(history)
            await _settle(session, sockets, 1)
            for n in (2, 3):
                session._mark_restart_needed()
                await _settle(session, sockets, n)

        warnings = [r for r in caplog.records if "does not support initial" in r.message]
        assert len(warnings) == 1


async def test_gemini_live_1_input_cancelled_mid_send_reaches_the_next_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restart cancels a send in flight; the fresh connection still gets the input."""
    from google.genai.live import AsyncLive

    class _StuckSession(_FakeLiveSession):
        async def send_client_content(self, *, turns: object, turn_complete: bool) -> None:
            await asyncio.Event().wait()

    sockets: list[_FakeLiveSession] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        sockets.append(_StuckSession() if not sockets else _FakeLiveSession())
        yield sockets[-1]

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(
        model="gemini-live-1", conn_options=APIConnectOptions(retry_interval=0.01)
    ).session()
    try:
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _settle(session, sockets, 1)
        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        await session.update_chat_ctx(chat_ctx)
        await asyncio.sleep(0.05)  # the send is now stuck on the first socket

        session._mark_restart_needed()
        await _settle(session, sockets, 2)
        assert _texts(sockets[1].sent) == [["where is my order?"]]
    finally:
        await session.aclose()


async def test_gemini_live_1_caller_handle_still_sends_new_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller's handle restores the server's history, but input added before the connect is
    new to it, and goes out ahead of the reply request."""
    from google.genai.live import AsyncLive

    gate = asyncio.Event()
    sockets: list[_FakeLiveSession] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        await gate.wait()
        sockets.append(_FakeLiveSession())
        yield sockets[-1]

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(
        model="gemini-live-1", session_resumption=types.SessionResumptionConfig(handle="h")
    ).session()
    try:
        history = llm.ChatContext.empty()
        history.add_message(role="user", content="earlier question")
        await session.update_chat_ctx(history)
        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        await session.update_chat_ctx(chat_ctx)
        fut = session.generate_reply()

        gate.set()
        await _settle(session, sockets, 1)
        fut.cancel()
        # the reply carries the input it answers, as when connected
        assert _texts(sockets[0].sent) == [["where is my order?"]]
    finally:
        await session.aclose()


async def test_gemini_live_1_input_taken_as_a_restart_replaces_the_queue_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The send task takes the input, then waits on the lock while a restart swaps the queue:
    the input still reaches the next socket."""

    @llm.function_tool
    async def lookup_order() -> str:
        """Look up the order."""
        return "shipped"

    gate = asyncio.Event()
    gate.set()
    async with _live_1_session(monkeypatch, gate) as (session, sockets):
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _settle(session, sockets, 1)

        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        await session.update_chat_ctx(chat_ctx)
        await session._session_lock.acquire()
        try:
            await asyncio.sleep(0.01)  # the send task takes the input and waits on the lock
            session._tools = llm.ToolContext([lookup_order])
            session._mark_restart_needed()
        finally:
            session._session_lock.release()

        await _settle(session, sockets, 2)
        assert _texts(sockets[0].sent) == []
        assert _texts(sockets[1].sent) == [["where is my order?"]]


async def test_gemini_live_1_resume_sends_a_tool_result_the_server_never_got(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A result drained by an error restart answers a call still open: the resume sends it."""
    opened = _scripted_connect(monkeypatch, [])
    session = RealtimeModel(model="gemini-live-1").session()
    try:
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _wait_for_socket(opened, 1)
        session._session_resumption_handle = "resume-1"
        # call_1 was made before the handle, call_2 after: the resumed session only has call_1
        session._open_call_ids |= {"call_1", "call_2"}
        session._chat_ctx.items.append(
            llm.FunctionCall(call_id="call_1", name="book", arguments="{}")
        )
        session._resumption_chat_ctx = session.chat_ctx.copy()
        session._chat_ctx.items.append(
            llm.FunctionCall(call_id="call_2", name="cancel", arguments="{}")
        )
        for call_id, output in (("call_1", "booked"), ("call_2", "cancelled")):
            session._chat_ctx.items.append(
                llm.FunctionCallOutput(call_id=call_id, name="t", output=output, is_error=False)
            )

        session._mark_restart_needed(on_error=True)
        await _wait_for_socket(opened, 2)
        assert _tool_responses(opened[1].sent) == ["call_1"]
    finally:
        await session.aclose()


async def test_gemini_live_1_resume_restores_a_call_made_while_its_speech_plays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A handle can land after a call arrives but before its generation ends."""
    opened = _scripted_connect(monkeypatch, [])
    session = RealtimeModel(model="gemini-live-1").session()
    try:
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _wait_for_socket(opened, 1)
        session._start_new_generation()
        session._handle_tool_calls(
            types.LiveServerToolCall(
                function_calls=[types.FunctionCall(id="call_1", name="book", args={})]
            )
        )
        session._session_resumption_handle = "resume-1"
        session._resumption_chat_ctx = session.chat_ctx.copy()
        session._chat_ctx.items.append(
            llm.FunctionCallOutput(call_id="call_1", name="book", output="booked", is_error=False)
        )

        session._mark_restart_needed(on_error=True)
        await _wait_for_socket(opened, 2)
        assert _tool_responses(opened[1].sent) == ["call_1"]
    finally:
        await session.aclose()


async def test_gemini_live_1_instructions_while_reconnecting_keep_the_handle(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Instructions can't change mid-session; a reconnect with a handle must not go fresh for
    them and lose the conversation, as it doesn't while connected."""
    async with _make_session(monkeypatch, model="gemini-live-1") as session:
        session._session_resumption_handle = "resume-1"
        session._has_connected = True
        with caplog.at_level(logging.WARNING):
            await session.update_instructions("be brief")

        assert not session._fresh_session_needed
        assert any("can't change instructions" in r.message for r in caplog.records)


async def test_gemini_live_1_input_after_go_away_reaches_the_next_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a GoAway the old sender may take the input off the queue; the next one sends it."""
    gate = asyncio.Event()
    gate.set()
    async with _live_1_session(monkeypatch, gate) as (session, sockets):
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _settle(session, sockets, 1)

        session._handle_go_away(types.LiveServerGoAway())
        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        await session.update_chat_ctx(chat_ctx)
        fut = session.generate_reply()

        await _settle(session, sockets, 2)
        fut.cancel()
        assert _texts(sockets[0].sent) == []
        # still queued when the reply is asked for, so the reply carries it
        assert _texts(sockets[1].sent) == [["where is my order?"]]


async def test_gemini_live_1_resends_input_a_failed_send_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The socket drops while sending the input; with no handle, the fresh one gets it."""
    gate = asyncio.Event()
    gate.set()
    async with _live_1_session(monkeypatch, gate, fail_first_send=True) as (session, sockets):
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _settle(session, sockets, 1)

        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        await session.update_chat_ctx(chat_ctx)
        fut = session.generate_reply()

        await _settle(session, sockets, 2)
        fut.cancel()
        # the reply request carrying the input goes to the fresh socket, once
        assert _texts(sockets[1].sent) == [["where is my order?"]]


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


@pytest.mark.parametrize("model", ["gemini-live-1"])
@pytest.mark.parametrize("missed", [False, True])
async def test_resumed_session_sends_input_from_the_restart_before_its_reply(
    monkeypatch: pytest.MonkeyPatch, model: str, missed: bool
) -> None:
    """Input queued after an error restart is requested, with the reply request behind it, goes
    out once and ahead of the request; the resume sync must not queue it again after. Input the
    handle missed (`missed`: a send that failed) goes out before both."""
    from google.genai.live import AsyncLive

    class _TurnSession(_FakeLiveSession):
        async def send_client_content(self, *, turns: object, turn_complete: bool) -> None:
            texts = [p.text for c in turns for p in c.parts]  # type: ignore[attr-defined]
            self.sent.append(("content", (texts, turn_complete)))

    sockets = [_TurnSession(), _TurnSession()]
    opened: list[_FakeLiveSession] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        fake = sockets[len(opened)]
        opened.append(fake)
        yield fake

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(model=model).session()
    try:
        history = llm.ChatContext.empty()
        history.add_message(role="user", content="hello")
        await session.update_chat_ctx(history)
        await _wait_for_socket(opened, 1)
        session._session_resumption_handle = "resume-1"
        session._resumption_chat_ctx = session.chat_ctx.copy()
        if missed:
            # known to the session, but neither queued nor covered by the handle; a failed
            # send marks it as input the server may not have received
            missed_msg = session._chat_ctx.add_message(role="user", content="my name is Ada")
            session._live_input_ids.add(missed_msg.id)

        # the old socket is still active when the input arrives
        session._mark_restart_needed(on_error=True)
        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        await session.update_chat_ctx(chat_ctx)
        fut = session.generate_reply()

        await _wait_for_socket(opened, 2)
        fut.cancel()
        assert opened[1].sent == [
            *([("content", (["my name is Ada"], False))] if missed else []),
            # still queued when the reply is asked for, so the reply carries it
            ("text", "where is my order?"),
        ]
    finally:
        await session.aclose()


async def test_fresh_session_after_go_away_sends_queued_input_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A GoAway keeps the queue for the next socket; a fresh one must not also send it."""
    async with _two_sockets(monkeypatch, model="gemini-live-1") as (session, opened, _):
        session._session_resumption_handle = None
        history = llm.ChatContext.empty()
        history.add_message(role="user", content="hello")
        await session.update_chat_ctx(history)
        await _wait_for_socket(opened, 1)

        session._handle_go_away(types.LiveServerGoAway())
        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        await session.update_chat_ctx(chat_ctx)

        await _wait_for_socket(opened, 2)
        assert _texts(opened[1].sent) == [["where is my order?"]]


async def test_handle_after_a_fresh_connect_does_not_claim_the_carried_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fresh replay leaves queued input to the queue; a handle can't claim it before."""
    from google.genai.live import AsyncLive

    class _HandleFirst(_FakeLiveSession):
        """Sends a handle before any of the client's content goes out."""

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

    second = _HandleFirst()
    sockets: list[_FakeLiveSession] = [_FakeLiveSession(), second]
    opened: list[_FakeLiveSession] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        fake = sockets[len(opened)]
        opened.append(fake)
        yield fake

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(model="gemini-live-1").session()
    try:
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _wait_for_socket(opened, 1)
        session._handle_go_away(types.LiveServerGoAway())
        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        await session.update_chat_ctx(chat_ctx)

        while session._session_resumption_handle != "resume-2":
            await asyncio.sleep(0.01)
        assert session._resumption_chat_ctx is not None
        assert [m.text_content for m in session._resumption_chat_ctx.messages()] == []
        second.gate.set()
    finally:
        await session.aclose()


async def test_input_added_while_reconnecting_goes_after_the_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A GoAway keeps the queue (a message and its reply request); a message typed during
    the reconnect is newer, so the next socket gets it after them."""
    from google.genai.live import AsyncLive

    gate = asyncio.Event()
    sockets: list[_FakeLiveSession] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        if sockets:
            await gate.wait()
        sockets.append(_FakeLiveSession())
        yield sockets[-1]

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(model="gemini-live-1").session()
    try:
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _wait_for_socket(sockets, 1)
        session._handle_go_away(types.LiveServerGoAway())
        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="first")
        await session.update_chat_ctx(chat_ctx)
        fut = session.generate_reply()
        while session._active_session is not None:
            await asyncio.sleep(0.01)

        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="second")
        await session.update_chat_ctx(chat_ctx)
        gate.set()
        await _wait_for_socket(sockets, 2)
        fut.cancel()
        # the reply carries the input still queued with it
        assert _texts(sockets[1].sent) == [["first"], ["second"]]
    finally:
        await session.aclose()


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
    monkeypatch: pytest.MonkeyPatch, *, model: NotGivenOr[str] = NOT_GIVEN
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
    session = RealtimeModel(model=model).session()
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


async def test_session_resumption_config_omitted_when_handle_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SessionResumptionConfig must not be passed with handle=None on initial connect (issue #5102)."""
    from google.genai._live_converters import _LiveConnectParameters_to_mldev
    from google.genai.live import AsyncLive

    passed_configs: list[types.LiveConnectConfig] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        if "config" in kwargs and isinstance(kwargs["config"], types.LiveConnectConfig):
            passed_configs.append(kwargs["config"])
        yield _FakeLiveSession()

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel().session()
    try:
        while session._active_session is None:
            await asyncio.sleep(0.01)
        assert len(passed_configs) == 1
        assert passed_configs[0].session_resumption is None

        # Verify wire setup payload has no sessionResumption
        params = types.LiveConnectParameters(
            model="gemini-2.5-flash-native-audio-preview-12-2025",
            config=passed_configs[0],
        ).model_dump(exclude_none=True)
        setup = _LiveConnectParameters_to_mldev(session._client, params).get("setup", {})
        assert "sessionResumption" not in setup
    finally:
        await session.aclose()


async def test_session_resumption_config_included_when_handle_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SessionResumptionConfig must be passed when a resumption handle is present."""
    from google.genai._live_converters import _LiveConnectParameters_to_mldev
    from google.genai.live import AsyncLive

    passed_configs: list[types.LiveConnectConfig] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        if "config" in kwargs and isinstance(kwargs["config"], types.LiveConnectConfig):
            passed_configs.append(kwargs["config"])
        yield _FakeLiveSession()

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(
        session_resumption=types.SessionResumptionConfig(handle="handle-123")
    ).session()
    try:
        while session._active_session is None:
            await asyncio.sleep(0.01)
        assert len(passed_configs) == 1
        assert passed_configs[0].session_resumption is not None
        assert passed_configs[0].session_resumption.handle == "handle-123"

        # Verify wire setup payload has handle
        params = types.LiveConnectParameters(
            model="gemini-2.5-flash-native-audio-preview-12-2025",
            config=passed_configs[0],
        ).model_dump(exclude_none=True)
        setup = _LiveConnectParameters_to_mldev(session._client, params).get("setup", {})
        assert setup.get("sessionResumption") == {"handle": "handle-123"}
    finally:
        await session.aclose()


async def test_session_resumption_transparent_omitted_on_gemini_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transparent resumption is unsupported on Gemini Developer API and must not be forwarded."""
    from google.genai._live_converters import _LiveConnectParameters_to_mldev
    from google.genai.live import AsyncLive

    passed_configs: list[types.LiveConnectConfig] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        if "config" in kwargs and isinstance(kwargs["config"], types.LiveConnectConfig):
            passed_configs.append(kwargs["config"])
        yield _FakeLiveSession()

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(
        session_resumption=types.SessionResumptionConfig(transparent=True)
    ).session()
    try:
        while session._active_session is None:
            await asyncio.sleep(0.01)
        assert len(passed_configs) == 1
        assert passed_configs[0].session_resumption is None

        # Verify wire setup payload does not raise ValueError and omits sessionResumption
        params = types.LiveConnectParameters(
            model="gemini-2.5-flash-native-audio-preview-12-2025",
            config=passed_configs[0],
        ).model_dump(exclude_none=True)
        setup = _LiveConnectParameters_to_mldev(session._client, params).get("setup", {})
        assert "sessionResumption" not in setup
    finally:
        await session.aclose()


async def test_session_resumption_transparent_forwarded_on_vertex_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transparent resumption is supported in Vertex AI mode and must be forwarded."""
    from google.genai._live_converters import _LiveConnectParameters_to_vertex
    from google.genai.live import AsyncLive

    passed_configs: list[types.LiveConnectConfig] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        if "config" in kwargs and isinstance(kwargs["config"], types.LiveConnectConfig):
            passed_configs.append(kwargs["config"])
        yield _FakeLiveSession()

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(
        model="gemini-live-2.5-flash-native-audio",
        vertexai=True,
        project="test-project",
        location="us-central1",
        session_resumption=types.SessionResumptionConfig(transparent=True),
    ).session()
    try:
        while session._active_session is None:
            await asyncio.sleep(0.01)
        assert len(passed_configs) == 1
        assert passed_configs[0].session_resumption is not None
        assert passed_configs[0].session_resumption.transparent is True

        # Verify wire setup payload contains transparent sessionResumption
        params = types.LiveConnectParameters(
            model="gemini-live-2.5-flash-native-audio",
            config=passed_configs[0],
        ).model_dump(exclude_none=True)
        setup = _LiveConnectParameters_to_vertex(session._client, params).get("setup", {})
        assert setup.get("sessionResumption") == {"transparent": True}
    finally:
        await session.aclose()


async def test_empty_session_resumption_config_is_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit empty SessionResumptionConfig() must be omitted to prevent code 1008 rejection."""
    from google.genai._live_converters import _LiveConnectParameters_to_mldev
    from google.genai.live import AsyncLive

    passed_configs: list[types.LiveConnectConfig] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        if "config" in kwargs and isinstance(kwargs["config"], types.LiveConnectConfig):
            passed_configs.append(kwargs["config"])
        yield _FakeLiveSession()

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(session_resumption=types.SessionResumptionConfig()).session()
    try:
        while session._active_session is None:
            await asyncio.sleep(0.01)
        assert len(passed_configs) == 1
        assert passed_configs[0].session_resumption is None

        # Verify wire setup payload has no sessionResumption
        params = types.LiveConnectParameters(
            model="gemini-2.5-flash-native-audio-preview-12-2025",
            config=passed_configs[0],
        ).model_dump(exclude_none=True)
        setup = _LiveConnectParameters_to_mldev(session._client, params).get("setup", {})
        assert "sessionResumption" not in setup
    finally:
        await session.aclose()


async def test_empty_session_resumption_config_is_forwarded_on_vertex_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit empty SessionResumptionConfig() must be preserved on Vertex AI to opt into resumption."""
    from google.genai._live_converters import _LiveConnectParameters_to_vertex
    from google.genai.live import AsyncLive

    passed_configs: list[types.LiveConnectConfig] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        if "config" in kwargs and isinstance(kwargs["config"], types.LiveConnectConfig):
            passed_configs.append(kwargs["config"])
        yield _FakeLiveSession()

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(
        model="gemini-live-2.5-flash-native-audio",
        vertexai=True,
        project="test-project",
        location="us-central1",
        session_resumption=types.SessionResumptionConfig(),
    ).session()
    try:
        while session._active_session is None:
            await asyncio.sleep(0.01)
        assert len(passed_configs) == 1
        assert passed_configs[0].session_resumption is not None
        assert passed_configs[0].session_resumption.handle is None
        assert passed_configs[0].session_resumption.transparent is None

        # Verify wire setup payload contains sessionResumption object for Vertex opt-in
        params = types.LiveConnectParameters(
            model="gemini-live-2.5-flash-native-audio",
            config=passed_configs[0],
        ).model_dump(exclude_none=True)
        setup = _LiveConnectParameters_to_vertex(session._client, params).get("setup", {})
        assert "sessionResumption" in setup
    finally:
        await session.aclose()


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gemini-3.8-live", types.Behavior.NON_BLOCKING),
        ("gemini-3.8-live-extended-thinking", types.Behavior.NON_BLOCKING),
        ("gemini-4-live", types.Behavior.NON_BLOCKING),
        ("gemini-live-1", types.Behavior.NON_BLOCKING),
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


_WIDTH, _HEIGHT, _FPS, _SAMPLE_RATE = 64, 96, 24, 24000


@functools.cache
def _fragmented_mp4_chunks(seconds: float = 2.0, peak: int = 8000) -> tuple[bytes, ...]:
    """An H.264 + AAC stream cut the way Gemini Live sends it: the init segment, then one
    `moof`/`mdat` pair per chunk. Its audio is a tone (speech) unless `peak` is 0 (idle)."""
    out = io.BytesIO()
    container = av.open(
        out,
        mode="w",
        format="mp4",
        options={"movflags": "frag_keyframe+empty_moov+default_base_moof+frag_every_frame"},
    )
    video = container.add_stream("libx264", rate=_FPS)
    video.width, video.height, video.pix_fmt = _WIDTH, _HEIGHT, "yuv420p"
    audio = container.add_stream("aac", rate=_SAMPLE_RATE)
    audio.layout = "mono"

    tone = (np.sin(np.arange(_SAMPLE_RATE // _FPS) / 4) * peak).astype(np.int16)
    for i in range(int(seconds * _FPS)):
        image = np.full((_HEIGHT, _WIDTH, 3), i * 8 % 256, dtype=np.uint8)
        for packet in video.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
            container.mux(packet)
        samples = av.AudioFrame.from_ndarray(tone[None, :], format="s16", layout="mono")
        samples.sample_rate = _SAMPLE_RATE
        samples.pts = i * len(tone)
        samples.time_base = Fraction(1, _SAMPLE_RATE)
        for packet in audio.encode(samples):
            container.mux(packet)
    for stream in (video, audio):
        for packet in stream.encode():
            container.mux(packet)
    container.close()

    data = out.getvalue()
    chunks: list[bytes] = []
    start = offset = 0
    while offset < len(data):
        size, box = struct.unpack(">I4s", data[offset : offset + 8])
        offset += size
        if box in (b"moov", b"mdat"):
            chunks.append(data[start:offset])
            start = offset
    return tuple(chunks)


def _video_message(chunk: bytes) -> types.LiveServerMessage:
    return types.LiveServerMessage(
        server_content=types.LiveServerContent(
            model_turn=types.Content(
                parts=[types.Part(inline_data=types.Blob(data=chunk, mime_type="video/mp4"))]
            )
        )
    )


class _FakeAvatar:
    def __init__(self) -> None:
        self.frames: list[rtc.VideoFrame | rtc.AudioFrame] = []
        self.muted = False

    def _push_frame(self, frame: rtc.VideoFrame | rtc.AudioFrame) -> None:
        self.frames.append(frame)

    def _set_audio_muted(self, muted: bool) -> None:
        self.muted = muted

    def _on_model_sessions_closed(self) -> None:
        pass


@asynccontextmanager
async def _avatar_session(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[RealtimeSession]:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(
        model="gemini-3.8-live", avatar_config=types.AvatarConfig(avatar_name="Kira")
    )
    session = model.session()
    session._msg_ch.close()
    await utils.aio.cancel_and_wait(session._main_atask)
    session._avatar_decoder = AvatarStreamDecoder(
        on_video=session._on_avatar_video,
        on_audio=session._on_avatar_audio,
        on_error=session._on_avatar_decoder_error,
    )
    try:
        yield session
    finally:
        await session.aclose()


def _live_1_high(**options: Any) -> dict[str, Any]:
    return {
        "model": "gemini-live-1",
        "thinking_config": types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH),
        **options,
    }


async def test_gemini_live_1_transcript_tail_after_generation_complete_stays_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transcript chunk that lags past generation_complete, with no speech after it, is the
    tail of what was said: dropped as on other models, not a message of its own."""
    _scripted_connect(
        monkeypatch,
        [
            types.LiveServerMessage(
                server_content=_audio_content(
                    output_transcription=types.Transcription(text="Hello the")
                )
            ),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True)
            ),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    output_transcription=types.Transcription(text="re, friend.")
                )
            ),
            types.LiveServerMessage(server_content=types.LiveServerContent(turn_complete=True)),
        ],
    )
    session = RealtimeModel(**_live_1_high()).session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    try:
        await asyncio.sleep(0.1)
        assert len(generations) == 1
        assert await _drain_messages(generations[0]) == [("Hello the", 1)]
        assert [m.text_content for m in session.chat_ctx.messages()] == ["Hello the"]
    finally:
        await session.aclose()


async def test_gemini_live_1_transcript_in_the_gap_is_the_fillers_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transcript alone in the gap after generation_complete lags the filler; it's dropped,
    not prepended to the answer."""
    _scripted_connect(
        monkeypatch,
        [
            types.LiveServerMessage(
                server_content=_audio_content(
                    output_transcription=types.Transcription(text="let me check")
                )
            ),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True)
            ),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    output_transcription=types.Transcription(text="it's ")
                )
            ),
            types.LiveServerMessage(
                server_content=_audio_content(output_transcription=types.Transcription(text="4"))
            ),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True, turn_complete=True)
            ),
        ],
    )
    session = RealtimeModel(**_live_1_high()).session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    try:
        await asyncio.sleep(0.1)
        assert await _drain_messages(generations[0]) == [("let me check", 1), ("4", 1)]
    finally:
        await session.aclose()


async def test_gemini_live_1_cut_off_tail_does_not_start_the_next_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transcript after `interrupted`, before the caller's words, is the tail of the cut-off
    speech; the answer's generation doesn't carry it."""
    _scripted_connect(
        monkeypatch,
        [
            types.LiveServerMessage(server_content=_audio_content()),
            types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True)),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    output_transcription=types.Transcription(text="and the forecast")
                )
            ),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    input_transcription=types.Transcription(text="what time is it")
                )
            ),
            types.LiveServerMessage(
                server_content=_audio_content(
                    output_transcription=types.Transcription(text="Noon.")
                )
            ),
            types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True, turn_complete=True)
            ),
        ],
    )
    session = RealtimeModel(model="gemini-live-1").session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    try:
        await asyncio.sleep(0.1)
        assert len(generations) == 2
        assert await _drain_messages(generations[1]) == [("Noon.", 1)]
    finally:
        await session.aclose()


async def test_gemini_live_1_local_stop_before_generation_complete_starts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """interrupt() with automatic activity detection doesn't cancel the server's reply; the
    rest of it is neither a new generation nor another message of the stopped one."""
    from google.genai.live import AsyncLive

    stopped = asyncio.Event()

    class _Socket(_FakeLiveSession):
        async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
            yield types.LiveServerMessage(server_content=_audio_content())
            await stopped.wait()
            yield types.LiveServerMessage(server_content=_audio_content())
            yield types.LiveServerMessage(
                server_content=types.LiveServerContent(generation_complete=True)
            )
            yield types.LiveServerMessage(server_content=_audio_content())
            yield types.LiveServerMessage(
                server_content=types.LiveServerContent(turn_complete=True)
            )
            await self._closed.wait()

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        yield _Socket()

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(**_live_1_high()).session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    try:
        await asyncio.sleep(0.1)
        drain = asyncio.create_task(_drain_messages(generations[0]))
        await asyncio.sleep(0)
        session.interrupt()
        stopped.set()
        await asyncio.sleep(0.05)
        assert len(generations) == 1
        assert await drain == [("", 2)]
    finally:
        await session.aclose()


async def test_cancelled_reply_request_leaves_the_generation_in_flight_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a generate_reply that never started doesn't stop the background answer of
    the generation in flight."""
    async with _make_session(monkeypatch, **_live_1_high()) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        session.generate_reply().cancel()
        await asyncio.sleep(0)
        assert not gen._stopped_locally


async def test_interrupt_stops_the_playing_generation_under_no_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under NO_INTERRUPTION the server isn't told, but core still abandons the playout."""
    async with _make_session(
        monkeypatch,
        **_live_1_high(
            realtime_input_config=types.RealtimeInputConfig(
                activity_handling=types.ActivityHandling.NO_INTERRUPTION
            )
        ),
    ) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        gen._consumed = True
        session.interrupt()
        assert gen._stopped_locally
        assert not session._in_user_activity


async def test_late_interrupt_for_older_speech_spares_the_barge_in_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Core may call interrupt() for the speech a barge-in cut off after the answer's
    generation already started; that answer isn't the one it stops until core plays it."""
    async with _make_session(monkeypatch, **_live_1_high()) as session:
        events: list[llm.GenerationCreatedEvent] = []
        session.on("generation_created", events.append)
        session._start_new_generation()
        first = session._current_generation
        assert first is not None
        drain_first = asyncio.create_task(_drain_messages(events[-1]))
        await asyncio.sleep(0)
        session._handle_server_content(types.LiveServerContent(interrupted=True))
        answer = types.LiveServerMessage(server_content=_audio_content())
        session._place_gemini_live_1_speech(answer)
        second = session._current_generation
        assert second is not None and second is not first
        assert first._done

        session.interrupt()  # late, for the cut-off speech
        assert not second._stopped_locally

        drain_second = asyncio.create_task(_drain_messages(events[-1]))
        await asyncio.sleep(0)
        session.interrupt()
        assert second._stopped_locally
        session._handle_server_content(types.LiveServerContent(turn_complete=True))
        await drain_first
        await drain_second


async def test_send_task_cancelled_holding_an_event_settles_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An event taken off the queue but never sent is input the next socket must still get."""
    async with _make_session(monkeypatch, model="gemini-live-1") as session:
        session._msg_ch = utils.aio.Chan[ClientEvents]()
        fake = _FakeLiveSession()
        session._active_session = fake  # type: ignore[assignment]
        msg = session._chat_ctx.add_message(role="user", content="where is my order?")
        await session._session_lock.acquire()
        try:
            session._send_client_event(
                _ChatCtxContent(
                    turns=[types.Content(role="user", parts=[types.Part(text="x")])],
                    turn_complete=False,
                    item_ids={msg.id},
                )
            )
            task = asyncio.create_task(session._send_task(fake))  # type: ignore[arg-type]
            await asyncio.sleep(0.01)
            await utils.aio.cancel_and_wait(task)
        finally:
            session._session_lock.release()
            session._active_session = None
        assert msg.id not in session._queued_item_ids
        assert msg.id in session._live_input_ids
        assert fake.sent == []


async def test_gemini_live_1_caller_handle_drops_calls_made_after_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A caller's handle predates every call of this session; a result for one can't be
    answered by the resumed session, so it isn't sent."""
    opened = _scripted_connect(monkeypatch, [])
    session = RealtimeModel(
        model="gemini-live-1",
        session_resumption=types.SessionResumptionConfig(handle="caller-handle"),
    ).session()
    try:
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _wait_for_socket(opened, 1)
        session._open_call_ids.add("call_1")
        session._chat_ctx.items.append(
            llm.FunctionCall(call_id="call_1", name="book", arguments="{}")
        )
        session._mark_restart_needed(on_error=True)
        with caplog.at_level(logging.WARNING):
            await _wait_for_socket(opened, 2)
            chat_ctx = session.chat_ctx.copy()
            chat_ctx.items.append(
                llm.FunctionCallOutput(call_id="call_1", name="book", output="ok", is_error=False)
            )
            await session.update_chat_ctx(chat_ctx)
            await asyncio.sleep(0.05)
        assert _tool_responses(opened[1].sent) == []
        assert any("open tool calls" in r.message for r in caplog.records)
    finally:
        await session.aclose()


async def test_gemini_live_1_fresh_restart_warns_each_time_history_is_lost(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    opened = _scripted_connect(monkeypatch, [])
    session = RealtimeModel(model="gemini-live-1").session()
    try:
        history = llm.ChatContext.empty()
        history.add_message(role="user", content="earlier")
        await session.update_chat_ctx(history)
        await _wait_for_socket(opened, 1)
        session._chat_ctx.add_message(role="assistant", content="hi")
        with caplog.at_level(logging.WARNING):
            for count in (2, 3):
                session._mark_restart_needed()
                await _wait_for_socket(opened, count)
        lost = [r for r in caplog.records if "starts without" in r.message]
        assert len(lost) == 2
    finally:
        await session.aclose()


@pytest.mark.parametrize("model", ["gemini-live-1-preview", "gemini-live-10"])
def test_names_sharing_the_prefix_keep_the_default_behavior(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    rt = RealtimeModel(
        model=model,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH),
    )
    assert rt.capabilities.mutable_chat_context
    assert not utils.is_given(rt._opts.tool_behavior)


async def test_gemini_live_1_respects_the_api_version_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.plugins.google.realtime import realtime_api

    seen: list[types.HttpOptions] = []
    real_client = realtime_api.GenAIClient

    def _client(**kwargs: Any) -> Any:
        seen.append(kwargs["http_options"])
        return real_client(**kwargs)

    monkeypatch.setattr(realtime_api, "GenAIClient", _client)
    monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1alpha")
    async with _make_session(monkeypatch, model="gemini-live-1"):
        pass
    assert seen[0].api_version is None


async def test_gemini_live_1_lagging_text_with_turn_end_after_interruption_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text that comes with the turn's end after `interrupted` follows the same rule as any
    lagging transcript: dropped, not added to the cut-off speech."""
    async with _make_session(monkeypatch, model="gemini-live-1") as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        session._handle_server_content(
            _audio_content(output_transcription=types.Transcription(text="Hi"))
        )
        session._handle_server_content(types.LiveServerContent(interrupted=True))
        end = types.LiveServerMessage(
            server_content=types.LiveServerContent(
                output_transcription=types.Transcription(text=" there"),
                generation_complete=True,
                turn_complete=True,
            )
        )
        session._place_gemini_live_1_speech(end)
        assert end.server_content is not None
        session._handle_server_content(end.server_content)
        assert gen.messages() == [(gen.message_id, "Hi")]


async def test_gemini_live_1_resume_resends_what_went_out_after_the_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The handle restores the conversation as it was: typed input and a tool result sent on
    the old socket after it are sent again, the result only for a call the handle restores."""
    opened = _scripted_connect(monkeypatch, [])
    session = RealtimeModel(model="gemini-live-1").session()
    try:
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _wait_for_socket(opened, 1)
        session._open_call_ids |= {"call_1", "call_2"}
        session._chat_ctx.items.append(
            llm.FunctionCall(call_id="call_1", name="book", arguments="{}")
        )
        session._session_resumption_handle = "resume-1"
        session._resumption_chat_ctx = session._chat_ctx.copy()
        session._chat_ctx.items.append(
            llm.FunctionCall(call_id="call_2", name="cancel", arguments="{}")
        )

        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        for call_id in ("call_1", "call_2"):
            chat_ctx.items.append(
                llm.FunctionCallOutput(call_id=call_id, name="t", output="ok", is_error=False)
            )
        await session.update_chat_ctx(chat_ctx)
        await asyncio.sleep(0.05)
        assert _texts(opened[0].sent) == [["where is my order?"]]
        assert sorted(_tool_responses(opened[0].sent)) == ["call_1", "call_2"]

        session._mark_restart_needed(on_error=True)
        await _wait_for_socket(opened, 2)
        assert _texts(opened[1].sent) == [["where is my order?"]]
        assert _tool_responses(opened[1].sent) == ["call_1"]
    finally:
        await session.aclose()


@pytest.mark.parametrize("cancelled", [False, True])
async def test_gemini_live_1_reply_request_survives_a_restart(
    monkeypatch: pytest.MonkeyPatch, cancelled: bool
) -> None:
    """A reply request a restart takes off the queue goes to the next socket while its
    generate_reply still waits; once cancelled, the input it carried is plain input again."""
    async with _make_connected_session(monkeypatch, model="gemini-live-1") as session:
        msg = session._chat_ctx.add_message(role="user", content="where is my order?")
        session._send_client_event(
            _ChatCtxContent(
                turns=[types.Content(role="user", parts=[types.Part(text=msg.text_content)])],
                turn_complete=False,
                item_ids={msg.id},
            )
        )
        fut = session.generate_reply()
        if cancelled:
            fut.cancel()
        session._mark_restart_needed()
        if cancelled:
            assert session._carried == []
            assert msg.id in session._live_input_ids
        else:
            assert [m.text for m in session._carried] == ["where is my order?"]  # type: ignore[union-attr]
            assert msg.id in session._queued_item_ids
            assert msg.id not in session._live_input_ids
            fut.cancel()


async def test_gemini_live_1_reply_goes_out_as_realtime_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _make_connected_session(monkeypatch, model="gemini-live-1") as session:
        fut = session.generate_reply(instructions="Greet the guest.")
        try:
            sent = await _drain_sent(session)
        finally:
            fut.cancel()
        assert not [m for m in sent if isinstance(m, types.LiveClientContent)]
        assert [m.text for m in sent if isinstance(m, types.LiveClientRealtimeInput)] == [
            "<instructions>\nGreet the guest.\n</instructions>"
        ]


async def test_gemini_live_1_warns_about_tools_without_thinking(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async with _make_session(monkeypatch, model="gemini-live-1") as session:
        with caplog.at_level(logging.WARNING):
            await session.update_tools([_restart_tool])
        assert any("thinking_level LOW" in r.message for r in caplog.records)


def test_gemini_live_1_drops_unsupported_dialog_options(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    with caplog.at_level(logging.WARNING):
        rt = RealtimeModel(model="gemini-live-1", enable_affective_dialog=True, proactivity=True)
    assert not utils.is_given(rt._opts.enable_affective_dialog)
    assert not utils.is_given(rt._opts.proactivity)
    assert any(
        "does not support enable_affective_dialog, proactivity" in r.message for r in caplog.records
    )


def _stopped_after_filler(session: RealtimeSession) -> _ResponseGeneration:
    session._start_new_generation()
    gen = session._current_generation
    assert gen is not None
    gen._consumed = True
    session._handle_server_content(_audio_content(generation_complete=True))
    session.interrupt()
    assert gen._stopped_locally
    return gen


async def test_gemini_live_1_tool_call_after_a_local_stop_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stopped generation isn't read anymore, so a call in the gap opens a new one."""
    async with _make_session(monkeypatch, **_live_1_high()) as session:
        events: list[llm.GenerationCreatedEvent] = []
        session.on("generation_created", events.append)
        stopped = _stopped_after_filler(session)
        call = _call_message()
        session._place_gemini_live_1_speech(call)
        assert call.tool_call is not None
        session._handle_tool_calls(call.tool_call)
        assert stopped._done and len(events) == 2
        assert [c.name async for c in events[1].function_stream] == ["lookup"]


async def test_gemini_live_1_stale_answer_after_a_local_stop_answers_no_new_reply(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async with _make_connected_session(monkeypatch, **_live_1_high()) as session:
        session._start_new_generation()
        stopped = session._current_generation
        assert stopped is not None
        stopped._consumed = True
        session._handle_server_content(_audio_content(generation_complete=True))
        fut = session.generate_reply()
        session.interrupt()
        assert stopped._stopped_locally
        with caplog.at_level(logging.WARNING):
            stale = types.LiveServerMessage(server_content=_audio_content())
            session._place_gemini_live_1_speech(stale)
            assert stale.server_content is not None
            session._handle_server_content(stale.server_content)
        assert not fut.done()
        assert session._current_generation is stopped
        assert len(stopped.messages()) == 1
        assert any("answer of a stopped turn" in r.message for r in caplog.records)
        fut.cancel()


@pytest.mark.parametrize("connected", [False, True])
async def test_gemini_live_1_defers_config_changes_once_connected(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, connected: bool
) -> None:
    """A change that needs a new session waits for one once there's a conversation to lose."""
    async with _make_session(monkeypatch, model="gemini-live-1") as session:
        session._has_connected = connected
        with caplog.at_level(logging.WARNING):
            await session.update_tools([_restart_tool])
            session.update_options(voice="Kore")
        assert session._opts.voice == "Kore"
        assert "_restart_tool" in session.tools.function_tools
        assert session._session_should_close.is_set() is not connected
        warned = [r for r in caplog.records if "applies from the next new session" in r.message]
        assert len(warned) == (2 if connected else 0)


async def test_gemini_live_1_seeded_history_waits_for_the_first_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Until the first connect takes the pending context, an update (even with a socket that
    is being torn down) replaces it rather than queueing the history as input."""
    async with _make_connected_session(monkeypatch, model="gemini-live-1") as session:
        session._has_connected = False
        history = llm.ChatContext.empty()
        history.add_message(role="user", content="earlier")
        await session.update_chat_ctx(history)
        update = history.copy()
        update.add_message(role="assistant", content="hi")
        await session.update_chat_ctx(update)
        assert await _drain_sent(session) == []
        assert session._pending_chat_ctx is not None
        assert len(session._pending_chat_ctx.items) == 2


async def test_gemini_live_1_resume_asks_again_for_a_reply_sent_after_the_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = _scripted_connect(monkeypatch, [])
    session = RealtimeModel(model="gemini-live-1").session()
    try:
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _wait_for_socket(opened, 1)
        session._session_resumption_handle = "resume-1"
        session._resumption_chat_ctx = session._chat_ctx.copy()

        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        await session.update_chat_ctx(chat_ctx)
        fut = session.generate_reply()
        await asyncio.sleep(0.05)
        assert _texts(opened[0].sent) == [["where is my order?"]]

        session._mark_restart_needed(on_error=True)
        await _wait_for_socket(opened, 2)
        assert _texts(opened[1].sent) == [["where is my order?"]]
        fut.cancel()
    finally:
        await session.aclose()


@pytest.mark.parametrize("boundary", ["interrupted", "turn_complete"])
async def test_gemini_live_1_reply_asked_after_a_local_stop_waits_for_the_turn_to_end(
    monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """After a local stop, speech is the stopped turn's answer until `interrupted` or its
    turn_complete; only speech after that answers a reply asked for since."""
    async with _make_connected_session(monkeypatch, **_live_1_high()) as session:
        session._history_seeded = True
        stopped = _stopped_after_filler(session)
        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="and tomorrow?")
        await session.update_chat_ctx(chat_ctx)
        fut = session.generate_reply()

        stale = types.LiveServerMessage(server_content=_audio_content())
        session._place_gemini_live_1_speech(stale)
        assert not fut.done() and session._current_generation is stopped

        end = types.LiveServerMessage(
            server_content=types.LiveServerContent(**{boundary: True})  # type: ignore[arg-type]
        )
        session._place_gemini_live_1_speech(end)
        assert end.server_content is not None
        session._handle_server_content(end.server_content)
        answer = types.LiveServerMessage(server_content=_audio_content())
        session._place_gemini_live_1_speech(answer)
        if not session._current_generation or session._current_generation._done:
            session._start_new_generation()
        assert fut.done() and fut.result().user_initiated
        assert [
            m.text
            for m in await _drain_sent(session)
            if isinstance(m, types.LiveClientRealtimeInput)
        ] == ["and tomorrow?"]


@llm.function_tool
async def end_call() -> str:
    """End the call."""
    return "ended"


async def test_gemini_live_1_startup_setup_keeps_the_resumption_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _make_session(
        monkeypatch,
        **_live_1_high(session_resumption=types.SessionResumptionConfig(handle="saved")),
    ) as session:
        await session.update_instructions("be brief")
        await session.update_tools([end_call])

        assert session._fresh_session_needed is False
        assert session._session_resumption_handle == "saved"


async def test_gemini_live_1_handoff_session_does_not_take_the_startup_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(
        **_live_1_high(session_resumption=types.SessionResumptionConfig(handle="saved"))
    )
    first, handoff = model.session(), model.session()
    try:
        assert first._session_resumption_handle == "saved"
        assert handoff._session_resumption_handle is None
    finally:
        for session in (first, handoff):
            session._msg_ch.close()
            await utils.aio.cancel_and_wait(session._main_atask)
            await session.aclose()


class _OrderQuery(BaseModel):
    order_id: str


class _LookupQuery(BaseModel):
    order_id: str


class _RefundQuery(BaseModel):
    refund_id: str


def _lookup_with(query_type: type[BaseModel]) -> llm.FunctionTool:
    async def lookup(query: Any) -> str:
        """Look up an order."""
        return "shipped"

    lookup.__annotations__["query"] = query_type
    return llm.function_tool(lookup)


def test_gemini_live_1_tool_signature_ignores_nested_model_names() -> None:
    def signature(query_type: type[BaseModel]) -> str:
        return realtime_api._declaration(
            _lookup_with(query_type), use_parameters_json_schema=True
        ).signature

    assert signature(_OrderQuery) == signature(_LookupQuery)
    assert signature(_OrderQuery) != signature(_RefundQuery)


class _Billing(BaseModel):
    card: str


class _Shipping(BaseModel):
    street: str


def test_gemini_live_1_tool_signature_ignores_field_order() -> None:
    async def billing_first(
        billing: _Billing | None = None, shipping: _Shipping | None = None
    ) -> str:
        """Look up an order."""
        return "shipped"

    async def shipping_first(
        shipping: _Shipping | None = None, billing: _Billing | None = None
    ) -> str:
        """Look up an order."""
        return "shipped"

    for fn in (billing_first, shipping_first):
        fn.__annotations__.update(billing=_Billing | None, shipping=_Shipping | None)
        fn.__name__ = "lookup"

    def signature(fn: Any) -> str:
        return realtime_api._declaration(
            llm.function_tool(fn), use_parameters_json_schema=True
        ).signature

    assert signature(billing_first) == signature(shipping_first)


@pytest.mark.parametrize("json_schema", [True, False])
def test_gemini_live_1_argument_named_definitions_keeps_its_constraints(
    json_schema: bool,
) -> None:
    def tool(constraint: str) -> llm.RawFunctionTool:
        async def glossary(raw_arguments: dict[str, object]) -> str:
            return ""

        return llm.function_tool(
            glossary,
            raw_schema={
                "name": "glossary",
                "description": "Look up terms.",
                "parameters": {
                    "type": "object",
                    "properties": {"definitions": {"type": "string", constraint: 8}},
                    "required": ["definitions"],
                },
            },
        )

    def signature(constraint: str) -> str:
        return realtime_api._declaration(
            tool(constraint), use_parameters_json_schema=json_schema
        ).signature

    assert signature("minLength") != signature("maxLength")


@llm.function_tool
async def lookup_order(filters: dict[str, Any]) -> str:
    """Look up an order."""
    return "shipped"


@pytest.mark.parametrize("json_schema", [True, False])
async def test_gemini_live_1_tool_fingerprint_follows_the_schema_setting(
    monkeypatch: pytest.MonkeyPatch, json_schema: bool
) -> None:
    async with _make_session(
        monkeypatch, **_live_1_high(use_parameters_json_schema=json_schema)
    ) as session:
        await session.update_tools([lookup_order])

        declared = session._allowed_tools["lookup_order"].full
        assert ("parameters_json_schema" in declared) is json_schema


async def test_gemini_live_1_narrowed_tools_refuse_calls_until_restored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply that narrows the tools (on_enter) and restores them after: the socket keeps
    every tool, a call to a narrowed-out tool is refused meanwhile, and nothing restarts."""
    opened = _scripted_connect(monkeypatch, [])
    session = RealtimeModel(**_live_1_high()).session()
    try:
        await session.update_tools([end_call, _restart_tool])
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _wait_for_socket(opened, 1)
        assert set(session._server_tools) == {"end_call", "_restart_tool"}

        await session.update_tools([_restart_tool])
        session._start_new_generation()
        narrowed = types.LiveServerToolCall(
            function_calls=[types.FunctionCall(id="fc_end", name="end_call", args={})]
        )
        assert not session._refuse_unavailable_calls(narrowed)
        await asyncio.sleep(0.05)
        assert _tool_responses(opened[0].sent) == ["fc_end"]

        await session.update_tools([end_call, _restart_tool])
        restored = types.LiveServerToolCall(
            function_calls=[types.FunctionCall(id="fc_end_2", name="end_call", args={})]
        )
        assert session._refuse_unavailable_calls(restored)
        assert len(opened) == 1 and not session._session_should_close.is_set()
    finally:
        await session.aclose()


async def _wait_for(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    # the decoder runs on its own thread, so wait on the real clock while the loop stays free
    def _poll() -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > deadline:
                raise TimeoutError("condition not met")
            time.sleep(0.001)

    await asyncio.to_thread(_poll)


async def _end_avatar_turn(session: RealtimeSession, **content: bool) -> None:
    """Send a turn marker and let the decoder dispatch everything received before it."""
    session._handle_server_content(types.LiveServerContent(**content))
    decoder = session._avatar_decoder
    assert decoder is not None
    await decoder.aclose()
    for _ in range(100):
        if not session._avatar_turn_open:
            return
        await asyncio.sleep(0.01)
    raise TimeoutError("the turn never closed")


async def test_avatar_config_reaches_the_connect_config(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _avatar_session(monkeypatch) as session:
        config = session._build_connect_config()

        assert config.avatar_config == types.AvatarConfig(avatar_name="Kira")
        assert config.response_modalities == [types.Modality.VIDEO]
        assert session._gemini_model.capabilities.audio_output


def test_avatar_config_requires_the_video_modality(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    with pytest.raises(ValueError):
        RealtimeModel(
            avatar_config=types.AvatarConfig(avatar_name="Kira"),
            modalities=[types.Modality.AUDIO],
        )
    with pytest.raises(ValueError):
        RealtimeModel(modalities=[types.Modality.VIDEO])


async def test_idle_avatar_stream_reaches_the_avatar_without_a_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The server streams idle frames while the model listens. They must be published, and
    must not open a generation or be played as PCM."""
    async with _avatar_session(monkeypatch) as session:
        avatar = _FakeAvatar()
        session._gemini_model._avatar_session = avatar  # type: ignore[assignment]
        created: list[object] = []
        session.on("generation_created", created.append)

        for chunk in _fragmented_mp4_chunks(peak=0):
            assert not session._route_avatar_media(_video_message(chunk))

        await _wait_for(lambda: sum(isinstance(f, rtc.VideoFrame) for f in avatar.frames) >= 8)
        video = [f for f in avatar.frames if isinstance(f, rtc.VideoFrame)]
        audio = [f for f in avatar.frames if isinstance(f, rtc.AudioFrame)]
        assert (video[0].width, video[0].height) == (_WIDTH, _HEIGHT)
        assert audio and all(f.sample_rate == _SAMPLE_RATE for f in audio)
        assert session._current_generation is None
        assert not created


async def test_avatar_speech_feeds_the_generation_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None

        message = _video_message(b"")
        assert message.server_content is not None and message.server_content.model_turn
        message.server_content.output_transcription = types.Transcription(text="Hello")
        message.server_content.model_turn.parts = [
            types.Part(inline_data=types.Blob(data=c, mime_type="video/mp4"))
            for c in _fragmented_mp4_chunks()
        ]
        assert session._route_avatar_media(message)
        assert message.server_content.model_turn is None
        session._handle_server_content(message.server_content)

        await _wait_for(lambda: not gen.audio_ch.empty())
        frame = gen.audio_ch.recv_nowait()
        assert frame.sample_rate == _SAMPLE_RATE
        assert gen.output_text == "Hello"


async def test_interrupted_reply_is_silenced_until_the_next_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(avatar_config=types.AvatarConfig(avatar_name="Kira"))
    avatar = AvatarSession(model)
    output = _AvatarPlayoutOutput(avatar)
    finished: list[PlaybackFinishedEvent] = []
    output.on("playback_finished", finished.append)
    speech = rtc.AudioFrame(
        data=b"\x10\x00" * 240, sample_rate=_SAMPLE_RATE, num_channels=1, samples_per_channel=240
    )
    _avatar_stream.mark_avatar_frame(speech)

    await output.capture_frame(speech)
    output.clear_buffer()
    avatar._push_frame(speech)

    assert finished and finished[0].interrupted
    muted, *_ = avatar._frame_ch.recv_nowait()
    assert isinstance(muted, rtc.AudioFrame) and not any(bytes(muted.data))

    output.flush()
    await output.capture_frame(speech)
    avatar._push_frame(speech)
    unmuted, *_ = avatar._frame_ch.recv_nowait()
    assert isinstance(unmuted, rtc.AudioFrame) and bytes(unmuted.data) == bytes(speech.data)


async def test_closing_the_avatar_finishes_the_playing_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply flushed to the playout must still finish once the avatar is closed, so
    wait_for_playout returns. (The session's audio proxy ends it as interrupted when it
    hands the session's audio to another sink.)"""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(avatar_config=types.AvatarConfig(avatar_name="Kira"))
    avatar = AvatarSession(model)
    output = _AvatarPlayoutOutput(avatar)
    avatar._playout = output
    finished: list[PlaybackFinishedEvent] = []
    output.on("playback_finished", finished.append)
    speech = rtc.AudioFrame(
        data=b"\x10\x00" * 2400,
        sample_rate=_SAMPLE_RATE,
        num_channels=1,
        samples_per_channel=2400,
    )
    _avatar_stream.mark_avatar_frame(speech)

    await output.capture_frame(speech)
    output.flush()
    await avatar.aclose()

    await asyncio.wait_for(output.wait_for_playout(), 5)
    assert len(finished) == 1


async def test_avatar_is_silent_while_the_session_audio_output_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(avatar_config=types.AvatarConfig(avatar_name="Kira"))
    avatar = AvatarSession(model)
    output = _AvatarPlayoutOutput(avatar)
    speech = rtc.AudioFrame(
        data=b"\x10\x00" * 240, sample_rate=_SAMPLE_RATE, num_channels=1, samples_per_channel=240
    )

    output.on_detached()
    avatar._push_frame(speech)
    silenced, *_ = avatar._frame_ch.recv_nowait()
    assert isinstance(silenced, rtc.AudioFrame) and not any(bytes(silenced.data))

    output.on_attached()
    avatar._push_frame(speech)
    restored, *_ = avatar._frame_ch.recv_nowait()
    assert isinstance(restored, rtc.AudioFrame) and bytes(restored.data) == bytes(speech.data)


def _solid_frame(value: int) -> rtc.VideoFrame:
    return rtc.VideoFrame(
        _WIDTH, _HEIGHT, rtc.VideoBufferType.RGBA, bytes([value]) * (_WIDTH * _HEIGHT * 4)
    )


def _audio(peak: int) -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=np.full(240, peak, dtype=np.int16).tobytes(),
        sample_rate=_SAMPLE_RATE,
        num_channels=1,
        samples_per_channel=240,
    )


def _published_video(avatar: AvatarSession) -> list[int]:
    values: list[int] = []
    while not avatar._frame_ch.empty():
        frame, *_ = avatar._frame_ch.recv_nowait()
        if isinstance(frame, rtc.VideoFrame):
            values.append(bytes(frame.data)[0])
    return values


async def test_silenced_avatar_loops_listening_frames_instead_of_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While the session audio is off, the server can keep rendering the reply, even after
    the turn completed. Video that comes with speech audio is replaced by a loop of frames
    rendered while the avatar was quiet."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(avatar_config=types.AvatarConfig(avatar_name="Kira"))
    avatar = AvatarSession(model)
    output = _AvatarPlayoutOutput(avatar)

    for value in range(1, 10):
        avatar._push_frame(_audio(0))
        avatar._push_frame(_solid_frame(value))
    assert _published_video(avatar) == list(range(1, 10))

    output.on_detached()
    for _ in range(4):
        avatar._push_frame(_audio(8000))
        avatar._push_frame(_solid_frame(200))
    assert _published_video(avatar) == [1, 2, 3, 2]

    output.on_attached()
    avatar._push_frame(_audio(8000))
    avatar._push_frame(_solid_frame(200))
    assert _published_video(avatar) == [200]


async def test_closing_the_avatar_unpublishes_its_tracks_and_keeps_the_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The avatar is published by the agent participant, so closing it must unpublish its
    tracks without removing that participant from the room."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(avatar_config=types.AvatarConfig(avatar_name="Kira"))
    avatar = AvatarSession(model)
    removed: list[object] = []
    unpublished: list[str] = []

    class _Participant:
        identity = "agent"

        async def unpublish_track(self, sid: str) -> None:
            unpublished.append(sid)

    class _Room:
        name = "room"
        local_participant = _Participant()

        def isconnected(self) -> bool:
            return True

        def off(self, *_: object) -> None:
            pass

    class _JobContext:
        class api:
            class room:
                @staticmethod
                async def remove_participant(request: object) -> None:
                    removed.append(request)

    avatar._room = _Room()  # type: ignore[assignment]
    avatar._publications = [
        type("Pub", (), {"sid": sid})()  # type: ignore[misc]
        for sid in ("TR_audio", "TR_video")
    ]
    monkeypatch.setattr(
        "livekit.agents.voice.avatar._types.get_job_context", lambda required=False: _JobContext()
    )
    await avatar.aclose()
    assert not removed
    assert unpublished == ["TR_audio", "TR_video"]


async def test_reply_audio_closes_only_after_its_fragments_are_decoded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """generation_complete can arrive while the reply's last fragments are still decoding.
    The generation's audio must stay open until they are delivered."""
    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        chunks = _fragmented_mp4_chunks()
        for chunk in chunks:
            assert not session._route_avatar_media(_video_message(chunk))
        session._handle_server_content(types.LiveServerContent(generation_complete=True))

        await _wait_for(lambda: gen.audio_ch.closed)
        received = 0.0
        while not gen.audio_ch.empty():
            received += gen.audio_ch.recv_nowait().duration
        assert received >= 1.5


async def test_reply_audio_closes_when_the_avatar_stream_fails_to_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_open(file: AvatarStreamDecoder, **kwargs: object) -> None:
        file.read(4096)
        raise av.error.InvalidDataError(0, "malformed fragment")

    monkeypatch.setattr(_avatar_stream.av, "open", failing_open)
    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        assert not session._route_avatar_media(_video_message(b"\x00" * 4096))
        session._handle_server_content(types.LiveServerContent(generation_complete=True))

        await _wait_for(lambda: gen.audio_ch.closed)


async def test_avatar_media_after_the_decoder_closes_is_not_read_as_audio(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The server can still send avatar media while the session closes the decoder; that
    media is not PCM audio and must not reach the reply."""
    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        await session._close_avatar_decoder()

        class _Live:
            async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
                yield _video_message(b"\x00" * 4095)
                session._session_should_close.set()

        live = _Live()
        session._active_session = live  # type: ignore[assignment]
        with caplog.at_level(logging.WARNING, logger="livekit.plugins.google"):
            await asyncio.wait_for(session._recv_task(live), 5)  # type: ignore[arg-type]

        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert gen.audio_ch.qsize() == 0


async def test_idle_lead_in_is_not_part_of_the_reply_playout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def frame(peak: int) -> rtc.AudioFrame:
        samples = np.full(_SAMPLE_RATE // 100, peak, dtype=np.int16)
        return rtc.AudioFrame(samples.tobytes(), _SAMPLE_RATE, 1, samples.size)

    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        for peak in (0, 5, 8000, 0):
            session._on_avatar_audio(frame(peak))

        received = []
        while not gen.audio_ch.empty():
            received.append(int(np.frombuffer(gen.audio_ch.recv_nowait().data, np.int16)[0]))
        assert received == [8000, 0]


async def test_reply_audio_survives_turn_complete_while_decoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        for chunk in _fragmented_mp4_chunks():
            assert not session._route_avatar_media(_video_message(chunk))
        session._handle_server_content(types.LiveServerContent(turn_complete=True))

        await _wait_for(lambda: gen.audio_ch.closed)
        received = 0.0
        while not gen.audio_ch.empty():
            received += gen.audio_ch.recv_nowait().duration
        assert received >= 1.5


async def test_next_reply_is_audible_from_its_first_speech_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _avatar_session(monkeypatch) as session:
        avatar = AvatarSession(session._gemini_model)
        session._gemini_model._avatar_session = avatar
        avatar._set_audio_muted(True)
        session._start_new_generation()
        speech = rtc.AudioFrame(
            data=b"\x10\x20" * 240,
            sample_rate=_SAMPLE_RATE,
            num_channels=1,
            samples_per_channel=240,
        )

        session._on_avatar_audio(speech)

        pushed, *_ = avatar._frame_ch.recv_nowait()
        assert isinstance(pushed, rtc.AudioFrame) and bytes(pushed.data) == bytes(speech.data)
        session._gemini_model._avatar_session = None


async def test_closing_the_avatar_restores_the_previous_audio_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(avatar_config=types.AvatarConfig(avatar_name="Kira"))
    avatar = AvatarSession(model)
    output = _AvatarPlayoutOutput(avatar)
    room_audio = _AvatarPlayoutOutput(avatar)

    class _Output:
        audio: object = output

        def replace_audio_tail(self, sink: object) -> None:
            self.audio = sink

    session_output = _Output()
    avatar._agent_session = type(  # type: ignore[assignment]
        "S", (), {"output": session_output, "off": lambda *_: None}
    )()
    avatar._playout = output
    avatar._previous_audio_tail = room_audio

    await avatar.aclose()

    assert session_output.audio is room_audio


async def test_interrupted_reply_speech_stays_silent(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _avatar_session(monkeypatch) as session:
        avatar = AvatarSession(session._gemini_model)
        session._gemini_model._avatar_session = avatar
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        avatar._set_audio_muted(True)
        session._handle_server_content(types.LiveServerContent(interrupted=True))
        speech = rtc.AudioFrame(
            data=b"\x10\x20" * 240,
            sample_rate=_SAMPLE_RATE,
            num_channels=1,
            samples_per_channel=240,
        )

        session._on_avatar_audio(speech)

        pushed, *_ = avatar._frame_ch.recv_nowait()
        assert isinstance(pushed, rtc.AudioFrame) and not any(bytes(pushed.data))
        assert gen.audio_ch.empty()
        session._gemini_model._avatar_session = None


class _FakeSync:
    def __init__(self) -> None:
        self.pushed: list[rtc.VideoFrame | rtc.AudioFrame] = []
        self.cleared = 0

    async def push(self, frame: rtc.VideoFrame | rtc.AudioFrame) -> None:
        self.pushed.append(frame)

    async def clear_queue(self) -> None:
        self.cleared += 1

    async def aclose(self) -> None:
        pass


class _FakeRoom:
    def __init__(self, *, connected: bool) -> None:
        self.connected = connected
        self._handlers: list[Callable[[object], None]] = []

    def isconnected(self) -> bool:
        return self.connected

    def on(self, event: str, handler: Callable[[object], None]) -> None:
        assert event == "connection_state_changed"
        self._handlers.append(handler)

    def off(self, event: str, handler: Callable[[object], None]) -> None:
        self._handlers.remove(handler)

    def connect(self) -> None:
        self.connected = True
        for handler in list(self._handlers):
            handler(None)


async def _forward_all(avatar: AvatarSession) -> _FakeSync:
    """Run the avatar's forwarding over everything queued so far."""
    sync = _FakeSync()
    avatar._av_sync = sync  # type: ignore[assignment]
    avatar._frame_ch.close()
    await avatar._forward_frames(None)  # type: ignore[arg-type]
    return sync


def _peaks(frames: list[rtc.VideoFrame | rtc.AudioFrame]) -> list[int]:
    return [
        int(np.abs(np.frombuffer(f.data, np.int16)).max())
        for f in frames
        if isinstance(f, rtc.AudioFrame)
    ]


async def test_scripted_speech_is_published_with_the_avatar_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """session.say() with a TTS model sends audio the avatar stream does not contain, so the
    avatar must publish it, while the model's own speech is not published twice."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(avatar_config=types.AvatarConfig(avatar_name="Kira"))
    avatar = AvatarSession(model)
    output = _AvatarPlayoutOutput(avatar)

    model_speech = _audio(8000)
    _avatar_stream.mark_avatar_frame(model_speech)
    await output.capture_frame(model_speech)
    assert not avatar._local_audio

    # TTS audio at another rate and in stereo still reaches the avatar's mono 24 kHz track
    tts = rtc.AudioFrame(
        data=np.full(480 * 2, 1000, dtype=np.int16).tobytes(),
        sample_rate=48000,
        num_channels=2,
        samples_per_channel=480,
    )
    for _ in range(10):
        await output.capture_frame(tts)
    for _ in range(12):
        avatar._push_frame(_audio(0))

    sync = await _forward_all(avatar)
    peaks = _peaks(sync.pushed)
    assert len(peaks) == 12
    assert sum(p >= 900 for p in peaks) >= 8
    assert not avatar._local_audio or len(avatar._local_audio) < 480 * 2


@pytest.mark.parametrize("cut", ["clear_buffer", "on_detached"])
async def test_queued_speech_is_dropped_when_playout_is_cut(
    monkeypatch: pytest.MonkeyPatch, cut: str
) -> None:
    """Speech already queued for publishing must not be heard after an interruption or
    after the session's audio is turned off, while the idle stream keeps playing."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(avatar_config=types.AvatarConfig(avatar_name="Kira"))
    avatar = AvatarSession(model)
    output = _AvatarPlayoutOutput(avatar)

    for value in range(1, 10):
        avatar._push_frame(_audio(0))
        avatar._push_frame(_solid_frame(value))
    for _ in range(3):
        avatar._push_frame(_audio(8000))
        avatar._push_frame(_solid_frame(200))
    local = _audio(1000)
    await output.capture_frame(local)

    getattr(output, cut)()

    sync = await _forward_all(avatar)
    assert sync.cleared == 1
    assert not any(_peaks(sync.pushed))
    video = [bytes(f.data)[0] for f in sync.pushed if isinstance(f, rtc.VideoFrame)]
    assert video and 200 not in video
    assert not avatar._local_audio


async def test_media_only_reply_fulfills_generate_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    """With both transcriptions off, a reply can be only avatar media and completion markers.
    Its speech must open the generation that generate_reply waits for, and the markers must
    end it."""
    async with _avatar_session(monkeypatch) as session:
        pending = asyncio.get_running_loop().create_future()
        session._pending_generation_fut = pending

        for chunk in _fragmented_mp4_chunks():
            assert not session._route_avatar_media(_video_message(chunk))
        session._handle_server_content(types.LiveServerContent(generation_complete=True))
        session._handle_server_content(types.LiveServerContent(turn_complete=True))

        await _wait_for(pending.done)
        assert pending.result().user_initiated
        gen = session._current_generation
        assert gen is not None
        await _wait_for(lambda: gen._done and gen.audio_ch.closed)
        received = 0.0
        while not gen.audio_ch.empty():
            received += gen.audio_ch.recv_nowait().duration
        assert received >= 1.5


async def test_speech_stays_with_its_turn_until_the_server_ends_the_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The generation can end before the server stops rendering its turn: the audio closes
    on generation_complete, or the agent interrupts it locally. Speech after that, even after
    a pause, is still that turn's, and must not open a new reply. Once every frame received
    before the turn ended is dispatched, the next run of speech opens one."""
    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        session._on_avatar_audio(_audio(8000))
        gen._done = True
        gen.audio_ch.close()

        session._on_avatar_audio(_audio(8000))
        for _ in range(50):
            session._on_avatar_audio(_audio(0))
        session._on_avatar_audio(_audio(8000))
        assert session._current_generation is gen

        await _end_avatar_turn(session, turn_complete=True)
        for _ in range(10):
            session._on_avatar_audio(_audio(8000))
        assert session._current_generation is not gen


@pytest.mark.parametrize("interrupted", [True, False], ids=["interrupted", "completed"])
async def test_requested_reply_after_a_turn_ends_starts_at_once(
    monkeypatch: pytest.MonkeyPatch, interrupted: bool
) -> None:
    """An agent can interrupt a reply and request a replacement at once. The interrupted
    turn's speech must not fulfill the request; the first speech after the turn ends must,
    with no pause before it."""
    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        session._on_avatar_audio(_audio(8000))
        pending = asyncio.get_running_loop().create_future()
        session._pending_generation_fut = pending

        # the server keeps rendering the turn the agent interrupted
        gen._done = True
        gen.audio_ch.close()
        session._on_avatar_audio(_audio(8000))
        assert session._current_generation is gen and not pending.done()

        if interrupted:
            # speech the server rendered before it stopped can follow the interruption
            session._handle_server_content(types.LiveServerContent(interrupted=True))
            decoder = session._avatar_decoder
            assert decoder is not None
            await decoder.aclose()  # runs any waiter on what was received before it
            await asyncio.sleep(0)
            session._on_avatar_audio(_audio(8000))
            assert session._current_generation is gen and not pending.done()

        await _end_avatar_turn(session, turn_complete=True)
        session._on_avatar_audio(_audio(8000))
        assert pending.done() and pending.result().user_initiated
        assert session._current_generation is not gen


async def test_turn_end_waits_for_the_frames_received_before_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frames received before turn_complete can still be decoding when it arrives; they
    belong to the turn that ended, so the turn closes only once they are dispatched."""
    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        session._on_avatar_audio(_audio(8000))
        session._handle_server_content(types.LiveServerContent(turn_complete=True))
        assert session._avatar_turn_open

        # the tail of the turn decodes after turn_complete arrived
        session._on_avatar_audio(_audio(8000))
        assert session._current_generation is gen

        decoder = session._avatar_decoder
        assert decoder is not None
        await decoder.aclose()  # runs the waiters once everything was dispatched
        for _ in range(100):
            if not session._avatar_turn_open:
                break
            await asyncio.sleep(0.01)
        assert not session._avatar_turn_open


def _audio_at(peak: int, start: float) -> rtc.AudioFrame:
    frame = _audio(peak)
    frame.userdata[_avatar_stream._AVATAR_TIME_KEY] = start
    return frame


async def test_the_codec_tail_of_a_closed_turn_opens_no_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The audio codec emits a turn's last samples in data the server sends after the turn
    ended, so they decode after the turn closed. They start before the turn's end in the
    stream, and must not open a reply or unmute an interrupted avatar."""
    async with _avatar_session(monkeypatch) as session:
        avatar = _FakeAvatar()
        session._gemini_model._avatar_session = avatar  # type: ignore[assignment]
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        session._on_avatar_audio(_audio_at(8000, 1.0))
        gen._done = True
        gen.audio_ch.close()
        avatar.muted = True
        session._close_avatar_turn(2.0)

        session._on_avatar_audio(_audio_at(8000, 1.95))
        assert session._current_generation is gen and avatar.muted
        assert len(avatar.frames) == 2

        for i in range(10):
            session._on_avatar_audio(_audio_at(8000, 2.3 + i * 0.01))
        assert session._current_generation is not gen and not avatar.muted


async def test_the_decoder_reports_where_the_drained_frames_end() -> None:
    """The reported point covers every audio frame dispatched before the callback, and
    stops near the data pushed before the call, not at what was pushed after it."""
    chunks = _fragmented_mp4_chunks(seconds=4.0)
    starts: list[float] = []
    ends: list[tuple[float, float]] = []

    def _on_audio(frame: rtc.AudioFrame) -> None:
        start = _avatar_stream.avatar_frame_time(frame)
        assert start is not None
        starts.append(start)

    decoder = AvatarStreamDecoder(on_video=lambda _: None, on_audio=_on_audio)
    try:
        # opening the stream probes about a second of it before anything decodes
        opened = len(chunks) // 2
        for chunk in chunks[:opened]:
            decoder.push(chunk)
        await _wait_for(lambda: bool(starts))
        call = opened + len(chunks) // 8
        for chunk in chunks[opened:call]:
            decoder.push(chunk)
        decoder.call_with_media_end_when_drained(lambda end: ends.append((end, max(starts))))
        # the stream keeps coming, so the decoder reads past the point of the call
        for chunk in chunks[call:]:
            decoder.push(chunk)
        await _wait_for(lambda: bool(ends))
    finally:
        await decoder.aclose()
    assert ends
    media_end, last_start = ends[0]
    assert last_start < media_end <= last_start + 0.25
    assert 2.0 < media_end < 3.2


async def test_scripted_speech_stays_silent_while_the_session_audio_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(avatar_config=types.AvatarConfig(avatar_name="Kira"))
    avatar = AvatarSession(model)
    output = _AvatarPlayoutOutput(avatar)

    output.on_detached()
    await output.capture_frame(_audio(1000))
    assert not avatar._local_audio

    output.on_attached()
    await output.capture_frame(_audio(1000))
    assert avatar._local_audio


async def test_closing_the_avatar_leaves_no_audio_output_without_a_previous_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no audio output before the avatar (a session started after it, or one with its
    room audio off), closing the avatar leaves the session without one and publishes
    nothing in its place."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(avatar_config=types.AvatarConfig(avatar_name="Kira"))
    avatar = AvatarSession(model)
    output = _AvatarPlayoutOutput(avatar)

    class _Participant:
        identity = "agent"

        async def publish_track(self, track: rtc.LocalAudioTrack, options: object) -> object:
            raise AssertionError("nothing is published on close")

        async def unpublish_track(self, sid: str) -> None:
            pass

    class _Room:
        local_participant = _Participant()

        def isconnected(self) -> bool:
            return True

        def off(self, *_: object) -> None:
            pass

    class _Output:
        audio: object = output

        def replace_audio_tail(self, sink: object) -> None:
            raise AssertionError("there is no previous output to restore")

    class _AgentSession:
        output = _Output()

        def off(self, *_: object) -> None:
            pass

    agent_session = _AgentSession()
    avatar._agent_session = agent_session  # type: ignore[assignment]
    avatar._room = _Room()  # type: ignore[assignment]
    avatar._playout = output
    monkeypatch.setattr(
        "livekit.agents.voice.avatar._types.get_job_context", lambda required=False: None
    )

    await avatar.aclose()

    assert agent_session.output.audio is None


async def test_closing_the_avatar_mid_reply_ends_the_reply_as_interrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply the avatar is playing ends with it, also when no speech can be interrupted,
    so its rest is never handed to the next output mid-way."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(avatar_config=types.AvatarConfig(avatar_name="Kira"))
    avatar = AvatarSession(model)
    output = _AvatarPlayoutOutput(avatar)
    finished: list[PlaybackFinishedEvent] = []
    output.on("playback_finished", finished.append)
    previous = _AvatarPlayoutOutput(AvatarSession(model))

    class _Output:
        audio: object = output

        def replace_audio_tail(self, sink: object) -> None:
            self.audio = sink

    class _AgentSession:
        output = _Output()
        current_speech = None

        def interrupt(self, *, force: bool = False) -> asyncio.Future[None]:
            raise AssertionError("closing the avatar must not interrupt the whole session")

        def off(self, *_: object) -> None:
            pass

    agent_session = _AgentSession()
    avatar._agent_session = agent_session  # type: ignore[assignment]
    avatar._playout = output
    avatar._previous_audio_tail = previous
    monkeypatch.setattr(
        "livekit.agents.voice.avatar._types.get_job_context", lambda required=False: None
    )
    await output.capture_frame(_audio(4800))

    await avatar.aclose()

    assert len(finished) == 1 and finished[0].interrupted
    assert agent_session.output.audio is previous


async def test_closing_the_avatar_mid_reply_interrupts_only_that_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing the avatar interrupts the reply it is playing and nothing else, so speech
    queued behind it (such as a non-interruptible announcement) still plays. The audio is
    handed back as the reply's playout ends, before the event loop can start that queued
    speech, so it starts on the restored output and never on the closing avatar."""
    from livekit.agents.voice.agent_activity import _SpeechHandleContextVar

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(avatar_config=types.AvatarConfig(avatar_name="Kira"))
    avatar = AvatarSession(model)
    output = _AvatarPlayoutOutput(avatar)
    previous = _AvatarPlayoutOutput(AvatarSession(model))
    loop = asyncio.get_running_loop()
    # where the session's audio went once the reply ended, seen by the next callback to run
    seen_next: list[object] = []

    class _Output:
        audio: object = output

        def replace_audio_tail(self, sink: object) -> None:
            self.audio = sink

    class _Speech:
        def __init__(self) -> None:
            self.interrupts: list[bool] = []

        def done(self) -> bool:
            return bool(self.interrupts)

        def interrupt(self, *, force: bool = False) -> _Speech:
            self.interrupts.append(force)
            # the generation reacts on a later turn of the loop, as the session's does
            loop.call_soon(output.flush)
            loop.call_soon(output.clear_buffer)
            return self

    playing = _Speech()
    queued = _Speech()

    class _AgentSession:
        output = _Output()
        current_speech = queued

        def interrupt(self, *, force: bool = False) -> asyncio.Future[None]:
            raise AssertionError("closing the avatar must not interrupt the whole session")

        def off(self, *_: object) -> None:
            pass

    agent_session = _AgentSession()
    avatar._agent_session = agent_session  # type: ignore[assignment]
    avatar._playout = output
    avatar._previous_audio_tail = previous
    monkeypatch.setattr(
        "livekit.agents.voice.avatar._types.get_job_context", lambda required=False: None
    )
    output.on(
        "playback_finished",
        lambda _: loop.call_soon(lambda: seen_next.append(agent_session.output.audio)),
    )
    token = _SpeechHandleContextVar.set(playing)  # type: ignore[arg-type]
    try:
        await output.capture_frame(_audio(4800))
    finally:
        _SpeechHandleContextVar.reset(token)

    await avatar.aclose()

    assert playing.interrupts == [True]
    assert queued.interrupts == []
    assert seen_next == [previous]
    assert agent_session.output.audio is previous


def _record(session: RealtimeSession, *names: str) -> list[str]:
    events: list[str] = []
    for name in names:
        session.on(name, functools.partial(lambda name, _ev: events.append(name), name))
    return events


async def _drained(session: RealtimeSession) -> None:
    """Wait until every frame received so far was dispatched, and every drain before."""
    decoder = session._avatar_decoder
    assert decoder is not None
    drained = threading.Event()
    decoder.call_when_drained(drained.set)
    await _wait_for(drained.is_set)


def _lookup_call() -> types.LiveServerToolCall:
    return types.LiveServerToolCall(
        function_calls=[types.FunctionCall(id="call-1", name="lookup", args={})]
    )


async def test_the_sentence_announcing_a_tool_call_stays_with_its_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On Vertex the call arrives while the sentence announcing it is still being delivered
    (44 to 55 speech frames of it in a capture of 8 tool turns). That speech must not open
    another reply: the reply would emit input_speech_started, and the session would
    interrupt the speech running the tool and cancel it."""
    async with _avatar_session(monkeypatch) as session:
        events = _record(session, "input_speech_started", "generation_created")
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        events.clear()
        for _ in range(9):
            session._on_avatar_audio(_audio(8000))
        session._handle_tool_calls(_lookup_call())
        # the rest of the sentence decodes after every frame received before the call
        await _drained(session)
        for _ in range(45):
            session._on_avatar_audio(_audio(8000))

        assert events == []
        assert session._current_generation is gen
        # the playout covers the whole sentence, as it does in audio mode
        assert not gen.audio_ch.closed and gen.audio_ch.qsize() == 54
        await _end_avatar_turn(session, generation_complete=True, turn_complete=True)
        assert gen.audio_ch.closed


async def test_speech_after_a_tool_call_opens_a_reply_in_the_next_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The server ends the call's turn after its sentence, and answers the results in a new
    turn. With transcription off, only that speech can open the reply the agent waits for."""
    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        session._on_avatar_audio(_audio(8000))
        session._handle_tool_calls(_lookup_call())
        session._on_avatar_audio(_audio(8000))
        await _end_avatar_turn(session, generation_complete=True, turn_complete=True)

        for _ in range(10):
            session._on_avatar_audio(_audio(8000))
        follow_up = session._current_generation
        assert follow_up is not None and follow_up is not gen and not follow_up._done
        # the run of speech that opened it is part of the reply
        assert follow_up.audio_ch.qsize() == 10


async def test_a_tool_turn_without_a_marker_ends_once_the_stream_is_quiet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The agent sends the results after the call's speech has played. If the server
    waited for them before ending the turn, the call's audio would never end, so a quiet
    stream ends it."""
    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        session._on_avatar_audio(_audio(8000))
        session._handle_tool_calls(_lookup_call())
        for _ in range(190):
            session._on_avatar_audio(_audio(0))
        assert not gen.audio_ch.closed
        for _ in range(15):
            session._on_avatar_audio(_audio(0))
        assert gen.audio_ch.closed and not session._avatar_turn_open

        for _ in range(10):
            session._on_avatar_audio(_audio(8000))
        follow_up = session._current_generation
        assert follow_up is not None and follow_up is not gen and not follow_up._done


async def test_a_tool_called_without_a_sentence_ends_once_the_stream_is_quiet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call made before any speech opens no turn. If the server waits for the results,
    as it does for a blocking call, nothing else ends the call's audio, and the agent
    would never send them."""
    async with _avatar_session(monkeypatch) as session:
        session._opts.tool_behavior = types.Behavior.BLOCKING
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        session._handle_tool_calls(_lookup_call())
        assert not session._avatar_turn_open
        for _ in range(190):
            session._on_avatar_audio(_audio(0))
        assert not gen.audio_ch.closed
        for _ in range(15):
            session._on_avatar_audio(_audio(0))
        assert gen.audio_ch.closed and gen._done


async def test_an_avatar_reply_after_a_tool_turn_opens_on_its_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An avatar reply's transcript can arrive before its speech decodes, once the tool call's
    turn has ended."""
    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        session._handle_tool_calls(_lookup_call())
        session._handle_server_content(types.LiveServerContent(generation_complete=True))
        session._handle_server_content(types.LiveServerContent(turn_complete=True))

        caption = types.LiveServerMessage(
            server_content=types.LiveServerContent(
                output_transcription=types.Transcription(text="I found")
            )
        )
        assert session._is_new_generation(caption)


async def test_a_non_blocking_tool_call_keeps_its_audio_for_a_late_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The server does not wait for a non-blocking call's results, and the model can still
    say the sentence for the call after a pause. Ending the call's audio would let that
    sentence open another reply, which interrupts the speech running the tool."""
    async with _avatar_session(monkeypatch) as session:
        session._opts.tool_behavior = types.Behavior.NON_BLOCKING
        events = _record(session, "input_speech_started")
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        events.clear()
        session._handle_tool_calls(_lookup_call())
        for _ in range(300):
            session._on_avatar_audio(_audio(0))
        for _ in range(20):
            session._on_avatar_audio(_audio(8000))
        assert not gen.audio_ch.closed and session._current_generation is gen
        assert events == []


async def test_an_interrupted_turn_stays_open_through_a_long_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a tool turn the server ended with generation_complete is closed by quiet. The
    rest of a reply interrupted locally still belongs to its turn after a pause."""
    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        session._on_avatar_audio(_audio(8000))
        gen._done = True
        gen.audio_ch.close()
        for _ in range(300):
            session._on_avatar_audio(_audio(0))
        assert session._avatar_turn_open
        for _ in range(20):
            session._on_avatar_audio(_audio(8000))
        assert session._current_generation is gen


async def test_speech_a_transcript_reply_opened_during_the_onset_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The avatar's first speech frames can decode before the transcript that opens the
    reply arrives. Those frames are part of the reply's audio."""
    async with _avatar_session(monkeypatch) as session:
        for _ in range(3):
            session._on_avatar_audio(_audio(8000))
        assert session._current_generation is None
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        session._on_avatar_audio(_audio(8000))
        assert gen.audio_ch.qsize() == 4


async def test_a_tool_turn_ended_by_generation_complete_alone_closes_once_quiet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the server ends a tool turn with generation_complete and no turn_complete, the
    turn stays open, and neither the answer's caption nor its speech would open a reply."""
    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        session._on_avatar_audio(_audio(8000))
        session._handle_tool_calls(_lookup_call())
        session._on_avatar_audio(_audio(8000))
        session._handle_server_content(types.LiveServerContent(generation_complete=True))
        decoder = session._avatar_decoder
        assert decoder is not None
        await decoder.aclose()  # runs any waiter on what was received before it
        assert gen.audio_ch.closed and gen._done
        assert session._avatar_turn_open
        for _ in range(205):
            session._on_avatar_audio(_audio(0))
        assert not session._avatar_turn_open
        caption = types.LiveServerMessage(
            server_content=types.LiveServerContent(
                output_transcription=types.Transcription(text="I found")
            )
        )
        assert session._is_new_generation(caption)

        for _ in range(10):
            session._on_avatar_audio(_audio(8000))
        follow_up = session._current_generation
        assert follow_up is not None and follow_up is not gen and not follow_up._done


async def test_a_stray_loud_frame_opens_no_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opening a reply interrupts the agent, so a click or a breath in the idle stream must
    not open one: media alone opens a reply only after a short run of speech."""
    async with _avatar_session(monkeypatch) as session:
        events = _record(session, "input_speech_started", "generation_created")
        for _ in range(50):
            session._on_avatar_audio(_audio(0))
        for _ in range(3):
            session._on_avatar_audio(_audio(400))
        session._on_avatar_audio(_audio(0))
        assert session._current_generation is None and not session._avatar_turn_open
        assert events == []


async def test_the_speech_that_opens_a_media_reply_is_audible_after_an_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The avatar silences frames as they are pushed. After an interrupted reply it stays
    muted until the next reply's speech, so that speech must unmute it from its first frame,
    not once the run of speech has opened the reply."""
    async with _avatar_session(monkeypatch) as session:
        avatar = _FakeAvatar()
        session._gemini_model._avatar_session = avatar  # type: ignore[assignment]
        avatar.muted = True
        muted_at_push: list[bool] = []
        push = avatar._push_frame
        avatar._push_frame = lambda frame: (muted_at_push.append(avatar.muted), push(frame))  # type: ignore[method-assign]
        for _ in range(10):
            session._on_avatar_audio(_audio(8000))
        assert session._current_generation is not None
        assert muted_at_push == [False] * 10


async def test_a_media_reply_nothing_ends_closes_after_quiet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing in the server ends a turn it never started. A reply opened by media alone
    ends after two seconds of quiet, so the session stops speaking and generate_reply()
    can open the next one."""
    async with _avatar_session(monkeypatch) as session:
        events = _record(session, "input_speech_started", "input_speech_stopped")
        for _ in range(10):
            session._on_avatar_audio(_audio(400))
        gen = session._current_generation
        assert gen is not None and gen is session._avatar_media_gen
        # the run of speech that opened it is part of the reply
        assert gen.audio_ch.qsize() == 10
        for _ in range(250):
            session._on_avatar_audio(_audio(0))

        assert gen._done and gen.audio_ch.closed
        assert not session._avatar_turn_open
        assert events == ["input_speech_started", "input_speech_stopped"]
        # only the speech and the quiet before the timeout were queued
        assert gen.audio_ch.qsize() <= 211


async def test_a_reply_its_transcript_opened_is_left_to_the_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _avatar_session(monkeypatch) as session:
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        session._on_avatar_audio(_audio(8000))
        for _ in range(300):
            session._on_avatar_audio(_audio(0))

        assert not gen._done and not gen.audio_ch.closed
        assert session._avatar_turn_open


async def test_a_drain_requested_while_the_decoder_waits_runs_before_later_frames() -> None:
    """A turn can end while the decoder waits for data. The turn's drain must run before
    the frames of what comes next, not after them, or the next reply's start reads as the
    old turn's."""
    chunks = _fragmented_mp4_chunks(seconds=8.0)
    starts: list[float] = []
    ends: list[tuple[float, int]] = []

    def _on_audio(frame: rtc.AudioFrame) -> None:
        start = _avatar_stream.avatar_frame_time(frame)
        assert start is not None
        starts.append(start)

    decoder = AvatarStreamDecoder(on_video=lambda _: None, on_audio=_on_audio)
    try:
        # opening the stream probes a few seconds of it before anything decodes
        opened = len(chunks) * 3 // 4
        for chunk in chunks[:opened]:
            decoder.push(chunk)
        # let the decoder take in all it has and wait for more: a drain requested now runs
        # once it asks for data it does not have, after every frame it dispatched before
        waiting = asyncio.Event()
        decoder.call_when_drained(waiting.set)
        await _wait_for(waiting.is_set)
        before = len(starts)
        assert before and max(starts) > 5.5
        decoder.call_with_media_end_when_drained(lambda end: ends.append((end, len(starts))))
        decoder.push(b"".join(chunks[opened:]))
        await _wait_for(lambda: bool(ends) and max(starts) > 7.5)
    finally:
        await decoder.aclose()
    media_end, dispatched = ends[0]
    assert dispatched == before
    assert all(start < media_end for start in starts[:dispatched])
    assert max(starts) > media_end + 1.0


async def test_scripted_speech_does_not_unmute_an_interrupted_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """session.interrupt() does not reach the server with server-side turn detection, so it
    renders the reply to its end. A say() right after must not make the rest audible."""
    async with _avatar_session(monkeypatch) as session:
        avatar = AvatarSession(session._gemini_model)
        session._gemini_model._avatar_session = avatar
        output = _AvatarPlayoutOutput(avatar)
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        session._on_avatar_audio(_audio(8000))
        await output.capture_frame(gen.audio_ch.recv_nowait())
        output.flush()
        output.clear_buffer()
        _published_video(avatar)

        await output.capture_frame(_audio(1000))  # say() with a TTS model
        session._on_avatar_audio(_audio(8000))  # the server is still rendering the reply

        pushed, *_ = avatar._frame_ch.recv_nowait()
        assert isinstance(pushed, rtc.AudioFrame) and not any(bytes(pushed.data))
        session._gemini_model._avatar_session = None


async def test_a_decode_error_restarts_the_live_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The avatar stream carries the reply's audio too, so a stream that cannot be decoded
    leaves the agent mute until a new connection starts a new stream."""
    error = av.error.InvalidDataError(0, "malformed fragment")

    def failing_open(file: AvatarStreamDecoder, **kwargs: object) -> None:
        file.read(4096)
        raise error

    monkeypatch.setattr(_avatar_stream.av, "open", failing_open)
    async with _avatar_session(monkeypatch) as session:
        assert not session._route_avatar_media(_video_message(b"\x00" * 4096))

        await _wait_for(session._session_should_close.is_set)
        assert session._session_error is error


async def test_a_stream_that_never_decodes_stops_at_the_retry_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A connection that sends media is not one that worked: every new connection sends a
    stream the decoder cannot read, so the session must give up at its retry limit instead
    of reconnecting forever."""
    from google.genai.live import AsyncLive

    def failing_open(file: AvatarStreamDecoder, **kwargs: object) -> None:
        file.read(4096)
        raise av.error.InvalidDataError(0, "malformed fragment")

    connects: list[int] = []

    class _Live:
        session_id = "fake"

        async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
            yield types.LiveServerMessage(setup_complete=types.LiveServerSetupComplete())
            yield _video_message(b"\x00" * 4096)
            await asyncio.Event().wait()

        async def close(self) -> None:
            pass

        def __getattr__(self, name: str) -> Callable[..., Any]:
            # every send succeeds
            async def _send(*args: object, **kwargs: object) -> None:
                pass

            return _send

    @asynccontextmanager
    async def connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_Live]:
        connects.append(1)
        yield _Live()

    monkeypatch.setattr(_avatar_stream.av, "open", failing_open)
    monkeypatch.setattr(AsyncLive, "connect", connect)
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(
        model="gemini-3.8-live",
        avatar_config=types.AvatarConfig(avatar_name="Kira"),
        conn_options=APIConnectOptions(max_retry=2, retry_interval=0.0, timeout=5.0),
    )
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    try:
        # the decoder runs on its own thread, so wait on the real clock
        await _wait_for(lambda: any(not e.recoverable for e in errors), timeout=10.0)
    finally:
        await session.aclose()

    assert len(connects) == 3
    assert [e.recoverable for e in errors] == [True, True, False]


async def test_the_avatar_survives_a_failed_publish_and_a_failed_push(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed publish is retried and a failed push skips one frame, so neither leaves the
    session running with an avatar nobody can see or hear."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(avatar_module, "_PUBLISH_RETRY_MIN", 0.0)
    monkeypatch.setattr(avatar_module, "_PUBLISH_RETRY_MAX", 0.0)
    avatar = AvatarSession(RealtimeModel(avatar_config=types.AvatarConfig(avatar_name="Kira")))
    sync = _FakeSync()
    attempts: list[int] = []
    failed: list[object] = []

    async def publish(room: rtc.Room, width: int, height: int) -> None:
        attempts.append(width)
        if len(attempts) == 1:
            raise RuntimeError("publish failed")
        avatar._av_sync = sync  # type: ignore[assignment]

    async def push(frame: rtc.VideoFrame | rtc.AudioFrame) -> None:
        if not failed:
            failed.append(frame)
            raise RuntimeError("push failed")
        sync.pushed.append(frame)

    monkeypatch.setattr(avatar, "_publish_tracks", publish)
    monkeypatch.setattr(sync, "push", push)
    frames = [_solid_frame(value) for value in (1, 2, 3, 4)]
    for frame in frames:
        avatar._push_frame(frame)
    avatar._frame_ch.close()

    await avatar._forward_frames(_FakeRoom(connected=True))  # type: ignore[arg-type]

    assert attempts == [_WIDTH, _WIDTH]
    assert failed == [frames[1]]
    assert sync.pushed == frames[2:]


def _avatar_for(monkeypatch: pytest.MonkeyPatch) -> tuple[AvatarSession, _AvatarPlayoutOutput]:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    model = RealtimeModel(avatar_config=types.AvatarConfig(avatar_name="Kira"))
    avatar = AvatarSession(model)
    output = _AvatarPlayoutOutput(avatar)
    avatar._playout = output
    return avatar, output


def _counts(frames: list[rtc.VideoFrame | rtc.AudioFrame]) -> tuple[int, int]:
    video = sum(isinstance(f, rtc.VideoFrame) for f in frames)
    return video, len(frames) - video


async def test_scripted_speech_over_a_backlog_keeps_the_video(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A say() that starts while frames are queued (a greeting in on_enter, during the
    decoder's probe backlog) rides on idle frames, video included, so none of them may be
    dropped as backlog while it plays."""
    avatar, output = _avatar_for(monkeypatch)
    for value in range(40):
        avatar._push_frame(_audio(0))
        avatar._push_frame(_solid_frame(value))
    for _ in range(100):
        await output.capture_frame(_audio(1000))  # say() with a TTS model, 1 s

    sync = await _forward_all(avatar)

    assert _counts(sync.pushed) == (40, 40)


async def test_speech_cut_by_an_interruption_does_not_delay_what_follows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply delivered faster than real time leaves a backlog. Once the user barges in,
    nothing of it is left to play, so it must not hold back the frames behind it."""
    avatar, output = _avatar_for(monkeypatch)
    for value in range(30):
        avatar._push_frame(_audio(8000))
        avatar._push_frame(_solid_frame(value))
    output.clear_buffer()
    output.on_attached()
    avatar._set_audio_muted(False)
    for _ in range(3):
        avatar._push_frame(_audio(8000))  # the answer
        avatar._push_frame(_solid_frame(250))

    sync = await _forward_all(avatar)

    assert _counts(sync.pushed)[0] < 10
    assert _peaks(sync.pushed)[-3:] == [8000, 8000, 8000]


async def test_a_pause_between_words_keeps_its_audio_under_a_backlog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Quiet audio of a short pause inside a reply is dropped from a backlog only when its
    video is, or the lips fall behind the voice by every pause."""
    avatar, _ = _avatar_for(monkeypatch)
    for clause in range(3):
        for _ in range(12):
            avatar._push_frame(_audio(8000))
            avatar._push_frame(_solid_frame(clause))
        for _ in range(5):
            avatar._push_frame(_audio(0))
            avatar._push_frame(_solid_frame(clause))

    sync = await _forward_all(avatar)

    assert _counts(sync.pushed) == (51, 51)


async def test_the_avatar_publishes_once_the_room_connects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AgentSession.start() can connect the room after the first video frame decodes. The
    avatar waits for the connection and keeps the frames, instead of stopping for good."""
    avatar, _ = _avatar_for(monkeypatch)
    room = _FakeRoom(connected=False)
    sync = _FakeSync()
    published: list[int] = []

    async def publish(room: rtc.Room, width: int, height: int) -> None:
        if not room.isconnected():
            raise RuntimeError("cannot access local participant before connecting")
        published.append(width)
        avatar._av_sync = sync  # type: ignore[assignment]

    monkeypatch.setattr(avatar, "_publish_tracks", publish)
    task = asyncio.create_task(avatar._forward_frames(room))  # type: ignore[arg-type]
    frames: list[rtc.VideoFrame | rtc.AudioFrame] = [_solid_frame(1), _audio(8000)]
    for frame in frames:
        avatar._push_frame(frame)
    for _ in range(10):
        await asyncio.sleep(0)
    assert not published and not avatar._frame_ch.closed

    room.connect()
    avatar._frame_ch.close()
    await task

    assert published == [_WIDTH]
    assert sync.pushed == frames


async def test_scripted_speech_in_two_formats_keeps_its_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each format of scripted audio gets a resampler of its own, and a line's last samples
    leave the resampler when the line ends."""
    avatar, output = _avatar_for(monkeypatch)

    def _tone(rate: int, channels: int) -> rtc.AudioFrame:
        samples = rate // 100
        return rtc.AudioFrame(
            data=np.full(samples * channels, 1000, dtype=np.int16).tobytes(),
            sample_rate=rate,
            num_channels=channels,
            samples_per_channel=samples,
        )

    for _ in range(100):
        await output.capture_frame(_tone(16000, 1))
    output.flush()
    first = len(avatar._local_audio) / 2 / AVATAR_AUDIO_SAMPLE_RATE
    for _ in range(100):
        await output.capture_frame(_tone(48000, 2))
    output.flush()
    second = len(avatar._local_audio) / 2 / AVATAR_AUDIO_SAMPLE_RATE - first

    assert first == pytest.approx(1.0, abs=0.01)
    assert second == pytest.approx(1.0, abs=0.01)


async def test_a_local_interruption_before_the_first_speech_frame_stays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With server-side turn detection, session.interrupt() sends the server nothing. A reply
    interrupted after its transcript opened it but before its speech decoded stays muted."""
    async with _avatar_session(monkeypatch) as session:
        avatar = _FakeAvatar()
        session._gemini_model._avatar_session = avatar  # type: ignore[assignment]
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None
        avatar._set_audio_muted(True)  # clear_buffer() on the session's audio output
        session.interrupt()

        session._on_avatar_audio(_audio(8000))

        assert avatar.muted
        assert gen.audio_ch.empty()
        session._gemini_model._avatar_session = None


async def test_the_end_of_a_closed_turn_does_not_feed_the_next_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frames received before a turn_complete can decode after the next reply opened (the
    user's transcript after a barge-in). They belong to the old reply."""
    async with _avatar_session(monkeypatch) as session:
        avatar = _FakeAvatar()
        session._gemini_model._avatar_session = avatar  # type: ignore[assignment]
        session._start_new_generation()
        old = session._current_generation
        assert old is not None
        session._on_avatar_audio(_audio(8000))
        assert not old.audio_ch.empty()
        session._handle_server_content(types.LiveServerContent(interrupted=True))
        avatar._set_audio_muted(True)
        session._handle_server_content(types.LiveServerContent(turn_complete=True))
        assert session._avatar_turn_open  # its frames are still decoding
        session._start_new_generation()
        new = session._current_generation
        assert new is not None and new is not old

        session._on_avatar_audio(_audio(8000))

        assert avatar.muted
        assert new.audio_ch.empty()
        session._gemini_model._avatar_session = None


async def test_speech_after_a_handoff_to_another_model_is_not_queued(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Scripted speech is carried by frames of the model's stream. Once no agent uses the
    model, it can never play, so it must not pile up for later."""
    avatar, output = _avatar_for(monkeypatch)
    model = avatar._model
    model._avatar_session = avatar
    session = model.session()
    await session.aclose()

    with caplog.at_level(logging.WARNING):
        for _ in range(10):
            await output.capture_frame(_audio(1000))
    assert not avatar._local_audio
    assert sum("must use the avatar's RealtimeModel" in r.message for r in caplog.records) == 1

    session = model.session()
    await output.capture_frame(_audio(1000))
    assert avatar._local_audio
    await session.aclose()
    model._avatar_session = None


async def test_a_reconnect_drops_scripted_speech_its_clock_already_played(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new connection starts a new stream: the quiet counters and held frames start over,
    and scripted speech whose playout passed during the gap is not heard late."""
    avatar, output = _avatar_for(monkeypatch)
    avatar._on_stream_started()
    for _ in range(100):
        await output.capture_frame(_audio(1000))  # 1 s
    assert output._started_at is not None
    output._started_at -= 0.75  # the reconnect took 0.75 s
    avatar._quiet_frames = 0
    avatar._held_frames = [_solid_frame(1)]

    avatar._on_stream_started()

    assert len(avatar._local_audio) / 2 / AVATAR_AUDIO_SAMPLE_RATE == pytest.approx(0.25, abs=0.02)
    assert avatar._quiet_frames == avatar_module._QUIET_VIDEO_FRAMES
    assert avatar._held_frames is None


async def test_no_drain_is_due_while_the_decoder_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """av.open() reads ahead to probe the stream and dispatches none of it until it returns,
    so a marker received in the first second must wait for those frames."""
    events: list[str] = []
    decoder = AvatarStreamDecoder(
        on_video=lambda _: events.append("frame"), on_audio=lambda _: None
    )
    chunks = _fragmented_mp4_chunks(seconds=2.0, peak=0)
    try:
        for chunk in chunks[:5]:
            decoder.push(chunk)
        decoder.call_when_drained(lambda: events.append("drained"))
        for chunk in chunks[5:]:
            decoder.push(chunk)
        await _wait_for(lambda: "drained" in events)
        assert events[0] == "frame"
    finally:
        await decoder.aclose()


async def test_closing_the_avatar_from_a_function_tool_does_not_wait_on_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool runs inside the speech that called it, so closing the avatar there must not
    interrupt that speech and wait for it to end."""
    avatar, output = _avatar_for(monkeypatch)
    previous = _AvatarPlayoutOutput(AvatarSession(avatar._model))

    class _Speech:
        def done(self) -> bool:
            return False

        def interrupt(self, *, force: bool = False) -> None:
            raise AssertionError("the tool's own speech must not be interrupted")

    class _Output:
        audio: object = output

        def replace_audio_tail(self, sink: object) -> None:
            self.audio = sink

    class _AgentSession:
        output = _Output()
        current_speech = None

        def off(self, *_: object) -> None:
            pass

    speech = _Speech()
    agent_session = _AgentSession()
    avatar._agent_session = agent_session  # type: ignore[assignment]
    avatar._previous_audio_tail = previous
    monkeypatch.setattr(
        "livekit.agents.voice.avatar._types.get_job_context", lambda required=False: None
    )
    token = avatar_module._SpeechHandleContextVar.set(speech)  # type: ignore[arg-type]
    try:
        # the reply's audio is all sent, and its playout is still running
        await output.capture_frame(_audio(4800))
        output.flush()
        await avatar.aclose()
    finally:
        avatar_module._SpeechHandleContextVar.reset(token)

    assert agent_session.output.audio is previous


async def test_a_tool_closing_the_avatar_drops_the_rest_of_its_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On Vertex a tool runs while the sentence announcing it is still being delivered. When
    it closes the avatar, the rest of that sentence must not play on the restored output:
    the audio goes back only once the speech stops sending it."""
    from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities, _AudioSinkProxy

    avatar, output = _avatar_for(monkeypatch)

    class _Recorder(AudioOutput):
        def __init__(self) -> None:
            super().__init__(label="room", capabilities=AudioOutputCapabilities(pause=False))
            self.frames = 0

        async def capture_frame(self, frame: rtc.AudioFrame) -> None:
            await super().capture_frame(frame)
            self.frames += 1

        def flush(self) -> None:
            super().flush()

        def clear_buffer(self) -> None:
            pass

    previous = _Recorder()
    proxy = _AudioSinkProxy(output)
    proxy.on_attached()

    class _Speech:
        def done(self) -> bool:
            return False

        def interrupt(self, *, force: bool = False) -> None:
            raise AssertionError("the tool's own speech must not be interrupted")

    class _Output:
        audio: object = proxy

        def replace_audio_tail(self, sink: AudioOutput) -> None:
            proxy.set_next_in_chain(sink)

    class _AgentSession:
        output = _Output()
        current_speech = None

        def off(self, *_: object) -> None:
            pass

    started: list[float] = []
    finished: list[PlaybackFinishedEvent] = []
    proxy.on("playback_started", lambda ev: started.append(ev.created_at))
    proxy.on("playback_finished", finished.append)
    avatar._agent_session = _AgentSession()  # type: ignore[assignment]
    avatar._previous_audio_tail = previous
    monkeypatch.setattr(
        "livekit.agents.voice.avatar._types.get_job_context", lambda required=False: None
    )
    token = avatar_module._SpeechHandleContextVar.set(_Speech())  # type: ignore[arg-type]
    try:
        for _ in range(10):
            await proxy.capture_frame(_audio(4800))
        await avatar.aclose()
        # about 2 s of the sentence still to come after the call
        for _ in range(45):
            await proxy.capture_frame(_audio(4800))
        assert proxy.next_in_chain is output
        assert previous.frames == 0
        assert len(started) == 1
        assert [ev.interrupted for ev in finished] == [True]

        proxy.flush()
    finally:
        avatar_module._SpeechHandleContextVar.reset(token)

    assert proxy.next_in_chain is previous
    assert previous.frames == 0
    assert len(finished) == 1
    # the next segment plays on the restored output
    await proxy.capture_frame(_audio(4800))
    assert previous.frames == 1


async def test_the_interruption_a_new_reply_starts_does_not_mute_that_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opening an agent-initiated generation emits input_speech_started, which makes the
    session call interrupt() for the playout before it. That must not mark the new reply."""
    async with _avatar_session(monkeypatch) as session:
        avatar = _FakeAvatar()
        session._gemini_model._avatar_session = avatar  # type: ignore[assignment]
        session.on("input_speech_started", lambda _: session.interrupt())
        avatar._set_audio_muted(True)
        session._start_new_generation()
        gen = session._current_generation
        assert gen is not None

        session._on_avatar_audio(_audio(8000))

        assert not avatar.muted
        assert not gen.audio_ch.empty()
        session._gemini_model._avatar_session = None


async def test_gemini_live_1_reply_keeps_a_message_with_an_image_as_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _make_connected_session(monkeypatch, model="gemini-live-1") as session:
        session._history_seeded = True
        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(
            role="user",
            content=["what is this?", llm.ImageContent(image="data:image/png;base64,iVBORw0KGgo=")],
        )
        await session.update_chat_ctx(chat_ctx)
        fut = session.generate_reply()
        sent = await _drain_sent(session)
        fut.cancel()
        assert [type(m).__name__ for m in sent] == ["_ChatCtxContent", "_ReplyRequest"]
        assert sent[1].text == "."  # type: ignore[attr-defined]


async def test_gemini_live_1_stale_reply_in_the_queue_goes_out_as_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _make_session(monkeypatch, model="gemini-live-1") as session:
        session._msg_ch = utils.aio.Chan[ClientEvents]()
        msg = session._chat_ctx.add_message(role="user", content="where is my order?")
        session._live_input_ids.add(msg.id)
        fut = session.generate_reply()
        fut.cancel()
        outgoing = session._outgoing(session._msg_ch)
        first = await anext(outgoing)
        await outgoing.aclose()
        assert isinstance(first, _ChatCtxContent) and first.item_ids == {msg.id}


async def test_gemini_live_1_fresh_reconnect_asks_again_for_a_pending_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = _scripted_connect(monkeypatch, [])
    session = RealtimeModel(model="gemini-live-1").session()
    try:
        await session.update_chat_ctx(llm.ChatContext.empty())
        await _wait_for_socket(opened, 1)
        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        await session.update_chat_ctx(chat_ctx)
        fut = session.generate_reply()
        await asyncio.sleep(0.05)
        assert _texts(opened[0].sent) == [["where is my order?"]]

        session._mark_restart_needed(on_error=True)
        await _wait_for_socket(opened, 2)
        assert _texts(opened[1].sent) == [["where is my order?"]]
        fut.cancel()
    finally:
        await session.aclose()


@pytest.mark.parametrize("connected", [False, True])
async def test_gemini_live_1_changed_tool_definition(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, connected: bool
) -> None:
    """A tool redefined under the same name: before the first connect it replaces the
    declared one; after it, calls are refused (their arguments follow the old schema) until a
    new session declares it."""

    @llm.function_tool(name="lookup")
    async def lookup_v1(order_id: str) -> str:
        """Look up an order."""
        return ""

    @llm.function_tool(name="lookup")
    async def lookup_v2(order_id: str, region: str) -> str:
        """Look up an order in a region."""
        return ""

    async with _make_connected_session(monkeypatch, **_live_1_high()) as session:
        session._has_connected = False
        await session.update_tools([lookup_v1])
        session._has_connected = connected
        session._session_should_close.clear()
        with caplog.at_level(logging.WARNING):
            await session.update_tools([lookup_v2])
        call = types.LiveServerToolCall(
            function_calls=[types.FunctionCall(id="fc_1", name="lookup", args={})]
        )
        if connected:
            assert any("applies from the next new session" in r.message for r in caplog.records)
            assert not session._refuse_unavailable_calls(call)
            assert not session._session_should_close.is_set()
            session._declare_allowed_tools(keep_function_tools=False)  # as a new session does
            call.function_calls = [types.FunctionCall(id="fc_2", name="lookup", args={})]
        else:
            assert session._session_should_close.is_set()
        assert session._refuse_unavailable_calls(call)


async def test_gemini_live_1_refusals_share_the_rejection_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _make_connected_session(monkeypatch, **_live_1_high()) as session:
        session._has_connected = False
        await session.update_tools([end_call])
        session._has_connected = True
        await session.update_tools([])
        session._start_new_generation()
        for n in range(MAX_TOOL_CALL_REJECTIONS + 2):
            session._refuse_unavailable_calls(
                types.LiveServerToolCall(
                    function_calls=[types.FunctionCall(id=f"fc_{n}", name="end_call", args={})]
                )
            )
        sent = [
            m for m in await _drain_sent(session) if isinstance(m, types.LiveClientToolResponse)
        ]
        assert len(sent) == MAX_TOOL_CALL_REJECTIONS
        assert "isn't available right now" in str(sent[0].function_responses[0].response)  # type: ignore[index]


async def test_gemini_live_1_warns_that_provider_tools_stay_active(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from livekit.plugins.google.tools import GoogleSearch

    async with _make_session(monkeypatch, **_live_1_high()) as session:
        await session.update_tools([GoogleSearch(), end_call])
        session._has_connected = True
        with caplog.at_level(logging.WARNING):
            await session.update_tools([end_call])
        assert any("can't drop provider tools" in r.message for r in caplog.records)


async def test_gemini_live_1_provider_tools_follow_the_latest_set(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Function tools seen before the first connect stay declared for a narrowing to be
    restored; provider tools follow the latest set, and a new session declares only the
    tools allowed now."""
    from livekit.plugins.google.tools import GoogleSearch

    search = GoogleSearch()
    async with _make_session(monkeypatch, **_live_1_high()) as session:
        await session.update_tools([search, end_call])
        await session.update_tools([_restart_tool])
        assert set(session._server_tools) == {"end_call", "_restart_tool"}

        await session.update_tools([search, end_call])
        session._has_connected = True
        with caplog.at_level(logging.WARNING):
            await session.update_tools([end_call])
        assert any("can't drop provider tools" in r.message for r in caplog.records)
        assert search.id in session._server_tools

        session._declare_allowed_tools(keep_function_tools=not session._has_connected)
        assert set(session._server_tools) == {"end_call"}


async def test_gemini_live_1_description_change_refuses_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    @llm.function_tool(name="lookup")
    async def lookup_v1(order_id: str) -> str:
        """Look up an order."""
        return ""

    @llm.function_tool(name="lookup")
    async def lookup_v2(order_id: str) -> str:
        """Find an order by its id."""
        return ""

    async with _make_connected_session(monkeypatch, **_live_1_high()) as session:
        session._has_connected = False
        await session.update_tools([lookup_v1])
        session._has_connected = True
        session._session_should_close.clear()
        with caplog.at_level(logging.DEBUG, logger="livekit.plugins.google"):
            await session.update_tools([lookup_v2])
        call = types.LiveServerToolCall(
            function_calls=[types.FunctionCall(id="fc_1", name="lookup", args={})]
        )
        assert session._refuse_unavailable_calls(call)
        assert not session._session_should_close.is_set()
        assert not any("applies from the next new session" in r.message for r in caplog.records)
        assert any("keeps the old ones" in r.message for r in caplog.records)


async def test_gemini_live_1_reply_on_a_closed_session_fails_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _make_session(monkeypatch, model="gemini-live-1") as session:
        assert session._msg_ch.closed
        fut = session.generate_reply()
        assert fut.done()
        with pytest.raises(llm.RealtimeError):
            fut.result()
        assert session._pending_generation_fut is None


async def test_gemini_live_1_argument_description_change_refuses_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    @llm.function_tool(name="lookup")
    async def lookup_v1(order_id: Annotated[str, Field(description="the order")]) -> str:
        """Look up an order."""
        return ""

    @llm.function_tool(name="lookup")
    async def lookup_v2(
        order_id: Annotated[str, Field(description="the id printed on the receipt")],
    ) -> str:
        """Look up an order."""
        return ""

    async with _make_connected_session(monkeypatch, **_live_1_high()) as session:
        session._has_connected = False
        await session.update_tools([lookup_v1])
        session._has_connected = True
        declared = session._server_tools["lookup"]
        with caplog.at_level(logging.DEBUG, logger="livekit.plugins.google"):
            await session.update_tools([lookup_v2])
        assert session._allowed_tools["lookup"].full != declared.full
        call = types.LiveServerToolCall(
            function_calls=[types.FunctionCall(id="fc_1", name="lookup", args={})]
        )
        assert session._refuse_unavailable_calls(call)
        assert any("keeps the old ones" in r.message for r in caplog.records)


async def test_gemini_live_1_tool_warnings_are_once_per_tool(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from livekit.plugins.google.tools import GoogleSearch

    async with _make_session(monkeypatch, **_live_1_high()) as session:
        await session.update_tools([GoogleSearch(), end_call])
        session._has_connected = True
        with caplog.at_level(logging.WARNING):
            for _ in range(3):
                await session.update_tools([end_call])
                await session.update_tools([end_call, _restart_tool])
        warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        assert sum("can't drop provider tools" in m for m in warnings) == 1
        assert sum("can't change tools" in m for m in warnings) == 1


async def test_gemini_live_1_unchanged_tool_objects_reuse_their_declaration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from livekit.plugins.google.realtime import realtime_api

    async with _make_session(monkeypatch, **_live_1_high()) as session:
        await session.update_tools([end_call])
        built: list[llm.Tool] = []
        real = realtime_api._declaration
        monkeypatch.setattr(
            realtime_api,
            "_declaration",
            lambda tool, **kw: (built.append(tool), real(tool, **kw))[1],
        )
        await session.update_tools([end_call, _restart_tool])
        await session.update_tools([end_call])
        assert [tool.id for tool in built] == ["_restart_tool"]


async def test_gemini_live_1_reply_during_the_fresh_send_does_not_repeat_the_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply asked for while the fresh connect is still sending the input must not carry
    that input again."""
    from google.genai.live import AsyncLive

    release = asyncio.Event()
    sending = asyncio.Event()

    class _SlowSocket(_FakeLiveSession):
        async def send_client_content(self, *, turns: object, turn_complete: bool) -> None:
            sending.set()
            await release.wait()
            await super().send_client_content(turns=turns, turn_complete=turn_complete)

    sockets: list[_FakeLiveSession] = []

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLiveSession]:
        sockets.append(_SlowSocket())
        yield sockets[-1]

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)
    session = RealtimeModel(model="gemini-live-1").session()
    try:
        await session.update_chat_ctx(llm.ChatContext.empty())
        chat_ctx = session.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="where is my order?")
        await session.update_chat_ctx(chat_ctx)
        await sending.wait()
        fut = session.generate_reply()
        release.set()
        await asyncio.sleep(0.05)
        fut.cancel()
        assert _texts(sockets[0].sent) == [["where is my order?"], ["."]]
    finally:
        await session.aclose()
