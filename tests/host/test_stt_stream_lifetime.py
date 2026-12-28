"""How long a session's recognition stream lives: past a handoff, and past its own failure."""

from __future__ import annotations

from collections.abc import AsyncIterable

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    Agent,
    APIConnectOptions,
    APIError,
    CloseEvent,
    CloseReason,
    ModelSettings,
    RunContext,
    VoiceSession,
    stt,
)
from livekit.agents.voice.agent_session import SessionConnectOptions
from tests.fakes import FakeAudioInput, FakeSTT, audio_frame, until


class CountingSTT(FakeSTT):
    """Counts the streams the session opened, and keeps the last one."""

    opened = 0
    last: stt.RecognizeStream

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS, **_: object
    ) -> stt.RecognizeStream:
        self.opened += 1
        self.last = super().stream(conn_options=conn_options)
        return self.last


async def test_a_handoff_keeps_the_open_recognition() -> None:
    """The next agent hears through the stream already open."""
    recognizer = CountingSTT(["hello"])
    session = VoiceSession(stt=recognizer, vad=None)
    session.input.audio = microphone = FakeAudioInput()
    heard: list[str] = []
    session.on("user_input_transcribed", lambda ev: heard.append(ev.transcript))
    async with session:
        await session.start(Agent(instructions="First.", name="first"))
        microphone.push(audio_frame())
        session.update_agent(Agent(instructions="Second.", name="second"))
        await until(lambda: session.current_agent.name == "second", "the handoff")
        microphone.speak()
        await until(lambda: heard == ["hello"], "the second agent heard the user")
        assert recognizer.opened == 1


async def test_a_recognition_that_gave_up_is_opened_again() -> None:
    """One dead stream is an ``error`` event, not the end of listening for the call."""
    recognizer = CountingSTT(
        ["hello", APIError("socket died", kind="invalid_request"), "still here"]
    )
    session = VoiceSession(stt=recognizer, vad=None)
    session.input.audio = microphone = FakeAudioInput()
    heard: list[str] = []
    session.on("user_input_transcribed", lambda ev: heard.append(ev.transcript))
    async with session:
        await session.start(Agent(instructions="Listen."))
        microphone.speak()
        await until(lambda: heard == ["hello"], "the first words")
        for _ in range(3):
            microphone.speak()
        await until(lambda: "still here" in heard, "words after the failure", timeout=5)
        # its timestamps count from the call's first audio, not from its own
        assert recognizer.last.start_time_offset >= 0.5


async def test_an_stt_node_moves_to_the_next_agent() -> None:
    """A registered `stt_node` hears each agent's audio as that agent, on a stream of its own."""
    session = VoiceSession(stt=FakeSTT(), vad=None)
    session.input.audio = FakeAudioInput()
    listening: list[str] = []

    @session.stt_node
    def listen(
        ctx: RunContext, audio: AsyncIterable[rtc.AudioFrame], model_settings: ModelSettings
    ) -> AsyncIterable[stt.SpeechEvent]:
        listening.append(ctx.agent.name)
        return session.default.stt_node(ctx, audio, model_settings)

    async with session:
        await session.start(Agent(instructions="First.", name="first"))
        await until(lambda: listening == ["first"], "the first agent listens")
        session.update_agent(Agent(instructions="Second.", name="second"))
        await until(lambda: listening == ["first", "second"], "the second agent listens")


async def test_a_recognition_that_keeps_failing_closes_the_session() -> None:
    """Reopening stops at `max_unrecoverable_errors`: the error after it closes the session."""
    recognizer = CountingSTT([APIError("refused", kind="auth") for _ in range(5)])
    session = VoiceSession(
        stt=recognizer, vad=None, conn_options=SessionConnectOptions(max_unrecoverable_errors=1)
    )
    session.input.audio = FakeAudioInput()
    closed: list[CloseEvent] = []
    session.on("close", closed.append)
    async with session:
        await session.start(Agent(instructions="Listen."))
        await until(lambda: closed, "the session closed", timeout=5)
    assert closed[0].reason == CloseReason.ERROR
    assert recognizer.opened == 2
