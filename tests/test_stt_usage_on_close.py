from __future__ import annotations

import asyncio
from typing import Any

import pytest

from livekit.agents import Agent, AgentSession
from livekit.agents.stt import RecognitionUsage, SpeechEvent, SpeechEventType
from livekit.agents.types import APIConnectOptions

from .fake_io import FakeAudioInput, FakeAudioOutput
from .fake_llm import FakeLLM
from .fake_stt import FakeRecognizeStream, FakeSTT
from .fake_tts import FakeTTS
from .fake_vad import FakeVAD

pytestmark = pytest.mark.unit

USAGE_REPORTED_ON_CLOSE = 4.0


class _UsageOnCloseStream(FakeRecognizeStream):
    """Reports usage while the stream is being closed, the way providers that bill
    connection lifetime (e.g. Deepgram) emit their final remainder."""

    async def _run(self) -> None:
        try:
            await super()._run()
        finally:
            self._event_ch.send_nowait(
                SpeechEvent(
                    type=SpeechEventType.RECOGNITION_USAGE,
                    recognition_usage=RecognitionUsage(audio_duration=USAGE_REPORTED_ON_CLOSE),
                )
            )


class _UsageOnCloseSTT(FakeSTT):
    def __init__(self) -> None:
        super().__init__()
        self.streams: list[_UsageOnCloseStream] = []

    def stream(self, *, conn_options: APIConnectOptions, **kwargs: Any) -> _UsageOnCloseStream:
        stream = _UsageOnCloseStream(stt=self, conn_options=conn_options)
        self.streams.append(stream)
        return stream


async def test_stt_usage_reported_while_closing_is_counted() -> None:
    stt = _UsageOnCloseSTT()
    session = AgentSession[None](
        vad=FakeVAD(),
        stt=stt,
        llm=FakeLLM(),
        tts=FakeTTS(),
        turn_handling={"turn_detection": None},
        aec_warmup_duration=None,
    )
    audio_input = FakeAudioInput()
    session.input.audio = audio_input
    session.output.audio = FakeAudioOutput()

    await session.start(Agent(instructions="test"))
    audio_input.push(0.1)
    for _ in range(100):
        if stt.streams:
            break
        await asyncio.sleep(0.01)
    assert stt.streams, "the session never opened an STT stream"

    await session.aclose()

    stt_usage = [usage for usage in session.usage.model_usage if usage.type == "stt_usage"]
    assert sum(usage.audio_duration for usage in stt_usage) == USAGE_REPORTED_ON_CLOSE
