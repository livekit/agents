from __future__ import annotations

import base64
import io
import json
import wave
from collections.abc import AsyncIterator
from typing import Any

import pytest

from livekit.agents import Agent, AgentSession
from livekit.agents.voice.io import TextOutput
from livekit.agents.voice.transcription.synchronizer import TranscriptSynchronizer
from livekit.plugins.typecast import tts as typecast_tts

from .fake_io import FakeAudioOutput
from .fake_llm import FakeLLM

pytestmark = pytest.mark.unit


def _wav_bytes() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(32000)
        wav.writeframes(b"\x00\x00" * 3200)
    return output.getvalue()


class _FakeContent:
    def __init__(self, body: bytes) -> None:
        self._body = body

    async def iter_any(self) -> AsyncIterator[bytes]:
        # Exercise buffering of a fragmented NDJSON record, with no socket or network.
        yield self._body[:11]
        yield self._body[11:]


class _FakeResponse:
    status = 200
    reason = "OK"
    content_type = "application/x-ndjson"

    def __init__(self, body: bytes) -> None:
        self.content = _FakeContent(body)

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


class _FakeHTTPSession:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.requests: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.requests.append({"url": url, **kwargs})
        return _FakeResponse(self.body)


class _RecordingAudioOutput(FakeAudioOutput):
    def __init__(self) -> None:
        super().__init__(sample_rate=32000)
        self.frames = []

    async def capture_frame(self, frame: Any) -> None:
        self.frames.append(frame)
        await super().capture_frame(frame)


class _RecordingTextOutput(TextOutput):
    def __init__(self) -> None:
        super().__init__(label="test-transcript", next_in_chain=None)
        self.parts: list[str] = []
        self.flush_count = 0

    async def capture_text(self, text: str) -> None:
        self.parts.append(text)

    def flush(self) -> None:
        self.flush_count += 1


def _mock_ndjson() -> bytes:
    event = {
        "audio": base64.b64encode(_wav_bytes()).decode("ascii"),
        "words": [
            {"text": "Hello", "start": 0.0, "end": 0.04},
            {"text": "friend.", "start": 0.04, "end": 0.1},
        ],
    }
    return json.dumps(event).encode() + b"\n"


async def test_agent_session_routes_typecast_audio_and_aligned_words_to_outputs() -> None:
    http_session = _FakeHTTPSession(_mock_ndjson())
    provider = typecast_tts.TTS(api_key="test-key", http_session=http_session)  # type: ignore[arg-type]
    audio_output = _RecordingAudioOutput()
    text_output = _RecordingTextOutput()
    synchronizer = TranscriptSynchronizer(
        next_in_chain_audio=audio_output,
        next_in_chain_text=text_output,
    )
    session = AgentSession[None](
        llm=FakeLLM(),
        tts=provider,
        use_tts_aligned_transcript=True,
        vad=None,
        turn_handling={"turn_detection": None},
        aec_warmup_duration=None,
    )
    session.output.audio = synchronizer.audio_output
    session.output.transcription = synchronizer.text_output

    try:
        await session.start(Agent(instructions="Say the supplied text."))
        speech = session.say("Hello there.", add_to_chat_ctx=False)
        await speech.wait_for_playout()
    finally:
        await session.aclose()
        await synchronizer.aclose()

    assert len(http_session.requests) == 1
    assert http_session.requests[0]["json"]["text"] == "Hello there."
    assert audio_output.frames
    played_duration = sum(frame.duration for frame in audio_output.frames)
    assert 0.1 <= played_duration <= 0.12
    assert "".join(text_output.parts) == "Hello friend."
    assert text_output.flush_count >= 1
