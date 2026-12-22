from __future__ import annotations

from collections.abc import Callable

import pytest

from livekit import rtc
from livekit.agents import tokenize
from livekit.agents.tts import (
    TTS,
    AudioEmitter,
    ChunkedStream,
    FallbackAdapter,
    StreamAdapter,
    TTSCapabilities,
)
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    USERDATA_TIMED_TRANSCRIPT,
    APIConnectOptions,
    TimedString,
)

pytestmark = pytest.mark.unit

SAMPLE_RATE = 24000


class FramedChunkedStream(ChunkedStream):
    """Speaks each sentence as 100 ms frames."""

    def __init__(
        self,
        *,
        tts: TTS,
        input_text: str,
        frames: int,
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._frames = frames

    async def _run(self, output_emitter: AudioEmitter) -> None:
        output_emitter.initialize(
            request_id="req",
            sample_rate=self._tts.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
        )
        samples = self._tts.sample_rate // 10
        for _ in range(self._frames):
            output_emitter.push_frame(
                rtc.AudioFrame(b"\0\0" * samples, self._tts.sample_rate, 1, samples)
            )


class FramedTTS(TTS):
    def __init__(self, frames_for: Callable[[str], int], sample_rate: int = SAMPLE_RATE) -> None:
        super().__init__(
            capabilities=TTSCapabilities(streaming=False),
            sample_rate=sample_rate,
            num_channels=1,
        )
        self._frames_for = frames_for

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        return FramedChunkedStream(
            tts=self,
            input_text=text,
            frames=self._frames_for(text),
            conn_options=conn_options,
        )


@pytest.mark.parametrize("rate", [None, SAMPLE_RATE, 48000])
async def test_marks_sentence_ends(rate: int | None) -> None:
    source: TTS = FramedTTS(lambda text: 1 if text.startswith("The first") else 3)
    if rate is not None:
        source = FallbackAdapter([source, FramedTTS(lambda _: 1, rate)])

    adapter = StreamAdapter(tts=source, sentence_tokenizer=tokenize.basic.SentenceTokenizer())
    marks: list[TimedString] = []
    async with adapter.stream() as stream:
        stream.push_text("The first sentence is spoken in a single frame. ")
        stream.push_text("The second sentence takes three frames to speak.")
        stream.end_input()
        async for audio in stream:
            marks.extend(audio.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, []))
    await adapter.aclose()

    assert len(marks) == 4
    assert marks[0].startswith("The first")
    assert marks[0].start_time == 0
    assert marks[1] == ""
    assert marks[1].end_time == pytest.approx(0.1)
    assert marks[2].startswith("The second")
    assert marks[2].start_time == pytest.approx(0.1)
    assert marks[3] == ""
    assert marks[3].end_time == pytest.approx(0.4)
