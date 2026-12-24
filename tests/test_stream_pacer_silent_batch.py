from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from livekit.agents.tokenize import basic
from livekit.agents.tts import SentenceStreamPacer

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

SENTENCES = [
    "One moment please.",
    "Your order has shipped today.",
    "It arrives on Friday morning.",
    "Is there anything else?",
]


class FakeEmitter:
    def __init__(self) -> None:
        self.duration = 0.0
        self._dst_ch = SimpleNamespace(closed=False)

    def pushed_duration(self) -> float:
        return self.duration


async def _speak(*, silent: set[int], ttfb: float = 0.2) -> tuple[list[str], list[float]]:
    """Run the pacer against a TTS that makes no audio for the batches in ``silent``."""
    emitter = FakeEmitter()
    pacer = SentenceStreamPacer(min_remaining_audio=0.5, max_text_length=1)
    stream = pacer.wrap(
        sent_stream=basic.SentenceTokenizer(min_sentence_len=1).stream(),
        audio_emitter=emitter,  # type: ignore[arg-type]
    )
    loop = asyncio.get_running_loop()
    batches: list[str] = []
    sent_at: list[float] = []

    async def synthesize(index: int) -> None:
        if index in silent:
            return
        await asyncio.sleep(ttfb)
        emitter.duration += 1.0

    async def consume() -> None:
        async for ev in stream:
            sent_at.append(loop.time())
            batches.append(ev.token)
            tasks.append(asyncio.create_task(synthesize(len(batches) - 1)))

    tasks: list[asyncio.Task[None]] = []
    stream.push_text(" ".join(SENTENCES))
    stream.end_input()
    try:
        await asyncio.wait_for(consume(), timeout=60)
    finally:
        await stream.aclose()
        await asyncio.gather(*tasks)
    return batches, sent_at


@pytest.mark.parametrize("silent", [{0}, {1}, {0, 1, 2}])
async def test_batch_without_audio_does_not_stall_the_reply(silent: set[int]) -> None:
    batches, _ = await _speak(silent=silent)
    assert " ".join(batches) == " ".join(SENTENCES)


async def test_slow_first_audio_is_still_paced() -> None:
    """A TTS that is merely slow keeps its pacing: one batch at a time, after its audio."""
    batches, sent_at = await _speak(silent=set(), ttfb=1.5)
    assert " ".join(batches) == " ".join(SENTENCES)
    assert all(b - a >= 1.5 for a, b in zip(sent_at, sent_at[1:], strict=False))
