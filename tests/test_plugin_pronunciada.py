"""Tests for the Pronunciada plugin's turn buffering; the scoring model is replaced by a stub."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from livekit import rtc
from livekit.plugins.pronunciada import TurnScorer

pytestmark = pytest.mark.unit

RATE = 16000
TEXT = "It was a beautiful day for a float"


class _Session:
    """Stands in for an AgentSession: hands out the events the scorer follows."""

    def __init__(self) -> None:
        self.callbacks: dict[str, Callable[[Any], None]] = {}

    def on(self, event: str, callback: Callable[[Any], None]) -> None:
        self.callbacks[event] = callback

    def state(self, old: str, new: str) -> None:
        self.callbacks["user_state_changed"](SimpleNamespace(old_state=old, new_state=new))

    def item_added(self, role: str) -> None:
        self.callbacks["conversation_item_added"](SimpleNamespace(item=SimpleNamespace(role=role)))


def _frames(pcm: np.ndarray, rate: int = RATE, channels: int = 1) -> Iterator[rtc.AudioFrame]:
    n = rate // 50
    for i in range(0, len(pcm) - n + 1, n):
        x = pcm[i : i + n]
        if channels == 2:
            x = np.repeat(x, 2)
        yield rtc.AudioFrame(x.tobytes(), rate, channels, n)


def _tone(secs: float, rate: int = RATE) -> np.ndarray:
    t = np.arange(int(secs * rate)) / rate
    return (8000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the model call; each scored turn is recorded here."""
    seen: list[dict[str, Any]] = []

    def run(self: TurnScorer, x: np.ndarray, rate: int, text: str, lang: str) -> Any:
        seen.append(
            {
                "samples": len(x),
                "rate": rate,
                "text": text,
                "lang": lang,
                "peak": float(np.abs(x).max()),
            }
        )
        return SimpleNamespace(prob=0.9)

    monkeypatch.setattr(TurnScorer, "_run", run)
    return seen


async def test_listen_passes_the_audio_on_unchanged() -> None:
    sent = list(_frames(_tone(1.0)))

    async def source() -> AsyncIterator[rtc.AudioFrame]:
        for f in sent:
            yield f

    got = [f async for f in TurnScorer().listen(source())]
    assert got == sent


async def test_scores_the_last_turn_only(calls: list[dict[str, Any]]) -> None:
    s, session = TurnScorer(pre_roll_secs=0.3, tail_secs=0.2), _Session()
    s.attach(session)
    silence = np.zeros(3 * RATE, dtype=np.int16)
    for f in _frames(silence):
        s.push(f)
    session.state("listening", "speaking")
    for f in _frames(_tone(2.0)):
        s.push(f)
    session.state("speaking", "listening")
    for f in _frames(silence):
        s.push(f)
    result = await s.score(TEXT)
    assert result.prob == 0.9
    assert calls[0]["text"] == TEXT and calls[0]["lang"] == "en" and calls[0]["rate"] == RATE
    assert (
        abs(calls[0]["samples"] / RATE - 2.5) < 0.05
    )  # the turn plus pre-roll and tail, not the silence around it


async def test_a_pause_inside_the_turn_keeps_its_start() -> None:
    s, session = TurnScorer(pre_roll_secs=0.0, tail_secs=0.0), _Session()
    s.attach(session)
    pcm = _tone(2.0)
    half = len(pcm) // 2
    session.state("listening", "speaking")
    for f in _frames(pcm[:half]):
        s.push(f)
    session.state("speaking", "listening")
    session.state("listening", "speaking")
    for f in _frames(pcm[half:]):
        s.push(f)
    session.state("speaking", "listening")
    x, _ = s.turn_audio()
    assert abs(len(x) - len(pcm)) <= RATE // 25


def _speak(s: TurnScorer, session: _Session, secs: float) -> None:
    session.state("listening", "speaking")
    for f in _frames(_tone(secs)):
        s.push(f)
    session.state("speaking", "listening")


async def test_a_committed_turn_that_was_not_scored_is_left_out() -> None:
    s, session = TurnScorer(pre_roll_secs=0.0, tail_secs=0.0), _Session()
    s.attach(session)
    _speak(s, session, 1.0)
    session.item_added("user")  # the session committed the turn without on_user_turn_completed
    session.item_added("assistant")
    _speak(s, session, 2.0)
    x, _ = s.turn_audio()
    assert abs(len(x) - 2 * RATE) <= RATE // 25


async def test_a_long_silence_starts_a_new_turn() -> None:
    s, session = TurnScorer(pre_roll_secs=0.0, tail_secs=0.0, max_pause_secs=3.0), _Session()
    s.attach(session)
    _speak(s, session, 1.0)
    for f in _frames(np.zeros(4 * RATE, dtype=np.int16)):
        s.push(f)
    _speak(s, session, 2.0)
    x, _ = s.turn_audio()
    assert abs(len(x) - 2 * RATE) <= RATE // 25


async def test_without_a_session_it_uses_the_audio_since_the_last_score(
    calls: list[dict[str, Any]],
) -> None:
    s = TurnScorer()
    for f in _frames(_tone(1.0), channels=2):
        s.push(f)
    assert (await s.score(TEXT, lang="es")).prob == 0.9
    assert calls[0]["lang"] == "es" and abs(calls[0]["samples"] - RATE) <= RATE // 50
    assert 0.2 < calls[0]["peak"] < 0.3  # stereo is mixed down and scaled to -1..1
    assert await s.score(TEXT) is None


async def test_too_little_audio_gives_none(calls: list[dict[str, Any]]) -> None:
    s = TurnScorer()
    assert await s.score(TEXT) is None
    for f in _frames(np.zeros(1600, dtype=np.int16)):
        s.push(f)
    assert await s.score(TEXT) is None
    assert calls == []


async def test_only_the_last_max_secs_are_kept() -> None:
    s = TurnScorer(max_secs=1.0)
    for f in _frames(_tone(5.0)):
        s.push(f)
    x, rate = s.turn_audio()
    assert rate == RATE and len(x) == RATE
