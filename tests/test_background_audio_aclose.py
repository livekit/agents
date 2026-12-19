from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from livekit import rtc
from livekit.agents import AgentStateChangedEvent, AudioConfig, BuiltinAudioClip
from livekit.agents.voice.background_audio import BackgroundAudioPlayer

pytestmark = pytest.mark.unit


async def _started_player() -> tuple[BackgroundAudioPlayer, rtc.EventEmitter[str]]:
    session: rtc.EventEmitter[str] = rtc.EventEmitter()
    room = MagicMock()
    room.local_participant.publish_track = AsyncMock()
    room.local_participant.track_publications = {}

    player = BackgroundAudioPlayer(
        thinking_sound=AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING, volume=0.5),
    )
    await player.start(room=room, agent_session=session)  # type: ignore[arg-type]
    return player, session


def _emit_thinking(session: rtc.EventEmitter[str]) -> None:
    session.emit(
        "agent_state_changed",
        AgentStateChangedEvent(old_state="listening", new_state="thinking"),
    )


@pytest.mark.asyncio
async def test_thinking_state_change_during_aclose_does_not_play(
    caplog: pytest.LogCaptureFixture,
) -> None:
    player, session = await _started_player()

    # the agent starts thinking while the player is tearing down its mixer
    mixer_aclose = player._audio_mixer.aclose

    async def _aclose_while_thinking() -> None:
        _emit_thinking(session)
        await mixer_aclose()

    player._audio_mixer.aclose = _aclose_while_thinking  # type: ignore[method-assign]

    with caplog.at_level(logging.ERROR):
        await player.aclose()

    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.asyncio
async def test_cancelled_aclose_keeps_thinking_sounds() -> None:
    player, session = await _started_player()

    # a play task that needs another loop turn to finish cancelling
    release = asyncio.Event()

    async def _slow_to_cancel() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()
            raise

    slow = asyncio.create_task(_slow_to_cancel())
    player._play_tasks.append(slow)
    await asyncio.sleep(0)

    close = asyncio.create_task(player.aclose())
    await asyncio.sleep(0.01)
    close.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await close

    with patch.object(player, "play") as play:
        _emit_thinking(session)
    play.assert_called_once()

    release.set()
    player._play_tasks.remove(slow)
    await player.aclose()


def _tone(
    sample_rate: int, num_channels: int, *, duration: float, hz: float
) -> list[rtc.AudioFrame]:
    n = int(sample_rate * duration)
    samples = (np.sin(2 * np.pi * hz * np.arange(n) / sample_rate) * 10000).astype(np.int16)
    data = np.repeat(samples[:, None], num_channels, axis=1)
    block = sample_rate // 10
    return [
        rtc.AudioFrame(
            data[i : i + block].tobytes(), sample_rate, num_channels, len(data[i : i + block])
        )
        for i in range(0, n, block)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("sample_rate, num_channels", [(24000, 1), (16000, 1), (48000, 2)])
async def test_play_converts_frames_to_the_mixer_format(
    sample_rate: int, num_channels: int
) -> None:
    player, _ = await _started_player()
    captured: list[rtc.AudioFrame] = []

    async def _capture(frame: rtc.AudioFrame) -> None:
        captured.append(frame)

    player._audio_source.capture_frame = _capture  # type: ignore[method-assign]

    async def _frames() -> AsyncIterator[rtc.AudioFrame]:
        for frame in _tone(sample_rate, num_channels, duration=0.5, hz=440.0):
            yield frame

    await player.play(_frames())
    await player.aclose()

    out = np.concatenate([np.frombuffer(f.data, dtype=np.int16) for f in captured])
    audible = np.flatnonzero(np.abs(out) > 100)
    played = out[audible[0] : audible[-1] + 1].astype(np.float64)
    # the mixer plays 48 kHz mono: a frame in another format must keep its duration and pitch
    assert len(played) / 48000 == pytest.approx(0.5, abs=0.01)
    peak_hz = np.fft.rfftfreq(len(played), 1 / 48000)[np.argmax(np.abs(np.fft.rfft(played)))]
    assert peak_hz == pytest.approx(440.0, abs=5.0)
