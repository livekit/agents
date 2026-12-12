from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
import pytest_asyncio

from livekit import rtc
from livekit.agents import AgentStateChangedEvent, AudioConfig, BackgroundAudioPlayer

pytestmark = pytest.mark.unit


@pytest.fixture
def room() -> MagicMock:
    room = MagicMock(spec=rtc.Room)
    room.local_participant.publish_track = AsyncMock()
    return room


@pytest_asyncio.fixture
async def player(room: MagicMock) -> AsyncIterator[BackgroundAudioPlayer]:
    player = BackgroundAudioPlayer()
    await player.start(room=room)
    try:
        yield player
    finally:
        await player.aclose()


@pytest.mark.asyncio
@pytest.mark.virtual_time
@pytest.mark.parametrize("samples", [4800, 4801])
async def test_playout_waits_for_last_mixed_frame(
    player: BackgroundAudioPlayer, samples: int
) -> None:
    captured_samples = 0
    final_capture = asyncio.Event()
    release_capture = asyncio.Event()
    ambient_capture = asyncio.Event()
    release_ambient = asyncio.Event()

    async def capture(frame: rtc.AudioFrame) -> None:
        nonlocal captured_samples
        captured_samples += sum(sample != 0 for sample in frame.data)
        if captured_samples == samples and not final_capture.is_set():
            final_capture.set()
            await release_capture.wait()
        elif final_capture.is_set():
            ambient_capture.set()
            await release_ambient.wait()
        await asyncio.sleep(frame.duration)

    async def sound() -> AsyncIterator[rtc.AudioFrame]:
        yield rtc.AudioFrame(b"\x01\x00" * samples, 48000, 1, samples)

    async def ambient() -> AsyncIterator[rtc.AudioFrame]:
        silence = rtc.AudioFrame.create(48000, 1, 4800)
        while True:
            yield silence

    with (
        patch.object(player._audio_source, "capture_frame", side_effect=capture),
        patch.object(
            type(player._audio_source),
            "queued_duration",
            new_callable=PropertyMock,
            return_value=0.4,
        ),
    ):
        background = player.play(ambient())
        handle = player.play(sound())
        await asyncio.wait_for(final_capture.wait(), timeout=1.0)
        await asyncio.sleep(0.01)
        assert not handle.done()
        release_capture.set()
        await asyncio.sleep(0.2)
        assert not handle.done()
        assert ambient_capture.is_set()
        await asyncio.wait_for(handle.wait_for_playout(), timeout=1.0)
        assert not background.done()
        background.stop()
        assert background.done()
    release_ambient.set()


@pytest.mark.asyncio
async def test_playout_propagates_capture_failure(player: BackgroundAudioPlayer) -> None:
    async def sound() -> AsyncIterator[rtc.AudioFrame]:
        yield rtc.AudioFrame.create(48000, 1, 4800)

    with patch.object(
        player._audio_source, "capture_frame", side_effect=RuntimeError("capture failed")
    ):
        with pytest.raises(RuntimeError, match="capture failed"):
            await asyncio.wait_for(player.play(sound()).wait_for_playout(), timeout=1.0)


@pytest.mark.asyncio
async def test_zero_sample_sound_finishes_without_playout(player: BackgroundAudioPlayer) -> None:
    async def empty() -> AsyncIterator[rtc.AudioFrame]:
        yield rtc.AudioFrame.create(48000, 1, 0)

    async def blocked_capture(frame: rtc.AudioFrame) -> None:
        await asyncio.Event().wait()

    with patch.object(player._audio_source, "capture_frame", side_effect=blocked_capture):
        await asyncio.wait_for(player.play(empty()).wait_for_playout(), timeout=1.0)


@pytest.mark.asyncio
@pytest.mark.virtual_time
async def test_thinking_restarts_while_previous_fade_plays_out(room: MagicMock) -> None:
    session: rtc.EventEmitter[str] = rtc.EventEmitter()
    player = BackgroundAudioPlayer(thinking_sound=AudioConfig("thinking.wav", fade_out=0.1))
    await player.start(room=room, agent_session=session)  # type: ignore[arg-type]

    async def cue(path: str) -> AsyncIterator[rtc.AudioFrame]:
        while True:
            yield rtc.AudioFrame.create(48000, 1, 4800)

    async def capture(frame: rtc.AudioFrame) -> None:
        await asyncio.sleep(frame.duration)

    thinking = AgentStateChangedEvent(old_state="speaking", new_state="thinking")
    speaking = AgentStateChangedEvent(old_state="thinking", new_state="speaking")
    try:
        with (
            patch(
                "livekit.agents.voice.background_audio.audio_frames_from_file", side_effect=cue
            ) as decode,
            patch.object(player._audio_source, "capture_frame", side_effect=capture),
            patch.object(
                type(player._audio_source),
                "queued_duration",
                new_callable=PropertyMock,
                return_value=1.0,
            ),
        ):
            session.emit("agent_state_changed", thinking)
            await asyncio.sleep(0.15)
            first = player._thinking_handle
            assert first is not None
            session.emit("agent_state_changed", speaking)
            await asyncio.sleep(0.5)
            assert not first.done()

            session.emit("agent_state_changed", thinking)
            await asyncio.sleep(0.01)
            assert decode.call_count == 2
            assert not first.done()
    finally:
        await player.aclose()
