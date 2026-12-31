from __future__ import annotations

import asyncio
import contextlib
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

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


@pytest.mark.asyncio
async def test_aclose_unpublishes_only_its_own_track() -> None:
    player, _session = await _started_player()
    room = player._room
    unpublish = AsyncMock()
    room.local_participant.unpublish_track = unpublish

    own = SimpleNamespace(name="background_audio", sid="TR_own")
    unrelated = SimpleNamespace(name="background_audio", sid="TR_other")
    player.publication = own  # type: ignore[assignment]
    room.local_participant.track_publications = {"TR_own": own, "TR_other": unrelated}

    await player.aclose()

    unpublish.assert_awaited_once_with("TR_own")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "publication,track_publications",
    [
        # own SID no longer published (already unpublished): nothing to do
        (
            SimpleNamespace(name="background_audio", sid="TR_gone"),
            {"TR_other": SimpleNamespace(name="background_audio", sid="TR_other")},
        ),
        # never published
        (None, {"TR_other": SimpleNamespace(name="background_audio", sid="TR_other")}),
    ],
)
async def test_aclose_without_own_publication_unpublishes_nothing(
    publication: object, track_publications: dict[str, object]
) -> None:
    player, _session = await _started_player()
    room = player._room
    unpublish = AsyncMock()
    room.local_participant.unpublish_track = unpublish

    player.publication = publication  # type: ignore[assignment]
    room.local_participant.track_publications = track_publications

    await player.aclose()

    unpublish.assert_not_awaited()
