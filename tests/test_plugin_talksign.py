"""Talksign AvatarSession: copies the agent's transcription to the signer and stops on interrupt."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from livekit import rtc
from livekit.agents import AgentSession
from livekit.agents.voice.io import TextOutput
from livekit.plugins.talksign import AvatarSession, TalksignException, avatar as avatar_mod
from livekit.plugins.talksign.avatar import _SigningTextOutput

pytestmark = pytest.mark.unit


class _NextOutput:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self.flushed = 0

    async def capture_text(self, text: str) -> None:
        self.texts.append(text)

    def flush(self) -> None:
        self.flushed += 1


def _session_with_fake_source() -> tuple[AvatarSession, MagicMock]:
    session = AvatarSession(api_key="sk-test", base_url="https://api.example.invalid")
    source = MagicMock()
    session._source = source
    return session, source


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TALKSIGN_API_KEY", raising=False)
    with pytest.raises(TalksignException):
        AvatarSession()


def test_provider_and_defaults() -> None:
    session, _ = _session_with_fake_source()
    assert session.provider == "talksign"
    assert session._avatar_id == "arthur"
    assert session._sign_language == "asl"


async def test_text_output_signs_and_forwards() -> None:
    session, source = _session_with_fake_source()
    nxt = _NextOutput()
    out = _SigningTextOutput(session, next_in_chain=nxt)  # type: ignore[arg-type]

    await out.capture_text("Hello there.")
    out.flush()

    source.push_text.assert_called_once_with("Hello there.")
    source.flush.assert_called_once()
    assert nxt.texts == ["Hello there."]
    assert nxt.flushed == 1


@pytest.mark.parametrize("interrupted", [True, False])
def test_speech_done_interrupts_or_flushes(interrupted: bool) -> None:
    session, source = _session_with_fake_source()
    session._on_speech_done(SimpleNamespace(interrupted=interrupted))  # type: ignore[arg-type]
    if interrupted:
        source.interrupt.assert_called_once()
        source.flush.assert_not_called()
    else:
        source.flush.assert_called_once()
        source.interrupt.assert_not_called()


class _RoomIOText(TextOutput):
    """Stands in for RoomIO's transcription output."""

    def __init__(self) -> None:
        super().__init__(label="RoomIO", next_in_chain=None)

    async def capture_text(self, text: str) -> None:
        pass

    def flush(self) -> None:
        pass


class _UnconnectedRoom(rtc.EventEmitter[str]):
    """Like rtc.Room before connect: local_participant raises."""

    name = "room"

    @property
    def local_participant(self) -> Any:
        raise Exception("cannot access local participant before connecting")

    def isconnected(self) -> bool:
        return False


async def test_start_before_room_connects_keeps_roomio_transcription(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LiveKit's documented order: avatar.start() before session.start() connects the room."""
    monkeypatch.setattr(avatar_mod.EchoFrameSource, "from_client", lambda *a, **k: MagicMock())
    session = AgentSession()
    av = AvatarSession(api_key="sk-test", base_url="https://api.example.invalid")
    try:
        await av.start(session, room=_UnconnectedRoom())  # type: ignore[arg-type]
        # nothing set yet, so AgentSession.start keeps RoomIO's text output on
        assert session.output.transcription is None

        roomio = _RoomIOText()
        session.output.transcription = roomio  # what RoomIO.start does
        wrapper = session.output.transcription
        assert isinstance(wrapper, _SigningTextOutput) and wrapper.next_in_chain is roomio
    finally:
        await av.aclose()


async def test_greeting_before_start_attaches_without_transcription(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """text_output=False + a greeting from on_enter: attach on the first speech_created."""
    monkeypatch.setattr(avatar_mod.EchoFrameSource, "from_client", lambda *a, **k: MagicMock())
    session = AgentSession()
    av = AvatarSession(api_key="sk-test", base_url="https://api.example.invalid")
    try:
        await av.start(session, room=_UnconnectedRoom())  # type: ignore[arg-type]
        assert session.output.transcription is None
        av._on_speech_created(SimpleNamespace(speech_handle=MagicMock()))  # type: ignore[arg-type]
        wrapper = session.output.transcription
        assert isinstance(wrapper, _SigningTextOutput) and wrapper.next_in_chain is None
    finally:
        await av.aclose()
