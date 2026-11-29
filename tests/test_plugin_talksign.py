"""Talksign AvatarSession: copies the agent's transcription to the signer and stops on interrupt."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from livekit.plugins.talksign import AvatarSession, TalksignException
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
