from __future__ import annotations

import sys

import pytest

from livekit.agents.cli import readchar

pytestmark = pytest.mark.unit


class _FakeMsvcrt:
    """``msvcrt.getwch``/``ungetwch`` over queued keystrokes, like the C runtime: a special
    key returns the lead of its two-part code and holds the second half in the one-character
    pushback buffer, which ``ungetwch`` refuses to overwrite."""

    def __init__(self, *keystrokes: str | tuple[str, str]) -> None:
        self._keystrokes = list(keystrokes)
        self._pushback: str | None = None

    @property
    def exhausted(self) -> bool:
        return not self._keystrokes and self._pushback is None

    def getwch(self) -> str:
        if self._pushback is not None:
            ch, self._pushback = self._pushback, None
            return ch
        keystroke = self._keystrokes.pop(0)
        if isinstance(keystroke, tuple):
            lead, self._pushback = keystroke
            return lead
        return keystroke

    def ungetwch(self, ch: str) -> None:
        if self._pushback is not None:
            raise OSError
        self._pushback = ch


def test_windows_readkey_reads_a_grave_as_text(monkeypatch: pytest.MonkeyPatch) -> None:
    # "\xe0" is "à" typed as text, and also the lead of special keys such as the arrows
    console = _FakeMsvcrt("v", "o", "i", "l", "\xe0", "\r", ("\xe0", "K"), ("\x00", ";"))
    monkeypatch.setitem(sys.modules, "msvcrt", console)

    expected = [
        "v",
        "o",
        "i",
        "l",
        "\xe0",
        readchar._WinKey.ENTER,
        readchar._WinKey.LEFT,
        readchar._WinKey.F1,
    ]
    keys: list[str] = []
    # bounded, so a character left in the pushback buffer fails the test instead of hanging it
    while not console.exhausted and len(keys) < len(expected):
        keys.append(readchar._win_readkey())

    assert keys == expected
