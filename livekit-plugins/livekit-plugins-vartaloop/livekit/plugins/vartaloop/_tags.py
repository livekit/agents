# Copyright 2026 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Expressive tags in streamed text.

The expressive voices (``hx_…`` Hinglish v5, ``x_…`` English (US)) take direction inside the text:
a mood is a pair around words (``<warm> … </warm>``), a sound or a pause is one tag at a point
(``<laughs>``, ``<pause>``). The server treats every WebSocket message as its own utterance, so a
mood opened in one sentence does not carry into the next and a message that holds nothing but tags
is refused (``400 nothing to say``). :class:`TagCarry` keeps a reply that the plugin cuts into
sentences reading the way it was written.
"""

from __future__ import annotations

import re

MOODS = frozenset(
    "whispers shouts slow fast softly enunciated highpitch lowpitch happy excited cheerful "
    "delighted playful amused proud enthusiastic lively warm tender loving grateful reassuring "
    "soothing encouraging friendly hopeful relieved empathetic calm confident serious professional "
    "authoritative determined polite sad melancholic lonely disappointed tired worried nervous "
    "hesitant apologetic nostalgic gloomy heartbroken anxious doubtful confused embarrassed shy "
    "guilty ashamed angry frustrated annoyed sarcastic stern urgent panicked fearful furious bitter "
    "jealous contemptuous disgusted mocking smug desperate pleading terrified cold indifferent "
    "bored dramatic mysterious suspicious surprised shocked awed curious".split()
)
"""The 82 moods: a pair of tags around the words they colour."""

SOUNDS = frozenset(
    "laughs chuckles giggles sighs gasps breath clearsthroat inhale exhale tsk hums coughs "
    "sniffs groans yawns cries snorts".split()
)
"""The 17 sounds: one tag at the point where the sound happens."""

PAUSES = frozenset(("pause", "longpause"))
INTENSITY = frozenset(("slightly", "very"))
ALL_TAGS = MOODS | SOUNDS | PAUSES | INTENSITY | {"neutral"}

_TAG = re.compile(r"<(/?)([A-Za-z]+)>")
_SPACES = re.compile(r"[ \t]{2,}")


def is_expressive(voice: str) -> bool:
    """True for a voice that reads tags: ``hx_…`` (Hinglish v5) or ``x_…`` (English (US))."""
    return voice.startswith(("hx_", "x_"))


def expression_mood(expression: str) -> str | None:
    """The mood tag that plays ``expression`` on an expressive voice, ``None`` for neutral.

    The Hinglish expressions ``excited``, ``sad`` and ``whisper`` map onto the moods of the same
    meaning (``whisper`` is the ``whispers`` mood); any of the 82 moods is accepted as is.
    """
    e = (expression or "").strip().lower()
    if e in ("", "neutral"):
        return None
    if e == "whisper":
        e = "whispers"
    if e not in MOODS:
        raise ValueError(
            f"expression {expression!r} is not a mood of the expressive voices; "
            "use neutral, excited, sad, whisper or one of the 82 moods (warm, calm, whispers, …)"
        )
    return e


def strip_tags(text: str) -> str:
    """Remove the expressive tags, for a voice that would read them out as words."""

    def drop(m: re.Match[str]) -> str:
        return "" if m.group(2).lower() in ALL_TAGS else m.group(0)

    return _SPACES.sub(" ", _TAG.sub(drop, text)).strip()


def _has_words(text: str) -> bool:
    # only the expressive tags are markup; anything else in angle brackets (`<button>`) is text
    return any(c.isalnum() for c in strip_tags(text))


def _with_fallback_mood(text: str, mood: str) -> str:
    """Wrap every stretch of words that no mood covers in ``mood``.

    A stretch runs over words, sounds and pauses outside any mood pair, so a request that holds
    several sentences gets the mood on each untagged one, and words after a closing tag get it
    too. A mood carried from an earlier sentence is already reopened at the start of ``text``.
    """
    out: list[str] = []
    run: list[str] = []
    depth: list[str] = []

    def end_run() -> None:
        piece = "".join(run)
        if _has_words(piece):
            out.append(f" <{mood}> {piece.strip()} </{mood}> ")
        else:
            out.append(piece)
        run.clear()

    pos = 0
    for m in _TAG.finditer(text):
        before, pos = text[pos : m.start()], m.end()
        (run if not depth else out).append(before)
        closing, name = m.group(1) == "/", m.group(2).lower()
        if name in MOODS or name in INTENSITY:
            if not depth:
                end_run()
            out.append(m.group(0))
            if name in MOODS:
                if not closing:
                    depth.append(name)
                elif depth:
                    depth.pop()
        else:
            (run if not depth else out).append(m.group(0))
    (run if not depth else out).append(text[pos:])
    end_run()
    return _SPACES.sub(" ", "".join(out)).strip()


class TagCarry:
    """Carries tags across the sentences of one streamed reply.

    * A mood still open at the end of a sentence is reopened at the start of the next one, with
      its intensity word (``<very> <happy>``), so it lasts until its closing tag as written.
    * A sentence with no words, only tags (``</warm>`` cut off after the full stop, a lone
      ``<laughs>``), is not sent on its own: its sounds, pauses and opening moods move to the start
      of the next sentence and its closing tags simply close the mood. Sounds left at the very end
      of the reply are returned by :meth:`finish`.
    * ``expression`` (a mood name, given per sentence so ``update_options`` applies at once)
      colours every sentence that carries no mood of its own.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._open: str | None = None  # the mood open at the end of the text so far
        self._intensity: str | None = None  # its intensity word, if one preceded it
        self._pending = ""  # tags of a word-less sentence, waiting for the next one

    def prepare(self, sentence: str, *, expression: str | None = None) -> str | None:
        """The text to send for ``sentence``, or ``None`` when it holds only tags."""
        carried = ""
        closes_first = (
            re.match(rf"\s*</{self._open}>", sentence, re.IGNORECASE)
            if self._open is not None
            else None
        )
        if closes_first:
            # the carried mood ends right here: nothing to reopen, and the closer is spent
            sentence = sentence[closes_first.end() :]
            self._open, self._intensity = None, None
        elif self._open is not None:
            carried = f"<{self._intensity}> " if self._intensity else ""
            carried += f"<{self._open}> "
        text = f"{carried}{self._pending}{sentence}".strip()
        self._pending = ""

        intensity: str | None = None
        for m in _TAG.finditer(text):
            closing, name = m.group(1) == "/", m.group(2).lower()
            if name in INTENSITY and not closing:
                intensity = name
                continue
            if name in MOODS:
                if closing:
                    if self._open == name:
                        self._open, self._intensity = None, None
                else:
                    self._open, self._intensity = name, intensity
            intensity = None

        if not _has_words(text):
            # keep what still means something for the next sentence: sounds, pauses, an opening
            # mood is already in self._open; closing tags have done their work above
            kept = [
                m.group(0)
                for m in _TAG.finditer(text)
                if m.group(1) == "" and m.group(2).lower() in (SOUNDS | PAUSES)
            ]
            self._pending = (" ".join(kept) + " ") if kept else ""
            return None

        if expression:
            text = _with_fallback_mood(text, expression)
        return text

    def finish(self) -> str | None:
        """End of the input: sounds and pauses still waiting for words, sent on their own (the
        server speaks a lone ``<laughs>``), or ``None``."""
        tail, self._pending = self._pending.strip(), ""
        return tail or None
