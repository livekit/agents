# Copyright 2026 Selvia AI Inc.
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

"""What the agent says, sent to the avatar beside the sound of it.

The sound goes to the avatar the usual LiveKit way (``DataStreamAudioOutput``) and gives the lips.
The words tell the avatar what its face should show, and the word times, when the voice reports
them, exactly when. They go as small data packets on their own topic, so the sound stays plain
LiveKit. Nothing of this needs a line in the agent's code.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from livekit import rtc
from livekit.agents import utils
from livekit.agents.tts._mood import match_mood
from livekit.agents.types import USERDATA_TIMED_TRANSCRIPT, TimedString
from livekit.agents.voice.avatar import DataStreamAudioOutput
from livekit.agents.voice.io import TextOutput

from .log import logger
from .types import EXPRESSIONS, Expression

SPEECH_TOPIC = "selvia.speech"

_BATCH_SECONDS = 0.25  # an LLM's text comes in many tiny pieces, far ahead of the sound
_MAX_TEXT = 3000  # characters and words per packet, to stay well under LiveKit's 15 KB
_MAX_WORDS = 200

_MOODS: dict[str, Expression] = {
    "excited": "enthusiasm",
    "happy": "warmth",
    "playful": "playful",
    "curious": "curiosity",
    "surprised": "surprise",
    "hopeful": "confidence",
    "empathetic": "concern",
    "sad": "concern",
    "angry": "discomfort",
    "anxious": "discomfort",
}
_MARKER = re.compile(r"</?expr\b[^<>]*>")
_LABEL = re.compile(r"""\btype\s*=\s*["']expression["'].*?\blabel\s*=\s*["']([^"']*)["']""")
_MAX_MARKER = 300


class Markers:
    """LiveKit's expressive markup (``<expr type="expression" label="..."/>``) as the avatar's own
    ``[tags]``; every other marker is about the voice only and is taken out."""

    def __init__(self) -> None:
        self._rest = ""

    def push(self, text: str) -> str:
        text, self._rest = self._rest + text, ""
        # a marker may be cut in two: keep its beginning for the next piece
        at = text.rfind("<")
        begun = text[at:] if at != -1 else ""
        if begun and ">" not in begun and len(begun) < _MAX_MARKER:
            if "<expr".startswith(begun[:5]) or "</expr".startswith(begun[:6]):
                text, self._rest = text[:at], begun
        return _MARKER.sub(self._tag, text)

    def flush(self) -> str:
        rest, self._rest = self._rest, ""
        return rest

    @staticmethod
    def _tag(marker: re.Match[str]) -> str:
        label = _LABEL.search(marker.group(0))
        if not label:
            return ""
        mood = label.group(1).strip().lower()
        # a mood that is already one of her expressions ("thoughtful") needs no translation
        cue = mood if mood in EXPRESSIONS else _MOODS.get(match_mood(mood, fallback=None) or "")
        return f"[{cue}]" if cue else ""


class SpeechNotes:
    """Pairs the agent's text with the sound stream it belongs to, and sends both kinds of notes.

    LiveKit hands us the text and the sound of a reply separately, the text first. It is kept until
    the reply's sound stream opens, because only then it has a name (``segment``).
    """

    def __init__(self, room: rtc.Room, *, destination_identity: str) -> None:
        self._room = room
        self._destination = destination_identity
        self._markers = Markers()
        self._stream: str | None = None  # the sound stream opened last
        self._stream_has_text = False
        self._text_stream: str | None = None  # the stream the current text belongs to
        self._text_over = True
        self._held = ""

        self._outbox: list[dict[str, Any]] = []
        self._send_atask: asyncio.Task[None] | None = None

    # -- the text --

    def text(self, delta: str) -> None:
        if self._text_over:  # the next reply's text; what is still held never got a sound
            self._text_over, self._held, self._text_stream = False, "", None
            if self._stream and not self._stream_has_text:  # a realtime model: the sound came first
                self._text_stream, self._stream_has_text = self._stream, True
        self._add_text(self._markers.push(delta))

    def text_end(self) -> None:
        if not self._text_over:
            self._add_text(self._markers.flush())
            self._text_over = True

    def _add_text(self, text: str) -> None:
        if self._text_stream:
            self._send(segment=self._text_stream, text=text)
        else:
            self._held += text

    # -- the sound --

    def sound(self, stream: str, frame: rtc.AudioFrame) -> None:
        if stream != self._stream:
            self._stream, self._stream_has_text = stream, False
            if self._held or not self._text_over:
                self._text_stream, self._stream_has_text = stream, True
                held, self._held = self._held, ""
                self._send(segment=stream, text=held)
        words = [
            [str(w), round(float(w.start_time), 3)]
            for w in frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
            if isinstance(w, TimedString) and utils.is_given(w.start_time) and w.strip()
        ]
        if words:
            self._send(segment=stream, words=words)

    def dropped(self) -> None:
        """An interruption: text that has no sound yet won't get any."""
        self._held = ""

    # -- the packets --

    def cue(self, name: str, intensity: float) -> None:
        self._send(cue={"name": name, "intensity": intensity})

    def _send(self, **note: Any) -> None:
        if not any(note.get(k) for k in ("text", "words", "cue")):
            return
        last = self._outbox[-1] if self._outbox else None
        for key in ("text", "words"):
            if (
                last
                and set(last) == {"segment", key} == set(note)
                and last["segment"] == note["segment"]
            ):
                last[key] = last[key] + note[key]
                break
        else:
            self._outbox.append(note)
        if self._send_atask is None or self._send_atask.done():
            self._send_atask = asyncio.create_task(self._send_task())

    async def _send_task(self) -> None:
        while self._outbox:
            notes, self._outbox = self._outbox, []
            for note in notes:
                for packet in _packets(note):
                    try:
                        await self._room.local_participant.publish_data(
                            json.dumps(packet, ensure_ascii=False),
                            reliable=True,
                            destination_identities=[self._destination],
                            topic=SPEECH_TOPIC,
                        )
                    except Exception as e:  # the avatar still speaks, only with less expression
                        logger.debug("could not send the avatar its words", exc_info=e)
            await asyncio.sleep(_BATCH_SECONDS)

    async def aclose(self) -> None:
        if self._send_atask is not None:
            await utils.aio.cancel_and_wait(self._send_atask)


def _packets(note: dict[str, Any]) -> list[dict[str, Any]]:
    for key, size in (("text", _MAX_TEXT), ("words", _MAX_WORDS)):
        value = note.get(key)
        if value and len(value) > size:
            return [{**note, key: value[i : i + size]} for i in range(0, len(value), size)]
    return [note]


class SelviaAIAudioOutput(DataStreamAudioOutput):
    """The agent's sound to the avatar, with the times of its words beside it."""

    def __init__(self, room: rtc.Room, *, destination_identity: str, notes: SpeechNotes) -> None:
        super().__init__(
            room,
            destination_identity=destination_identity,
            # any rate: a fixed one makes the framework resample, and the word times the voice put
            # on its frames would be lost
            sample_rate=None,
            wait_remote_track=rtc.TrackKind.KIND_VIDEO,
            wait_playback_start=True,
        )
        self._notes = notes

    @property
    def in_reply(self) -> bool:
        """Whether it has sound of a reply that is not over yet."""
        return self._capturing or self._pending_playback_count > 0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        if self._stream_writer is not None:
            self._notes.sound(self._stream_writer.info.stream_id, frame)

    def clear_buffer(self) -> None:
        self._notes.dropped()
        super().clear_buffer()


class TranscriptTap(TextOutput):
    """First in the agent's transcript chain, where the text comes as fast as the LLM writes it
    (further down it is slowed to speaking pace). Passes everything on unchanged."""

    def __init__(self, notes: SpeechNotes, *, next_in_chain: TextOutput | None) -> None:
        super().__init__(label="SelviaAI", next_in_chain=next_in_chain)
        self._notes = notes

    async def capture_text(self, text: str) -> None:
        self._notes.text(str(text))
        if self.next_in_chain:
            await self.next_in_chain.capture_text(text)

    def flush(self) -> None:
        self._notes.text_end()
        if self.next_in_chain:
            self.next_in_chain.flush()
