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
from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator
from typing import Any

import numpy as np

from livekit import rtc

from .log import logger


class TurnScorer:
    """Scores what the user said in their last turn against a reference text.

    It runs on the machine the agent runs on, with Pronunciada: a 52 MB model, no API key,
    ten languages. Use it in three steps::

        class Tutor(Agent):
            def __init__(self) -> None:
                super().__init__(instructions="...")
                self.scorer = pronunciada.TurnScorer(lang="en")

            async def on_enter(self) -> None:
                self.scorer.attach(self.session)

            async def stt_node(self, audio, model_settings):
                return Agent.default.stt_node(self, self.scorer.listen(audio), model_settings)

            async def on_user_turn_completed(self, turn_ctx, new_message):
                result = await self.scorer.score("It was a beautiful day for a float")

    ``listen`` passes the audio on unchanged and keeps the last ``max_secs`` of it.
    ``attach`` lets the scorer follow the session's user state, so that ``score`` uses the
    audio of the last turn only. ``score`` returns a ``pronunciada.SentenceResult``:
    ``result.prob`` is the sentence, ``result.words[i].prob`` a word and
    ``result.words[i].phones[j].prob`` a sound, each the probability from 0 to 1 that a
    human rater would accept it.
    """

    def __init__(
        self,
        *,
        lang: str = "en",
        pre_roll_secs: float = 0.5,
        tail_secs: float = 0.2,
        min_secs: float = 0.2,
        max_secs: float = 30.0,
        max_pause_secs: float = 3.0,
        strictness: float = 0.5,
        scorer_options: dict[str, Any] | None = None,
    ) -> None:
        """
        Args:
            lang: Language code of the reference text ("en", "zh", "ja", "es", "fr", "de",
                "it", "pt", "ru", "ko").
            pre_roll_secs: Audio kept from before the user was reported as speaking.
            tail_secs: Audio kept after the user was reported as no longer speaking.
            min_secs: ``score`` returns None for less audio than this.
            max_secs: Longest stretch of audio kept.
            max_pause_secs: A silence longer than this starts a new turn, also when the
                session did not report the earlier turn as finished.
            strictness: Pronunciada's strictness, 0 (lenient) to 1 (strict).
            scorer_options: Further keyword arguments for ``pronunciada.score``.
        """
        self._lang = lang
        self._pre_roll_secs = pre_roll_secs
        self._tail_secs = tail_secs
        self._min_secs = min_secs
        self._max_secs = max_secs
        self._max_pause_secs = max_pause_secs
        self._strictness = strictness
        self._scorer_options = dict(scorer_options or {})
        self._chunks: deque[tuple[int, np.ndarray]] = deque()  # (first sample index, mono int16)
        self._total = 0  # samples received so far
        self._rate = 0
        self._start: int | None = None  # sample index where the current or last turn began
        self._end: int | None = None  # where it ended; None while the user is speaking
        self._scored_to = 0  # without attach(): score() uses the audio after this point
        self._closed = False  # the session committed the turn; the next speech starts a new one

    def attach(self, session: Any) -> None:
        """Follow the user state of an ``AgentSession``, so ``score`` uses the last turn only."""
        session.on("user_state_changed", self._on_user_state)
        session.on("conversation_item_added", self._on_item_added)

    def _on_item_added(self, ev: Any) -> None:
        # The session adds the user's message when it commits a turn, also when it skips
        # on_user_turn_completed (for example while a reply that cannot be interrupted plays).
        if getattr(ev.item, "role", None) == "user" and self._end is not None:
            self._closed = True

    def _on_user_state(self, ev: Any) -> None:
        if ev.new_state == "speaking":
            if self._end is None and self._start is not None:
                return
            # A pause inside one turn keeps the start. A turn that was scored, that the session
            # committed, or that was followed by a long silence does not.
            if (
                self._start is None
                or self._start < self._scored_to
                or self._closed
                or (
                    self._end is not None
                    and self._total - self._end > self._max_pause_secs * self._rate
                )
            ):
                self._start = max(0, self._total - int(self._pre_roll_secs * self._rate))
            self._closed = False
            self._end = None
        elif ev.old_state == "speaking" and self._start is not None:
            self._end = self._total

    async def listen(self, audio: AsyncIterable[rtc.AudioFrame]) -> AsyncIterator[rtc.AudioFrame]:
        """Pass the audio on unchanged while keeping a copy for scoring."""
        async for frame in audio:
            self.push(frame)
            yield frame

    def push(self, frame: rtc.AudioFrame) -> None:
        """Add one audio frame (use ``listen`` unless you read the audio yourself)."""
        x = np.frombuffer(frame.data, dtype=np.int16)
        if frame.num_channels > 1:
            x = x.reshape(-1, frame.num_channels).mean(axis=1).astype(np.int16)
        if self._rate and frame.sample_rate != self._rate:
            self._chunks.clear()
            self._start = self._end = None
            self._scored_to = self._total
        self._rate = frame.sample_rate
        self._chunks.append((self._total, x.copy()))
        self._total += len(x)
        keep = int((self._max_secs + self._pre_roll_secs + self._tail_secs) * self._rate)
        while self._chunks and self._chunks[0][0] + len(self._chunks[0][1]) < self._total - keep:
            self._chunks.popleft()

    def turn_audio(self) -> tuple[np.ndarray, int]:
        """The audio ``score`` would use now: (mono float32 samples, sample rate)."""
        if self._start is not None and self._start >= self._scored_to:
            a = self._start
            b = (
                self._total
                if self._end is None
                else min(self._total, self._end + int(self._tail_secs * self._rate))
            )
        else:
            a, b = self._scored_to, self._total
        a = max(a, b - int(self._max_secs * self._rate))
        parts = [x[max(0, a - i) : b - i] for i, x in self._chunks if i < b and i + len(x) > a]
        x = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)
        return x.astype(np.float32) / 32768.0, self._rate

    async def score(self, text: str, *, lang: str | None = None) -> Any | None:
        """Score the user's last turn against ``text``.

        Returns a ``pronunciada.SentenceResult``, or None when there is too little audio.
        Scoring runs in a worker thread. The model is downloaded on first use.
        """
        x, rate = self.turn_audio()
        self._scored_to = self._total
        if not text.strip() or rate == 0 or len(x) < self._min_secs * rate:
            logger.debug("no turn audio to score")
            return None
        return await asyncio.to_thread(self._run, x, rate, text, lang or self._lang)

    def _run(self, x: np.ndarray, rate: int, text: str, lang: str) -> Any:
        import pronunciada

        return pronunciada.score(
            (x, rate), text, lang=lang, strictness=self._strictness, **self._scorer_options
        )
