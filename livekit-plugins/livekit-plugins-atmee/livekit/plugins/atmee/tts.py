# Copyright 2026 Atmanity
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

"""Atmee text-to-speech in an avatar's voice, over a speech session in text mode."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import aiohttp

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    LanguageCode,
    NotGivenOr,
    SpeechSteeringOptions,
    get_job_context,
    tts,
    utils,
)
from livekit.agents.telemetry.trace_types import ATTR_ERROR_TYPE
from livekit.agents.tts._provider_format import split_all_markup
from livekit.agents.voice.io import TimedString

from ._face import (
    EMOTIONS,
    PLAYBACK_ACK,
    PLAYBACK_RATE,
    SPEECH_MODEL,
    Deliveries,
    Delivery,
    FaceConnection,
    PromptRelay,
    is_final,
    record_transient,
)
from .api import AtmeeAPI
from .log import logger

if TYPE_CHECKING:
    from .avatar import AvatarSession

DELTA_EVENT = "causeur.text.delta"
DONE_EVENT = "causeur.text.done"
CANCEL_EVENT = "playback.cancel"
WORDS_EVENT = "causeur.text.words"
# Server limits per delta and per reply.
_MAX_DELTA_CHARS = 4000
_MAX_REPLY_CHARS = 32000
# 10 ms of silence for replies with only tags, since the framework expects some audio.
_SILENCE = bytes(2 * PLAYBACK_RATE // 100)

# LiveKit markers are converted before sending text to Atmee. Reconnects and word
# timings work from the native text the server received.
_MARKER = re.compile(r"</?(?:expr|expression)\b[^<>]*>")
# Bound buffering if the model forgets the closing '>'.
_MAX_MARKER_CHARS = 256
_TAG = re.compile(r"<[ \t]*[a-z_]+[ \t]*(?::[^<>\n]{1,200})?>|\[[^\[\]]{0,40}\]")
_EMOTION_TAG = re.compile(r"<emotion:([a-z]+)>")
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


class TTS(tts.TTS):
    """Atmee text-to-speech in an avatar's voice. Text mode needs a v2 avatar.

    With an :class:`AvatarSession` for the same avatar, enable ``expressive=True`` on the
    agent or session to let the LLM direct facial expressions in sync with the words.
    Use :meth:`AvatarSession.gesture` for gestures.

    One speech session voices the whole conversation; it is billed for the speech it
    voices, and ends with the job.
    """

    class Markup(tts.TTS.Markup):
        supports_streaming = True

        def llm_instructions(self, *, speech_steering: SpeechSteeringOptions | None = None) -> str:
            return (
                'Show a change of mood with <expr type="expression" label="EMOTION"/> '
                "just before the words it applies to. The expression holds until the next change. "
                f"Replace EMOTION with one of {', '.join(EMOTIONS)}. "
                'For example, <expr type="expression" label="warm"/> Welcome back!'
            )

        def convert(self, text: str) -> str:
            def emotion(match: re.Match[str]) -> str:
                _, tags = split_all_markup(match.group())
                if tags and tags[0]["type"] == "expression":
                    label = tags[0]["value"].strip().lower()
                    if label in EMOTIONS:
                        return f"<emotion:{label}>"
                return ""

            return _MARKER.sub(emotion, text)

    def __init__(
        self,
        *,
        avatar_id: str,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """Create a new instance of Atmee TTS.

        Args:
            avatar_id: The Atmee v2 avatar whose voice to use. A v1 avatar is refused: each
                reply raises :class:`AtmeeStatusError` with ``code="avatar_has_no_voice"``.
            api_key: Atmee API key (``sk_atmee_...``). Defaults to ``ATMEE_API_KEY``.
            api_url: Atmee API base URL. Defaults to ``ATMEE_API_URL`` or the Atmee cloud.
            language: BCP 47 language code of the conversation, such as ``en`` or ``fr-FR``.
            http_session: aiohttp session to reuse. Defaults to the job's session.
            conn_options: Connection timeout and retry policy for API calls.

        Raises:
            ValueError: If ``avatar_id`` is empty.
        """
        if not avatar_id:
            raise ValueError("avatar_id is required")
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True, aligned_transcript=True),
            sample_rate=PLAYBACK_RATE,
            num_channels=1,
        )
        self._avatar_id = avatar_id
        self._language = LanguageCode(language) if utils.is_given(language) else None
        self._conn_options = conn_options
        self._api = AtmeeAPI(
            api_key=api_key, api_url=api_url, conn_options=conn_options, session=http_session
        )
        self._text: _TextSession | None = None
        # shared by its text sessions, so a new one does not reset the count
        self._transient_closes: list[float] = []
        self._avatar: AvatarSession | None = None
        self._closing: set[asyncio.Task[None]] = set()
        # the job whose shutdown ends the speech session
        self._shutdown_job: str | None = None

    @property
    def provider(self) -> str:
        return "atmee"

    @property
    def model(self) -> str:
        return SPEECH_MODEL

    @property
    def avatar_id(self) -> str:
        return self._avatar_id

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        return SynthesizeStream(tts=self, conn_options=conn_options)

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        if self._expressive:
            text = self.markup.convert(text)
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def prewarm(self) -> None:
        """Connect the speech session ahead of the first reply.

        Never raises: if the session cannot open, the first reply reports the error, after
        trying again unless the session was refused for good.
        """
        try:
            self._session().ensure_started()
        except APIError as e:
            logger.debug(
                "atmee text session not prewarmed",
                extra={"lk.pii.error": str(e), ATTR_ERROR_TYPE: type(e).__name__},
            )

    def _session(self) -> _TextSession:
        text = self._text
        # one that ended for good, or failed too often lately, stays, so the next
        # replies fail at once: a new session would be reserved only to fail the same way
        if (
            text is not None
            and text.stopped
            and not text.ended
            and record_transient(self._transient_closes)
        ):
            self._text = None
            task = asyncio.create_task(text.aclose())
            self._closing.add(task)
            task.add_done_callback(self._closing.discard)
        if self._text is None:
            self._text = _TextSession(self)
            # AgentSession never closes its TTS, so end the speech session with the job
            job = get_job_context(required=False)
            if job is not None and job.job.id != self._shutdown_job:
                self._shutdown_job = job.job.id
                job.add_shutdown_callback(self._end_session)
        return self._text

    async def _end_session(self) -> None:
        text, self._text = self._text, None
        if text is not None:
            await text.aclose()

    def _set_receipts(self, receipts: bool) -> None:
        """Set whether the avatar's renderer plays this voice and reports where it stops."""
        if self._text is not None:
            self._text.deliveries.set_receipts(receipts)

    # AvatarSession hooks

    def _attach(self, avatar: AvatarSession) -> None:
        """Link the speech session to ``avatar`` and relay its prompts."""
        if self._avatar is avatar:
            return
        self._avatar = avatar
        if self._text is not None:
            self._text.attached()
        # the link is known now, so connect early
        self.prewarm()

    def _detach(self, avatar: AvatarSession) -> None:
        if self._avatar is avatar:
            self._avatar = None
            if self._text is not None:
                self._text.detached()

    def _relink(self) -> None:
        """Link a new speech session to a renderer that started on its own."""
        if self._text is not None:
            self._text.relink()

    def _send_event(self, event: dict[str, Any]) -> None:
        text = self._text if self._text is not None else self._session()
        if text.stopped:
            # only a reply reserves a new session in place of a stopped one
            logger.debug("atmee text session stopped; emotion or gesture dropped")
            return
        text.send_event(event)

    def _segment_started(self) -> None:
        if self._text is not None:
            self._text.deliveries.segment_started()

    def _segment_finished(self, position: float, interrupted: bool) -> None:
        if self._text is not None:
            self._text.deliveries.segment_finished(position, interrupted)

    async def aclose(self) -> None:
        await self._end_session()
        if self._closing:
            await asyncio.gather(*self._closing, return_exceptions=True)
        await self._api.aclose()


@dataclass
class _Reply:
    """One reply: the text sent for it, and the events received."""

    reply_id: str
    queue: asyncio.Queue[tuple[str, Any]] = field(default_factory=asyncio.Queue)
    text: str = ""
    text_done: bool = False
    # words voiced so far, without tags
    voiced: str = ""


class _TextSession:
    """The conversation's text-mode speech session, resuming replies across reconnects."""

    def __init__(self, voice: TTS) -> None:
        self._voice = voice
        self._replies: dict[str, _Reply] = {}
        self.deliveries = Deliveries(self._send_now, cancel=self._cancel_delivery)
        avatar = voice._avatar
        self.deliveries.set_receipts(avatar is not None and avatar._plays_voice())
        self._linked_to: str | None = None
        self._connection = FaceConnection(
            voice._api,
            avatar_id=voice._avatar_id,
            mode="text",
            link=self._link,
            relay=self._relay(),
            conn_options=voice._conn_options,
            on_message=self._on_message,
            on_connected=self._on_connected,
            on_stopped=self._on_stopped,
            language=voice._language,
            transient_closes=voice._transient_closes,
        )
        self._error: APIError | None = None
        self._reconnect_when_idle = False

    def _link(self) -> str | None:
        avatar = self._voice._avatar
        self._linked_to = avatar.session_id if avatar is not None else None
        return self._linked_to

    def _relay(self) -> PromptRelay | None:
        avatar = self._voice._avatar
        return avatar._relay if avatar is not None else None

    def attached(self) -> None:
        """Follow a change of avatar, relinking the speech session between replies."""
        avatar = self._voice._avatar
        self.deliveries.set_receipts(avatar is not None and avatar._plays_voice())
        self._connection.relay = self._relay()
        wanted = avatar.session_id if avatar is not None else None
        # also relink a session still opening
        if self._connection.opened and wanted != self._linked_to:
            if self._replies:
                self._reconnect_when_idle = True
            else:
                self._connection.reconnect()

    def detached(self) -> None:
        """Stop playback receipts and prompt relay; the link stays until another avatar attaches."""
        self.deliveries.set_receipts(False)
        self._connection.relay = None

    def relink(self) -> None:
        self._linked_to = None
        self.attached()

    @property
    def stopped(self) -> bool:
        return self._error is not None

    @property
    def ended(self) -> bool:
        """Whether the session closed or was refused for good: a new one would fare the same."""
        return self._error is not None and is_final(self._error)

    def ensure_started(self) -> None:
        self._check()
        self._connection.start()

    def open(self, reply_id: str) -> _Reply:
        # it may have stopped while the reply waited for its first words
        self._check()
        reply = self._replies[reply_id] = _Reply(reply_id)
        return reply

    def _check(self) -> None:
        if self._error is not None:
            # raised on every reply: without its last traceback, which would keep growing
            raise self._error.with_traceback(None)

    def delta(self, reply: _Reply, text: str) -> None:
        before = len(reply.text)
        if before >= _MAX_REPLY_CHARS:
            return  # already truncated
        if before + len(text) > _MAX_REPLY_CHARS:
            logger.warning("an atmee text reply is longer than a text session takes; cut")
            # store only what is sent, so a resumed reply never adds text
            text = text[: _MAX_REPLY_CHARS - before]
        reply.text += text
        self._send_text(reply.reply_id, text)
        # Converted markers arrive whole. Restore the last emotion on reconnect.
        if (emotions := _EMOTION_TAG.findall(text)) and emotions[-1] in EMOTIONS:
            self._connection.emotion = emotions[-1]

    def _send_text(self, reply_id: str, text: str) -> None:
        for delta in _deltas(reply_id, text):
            self._connection.send(delta)

    def finish(self, reply: _Reply) -> None:
        if not reply.text_done:
            reply.text_done = True
            self._connection.send({"type": DONE_EVENT, "reply_id": reply.reply_id})

    def cancel(self, reply: _Reply) -> None:
        self._connection.send({"type": CANCEL_EVENT, "reply_id": reply.reply_id})
        self.close(reply)

    def close(self, reply: _Reply) -> None:
        self._replies.pop(reply.reply_id, None)
        if self._reconnect_when_idle and not self._replies:
            self._reconnect_when_idle = False
            self._connection.reconnect()

    def send_event(self, event: dict[str, Any]) -> None:
        self._connection.send(event)

    def _send_now(self, message: dict[str, Any]) -> None:
        self._connection.send_now(message)

    def _cancel_delivery(self, delivery: Delivery) -> None:
        if delivery.reply_id is not None:
            self._connection.send_now({"type": CANCEL_EVENT, "reply_id": delivery.reply_id})

    def _on_connected(self, reconnect: bool) -> list[dict[str, Any]]:
        self.deliveries.reset()
        if not reconnect:
            return []
        # drop messages for the previous session; unvoiced text is resent below
        stale = (DELTA_EVENT, DONE_EVENT, CANCEL_EVENT, PLAYBACK_ACK)
        self._connection.drop_queued(lambda m: m.get("type") in stale)
        first: list[dict[str, Any]] = []
        # replies in progress continue under new ids; audio already received keeps playing
        for reply in list(self._replies.values()):
            rest = _text_after(reply.text, reply.voiced)
            new_id = utils.shortuuid("reply_")
            self._replies.pop(reply.reply_id, None)
            reply.reply_id = new_id
            self._replies[new_id] = reply
            reply.queue.put_nowait(("resumed", None))
            first.extend(_deltas(new_id, rest))
            if reply.text_done:
                first.append({"type": DONE_EVENT, "reply_id": new_id})
        return first

    def _on_stopped(self, error: Exception) -> None:
        if not isinstance(error, APIError):
            # unexpected: a new attempt would most likely fail the same way
            wrapped = APIConnectionError(
                f"the Atmee text session stopped: {error}", retryable=False
            )
            wrapped.__cause__ = error
            error = wrapped
        self._error = error
        for reply in list(self._replies.values()):
            reply.queue.put_nowait(("error", error))

    def _find_reply(self, event: dict[str, Any], delivery: Delivery | None = None) -> _Reply | None:
        reply_id = event.get("reply_id")
        if delivery is not None and delivery.reply_id is not None:
            reply_id = delivery.reply_id
        return self._replies.get(reply_id) if isinstance(reply_id, str) else None

    def _on_message(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "causeur.playback.start":
            delivery = self.deliveries.start(event)
            if delivery is not None and (reply := self._find_reply(event)) is not None:
                reply.queue.put_nowait(("start", delivery))
        elif kind == "causeur.playback.audio":
            got = self.deliveries.audio(event)
            if got is not None and (reply := self._find_reply(event, got[0])) is not None:
                reply.queue.put_nowait(("audio", got))
        elif kind == "causeur.playback.end":
            # end the stream so the audio is flushed and the renderer can finish
            delivery = self.deliveries.end(event)
            if delivery is not None and (reply := self._find_reply(event, delivery)) is not None:
                reply.queue.put_nowait(("end", None))
        elif kind == "causeur.playback.clear":
            self.deliveries.clear(event)
        elif kind == WORDS_EVENT:
            if (reply := self._find_reply(event)) is not None:
                reply.queue.put_nowait(("words", event.get("words")))
        elif kind == "causeur.playback.transcript_end":
            delivery = self.deliveries.get(event.get("delivery_id"))
            if delivery is not None:
                self.deliveries.forget(delivery)
            if (reply := self._find_reply(event)) is not None:
                reply.queue.put_nowait(("end", None))

    async def aclose(self) -> None:
        await self._connection.aclose()


def _deltas(reply_id: str, text: str) -> list[dict[str, Any]]:
    """Split ``text`` into delta events within the per-delta size limit."""
    return [
        {"type": DELTA_EVENT, "reply_id": reply_id, "delta": text[at : at + _MAX_DELTA_CHARS]}
        for at in range(0, len(text), _MAX_DELTA_CHARS)
    ]


def _spoken_text(text: str) -> str:
    """Return ``text`` as spoken, with tags removed and whitespace collapsed."""
    return re.sub(r"\s+", " ", _TAG.sub(" ", text)).strip()


def _text_after(text: str, voiced: str) -> str:
    """Return the part of ``text`` after the words in ``voiced``, which has no tags.

    Counts words rather than characters, since removing tags changes the spacing. A
    word Atmee splits otherwise than ``_WORD`` makes a resumed reply repeat or skip it.
    """
    count = len(_WORD.findall(voiced))
    if count == 0:
        return text
    seen = 0
    at = 0
    while at < len(text):
        tag = _TAG.match(text, at)
        if tag is not None:
            at = tag.end()
            continue
        word = _WORD.match(text, at)
        if word is not None:
            seen += 1
            at = word.end()
            if seen == count:
                # skip the word's trailing punctuation and whitespace
                while at < len(text) and _TAG.match(text, at) is None:
                    if _WORD.match(text, at) is not None:
                        break
                    at += 1
                return text[at:]
            continue
        at += 1
    return ""


def _split_pending_marker(text: str) -> tuple[str, str]:
    """Hold back only a possible partial marker, so ordinary words stream immediately."""
    start = text.rfind("<", -_MAX_MARKER_CHARS)
    if start != -1 and ">" not in text[start:]:
        tail = text[start:]
        name = tail[1:].removeprefix("/")
        if "expr".startswith(name) or name.startswith("expr"):
            return text[:start], tail
    return text, ""


# marks the end of a reply's text
_END = object()


class SynthesizeStream(tts.SynthesizeStream):
    """Streaming synthesis; the text up to the first flush is voiced as one reply."""

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self._voice: TTS = tts
        self._expressive = tts._expressive

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        session = self._voice._session()
        session.ensure_started()
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=PLAYBACK_RATE,
            num_channels=1,
            mime_type="audio/pcm",
            stream=True,
        )
        texts: asyncio.Queue[Any] = asyncio.Queue()

        async def read_input() -> None:
            # the framework sends one segment per stream: it drops text after the flush
            got_text = False
            pending = ""
            async for item in self._input_ch:
                if isinstance(item, self._FlushSentinel):
                    if got_text:
                        break
                    continue  # an empty segment
                got_text = True
                if self._expressive:
                    item, pending = _split_pending_marker(pending + item)
                    item = self._voice.markup.convert(item)
                if item:
                    texts.put_nowait(item)
            if pending:
                texts.put_nowait(pending)
            texts.put_nowait(_END)

        reader = asyncio.create_task(read_input())
        try:
            await _voice_reply(session, output_emitter, texts, stream=self)
        finally:
            await utils.aio.cancel_and_wait(reader)


async def _voice_reply(
    session: _TextSession,
    emitter: tts.AudioEmitter,
    texts: asyncio.Queue[Any],
    *,
    stream: SynthesizeStream | None = None,
) -> None:
    """Voice one reply from ``texts``; with ``stream``, as that streaming synthesis' segment."""
    first = await texts.get()
    if first is _END:
        return
    reply = session.open(utils.shortuuid("reply_"))
    if stream is not None:
        emitter.start_segment(segment_id=reply.reply_id)
    session.delta(reply, first)
    if stream is not None:
        stream._mark_started()

    async def send_text() -> None:
        while (text := await texts.get()) is not _END:
            session.delta(reply, text)
        session.finish(reply)

    sender = asyncio.create_task(send_text())
    finished = False
    try:
        await _play(session, emitter, reply)
        finished = True
    finally:
        if finished:
            await sender  # already finished: done is sent before the transcript ends
            session.close(reply)
        else:
            await utils.aio.cancel_and_wait(sender)
            session.cancel(reply)
    if stream is not None:
        emitter.end_segment()


async def _play(session: _TextSession, emitter: tts.AudioEmitter, reply: _Reply) -> None:
    """Emit the reply's audio and word timings until its transcript ends."""
    # sample offset of the current delivery within the segment
    base = 0
    pushed = 0
    heard_audio = False
    last_end = 0.0
    while True:
        kind, payload = await reply.queue.get()
        if kind == "start":
            delivery: Delivery = payload
            base = pushed - delivery.start_sample
        elif kind == "audio":
            delivery, data = payload
            emitter.push(data)
            session.deliveries.record_handed_on(delivery, len(data) // 2, at=pushed)
            pushed += len(data) // 2
            heard_audio = True
        elif kind == "words":
            timed = []
            for word in payload if isinstance(payload, list) else []:
                if not isinstance(word, dict):
                    continue
                text, start, end = (
                    word.get("text"),
                    word.get("start_sample"),
                    word.get("end_sample"),
                )
                if not isinstance(text, str) or type(start) is not int or type(end) is not int:
                    continue
                reply.voiced += text
                last_end = (base + end) / PLAYBACK_RATE
                timed.append(
                    TimedString(
                        text,
                        start_time=(base + start) / PLAYBACK_RATE,
                        end_time=(base + end) / PLAYBACK_RATE,
                    )
                )
            if timed:
                emitter.push_timed_transcript(timed)
        elif kind == "resumed":
            base = pushed
        elif kind == "end":
            if not heard_audio:
                emitter.push(_SILENCE)
            elif rest := _spoken_text(_text_after(reply.text, reply.voiced)):
                # words not timed yet end with the audio
                at = max(last_end, 0.0)
                emitter.push_timed_transcript(
                    TimedString(rest, start_time=at, end_time=pushed / PLAYBACK_RATE)
                )
            return
        elif kind == "error":
            raise payload.with_traceback(None)


class ChunkedStream(tts.ChunkedStream):
    """Non-streaming synthesis; the whole text is voiced as one reply."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._voice: TTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=PLAYBACK_RATE,
            num_channels=1,
            mime_type="audio/pcm",
        )
        if not self._input_text.strip():
            return  # nothing to voice
        session = self._voice._session()
        session.ensure_started()
        texts: asyncio.Queue[Any] = asyncio.Queue()
        texts.put_nowait(self._input_text)
        texts.put_nowait(_END)
        await _voice_reply(session, output_emitter, texts)
