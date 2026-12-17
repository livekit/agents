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

"""Atmee text-to-speech in an avatar's voice, over a speech session in text mode.

Causeur, Atmee's speech engine, voices the text and times its words.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import AsyncGenerator, AsyncIterable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import aiohttp

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    LanguageCode,
    NotGivenOr,
    SpeechSteeringOptions,
    get_job_context,
    tokenize,
    tts,
    utils,
)
from livekit.agents.telemetry.trace_types import ATTR_ERROR_TYPE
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
    emotion_event,
    is_final,
    record_transient,
)
from .api import AtmeeAPI
from .log import logger

if TYPE_CHECKING:
    from .avatar import AvatarSession

_DELTA_EVENT = "causeur.text.delta"
_DONE_EVENT = "causeur.text.done"
_CANCEL_EVENT = "playback.cancel"
_WORDS_EVENT = "causeur.text.words"
# Server limits per delta and per reply.
_MAX_DELTA_CHARS = 4000
_MAX_REPLY_CHARS = 32000
# 10 ms of silence for replies with only tags, since the framework expects some audio.
_SILENCE = bytes(2 * PLAYBACK_RATE // 100)

# Tags that are not spoken: cues and voice directions.
_TAG = re.compile(r"<[ \t]*[a-z_]+[ \t]*(?::[^<>\n]{1,200})?>|\[[^\[\]]{0,40}\]")
_MAX_DIRECTION_CHARS = 40
_DIRECTION = re.compile(rf"\[([^\[\]]{{1,{_MAX_DIRECTION_CHARS}}})\]")
# A word as Causeur counts them: one character of a script written without spaces
_UNSPACED = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_WORD = re.compile(rf"[{_UNSPACED}]|[^\W_{_UNSPACED}]+(?:['’][^\W_{_UNSPACED}]+)*")
# Where Causeur ends a word's piece: past the punctuation on it (not a tag) and the spaces after
_AFTER_WORD = re.compile(r"[^\w\s<\[]*\s*")
# LiveKit's expressive markers, with the space after them: self-closing, unclosed,
# or the two ends of a wrapping marker.
_EXPR = re.compile(r"<expr\b(?P<attrs>[^<>]*?)/?\s*>[ \t]*|</expr\s*>")
_EXPR_ATTR = re.compile(r'([\w-]+)\s*=\s*"([^"]*)"')
# A self-closing marker the LLM left open, which would hold back the sentence it opens.
_EXPR_UNCLOSED = re.compile(
    r'(<expr\b(?=[^>]*type="(?:expression|gesture|break|sound)")[^>]*[^/>\s])\s*>'
)
# the longest gesture tag value Causeur reads, shorter than AvatarSession.gesture() allows
_MAX_GESTURE_TAG_CHARS = 120


def _lower_expr(match: re.Match[str]) -> str:
    # Lower an <expr> marker to Causeur's tags: an expression becomes a [label] voice
    # direction (an emotion label also sets the face), a gesture <gesture:WHAT>, performed
    # with the words around it. Causeur has no pauses, sounds or spans: those markers
    # are dropped, the words they wrap kept.
    attrs = dict(_EXPR_ATTR.findall(match.group("attrs") or ""))
    label = " ".join(attrs.get("label", "").split())
    kind = attrs.get("type")
    if kind == "gesture" and label:
        gesture = label.replace("<", "").replace(">", "")[:_MAX_GESTURE_TAG_CHARS].strip()
        return f"<gesture:{gesture}> " if gesture else ""
    if kind != "expression" or not label or len(label) > _MAX_DIRECTION_CHARS:
        return ""
    return f"[{label.replace('[', '').replace(']', '')}] "


class _Synthesis(tts.TTS):
    """Single-request synthesis on the same speech session as the stream adapter."""

    def __init__(self, session: Callable[[], _TextSession]) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False, aligned_transcript=True),
            sample_rate=PLAYBACK_RATE,
            num_channels=1,
        )
        self.session = session

    @property
    def provider(self) -> str:
        return "atmee"

    @property
    def model(self) -> str:
        return SPEECH_MODEL

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class TTS(tts.StreamAdapter):
    """Atmee text-to-speech in an avatar's voice. Text mode needs a v2 avatar.

    Enable ``expressive=True`` on the agent or session to let the LLM direct the
    voice and a matching :class:`AvatarSession` in sync with the words.
    The LLM can also ask for one gesture per reply; :meth:`AvatarSession.gesture`
    makes one from code.

    One LiveKit stream is one Atmee reply, including all its sentences. The speech
    session lasts for the conversation and is billed for the speech it voices.
    """

    class Markup(tts.StreamAdapter.Markup):
        def _provider_key(self) -> str:
            return "atmee"

        def llm_instructions(self, *, speech_steering: SpeechSteeringOptions | None = None) -> str:
            return (
                'Place <expr type="expression" label="EMOTION"/> before each sentence '
                "to set the tone of your voice and your facial expression. "
                f"Replace EMOTION with one of {', '.join(EMOTIONS)}. "
                'For example, <expr type="expression" label="warm"/> Welcome back! '
                'To make a gesture, place <expr type="gesture" label="WHAT"/> where it should '
                'happen, with WHAT a few words such as "waves hello" or "nods slowly". '
                "Use at most one gesture per reply."
            )

        def normalize(self, text: str) -> str:
            return _EXPR_UNCLOSED.sub(r"\1/>", text)

        def convert(self, text: str) -> str:
            return _EXPR.sub(_lower_expr, text)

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
                A hint: the voice also infers the language from the text, so a reply in
                another language is still voiced in it.
            http_session: aiohttp session to reuse. Defaults to the job's session.
            conn_options: Connection timeout and retry policy for API calls.

        Raises:
            ValueError: If ``avatar_id`` is empty.
        """
        if not avatar_id:
            raise ValueError("avatar_id is required")
        super().__init__(
            tts=_Synthesis(self._session),
            # Expressive replies go by sentence, to keep markers whole. A short one goes at
            # once: Causeur cuts the speech itself, so waiting for the next only adds delay.
            sentence_tokenizer=tokenize.blingfire.SentenceTokenizer(
                retain_format=True, xml_aware=True, min_sentence_len=1
            ),
        )
        self._avatar_id = avatar_id
        self._language = LanguageCode(language) if utils.is_given(language) else None
        self._conn_options = conn_options
        self._api = AtmeeAPI(
            api_key=api_key, api_url=api_url, conn_options=conn_options, session=http_session
        )
        self._text: _TextSession | None = None
        # shared by its speech sessions, so a new one does not reset the count
        self._transient_closes: list[float] = []
        self._avatar: AvatarSession | None = None
        self._closing: set[asyncio.Task[None]] = set()
        # the job whose shutdown ends the speech session
        self._shutdown_job: str | None = None
        self._closed = False

    @property
    def avatar_id(self) -> str:
        return self._avatar_id

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        return SynthesizeStream(tts=self, conn_options=conn_options)

    def prewarm(self) -> None:
        """Connect the speech session ahead of the first reply.

        Never raises: if the session cannot open, the first reply reports the error, after
        trying again unless the session was refused for good.
        """
        if self._closed:
            return
        try:
            self._session().ensure_started()
        except APIError as e:
            logger.debug(
                "atmee speech session not prewarmed",
                extra={"lk.pii.error": str(e), ATTR_ERROR_TYPE: type(e).__name__},
            )

    def _session(self) -> _TextSession:
        if self._closed:
            # a session reserved now would bill until the job ends, with nothing to end it
            raise APIConnectionError("the Atmee TTS is closed", retryable=False)
        text = self._text
        if text is not None and self._should_renew(text):
            self._text = None
            task = asyncio.create_task(text.aclose())
            self._closing.add(task)
            task.add_done_callback(self._closing.discard)
        if self._text is None:
            self._text = _TextSession(self)
            if text is not None and text.emotion is not None:
                # a new session starts neutral: keep the face's emotion
                self._text.send_event(emotion_event(text.emotion))
            # AgentSession never closes its TTS, so end the speech session with the job
            job = get_job_context(required=False)
            if job is not None and job.job.id != self._shutdown_job:
                self._shutdown_job = job.job.id
                job.add_shutdown_callback(self._end_session)
        return self._text

    def _should_renew(self, text: _TextSession) -> bool:
        """Whether to reserve a new speech session in place of ``text``."""
        if not text.stopped:
            return False
        if text.linked_to != (self._avatar.session_id if self._avatar is not None else None):
            return True  # linked to a render this voice has left, which may have refused it
        if text.ended:
            return False  # refused for good: replies fail at once rather than reserve again
        # one that dropped too often lately stays too
        return record_transient(self._transient_closes)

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
        if self._closed:
            return
        text = self._text if self._text is not None else self._session()
        if text.stopped:
            # only a reply reserves a new session in place of a stopped one
            logger.debug("atmee speech session stopped; emotion or gesture dropped")
            return
        text.send_event(event)

    def _segment_started(self) -> None:
        if self._text is not None:
            self._text.deliveries.segment_started()

    def _segment_finished(self, position: float, interrupted: bool, *, reported: bool) -> None:
        if self._text is not None:
            self._text.deliveries.segment_finished(position, interrupted, reported=reported)

    async def aclose(self) -> None:
        self._closed = True
        await super().aclose()
        await self._end_session()
        if self._closing:
            await asyncio.gather(*self._closing, return_exceptions=True)
        await self._api.aclose()


@dataclass
class _Reply:
    """One reply: the text sent for it, and the events received."""

    reply_id: str
    queue: asyncio.Queue[tuple[str, Any]] = field(default_factory=asyncio.Queue)
    # the speech session its text goes to (FaceConnection.generation)
    session: int = 0
    text: str = ""
    text_done: bool = False
    # words timed so far, without tags
    voiced: str = ""


class _TextSession:
    """The conversation's text-mode speech session, one reply after the other."""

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

    @property
    def linked_to(self) -> str | None:
        """The avatar session its latest speech session was linked to."""
        return self._linked_to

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
    def emotion(self) -> str | None:
        """The face's latest emotion, from app events or the reply's directions."""
        return self._connection.emotion

    @property
    def ended(self) -> bool:
        """Whether the session closed or was refused for good: a new one would fare the same."""
        return self._error is not None and is_final(self._error)

    def ensure_started(self) -> None:
        if self._error is not None:
            # The same failure can be raised on many replies.
            raise self._error.with_traceback(None)
        self._connection.start()

    def open(self, reply_id: str) -> _Reply:
        self.ensure_started()
        reply = self._replies[reply_id] = _Reply(reply_id, session=self._connection.next_generation)
        return reply

    def delta(self, reply: _Reply, text: str) -> None:
        if reply.reply_id not in self._replies:
            return  # ended by a reconnect: none of it goes to the new session
        before = len(reply.text)
        if before >= _MAX_REPLY_CHARS:
            return  # already truncated
        if before + len(text) > _MAX_REPLY_CHARS:
            logger.warning("an atmee reply is longer than a speech session takes; cut")
            # keep only what is sent
            text = text[: _MAX_REPLY_CHARS - before]
        reply.text += text
        self._send_text(reply.reply_id, text)
        # A bracketed direction can span input chunks. Remember the latest
        # emotion for reconnects, ignoring nonverbal directions such as [sigh].
        for cue in _DIRECTION.findall(reply.text, max(0, before - _MAX_DIRECTION_CHARS - 1)):
            if (emotion := cue.strip().lower()) in EMOTIONS:
                self._connection.emotion = emotion

    def _send_text(self, reply_id: str, text: str) -> None:
        for delta in _deltas(reply_id, text):
            self._connection.send(delta)

    def finish(self, reply: _Reply) -> None:
        if not reply.text_done and reply.reply_id in self._replies:
            reply.text_done = True
            self._connection.send({"type": _DONE_EVENT, "reply_id": reply.reply_id})

    def cancel(self, reply: _Reply) -> None:
        if reply.reply_id in self._replies:
            # its text still queued, as while reconnecting, is never sent: the session
            # would voice it before reading the cancel, which it ignores for a reply unseen
            self._connection.drop_queued(
                lambda m: (
                    m.get("reply_id") == reply.reply_id
                    and m.get("type") in (_DELTA_EVENT, _DONE_EVENT)
                )
            )
            self._connection.send({"type": _CANCEL_EVENT, "reply_id": reply.reply_id})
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
            self._connection.send_now({"type": _CANCEL_EVENT, "reply_id": delivery.reply_id})

    def _on_connected(self, reconnect: bool) -> None:
        self.deliveries.reset()
        if reconnect:
            # A new speech session cannot go on with a reply of the previous one, so those
            # replies fail, as in Causeur's own LiveKit agent. Replies opened while it
            # connected are voiced by it.
            generation = self._connection.generation
            stale = {r.reply_id for r in self._replies.values() if r.session < generation}
            self._connection.drop_queued(
                lambda m: m.get("type") == PLAYBACK_ACK or m.get("reply_id") in stale
            )
            error = APIConnectionError(
                "the Atmee speech session reconnected during the reply", retryable=False
            )
            for reply_id in stale:
                self._replies.pop(reply_id).queue.put_nowait(("error", error))

    def _on_stopped(self, error: Exception) -> None:
        if not isinstance(error, APIError):
            # unexpected: a new attempt would most likely fail the same way
            wrapped = APIConnectionError(
                f"the Atmee speech session stopped: {error}", retryable=False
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
        elif kind == _WORDS_EVENT:
            if (reply := self._find_reply(event)) is not None:
                reply.queue.put_nowait(("words", event.get("words")))
        elif kind == "causeur.playback.transcript_end":
            if (reply := self._find_reply(event)) is not None:
                reply.queue.put_nowait(("end", None))

    async def aclose(self) -> None:
        if self._error is None:
            # A closed connection reports no stop, so end the replies still waiting on it.
            # 499 ends their streams quietly, without a retry on a new session.
            self._error = APIStatusError(
                "the Atmee speech session was closed", status_code=499, retryable=False
            )
            for reply in list(self._replies.values()):
                reply.queue.put_nowait(("error", self._error))
        await self._connection.aclose()


def _deltas(reply_id: str, text: str) -> list[dict[str, Any]]:
    """Split ``text`` into delta events within the per-delta size limit."""
    return [
        {"type": _DELTA_EVENT, "reply_id": reply_id, "delta": text[at : at + _MAX_DELTA_CHARS]}
        for at in range(0, len(text), _MAX_DELTA_CHARS)
    ]


def _spoken_text(text: str) -> str:
    """Return ``text`` as spoken, with tags removed and whitespace collapsed."""
    return re.sub(r"\s+", " ", _TAG.sub(" ", text)).strip()


def _text_after(text: str, voiced: str) -> str:
    """Return the part of ``text`` after the words in ``voiced``, which has no tags."""
    words = list(_WORD.finditer(voiced))
    count = len(words)
    if count == 0:
        return text
    # punctuation timed after the last word, a spaced mark being a piece of its own
    marks = len("".join(voiced[words[-1].end() :].split()))
    seen = 0
    at = 0
    while at < len(text):
        if (tag := _TAG.match(text, at)) is not None:
            at = tag.end()
        elif (word := _WORD.match(text, at)) is not None:
            seen += 1
            at = word.end()
            if seen == count:
                # and, as the server's piece ends, the punctuation on it and the spaces after,
                # then any spaced marks it timed
                while (after := _AFTER_WORD.match(text, at)) is not None and after.end() > at:
                    at, marks = after.end(), marks - len("".join(after.group().split()))
                    if marks <= 0:
                        break
                return text[at:]
        else:
            at += 1
    return ""


class SynthesizeStream(tts.StreamAdapterWrapper):
    """Send sentence deltas under one reply id so playback and word timings stay intact."""

    _tts: TTS

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        # Retry the whole stream before its first audio, as there is no
        # per-sentence synthesize() call to apply the connection options to.
        self._conn_options = conn_options

    # This adapter makes one streaming request itself. There are no individual
    # sentence requests to report metrics on its behalf.
    async def _metrics_monitor_task(self, event_aiter: AsyncIterable[tts.SynthesizedAudio]) -> None:
        await tts.SynthesizeStream._metrics_monitor_task(self, event_aiter)

    async def _input_text(self) -> AsyncGenerator[str, None]:
        started = False
        async for item in self._input_ch:
            if isinstance(item, self._FlushSentinel):
                if started:
                    break
                continue
            started = True
            yield item

    async def _sentences(self) -> AsyncGenerator[str, None]:
        # LiveKit keeps split markers together and converts them to voice directions.
        markup = self._tts.markup
        sentences = self._tts._tokenizer_for(lowering=True).stream()

        async def read_text() -> None:
            try:
                async for item in self._input_text():
                    sentences.push_text(markup.normalize(item))
            finally:
                sentences.end_input()

        reader = asyncio.create_task(read_text())
        try:
            # The XML-aware tokenizer trims sentence boundaries. Causeur joins
            # deltas verbatim, so keep a space between consecutive sentences.
            separator = ""
            async for sentence in sentences:
                text = markup.convert(markup.normalize(sentence.token)).strip()
                if text:
                    yield separator + text
                    separator = " "
            await reader
        finally:
            await utils.aio.cancel_and_wait(reader)
            await sentences.aclose()

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        session = self._tts._session()
        session.ensure_started()
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=PLAYBACK_RATE,
            num_channels=1,
            mime_type="audio/pcm",
            stream=True,
        )
        chunks = self._sentences() if self._expressive else self._input_text()
        async with contextlib.aclosing(chunks) as text:
            first = await anext(text, None)
            if first is None:
                # Conversion can discard every marker in a nonempty segment.
                if self._pushed_text.strip():
                    output_emitter.start_segment(segment_id=utils.shortuuid())
                    output_emitter.push(_SILENCE)
                    output_emitter.end_segment()
                return
            reply = session.open(utils.shortuuid("reply_"))
            output_emitter.start_segment(segment_id=reply.reply_id)
            self._mark_started()
            session.delta(reply, first)

            async def send_rest() -> None:
                async for delta in text:
                    session.delta(reply, delta)
                session.finish(reply)

            sender = asyncio.create_task(send_rest())
            player = asyncio.create_task(_play(session, output_emitter, reply))
            try:
                await asyncio.gather(sender, player)
            except BaseException:
                await utils.aio.cancel_and_wait(sender, player)
                session.cancel(reply)
                raise
            else:
                session.close(reply)
                output_emitter.end_segment()


async def _play(session: _TextSession, emitter: tts.AudioEmitter, reply: _Reply) -> None:
    """Emit the reply's audio and word timings until its transcript ends."""
    # sample offset of the current delivery within the segment
    base = 0
    pushed = 0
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
        elif kind == "end":
            if not pushed:
                emitter.push(_SILENCE)
            elif rest := _spoken_text(_text_after(reply.text, reply.voiced)):
                # The server times the last words only once the reply is over, after
                # its audio has ended: they end with the audio.
                emitter.push_timed_transcript(
                    TimedString(rest, start_time=last_end, end_time=pushed / PLAYBACK_RATE)
                )
            return
        elif kind == "error":
            raise payload.with_traceback(None)


class ChunkedStream(tts.ChunkedStream):
    """Non-streaming synthesis of one complete reply."""

    _tts: _Synthesis

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=PLAYBACK_RATE,
            num_channels=1,
            mime_type="audio/pcm",
        )
        if not self._input_text.strip():
            return
        session = self._tts.session()
        reply = session.open(utils.shortuuid("reply_"))
        try:
            session.delta(reply, self._input_text)
            session.finish(reply)
            await _play(session, output_emitter, reply)
        except BaseException:
            session.cancel(reply)
            raise
        else:
            session.close(reply)
