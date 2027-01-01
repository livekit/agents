"""Fish Audio's Converse model (the Duplex API).

Most tests hand the session its events and move its clocks by hand: no connection, no waiting.
The last section runs the socket against a local peer.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import math
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import Any

import msgpack
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import (
    Agent,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    TokenUsage,
    VoiceSession,
    _core,
    function_tool,
    http,
    llm,
    utils,
)
from livekit.agents._generated.realtime_wire import Interrupt
from livekit.agents.voice.io import PlaybackFinishedEvent
from livekit.plugins.fishaudio import __version__
from livekit.plugins.fishaudio.realtime import ConverseModel, ConverseSession, converse_model
from livekit.plugins.fishaudio.realtime.converse_model import (
    _FRAME_BYTES,
    _MAX_UNSENT_AUDIO_FRAMES,
    SAMPLE_RATE,
    _split_utf8,
    _text_rules_prompt,
)
from tests.fakes import FakeAudioOutput, FakeLLM, Hang, Reply, until
from tests.plugins.conftest import Close, WsPeer

# Any: decoded wire frames and events, indexed by the Duplex API's documented shape
Wire = dict[str, Any]

_QUESTION = "What time do you open?"
_ANSWER = "We open at nine. Anything else?"
_HEARD = "We open at nine."
_UNHEARD = " Anything else?"
# the name of the tasks that write a reply
_WRITER = "fishaudio-converse-reply"


async def _idle() -> None:
    """Lets every task that can run without time passing run."""
    for _ in range(25):
        await asyncio.sleep(0)


class _Clock:
    """The session's clocks, moved by hand: time passes only in ``advance``."""

    def __init__(self) -> None:
        self.elapsed = 0.0
        # ahead of the real clock, which dates the chat items a test makes itself: what the
        # session adds afterwards is newer than those
        self._epoch = time.time() + 3600
        self._sleepers: list[tuple[float, int, asyncio.Future[None]]] = []
        self._order = itertools.count()

    def now(self) -> float:
        return self._epoch + self.elapsed

    def ticks(self) -> float:
        return self.elapsed

    async def wait(self, seconds: float) -> None:
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        heapq.heappush(self._sleepers, (self.elapsed + seconds, next(self._order), waiter))
        await waiter

    async def advance(self, seconds: float) -> None:
        """Passes ``seconds``, waking each sleeper at its own moment. One due at the very moment
        this wait ends wakes first only if it went to sleep first, as timers of one loop do."""
        target = (self.elapsed + seconds, next(self._order))
        await _idle()
        while self._sleepers and self._sleepers[0][:2] < target:
            due, _, waiter = heapq.heappop(self._sleepers)
            self.elapsed = max(self.elapsed, due)
            if not waiter.done():
                waiter.set_result(None)
                await _idle()
        self.elapsed = max(self.elapsed, target[0])
        await _idle()

    def block(self, seconds: float) -> None:
        """Passes ``seconds`` in which nothing runs: a busy event loop."""
        self.elapsed += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(converse_model, "_now", clock.now)
    monkeypatch.setattr(converse_model, "_ticks", clock.ticks)
    monkeypatch.setattr(converse_model, "_sleep", clock.wait)
    return clock


class _Harness:
    """A session with no connection: events go in by hand, frames come out of a list."""

    def __init__(self, session: ConverseSession, clock: _Clock) -> None:
        self.session = session
        self.clock = clock
        self.generations: list[llm.GenerationCreatedEvent] = []
        self.transcripts: list[llm.InputTranscriptionCompleted] = []
        # the caller audio the connection took, and when
        self.audio: list[tuple[float, bytes]] = []
        # moments from which the connection takes one write half a second late
        self.slow_writes: list[float] = []
        self.stalled = False
        self._sent: list[Wire] = []
        self._writes: asyncio.Queue[bytes] = asyncio.Queue()
        self._writer = asyncio.create_task(self._write())
        session._ready.set()
        session.on("generation_created", self.generations.append)
        session.on("input_audio_transcription_completed", self.transcripts.append)

    def send_now(self, message: bytes, *, first: bool = False) -> None:
        self._writes.put_nowait(message)

    async def _write(self) -> None:
        # the connection takes the frames one after another, as the framework's socket does
        while True:
            message = await self._writes.get()
            frame = msgpack.unpackb(message)
            if frame["type"] == "audio" and self.stalled:
                await asyncio.Future()
            if self.slow_writes and self.clock.ticks() >= self.slow_writes[0]:
                del self.slow_writes[0]
                await self.clock.wait(0.501)
            self.session.sent_now(message)
            if frame["type"] == "audio":
                self.audio.append((self.clock.ticks(), frame["data"]))
            else:
                self._sent.append(frame)

    def frames(self) -> list[Wire]:
        """The reply frames sent since the last call."""
        frames, self._sent = self._sent, []
        return frames

    async def sent(self, done: Callable[[list[Wire]], object], what: str) -> None:
        await until(lambda: done(self._sent), what)

    async def written(self) -> None:
        """Waits until every reply being written is written out."""
        await until(
            lambda: (
                not any(t.get_name() == _WRITER for t in asyncio.all_tasks())
                and self._writes.empty()
            ),
            "the replies are written",
        )
        await _idle()

    def event(self, event_type: str, **fields: Any) -> None:
        event: Wire = {"type": event_type, "seq": 0}
        event.update(fields)
        self.session.on_message(event)  # type: ignore[arg-type]  # a decoded wire event

    def eager(self, text: str = _QUESTION, eager_id: str = "e1", turn_id: str = "t0") -> None:
        self.event("turn.eager", eager_id=eager_id, turn_id=turn_id, text=text)

    def committed(
        self,
        text: str = _QUESTION,
        *,
        approved_eager_id: str | None = "e1",
        turn_id: str = "t0",
        kind: str = "turn",
    ) -> None:
        self.event(
            "turn.committed",
            turn_id=turn_id,
            text=text,
            kind=kind,
            approved_eager_id=approved_eager_id,
        )

    def done(self, reply_id: str, heard: str, unheard: str = "", **fields: Any) -> None:
        payload: Wire = {"status": "completed", "by": None, "reason": None}
        payload.update(fields)
        self.event(
            "reply.done", reply_id=reply_id, heard_text=heard, unheard_text=unheard, **payload
        )

    async def cut(self, reply_id: str, heard: str = _HEARD, unheard: str = _UNHEARD) -> None:
        """Fish Audio stops a reply for the caller, and the framework is told of it."""
        self.done(reply_id, heard, unheard, status="interrupted", by="caller")
        await _idle()
        await self.clock.advance(converse_model._LAST_WORDS_LEAD)

    async def aclose(self) -> None:
        await utils.aio.cancel_and_wait(self._writer)


MakeHarness = Callable[..., _Harness]


@pytest.fixture
async def make_harness(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> AsyncIterator[MakeHarness]:
    async def _no_connection(self: ConverseSession, conn_options: APIConnectOptions) -> None:
        return None

    monkeypatch.setattr(ConverseSession, "_websocket_main", _no_connection)
    harnesses: list[_Harness] = []

    def _make(
        replies: Mapping[str, Reply] | Sequence[Reply] | Callable[[llm.ChatContext], Reply] = (),
        *,
        pump: bool = False,
        **options: Any,
    ) -> _Harness:
        model = ConverseModel(llm=FakeLLM(replies), api_key="test-key", **options)
        session = model.session()
        if not pump:
            # the tests that send caller audio take it tick by tick themselves
            session._pump_atask.cancel()
        harness = _Harness(session, clock)
        monkeypatch.setattr(session, "send_now", harness.send_now)
        harnesses.append(harness)
        return harness

    yield _make

    for harness in harnesses:
        await harness.session.aclose()
        await harness.aclose()


def _reply_text(frames: list[Wire]) -> str:
    return "".join(frame["text"] for frame in frames if frame["type"] == "reply.text")


def _ends(frames: list[Wire]) -> bool:
    return any(frame.get("last") for frame in frames)


async def _collect(stream: Any) -> list[Any]:
    return [item async for item in stream]


async def _ended(generation: llm.GenerationCreatedEvent) -> str:
    """The text of a generation once every one of its streams has ended."""
    text = ""
    for message in await _collect(generation.message_stream):
        text += "".join(await _collect(message.text_stream))
        await _collect(message.audio_stream)
    await _collect(generation.function_stream)
    return text


def _silence(ms: int) -> bytes:
    return bytes(SAMPLE_RATE * 2 * ms // 1000)


def _sound(ms: int) -> bytes:
    return b"\x10\x20" * (SAMPLE_RATE * ms // 1000)


# ---------------------------------------------------------------------------
# turns
# ---------------------------------------------------------------------------


async def test_eager_turn_writes_a_held_reply(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: _ANSWER})

    harness.eager()
    await harness.written()

    frames = harness.frames()
    assert _reply_text(frames) == _ANSWER
    # only the first frame names what the reply answers
    assert frames[0]["for"] == "e1"
    for frame in frames[1:]:
        assert "for" not in frame
    assert frames[-1]["last"] is True
    # Fish Audio has not committed the turn, so the framework knows of no reply
    assert harness.generations == []
    assert harness.transcripts == []


async def test_committed_turn_hands_the_reply_to_the_framework(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: _ANSWER})

    harness.eager()
    await harness.written()
    harness.committed()

    assert len(harness.generations) == 1
    assert harness.generations[0].user_initiated is False
    assert harness.transcripts[-1].is_final is True
    assert harness.transcripts[-1].transcript == _QUESTION

    chat_ctx = harness.session.chat_ctx
    assert chat_ctx.items[-1].role == "user"
    assert chat_ctx.items[-1].text_content == _QUESTION
    # the user message keeps the id the framework was given for it
    assert chat_ctx.items[-1].id == harness.transcripts[-1].item_id


async def test_user_turn_carries_when_the_user_started_speaking(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER})

    harness.event("turn.speech_started", turn_id="t0")
    started_at = harness.session._turn_started_at["t0"]
    await clock.advance(2)
    harness.event("turn.speech_ended", turn_id="t0")
    await clock.advance(1)
    harness.committed(approved_eager_id=None)

    final = harness.transcripts[-1]
    assert final.is_final is True
    assert final.turn_started_at == started_at
    assert harness.session.chat_ctx.items[0].created_at == started_at
    assert harness.session._turn_started_at == {}


async def test_framework_hears_of_speech_only_while_the_agent_is_silent(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({_QUESTION: _ANSWER})
    heard: list[str] = []
    harness.session.on("input_speech_started", lambda _: heard.append("started"))
    harness.session.on("input_speech_stopped", lambda _: heard.append("stopped"))

    harness.event("turn.speech_started", turn_id="t0")
    harness.event("turn.speech_ended", turn_id="t0")
    assert heard == ["started", "stopped"]

    harness.committed(approved_eager_id=None)
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    # the framework would take this for a barge-in and cancel the reply: Fish Audio decides
    harness.event("turn.speech_started", turn_id="t1")
    harness.event("turn.speech_ended", turn_id="t1")
    assert heard == ["started", "stopped"]
    assert "t1" in harness.session._turn_started_at

    harness.done(reply_id, _ANSWER)
    harness.event("turn.speech_started", turn_id="t2")
    assert heard == ["started", "stopped", "started"]


async def test_resumed_turn_cancels_the_held_reply(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: _ANSWER})

    harness.eager()
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]

    harness.event("turn.resumed", eager_id="e1")
    await harness.written()

    assert harness.frames() == [{"type": "reply.cancel", "reply_id": reply_id}]
    assert harness.generations == []


async def test_turn_committed_without_its_eager_starts_a_new_reply(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({"What time": "At", _QUESTION: _ANSWER})

    harness.eager(text="What time")
    await harness.written()
    harness.frames()

    harness.committed(approved_eager_id=None)
    await harness.written()

    frames = [frame for frame in harness.frames() if frame["type"] == "reply.text"]
    assert _reply_text(frames) == _ANSWER
    # the turn is committed, so nothing is held
    assert "for" not in frames[0]
    assert len(harness.generations) == 1


# ---------------------------------------------------------------------------
# what the user heard
# ---------------------------------------------------------------------------


async def test_sound_over_the_end_of_a_reply_does_not_stop_it(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER, "Stop.": "Okay."})
    told: list[str] = []
    harness.session.on("input_speech_started", lambda _: told.append("started"))
    harness.session.on("generation_created", lambda _: told.append("reply"))

    harness.committed(approved_eager_id=None)
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    harness.session._on_audio(_sound(600))
    # Fish Audio has said it all; the framework still plays half a second of it
    harness.done(reply_id, _ANSWER)
    await clock.advance(0.1)
    harness.event("turn.speech_started", turn_id="t1")
    assert told == ["reply"]

    # the sound was a turn after all: the rest is stopped before the turn is answered
    harness.committed("Stop.", approved_eager_id=None, turn_id="t1")
    assert told == ["reply", "started", "reply"]
    harness.event("turn.speech_ended", turn_id="t1")
    await harness.written()
    harness.done(harness.frames()[0]["reply_id"], "Okay.")

    # once everything was played, the caller's speech is nobody's interruption
    await clock.advance(5)
    harness.event("turn.speech_started", turn_id="t2")
    assert told == ["reply", "started", "reply", "started"]


async def _first_message(generation: llm.GenerationCreatedEvent) -> llm.MessageGeneration:
    async for message in generation.message_stream:
        return message
    raise AssertionError("the generation has no message")


async def test_interrupted_reply_keeps_what_was_heard(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: _ANSWER})

    harness.eager()
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    message = await _first_message(harness.generations[0])

    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    harness.event("reply.progress", reply_id=reply_id, spoken_chars=7)
    harness.event(
        "reply.interrupted", reply_id=reply_id, by="caller", heard_text=_HEARD, final=True
    )
    await harness.cut(reply_id)

    text = "".join(await _collect(message.text_stream))
    assert text == _HEARD

    assistant = harness.session.chat_ctx.items[-1]
    assert assistant.role == "assistant"
    assert assistant.text_content == _HEARD
    assert assistant.interrupted is True
    # the framework records the message under the same id
    assert assistant.id == message.message_id


async def test_words_fish_audio_spoke_ahead_are_not_taken_for_heard(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER}, playback_delay_ms=300)
    reply_id = await _being_said(harness)
    message = await _first_message(harness.generations[0])

    # spoken, and on its way to the caller for another 300 ms: they cut in before that
    harness.event("reply.progress", reply_id=reply_id, spoken_chars=len(_ANSWER))
    await clock.advance(0.1)
    await harness.cut(reply_id)

    assert "".join(await _collect(message.text_stream)) == _HEARD


async def test_progress_reaches_the_framework_once_it_is_heard(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER}, playback_delay_ms=300)
    reply_id = await _being_said(harness)
    message = await _first_message(harness.generations[0])
    texts = aiter(message.text_stream)

    harness.event("reply.progress", reply_id=reply_id, spoken_chars=len(_HEARD))
    await clock.advance(0.3)
    harness.session._on_audio(_sound(20))

    # before the reply has ended
    assert await anext(texts) == _HEARD


async def _cut_being_heard(
    harness: _Harness, clock: _Clock
) -> tuple[str, llm.MessageGeneration, list[float]]:
    """A reply the caller is hearing. Its reply_id, its message, and when the framework is told
    that the caller took the floor, counted from now."""
    reply_id = await _being_said(harness)
    message = await _first_message(harness.generations[0])
    harness.session._on_audio(_sound(600))
    start = clock.elapsed
    told: list[float] = []
    harness.session.on("input_speech_started", lambda _: told.append(clock.elapsed - start))
    return reply_id, message, told


async def test_cut_is_told_with_the_words_fish_audio_settles_on(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER})
    reply_id, message, told = await _cut_being_heard(harness, clock)
    cut = {"reply_id": reply_id, "by": "caller"}

    # the first figure comes when the cut starts, the settled one a moment later
    harness.event("reply.interrupted", heard_text="We", final=False, **cut)
    await clock.advance(0.04)
    assert told == []
    harness.event("reply.interrupted", heard_text=_HEARD, final=True, **cut)
    # the framework records the words it has when it is told: they get their lead
    await _idle()
    await clock.advance(0.02)
    assert told == [pytest.approx(0.06)]
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")

    assert "".join(await _collect(message.text_stream)) == _HEARD
    assert await _collect(message.audio_stream) != []


async def test_cut_does_not_wait_for_words_that_are_slow_to_settle(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER})
    reply_id, message, told = await _cut_being_heard(harness, clock)
    cut = {"reply_id": reply_id, "by": "caller"}

    harness.event("reply.interrupted", heard_text="We", final=False, **cut)
    # what Fish Audio sends of the reply from here on is not played
    harness.session._on_audio(_sound(100))
    await _idle()
    await clock.advance(0.06)
    await clock.advance(0.02)
    # the caller is not left listening to the agent: the first figure has to do
    assert told == [pytest.approx(0.08)]
    harness.event("reply.interrupted", heard_text=_HEARD, final=True, **cut)
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")

    assert "".join(await _collect(message.text_stream)) == "We"
    assert len(await _collect(message.audio_stream)) == 2
    # the LLM reads the receipt
    assistant = harness.session.chat_ctx.items[-1]
    assert (assistant.text_content, assistant.interrupted) == (_HEARD, True)


async def test_cut_that_is_settled_at_once_is_told_at_once(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER})
    reply_id, message, told = await _cut_being_heard(harness, clock)

    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")
    await _idle()
    await clock.advance(0.02)

    assert told == [pytest.approx(0.02)]
    assert "".join(await _collect(message.text_stream)) == _HEARD


async def test_turn_that_follows_a_cut_at_once_waits_for_the_cut_to_be_told(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER, "Stop.": "Okay."})
    told: list[str] = []
    harness.session.on("input_speech_started", lambda _: told.append("cut"))
    harness.session.on("generation_created", lambda _: told.append("reply"))
    reply_id, message, _ = await _cut_being_heard(harness, clock)
    cut = {"reply_id": reply_id, "by": "caller"}

    harness.event("reply.interrupted", heard_text="We", final=False, **cut)
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")
    harness.committed("Stop.", approved_eager_id=None, turn_id="t1")
    # the framework stops everything it knows of when it hears of the cut: the answer is
    # not among it
    assert told == ["reply"]
    await _idle()
    assert told == ["reply"]
    await clock.advance(0.02)
    await harness.written()

    assert told == ["reply", "cut", "reply"]
    assert "".join(await _collect(message.text_stream)) == _HEARD
    assert _reply_text(harness.frames()) == "Okay."


async def test_reply_asked_for_while_a_cut_is_told_fails_when_the_session_closes(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER})
    reply_id, _, _ = await _cut_being_heard(harness, clock)
    harness.event("reply.interrupted", heard_text="We", final=False, reply_id=reply_id, by="caller")

    # it waits for the cut to be told, and the session closes first
    asked = harness.session.generate_reply()
    await _idle()
    assert not asked.done()
    await harness.session.aclose()

    with pytest.raises(llm.RealtimeError):
        await asked
    assert harness.session._replies == {}


def _interrupt(reply_id: str | None = None) -> Interrupt:
    return Interrupt(response_id=reply_id)


async def _cut_and_told(harness: _Harness, clock: _Clock, reply_id: str | None = None) -> None:
    """A reply the caller cut, and the framework told of it."""
    reply_id = reply_id or await _being_said(harness)
    message = await _first_message(harness.generations[0])
    # the framework reads the reply's words as they come
    reading = asyncio.ensure_future(_collect(message.text_stream))
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")
    await clock.advance(0.03)
    assert await reading == [_HEARD]
    harness.frames()


async def test_answer_to_a_speech_start_leaves_the_cut_reply_to_fish_audio(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER})
    await _cut_and_told(harness, clock)

    # the framework answers each speech start with an interrupt
    harness.session._core_send(_interrupt())
    harness.event("turn.dropped", reason="nonuser")
    await harness.written()

    assert _reply_text(harness.frames()) == _UNHEARD


@pytest.mark.parametrize("after", [0.1, 1.1])
async def test_deliberate_interrupt_after_a_cut_stops_the_rest_for_good(
    make_harness: MakeHarness, clock: _Clock, after: float
) -> None:
    harness = make_harness({_QUESTION: _ANSWER})
    await _cut_and_told(harness, clock)

    harness.session._core_send(_interrupt())
    await clock.advance(after)
    # the application stops the agent: the same command, with no speech start before it
    harness.session._core_send(_interrupt())
    harness.event("turn.dropped", reason="nonuser")
    await harness.written()

    assert harness.frames() == []


async def test_deliberate_interrupt_that_comes_before_the_answer_counts_too(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER})
    await _cut_and_told(harness, clock)

    # two interrupts for one speech start: one of them was meant
    harness.session._core_send(_interrupt())
    harness.session._core_send(_interrupt())
    harness.event("turn.dropped", reason="nonuser")
    await harness.written()

    assert harness.frames() == []


async def _cut_is_told(clock: _Clock) -> None:
    """Passes the time a cut takes to reach the framework at most."""
    await _idle()
    await clock.advance(converse_model._CUT_SETTLE + converse_model._LAST_WORDS_LEAD + 0.001)


async def _cut_before_its_receipt(harness: _Harness, clock: _Clock) -> str:
    """A reply that was cut and told of, and that Fish Audio has not reported on yet."""
    reply_id = await _being_said(harness)
    harness.event("reply.interrupted", heard_text="We", final=False, reply_id=reply_id, by="caller")
    await _cut_is_told(clock)
    # the framework's answer to the speech start
    harness.session._core_send(_interrupt())
    harness.frames()
    return reply_id


@pytest.mark.parametrize("by", ["interrupt", "instructions", "context", "turn"])
@pytest.mark.parametrize("dropped", ["after the receipt", "before the receipt"])
async def test_receipt_of_a_reply_that_is_over_only_says_what_was_heard(
    make_harness: MakeHarness, clock: _Clock, by: str, dropped: str
) -> None:
    harness = make_harness({_QUESTION: _ANSWER, "Stop.": Hang()})
    session = harness.session
    reply_id = await _cut_before_its_receipt(harness, clock)

    if by == "interrupt":
        session._core_send(_interrupt())
    elif by == "instructions":
        await session.update_instructions("You are billing.")
        await session.update_tools([])
    elif by == "context":
        await session.update_chat_ctx(llm.ChatContext.empty())
    else:
        harness.committed("Stop.", approved_eager_id=None, turn_id="t1")
    told = len(harness.generations)
    if dropped == "before the receipt":
        harness.event("turn.dropped", reason="nonuser")
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")
    harness.event("turn.dropped", reason="nonuser")
    await _idle()

    assert harness.frames() == []
    assert len(harness.generations) == told
    # the words it was heard to say are in the conversation it was said in, and in no other
    assert (_HEARD in _words(session.chat_ctx)) == (by != "context")


async def test_drop_that_comes_before_the_receipt_picks_nothing_up_later(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER})
    reply_id = await _cut_before_its_receipt(harness, clock)

    harness.event("turn.dropped", reason="nonuser")
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")
    # a sound moments later has nothing to do with that reply
    harness.event("turn.dropped", reason="nonuser")
    await _idle()

    assert harness.frames() == []
    assert len(harness.generations) == 1


async def test_call_written_after_the_agent_changed_does_not_run(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    writing = Hang()
    harness = make_harness({_QUESTION: [_ANSWER, writing, _call("lookup")]})
    session = harness.session
    await session.update_tools([lookup])
    harness.committed(approved_eager_id=None)
    await harness.sent(_reply_text, "the reply starts")
    reply_id = harness.frames()[0]["reply_id"]
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    harness.event("reply.interrupted", heard_text="We", final=False, reply_id=reply_id, by="caller")
    await _cut_is_told(clock)

    await session.update_instructions("You are billing.")
    await session.update_tools([])
    writing.release()
    await harness.written()
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")
    harness.event("turn.dropped", reason="nonuser")
    await _idle()

    assert len(harness.generations) == 1
    assert "function_call" not in [item.type for item in session.chat_ctx.items]


async def test_reply_that_stops_early_while_the_agent_changes_is_not_gone_on_with(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({_QUESTION: _ANSWER})
    reply_id = await _being_said(harness)

    await harness.session.update_instructions("You are billing.")
    harness.done(reply_id, _HEARD, _UNHEARD, status="partial")
    await harness.session.update_tools([])
    await harness.written()

    assert harness.frames() == []
    assert _words(harness.session.chat_ctx) == [_QUESTION, _HEARD]


async def test_answer_that_names_a_reply_stops_it_and_leaves_the_cut_reply(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER})
    reply_id = await _being_said(harness)
    queued = await harness.session.say("One more thing.")
    await harness.written()
    await _cut_and_told(harness, clock, reply_id)

    # the framework knew of a reply in progress when it heard the speech start: it names it
    harness.session._core_send(_interrupt(queued.response_id))
    harness.event("turn.dropped", reason="nonuser")
    await harness.written()

    frames = harness.frames()
    assert _of(frames, "reply.cancel") == [{"type": "reply.cancel", "reply_id": queued.response_id}]
    assert _reply_text(frames) == _UNHEARD


async def test_reply_cut_by_noise_is_picked_up_again(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: _ANSWER})

    harness.eager()
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    await harness.cut(reply_id)

    # the sound that stopped the reply was not a turn
    harness.event("turn.dropped", reason="nonuser")
    await harness.written()

    frames = harness.frames()
    assert _reply_text(frames) == _UNHEARD
    assert frames[0]["reply_id"] != reply_id
    assert len(harness.generations) == 2


async def test_second_cut_stops_the_first_reply_being_written(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: ["We open", Hang(), " at nine."]})

    harness.committed(approved_eager_id=None)
    await harness.sent(_reply_text, "the reply starts")
    first_id = harness.frames()[0]["reply_id"]
    first = harness.session._replies[first_id]
    await harness.cut(first_id, "We open", " at nine.")
    assert first.llm_task is not None
    assert not first.llm_task.done()

    harness.session.say("One more thing.")
    await harness.sent(_ends, "the second reply is written")
    second_id = harness.frames()[0]["reply_id"]
    await harness.cut(second_id, "One more", " thing.")
    await harness.written()

    # only the newest cut can be picked up again
    assert first.llm_task.cancelled()
    assert harness.session._cut is not None
    assert harness.session._cut.reply.id == second_id


async def test_reply_cut_by_a_real_turn_is_not_picked_up_again(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: _ANSWER, "Stop.": "Sure."})

    harness.eager()
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    await harness.cut(reply_id)

    harness.committed("Stop.", approved_eager_id=None, turn_id="t1")
    await harness.written()

    assert _reply_text(harness.frames()) == "Sure."


async def test_real_turn_stops_a_reply_that_was_picked_up_again(make_harness: MakeHarness) -> None:
    # still writing when the caller cuts it
    harness = make_harness({_QUESTION: [_ANSWER, Hang()], "Stop.": "Sure."})

    harness.eager()
    await harness.sent(_reply_text, "the reply starts")
    reply_id = harness.frames()[0]["reply_id"]
    first = harness.session._replies[reply_id]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    await harness.cut(reply_id)
    harness.event("turn.dropped", reason="nonuser")
    await harness.sent(_reply_text, "the reply is picked up again")
    resumed_id = harness.frames()[0]["reply_id"]

    # before the old reply finished writing, the caller takes a real turn
    harness.committed("Stop.", approved_eager_id=None, turn_id="t1")
    await harness.written()

    frames = harness.frames()
    assert frames[0] == {"type": "reply.cancel", "reply_id": resumed_id}
    assert _reply_text(frames) == "Sure."
    assert first.llm_task is not None
    assert first.llm_task.cancelled()


async def test_cut_reply_is_picked_up_before_the_llm_finishes_writing(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness()
    more_text: asyncio.Queue[str | None] = asyncio.Queue()

    async def _writer() -> AsyncIterator[str]:
        yield _ANSWER
        while True:
            text = await more_text.get()
            if text is None:
                return
            yield text

    harness.session.say(_writer())
    await harness.sent(_reply_text, "the reply starts")
    reply_id = harness.frames()[0]["reply_id"]
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    await harness.cut(reply_id)

    # the sound was not a turn: the unheard text is said without waiting for the writer
    harness.event("turn.dropped", reason="nonuser")
    await harness.sent(_reply_text, "the unheard text is said")
    frames = harness.frames()
    resumed_id = frames[0]["reply_id"]
    assert resumed_id != reply_id
    assert _reply_text(frames) == _UNHEARD
    assert "last" not in frames[-1]

    # what is written after that follows under the same reply
    more_text.put_nowait(" We close at five.")
    await harness.sent(_reply_text, "the rest is said")
    frames = harness.frames()
    assert _reply_text(frames) == " We close at five."
    assert frames[0]["reply_id"] == resumed_id

    more_text.put_nowait(None)
    await harness.written()
    frames = harness.frames()
    assert frames == [{"type": "reply.text", "reply_id": resumed_id, "text": "", "last": True}]


async def test_new_turn_cancels_a_reply_not_yet_spoken(make_harness: MakeHarness) -> None:
    slow = Hang()
    harness = make_harness({_QUESTION: [slow, _ANSWER], "And on Sunday?": "Ten on Sunday."})

    harness.committed(approved_eager_id=None)
    await until(slow.started.is_set, "the first answer is being written")
    # the caller adds to the question before the first answer is written
    harness.committed("And on Sunday?", approved_eager_id=None, turn_id="t1")
    await harness.written()

    assert _reply_text(harness.frames()) == "Ten on Sunday."


async def test_dropped_turn_cancels_its_held_reply(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: _ANSWER})

    harness.eager()
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]

    harness.event("turn.dropped", reason="nonuser")
    await harness.written()

    assert harness.frames() == [{"type": "reply.cancel", "reply_id": reply_id}]


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------


def _call(name: str, arguments: str = "{}") -> llm.FunctionToolCall:
    return llm.FunctionToolCall(name=name, arguments=arguments, call_id="c1")


async def test_tool_call_written_after_a_cut_does_not_run(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: [_ANSWER, Hang(), _call("book")], "Stop.": "Sure."})

    harness.eager()
    await harness.sent(_reply_text, "the reply starts")
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    # the caller cuts the reply before the LLM gets to its tool call
    harness.event(
        "reply.interrupted", reply_id=reply_id, by="caller", heard_text=_HEARD, final=True
    )
    await harness.cut(reply_id)
    harness.committed("Stop.", approved_eager_id=None, turn_id="t1")
    await harness.written()

    for item in harness.session.chat_ctx.items:
        assert item.type != "function_call"


async def test_tool_call_waits_for_the_turn_to_be_committed(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: _call("add_item", '{"item": "tea"}')})

    harness.eager()
    await harness.written()
    assert harness.generations == []

    harness.committed()

    calls = await _collect(harness.generations[0].function_stream)
    assert len(calls) == 1
    assert calls[0].name == "add_item"
    assert calls[0].call_id == "c1"
    # the call is in the chat context, where the framework adds its output
    assert harness.session.chat_ctx.items[-1].type == "function_call"


async def test_tool_call_of_a_resumed_turn_never_runs(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: _call("add_item")})

    harness.eager()
    await harness.written()
    harness.event("turn.resumed", eager_id="e1")

    assert harness.generations == []
    assert harness.session.chat_ctx.items == []


async def test_words_said_before_a_tool_call_come_before_it(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: ["Let me check.", _call("weather")]})

    harness.committed(approved_eager_id=None)
    await harness.written()
    frames = harness.frames()
    reply_id = frames[0]["reply_id"]
    # the words are spoken while the tool runs
    flushes = [frame for frame in frames if frame.get("flush")]
    assert len(flushes) == 1

    await clock.advance(0.5)
    harness.event("reply.started", reply_id=reply_id, at_ms=0)
    harness.session._on_audio(_sound(100))
    harness.done(reply_id, "Let me check.")

    items = harness.session.chat_ctx.items
    assert [item.type for item in items] == ["message", "message", "function_call"]
    assert items[1].role == "assistant"
    assert items[2].group_id == items[1].id


async def test_held_reply_does_not_outlive_a_context_update(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: "Written without the tool result."})

    harness.eager()
    await harness.written()
    held_id = harness.frames()[0]["reply_id"]

    # a tool result arrives while the turn is still open
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="assistant", content="It is twelve degrees.")
    await harness.session.update_chat_ctx(chat_ctx)
    await harness.written()

    cancels = [frame for frame in harness.frames() if frame["type"] == "reply.cancel"]
    assert cancels[0]["reply_id"] == held_id

    harness.committed()
    await harness.written()

    # the turn is answered again, from the new context
    frames = harness.frames()
    assert frames[0]["reply_id"] != held_id
    assert "for" not in frames[0]
    assert len(harness.generations) == 1


async def test_generate_reply_answers_a_tool_result(make_harness: MakeHarness) -> None:
    harness = make_harness({"12 degrees": "It is twelve degrees."}, text_rules=False)

    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="Weather?")
    chat_ctx.items.append(llm.FunctionCall(call_id="c1", name="weather", arguments="{}"))
    chat_ctx.items.append(
        llm.FunctionCallOutput(call_id="c1", name="weather", output="12 degrees", is_error=False)
    )
    await harness.session.update_chat_ctx(chat_ctx)

    generation = await harness.session.generate_reply()
    await harness.written()

    assert generation.user_initiated is True
    frames = harness.frames()
    assert _reply_text(frames) == "It is twelve degrees."
    assert "for" not in frames[0]


# ---------------------------------------------------------------------------
# speech the user did not address to the agent
# ---------------------------------------------------------------------------


async def test_aside_is_not_answered(make_harness: MakeHarness, clock: _Clock) -> None:
    harness = make_harness({_QUESTION: _ANSWER, "Is it far?": "Not far."})

    harness.eager()
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)

    # the agent's own voice coming back through a speakerphone is heard like this
    harness.committed("Is it far?", approved_eager_id=None, turn_id="t1", kind="aside")
    harness.done(reply_id, _ANSWER)
    await clock.advance(5)
    await harness.written()

    assert harness.frames() == []
    assert len(harness.generations) == 1


async def test_aside_over_a_reply_is_answered_after_it_when_asked_for(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER, "Is it far?": "Not far."}, answer_asides=True)

    harness.eager()
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    harness.session._on_audio(_sound(40))

    harness.committed("Is it far?", approved_eager_id=None, turn_id="t1", kind="aside")
    await clock.advance(0.05)
    # an aside stops nothing and is not answered while the reply is being said
    assert harness.frames() == []

    harness.done(reply_id, _ANSWER)
    await clock.advance(0.5)
    await harness.written()

    assert _reply_text(harness.frames()) == "Not far."
    assert harness.transcripts[-1].transcript == "Is it far?"


async def test_backchannel_over_a_reply_is_ignored(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER}, answer_asides=True)

    harness.eager()
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)

    harness.event("turn.backchannel", text="Mm-hmm.", at_ms=2000)
    harness.committed("Mm-hmm.", approved_eager_id=None, turn_id="t1", kind="aside")
    harness.done(reply_id, _ANSWER)
    await clock.advance(0.5)
    await harness.written()

    assert harness.frames() == []
    assert len(harness.generations) == 1


# ---------------------------------------------------------------------------
# audio
# ---------------------------------------------------------------------------


async def test_reply_audio_ends_with_its_speech(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: _ANSWER})

    harness.eager()
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    message = await _first_message(harness.generations[0])

    harness.session._on_audio(_silence(40))
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    harness.session._on_audio(_sound(40))
    harness.session._on_audio(_silence(40))
    harness.session._on_audio(_sound(40))
    for _ in range(10):
        harness.session._on_audio(_silence(100))
    harness.done(reply_id, _ANSWER)

    frames: list[rtc.AudioFrame] = await _collect(message.audio_stream)
    durations = [round(frame.duration * 1000) for frame in frames]
    # a cushion of silence, the speech with its pause, then only a little of the silence
    # after it: the rest would keep the playout busy for nothing
    assert durations == [200, 40, 40, 40, 100, 100, 100]


async def test_voice_sound_before_a_reply_is_not_played_after_it(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({"Greet.": [Hang(), "Hi."]})

    # the reply is asked for but not written yet when the voice makes a sound of its own
    await harness.session.generate_reply(instructions="Greet.")
    harness.session._on_audio(_sound(40))

    # generations play one after another: the sound would be heard after the greeting
    assert len(harness.generations) == 1


async def test_voice_sound_between_replies_is_played(make_harness: MakeHarness) -> None:
    harness = make_harness()

    harness.session._on_audio(_silence(100))
    assert harness.generations == []

    harness.session._on_audio(_sound(40))
    assert len(harness.generations) == 1
    message = await _first_message(harness.generations[0])
    assert await message.modalities == ["audio"]

    for _ in range(10):
        harness.session._on_audio(_silence(40))

    frames = await _collect(message.audio_stream)
    assert frames
    assert await _collect(message.text_stream) == []


async def test_voice_sound_after_a_turn_is_committed_is_not_played(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({_QUESTION: [Hang(), _ANSWER]})

    harness.session._on_audio(_sound(40))
    harness.committed(approved_eager_id=None)
    # the answer is on its way and plays next: the rest of the sound would come out after it
    harness.session._on_audio(_sound(40))

    message = await _first_message(harness.generations[0])
    frames: list[rtc.AudioFrame] = await _collect(message.audio_stream)
    assert [round(frame.duration * 1000) for frame in frames] == [200, 40]
    assert len(harness.generations) == 2


async def test_speech_that_starts_over_the_voice_sound_does_not_cut_it(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({_QUESTION: _ANSWER})
    told: list[str] = []
    harness.session.on("input_speech_started", lambda _: told.append("started"))

    harness.session._on_audio(_sound(40))
    # the framework would stop the sound at a speech start: it hears of this one at the commit
    harness.event("turn.speech_started", turn_id="t0")
    assert told == []
    harness.committed(approved_eager_id=None)
    assert told == ["started"]


async def test_voice_sound_the_framework_stopped_does_not_go_on(make_harness: MakeHarness) -> None:
    harness = make_harness()

    harness.session._on_audio(_sound(40))
    harness.session._core_send(_interrupt(str(harness.generations[0].response_id)))
    harness.session._on_audio(_sound(40))

    assert len(harness.generations) == 1


async def test_interrupt_cancels_the_reply_and_drops_its_audio(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: _ANSWER})

    harness.eager()
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)

    harness.session.interrupt()
    await harness.written()
    assert harness.frames() == [{"type": "reply.cancel", "reply_id": reply_id}]

    # what is left of the reply's sound does not come back as a new generation
    harness.session._on_audio(_sound(40))
    assert len(harness.generations) == 1

    harness.done(reply_id, "We open", " at nine.", status="interrupted", by="client")
    assert harness.session.chat_ctx.items[-1].text_content == "We open"


async def test_reply_is_cancelled_once_however_often_it_is_stopped(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({_QUESTION: _ANSWER, "Stop.": "Okay."})
    reply_id = await _being_said(harness)

    harness.session.interrupt()
    harness.session.interrupt()
    harness.committed("Stop.", approved_eager_id=None, turn_id="t1")
    await harness.written()

    cancels = [frame for frame in harness.frames() if frame["type"] == "reply.cancel"]
    assert [frame["reply_id"] for frame in cancels] == [reply_id]


class _Player:
    """Plays the generations one after another in real time, as the framework's output does."""

    def __init__(self, harness: _Harness, *, start_delay: float = 0.0) -> None:
        self._clock = harness.clock
        self._start_delay = start_delay
        self._ends_at = 0.0
        self._cleared = asyncio.Event()
        # when each stretch of sound starts and ends, in ms since the player was made
        self.heard: list[list[int]] = []
        self._epoch = self._clock.ticks()
        self._generations: utils.aio.Chan[llm.GenerationCreatedEvent] = utils.aio.Chan()
        harness.session.on("generation_created", self._generations.send_nowait)
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        async for generation in self._generations:
            async for message in generation.message_stream:
                self._cleared.clear()
                capture = asyncio.create_task(self._capture(message.audio_stream))
                cleared = asyncio.create_task(self._cleared.wait())
                try:
                    await asyncio.wait([capture, cleared], return_when=asyncio.FIRST_COMPLETED)
                finally:
                    await utils.aio.cancel_and_wait(capture, cleared)

    async def _capture(self, audio_stream: Any) -> None:
        await self._clock.wait(self._start_delay)
        async for frame in audio_stream:
            starts_at = max(self._now(), self._ends_at)
            self._ends_at = starts_at + frame.duration
            if any(bytes(frame.data)):
                start, end = round(starts_at * 1000), round(self._ends_at * 1000)
                if self.heard and start - self.heard[-1][1] <= 1:
                    self.heard[-1][1] = end
                else:
                    self.heard.append([start, end])
        await self._clock.wait(self._ends_at - self._now())

    def _now(self) -> float:
        return self._clock.ticks() - self._epoch

    def clear(self) -> None:
        """Stop the generation being played and throw away what is left of it."""
        now = round(self._now() * 1000)
        self.heard = [[start, min(end, now)] for start, end in self.heard if start < now]
        self._ends_at = self._now()
        self._cleared.set()

    async def aclose(self) -> None:
        await utils.aio.cancel_and_wait(self._task)

    def lengths(self) -> list[int]:
        return [end - start for start, end in self.heard]


MakePlayer = Callable[..., _Player]


@pytest.fixture
async def make_player() -> AsyncIterator[MakePlayer]:
    players: list[_Player] = []

    def _make(harness: _Harness, **kwargs: Any) -> _Player:
        player = _Player(harness, **kwargs)
        players.append(player)
        return player

    yield _make

    for player in players:
        await player.aclose()


async def _start_reply(harness: _Harness) -> str:
    """Have a reply written, and Fish Audio about to say it."""
    harness.session.say(_ANSWER)
    await harness.sent(_ends, "the reply is written")
    reply_id: str = harness.frames()[0]["reply_id"]
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    return reply_id


async def _send_audio(harness: _Harness, *timeline: tuple[int, bytes]) -> None:
    """Hand over audio, each piece this many ms after the one before it."""
    for wait_ms, data in timeline:
        await harness.clock.advance(wait_ms / 1000)
        harness.session._on_audio(data)


@pytest.mark.parametrize("start_delay", [0.0, 0.1])
async def test_speech_that_comes_in_bursts_is_played_whole(
    make_harness: MakeHarness, make_player: MakePlayer, start_delay: float
) -> None:
    harness = make_harness()
    player = make_player(harness, start_delay=start_delay)
    reply_id = await _start_reply(harness)

    # how a recorded reply came: more than 250 ms apart, each before the last was played
    bursts = [(0, 371), (425, 418), (371, 511), (244, 46), (265, 650), (481, 139)]
    await _send_audio(harness, *[(wait_ms, _sound(ms)) for wait_ms, ms in bursts])
    harness.done(reply_id, _ANSWER)
    await harness.clock.advance(3)

    assert player.lengths() == [sum(ms for _, ms in bursts)]


async def test_output_that_starts_late_gets_no_silence_inside_speech(
    make_harness: MakeHarness, make_player: MakePlayer
) -> None:
    harness = make_harness()
    player = make_player(harness, start_delay=0.1)
    reply_id = await _start_reply(harness)

    await _send_audio(harness, (0, _sound(40)), (200, _sound(40)), (100, _sound(40)))
    harness.done(reply_id, _ANSWER)
    await harness.clock.advance(3)

    assert player.lengths() == [120]


async def test_speech_that_runs_dry_is_not_held_back_further(
    make_harness: MakeHarness, make_player: MakePlayer
) -> None:
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)

    # 300 ms after all of the first was played
    await _send_audio(harness, (0, _sound(100)), (600, _sound(100)))
    harness.done(reply_id, _ANSWER)
    await harness.clock.advance(3)

    assert player.heard == [[200, 300], [600, 700]]


async def test_reply_close_behind_another_has_a_cushion_of_its_own(
    make_harness: MakeHarness, make_player: MakePlayer
) -> None:
    harness = make_harness()
    player = make_player(harness)
    first_id = await _start_reply(harness)
    await _send_audio(harness, (0, _sound(1000)))
    harness.done(first_id, _ANSWER)
    await _send_audio(harness, (1000, _silence(100)))

    second_id = await _start_reply(harness)
    await _send_audio(harness, (190, _sound(50)), (120, _sound(50)))
    harness.done(second_id, _ANSWER)
    await harness.clock.advance(3)

    assert player.lengths() == [1000, 100]


async def test_reply_after_discarded_speech_has_a_cushion(
    make_harness: MakeHarness, make_player: MakePlayer
) -> None:
    harness = make_harness()
    player = make_player(harness)
    first_id = await _start_reply(harness)
    await _send_audio(harness, (0, _sound(1000)), (100, _silence(100)))
    harness.done(first_id, _ANSWER)
    await harness.clock.advance(0.2)
    # the framework stops a speech that is written out without telling the session
    player.clear()

    second_id = await _start_reply(harness)
    await _send_audio(harness, (150, _sound(50)), (120, _sound(50)))
    harness.done(second_id, _ANSWER)
    await harness.clock.advance(3)

    assert player.lengths() == [100, 100]


async def test_reply_after_an_interrupted_voice_sound_has_a_cushion(
    make_harness: MakeHarness, make_player: MakePlayer
) -> None:
    harness = make_harness()
    player = make_player(harness)
    await _send_audio(harness, (0, _sound(100)), (100, _sound(100)))
    harness.session.interrupt()
    player.clear()
    # the voice goes on with a sound nobody hears any more
    await _send_audio(harness, (50, _sound(400)), (100, _silence(100)))
    heard_before = len(player.heard)

    reply_id = await _start_reply(harness)
    await _send_audio(harness, (50, _sound(50)), (120, _sound(50)))
    harness.done(reply_id, _ANSWER)
    await harness.clock.advance(3)

    assert player.lengths()[heard_before:] == [100]


@pytest.mark.parametrize("wait_ms", [20, 300])
async def test_reply_that_takes_over_a_sound_does_not_break_it(
    make_harness: MakeHarness, make_player: MakePlayer, wait_ms: int
) -> None:
    harness = make_harness()
    player = make_player(harness)

    # the voice says "Okay", and the reply goes on from it without a pause
    await _send_audio(harness, (0, _sound(400)))
    reply_id = await _start_reply(harness)
    await _send_audio(harness, (wait_ms, _sound(400)))
    harness.done(reply_id, _ANSWER)
    await harness.clock.advance(3)

    assert len(harness.generations) == 2
    assert player.lengths() == [800]


async def test_reply_that_takes_over_a_partly_dropped_sound_does_not_break_it(
    make_harness: MakeHarness, make_player: MakePlayer
) -> None:
    writing = Hang()
    harness = make_harness({"Greet.": [writing, "Hi."]})
    player = make_player(harness)

    # the voice is in the middle of a sound when a reply is asked for; what comes before the
    # reply has text is dropped, and the rest of the sound belongs to the reply
    await _send_audio(harness, (0, _sound(200)))
    harness.session.generate_reply(instructions="Greet.")
    await _send_audio(harness, (50, _sound(46)))
    await harness.clock.advance(0.05)
    writing.release()
    await harness.sent(_ends, "the reply is written")
    await _send_audio(harness, (100, _sound(100)))
    harness.done(harness.frames()[0]["reply_id"], "Hi.")
    await harness.clock.advance(3)

    assert player.heard == [[200, 500]]


async def test_reply_to_a_tool_result_adds_no_silence_inside_a_sound(
    make_harness: MakeHarness, make_player: MakePlayer
) -> None:
    harness = make_harness(
        {_QUESTION: ["Let me check.", _call("weather")], "12 degrees": "It is twelve degrees."}
    )
    player = make_player(harness)

    harness.committed(approved_eager_id=None)
    await harness.written()
    first_id = harness.frames()[0]["reply_id"]
    harness.event("reply.started", reply_id=first_id, at_ms=1000)
    await _send_audio(harness, (0, _sound(100)), (240, _sound(100)))
    harness.done(first_id, "Let me check.")

    # all of it is played; the framework then interrupts the session, though nothing is thrown
    # away, and asks for the reply to the tool result: the sound goes on without a silence
    await harness.clock.advance(0.175)
    harness.session.interrupt()
    chat_ctx = harness.session.chat_ctx
    chat_ctx.items.append(
        llm.FunctionCallOutput(call_id="c1", name="weather", output="12 degrees", is_error=False)
    )
    await harness.session.update_chat_ctx(chat_ctx)
    harness.session.generate_reply()
    await harness.sent(_ends, "the reply to the tool result is written")
    second_id = harness.frames()[0]["reply_id"]
    harness.event("reply.started", reply_id=second_id, at_ms=1415)
    await _send_audio(harness, (5, _sound(100)))
    harness.done(second_id, "It is twelve degrees.")
    await harness.clock.advance(1)

    assert player.heard == [[200, 400], [420, 520]]


async def test_sound_on_a_new_connection_has_a_cushion(
    make_harness: MakeHarness, make_player: MakePlayer
) -> None:
    harness = make_harness()
    session = harness.session
    player = make_player(harness)

    # the first connection is lost in the middle of a sound, the second starts with one
    session._ready.clear()
    harness.event("session.started", session_id="s1")
    await _send_audio(harness, (100, _sound(300)))
    await harness.clock.advance(0.4)
    session._emit_socket_error(APIConnectionError("the connection was lost"), recoverable=True)
    await session.connect(APIConnectOptions())
    harness.event("session.started", session_id="s2")
    await _send_audio(harness, (100, _sound(50)), (120, _sound(50)))
    await harness.clock.advance(3)

    assert player.lengths() == [300, 100]


async def test_speech_after_a_long_pause_has_a_cushion_again(
    make_harness: MakeHarness, make_player: MakePlayer
) -> None:
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)

    # the reply waits for its LLM, and only the start of the silence is played
    pause = [(100, _silence(100))] * 8
    await _send_audio(harness, (0, _sound(100)), *pause, (100, _sound(50)), (120, _sound(50)))
    harness.done(reply_id, _ANSWER)
    await harness.clock.advance(3)

    assert player.heard == [[200, 300], [1100, 1200]]


@pytest.mark.parametrize(("held_back_ms", "cushion_ms"), [(100, 100), (200, 200), (1000, 200)])
async def test_what_a_pause_held_back_is_put_back_up_to_the_cushion(
    make_harness: MakeHarness, make_player: MakePlayer, held_back_ms: int, cushion_ms: int
) -> None:
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)

    # 300 ms of the pause are played, the rest is held back; playout has run dry since
    await _send_audio(harness, (0, _sound(100)), *[(100, _silence(100))] * 3)
    await _send_audio(harness, (100, _silence(held_back_ms)), (300, _sound(100)))
    harness.done(reply_id, _ANSWER)
    await harness.clock.advance(3)

    assert player.heard == [[200, 300], [700 + cushion_ms, 800 + cushion_ms]]


@pytest.mark.parametrize("pause_ms", [400, 500, 800])
async def test_pauses_keep_their_length_and_the_cushion(
    make_harness: MakeHarness, make_player: MakePlayer, pause_ms: int
) -> None:
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)

    # Fish Audio keeps playing speed, but one frame after each pause comes 150 ms late
    timeline: list[tuple[int, bytes]] = [(0, _sound(100))]
    since_last = 100
    for _ in range(3):
        timeline += [(since_last, _silence(100))]
        timeline += [(100, _silence(100))] * (pause_ms // 100 - 1)
        timeline += [(100, _sound(100)), (250, _sound(100)), (0, _sound(100))]
        since_last = 50
    await _send_audio(harness, *timeline)
    harness.done(reply_id, _ANSWER)
    await harness.clock.advance(3)

    assert player.lengths() == [100, 300, 300, 300]
    starts = [start for start, _ in player.heard]
    first = 300 + pause_ms
    assert starts == [200, *(first + n * (300 + pause_ms) for n in range(3))]


async def test_reply_without_a_cushion_gets_it_at_its_first_long_pause(
    make_harness: MakeHarness, make_player: MakePlayer
) -> None:
    harness = make_harness()
    player = make_player(harness)
    # nobody hears this sound, and the reply goes on from it, so nothing is put in front
    await _send_audio(harness, (0, _sound(100)))
    await harness.clock.advance(0.1)
    harness.session.interrupt()
    player.clear()
    player.heard.clear()
    reply_id = await _start_reply(harness)

    pause = [(100, _silence(100))] * 5
    timeline = [(100, _sound(100)), *pause, (100, _sound(100)), *pause, (100, _sound(100))]
    await _send_audio(harness, *timeline)
    harness.done(reply_id, _ANSWER)
    await harness.clock.advance(3)

    # the first pause is 200 ms longer, the next one is not
    assert player.heard == [[200, 300], [1000, 1100], [1600, 1700]]


async def test_pauses_that_arrive_at_once_are_not_made_longer(
    make_harness: MakeHarness, make_player: MakePlayer
) -> None:
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)

    # Fish Audio catches up: three pauses of 600 ms, all within 0.5 seconds
    timeline: list[tuple[int, bytes]] = [(0, _sound(100))]
    for _ in range(3):
        timeline += [(20, _silence(100))] * 6 + [(20, _sound(100))]
    await _send_audio(harness, *timeline)
    harness.done(reply_id, _ANSWER)
    await harness.clock.advance(3)

    assert player.heard == [[200 + 600 * n, 300 + 600 * n] for n in range(4)]


@pytest.mark.parametrize("silence", ["none", "in the same message", "in its own message"])
async def test_only_a_silent_message_earns_the_next_reply_a_cushion(
    make_harness: MakeHarness, make_player: MakePlayer, silence: str
) -> None:
    harness = make_harness()
    player = make_player(harness)
    first_id = await _start_reply(harness)
    await _send_audio(harness, (0, _sound(1000)))
    harness.done(first_id, _ANSWER)

    second_id = await _start_reply(harness)
    if silence == "in its own message":
        await _send_audio(harness, (0, _silence(10)))
    lead_in = _silence(10) if silence == "in the same message" else b""
    await _send_audio(harness, (20, lead_in + _sound(50)))
    harness.done(second_id, _ANSWER)
    await harness.clock.advance(3)

    # the plugin doesn't know that a second of speech is still to be played
    assert player.lengths() == (
        [1000, 50] if silence == "in its own message" else [1050 + len(lead_in) // 48]
    )


async def test_empty_audio_does_not_end_a_sound(
    make_harness: MakeHarness, make_player: MakePlayer
) -> None:
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)
    await _send_audio(harness, (0, _sound(100)))
    harness.done(reply_id, _ANSWER)

    reply_id = await _start_reply(harness)
    await _send_audio(harness, (0, b""), (0, _sound(100)))
    harness.done(reply_id, _ANSWER)
    await harness.clock.advance(3)

    assert player.heard == [[200, 400]]


async def test_short_pause_is_not_made_longer(
    make_harness: MakeHarness, make_player: MakePlayer
) -> None:
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)

    pause = [(100, _silence(100))] * 2
    await _send_audio(harness, (0, _sound(100)), *pause, (100, _sound(100)))
    harness.done(reply_id, _ANSWER)
    await harness.clock.advance(3)

    assert player.heard == [[200, 300], [500, 600]]


async def test_pauses_that_are_played_do_not_add_up_to_a_delay(
    make_harness: MakeHarness, make_player: MakePlayer
) -> None:
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)

    # all of each pause is forwarded, so playout never gets ahead of Fish Audio
    timeline: list[tuple[int, bytes]] = [(0, _sound(100))]
    for _ in range(5):
        timeline += [(100, _silence(186)), (186, _silence(186)), (186, _sound(100))]
    await _send_audio(harness, *timeline)
    harness.done(reply_id, _ANSWER)
    await harness.clock.advance(3)

    assert player.heard == [[200 + 472 * n, 300 + 472 * n] for n in range(6)]


@pytest.mark.parametrize("by", ["new turn", "caller", "application"])
async def test_known_limit_cut_right_after_a_long_pause_takes_the_last_sound(
    make_harness: MakeHarness, make_player: MakePlayer, by: str
) -> None:
    harness = make_harness({"Stop.": "Okay."})
    player = make_player(harness)
    stopped: list[int] = []

    def _stop(_: object) -> None:
        stopped.append(round(harness.clock.elapsed * 1000))
        player.clear()

    harness.session.on("input_speech_started", _stop)
    reply_id = await _start_reply(harness)

    # without the silence put back, the last sound was over at 700 ms
    pause = [(100, _silence(100))] * 5
    await _send_audio(harness, (0, _sound(100)), *pause, (100, _sound(100)))
    await harness.clock.advance(0.15)
    assert player.heard == [[200, 300], [800, 900]]

    if by == "new turn":
        harness.done(reply_id, _ANSWER)
        harness.committed("Stop.", approved_eager_id=None, turn_id="t1")
        await harness.written()
        assert stopped == [750]
        assert _reply_text(harness.frames()) == "Okay."
    elif by == "caller":
        # Fish Audio counts on its own delay, and by that the caller has heard all of it
        await harness.cut(reply_id, heard=_ANSWER, unheard="")
        assert stopped == [770]
    else:
        # the framework clears its output when it interrupts
        harness.session.interrupt()
        player.clear()
        await harness.written()
        assert harness.frames() == [{"type": "reply.cancel", "reply_id": reply_id}]
        harness.done(reply_id, _ANSWER)
    await harness.clock.advance(3)

    assert player.heard == [[200, 300]]
    # the next request to the LLM has every word all the same
    assert _ANSWER in _words(harness.session.chat_ctx)


# ---------------------------------------------------------------------------
# the caller's audio
# ---------------------------------------------------------------------------


def _caller_audio(duration_ms: int, sample: int) -> rtc.AudioFrame:
    samples = SAMPLE_RATE * duration_ms // 1000
    data = sample.to_bytes(2, "little", signed=True) * samples
    return rtc.AudioFrame(
        data=data, sample_rate=SAMPLE_RATE, num_channels=1, samples_per_channel=samples
    )


async def test_caller_audio_is_never_held_for_long(make_harness: MakeHarness) -> None:
    harness = make_harness()
    harness.session._ready.clear()

    for _ in range(20):
        harness.session.push_audio(_caller_audio(100, 0))

    # old caller audio is dropped: Fish Audio would hear the caller that much late
    buffered_ms = len(harness.session._input_buf) / 2 / SAMPLE_RATE * 1000
    assert buffered_ms == 300

    harness.event("session.started", session_id="s1", limits={}, text_rules={})
    assert len(harness.session._input_buf) == 0


async def test_reply_fish_audio_could_not_speak_stops_its_writer(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({_QUESTION: ["We open", Hang(), " at nine."]})
    harness.committed(approved_eager_id=None)
    await harness.sent(_reply_text, "the reply starts")
    reply_id = harness.frames()[0]["reply_id"]
    writer = harness.session._replies[reply_id].llm_task
    assert writer is not None

    harness.done(reply_id, "", status="failed", reason="synthesis")
    await harness.written()

    assert writer.cancelled()


async def test_writer_of_a_cut_reply_does_not_run_on_for_ever(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: ["We open", Hang(), " at nine."]})
    harness.committed(approved_eager_id=None)
    await harness.sent(_reply_text, "the reply starts")
    reply_id = harness.frames()[0]["reply_id"]
    writer = harness.session._replies[reply_id].llm_task
    assert writer is not None
    await harness.cut(reply_id, "We", " open")

    # Fish Audio says within a second or so what the sound was; here it never does
    await clock.advance(5)
    assert not writer.done()
    await clock.advance(2)
    await harness.written()

    assert writer.cancelled()


async def test_resumed_reply_that_stops_early_stops_its_writer(make_harness: MakeHarness) -> None:
    harness = make_harness()

    async def _writer() -> AsyncIterator[str]:
        yield _ANSWER
        await asyncio.Future()

    harness.session.say(_writer())
    await harness.sent(_reply_text, "the reply starts")
    reply_id = harness.frames()[0]["reply_id"]
    first = harness.session._replies[reply_id]
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    await harness.cut(reply_id)
    harness.event("turn.dropped", reason="nonuser")
    await harness.sent(_reply_text, "the reply is picked up again")
    resumed_id = harness.frames()[0]["reply_id"]

    # Fish Audio stops the resumed reply by itself: it is not picked up a second time
    harness.done(resumed_id, " Anything", " else?", status="partial")
    await harness.written()

    assert harness.frames() == []
    assert first.llm_task is not None
    assert first.llm_task.cancelled()


async def test_late_caller_audio_does_not_delay_the_caller_for_good(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness()
    session = harness.session
    silence = bytes(_FRAME_BYTES)

    # three frames arrive late, so three ticks send silence and the audio waits behind them
    for _ in range(3):
        assert session._take_caller_audio() == [silence]
        await clock.advance(0.02)
    session.push_audio(_caller_audio(60, 1))

    sent = 0
    for _ in range(100):
        session.push_audio(_caller_audio(20, 1))
        sent += len(session._take_caller_audio())
        await clock.advance(0.02)

    # extra frames were sent until only the cushion was left waiting
    assert sent == 102
    assert len(session._input_buf) == _FRAME_BYTES


async def test_caller_audio_in_large_frames_is_sent_without_gaps(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness()
    session = harness.session
    silence = bytes(_FRAME_BYTES)

    # a room delivers 50 ms frames: five ticks send what two frames brought
    gaps = 0
    for tick in range(500):
        if tick % 5 in (0, 3):
            session.push_audio(_caller_audio(50, 1))
        for frame in session._take_caller_audio():
            if frame == silence and tick >= 5:
                gaps += 1
        await clock.advance(0.02)

    assert gaps == 0
    assert len(session._input_buf) <= 3 * _FRAME_BYTES


class _Sent:
    """What a session sends when its ticks come on time, against what the caller said."""

    def __init__(self, make_harness: MakeHarness, clock: _Clock) -> None:
        self.said = bytearray()
        self.heard = bytearray()
        self.most_ahead_ms = 0
        self._clock = clock
        self._ticks = 0
        self._sent_frames = 0
        self.session: ConverseSession = make_harness().session

    def say(self, duration_ms: int, word: int) -> None:
        frame = _caller_audio(duration_ms, word % 32767 + 1)
        self.said += frame.data
        self.session.push_audio(frame)

    def tick(self) -> list[bytes]:
        frames = self.session._take_caller_audio()
        for data in frames:
            self._sent_frames += 1
            if data != bytes(_FRAME_BYTES):
                self.heard += data
        # at the moment of sending, before the time of this tick passes
        self.most_ahead_ms = max(self.most_ahead_ms, (self._sent_frames - self._ticks) * 20)
        self._ticks += 1
        # the clock is set by hand: every tick is exactly on time
        self._clock.elapsed = self._ticks * 0.02
        return frames


async def test_caller_audio_on_time_is_sent_one_frame_every_tick(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    sent = _Sent(make_harness, clock)
    for word in range(500):
        sent.say(20, word)
        assert sent.tick() == [_caller_audio(20, word + 1).data.tobytes()]


async def test_time_the_sent_audio_reaches_does_not_drift(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    sent = _Sent(make_harness, clock)
    started_at = sent.session._input_sent_until
    for word in range(500):
        sent.say(20, word)
        sent.tick()
    # over a long call the smallest error in each frame adds up
    assert sent.session._input_sent_until - started_at == pytest.approx(10.0, abs=1e-6)


async def test_silence_sent_for_late_audio_is_taken_back(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    silence = bytes(_FRAME_BYTES)

    sent = _Sent(make_harness, clock)
    # three frames come late: silence goes out in their place, then they do as well
    assert [sent.tick() for _ in range(3)] == [[silence]] * 3
    sent.say(60, 0)
    frames = 0
    for _ in range(100):
        sent.say(20, 0)
        frames += len(sent.tick())
    assert frames == 102

    # the next late frames need no silence: the two extra frames cover them
    last = _caller_audio(20, 1).data.tobytes()
    assert [sent.tick() for _ in range(4)] == [[last], [], [], [silence]]


# When two LiveKit rooms delivered their 50 ms frames: a digit (base 36) for the 20 ms ticks from
# one frame to the next, recorded where the plugin gets them. 15 s of a 10 minute call each, the
# part that puts as much audio ahead of the clock as the whole call does.
_ROOM_ARRIVALS = [
    # fmt: off
    "2503233313403254035014304132324340333032f0000123414125032322334032323413403"
    "344035031350340334033402323416013232423403331234230323424033340603402440241"
    "332403250323232323403341505040323440332240333350143140323234213241324132323"
    "343041423403323403323240344034034050323232603403313232323232424032323232323",
    "412232333124503124403350312440350224503240412450314231243232314304404304403"
    "323234122242322234304403505050241e00003034240421343034240423124403350314231"
    "245031245031245040323325040324503142403341234123312422341421340342314240341"
    "232245032403404404402245031424044023422404134045040342133325032403422340404",
    # fmt: on
]


@pytest.mark.parametrize("gaps", _ROOM_ARRIVALS, ids=["room0", "room1"])
async def test_caller_audio_of_a_real_room_is_sent_whole_and_in_time(
    make_harness: MakeHarness, clock: _Clock, gaps: str
) -> None:
    sent = _Sent(make_harness, clock)
    # again and again, so that what is ahead has time to add up
    for word, ticks in enumerate(gaps * 3):
        sent.say(50, word)
        for _ in range(int(ticks, 36)):
            sent.tick()

    # Fish Audio reads at the pace of speech: what is ahead of it for good is delay for good
    assert sent.most_ahead_ms <= 300
    # every word once and in order
    assert sent.heard + sent.session._input_buf == sent.said


@pytest.fixture
async def slow_call(make_harness: MakeHarness) -> _Harness:
    """A session whose pump runs, on a connection that can take its writes late."""
    harness = make_harness(pump=True)
    harness.session._ready.clear()
    await _idle()
    harness.event("session.started", session_id="s1")
    return harness


def _longest_wait(audio: list[tuple[float, bytes]], since: float, until: float) -> float:
    times = [since]
    for sent_at, _ in audio:
        if since < sent_at < until:
            times.append(sent_at)
    times.append(until)
    return max(after - before for before, after in itertools.pairwise(times))


async def test_caller_who_goes_quiet_after_slow_writes_gets_silence_at_once(
    slow_call: _Harness, clock: _Clock
) -> None:
    session = slow_call.session
    slow_call.slow_writes = [clock.ticks() + 1, clock.ticks() + 4]

    for word in range(1, 301):
        session.push_audio(_caller_audio(20, word))
        await clock.advance(0.02)
    quiet_at = clock.ticks()
    await clock.advance(2)

    # the words came late but whole: catching up put nothing ahead of the clock
    heard = [data for _, data in slow_call.audio if data != bytes(_FRAME_BYTES)]
    assert heard == [_caller_audio(20, word).data.tobytes() for word in range(1, 301)]
    # Fish Audio closes a session that gets no audio, so the silence has to go on
    assert _longest_wait(slow_call.audio, quiet_at - 1, quiet_at + 2) <= 0.05


async def test_caller_who_goes_quiet_after_a_busy_event_loop_gets_silence_at_once(
    slow_call: _Harness, clock: _Clock
) -> None:
    session = slow_call.session

    said_at = clock.ticks()
    for word in range(1, 351):
        session.push_audio(_caller_audio(20, word))
        said_at += 0.02
        if word % 125 == 0:
            # nothing runs for 240 ms, so what the caller says meanwhile arrives all at once
            clock.block(0.24)
        if said_at > clock.ticks():
            await clock.advance(said_at - clock.ticks())
    quiet_at = clock.ticks()
    await clock.advance(2)

    heard = [data for _, data in slow_call.audio if data != bytes(_FRAME_BYTES)]
    assert heard == [_caller_audio(20, word).data.tobytes() for word in range(1, 351)]
    assert _longest_wait(slow_call.audio, quiet_at - 1, quiet_at + 2) <= 0.05


async def _talk_with_a_fast_clock(
    call: _Harness,
    *,
    ppm: int,
    since: int,
    until: int,
    first: float = 0.0,
    busy: Sequence[tuple[float, float]] = (),
) -> tuple[float, list[tuple[float, float]]]:
    """50 ms frames from a fast clock, the first one `first` seconds into the session.

    The call is played from `since` to `until`. What the fast clock gained before that comes in
    the 8 seconds before `since` instead, at a rate the session keeps up with: all of it still
    goes through the session, and the frames after it fall between the ticks as in a whole call.

    Returns the most audio ahead of the clock at the moment a frame is sent, and when speech
    was dropped and how much. Times are in seconds from the start of the whole call.
    """
    session, clock = call.session, call.clock
    pending = list(busy)
    drops: list[tuple[float, float]] = []
    interval = 0.05 / (1 + ppm / 1e6)
    skipped = since - 8
    session_started_at = clock.ticks()
    started_at = session_started_at - skipped

    async def _wait_until(moment: float) -> None:
        if started_at + moment > clock.ticks():
            await clock.advance(started_at + moment - clock.ticks())

    # the frames of the whole call from `since` on, after as much audio as was gained by then
    played = math.ceil((since - first) / interval)
    gaining = played - skipped * 20
    arrivals = [
        skipped + first + n * (played * interval - skipped) / gaining for n in range(gaining)
    ]
    arrivals += [first + n * interval for n in range(played, math.ceil((until - first) / interval))]

    for due in arrivals:
        if pending and pending[0][0] <= due:
            at, duration = pending.pop(0)
            await _wait_until(at)
            clock.block(duration)
        await _wait_until(due)
        frame = _caller_audio(50, 1)
        kept = len(session._input_buf) + frame.data.nbytes
        session.push_audio(frame)
        if dropped := kept - len(session._input_buf):
            drops.append((clock.ticks() - started_at, dropped / (SAMPLE_RATE * 2)))
    assert not pending, "the call ended before the event loop was kept busy"
    await clock.advance(1)

    most_ahead = 0.0
    heard = 0
    for n, (sent_at, data) in enumerate(call.audio, start=1):
        most_ahead = max(most_ahead, n * 0.02 - (sent_at - session_started_at))
        if data != bytes(_FRAME_BYTES):
            heard += len(data)
    # nothing is lost anywhere else on the way: a part of a frame may still wait at the end
    said = len(arrivals) * 0.05
    lost = sum(amount for _, amount in drops)
    waiting = len(session._input_buf) / (SAMPLE_RATE * 2)
    assert heard / (SAMPLE_RATE * 2) + waiting + lost == pytest.approx(said, abs=1e-6)
    return most_ahead, drops


@pytest.mark.parametrize(
    ("ppm", "since", "until_", "drops_at"),
    [
        (200, 1795, 1800, []),
        # at 1100.0 and at 550.0 a frame arrives at the very moment of a tick. Which of the two
        # runs first is the event loop's choice: here it is the tick, so the frame still fits
        # and the 10 ms go with the frame after the next
        (500, 1079, 1101, [1080.06, 1100.1]),
        (1000, 539, 561, [540.06, 550.1, 560.04]),
    ],
)
async def test_caller_with_a_fast_clock_loses_only_what_does_not_fit(
    slow_call: _Harness, ppm: int, since: int, until_: int, drops_at: list[float]
) -> None:
    most_ahead, drops = await _talk_with_a_fast_clock(slow_call, ppm=ppm, since=since, until=until_)

    assert most_ahead <= 0.301
    # the room ahead and the input buffer take the first 540 ms gained, then the rest goes 10 ms
    # at a time: in half an hour nothing at +200 ppm, 360 ms at +500 and 1260 ms at +1000
    assert [at for at, _ in drops] == pytest.approx(drops_at, abs=0.01)
    assert all(amount == pytest.approx(0.01) for _, amount in drops)


async def test_known_limit_short_stalls_with_a_fast_clock_reach_380_ms_ahead(
    slow_call: _Harness,
) -> None:
    # each overdue tick sends its frame, on top of the extra one the first of them saw room for
    busy = [(400.055 + 2 * n, 0.1) for n in range(6)]
    most_ahead, drops = await _talk_with_a_fast_clock(
        slow_call, ppm=1000, since=399, until=412, first=0.02, busy=busy
    )

    assert most_ahead == pytest.approx(0.38, abs=0.001)
    assert drops == []


async def test_known_limit_busy_event_loop_costs_a_caller_with_a_fast_clock_30_ms(
    slow_call: _Harness,
) -> None:
    # the input buffer is nearly full when nothing runs for 240 ms, and what the caller says
    # meanwhile arrives all at once
    most_ahead, drops = await _talk_with_a_fast_clock(
        slow_call, ppm=200, since=1789, until=1792, first=0.02, busy=[(1790.005, 0.24)]
    )

    assert sum(amount for _, amount in drops) == pytest.approx(0.03, abs=1e-6)
    assert all(1790 < at < 1791 for at, _ in drops)
    assert most_ahead <= 0.301


async def test_caller_audio_does_not_pile_up_behind_a_stalled_connection(
    slow_call: _Harness, clock: _Clock
) -> None:
    slow_call.stalled = True

    # two seconds of the caller talking while nothing can be written
    await clock.advance(2)

    # 300 ms of audio at most is handed to a connection that does not take it
    assert len(slow_call.session._unsent_audio) == _MAX_UNSENT_AUDIO_FRAMES
    assert slow_call.audio == []


@pytest.mark.parametrize("ticks", range(10))
async def test_late_caller_audio_does_not_overfill_a_stalled_connection(
    slow_call: _Harness, clock: _Clock, ticks: int
) -> None:
    async def _talk(ticks: int) -> None:
        for _ in range(ticks):
            slow_call.session.push_audio(_caller_audio(20, 1))
            await clock.advance(0.02)

    # the caller is 100 ms late, so every tenth tick has an extra frame to send
    await clock.advance(0.1)
    slow_call.session.push_audio(_caller_audio(100, 1))
    await _talk(ticks)
    slow_call.stalled = True
    await _talk(30)

    # one more frame can be in the middle of being written, no longer counted as waiting
    assert (len(slow_call.session._unsent_audio) + 1) * 20 <= 300


async def test_caller_audio_goes_out_on_a_20_ms_clock(slow_call: _Harness, clock: _Clock) -> None:
    await clock.advance(1)

    sent_at = [at for at, _ in slow_call.audio]
    assert len(sent_at) >= 49
    for earlier, later in itertools.pairwise(sent_at):
        assert later - earlier == pytest.approx(0.02)


async def test_commit_audio_warns_that_it_does_nothing(
    make_harness: MakeHarness, caplog: pytest.LogCaptureFixture
) -> None:
    harness = make_harness()

    with caplog.at_level("WARNING"):
        harness.session.commit_audio()

    assert "ending it by hand has no effect" in caplog.text


# ---------------------------------------------------------------------------
# say, context, options
# ---------------------------------------------------------------------------


async def test_say_speaks_the_text_as_given(make_harness: MakeHarness) -> None:
    harness = make_harness()

    generation = await harness.session.say("Please hold.")
    await harness.written()

    assert generation.user_initiated is True
    frames = harness.frames()
    assert _reply_text(frames) == "Please hold."
    assert frames[-1]["last"] is True


async def test_say_with_a_failing_text_source_still_ends(make_harness: MakeHarness) -> None:
    harness = make_harness()
    errors: list[llm.RealtimeModelError] = []
    harness.session.on("error", errors.append)

    async def _text() -> AsyncIterator[str]:
        yield "Please "
        raise RuntimeError("the text source broke")

    await harness.session.say(_text())
    await harness.written()

    frames = harness.frames()
    assert _reply_text(frames) == "Please "
    # the reply is closed off, so Fish Audio finishes it and the generation can end
    assert frames[-1]["last"] is True
    assert len(errors) == 1
    assert errors[0].recoverable is True


async def test_reply_that_fails_to_be_written_is_reported(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: RuntimeError("the LLM broke")})
    errors: list[llm.RealtimeModelError] = []
    harness.session.on("error", errors.append)

    harness.committed(approved_eager_id=None)
    await harness.written()

    # one reply failed; the session itself still works
    assert [error.recoverable for error in errors] == [True]
    generation = await harness.session.say("Sorry, say that again?")
    assert generation.user_initiated is True


async def test_generate_reply_follows_its_instructions(make_harness: MakeHarness) -> None:
    harness = make_harness({"Greet the user.": "Hello there."})

    await harness.session.update_instructions("You are a baker.")
    await harness.session.generate_reply(instructions="Greet the user.")
    await harness.written()

    assert _reply_text(harness.frames()) == "Hello there."


async def _being_said(harness: _Harness, question: str = _QUESTION, turn_id: str = "t0") -> str:
    """A turn whose answer Fish Audio has started to speak; the answer's reply_id."""
    harness.committed(question, approved_eager_id=None, turn_id=turn_id)
    await harness.written()
    reply_id = str(harness.frames()[-1]["reply_id"])
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    return reply_id


def _words(chat_ctx: llm.ChatContext) -> list[str | None]:
    return [item.text_content for item in chat_ctx.items if item.type == "message"]


async def test_update_chat_ctx_that_adds_an_item_keeps_the_conversation(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({_QUESTION: _ANSWER})
    reply_id = await _being_said(harness)

    # the framework adds single items this way, also while a reply is being said
    chat_ctx = harness.session.chat_ctx
    chat_ctx.add_message(role="user", content="I typed this.")
    await harness.session.update_chat_ctx(chat_ctx)
    harness.done(reply_id, _ANSWER)

    assert _words(harness.session.chat_ctx) == [_QUESTION, "I typed this.", _ANSWER]


async def test_words_of_a_replaced_conversation_do_not_come_back(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({_QUESTION: [_ANSWER, Hang(), _call("book")]})
    harness.committed(approved_eager_id=None)
    await harness.sent(_reply_text, "the reply starts")
    reply_id = harness.frames()[0]["reply_id"]
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)

    await harness.session.update_chat_ctx(llm.ChatContext.empty())
    # Fish Audio reports the reply's words only now
    harness.done(reply_id, _ANSWER)

    assert harness.session.chat_ctx.items == []


async def test_cut_and_asides_of_a_replaced_conversation_are_not_said(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER}, answer_asides=True)
    reply_id = await _being_said(harness)
    harness.committed("And on Sunday?", approved_eager_id=None, turn_id="t1", kind="aside")
    await harness.cut(reply_id)

    await harness.session.update_chat_ctx(llm.ChatContext.empty())
    harness.event("turn.dropped", reason="nonuser")
    await clock.advance(5)
    await harness.written()

    assert harness.frames() == []
    assert harness.session.chat_ctx.items == []


@function_tool
async def lookup() -> str:
    """Looks an order up."""
    return "shipped"


def _billing() -> llm.ChatContext:
    fresh = llm.ChatContext.empty()
    fresh.add_message(role="assistant", content="You are through to billing.")
    return fresh


@pytest.mark.parametrize("after", ["instructions", "context"])
async def test_turn_between_the_steps_of_a_handoff_waits_for_the_new_agent(
    make_harness: MakeHarness, after: str
) -> None:
    harness = make_harness({_QUESTION: _ANSWER, "Hello?": "Billing here."}, text_rules=False)
    session = harness.session
    brain = session._llm
    assert isinstance(brain, FakeLLM)
    await session.update_instructions("You are the front desk.")
    await session.update_tools([lookup])
    reply_id = await _being_said(harness)
    harness.done(reply_id, _ANSWER)
    harness.frames()
    asked = len(brain.requests)

    # the framework hands over in three steps, each its own call, and the caller's turn ends
    # between two of them
    await session.update_instructions("You are billing.")
    if after == "instructions":
        harness.committed("Hello?", approved_eager_id=None, turn_id="t1")
    await _idle()
    await session.update_chat_ctx(_billing())
    if after == "context":
        harness.committed("Hello?", approved_eager_id=None, turn_id="t1")
    await _idle()
    await session.update_tools([])
    await harness.written()

    # every request made since the handoff began is billing's alone: its instructions, its
    # conversation, its tools
    assert [_words(request) for request in brain.requests[asked:]] == [
        ["You are billing.", "You are through to billing.", "Hello?"]
    ]
    assert brain.tools[asked:] == [[]]
    frames = harness.frames()
    assert _of(frames, "reply.cancel") == []
    assert _reply_text(frames) == "Billing here."
    assert harness.transcripts[-1].transcript == "Hello?"


@pytest.mark.parametrize("times", [1, 2])
async def test_turn_recorded_before_a_handoff_is_not_the_new_agents_to_answer(
    make_harness: MakeHarness, times: int
) -> None:
    harness = make_harness(
        {_QUESTION: ["One", Hang(), _call("lookup")], "Hello?": "Billing here."}, text_rules=False
    )
    session = harness.session
    brain = session._llm
    assert isinstance(brain, FakeLLM)
    await session.update_instructions("You are the front desk.")
    await session.update_tools([lookup])

    # the front desk has begun to answer, and Fish Audio has not begun to say it
    harness.committed(approved_eager_id=None)
    await harness.sent(_reply_text, "the front desk's answer starts")
    old_id = harness.frames()[0]["reply_id"]
    for _ in range(times):
        await session.update_instructions("You are billing.")
        await session.update_chat_ctx(_billing())
        await session.update_tools([])
        await harness.written()

    # billing's context leaves the turn out: nobody answers it any more
    assert harness.frames() == [{"type": "reply.cancel", "reply_id": old_id}]
    assert len(brain.requests) == 1
    assert await _collect(harness.generations[0].function_stream) == []

    harness.committed("Hello?", approved_eager_id=None, turn_id="t1")
    await harness.written()
    assert _words(brain.requests[-1]) == [
        "You are billing.",
        "You are through to billing.",
        "Hello?",
    ]
    assert brain.tools[-1] == []


async def test_turn_left_out_of_a_context_is_not_sent_again(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: [Hang(), _ANSWER], "Hello?": "Hi."}, text_rules=False)
    brain = harness.session._llm
    assert isinstance(brain, FakeLLM)
    harness.committed(approved_eager_id=None)
    await until(lambda: brain.requests, "the turn is being answered")

    await harness.session.update_chat_ctx(llm.ChatContext.empty())
    await _idle()
    assert len(brain.requests) == 1
    harness.committed("Hello?", approved_eager_id=None, turn_id="t1")
    await harness.written()

    assert _words(brain.requests[-1]) == ["Hello?"]


async def test_reply_the_framework_asked_for_does_not_outlive_its_conversation(
    make_harness: MakeHarness,
) -> None:
    code = "Your private code is X."
    harness = make_harness({"What is my code?": [code, Hang(), _call("lookup")], "next": "Yes?"})
    session = harness.session
    brain = session._llm
    assert isinstance(brain, FakeLLM)
    asking = llm.ChatContext.empty()
    asking.add_message(role="user", content="What is my code?")
    await session.update_chat_ctx(asking)
    asked = await session.generate_reply()
    await harness.sent(_reply_text, "the reply starts")
    reply_id = harness.frames()[0]["reply_id"]
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)

    await session.update_instructions("You are billing.")
    await session.update_chat_ctx(llm.ChatContext.empty())
    await session.update_tools([])
    # it is being said, and Fish Audio reports it only now
    harness.done(reply_id, code)
    harness.committed("next", approved_eager_id=None, turn_id="t1")
    await harness.written()

    assert _words(brain.requests[-1])[1:] == ["next"]
    assert await _collect(asked.function_stream) == []


async def test_question_an_update_removes_is_not_acted_on(make_harness: MakeHarness) -> None:
    writing = Hang()
    harness = make_harness({"Cancel my order.": ["One", writing, _call("lookup")]})
    session = harness.session
    await session.update_tools([lookup])
    kept = _billing()
    asking = kept.copy()
    asking.add_message(role="user", content="Cancel my order.")
    await session.update_chat_ctx(asking)
    asked = await session.generate_reply()
    await harness.sent(_reply_text, "the reply starts")
    reply_id = str(harness.frames()[0]["reply_id"])

    await session.update_chat_ctx(kept)
    writing.release()
    await harness.written()
    harness.done(reply_id, "One")

    assert await _collect(asked.function_stream) == []


async def test_turn_an_update_leaves_out_is_not_sent_with_the_next(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({_QUESTION: [Hang(), _ANSWER], "Hello?": "Hi."}, text_rules=False)
    brain = harness.session._llm
    assert isinstance(brain, FakeLLM)
    kept = _billing()
    await harness.session.update_chat_ctx(kept)
    harness.committed(approved_eager_id=None)
    await until(lambda: brain.requests, "the turn is being answered")

    await harness.session.update_chat_ctx(kept)
    harness.committed("Hello?", approved_eager_id=None, turn_id="t1")
    await harness.written()

    assert _words(brain.requests[-1]) == ["You are through to billing.", "Hello?"]


async def test_say_does_not_reach_a_conversation_that_replaced_its_own(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness()
    session = harness.session
    await session.update_chat_ctx(_billing())
    said = await session.say("Your private code is X.")

    # before its writer had a turn
    await session.update_chat_ctx(llm.ChatContext.empty())
    await harness.written()
    harness.done(str(said.response_id), "Your private code is X.")

    assert _words(session.chat_ctx) == []


async def test_reply_from_before_two_handoffs_mixes_no_agents(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: _ANSWER}, text_rules=False)
    session = harness.session
    brain = session._llm
    assert isinstance(brain, FakeLLM)
    await session.update_instructions("You are the front desk.")
    await session.update_tools([])
    harness.committed(approved_eager_id=None)

    # a second change starts before the writer can act on the end of the first
    await session.update_instructions("You are billing.")
    await session.update_chat_ctx(session.chat_ctx)
    await _idle()
    await session.update_tools([lookup])
    await session.update_instructions("You are support.")
    await session.update_chat_ctx(session.chat_ctx)
    await _idle()
    await session.update_tools([])
    await harness.written()

    assert [_words(request) for request in brain.requests] == [
        ["You are the front desk.", _QUESTION]
    ]
    assert brain.tools == [[]]


async def test_reply_that_waits_for_a_cut_is_written_from_the_new_conversation(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER, "Hello?": "Hi."}, text_rules=False)
    reply_id = await _being_said(harness)
    harness.event("reply.interrupted", heard_text="We", final=False, reply_id=reply_id, by="caller")
    asked = harness.session.generate_reply()

    fresh = llm.ChatContext.empty()
    fresh.add_message(role="user", content="Hello?")
    await harness.session.update_chat_ctx(fresh)
    await _cut_is_told(clock)
    await harness.written()
    assert _reply_text(harness.frames()) == "Hi."
    harness.done(str((await asked).response_id), "Hi.")

    assert _words(harness.session.chat_ctx) == ["Hello?", "Hi."]


async def test_context_replaced_before_the_llm_is_asked_is_not_sent(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness()
    harness.session._ready.clear()
    asking = llm.ChatContext.empty()
    asking.add_message(role="user", content="What is my code?")
    await harness.session.update_chat_ctx(asking)
    asked = await harness.session.generate_reply()
    await _idle()

    await harness.session.update_chat_ctx(llm.ChatContext.empty())
    harness.event("session.started", session_id="s1")
    await harness.written()

    brain = harness.session._llm
    assert isinstance(brain, FakeLLM)
    assert brain.requests == []
    assert await _ended(asked) == ""


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="ConverseSession.update_chat_ctx's docstring: what a context leaves out is gone. "
    "Reproduces: an answer the LLM has not begun to write is still said",
)
async def test_answer_to_a_removed_question_does_not_begin(make_harness: MakeHarness) -> None:
    writing = Hang()
    harness = make_harness({_QUESTION: [writing, _ANSWER]})
    await harness.session.update_chat_ctx(_billing())
    harness.committed(approved_eager_id=None)
    await writing.started.wait()
    assert harness.frames() == []

    await harness.session.update_chat_ctx(llm.ChatContext.empty())
    writing.release()
    await harness.written()

    assert _reply_text(harness.frames()) == ""


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="ConverseSession.update_chat_ctx's docstring: the context is the whole conversation. "
    "Reproduces: an item edited under its own id is not taken for a change",
)
async def test_text_edited_before_the_llm_is_asked_is_not_sent(make_harness: MakeHarness) -> None:
    harness = make_harness()
    session = harness.session
    brain = session._llm
    assert isinstance(brain, FakeLLM)
    session._ready.clear()
    asking = llm.ChatContext.empty()
    asked = asking.add_message(role="user", content="My code is X.")
    await session.update_chat_ctx(asking)
    await session.generate_reply()

    edited = llm.ChatContext.empty()
    edited.add_message(role="user", content="My code is hidden.", id=asked.id)
    await session.update_chat_ctx(edited)
    harness.event("session.started", session_id="s1")
    await harness.written()

    # no request at all is right too
    assert not any("My code is X." in _words(request) for request in brain.requests)


async def test_call_of_a_replaced_conversation_does_not_run(make_harness: MakeHarness) -> None:
    writing = Hang()
    harness = make_harness({_QUESTION: [_ANSWER, writing, _call("lookup")]})
    harness.committed(approved_eager_id=None)
    await harness.sent(_reply_text, "the reply starts")

    # the reply is still written and said to its end; nobody could be told what the call gave
    await harness.session.update_chat_ctx(llm.ChatContext.empty())
    writing.release()
    await harness.written()
    frames = harness.frames()
    assert _ends(frames)
    harness.done(frames[0]["reply_id"], _ANSWER)

    assert await _collect(harness.generations[0].function_stream) == []
    assert harness.session.chat_ctx.items == []


@pytest.mark.parametrize("steps", ["instructions", "instructions and context"])
async def test_turn_that_waited_for_a_handoff_in_vain_is_reported_and_not_answered(
    make_harness: MakeHarness, clock: _Clock, steps: str
) -> None:
    harness = make_harness({_QUESTION: _ANSWER, "Hello?": "Hi."}, text_rules=False)
    session = harness.session
    brain = session._llm
    assert isinstance(brain, FakeLLM)
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)

    # nothing says whether more follows, as it does in a handoff
    await session.update_instructions("You are a baker.")
    if steps == "instructions and context":
        await session.update_chat_ctx(_billing())
    harness.eager()
    harness.committed()
    await _idle()
    assert harness.transcripts == []
    await clock.advance(converse_model._AGENT_CHANGE_WAIT)
    await harness.written()

    # no request is made from what may be half of one agent and half of another
    assert brain.requests == []
    assert harness.frames() == []
    assert [error.recoverable for error in errors] == [True]
    # the turn is not lost: it is in the conversation, and the next answer sees it
    assert harness.transcripts[-1].transcript == _QUESTION
    harness.committed("Hello?", approved_eager_id=None, turn_id="t1")
    await harness.written()
    assert _words(brain.requests[-1])[-2:] == [_QUESTION, "Hello?"]
    assert len(errors) == 1


async def test_instructions_changed_alone_are_followed_from_the_next_turn(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    harness = make_harness({_QUESTION: _ANSWER}, text_rules=False)
    brain = harness.session._llm
    assert isinstance(brain, FakeLLM)

    await harness.session.update_instructions("You are a baker.")
    await _idle()
    await clock.advance(converse_model._AGENT_CHANGE_WAIT)
    harness.committed(approved_eager_id=None)
    await harness.written()

    assert _words(brain.requests[-1]) == ["You are a baker.", _QUESTION]
    assert _reply_text(harness.frames()) == _ANSWER


async def test_context_or_tools_changed_alone_hold_nothing(make_harness: MakeHarness) -> None:
    harness = make_harness({_QUESTION: _ANSWER, "Hello?": "Hi."}, text_rules=False)
    session = harness.session
    brain = session._llm
    assert isinstance(brain, FakeLLM)

    await session.update_chat_ctx(_billing())
    harness.committed(approved_eager_id=None)
    await harness.written()
    assert _words(brain.requests[-1]) == ["You are through to billing.", _QUESTION]

    await session.update_tools([lookup])
    harness.committed("Hello?", approved_eager_id=None, turn_id="t1")
    await harness.written()
    assert brain.tools[-1] == [lookup]


async def test_events_held_by_a_handoff_are_read_in_the_order_they_came(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({_QUESTION: _ANSWER, "Hello?": "Billing here."}, text_rules=False)
    session = harness.session
    heard: list[str] = []
    session.on("input_speech_started", lambda _: heard.append("started"))
    session.on("input_speech_stopped", lambda _: heard.append("stopped"))
    session.on(
        "input_audio_transcription_completed",
        lambda ev: heard.append(ev.transcript if ev.is_final else "..."),
    )

    await session.update_instructions("You are billing.")
    harness.event("turn.speech_started", turn_id="t0")
    harness.event("turn.interim", turn_id="t0", text="Hel")
    harness.event("turn.speech_ended", turn_id="t0")
    harness.eager("Hello?")
    harness.committed("Hello?")
    assert heard == []

    await session.update_tools([])
    await harness.written()
    assert heard == ["started", "...", "stopped", "Hello?"]
    assert _reply_text(harness.frames()) == "Billing here."


async def test_update_chat_ctx_that_replaces_the_conversation_keeps_nothing(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({_QUESTION: _ANSWER, "Transfer me.": "One moment."})

    harness.eager()
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.done(reply_id, _ANSWER)
    await harness.session.update_chat_ctx(harness.session.chat_ctx)

    transfer_id = await _being_said(harness, "Transfer me.", turn_id="t1")
    harness.done(transfer_id, "One moment.")

    # a handoff moments later: the next agent starts from its own context
    fresh = llm.ChatContext.empty()
    fresh.add_message(role="assistant", content="You are through to billing.")
    await harness.session.update_chat_ctx(fresh)

    items = harness.session.chat_ctx.items
    assert len(items) == 1
    assert items[0].text_content == "You are through to billing."


async def test_update_chat_ctx_can_drop_old_turns(make_harness: MakeHarness, clock: _Clock) -> None:
    harness = make_harness({_QUESTION: _ANSWER})

    harness.eager()
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.done(reply_id, _ANSWER)
    await clock.advance(10)

    # the turn is no longer new, so a summary that leaves it out replaces it
    summary = llm.ChatContext.empty()
    summary.add_message(role="assistant", content="They asked about opening hours.")
    await harness.session.update_chat_ctx(summary)

    items = harness.session.chat_ctx.items
    assert len(items) == 1
    assert items[0].text_content == "They asked about opening hours."


async def test_update_chat_ctx_keeps_system_messages(make_harness: MakeHarness) -> None:
    harness = make_harness()

    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="Hello.")
    chat_ctx.add_message(role="system", content="The caller is a returning customer.")
    await harness.session.update_chat_ctx(chat_ctx)

    assert [item.role for item in harness.session.chat_ctx.items] == ["user", "system"]


async def test_session_start_frame(make_harness: MakeHarness) -> None:
    harness = make_harness(voice="voice-id", own_speech="quiet", eager_turns=False)

    frame = harness.session._session_start_frame()

    assert frame["type"] == "session.start"
    assert frame["voice"] == {"reference_id": "voice-id"}
    assert frame["audio"]["sample_rate"] == SAMPLE_RATE
    assert frame["turns"]["eager"] is False
    assert frame["turns"]["speech_started"] is True
    assert frame["own_speech"] == "quiet"
    assert "backchannel" not in frame


async def test_session_start_frame_carries_backchannel_strength(make_harness: MakeHarness) -> None:
    harness = make_harness(backchannel_strength=2)

    frame = harness.session._session_start_frame()

    assert frame["backchannel"] == {"strength": 2}


async def test_session_start_frame_carries_language(make_harness: MakeHarness) -> None:
    harness = make_harness(language="de")

    frame = harness.session._session_start_frame()

    assert frame["language"] == "de"


async def test_session_start_frame_leaves_language_to_fish_audio(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness()

    frame = harness.session._session_start_frame()

    assert "language" not in frame


def test_backchannel_strength_out_of_range_is_rejected() -> None:
    with pytest.raises(ValueError):
        ConverseModel(llm=FakeLLM(), api_key="test", backchannel_strength=11)


def test_playback_delay_out_of_range_is_rejected() -> None:
    with pytest.raises(ValueError):
        ConverseModel(llm=FakeLLM(), api_key="test", playback_delay_ms=2001)


def test_model_is_named_after_live_3() -> None:
    model = ConverseModel(llm=FakeLLM(), api_key="test")

    assert model.model == "live-3"
    assert model.provider == "fishaudio"


def test_model_tells_the_framework_who_takes_the_turns() -> None:
    capabilities = ConverseModel(llm=FakeLLM(), api_key="test").capabilities

    # Fish Audio ends the user's turn and the session answers it by itself: the framework
    # must neither answer the turn nor cut the reply when the caller makes a sound
    assert capabilities.turn_detection is True
    assert capabilities.auto_turn_reply_generation is True
    assert capabilities.supports_overlapping_speech is True
    assert capabilities.can_disable_turn_detection is False
    assert capabilities.message_truncation is False
    assert capabilities.supports_say is True


async def test_reply_written_before_the_session_starts_is_sent_once_it_does(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness()
    harness.session._ready.clear()

    await harness.session.say("Hello.")
    await harness.written()
    assert harness.frames() == []

    harness.event("session.started", session_id="s1", limits={}, text_rules={})
    await harness.written()
    assert _reply_text(harness.frames()) == "Hello."


async def test_text_is_split_by_the_limit_of_the_session_it_is_sent_to(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness()
    harness.session._ready.clear()
    text = "Zwölf Öfen, zwölf Bäcker."

    await harness.session.say(text)
    await harness.written()
    # written before the session started, and its limit is smaller than the default
    harness.event("session.started", session_id="s1", limits={"max_text_bytes": 8})
    await harness.written()

    frames = harness.frames()
    assert _reply_text(frames) == text
    assert max(len(frame["text"].encode()) for frame in frames) <= 8
    assert [bool(frame.get("last")) for frame in frames] == [False] * (len(frames) - 1) + [True]


async def test_held_reply_in_pieces_names_its_turn_on_the_first_alone(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({_QUESTION: "Zwölf Öfen, zwölf Bäcker."})
    harness.event("session.started", session_id="s1", limits={"max_text_bytes": 8})

    harness.eager()
    await harness.written()

    frames = harness.frames()
    assert len(frames) > 2
    assert [frame.get("for") for frame in frames] == ["e1"] + [None] * (len(frames) - 1)


async def test_reply_asked_for_before_the_session_starts_follows_its_text_rules(
    make_harness: MakeHarness,
) -> None:
    harness = make_harness({"Greet the user.": "Hello."})
    harness.session._ready.clear()

    await harness.session.generate_reply(instructions="Greet the user.")
    await _idle()
    harness.event("session.started", session_id="s1", text_rules={"numbers": "spoken"})
    await harness.written()

    brain = harness.session._llm
    assert isinstance(brain, FakeLLM)
    [request] = brain.requests
    assert "Write numbers as spoken words" in str(_words(request)[0])
    assert _reply_text(harness.frames()) == "Hello."


def test_split_utf8_respects_the_byte_limit() -> None:
    pieces = _split_utf8("héllo wörld", 4)

    assert "".join(pieces) == "héllo wörld"
    for piece in pieces:
        assert len(piece.encode("utf-8")) <= 4


def test_text_rules_prompt_follows_the_session_rules() -> None:
    prompt = _text_rules_prompt({"numbers": "spoken", "ack_in_t": False, "avoid": ["colon"]})

    assert "spoken words" in prompt
    assert "acknowledgement" in prompt
    assert "colon" in prompt
    assert "semicolons" not in prompt


async def test_metrics_carry_the_llm_and_the_time_to_the_first_sound(
    make_harness: MakeHarness, clock: _Clock
) -> None:
    usage = llm.ChatChunk(id="reply", usage=TokenUsage(input_tokens=30, output_tokens=8))
    harness = make_harness({_QUESTION: [_ANSWER, usage]})
    metrics: list[Any] = []
    harness.session.on("metrics_collected", metrics.append)

    harness.committed(approved_eager_id=None)
    await harness.written()
    reply_id = harness.frames()[0]["reply_id"]
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    await clock.advance(0.5)
    harness.session._on_audio(_sound(40))
    await clock.advance(1.5)
    harness.done(reply_id, _ANSWER)

    assert len(metrics) == 1
    assert metrics[0].request_id == reply_id
    assert metrics[0].ttft == pytest.approx(0.5)
    assert metrics[0].duration == pytest.approx(2.0)
    assert metrics[0].tokens.input_tokens == 30
    assert metrics[0].tokens.output_text_tokens == 8
    assert metrics[0].tokens_per_second == pytest.approx(4.0)
    assert metrics[0].cancelled is False


# ---------------------------------------------------------------------------
# connection: the framework's socket against a local peer
# ---------------------------------------------------------------------------

_STARTED = msgpack.packb({"type": "session.started", "session_id": "s1"})
_FAST = APIConnectOptions(max_retry=2, retry_interval=0.0)


def _event(event_type: str, **fields: Any) -> bytes:
    packed: bytes = msgpack.packb({"type": event_type, **fields})
    return packed


def _received(peer: WsPeer, connection: int = -1) -> list[Wire]:
    return [
        msgpack.unpackb(m) for m in peer.connections[connection].received if isinstance(m, bytes)
    ]


def _of(frames: list[Wire], kind: str) -> list[Wire]:
    return [frame for frame in frames if frame["type"] == kind]


@pytest.fixture
async def open_converse(ws_peer: WsPeer) -> AsyncIterator[Callable[..., ConverseSession]]:
    """Opens Converse sessions on the peer; closed after."""
    sessions: list[ConverseSession] = []

    def _open(
        replies: Mapping[str, Reply] | Sequence[Reply] = (), **options: Any
    ) -> ConverseSession:
        options.setdefault("conn_options", _FAST)
        model = ConverseModel(
            llm=FakeLLM(replies), api_key="test-key", base_url=ws_peer.url, **options
        )
        sessions.append(model.session())
        return sessions[-1]

    yield _open

    for session in sessions:
        await session.aclose()


async def test_connection_opens_with_the_key_the_plugin_and_the_session(
    ws_peer: WsPeer, open_converse: Callable[..., ConverseSession]
) -> None:
    session = open_converse(voice="voice-id", language="de")

    connection = await ws_peer.connected()
    await until(lambda: _received(ws_peer), "the session is asked for")

    assert connection.request.path == "/v1/duplex/converse"
    assert connection.request.headers["Authorization"] == "Bearer test-key"
    assert connection.request.headers["User-Agent"] == f"livekit-plugins-fishaudio/{__version__}"
    start = _received(ws_peer)[0]
    assert start["type"] == "session.start"
    assert start["audio"] == {
        "encoding": "pcm_s16le",
        "sample_rate": SAMPLE_RATE,
        "noise_cancellation": True,
    }
    assert start["voice"] == {"reference_id": "voice-id"}
    assert start["language"] == "de"
    assert start["playback"] == {"delay_ms": 300}
    assert session.session_id is None

    # Fish Audio reads audio only once it started the session: nothing is sent before that
    session.push_audio(_caller_audio(20, 7))
    await ws_peer.send(_STARTED)
    await until(lambda: _of(_received(ws_peer), "audio"), "the caller's audio is sent")
    assert _received(ws_peer)[1]["type"] == "audio"
    assert session.session_id == "s1"


async def test_caller_audio_goes_out_every_20_ms_silence_included(
    ws_peer: WsPeer, open_converse: Callable[..., ConverseSession]
) -> None:
    ws_peer.hello = [_STARTED]
    session = open_converse()
    await ws_peer.connected()

    # the caller says nothing: Fish Audio still gets its frames
    await until(lambda: len(_of(_received(ws_peer), "audio")) >= 3, "silence is sent")
    for frame in _of(_received(ws_peer), "audio"):
        assert frame["data"] == bytes(_FRAME_BYTES)

    word = _caller_audio(20, 7).data.tobytes()
    session.push_audio(_caller_audio(20, 7))
    await until(
        lambda: word in [f["data"] for f in _of(_received(ws_peer), "audio")],
        "the caller's words are sent",
    )


async def test_reply_asked_for_before_the_session_starts_is_said_once_it_does(
    ws_peer: WsPeer, open_converse: Callable[..., ConverseSession]
) -> None:
    session = open_converse()
    await ws_peer.connected()

    generation = await session.say("Hello.")
    assert generation.user_initiated is True
    await ws_peer.send(_STARTED)

    await until(lambda: _ends(_of(_received(ws_peer), "reply.text")), "the reply is sent")
    assert _reply_text(_received(ws_peer)) == "Hello."


async def test_fish_audio_events_reach_the_session_and_its_listeners(
    ws_peer: WsPeer, open_converse: Callable[..., ConverseSession]
) -> None:
    ws_peer.hello = [_STARTED]
    session = open_converse({_QUESTION: _ANSWER})
    events: list[Wire] = []
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("fishaudio_server_event_received", events.append)
    session.on("generation_created", generations.append)
    await ws_peer.connected()

    await ws_peer.send(
        msgpack.packb({"type": "turn.committed", "turn_id": "t0", "text": _QUESTION}),
        # an event Fish Audio added since: skipped by the session, still shown to listeners
        msgpack.packb({"type": "turn.something_new", "turn_id": "t0"}),
        "a text frame",
    )

    await until(lambda: generations, "the turn is answered")
    await until(lambda: _ends(_of(_received(ws_peer), "reply.text")), "the reply is sent")
    assert _reply_text(_received(ws_peer)) == _ANSWER
    assert [event["type"] for event in events] == [
        "session.started",
        "turn.committed",
        "turn.something_new",
    ]


async def test_lost_connection_is_replaced_and_the_conversation_goes_on(
    ws_peer: WsPeer, open_converse: Callable[..., ConverseSession]
) -> None:
    ws_peer.hello = [_STARTED]
    session = open_converse({_QUESTION: _ANSWER})
    errors: list[llm.RealtimeModelError] = []
    reconnects: list[object] = []
    session.on("error", errors.append)
    session.on("session_reconnected", reconnects.append)
    await ws_peer.connected()
    await until(lambda: session.session_id, "the session started")
    session._chat_ctx.add_message(role="user", content="Hello.")
    greeting = await session.say(_async_text(Hang()))

    await ws_peer.send(Close(code=1011, reason="restarting"))
    await ws_peer.connected(2)

    await until(lambda: reconnects, "the new session is announced")
    assert [error.recoverable for error in errors] == [True]
    # the reply in flight died with the connection; the conversation itself is kept
    assert await _ended(greeting) == ""
    assert [item.text_content for item in session.chat_ctx.items] == ["Hello."]
    await until(lambda: _received(ws_peer, 1), "the new session is asked for")
    assert _received(ws_peer, 1)[0]["type"] == "session.start"
    again = await session.say("Still there?")
    assert again.user_initiated is True


async def test_caller_does_not_keep_speaking_across_connections(
    ws_peer: WsPeer, open_converse: Callable[..., ConverseSession]
) -> None:
    ws_peer.hello = [_STARTED]
    session = open_converse()
    told: list[str] = []
    session.on("input_speech_started", lambda _: told.append("started"))
    session.on("input_speech_stopped", lambda _: told.append("stopped"))
    await ws_peer.connected()

    await ws_peer.send(_event("turn.speech_started", turn_id="t0"))
    await until(lambda: told, "the caller speaks")
    await ws_peer.send(Close(code=1011, reason="restarting"))
    await ws_peer.connected(2)
    await until(lambda: _received(ws_peer, 1), "the new session is asked for")
    assert told == ["started", "stopped"]

    await ws_peer.send(_event("turn.speech_started", turn_id="t0"))
    await until(lambda: len(told) > 2, "the caller speaks again")
    assert told == ["started", "stopped", "started"]


async def test_warning_is_not_the_reason_of_a_later_disconnect(
    ws_peer: WsPeer, open_converse: Callable[..., ConverseSession]
) -> None:
    ws_peer.hello = [_STARTED]
    session = open_converse()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    await ws_peer.connected()

    await ws_peer.send(
        _event("error", code="text_too_long", message="A reply was too long.", recoverable=True),
        Close(code=1011, reason="restarting"),
    )
    await until(lambda: len(errors) == 2, "the connection is lost")

    warning, lost = [error.error for error in errors]
    assert isinstance(warning, APIError)
    assert isinstance(lost, APIError)
    assert "text_too_long" in str(warning.detail)
    assert "text_too_long" not in str(lost.detail)


async def test_session_that_failed_for_good_stops_its_clock(
    ws_peer: WsPeer, open_converse: Callable[..., ConverseSession]
) -> None:
    ws_peer.hello = [_STARTED]
    session = open_converse()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    await ws_peer.connected()

    await ws_peer.send(Close(code=4401, reason="the key was revoked"))
    await until(lambda: errors and not errors[-1].recoverable, "the session fails")

    await until(session._pump_atask.done, "the pump stops")


async def test_session_whose_clock_breaks_ends_with_an_error(
    ws_peer: WsPeer,
    open_converse: Callable[..., ConverseSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws_peer.hello = [_STARTED]
    session = open_converse()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    connection = await ws_peer.connected()
    await until(lambda: session.session_id, "the session started")

    def _broken(**_: object) -> list[bytes]:
        raise RuntimeError("the clock broke")

    monkeypatch.setattr(session, "_take_caller_audio", _broken)

    # Fish Audio would hear nothing more on this connection
    await until(lambda: errors, "the failure is reported")
    assert errors[0].recoverable is False
    await until(lambda: connection.socket.closed, "the session closes its socket")


async def _async_text(hang: Hang) -> AsyncIterator[str]:
    yield "Hello, "
    await hang.wait()


async def test_refused_session_fails_for_good(
    ws_peer: WsPeer, open_converse: Callable[..., ConverseSession]
) -> None:
    ws_peer.hello = [
        msgpack.packb(
            {
                "type": "error",
                "code": "invalid_voice",
                "message": "no such voice",
                "recoverable": False,
            }
        ),
        Close(code=4400, reason="invalid request"),
    ]
    session = open_converse()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    # asked for before the refusal is known
    greeting = session.say("Hello.")

    await until(lambda: errors, "the refusal is reported")
    await _idle()

    assert [error.recoverable for error in errors] == [False]
    assert len(ws_peer.connections) == 1
    # what Fish Audio said before it closed is the error's detail
    assert getattr(errors[0].error, "detail", None) == "invalid_voice: no such voice"
    # nothing asked for afterwards is left waiting
    with pytest.raises(llm.RealtimeError):
        await session.say("Still there?")
    assert await _ended(await greeting) == ""


async def test_session_survives_any_number_of_dropped_connections(
    ws_peer: WsPeer, open_converse: Callable[..., ConverseSession]
) -> None:
    ws_peer.hello = [_STARTED]
    session = open_converse()
    errors: list[llm.RealtimeModelError] = []
    reconnects: list[object] = []
    session.on("error", errors.append)
    session.on("session_reconnected", reconnects.append)

    for connection in range(1, 7):
        socket = await ws_peer.connected(connection)
        # audio follows the setup only once the framework, too, knows that the session is ready;
        # time skipped before that would count as a slow start
        await until(lambda socket=socket: len(socket.received) > 1, "the session takes audio")
        # the connection works for longer than the connect limit, then drops
        _core.skip_host_time(_FAST.connect_timeout + 1)
        await ws_peer.send(Close(code=1011, reason="restarting"), connection=connection - 1)
    await ws_peer.connected(7)
    await until(lambda: len(reconnects) == 6, "each new session is announced")

    # each connection worked for a while, so each drop gets a fresh set of retries
    assert [error.recoverable for error in errors] == [True] * 6


async def test_session_ended_as_soon_as_it_starts_is_not_retried_forever(
    ws_peer: WsPeer, open_converse: Callable[..., ConverseSession]
) -> None:
    ws_peer.hello = [
        _STARTED,
        _event("error", code="internal", message="boom", recoverable=False),
        Close(code=1011, reason="internal error"),
    ]
    session = open_converse()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)

    await until(lambda: errors and not errors[-1].recoverable, "the session gives up")

    # the first attempt and its two retries
    assert len(ws_peer.connections) == 3
    assert [error.recoverable for error in errors] == [True, True, False]
    with pytest.raises(llm.RealtimeError):
        await session.say("Still there?")


@pytest.fixture
async def refusing_peer() -> AsyncIterator[tuple[str, list[int], list[web.Request]]]:
    """A Fish Audio that answers each handshake with the next status of a list."""
    statuses: list[int] = []
    requests: list[web.Request] = []

    async def _refuse(request: web.Request) -> web.Response:
        requests.append(request)
        status = statuses.pop(0) if len(statuses) > 1 else statuses[0]
        return web.Response(status=status, headers={"x-fish-error-code": "refused"})

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", _refuse)
    async with TestServer(app) as server, http.open():
        yield str(server.make_url("")).rstrip("/"), statuses, requests


async def test_refused_key_fails_for_good(
    refusing_peer: tuple[str, list[int], list[web.Request]],
) -> None:
    url, statuses, requests = refusing_peer
    statuses.append(401)
    model = ConverseModel(llm=FakeLLM(), api_key="bad-key", base_url=url, conn_options=_FAST)
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)

    await until(lambda: errors, "the refusal is reported")
    await _idle()

    assert [error.recoverable for error in errors] == [False]
    assert isinstance(errors[0].error, APIStatusError)
    assert errors[0].error.status_code == 401
    assert len(requests) == 1
    with pytest.raises(llm.RealtimeError):
        await session.say("Still there?")
    await session.aclose()


async def test_busy_server_is_tried_again(
    refusing_peer: tuple[str, list[int], list[web.Request]],
) -> None:
    url, statuses, requests = refusing_peer
    statuses.append(503)
    model = ConverseModel(llm=FakeLLM(), api_key="test-key", base_url=url, conn_options=_FAST)
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)

    await until(lambda: errors and not errors[-1].recoverable, "the session gives up")

    # the first attempt and its two retries
    assert len(requests) == 3
    assert [error.recoverable for error in errors] == [True, True, False]
    await session.aclose()


async def test_closing_the_session_ends_what_is_in_flight(
    ws_peer: WsPeer, open_converse: Callable[..., ConverseSession]
) -> None:
    ws_peer.hello = [_STARTED]
    session = open_converse()
    await ws_peer.connected()
    greeting = await session.say(_async_text(Hang()))

    await session.aclose()

    assert await _ended(greeting) == ""
    with pytest.raises(llm.RealtimeError):
        await session.say("Still there?")
    # closing twice is harmless
    await session.aclose()


def _sockets_open() -> bool:
    return any(t.get_name() == "RealtimeWebSocketSession" for t in asyncio.all_tasks())


async def test_close_goes_on_when_its_caller_stops_waiting(
    ws_peer: WsPeer, open_converse: Callable[..., ConverseSession]
) -> None:
    ws_peer.hello = [_STARTED]
    session = open_converse()
    connection = await ws_peer.connected()
    greeting = await session.say(_async_text(Hang()))

    closing = asyncio.create_task(session.aclose())
    await asyncio.sleep(0)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing

    await until(lambda: connection.socket.closed, "the session closes its socket")
    await until(lambda: not _sockets_open(), "nothing of the connection is left")
    assert await _ended(greeting) == ""


async def test_closing_the_model_waits_for_a_close_under_way(ws_peer: WsPeer) -> None:
    ws_peer.hello = [_STARTED]
    model = ConverseModel(llm=FakeLLM(), api_key="test-key", base_url=ws_peer.url)
    session = model.session()
    await ws_peer.connected()

    closing = asyncio.create_task(session.aclose())
    await asyncio.sleep(0)
    await model.aclose()

    assert not _sockets_open()
    await closing


async def test_close_that_fails_leaves_no_work_running(
    ws_peer: WsPeer, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws_peer.hello = [_STARTED]
    model = ConverseModel(llm=FakeLLM(), api_key="test-key", base_url=ws_peer.url)
    session = model.session()
    await ws_peer.connected()
    greeting = await session.say(_async_text(Hang()))
    socket_close = llm.RealtimeWebSocketSession.aclose

    async def _fails(self: ConverseSession) -> None:
        await socket_close(self)
        raise RuntimeError("the socket broke")

    monkeypatch.setattr(llm.RealtimeWebSocketSession, "aclose", _fails)
    with pytest.raises(RuntimeError, match="the socket broke"):
        await session.aclose()

    assert await _ended(greeting) == ""
    assert session._pump_atask.done()


async def _all_ended(generations: list[llm.GenerationCreatedEvent]) -> None:
    """Every stream of every generation the framework was given has ended."""
    async with asyncio.timeout(1):
        for generation in generations:
            await _ended(generation)


async def test_turn_that_arrives_during_a_close_leaves_no_generation_open(
    ws_peer: WsPeer, open_converse: Callable[..., ConverseSession]
) -> None:
    ws_peer.hello = [_STARTED]
    session = open_converse({_QUESTION: _ANSWER})
    generations: list[llm.GenerationCreatedEvent] = []
    events: list[Wire] = []
    session.on("generation_created", generations.append)
    session.on("fishaudio_server_event_received", events.append)
    await ws_peer.connected()
    await until(lambda: session.session_id, "the session started")
    events.clear()

    closing = asyncio.create_task(session.aclose())
    await asyncio.sleep(0)
    # the close has begun and the connection still delivers what it had read
    turn = _event("turn.committed", turn_id="t0", text=_QUESTION)
    for frame in (_STARTED, turn):
        message = session.decode(frame)
        if message is not None:
            session.on_message(message)
    await closing

    await _all_ended(generations)
    assert generations == []
    assert events == []
    assert session._replies == {}
    assert not any(task.get_name() == _WRITER for task in asyncio.all_tasks())


async def test_close_that_fails_ends_every_generation_all_the_same(
    ws_peer: WsPeer, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws_peer.hello = [_STARTED]
    model = ConverseModel(llm=FakeLLM(), api_key="test-key", base_url=ws_peer.url)
    session = model.session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    await ws_peer.connected()
    greeting = await session.say(_async_text(Hang()))
    socket_close = llm.RealtimeWebSocketSession.aclose

    async def _fails(self: ConverseSession) -> None:
        # whatever got a reply started while the connection was closing, and then the
        # connection's own close fails before it is through
        self._expose(self._new_reply(user_initiated=False))
        raise RuntimeError("the socket broke")

    monkeypatch.setattr(llm.RealtimeWebSocketSession, "aclose", _fails)
    with pytest.raises(RuntimeError, match="the socket broke"):
        await session.aclose()

    assert len(generations) == 2
    await _all_ended([greeting, *generations])
    assert session._replies == {}
    assert session._pump_atask.done()
    await socket_close(session)


# ---------------------------------------------------------------------------
# in a voice session
# ---------------------------------------------------------------------------


@pytest.fixture
async def call(ws_peer: WsPeer) -> AsyncIterator[Callable[..., Any]]:
    """Starts a voice session whose model is Converse on the peer; closed after."""
    sessions: list[VoiceSession] = []

    async def _start(
        replies: FakeLLM | Mapping[str, Reply], agent: Agent | None = None
    ) -> VoiceSession:
        ws_peer.hello = [_STARTED]
        brain = replies if isinstance(replies, FakeLLM) else FakeLLM(replies)
        model = ConverseModel(
            llm=brain, api_key="test-key", base_url=ws_peer.url, conn_options=_FAST
        )
        session = VoiceSession(llm=model, vad=None)
        session.output.audio = FakeAudioOutput()
        sessions.append(session)
        await session.start(agent=agent or Agent(instructions="Answer briefly."))
        await ws_peer.connected()
        return session

    yield _start

    for session in sessions:
        await session.aclose()


def _assistant_said(session: VoiceSession) -> list[tuple[str | None, bool]]:
    return [
        (item.text_content, item.interrupted)
        for item in session.history.items
        if item.type == "message" and item.role == "assistant"
    ]


async def test_voice_session_says_the_reply_fish_audio_speaks(
    ws_peer: WsPeer, call: Callable[..., Any]
) -> None:
    session = await call({_QUESTION: _ANSWER})

    await ws_peer.send(_event("turn.committed", turn_id="t0", text=_QUESTION))
    await until(lambda: _ends(_of(_received(ws_peer), "reply.text")), "the reply is written")
    reply_id = _of(_received(ws_peer), "reply.text")[0]["reply_id"]
    await ws_peer.send(
        _event("reply.started", reply_id=reply_id),
        _event("audio", data=_sound(100)),
        _event("reply.done", reply_id=reply_id, status="completed", heard_text=_ANSWER),
    )

    await until(lambda: _assistant_said(session), "the reply is in the history")
    assert _assistant_said(session) == [(_ANSWER, False)]
    # the framework did not answer the turn a second time by itself
    assert len({frame["reply_id"] for frame in _of(_received(ws_peer), "reply.text")}) == 1
    user = [
        item for item in session.history.items if item.type == "message" and item.role == "user"
    ]
    assert [item.text_content for item in user] == [_QUESTION]


async def test_caller_sound_over_a_reply_leaves_the_interruption_to_fish_audio(
    ws_peer: WsPeer, call: Callable[..., Any]
) -> None:
    session = await call({_QUESTION: _ANSWER})

    await ws_peer.send(_event("turn.committed", turn_id="t0", text=_QUESTION))
    await until(lambda: _ends(_of(_received(ws_peer), "reply.text")), "the reply is written")
    reply_id = _of(_received(ws_peer), "reply.text")[0]["reply_id"]
    await ws_peer.send(
        _event("reply.started", reply_id=reply_id), _event("audio", data=_sound(100))
    )
    output = session.output.audio
    assert isinstance(output, FakeAudioOutput)
    await until(lambda: output.frames, "the reply is being played")

    # the caller makes a sound over the reply, and Fish Audio finds it was not a turn
    await ws_peer.send(
        _event("turn.speech_started", turn_id="t1"),
        _event("turn.interim", turn_id="t1", text="Mm"),
        _event("audio", data=_sound(100)),
        _event("turn.speech_ended", turn_id="t1"),
        _event("turn.backchannel", text="Mm-hmm."),
        _event("turn.committed", turn_id="t1", text="Mm-hmm.", kind="aside"),
        _event("reply.done", reply_id=reply_id, status="completed", heard_text=_ANSWER),
    )

    await until(lambda: _assistant_said(session), "the reply is in the history")
    # the reply was said to its end: the framework did not cut it and did not cancel it
    assert _assistant_said(session) == [(_ANSWER, False)]
    assert _of(_received(ws_peer), "reply.cancel") == []


async def _written_reply(peer: WsPeer, nth: int = 1) -> str:
    """Waits until the ``nth`` reply is written to its end; its reply_id."""

    def _replies() -> list[str]:
        ended = [f for f in _of(_received(peer), "reply.text") if f.get("last")]
        return [str(frame["reply_id"]) for frame in ended]

    await until(lambda: len(_replies()) >= nth, f"reply {nth} is written")
    return _replies()[nth - 1]


async def _speak(peer: WsPeer, reply_id: str, text: str) -> None:
    """Fish Audio speaks a reply to its end."""
    await peer.send(
        _event("reply.started", reply_id=reply_id),
        _event("audio", data=_sound(40)),
        _event("reply.done", reply_id=reply_id, status="completed", heard_text=text),
    )


async def _cut_into(peer: WsPeer, session: VoiceSession) -> list[PlaybackFinishedEvent]:
    """Fish Audio stops a reply for the caller, with half a second of it still to be played.
    Returns how each playout ended, from then on too."""
    output = session.output.audio
    assert isinstance(output, FakeAudioOutput)
    finished: list[PlaybackFinishedEvent] = []
    output.on("playback_finished", finished.append)

    await peer.send(_event("turn.committed", turn_id="t0", text=_QUESTION))
    reply_id = await _written_reply(peer)
    await peer.send(_event("reply.started", reply_id=reply_id), _event("audio", data=_sound(600)))
    await until(lambda: output.frames, "the reply is being played")
    cut = {"reply_id": reply_id, "by": "caller", "heard_text": _HEARD}
    await peer.send(
        _event("turn.speech_started", turn_id="t1"),
        _event("reply.interrupted", final=False, **cut),
        _event("reply.interrupted", final=True, **cut),
        _event("reply.done", status="interrupted", unheard_text=_UNHEARD, **cut),
        _event("turn.speech_ended", turn_id="t1"),
    )
    await until(lambda: finished, "the playout stops")
    return finished


async def test_caller_who_cuts_in_stops_what_is_queued_and_is_answered(
    ws_peer: WsPeer, call: Callable[..., Any]
) -> None:
    session = await call({_QUESTION: _ANSWER, "Stop.": "Okay."})

    finished = await _cut_into(ws_peer, session)
    assert finished[0].interrupted is True
    assert finished[0].playback_position < 0.5
    await until(lambda: _assistant_said(session), "the reply is in the history")
    # what Fish Audio says was heard, and marked as cut
    assert _assistant_said(session) == [(_HEARD, True)]

    await ws_peer.send(_event("turn.committed", turn_id="t1", text="Stop."))
    await _speak(ws_peer, await _written_reply(ws_peer, 2), "Okay.")
    await until(lambda: len(_assistant_said(session)) == 2, "the caller is answered")
    assert _assistant_said(session) == [(_HEARD, True), ("Okay.", False)]
    # Fish Audio stopped the reply by itself
    assert _of(_received(ws_peer), "reply.cancel") == []


async def test_reply_a_noise_cut_goes_on_in_a_voice_session(
    ws_peer: WsPeer, call: Callable[..., Any]
) -> None:
    session = await call({_QUESTION: _ANSWER})
    await _cut_into(ws_peer, session)

    await ws_peer.send(_event("turn.dropped", turn_id="t1", reason="nonuser"))
    await _speak(ws_peer, await _written_reply(ws_peer, 2), _UNHEARD)

    await until(lambda: len(_assistant_said(session)) == 2, "the rest is said")
    # the framework answered the speech start with an interrupt: it did not stop the rest
    assert _assistant_said(session) == [(_HEARD, True), (_UNHEARD, False)]
    assert _of(_received(ws_peer), "reply.cancel") == []


def _agents_met(session: VoiceSession) -> int:
    return sum(item.type == "agent_handoff" for item in session.history.items)


@pytest.mark.parametrize("kept", [0, 1], ids=["empty", "redacted"])
async def test_agent_handed_the_call_sees_only_the_context_it_is_given(
    ws_peer: WsPeer, call: Callable[..., Any], kept: int
) -> None:
    brain = FakeLLM({_QUESTION: _ANSWER, "My card is 1234.": "Thank you.", "Hi.": "Billing here."})
    session: VoiceSession = await call(brain, Agent(instructions="You are the front desk."))
    talk = [(_QUESTION, _ANSWER), ("My card is 1234.", "Thank you.")]
    for nth, (question, answer) in enumerate(talk, start=1):
        await ws_peer.send(_event("turn.committed", turn_id=f"t{nth}", text=question))
        await _speak(ws_peer, await _written_reply(ws_peer, nth), answer)
        await until(lambda n=nth: len(_assistant_said(session)) == n, "it is answered")

    # moments after the last words
    given = llm.ChatContext([i for i in session.history.items if i.type == "message"][:kept])
    session.update_agent(Agent(instructions="You are billing."), chat_ctx=given)
    await until(lambda: _agents_met(session) == 2, "billing takes the call")
    session.generate_reply(user_input="Hi.")
    await _written_reply(ws_peer, 3)

    seen = _words(brain.requests[-1])
    assert str(seen[0]).startswith("You are billing.")
    assert seen[1:] == [*[_QUESTION][:kept], "Hi."]


async def test_agent_handed_the_call_by_a_tool_sees_nothing_of_it(
    ws_peer: WsPeer, call: Callable[..., Any]
) -> None:
    @function_tool
    async def transfer() -> str:
        """Hands the caller over to billing."""
        session.update_agent(
            Agent(instructions="You are billing."), chat_ctx=llm.ChatContext.empty()
        )
        return "done"

    brain = FakeLLM(
        {_QUESTION: ["One moment.", _call("transfer")], "done": "Bye.", "Hi.": "Billing here."}
    )
    front_desk = Agent(instructions="You are the front desk.", tools=[transfer])
    session: VoiceSession = await call(brain, front_desk)
    await ws_peer.send(_event("turn.committed", turn_id="t0", text=_QUESTION))
    await _speak(ws_peer, await _written_reply(ws_peer), "One moment.")
    # the leaving agent answers its tool's result before it goes
    await _speak(ws_peer, await _written_reply(ws_peer, 2), "Bye.")
    await until(lambda: len(_assistant_said(session)) == 2, "the front desk is done")
    assert [item.type for item in brain.requests[1].items[-2:]] == [
        "function_call",
        "function_call_output",
    ]

    await until(lambda: _agents_met(session) == 2, "billing takes the call")
    session.generate_reply(user_input="Hi.")
    await _written_reply(ws_peer, 3)

    seen = brain.requests[-1]
    assert [item.type for item in seen.items] == ["message", "message"]
    assert str(_words(seen)[0]).startswith("You are billing.")
    assert _words(seen)[1] == "Hi."


def _converse(session: VoiceSession) -> ConverseSession:
    """The Converse session a voice session runs on."""
    model = session.llm
    assert isinstance(model, ConverseModel)
    (converse,) = model._sessions
    return converse


async def test_caller_who_speaks_during_a_handoff_is_answered_by_the_new_agent_alone(
    ws_peer: WsPeer, call: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    brain = FakeLLM({_QUESTION: _ANSWER, "Hello?": "Billing here."})
    front_desk = Agent(instructions="You are the front desk.", tools=[lookup])
    session: VoiceSession = await call(brain, front_desk)
    await ws_peer.send(_event("turn.committed", turn_id="t0", text=_QUESTION))
    await _speak(ws_peer, await _written_reply(ws_peer), _ANSWER)
    await until(lambda: _assistant_said(session), "the front desk has answered")
    assert [tool.id for tool in brain.tools[0]] == ["lookup"]
    asked = len(brain.requests)

    # the caller's turn ends when the new instructions are in, and the new context comes only
    # once that turn waits
    monkeypatch.setattr(converse_model, "_AGENT_CHANGE_WAIT", 60.0)
    turn_waits = asyncio.Event()
    update_instructions = ConverseSession.update_instructions
    update_chat_ctx = ConverseSession.update_chat_ctx

    async def _instructions_then_a_turn(self: ConverseSession, instructions: str) -> None:
        await update_instructions(self, instructions)
        turn = self.decode(_event("turn.committed", turn_id="t1", text="Hello?"))
        assert turn is not None
        self.on_message(turn)

    async def _context_after_the_turn(self: ConverseSession, chat_ctx: llm.ChatContext) -> None:
        await turn_waits.wait()
        await update_chat_ctx(self, chat_ctx)

    monkeypatch.setattr(ConverseSession, "update_instructions", _instructions_then_a_turn)
    monkeypatch.setattr(ConverseSession, "update_chat_ctx", _context_after_the_turn)
    session.update_agent(Agent(instructions="You are billing."), chat_ctx=llm.ChatContext.empty())
    await until(lambda: _converse(session)._waiting, "the turn waits")
    turn_waits.set()
    await until(lambda: _agents_met(session) == 2, "billing takes the call")
    await _speak(ws_peer, await _written_reply(ws_peer, 2), "Billing here.")
    await until(lambda: len(_assistant_said(session)) == 2, "billing has answered")

    # every request since the handoff began is billing's alone: no word of the front desk's
    # conversation, and not its tool
    assert len(brain.requests) == asked + 1
    seen = _words(brain.requests[-1])
    assert str(seen[0]).startswith("You are billing.")
    assert seen[1:] == ["Hello?"]
    assert brain.tools[-1] == []
    assert _of(_received(ws_peer), "reply.cancel") == []
    assert _assistant_said(session)[-1] == ("Billing here.", False)


@pytest.mark.parametrize("first", ["We", "", _ANSWER], ids=["less", "nothing", "more"])
async def test_reply_cut_by_the_caller_is_recorded_with_the_settled_words(
    ws_peer: WsPeer, call: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    # the settled words below come well within the wait, however busy the machine is
    monkeypatch.setattr(converse_model, "_CUT_SETTLE", 60.0)
    session = await call({_QUESTION: _ANSWER})
    output = session.output.audio
    assert isinstance(output, FakeAudioOutput)
    finished: list[PlaybackFinishedEvent] = []
    output.on("playback_finished", finished.append)
    await ws_peer.send(_event("turn.committed", turn_id="t0", text=_QUESTION))
    reply_id = await _written_reply(ws_peer)
    await ws_peer.send(
        _event("reply.started", reply_id=reply_id), _event("audio", data=_sound(600))
    )
    await until(lambda: output.frames, "the reply is being played")

    # Fish Audio's first figure of what was heard is not its last
    cut = {"reply_id": reply_id, "by": "caller"}
    await ws_peer.send(
        _event("turn.speech_started", turn_id="t1"),
        _event("reply.interrupted", final=False, heard_text=first, **cut),
    )
    await until(lambda: _converse(session)._cutting, "the first figure is read")
    await ws_peer.send(
        _event("reply.interrupted", final=True, heard_text=_HEARD, **cut),
        _event("reply.done", status="interrupted", heard_text=_HEARD, unheard_text=_UNHEARD, **cut),
        _event("turn.speech_ended", turn_id="t1"),
    )

    await until(lambda: finished, "the playout stops")
    assert finished[0].interrupted is True
    assert finished[0].playback_position < 0.5
    await until(lambda: _assistant_said(session), "the reply is in the history")
    assert _assistant_said(session) == [(_HEARD, True)]


async def test_turn_right_after_a_cut_is_answered_and_the_cut_reply_keeps_its_words(
    ws_peer: WsPeer, call: Callable[..., Any]
) -> None:
    session = await call({_QUESTION: _ANSWER, "Stop.": "Okay."})
    output = session.output.audio
    assert isinstance(output, FakeAudioOutput)
    await ws_peer.send(_event("turn.committed", turn_id="t0", text=_QUESTION))
    reply_id = await _written_reply(ws_peer)
    await ws_peer.send(
        _event("reply.started", reply_id=reply_id), _event("audio", data=_sound(600))
    )
    await until(lambda: output.frames, "the reply is being played")

    # everything at once: the cut, its settled words and the caller's whole turn
    cut = {"reply_id": reply_id, "by": "caller"}
    await ws_peer.send(
        _event("turn.speech_started", turn_id="t1"),
        _event("reply.interrupted", final=False, heard_text="We", **cut),
        _event("reply.done", status="interrupted", heard_text=_HEARD, unheard_text=_UNHEARD, **cut),
        _event("turn.speech_ended", turn_id="t1"),
        _event("turn.committed", turn_id="t1", text="Stop."),
    )
    await _speak(ws_peer, await _written_reply(ws_peer, 2), "Okay.")

    await until(lambda: len(_assistant_said(session)) == 2, "the caller is answered")
    assert _assistant_said(session) == [(_HEARD, True), ("Okay.", False)]
    assert _of(_received(ws_peer), "reply.cancel") == []


async def test_agent_stopped_by_the_application_does_not_go_on_after_a_noise_cut(
    ws_peer: WsPeer, call: Callable[..., Any]
) -> None:
    session = await call({_QUESTION: _ANSWER, "Stop.": "Okay."})
    await _cut_into(ws_peer, session)
    await until(lambda: _assistant_said(session), "the cut is in the history")

    # the application stops the agent, moments after the framework answered the speech start
    await session.interrupt()
    await ws_peer.send(
        _event("turn.dropped", turn_id="t1", reason="nonuser"),
        _event("turn.committed", turn_id="t2", text="Stop."),
    )
    await _written_reply(ws_peer, 2)

    # the rest of the cut reply is not said: the next thing written is the answer to the turn
    replies = [f["text"] for f in _of(_received(ws_peer), "reply.text") if f["text"]]
    assert replies == [_ANSWER, "Okay."]


async def test_turn_recorded_as_a_handoff_begins_is_not_sent_to_the_next_agent(
    ws_peer: WsPeer, call: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    brain = FakeLLM({"private": "Noted.", "Hello?": "Billing here."})
    front_desk = Agent(instructions="You are the front desk.", tools=[lookup])
    session: VoiceSession = await call(brain, front_desk)
    await until(lambda: _converse(session).tools.flatten(), "the front desk is in")
    update_instructions = ConverseSession.update_instructions

    async def _after_one_more_turn(self: ConverseSession, instructions: str) -> None:
        # the front desk has left, and its instructions are still the session's
        turn = self.decode(_event("turn.committed", turn_id="t0", text="private"))
        assert turn is not None
        self.on_message(turn)
        await until(
            lambda: "private" in _words(llm.ChatContext(list(session.history.items))),
            "the turn is in the history",
        )
        await until(lambda: brain.requests, "the front desk is asked")
        await update_instructions(self, instructions)

    monkeypatch.setattr(ConverseSession, "update_instructions", _after_one_more_turn)
    session.update_agent(Agent(instructions="You are billing."), chat_ctx=llm.ChatContext.empty())
    await until(lambda: _agents_met(session) == 2, "billing takes the call")
    await until(lambda: _converse(session).chat_ctx.items == [], "billing's context is in")
    await ws_peer.send(_event("turn.committed", turn_id="t1", text="Hello?"))
    await until(lambda: "Hello?" in _words(brain.requests[-1]), "billing is asked")

    # the history keeps the turn, and billing's context left it out
    assert [_words(request)[1:] for request in brain.requests] == [["private"], ["Hello?"]]
    assert str(_words(brain.requests[1])[0]).startswith("You are billing.")
    assert [[tool.id for tool in tools] for tools in brain.tools] == [["lookup"], []]


@pytest.mark.parametrize("by", ["interrupt", "handoff"])
async def test_reply_stopped_before_its_receipt_does_not_go_on(
    ws_peer: WsPeer, call: Callable[..., Any], by: str
) -> None:
    brain = FakeLLM({_QUESTION: _ANSWER, "Stop.": "Okay."})
    session: VoiceSession = await call(brain)
    output = session.output.audio
    assert isinstance(output, FakeAudioOutput)
    await ws_peer.send(_event("turn.committed", turn_id="t0", text=_QUESTION))
    reply_id = await _written_reply(ws_peer)
    await ws_peer.send(
        _event("reply.started", reply_id=reply_id), _event("audio", data=_sound(600))
    )
    await until(lambda: output.frames, "the reply is being played")

    # the caller makes a sound and Fish Audio cuts the reply; its receipt takes a while
    cut = {"reply_id": reply_id, "by": "caller"}
    await ws_peer.send(
        _event("turn.speech_started", turn_id="t1"),
        _event("reply.interrupted", final=False, heard_text="We", **cut),
    )
    await until(lambda: _assistant_said(session), "the cut is in the history")
    assert _assistant_said(session) == [("We", True)]
    converse = _converse(session)
    await until(lambda: not converse._speech_echo_until, "the speech start is answered")
    if by == "interrupt":
        await session.interrupt()
    else:
        session.update_agent(Agent(instructions="You are billing."))
        await until(lambda: "billing" in str(converse._instructions), "billing takes the call")
        await until(converse._settled, "the change is complete")

    await ws_peer.send(
        _event("turn.speech_ended", turn_id="t1"),
        _event("reply.interrupted", final=True, heard_text=_HEARD, **cut),
        _event("reply.done", status="interrupted", heard_text=_HEARD, unheard_text=_UNHEARD, **cut),
        _event("turn.dropped", turn_id="t1", reason="nonuser"),
        _event("turn.committed", turn_id="t2", text="Stop."),
    )
    await _written_reply(ws_peer, 2)

    # the next thing written is the answer to the next turn, and its writer knows what was heard
    replies = [f["text"] for f in _of(_received(ws_peer), "reply.text") if f["text"]]
    assert replies == [_ANSWER, "Okay."]
    assert _words(brain.requests[-1])[1:] == [_QUESTION, _HEARD, "Stop."]


@pytest.mark.parametrize("by", ["nothing", "new turn", "interrupt", "close"])
async def test_known_limit_reply_cut_before_its_last_sound_is_recorded_whole(
    ws_peer: WsPeer, call: Callable[..., Any], by: str
) -> None:
    session: VoiceSession = await call({_QUESTION: _ANSWER, "Stop.": "Okay."})
    output = session.output.audio
    assert isinstance(output, FakeAudioOutput)
    finished: list[PlaybackFinishedEvent] = []
    output.on("playback_finished", finished.append)
    await ws_peer.send(_event("turn.committed", turn_id="t0", text=_QUESTION))
    reply_id = await _written_reply(ws_peer)

    # two pauses of 500 ms, all at once: the last sound is played from 1.4 to 1.5 seconds. Without
    # the silence put back, it was over at 1.1
    pause = [_silence(100)] * 5
    sounds = [_sound(100), *pause, _sound(100), *pause, _sound(100)]
    await ws_peer.send(
        _event("reply.started", reply_id=reply_id),
        *[_event("audio", data=data) for data in sounds],
        _event("reply.done", reply_id=reply_id, status="completed", heard_text=_ANSWER),
    )
    await until(lambda: output.frames, "the reply is being played")
    await asyncio.sleep(1.22)
    if by == "new turn":
        await ws_peer.send(_event("turn.committed", turn_id="t1", text="Stop."))
        await _speak(ws_peer, await _written_reply(ws_peer, 2), "Okay.")
        await until(lambda: len(_assistant_said(session)) == 2, "the caller is answered")
    elif by == "interrupt":
        await session.interrupt()
    elif by == "close":
        await session.aclose()
    await until(lambda: finished and _assistant_said(session), "the reply is in the history")

    cut = by != "nothing"
    assert finished[0].interrupted is cut
    if cut:
        assert 1.1 < finished[0].playback_position < 1.4
    else:
        assert finished[0].playback_position == pytest.approx(1.5)
    # the words are what Fish Audio says was heard; only the mark tells of the cut. This output
    # has no transcript of its own to correct them with
    assert _assistant_said(session)[0] == (_ANSWER, cut)
