from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

import aiohttp
import msgpack
import pytest

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    function_tool,
    llm,
    utils,
)
from livekit.agents.utils.aio.channel import ChanEmpty
from livekit.plugins.fishaudio.realtime import ConverseModel, ConverseSession
from livekit.plugins.fishaudio.realtime.converse_model import (
    _FRAME_BYTES,
    _MAX_UNSENT_AUDIO_FRAMES,
    SAMPLE_RATE,
    _split_utf8,
    _text_rules_prompt,
)

from .fake_io import FakeAudioOutput
from .fake_llm import FakeLLM, FakeLLMResponse

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

_QUESTION = "What time do you open?"
_ANSWER = "We open at nine. Anything else?"
_HEARD = "We open at nine."
_UNHEARD = " Anything else?"


class _Harness:
    """A session with no connection: events go in by hand, frames come out of a channel."""

    def __init__(self, session: ConverseSession) -> None:
        self.session = session
        self.sent: utils.aio.Chan[dict[str, Any]] = utils.aio.Chan()
        self.generations: list[llm.GenerationCreatedEvent] = []
        self.transcripts: list[llm.InputTranscriptionCompleted] = []
        session._connected = True
        session._send_ch = self.sent
        session.on("generation_created", self.generations.append)
        session.on("input_audio_transcription_completed", self.transcripts.append)

    def frames(self) -> list[dict[str, Any]]:
        frames = []
        while True:
            try:
                frames.append(self.sent.recv_nowait())
            except ChanEmpty:
                return frames

    def event(self, event_type: str, **fields: Any) -> None:
        event = {"type": event_type, "seq": 0}
        event.update(fields)
        self.session._handle_event(event)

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
        payload = {"status": "completed", "by": None, "reason": None}
        payload.update(fields)
        self.event(
            "reply.done", reply_id=reply_id, heard_text=heard, unheard_text=unheard, **payload
        )


def _response(input: str, content: str, **kwargs: Any) -> FakeLLMResponse:
    return FakeLLMResponse(input=input, content=content, ttft=0.0, duration=0.0, **kwargs)


@pytest.fixture
async def make_harness(monkeypatch: pytest.MonkeyPatch):
    async def _no_connection(self: ConverseSession) -> None:
        return None

    monkeypatch.setattr(ConverseSession, "_main_task", _no_connection)
    sessions: list[ConverseSession] = []

    def _make(*responses: FakeLLMResponse, **model_kwargs: Any) -> _Harness:
        fake_llm = FakeLLM(fake_responses=list(responses))
        model = ConverseModel(
            llm=fake_llm, api_key="test-key", http_session=MagicMock(), **model_kwargs
        )
        session = model.session()
        sessions.append(session)
        return _Harness(session)

    yield _make

    for session in sessions:
        await session.aclose()


async def _settle() -> None:
    await asyncio.sleep(0.05)


def _reply_text(frames: list[dict[str, Any]]) -> str:
    text = ""
    for frame in frames:
        if frame["type"] == "reply.text":
            text += frame["text"]
    return text


async def _collect(stream: Any) -> list[Any]:
    items = []
    async for item in stream:
        items.append(item)
    return items


def _silence(ms: int) -> bytes:
    return bytes(SAMPLE_RATE * 2 * ms // 1000)


def _sound(ms: int) -> bytes:
    return b"\x10\x20" * (SAMPLE_RATE * ms // 1000)


# ---------------------------------------------------------------------------
# turns
# ---------------------------------------------------------------------------


async def test_eager_turn_writes_a_held_reply(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    harness.eager()
    await _settle()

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


async def test_committed_turn_hands_the_reply_to_the_framework(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    harness.eager()
    await _settle()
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


async def test_user_turn_carries_when_the_user_started_speaking(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    harness.event("turn.speech_started", turn_id="t0")
    started_at = harness.session._turn_started_at["t0"]
    await asyncio.sleep(2)
    harness.event("turn.speech_ended", turn_id="t0")
    await asyncio.sleep(1)
    harness.committed(approved_eager_id=None)

    final = harness.transcripts[-1]
    assert final.is_final is True
    assert final.turn_started_at == started_at
    assert harness.session.chat_ctx.items[0].created_at == started_at
    assert harness.session._turn_started_at == {}
    await harness.session.aclose()


async def test_resumed_turn_cancels_the_held_reply(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]

    harness.event("turn.resumed", eager_id="e1")

    assert harness.frames() == [{"type": "reply.cancel", "reply_id": reply_id}]
    assert harness.generations == []


async def test_turn_committed_without_its_eager_starts_a_new_reply(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    harness.eager(text="What time")
    await _settle()
    harness.frames()

    harness.committed(approved_eager_id=None)
    await _settle()

    frames = harness.frames()
    assert _reply_text(frames) == _ANSWER
    # the turn is committed, so nothing is held
    assert "for" not in frames[0]
    assert len(harness.generations) == 1


# ---------------------------------------------------------------------------
# what the user heard
# ---------------------------------------------------------------------------


async def _first_message(generation: llm.GenerationCreatedEvent) -> llm.MessageGeneration:
    async for message in generation.message_stream:
        return message
    raise AssertionError("the generation has no message")


async def test_interrupted_reply_keeps_what_was_heard(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    message = await _first_message(harness.generations[0])

    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    harness.event("reply.progress", reply_id=reply_id, spoken_chars=7)
    harness.event(
        "reply.interrupted", reply_id=reply_id, by="caller", heard_text=_HEARD, final=True
    )
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")

    text = "".join(await _collect(message.text_stream))
    assert text == _HEARD

    assistant = harness.session.chat_ctx.items[-1]
    assert assistant.role == "assistant"
    assert assistant.text_content == _HEARD
    assert assistant.interrupted is True
    # the framework records the message under the same id
    assert assistant.id == message.message_id


async def test_reply_cut_by_noise_is_picked_up_again(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")

    # the sound that stopped the reply was not a turn
    harness.event("turn.dropped", reason="nonuser")
    await _settle()

    frames = harness.frames()
    assert _reply_text(frames) == _UNHEARD
    assert frames[0]["reply_id"] != reply_id
    assert len(harness.generations) == 2


async def test_second_cut_stops_the_first_reply_being_written(make_harness):
    slow = FakeLLMResponse(input=_QUESTION, content=_ANSWER, ttft=0.0, duration=30.0)
    harness = make_harness(slow)

    harness.committed(approved_eager_id=None)
    await _settle()
    first_id = harness.frames()[0]["reply_id"]
    first = harness.session._replies[first_id]
    harness.done(first_id, "We open", " at nine.", status="interrupted", by="caller")
    assert first.llm_task is not None
    assert not first.llm_task.done()

    harness.session.say("One more thing.")
    await _settle()
    second_id = harness.frames()[0]["reply_id"]
    harness.done(second_id, "One more", " thing.", status="interrupted", by="caller")
    await _settle()

    # only the newest cut can be picked up again
    assert first.llm_task.cancelled()
    assert harness.session._cut is not None
    assert harness.session._cut.reply.id == second_id


async def test_reply_cut_by_a_real_turn_is_not_picked_up_again(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER), _response("Stop.", "Sure."))

    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")

    harness.committed("Stop.", approved_eager_id=None, turn_id="t1")
    await _settle()

    assert _reply_text(harness.frames()) == "Sure."


async def test_real_turn_stops_a_reply_that_was_picked_up_again(make_harness):
    harness = make_harness(
        # still writing when the caller cuts it
        FakeLLMResponse(input=_QUESTION, content=_ANSWER, ttft=0.0, duration=2.0),
        _response("Stop.", "Sure."),
    )

    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    first = harness.session._replies[reply_id]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")
    harness.event("turn.dropped", reason="nonuser")
    resumed_id = harness.frames()[0]["reply_id"]

    # before the old reply finished writing, the caller takes a real turn
    harness.committed("Stop.", approved_eager_id=None, turn_id="t1")
    await asyncio.sleep(5)

    frames = harness.frames()
    assert frames[0] == {"type": "reply.cancel", "reply_id": resumed_id}
    assert _reply_text(frames) == "Sure."
    assert first.llm_task is not None
    assert first.llm_task.cancelled()


async def test_cut_reply_is_picked_up_before_the_llm_finishes_writing(make_harness):
    harness = make_harness()
    more_text: asyncio.Queue[str | None] = asyncio.Queue()

    async def _writer() -> Any:
        yield _ANSWER
        while True:
            text = await more_text.get()
            if text is None:
                return
            yield text

    harness.session.say(_writer())
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")

    # the sound was not a turn: the unheard text is said without waiting for the writer
    harness.event("turn.dropped", reason="nonuser")
    frames = harness.frames()
    resumed_id = frames[0]["reply_id"]
    assert resumed_id != reply_id
    assert _reply_text(frames) == _UNHEARD
    assert "last" not in frames[-1]

    # what is written after that follows under the same reply
    more_text.put_nowait(" We close at five.")
    await _settle()
    frames = harness.frames()
    assert _reply_text(frames) == " We close at five."
    assert frames[0]["reply_id"] == resumed_id

    more_text.put_nowait(None)
    await _settle()
    frames = harness.frames()
    assert frames == [{"type": "reply.text", "reply_id": resumed_id, "text": "", "last": True}]


async def test_new_turn_cancels_a_reply_not_yet_spoken(make_harness):
    harness = make_harness(
        FakeLLMResponse(input=_QUESTION, content=_ANSWER, ttft=2.0, duration=2.0),
        _response("And on Sunday?", "Ten on Sunday."),
    )

    harness.committed(approved_eager_id=None)
    await _settle()
    # the caller adds to the question before the first answer is written
    harness.committed("And on Sunday?", approved_eager_id=None, turn_id="t1")
    await asyncio.sleep(5)

    assert _reply_text(harness.frames()) == "Ten on Sunday."


async def test_dropped_turn_cancels_its_held_reply(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]

    harness.event("turn.dropped", reason="nonuser")

    assert harness.frames() == [{"type": "reply.cancel", "reply_id": reply_id}]


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------


async def test_tool_call_written_after_a_cut_does_not_run(make_harness):
    tool_call = llm.FunctionToolCall(name="book", arguments="{}", call_id="c1")
    harness = make_harness(
        FakeLLMResponse(
            input=_QUESTION, content=_ANSWER, ttft=0.0, duration=2.0, tool_calls=[tool_call]
        ),
        _response("Stop.", "Sure."),
    )

    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    # the caller cuts the reply before the LLM gets to its tool call
    harness.event(
        "reply.interrupted", reply_id=reply_id, by="caller", heard_text=_HEARD, final=True
    )
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")
    harness.committed("Stop.", approved_eager_id=None, turn_id="t1")
    await asyncio.sleep(5)

    for item in harness.session.chat_ctx.items:
        assert item.type != "function_call"


async def test_tool_call_waits_for_the_turn_to_be_committed(make_harness):
    tool_call = llm.FunctionToolCall(name="add_item", arguments='{"item": "tea"}', call_id="c1")
    harness = make_harness(_response(_QUESTION, "", tool_calls=[tool_call]))

    harness.eager()
    await _settle()
    assert harness.generations == []

    harness.committed()

    calls = await _collect(harness.generations[0].function_stream)
    assert len(calls) == 1
    assert calls[0].name == "add_item"
    assert calls[0].call_id == "c1"
    # the call is in the chat context, where the framework adds its output
    assert harness.session.chat_ctx.items[-1].type == "function_call"


async def test_tool_call_of_a_resumed_turn_never_runs(make_harness):
    tool_call = llm.FunctionToolCall(name="add_item", arguments="{}", call_id="c1")
    harness = make_harness(_response(_QUESTION, "", tool_calls=[tool_call]))

    harness.eager()
    await _settle()
    harness.event("turn.resumed", eager_id="e1")

    assert harness.generations == []
    assert harness.session.chat_ctx.items == []


async def test_words_said_before_a_tool_call_come_before_it(make_harness):
    tool_call = llm.FunctionToolCall(name="weather", arguments="{}", call_id="c1")
    harness = make_harness(_response(_QUESTION, "Let me check.", tool_calls=[tool_call]))

    harness.committed(approved_eager_id=None)
    await _settle()
    frames = harness.frames()
    reply_id = frames[0]["reply_id"]
    # the words are spoken while the tool runs
    flushes = [frame for frame in frames if frame.get("flush")]
    assert len(flushes) == 1

    await asyncio.sleep(0.5)
    harness.event("reply.started", reply_id=reply_id, at_ms=0)
    harness.session._on_audio(_sound(100))
    harness.done(reply_id, "Let me check.")

    items = harness.session.chat_ctx.items
    assert [item.type for item in items] == ["message", "message", "function_call"]
    assert items[1].role == "assistant"
    assert items[2].group_id == items[1].id


async def test_held_reply_does_not_outlive_a_context_update(make_harness):
    harness = make_harness(
        _response(_QUESTION, "Written without the tool result."),
    )

    harness.eager()
    await _settle()
    held_id = harness.frames()[0]["reply_id"]

    # a tool result arrives while the turn is still open
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="assistant", content="It is twelve degrees.")
    await harness.session.update_chat_ctx(chat_ctx)

    cancels = [frame for frame in harness.frames() if frame["type"] == "reply.cancel"]
    assert cancels[0]["reply_id"] == held_id

    harness.committed()
    await _settle()

    # the turn is answered again, from the new context
    frames = harness.frames()
    assert frames[0]["reply_id"] != held_id
    assert "for" not in frames[0]
    assert len(harness.generations) == 1


async def test_generate_reply_answers_a_tool_result(make_harness):
    harness = make_harness(_response("12 degrees", "It is twelve degrees."))

    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="Weather?")
    chat_ctx.items.append(llm.FunctionCall(call_id="c1", name="weather", arguments="{}"))
    chat_ctx.items.append(
        llm.FunctionCallOutput(call_id="c1", name="weather", output="12 degrees", is_error=False)
    )
    await harness.session.update_chat_ctx(chat_ctx)

    generation = await harness.session.generate_reply()
    await _settle()

    assert generation.user_initiated is True
    frames = harness.frames()
    assert _reply_text(frames) == "It is twelve degrees."
    assert "for" not in frames[0]


# ---------------------------------------------------------------------------
# speech the user did not address to the agent
# ---------------------------------------------------------------------------


async def test_aside_is_not_answered(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER), _response("Is it far?", "Not far."))

    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)

    # the agent's own voice coming back through a speakerphone is heard like this
    harness.committed("Is it far?", approved_eager_id=None, turn_id="t1", kind="aside")
    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(5)

    assert harness.frames() == []
    assert len(harness.generations) == 1


async def test_aside_over_a_reply_is_answered_after_it_when_asked_for(make_harness):
    harness = make_harness(
        _response(_QUESTION, _ANSWER), _response("Is it far?", "Not far."), answer_asides=True
    )

    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    harness.session._on_audio(_sound(40))
    await _settle()

    harness.committed("Is it far?", approved_eager_id=None, turn_id="t1", kind="aside")
    await _settle()
    # an aside stops nothing and is not answered while the reply is being said
    assert harness.frames() == []

    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(0.5)

    assert _reply_text(harness.frames()) == "Not far."
    assert harness.transcripts[-1].transcript == "Is it far?"


async def test_backchannel_over_a_reply_is_ignored(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)

    harness.event("turn.backchannel", text="Mm-hmm.", at_ms=2000)
    harness.committed("Mm-hmm.", approved_eager_id=None, turn_id="t1", kind="aside")
    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(0.5)

    assert harness.frames() == []
    assert len(harness.generations) == 1


# ---------------------------------------------------------------------------
# audio
# ---------------------------------------------------------------------------


async def test_reply_audio_ends_with_its_speech(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    harness.eager()
    await _settle()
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


async def test_voice_sound_before_a_reply_is_not_played_after_it(make_harness):
    harness = make_harness(FakeLLMResponse(input="Greet.", content="Hi.", ttft=1.0, duration=1.0))

    # the reply is asked for but not written yet when the voice makes a sound of its own
    await harness.session.generate_reply(instructions="Greet.")
    harness.session._on_audio(_sound(40))

    # generations play one after another: the sound would be heard after the greeting
    assert len(harness.generations) == 1
    await asyncio.sleep(5)


async def test_voice_sound_between_replies_is_played(make_harness):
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


async def test_interrupt_cancels_the_reply_and_drops_its_audio(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)

    harness.session.interrupt()
    assert harness.frames() == [{"type": "reply.cancel", "reply_id": reply_id}]

    # what is left of the reply's sound does not come back as a new generation
    harness.session._on_audio(_sound(40))
    assert len(harness.generations) == 1

    harness.done(reply_id, "We open", " at nine.", status="interrupted", by="client")
    assert harness.session.chat_ctx.items[-1].text_content == "We open"


class _Player:
    """Plays the generations one after another in real time, as the framework's output does."""

    def __init__(self, session: ConverseSession, *, start_delay: float = 0.0) -> None:
        self._start_delay = start_delay
        self._ends_at = 0.0
        self._cleared = asyncio.Event()
        # when each stretch of sound starts and ends, in ms since the player was made
        self.heard: list[list[int]] = []
        self._epoch = asyncio.get_running_loop().time()
        self._generations: utils.aio.Chan[llm.GenerationCreatedEvent] = utils.aio.Chan()
        session.on("generation_created", self._generations.send_nowait)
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
        await asyncio.sleep(self._start_delay)
        async for frame in audio_stream:
            starts_at = max(self._now(), self._ends_at)
            self._ends_at = starts_at + frame.duration
            if any(bytes(frame.data)):
                start, end = round(starts_at * 1000), round(self._ends_at * 1000)
                if self.heard and start - self.heard[-1][1] <= 1:
                    self.heard[-1][1] = end
                else:
                    self.heard.append([start, end])
        await asyncio.sleep(self._ends_at - self._now())

    def _now(self) -> float:
        return asyncio.get_running_loop().time() - self._epoch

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


@pytest.fixture
async def make_player():
    players: list[_Player] = []

    def _make(harness: _Harness, **kwargs: Any) -> _Player:
        player = _Player(harness.session, **kwargs)
        players.append(player)
        return player

    yield _make

    for player in players:
        await player.aclose()


async def _start_reply(harness: _Harness) -> str:
    """Have a reply written, and Fish Audio about to say it."""
    harness.session.say(_ANSWER)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    reply_id = harness.frames()[0]["reply_id"]
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    return reply_id


async def _send_audio(harness: _Harness, *timeline: tuple[int, bytes]) -> None:
    """Hand over audio, each piece this many ms after the one before it."""
    for wait_ms, data in timeline:
        await asyncio.sleep(wait_ms / 1000)
        harness.session._on_audio(data)


@pytest.mark.parametrize("start_delay", [0.0, 0.1])
async def test_speech_that_comes_in_bursts_is_played_whole(make_harness, make_player, start_delay):
    harness = make_harness()
    player = make_player(harness, start_delay=start_delay)
    reply_id = await _start_reply(harness)

    # how a recorded reply came: more than 250 ms apart, each before the last was played
    bursts = [(0, 371), (425, 418), (371, 511), (244, 46), (265, 650), (481, 139)]
    await _send_audio(harness, *[(wait_ms, _sound(ms)) for wait_ms, ms in bursts])
    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(3)

    assert player.lengths() == [sum(ms for _, ms in bursts)]


async def test_output_that_starts_late_gets_no_silence_inside_speech(make_harness, make_player):
    harness = make_harness()
    player = make_player(harness, start_delay=0.1)
    reply_id = await _start_reply(harness)

    await _send_audio(harness, (0, _sound(40)), (200, _sound(40)), (100, _sound(40)))
    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(3)

    assert player.lengths() == [120]


async def test_speech_that_runs_dry_is_not_held_back_further(make_harness, make_player):
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)

    # 300 ms after all of the first was played
    await _send_audio(harness, (0, _sound(100)), (600, _sound(100)))
    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(3)

    assert player.heard == [[200, 300], [600, 700]]


async def test_reply_close_behind_another_has_a_cushion_of_its_own(make_harness, make_player):
    harness = make_harness()
    player = make_player(harness)
    first_id = await _start_reply(harness)
    await _send_audio(harness, (0, _sound(1000)))
    harness.done(first_id, _ANSWER)
    await _send_audio(harness, (1000, _silence(100)))

    second_id = await _start_reply(harness)
    await _send_audio(harness, (190, _sound(50)), (120, _sound(50)))
    harness.done(second_id, _ANSWER)
    await asyncio.sleep(3)

    assert player.lengths() == [1000, 100]


async def test_reply_after_discarded_speech_has_a_cushion(make_harness, make_player):
    harness = make_harness()
    player = make_player(harness)
    first_id = await _start_reply(harness)
    await _send_audio(harness, (0, _sound(1000)), (100, _silence(100)))
    harness.done(first_id, _ANSWER)
    await asyncio.sleep(0.2)
    # the framework stops a speech that is written out without telling the session
    player.clear()

    second_id = await _start_reply(harness)
    await _send_audio(harness, (150, _sound(50)), (120, _sound(50)))
    harness.done(second_id, _ANSWER)
    await asyncio.sleep(3)

    assert player.lengths() == [100, 100]


async def test_reply_after_an_interrupted_voice_sound_has_a_cushion(make_harness, make_player):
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
    await asyncio.sleep(3)

    assert player.lengths()[heard_before:] == [100]


@pytest.mark.parametrize("wait_ms", [20, 300])
async def test_reply_that_takes_over_a_sound_does_not_break_it(make_harness, make_player, wait_ms):
    harness = make_harness()
    player = make_player(harness)

    # the voice says "Okay", and the reply goes on from it without a pause
    await _send_audio(harness, (0, _sound(400)))
    reply_id = await _start_reply(harness)
    await _send_audio(harness, (wait_ms, _sound(400)))
    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(3)

    assert len(harness.generations) == 2
    assert player.lengths() == [800]


async def test_reply_that_takes_over_a_partly_dropped_sound_does_not_break_it(
    make_harness, make_player
):
    harness = make_harness(FakeLLMResponse(input="Greet.", content="Hi.", ttft=0.1, duration=0.1))
    player = make_player(harness)

    # the voice is in the middle of a sound when a reply is asked for; what comes before the
    # reply has text is dropped, and the rest of the sound belongs to the reply
    await _send_audio(harness, (0, _sound(200)))
    harness.session.generate_reply(instructions="Greet.")
    await _send_audio(harness, (50, _sound(46)), (150, _sound(100)))
    harness.done(harness.frames()[0]["reply_id"], "Hi.")
    await asyncio.sleep(3)

    assert player.heard == [[200, 500]]


class _TimedOutput(FakeAudioOutput):
    """An output of an ``AgentSession`` that notes when each stretch of sound is heard."""

    def __init__(self) -> None:
        super().__init__()
        self._ends_at = 0.0
        self.heard: list[list[int]] = []
        self.epoch = 0.0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        now = asyncio.get_running_loop().time() - self.epoch
        starts_at = max(now, self._ends_at)
        self._ends_at = starts_at + frame.duration
        if any(bytes(frame.data)):
            start, end = round(starts_at * 1000), round(self._ends_at * 1000)
            if self.heard and start - self.heard[-1][1] <= 1:
                self.heard[-1][1] = end
            else:
                self.heard.append([start, end])


class _WeatherAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="Answer.")

    @function_tool
    async def weather(self) -> str:
        """The weather."""
        return "12 degrees"


async def test_reply_to_a_tool_result_adds_no_silence_inside_a_sound(monkeypatch):
    async def _no_connection(self: ConverseSession) -> None:
        return None

    monkeypatch.setattr(ConverseSession, "_main_task", _no_connection)
    tool_call = llm.FunctionToolCall(name="weather", arguments="{}", call_id="c1")
    fake_llm = FakeLLM(
        fake_responses=[
            _response(_QUESTION, "Let me check.", tool_calls=[tool_call]),
            _response("12 degrees", "It is twelve degrees."),
        ]
    )
    model = ConverseModel(llm=fake_llm, api_key="test-key", http_session=MagicMock())
    output = _TimedOutput()
    interrupted_at: list[int] = []

    async with AgentSession(llm=model) as session:
        session.output.audio = output
        await session.start(_WeatherAgent())
        assert session._activity is not None
        rt_session = session._activity._rt_session
        assert isinstance(rt_session, ConverseSession)
        harness = _Harness(rt_session)
        interrupt = rt_session.interrupt

        def _interrupt() -> None:
            interrupted_at.append(round((asyncio.get_running_loop().time() - output.epoch) * 1000))
            interrupt()

        monkeypatch.setattr(rt_session, "interrupt", _interrupt)

        harness.committed(approved_eager_id=None)
        await _settle()
        first_id = harness.frames()[0]["reply_id"]
        harness.event("reply.started", reply_id=first_id, at_ms=1000)
        output.epoch = asyncio.get_running_loop().time()
        await _send_audio(harness, (0, _sound(100)), (240, _sound(100)))
        harness.done(first_id, "Let me check.")

        # all of it is played, then the framework asks for the reply to the tool result; the
        # sound goes on without a silence
        await asyncio.sleep(0.175)
        second_id = harness.frames()[0]["reply_id"]
        harness.event("reply.started", reply_id=second_id, at_ms=1415)
        await _send_audio(harness, (5, _sound(100)))
        harness.done(second_id, "It is twelve degrees.")
        await asyncio.sleep(1)

    # the framework interrupts the session first, though nothing is thrown away
    assert 400 <= interrupted_at[0] < 420
    assert output.heard == [[200, 400], [420, 520]]


class _ScriptedWebSocket:
    """A connection that starts the session, sends audio and is then lost."""

    close_code = None

    def __init__(self, *timeline: tuple[int, bytes]) -> None:
        self._events: list[tuple[int, dict[str, Any]]] = [(0, {"type": "session.started"})]
        for wait_ms, data in timeline:
            self._events.append((wait_ms, {"type": "audio", "data": data}))

    async def send_bytes(self, data: bytes) -> None:
        return None

    async def receive(self) -> Any:
        message = MagicMock()
        if not self._events:
            await asyncio.sleep(0.4)
            message.type = aiohttp.WSMsgType.CLOSED
            return message
        wait_ms, event = self._events.pop(0)
        await asyncio.sleep(wait_ms / 1000)
        message.type = aiohttp.WSMsgType.BINARY
        message.data = msgpack.packb(event)
        return message

    async def close(self) -> None:
        return None


async def test_sound_on_a_new_connection_has_a_cushion(monkeypatch):
    # the first connection is lost in the middle of a sound, the second starts with one
    connections = [
        _ScriptedWebSocket((100, _sound(300))),
        _ScriptedWebSocket((100, _sound(50)), (120, _sound(50))),
    ]

    async def _connect_ws(self: ConverseSession) -> Any:
        if not connections:
            raise APIStatusError("no more connections", status_code=400, retryable=False)
        return connections.pop(0)

    monkeypatch.setattr(ConverseSession, "_connect_ws", _connect_ws)
    model = ConverseModel(llm=FakeLLM(), api_key="test-key", http_session=MagicMock())
    session = model.session()
    player = _Player(session)
    await asyncio.sleep(10)
    await player.aclose()
    await session.aclose()

    assert player.lengths() == [300, 100]


async def test_speech_after_a_long_pause_has_a_cushion_again(make_harness, make_player):
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)

    # the reply waits for its LLM, and only the start of the silence is played
    pause = [(100, _silence(100))] * 8
    await _send_audio(harness, (0, _sound(100)), *pause, (100, _sound(50)), (120, _sound(50)))
    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(3)

    assert player.heard == [[200, 300], [1100, 1200]]


@pytest.mark.parametrize(("held_back_ms", "cushion_ms"), [(100, 100), (200, 200), (1000, 200)])
async def test_what_a_pause_held_back_is_put_back_up_to_the_cushion(
    make_harness, make_player, held_back_ms, cushion_ms
):
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)

    # 300 ms of the pause are played, the rest is held back; playout has run dry since
    await _send_audio(harness, (0, _sound(100)), *[(100, _silence(100))] * 3)
    await _send_audio(harness, (100, _silence(held_back_ms)), (300, _sound(100)))
    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(3)

    assert player.heard == [[200, 300], [700 + cushion_ms, 800 + cushion_ms]]


@pytest.mark.parametrize("pause_ms", [400, 500, 800])
async def test_pauses_keep_their_length_and_the_cushion(make_harness, make_player, pause_ms):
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
    await asyncio.sleep(3)

    assert player.lengths() == [100, 300, 300, 300]
    starts = [start for start, _ in player.heard]
    first = 300 + pause_ms
    assert starts == [200, *(first + n * (300 + pause_ms) for n in range(3))]


async def test_reply_without_a_cushion_gets_it_at_its_first_long_pause(make_harness, make_player):
    harness = make_harness()
    player = make_player(harness)
    # nobody hears this sound, and the reply goes on from it, so nothing is put in front
    await _send_audio(harness, (0, _sound(100)))
    await asyncio.sleep(0.1)
    harness.session.interrupt()
    player.clear()
    player.heard.clear()
    reply_id = await _start_reply(harness)

    pause = [(100, _silence(100))] * 5
    timeline = [(100, _sound(100)), *pause, (100, _sound(100)), *pause, (100, _sound(100))]
    await _send_audio(harness, *timeline)
    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(3)

    # the first pause is 200 ms longer, the next one is not
    assert player.heard == [[200, 300], [1000, 1100], [1600, 1700]]


async def test_pauses_that_arrive_at_once_are_not_made_longer(make_harness, make_player):
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)

    # Fish Audio catches up: three pauses of 600 ms, all within 0.5 seconds
    timeline: list[tuple[int, bytes]] = [(0, _sound(100))]
    for _ in range(3):
        timeline += [(20, _silence(100))] * 6 + [(20, _sound(100))]
    await _send_audio(harness, *timeline)
    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(3)

    assert player.heard == [[200 + 600 * n, 300 + 600 * n] for n in range(4)]


@pytest.mark.parametrize("silence", ["none", "in the same message", "in its own message"])
async def test_only_a_silent_message_earns_the_next_reply_a_cushion(
    make_harness, make_player, silence
):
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
    await asyncio.sleep(3)

    # the plugin doesn't know that a second of speech is still to be played
    assert player.lengths() == (
        [1000, 50] if silence == "in its own message" else [1050 + len(lead_in) // 48]
    )


async def test_empty_audio_does_not_end_a_sound(make_harness, make_player):
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)
    await _send_audio(harness, (0, _sound(100)))
    harness.done(reply_id, _ANSWER)

    reply_id = await _start_reply(harness)
    await _send_audio(harness, (0, b""), (0, _sound(100)))
    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(3)

    assert player.heard == [[200, 400]]


async def test_short_pause_is_not_made_longer(make_harness, make_player):
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)

    pause = [(100, _silence(100))] * 2
    await _send_audio(harness, (0, _sound(100)), *pause, (100, _sound(100)))
    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(3)

    assert player.heard == [[200, 300], [500, 600]]


async def test_pauses_that_are_played_do_not_add_up_to_a_delay(make_harness, make_player):
    harness = make_harness()
    player = make_player(harness)
    reply_id = await _start_reply(harness)

    # all of each pause is forwarded, so playout never gets ahead of Fish Audio
    timeline: list[tuple[int, bytes]] = [(0, _sound(100))]
    for _ in range(5):
        timeline += [(100, _silence(186)), (186, _silence(186)), (186, _sound(100))]
    await _send_audio(harness, *timeline)
    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(3)

    assert player.heard == [[200 + 472 * n, 300 + 472 * n] for n in range(6)]


async def test_push_audio_resamples_to_the_session_rate(make_harness):
    harness = make_harness()

    frame = rtc.AudioFrame(
        data=bytes(48000 * 2 // 10), sample_rate=48000, num_channels=1, samples_per_channel=4800
    )
    for _ in range(2):
        harness.session.push_audio(frame)

    buffered_ms = len(harness.session._input_buf) / 2 / SAMPLE_RATE * 1000
    assert 150 <= buffered_ms <= 200


async def test_caller_audio_is_never_held_for_long(make_harness):
    harness = make_harness()

    frame = rtc.AudioFrame(
        data=bytes(SAMPLE_RATE * 2 // 10),
        sample_rate=SAMPLE_RATE,
        num_channels=1,
        samples_per_channel=SAMPLE_RATE // 10,
    )
    for _ in range(20):
        harness.session.push_audio(frame)

    # old caller audio is dropped: Fish Audio would hear the caller that much late
    buffered_ms = len(harness.session._input_buf) / 2 / SAMPLE_RATE * 1000
    assert buffered_ms == 300

    harness.event("session.started", session_id="s1", limits={}, text_rules={})
    assert len(harness.session._input_buf) == 0


async def test_resumed_reply_that_stops_early_stops_its_writer(make_harness):
    harness = make_harness()

    async def _writer() -> Any:
        yield _ANSWER
        await asyncio.Future()

    harness.session.say(_writer())
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    first = harness.session._replies[reply_id]
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")
    harness.event("turn.dropped", reason="nonuser")
    resumed_id = harness.frames()[0]["reply_id"]

    # Fish Audio stops the resumed reply by itself: it is not picked up a second time
    harness.done(resumed_id, " Anything", " else?", status="partial")
    await _settle()

    assert harness.frames() == []
    assert first.llm_task is not None
    assert first.llm_task.cancelled()


def _caller_audio(duration_ms: int, sample: int) -> rtc.AudioFrame:
    samples = SAMPLE_RATE * duration_ms // 1000
    data = sample.to_bytes(2, "little", signed=True) * samples
    return rtc.AudioFrame(
        data=data, sample_rate=SAMPLE_RATE, num_channels=1, samples_per_channel=samples
    )


async def test_late_caller_audio_does_not_delay_the_caller_for_good(make_harness):
    harness = make_harness()
    session = harness.session
    silence = bytes(_FRAME_BYTES)

    # three frames arrive late, so three ticks send silence and the audio waits behind them
    for _ in range(3):
        assert session._take_caller_audio() == [silence]
    session.push_audio(_caller_audio(60, 1))

    sent = 0
    for _ in range(100):
        session.push_audio(_caller_audio(20, 1))
        sent += len(session._take_caller_audio())

    # extra frames were sent until only the cushion was left waiting
    assert sent == 102
    assert len(session._input_buf) == _FRAME_BYTES


async def test_caller_audio_in_large_frames_is_sent_without_gaps(make_harness):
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

    assert gaps == 0
    assert len(session._input_buf) <= 3 * _FRAME_BYTES


async def test_commit_audio_warns_that_it_does_nothing(make_harness, caplog):
    harness = make_harness()

    with caplog.at_level("WARNING"):
        harness.session.commit_audio()

    assert "commit_user_turn() has no effect" in caplog.text


# ---------------------------------------------------------------------------
# say, context, options
# ---------------------------------------------------------------------------


async def test_say_speaks_the_text_as_given(make_harness):
    harness = make_harness()

    generation = await harness.session.say("Please hold.")
    await _settle()

    assert generation.user_initiated is True
    frames = harness.frames()
    assert _reply_text(frames) == "Please hold."
    assert frames[-1]["last"] is True


async def test_say_with_a_failing_text_source_still_ends(make_harness):
    harness = make_harness()
    errors: list[llm.RealtimeModelError] = []
    harness.session.on("error", errors.append)

    async def _text():
        yield "Please "
        raise RuntimeError("the text source broke")

    await harness.session.say(_text())
    await _settle()

    frames = harness.frames()
    assert _reply_text(frames) == "Please "
    # the reply is closed off, so Fish Audio finishes it and the generation can end
    assert frames[-1]["last"] is True
    assert len(errors) == 1
    assert errors[0].recoverable is True


async def test_generate_reply_follows_its_instructions(make_harness):
    harness = make_harness(_response("Greet the user.", "Hello there."))

    await harness.session.update_instructions("You are a baker.")
    await harness.session.generate_reply(instructions="Greet the user.")
    await _settle()

    assert _reply_text(harness.frames()) == "Hello there."


async def test_update_chat_ctx_keeps_what_the_framework_has_not_seen(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.done(reply_id, _ANSWER)

    # built before the reply ended: it has the user turn but not the reply
    stale = llm.ChatContext.empty()
    stale.items.append(harness.session.chat_ctx.items[0])
    await harness.session.update_chat_ctx(stale)
    assert [item.role for item in harness.session.chat_ctx.items] == ["user", "assistant"]

    # once the framework has sent the reply back, removing it removes it
    await harness.session.update_chat_ctx(harness.session.chat_ctx)
    await harness.session.update_chat_ctx(stale)
    assert [item.role for item in harness.session.chat_ctx.items] == ["user"]


async def test_update_chat_ctx_that_replaces_the_conversation_keeps_nothing(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER), _response("Transfer me.", "One moment."))

    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.done(reply_id, _ANSWER)
    await harness.session.update_chat_ctx(harness.session.chat_ctx)

    harness.committed("Transfer me.", approved_eager_id=None, turn_id="t1")
    await _settle()

    # a handoff moments later: the next agent starts from its own context
    fresh = llm.ChatContext.empty()
    fresh.add_message(role="assistant", content="You are through to billing.")
    await harness.session.update_chat_ctx(fresh)

    items = harness.session.chat_ctx.items
    assert len(items) == 1
    assert items[0].text_content == "You are through to billing."


async def test_agent_starting_on_the_session_does_not_inherit_the_first_turn(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    # the first turn of the call: the framework has not sent a context back yet
    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.done(reply_id, _ANSWER)
    await _settle()
    assert len(harness.session.chat_ctx.items) == 2

    # a handoff moments later to an agent with an empty context
    await harness.session._update_session(chat_ctx=llm.ChatContext.empty())

    assert harness.session.chat_ctx.items == []


async def test_update_chat_ctx_can_drop_old_turns(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    harness.eager()
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.committed()
    harness.done(reply_id, _ANSWER)
    await asyncio.sleep(10)

    # the turn is no longer new, so a summary that leaves it out replaces it
    summary = llm.ChatContext.empty()
    summary.add_message(role="assistant", content="They asked about opening hours.")
    await harness.session.update_chat_ctx(summary)

    items = harness.session.chat_ctx.items
    assert len(items) == 1
    assert items[0].text_content == "They asked about opening hours."


async def test_update_chat_ctx_keeps_system_messages(make_harness):
    harness = make_harness()

    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="system", content="The caller is a returning customer.")
    await harness.session.update_chat_ctx(chat_ctx)

    assert harness.session.chat_ctx.items[0].role == "system"


async def test_session_start_frame(make_harness):
    harness = make_harness(voice="voice-id", own_speech="quiet", eager_turns=False)

    frame = harness.session._session_start_frame()

    assert frame["type"] == "session.start"
    assert frame["voice"] == {"reference_id": "voice-id"}
    assert frame["audio"]["sample_rate"] == SAMPLE_RATE
    assert frame["turns"]["eager"] is False
    assert frame["turns"]["speech_started"] is True
    assert frame["own_speech"] == "quiet"
    assert "backchannel" not in frame


async def test_session_start_frame_carries_backchannel_strength(make_harness):
    harness = make_harness(backchannel_strength=2)

    frame = harness.session._session_start_frame()

    assert frame["backchannel"] == {"strength": 2}


async def test_session_start_frame_carries_language(make_harness):
    harness = make_harness(language="de")

    frame = harness.session._session_start_frame()

    assert frame["language"] == "de"


async def test_session_start_frame_leaves_language_to_fish_audio(make_harness):
    harness = make_harness()

    frame = harness.session._session_start_frame()

    assert "language" not in frame


def test_backchannel_strength_out_of_range_is_rejected():
    with pytest.raises(ValueError):
        ConverseModel(llm=FakeLLM(), api_key="test", backchannel_strength=11)


def test_playback_delay_out_of_range_is_rejected():
    with pytest.raises(ValueError):
        ConverseModel(llm=FakeLLM(), api_key="test", playback_delay_ms=2001)


def test_model_is_named_after_live_3():
    model = ConverseModel(llm=FakeLLM(), api_key="test")

    assert model.model == "live-3"


async def test_reply_written_before_the_session_starts_is_sent_once_it_does(make_harness):
    harness = make_harness()
    harness.session._connected = False

    await harness.session.say("Hello.")
    await _settle()
    assert harness.frames() == []

    harness.event("session.started", session_id="s1", limits={}, text_rules={})
    assert _reply_text(harness.frames()) == "Hello."


def test_split_utf8_respects_the_byte_limit():
    pieces = _split_utf8("héllo wörld", 4)

    assert "".join(pieces) == "héllo wörld"
    for piece in pieces:
        assert len(piece.encode("utf-8")) <= 4


def test_text_rules_prompt_follows_the_session_rules():
    prompt = _text_rules_prompt({"numbers": "spoken", "ack_in_t": False, "avoid": ["colon"]})

    assert "spoken words" in prompt
    assert "acknowledgement" in prompt
    assert "colon" in prompt
    assert "semicolons" not in prompt


# ---------------------------------------------------------------------------
# connection
# ---------------------------------------------------------------------------


def _connecting_session(monkeypatch: pytest.MonkeyPatch, run_connection: Any) -> ConverseSession:
    monkeypatch.setattr(ConverseSession, "_run_connection", run_connection)
    conn_options = APIConnectOptions(max_retry=2, retry_interval=0.5)
    model = ConverseModel(
        llm=FakeLLM(), api_key="test-key", http_session=MagicMock(), conn_options=conn_options
    )
    return model.session()


class _StalledWebSocket:
    """A connection that starts the session and then stops taking writes."""

    close_code = None

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.stalled = asyncio.Event()
        self._started = False

    async def send_bytes(self, data: bytes) -> None:
        frame = msgpack.unpackb(data)
        if frame["type"] == "audio":
            self.stalled.set()
            await asyncio.Future()
        self.sent.append(frame)

    async def receive(self) -> Any:
        if self._started:
            await asyncio.Future()
        self._started = True
        message = MagicMock()
        message.type = aiohttp.WSMsgType.BINARY
        message.data = msgpack.packb({"type": "session.started", "session_id": "s1"})
        return message

    async def close(self) -> None:
        return None


async def test_caller_audio_does_not_pile_up_behind_a_stalled_connection(monkeypatch):
    ws = _StalledWebSocket()

    async def _connect_ws(self: ConverseSession) -> Any:
        return ws

    monkeypatch.setattr(ConverseSession, "_connect_ws", _connect_ws)
    model = ConverseModel(llm=FakeLLM(), api_key="test-key", http_session=MagicMock())
    session = model.session()

    await ws.stalled.wait()
    # two seconds of the caller talking while nothing can be written
    await asyncio.sleep(2)

    send_ch = session._send_ch
    assert send_ch is not None
    waiting = 0
    while True:
        try:
            frame = send_ch.recv_nowait()
        except ChanEmpty:
            break
        if frame["type"] == "audio":
            waiting += 1
    # 300 ms of audio at most, one frame of it already handed to the connection
    assert waiting == _MAX_UNSENT_AUDIO_FRAMES - 1

    await session.aclose()


async def test_session_survives_any_number_of_dropped_connections(monkeypatch):
    connections = 0

    async def _run_connection(self: ConverseSession) -> None:
        nonlocal connections
        connections += 1
        self._handle_event({"type": "session.started", "session_id": f"s{connections}"})
        await asyncio.sleep(6)
        raise APIConnectionError("Fish Audio closed the session")

    session = _connecting_session(monkeypatch, _run_connection)
    errors: list[llm.RealtimeModelError] = []
    reconnects: list[object] = []
    session.on("error", errors.append)
    session.on("session_reconnected", reconnects.append)

    await asyncio.sleep(60)

    # each connection worked for a while, so each drop gets a fresh set of retries
    assert connections > 4
    for error in errors:
        assert error.recoverable is True
    # the event follows the new session, not the loss of the old one
    assert len(reconnects) == connections - 1
    await session.aclose()


async def test_session_ended_as_soon_as_it_starts_is_not_retried_forever(monkeypatch):
    connections = 0

    async def _run_connection(self: ConverseSession) -> None:
        nonlocal connections
        connections += 1
        self._handle_event({"type": "session.started", "session_id": f"s{connections}"})
        self._handle_event(
            {"type": "error", "code": "internal", "message": "boom", "recoverable": False}
        )
        raise APIConnectionError("Fish Audio closed the session")

    session = _connecting_session(monkeypatch, _run_connection)
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)

    await asyncio.sleep(60)

    # the first attempt and its two retries
    assert connections == 3
    assert errors[-1].recoverable is False
    with pytest.raises(llm.RealtimeError):
        await session.say("Still there?")
    await session.aclose()


async def test_refused_session_fails_for_good(monkeypatch):
    async def _run_connection(self: ConverseSession) -> None:
        raise APIStatusError("Fish Audio refused the session", status_code=4400, retryable=False)

    session = _connecting_session(monkeypatch, _run_connection)
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)

    # asked for before the refusal is known
    greeting = session.say("Hello.")
    await asyncio.sleep(1)

    assert len(errors) == 1
    assert errors[0].recoverable is False
    # nothing asked for afterwards is left waiting
    with pytest.raises(llm.RealtimeError):
        await session.say("Still there?")
    generation = await greeting
    assert await _collect(generation.message_stream) == []
    await session.aclose()
