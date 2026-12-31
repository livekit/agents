from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

import aiohttp
import msgpack
import pytest

import livekit.agents as agents
from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError, llm, utils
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


class _Call:
    """An ``AgentSession`` on a session with no connection."""

    def __init__(self, session: agents.AgentSession, prompts: list[list[str | None]]) -> None:
        self.session = session
        self.prompts = prompts
        """The conversation each request to the LLM had, without the instructions."""
        activity = session._activity
        assert activity is not None and isinstance(activity._rt_session, ConverseSession)
        self.harness = _Harness(activity._rt_session)

    async def speak(self) -> str:
        """Have Fish Audio start on the reply just asked for, and return its ID."""
        await _settle()
        reply_id = self.harness.frames()[0]["reply_id"]
        self.harness.event("reply.started", reply_id=reply_id, at_ms=1000)
        return reply_id


@pytest.fixture
async def start_call(monkeypatch: pytest.MonkeyPatch):
    async def _no_connection(self: ConverseSession) -> None:
        return None

    monkeypatch.setattr(ConverseSession, "_main_task", _no_connection)
    sessions: list[agents.AgentSession] = []

    async def _start(
        *responses: FakeLLMResponse,
        agent: agents.Agent | None = None,
        audio_output: FakeAudioOutput | None = None,
    ) -> _Call:
        fake_llm = FakeLLM(fake_responses=list(responses))
        prompts: list[list[str | None]] = []
        chat = fake_llm.chat

        def _chat(*, chat_ctx: llm.ChatContext, **kwargs: Any) -> Any:
            messages = [item for item in chat_ctx.items if item.type == "message"]
            prompts.append([item.text_content for item in messages if item.role != "system"])
            return chat(chat_ctx=chat_ctx, **kwargs)

        monkeypatch.setattr(fake_llm, "chat", _chat)
        model = ConverseModel(llm=fake_llm, api_key="test-key", http_session=MagicMock())
        session = agents.AgentSession(llm=model)
        sessions.append(session)
        session.output.audio = audio_output or FakeAudioOutput()
        await session.start(agent or agents.Agent(instructions="Front desk."))
        return _Call(session, prompts)

    yield _start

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


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("nothing", []),
        # it leaves out the question the reply answers, so the answer is left out too
        ("an older part", ["Good morning."]),
        # copied before the framework recorded the reply
        ("all up to the reply", ["Good morning.", _QUESTION, _HEARD]),
        # it has the reply as far as it was known then: "We open"
        ("all with the reply", ["Good morning.", _QUESTION, _HEARD]),
    ],
)
async def test_next_agent_gets_the_last_words_only_with_their_conversation(
    start_call, given, expected
):
    older = llm.ChatContext.empty()
    older.add_message(role="user", content="Good morning.")
    call = await start_call(
        _response(_QUESTION, _ANSWER),
        _response("Hello?", "Billing here."),
        agent=agents.Agent(instructions="Front desk.", chat_ctx=older),
    )
    contexts = {"nothing": llm.ChatContext.empty(), "an older part": older.copy()}

    call.harness.committed(approved_eager_id=None)
    reply_id = await call.speak()
    contexts["all up to the reply"] = call.session.current_agent.chat_ctx.copy()
    call.harness.session._on_audio(_sound(600))
    call.harness.event("reply.progress", reply_id=reply_id, spoken_chars=len("We open"))
    await _settle()
    call.session.interrupt()
    await _settle()
    contexts["all with the reply"] = call.session.current_agent.chat_ctx.copy()

    # the call is handed over before Fish Audio reports all that was heard
    call.session.update_agent(agents.Agent(instructions="Billing.", chat_ctx=contexts[given]))
    await _settle()
    call.harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="client")
    call.harness.committed("Hello?", approved_eager_id=None, turn_id="t1")
    await _settle()

    assert call.prompts[-1] == [*expected, "Hello?"]


@pytest.mark.parametrize("copied", [False, True])
async def test_next_agent_gets_the_last_words_of_a_greeting_only_with_the_greeting(
    start_call, copied
):
    call = await start_call(_response("Hello?", "Billing here."))
    # nothing came before the greeting that could tell where it belongs
    call.session.say(_ANSWER)
    reply_id = await call.speak()
    call.harness.session._on_audio(_sound(600))
    call.harness.event("reply.progress", reply_id=reply_id, spoken_chars=len("We open"))
    await _settle()
    call.session.interrupt()
    await _settle()

    chat_ctx = llm.ChatContext.empty()
    if copied:
        chat_ctx = call.session.current_agent.chat_ctx.copy()
    call.session.update_agent(agents.Agent(instructions="Billing.", chat_ctx=chat_ctx))
    await _settle()
    call.harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="client")
    call.harness.committed("Hello?", approved_eager_id=None, turn_id="t1")
    await _settle()

    assert call.prompts[-1] == ([_HEARD, "Hello?"] if copied else ["Hello?"])


async def _reply_cut_short(call: Any) -> str:
    """Interrupt a reply once "We open" was heard. Fish Audio has not reported all of it yet."""
    call.harness.committed(approved_eager_id=None)
    reply_id = await call.speak()
    call.harness.session._on_audio(_sound(600))
    call.harness.event("reply.progress", reply_id=reply_id, spoken_chars=len("We open"))
    await _settle()
    call.session.interrupt()
    await _settle()
    return reply_id


def _replaced(
    chat_ctx: llm.ChatContext, content: list[Any] | None, *, role: str = "assistant"
) -> llm.ChatContext:
    """The conversation with another content in its last reply, or without that reply."""
    edited = chat_ctx.copy()
    for index in reversed(range(len(edited.items))):
        item = edited.items[index]
        if isinstance(item, llm.ChatMessage) and item.role == "assistant":
            edited.items[index : index + 1] = (
                []
                if content is None
                else [item.model_copy(update={"content": content, "role": role})]
            )
            return edited
    raise AssertionError("the conversation has no reply")


@pytest.mark.parametrize("agent_changes", [False, True])
@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        (lambda _: llm.ChatContext.empty(), []),
        (lambda ctx: _replaced(ctx, None), [_QUESTION]),
        (lambda ctx: _replaced(ctx, ["[redacted]"]), [_QUESTION, "[redacted]"]),
        (lambda ctx: _replaced(ctx, ["We open", "at ten."]), [_QUESTION, "We open\nat ten."]),
        (lambda ctx: _replaced(ctx, [" We open"]), [_QUESTION, " We open"]),
        (lambda ctx: _replaced(ctx, ["We open"], role="user"), [_QUESTION, "We open"]),
        # sent back as it is, it is not an edit
        (lambda ctx: ctx, [_QUESTION, _HEARD]),
    ],
    ids=["cleared", "removed", "redacted", "extended", "spaced", "user's", "unchanged"],
)
async def test_heard_text_leaves_what_the_app_changed(start_call, agent_changes, edit, expected):
    call = await start_call(_response(_QUESTION, _ANSWER), _response("Hello?", "Yes?"))
    reply_id = await _reply_cut_short(call)

    # the app has the reply as far as it was known then, and changes it before the rest is known
    chat_ctx = call.session.current_agent.chat_ctx.copy()
    if agent_changes:
        call.session.update_agent(agents.Agent(instructions="Billing.", chat_ctx=chat_ctx))
        await _settle()
    else:
        await call.session.current_agent.update_chat_ctx(chat_ctx)
    await call.session.current_agent.update_chat_ctx(edit(chat_ctx))
    call.harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="client")
    call.harness.committed("Hello?", approved_eager_id=None, turn_id="t1")
    await _settle()

    assert call.prompts[-1] == [*expected, "Hello?"]


@pytest.mark.parametrize("agent_changes", [False, True])
async def test_first_conversation_sent_back_can_already_be_changed(start_call, agent_changes):
    call = await start_call(_response(_QUESTION, _ANSWER), _response("Hello?", "Yes?"))
    reply_id = await _reply_cut_short(call)

    chat_ctx = _replaced(call.session.current_agent.chat_ctx, ["[redacted]"])
    if agent_changes:
        call.session.update_agent(agents.Agent(instructions="Billing.", chat_ctx=chat_ctx))
        await _settle()
    else:
        await call.session.current_agent.update_chat_ctx(chat_ctx)
    call.harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="client")
    call.harness.committed("Hello?", approved_eager_id=None, turn_id="t1")
    await _settle()

    assert call.prompts[-1] == [_QUESTION, "[redacted]", "Hello?"]


@pytest.mark.parametrize(
    ("given_back", "expected"), [(False, [_QUESTION]), (True, [_QUESTION, _HEARD])]
)
async def test_reply_the_app_removed_stays_out_across_handoffs(start_call, given_back, expected):
    call = await start_call(_response(_QUESTION, _ANSWER), _response("Hello?", "Yes?"))
    reply_id = await _reply_cut_short(call)
    chat_ctx = call.session.current_agent.chat_ctx.copy()
    call.session.update_agent(agents.Agent(instructions="Billing.", chat_ctx=chat_ctx))
    await _settle()
    await call.session.current_agent.update_chat_ctx(_replaced(chat_ctx, None))

    # the next agent starts from what is left, or from a copy that still has the reply
    given = chat_ctx if given_back else call.session.current_agent.chat_ctx.copy()
    call.session.update_agent(agents.Agent(instructions="Sales.", chat_ctx=given))
    await _settle()
    call.harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="client")
    call.harness.committed("Hello?", approved_eager_id=None, turn_id="t1")
    await _settle()

    assert call.prompts[-1] == [*expected, "Hello?"]


@pytest.mark.parametrize("had_it", ["this agent", "the agent before"])
async def test_reply_left_out_of_a_handoff_does_not_come_back(start_call, had_it):
    call = await start_call(_response(_QUESTION, _ANSWER), _response("Hello?", "Yes?"))
    reply_id = await _reply_cut_short(call)
    chat_ctx = call.session.current_agent.chat_ctx.copy()
    if had_it == "this agent":
        await call.session.current_agent.update_chat_ctx(chat_ctx)
    else:
        call.session.update_agent(agents.Agent(instructions="Billing.", chat_ctx=chat_ctx))
        await _settle()

    # the question stays, so only the missing reply tells that it was taken out
    given = _replaced(chat_ctx, None)
    call.session.update_agent(agents.Agent(instructions="Sales.", chat_ctx=given))
    await _settle()
    call.harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="client")
    call.harness.committed("Hello?", approved_eager_id=None, turn_id="t1")
    await _settle()

    assert call.prompts[-1] == [_QUESTION, "Hello?"]


async def test_conversation_the_app_sends_later_is_taken_as_it_is(start_call):
    call = await start_call(_response(_QUESTION, _ANSWER), _response("Hello?", "Yes?"))
    reply_id = await _reply_cut_short(call)
    chat_ctx = call.session.current_agent.chat_ctx.copy()
    call.session.update_agent(agents.Agent(instructions="Billing.", chat_ctx=chat_ctx))
    await _settle()
    call.harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="client")
    assert call.harness.session.chat_ctx.items[-1].text_content == _HEARD

    # the framework's own record is not changed, so sending it back brings the short text back
    await call.session.current_agent.update_chat_ctx(call.session.current_agent.chat_ctx.copy())
    call.harness.committed("Hello?", approved_eager_id=None, turn_id="t1")
    await _settle()

    assert call.prompts[-1] == [_QUESTION, "We open", "Hello?"]


async def test_context_update_during_a_greeting_keeps_the_greeting(start_call):
    call = await start_call(_response("Hello?", "Yes?"))
    call.session.say(_ANSWER)
    reply_id = await call.speak()

    # the same agent goes on, so its reply belongs to whatever the conversation is now
    await call.session.current_agent.update_chat_ctx(llm.ChatContext.empty())
    call.harness.done(reply_id, _ANSWER)
    call.harness.committed("Hello?", approved_eager_id=None)
    await _settle()

    assert call.prompts[-1] == [_ANSWER, "Hello?"]


async def test_heard_text_completes_the_message_the_framework_recorded(make_harness):
    harness = make_harness(_response(_QUESTION, _ANSWER))

    harness.committed(approved_eager_id=None)
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.session.interrupt()
    recorded = llm.ChatMessage(
        id=harness.session._replies[reply_id].message_id,
        role="assistant",
        content=["We open"],
        interrupted=True,
        metrics={"playback_latency": 0.1},
    )
    chat_ctx = harness.session.chat_ctx
    chat_ctx.items.append(recorded)
    call = llm.FunctionCall(call_id="c1", name="look_up", arguments="{}")
    chat_ctx.items.append(call)
    await harness.session.update_chat_ctx(chat_ctx)
    harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="client")

    # in the same place, with what the framework knows about it
    items = harness.session.chat_ctx.items
    assert [item.id for item in items] == [items[0].id, recorded.id, call.id]
    assert items[1].text_content == _HEARD
    assert items[1].interrupted is True
    assert items[1].metrics == recorded.metrics
    # the framework's own message is not touched
    assert recorded.text_content == "We open"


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
