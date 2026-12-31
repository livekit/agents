from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from typing import Any
from unittest.mock import MagicMock

import aiohttp
import msgpack
import pytest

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
        await asyncio.sleep(0.02)
    session.push_audio(_caller_audio(60, 1))

    sent = 0
    for _ in range(100):
        session.push_audio(_caller_audio(20, 1))
        sent += len(session._take_caller_audio())
        await asyncio.sleep(0.02)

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
        await asyncio.sleep(0.02)

    assert gaps == 0
    assert len(session._input_buf) <= 3 * _FRAME_BYTES


async def test_caller_audio_on_time_is_sent_one_frame_every_tick(make_harness, monkeypatch):
    with monkeypatch.context() as patch:
        sent = _Sent(make_harness, patch)
        for word in range(500):
            sent.say(20, word)
            assert sent.tick() == [_caller_audio(20, word + 1).data.tobytes()]


async def test_time_the_sent_audio_reaches_does_not_drift(make_harness, monkeypatch):
    with monkeypatch.context() as patch:
        sent = _Sent(make_harness, patch)
        started_at = sent.session._input_sent_until
        for word in range(500):
            sent.say(20, word)
            sent.tick()
        # over a long call the smallest error in each frame adds up
        assert sent.session._input_sent_until - started_at == pytest.approx(10.0, abs=1e-6)


async def test_silence_sent_for_late_audio_is_taken_back(make_harness, monkeypatch):
    silence = bytes(_FRAME_BYTES)

    with monkeypatch.context() as patch:
        sent = _Sent(make_harness, patch)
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


class _Sent:
    """What a session sends when its ticks come on time, against what the caller said."""

    def __init__(self, make_harness: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        self.said = bytearray()
        self.heard = bytearray()
        self.most_ahead_ms = 0
        self._ticks = 0
        self._sent_frames = 0
        # the clock is set by hand, before the session reads it: every tick is exactly on time
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        monkeypatch.setattr(loop, "time", lambda: started_at + self._ticks * 0.02)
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
        return frames


@pytest.mark.parametrize("gaps", _ROOM_ARRIVALS, ids=["room0", "room1"])
async def test_caller_audio_of_a_real_room_is_sent_whole_and_in_time(
    make_harness, monkeypatch, gaps
):
    with monkeypatch.context() as patch:
        sent = _Sent(make_harness, patch)
        # again and again, so that what is ahead has time to add up
        for word, ticks in enumerate(gaps * 3):
            sent.say(50, word)
            for _ in range(int(ticks, 36)):
                sent.tick()

    # Fish Audio reads at the pace of speech: what is ahead of it for good is delay for good
    assert sent.most_ahead_ms <= 300
    # every word once and in order
    assert sent.heard + sent.session._input_buf == sent.said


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


class _SlowWebSocket(_StalledWebSocket):
    """A connection that takes some writes late, and keeps the audio sent, and when."""

    def __init__(self) -> None:
        super().__init__()
        self.audio: list[tuple[float, bytes]] = []
        self.slow_writes: list[float] = []
        self.started_at = 0.0

    async def receive(self) -> Any:
        message = await super().receive()
        self.started_at = asyncio.get_running_loop().time()
        return message

    async def send_bytes(self, data: bytes) -> None:
        now = asyncio.get_running_loop().time()
        if self.slow_writes and now >= self.slow_writes[0]:
            del self.slow_writes[0]
            await asyncio.sleep(0.501)
        frame = msgpack.unpackb(data)
        if frame["type"] == "audio":
            self.audio.append((asyncio.get_running_loop().time(), frame["data"]))


@pytest.fixture
async def slow_call(monkeypatch: pytest.MonkeyPatch):
    """A connected session, its connection, and a function that keeps the event loop busy."""
    clock = getattr(asyncio.get_running_loop(), "_virtual_clock", None)
    if clock is None:
        pytest.skip("audio at exact times needs the virtual clock")
    ws = _SlowWebSocket()

    async def _connect_ws(self: ConverseSession) -> Any:
        return ws

    monkeypatch.setattr(ConverseSession, "_connect_ws", _connect_ws)
    model = ConverseModel(llm=FakeLLM(), api_key="test-key", http_session=MagicMock())
    session = model.session()
    try:
        while not session._connected:
            await asyncio.sleep(0.02)
        yield session, ws, clock.advance
    finally:
        await session.aclose()


def _longest_wait(audio: list[tuple[float, bytes]], since: float, until: float) -> float:
    times = [since]
    for sent_at, _ in audio:
        if since < sent_at < until:
            times.append(sent_at)
    times.append(until)
    return max(after - before for before, after in zip(times, times[1:], strict=False))


async def test_caller_who_goes_quiet_after_slow_writes_gets_silence_at_once(slow_call):
    session, ws, _ = slow_call
    loop = asyncio.get_running_loop()
    ws.slow_writes = [loop.time() + 1, loop.time() + 4]

    for word in range(1, 301):
        session.push_audio(_caller_audio(20, word))
        await asyncio.sleep(0.02)
    quiet_at = loop.time()
    await asyncio.sleep(2)

    # the words came late but whole: catching up put nothing ahead of the clock
    heard = [data for _, data in ws.audio if data != bytes(_FRAME_BYTES)]
    assert heard == [_caller_audio(20, word).data.tobytes() for word in range(1, 301)]
    # Fish Audio closes a session that gets no audio, so the silence has to go on
    assert _longest_wait(ws.audio, quiet_at - 1, quiet_at + 2) <= 0.05


async def test_caller_who_goes_quiet_after_a_busy_event_loop_gets_silence_at_once(slow_call):
    session, ws, keep_busy = slow_call
    loop = asyncio.get_running_loop()

    said_at = loop.time()
    for word in range(1, 351):
        session.push_audio(_caller_audio(20, word))
        said_at += 0.02
        if word % 125 == 0:
            # nothing runs for 240 ms, so what the caller says meanwhile arrives all at once
            keep_busy(0.24)
        if said_at > loop.time():
            await asyncio.sleep(said_at - loop.time())
    quiet_at = loop.time()
    await asyncio.sleep(2)

    heard = [data for _, data in ws.audio if data != bytes(_FRAME_BYTES)]
    assert heard == [_caller_audio(20, word).data.tobytes() for word in range(1, 351)]
    assert _longest_wait(ws.audio, quiet_at - 1, quiet_at + 2) <= 0.05


async def _talk_with_a_fast_clock(
    slow_call: Any,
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
    session, ws, keep_busy = slow_call
    loop = asyncio.get_running_loop()
    pending = list(busy)
    drops: list[tuple[float, float]] = []
    interval = 0.05 / (1 + ppm / 1e6)
    skipped = since - 8
    started_at = ws.started_at - skipped

    async def _wait_until(moment: float) -> None:
        if started_at + moment > loop.time():
            await asyncio.sleep(started_at + moment - loop.time())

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
            keep_busy(duration)
        await _wait_until(due)
        frame = _caller_audio(50, 1)
        kept = len(session._input_buf) + frame.data.nbytes
        session.push_audio(frame)
        if dropped := kept - len(session._input_buf):
            drops.append((loop.time() - started_at, dropped / (SAMPLE_RATE * 2)))
    assert not pending, "the call ended before the event loop was kept busy"
    await asyncio.sleep(1)

    most_ahead = 0.0
    heard = 0
    for n, (sent_at, data) in enumerate(ws.audio, start=1):
        most_ahead = max(most_ahead, n * 0.02 - (sent_at - ws.started_at))
        if data != bytes(_FRAME_BYTES):
            heard += len(data)
    # nothing is lost anywhere else on the way: a part of a frame may still wait at the end
    said = len(arrivals) * 0.05
    lost = sum(amount for _, amount in drops)
    waiting = len(session._input_buf) / (SAMPLE_RATE * 2)
    assert heard / (SAMPLE_RATE * 2) + waiting + lost == pytest.approx(said, abs=1e-6)
    return most_ahead, drops


@pytest.mark.parametrize(
    "ppm,since,until,drops_at",
    [
        (200, 1795, 1800, []),
        (500, 1079, 1101, [1080.06, 1100.0]),
        (1000, 539, 561, [540.06, 550.0, 560.04]),
    ],
)
async def test_caller_with_a_fast_clock_loses_only_what_does_not_fit(
    slow_call, ppm, since, until, drops_at
):
    most_ahead, drops = await _talk_with_a_fast_clock(slow_call, ppm=ppm, since=since, until=until)

    assert most_ahead <= 0.301
    # the room ahead and the input buffer take the first 540 ms gained, then the rest goes 10 ms
    # at a time: in half an hour nothing at +200 ppm, 360 ms at +500 and 1260 ms at +1000
    assert [at for at, _ in drops] == pytest.approx(drops_at, abs=0.01)
    assert all(amount == pytest.approx(0.01) for _, amount in drops)


async def test_known_limit_short_stalls_with_a_fast_clock_reach_380_ms_ahead(slow_call):
    # each overdue tick sends its frame, on top of the extra one the first of them saw room for
    busy = [(400.055 + 2 * n, 0.1) for n in range(6)]
    most_ahead, drops = await _talk_with_a_fast_clock(
        slow_call, ppm=1000, since=399, until=412, first=0.02, busy=busy
    )

    assert most_ahead == pytest.approx(0.38, abs=0.001)
    assert drops == []


async def test_known_limit_busy_event_loop_costs_a_caller_with_a_fast_clock_30_ms(slow_call):
    # the input buffer is nearly full when nothing runs for 240 ms, and what the caller says
    # meanwhile arrives all at once
    most_ahead, drops = await _talk_with_a_fast_clock(
        slow_call, ppm=200, since=1789, until=1792, first=0.02, busy=[(1790.005, 0.24)]
    )

    assert sum(amount for _, amount in drops) == pytest.approx(0.03, abs=1e-6)
    assert all(1790 < at < 1791 for at, _ in drops)
    assert most_ahead <= 0.301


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
