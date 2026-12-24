from __future__ import annotations

import asyncio
import dataclasses
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import msgpack
import pytest

from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    LanguageCode,
    inference,
    llm,
    stt,
    utils,
)
from livekit.agents.metrics import STTMetrics
from livekit.agents.types import TimedString
from livekit.agents.utils.aio.channel import ChanEmpty
from livekit.plugins import fishaudio
from livekit.plugins.fishaudio.realtime import ConverseModel, ConverseSession, turn_transcriber
from livekit.plugins.fishaudio.realtime.converse_model import (
    _FRAME_BYTES,
    _MAX_UNSENT_AUDIO_FRAMES,
    SAMPLE_RATE,
    _split_utf8,
    _text_rules_prompt,
)

from .fake_llm import FakeLLM, FakeLLMResponse
from .fake_stt import FakeRecognizeStream, FakeSTT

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
# transcribing with another stt
# ---------------------------------------------------------------------------


class _WordStream(FakeRecognizeStream):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.failure = asyncio.Event()

    async def _run(self) -> None:
        self.failure.clear()
        reading = asyncio.create_task(_collect(self._input_ch))
        await self.failure.wait()
        await utils.aio.cancel_and_wait(reading)
        raise APIConnectionError("the STT is down")


class _WordSTT(FakeSTT):
    """Streams whatever words a test gives it, timed from the start of the audio."""

    def __init__(self) -> None:
        super().__init__()
        self._capabilities = stt.STTCapabilities(
            streaming=True,
            interim_results=True,
            aligned_transcript="word",
            offline_recognize=False,
        )
        self.streams: list[_WordStream] = []

    def stream(self, *, conn_options: APIConnectOptions, **kwargs: Any) -> _WordStream:
        stream = _WordStream(stt=self, conn_options=conn_options)
        self.streams.append(stream)
        return stream

    def hear(
        self,
        text: str,
        start: float,
        end: float,
        *,
        final: bool = False,
        event_type: stt.SpeechEventType = stt.SpeechEventType.INTERIM_TRANSCRIPT,
    ) -> None:
        pieces = text.split()
        length = (end - start) / len(pieces)
        words = []
        for index, piece in enumerate(pieces):
            word_start = start + index * length
            words.append(TimedString(piece, start_time=word_start, end_time=word_start + length))
        speech = stt.SpeechData(
            language=LanguageCode("en"), text=text, start_time=start, end_time=end, words=words
        )
        if final:
            event_type = stt.SpeechEventType.FINAL_TRANSCRIPT
        self._send(stt.SpeechEvent(type=event_type, alternatives=[speech]))

    def hear_untimed(self, text: str, start: float, end: float) -> None:
        speech = stt.SpeechData(
            language=LanguageCode("en"), text=text, start_time=start, end_time=end
        )
        event_type = stt.SpeechEventType.INTERIM_TRANSCRIPT
        self._send(stt.SpeechEvent(type=event_type, alternatives=[speech]))

    def signal(self, event_type: stt.SpeechEventType) -> None:
        self._send(stt.SpeechEvent(type=event_type))

    def _send(self, event: stt.SpeechEvent) -> None:
        self.streams[-1]._event_ch.send_nowait(event)


class _SegmentSTT(FakeSTT):
    """Takes a whole segment at once, and keeps what it was given."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._capabilities = stt.STTCapabilities(streaming=False, interim_results=False)
        self.segments: list[bytes] = []

    async def _recognize_impl(self, buffer: Any, **kwargs: Any) -> stt.SpeechEvent:
        self.segments.append(bytes(buffer.data))
        return await super()._recognize_impl(buffer, **kwargs)


async def _start_session(harness: _Harness) -> None:
    harness.event("session.started", session_id="s1", limits={}, text_rules={})
    # the STT stream opens
    await _settle()


def _span(start_ms: int, end_ms: int) -> dict[str, Any]:
    return {"text": None, "audio_start_ms": start_ms, "audio_end_ms": end_ms}


def _eager_audio(harness: _Harness, start_ms: int, end_ms: int, eager_id: str = "e1") -> None:
    span = _span(start_ms, end_ms)
    harness.event("turn.eager", eager_id=eager_id, turn_id="t0", **span)


def _committed_audio(
    harness: _Harness,
    start_ms: int,
    end_ms: int,
    *,
    turn_id: str = "t0",
    approved_eager_id: str | None = "e1",
) -> None:
    span = _span(start_ms, end_ms)
    harness.event(
        "turn.committed",
        turn_id=turn_id,
        kind="turn",
        approved_eager_id=approved_eager_id,
        **span,
    )


def _user_texts(harness: _Harness) -> list[str | None]:
    messages = harness.session.chat_ctx.messages()
    return [message.text_content for message in messages if message.role == "user"]


async def test_own_stt_turns_off_fish_audio_transcription(make_harness):
    harness = make_harness(stt=_WordSTT())

    turns = harness.session._session_start_frame()["turns"]

    assert turns["transcription"] is False
    assert turns["interim"] is False


async def test_fish_audio_transcribes_without_an_stt(make_harness):
    harness = make_harness()

    turns = harness.session._session_start_frame()["turns"]

    assert "transcription" not in turns
    assert turns["interim"] is True


@pytest.mark.parametrize("capability", [{"aligned_transcript": False}, {"manual_flush": True}])
def test_stt_that_cannot_place_or_recognize_turns_is_rejected(capability: dict[str, bool]):
    user_stt = _WordSTT()
    user_stt._capabilities = dataclasses.replace(user_stt.capabilities, **capability)

    with pytest.raises(ValueError, match="cannot transcribe Converse turns"):
        ConverseModel(llm=FakeLLM(), api_key="test", stt=user_stt)


@pytest.mark.parametrize("interim_results", [True, False])
@pytest.mark.parametrize("mode", ["auto", "vad"])
def test_fish_audio_stt_that_ends_turns_by_itself_is_accepted(mode: str, interim_results: bool):
    user_stt = fishaudio.STT(
        api_key="test", turn_detection_mode=mode, interim_results=interim_results
    )

    ConverseModel(llm=FakeLLM(), api_key="test", stt=user_stt)


def test_fish_audio_stt_that_waits_for_a_flush_is_rejected():
    user_stt = fishaudio.STT(api_key="test", turn_detection_mode="manual")

    with pytest.raises(ValueError, match="cannot transcribe Converse turns"):
        ConverseModel(llm=FakeLLM(), api_key="test", stt=user_stt)


async def test_turn_is_answered_with_the_streamed_words(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)

    user_stt.hear(_QUESTION, 1.0, 2.0)
    _eager_audio(harness, 1000, 2100)
    await _settle()

    frames = harness.frames()
    assert _reply_text(frames) == _ANSWER
    assert frames[0]["for"] == "e1"
    assert harness.generations == []

    _committed_audio(harness, 1000, 2100)

    # with no wait in between: the held reply can be heard from here on
    assert len(harness.generations) == 1
    assert harness.transcripts[-1].transcript == _QUESTION
    assert _user_texts(harness) == [_QUESTION]


async def test_turn_waits_for_a_late_word(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)

    user_stt.signal(stt.SpeechEventType.START_OF_SPEECH)
    user_stt.hear("What time do you", 1.0, 1.7)
    _eager_audio(harness, 1000, 2100)
    await _settle()
    assert harness.frames() == []

    user_stt.hear(_QUESTION, 1.0, 2.0)
    await _settle()
    assert _reply_text(harness.frames()) == _ANSWER


async def test_turn_goes_ahead_without_words_that_never_come(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response("What time", _ANSWER), stt=user_stt)
    await _start_session(harness)

    user_stt.signal(stt.SpeechEventType.START_OF_SPEECH)
    user_stt.hear("What time", 1.0, 1.4)
    _committed_audio(harness, 1000, 2100, approved_eager_id=None)
    await asyncio.sleep(1)

    assert _user_texts(harness) == ["What time"]
    assert _reply_text(harness.frames()) == _ANSWER


async def test_speech_the_stt_already_ended_is_not_waited_for(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)

    user_stt.signal(stt.SpeechEventType.START_OF_SPEECH)
    user_stt.hear(_QUESTION, 1.0, 1.6, final=True)
    user_stt.signal(stt.SpeechEventType.END_OF_SPEECH)
    await _settle()
    _eager_audio(harness, 1000, 2100)
    await _settle()

    assert _reply_text(harness.frames()) == _ANSWER


@pytest.mark.parametrize("start_ms", [0, 300])
async def test_first_words_of_the_call_are_waited_for(make_harness, start_ms: int):
    user_stt = _WordSTT()
    harness = make_harness(_response("Hello?", "Hi."), stt=user_stt)
    await _start_session(harness)

    # the STT is still connecting, and has not said a thing
    _committed_audio(harness, start_ms, 1200, approved_eager_id=None)
    await asyncio.sleep(0.3)
    user_stt.hear("Hello?", 0.3, 0.7)
    await asyncio.sleep(1)

    assert _user_texts(harness) == ["Hello?"]


async def test_end_of_earlier_speech_is_not_the_end_of_a_quick_answer(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response("Hello.", "Hi."), _response("Yes.", "Great."), stt=user_stt)
    await _start_session(harness)
    user_stt.hear("Hello.", 5.0, 5.4, final=True)
    user_stt.signal(stt.SpeechEventType.END_OF_SPEECH)
    await _settle()
    _committed_audio(harness, 5000, 5900, approved_eager_id=None)
    await _settle()

    _committed_audio(harness, 6100, 6800, turn_id="t1", approved_eager_id=None)
    await asyncio.sleep(0.3)
    user_stt.hear("Yes.", 6.1, 6.4)
    await asyncio.sleep(1)

    assert _user_texts(harness) == ["Hello.", "Yes."]


async def test_words_after_a_long_pause_are_waited_for(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(stt=user_stt)
    await _start_session(harness)
    user_stt.hear("A table for two", 1.0, 2.0, final=True)
    user_stt.signal(stt.SpeechEventType.END_OF_SPEECH)
    await _settle()

    _committed_audio(harness, 1000, 4600, approved_eager_id=None)
    await asyncio.sleep(0.3)
    user_stt.hear("at eight.", 3.5, 4.0)
    await asyncio.sleep(1)

    assert _user_texts(harness) == ["A table for two at eight."]


async def test_user_who_goes_on_talking_gets_no_reply_to_half_a_turn(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response("What time", "Time for what?"), stt=user_stt)
    await _start_session(harness)

    user_stt.signal(stt.SpeechEventType.START_OF_SPEECH)
    _eager_audio(harness, 1000, 1500)
    await _settle()
    harness.event("turn.resumed", eager_id="e1")
    user_stt.hear("What time", 1.0, 1.5)
    await _settle()

    assert harness.frames() == []


async def test_words_belong_to_one_turn_only(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response("Hello.", "Hi."), _response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)

    user_stt.hear("Hello.", 1.0, 1.4)
    _committed_audio(harness, 1000, 1500, approved_eager_id=None)
    await _settle()
    # the STT has not ended the speech, so its transcript still holds the first turn
    user_stt.hear(f"Hello. {_QUESTION}", 1.0, 3.4)
    _committed_audio(harness, 1900, 3500, turn_id="t1", approved_eager_id=None)
    await _settle()

    assert _user_texts(harness) == ["Hello.", _QUESTION]


async def test_corrected_words_of_an_earlier_turn_do_not_move_the_next_one(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(stt=user_stt)
    await _start_session(harness)

    user_stt.hear("It is five five five.", 1.0, 2.0)
    _committed_audio(harness, 1000, 2100, approved_eager_id=None)
    await _settle()
    # five words became three, of half a second each
    user_stt.hear("It is 555. Can you call me?", 0.8, 4.3, final=True)
    _committed_audio(harness, 2600, 4400, turn_id="t1", approved_eager_id=None)
    await _settle()

    assert _user_texts(harness) == ["It is five five five.", "Can you call me?"]


async def test_newest_part_of_an_utterance_does_not_replace_all_of_it(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(stt=user_stt)
    await _start_session(harness)

    user_stt.hear("A table for two at eight.", 1.0, 3.0)
    user_stt.hear("at eight.", 2.4, 3.0, event_type=stt.SpeechEventType.PREFLIGHT_TRANSCRIPT)
    await _settle()
    _committed_audio(harness, 1000, 3100, approved_eager_id=None)
    await _settle()

    assert _user_texts(harness) == ["A table for two at eight."]


async def test_words_too_late_for_their_turn_are_not_lost(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(stt=user_stt)
    await _start_session(harness)

    _committed_audio(harness, 1000, 2000, approved_eager_id=None)
    await asyncio.sleep(1)
    # one utterance to the STT, first heard of when its first half was already committed
    user_stt.hear("For two, at eight.", 1.0, 3.4, final=True)
    _committed_audio(harness, 2400, 3500, turn_id="t1", approved_eager_id=None)
    await _settle()
    user_stt.hear("Thanks.", 5.0, 5.4, final=True)
    _committed_audio(harness, 5000, 5500, turn_id="t2", approved_eager_id=None)
    await _settle()

    assert _user_texts(harness) == ["For two, at eight.", "Thanks."]


async def test_interim_words_without_times_are_used_if_the_final_ones_are_late(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(stt=user_stt)
    await _start_session(harness)

    user_stt.hear_untimed(_QUESTION, 0.0, 0.0)
    _committed_audio(harness, 2000, 3500, approved_eager_id=None)
    await asyncio.sleep(1)
    assert _user_texts(harness) == [_QUESTION]

    # the late transcript belongs to the turn that is over
    user_stt.hear(_QUESTION, 2.0, 3.0, final=True)
    user_stt.hear("For lunch.", 4.0, 4.5, final=True)
    _committed_audio(harness, 3900, 4600, turn_id="t1", approved_eager_id=None)
    await _settle()
    assert _user_texts(harness) == [_QUESTION, "For lunch."]


async def test_first_word_the_stt_places_too_early_is_kept(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)

    # "What" and "time" are over by 2.4 s
    user_stt.hear(_QUESTION, 1.0, 4.5)
    _committed_audio(harness, 3800, 4600, approved_eager_id=None)
    await _settle()

    assert _user_texts(harness) == [_QUESTION]


async def test_speech_over_before_the_turn_is_left_out(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)

    # an echo of the agent, which Fish Audio did not take for the user
    user_stt.hear("Thanks for calling.", 2.0, 3.0, final=True)
    user_stt.hear(_QUESTION, 3.8, 4.8)
    _committed_audio(harness, 3400, 4900, approved_eager_id=None)
    await _settle()

    assert _user_texts(harness) == [_QUESTION]


async def test_turns_are_told_apart_without_the_times_of_single_words(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response("Hello.", "Hi."), _response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)

    user_stt.hear_untimed("Hello.", 0.0, 1.4)
    _committed_audio(harness, 1000, 1500, approved_eager_id=None)
    await _settle()
    user_stt.hear_untimed(f"Hello. {_QUESTION}", 0.0, 3.4)
    _committed_audio(harness, 1900, 3500, turn_id="t1", approved_eager_id=None)
    await _settle()

    assert _user_texts(harness) == ["Hello.", _QUESTION]


async def test_words_corrected_after_the_eager_turn_get_a_new_reply(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(
        _response("What time do you hope in?", "Pardon?"),
        _response(_QUESTION, _ANSWER),
        stt=user_stt,
    )
    await _start_session(harness)

    user_stt.hear("What time do you hope in?", 1.0, 2.0)
    _eager_audio(harness, 1000, 2100)
    await _settle()
    held_id = harness.frames()[0]["reply_id"]
    user_stt.hear(_QUESTION, 1.0, 2.0)
    await _settle()
    _committed_audio(harness, 1000, 2100)
    await _settle()

    frames = harness.frames()
    assert frames[0] == {"type": "reply.cancel", "reply_id": held_id}
    assert _reply_text(frames) == _ANSWER
    assert _user_texts(harness) == [_QUESTION]


async def test_spacing_corrected_after_the_eager_turn_is_saved_with_the_held_reply(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response("What is your e mail?", _ANSWER), stt=user_stt)
    await _start_session(harness)

    user_stt.hear("What is your e mail?", 1.0, 2.0)
    _eager_audio(harness, 1000, 2100)
    await _settle()
    harness.frames()
    user_stt.hear("What is your email?", 1.0, 2.0, final=True)
    await _settle()
    _committed_audio(harness, 1000, 2100)
    await _settle()

    assert harness.frames() == []
    assert len(harness.generations) == 1
    assert _user_texts(harness) == ["What is your email?"]


async def test_punctuation_added_after_the_eager_turn_keeps_the_reply(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response("what time do you open", _ANSWER), stt=user_stt)
    await _start_session(harness)

    user_stt.hear("what time do you open", 1.0, 2.0)
    _eager_audio(harness, 1000, 2100)
    await _settle()
    harness.frames()
    user_stt.hear(_QUESTION, 1.0, 2.0, final=True)
    await _settle()
    _committed_audio(harness, 1000, 2100)
    await _settle()

    assert harness.frames() == []
    assert len(harness.generations) == 1


@pytest.mark.parametrize(
    ("heard", "corrected", "is_same"),
    [
        ("whats new", "What's new?", True),
        ("any one", "anyone", True),
        ("five", "nine", False),
        ("set it to 15", "Set it to 15.", True),
        ("set it to 15", "Set it to 1.5.", False),
        ("set it to 5", "Set it to -5.", False),
        ("set it to 5", "Set it to 5%.", False),
        # these differ in a vowel sign and in a tone mark only
        ("की", "का", False),
        ("ไม่", "ไม้", False),
    ],
)
def test_only_punctuation_spacing_and_case_leave_the_words_the_same(
    heard: str, corrected: str, is_same: bool
):
    assert turn_transcriber.same_words(heard, corrected) is is_same


async def test_turn_with_no_words_gets_no_reply(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(stt=user_stt)
    await _start_session(harness)

    _committed_audio(harness, 1000, 1500, approved_eager_id=None)
    await asyncio.sleep(1)

    assert harness.frames() == []
    assert harness.generations == []
    assert _user_texts(harness) == []


async def test_new_connection_starts_a_new_stt_stream(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)
    user_stt.hear("Hello.", 1.0, 1.4)
    await _settle()

    # Fish Audio counts the audio of every connection from zero
    await _start_session(harness)
    user_stt.hear(_QUESTION, 1.0, 2.0)
    _committed_audio(harness, 1000, 2100, approved_eager_id=None)
    await _settle()

    assert len(user_stt.streams) == 2
    assert _user_texts(harness) == [_QUESTION]


async def test_stt_stream_that_fails_is_reported_and_replaced(make_harness):
    user_stt = _WordSTT()
    conn_options = APIConnectOptions(max_retry=0)
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt, conn_options=conn_options)
    errors: list[llm.RealtimeModelError] = []
    harness.session.on("error", errors.append)
    await _start_session(harness)
    user_stt.streams[0].failure.set()
    await asyncio.sleep(2)

    assert len(errors) == 1
    assert errors[0].recoverable is True
    assert len(user_stt.streams) == 2
    user_stt.hear(_QUESTION, 1.0, 2.0)
    _committed_audio(harness, 1000, 2100, approved_eager_id=None)
    await _settle()
    assert _user_texts(harness) == [_QUESTION]


async def test_dropped_stt_stream_is_replaced_without_an_error(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(stt=user_stt)
    errors: list[llm.RealtimeModelError] = []
    harness.session.on("error", errors.append)
    await _start_session(harness)

    user_stt.hear("A table for two", 1.0, 2.0)
    await _settle()
    user_stt.streams[0].failure.set()
    await asyncio.sleep(0.5)
    # what the first stream heard was not final, and is not what this one corrects
    user_stt.hear("at eight.", 2.4, 3.0)
    _committed_audio(harness, 1000, 3100, approved_eager_id=None)
    await _settle()

    assert errors == []
    assert _user_texts(harness) == ["A table for two at eight."]


async def test_replaced_stt_stream_counts_on_from_the_audio_that_was_sent(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(stt=user_stt)
    await _start_session(harness)
    transcriber = harness.session._transcriber
    assert transcriber is not None

    async def _push(seconds: int) -> None:
        for _ in range(seconds * 50):
            transcriber.push_audio(_silence(20))
            await asyncio.sleep(0.02)

    await _push(3)
    assert user_stt.streams[0].start_time_offset == pytest.approx(0, abs=0.001)
    # a slow connection took no audio for a while, so the clock is ahead of the audio
    await asyncio.sleep(5)
    user_stt.streams[0].failure.set()
    await asyncio.sleep(0.5)
    await _push(1)

    assert len(user_stt.streams) == 2
    assert user_stt.streams[1].start_time_offset == pytest.approx(3, abs=0.001)


async def _silent_turn(harness: _Harness, index: int) -> None:
    start_ms = index * 3000
    span = (start_ms, start_ms + 1000)
    _committed_audio(harness, *span, turn_id=f"silent{index}", approved_eager_id=None)
    await asyncio.sleep(3)


async def test_stt_stream_that_hears_nothing_is_replaced(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)

    # usage is counted from the audio sent, so it does not show that the STT answers
    user_stt.signal(stt.SpeechEventType.RECOGNITION_USAGE)
    await _silent_turn(harness, 0)
    assert len(user_stt.streams) == 1
    user_stt.signal(stt.SpeechEventType.RECOGNITION_USAGE)
    await _silent_turn(harness, 1)
    assert len(user_stt.streams) == 2

    user_stt.hear(_QUESTION, 7.0, 8.0)
    _committed_audio(harness, 7000, 8100, approved_eager_id=None)
    await _settle()
    assert _user_texts(harness) == [_QUESTION]
    assert _reply_text(harness.frames()) == _ANSWER


async def test_noises_between_turns_do_not_replace_the_stt_stream(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(stt=user_stt)
    await _start_session(harness)

    for index in range(0, 6, 2):
        await _silent_turn(harness, index)
        start_ms = index * 3000 + 3000
        user_stt.hear("Hello?", start_ms / 1000, start_ms / 1000 + 0.4, final=True)
        _committed_audio(harness, start_ms, start_ms + 500, approved_eager_id=None)
        await _settle()

    assert len(user_stt.streams) == 1
    assert _user_texts(harness) == ["Hello?"] * 3


async def test_noises_the_stt_reports_do_not_replace_its_stream(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(stt=user_stt)
    await _start_session(harness)

    for index in range(4):
        user_stt.signal(stt.SpeechEventType.START_OF_SPEECH)
        user_stt.signal(stt.SpeechEventType.END_OF_SPEECH)
        await _silent_turn(harness, index)

    assert len(user_stt.streams) == 1


async def test_stt_that_never_hears_anything_is_reported(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(stt=user_stt, conn_options=APIConnectOptions(max_retry=1))
    errors: list[llm.RealtimeModelError] = []
    harness.session.on("error", errors.append)
    await _start_session(harness)

    for index in range(3):
        user_stt.signal(stt.SpeechEventType.RECOGNITION_USAGE)
        await _silent_turn(harness, index)
    assert errors == []
    for index in range(3, 20):
        user_stt.signal(stt.SpeechEventType.RECOGNITION_USAGE)
        await _silent_turn(harness, index)

    # they may all have been noises, so the session goes on
    assert len(errors) == 9
    assert all(error.recoverable for error in errors)


async def test_transcribed_turn_clears_the_failures_before_it(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(stt=user_stt, conn_options=APIConnectOptions(max_retry=0))
    errors: list[llm.RealtimeModelError] = []
    harness.session.on("error", errors.append)
    await _start_session(harness)

    for index in range(6):
        user_stt.streams[-1].failure.set()
        await asyncio.sleep(3)
        user_stt.hear("Hello?", index, index + 0.4)
        _committed_audio(harness, index * 1000, index * 1000 + 500, approved_eager_id=None)
        await _settle()

    assert [error.recoverable for error in errors] == [True] * 6


async def test_stt_that_keeps_failing_is_not_recoverable(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(stt=user_stt, conn_options=APIConnectOptions(max_retry=0))
    errors: list[llm.RealtimeModelError] = []
    harness.session.on("error", errors.append)
    await _start_session(harness)

    for _ in range(4):
        user_stt.streams[-1].failure.set()
        await asyncio.sleep(3)

    assert [error.recoverable for error in errors] == [True, True, True, False]


async def test_stt_without_word_times_gets_the_audio_of_the_turn(make_harness):
    user_stt = _SegmentSTT(fake_transcript=_QUESTION)
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)
    transcriber = harness.session._transcriber
    assert transcriber is not None
    transcriber.push_audio(_silence(1000))
    transcriber.push_audio(_sound(500))
    transcriber.push_audio(_silence(500))

    _eager_audio(harness, 1000, 1500)
    await _settle()
    assert _reply_text(harness.frames()) == _ANSWER
    _committed_audio(harness, 1000, 1500)

    # the approved eager turn is not transcribed a second time, and its audio starts a little
    # early, since Fish Audio can place the start of a turn into its first word
    assert user_stt.segments == [_silence(160) + _sound(500)]
    assert _user_texts(harness) == [_QUESTION]


async def test_stt_with_only_final_results_is_streamed_to_if_it_cannot_recognize(make_harness):
    user_stt = _WordSTT()
    user_stt._capabilities = dataclasses.replace(user_stt.capabilities, interim_results=False)
    harness = make_harness(_response("Hi there. " + _QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)

    user_stt.hear("Hi there.", 1.0, 1.4, final=True)
    user_stt.signal(stt.SpeechEventType.END_OF_SPEECH)
    _committed_audio(harness, 1000, 3200, approved_eager_id=None)
    await asyncio.sleep(0.4)
    assert _user_texts(harness) == []

    user_stt.hear(_QUESTION, 2.0, 3.0, final=True)
    user_stt.signal(stt.SpeechEventType.END_OF_SPEECH)
    await _settle()

    assert _user_texts(harness) == ["Hi there. " + _QUESTION]
    assert _reply_text(harness.frames()) == _ANSWER


async def test_stt_with_only_final_results_gets_the_audio_of_the_turn(make_harness):
    user_stt = _SegmentSTT(fake_transcript=_QUESTION)
    user_stt._capabilities = stt.STTCapabilities(
        streaming=True, interim_results=False, aligned_transcript="word"
    )
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)
    transcriber = harness.session._transcriber
    assert transcriber is not None
    transcriber.push_audio(_sound(1500))

    _committed_audio(harness, 1000, 1500, approved_eager_id=None)
    await _settle()

    assert len(user_stt.segments) == 1
    assert _reply_text(harness.frames()) == _ANSWER


async def test_long_call_keeps_the_audio_of_the_newest_turn(make_harness):
    user_stt = _SegmentSTT(fake_transcript=_QUESTION)
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)
    transcriber = harness.session._transcriber
    assert transcriber is not None
    for _ in range(130):
        transcriber.push_audio(_silence(1000))
    transcriber.push_audio(_sound(500))

    _committed_audio(harness, 130_000, 130_500, approved_eager_id=None)
    await _settle()

    assert user_stt.segments == [_silence(160) + _sound(500)]


async def test_failed_transcription_is_reported_and_loses_one_turn(make_harness):
    user_stt = _SegmentSTT(
        fake_transcript=_QUESTION, fake_exception=APIStatusError("bad audio", status_code=400)
    )
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    errors: list[llm.RealtimeModelError] = []
    harness.session.on("error", errors.append)
    await _start_session(harness)
    transcriber = harness.session._transcriber
    assert transcriber is not None
    transcriber.push_audio(_sound(2000))

    _committed_audio(harness, 0, 1000, approved_eager_id=None)
    await _settle()
    assert harness.frames() == []
    assert len(errors) == 1
    assert errors[0].recoverable is True

    user_stt.update_options(fake_exception=None)
    _committed_audio(harness, 1000, 2000, turn_id="t1", approved_eager_id=None)
    await _settle()
    assert _user_texts(harness) == [_QUESTION]


@pytest.mark.parametrize(
    "failure",
    [{"fake_exception": APIStatusError("overloaded", status_code=503)}, {"fake_timeout": 60}],
)
async def test_failures_before_the_user_went_on_talking_do_not_count(
    make_harness, failure: dict[str, Any]
):
    user_stt = _SegmentSTT(fake_transcript=_QUESTION, **failure)
    conn_options = APIConnectOptions(max_retry=0, timeout=5)
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt, conn_options=conn_options)
    errors: list[llm.RealtimeModelError] = []
    harness.session.on("error", errors.append)
    await _start_session(harness)
    transcriber = harness.session._transcriber
    assert transcriber is not None
    transcriber.push_audio(_sound(5000))

    for index in range(4):
        _eager_audio(harness, 0, (index + 1) * 1000, f"e{index}")
        await asyncio.sleep(0.5)
        harness.event("turn.resumed", eager_id=f"e{index}")
    user_stt.update_options(fake_exception=None, fake_timeout=None)
    _committed_audio(harness, 0, 5000, approved_eager_id=None)
    await asyncio.sleep(6)

    assert errors == []
    assert _user_texts(harness) == [_QUESTION]


async def test_failure_of_the_approved_eager_turn_is_reported_once(make_harness):
    user_stt = _SegmentSTT(fake_exception=APIStatusError("overloaded", status_code=503))
    harness = make_harness(stt=user_stt, conn_options=APIConnectOptions(max_retry=0))
    errors: list[llm.RealtimeModelError] = []
    harness.session.on("error", errors.append)
    await _start_session(harness)
    transcriber = harness.session._transcriber
    assert transcriber is not None
    transcriber.push_audio(_sound(1000))

    _eager_audio(harness, 0, 1000)
    await _settle()
    assert errors == []
    _committed_audio(harness, 0, 1000)
    await _settle()

    assert [error.recoverable for error in errors] == [True]


async def test_turns_are_answered_in_the_order_they_were_said(make_harness):
    user_stt = _SegmentSTT(fake_transcript="Hello.", fake_timeout=0.5)
    harness = make_harness(_response("Hello.", "Hi."), _response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)
    transcriber = harness.session._transcriber
    assert transcriber is not None
    transcriber.push_audio(_sound(2000))

    _committed_audio(harness, 0, 1000, approved_eager_id=None)
    await _settle()
    # the second turn would be transcribed first
    user_stt.update_options(fake_timeout=None)
    _committed_audio(harness, 1000, 2000, turn_id="t1", approved_eager_id=None)
    await _settle()
    assert _user_texts(harness) == []

    await asyncio.sleep(0.5)
    assert len(_user_texts(harness)) == 2
    assert harness.transcripts[0].item_id.endswith("t0")


async def test_turn_after_one_not_transcribed_yet_gets_no_early_reply(make_harness):
    user_stt = _SegmentSTT(fake_transcript=_QUESTION, fake_timeout=2)
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)
    transcriber = harness.session._transcriber
    assert transcriber is not None
    transcriber.push_audio(_sound(2000))

    _committed_audio(harness, 0, 1000, approved_eager_id=None)
    await _settle()
    user_stt.update_options(fake_timeout=None)
    _eager_audio(harness, 1000, 2000)
    await _settle()
    # it would not know of the first turn
    assert harness.frames() == []

    _committed_audio(harness, 1000, 2000, turn_id="t1")
    await asyncio.sleep(2)
    assert _user_texts(harness) == [_QUESTION, _QUESTION]
    assert len(harness.generations) == 2


async def test_transcription_that_hangs_costs_one_turn(make_harness):
    user_stt = _SegmentSTT(fake_transcript="Hello.", fake_timeout=60)
    harness = make_harness(
        _response(_QUESTION, _ANSWER), stt=user_stt, conn_options=APIConnectOptions(timeout=4)
    )
    errors: list[llm.RealtimeModelError] = []
    harness.session.on("error", errors.append)
    await _start_session(harness)
    transcriber = harness.session._transcriber
    assert transcriber is not None
    transcriber.push_audio(_sound(2000))

    _committed_audio(harness, 0, 1000, approved_eager_id=None)
    await asyncio.sleep(3)
    user_stt.update_options(fake_timeout=1.5, fake_transcript=_QUESTION)
    _committed_audio(harness, 1000, 2000, turn_id="t1", approved_eager_id=None)
    # the second turn does not wait for the first to be transcribed
    await asyncio.sleep(1.6)

    assert len(errors) == 1
    assert _user_texts(harness) == [_QUESTION]


async def test_dropped_turn_gets_no_early_reply(make_harness):
    user_stt = _WordSTT()
    harness = make_harness(_response("Hello.", "Hi."), stt=user_stt)
    await _start_session(harness)

    _eager_audio(harness, 1000, 1500)
    harness.event("turn.dropped", turn_id="t0")
    user_stt.hear("Hello.", 1.0, 1.4)
    await asyncio.sleep(1)

    assert harness.frames() == []


async def _turn_waiting_for_its_words(make_harness: Any) -> tuple[_Harness, _SegmentSTT]:
    user_stt = _SegmentSTT(fake_transcript="Cancel my order.", fake_timeout=0.5)
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)
    transcriber = harness.session._transcriber
    assert transcriber is not None
    transcriber.push_audio(_sound(3000))
    _committed_audio(harness, 0, 1000, approved_eager_id=None)
    await _settle()
    return harness, user_stt


async def test_turn_waiting_for_its_words_while_a_tool_finishes_is_answered(make_harness):
    harness, _ = await _turn_waiting_for_its_words(make_harness)

    # the framework interrupts before it asks for a reply to the result of a tool
    harness.session.interrupt()
    harness.session.generate_reply()
    await asyncio.sleep(1)

    assert _user_texts(harness) == ["Cancel my order."]
    assert len(harness.generations) == 2


async def test_agent_starting_on_the_session_does_not_inherit_a_turn_without_its_words(
    make_harness,
):
    harness, user_stt = await _turn_waiting_for_its_words(make_harness)

    # a handoff to an agent with an empty context, which greets the user
    harness.session.interrupt()
    await harness.session._update_session(chat_ctx=llm.ChatContext.empty())
    harness.session.say("Hi, this is Mia.")
    await asyncio.sleep(1)

    assert harness.session.chat_ctx.items == []
    assert harness.transcripts == []
    frames = harness.frames()
    assert _reply_text(frames) == "Hi, this is Mia."
    assert "reply.cancel" not in [frame["type"] for frame in frames]

    # its own first turn is answered
    user_stt.update_options(fake_transcript=_QUESTION, fake_timeout=None)
    _committed_audio(harness, 1500, 2500, turn_id="t1", approved_eager_id=None)
    await _settle()
    assert _user_texts(harness) == [_QUESTION]
    assert len(harness.generations) == 2


async def test_agent_starting_on_the_session_does_not_get_late_words_with_its_first_turn(
    make_harness,
):
    user_stt = _WordSTT()
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    await _start_session(harness)
    user_stt.signal(stt.SpeechEventType.START_OF_SPEECH)
    _committed_audio(harness, 0, 1000, approved_eager_id=None)
    await _settle()

    harness.session.interrupt()
    await harness.session._update_session(chat_ctx=llm.ChatContext.empty())
    user_stt.hear("Cancel my order.", 0.1, 0.9, final=True)
    await _settle()
    user_stt.hear(_QUESTION, 1.1, 1.9, final=True)
    _committed_audio(harness, 1000, 2000, turn_id="t1", approved_eager_id=None)
    await asyncio.sleep(1)

    assert _user_texts(harness) == [_QUESTION]
    assert len(harness.generations) == 1


@pytest.mark.parametrize("handoff", [True, False])
async def test_late_turn_without_words_leaves_a_cut_reply_to_the_turn_after_it(
    make_harness, handoff: bool
):
    user_stt = _SegmentSTT(fake_transcript="", fake_timeout=0.5)
    harness = make_harness(stt=user_stt)
    await _start_session(harness)
    transcriber = harness.session._transcriber
    assert transcriber is not None
    transcriber.push_audio(_sound(3000))
    if handoff:
        _committed_audio(harness, 0, 1000, approved_eager_id=None)
        await _settle()
        harness.session.interrupt()
        await harness.session._update_session(chat_ctx=llm.ChatContext.empty())
    harness.session.say(_ANSWER)
    await _settle()
    reply_id = harness.frames()[0]["reply_id"]
    harness.event("reply.started", reply_id=reply_id, at_ms=1000)
    if not handoff:
        harness.event("turn.speech_started", turn_id="t0")
        harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")
        _committed_audio(harness, 0, 1000, approved_eager_id=None)
        await _settle()

    # the user starts to talk before it is known that the turn before had no words
    harness.event("turn.speech_started", turn_id="t1")
    if handoff:
        harness.done(reply_id, _HEARD, _UNHEARD, status="interrupted", by="caller")
    await asyncio.sleep(1)
    assert harness.frames() == []

    # that was not a turn either, so the reply carries on
    harness.event("turn.dropped", turn_id="t1", reason="nonuser")
    await _settle()
    assert _reply_text(harness.frames()) == _UNHEARD


@pytest.mark.parametrize("streams", [True, False])
async def test_turn_is_kept_if_the_connection_drops_before_its_words_are_known(
    make_harness, streams: bool
):
    word_stt = _WordSTT()
    segment_stt = _SegmentSTT(fake_transcript=_QUESTION, fake_timeout=0.5)
    harness = make_harness(stt=word_stt if streams else segment_stt)
    await _start_session(harness)
    transcriber = harness.session._transcriber
    assert transcriber is not None
    transcriber.push_audio(_sound(2000))
    if streams:
        word_stt.signal(stt.SpeechEventType.START_OF_SPEECH)
        word_stt.hear(_QUESTION, 0.1, 1.0)
    _committed_audio(harness, 0, 2000, approved_eager_id=None)
    await _settle()

    harness.session._reset_replies("the connection to Fish Audio was lost")
    await _start_session(harness)
    await asyncio.sleep(1)

    assert _user_texts(harness) == [_QUESTION]
    assert harness.transcripts[-1].transcript == _QUESTION
    # there is no turn to answer on the new connection
    assert harness.frames() == []
    assert harness.generations == []


async def test_stt_metrics_are_reported_until_the_session_closes(make_harness):
    user_stt = _SegmentSTT(fake_transcript=_QUESTION)
    harness = make_harness(_response(_QUESTION, _ANSWER), stt=user_stt)
    metrics: list[Any] = []
    harness.session.on("metrics_collected", metrics.append)
    await _start_session(harness)
    transcriber = harness.session._transcriber
    assert transcriber is not None
    transcriber.push_audio(_sound(1000))
    _committed_audio(harness, 0, 1000, approved_eager_id=None)
    await _settle()

    stt_metrics = [metric for metric in metrics if isinstance(metric, STTMetrics)]
    assert len(stt_metrics) == 1

    await harness.session.aclose()
    metrics.clear()
    user_stt.emit("metrics_collected", stt_metrics[0])
    assert metrics == []


@pytest.mark.parametrize("by_name", [True, False])
async def test_model_closes_only_the_stt_it_made(monkeypatch, by_name: bool):
    user_stt = _WordSTT()
    closed = AsyncMock()
    monkeypatch.setattr(user_stt, "aclose", closed)
    monkeypatch.setattr(inference, "STT", lambda name: user_stt)
    model = ConverseModel(
        llm=FakeLLM(), api_key="test", stt="deepgram/flux-general" if by_name else user_stt
    )

    await model.aclose()

    assert closed.await_count == (1 if by_name else 0)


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


class _OpenWebSocket(_StalledWebSocket):
    """A connection that starts the session and takes everything."""

    async def send_bytes(self, data: bytes) -> None:
        self.sent.append(msgpack.unpackb(data))


async def test_own_stt_gets_the_audio_that_fish_audio_gets(monkeypatch):
    ws = _OpenWebSocket()

    async def _connect_ws(self: ConverseSession) -> Any:
        return ws

    monkeypatch.setattr(ConverseSession, "_connect_ws", _connect_ws)
    user_stt = _SegmentSTT(fake_transcript=_QUESTION)
    model = ConverseModel(llm=FakeLLM(), api_key="test-key", http_session=MagicMock(), stt=user_stt)
    session = model.session()
    await asyncio.sleep(0.5)
    for _ in range(25):
        frame = rtc.AudioFrame(_sound(20), SAMPLE_RATE, 1, SAMPLE_RATE // 50)
        session.push_audio(frame)
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.5)

    sent = b"".join(frame["data"] for frame in ws.sent if frame["type"] == "audio")
    sent_ms = len(sent) // len(_silence(1))
    session._handle_event(
        {"type": "turn.committed", "turn_id": "t0", "kind": "turn", **_span(0, sent_ms)}
    )
    await _settle()

    # silence included, or the turns Fish Audio places in it would be off
    assert _sound(20) in sent
    assert user_stt.segments == [sent]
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
