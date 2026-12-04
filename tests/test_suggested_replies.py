from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import pytest

from livekit.agents import AgentSession, llm
from livekit.agents.llm import ChatContext, LLMStream, Tool, ToolChoice
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.voice import SuggestedReplies, Suggestion
from livekit.agents.voice.events import CloseEvent, CloseReason
from livekit.agents.voice.suggested_replies import SUGGESTIONS_ATTRIBUTE

from .fake_llm import FakeLLM, FakeLLMResponse, FakeLLMStream

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

_SECRET = "my card number is 4111 1111 1111 1111"


def _reply(*values: str) -> str:
    return json.dumps({"suggestions": [{"label": v, "value": v} for v in values]})


class _ScriptedStream(FakeLLMStream):
    """A FakeLLMStream that plays one given reply, whatever the prompt."""

    def __init__(self, llm: ScriptedLLM, reply: FakeLLMResponse, **kwargs: Any) -> None:
        super().__init__(FakeLLM(fake_responses=[reply]), **kwargs)
        self._reply_input = reply.input

    def _get_index_text(self) -> str:
        return self._reply_input


class ScriptedLLM(FakeLLM):
    """Answers each chat() with the next scripted reply, and records the prompts it was sent."""

    def __init__(self, *replies: str, ttft: float = 0.1, duration: float = 0.2) -> None:
        super().__init__()
        self._replies = [
            FakeLLMResponse(input="scripted", content=r, ttft=ttft, duration=duration)
            for r in replies
        ]
        self.requests: list[ChatContext] = []

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> LLMStream:
        self.requests.append(chat_ctx)
        reply = (
            self._replies.pop(0)
            if self._replies
            else FakeLLMResponse(input="scripted", content="", ttft=0.0, duration=0.0)
        )
        return _ScriptedStream(
            self, reply, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class FailingLLM(FakeLLM):
    def chat(self, **kwargs: Any) -> LLMStream:
        raise RuntimeError(f"provider down while reading: {_SECRET}")


class _LocalParticipant:
    def __init__(self) -> None:
        self.attributes: list[dict[str, str]] = []

    async def set_attributes(self, attributes: dict[str, str]) -> None:
        self.attributes.append(attributes)


class FakeRoom:
    def __init__(self) -> None:
        self.local_participant = _LocalParticipant()

    @property
    def published(self) -> list[list[dict[str, str]]]:
        return [json.loads(a[SUGGESTIONS_ATTRIBUTE]) for a in self.local_participant.attributes]


def _add(session: AgentSession, role: str, text: str, *, interrupted: bool = False) -> None:
    # the session's own path: insert into history, then emit conversation_item_added
    session._conversation_item_added(
        llm.ChatMessage(role=role, content=[text], interrupted=interrupted)  # type: ignore[arg-type]
    )


def _suggestions(model: llm.LLM, **kwargs: Any) -> tuple[AgentSession, FakeRoom, SuggestedReplies]:
    session: AgentSession = AgentSession()
    room = FakeRoom()
    replies = SuggestedReplies(session, room, llm=model, **kwargs).attach()  # type: ignore[arg-type]
    return session, room, replies


async def test_an_assistant_message_publishes_suggestions_on_the_attribute() -> None:
    model = ScriptedLLM(_reply("Yes please", "No thanks", "Maybe later", "Tell me more"))
    session, room, replies = _suggestions(model, max_suggestions=3)

    _add(session, "user", "Hi, I'd like a room")
    _add(session, "assistant", "Sure, for tonight?")
    await asyncio.sleep(1)

    assert room.published == [
        [],
        [
            {"label": "Yes please", "value": "Yes please"},
            {"label": "No thanks", "value": "No thanks"},
            {"label": "Maybe later", "value": "Maybe later"},
        ],
    ]
    assert len(model.requests) == 1
    await replies.aclose()


async def test_user_messages_alone_suggest_nothing() -> None:
    model = ScriptedLLM(_reply("Yes"))
    session, room, replies = _suggestions(model)

    _add(session, "user", "Hello?")
    await asyncio.sleep(1)

    assert model.requests == [] and room.published == []
    await replies.aclose()


async def test_an_interrupted_assistant_message_suggests_nothing() -> None:
    model = ScriptedLLM(_reply("Yes"))
    session, room, replies = _suggestions(model)

    _add(session, "assistant", "Would you like to", interrupted=True)
    await asyncio.sleep(1)

    assert model.requests == [] and room.published == []
    await replies.aclose()


async def test_no_suggestions_are_made_while_the_user_is_speaking() -> None:
    model = ScriptedLLM(_reply("Yes"))
    session, room, replies = _suggestions(model)

    session._update_user_state("speaking")
    _add(session, "assistant", "Anything else?")
    await asyncio.sleep(1)

    assert model.requests == [] and room.published == []
    await replies.aclose()


async def test_suggestions_are_dropped_when_the_user_starts_speaking_during_generation() -> None:
    model = ScriptedLLM(_reply("Yes"), ttft=0.5, duration=1.0)
    session, room, replies = _suggestions(model)

    _add(session, "assistant", "Anything else?")
    await asyncio.sleep(0.2)
    session._update_user_state("speaking")
    await asyncio.sleep(2)

    assert len(model.requests) == 1
    assert room.published == [[]]
    await replies.aclose()


async def test_a_newer_assistant_message_supersedes_a_suggestion_being_generated() -> None:
    model = ScriptedLLM(_reply("First"), _reply("Second"), ttft=0.5, duration=1.0)
    session, room, replies = _suggestions(model)

    _add(session, "assistant", "One moment.")
    await asyncio.sleep(0.2)
    _add(session, "assistant", "Found it, shall I book it?")
    await asyncio.sleep(2)

    assert len(model.requests) == 2
    assert room.published == [[], [], [{"label": "Second", "value": "Second"}]]
    await replies.aclose()


async def test_a_user_message_cancels_a_suggestion_being_generated() -> None:
    model = ScriptedLLM(_reply("Yes"), ttft=0.5, duration=1.0)
    session, room, replies = _suggestions(model)

    _add(session, "assistant", "Shall I book it?")
    await asyncio.sleep(0.2)
    _add(session, "user", "Yes, book it")
    await asyncio.sleep(2)

    assert room.published == [[]]
    await replies.aclose()


async def test_a_failing_model_clears_suggestions_and_logs_no_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="livekit.agents")
    session, room, replies = _suggestions(FailingLLM())

    _add(session, "user", _SECRET)
    _add(session, "assistant", "Thanks, checking that now.")
    await asyncio.sleep(1)

    assert room.published == [[]]
    record = next(r for r in caplog.records if r.name == "livekit.agents" and r.exc_info)
    assert record.getMessage() == "failed to generate suggested replies"
    assert _SECRET not in record.getMessage()
    await replies.aclose()


async def test_a_slow_model_times_out_without_publishing() -> None:
    model = ScriptedLLM(_reply("Too late"), ttft=20.0, duration=30.0)
    session, room, replies = _suggestions(model, timeout=10.0)

    _add(session, "assistant", "Anything else?")
    await asyncio.sleep(40)

    assert len(model.requests) == 1
    assert room.published == [[]]
    await replies.aclose()


async def test_an_instructions_callable_returning_none_skips_the_turn() -> None:
    model = ScriptedLLM(_reply("Yes"))
    script: list[str | None] = [None, "You help a hotel guest."]
    session, room, replies = _suggestions(model, instructions=lambda: script.pop(0))

    _add(session, "assistant", "One sec, pulling that up.")
    await asyncio.sleep(1)
    assert model.requests == [] and room.published == [[]]

    _add(session, "assistant", "Found it. Is that right?")
    await asyncio.sleep(1)
    assert len(model.requests) == 1
    system = model.requests[0].items[0]
    assert isinstance(system, llm.ChatMessage) and system.role == "system"
    assert (system.text_content or "").startswith("You help a hotel guest.")
    assert room.published[-1] == [{"label": "Yes", "value": "Yes"}]
    await replies.aclose()


async def test_history_turns_limits_the_conversation_in_the_prompt() -> None:
    model = ScriptedLLM(_reply("Yes"))
    session, room, replies = _suggestions(model, history_turns=2)

    _add(session, "user", "first question")
    _add(session, "assistant", "first answer")
    _add(session, "user", "second question")
    _add(session, "assistant", "second answer")
    await asyncio.sleep(1)

    prompt = model.requests[-1].items[-1]
    assert isinstance(prompt, llm.ChatMessage)
    text = prompt.text_content or ""
    assert "User: second question\nAgent: second answer" in text
    assert "first" not in text
    await replies.aclose()


async def test_a_custom_publish_receives_suggestions_instead_of_the_attribute() -> None:
    received: list[list[Suggestion]] = []

    async def publish(suggestions: list[Suggestion]) -> None:
        received.append(suggestions)

    session, room, replies = _suggestions(ScriptedLLM(_reply("Yes")), publish=publish)

    _add(session, "assistant", "Shall I book it?")
    await asyncio.sleep(1)

    assert received == [[], [Suggestion(label="Yes", value="Yes")]]
    assert room.local_participant.attributes == []
    await replies.aclose()


async def test_model_output_is_cleaned_up_before_publishing() -> None:
    raw = (
        "Here you go:\n```json\n"
        + json.dumps(
            {
                "suggestions": [
                    {"label": " Yes ", "value": " Yes please "},
                    {"label": "dupe", "value": "yes please"},
                    {"label": "no value"},
                    {"label": "", "value": "No label"},
                    "not an object",
                    {"label": "Later", "value": "Maybe later"},
                ]
            }
        )
        + "\n```"
    )
    session, room, replies = _suggestions(ScriptedLLM(raw))

    _add(session, "assistant", "Shall I book it?")
    await asyncio.sleep(1)

    assert room.published[-1] == [
        {"label": "Yes", "value": "Yes please"},
        {"label": "Later", "value": "Maybe later"},
    ]
    await replies.aclose()


@pytest.mark.parametrize(
    "payload",
    [
        '[{"label": "Yes", "value": "Yes please"}]',
        '{"suggestions": [{"label": "Yes", "value": "Yes please"}]}',
    ],
)
async def test_a_single_fenced_suggestion_is_published(payload: str) -> None:
    session, room, replies = _suggestions(ScriptedLLM(f"```json\n{payload}\n```"))

    _add(session, "assistant", "Shall I book it?")
    await asyncio.sleep(1)

    assert room.published[-1] == [{"label": "Yes", "value": "Yes please"}]
    await replies.aclose()


@pytest.mark.parametrize("raw", ["", "Sure! How about: yes", '{"suggestions": "yes"}', "{[}"])
async def test_unusable_model_output_publishes_no_suggestions(raw: str) -> None:
    session, room, replies = _suggestions(ScriptedLLM(raw))

    _add(session, "assistant", "Shall I book it?")
    await asyncio.sleep(1)

    assert room.published == [[]]
    await replies.aclose()


async def test_session_close_cancels_a_suggestion_being_generated() -> None:
    model = ScriptedLLM(_reply("Yes"), _reply("Again"), ttft=0.5, duration=1.0)
    session, room, replies = _suggestions(model)

    _add(session, "assistant", "Shall I book it?")
    await asyncio.sleep(0.2)
    task = replies._task
    session.emit("close", CloseEvent(reason=CloseReason.USER_INITIATED))
    await asyncio.sleep(2)

    assert task is not None and task.cancelled()
    assert room.published == [[]]

    _add(session, "assistant", "Still there?")
    await asyncio.sleep(2)
    assert len(model.requests) == 1
    await replies.aclose()


async def test_aclose_cancels_and_waits_for_a_suggestion_being_generated() -> None:
    model = ScriptedLLM(_reply("Yes"), ttft=0.5, duration=1.0)
    session, room, replies = _suggestions(model)

    _add(session, "assistant", "Shall I book it?")
    await asyncio.sleep(0.2)
    task = replies._task
    await replies.aclose()

    assert task is not None and task.done()
    _add(session, "assistant", "Still there?")
    await asyncio.sleep(2)
    assert room.published == [[]]
