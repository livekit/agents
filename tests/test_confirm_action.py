from __future__ import annotations

import asyncio
import json

import pytest

from livekit.agents import Agent, AgentSession, RunContext, function_tool
from livekit.agents.beta.workflows import ConfirmActionResult, ConfirmActionTask
from livekit.agents.beta.workflows.confirm_action import ON_ENTER_INSTRUCTIONS
from livekit.agents.llm import ChatContext, FunctionCall, FunctionCallOutput, FunctionToolCall

from .fake_llm import FakeLLM, FakeLLMResponse
from .fake_realtime import FakeRealtimeModel

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

READ_BACK = "I will cancel order W1. Shall I go ahead?"


def _tool_call(name: str, call_id: str, **arguments: object) -> FunctionToolCall:
    return FunctionToolCall(name=name, arguments=json.dumps(arguments), call_id=call_id)


def _reply(input: str, content: str = "", *tool_calls: FunctionToolCall) -> FakeLLMResponse:
    return FakeLLMResponse(
        input=input, content=content, ttft=0, duration=0, tool_calls=list(tool_calls)
    )


class Store(Agent):
    def __init__(self, max_replies: int = 2) -> None:
        super().__init__(instructions="store")
        self.cancelled: list[str] = []
        self.answers: list[ConfirmActionResult] = []
        self._max_replies = max_replies

    @function_tool
    async def cancel_order(self, ctx: RunContext, order_id: str) -> str:
        """Cancel an order."""
        answer = await ConfirmActionTask(
            f"cancel order {order_id}",
            chat_ctx=ctx.session.history,
            max_replies=self._max_replies,
        )
        self.answers.append(answer)
        if not answer.confirmed:
            return f"not done: {answer.reply or 'no clear answer'}"
        self.cancelled.append(order_id)
        return f"cancelled {order_id}"


async def test_the_action_runs_after_a_clear_yes() -> None:
    llm = FakeLLM(
        fake_responses=[
            _reply("cancel W1", "", _tool_call("cancel_order", "c1", order_id="W1")),
            _reply(ON_ENTER_INSTRUCTIONS, READ_BACK),
            _reply(
                "yes, go ahead",
                "",
                _tool_call("record_answer", "c2", confirmed=True, reply="yes, go ahead"),
            ),
            _reply("cancelled W1", "Done."),
        ]
    )
    store = Store()
    async with AgentSession(llm=llm) as sess:
        await sess.start(store)

        await asyncio.wait_for(sess.run(user_input="cancel W1"), timeout=5.0)
        assert isinstance(sess.current_agent, ConfirmActionTask)
        assert store.cancelled == []

        await asyncio.wait_for(sess.run(user_input="yes, go ahead"), timeout=5.0)

    assert store.answers == [ConfirmActionResult(confirmed=True, reply="yes, go ahead")]
    assert store.cancelled == ["W1"]
    said = [
        i.text_content for i in store.chat_ctx.items if i.type == "message" and i.role == "user"
    ]
    assert said == ["cancel W1", "yes, go ahead"]


async def test_a_reply_that_is_not_a_yes_leaves_the_action_undone() -> None:
    llm = FakeLLM(
        fake_responses=[
            _reply("cancel W1", "", _tool_call("cancel_order", "c1", order_id="W1")),
            _reply(ON_ENTER_INSTRUCTIONS, READ_BACK),
            _reply(
                "uh-huh, actually just change the address",
                "",
                _tool_call(
                    "record_answer",
                    "c2",
                    confirmed=False,
                    reply="wants to change the address instead",
                ),
            ),
            _reply("not done: wants to change the address instead", "Sure, which address?"),
        ]
    )
    store = Store()
    async with AgentSession(llm=llm) as sess:
        await sess.start(store)
        await asyncio.wait_for(sess.run(user_input="cancel W1"), timeout=5.0)
        await asyncio.wait_for(
            sess.run(user_input="uh-huh, actually just change the address"), timeout=5.0
        )

    assert store.answers == [
        ConfirmActionResult(confirmed=False, reply="wants to change the address instead")
    ]
    assert store.cancelled == []


async def test_the_task_ends_unconfirmed_when_the_last_allowed_reply_gets_no_answer() -> None:
    llm = FakeLLM(
        fake_responses=[
            _reply("cancel W1", "", _tool_call("cancel_order", "c1", order_id="W1")),
            _reply(ON_ENTER_INSTRUCTIONS, READ_BACK),
            _reply("what time is it?", "Shall I cancel order W1?"),
            _reply("not done: no clear answer", "No problem, I left the order as it is."),
        ]
    )
    store = Store(max_replies=1)
    async with AgentSession(llm=llm) as sess:
        await sess.start(store)
        await asyncio.wait_for(sess.run(user_input="cancel W1"), timeout=5.0)
        await asyncio.wait_for(sess.run(user_input="what time is it?"), timeout=5.0)
        assert store.answers == [ConfirmActionResult(confirmed=False, reply="")]

    assert store.cancelled == []


async def test_a_realtime_model_is_refused_with_an_error() -> None:
    errors: list[Exception] = []

    class RealtimeStore(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="store")

        @function_tool
        async def cancel_order(self, ctx: RunContext, order_id: str) -> str:
            """Cancel an order."""
            try:
                await ConfirmActionTask(f"cancel order {order_id}", llm=FakeRealtimeModel())
            except RuntimeError as e:
                errors.append(e)
                return "not done"
            return f"cancelled {order_id}"

    llm = FakeLLM(
        fake_responses=[
            _reply("cancel W1", "", _tool_call("cancel_order", "c1", order_id="W1")),
            _reply("not done", "I could not do that."),
        ]
    )
    async with AgentSession(llm=llm) as sess:
        await sess.start(RealtimeStore())
        await asyncio.wait_for(sess.run(user_input="cancel W1"), timeout=5.0)

    assert len(errors) == 1 and "realtime" in str(errors[0])


def test_the_task_starts_from_the_spoken_conversation_only() -> None:
    history = ChatContext.empty()
    history.add_message(role="system", content="store")
    history.add_message(role="user", content="please cancel W1")
    history.add_message(role="assistant", content="Cancel order W1?")
    history.add_message(role="user", content="yes")
    history.items.append(
        FunctionCall(call_id="c1", name="cancel_order", arguments='{"order_id": "W1"}')
    )
    history.items.append(
        FunctionCallOutput(call_id="c0", name="lookup", output="found", is_error=False)
    )

    task = ConfirmActionTask("cancel order W1", chat_ctx=history)

    assert [(i.role, i.text_content) for i in task.chat_ctx.items if i.type == "message"] == [
        ("user", "please cancel W1"),
        ("assistant", "Cancel order W1?"),
        ("user", "yes"),
    ]
    assert all(i.type == "message" for i in task.chat_ctx.items)
    assert "The action: cancel order W1" in str(task.instructions)
