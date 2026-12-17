"""The approval gate on raw-schema tools, and the optional model check of the person's answer
before an approved call runs (`ApprovalCheck`)."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from typing import Any

import httpx
import pytest

from livekit.agents import Agent, DelegationOptions, RunContext, function_tool
from livekit.agents.a2a import A2ASessionContext
from livekit.agents.llm import ApprovalCheck
from livekit.agents.storage import ContextStore
from tests.fakes import FakeLLM, Hang, tool_call

from .a2a_door import message_send
from .conftest import A2AHandler

MOVE_SCHEMA = {
    "name": "move_booking",
    "description": "Move the booking to another day.",
    "parameters": {
        "type": "object",
        "properties": {"booking": {"type": "string"}, "day": {"type": "string"}},
        "required": ["booking", "day"],
    },
}


def routing() -> DelegationOptions:
    """Admits each human message as the answer to the one presented read-back."""
    return DelegationOptions(
        routing_model=FakeLLM(
            lambda _: tool_call("route_input_response", candidates=[0], unclear=False)
        )
    )


def verdict(agreed: bool, values_match: bool, mismatch: str = "") -> str:
    return json.dumps({"agreed": agreed, "values_match": values_match, "mismatch": mismatch})


async def converse(agent: Agent[Any, Any], *messages: str) -> list[Any]:
    store, delegation = ContextStore(), routing()
    return [await agent.run(m, context=store.bind(), delegation=delegation) for m in messages]


def outputs(result: Any) -> list[str]:
    return [i.output for i in result.new_messages() if i.type == "function_call_output"]


def mover(
    model: FakeLLM, moved: list[dict[str, Any]], needs_approval: Any = True
) -> Agent[Any, Any]:
    async def move(ctx: RunContext, raw_arguments: dict[str, Any]) -> str:
        moved.append(raw_arguments)
        return "moved"

    tool = function_tool(move, raw_schema=MOVE_SCHEMA, needs_approval=needs_approval)
    return Agent(instructions="Help.", llm=model, tools=[tool])


MOVE = {"booking": "B7", "day": "friday"}


async def test_a_raw_schema_tool_asks_and_runs_only_on_the_granted_repeat() -> None:
    moved: list[dict[str, Any]] = []
    model = FakeLLM(
        [tool_call("move_booking", **MOVE), tool_call("move_booking", **MOVE), "Moved."]
    )

    asked, answered = await converse(mover(model, moved), "move B7 to friday", "yes")

    assert asked.status == "input_required"
    assert asked.question == (
        "Please confirm: Move the booking to another day (booking='B7', day='friday'). Yes or no?"
    )
    assert answered.status == "completed" and answered.output == "Moved."
    assert moved == [MOVE]


async def test_a_raw_schema_tool_repeated_without_an_answer_asks_again() -> None:
    moved: list[dict[str, Any]] = []
    model = FakeLLM([[tool_call("move_booking", **MOVE)], tool_call("move_booking", **MOVE)])
    agent = mover(model, moved)

    first = await agent.run("move B7 to friday")
    again = await agent.run("move it", message_history=first.all_messages())

    assert first.status == again.status == "input_required"
    assert moved == []


async def test_a_raw_schema_read_back_function_gets_the_raw_arguments() -> None:
    def read_back(ctx: RunContext, raw_arguments: dict[str, Any]) -> str:
        return f"Move {raw_arguments['booking']} to {raw_arguments['day']}?"

    moved: list[dict[str, Any]] = []
    model = FakeLLM([tool_call("move_booking", **MOVE)])

    [asked] = await converse(mover(model, moved, read_back), "move B7 to friday")

    assert asked.status == "input_required" and asked.question == "Move B7 to friday?"
    assert moved == []


def checked(
    judge: FakeLLM, moved: list[dict[str, Any]], *, second: dict[str, Any] = MOVE
) -> Agent[Any, Any]:
    model = FakeLLM(
        [tool_call("move_booking", **MOVE), tool_call("move_booking", **second), "Done."]
    )
    return mover(model, moved, ApprovalCheck(llm=judge, timeout=1.0))


async def test_the_check_runs_an_answer_it_finds_agreed_with_matching_values() -> None:
    moved: list[dict[str, Any]] = []
    judge = FakeLLM([verdict(True, True)])

    _, answered = await converse(checked(judge, moved), "move B7 to friday", "yes, friday")

    assert moved == [MOVE] and outputs(answered)[-1] == "moved"
    [request] = judge.requests
    prompt = request.items[-1].text_content or ""
    assert "move_booking" in prompt and json.dumps(MOVE, sort_keys=True) in prompt
    assert "(booking='B7', day='friday')" in prompt  # the read-back
    assert "yes, friday" in prompt  # the person's reply
    assert "move B7 to friday" in prompt  # the conversation's end


async def test_the_check_holds_a_call_whose_values_differ_and_names_them() -> None:
    moved: list[dict[str, Any]] = []
    judge = FakeLLM([verdict(True, False, "day is friday, the person agreed to monday.")])

    _, answered = await converse(checked(judge, moved), "move B7 to friday", "yes")

    assert moved == []
    assert "day is friday, the person agreed to monday." in outputs(answered)[-1]
    assert "not run" in outputs(answered)[-1]
    calls = [i for i in answered.new_messages() if i.type == "function_call"]
    assert calls[-1].extra["lk.approval"] == "granted"
    assert calls[-1].extra["lk.approval_check"] == "values_differ"


async def test_the_check_holds_an_answer_that_is_not_agreement() -> None:
    moved: list[dict[str, Any]] = []
    judge = FakeLLM([verdict(False, True)])

    _, answered = await converse(checked(judge, moved), "move B7 to friday", "hmm, how much?")

    assert moved == []
    assert "did not agree" in outputs(answered)[-1]


async def test_a_failed_check_holds_the_call() -> None:
    moved: list[dict[str, Any]] = []
    judge = FakeLLM([RuntimeError("judge down")])

    _, answered = await converse(checked(judge, moved), "move B7 to friday", "yes")

    assert moved == []
    assert "could not be checked" in outputs(answered)[-1]


async def test_an_unreadable_check_answer_holds_the_call() -> None:
    moved: list[dict[str, Any]] = []
    judge = FakeLLM(["sure, looks fine"])

    _, answered = await converse(checked(judge, moved), "move B7 to friday", "yes")

    assert moved == [] and "could not be checked" in outputs(answered)[-1]


async def test_a_check_that_times_out_holds_the_call() -> None:
    moved: list[dict[str, Any]] = []
    hang = Hang()
    judge = FakeLLM([[hang]])
    model = FakeLLM([tool_call("move_booking", **MOVE), tool_call("move_booking", **MOVE), "x"])
    agent = mover(model, moved, ApprovalCheck(llm=judge, timeout=0.05))

    _, answered = await converse(agent, "move B7 to friday", "yes")

    assert moved == [] and "could not be checked" in outputs(answered)[-1]
    assert hang.ended.is_set()


async def test_a_held_call_spends_its_answer() -> None:
    """A call the check held consumed its grant: a repeat asks the person again."""
    moved: list[dict[str, Any]] = []
    judge = FakeLLM([verdict(False, True)])
    model = FakeLLM(
        [
            tool_call("move_booking", **MOVE),
            tool_call("move_booking", **MOVE),
            tool_call("move_booking", **MOVE),
        ]
    )
    agent = mover(model, moved, ApprovalCheck(llm=judge, timeout=1.0))

    _, answered = await converse(agent, "move B7 to friday", "maybe")

    assert answered.status == "input_required" and moved == []
    assert len(judge.requests) == 1


async def test_a_typed_tool_takes_the_check_too() -> None:
    moved: list[str] = []
    judge = FakeLLM([verdict(True, True)])
    model = FakeLLM([tool_call("cancel", day="friday"), tool_call("cancel", day="friday"), "ok"])
    desk = Agent(instructions="Help.", llm=model)

    @desk.tool(needs_approval=ApprovalCheck(llm=judge))
    async def cancel(ctx: RunContext, day: str) -> str:
        """Cancel the booking on a day."""
        moved.append(day)
        return "cancelled"

    asked, answered = await converse(desk, "cancel friday", "yes")

    assert (
        asked.question == "Please confirm: Cancel the booking on a day (day='friday'). Yes or no?"
    )
    assert moved == ["friday"] and answered.output == "ok"


async def test_the_check_with_a_read_back_function_judges_that_read_back() -> None:
    def read_back(ctx: RunContext, raw_arguments: dict[str, Any]) -> str:
        return f"Shall I move {raw_arguments['booking']} to {raw_arguments['day']}?"

    moved: list[dict[str, Any]] = []
    judge = FakeLLM([verdict(True, True)])
    model = FakeLLM([tool_call("move_booking", **MOVE), tool_call("move_booking", **MOVE), "x"])
    agent = mover(model, moved, ApprovalCheck(llm=judge, read_back=read_back))

    asked, _ = await converse(agent, "move B7 to friday", "yes")

    assert asked.question == "Shall I move B7 to friday?" and moved == [MOVE]
    assert "Shall I move B7 to friday?" in (judge.requests[0].items[-1].text_content or "")


def test_the_check_needs_a_positive_timeout() -> None:
    with pytest.raises(ValueError):
        ApprovalCheck(llm=FakeLLM(), timeout=0)


async def test_a_checked_approval_crosses_an_a2a_door_with_a_bound_session(
    a2a_door: Callable[[A2AHandler], AbstractAsyncContextManager[httpx.AsyncClient]],
) -> None:
    """The read-back is the endpoint's input request, and the next message in its context is
    the answer when the handler runs a bound conversation with response routing."""
    moved: list[dict[str, Any]] = []
    agent = checked(FakeLLM([verdict(True, True)]), moved)
    delegation = routing()

    async def handler(ctx: A2ASessionContext) -> object:
        return await agent.run(ctx.message, context=ctx.store.bind(), delegation=delegation)

    async with a2a_door(handler) as door:
        asked = (await door.post("/v1", json=message_send("move B7 to friday"))).json()
        task = asked["result"]["task"]
        answer = message_send("yes", "m2", context_id=task["contextId"])
        answered = (await door.post("/v1", json=answer)).json()

    assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
    assert "booking='B7', day='friday'" in task["status"]["message"]["parts"][0]["text"]
    assert answered["result"]["task"]["status"]["state"] == "TASK_STATE_COMPLETED"
    assert moved == [MOVE]


POLICY = "A booking can be moved only when its status is open. Moved bookings keep their price."


def policy_verdict(policy_ok: bool, reason: str = "") -> str:
    return json.dumps(
        {
            "agreed": True,
            "values_match": True,
            "mismatch": "",
            "policy_ok": policy_ok,
            "policy_reason": reason,
        }
    )


def looked_up_then_moved(
    judge: FakeLLM, moved: list[dict[str, Any]], policy: str | None
) -> Agent[Any, Any]:
    """Looks the booking up, then asks to move it, then repeats the call after the answer."""

    async def look_up(ctx: RunContext, booking: str) -> str:
        return f"booking {booking}: status closed, day monday"

    async def move(ctx: RunContext, raw_arguments: dict[str, Any]) -> str:
        moved.append(raw_arguments)
        return "moved"

    model = FakeLLM(
        [
            tool_call("look_up", booking="B7"),
            tool_call("move_booking", **MOVE),
            tool_call("move_booking", **MOVE),
            "Done.",
        ]
    )
    tools = [
        function_tool(look_up, name="look_up", description="Look a booking up."),
        function_tool(
            move,
            raw_schema=MOVE_SCHEMA,
            needs_approval=ApprovalCheck(llm=judge, timeout=1.0, policy=policy),
        ),
    ]
    return Agent(instructions="Help.", llm=model, tools=tools)


async def test_a_change_the_policy_does_not_allow_is_not_run_with_the_rule() -> None:
    moved: list[dict[str, Any]] = []
    judge = FakeLLM([policy_verdict(False, "Only an open booking can be moved.")])
    agent = looked_up_then_moved(judge, moved, POLICY)

    _, answered = await converse(agent, "move B7 to friday", "yes")

    assert moved == []
    held = outputs(answered)[-1]
    assert "not run" in held and "because of the policy" in held
    assert "Only an open booking can be moved." in held
    calls = [i for i in answered.new_messages() if i.type == "function_call"]
    assert calls[-1].extra["lk.approval_check"] == "policy_not_met"


async def test_the_policy_check_reads_the_policy_and_the_records_looked_up() -> None:
    moved: list[dict[str, Any]] = []
    judge = FakeLLM([policy_verdict(True)])
    agent = looked_up_then_moved(judge, moved, POLICY)

    _, answered = await converse(agent, "move B7 to friday", "yes")

    assert moved == [MOVE] and outputs(answered)[-1] == "moved"
    [request] = judge.requests
    system = request.items[0].text_content or ""
    prompt = request.items[-1].text_content or ""
    assert "policy_ok" in system and "policy_reason" in system
    assert POLICY in prompt
    assert "look_up: booking B7: status closed, day monday" in prompt
    assert "waiting for the person's answer" not in prompt


async def test_an_answer_without_the_policy_fields_is_unreadable_with_a_policy() -> None:
    moved: list[dict[str, Any]] = []
    judge = FakeLLM([verdict(True, True)])
    agent = looked_up_then_moved(judge, moved, POLICY)

    _, answered = await converse(agent, "move B7 to friday", "yes")

    assert moved == [] and "could not be checked" in outputs(answered)[-1]


async def test_without_a_policy_the_check_reads_no_policy_or_records() -> None:
    moved: list[dict[str, Any]] = []
    judge = FakeLLM([verdict(True, True)])
    agent = looked_up_then_moved(judge, moved, None)

    _, answered = await converse(agent, "move B7 to friday", "yes")

    assert moved == [MOVE]
    [request] = judge.requests
    assert "policy" not in (request.items[0].text_content or "")
    prompt = request.items[-1].text_content or ""
    assert "status closed" not in prompt and "The policy" not in prompt


def test_the_records_read_by_the_policy_check_are_most_recent_first_within_the_budget() -> None:
    from livekit.agents.llm import FunctionCall, FunctionCallOutput
    from livekit.agents.voice.approval_check import _tool_results

    history: list[Any] = []
    for n, text in enumerate(["a" * 50, "b" * 50, "c" * 50]):
        history.append(FunctionCall(call_id=f"c{n}", name=f"read{n}", arguments="{}"))
        history.append(FunctionCallOutput(call_id=f"c{n}", output=text, is_error=False))

    assert _tool_results(history, 80) == [("read2", "c" * 50), ("read1", "b" * 30)]
    assert _tool_results(history, 0) == []
