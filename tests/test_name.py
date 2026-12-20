from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from livekit.agents import beta
from livekit.agents.llm.chat_context import Instructions
from livekit.agents.llm.tool_context import ToolError

pytestmark = pytest.mark.unit


def _ctx(modality: str) -> Any:
    return SimpleNamespace(
        speech_handle=SimpleNamespace(input_details=SimpleNamespace(modality=modality))
    )


def _tool(task: beta.workflows.GetNameTask, tool_id: str) -> Any:
    return next(t for t in task.tools if t.id == tool_id)


def _result(task: beta.workflows.GetNameTask) -> beta.workflows.GetNameResult:
    # awaiting the task needs a running agent, so read its completed future directly
    return task._AgentTask__fut.result()  # type: ignore[attr-defined, no-any-return]


async def test_name_without_a_middle_name_asks_for_one_before_completing() -> None:
    task = beta.workflows.GetNameTask(middle_name=True, last_name=True)

    reply = await _tool(task, "update_name")(
        ctx=_ctx("text"), first_name="Priya", last_name="Sharma"
    )

    assert not task.done()
    assert reply is not None and "middle name" in reply and "no_middle_name" in reply


async def test_name_completes_in_one_call_when_the_user_has_no_middle_name() -> None:
    # "I'm Priya Sharma and I don't have a middle name" is answered in the same turn
    task = beta.workflows.GetNameTask(middle_name=True, last_name=True)

    await _tool(task, "update_name")(
        ctx=_ctx("text"), first_name="Priya", last_name="Sharma", no_middle_name=True
    )

    assert task.done()
    assert _result(task) == beta.workflows.GetNameResult(
        first_name="Priya", middle_name=None, last_name="Sharma"
    )


async def test_name_completes_when_the_user_answers_they_have_no_middle_name() -> None:
    task = beta.workflows.GetNameTask(middle_name=True, last_name=True)
    update_name = _tool(task, "update_name")
    ctx = _ctx("text")

    await update_name(ctx=ctx, first_name="Priya", last_name="Sharma")
    assert not task.done()

    await update_name(ctx=ctx, first_name="Priya", last_name="Sharma", no_middle_name=True)

    assert _result(task) == beta.workflows.GetNameResult(
        first_name="Priya", middle_name=None, last_name="Sharma"
    )


async def test_name_completes_with_a_middle_name_given_after_the_first_update() -> None:
    task = beta.workflows.GetNameTask(middle_name=True)
    update_name = _tool(task, "update_name")
    ctx = _ctx("text")

    await update_name(ctx=ctx, first_name="Priya")
    assert not task.done()

    await update_name(ctx=ctx, first_name="Priya", middle_name="Devi")

    assert _result(task) == beta.workflows.GetNameResult(first_name="Priya", middle_name="Devi")


async def test_name_with_a_middle_name_completes_right_away() -> None:
    task = beta.workflows.GetNameTask(middle_name=True, last_name=True)

    await _tool(task, "update_name")(
        ctx=_ctx("text"), first_name="Priya", middle_name="Devi", last_name="Sharma"
    )

    assert _result(task) == beta.workflows.GetNameResult(
        first_name="Priya", middle_name="Devi", last_name="Sharma"
    )


async def test_name_without_a_middle_name_completes_when_none_is_collected() -> None:
    task = beta.workflows.GetNameTask(last_name=True)

    await _tool(task, "update_name")(ctx=_ctx("text"), first_name="Priya", last_name="Sharma")

    assert _result(task) == beta.workflows.GetNameResult(first_name="Priya", last_name="Sharma")


async def test_name_without_a_middle_name_is_read_back_and_confirmed() -> None:
    task = beta.workflows.GetNameTask(middle_name=True, last_name=True)

    reply = await _tool(task, "update_name")(
        ctx=_ctx("audio"), first_name="Priya", last_name="Sharma"
    )

    assert not task.done()
    assert reply is not None and "updated to Priya Sharma\n" in reply
    assert "middle name" in reply

    await _tool(task, "confirm_name")()

    assert _result(task) == beta.workflows.GetNameResult(
        first_name="Priya", middle_name=None, last_name="Sharma"
    )


async def test_name_still_requires_the_first_and_last_name() -> None:
    task = beta.workflows.GetNameTask(middle_name=True, last_name=True)
    update_name = _tool(task, "update_name")

    with pytest.raises(ToolError, match="last name is required"):
        await update_name(ctx=_ctx("text"), first_name="Priya", middle_name="Devi")
    with pytest.raises(ToolError, match="first name is required"):
        await update_name(ctx=_ctx("text"), middle_name="Devi", last_name="Sharma")

    assert not task.done()


@pytest.mark.parametrize("middle_name", [True, False])
def test_name_instructions_say_the_middle_name_is_optional_only_when_collected(
    middle_name: bool,
) -> None:
    task = beta.workflows.GetNameTask(middle_name=middle_name, last_name=True)

    instructions = task.instructions
    assert isinstance(instructions, Instructions)
    for text in (instructions.text, instructions.audio):
        assert ("middle name is optional" in (text or "")) is middle_name
