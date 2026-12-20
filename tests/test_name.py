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


def _result(task: beta.workflows.GetNameTask) -> beta.workflows.GetNameResult:
    # awaiting the task needs a running agent, so read its completed future directly
    return task._AgentTask__fut.result()  # type: ignore[attr-defined, no-any-return]


def _confirm_name(task: beta.workflows.GetNameTask) -> Any:
    return next(t for t in task.tools if t.id == "confirm_name")


async def test_name_without_a_middle_name_asks_for_one_before_completing() -> None:
    task = beta.workflows.GetNameTask(middle_name=True, last_name=True)

    reply = await task._update_name_impl(_ctx("text"), first_name="Priya", last_name="Sharma")

    assert not task.done()
    assert reply is not None and "middle name" in reply and "confirm_name" in reply


async def test_name_completes_without_a_middle_name_when_the_user_has_none() -> None:
    task = beta.workflows.GetNameTask(middle_name=True, last_name=True)

    await task._update_name_impl(_ctx("text"), first_name="Priya", last_name="Sharma")
    await _confirm_name(task)()

    assert task.done()
    assert _result(task) == beta.workflows.GetNameResult(
        first_name="Priya", middle_name=None, last_name="Sharma"
    )


async def test_name_completes_with_a_middle_name_given_after_the_first_update() -> None:
    task = beta.workflows.GetNameTask(middle_name=True)
    ctx = _ctx("text")

    await task._update_name_impl(ctx, first_name="Priya")
    assert not task.done()

    await task._update_name_impl(ctx, first_name="Priya", middle_name="Devi")

    assert task.done()
    assert _result(task) == beta.workflows.GetNameResult(first_name="Priya", middle_name="Devi")


async def test_name_with_a_middle_name_completes_right_away() -> None:
    task = beta.workflows.GetNameTask(middle_name=True, last_name=True)

    await task._update_name_impl(
        _ctx("text"), first_name="Priya", middle_name="Devi", last_name="Sharma"
    )

    assert _result(task) == beta.workflows.GetNameResult(
        first_name="Priya", middle_name="Devi", last_name="Sharma"
    )


async def test_name_without_a_middle_name_completes_without_one_when_not_collected() -> None:
    task = beta.workflows.GetNameTask(last_name=True)

    await task._update_name_impl(_ctx("text"), first_name="Priya", last_name="Sharma")

    assert _result(task) == beta.workflows.GetNameResult(
        first_name="Priya", middle_name=None, last_name="Sharma"
    )


async def test_name_without_a_middle_name_is_read_back_and_confirmed() -> None:
    task = beta.workflows.GetNameTask(middle_name=True, last_name=True)

    reply = await task._update_name_impl(_ctx("audio"), first_name="Priya", last_name="Sharma")

    assert not task.done()
    assert reply is not None and "updated to Priya Sharma\n" in reply
    assert "middle name" in reply

    await _confirm_name(task)()

    assert _result(task) == beta.workflows.GetNameResult(
        first_name="Priya", middle_name=None, last_name="Sharma"
    )


async def test_name_still_requires_the_first_and_last_name() -> None:
    task = beta.workflows.GetNameTask(middle_name=True, last_name=True)

    with pytest.raises(ToolError, match="last name is required"):
        await task._update_name_impl(_ctx("text"), first_name="Priya", middle_name="Devi")
    with pytest.raises(ToolError, match="first name is required"):
        await task._update_name_impl(_ctx("text"), middle_name="Devi", last_name="Sharma")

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
