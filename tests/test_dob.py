from datetime import date, time
from types import SimpleNamespace
from typing import Any

import pytest

from livekit.agents import beta

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_dob_two_digit_year_normalized() -> None:
    # The prompt asks the model to normalize two-digit years, but smaller/faster
    # models often pass the spoken value through literally. The tool layer must not
    # accept "90" as year 90 AD. https://github.com/livekit/agents/issues/6067
    task = beta.workflows.GetDOBTask(require_confirmation=True)

    await task._update_dob_impl(90, 5, 15, ctx=None)  # type: ignore[arg-type]
    assert task._current_dob == date(1990, 5, 15)

    await task._update_dob_impl(5, 3, 1, ctx=None)  # type: ignore[arg-type]
    assert task._current_dob == date(2005, 3, 1)


@pytest.mark.asyncio
async def test_dob_four_digit_year_unchanged() -> None:
    task = beta.workflows.GetDOBTask(require_confirmation=True)

    await task._update_dob_impl(1962, 7, 4, ctx=None)  # type: ignore[arg-type]
    assert task._current_dob == date(1962, 7, 4)

    await task._update_dob_impl(2001, 12, 31, ctx=None)  # type: ignore[arg-type]
    assert task._current_dob == date(2001, 12, 31)


def _tool(task: beta.workflows.GetDOBTask, tool_id: str) -> Any:
    return next(t for t in task.tools if t.id == tool_id)


@pytest.mark.asyncio
async def test_dob_waits_for_the_time_of_birth() -> None:
    task = beta.workflows.GetDOBTask(include_time=True, require_confirmation=False)

    result = await _tool(task, "update_dob")(year=1990, month=5, day=15, ctx=None)
    assert not task.done()
    assert "update_time" in result

    await _tool(task, "update_time")(hour=15, minute=0, ctx=None)
    assert task.done()
    assert (task._current_dob, task._current_time) == (date(1990, 5, 15), time(15, 0))


@pytest.mark.asyncio
@pytest.mark.parametrize("date_first", [True, False])
async def test_dob_completes_without_a_time_the_user_does_not_know(date_first: bool) -> None:
    task = beta.workflows.GetDOBTask(include_time=True, require_confirmation=False)

    calls = [
        ("update_dob", {"year": 1990, "month": 5, "day": 15}),
        ("decline_time_capture", {}),
    ]
    first, second = calls if date_first else reversed(calls)

    await _tool(task, first[0])(**first[1], ctx=None)
    assert not task.done()

    await _tool(task, second[0])(**second[1], ctx=None)
    assert task.done()
    assert (task._current_dob, task._current_time) == (date(1990, 5, 15), None)


@pytest.mark.asyncio
async def test_dob_typed_date_is_confirmed_when_the_time_is_declined_by_voice() -> None:
    def ctx(modality: str) -> Any:
        return SimpleNamespace(
            speech_handle=SimpleNamespace(input_details=SimpleNamespace(modality=modality))
        )

    task = beta.workflows.GetDOBTask(include_time=True)
    await task._update_dob_impl(1990, 5, 15, ctx=ctx("text"))
    await _tool(task, "decline_time_capture")(ctx=ctx("audio"))
    assert not task.done()

    await _tool(task, "confirm_dob")()
    assert task.done()


@pytest.mark.asyncio
async def test_dob_without_include_time_completes_on_the_date() -> None:
    task = beta.workflows.GetDOBTask(require_confirmation=False)

    await _tool(task, "update_dob")(year=1990, month=5, day=15, ctx=None)
    assert task.done()
