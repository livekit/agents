from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest

from livekit.agents import beta
from livekit.agents.beta.workflows.dob import _reads_both_ways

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


@pytest.mark.parametrize(
    "user_texts, month, day, expected",
    [
        (["03/04/1990"], 3, 4, True),
        (["1990", "03/04"], 3, 4, True),
        (["15/01/1990"], 1, 15, False),
        (["04/04/1990"], 4, 4, False),
        (["1990-04-03"], 4, 3, False),
    ],
)
def test_dob_reads_both_ways(user_texts: list[str], month: int, day: int, expected: bool) -> None:
    assert _reads_both_ways(user_texts, month, day) is expected


def _text_ctx() -> Any:
    return SimpleNamespace(
        speech_handle=SimpleNamespace(input_details=SimpleNamespace(modality="text"))
    )


async def _say(task: beta.workflows.GetDOBTask, text: str) -> None:
    chat_ctx = task.chat_ctx.copy()
    chat_ctx.add_message(role="user", content=text)
    await task.update_chat_ctx(chat_ctx)


@pytest.mark.asyncio
async def test_dob_text_mode_confirms_a_date_that_reads_both_ways() -> None:
    task = beta.workflows.GetDOBTask()
    await _say(task, "03/04/1990")

    await task._update_dob_impl(1990, 3, 4, ctx=_text_ctx())
    assert not task.done()
    assert any(t.id == "confirm_dob" for t in task.tools)


@pytest.mark.asyncio
async def test_dob_corrected_order_is_read_back_before_completing() -> None:
    task = beta.workflows.GetDOBTask()
    await _say(task, "03/04/1990")
    await task._update_dob_impl(1990, 3, 4, ctx=_text_ctx())

    await _say(task, "no, the other way round")
    await task._update_dob_impl(1990, 4, 3, ctx=_text_ctx())
    assert not task.done()

    confirm_dob = next(t for t in task.tools if t.id == "confirm_dob")
    await confirm_dob()
    assert task.done()
    assert task._current_dob == date(1990, 4, 3)


@pytest.mark.asyncio
async def test_dob_time_read_back_includes_a_date_that_reads_both_ways() -> None:
    task = beta.workflows.GetDOBTask(include_time=True)
    await _say(task, "03/04/1990")
    await task._update_dob_impl(1990, 3, 4, ctx=_text_ctx())

    update_time = next(t for t in task.tools if t.id == "update_time")
    response = await update_time(8, 30, ctx=_text_ctx())
    assert "Repeat the date and time back" in response
