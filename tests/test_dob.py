from datetime import date, time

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


@pytest.mark.asyncio
async def test_dob_include_time_waits_for_time_without_confirmation() -> None:
    task = beta.workflows.GetDOBTask(include_time=True, require_confirmation=False)
    update_dob = next(t for t in task.tools if t.id == "update_dob")
    update_time = next(t for t in task.tools if t.id == "update_time")

    result: beta.workflows.GetDOBResult | None = None
    orig_complete = task.complete

    def capture(value: object) -> None:
        nonlocal result
        assert isinstance(value, beta.workflows.GetDOBResult)
        result = value
        orig_complete(value)

    task.complete = capture  # type: ignore[method-assign]
    reply = await update_dob(year=1990, month=5, day=15, ctx=None)  # type: ignore[arg-type]
    assert not task.done()
    assert reply is not None
    assert "skip_time" in {t.id for t in task.tools}

    await update_time(hour=15, minute=0, ctx=None)  # type: ignore[arg-type]
    assert task.done()
    assert result == beta.workflows.GetDOBResult(
        date_of_birth=date(1990, 5, 15),
        time_of_birth=time(15, 0),
    )


@pytest.mark.asyncio
async def test_dob_include_time_can_skip_time_without_confirmation() -> None:
    task = beta.workflows.GetDOBTask(include_time=True, require_confirmation=False)
    update_dob = next(t for t in task.tools if t.id == "update_dob")

    result: beta.workflows.GetDOBResult | None = None
    orig_complete = task.complete

    def capture(value: object) -> None:
        nonlocal result
        assert isinstance(value, beta.workflows.GetDOBResult)
        result = value
        orig_complete(value)

    task.complete = capture  # type: ignore[method-assign]
    await update_dob(year=1990, month=5, day=15, ctx=None)  # type: ignore[arg-type]
    assert not task.done()
    skip_time = next(t for t in task.tools if t.id == "skip_time")

    await skip_time(ctx=None)  # type: ignore[arg-type]
    assert task.done()
    assert result == beta.workflows.GetDOBResult(
        date_of_birth=date(1990, 5, 15),
        time_of_birth=None,
    )


@pytest.mark.asyncio
async def test_dob_skip_time_declared_upfront_and_guards_date() -> None:
    task = beta.workflows.GetDOBTask(include_time=True, require_confirmation=False)
    skip_time = next(t for t in task.tools if t.id == "skip_time")

    reply = await skip_time(ctx=None)  # type: ignore[arg-type]
    assert not task.done()
    assert reply is not None
    assert "No date of birth" in reply


@pytest.mark.asyncio
async def test_dob_include_time_completes_when_time_given_first() -> None:
    task = beta.workflows.GetDOBTask(include_time=True, require_confirmation=False)
    update_dob = next(t for t in task.tools if t.id == "update_dob")
    update_time = next(t for t in task.tools if t.id == "update_time")

    result: beta.workflows.GetDOBResult | None = None
    orig_complete = task.complete

    def capture(value: object) -> None:
        nonlocal result
        assert isinstance(value, beta.workflows.GetDOBResult)
        result = value
        orig_complete(value)

    task.complete = capture  # type: ignore[method-assign]
    await update_time(hour=8, minute=30, ctx=None)  # type: ignore[arg-type]
    assert not task.done()

    await update_dob(year=1990, month=5, day=15, ctx=None)  # type: ignore[arg-type]
    assert task.done()
    assert result == beta.workflows.GetDOBResult(
        date_of_birth=date(1990, 5, 15),
        time_of_birth=time(8, 30),
    )
