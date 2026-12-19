from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from livekit.agents.beta.workflows.credit_card import (
    GetCardNumberTask,
    GetExpirationDateTask,
    GetSecurityCodeTask,
)

pytestmark = pytest.mark.unit


def _record_completions(task: Any) -> list[Any]:
    results: list[Any] = []
    orig_complete = task.complete

    def _complete(res: Any) -> None:
        results.append(res)
        orig_complete(res)

    task.complete = _complete
    return results


@pytest.mark.asyncio
async def test_stale_confirm_card_number_rejected() -> None:
    task = GetCardNumberTask(require_confirmation=True)
    completed = _record_completions(task)

    await task._update_card_number_impl(None, "4111111111111111")  # type: ignore[arg-type]
    stale_confirm: Any = next(t for t in task.tools if t.id == "confirm_card_number")

    await task._update_card_number_impl(None, "4242424242424242")  # type: ignore[arg-type]
    current_confirm: Any = next(t for t in task.tools if t.id == "confirm_card_number")

    msg = await stale_confirm("4111111111111111")
    assert msg is not None and "changed since confirmation" in msg
    assert not task.done()

    assert await current_confirm("4242424242424242") is None
    assert task.done()
    assert len(completed) == 1 and completed[0].card_number == "4242424242424242"


@pytest.mark.asyncio
async def test_stale_confirm_security_code_rejected() -> None:
    task = GetSecurityCodeTask(require_confirmation=True)
    completed = _record_completions(task)

    await task._update_security_code_impl(None, "123")  # type: ignore[arg-type]
    stale_confirm: Any = next(t for t in task.tools if t.id == "confirm_security_code")

    await task._update_security_code_impl(None, "456")  # type: ignore[arg-type]
    current_confirm: Any = next(t for t in task.tools if t.id == "confirm_security_code")

    msg = await stale_confirm("123")
    assert msg is not None and "changed since confirmation" in msg
    assert not task.done()

    assert await current_confirm("456") is None
    assert task.done()
    assert len(completed) == 1 and completed[0].security_code == "456"


@pytest.mark.asyncio
async def test_stale_confirm_expiration_date_rejected() -> None:
    task = GetExpirationDateTask(require_confirmation=True)
    completed = _record_completions(task)
    future_year_1 = (date.today().year + 2) % 100
    future_year_2 = (date.today().year + 3) % 100

    await task._update_expiration_date_impl(None, 4, future_year_1)  # type: ignore[arg-type]
    stale_confirm: Any = next(t for t in task.tools if t.id == "confirm_expiration_date")

    await task._update_expiration_date_impl(None, 11, future_year_2)  # type: ignore[arg-type]
    current_confirm: Any = next(t for t in task.tools if t.id == "confirm_expiration_date")

    msg = await stale_confirm(4, future_year_1)
    assert msg is not None and "changed since confirmation" in msg
    assert not task.done()

    assert await current_confirm(11, future_year_2) is None
    assert task.done()
    assert len(completed) == 1 and completed[0].date == f"11/{future_year_2:02d}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw",
    [
        "411111111111111\u00b2",
        "\u0664" + "\u0661" * 15,
        # Dropping the trailing fullwidth digit leaves 424242424242424, which is 15 digits and Luhn-valid.
        "424242424242424\uff12",
    ],
)
async def test_card_number_rejects_non_ascii_digits(raw: str) -> None:
    task = GetCardNumberTask(require_confirmation=False)

    assert task.validate_card_number(raw) is False

    msg = await task._update_card_number_impl(None, raw)  # type: ignore[arg-type]
    assert msg is not None
    assert not task.done()


@pytest.mark.asyncio
async def test_card_number_confirmation_rejects_non_ascii_digits() -> None:
    task = GetCardNumberTask(require_confirmation=True)
    completed = _record_completions(task)

    # Mixed ASCII + fullwidth input must be rejected before confirmation is installed.
    msg = await task._update_card_number_impl(None, "424242424242424\uff12")  # type: ignore[arg-type]
    assert msg is not None
    assert not any(t.id == "confirm_card_number" for t in task.tools)
    assert not task.done()

    # Valid ASCII card number followed by mixed-script confirmation must not confirm.
    await task._update_card_number_impl(None, "424242424242424")  # type: ignore[arg-type]
    confirm_tool: Any = next(t for t in task.tools if t.id == "confirm_card_number")
    confirm_msg = await confirm_tool("424242424242424\uff12")
    assert confirm_msg is not None and "does not match" in confirm_msg
    assert not task.done()
    assert completed == []

    # Formatting separators (spaces and dashes) remain accepted.
    assert await confirm_tool("4242-4242 4242-424") is None
    assert task.done()
    assert len(completed) == 1 and completed[0].card_number == "424242424242424"


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["12\u00b2", "\u0661\u0662\u0663"])
async def test_security_code_rejects_non_ascii_digits(code: str) -> None:
    task = GetSecurityCodeTask(require_confirmation=False)

    msg = await task._update_security_code_impl(None, code)  # type: ignore[arg-type]
    assert msg is not None and "invalid" in msg.lower()
    assert not task.done()
