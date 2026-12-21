from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from livekit.agents import beta
from livekit.agents.llm.chat_context import Instructions
from livekit.agents.llm.tool_context import ToolError
from livekit.agents.types import NOT_GIVEN, NotGivenOr

pytestmark = pytest.mark.unit


def _audio_ctx() -> Any:
    return SimpleNamespace(
        speech_handle=SimpleNamespace(input_details=SimpleNamespace(modality="audio"))
    )


@pytest.mark.asyncio
async def test_email_is_spelled_once_a_confirmation_is_refused() -> None:
    task = beta.workflows.GetEmailTask()
    ctx = _audio_ctx()

    first = await task._update_email_impl("shayne.cole@gmail.com", ctx)
    second = await task._update_email_impl("shayne.cole@gmail.com", ctx)

    assert first is not None and second is not None
    assert first != second
    assert "s h a y n e dot c o l e at g m a i l dot c o m" in second


@pytest.mark.asyncio
async def test_email_spelling_speaks_every_allowed_symbol_as_a_word() -> None:
    task = beta.workflows.GetEmailTask(verify_spelling=True)

    result = await task._update_email_impl("a.b_c-d+e%f@my-mail.co.uk", _audio_ctx())

    assert result is not None
    assert (
        "a dot b underscore c dash d plus e percent f at m y dash m a i l dot c o dot u k" in result
    )


@pytest.mark.asyncio
async def test_email_with_verify_spelling_is_spelled_from_the_start() -> None:
    task = beta.workflows.GetEmailTask(verify_spelling=True)
    ctx = _audio_ctx()

    first = await task._update_email_impl("shayne.cole@gmail.com", ctx)
    second = await task._update_email_impl("shayne.cole@gmail.com", ctx)

    assert first == second
    assert first is not None
    assert "s h a y n e dot c o l e at g m a i l dot c o m" in first
    instructions = task.instructions
    assert isinstance(instructions, Instructions)
    assert "spell it out character by character" in (instructions.audio or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("modality", "require_confirmation"),
    [("text", NOT_GIVEN), ("audio", False), ("text", False)],
)
async def test_email_with_verify_spelling_requires_confirmation(
    modality: str, require_confirmation: NotGivenOr[bool]
) -> None:
    task = beta.workflows.GetEmailTask(
        verify_spelling=True, require_confirmation=require_confirmation
    )
    ctx = SimpleNamespace(
        speech_handle=SimpleNamespace(input_details=SimpleNamespace(modality=modality))
    )

    result = await task._update_email_impl("alice@example.com", ctx)

    assert result is not None
    assert "a l i c e at e x a m p l e dot c o m" in result
    assert not task.done()
    assert any(t.id == "confirm_email_address" for t in task.tools)
    instructions = task.instructions
    assert isinstance(instructions, Instructions)
    assert "confirm_email_address" in (instructions.text or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_name", "last_name"),
    [("Shayne", "Cole"), ("Anne-Marie", "O'Neill"), ("Ana", "García")],
)
async def test_name_is_spelled_on_subsequent_updates(first_name: str, last_name: str) -> None:
    task = beta.workflows.GetNameTask(first_name=True, last_name=True)
    ctx = _audio_ctx()

    first = await task._update_name_impl(ctx, first_name=first_name, last_name=last_name)
    second = await task._update_name_impl(ctx, first_name=first_name, last_name=last_name)
    third = await task._update_name_impl(ctx, first_name=first_name, last_name=last_name)

    assert first is not None and second is not None
    assert first != second
    spelled = " ".join(f"{first_name}{last_name}")
    assert spelled not in first
    assert spelled in second
    assert "  " not in second
    assert third == second
    assert task._first_name == first_name
    assert task._last_name == last_name


@pytest.mark.asyncio
async def test_name_with_verify_spelling_is_spelled_from_the_start() -> None:
    task = beta.workflows.GetNameTask(first_name=True, verify_spelling=True)
    ctx = _audio_ctx()

    first = await task._update_name_impl(ctx, first_name="Shayne")
    second = await task._update_name_impl(ctx, first_name="Shayne")

    assert first == second
    assert first is not None
    assert "S h a y n e" in first


@pytest.mark.asyncio
async def test_phone_is_read_digit_by_digit_once_a_confirmation_is_refused() -> None:
    task = beta.workflows.GetPhoneNumberTask()
    ctx = _audio_ctx()

    first = await task._update_phone_number_impl("415-555-0626", ctx)
    second = await task._update_phone_number_impl("415-555-0626", ctx)

    assert first is not None and second is not None
    assert first != second
    assert " ".join("4155550626") in second


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("street", "unit", "locality", "country"),
    [
        ("1 Main St", "", "Springfield", "US"),
        ("88 Harbor Lane", "Apartment 3", "Portland Oregon 97209", "United States"),
        ("5 Rue de l’Ancienne Comédie", "App C4", "75006 Paris", "France"),
    ],
)
async def test_address_is_spelled_on_subsequent_updates(
    street: str, unit: str, locality: str, country: str
) -> None:
    task = beta.workflows.GetAddressTask()
    ctx = _audio_ctx()

    first = await task._update_address_impl(street, unit, locality, country, ctx)
    second = await task._update_address_impl(street, unit, locality, country, ctx)
    third = await task._update_address_impl(street, unit, locality, country, ctx)

    assert first is not None and second is not None
    assert first != second
    spelled = " ".join(street.replace(" ", ""))
    assert spelled not in first
    assert spelled in second
    assert "  " not in second
    assert third == second
    fields = [street, unit, locality, country] if unit else [street, locality, country]
    assert task._current_address == " ".join(fields)
    assert str([spelled, *fields[1:]]) in second


@pytest.mark.asyncio
async def test_dob_is_read_part_by_part_once_a_confirmation_is_refused() -> None:
    task = beta.workflows.GetDOBTask()
    ctx = _audio_ctx()

    first = await task._update_dob_impl(1990, 5, 17, ctx)
    second = await task._update_dob_impl(1990, 5, 17, ctx)

    assert first is not None and second is not None
    assert first != second


def _text_ctx() -> Any:
    return SimpleNamespace(
        speech_handle=SimpleNamespace(input_details=SimpleNamespace(modality="text"))
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "address",
    [
        "o'brien@example.ie",
        "sean.o'neill@company.co.uk",
        "_ops@example.com",
        "a.b_c-d+e%f@my-mail.co.uk",
        "alice@example.com",
    ],
)
async def test_email_accepts_rfc_local_part_symbols(address: str) -> None:
    task = beta.workflows.GetEmailTask(require_confirmation=False)

    assert await task._update_email_impl(address, _text_ctx()) is None

    assert task.done()
    assert task._AgentTask__fut.result().email_address == address


@pytest.mark.asyncio
async def test_email_typographic_apostrophe_is_normalized_for_audio() -> None:
    task = beta.workflows.GetEmailTask(require_confirmation=False)

    await task._update_email_impl("o\u2019brien@example.ie", _audio_ctx())

    assert task._AgentTask__fut.result().email_address == "o'brien@example.ie"


@pytest.mark.asyncio
async def test_email_typographic_apostrophe_is_not_rewritten_for_text() -> None:
    task = beta.workflows.GetEmailTask(require_confirmation=False)

    with pytest.raises(ToolError):
        await task._update_email_impl("o\u2019brien@example.ie", _text_ctx())

    assert not task.done()


@pytest.mark.asyncio
async def test_email_spelling_speaks_apostrophe_as_a_word() -> None:
    task = beta.workflows.GetEmailTask(verify_spelling=True)

    result = await task._update_email_impl("o'brien@x.io", _audio_ctx())

    assert result is not None
    assert "o apostrophe b r i e n at x dot i o" in result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "address",
    [
        "",
        "alice",
        "alice@",
        "@example.com",
        "alice@example",
        "alice@example.c",
        "alice@-ex.com",
        "alice@ex-.com",
        "alice@exa_mple.com",
        "alice@@example.com",
        "alice@exam@ple.com",
        "ali ce@example.com",
        ".alice@example.com",
        "-alice@example.com",
        'alice"@example.com',
        "alice@example..com",
        "_ops..team@example.com",
        "o'brien.@example.ie",
        "a..b@example.com",
        "a.@example.com",
    ],
)
async def test_email_rejects_invalid(address: str) -> None:
    task = beta.workflows.GetEmailTask(require_confirmation=False)

    with pytest.raises(ToolError):
        await task._update_email_impl(address, _text_ctx())

    assert not task.done()
