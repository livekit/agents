import pytest

from livekit.agents.beta.workflows.credit_card import GetCardNumberTask, GetSecurityCodeTask

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_card_number_is_recorded_as_ascii_digits() -> None:
    task = GetCardNumberTask(require_confirmation=False)

    assert await task._update_card_number_impl(None, "4242 4242 4242 4242") is None  # type: ignore[arg-type]
    assert task._card_number == "4242424242424242"
    assert task.done()


@pytest.mark.asyncio
async def test_card_number_with_full_width_digits_is_rejected() -> None:
    # A card number read by a CJK speech recognizer arrives in full-width digits.
    # str.isdigit() accepts them and int() reads them, so Luhn passed and the
    # workflow completed with a number the payment processor cannot use.
    task = GetCardNumberTask(require_confirmation=False)

    result = await task._update_card_number_impl(None, "４２４２４２４２４２４２４２４２")  # type: ignore[arg-type]
    assert result is not None
    assert "invalid" in result
    assert not task.done()
    assert task._card_number == ""


@pytest.mark.asyncio
async def test_card_number_with_superscript_digits_does_not_raise() -> None:
    # "²".isdigit() is true but int("²") raises, so validate_card_number raised
    # ValueError out of the tool instead of asking the user to repeat.
    task = GetCardNumberTask(require_confirmation=False)

    result = await task._update_card_number_impl(None, "²" * 16)  # type: ignore[arg-type]
    assert result is not None
    assert "invalid" in result
    assert not task.done()
    assert not task.validate_card_number("²" * 16)


@pytest.mark.asyncio
async def test_security_code_with_full_width_digits_is_rejected() -> None:
    # str.isdigit() accepted a three-character full-width code as a security code.
    task = GetSecurityCodeTask(require_confirmation=False)

    result = await task._update_security_code_impl(None, "１２３")  # type: ignore[arg-type]
    assert result is not None
    assert "invalid" in result
    assert not task.done()
    assert task._security_code == ""
