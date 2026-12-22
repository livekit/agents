from __future__ import annotations

from datetime import date
from typing import Annotated, cast

from pydantic import AfterValidator

import livekit.rtc as rtc

from .. import _core
from .._generated import public_beta_workflows as _public
from .._generated.public_beta_workflows import *  # noqa: F403
from .._generated.voice_session import DtmfTaskOptions
from .._generated.workflow_prompts import (
    ASK_DIGITS_INSTRUCTIONS,
    ASK_EMAIL_INSTRUCTIONS,
)
from .._generated.workflows import WorkflowInstructions as WorkflowInstructions
from ..llm.tool_context import (
    Completed,
    ToolError,
)
from ..voice import Agent
from ..voice.agent_session import VoiceSession, VoiceTask, _live_binding
from ..voice.events import RunContext
from ..workflows import TwilioConnectorWarmTransfer, WarmTransfer, WarmTransferResult

__all__ = [
    "GetDtmfTask",
    "GetEmailTask",
    "TwilioConnectorWarmTransfer",
    "WarmTransfer",
    "WarmTransferResult",
    "WorkflowInstructions",
    "is_expired",
    "normalize_date_of_birth",
    "receive_dtmf",
]
__all__ += _public.__all__


def is_expired(month: int, year: int) -> bool:
    """Whether a two-digit card expiration year/month precedes this month."""
    return _core.card_expired(month, year, date.today())


def normalize_date_of_birth(year: int, month: int, day: int) -> date:
    """Normalize two-digit birth years and reject invalid or future dates."""
    return _core.normalize_date_of_birth(year, month, day, date.today())


async def receive_dtmf(
    room: rtc.Room,
    *,
    num_digits: int,
    timeout: float = 4.0,
    stop_event: DtmfEvent = DtmfEvent.POUND,
) -> GetDtmfResult:
    """Receive keypad digits; stop at the delimiter or after an inter-digit timeout."""
    digits = await _core.receive_dtmf(
        _core._core_create_room_session(room), num_digits, timeout, stop_event
    )
    return GetDtmfResult(user_input=digits)


async def _record_inputs(ctx: RunContext, inputs: list[DtmfEvent]) -> Completed[GetDtmfResult]:
    """Record the collected digit inputs without additional confirmation.

    Call this tool as soon as a valid sequence of digits has been provided by the user (via
    DTMF or spoken)."""
    return Completed(GetDtmfResult(user_input=format_dtmf([e.value for e in inputs])))


async def _ask_digits(session: VoiceSession) -> None:
    session.generate_reply(instructions=ASK_DIGITS_INSTRUCTIONS, tool_choice="none")


class GetDtmfTask(VoiceTask[GetDtmfResult]):
    """Collect digits the caller presses on the keypad, or says::

        result = await GetDtmfTask(num_digits=4).run()

    The keys are collected until ``num_digits`` arrived and ``dtmf_input_timeout`` seconds passed
    without another, or ``dtmf_stop_event`` was pressed. Too few keys fail the task
    (``VoiceTaskFailed``). With ``ask_for_confirmation`` the digits are read back and the caller
    confirms them first."""

    def __init__(
        self,
        *,
        num_digits: int,
        ask_for_confirmation: bool = False,
        dtmf_input_timeout: float = 4.0,
        dtmf_stop_event: DtmfEvent = DtmfEvent.POUND,
    ) -> None:
        plan = _core.dtmf_capture_plan(ask_for_confirmation)
        agent = Agent(
            name=plan.agent_name, instructions=plan.instructions, output_type=GetDtmfResult
        )
        agent.tool(name=plan.tool_name, description=plan.tool_description)(_record_inputs)
        agent.on_enter(_ask_digits)
        super().__init__(agent=agent)
        self._dtmf = DtmfTaskOptions(
            num_digits=num_digits,
            ask_for_confirmation=ask_for_confirmation,
            timeout=dtmf_input_timeout,
            stop_event=dtmf_stop_event,
        )

    async def run(self) -> GetDtmfResult:
        binding = _live_binding("GetDtmfTask.run()")
        session, agent = binding.session, self._agent
        value = await session._running.run_voice_task(
            session._frame(agent, task=True),
            origin=binding.origin,
            opens_with_reply=not agent._has_on_enter(),
            dtmf=self._dtmf,
        )
        return (
            GetDtmfResult(user_input=value)
            if isinstance(value, str)
            else cast(GetDtmfResult, value)
        )


def _email_address(email: str) -> str:
    try:
        return normalize_email_address(email)
    except ToolError as e:
        raise ValueError(e.message) from None


EmailAddress = Annotated[str, AfterValidator(_email_address)]
"""An email address as said, trimmed and checked."""


async def _ask_email(session: VoiceSession) -> None:
    await session.generate_reply(instructions=ASK_EMAIL_INSTRUCTIONS)


async def _read_back_email(ctx: RunContext, email_address: EmailAddress) -> str:
    return _core.email_read_back(email_address)


async def _confirm_email_address(
    ctx: RunContext, email_address: EmailAddress
) -> Completed[GetEmailResult]:
    """Record the caller's email address; they confirm it before it is kept.

    Args:
        email_address: the address the caller gave, in standard form
    """
    return Completed(GetEmailResult(email_address=email_address))


class GetEmailTask(VoiceTask[GetEmailResult]):
    """Collect and confirm the caller's email address on the call::

    result = await GetEmailTask().run()
    """

    def __init__(self) -> None:
        plan = _core.email_capture_plan()
        agent = Agent(
            name=plan.agent_name, instructions=plan.instructions, output_type=GetEmailResult
        )
        agent.tool(
            name=plan.tool_name, description=plan.tool_description, needs_approval=_read_back_email
        )(_confirm_email_address)
        agent.on_enter(_ask_email)
        super().__init__(agent=agent)
