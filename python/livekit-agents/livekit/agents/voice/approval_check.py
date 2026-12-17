"""``ApprovalCheck``: a model check of the person's answer before a granted call runs.

The core grants a repeat of an answered read-back without reading the answer; the model
decided to repeat the call. With a check configured, the host asks the checking model, before
the body starts, whether the answer accepted this call and whether every value matches. A call
the check holds settles as a tool error with the reason, and its answer stays spent, so a
repeat asks the person again. With a policy, the check also reads the policy and the run's
earlier tool results, and holds a change the policy does not allow.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .._generated.tool_report import ToolOutcomeToolError, ToolReport
from ..llm import ChatContext, ChatMessage, FunctionCall, FunctionCallOutput
from ..llm.tool_context import (
    APPROVAL_POLICY_INSTRUCTIONS,
    APPROVAL_PROCEDURE_INSTRUCTIONS,
    ApprovalCheck,
    FunctionTool,
    RawFunctionTool,
)
from ..log import logger
from ..types import APIConnectOptions

if TYPE_CHECKING:
    from .._generated.agent_run import Invocation
    from ..llm import ChatItem

# Written by the core: the read-back call a grant consumed (`lk-agents-core` approval.rs), and
# the read-back call's recorded output (`lk-agents-abi` tool_executor.rs `WAITING_PREFIX`).
_APPROVAL_SOURCE_KEY = "lk.approval_source"
_WAITING_PREFIX = "waiting for the person's answer to: "

APPROVAL_CHECK_KEY = "lk.approval_check"
"""``FunctionCall.extra`` key on a granted call that had a check: ``agreed``, ``not_agreed``,
``values_differ``, ``policy_not_met`` or ``failed``."""


@dataclass(frozen=True)
class _Verdict:
    agreed: bool
    values_match: bool
    mismatch: str
    policy_ok: bool = True
    policy_reason: str = ""


@dataclass(frozen=True)
class _Exchange:
    read_back: str
    reply: str
    conversation: list[tuple[str, str]]
    tool_results: list[tuple[str, str]]


async def checked_approval(
    invocation: Invocation, tool: Any, call: FunctionCall, arguments: object
) -> ToolReport | None:
    """``None`` when the body may run; otherwise the report of a call the check held."""
    check: ApprovalCheck | None = (
        tool.info.approval_check if isinstance(tool, (FunctionTool, RawFunctionTool)) else None
    )
    if check is None or invocation.approval != "granted":
        return None
    with_policy = check.policy is not None or check.policy_context is not None
    exchange = _exchange(
        invocation.history,
        call.extra.get(_APPROVAL_SOURCE_KEY),
        check.turns,
        check.tool_results_chars if with_policy else 0,
    )
    verdict = None
    if exchange is not None:
        context = await _policy_context(check, call.name, arguments)
        if context is not None:
            verdict = await _verdict(check, exchange, call.name, arguments, context)
    if verdict is None:
        outcome = "failed"
        message = (
            f"not run: the person's answer to the read-back of {call.name} could not be checked. "
            "Read the call back to them again."
        )
    elif not verdict.agreed:
        outcome = "not_agreed"
        message = (
            f"not run: the person did not agree to this call of {call.name}. Go on from what "
            "they said; calling it again asks them again."
        )
    elif not verdict.values_match:
        outcome = "values_differ"
        message = (
            f"not run: the values of this call of {call.name} differ from what was read back "
            f"and agreed: {verdict.mismatch or 'a value differs.'} Call it with the agreed "
            "values, which asks the person again."
        )
    elif not verdict.policy_ok:
        outcome = "policy_not_met"
        message = (
            f"not run: this call of {call.name} was not run because of the policy: "
            f"{verdict.policy_reason or 'the policy does not allow this change now.'} "
            "Tell the person; do not call it again unless what the policy needs changes."
        )
    else:
        call.extra[APPROVAL_CHECK_KEY] = "agreed"
        return None
    call.extra[APPROVAL_CHECK_KEY] = outcome
    logger.info(
        "approval check held a granted call",
        extra={"function": call.name, "call_id": call.call_id, "outcome": outcome},
    )
    return ToolReport(outcome=ToolOutcomeToolError(message=message))


def _exchange(
    history: list[ChatItem], source: object, turns: int, results_chars: int = 0
) -> _Exchange | None:
    """The read-back the grant consumed, the person's reply to it, the conversation's end and,
    within ``results_chars``, the earlier tool results, most recent first."""
    asked = next(
        (i for i in history if isinstance(i, FunctionCall) and i.id == source),
        None,
    )
    if asked is None:
        return None
    at = next(
        (
            n
            for n, i in enumerate(history)
            if isinstance(i, FunctionCallOutput) and i.call_id == asked.call_id
        ),
        None,
    )
    if at is None:
        return None
    output = history[at]
    assert isinstance(output, FunctionCallOutput)
    reply = next(
        (
            i.text_content or ""
            for i in history[at + 1 :]
            if isinstance(i, ChatMessage) and i.role == "user"
        ),
        "",
    )
    spoken: list[tuple[str, str]] = [
        (i.role, i.text_content or "")
        for i in history
        if isinstance(i, ChatMessage) and i.role in ("user", "assistant") and i.text_content
    ]
    return _Exchange(
        read_back=output.output.removeprefix(_WAITING_PREFIX),
        reply=reply,
        conversation=spoken[-turns:] if turns else [],
        tool_results=_tool_results(history, results_chars),
    )


def _tool_results(history: list[ChatItem], budget: int) -> list[tuple[str, str]]:
    """Earlier tool calls' outputs, most recent first, within ``budget`` characters; read-backs
    waiting for an answer and errors are left out. The last result that does not fit whole is
    cut to the budget."""
    if budget <= 0:
        return []
    names = {i.call_id: i.name for i in history if isinstance(i, FunctionCall)}
    results: list[tuple[str, str]] = []
    left = budget
    for item in reversed(history):
        if not isinstance(item, FunctionCallOutput) or item.is_error:
            continue
        if item.output.startswith(_WAITING_PREFIX):
            continue
        text = item.output[:left]
        results.append((item.name or names.get(item.call_id, ""), text))
        left -= len(text)
        if left <= 0:
            break
    return results


async def _policy_context(check: ApprovalCheck, name: str, arguments: object) -> str | None:
    """The check's ``policy_context`` text: ``""`` without one, ``None`` when it failed."""
    if check.policy_context is None:
        return ""
    try:
        text = check.policy_context(name, arguments)
        if inspect.isawaitable(text):
            text = await text
    except Exception as e:  # a context that fails never lets the call through
        logger.warning(
            "approval policy context failed",
            extra={"function": name, "error": f"{type(e).__name__}: {e}"},
        )
        return None
    return str(text)


def _prompt(
    exchange: _Exchange,
    name: str,
    arguments: object,
    policy: str | None = None,
    context: str = "",
    with_policy: bool | None = None,
) -> str:
    lines = []
    if with_policy is None:
        with_policy = policy is not None
    if policy is not None:
        lines += ["The policy:", policy, ""]
    if context:
        lines += ["The procedure in progress:", context, ""]
    if with_policy:
        lines.append("The records looked up, most recent first:")
        lines += [f"{tool or 'tool'}: {text}" for tool, text in exchange.tool_results] or ["(none)"]
        lines.append("")
    if exchange.conversation:
        lines.append("The end of the conversation:")
        lines += [
            f"{'Person' if role == 'user' else 'Agent'}: {text}"
            for role, text in exchange.conversation
        ]
        lines.append("")
    lines.append(f"The agent's read-back: {exchange.read_back}")
    lines.append(f"The person's reply: {exchange.reply}")
    lines.append("")
    lines.append(f"The change: {name}")
    lines.append(
        "Its arguments: " + json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
    )
    return "\n".join(lines)


async def _verdict(
    check: ApprovalCheck, exchange: _Exchange, name: str, arguments: object, context: str = ""
) -> _Verdict | None:
    """The checking model's verdict; ``None`` on an error, a timeout or an unreadable answer.
    A reply with no words is not agreement, without a model call."""
    if not exchange.reply.strip():
        return _Verdict(agreed=False, values_match=True, mismatch="")
    chat = ChatContext()
    with_policy = check.policy is not None or check.policy_context is not None
    instructions = check.instructions
    if with_policy:
        instructions = f"{instructions} {APPROVAL_POLICY_INSTRUCTIONS}"
    if check.policy_context is not None:
        instructions = f"{instructions} {APPROVAL_PROCEDURE_INSTRUCTIONS}"
    chat.add_message(role="system", content=instructions)
    prompt = _prompt(exchange, name, arguments, check.policy, context, with_policy)
    chat.add_message(role="user", content=prompt)
    options = APIConnectOptions(max_retry=0, read_timeout=check.timeout)

    async def complete() -> str:
        parts: list[str] = []
        async with check.llm.chat(chat_ctx=chat, conn_options=options) as stream:
            async for chunk in stream:
                if chunk.delta is not None and chunk.delta.content:
                    parts.append(chunk.delta.content)
        return "".join(parts)

    try:
        text = await asyncio.wait_for(complete(), check.timeout)
    except Exception as e:  # a check that fails never lets the call through
        logger.warning(
            "approval check failed", extra={"function": name, "error": f"{type(e).__name__}: {e}"}
        )
        return None
    verdict = _parsed(text, with_policy)
    if verdict is None:
        logger.warning(
            "approval check answer is not the JSON asked for",
            extra={"function": name, "answer": text[:200]},
        )
    return verdict


_JSON_OBJECT = re.compile(r"\{.*\}", re.S)


def _parsed(text: str, with_policy: bool = False) -> _Verdict | None:
    match = _JSON_OBJECT.search(text)
    if match is None:
        return None
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    agreed, values_match = data.get("agreed"), data.get("values_match")
    if not isinstance(agreed, bool) or not isinstance(values_match, bool):
        return None
    mismatch = str(data.get("mismatch") or "").strip()
    if not with_policy:
        return _Verdict(agreed, values_match, mismatch)
    policy_ok = data.get("policy_ok")
    if not isinstance(policy_ok, bool):
        return None
    reason = str(data.get("policy_reason") or "").strip()
    return _Verdict(agreed, values_match, mismatch, policy_ok, reason)
