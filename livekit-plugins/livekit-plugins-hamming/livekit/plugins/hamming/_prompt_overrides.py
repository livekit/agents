"""Prompt overrides for Hamming optimization test calls.

Off by default. When a customer turns it on (``configure_hamming(prompt_overrides=True)``
or ``HAMMING_PROMPT_OVERRIDES=1``), the plugin does this only in rooms Hamming created
for a test call (``lk_hamming_created_customer_room_<test case run id>``):

1. When the session is attached, it asks Hamming once whether anything applies to this
   test case run. The request overlaps the agent's own setup and is bounded by 1.5 s.
2. Just before the session starts, it either replaces the prompt block Hamming named
   (``replace``) inside the instructions the agent built for this call, or only checks
   that the block is there (``verify``). It applies nothing unless the block is found
   exactly once (whitespace differences ignored).
3. The final export carries a report of what happened: hashes and timings, never
   prompt text. The end-of-call checks read the session history, so a handoff or an
   instruction change during the call makes it unproven even if later undone.

All decisions about which calls get a candidate stay in Hamming. In any other room the
plugin makes no request and leaves the agent alone. Nothing here raises into the session.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import MethodType
from typing import TYPE_CHECKING, Any, cast

from .log import logger

if TYPE_CHECKING:
    from livekit.agents.voice.agent_session import AgentSession

    from ._transport import HammingTransport


PROMPT_OVERRIDES_ENV = "HAMMING_PROMPT_OVERRIDES"
HAMMING_CREATED_TEST_ROOM_PREFIX = "lk_hamming_created_customer_room_"
PROMPT_OVERRIDE_LOOKUP_TIMEOUT_SECONDS = 1.5
PROMPT_OVERRIDE_REPORT_VERSION = 1
# Used with fullmatch: "$" alone would also accept a trailing newline.
_TEST_CASE_RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{8,64}")
_SHA256_HEX_PATTERN = re.compile(r"[a-f0-9]{64}")
# ASCII whitespace only, so Hamming's setup check (TypeScript) and this plugin tokenize
# identically; every other character (including U+00A0, U+0085 and U+FEFF) is part of a token.
_PROMPT_WHITESPACE = " \t\n\r\f\v"
_NON_WHITESPACE_RUN_PATTERN = re.compile(r"[^ \t\n\r\f\v]+")
_WHITESPACE_RUN_PATTERN = re.compile(r"[ \t\n\r\f\v]+")

# Lookup answers (``apply``) and report values. Hamming parses these exact strings.
APPLY_NONE = "none"
APPLY_VERIFY = "verify"
APPLY_REPLACE = "replace"
OUTCOME_APPLIED = "applied"
OUTCOME_VERIFIED = "verified"
OUTCOME_NOT_APPLIED = "not_applied"
REASON_LOOKUP_FAILED = "lookup_failed"
REASON_LOOKUP_TIMEOUT = "lookup_timeout"
REASON_NOTHING_TO_APPLY = "nothing_to_apply"
REASON_BASE_NOT_FOUND = "base_not_found"
REASON_BASE_AMBIGUOUS = "base_ambiguous"
REASON_ATTACHED_AFTER_START = "attached_after_start"
REASON_AGENT_NOT_SETTABLE = "agent_not_settable"


@dataclass(frozen=True)
class PromptOverrideAnswer:
    """Hamming's answer for one test case run. ``candidate`` is set only for ``replace``."""

    apply: str
    base_prompt: str | None = None
    base_sha256: str | None = None
    candidate_prompt: str | None = None
    candidate_sha256: str | None = None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_test_room_test_case_run_id(room_name: str | None) -> str | None:
    """Return the test case run id of a Hamming-created test room, else None."""
    if not isinstance(room_name, str) or not room_name.startswith(HAMMING_CREATED_TEST_ROOM_PREFIX):
        return None
    candidate = room_name[len(HAMMING_CREATED_TEST_ROOM_PREFIX) :]
    return candidate if _TEST_CASE_RUN_ID_PATTERN.fullmatch(candidate) else None


def find_prompt_block(instructions: str, block: str) -> tuple[int, int] | str:
    """Locate ``block`` in ``instructions``, ignoring whitespace differences.

    Both texts are split into tokens: maximal runs of characters other than ASCII whitespace.
    The block applies when its tokens appear exactly once, non-overlapping, as a consecutive
    run of the instructions' tokens; a token that is only part of a longer token does not match.
    Returns the (start, end) character span from the first to the last matched token,
    otherwise ``REASON_BASE_NOT_FOUND`` or ``REASON_BASE_AMBIGUOUS``. Hamming's setup check
    uses the same rule, so a prompt that passes setup is swappable here. Linear time
    (Knuth-Morris-Pratt over tokens), so very long prompts never stall the session.
    """
    stripped_block = block.strip(_PROMPT_WHITESPACE)
    block_tokens = _WHITESPACE_RUN_PATTERN.split(stripped_block) if stripped_block else []
    if not block_tokens:
        return REASON_BASE_NOT_FOUND
    instruction_tokens = [
        (match.group(), match.start(), match.end())
        for match in _NON_WHITESPACE_RUN_PATTERN.finditer(instructions)
    ]
    failure = _token_failure_table(block_tokens)
    spans: list[tuple[int, int]] = []
    matched = 0
    for index, (token, _start, end) in enumerate(instruction_tokens):
        while matched and token != block_tokens[matched]:
            matched = failure[matched - 1]
        if token == block_tokens[matched]:
            matched += 1
        if matched == len(block_tokens):
            spans.append((instruction_tokens[index - matched + 1][1], end))
            if len(spans) > 1:
                return REASON_BASE_AMBIGUOUS
            matched = 0
    if not spans:
        return REASON_BASE_NOT_FOUND
    return spans[0]


def _token_failure_table(tokens: list[str]) -> list[int]:
    failure = [0] * len(tokens)
    prefix = 0
    for index in range(1, len(tokens)):
        while prefix and tokens[index] != tokens[prefix]:
            prefix = failure[prefix - 1]
        if tokens[index] == tokens[prefix]:
            prefix += 1
        failure[index] = prefix
    return failure


def parse_prompt_override_answer(body: object) -> PromptOverrideAnswer:
    """Validate a lookup response. Raises ValueError on anything malformed."""
    if not isinstance(body, dict):
        raise ValueError("prompt override answer is not an object")
    apply = body.get("apply")
    if apply == APPLY_NONE:
        return PromptOverrideAnswer(apply=APPLY_NONE)
    if apply not in (APPLY_VERIFY, APPLY_REPLACE):
        raise ValueError("prompt override answer has an unknown apply value")
    base_prompt, base_sha256 = _parse_prompt_text(body.get("base"))
    if apply == APPLY_VERIFY:
        return PromptOverrideAnswer(
            apply=APPLY_VERIFY, base_prompt=base_prompt, base_sha256=base_sha256
        )
    candidate_prompt, candidate_sha256 = _parse_prompt_text(body.get("candidate"))
    return PromptOverrideAnswer(
        apply=APPLY_REPLACE,
        base_prompt=base_prompt,
        base_sha256=base_sha256,
        candidate_prompt=candidate_prompt,
        candidate_sha256=candidate_sha256,
    )


def _parse_prompt_text(value: object) -> tuple[str, str]:
    if not isinstance(value, dict):
        raise ValueError("prompt override text is not an object")
    prompt = value.get("prompt")
    declared_sha256 = value.get("sha256")
    if not isinstance(prompt, str) or not prompt.strip(_PROMPT_WHITESPACE):
        raise ValueError("prompt override text is empty")
    if not isinstance(declared_sha256, str) or not _SHA256_HEX_PATTERN.fullmatch(declared_sha256):
        raise ValueError("prompt override sha256 is malformed")
    if sha256_text(prompt) != declared_sha256:
        raise ValueError("prompt override sha256 does not match its text")
    return prompt, declared_sha256


class PromptOverrideCall:
    """What the plugin asked, applied and observed for one Hamming test room session."""

    def __init__(
        self,
        *,
        test_case_run_id: str,
        lookup: Callable[[], Awaitable[PromptOverrideAnswer]],
        attached_after_start: bool,
        timeout_seconds: float = PROMPT_OVERRIDE_LOOKUP_TIMEOUT_SECONDS,
    ) -> None:
        self.test_case_run_id = test_case_run_id
        self._timeout_seconds = timeout_seconds
        self._attached_after_start = attached_after_start
        self._loop = asyncio.get_running_loop()
        self._lookup_started_at = self._loop.time()
        self._lookup_finished_at: float | None = None
        self._lookup_task: asyncio.Task[PromptOverrideAnswer] = asyncio.ensure_future(lookup())
        self._lookup_task.add_done_callback(self._record_lookup_finished)
        # One resolution per call, shared by every caller of ``session.start``: concurrent
        # starts all wait for it, and a cancelled start leaves it running for a retry.
        self._resolution: asyncio.Task[None] | None = None
        self._agent_at_start: Any = None
        self._history_ids_at_start: frozenset[str] | None = None
        self._settled_without_start = False
        self.served: str | None = None
        self.outcome: str | None = None
        self.reason: str | None = None
        self.base_sha256: str | None = None
        self.candidate_sha256: str | None = None
        self.applied_instructions_sha256: str | None = None
        self.start_hold_ms: int | None = None

    @property
    def lookup_task(self) -> asyncio.Task[PromptOverrideAnswer]:
        return self._lookup_task

    @property
    def resolution_task(self) -> asyncio.Task[None] | None:
        return self._resolution

    @property
    def exports_as_test_call(self) -> bool:
        """True unless Hamming said nothing applies: the export then stays as it is today."""
        self._settle_without_start()
        return self.served != APPLY_NONE

    def _record_lookup_finished(self, task: asyncio.Task[Any]) -> None:
        self._lookup_finished_at = self._loop.time()
        # Retrieve the error here so a lookup nobody awaited (no session.start) never logs
        # "Task exception was never retrieved"; _await_answer and the report read it later.
        if not task.cancelled():
            task.exception()

    async def _await_answer(self) -> PromptOverrideAnswer | None:
        remaining = max(0.0, self._timeout_seconds - (self._loop.time() - self._lookup_started_at))
        # asyncio.wait never cancels the lookup and raises only when this resolution itself is
        # cancelled, so a cancelled lookup and a cancelled resolution stay apart on every Python.
        done, _ = await asyncio.wait({self._lookup_task}, timeout=remaining)
        if not done:
            self._lookup_task.cancel()
            self.reason = REASON_LOOKUP_TIMEOUT
            logger.debug(
                "timed out looking up the hamming prompt override; the agent keeps its own prompt",
                extra={"test_case_run_id": self.test_case_run_id},
            )
            return None
        if self._lookup_task.cancelled():
            self.reason = REASON_LOOKUP_FAILED
            logger.debug(
                "the hamming prompt override lookup was cancelled; the agent keeps its own prompt",
                extra={"test_case_run_id": self.test_case_run_id},
            )
            return None
        exc = self._lookup_task.exception()
        if exc is not None:
            self.reason = REASON_LOOKUP_FAILED
            logger.debug(
                "failed to look up the hamming prompt override; the agent keeps its own prompt",
                extra={"test_case_run_id": self.test_case_run_id},
                exc_info=exc,
            )
            return None
        answer = self._lookup_task.result()
        self._record_answer(answer)
        return answer

    def _record_answer(self, answer: PromptOverrideAnswer) -> None:
        self.served = answer.apply
        self.base_sha256 = answer.base_sha256
        self.candidate_sha256 = answer.candidate_sha256

    async def apply_before_start(self, agent: Any, *, session: Any = None) -> None:
        """Await the call's one resolution, just before the session starts. Never raises.

        The first caller resolves with its ``agent``; later or concurrent callers wait for
        that same resolution. If the first caller is cancelled, the resolution keeps
        running and the next caller waits for it.
        """
        resolution = self._resolution
        if resolution is None or resolution.cancelled():
            resolution = asyncio.ensure_future(self._resolve_before_start(agent, session))
            self._resolution = resolution
        await asyncio.shield(resolution)

    async def _resolve_before_start(self, agent: Any, session: Any) -> None:
        hold_started_at = self._loop.time()
        try:
            answer = await self._await_answer()
            self.start_hold_ms = round((self._loop.time() - hold_started_at) * 1000)
            self._agent_at_start = agent
            span = self._decide(agent=agent, answer=answer)
            if self.outcome == OUTCOME_APPLIED and span is not None and answer is not None:
                await self._replace_block(agent=agent, span=span, answer=answer)
        except Exception:
            self.outcome = OUTCOME_NOT_APPLIED
            self.reason = REASON_AGENT_NOT_SETTABLE
            self.applied_instructions_sha256 = None
            logger.exception(
                "failed to apply the hamming prompt override; the agent keeps its own prompt",
                extra={"test_case_run_id": self.test_case_run_id},
            )
        # Items already in the history are not this call's start; see _proof_at_end.
        self._history_ids_at_start = _history_item_ids(session)
        self._log()

    def resolve_without_applying(self) -> asyncio.Task[None]:
        """For a session that started before the plugin was attached: report only."""
        if self._resolution is None:
            self._resolution = asyncio.ensure_future(self._resolve_after_start())
        return self._resolution

    async def _resolve_after_start(self) -> None:
        answer = await self._await_answer()
        self.outcome = OUTCOME_NOT_APPLIED
        if answer is not None:
            self.reason = (
                REASON_NOTHING_TO_APPLY
                if answer.apply == APPLY_NONE
                else REASON_ATTACHED_AFTER_START
            )
        self._log()

    def _settle_without_start(self) -> None:
        """At export, for a call whose session never started: report what the lookup said."""
        if (
            self._resolution is not None
            or self._settled_without_start
            or not self._lookup_task.done()
        ):
            return
        self._settled_without_start = True
        self.outcome = OUTCOME_NOT_APPLIED
        error = None if self._lookup_task.cancelled() else self._lookup_task.exception()
        if self._lookup_task.cancelled() or error is not None:
            self.reason = REASON_LOOKUP_FAILED
            logger.debug(
                "failed to look up the hamming prompt override for a session that never started",
                extra={"test_case_run_id": self.test_case_run_id},
                exc_info=error,
            )
            return
        answer = self._lookup_task.result()
        self._record_answer(answer)
        if answer.apply == APPLY_NONE:
            self.reason = REASON_NOTHING_TO_APPLY

    def _decide(self, *, agent: Any, answer: PromptOverrideAnswer | None) -> tuple[int, int] | None:
        """Set the outcome; return the block's span when a candidate should replace it."""
        if answer is None:
            self.outcome = OUTCOME_NOT_APPLIED
            return None
        if answer.apply == APPLY_NONE:
            self.outcome = OUTCOME_NOT_APPLIED
            self.reason = REASON_NOTHING_TO_APPLY
            return None
        instructions = getattr(agent, "instructions", None)
        if not isinstance(instructions, str) or not callable(
            getattr(agent, "update_instructions", None)
        ):
            self.outcome = OUTCOME_NOT_APPLIED
            self.reason = REASON_AGENT_NOT_SETTABLE
            return None
        span = find_prompt_block(instructions, answer.base_prompt or "")
        if isinstance(span, str):
            self.outcome = OUTCOME_NOT_APPLIED
            self.reason = span
            return None
        if answer.apply == APPLY_VERIFY:
            self.outcome = OUTCOME_VERIFIED
            self.applied_instructions_sha256 = sha256_text(instructions)
            return None
        self.outcome = OUTCOME_APPLIED
        return span

    async def _replace_block(
        self, *, agent: Any, span: tuple[int, int], answer: PromptOverrideAnswer
    ) -> None:
        instructions = cast(str, agent.instructions)
        candidate = (answer.candidate_prompt or "").strip(_PROMPT_WHITESPACE)
        start, end = span
        updated = instructions[:start] + candidate + instructions[end:]
        await agent.update_instructions(updated)
        self.applied_instructions_sha256 = sha256_text(updated)

    def _proof_at_end(self, session: Any) -> tuple[bool, bool]:
        """(instructions_unchanged_at_end, agent_unchanged_at_end), failing closed.

        Comparing only the final agent and instructions with the start would miss a call
        that ran another agent and came back (``AgentTask``), or changed its instructions
        and restored them. The session history records every change: one ``agent_handoff``
        each time an agent starts or resumes, and one ``agent_config_update`` with
        ``instructions`` when an agent starts and on every ``update_instructions``, even one
        that sets the same text again. An unchanged call adds exactly one handoff and at least
        one instructions record after the start, and every one of those records holds the
        applied instructions. Anything else, or a history this plugin can't read, means the
        call is not proven. Records without ``instructions`` (tools-only updates) leave the
        prompt alone and are ignored.
        """
        history = _history_items(session)
        if history is None or self._history_ids_at_start is None:
            return False, False
        since_start = [
            item for item in history if getattr(item, "id", None) not in self._history_ids_at_start
        ]
        handoffs = [item for item in since_start if getattr(item, "type", None) == "agent_handoff"]
        instruction_records = [
            getattr(item, "instructions", None)
            for item in since_start
            if getattr(item, "type", None) == "agent_config_update"
            and getattr(item, "instructions", None) is not None
        ]
        # The history alone decides both flags; checking the current agent and its current
        # instructions as well is defence in depth.
        current_agent = _current_agent(session)
        agent_unchanged = current_agent is self._agent_at_start and len(handoffs) == 1
        current_instructions = getattr(current_agent, "instructions", None)
        instructions_unchanged = bool(instruction_records) and all(
            isinstance(text, str) and sha256_text(text) == self.applied_instructions_sha256
            for text in (*instruction_records, current_instructions)
        )
        return instructions_unchanged, agent_unchanged

    def build_report(self, session: Any) -> dict[str, Any]:
        """The ``metadata.prompt_override`` export object. Hashes and timings only."""
        self._settle_without_start()
        instructions_unchanged_at_end: bool | None = None
        agent_unchanged_at_end: bool | None = None
        if self.outcome in (OUTCOME_APPLIED, OUTCOME_VERIFIED):
            instructions_unchanged_at_end, agent_unchanged_at_end = self._proof_at_end(session)
        lookup_ms = (
            round((self._lookup_finished_at - self._lookup_started_at) * 1000)
            if self._lookup_finished_at is not None
            else None
        )
        return {
            "version": PROMPT_OVERRIDE_REPORT_VERSION,
            "test_case_run_id": self.test_case_run_id,
            "served": self.served,
            "outcome": self.outcome or OUTCOME_NOT_APPLIED,
            "reason": self.reason,
            "base_sha256": self.base_sha256,
            "candidate_sha256": self.candidate_sha256,
            "applied_instructions_sha256": self.applied_instructions_sha256,
            "instructions_unchanged_at_end": instructions_unchanged_at_end,
            "agent_unchanged_at_end": agent_unchanged_at_end,
            "lookup_ms": lookup_ms,
            "start_hold_ms": self.start_hold_ms,
        }

    def _log(self) -> None:
        logger.info(
            "checked the hamming prompt override for this test call",
            extra={
                "test_case_run_id": self.test_case_run_id,
                "prompt_override_served": self.served,
                "prompt_override_outcome": self.outcome,
                "prompt_override_reason": self.reason,
                "prompt_override_start_hold_ms": self.start_hold_ms,
            },
        )


def start_prompt_override_call(
    *,
    transport: HammingTransport,
    session: AgentSession[Any],
    room_name: str | None,
    external_agent_id: str,
) -> PromptOverrideCall | None:
    """Start the lookup for a Hamming test room and hook ``session.start``.

    Returns None, with no request made, outside Hamming-created test rooms.
    """
    test_case_run_id = parse_test_room_test_case_run_id(room_name)
    if test_case_run_id is None:
        return None
    try:
        # AgentSession sets its agent as soon as start() begins, so this also catches an
        # attach that races a start already in progress.
        attached_after_start = _current_agent(session) is not None

        async def _lookup() -> PromptOverrideAnswer:
            body = await transport.fetch_prompt_override(
                test_case_run_id=test_case_run_id,
                external_agent_id=external_agent_id,
                timeout_seconds=PROMPT_OVERRIDE_LOOKUP_TIMEOUT_SECONDS,
            )
            return parse_prompt_override_answer(body)

        call = PromptOverrideCall(
            test_case_run_id=test_case_run_id,
            lookup=_lookup,
            attached_after_start=attached_after_start,
        )
    except Exception:
        logger.exception(
            "failed to start the hamming prompt override lookup; the agent keeps its own prompt",
            extra={"test_case_run_id": test_case_run_id},
        )
        return None

    if attached_after_start:
        # Applying now would give a call that is half one prompt, half another.
        call.resolve_without_applying().add_done_callback(_consume_task_exception)
        return call

    _wrap_session_start(session=session, call=call)
    return call


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.warning(
            "failed to check the hamming prompt override for a session attached after start; "
            "this test call is reported as not applied",
            exc_info=exc,
        )


def _wrap_session_start(*, session: AgentSession[Any], call: PromptOverrideCall) -> None:
    if getattr(session, "_hamming_prompt_override_wrapped", False):
        return
    original_start = session.start

    async def _wrapped_start(self: AgentSession[Any], *args: Any, **kwargs: Any) -> Any:
        agent = kwargs.get("agent") if "agent" in kwargs else (args[0] if args else None)
        await call.apply_before_start(agent, session=self)
        if inspect.ismethod(original_start):
            return await cast(Callable[..., Awaitable[Any]], original_start)(*args, **kwargs)
        return await cast(Callable[..., Awaitable[Any]], original_start)(self, *args, **kwargs)

    session_runtime = cast(Any, session)
    session_runtime.start = MethodType(_wrapped_start, session)
    session_runtime._hamming_prompt_override_wrapped = True


def _current_agent(session: Any) -> Any:
    try:
        return getattr(session, "current_agent", None)
    except RuntimeError:
        # Expected, not an error: AgentSession.current_agent raises until start() sets the
        # agent (which it does first, so a start in progress already has one). The agent is
        # never cleared, so this also reads the final agent after the session closed.
        return None


def _history_items(session: Any) -> list[Any] | None:
    items = getattr(getattr(session, "history", None), "items", None)
    return items if isinstance(items, list) else None


def _history_item_ids(session: Any) -> frozenset[str] | None:
    items = _history_items(session)
    if items is None:
        return None
    return frozenset(
        item_id for item in items if isinstance(item_id := getattr(item, "id", None), str)
    )
