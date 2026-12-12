from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import logging
import os
import time
import unittest
from typing import Any
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import Agent, AgentSession, AgentTask, function_tool
from livekit.agents.llm.chat_context import Instructions
from livekit.plugins.hamming._plugin import (
    HammingRuntime,
    PluginManagedRoomCompositeState,
    _room_name_from_job_ctx,
    _SessionMonitor,
    build_config,
)
from livekit.plugins.hamming._prompt_overrides import (
    APPLY_NONE,
    APPLY_REPLACE,
    APPLY_VERIFY,
    PROMPT_OVERRIDES_ENV,
    REASON_BASE_AMBIGUOUS,
    REASON_BASE_NOT_FOUND,
    PromptOverrideAnswer,
    PromptOverrideCall,
    _consume_task_exception,
    find_prompt_block,
    parse_prompt_override_answer,
    parse_test_room_test_case_run_id,
    sha256_text,
    start_prompt_override_call,
)
from livekit.plugins.hamming._setup import configure_hamming
from livekit.plugins.hamming._transport import ConnectionPolicy, HammingTransport

TEST_ROOM = "lk_hamming_created_customer_room_cmtestcaserun0001"
BASE = "You are the front desk of Example Dental.\nBook cleanings and answer hours questions."
CANDIDATE = "You are the front desk of Example Dental. Confirm the caller's name first."
REPORT_KEYS = {
    "version",
    "test_case_run_id",
    "served",
    "outcome",
    "reason",
    "base_sha256",
    "candidate_sha256",
    "applied_instructions_sha256",
    "instructions_unchanged_at_end",
    "agent_unchanged_at_end",
    "lookup_ms",
    "start_hold_ms",
}


class _FakeAgent:
    def __init__(self, instructions: Any) -> None:
        self._instructions = instructions

    @property
    def instructions(self) -> Any:
        return self._instructions

    async def update_instructions(self, instructions: str) -> None:
        self._instructions = instructions


class _FakeSession:
    def __init__(self) -> None:
        self._events: dict[str, object] = {}
        self._started = False
        self._agent: _FakeAgent | None = None
        self.started_with_instructions: str | None = None

    @property
    def current_agent(self) -> _FakeAgent:
        if self._agent is None:
            raise RuntimeError("VoiceAgent isn't running")
        return self._agent

    async def start(self, agent: _FakeAgent, **kwargs: object) -> None:
        self._started = True
        self._agent = agent
        self.started_with_instructions = agent.instructions

    def on(self, event_name: str, handler: object) -> None:
        self._events[event_name] = handler


class _FakeJob:
    def __init__(self, room_name: str) -> None:
        self.room = type("Room", (), {"name": room_name})()
        self.agent_name = "example-agent"


class _FakeJobContext:
    def __init__(self, room_name: str) -> None:
        self.job = _FakeJob(room_name)
        self.room = type("Room", (), {"name": room_name, "remote_participants": {}})()
        self.shutdown_callbacks: list[object] = []

    def add_shutdown_callback(self, callback: object) -> None:
        self.shutdown_callbacks.append(callback)


class _FakeReport:
    room = TEST_ROOM
    started_at = 100.0
    timestamp = 125.0
    events: list[object] = []
    audio_recording_path = None

    def to_dict(self) -> dict[str, object]:
        return {"room": self.room, "events": []}


def _text(prompt: str) -> dict[str, str]:
    return {"prompt": prompt, "sha256": sha256_text(prompt)}


def _replace_body() -> dict[str, Any]:
    return {"apply": APPLY_REPLACE, "base": _text(BASE), "candidate": _text(CANDIDATE)}


def _per_call_prompt(base: str = BASE) -> str:
    return f"Caller id: user-42.\n\n{base}\n\nToday is Friday."


def _runtime(**config: Any) -> HammingRuntime:
    return HammingRuntime(build_config(api_key="test-key", external_agent_id="agent-123", **config))


async def _real_session(case: unittest.IsolatedAsyncioTestCase) -> AgentSession[Any]:
    """A real AgentSession with no models or room: enough to start agents and record history."""
    session: AgentSession[Any] = AgentSession()
    case.addAsyncCleanup(session.aclose)
    return session


def _wrapped_real_start(session: AgentSession[Any], lookup: Any) -> PromptOverrideCall:
    transport = AsyncMock()
    transport.fetch_prompt_override = lookup
    call = start_prompt_override_call(
        transport=transport, session=session, room_name=TEST_ROOM, external_agent_id="agent-123"
    )
    assert call is not None
    return call


def _started_instructions(session: AgentSession[Any]) -> list[str | None]:
    return [
        item.instructions for item in session.history.items if item.type == "agent_config_update"
    ]


class _ReturnTask(AgentTask[None]):
    def __init__(self) -> None:
        super().__init__(instructions="A short side task.")

    async def on_enter(self) -> None:
        self.complete(None)


class _AgentThatRunsATask(Agent):
    def __init__(self, instructions: str) -> None:
        super().__init__(instructions=instructions)
        self.returned = asyncio.Event()

    async def on_enter(self) -> None:
        await _ReturnTask()
        self.returned.set()


@function_tool
async def _look_up_hours() -> str:
    """Return the office hours."""
    return "9 to 5"


class RulesTests(unittest.TestCase):
    def test_only_hamming_test_rooms_carry_a_test_case_run_id(self) -> None:
        self.assertEqual(parse_test_room_test_case_run_id(TEST_ROOM), "cmtestcaserun0001")
        self.assertIsNone(parse_test_room_test_case_run_id("customer-room-123"))
        self.assertIsNone(parse_test_room_test_case_run_id("lk_hamming_created_customer_room_x"))
        self.assertIsNone(parse_test_room_test_case_run_id(None))

    def test_block_match_ignores_whitespace_and_needs_exactly_one(self) -> None:
        spaced = (
            "intro  You are the front desk of Example Dental.  Book cleanings\n"
            "\tand answer hours questions. outro"
        )
        self.assertIsInstance(find_prompt_block(spaced, BASE), tuple)
        self.assertEqual(find_prompt_block("something else", BASE), REASON_BASE_NOT_FOUND)
        self.assertEqual(find_prompt_block(f"{BASE}\n{BASE}", BASE), REASON_BASE_AMBIGUOUS)
        self.assertEqual(find_prompt_block("anything", "   "), REASON_BASE_NOT_FOUND)

    def test_block_match_needs_whole_tokens(self) -> None:
        self.assertEqual(
            find_prompt_block("Thank" + BASE + " and more", BASE), REASON_BASE_NOT_FOUND
        )
        overlapping = "a a a"
        self.assertEqual(find_prompt_block(overlapping, "a a"), (0, 3))

    def test_only_ascii_whitespace_separates_tokens(self) -> None:
        self.assertEqual(
            find_prompt_block("Hello world", "\ufeffHello world"), REASON_BASE_NOT_FOUND
        )
        self.assertEqual(
            find_prompt_block("Hello world", "Hello\u0085world"), REASON_BASE_NOT_FOUND
        )
        self.assertEqual(
            find_prompt_block("Hello world", "Hello\u00a0world"), REASON_BASE_NOT_FOUND
        )
        self.assertEqual(find_prompt_block("x\tHello \n\x0bworld\fy", "Hello world"), (2, 15))

    def test_block_match_is_linear_on_huge_prompts(self) -> None:
        huge = ("word " * 80_000) + BASE + (" word" * 80_000)
        started = time.perf_counter()
        span = find_prompt_block(huge, BASE)
        self.assertIsInstance(span, tuple)
        self.assertLess(time.perf_counter() - started, 2.0)
        self.assertEqual(
            find_prompt_block("word " * 80_000, "word " * 40_000 + "x"), REASON_BASE_NOT_FOUND
        )

    def test_answer_with_wrong_hash_is_rejected(self) -> None:
        body = _replace_body()
        body["candidate"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            parse_prompt_override_answer(body)
        self.assertEqual(parse_prompt_override_answer({"apply": "none"}).apply, APPLY_NONE)
        with self.assertRaises(ValueError):
            parse_prompt_override_answer({"apply": "something"})

    def test_test_case_run_id_must_be_the_whole_suffix(self) -> None:
        prefix = "lk_hamming_created_customer_room_"
        self.assertEqual(parse_test_room_test_case_run_id(prefix + "a" * 64), "a" * 64)
        self.assertEqual(parse_test_room_test_case_run_id(prefix + "A1_-b2C3"), "A1_-b2C3")
        for suffix in ("a" * 65, "a" * 7, "cmtestcaserun0001\n", "cm.testcaserun", "cm test run"):
            self.assertIsNone(parse_test_room_test_case_run_id(prefix + suffix), suffix)

    def test_sha256_must_be_exactly_64_lowercase_hex(self) -> None:
        for bad in (sha256_text(BASE) + "\n", sha256_text(BASE).upper(), sha256_text(BASE)[:-1]):
            body = {"apply": APPLY_VERIFY, "base": {"prompt": BASE, "sha256": bad}}
            with self.assertRaises(ValueError):
                parse_prompt_override_answer(body)

    def test_whitespace_only_prompt_is_rejected(self) -> None:
        blank = " \n\t"
        body = {"apply": APPLY_VERIFY, "base": {"prompt": blank, "sha256": sha256_text(blank)}}
        with self.assertRaises(ValueError):
            parse_prompt_override_answer(body)

    def test_block_match_falls_back_after_a_partial_match(self) -> None:
        self.assertEqual(find_prompt_block("a b a b a c", "a b a c"), (4, 11))
        long = "word " * 101 + "x"
        self.assertEqual(find_prompt_block(long, "word " * 100 + "x"), (5, len(long)))

    def test_block_match_edges(self) -> None:
        self.assertEqual(find_prompt_block("", BASE), REASON_BASE_NOT_FOUND)
        glued = BASE + "Extra words."
        self.assertEqual(find_prompt_block(glued, BASE), REASON_BASE_NOT_FOUND)


class OptInTests(unittest.TestCase):
    def _config(self, **kwargs: Any) -> bool:
        return build_config(api_key="k", external_agent_id="a", **kwargs).prompt_overrides

    def test_env_unset_is_off(self) -> None:
        with patch.dict(os.environ):
            os.environ.pop(PROMPT_OVERRIDES_ENV, None)
            self.assertFalse(self._config())
            self.assertTrue(self._config(prompt_overrides=True))

    def test_env_one_is_on_and_an_explicit_false_wins(self) -> None:
        with patch.dict(os.environ, {PROMPT_OVERRIDES_ENV: "1"}):
            self.assertTrue(self._config())
            self.assertFalse(self._config(prompt_overrides=False))

    def test_configure_hamming_forwards_the_flag(self) -> None:
        with (
            patch.dict(os.environ),
            patch(
                "livekit.plugins.hamming._setup.configure_runtime",
                side_effect=lambda config: config,
            ),
        ):
            os.environ.pop(PROMPT_OVERRIDES_ENV, None)
            config: Any = configure_hamming(
                api_key="k", external_agent_id="a", prompt_overrides=True
            )
            self.assertTrue(config.prompt_overrides)
            config = configure_hamming(api_key="k", external_agent_id="a")
            self.assertFalse(config.prompt_overrides)


class PromptOverrideCallTests(unittest.IsolatedAsyncioTestCase):
    async def _call(
        self, body: Any = None, *, delay: float = 0.0, error: bool = False, **kwargs: Any
    ) -> PromptOverrideCall:
        async def lookup() -> PromptOverrideAnswer:
            if delay:
                await asyncio.sleep(delay)
            if error:
                raise RuntimeError("network down")
            return parse_prompt_override_answer(body)

        return PromptOverrideCall(
            test_case_run_id="cmtestcaserun0001",
            lookup=lookup,
            attached_after_start=False,
            **kwargs,
        )

    async def test_replace_swaps_only_the_saved_block_and_keeps_per_call_values(self) -> None:
        call = await self._call(_replace_body())
        agent = Agent(instructions=_per_call_prompt(BASE.replace("\n", "  \n ")))
        session = await _real_session(self)
        await call.apply_before_start(agent, session=session)
        await session.start(agent, record=False)
        self.assertEqual(agent.instructions, _per_call_prompt(CANDIDATE))
        self.assertEqual(_started_instructions(session), [_per_call_prompt(CANDIDATE)])
        report = call.build_report(session)
        self.assertEqual(set(report), REPORT_KEYS)
        self.assertEqual(report["version"], 1)
        self.assertEqual(report["served"], APPLY_REPLACE)
        self.assertEqual(report["outcome"], "applied")
        self.assertEqual(report["candidate_sha256"], sha256_text(CANDIDATE))
        self.assertEqual(report["applied_instructions_sha256"], sha256_text(agent.instructions))
        self.assertTrue(report["instructions_unchanged_at_end"])
        self.assertTrue(report["agent_unchanged_at_end"])
        self.assertNotIn(CANDIDATE, json.dumps(report))
        self.assertNotIn(BASE, json.dumps(report))

    async def test_verify_changes_nothing(self) -> None:
        call = await self._call({"apply": APPLY_VERIFY, "base": _text(BASE)})
        agent = _FakeAgent(_per_call_prompt())
        await call.apply_before_start(agent)
        self.assertEqual(agent.instructions, _per_call_prompt())
        self.assertEqual(call.outcome, "verified")

    async def test_missing_or_repeated_block_applies_nothing(self) -> None:
        for instructions, reason in (
            ("A different prompt.", REASON_BASE_NOT_FOUND),
            (f"{BASE}\n{BASE}", REASON_BASE_AMBIGUOUS),
        ):
            call = await self._call(_replace_body())
            agent = _FakeAgent(instructions)
            await call.apply_before_start(agent)
            self.assertEqual(agent.instructions, instructions)
            self.assertEqual((call.outcome, call.reason), ("not_applied", reason))

    async def test_slow_lookup_holds_start_at_most_the_timeout(self) -> None:
        call = await self._call(_replace_body(), delay=5.0, timeout_seconds=0.05)
        agent = _FakeAgent(_per_call_prompt())
        await call.apply_before_start(agent)
        self.assertEqual(agent.instructions, _per_call_prompt())
        self.assertEqual((call.outcome, call.reason), ("not_applied", "lookup_timeout"))
        self.assertLess(call.start_hold_ms or 0, 1000)

    async def test_failed_lookup_never_raises(self) -> None:
        call = await self._call(error=True)
        agent = _FakeAgent(_per_call_prompt())
        await call.apply_before_start(agent)
        self.assertEqual(
            (call.outcome, call.reason, call.served), ("not_applied", "lookup_failed", None)
        )
        self.assertTrue(call.exports_as_test_call)

    async def test_nothing_to_apply_is_not_a_test_call_export(self) -> None:
        call = await self._call({"apply": "none"})
        agent = _FakeAgent(_per_call_prompt())
        await call.apply_before_start(agent)
        self.assertFalse(call.exports_as_test_call)

    async def test_instructions_that_are_not_text_are_left_alone(self) -> None:
        for instructions in (object(), Instructions(_per_call_prompt())):
            call = await self._call(_replace_body())
            agent = _FakeAgent(instructions)
            # The type check itself must refuse them; the catch-all would log an error.
            with self.assertNoLogs("livekit.plugins.hamming", level=logging.ERROR):
                await call.apply_before_start(agent)
            self.assertIs(agent.instructions, instructions)
            self.assertEqual((call.outcome, call.reason), ("not_applied", "agent_not_settable"))

    async def test_slow_lookup_counts_time_already_spent_before_start(self) -> None:
        call = await self._call(_replace_body(), delay=5.0, timeout_seconds=0.3)
        await asyncio.sleep(0.2)
        await call.apply_before_start(_FakeAgent(_per_call_prompt()))
        self.assertLess(call.start_hold_ms or 0, 200)
        with self.assertRaises(asyncio.CancelledError):
            await call.lookup_task

    async def test_failing_update_instructions_keeps_the_prompt_and_is_logged(self) -> None:
        class _BrokenAgent(_FakeAgent):
            async def update_instructions(self, instructions: str) -> None:
                raise RuntimeError("boom")

        call = await self._call(_replace_body())
        agent = _BrokenAgent(_per_call_prompt())
        with self.assertLogs("livekit.plugins.hamming", level=logging.ERROR) as logs:
            await call.apply_before_start(agent)
        self.assertEqual(agent.instructions, _per_call_prompt())
        self.assertEqual((call.outcome, call.reason), ("not_applied", "agent_not_settable"))
        self.assertIsNone(call.applied_instructions_sha256)
        self.assertIsNotNone(logs.records[0].exc_info)

    async def test_agent_without_update_instructions_is_left_alone(self) -> None:
        class _ReadOnlyAgent:
            instructions = _per_call_prompt()
            update_instructions = None

        call = await self._call(_replace_body())
        await call.apply_before_start(_ReadOnlyAgent())
        self.assertEqual((call.outcome, call.reason), ("not_applied", "agent_not_settable"))

    async def test_a_start_that_never_ran_reports_what_the_lookup_said(self) -> None:
        call = await self._call({"apply": APPLY_NONE})
        await asyncio.wait({call.lookup_task})
        self.assertFalse(call.exports_as_test_call)
        self.assertEqual(call.build_report(None)["reason"], "nothing_to_apply")

        call = await self._call(_replace_body())
        await asyncio.wait({call.lookup_task})
        self.assertTrue(call.exports_as_test_call)
        report = call.build_report(None)
        self.assertEqual((report["served"], report["outcome"]), (APPLY_REPLACE, "not_applied"))
        self.assertIsNone(report["instructions_unchanged_at_end"])

    async def test_a_failed_lookup_without_a_start_is_logged_once_with_the_error(self) -> None:
        call = await self._call(error=True)
        await asyncio.wait({call.lookup_task})
        with self.assertLogs("livekit.plugins.hamming", level=logging.DEBUG) as logs:
            self.assertTrue(call.exports_as_test_call)
            report = call.build_report(None)
        self.assertEqual((report["outcome"], report["reason"]), ("not_applied", "lookup_failed"))
        (record,) = logs.records
        assert record.exc_info is not None
        self.assertIsInstance(record.exc_info[1], RuntimeError)

    async def test_an_abandoned_failed_lookup_leaves_no_unretrieved_error(self) -> None:
        loop = asyncio.get_running_loop()
        unhandled: list[dict[str, Any]] = []
        loop.set_exception_handler(lambda _loop, context: unhandled.append(context))
        self.addCleanup(loop.set_exception_handler, None)
        call = await self._call(error=True)
        await asyncio.wait({call.lookup_task})
        del call
        gc.collect()
        self.assertEqual(unhandled, [])


class ProofTests(unittest.IsolatedAsyncioTestCase):
    """The end-of-call flags use the session history, so a change that was undone still counts."""

    async def _start(
        self, agent: Agent, body: dict[str, Any]
    ) -> tuple[AgentSession[Any], PromptOverrideCall]:
        session = await _real_session(self)
        call = _wrapped_real_start(session, AsyncMock(return_value=body))
        await session.start(agent, record=False)
        return session, call

    async def test_verify_report_is_proven_when_nothing_changed(self) -> None:
        agent = Agent(instructions=_per_call_prompt())
        session, call = await self._start(agent, {"apply": APPLY_VERIFY, "base": _text(BASE)})
        # Production builds the report when the session closes.
        await session.aclose()
        report = call.build_report(session)
        self.assertEqual(set(report), REPORT_KEYS)
        self.assertEqual(report["version"], 1)
        self.assertEqual(report["served"], APPLY_VERIFY)
        self.assertEqual(report["outcome"], "verified")
        self.assertIsNone(report["reason"])
        self.assertEqual(report["base_sha256"], sha256_text(BASE))
        self.assertIsNone(report["candidate_sha256"])
        self.assertEqual(report["applied_instructions_sha256"], sha256_text(_per_call_prompt()))
        self.assertIs(report["instructions_unchanged_at_end"], True)
        self.assertIs(report["agent_unchanged_at_end"], True)

    async def test_setting_the_same_instructions_again_stays_proven(self) -> None:
        for body in ({"apply": APPLY_VERIFY, "base": _text(BASE)}, _replace_body()):
            agent = Agent(instructions=_per_call_prompt())
            session, call = await self._start(agent, body)
            await agent.update_instructions(agent.instructions)
            await agent.update_instructions(agent.instructions)
            report = call.build_report(session)
            self.assertIn(report["outcome"], ("verified", "applied"))
            self.assertIs(report["instructions_unchanged_at_end"], True, body["apply"])
            self.assertIs(report["agent_unchanged_at_end"], True, body["apply"])

    async def test_a_tools_only_update_stays_proven(self) -> None:
        agent = Agent(instructions=_per_call_prompt(), tools=[_look_up_hours])
        session, call = await self._start(agent, _replace_body())
        await agent.update_tools([])
        self.assertTrue(
            any(
                item.type == "agent_config_update" and item.tools_removed
                for item in session.history.items
            )
        )
        report = call.build_report(session)
        self.assertEqual(report["outcome"], "applied")
        self.assertIs(report["instructions_unchanged_at_end"], True)
        self.assertIs(report["agent_unchanged_at_end"], True)

    async def test_verify_with_a_mid_call_rewrite_is_not_proven(self) -> None:
        agent = Agent(instructions=_per_call_prompt())
        session, call = await self._start(agent, {"apply": APPLY_VERIFY, "base": _text(BASE)})
        await agent.update_instructions("rewritten by customer code")
        report = call.build_report(session)
        self.assertIs(report["instructions_unchanged_at_end"], False)
        self.assertIs(report["agent_unchanged_at_end"], True)

    async def test_change_and_restore_is_not_proven(self) -> None:
        agent = Agent(instructions=_per_call_prompt())
        session, call = await self._start(agent, _replace_body())
        await agent.update_instructions("rewritten by customer code")
        await agent.update_instructions(_per_call_prompt(CANDIDATE))
        self.assertEqual(agent.instructions, _per_call_prompt(CANDIDATE))
        report = call.build_report(session)
        self.assertEqual(report["outcome"], "applied")
        self.assertIs(report["instructions_unchanged_at_end"], False)
        self.assertIs(report["agent_unchanged_at_end"], True)

    async def test_handoff_and_return_is_not_proven(self) -> None:
        agent = _AgentThatRunsATask(_per_call_prompt())
        session, call = await self._start(agent, _replace_body())
        await asyncio.wait_for(agent.returned.wait(), timeout=5)
        await asyncio.sleep(0)
        self.assertIs(session.current_agent, agent)
        self.assertEqual(agent.instructions, _per_call_prompt(CANDIDATE))
        report = call.build_report(session)
        self.assertEqual(report["outcome"], "applied")
        self.assertIs(report["agent_unchanged_at_end"], False)
        self.assertIs(report["instructions_unchanged_at_end"], False)


class StartConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def _slow_lookup(self) -> AsyncMock:
        async def answer(**_kwargs: Any) -> dict[str, Any]:
            await asyncio.sleep(0.05)
            return _replace_body()

        return AsyncMock(side_effect=answer)

    async def test_concurrent_starts_wait_for_one_resolution(self) -> None:
        session = await _real_session(self)
        lookup = await self._slow_lookup()
        call = _wrapped_real_start(session, lookup)
        agent = Agent(instructions=_per_call_prompt())
        await asyncio.gather(session.start(agent, record=False), session.start(agent, record=False))
        lookup.assert_awaited_once()
        self.assertEqual(_started_instructions(session), [_per_call_prompt(CANDIDATE)])
        report = call.build_report(session)
        self.assertEqual(report["outcome"], "applied")
        self.assertIs(report["instructions_unchanged_at_end"], True)
        self.assertIs(report["agent_unchanged_at_end"], True)

    async def test_a_cancelled_start_does_not_poison_the_retry(self) -> None:
        session = await _real_session(self)
        call = _wrapped_real_start(session, await self._slow_lookup())
        agent = Agent(instructions=_per_call_prompt())
        first = asyncio.ensure_future(session.start(agent, record=False))
        await asyncio.sleep(0.01)
        first.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await first
        await session.start(agent, record=False)
        self.assertEqual(_started_instructions(session), [_per_call_prompt(CANDIDATE)])
        report = call.build_report(session)
        self.assertEqual((report["served"], report["outcome"]), (APPLY_REPLACE, "applied"))
        self.assertEqual(report["base_sha256"], sha256_text(BASE))
        self.assertIsNotNone(report["lookup_ms"])
        self.assertIsNotNone(report["start_hold_ms"])
        self.assertIs(report["instructions_unchanged_at_end"], True)

    async def test_a_cancelled_lookup_does_not_raise_into_start(self) -> None:
        session = await _real_session(self)
        call = _wrapped_real_start(session, await self._slow_lookup())
        agent = Agent(instructions=_per_call_prompt())
        first = asyncio.ensure_future(session.start(agent, record=False))
        await asyncio.sleep(0.01)
        call.lookup_task.cancel()
        await first
        self.assertEqual(agent.instructions, _per_call_prompt())
        self.assertEqual(_started_instructions(session), [_per_call_prompt()])
        await session.start(agent, record=False)
        report = call.build_report(session)
        self.assertEqual((report["outcome"], report["reason"]), ("not_applied", "lookup_failed"))

    async def test_a_lookup_cancelled_before_start_does_not_raise(self) -> None:
        session = await _real_session(self)
        call = _wrapped_real_start(session, await self._slow_lookup())
        call.lookup_task.cancel()
        await asyncio.wait({call.lookup_task})
        agent = Agent(instructions=_per_call_prompt())
        await session.start(agent, record=False)
        self.assertEqual(_started_instructions(session), [_per_call_prompt()])
        self.assertEqual(call.reason, "lookup_failed")

    async def test_a_cancelled_resolution_still_cancels_start_and_a_retry_applies(self) -> None:
        session = await _real_session(self)
        call = _wrapped_real_start(session, await self._slow_lookup())
        agent = Agent(instructions=_per_call_prompt())
        first = asyncio.ensure_future(session.start(agent, record=False))
        await asyncio.sleep(0.01)
        assert call.resolution_task is not None
        call.resolution_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        await session.start(agent, record=False)
        self.assertEqual(_started_instructions(session), [_per_call_prompt(CANDIDATE)])
        self.assertEqual(call.build_report(session)["outcome"], "applied")

    async def test_cancelling_the_resolution_and_the_lookup_together_still_cancels_start(
        self,
    ) -> None:
        session = await _real_session(self)
        call = _wrapped_real_start(session, await self._slow_lookup())
        agent = Agent(instructions=_per_call_prompt())
        first = asyncio.ensure_future(session.start(agent, record=False))
        await asyncio.sleep(0.01)
        assert call.resolution_task is not None
        # The lookup finishes cancelled, and the resolution is cancelled before it wakes up.
        call.lookup_task.cancel()
        await asyncio.sleep(0)
        self.assertTrue(call.lookup_task.cancelled())
        self.assertFalse(call.resolution_task.done())
        call.resolution_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        await session.start(agent, record=False)
        self.assertEqual(_started_instructions(session), [_per_call_prompt()])
        report = call.build_report(session)
        self.assertEqual((report["outcome"], report["reason"]), ("not_applied", "lookup_failed"))


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def _transport(self, handler: Any) -> tuple[HammingTransport, list[web.Request]]:
        requests: list[web.Request] = []

        async def record(request: web.Request) -> web.StreamResponse:
            requests.append(request)
            return await handler(request)

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", record)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        transport = HammingTransport(
            base_url=str(server.make_url("/")), api_key="test-key", policy=ConnectionPolicy()
        )
        self.addAsyncCleanup(transport.aclose)
        return transport, requests

    async def _fetch(self, transport: HammingTransport, timeout: float = 1.0) -> object:
        return await transport.fetch_prompt_override(
            test_case_run_id="cmtestcaserun0001",
            external_agent_id="agent-123",
            timeout_seconds=timeout,
        )

    async def test_sends_one_authenticated_get_and_returns_the_json(self) -> None:
        async def ok(_request: web.Request) -> web.StreamResponse:
            return web.json_response({"apply": "none"})

        transport, requests = await self._transport(ok)
        self.assertEqual(await self._fetch(transport), {"apply": "none"})
        (request,) = requests
        self.assertEqual(request.method, "GET")
        self.assertEqual(request.path, "/api/rest/v2/livekit-monitoring/prompt-override")
        self.assertEqual(
            dict(request.query),
            {"test_case_run_id": "cmtestcaserun0001", "external_agent_id": "agent-123"},
        )
        self.assertEqual(request.headers["Authorization"], "Bearer test-key")
        self.assertEqual(request.headers["X-Workspace-Key"], "test-key")
        self.assertEqual(request.headers["X-API-Key"], "test-key")

    async def test_does_not_follow_a_redirect(self) -> None:
        async def redirect(request: web.Request) -> web.StreamResponse:
            if request.path == "/elsewhere":
                return web.json_response({"apply": "none"})
            return web.Response(status=302, headers={"Location": "/elsewhere"})

        transport, requests = await self._transport(redirect)
        with self.assertRaises(ValueError):
            await self._fetch(transport)
        self.assertEqual(
            [r.path for r in requests], ["/api/rest/v2/livekit-monitoring/prompt-override"]
        )

    async def test_error_statuses_raise(self) -> None:
        for status in (401, 404, 500, 503):

            async def fail(_request: web.Request, status: int = status) -> web.StreamResponse:
                return web.Response(status=status)

            transport, _requests = await self._transport(fail)
            with self.assertRaises(ValueError):
                await self._fetch(transport)

    async def test_slow_server_times_out(self) -> None:
        async def slow(_request: web.Request) -> web.StreamResponse:
            await asyncio.sleep(0.5)
            return web.json_response({"apply": "none"})

        transport, _requests = await self._transport(slow)
        started = time.perf_counter()
        with self.assertRaises(asyncio.TimeoutError):
            await self._fetch(transport, timeout=0.05)
        self.assertLess(time.perf_counter() - started, 0.4)


class LogTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_lookup_is_logged_at_debug_with_the_error(self) -> None:
        async def lookup() -> PromptOverrideAnswer:
            raise RuntimeError("network down")

        call = PromptOverrideCall(
            test_case_run_id="cmtestcaserun0001", lookup=lookup, attached_after_start=False
        )
        with self.assertLogs("livekit.plugins.hamming", level=logging.DEBUG) as logs:
            await call.apply_before_start(_FakeAgent(_per_call_prompt()))
        failures = [r for r in logs.records if r.levelno == logging.DEBUG and r.exc_info]
        self.assertEqual(len(failures), 1)
        exc_info = failures[0].exc_info
        assert exc_info is not None
        self.assertIsInstance(exc_info[1], RuntimeError)

    async def test_outcome_line_is_constant_and_carries_no_prompt_text(self) -> None:
        call = PromptOverrideCall(
            test_case_run_id="cmtestcaserun0001",
            lookup=AsyncMock(return_value=parse_prompt_override_answer(_replace_body())),
            attached_after_start=False,
        )
        with self.assertLogs("livekit.plugins.hamming", level=logging.INFO) as logs:
            await call.apply_before_start(_FakeAgent(_per_call_prompt()))
        (record,) = [r for r in logs.records if r.levelno == logging.INFO]
        self.assertEqual(
            record.getMessage(), "checked the hamming prompt override for this test call"
        )
        self.assertEqual(record.__dict__["prompt_override_outcome"], "applied")
        dumped = json.dumps({k: str(v) for k, v in record.__dict__.items()})
        self.assertNotIn(CANDIDATE, dumped)
        self.assertNotIn(BASE.splitlines()[0], dumped)

    async def test_failed_report_task_is_logged_with_the_error(self) -> None:
        async def fail() -> None:
            raise RuntimeError("boom")

        task = asyncio.ensure_future(fail())
        with contextlib.suppress(RuntimeError):
            await task
        with self.assertLogs("livekit.plugins.hamming", level=logging.WARNING) as logs:
            _consume_task_exception(task)
        (record,) = logs.records
        assert record.exc_info is not None
        self.assertIsInstance(record.exc_info[1], RuntimeError)

    def test_unreadable_room_name_is_logged_at_debug_with_the_error(self) -> None:
        job_ctx = type("BrokenJobContext", (), {})()
        with self.assertLogs("livekit.plugins.hamming", level=logging.DEBUG) as logs:
            self.assertIsNone(_room_name_from_job_ctx(job_ctx))
        (record,) = logs.records
        self.assertIsNotNone(record.exc_info)


class AttachTests(unittest.IsolatedAsyncioTestCase):
    async def test_off_makes_no_request_and_no_wrapper(self) -> None:
        runtime = _runtime()
        runtime.transport.fetch_prompt_override = AsyncMock()
        session = _FakeSession()
        runtime.attach_session(session, job_ctx=_FakeJobContext(TEST_ROOM))
        await session.start(agent=_FakeAgent(_per_call_prompt()))
        runtime.transport.fetch_prompt_override.assert_not_awaited()
        self.assertFalse(getattr(session, "_hamming_prompt_override_wrapped", False))

    async def test_on_outside_a_hamming_test_room_makes_no_request(self) -> None:
        runtime = _runtime(prompt_overrides=True)
        runtime.transport.fetch_prompt_override = AsyncMock()
        session = _FakeSession()
        runtime.attach_session(session, job_ctx=_FakeJobContext("production-room-1"))
        await session.start(agent=_FakeAgent(_per_call_prompt()))
        runtime.transport.fetch_prompt_override.assert_not_awaited()
        self.assertEqual(session.started_with_instructions, _per_call_prompt())

    async def test_on_in_a_test_room_applies_before_start(self) -> None:
        runtime = _runtime(prompt_overrides=True)
        runtime.transport.fetch_prompt_override = AsyncMock(return_value=_replace_body())
        session = _FakeSession()
        runtime.attach_session(session, job_ctx=_FakeJobContext(TEST_ROOM))
        await session.start(agent=_FakeAgent(_per_call_prompt()))
        self.assertEqual(session.started_with_instructions, _per_call_prompt(CANDIDATE))
        runtime.transport.fetch_prompt_override.assert_awaited_once()
        self.assertEqual(
            runtime.transport.fetch_prompt_override.await_args.kwargs["test_case_run_id"],
            "cmtestcaserun0001",
        )

    async def test_attached_after_start_does_not_apply_late(self) -> None:
        transport = AsyncMock()
        transport.fetch_prompt_override = AsyncMock(return_value=_replace_body())
        session = _FakeSession()
        agent = _FakeAgent(_per_call_prompt())
        await session.start(agent=agent)
        call = start_prompt_override_call(
            transport=transport, session=session, room_name=TEST_ROOM, external_agent_id="agent-123"
        )
        assert call is not None and call.resolution_task is not None
        await call.resolution_task
        self.assertEqual(agent.instructions, _per_call_prompt())
        self.assertEqual((call.outcome, call.reason), ("not_applied", "attached_after_start"))
        self.assertEqual(call.served, APPLY_REPLACE)

    async def test_attached_after_start_with_nothing_to_apply(self) -> None:
        transport = AsyncMock()
        transport.fetch_prompt_override = AsyncMock(return_value={"apply": APPLY_NONE})
        session = _FakeSession()
        await session.start(agent=_FakeAgent(_per_call_prompt()))
        call = start_prompt_override_call(
            transport=transport, session=session, room_name=TEST_ROOM, external_agent_id="agent-123"
        )
        assert call is not None and call.resolution_task is not None
        await call.resolution_task
        self.assertEqual((call.outcome, call.reason), ("not_applied", "nothing_to_apply"))
        self.assertFalse(call.exports_as_test_call)

    async def test_runtime_tracks_the_after_start_resolution(self) -> None:
        runtime = _runtime(prompt_overrides=True)
        runtime.transport.fetch_prompt_override = AsyncMock(return_value=_replace_body())
        session = _FakeSession()
        await session.start(agent=_FakeAgent(_per_call_prompt()))
        runtime.attach_session(session, job_ctx=_FakeJobContext(TEST_ROOM))
        pending = set(runtime._tasks)
        self.assertEqual(len(pending), 2)
        await asyncio.gather(*pending)
        self.assertEqual(runtime._tasks, set())

    async def test_positional_agent_is_applied_before_start(self) -> None:
        runtime = _runtime(prompt_overrides=True)
        runtime.transport.fetch_prompt_override = AsyncMock(return_value=_replace_body())
        session = _FakeSession()
        runtime.attach_session(session, job_ctx=_FakeJobContext(TEST_ROOM))
        await session.start(_FakeAgent(_per_call_prompt()))
        self.assertEqual(session.started_with_instructions, _per_call_prompt(CANDIDATE))


class ExportTests(unittest.IsolatedAsyncioTestCase):
    async def _export(
        self,
        runtime: HammingRuntime,
        call: PromptOverrideCall | None,
        populate_recording: AsyncMock | None = None,
        managed_egress_id: str | None = None,
        send_capture: AsyncMock | None = None,
        stop_egress: AsyncMock | None = None,
    ) -> dict[str, Any] | None:
        runtime.build_report = lambda session, job_ctx: _FakeReport()  # type: ignore[method-assign]
        runtime.transport.send_capture = send_capture or AsyncMock()
        runtime.transport.stop_plugin_managed_room_composite_egress = stop_egress or AsyncMock()  # type: ignore[method-assign]
        runtime.transport.stop_plugin_managed_room_composite_egress_and_wait_for_url = AsyncMock()  # type: ignore[method-assign]
        monitor = _SessionMonitor(
            runtime=runtime,
            session=_FakeSession(),
            participant_identity="caller",
            participant_metadata=None,
            external_agent_id="agent-123",
            job_ctx=None,
            session_key=1,
            recording_context=None,
            prompt_override_call=call,
        )
        if populate_recording is not None:
            monitor._populate_recording_payload = populate_recording  # type: ignore[method-assign]
        if managed_egress_id is not None:
            start_task: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            if managed_egress_id == "":
                start_task.set_exception(RuntimeError("egress did not start"))
            else:
                start_task.set_result(managed_egress_id)
            monitor._plugin_managed_room_composite = PluginManagedRoomCompositeState(
                room_name=TEST_ROOM,
                filepath="recording.ogg",
                start_task=start_task,  # type: ignore[arg-type]
            )
        await monitor._send_final_payload(wait_for_close_event=False)
        if not runtime.transport.send_capture.await_count:
            return None
        return runtime.transport.send_capture.await_args.args[0]

    async def _applied_call(self, body: Any = None) -> PromptOverrideCall:
        async def lookup() -> PromptOverrideAnswer:
            return parse_prompt_override_answer(body or _replace_body())

        call = PromptOverrideCall(
            test_case_run_id="cmtestcaserun0001", lookup=lookup, attached_after_start=False
        )
        await call.apply_before_start(_FakeAgent(_per_call_prompt()))
        return call

    async def test_off_export_has_no_new_fields(self) -> None:
        envelope = await self._export(_runtime(), None)
        assert envelope is not None
        self.assertNotIn("prompt_override", envelope["metadata"])
        self.assertNotIn("prompt_override_enabled", envelope["metadata"])

    async def test_trial_export_ignores_sampling_and_capture_off(self) -> None:
        runtime = _runtime(prompt_overrides=True, sampling_rate=0.0, capture={"prompts": "none"})
        envelope = await self._export(runtime, await self._applied_call())
        assert envelope is not None
        self.assertEqual(envelope["payload"]["test_case_run_id"], "cmtestcaserun0001")
        self.assertEqual(envelope["metadata"]["prompt_override"]["outcome"], "applied")
        self.assertTrue(envelope["metadata"]["prompt_override_enabled"])
        self.assertNotIn(CANDIDATE, json.dumps(envelope["metadata"]))

    async def test_non_trial_export_still_follows_sampling(self) -> None:
        runtime = _runtime(prompt_overrides=True, sampling_rate=0.0)
        self.assertIsNone(await self._export(runtime, None))

    async def test_nothing_to_apply_exports_as_an_ordinary_call(self) -> None:
        runtime = _runtime(prompt_overrides=True)
        envelope = await self._export(runtime, await self._applied_call({"apply": APPLY_NONE}))
        assert envelope is not None
        self.assertIs(envelope["metadata"]["prompt_override_enabled"], True)
        self.assertNotIn("prompt_override", envelope["metadata"])
        self.assertNotIn("test_case_run_id", envelope["payload"])

    async def test_trial_export_skips_recording_work(self) -> None:
        populate = AsyncMock()
        runtime = _runtime(prompt_overrides=True)
        envelope = await self._export(runtime, await self._applied_call(), populate)
        assert envelope is not None
        populate.assert_not_awaited()

        populate = AsyncMock()
        await self._export(_runtime(prompt_overrides=True), None, populate)
        populate.assert_awaited_once()

    async def test_trial_export_stops_its_managed_egress_without_waiting(self) -> None:
        runtime = _runtime(prompt_overrides=True)
        order: list[str] = []
        send = AsyncMock(side_effect=lambda *a, **k: order.append("send"))
        stop = AsyncMock(side_effect=lambda **k: order.append("stop"))
        envelope = await self._export(
            runtime,
            await self._applied_call(),
            AsyncMock(),
            managed_egress_id="EG_trial",
            send_capture=send,
            stop_egress=stop,
        )
        assert envelope is not None
        stop.assert_awaited_once_with(egress_id="EG_trial", filepath="recording.ogg")
        self.assertEqual(order, ["send", "stop"])
        runtime.transport.stop_plugin_managed_room_composite_egress_and_wait_for_url.assert_not_awaited()

        runtime = _runtime(prompt_overrides=True)
        await self._export(runtime, None, AsyncMock(), managed_egress_id="EG_ordinary")
        runtime.transport.stop_plugin_managed_room_composite_egress.assert_not_awaited()

    async def test_trial_export_with_a_failed_egress_start_logs_the_start_and_sends(self) -> None:
        runtime = _runtime(prompt_overrides=True)
        with self.assertLogs("livekit.plugins.hamming", level=logging.ERROR) as logs:
            envelope = await self._export(
                runtime, await self._applied_call(), AsyncMock(), managed_egress_id=""
            )
        assert envelope is not None
        runtime.transport.stop_plugin_managed_room_composite_egress.assert_not_awaited()
        self.assertEqual(
            [r.getMessage() for r in logs.records],
            ["failed to start plugin-managed room composite egress"],
        )


if __name__ == "__main__":
    unittest.main()
