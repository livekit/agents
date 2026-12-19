"""Model-free example: cancelling a tool await does not undo its side effect."""
import asyncio

import pytest

from livekit.agents import Agent, AgentSession, RunContext, function_tool
from livekit.agents.llm import FunctionToolCall

from .fake_llm import FakeLLM, FakeLLMResponse

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]


async def test_shutdown_after_side_effect_commit():
    committed: set[str] = set()
    entered = asyncio.Event()
    cleaned = asyncio.Event()
    release = asyncio.Event()

    class BookingAgent(Agent):
        @function_tool
        async def book(self, ctx: RunContext) -> str:
            """Perform an idempotent booking."""
            # Use a durable service-side idempotency key in production.
            committed.add("booking-1")
            entered.set()
            try:
                await release.wait()
                return "booked"
            finally:
                cleaned.set()

    llm = FakeLLM(fake_responses=[
        FakeLLMResponse(
            input="book it", content="", ttft=0, duration=0,
            tool_calls=[FunctionToolCall(name="book", arguments="{}", call_id="c1")],
        )
    ])
    session = AgentSession(llm=llm)
    await session.start(BookingAgent(instructions="Book only once."))
    async def run():
        await session.run(user_input="book it")

    task = asyncio.create_task(run())
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert committed == {"booking-1"}
        # Non-draining shutdown must stop the waiting tool; never infer rollback
        # from a cancelled Python await.
        await asyncio.wait_for(session.aclose(), timeout=5)
        assert cleaned.is_set()
        assert committed == {"booking-1"}
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await session.aclose()
