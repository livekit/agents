from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest

from livekit import rtc
from livekit.agents import Agent, AgentSession, TurnHandlingOptions
from livekit.agents.beta.workflows import GetDtmfTask, dtmf_inputs
from livekit.agents.llm import ChatChunk, ChatContext, ChoiceDelta, FunctionToolCall

from .fake_io import FakeAudioOutput
from .fake_llm import FakeLLM
from .fake_tts import FakeTTS, FakeTTSResponse

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

PROMPT = "Please enter your PIN followed by the pound key."


class PinTask(GetDtmfTask):
    async def llm_node(self, chat_ctx: ChatContext, *_: Any) -> AsyncIterator[str | ChatChunk]:
        last = chat_ctx.items[-1]
        if last.type == "message" and "<dtmf_inputs>1 2 3 4<" in (last.text_content or ""):
            confirm = FunctionToolCall(
                name="confirm_inputs", arguments='{"inputs": ["1", "2", "3", "4"]}', call_id="c1"
            )
            yield ChatChunk(id="confirm", delta=ChoiceDelta(tool_calls=[confirm]))
        else:
            yield PROMPT


class PinAgent(Agent):
    def __init__(self, *, ask_for_confirmation: bool = False) -> None:
        super().__init__(instructions="pin agent")
        self._ask_for_confirmation = ask_for_confirmation
        self.pin = asyncio.Future[str]()

    async def on_enter(self) -> None:
        result = await PinTask(num_digits=4, ask_for_confirmation=self._ask_for_confirmation)
        self.pin.set_result(result.user_input)


def _create_session(*, interruptions: bool) -> AgentSession:
    prompt_audio = FakeTTSResponse(input=PROMPT, audio_duration=10.0, ttfb=0.1, duration=0.1)
    session = AgentSession[None](
        llm=FakeLLM(),
        tts=FakeTTS(fake_responses=[prompt_audio]),
        turn_handling=TurnHandlingOptions(interruption={"enabled": interruptions}),
    )
    session.output.audio = FakeAudioOutput()
    return session


async def _type_during_prompt(
    monkeypatch: pytest.MonkeyPatch, session: AgentSession, agent: Agent, keys: str
) -> None:
    room = rtc.EventEmitter[str]()
    monkeypatch.setattr(dtmf_inputs, "get_job_context", lambda: SimpleNamespace(room=room))

    await session.start(agent)
    await asyncio.sleep(2.0)
    assert session.agent_state == "speaking"
    for key in keys:
        room.emit("sip_dtmf_received", rtc.SipDTMF(code=0, digit=key))


@pytest.mark.parametrize("keys", ["1234#", "1234"], ids=["stop_key", "digit_timeout"])
@pytest.mark.parametrize("interruptions", [True, False])
async def test_digits_typed_during_the_prompt_are_returned(
    monkeypatch: pytest.MonkeyPatch, interruptions: bool, keys: str
) -> None:
    agent = PinAgent()
    async with _create_session(interruptions=interruptions) as session:
        await _type_during_prompt(monkeypatch, session, agent, keys)

        assert await asyncio.wait_for(agent.pin, timeout=20.0) == "1 2 3 4"
        # only a prompt that allows interruptions is cut short
        [prompt] = session.history.messages()
        assert prompt.interrupted is interruptions


async def test_digits_typed_during_an_uninterruptible_prompt_are_sent_for_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = PinAgent(ask_for_confirmation=True)
    async with _create_session(interruptions=False) as session:
        await _type_during_prompt(monkeypatch, session, agent, "1234#")

        assert await asyncio.wait_for(agent.pin, timeout=20.0) == "1 2 3 4"
