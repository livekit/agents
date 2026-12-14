"""An agent run's model connection options: the run's own, or the framework default."""

from __future__ import annotations

from typing import Any

from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, Agent, APIConnectOptions, llm
from livekit.agents.text_session import TextSession

from ..fakes import FakeLLM

SLOW_MODEL = APIConnectOptions(max_retry=1, read_timeout=120.0)


class RecordingLLM(FakeLLM):
    """A ``FakeLLM`` that keeps the connection options of each request."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.conn_options: list[APIConnectOptions] = []

    def chat(self, *, chat_ctx: llm.ChatContext, **kwargs: Any) -> Any:
        self.conn_options.append(kwargs.get("conn_options", DEFAULT_API_CONNECT_OPTIONS))
        return super().chat(chat_ctx=chat_ctx, **kwargs)


# Catches: a reasoning model that needs longer than 10 s before its first byte timing out on
# every step, because a run always used the framework default.
async def test_an_agent_run_uses_its_connection_options() -> None:
    model = RecordingLLM(["Done."])
    agent = Agent(instructions="Help.", llm=model)

    result = await agent.run("Hi", conn_options=SLOW_MODEL)

    assert result.output == "Done."
    assert model.conn_options and all(o.read_timeout == 120.0 for o in model.conn_options)


async def test_an_agent_run_without_options_keeps_the_default() -> None:
    model = RecordingLLM(["Done."])
    await Agent(instructions="Help.", llm=model).run("Hi")
    assert [o.read_timeout for o in model.conn_options] == [
        DEFAULT_API_CONNECT_OPTIONS.read_timeout
    ]


async def test_a_text_session_uses_its_connection_options() -> None:
    model = RecordingLLM(["Done."])
    session = TextSession(agent=Agent(instructions="Help.", llm=model), conn_options=SLOW_MODEL)

    result = await session.run("Hi")

    assert result.output == "Done."
    assert model.conn_options and all(o.read_timeout == 120.0 for o in model.conn_options)
