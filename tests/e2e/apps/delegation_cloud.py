"""A front desk and its backend on one server with AgentDB storage: the front desk's call
delegates to the backend's endpoint wherever the project routes it."""

from livekit.agents import Agent, AgentServer, DelegationOptions, TextSession, VoiceSession
from livekit.agents.a2a import A2ASessionContext, RemoteAgent
from livekit.agents.job import JobContext
from livekit.agents.llm import ChatContext, FunctionToolCall
from livekit.agents.storage import AgentDBStorage
from tests.fakes import FakeLLM, last_input, tool_call

from ..framework.media import ToneSTT, ToneTTS

REQUEST = "look up the audit"
ACKNOWLEDGEMENT = "One moment."
RESULT = "Three documents mention the audit."
PHRASES = {500: REQUEST}
PARTITION = "backend"

server = AgentServer(storage=AgentDBStorage())


@server.a2a_session(endpoint="backend", description="Looks things up.", partition_key=PARTITION)
async def backend(ctx: A2ASessionContext) -> object:
    agent = Agent(name="backend", instructions="Look things up.", llm=FakeLLM([RESULT]))
    return await TextSession(
        agent=agent, delegation=DelegationOptions(routing_model=FakeLLM([]))
    ).run(ctx.message, context=ctx.store.bind())


def front_desk(history: ChatContext) -> str | FunctionToolCall:
    """Delegates the request, acknowledges it and says the backend's result it is shown."""
    said = last_input(history) or ""
    if said == REQUEST:
        return tool_call("backend", request=REQUEST)
    if RESULT in said:
        return RESULT
    return ACKNOWLEDGEMENT


@server.rtc_session()
async def call(ctx: JobContext) -> None:
    session = VoiceSession(
        stt=ToneSTT(PHRASES),
        tts=ToneTTS(),
        vad=None,
        turn_handling={"turn_detection": "stt"},
        aec_warmup_duration=0,
        delegation=DelegationOptions(routing_model=FakeLLM([])),
        context=ctx.store.bind(),
    )
    agent = Agent(
        name="front",
        instructions="Delegate the person's requests to the backend.",
        llm=FakeLLM(front_desk),
        tools=[RemoteAgent(backend).as_tool()],
    )
    await session.start(agent=agent, room=ctx.room)
