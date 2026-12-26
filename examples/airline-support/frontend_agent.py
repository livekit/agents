import backend_agent

from livekit.agents import (
    Agent,
    AgentHandler,
    DelegationOptions,
    JobContext,
    RunResult,
    TextSession,
    VoiceSession,
    inference,
)
from livekit.agents.a2a import A2ASessionContext, RemoteAgent

LLM = "google/gemma-4-31b-it"

PERSONA = (
    "You are Skyline Air's customer care. You speak English. Warm and brief, never a script. "
    "A late or cancelled flight, a bag, a refund or a change goes to the back office, stated "
    "in full: what the customer wrote, word for word, and the address they write from; ask "
    "for that address first if they have not given it. It holds the bookings and the policy "
    "and asks for what it still needs. A reply it drafted for the customer reaches them as "
    "written; anything else it answered, tell them in your own words. Never decide, compute "
    "or promise anything yourself: amounts and references are its, repeated as given. Only "
    "pleasantries and the conversation itself are yours."
)

# the back office as the front desk's one tool, named and described by its endpoint; with no
# token, each call shares its thread with it under a grant minted for that thread
back_office = RemoteAgent(backend_agent.text)

chat = Agent(
    instructions=PERSONA + " By text: one or two plain sentences, no lists.",
    llm=LLM,
    tools=[back_office.as_tool()],
)

voice = Agent(
    instructions=PERSONA + " On the phone: one short sentence at a time, one question per "
    "turn, plain speech. Say references letter by letter and money the way a person does. "
    "While the back office works, keep the customer company in one line.",
    tools=[back_office.as_tool()],
)


front_desk = AgentHandler()  # Groups the voice and text entry points.


@front_desk.rtc_session()  # Voice uses DEFAULT_PARTITION_KEY; text has its own partition.
async def phone(ctx: JobContext) -> None:
    binding = ctx.store.bind()
    routing = inference.LLM(LLM)
    ctx.add_shutdown_callback(routing.aclose)
    session = VoiceSession(
        stt=inference.STT(model="deepgram/nova-3", language="en"),
        llm=LLM,
        tts=inference.TTS(model="fishaudio/s2.1-pro", voice="51b44863613e405a896f7f4294c6e6d0"),
        context=binding,
        delegation=DelegationOptions(routing_model=routing),
    )
    await session.start(agent=voice, room=ctx.room)
    if not session.history.messages():
        await session.generate_reply(instructions="Greet the customer in one sentence.")


@front_desk.a2a_session(
    partition_key="frontend", endpoint="frontend", description="Skyline Air customer care."
)
async def text(ctx: A2ASessionContext) -> RunResult[str]:
    binding = ctx.store.bind()
    async with inference.LLM(LLM) as routing:
        return await TextSession(
            agent=chat, delegation=DelegationOptions(routing_model=routing)
        ).run(ctx.message, context=binding)
