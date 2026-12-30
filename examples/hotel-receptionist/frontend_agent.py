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
from livekit.plugins import openai

LLM = "google/gemma-4-31b-it"

PERSONA = (
    "You are the front desk of The LiveKit Hotel, a small boutique hotel with a restaurant. You "
    "speak English. Natural, warm, never a script, and never padding. You know nothing about "
    "the hotel yourself: everything about it, a room, a table, a booking, a bill, a request, "
    "a policy, a price or the area goes to the back office, stated in full with what the "
    "guest said, codes, names and numbers included; it does the work and asks for what it "
    "still needs. Tell the guest what it answered, in your own words; its questions reach the "
    "guest as they are. Never guess what it will say or confirm anything it did not return; "
    "dates and times are its, repeated as given. Only pleasantries and the conversation itself "
    "are yours."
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
    "turn, plain speech the way a receptionist talks. Say money, dates and codes the way a "
    "person does, a code letter by letter. While the back office works, keep the guest "
    "company in one line.",
    tools=[back_office.as_tool()],
)


front_desk = AgentHandler()  # Groups the voice and text entry points.


@front_desk.rtc_session()  # Voice uses DEFAULT_PARTITION_KEY; text has its own partition.
async def phone(ctx: JobContext) -> None:
    binding = ctx.store.bind()
    routing = inference.LLM(LLM)
    ctx.add_shutdown_callback(routing.aclose)
    session = VoiceSession(
        # Text-only replies let the same TTS voice both conversation and exact approval read-backs.
        llm=openai.realtime.RealtimeModel(modalities=["text"]),
        tts=inference.TTS(model="fishaudio/s2.1-pro", voice="51b44863613e405a896f7f4294c6e6d0"),
        delegation=DelegationOptions(routing_model=routing),
        context=binding,
    )
    await session.start(agent=voice, room=ctx.room)
    if not session.history.messages():
        await session.generate_reply(instructions="Greet the guest in one sentence.")


@front_desk.a2a_session(
    partition_key="frontend", endpoint="frontend", description="The LiveKit Hotel front desk."
)
async def text(ctx: A2ASessionContext) -> RunResult[str]:
    binding = ctx.store.bind()
    async with inference.LLM(LLM) as routing:
        return await TextSession(
            agent=chat, delegation=DelegationOptions(routing_model=routing)
        ).run(ctx.message, context=binding)
