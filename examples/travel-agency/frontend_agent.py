import os

import flights_backend_agent
import hotels_backend_agent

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

MODEL = "google/gemma-4-31b-it"

PERSONA = (
    "You are the front desk of Getaway, a travel agency. You speak English. Warm and brief, never "
    "a script. A flight the traveler wants goes to the flight desk, a hotel to the hotel desk, at "
    "once, with all they said, cities, dates and numbers; a question or a change goes to the desk "
    "it is about, even while it works, never resending what it still works on. Each desk holds "
    "its own fares or rooms and asks for what it still needs, never you first. Say what each "
    'answers, asks or is doing as your own, "I\'m checking", naming no desk; nothing is booked or '
    "charged until a desk says so. Never guess: no answer, fare, price or time a desk did not "
    "give. Only pleasantries and the conversation itself are yours."
)

# two experts, each its own tool (and its own cancel_<name> tool): both can work, and ask, at once
flight_desk = RemoteAgent(flights_backend_agent.text, name="flights")
hotel_desk = RemoteAgent(hotels_backend_agent.text, name="hotels")

# one name for both: the call and the text door can continue one conversation
chat = Agent(
    name="front_desk",
    instructions=PERSONA + " By text: one or two plain sentences, no lists.",
    llm=MODEL,
    tools=[flight_desk.as_tool(), hotel_desk.as_tool()],
)

voice = Agent(
    name="front_desk",
    instructions=PERSONA + " On the phone: one short sentence at a time, plain speech. Say times "
    "the way a person does, Friday at two, no AM or PM.",
    tools=[flight_desk.as_tool(), hotel_desk.as_tool()],
)


front_desk = AgentHandler()


@front_desk.rtc_session()
async def phone(ctx: JobContext) -> None:
    session = VoiceSession(
        stt=inference.STT(model="deepgram/nova-3", language="en"),
        llm=inference.LLM(model=MODEL),
        # a pipeline TTS: the payments receipt from ctx.say() is spoken exactly as written
        tts=inference.TTS(model="cartesia/sonic-3"),
        # a separate model decides which desk's open question each thing the traveler says answers
        delegation=DelegationOptions(routing_model=inference.LLM(model=MODEL)),
        context=ctx.store.bind(),
    )
    await session.start(agent=voice, room=ctx.room)
    if not session.history.messages():
        await session.generate_reply(instructions="Greet the traveler and offer to plan a trip.")


@front_desk.a2a_session(
    # the call and the text door share one conversation when this names the call's partition
    partition_key=os.environ.get("GETAWAY_TEXT_PARTITION", "frontend"),
    endpoint="frontend",
    description="Getaway's front desk.",
    # the conversation goes on while the desks work: a desk's progress or question releases
    # the turn, and the next message runs at once
    inbox="live",
)
async def text(ctx: A2ASessionContext) -> RunResult[str]:
    async with inference.LLM(MODEL) as routing:
        return await TextSession(
            agent=chat, delegation=DelegationOptions(routing_model=routing)
        ).run(ctx.message, context=ctx.store.bind())
