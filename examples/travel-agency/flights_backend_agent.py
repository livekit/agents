from __future__ import annotations

import asyncio
import datetime
from dataclasses import dataclass

import payments_backend_agent
from travel import AIRLINES, PaymentMissing, Travel, spoken, travel

from livekit.agents import (
    Agent,
    AgentHandler,
    DelegationOptions,
    InputRequired,
    RunContext,
    RunResult,
    SessionState,
    TextSession,
    ToolError,
    inference,
    persisted,
)
from livekit.agents.a2a import A2ASessionContext, RemoteAgent

MODEL = "google/gemma-4-31b-it"

SEARCH_SECONDS = (10, 8)
"""How long each step of a flight search takes: it stands in for the airlines' systems."""
TICKETING_SECONDS = 15
"""How long issuing the ticket takes, once the fare is paid."""


@dataclass
class AppContext:
    services: Travel
    session: SessionState = persisted(default_factory=SessionState)


flights = Agent(
    context_type=AppContext,
    instructions=(
        "You are Getaway's flight desk. What you say reaches the traveler through the front desk. "
        "Answer in English, from your tools, in one or two plain sentences, and never name a "
        "flight or a fare a tool did not list. A new request starts with search_flights, once, "
        "with only what the traveler said, never a guess; it asks for the rest, never you. While "
        "a tool still runs, say what it is doing and call nothing: its result comes on its own. "
        "Offer the cheapest two or three. Once they pick one, payments charges its quote code, "
        "with the flight and its dates; a question payments asks is answered by calling it again "
        "with the traveler's answer, as said. Then book_flight with the payment code it gave. "
        "Only its booked means booked."
    ),
    llm=MODEL,
    # a chain: the front desk delegates here, and this desk delegates the charge to payments
    tools=[RemoteAgent(payments_backend_agent.text).as_tool()],
)


@flights.instructions
def today(ctx: RunContext[AppContext]) -> str:
    return f"Today is {ctx.context.services.today():%A, %B %d, %Y}; dates are in the future."


@flights.tool(on_duplicate="reject", duplicate_scope="name_and_args")
async def search_flights(
    ctx: RunContext[AppContext],
    destination: str,
    origin: str | None = None,
    leave: datetime.date | None = None,
    back: datetime.date | None = None,
    travelers: int | None = None,
) -> str | InputRequired:
    """Round-trip flights, one per line, as `<id> - <airline>, out <when>, back <when>, <fare>,
    <quote code>`. It takes a while, and it asks for what the traveler has not said.

    Args:
        destination: the city they fly to
        origin: the city they fly from; left out when they named none
        leave: the day they fly out, YYYY-MM-DD
        back: the day they fly back, YYYY-MM-DD
        travelers: how many fly; left out when they did not say
    """
    if not origin:
        return InputRequired("Which city are you flying from?")
    if leave is not None and leave < ctx.context.services.today():
        raise ToolError("that day is past; check the year")
    if leave is None or back is None:
        return InputRequired("Which days do you fly out and back?")
    if back < leave:
        raise ToolError("the day back is before the day out; check the dates")
    if not travelers:
        return InputRequired("How many travelers?")
    await ctx.update(f"Searching {', '.join(AIRLINES)} from {origin} to {destination}.")
    await asyncio.sleep(SEARCH_SECONDS[0])
    found = ctx.context.services.search_flights(origin, destination, leave, back)
    await ctx.update(f"Comparing {len(found)} fares.")
    await asyncio.sleep(SEARCH_SECONDS[1])
    return "\n".join(
        f"{f.id} - {f.airline}, out {spoken(f.out)}, back {spoken(f.back)}, "
        f"${f.fare} a traveler, ${f.fare * travelers:,} for {travelers}, "
        f"quote {ctx.context.services.quote(f.fare * travelers)}"
        for f in found
    )


@flights.tool(on_duplicate="reject", duplicate_scope="name_and_args")
async def book_flight(
    ctx: RunContext[AppContext],
    flight_id: str,
    origin: str,
    destination: str,
    leave: datetime.date,
    back: datetime.date,
    travelers: int,
    payment_code: str,
) -> str:
    """Book a flight once payments charged its total.

    Args:
        flight_id: the flight's id, as search_flights wrote it
        origin: the city they fly from
        destination: the city they fly to
        leave: the day they fly out, YYYY-MM-DD
        back: the day they fly back, YYYY-MM-DD
        travelers: how many fly
        payment_code: the code payments gave for the charge
    """
    found = ctx.context.services.search_flights(origin, destination, leave, back)
    flight = next((f for f in found if f.id == flight_id.strip().upper()), None)
    if flight is None:
        raise ToolError("no such flight on those dates; search again")
    try:
        ctx.context.services.redeem(payment_code, flight.fare * travelers)
    except PaymentMissing:
        raise ToolError("no charge with that code covers this flight; charge it first") from None
    await ctx.update(f"Issuing the ticket with {flight.airline}.")
    await asyncio.sleep(TICKETING_SECONDS)
    return (
        f"booked {flight.airline} {flight.id} for {travelers}, out {spoken(flight.out)}, "
        f"back {spoken(flight.back)}"
    )


desk = AgentHandler()


@desk.a2a_session(
    partition_key="flights",
    endpoint="flights",
    description="Getaway's flight desk: round-trip fares, and booking one.",
    inbox="live",
)
async def text(ctx: A2ASessionContext) -> RunResult[str]:
    app = AppContext(services=travel)
    await ctx.store.load_context(app)
    async with inference.LLM(MODEL) as routing:
        result = await TextSession(
            agent=flights, delegation=DelegationOptions(routing_model=routing)
        ).run(ctx.message, context=ctx.store.bind(app))
    await ctx.store.save_context(app)
    return result
