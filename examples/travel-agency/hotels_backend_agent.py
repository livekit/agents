from __future__ import annotations

import asyncio
import datetime
from dataclasses import dataclass

import payments_backend_agent
from travel import HOTELS, PaymentMissing, Travel, spoken, travel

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

SEARCH_SECONDS = (8, 6)
"""How long each step of a hotel search takes: it stands in for the hotels' systems."""
RESERVING_SECONDS = 10
"""How long the hotel takes to confirm a room, once it is paid."""
GUESTS_A_ROOM = 2
"""How many guests one room sleeps."""


@dataclass
class AppContext:
    services: Travel
    session: SessionState = persisted(default_factory=SessionState)


hotels = Agent(
    context_type=AppContext,
    instructions=(
        "You are Getaway's hotel desk. What you say reaches the traveler through the front desk. "
        "Answer in English, from your tools, in one or two plain sentences, and never name a "
        "hotel or a price a tool did not list. Every hotel: check-in at 15:00, check-out at 11:00, "
        "breakfast included. A new request starts with search_hotels, once, with only what the "
        "traveler said, never a guess; it asks for the rest, never you. While a tool still runs, "
        "say what it is doing and call nothing: its result comes on its own. Offer the cheapest "
        "two or three. Once they pick one, payments charges its quote code, with the hotel, "
        "nights and guests; a question payments asks is answered by calling it again with the "
        "traveler's answer, as said. Then book_hotel with the payment code it gave. Only its "
        "booked means booked."
    ),
    llm=MODEL,
    # the same payments desk the flight desk charges through
    tools=[RemoteAgent(payments_backend_agent.text).as_tool()],
)


@hotels.instructions
def today(ctx: RunContext[AppContext]) -> str:
    return f"Today is {ctx.context.services.today():%A, %B %d, %Y}; dates are in the future."


@hotels.tool(on_duplicate="reject", duplicate_scope="name_and_args")
async def search_hotels(
    ctx: RunContext[AppContext],
    city: str,
    check_in: datetime.date | None = None,
    nights: int | None = None,
    guests: int | None = None,
) -> str | InputRequired:
    """Hotels with rooms free, one per line, as `<name>, <stars>, <price a room a night>, <total>,
    <quote code>`. It takes a while, and it asks for what the traveler has not said.

    Args:
        city: the city they stay in
        check_in: the first night, YYYY-MM-DD
        nights: how many nights; left out when they did not say
        guests: how many stay; left out when they did not say
    """
    if check_in is None:
        return InputRequired("Which night do you check in?")
    if check_in < ctx.context.services.today():
        raise ToolError("that night is past; check the year")
    if not nights:
        return InputRequired("How many nights?")
    if not guests:
        return InputRequired("How many guests?")
    rooms = -(-guests // GUESTS_A_ROOM)
    await ctx.update(f"Checking {len(HOTELS)} hotels in {city} from {spoken(check_in)}.")
    await asyncio.sleep(SEARCH_SECONDS[0])
    found = ctx.context.services.search_hotels(city, check_in, nights)
    await ctx.update(f"Rooms at {len(found)}; sorting by price.")
    await asyncio.sleep(SEARCH_SECONDS[1])
    return (
        "\n".join(
            f"{h.name}, {h.stars} stars, ${h.nightly} a room a night, "
            f"${h.nightly * nights * rooms:,} for {nights} nights, {rooms} room(s), "
            f"quote {ctx.context.services.quote(h.nightly * nights * rooms)}"
            for h in found
        )
        or "no hotel is free every night"
    )


@hotels.tool(on_duplicate="reject", duplicate_scope="name_and_args")
async def book_hotel(
    ctx: RunContext[AppContext],
    hotel: str,
    city: str,
    check_in: datetime.date,
    nights: int,
    guests: int,
    payment_code: str,
) -> str:
    """Book a hotel once payments charged its total.

    Args:
        hotel: the hotel's name, as search_hotels wrote it
        city: the city it is in
        check_in: the first night, YYYY-MM-DD
        nights: how many nights
        guests: how many stay
        payment_code: the code payments gave for the charge
    """
    if check_in < ctx.context.services.today():
        raise ToolError("that night is past; check the year")
    found = next(
        (
            h
            for h in ctx.context.services.search_hotels(city, check_in, nights)
            if h.name.lower() == hotel.lower()
        ),
        None,
    )
    if found is None:
        raise ToolError("no room there for those nights; search again")
    rooms = -(-guests // GUESTS_A_ROOM)
    try:
        ctx.context.services.redeem(payment_code, found.nightly * nights * rooms)
    except PaymentMissing:
        raise ToolError("no charge with that code covers this stay; charge it first") from None
    await ctx.update(f"Reserving the room at {found.name}.")
    await asyncio.sleep(RESERVING_SECONDS)
    return f"booked {found.name}, {rooms} room(s), {nights} nights from {spoken(check_in)}"


desk = AgentHandler()


@desk.a2a_session(
    partition_key="hotels",
    endpoint="hotels",
    description="Getaway's hotel desk: rooms and prices in any city, and booking one.",
    inbox="live",
)
async def text(ctx: A2ASessionContext) -> RunResult[str]:
    app = AppContext(services=travel)
    await ctx.store.load_context(app)
    async with inference.LLM(MODEL) as routing:
        result = await TextSession(
            agent=hotels, delegation=DelegationOptions(routing_model=routing)
        ).run(ctx.message, context=ctx.store.bind(app))
    await ctx.store.save_context(app)
    return result
