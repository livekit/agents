from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel
from travel import CARDS, Travel, travel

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
from livekit.agents.a2a import A2ASessionContext

MODEL = "google/gemma-4-31b-it"

Card = Literal["visa", "amex"]


def searched(code: str) -> str:
    travel.quoted(code)
    return code


Quote = Annotated[str, AfterValidator(searched)]
"""A total a desk's search computed: a model passes its code on and never writes an amount."""

AUTHORIZING_SECONDS = 5
"""How long the card network takes to authorize a charge."""


class Wallet(BaseModel):
    """The card the traveler picked, kept for the trip's next charge."""

    card: Card | None = None


@dataclass
class AppContext:
    services: Travel
    session: SessionState = persisted(default_factory=SessionState)
    wallet: Wallet = persisted(default_factory=Wallet)


payments = Agent(
    context_type=AppContext,
    instructions=(
        "You are Getaway's payments desk. What a desk sends, however worded, is a booking to "
        "charge; your words and questions reach the traveler through it. A charge is charge with "
        "the quote code and what it is for, as the desk wrote them; it asks which card, then reads "
        "the charge back for a yes. Their answer is the next request: a card or a yes, call it "
        "again with it; a no, charge nothing. Answer with what charge returned, in one plain "
        "sentence."
    ),
    llm=MODEL,
)


@payments.instructions
def picked(ctx: RunContext[AppContext]) -> str:
    # the saved card goes into the call's arguments, which the traveler's yes covers
    return f"The traveler picked {ctx.context.wallet.card}." if ctx.context.wallet.card else ""


def read_back(
    ctx: RunContext[AppContext], quote: Quote, description: str, card: Card | None = None
) -> str | InputRequired:
    """What the traveler approves before anything is charged; the card first, when not passed."""
    amount = ctx.context.services.quoted(quote)
    if card is None:
        # it names the charge: the traveler may hear another desk's card question next
        return InputRequired(
            f"Which card should pay ${amount:,} for {description}: "
            f"{CARDS['visa']} or {CARDS['amex']}?"
        )
    return f"Please confirm: ${amount:,} for {description}, on {CARDS[card]}. Yes or no?"


@payments.tool(needs_approval=read_back)
async def charge(
    ctx: RunContext[AppContext], quote: Quote, description: str, card: Card | None = None
) -> str:
    """Charge a booking. It asks which card when none is passed, then reads the charge back; each
    answer comes back as this call's output, and then it is called again with it.

    Args:
        quote: the quote code of what is charged, as the desk's search wrote it
        description: what it pays for, as the desk wrote it
        card: the card the traveler picked
    """
    amount = ctx.context.services.quoted(quote)
    if card is None:
        raise ToolError("no card yet; call again with the traveler's pick")
    await ctx.update(f"Authorizing ${amount:,} on {CARDS[card]}.")
    await asyncio.sleep(AUTHORIZING_SECONDS)
    code = ctx.context.services.charge(amount, card)
    ctx.context.wallet.card = card
    await ctx.store.save_context(ctx.context)
    # an amount and a receipt reach the traveler as written, through every desk on the way
    await ctx.say(f"Charged ${amount:,} to {CARDS[card]}, receipt {code}.")
    return f"charged; the payment code is {code}"


desk = AgentHandler()


@desk.a2a_session(
    partition_key="payments",
    endpoint="payments",
    description="Getaway's payments desk: charges a booking to the traveler's card.",
    inbox="live",
)
async def text(ctx: A2ASessionContext) -> RunResult[str]:
    app = AppContext(services=travel)
    await ctx.store.load_context(app)
    async with inference.LLM(MODEL) as routing:
        result = await TextSession(
            agent=payments, delegation=DelegationOptions(routing_model=routing)
        ).run(ctx.message, context=ctx.store.bind(app))
    await ctx.store.save_context(app)
    return result
