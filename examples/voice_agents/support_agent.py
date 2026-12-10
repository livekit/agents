"""A customer-support agent whose tools carry the business rules.

Three patterns make a tool-using voice agent more reliable without a bigger model:

1. Put the deciding fact in the tool result. The tool works out what the model would
   otherwise have to infer (which order the caller means, how many days ago it was delivered)
   and states it in plain words next to the data.
2. Check the policy inside the tool. The tool refuses a change the policy forbids before it
   calls the backend, and raises a ToolError whose message tells the model what to say instead.
3. Let the tool say what it is doing. The tool speaks a short line while it works, and its
   description tells the model to call it before saying anything about the result, so the
   agent never describes a result it does not have.
"""

import logging
from dataclasses import dataclass
from datetime import date, timedelta

from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    ToolError,
    cli,
    inference,
)
from livekit.agents.llm import function_tool

logger = logging.getLogger("support-agent")

load_dotenv()

RETURN_WINDOW_DAYS = 30


@dataclass
class Order:
    order_id: str
    item: str
    amount: float
    card_last4: str
    delivered_on: date
    refunded: bool = False


# A stand-in for your order system: one customer with several orders.
ORDERS = {
    "jane@example.com": [
        Order("W1001", "rain jacket", 120.0, "4521", date.today() - timedelta(days=45)),
        Order("W1002", "running shoes", 89.0, "4521", date.today() - timedelta(days=12)),
        Order("W1003", "running shoes", 89.0, "7788", date.today() - timedelta(days=3)),
    ]
}


def deciding_facts(orders: list[Order]) -> list[str]:
    """The facts with one right answer that the model would otherwise work out itself."""
    facts = []
    for order in orders:
        days = (date.today() - order.delivered_on).days
        window = "inside" if days <= RETURN_WINDOW_DAYS else "past"
        facts.append(
            f"{order.order_id} ({order.item}, paid with the card ending {order.card_last4}) "
            f"was delivered {days} days ago, {window} the {RETURN_WINDOW_DAYS}-day refund window."
        )
    items = [o.item for o in orders]
    for item in {i for i in items if items.count(i) > 1}:
        ids = ", ".join(o.order_id for o in orders if o.item == item)
        facts.append(
            f"There are several {item} orders ({ids}): ask which one the caller means, "
            "by the card or the delivery date."
        )
    return facts


def find_order(context: RunContext, order_id: str) -> Order:
    for order in ORDERS.get(context.userdata.get("email", ""), []):
        if order.order_id == order_id:
            return order
    raise ToolError(f"No order {order_id} for this customer. Ask the caller to check it.")


class SupportAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a support agent for an online store, speaking with a customer over "
                "the phone. Keep replies short and plain, with no markdown or emojis. Look up "
                "the customer's orders before you answer questions about them."
            )
        )

    async def on_enter(self) -> None:
        self.session.generate_reply(instructions="Greet the caller and ask how you can help.")

    @function_tool
    async def get_orders(self, context: RunContext, email: str) -> dict:
        """Look up the customer's orders by the email on their account.

        Args:
            email: The customer's email address.
        """
        orders = ORDERS.get(email.strip().lower())
        if not orders:
            # The message is logged, so it leaves out the email: the model already has the value
            # it sent and can read it back from there.
            raise ToolError(
                "No account matches that email. Read the email back to the caller and ask them to "
                "spell it again."
            )
        context.userdata["email"] = email.strip().lower()
        return {
            "orders": [
                {"order_id": o.order_id, "item": o.item, "amount": o.amount} for o in orders
            ],
            # Pattern 1: the deciding facts, in plain words, next to the data.
            "facts": deciding_facts(orders),
        }

    @function_tool
    async def refund_order(self, context: RunContext, order_id: str) -> str:
        """Refund an order to the card it was paid with.

        Args:
            order_id: The order to refund, such as W1002.
        """
        order = find_order(context, order_id)
        days = (date.today() - order.delivered_on).days

        # Pattern 2: the policy check runs before the backend call.
        if order.refunded:
            raise ToolError(f"NOT DONE: {order_id} was already refunded. Tell the caller.")
        if days > RETURN_WINDOW_DAYS:
            raise ToolError(
                f"NOT DONE: {order_id} was delivered {days} days ago, past the "
                f"{RETURN_WINDOW_DAYS}-day refund window. Tell the caller you can't refund it, "
                "and offer store credit or an exchange instead."
            )

        order.refunded = True
        return (
            f"Refunded ${order.amount:.2f} for {order_id} to the card ending "
            f"{order.card_last4}. It takes 5 to 7 business days to appear."
        )

    @function_tool
    async def track_order(self, context: RunContext, order_id: str) -> str:
        """Find where an order is. Call this before you say anything about the order's
        location or delivery.

        Args:
            order_id: The order to track, such as W1003.
        """
        # Pattern 3: the tool speaks while it works, so the model has nothing to make up.
        context.session.say("One moment, I'm pulling up the tracking.")
        order = find_order(context, order_id)
        return (
            f"{order_id} was delivered to the front door on {order.delivered_on.strftime('%B %d')}."
        )


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session: AgentSession[dict] = AgentSession(
        userdata={},
        stt=inference.STT("deepgram/nova-3", language="en"),
        llm=inference.LLM("google/gemma-4-31b-it"),
        tts=inference.TTS("inworld/inworld-tts-2"),
    )
    await session.start(agent=SupportAgent(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
