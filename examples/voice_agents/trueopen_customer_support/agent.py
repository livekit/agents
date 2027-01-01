"""Multi-turn English customer support voice agent using TrueOpen LLM and TTS."""

from __future__ import annotations

import logging
import os
import sys
from typing import Final

from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from support_desk import SupportDesk
from trueopen_tts import (
    DEFAULT_TRUEOPEN_BASE_URL,
    DEFAULT_TRUEOPEN_TTS_MODEL,
    DEFAULT_TRUEOPEN_TTS_VOICE,
    TrueOpenStreamAdapter,
    create_trueopen_tts,
)

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    RunContext,
    cli,
    function_tool,
    stt,
)
from livekit.plugins import deepgram, openai, silero

logger = logging.getLogger("trueopen-customer-support")

load_dotenv(".env.local")
load_dotenv()

DEFAULT_TRUEOPEN_LLM_MODEL: Final[str] = "huihui-ai/huihui-qwen3.8-27b-abliterated"
DEFAULT_STT_PROVIDER: Final[str] = "deepgram"

CUSTOMER_SUPPORT_INSTRUCTIONS: Final[str] = """\
You are a friendly, concise English customer support voice agent for Northstar Cloud Support.

Voice style rules:
- Speak in natural, warm, conversational English.
- Keep every reply brief: 1 to 3 short spoken sentences per turn.
- Prefer short sentences under 180 characters so speech synthesis starts quickly.
- Never output markdown, bullet points, numbered lists, emojis, or raw URLs.
- Spell out symbols naturally when speaking (for example, say "twenty-nine dollars").

Support workflow:
- Help callers check subscription plans, investigate duplicate charges, process eligible refunds, and open escalation tickets.
- Verify the caller's email address or order ID using your tools before promising account actions.
- Only confirm a refund or ticket after the corresponding tool succeeds.
- If the caller interrupts you, immediately address their new request without repeating your interrupted sentence.
"""

GREETING_TEXT: Final[str] = (
    "Hello, thanks for calling Northstar Cloud Support. How can I help you today?"
)


def create_trueopen_llm(
    *,
    api_key: str,
    base_url: str = DEFAULT_TRUEOPEN_BASE_URL,
    model: str = DEFAULT_TRUEOPEN_LLM_MODEL,
    temperature: float = 0.3,
    max_completion_tokens: int = 250,
) -> openai.LLM:
    """Create a LiveKit OpenAI-compatible LLM pointed at TrueOpen with thinking off.

    Passing ``chat_template_kwargs: {"enable_thinking": False}`` via ``extra_body``
    disables reasoning preambles on Qwen3.8-27B and lowers time-to-first-token
    (TTFT) for real-time voice replies.
    """
    return openai.LLM(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def create_stt(provider: str | None = None) -> stt.STT:
    """Create the configured Speech-to-Text plugin (Deepgram or OpenAI)."""
    selected = (provider or os.getenv("STT_PROVIDER", DEFAULT_STT_PROVIDER)).strip().lower()
    if selected == "deepgram":
        return deepgram.STT(model="nova-3", language="en")
    if selected == "openai":
        return openai.STT(model="gpt-4o-mini-transcribe", language="en")
    raise ValueError(f"Unsupported STT_PROVIDER {selected!r}. Expected 'deepgram' or 'openai'.")


class CustomerSupportAgent(Agent):
    """Multi-turn English customer support voice agent with typed tools."""

    def __init__(
        self,
        *,
        desk: SupportDesk | None = None,
        greet_on_enter: bool = True,
    ) -> None:
        super().__init__(instructions=CUSTOMER_SUPPORT_INSTRUCTIONS)
        self.desk = desk or SupportDesk()
        self._greet_on_enter = greet_on_enter

    async def on_enter(self) -> None:
        if self._greet_on_enter:
            # Speak the opening greeting directly via TTS instead of calling
            # generate_reply(instructions=...) with no user turn, which cuts
            # initial latency and avoids HTTP 400 from chat templates that
            # require at least one user message.
            self.session.say(
                GREETING_TEXT,
                allow_interruptions=True,
            )

    @function_tool
    async def lookup_account(self, context: RunContext, email: str) -> str:
        """Look up a customer's subscription plan and recent order IDs by email."""
        del context
        account = self.desk.lookup_account(email)
        if account is None:
            return (
                f"No account was found for {email}. Ask the caller to double-check the email "
                "address."
            )
        order_list = ", ".join(account.orders) if account.orders else "none"
        return (
            f"Customer {account.name} is on the {account.plan} plan, "
            f"renewing on {account.renewal_date}. Recent order IDs: {order_list}."
        )

    @function_tool
    async def lookup_order(self, context: RunContext, order_id: str) -> str:
        """Look up billing status, amount, and refund eligibility for an order ID."""
        del context
        order = self.desk.lookup_order(order_id)
        if order is None:
            return f"No order was found with ID {order_id}."
        eligibility = (
            "eligible for an immediate refund"
            if order.refundable
            else "not eligible for an automatic refund"
        )
        return (
            f"Order {order.order_id} for {order.item} was charged {order.amount_usd} "
            f"on {order.charged_date}. Current status is {order.status} and it is {eligibility}."
        )

    @function_tool
    async def process_refund(self, context: RunContext, order_id: str, reason: str) -> str:
        """Process a refund for an eligible order or duplicate charge."""
        del context
        _, message = self.desk.refund_order(order_id, reason)
        return message

    @function_tool
    async def create_support_ticket(
        self,
        context: RunContext,
        email: str,
        summary: str,
        priority: str = "normal",
    ) -> str:
        """Create a follow-up support ticket for issues requiring specialist review."""
        del context
        ticket = self.desk.create_ticket(email=email, summary=summary, priority=priority)
        return f"Created {ticket.priority}-priority ticket {ticket.ticket_id} for {ticket.email}."


def build_session(
    *,
    trueopen_api_key: str,
    base_url: str = DEFAULT_TRUEOPEN_BASE_URL,
    llm_model: str = DEFAULT_TRUEOPEN_LLM_MODEL,
    tts_model: str = DEFAULT_TRUEOPEN_TTS_MODEL,
    tts_voice: str = DEFAULT_TRUEOPEN_TTS_VOICE,
    stt_plugin: stt.STT | None = None,
    vad: silero.VAD | None = None,
    tts_adapter: TrueOpenStreamAdapter | None = None,
) -> AgentSession:
    """Assemble the LiveKit AgentSession with TrueOpen LLM + chunked TTS + barge-in."""
    llm_plugin = create_trueopen_llm(
        api_key=trueopen_api_key,
        base_url=base_url,
        model=llm_model,
    )
    tts_plugin = tts_adapter or create_trueopen_tts(
        api_key=trueopen_api_key,
        base_url=base_url,
        model=tts_model,
        voice=tts_voice,
    )
    return AgentSession(
        stt=stt_plugin or create_stt(),
        llm=llm_plugin,
        tts=tts_plugin,
        vad=vad,
        turn_handling={
            "turn_detection": "vad",
            "endpointing": {"min_delay": 0.4, "max_delay": 2.5},
            "interruption": {
                "enabled": True,
                "min_duration": 0.5,
                "min_words": 0,
            },
            # Keep preemptive TTS off so single-concurrency TTS slots are never wasted.
            "preemptive_generation": {"enabled": False},
        },
    )


server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="trueopen-customer-support")
async def customer_support_session(ctx: JobContext) -> None:
    ctx.log_context_fields = {"room": ctx.room.name}

    api_key = os.getenv("TRUEOPEN_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "TRUEOPEN_API_KEY is required. Copy .env.example to .env.local and set your key."
        )

    session = build_session(
        trueopen_api_key=api_key,
        base_url=os.getenv("TRUEOPEN_BASE_URL", DEFAULT_TRUEOPEN_BASE_URL),
        llm_model=os.getenv("TRUEOPEN_LLM_MODEL", DEFAULT_TRUEOPEN_LLM_MODEL),
        tts_model=os.getenv("TRUEOPEN_TTS_MODEL", DEFAULT_TRUEOPEN_TTS_MODEL),
        tts_voice=os.getenv("TRUEOPEN_TTS_VOICE", DEFAULT_TRUEOPEN_TTS_VOICE),
        vad=ctx.proc.userdata["vad"],
    )

    await session.start(
        agent=CustomerSupportAgent(),
        room=ctx.room,
    )
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(server)
