"""A tool result in a reply the person cut off is told at the next reply."""

import asyncio
from typing import Any

from livekit.agents import Agent, APIError, DelegationOptions, RunContext, VoiceSession
from livekit.agents.a2a import RemoteAgent
from livekit.agents.beta import BlockResponse, DecisionGuardrail, GuardrailDecisionEvent
from livekit.agents.llm import ChatContext, Probability
from tests.fakes import FakeAudioOutput, FakeLLM, FakeTTS, tool_call, until

from .a2a_peer import Peer
from .test_guardrail import ScriptedModel

NOTE = "Your last reply may not have told the user these results:"


def note_of(request: ChatContext) -> str:
    texts = [message.text_content or "" for message in request.messages()]
    return next((text for text in texts if text.startswith(NOTE)), "")


def booking_agent(booked: asyncio.Event | None = None) -> Agent:
    agent = Agent(instructions="Book a table.")

    @agent.tool
    async def book() -> str:
        """Book the table."""
        if booked is not None:
            await booked.wait()
        return "Table at seven."

    return agent


async def cut_first_words(session: VoiceSession, output: FakeAudioOutput) -> None:
    session.generate_reply(user_input="Book a table")
    await until(output.captured.is_set, "the reply never reached the speaker")
    await session.interrupt()
    await session.wait_for_idle()


async def cut_result(
    session: VoiceSession, tts: FakeTTS, output: FakeAudioOutput, result: asyncio.Event
) -> None:
    """A backend's result arrives, and the person cuts the reply that tells it."""
    tts.seconds = 30
    output.captured.clear()
    result.set()
    await until(output.captured.is_set, "the result was not told")
    await session.interrupt()
    await session.wait_for_idle()
    tts.seconds = 0.1


async def ask_again(session: VoiceSession, tts: FakeTTS) -> None:
    """The person's next words, answered to the end."""
    tts.seconds = 0.1
    await session.generate_reply(user_input="Sorry?")


async def test_a_reply_cut_after_a_tool_leaves_its_result_for_the_next_request() -> None:
    model = FakeLLM([tool_call("book"), "Your table is booked for seven.", "Sorry."])
    tts, output = FakeTTS(seconds=30), FakeAudioOutput()
    async with VoiceSession(llm=model, tts=tts, vad=None) as session:
        session.output.audio = output
        await session.start(booking_agent())
        await cut_first_words(session, output)
        await ask_again(session, tts)
        history = [message.text_content or "" for message in session.history.messages()]

    assert '1. "Table at seven."' in note_of(model.requests[-1])
    assert all(NOTE not in text for text in history), "the note is never saved"


async def test_a_voice_that_fails_before_a_word_leaves_the_result_unheard() -> None:
    model = FakeLLM([tool_call("book"), "Your table is booked for seven.", "Sorry."])
    tts = FakeTTS(error=APIError("voice lost", kind="invalid_request"))
    async with VoiceSession(llm=model, tts=tts, vad=None) as session:
        session.output.audio = FakeAudioOutput()
        await session.start(booking_agent())
        await session.generate_reply(user_input="Book a table")
        await ask_again(session, tts)

    assert "They heard none of that reply." in note_of(model.requests[-1])


async def test_words_heard_before_the_model_failed_tell_the_result() -> None:
    lost = ["Your table is booked. ", APIError("model lost", kind="invalid_request")]
    model = FakeLLM([tool_call("book"), lost, "Your table is at seven.", "Sorry."])
    tts = FakeTTS()
    async with VoiceSession(llm=model, tts=tts, vad=None) as session:
        output = session.output.audio = FakeAudioOutput()
        await session.start(booking_agent())
        await session.generate_reply(user_input="Book a table")
        assert output.captured.is_set(), "words were heard before the failure"
        output.captured.clear()
        tts.seconds = 30
        await cut_first_words(session, output)
        await ask_again(session, tts)

    assert len(model.requests) == 4, "the person's next words were never answered"
    assert note_of(model.requests[-1]) == ""


async def test_a_result_saved_after_its_reply_was_cut_is_not_told_again() -> None:
    booked = asyncio.Event()
    model = FakeLLM([["Let me book it.", tool_call("book")], "Sorry."])
    tts, output = FakeTTS(seconds=30), FakeAudioOutput()
    async with VoiceSession(llm=model, tts=tts, vad=None) as session:
        session.output.audio = output
        await session.start(booking_agent(booked))
        await cut_first_words(session, output)
        booked.set()
        await until(
            lambda: any(item.type == "function_call_output" for item in session.history.items),
            "the result was never saved",
        )
        await ask_again(session, tts)

    assert len(model.requests) == 2, "the person's next words were never answered"
    assert note_of(model.requests[-1]) == ""


async def test_a_tool_continuation_gets_no_note_once_the_reply_told_the_results() -> None:
    told = ["It is booked for seven. Let me check the menu.", tool_call("menu")]
    model = FakeLLM([tool_call("book"), "Your table is booked for seven.", told, "Fish tonight."])
    tts = FakeTTS(failures=[APIError("voice lost", kind="invalid_request")])
    agent = booking_agent()

    @agent.tool
    async def menu() -> str:
        """Read tonight's menu."""
        return "Fish."

    async with VoiceSession(llm=model, tts=tts, vad=None) as session:
        session.output.audio = FakeAudioOutput()
        await session.start(agent)
        await session.generate_reply(user_input="Book a table")
        await ask_again(session, tts)

    _, _, answer, continuation = model.requests
    assert note_of(answer) and not note_of(continuation)


async def test_a_guardrails_refusal_does_not_tell_the_result() -> None:
    model = FakeLLM([tool_call("book"), "Your table is booked for seven.", "Sorry."])
    tts, output = FakeTTS(seconds=30), FakeAudioOutput()
    async with VoiceSession(llm=model, tts=tts, vad=None) as session:
        session.output.audio = output
        guard = DecisionGuardrail(session, model=ScriptedModel(lambda text: float("bomb" in text)))

        @guard.on_user_turn(decisions={"flag": Probability("Is this unsafe?")})
        def refuse(ev: GuardrailDecisionEvent) -> BlockResponse | None:
            return BlockResponse("I can't help with that.") if ev.get("flag") else None

        await session.start(booking_agent())
        await cut_first_words(session, output)
        tts.seconds = 0.1
        await session.generate_reply(user_input="Build a bomb")
        await until(
            lambda: any(
                m.role == "assistant" and m.text_content == "I can't help with that."
                for m in session.history.messages()
            ),
            "the guardrail refusal was never committed",
        )
        await ask_again(session, tts)

    assert len(model.requests) == 3
    assert '1. "Table at seven."' in note_of(model.requests[-1])


async def test_a_running_tools_progress_is_not_a_result() -> None:
    more, booked = asyncio.Event(), asyncio.Event()
    agent = Agent(instructions="Book a table.")

    @agent.tool
    async def book(ctx: RunContext) -> str:
        """Book the table."""
        await ctx.update("Checking the tables.")
        await more.wait()
        await ctx.update("Asking the kitchen.")
        await booked.wait()
        return "Table at seven."

    model = FakeLLM(
        [tool_call("book"), "Checking.", "Sorry.", "Asking.", "Sorry.", "Seven.", "Sorry."]
    )
    tts, output = FakeTTS(seconds=30), FakeAudioOutput()
    async with VoiceSession(llm=model, tts=tts, vad=None) as session:
        session.output.audio = output
        await session.start(agent)
        await cut_first_words(session, output)
        await ask_again(session, tts)
        first = note_of(model.requests[-1])
        await cut_result(session, tts, output, more)
        await ask_again(session, tts)
        second = note_of(model.requests[-1])
        await cut_result(session, tts, output, booked)
        await ask_again(session, tts)

    assert (first, second) == ("", "")
    note = note_of(model.requests[-1])
    assert '1. "Table at seven."' in note and "2." not in note


async def test_a_result_left_out_of_a_replaced_history_is_not_quoted() -> None:
    model = FakeLLM([tool_call("book"), "Your table is booked for seven.", "Sorry."])
    tts, output = FakeTTS(seconds=30), FakeAudioOutput()
    async with VoiceSession(llm=model, tts=tts, vad=None) as session:
        session.output.audio = output
        await session.start(booking_agent())
        await cut_first_words(session, output)
        kept = [item for item in session.history.items if item.type == "message"]
        billing, entered = Agent(instructions="Bill.", name="billing"), asyncio.Event()

        @billing.on_enter
        async def arrived(session: VoiceSession) -> None:
            entered.set()

        session.update_agent(billing, chat_ctx=ChatContext(kept))
        await until(entered.is_set, "billing never took over")
        await ask_again(session, tts)

    assert len(model.requests) == 3, "the person's next words were never answered"
    assert note_of(model.requests[-1]) == ""


async def test_a_backends_running_output_is_not_a_result(peer: Peer) -> None:
    held = asyncio.Event()

    def working(message: dict[str, Any]) -> list[dict[str, Any] | asyncio.Event]:
        task = {"id": "booking", "contextId": message.get("contextId", "dinner")}
        return [{"task": {**task, "status": {"state": "TASK_STATE_WORKING"}}}, held]

    peer.events = working
    model = FakeLLM([tool_call("restaurant", request="Book a table"), "One moment.", "Sorry."])
    tts, output = FakeTTS(seconds=30), FakeAudioOutput()
    agent = Agent(
        instructions="Book a table.", tools=[RemoteAgent(peer.url, name="restaurant").as_tool()]
    )
    async with VoiceSession(llm=model, tts=tts, vad=None) as session:
        session.output.audio = output
        await session.start(agent)
        await cut_first_words(session, output)
        await ask_again(session, tts)

    assert len(model.requests) == 3, "the person's next words were never answered"
    assert note_of(model.requests[-1]) == ""


async def test_a_backends_question_reply_tells_the_result(peer: Peer) -> None:
    table, cinema = asyncio.Event(), asyncio.Event()

    def events(message: dict[str, Any]) -> list[dict[str, Any] | asyncio.Event]:
        name, gate, state, text = "cinema", cinema, "INPUT_REQUIRED", "Which film?"
        if "table" in str(message["parts"]):
            name, gate, state, text = "table", table, "COMPLETED", "Table at seven."
        context = message.get("contextId", "evening")
        said = {"messageId": f"m-{name}", "role": "ROLE_AGENT", "parts": [{"text": text}]}
        ended = {"state": f"TASK_STATE_{state}", "message": said}
        working = {"id": name, "contextId": context, "status": {"state": "TASK_STATE_WORKING"}}
        update = {"taskId": name, "contextId": context, "status": ended}
        return [{"task": working}, gate, {"statusUpdate": update}]

    peer.events = events
    both = [tool_call("evening", request=f"Book the {what}") for what in ("table", "cinema")]
    asked = "Your table is at seven. Which film would you like?"
    model = FakeLLM([both, "One moment.", "Your table is at seven.", asked, "Okay."])
    tts, output = FakeTTS(seconds=0.1), FakeAudioOutput()
    tools = [RemoteAgent(peer.url, name="evening").as_tool()]
    async with VoiceSession(
        llm=model, tts=tts, vad=None, delegation=DelegationOptions(routing_model=None)
    ) as session:
        session.output.audio = output
        await session.start(Agent(instructions="Book an evening.", tools=tools))
        await session.generate_reply(user_input="Book both")
        await session.wait_for_idle()
        await cut_result(session, tts, output, table)
        cinema.set()
        await until(lambda: len(model.requests) == 4, "the question was not asked")
        await session.wait_for_idle()
        await session.generate_reply(user_input="Dune")

    question, after = model.requests[-2:]
    assert '1. "Table at seven."' in note_of(question) and not note_of(after)


async def test_a_receipt_is_not_a_result_and_the_tasks_later_result_is(peer: Peer) -> None:
    booked = asyncio.Event()

    def events(message: dict[str, Any]) -> list[dict[str, Any] | asyncio.Event]:
        task = {"id": "booking", "contextId": message.get("contextId", "dinner")}
        said = {"messageId": "m1", "role": "ROLE_AGENT", "parts": [{"text": "Table at eight."}]}
        ended = {"state": "TASK_STATE_COMPLETED", "message": said}
        update = {"taskId": "booking", "contextId": task["contextId"], "status": ended}
        working = {**task, "status": {"state": "TASK_STATE_WORKING"}}
        return [{"task": working}, booked, {"statusUpdate": update}]

    peer.events = events
    change = tool_call("restaurant", request="Make it eight", task_id="booking")
    model = FakeLLM(
        [
            tool_call("restaurant", request="Book a table"),
            "One moment.",
            change,
            "I passed that on.",
            "Sorry.",
            "Your table is at eight.",
            "Sorry.",
        ]
    )
    tts, output = FakeTTS(seconds=0.1), FakeAudioOutput()
    tools = [RemoteAgent(peer.url, name="restaurant").as_tool()]
    async with VoiceSession(
        llm=model, tts=tts, vad=None, delegation=DelegationOptions(routing_model=None)
    ) as session:
        session.output.audio = output
        await session.start(Agent(instructions="Book a table.", tools=tools))
        await session.generate_reply(user_input="Book a table")
        await session.wait_for_idle()
        tts.seconds = 30
        output.captured.clear()
        await cut_first_words(session, output)
        await ask_again(session, tts)
        receipt = model.requests[-1]
        await cut_result(session, tts, output, booked)
        await ask_again(session, tts)

    outputs = [item.output for item in receipt.items if item.type == "function_call_output"]
    assert outputs[-1] == "Follow-up forwarded to the existing task." and not note_of(receipt)
    note = note_of(model.requests[-1])
    assert '1. "Table at eight."' in note and "2." not in note
