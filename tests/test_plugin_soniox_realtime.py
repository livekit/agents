"""Soniox Omnio realtime model, driven through AgentSession against a scripted Omnio server."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from livekit.agents import Agent, AgentSession, function_tool, llm
from livekit.plugins.soniox import realtime

from .fake_io import FakeAudioOutput

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

CHUNK_S = 0.5


class _FakeOmnio:
    """The Omnio end of the WebSocket: records what the session sends and plays a script."""

    close_code = 1000

    def __init__(self, interaction_id: str = "ix-1") -> None:
        self.interaction_id = interaction_id
        self.sent: list[dict[str, Any]] = []
        self.closed = False
        self._incoming: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    async def send_str(self, data: str) -> None:
        msg = json.loads(data)
        self.sent.append(msg)
        if msg["type"] == "create":
            self.push({"type": "interaction_ready", "interaction_id": self.interaction_id})
        elif msg["type"] == "stop":
            self.push({"type": "interaction_ended", "reason": "client_stop"})

    async def send_bytes(self, data: bytes) -> None:
        pass

    async def close(self) -> None:
        self.closed = True
        self._incoming.put_nowait(None)

    def __aiter__(self) -> _FakeOmnio:
        return self

    async def __anext__(self) -> SimpleNamespace:
        msg = await self._incoming.get()
        if msg is None:
            raise StopAsyncIteration
        return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(msg))

    def push(self, msg: dict[str, Any]) -> None:
        self._incoming.put_nowait(msg)

    def of(self, type: str) -> list[dict[str, Any]]:
        return [m for m in self.sent if m["type"] == type]

    def speak(self, index: int, text: str, secs: float, *, end: bool = True) -> None:
        """Send an output's messages without waiting for them to play."""
        self.push({"type": "agent_output_start", "output_index": index})
        chunks = int(secs / CHUNK_S)
        words = text.split(" ")
        per_chunk = -(-len(words) // chunks)
        for i in range(chunks):
            piece = " ".join(words[i * per_chunk : (i + 1) * per_chunk])
            piece = piece + " " if i < chunks - 1 and piece else piece
            msg: dict[str, Any] = {
                "type": "agent_output_audio",
                "output_index": index,
                "audio": base64.b64encode(b"\x00\x00" * int(24000 * CHUNK_S)).decode(),
            }
            if piece:
                msg["timestamps"] = {
                    "characters": list(piece),
                    "character_start_times_seconds": [i * CHUNK_S] * len(piece),
                    "character_end_times_seconds": [(i + 1) * CHUNK_S] * len(piece),
                }
            self.push(msg)
        if end:
            self.push({"type": "agent_output_end", "output_index": index})

    def dones(self, index: int) -> list[dict[str, Any]]:
        return [m for m in self.of("position") if m["output_index"] == index and m["done"]]


class _Output(FakeAudioOutput):
    def __init__(self) -> None:
        super().__init__()
        self.clears = 0

    def clear_buffer(self) -> None:
        self.clears += 1
        super().clear_buffer()


class _PacedOutput(_Output):
    """Takes audio at the rate it plays, 0.2 s ahead, as a room's audio source does."""

    async def capture_frame(self, frame: Any) -> None:
        await super().capture_frame(frame)
        ahead = self._pushed_duration - self._played_duration() - 0.2
        if ahead > 0:
            await asyncio.sleep(ahead)


@asynccontextmanager
async def _omnio_session(
    agent: Agent | None = None, *, paced: bool = False, **model_kwargs: Any
) -> AsyncIterator[tuple[AgentSession, Agent, _FakeOmnio, _Output]]:
    ws = _FakeOmnio()
    http = MagicMock()
    http.ws_connect = AsyncMock(return_value=ws)
    model = realtime.RealtimeModel(api_key="key", http_session=http, **model_kwargs)
    agent = agent or Agent(instructions="Be helpful.")
    async with AgentSession(llm=model) as session:
        out = _PacedOutput() if paced else _Output()
        session.output.audio = out
        await session.start(agent)
        yield session, agent, ws, out


def _messages(agent: Agent) -> list[tuple[str, str, bool]]:
    return [
        (m.role, m.text_content or "", m.interrupted)
        for m in agent.chat_ctx.items
        if isinstance(m, llm.ChatMessage) and m.role in ("user", "assistant")
    ]


async def test_create_carries_the_agent_and_the_conversation() -> None:
    @function_tool
    async def get_weather(city: str) -> str:
        """Get the weather in a city."""
        return "sunny"

    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="hi")
    chat_ctx.add_message(role="assistant", content="hello")
    agent = Agent(instructions="Be helpful.", tools=[get_weather], chat_ctx=chat_ctx)
    async with _omnio_session(agent, voice="Maya", timezone="Europe/Ljubljana") as (_, _, ws, _):
        create = ws.of("create")[0]

    assert create["instructions"] == "Be helpful."
    assert create["voice"] == "Maya"
    assert create["timezone"] == "Europe/Ljubljana"
    assert create["input_sample_rate"] == create["output_sample_rate"] == 24000
    assert create["return_timestamps"] is True
    assert create["history"] == [
        {"type": "user_input", "text": "hi"},
        {"type": "agent_output", "text": "hello"},
    ]
    assert [t["name"] for t in create["tools"]] == ["get_weather"]
    assert set(create["tools"][0]) == {"type", "name", "description", "parameters"}
    assert ws.of("stop") and ws.closed


@pytest.mark.parametrize("described", [{}, {"description": None}])
async def test_a_tool_without_a_description_gets_an_empty_one(described: dict[str, Any]) -> None:
    async def ping(raw_arguments: dict[str, object]) -> str:
        return "pong"

    schema: Any = {"name": "ping", "parameters": {"type": "object", "properties": {}}, **described}
    agent = Agent(instructions="x", tools=[function_tool(ping, raw_schema=schema)])
    async with _omnio_session(agent) as (_, _, ws, _):
        assert ws.of("create")[0]["tools"][0]["description"] == ""


async def test_connecting_reports_the_connection_time() -> None:
    ws = _FakeOmnio()

    async def connect(*_: Any, **__: Any) -> _FakeOmnio:
        await asyncio.sleep(0.2)
        return ws

    model = realtime.RealtimeModel(api_key="key", http_session=MagicMock(ws_connect=connect))
    session = model.session()
    metrics: list[Any] = []
    session.on("metrics_collected", metrics.append)
    await session._update_session(instructions="x")
    await session.aclose()
    assert [m.acquire_time for m in metrics] == [pytest.approx(0.2, abs=0.05)]


async def test_an_output_played_to_its_end_gets_one_done_after_the_playout_delay() -> None:
    async with _omnio_session() as (_, agent, ws, _):
        ws.speak(0, "hello there my friend", 2.0)
        await asyncio.sleep(2.2)
        assert ws.dones(0) == []
        await asyncio.sleep(0.5)
        progress = [m["played_s"] for m in ws.of("position") if not m["done"]]

    assert ws.dones(0) == [{"type": "position", "output_index": 0, "played_s": 2.0, "done": True}]
    assert progress and progress == sorted(progress) and progress[-1] < 2.0
    assert _messages(agent) == [("assistant", "hello there my friend", False)]


async def test_omnio_cancelling_a_playing_output_stops_the_speech() -> None:
    async with _omnio_session() as (session, agent, ws, out):
        ws.speak(0, "one two three four five six seven eight", 4.0)
        await asyncio.sleep(1.0)
        ws.push({"type": "agent_output_cancel", "output_index": 0, "cause": "user"})
        await asyncio.sleep(0.2)
        assert out.clears == 1
        assert ws.dones(0)[0]["played_s"] == pytest.approx(0.7, abs=0.05)
        assert session.user_state == "speaking"

        ws.push({"type": "user_input", "text": "wait a moment"})
        await asyncio.sleep(0.2)
        assert session.user_state == "listening"

    assert len(ws.dones(0)) == 1
    assert ws.of("stop_agent_output") == []
    messages = _messages(agent)
    assert messages[0][0] == "assistant" and messages[0][2] is True
    assert messages[1] == ("user", "wait a moment", False)


async def test_a_queued_output_cancelled_before_it_plays_says_nothing() -> None:
    async with _omnio_session() as (_, agent, ws, _):
        ws.speak(0, "first answer", 1.0)
        ws.speak(1, "second answer", 1.0)
        await asyncio.sleep(0.3)
        ws.push({"type": "agent_output_cancel", "output_index": 1, "cause": "agent"})
        await asyncio.sleep(2.0)

    assert ws.dones(1) == [{"type": "position", "output_index": 1, "played_s": 0.0, "done": True}]
    assert ws.dones(0)[0]["played_s"] == 1.0
    assert _messages(agent) == [("assistant", "first answer", False)]


async def test_the_app_interrupting_stops_omnio_and_reports_once() -> None:
    async with _omnio_session() as (session, _, ws, _):
        ws.speak(0, "a long story about many things", 4.0)
        await asyncio.sleep(1.0)
        session.interrupt()
        await asyncio.sleep(0.1)
        ws.push({"type": "agent_output_cancel", "output_index": 0, "cause": "app"})
        await asyncio.sleep(0.5)

    assert len(ws.of("stop_agent_output")) == 1
    assert len(ws.dones(0)) == 1
    assert ws.dones(0)[0]["played_s"] == pytest.approx(0.7, abs=0.05)


async def test_what_omnio_hears_becomes_the_user_turn() -> None:
    transcripts: list[tuple[str, bool]] = []
    async with _omnio_session() as (session, agent, ws, _):
        session.on(
            "user_input_transcribed", lambda ev: transcripts.append((ev.transcript, ev.is_final))
        )
        ws.push({"type": "user_hearing", "final": "what is", "nonfinal": " the"})
        ws.push({"type": "user_input", "text": "what is the time"})
        ws.push({"type": "user_input", "text": "typed words", "typed": True})
        await asyncio.sleep(0.1)

    assert transcripts == [("what is the", False), ("what is the time", True)]
    assert _messages(agent) == [("user", "what is the time", False)]


@pytest.mark.parametrize("during_output", [True, False])
async def test_a_tool_call_runs_and_its_result_goes_back(during_output: bool) -> None:
    @function_tool
    async def get_weather() -> str:
        """Get the weather."""
        return "sunny"

    agent = Agent(instructions="Be helpful.", tools=[get_weather])
    async with _omnio_session(agent) as (_, _, ws, _):
        if during_output:
            ws.speak(0, "let me check", 1.0, end=False)
        ws.push({"type": "tool_call", "call_id": "c1", "name": "get_weather", "arguments": "{}"})
        if during_output:
            ws.push({"type": "agent_output_end", "output_index": 0})
        await asyncio.sleep(2.0)

    assert ws.of("tool_result") == [{"type": "tool_result", "call_id": "c1", "result": "sunny"}]


async def test_generate_reply_sends_its_instructions_and_plays_the_next_output() -> None:
    async with _omnio_session() as (session, agent, ws, _):
        handle = session.generate_reply(instructions="Greet the user.")
        await asyncio.sleep(0.1)
        assert ws.of("event") == [
            {"type": "event", "content": "Greet the user.", "source": "system"}
        ]
        ws.speak(0, "hi there", 1.0)
        await asyncio.wait_for(handle.wait_for_playout(), timeout=5)

    assert _messages(agent) == [("assistant", "hi there", False)]


async def test_typed_user_text_goes_to_omnio_as_user_text() -> None:
    async with _omnio_session() as (session, _, ws, _):
        handle = session.generate_reply(user_input="hello Omnio")
        await asyncio.sleep(0.1)
        ws.speak(0, "hello", 0.5)
        await asyncio.wait_for(handle.wait_for_playout(), timeout=5)

    assert ws.of("user_text") == [{"type": "user_text", "text": "hello Omnio"}]
    assert ws.of("event") == []


async def test_the_framework_stopping_a_speech_reports_where_playback_stopped() -> None:
    handles: list[Any] = []
    async with _omnio_session(paced=True) as (session, _, ws, _):
        session.on("speech_created", lambda ev: handles.append(ev.speech_handle))
        ws.speak(0, "a long story about many things and more", 4.0)
        await asyncio.sleep(1.0)
        handles[0].interrupt()
        await asyncio.sleep(1.0)
        assert len(ws.of("stop_agent_output")) == 1
        assert len(ws.dones(0)) == 1
        assert ws.dones(0)[0]["played_s"] == pytest.approx(0.7, abs=0.1)


async def test_a_gap_in_omnio_audio_does_not_count_as_played() -> None:
    # the fake audio output counts the gap as played, so only the plugin's side is checked
    async with _omnio_session() as (session, _, ws, _):
        ws.speak(0, "hello", 0.5, end=False)
        await asyncio.sleep(2.0)
        ws.speak(0, "there my friend", 2.0)
        await asyncio.sleep(0.9)
        assert ws.dones(0) == []
        ws.push({"type": "agent_output_cancel", "output_index": 0, "cause": "user"})
        await asyncio.sleep(0.1)
        assert session.user_state == "speaking"

    # 0.5 s before the gap and 0.9 s after it, less the playout delay
    assert ws.dones(0)[0]["played_s"] == pytest.approx(1.1, abs=0.05)


@pytest.mark.parametrize("cause", ["user", "agent"])
async def test_omnio_cancelling_with_an_output_queued_sends_no_stop(cause: str) -> None:
    async with _omnio_session() as (session, _, ws, _):
        ws.speak(0, "first answer here", 4.0)
        ws.speak(1, "second answer here", 1.0)
        await asyncio.sleep(1.0)
        ws.push({"type": "agent_output_cancel", "output_index": 0, "cause": cause})
        await asyncio.sleep(0.2)
        assert ws.of("stop_agent_output") == []
        assert session.user_state == ("speaking" if cause == "user" else "listening")


async def test_a_tool_called_after_its_output_ended_runs_at_once() -> None:
    ran_at: list[float] = []

    @function_tool
    async def book() -> None:
        """Book it."""
        ran_at.append(time.perf_counter())

    async with _omnio_session(Agent(instructions="x", tools=[book])) as (_, _, ws, _):
        t0 = time.perf_counter()
        ws.speak(0, "let me book that for you right now", 4.0)
        ws.push({"type": "tool_call", "call_id": "c1", "name": "book", "arguments": "{}"})
        await asyncio.sleep(0.5)
        assert ran_at and ran_at[0] - t0 < 0.2
        assert ws.of("tool_result") == [
            {"type": "tool_result", "call_id": "c1", "result": "COMPLETED"}
        ]
        await asyncio.sleep(4.0)
        assert len(ws.dones(0)) == 1


async def test_a_rejected_create_fails_at_once_with_omnio_error() -> None:
    class _Rejecting(_FakeOmnio):
        async def send_str(self, data: str) -> None:
            self.sent.append(json.loads(data))
            self.push(
                {
                    "type": "error",
                    "error_code": 400,
                    "error_type": "invalid_request",
                    "error_message": "bad voice",
                }
            )
            self._incoming.put_nowait(None)

    http = MagicMock()
    http.ws_connect = AsyncMock(return_value=_Rejecting())
    model = realtime.RealtimeModel(api_key="key", http_session=http)
    errors: list[str] = []
    async with AgentSession(llm=model) as session:
        session.output.audio = _Output()
        session.on("error", lambda ev: errors.append(str(ev.error.error)))
        t0 = time.perf_counter()
        await session.start(Agent(instructions="Be helpful."))
        assert time.perf_counter() - t0 < 1.0
        await asyncio.sleep(0.1)

    assert len(errors) == 1 and "bad voice" in errors[0]


async def test_words_omnio_drops_do_not_start_the_user_turn() -> None:
    async with _omnio_session() as (_, agent, ws, _):
        t0 = time.time()
        ws.push({"type": "user_hearing", "final": "mm hm", "nonfinal": ""})
        await asyncio.sleep(0.5)
        ws.push({"type": "user_hearing", "final": "", "nonfinal": ""})
        await asyncio.sleep(5.0)
        ws.push({"type": "user_hearing", "final": "what time", "nonfinal": ""})
        ws.push({"type": "user_input", "text": "what time is it"})
        await asyncio.sleep(0.1)

    user = next(m for m in agent.chat_ctx.items if getattr(m, "role", None) == "user")
    assert user.created_at - t0 >= 5.0


async def test_typed_text_is_not_transcribed_again() -> None:
    async with _omnio_session() as (session, _, ws, _):
        transcripts: list[str] = []
        session.on("user_input_transcribed", lambda ev: transcripts.append(ev.transcript))
        session.generate_reply(user_input="hi")
        await asyncio.sleep(0.1)
        assert ws.of("user_text") == [{"type": "user_text", "text": "hi"}]
        ws.push({"type": "user_hearing", "final": "hi", "nonfinal": ""})
        ws.push({"type": "user_input", "text": "hi", "typed": True})
        ws.push({"type": "user_hearing", "final": "", "nonfinal": ""})
        await asyncio.sleep(0.1)
        assert transcripts == []


async def test_an_output_without_audio_still_gets_its_done() -> None:
    async with _omnio_session() as (_, _, ws, _):
        ws.push({"type": "agent_output_start", "output_index": 0})
        ws.push({"type": "agent_output_end", "output_index": 0})
        await asyncio.sleep(1.0)
        assert ws.dones(0) == [
            {"type": "position", "output_index": 0, "played_s": 0.0, "done": True}
        ]
        assert ws.of("stop_agent_output") == []


async def test_instructions_go_out_after_typed_text_has_been_answered() -> None:
    async with _omnio_session() as (session, agent, ws, _):
        ctx = agent.chat_ctx.copy()
        ctx.add_message(role="user", content="[the user submitted the form]")
        await agent.update_chat_ctx(ctx)
        ws.speak(0, "thanks", 0.5)
        await asyncio.sleep(2.0)
        handle = session.generate_reply(instructions="Say goodbye.")
        await asyncio.sleep(0.1)
        assert ws.of("event") == [{"type": "event", "content": "Say goodbye.", "source": "system"}]
        ws.speak(1, "goodbye", 0.5)
        await asyncio.wait_for(handle.wait_for_playout(), timeout=5)


async def test_a_handoff_keeps_the_user_messages_of_the_earlier_interaction() -> None:
    sockets: list[_FakeOmnio] = []
    agents: list[Agent] = []

    async def connect(*args: Any, **kwargs: Any) -> _FakeOmnio:
        sockets.append(_FakeOmnio(f"ix-{len(sockets)}"))
        return sockets[-1]

    class _Billing(Agent):
        def __init__(self, chat_ctx: llm.ChatContext) -> None:
            super().__init__(instructions="You are billing.", chat_ctx=chat_ctx)
            agents.append(self)

    class _FrontDesk(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="You are the front desk.")

        @function_tool
        async def to_billing(self) -> Agent:
            """Hand the user to billing."""
            return _Billing(chat_ctx=self.chat_ctx)

    http = MagicMock()
    http.ws_connect = connect
    model = realtime.RealtimeModel(api_key="key", http_session=http)
    async with AgentSession(llm=model) as session:
        session.output.audio = _Output()
        await session.start(_FrontDesk())
        sockets[0].push({"type": "user_input", "text": "i have a billing question"})
        await asyncio.sleep(0.2)
        sockets[0].speak(0, "one moment", 1.0)
        sockets[0].push(
            {"type": "tool_call", "call_id": "c1", "name": "to_billing", "arguments": "{}"}
        )
        await asyncio.sleep(3.0)
        sockets[1].push({"type": "user_input", "text": "my invoice is wrong"})
        await asyncio.sleep(0.2)

    assert [m[1] for m in _messages(agents[0]) if m[0] == "user"] == [
        "i have a billing question",
        "my invoice is wrong",
    ]


async def test_an_output_ends_without_an_audio_output() -> None:
    ws = _FakeOmnio()
    http = MagicMock()
    http.ws_connect = AsyncMock(return_value=ws)
    model = realtime.RealtimeModel(api_key="key", http_session=http)
    async with AgentSession(llm=model) as session:
        session.output.audio = None
        agent = Agent(instructions="Be helpful.")
        await session.start(agent)
        ws.speak(0, "hello there", 1.0)
        await asyncio.sleep(1.0)
        assert session.agent_state == "listening"
        assert len(ws.dones(0)) == 1

    assert _messages(agent) == [("assistant", "hello there", False)]


async def test_interrupting_a_queued_speech_gives_every_output_its_done() -> None:
    handles: list[Any] = []
    async with _omnio_session() as (session, _, ws, _):
        session.on("speech_created", lambda ev: handles.append(ev.speech_handle))
        ws.speak(0, "first answer here", 4.0)
        ws.speak(1, "second answer here", 1.0)
        await asyncio.sleep(1.0)
        handles[1].interrupt()
        await asyncio.sleep(4.0)
        assert len(ws.of("stop_agent_output")) == 1
        assert len(ws.dones(0)) == 1
        assert ws.dones(1)[0]["played_s"] == 0.0


async def test_an_interaction_ended_before_it_is_ready_fails_with_its_reason() -> None:
    class _Ending(_FakeOmnio):
        async def send_str(self, data: str) -> None:
            self.sent.append(json.loads(data))
            self.push(
                {"type": "interaction_ended", "reason": "server_error", "message": "no balance"}
            )

    http = MagicMock()
    http.ws_connect = AsyncMock(return_value=_Ending())
    model = realtime.RealtimeModel(api_key="key", http_session=http)
    errors: list[str] = []
    async with AgentSession(llm=model) as session:
        session.output.audio = _Output()
        session.on("error", lambda ev: errors.append(str(ev.error.error)))
        await session.start(Agent(instructions="Be helpful."))
        await asyncio.sleep(0.1)

    assert len(errors) == 1 and "no balance" in errors[0]


def _booking_agent(ran_at: list[float], chat_ctx: llm.ChatContext | None = None) -> Agent:
    @function_tool
    async def book() -> str:
        """Book it."""
        ran_at.append(time.perf_counter())
        return "booked"

    return Agent(instructions="x", tools=[book], chat_ctx=chat_ctx)


_BOOK_CALL = {"type": "tool_call", "call_id": "c1", "name": "book", "arguments": "{}"}


@pytest.mark.parametrize("queued_ended", [True, False])
async def test_a_tool_called_with_an_output_queued_runs_at_once(queued_ended: bool) -> None:
    ran_at: list[float] = []
    async with _omnio_session(_booking_agent(ran_at)) as (_, _, ws, _):
        t0 = time.perf_counter()
        ws.speak(0, "first answer here", 4.0)
        ws.speak(1, "booking it now", 1.0, end=queued_ended)
        ws.push(_BOOK_CALL)
        await asyncio.sleep(0.5)
        assert ran_at and ran_at[0] - t0 < 0.2
        for index in (0, 1):
            ws.push({"type": "agent_output_cancel", "output_index": index, "cause": "user"})
        await asyncio.sleep(0.5)
        assert len(ws.of("tool_result")) == 1


async def test_a_tool_called_while_a_once_queued_output_plays_runs_at_once() -> None:
    ran_at: list[float] = []
    async with _omnio_session(_booking_agent(ran_at)) as (_, _, ws, _):
        ws.speak(0, "first answer", 1.0)
        ws.speak(1, "second answer is a long one", 4.0)
        await asyncio.sleep(2.5)
        t0 = time.perf_counter()
        ws.push(_BOOK_CALL)
        await asyncio.sleep(0.5)
        assert ran_at and ran_at[0] - t0 < 0.2


async def test_the_history_limit_counts_tool_names_and_call_ids() -> None:
    chat_ctx = llm.ChatContext.empty()
    for i in range(400):
        chat_ctx.items.append(
            llm.FunctionCall(call_id=f"{i:0>46}", name="book", arguments="a" * 150)
        )
    async with _omnio_session(_booking_agent([], chat_ctx)) as (_, _, ws, _):
        history = ws.of("create")[0]["history"]

    assert len(history) == 250
    assert history[-1]["call_id"] == f"{399:0>46}"


async def test_words_spoken_while_typing_become_a_user_turn() -> None:
    transcripts: list[tuple[str, bool]] = []
    async with _omnio_session() as (session, agent, ws, _):
        session.on(
            "user_input_transcribed", lambda ev: transcripts.append((ev.transcript, ev.is_final))
        )
        ws.push({"type": "user_hearing", "final": "my email is", "nonfinal": ""})
        await asyncio.sleep(0.1)
        session.generate_reply(user_input="dana@example.com")
        await asyncio.sleep(0.1)
        combined = "my email is dana@example.com"
        ws.push({"type": "user_input", "text": combined, "typed": True})
        ws.push({"type": "user_hearing", "final": "", "nonfinal": ""})
        await asyncio.sleep(0.1)

    assert transcripts == [("my email is", False), ("my email is", True)]
    assert [m[1] for m in _messages(agent)] == ["my email is", "dana@example.com"]


async def test_updating_the_context_does_not_send_a_spoken_turn_as_typed() -> None:
    async with _omnio_session() as (_, agent, ws, _):
        ws.push({"type": "user_input", "text": "what is the weather"})
        await asyncio.sleep(0.1)
        await agent.update_chat_ctx(agent.chat_ctx.copy())
        await asyncio.sleep(0.1)

    assert ws.of("user_text") == []


async def test_create_goes_out_before_anything_sent_while_connecting() -> None:
    ws = _FakeOmnio()

    async def connect(*args: Any, **kwargs: Any) -> _FakeOmnio:
        await asyncio.sleep(0.1)
        return ws

    http = MagicMock()
    http.ws_connect = connect
    rt_session = realtime.RealtimeModel(api_key="key", http_session=http).session()
    starting = asyncio.create_task(rt_session._update_session(instructions="x"))
    await asyncio.sleep(0.05)
    rt_session.set_state("page", "home")
    await starting
    await asyncio.sleep(0.05)
    await rt_session.aclose()

    assert [m["type"] for m in ws.sent] == ["create", "state", "stop"]


async def test_closing_does_not_wait_for_a_stalled_connection() -> None:
    class _Stalling(_FakeOmnio):
        stalled = False

        async def send_str(self, data: str) -> None:
            if self.stalled:
                await asyncio.Event().wait()
            await super().send_str(data)

        async def close(self) -> None:
            if self.stalled:
                await asyncio.Event().wait()
            await super().close()

    ws = _Stalling()
    http = MagicMock()
    http.ws_connect = AsyncMock(return_value=ws)
    rt_session = realtime.RealtimeModel(api_key="key", http_session=http).session()
    await rt_session._update_session(instructions="x")
    ws.stalled = True
    await asyncio.wait_for(rt_session.aclose(), timeout=10)


async def test_an_error_followed_by_the_end_is_reported_once() -> None:
    errors: list[str] = []
    async with _omnio_session() as (session, _, ws, _):
        session.on("error", lambda ev: errors.append(str(ev.error.error)))
        ws.push({"type": "error", "error_code": 500, "error_type": "internal_error"})
        ws.push({"type": "interaction_ended", "reason": "server_error"})
        await asyncio.sleep(0.1)

    assert len(errors) == 1 and "internal_error" in errors[0]


async def test_rejected_typed_text_does_not_hold_back_later_instructions() -> None:
    async with _omnio_session() as (session, agent, ws, _):
        ctx = agent.chat_ctx.copy()
        ctx.add_message(role="user", content="hello")
        await agent.update_chat_ctx(ctx)
        ws.push({"type": "user_text_rejected", "reason": "typing_disabled", "message": "off"})
        await asyncio.sleep(0.1)
        session.generate_reply(instructions="Say goodbye.")
        await asyncio.sleep(0.1)
        assert [m["content"] for m in ws.of("event")] == ["Say goodbye."]


async def test_another_rejected_event_does_not_fail_the_reply() -> None:
    async with _omnio_session() as (session, agent, ws, _):
        agent.realtime_llm_session.send_event("The user opened the map.", source="user")
        handle = session.generate_reply(instructions="Greet the user.")
        await asyncio.sleep(0.1)
        ws.push({"type": "event_rejected", "reason": "events_disabled", "message": "off"})
        await asyncio.sleep(0.1)
        assert not handle.done()
        ws.speak(0, "hi there", 0.5)
        await asyncio.wait_for(handle.wait_for_playout(), timeout=5)


@pytest.mark.parametrize(
    ("typed", "returned", "spoken"),
    [
        (["5"], "the code is 5 and 5", ["the code is 5 and"]),
        (["dana", "ross"], "i am dana ross", ["i am"]),
        (["rejected", "hello"], "well hello", ["well"]),
        (["a  b"], "so a b", []),
    ],
)
async def test_typed_words_are_removed_from_a_combined_input(
    typed: list[str], returned: str, spoken: list[str]
) -> None:
    async with _omnio_session() as (session, agent, ws, _):
        finals: list[str] = []
        session.on(
            "user_input_transcribed", lambda ev: finals.append(ev.transcript) if ev.is_final else 0
        )
        for text in typed:
            ctx = agent.chat_ctx.copy()
            ctx.add_message(role="user", content=text)
            await agent.update_chat_ctx(ctx)
        ws.push({"type": "user_input", "text": returned, "typed": True})
        await asyncio.sleep(0.1)
        assert finals == spoken
        assert agent.realtime_llm_session._typed_texts == []


async def test_closing_while_connecting_starts_no_interaction() -> None:
    ws = _FakeOmnio()

    async def connect(*args: Any, **kwargs: Any) -> _FakeOmnio:
        await asyncio.sleep(0.1)
        return ws

    http = MagicMock()
    http.ws_connect = connect
    rt_session = realtime.RealtimeModel(api_key="key", http_session=http).session()
    starting = asyncio.create_task(rt_session._update_session(instructions="x"))
    await asyncio.sleep(0.05)
    await rt_session.aclose()
    await starting

    assert ws.sent == [] and ws.closed


async def test_retracted_words_end_the_user_speech() -> None:
    async with _omnio_session() as (session, _, ws, _):
        ws.speak(0, "one two three four", 4.0)
        await asyncio.sleep(1.0)
        ws.push({"type": "user_hearing", "final": "", "nonfinal": "uh"})
        ws.push({"type": "agent_output_cancel", "output_index": 0, "cause": "user"})
        await asyncio.sleep(0.1)
        assert session.user_state == "speaking"
        ws.push({"type": "user_hearing", "final": "", "nonfinal": ""})
        await asyncio.sleep(0.1)
        assert session.user_state == "listening"
