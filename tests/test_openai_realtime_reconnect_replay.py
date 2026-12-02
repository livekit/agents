"""The reconnection replay has to carry what the model already said.

A response that finishes writes each message's transcript into its mirror item in
`_handle_response_done`. A connection that drops mid-reply never delivers that event,
so without a flush the item stays empty, the replay drops it, and the replayed
conversation ends on the user's request with nothing answering it.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import APIConnectOptions, llm, utils
from livekit.agents.llm import remote_chat_context
from livekit.agents.llm._realtime.openai import (
    RealtimeSession,
    _MessageGeneration,
    _ResponseGeneration,
)
from livekit.plugins.openai.realtime import RealtimeModel

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]

_PARTIAL = "The capital of France is Pa"


def _session_mid_reply(transcript: str = _PARTIAL) -> tuple[RealtimeSession, str]:
    """A session whose model is part-way through a reply, as a dropped socket leaves it.

    The user's request is in the mirror, and so is the assistant item the response
    created -- with empty content, because only `response.done` fills it in.
    """
    session = RealtimeSession.__new__(RealtimeSession)
    session._remote_chat_ctx = remote_chat_context.RemoteChatContext()

    user = llm.ChatMessage(role="user", content=["What is the capital of France?"])
    session._remote_chat_ctx.insert(None, user)
    assistant = llm.ChatMessage(role="assistant", content=[])
    session._remote_chat_ctx.insert(user.id, assistant)

    session._current_generation = _ResponseGeneration(
        response_id="resp_1",
        message_ch=utils.aio.Chan[llm.MessageGeneration](),
        function_ch=utils.aio.Chan[llm.FunctionCall](),
        messages={
            assistant.id: _MessageGeneration(
                message_id=assistant.id,
                text_ch=utils.aio.Chan[str](),
                audio_ch=utils.aio.Chan[rtc.AudioFrame](),
                modalities=asyncio.Future(),
                audio_transcript=transcript,
            )
        },
        _done_fut=asyncio.Future(),
        _created_timestamp=0.0,
    )
    return session, assistant.id


def _replayed(session: RealtimeSession) -> llm.ChatContext:
    """Exactly the context _reconnect replays."""
    return session.chat_ctx.copy(
        exclude_instructions=True,
        exclude_empty_message=True,
        exclude_handoff=True,
        exclude_config_update=True,
    )


def test_replay_keeps_what_the_agent_already_said() -> None:
    session, assistant_id = _session_mid_reply()

    session._flush_generation_transcripts()

    replayed = _replayed(session)
    assert [item.id for item in replayed.items] == [replayed.items[0].id, assistant_id]
    assert replayed.items[-1].role == "assistant"
    assert replayed.items[-1].content == [_PARTIAL]


def test_a_retried_reconnection_does_not_duplicate_the_transcript() -> None:
    """A reconnection whose sends fail restores the mirror and is retried.

    The transcript is still on the generation, so a second flush must be a no-op
    rather than appending the same text again.
    """
    session, assistant_id = _session_mid_reply()

    session._flush_generation_transcripts()
    session._flush_generation_transcripts()

    assert _replayed(session).items[-1].content == [_PARTIAL]


async def test_a_dropped_connection_replays_the_reply_in_progress() -> None:
    """The same over a real reconnection: the server drops before `response.done`."""
    item = {"id": "item_reply", "type": "message", "role": "assistant", "content": []}
    replayed: list[dict[str, Any]] = []
    connections = 0

    async def realtime(request: web.Request) -> web.StreamResponse:
        nonlocal connections
        connections += 1
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"type": "session.created", "event_id": "e", "session": {}})
        async for msg in ws:
            event = msg.json()
            if event["type"] == "conversation.item.create" and connections == 2:
                replayed.append(event["item"])
            if event["type"] != "response.create" or connections == 2:
                continue
            response = {"id": "resp_1", "object": "realtime.response", "output": []}
            ref = {"response_id": "resp_1", "item_id": "item_reply", "output_index": 0}
            for server_event in (
                {"type": "response.created", "response": response},
                {"type": "response.output_item.added", **ref, "item": item},
                {"type": "conversation.item.added", "previous_item_id": None, "item": item},
                {
                    "type": "response.output_audio_transcript.delta",
                    **ref,
                    "content_index": 0,
                    "delta": _PARTIAL,
                },
            ):
                await ws.send_json({"event_id": "e", **server_event})
            await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/realtime", realtime)
    server = TestServer(app)
    await server.start_server()
    model = RealtimeModel(
        api_key="test",
        base_url=str(server.make_url("/")),
        conn_options=APIConnectOptions(max_retry=3, retry_interval=0.01),
    )
    session = model.session()
    try:
        session.generate_reply()
        for _ in range(500):
            if replayed:
                break
            await asyncio.sleep(0.01)
        assert [(i["role"], i["content"][0]["text"]) for i in replayed] == [("assistant", _PARTIAL)]
    finally:
        await session.aclose()
        await model.aclose()
        await server.close()
