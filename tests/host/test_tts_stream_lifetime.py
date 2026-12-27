"""A voice session releases its inference sockets even if the application keeps the client."""

import asyncio

from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import Agent, VoiceSession, inference, tts
from tests.fakes import FakeTTS, until


async def test_shared_tts_releases_the_warm_socket_after_the_last_session() -> None:
    opened = closed = 0

    async def gateway(request: web.Request) -> web.WebSocketResponse:
        nonlocal opened, closed
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json()
        opened += 1
        async for _ in ws:
            pass
        closed += 1
        return ws

    app = web.Application()
    app.router.add_get("/v1/tts", gateway)
    async with TestServer(app) as server:
        model = inference.TTS(
            "cartesia/sonic-3", base_url=str(server.make_url("/v1")), api_key="k", api_secret="s"
        )
        try:
            async with VoiceSession(tts=model, vad=None) as first:
                await first.start(Agent(instructions="First."))
                await until(lambda: opened == 1, "first prewarm")
                async with VoiceSession(tts=model, vad=None) as second:
                    await second.start(Agent(instructions="Second."))
                    second.update_agent(Agent(instructions="Next.", name="next"))
                    await until(lambda: second.current_agent.name == "next", "handoff")
                assert (opened, closed) == (1, 0)
            await until(lambda: closed == 1, "last session released the socket")
            async with VoiceSession(tts=model, vad=None) as later:
                await later.start(Agent(instructions="Later."))
                await until(lambda: opened == 2, "client can prewarm again")
            await until(lambda: closed == 2, "later session released the socket")
        finally:
            await model.aclose()


async def test_fallback_prewarm_uses_the_attempt_budget() -> None:
    frames: list[dict[str, object]] = []

    async def gateway(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        frames.append(await ws.receive_json())
        async for _ in ws:
            pass
        return ws

    app = web.Application()
    app.router.add_get("/v1/tts", gateway)
    async with TestServer(app) as server:
        model = inference.TTS(
            "cartesia/sonic-3", base_url=str(server.make_url("/v1")), api_key="k", api_secret="s"
        )
        adapter = tts.FallbackAdapter([model], attempt_timeout=1.5)
        try:
            adapter.prewarm()
            await until(lambda: frames, "fallback prewarm")
            assert frames[0]["connection"] == {"retries": 0, "timeout": 1.5}
        finally:
            await adapter.aclose()
            await model.aclose()


def test_fallback_built_before_the_loop_prewarms_its_python_provider() -> None:
    loops: list[asyncio.AbstractEventLoop] = []

    class Voice(FakeTTS):
        def prewarm(self) -> None:
            loops.append(asyncio.get_running_loop())

    voice = Voice()
    adapter = tts.FallbackAdapter([voice])

    async def warm() -> None:
        try:
            adapter.prewarm()
            await until(lambda: loops, "first Python provider was never prewarmed")
            assert loops == [asyncio.get_running_loop()]
        finally:
            await adapter.aclose()
            await voice.aclose()

    asyncio.run(warm())
