"""A local WebSocket server standing in for Sarvam's STT endpoints."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

SESSION_LIMIT_REASON = "Session time limit exceeded"


async def until(predicate: Callable[[], bool]) -> None:
    async def poll() -> None:
        while not predicate():
            await asyncio.sleep(0.001)

    await asyncio.wait_for(poll(), timeout=5)


class SarvamConnection:
    """One accepted socket: records what the client sends and sends what the test scripts."""

    def __init__(self, query: dict[str, str], ws: web.WebSocketResponse) -> None:
        self.query = query
        self.audio = bytearray()
        self.events: list[dict[str, Any]] = []
        self._ws = ws

    def record(self, message: aiohttp.WSMessage) -> None:
        if message.type == aiohttp.WSMsgType.BINARY:
            self.audio += message.data
        elif message.type == aiohttp.WSMsgType.TEXT:
            event = json.loads(message.data)
            if "audio" in event:
                self.audio += base64.b64decode(event["audio"]["data"])
            else:
                self.events.append(event)

    async def send(self, *events: dict[str, Any]) -> None:
        for event in events:
            await self._ws.send_json(event)

    async def close(self, reason: str = SESSION_LIMIT_REASON, code: int = 1008) -> None:
        await self._ws.close(code=code, message=reason.encode())


class SarvamServer:
    def __init__(self) -> None:
        self.url = ""
        self.connections: list[SarvamConnection] = []
        # close every connection with the session limit as soon as it opens
        self.close_at_once = False

    async def handle(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        connection = SarvamConnection(dict(request.query), ws)
        self.connections.append(connection)
        if self.close_at_once:
            await connection.close()
        async for message in ws:
            connection.record(message)
        return ws

    async def connection(self, index: int) -> SarvamConnection:
        await until(lambda: len(self.connections) > index)
        return self.connections[index]


@asynccontextmanager
async def sarvam_server() -> AsyncIterator[SarvamServer]:
    fake = SarvamServer()
    app = web.Application()
    app.router.add_get("/ws", fake.handle)
    async with TestServer(app) as server:
        fake.url = str(server.make_url("/ws")).replace("http", "ws", 1)
        yield fake
