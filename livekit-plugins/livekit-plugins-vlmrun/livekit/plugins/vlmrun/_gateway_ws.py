# Copyright 2026 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The VLM Run gateway's realtime WebSocket API (``/v1/ws``): opening a session and reading its
errors and replies, for ``vlmrun.LLM``.

https://docs.vlm.run/gateway/api-reference/ws-realtime
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import dataclass
from typing import Any

import aiohttp

from livekit.agents import APIConnectionError, APIError, APIStatusError, utils
from livekit.agents.utils import images

from ._common import client_headers, gateway_url
from .log import logger

if sys.version_info >= (3, 11):
    from asyncio import timeout_at
else:
    from async_timeout import timeout_at

API_VERSION = "v1alpha"
DEFAULT_MODEL = "google/gemma4-e2b-it:realtime"
CLOSE_NORMAL = 1000
CLOSE_REFUSED = 1008
DEFAULT_MAX_FRAME_BYTES = 2 * 1024 * 1024
# as in the framework's Responses WebSocket: a peer that stops answering pings is closed
HEARTBEAT = 30.0
# the most sockets one open may take: /v1/ws, an edge, and edges that redirect again
MAX_HOPS = 4
# an `error` at open is followed by the close that says whether to retry
CLOSE_AFTER_ERROR_TIMEOUT = 5.0


class Refused(Exception):
    def __init__(self, error: Exception) -> None:
        self.error = error


class Retry(Exception):
    def __init__(self, error: Exception, retry_after: float | None = None) -> None:
        self.error = error
        self.retry_after = retry_after


def describe(e: BaseException) -> str:
    # never repr(): an aiohttp error's repr can carry the request, headers included
    return f"{type(e).__name__}: {e}" if str(e) else type(e).__name__


def _retry_after(headers: Any) -> float | None:
    try:
        return float(headers["Retry-After"]) if headers else None
    except (KeyError, TypeError, ValueError):
        return None


def ws_url(base_url: str | None) -> str:
    root = gateway_url(base_url)
    scheme, sep, rest = root.partition("://")
    ws_scheme = {"https": "wss", "http": "ws"}.get(scheme, scheme)
    return f"{ws_scheme}{sep}{rest}/v1/ws"


def default_image_encode_options() -> images.EncodeOptions:
    return images.EncodeOptions(
        format="JPEG",
        quality=75,
        resize_options=images.ResizeOptions(width=1024, height=1024, strategy="scale_aspect_fit"),
    )


def join_prompt(base: str, *extras: str | None) -> str:
    """Add per-reply text to the instructions, as the openai realtime model does."""
    prompt = base
    for extra in extras:
        if extra:
            prompt = f"{prompt}\n{extra}" if prompt else extra
    return prompt


def session_create(*, model: str, prompt: str, max_tokens: int | None) -> dict[str, Any]:
    # `audio` is left out rather than sent as false: the gateway refuses session.update in an
    # `audio: false` session
    create: dict[str, Any] = {"type": "session.create", "version": API_VERSION, "model": model}
    if prompt:
        create["prompt"] = prompt
    if max_tokens is not None:
        create["max_tokens"] = max_tokens
    return create


def open_error(event: dict[str, Any], code: int | None) -> Exception:
    """Sort an `error` at open by the close after it: 1008 is a refusal (the daily session cap
    included, whose `retry_after` can be hours), and any other close, or none, is retried
    through the count (https://docs.vlm.run/gateway/realtime#close-codes)."""
    error_type = event.get("error_type")
    message = (
        f"VLM Run refused the realtime session ({error_type}, close {code}): {event.get('message')}"
    )
    if code == CLOSE_REFUSED:
        error = APIError(message, body=event, retryable=False)
        return Refused(error)
    retry_after = event.get("retry_after")
    return Retry(
        APIError(message, body=event, retryable=True),
        float(retry_after) if retry_after is not None else None,
    )


def close_error(code: int | None, reason: str) -> Refused | Retry:
    """1008 and `1000 spent` are refusals; any other close is retried with backoff."""
    refused = code == CLOSE_REFUSED or (code == CLOSE_NORMAL and reason == "spent")
    error = APIConnectionError(
        f"VLM Run closed the realtime session (code {code}, reason {reason!r})",
        retryable=not refused,
    )
    if refused:
        return Refused(error)
    return Retry(error)


def reply_text(content: dict[str, Any]) -> str:
    if content.get("object") in ("img.transcribe.text", "img.ocr.text"):
        return str(content.get("text") or "")
    if content.get("object") == "img.transcribe.json":
        return json.dumps(content.get("data"))
    # a structured model's container, such as img.detect.bboxes
    return json.dumps(content)


@dataclass
class Opened:
    ws: aiohttp.ClientWebSocketResponse
    created: dict[str, Any]
    connect_seconds: float


class Connector:
    """Opens gateway sessions: the upgrade, edge redirects, the queue, and refusals."""

    def __init__(
        self, *, url: str, api_key: str, http_session: aiohttp.ClientSession | None
    ) -> None:
        self.url = url
        self._api_key = api_key
        self._http_session = http_session
        self._fallback: str | None = None
        self._closing: set[asyncio.Task[bool]] = set()

    async def aclose(self) -> None:
        if self._closing:
            await asyncio.wait(self._closing, timeout=1.0)
        # a cancelled close drops the connection
        await utils.aio.cancel_and_wait(*self._closing)

    def close_soon(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        # not awaited: aiohttp waits up to 10 s for the peer's close, past the open's deadline
        task = asyncio.create_task(ws.close(), name="vlmrun.Connector.close_soon")
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)

    async def open(self, create: dict[str, Any], *, deadline: float) -> Opened:
        """Send ``create`` and return once the session is created.

        ``deadline``, in loop time, bounds the whole open: every upgrade, edge redirects, and
        the gateway's queue. Raises ``Refused`` for an error that retrying will not fix,
        ``Retry`` for one it may, and aiohttp, timeout or connection errors as they are.
        """
        http_session = self._http_session or utils.http_context.http_session()
        # after an edge failed, the counted retry opens the redirect's fallback once, as
        # https://docs.vlm.run/gateway/api-reference/ws-realtime#edge-redirect says to
        url, bearer = (self._fallback or self.url), self._api_key
        self._fallback = None
        on_edge = False
        for _ in range(MAX_HOPS):
            t0 = time.perf_counter()
            try:
                # not wait_for, here and below: before Python 3.12 it drops a cancel that lands as
                # the awaited call completes, and the interrupted turn would keep the LLM's lock
                async with timeout_at(deadline):
                    ws = await http_session.ws_connect(
                        url,
                        headers=client_headers(bearer),
                        max_msg_size=0,
                        heartbeat=HEARTBEAT,
                        # aiohttp's default, pinned: it keeps sends uncompressed, so send_bytes
                        # writes the frame before its first await and a cancel cannot lose a
                        # frame the reply was already counted for. JPEG does not compress anyway
                        compress=0,
                    )
            except aiohttp.WSServerHandshakeError as e:
                if e.status in (401, 403) and not on_edge:
                    raise Refused(
                        APIStatusError(
                            "VLM Run refused the realtime connection",
                            status_code=e.status,
                            retryable=False,
                        )
                    ) from None
                # the error's repr carries the request headers, so the bearer token: keep only
                # the status, and drop the chain
                # an edge's Retry-After is its own: the retry opens the gateway or its fallback
                delay = None if on_edge else _retry_after(e.headers)
                if e.status == 499:
                    # LLMStream reads an APIStatusError 499 as the caller's cancel and ends the
                    # turn with no reply, retry, or fallback
                    raise Retry(
                        APIConnectionError(
                            "VLM Run failed the realtime connection upgrade (HTTP 499)",
                            retryable=True,
                        ),
                        delay,
                    ) from None
                error = APIStatusError(
                    "VLM Run failed the realtime connection upgrade",
                    status_code=e.status,
                    retryable=True,
                )
                if on_edge:
                    # APIStatusError makes a 4xx final, but a failed edge, its secret expired
                    # included, is retried on the gateway's fallback
                    error.retryable = True
                raise Retry(error, delay) from None
            try:
                async with timeout_at(deadline):
                    await ws.send_str(json.dumps(create))
                created = await _await_created(ws, deadline)
            except (Refused, Retry) as e:
                self.close_soon(ws)
                if on_edge:
                    if isinstance(e.error, APIError):
                        e.error.retryable = True
                    # its retry_after is dropped too, as for a failed edge upgrade above
                    raise Retry(e.error) from e
                raise
            except BaseException:
                self.close_soon(ws)
                raise
            if created.get("type") == "session.redirect":
                self.close_soon(ws)
                if not on_edge:
                    # the API key is sent to the fallback, so only the gateway may name it
                    self._fallback = created.get("fallback") or None
                url, bearer, on_edge = created["url"], created["client_secret"], True
                continue
            self._fallback = None
            logger.debug(
                "VLM Run realtime session opened",
                extra={"session_id": created.get("session_id"), "model": created.get("model")},
            )
            return Opened(ws=ws, created=created, connect_seconds=time.perf_counter() - t0)
        raise Retry(APIConnectionError("VLM Run redirected the realtime session too often"))


async def _await_created(ws: aiohttp.ClientWebSocketResponse, deadline: float) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    error: dict[str, Any] | None = None
    while True:
        until = deadline
        if error is not None:
            until = min(deadline, loop.time() + CLOSE_AFTER_ERROR_TIMEOUT)
        try:
            # not receive(timeout=...), which starts over at every ping
            async with timeout_at(until):
                msg = await ws.receive()
        except asyncio.TimeoutError:
            if error is None:
                raise
            raise open_error(error, None) from None
        if msg.type != aiohttp.WSMsgType.TEXT:
            if error is not None:
                raise open_error(error, ws.close_code)
            raise close_error(ws.close_code, str(msg.extra or ""))
        event = json.loads(msg.data)
        kind = event.get("type")
        if kind in ("session.created", "session.redirect"):
            return dict(event)
        if kind == "session.queued":
            logger.debug(
                "VLM Run realtime session queued", extra={"position": event.get("position")}
            )
        elif kind == "error":
            error = event
