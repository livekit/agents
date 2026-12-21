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

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
from dataclasses import dataclass
from typing import Any, get_args

import aiohttp

from livekit import rtc
from livekit.agents import APIConnectionError, APIError, APITimeoutError, llm, utils
from livekit.agents.llm import ToolChoice
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import images, is_given
from livekit.agents.utils.deprecation import deprecate_params

from ._common import resolve_api_key
from ._gateway_ws import (
    CLOSE_NORMAL,
    DEFAULT_MAX_FRAME_BYTES,
    DEFAULT_MODEL,
    Connector,
    Refused,
    Retry,
    close_error,
    default_image_encode_options,
    describe,
    join_prompt,
    reply_text,
    session_create,
    ws_url,
)
from .log import logger
from .models import ChatModels, RealtimeModels

if sys.version_info >= (3, 11):
    from asyncio import timeout_at
else:
    from async_timeout import timeout_at

_CHAT_COMPLETIONS_HINT = (
    "For chat completions, which vlmrun.LLM used in 1.9.x, use openai.LLM.with_vlmrun() from "
    "livekit-plugins-openai."
)
_IGNORED_HINT = f"vlmrun.LLM ignores them. {_CHAT_COMPLETIONS_HINT}"


class _UnusableImage(APIError):
    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False)


@dataclass
class _LLMOptions:
    model: str
    max_tokens: int | None
    image_encode_options: images.EncodeOptions


class LLM(llm.LLM):
    """A VLM Run realtime vision model on the gateway's WebSocket API, as an LLM.

    Each ``chat()`` sends the conversation's latest image with a prompt made of the instructions
    and the text of the user's latest message, and returns the model's answer about the image.
    The reply arrives whole, as one chunk; with no image in the conversation there is no reply.
    Put the camera's latest frame in the user's message, so the model sees what the user is
    asking about, and turn off preemptive generation, which calls the LLM before this hook runs
    and so answers about an earlier frame::

        class VisionAgent(Agent):
            async def on_user_turn_completed(self, turn_ctx, new_message):
                if frame := self._latest_frame:
                    new_message.content.append(llm.ImageContent(image=frame))

        session = AgentSession(
            stt=..., llm=vlmrun.LLM(), tts=...,
            turn_handling={"preemptive_generation": {"enabled": False}},
        )

    The models take no tools and no earlier turns. For the gateway's chat completions, use
    ``openai.LLM.with_vlmrun()`` from ``livekit-plugins-openai``.
    """

    @deprecate_params(
        {
            "max_completion_tokens": f"Use max_tokens. {_CHAT_COMPLETIONS_HINT}",
            "client": _IGNORED_HINT,
            "temperature": _IGNORED_HINT,
            "top_p": _IGNORED_HINT,
            "parallel_tool_calls": _IGNORED_HINT,
            "tool_choice": _IGNORED_HINT,
            "extra_body": _IGNORED_HINT,
            "max_retries": _IGNORED_HINT,
        },
        target_version="a future release",
    )
    def __init__(
        self,
        *,
        model: RealtimeModels | str = DEFAULT_MODEL,
        api_key: NotGivenOr[str | None] = NOT_GIVEN,
        base_url: NotGivenOr[str | None] = NOT_GIVEN,
        max_tokens: int | None = None,
        image_encode_options: NotGivenOr[images.EncodeOptions] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        client: NotGivenOr[Any] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        top_p: NotGivenOr[float] = NOT_GIVEN,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        max_completion_tokens: NotGivenOr[int] = NOT_GIVEN,
        extra_body: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
        max_retries: NotGivenOr[int] = NOT_GIVEN,
    ) -> None:
        """Create a VLM Run vision LLM.

        Args:
            model: Gateway model id with realtime support. Defaults to
                ``google/gemma4-e2b-it:realtime``.
            api_key: VLM Run API key from a signed-in organization. Defaults to
                ``VLMRUN_API_KEY``.
            base_url: Gateway root URL. Defaults to ``VLMRUN_GATEWAY_BASE_URL``, then
                ``VLMRUN_GATEWAY_URL``, then ``https://gateway.vlm.run``.
            max_tokens: The most tokens in each reply.
            image_encode_options: How a video frame is encoded before it is sent. Defaults to
                JPEG, fit within 1024x1024.
            http_session: Optional caller-owned aiohttp session. Defaults to the job's HTTP
                session.
            max_completion_tokens: Deprecated, use ``max_tokens``.
            client: Deprecated and ignored, as are ``temperature``, ``top_p``,
                ``parallel_tool_calls``, ``tool_choice``, ``extra_body`` and ``max_retries``:
                they configured the 1.9.x chat completions, now
                ``openai.LLM.with_vlmrun()``.
        """
        super().__init__()
        if model in get_args(ChatModels):
            logger.warning(
                "vlmrun.LLM uses VLM Run's realtime API, and this is a chat completions model",
                extra={"model": model, "hint": _CHAT_COMPLETIONS_HINT},
            )
        if max_tokens is None and is_given(max_completion_tokens):
            max_tokens = max_completion_tokens
        key = resolve_api_key(api_key or None)
        if not key:
            raise ValueError(
                "VLMRUN_API_KEY is required, either as argument or set VLMRUN_API_KEY "
                "environment variable"
            )
        self._opts = _LLMOptions(
            model=model,
            max_tokens=max_tokens,
            image_encode_options=image_encode_options
            if is_given(image_encode_options)
            else default_image_encode_options(),
        )
        self._connector = Connector(
            url=ws_url(base_url or None), api_key=key, http_session=http_session
        )
        self._session: _Session | None = None
        # one reply at a time: the gateway reads one frame per session at once (max_inflight 1)
        self._lock = asyncio.Lock()
        # learned at the first open: the model takes no session.update
        self._frames_only = False
        self._prompt_warned = False
        self._tools_warned = False
        self._no_image_warned = False
        # id of the image last found unusable: later calls end without trying it again
        self._unusable_image: str | None = None
        self._closed = False
        # loop time before which no session is opened: the retry_after the gateway last gave
        self._not_before = 0.0

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "vlmrun"

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> LLMStream:
        # warned, not refused: an agent's tools reach every LLM it is given, a FallbackAdapter's
        # included, and refusing them would end every turn
        if tools and not self._tools_warned:
            self._tools_warned = True
            logger.warning("VLM Run realtime models do not take tools; ignoring them")
        return LLMStream(self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options)

    async def aclose(self) -> None:
        self._closed = True
        if self._session is not None:
            await self._session.aclose()
            self._session = None
        await self._connector.aclose()
        await super().aclose()

    async def _open(self, prompt: str, timeout: float) -> _Session:
        """The open session, its prompt set to ``prompt``; a closed one is opened again."""
        if self._closed:
            # a turn retried after aclose() must not open a session nobody closes
            raise APIConnectionError("vlmrun.LLM is closed", retryable=False)
        session = self._session
        if session is not None and session.alive:
            if prompt != session.prompt:
                if not self._frames_only:
                    update = {"type": "session.update", "prompt": prompt}
                    try:
                        await session.ws.send_str(json.dumps(update))
                    except (aiohttp.ClientError, ConnectionError) as e:
                        raise APIConnectionError(
                            f"failed to send to VLM Run: {describe(e)}"
                        ) from None
                    session.prompt = prompt
                elif not self._prompt_warned:
                    self._prompt_warned = True
                    logger.warning(
                        "the VLM Run model takes its prompt only when a session opens; the "
                        "prompt changed since then and does not reach it",
                        extra={"model": self._opts.model},
                    )
            return session
        if session is not None:
            self._connector.close_soon(session.ws)
            self._session = None

        # LLMStream retries on its own short intervals, so an open before the gateway's
        # retry_after would spend the retries before the gateway is ready
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        if (wait := self._not_before - loop.time()) > 0:
            if wait > timeout:
                # longer than a reply can wait: stop the retries (a FallbackAdapter moves on)
                raise APIConnectionError(
                    f"VLM Run asked to wait {wait:.1f} s before the next session",
                    retryable=False,
                )
            await asyncio.sleep(wait)

        create = session_create(
            model=self._opts.model, prompt=prompt, max_tokens=self._opts.max_tokens
        )
        try:
            opened = await self._connector.open(create, deadline=deadline)
        except Retry as e:
            if e.retry_after is not None and e.retry_after > 0:
                self._not_before = max(self._not_before, loop.time() + e.retry_after)
            raise e.error from None
        except Refused as e:
            raise e.error from None
        except asyncio.TimeoutError:
            raise APITimeoutError(
                f"VLM Run realtime connection failed: no session within {timeout:g} s"
            ) from None
        except (aiohttp.ClientError, ConnectionError) as e:
            raise APIConnectionError(f"VLM Run realtime connection failed: {describe(e)}") from None
        except Exception as e:
            # a gateway message that does not parse, or a redirect without its url
            raise APIError(f"VLM Run realtime session failed: {describe(e)}") from None
        if self._closed:
            await opened.ws.close()
            raise APIConnectionError("vlmrun.LLM is closed", retryable=False)
        if opened.created.get("audio") is None:
            self._frames_only = True
        self._session = _Session(opened.ws, opened.created, prompt)
        return self._session


class _Session:
    """One gateway session, read in the background so pings are answered and a close is seen
    before the next turn."""

    def __init__(
        self, ws: aiohttp.ClientWebSocketResponse, created: dict[str, Any], prompt: str
    ) -> None:
        self.ws = ws
        self.prompt = prompt
        self.max_frame_bytes = int(created.get("max_frame_bytes") or DEFAULT_MAX_FRAME_BYTES)
        max_fps = created.get("max_fps")
        self.min_frame_gap = 1.0 / float(max_fps) if max_fps else 0.0
        self.last_frame_at = 0.0
        self.frames_sent = 0
        # frames sent and not answered yet; an abandoned turn's frame stays here until the
        # gateway answers it, since it holds the session's one read slot until then
        self.pending: dict[int, asyncio.Future[str]] = {}
        self.slot_free = asyncio.Event()
        self.slot_free.set()
        self.ended: APIError | None = None
        self._reader = asyncio.create_task(self._read(), name="vlmrun.LLM._read")

    @property
    def alive(self) -> bool:
        return self.ended is None and not self._reader.done()

    async def aclose(self) -> None:
        await utils.aio.cancel_and_wait(self._reader)
        # a reader cancelled before its first step never runs its finally
        self._end(APIConnectionError("vlmrun.LLM is closed", retryable=False))
        await self.ws.close()

    def _end(self, error: APIError) -> None:
        if self.ended is None:
            self.ended = error
        for fut in self.pending.values():
            if not fut.done():
                fut.set_exception(self.ended)
        self.pending.clear()
        self.slot_free.set()

    async def _read(self) -> None:
        error: APIError = APIConnectionError("the VLM Run realtime session closed")
        try:
            reason = ""
            while True:
                msg = await self.ws.receive()
                if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING):
                    reason = str(msg.extra or "")
                    continue
                if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                self._on_event(json.loads(msg.data))
            code = self.ws.close_code
            if code == CLOSE_NORMAL and reason != "spent":
                # idle, expired, or ended: the next turn opens a new session
                error = APIConnectionError(
                    f"VLM Run ended the realtime session (reason {reason!r}) before it replied"
                )
            else:
                closed = close_error(code, reason).error
                if isinstance(closed, APIError):
                    error = closed
        except (aiohttp.ClientError, ConnectionError) as e:
            error = APIConnectionError(f"VLM Run realtime connection failed: {describe(e)}")
        except Exception as e:
            logger.exception("VLM Run realtime session failed")
            error = APIError(f"VLM Run realtime session failed: {describe(e)}")
        finally:
            self._end(error)

    def _on_event(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "realtime.delta.v1alpha" and "frame_id" in event:
            # the item's frame_id counts images from 0; frame.dropped and error count from 1
            self._settle(int(event["frame_id"]) + 1, text=reply_text(event.get("content") or {}))
        elif kind == "frame.dropped":
            reason = f"frame dropped: {event.get('reason')}"
            self._settle(event.get("frame"), error=APIError(f"VLM Run did not reply: {reason}"))
        elif kind == "error":
            if event.get("frame") is not None:
                error = APIError(f"VLM Run did not reply: {event.get('message')}", body=event)
                self._settle(event["frame"], error=error)
            else:
                logger.warning("VLM Run realtime error", extra={"error": event.get("message")})

    def _settle(self, frame: Any, *, text: str = "", error: APIError | None = None) -> None:
        fut = self.pending.pop(int(frame), None) if frame is not None else None
        if not self.pending:
            self.slot_free.set()
        if fut is None or fut.done():
            return
        if error is not None:
            fut.set_exception(error)
        else:
            fut.set_result(text)


class LLMStream(llm.LLMStream):
    def __init__(
        self,
        llm_: LLM,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(llm_, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._vlmrun = llm_

    async def _run(self) -> None:
        image = _latest_image(self._chat_ctx)
        if image is None:
            # not an error: any final error counts toward AgentSession's
            # max_unrecoverable_errors, so a camera that is off would close the session
            if not self._vlmrun._no_image_warned:
                self._vlmrun._no_image_warned = True
                logger.warning(
                    "vlmrun.LLM gives no reply until the conversation has an image: add the "
                    "latest video frame to the user's message in Agent.on_user_turn_completed, "
                    "and turn off preemptive generation, which calls the LLM before that hook "
                    "runs (see the plugin README)",
                    extra={"hint": _CHAT_COMPLETIONS_HINT},
                )
            return
        if image.id == self._vlmrun._unusable_image:
            return
        turn = _user_turn(self._chat_ctx)
        try:
            text = await self._answer(image, turn)
        except _UnusableImage as e:
            # one image raises at most once: generate_reply() can ask again about the same user
            # message, and any final error counts toward closing the AgentSession
            self._vlmrun._unusable_image = image.id
            logger.warning(
                "vlmrun.LLM gives no reply until the conversation has a new image: it cannot use "
                "the latest one",
                extra={"error": e.message},
            )
            if turn is not None and any(content is image for content in turn.content):
                raise
            return
        self._event_ch.send_nowait(
            llm.ChatChunk(
                id=utils.shortuuid("vlmrun-reply-"),
                delta=llm.ChoiceDelta(role="assistant", content=text),
            )
        )

    async def _answer(self, image: llm.ImageContent, turn: llm.ChatMessage | None) -> str:
        data = _encode(image, self._vlmrun._opts.image_encode_options)
        user_text = (turn.text_content or "").strip() if turn is not None else ""
        prompt = join_prompt(
            _instructions(self._chat_ctx), f"User: {user_text}" if user_text else None
        )
        timeout = self._conn_options.timeout
        loop = asyncio.get_running_loop()
        async with self._vlmrun._lock:
            session = await self._vlmrun._open(prompt, timeout)
            if len(data) > session.max_frame_bytes:
                raise _UnusableImage("the encoded image is larger than VLM Run accepts")
            try:
                while session.pending:
                    session.slot_free.clear()
                    # not wait_for, which can drop a cancel (see Connector.open)
                    async with timeout_at(loop.time() + timeout):
                        await session.slot_free.wait()
            except asyncio.TimeoutError:
                raise APITimeoutError("VLM Run is still reading an earlier frame") from None
            if session.ended is not None:
                raise session.ended
            gap = session.last_frame_at + session.min_frame_gap - loop.time()
            if gap > 0:
                await asyncio.sleep(gap)
            if session.ended is not None:
                # ended during the wait: a frame registered now would never be settled
                raise session.ended

            session.frames_sent += 1
            frame = session.frames_sent
            reply: asyncio.Future[str] = loop.create_future()
            # the reader may fail this future after the turn stopped waiting on it (a failed or
            # cancelled send), so mark its error as seen
            reply.add_done_callback(lambda f: f.cancelled() or f.exception())
            # registered before the send: the socket is uncompressed, so a send cancelled while
            # it waits on a slow socket has already written the frame
            session.pending[frame] = reply
            session.slot_free.clear()
            try:
                await session.ws.send_bytes(data)
            except (aiohttp.ClientError, ConnectionError) as e:
                raise APIConnectionError(f"failed to send to VLM Run: {describe(e)}") from None
            session.last_frame_at = loop.time()
            try:
                return await asyncio.wait_for(reply, timeout)
            except asyncio.TimeoutError:
                raise APITimeoutError(f"VLM Run did not reply within {timeout:g} s") from None


def _user_turn(chat_ctx: llm.ChatContext) -> llm.ChatMessage | None:
    """The user's message this reply answers: the newest one, unless it was answered."""
    for item in reversed(chat_ctx.items):
        if item.type == "message" and item.role == "assistant":
            return None
        if item.type == "message" and item.role == "user":
            return item
    return None


def _latest_image(chat_ctx: llm.ChatContext) -> llm.ImageContent | None:
    for item in reversed(chat_ctx.items):
        if item.type != "message":
            continue
        for content in reversed(item.content):
            if isinstance(content, llm.ImageContent):
                return content
    return None


def _encode(image: llm.ImageContent, opts: images.EncodeOptions) -> bytes:
    if isinstance(image.image, rtc.VideoFrame):
        return images.encode(image.image, opts)
    if not image.image.startswith("data:"):
        raise _UnusableImage(
            "vlmrun.LLM sends the image itself and cannot fetch a URL: pass a video frame or "
            "a data: URL"
        )
    header, _, payload = image.image.partition(",")
    try:
        from PIL import Image

        data = base64.b64decode(payload)
        img = Image.open(io.BytesIO(data))
        # open() reads only the header; load() fails on truncated data
        img.load()
        if header.startswith("data:image/jpeg"):
            return data
        # the realtime API reads JPEG frames
        out = io.BytesIO()
        img.convert("RGB").save(out, format="JPEG", quality=opts.quality)
        return out.getvalue()
    except Exception as e:
        raise _UnusableImage(
            f"vlmrun.LLM could not read the image's data: URL: {describe(e)}"
        ) from None


def _instructions(chat_ctx: llm.ChatContext) -> str:
    return "\n".join(
        text
        for item in chat_ctx.items
        if item.type == "message"
        and item.role in ("system", "developer")
        and (text := (item.text_content or "").strip())
    )
