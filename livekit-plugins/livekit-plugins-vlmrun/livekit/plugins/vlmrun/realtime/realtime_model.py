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
import contextlib
import dataclasses
import json
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

import aiohttp
import numpy as np

from livekit import rtc
from livekit.agents import APIConnectionError, APIError, APIStatusError, llm, utils
from livekit.agents.metrics.base import Metadata, RealtimeModelMetrics
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import images, is_given

from .._common import client_headers, gateway_url, resolve_api_key
from ..log import logger
from ..models import RealtimeModels

# https://docs.vlm.run/gateway/api-reference/ws-realtime
API_VERSION = "v1alpha"
_SAMPLE_RATE = 16000
_NUM_CHANNELS = 1
# about ten audio events a second
_AUDIO_CHUNK_SAMPLES = _SAMPLE_RATE // 10
_SPEECH = "aud.transcribe.segments"
_CLOSE_NORMAL = 1000
_CLOSE_REFUSED = 1008
# the gateway holds a queued session for up to 120 s and sends an event only when the place
# in line changes
_OPEN_TIMEOUT = 150.0
_MAX_RETRY_AFTER = 300.0
# a transcript segment ends at the end of a sentence or after a 0.8 s pause; when the user's
# turn is committed before its closing piece arrives, finalize what was heard after this long
_FINALIZE_AFTER_COMMIT = 2.0
# generation_created comes once the frame is sent; other realtime plugins wait 5 to 10 s for it
_REPLY_TIMEOUT = 10.0
# as in the framework's Responses WebSocket: a peer that stops answering pings is closed
_HEARTBEAT = 30.0
# a session that ends sooner than this after it opened does not reset the retry count, so a
# gateway that accepts and then ends the session at once cannot reopen it in a loop forever
_STABLE_SESSION = 5.0
# the most sockets one open may take: /v1/ws, an edge, and edges that redirect again
_MAX_HOPS = 4
# audio waiting to be sent, while a session opens (about 1 s) or while the socket is slow; the
# gateway refuses a sender more than 256 chunks ahead, so keep the newest 5 s at most
_AUDIO_BACKLOG_CHUNKS = 50
# the refusal a model that reads frames only gives a session.create with `audio`:
# "geopavlakos/hamer reads frames only: it takes no input or audio"
_FRAMES_ONLY_REFUSAL = "reads frames only"
# an `error` at open is followed by the close that says whether to retry
_CLOSE_AFTER_ERROR_TIMEOUT = 5.0
# the session samples video at 1 fps while the user speaks and 0.3 fps otherwise, so a frame
# older than this is from a camera that stopped (video input off, or the participant left)
_MAX_FRAME_AGE = 5.0


@dataclass
class _RealtimeOptions:
    model: str
    url: str
    api_key: str
    instructions: str
    transcript_context: float | None
    max_tokens: int | None
    image_encode_options: images.EncodeOptions


@dataclass
class _Reply:
    response_id: str
    frame: int
    sent_at: float
    text_ch: utils.aio.Chan[str] = field(default_factory=utils.aio.Chan)
    audio_ch: utils.aio.Chan[rtc.AudioFrame] = field(default_factory=utils.aio.Chan)
    message_ch: utils.aio.Chan[llm.MessageGeneration] = field(default_factory=utils.aio.Chan)
    function_ch: utils.aio.Chan[llm.FunctionCall] = field(default_factory=utils.aio.Chan)
    done: bool = False

    def close(self) -> None:
        self.done = True
        for ch in (self.text_ch, self.audio_ch, self.function_ch, self.message_ch):
            if not ch.closed:
                ch.close()


@dataclass
class _Speech:
    item_id: str
    text: str = ""
    finalize_handle: asyncio.TimerHandle | None = None


class _Refused(Exception):
    def __init__(self, error: Exception, error_type: str | None = None, message: str = "") -> None:
        self.error = error
        self.error_type = error_type
        self.message = message


def _describe(e: BaseException) -> str:
    # never repr(): an aiohttp error's repr can carry the request, headers included
    return f"{type(e).__name__}: {e}" if str(e) else type(e).__name__


def _retry_after(headers: Any) -> float | None:
    try:
        return float(headers["Retry-After"]) if headers else None
    except (KeyError, TypeError, ValueError):
        return None


class _Retry(Exception):
    def __init__(self, error: Exception, retry_after: float | None = None) -> None:
        self.error = error
        self.retry_after = retry_after


class RealtimeModel(llm.RealtimeModel):
    """A VLM Run realtime model on the gateway's WebSocket API (``wss://gateway.vlm.run/v1/ws``).

    Each reply answers the agent's instructions about the latest camera frame, so a reply needs
    video input. Replies are text, so the ``AgentSession`` needs a TTS to speak them, and turn
    detection comes from the session (VAD or a turn detector), not the model::

        session = AgentSession(
            llm=vlmrun.RealtimeModel(),
            vad=silero.VAD.load(),
            tts=...,
        )
        await session.start(
            agent=Agent(instructions="Answer the user about what the camera shows."),
            room=ctx.room,
            room_options=room_io.RoomOptions(video_input=True),
        )

    Audio is off by default: the model does not hear the room, so a reply answers the
    instructions and the user's latest typed message, not their speech. The session ends the
    user's turn from its VAD and turn detector, so replies need no STT. With an STT, a reply
    waits until it hears words, but the framework does not pass its transcript to a realtime
    model. With
    ``audio_input=True``, ``google/gemma4-e2b-it:realtime`` (the default) also hears the room's
    audio: it transcribes the user, no STT is needed, and each frame is read with the last
    ``transcript_context`` seconds of the transcript. A model that reads frames only (such as
    ``geopavlakos/hamer``) takes ``audio_input=False``; with ``True`` the session ends with an
    ``error`` event at its first open.

    The model does not take tools or earlier conversation turns. Sessions, billing, and the idle
    close are described in the plugin's README.
    """

    def __init__(
        self,
        *,
        model: RealtimeModels | str = "google/gemma4-e2b-it:realtime",
        audio_input: bool = False,
        api_key: str | None = None,
        base_url: str | None = None,
        transcript_context: float | None = 15.0,
        max_tokens: int | None = None,
        image_encode_options: NotGivenOr[images.EncodeOptions] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """Create a VLM Run realtime model.

        Args:
            model: Gateway model id with realtime support. Defaults to
                ``google/gemma4-e2b-it:realtime``.
            audio_input: Send the room's audio to the model, which transcribes the user and
                reads each frame with the transcript. Defaults to ``False``: the model then does
                not hear the user. A model that reads frames only refuses audio, and the session
                then ends with an unrecoverable ``error`` event.
            api_key: VLM Run API key from a signed-in organization. Defaults to
                ``VLMRUN_API_KEY``.
            base_url: Gateway root URL. Defaults to ``VLMRUN_GATEWAY_BASE_URL``, then
                ``VLMRUN_GATEWAY_URL``, then ``https://gateway.vlm.run``.
            transcript_context: Seconds of the session's transcript each frame is read with,
                0 to 60, when ``audio_input`` is on. ``None`` reads frames without it.
                Raises ``ValueError`` outside 0 to 60.
            max_tokens: The most tokens in each reply.
            image_encode_options: How a video frame is encoded before it is sent. Defaults to
                JPEG, fit within 1024x1024.
            http_session: Optional caller-owned aiohttp session. Defaults to the job's HTTP
                session.
            conn_options: Retries after the socket drops or the gateway says to try later;
                ``timeout`` bounds each WebSocket handshake.
        """
        super().__init__(
            capabilities=llm.RealtimeCapabilities(
                message_truncation=False,
                turn_detection=False,
                user_transcription=audio_input,
                auto_tool_reply_generation=False,
                audio_output=False,
                manual_function_calls=False,
                mutable_instructions=True,
            )
        )
        if transcript_context is not None and not 0 <= transcript_context <= 60:
            raise ValueError("transcript_context must be from 0 to 60 seconds, or None")
        key = resolve_api_key(api_key)
        if not key:
            raise ValueError(
                "VLMRUN_API_KEY is required, either as argument or set VLMRUN_API_KEY "
                "environment variable"
            )
        root = gateway_url(base_url)
        scheme, sep, rest = root.partition("://")
        ws_scheme = {"https": "wss", "http": "ws"}.get(scheme, scheme)
        self._opts = _RealtimeOptions(
            model=model,
            url=f"{ws_scheme}{sep}{rest}/v1/ws",
            api_key=key,
            instructions="",
            transcript_context=transcript_context,
            max_tokens=max_tokens,
            image_encode_options=image_encode_options
            if is_given(image_encode_options)
            else images.EncodeOptions(
                format="JPEG",
                quality=75,
                resize_options=images.ResizeOptions(
                    width=1024, height=1024, strategy="scale_aspect_fit"
                ),
            ),
        )
        self._http_session = http_session
        self._conn_options = conn_options
        self._audio_input = audio_input
        # learned at the first open: the model refuses `audio`, and takes no session.update
        self._frames_only = False

    @property
    def _hears_audio(self) -> bool:
        return self._audio_input and not self._frames_only

    def _mark_frames_only(self) -> None:
        if self._frames_only:
            return
        self._frames_only = True
        self._capabilities = dataclasses.replace(
            self._capabilities, user_transcription=False, mutable_instructions=False
        )

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "vlmrun"

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        # the model has no server-side turn detection to disable
        return RealtimeSession(self)

    async def aclose(self) -> None:
        pass


class RealtimeSession(llm.RealtimeSession[Literal["vlmrun_server_event_received"]]):
    """One VLM Run realtime session, reopened when the gateway ends it."""

    def __init__(self, realtime_model: RealtimeModel) -> None:
        super().__init__(realtime_model)
        self._model = realtime_model
        self._opts = realtime_model._opts
        self._audio = realtime_model._hears_audio
        self._instructions = self._opts.instructions
        self._chat_ctx = llm.ChatContext.empty()
        self._tools = llm.ToolContext.empty()

        self._latest_frame: rtc.VideoFrame | None = None
        self._latest_frame_at = 0.0
        self._resampler: rtc.AudioResampler | None = None
        self._bstream = utils.audio.AudioByteStream(
            _SAMPLE_RATE, _NUM_CHANNELS, samples_per_channel=_AUDIO_CHUNK_SAMPLES
        )

        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._connected = asyncio.Event()
        self._idle = False
        self._wake = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self._reply_lock = asyncio.Lock()
        self._slot_free = asyncio.Event()
        self._prompt: str | None = None
        self._user_text: str | None = None
        self._created_at = time.time()
        self._prompt_warned = False
        self._tools_warned = False
        self._fallback: str | None = None
        self._hold_audio = True
        self._held_audio: deque[bytes] = deque(maxlen=_AUDIO_BACKLOG_CHUNKS)
        self._audio_q: asyncio.Queue[bytes] | None = None
        self._audio_dropped = False
        self._max_frame_bytes = 2 * 1024 * 1024
        self._min_frame_gap = 0.0
        self._last_frame_at = 0.0
        self._frames_sent = 0
        self._opened_at: float | None = None
        self._replies: dict[int, _Reply] = {}
        self._speech: dict[int, _Speech] = {}
        self._discarded_speech: set[int] = set()
        self._reply_tasks: set[asyncio.Task[None]] = set()
        self._closed = False
        self._main_atask = asyncio.create_task(self._main_task(), name="vlmrun.RealtimeSession")

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._chat_ctx.copy()

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools.copy()

    async def update_instructions(self, instructions: str) -> None:
        self._instructions = instructions

    async def _update_session(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        chat_ctx: NotGivenOr[llm.ChatContext] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> None:
        # an agent starting on this session (AgentActivity, or a fallback adapter swap) sends
        # its context here, so all of it is history, even messages made in the session's clock
        # tick (15.6 ms on Windows before Python 3.13)
        if is_given(chat_ctx):
            self._chat_ctx = chat_ctx.copy()
        await super()._update_session(instructions=instructions, chat_ctx=chat_ctx, tools=tools)

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        # the model reads frames with the session's transcript, not earlier turns; a user
        # message added here is typed input (room chat, generate_reply(user_input=...)), and the
        # newest one goes with the next reply's frame. A message older than the session is
        # history: the fallback adapter seeds its first session through here, not _update_session
        known = {item.id for item in self._chat_ctx.items}
        for item in chat_ctx.items:
            if (
                item.type == "message"
                and item.role == "user"
                and item.id not in known
                and item.created_at >= self._created_at
            ):
                if text := (item.text_content or "").strip():
                    self._user_text = text
        self._chat_ctx = chat_ctx.copy()

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        if tools and not self._tools_warned:
            self._tools_warned = True
            logger.warning("VLM Run realtime models do not take tools; ignoring them")
        self._tools = llm.ToolContext(tools)

    def update_options(self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN) -> None:
        pass

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if not self._audio or self._closed:
            return
        if self._idle:
            self._wake.set()
        for resampled in self._resample(frame):
            for chunk in self._bstream.push(resampled.data):
                self._send_audio(chunk.data.tobytes())

    def push_video(self, frame: rtc.VideoFrame) -> None:
        # a reply sends the latest frame, so frames are kept, not streamed; a new frame does
        # not reopen an idle session, since the AgentSession pushes them all the time
        self._latest_frame = frame
        self._latest_frame_at = time.perf_counter()

    def _fresh_frame(self) -> rtc.VideoFrame:
        if (
            self._latest_frame is not None
            and time.perf_counter() - self._latest_frame_at > _MAX_FRAME_AGE
        ):
            self._latest_frame = None
        if self._latest_frame is None:
            raise llm.RealtimeError(
                "a VLM Run reply needs a video frame from the last "
                f"{_MAX_FRAME_AGE:g} s; enable video input on the AgentSession"
            )
        return self._latest_frame

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        fut: asyncio.Future[llm.GenerationCreatedEvent] = asyncio.Future()
        # the typed message goes with this reply only, whether its frame is sent or not, so it
        # never rides on a later, unrelated reply
        user_text, self._user_text = self._user_text, None
        task = asyncio.create_task(
            self._reply(fut, instructions if is_given(instructions) else None, user_text)
        )
        self._reply_tasks.add(task)
        task.add_done_callback(self._reply_tasks.discard)

        def _on_timeout() -> None:
            if not fut.done():
                fut.set_exception(
                    llm.RealtimeError(f"generate_reply timed out after {_REPLY_TIMEOUT:g} s")
                )

        handle = asyncio.get_running_loop().call_later(_REPLY_TIMEOUT, _on_timeout)

        def _on_done(_: asyncio.Future[llm.GenerationCreatedEvent]) -> None:
            handle.cancel()
            # an interrupted or timed-out turn must not still send its frame later, holding the
            # reply lock and the model's one read slot from the next turn
            task.cancel()

        fut.add_done_callback(_on_done)
        return fut

    def commit_audio(self) -> None:
        if self._audio:
            self._flush_audio()
        loop = asyncio.get_running_loop()
        for speech in self._speech.values():
            if speech.finalize_handle is None:
                speech.finalize_handle = loop.call_later(
                    _FINALIZE_AFTER_COMMIT, self._finalize_speech, speech
                )

    def clear_audio(self) -> None:
        self._bstream.clear()
        self._held_audio.clear()
        if self._audio_q is not None:
            while not self._audio_q.empty():
                self._audio_q.get_nowait()
        # speech still being transcribed is dropped, and so are its later pieces. Audio already
        # sent stays in the gateway's transcript context: the protocol cannot remove it
        for key, speech in self._speech.items():
            if speech.finalize_handle is not None:
                speech.finalize_handle.cancel()
            self._discarded_speech.add(key)
        self._speech.clear()

    def interrupt(self) -> None:
        # the gateway still finishes the read, so the reply keeps its slot until it answers
        for reply in list(self._replies.values()):
            reply.close()

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        pass

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await utils.aio.cancel_and_wait(self._main_atask, *self._reply_tasks)
        for reply in self._replies.values():
            reply.close()
        for speech in self._speech.values():
            if speech.finalize_handle is not None:
                speech.finalize_handle.cancel()

    async def _reply(
        self,
        fut: asyncio.Future[llm.GenerationCreatedEvent],
        instructions: str | None,
        user_text: str | None,
    ) -> None:
        try:
            reply = await self._send_frame(instructions, user_text)
            if reply.done:
                # interrupted, or the session ended, while the frame was being sent
                raise llm.RealtimeError("the VLM Run reply ended before it started")
            modalities: asyncio.Future[list[Literal["text", "audio"]]] = asyncio.Future()
            modalities.set_result(["text"])
            reply.message_ch.send_nowait(
                llm.MessageGeneration(
                    message_id=reply.response_id,
                    text_stream=reply.text_ch,
                    audio_stream=reply.audio_ch,
                    modalities=modalities,
                )
            )
            reply.message_ch.close()
            event = llm.GenerationCreatedEvent(
                message_stream=reply.message_ch,
                function_stream=reply.function_ch,
                user_initiated=True,
                response_id=reply.response_id,
            )
            if fut.done():  # timed out or cancelled just as the frame went out
                reply.close()
                return
            fut.set_result(event)
        except llm.RealtimeError as e:
            if not fut.done():
                fut.set_exception(e)
        except (aiohttp.ClientError, ConnectionError) as e:
            if not fut.done():
                fut.set_exception(llm.RealtimeError(f"failed to send to VLM Run: {e}"))
        except Exception as e:
            logger.exception("VLM Run reply failed")
            if not fut.done():
                fut.set_exception(llm.RealtimeError(f"VLM Run reply failed: {e}"))
        finally:
            # also reached when aclose() cancels the reply
            if not fut.done():
                fut.set_exception(llm.RealtimeError("the VLM Run realtime session closed"))

    async def _send_frame(self, instructions: str | None, user_text: str | None) -> _Reply:
        """Send the latest frame; generate_reply's timeout cancels it at any await."""
        self._fresh_frame()
        loop = asyncio.get_running_loop()
        async with self._reply_lock:
            # the plugin keeps the default max_inflight of 1: the gateway drops a frame with
            # reason `busy` while a read is out, and with `rate` sooner than max_fps allows.
            # The socket can drop while the slot is taken and reopen about 1 s later, so both
            # are checked again after every wait; generate_reply's timeout bounds the loop
            while True:
                while not self._connected.is_set() or self._replies:
                    if not self._connected.is_set():
                        if self._idle:
                            self._wake.set()
                        await self._wait_for(self._connected)
                    else:
                        self._slot_free.clear()
                        await self._wait_for(self._slot_free)
                gap = self._last_frame_at + self._min_frame_gap - loop.time()
                if gap > 0:
                    await asyncio.sleep(gap)

                jpeg = images.encode(self._fresh_frame(), self._opts.image_encode_options)
                if len(jpeg) > self._max_frame_bytes:
                    raise llm.RealtimeError(
                        "the encoded video frame is larger than VLM Run accepts"
                    )

                # added to the session's instructions, as the openai realtime model does
                prompt = self._instructions
                for extra in (instructions, f"User: {user_text}" if user_text else None):
                    if extra:
                        prompt = f"{prompt}\n{extra}" if prompt else extra
                async with self._send_lock:
                    ws = self._ws
                    if ws is None:
                        # the socket dropped after the wait: wait for the next session
                        continue
                    if prompt != self._prompt:
                        if not self._model._frames_only:
                            await ws.send_str(
                                json.dumps({"type": "session.update", "prompt": prompt})
                            )
                            self._prompt = prompt
                        elif not self._prompt_warned:
                            self._prompt_warned = True
                            logger.warning(
                                "the VLM Run model takes its prompt only when a session opens; "
                                "instructions changed since then, per-reply instructions and "
                                "typed messages do not reach it",
                                extra={"model": self._opts.model},
                            )
                    self._frames_sent += 1
                    reply = _Reply(
                        response_id=utils.shortuuid("vlmrun-reply-"),
                        frame=self._frames_sent,
                        sent_at=time.time(),
                    )
                    # registered before the send: the socket is uncompressed, so a send
                    # cancelled while it waits on a slow socket has already written the frame,
                    # which then holds the read slot until answered
                    self._replies[reply.frame] = reply
                    try:
                        await ws.send_bytes(jpeg)
                    except BaseException:
                        reply.close()
                        raise
                    self._last_frame_at = loop.time()
                    return reply

    async def _wait_for(self, event: asyncio.Event) -> None:
        """Wait for ``event``, or until the session stops for good."""
        waiter = asyncio.ensure_future(event.wait())
        try:
            await asyncio.wait({waiter, self._main_atask}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiter.cancel()
        if not event.is_set():
            raise llm.RealtimeError("the VLM Run realtime session is not open")

    @utils.log_exceptions(logger=logger)
    async def _main_task(self) -> None:
        conn_options = self._model._conn_options
        loop = asyncio.get_running_loop()
        reconnecting = False
        num_retries = 0
        while not self._closed:
            if self._idle:
                await self._wake.wait()
                self._idle = False
                self._wake.clear()
            self._opened_at = None
            error: Exception
            retry_after: float | None = None
            try:
                reason = await self._run_session(reconnecting)
            except _Refused as e:
                self._emit_error(e.error, recoverable=False)
                return
            except _Retry as e:
                error, retry_after = e.error, e.retry_after
            except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError) as e:
                error = APIConnectionError(f"VLM Run realtime connection failed: {_describe(e)}")
            except Exception as e:
                logger.exception("VLM Run realtime session failed")
                error = APIError(f"VLM Run realtime session failed: {_describe(e)}")
            else:
                lasted = loop.time() - self._opened_at if self._opened_at is not None else 0.0
                if reason == "idle":
                    # an open session is billed by the second and holds one of the plan's
                    # sessions, so the next one opens only when there is something to send
                    reconnecting = True
                    num_retries = 0
                    self._idle = True
                    self._wake.clear()
                    continue
                if lasted >= _STABLE_SESSION:
                    reconnecting = True
                    num_retries = 0
                    continue
                error = APIConnectionError(
                    f"VLM Run ended the realtime session {lasted:.1f} s after it opened "
                    f"(reason {reason!r})"
                )
                retry_after = 1.0
            finally:
                self._connected.clear()
                self._ws = None
                self._end_pending()

            reconnecting = True
            if self._opened_at is not None and loop.time() - self._opened_at >= _STABLE_SESSION:
                num_retries = 0
            if num_retries >= conn_options.max_retry:
                self._emit_error(
                    APIConnectionError(
                        f"VLM Run realtime session failed after {num_retries} retries: {error}"
                    ),
                    recoverable=False,
                )
                return
            self._emit_error(error, recoverable=True)
            if retry_after is not None:
                delay = min(retry_after, _MAX_RETRY_AFTER)
            else:
                delay = conn_options._interval_for_retry(num_retries)
            logger.warning(
                "VLM Run realtime session failed; retrying",
                extra={
                    "attempt": num_retries,
                    "retry_interval_s": delay,
                    "error_type": type(error).__name__,
                    "status_code": getattr(error, "status_code", None),
                },
            )
            num_retries += 1
            # audio from before a backoff would reach the next session stale, so none is held
            # while waiting; audio pushed while the next session opens is held as usual
            self._hold_audio = False
            self._held_audio.clear()
            await asyncio.sleep(delay)
            self._hold_audio = True

    def _no_audio(self, detail: str, body: object | None = None) -> _Refused:
        return _Refused(
            APIError(
                f"{self._opts.model} does not hear audio: set audio_input=False, "
                f"or pick a VLM Run model that hears audio (gateway: {detail})",
                body=body,
                retryable=False,
            )
        )

    async def _run_session(self, reconnecting: bool) -> str:
        """Open one gateway session and read it until it ends. Returns the `1000` close reason."""
        http_session = self._model._http_session or utils.http_context.http_session()
        # after an edge failed, the counted retry opens the redirect's fallback once, as
        # https://docs.vlm.run/gateway/api-reference/ws-realtime#edge-redirect says to
        url, bearer = (self._fallback or self._opts.url), self._opts.api_key
        self._fallback = None
        on_edge = False
        # with audio off, `audio` is left out rather than sent as false: the gateway refuses
        # session.update in an `audio: false` session. The session is still an audio session;
        # nothing is transcribed only because the plugin sends no audio
        audio = self._model._hears_audio
        # the prompt the session opens with, so instructions changed while it opens are sent
        # as session.update with the next reply
        prompt = self._instructions
        for _ in range(_MAX_HOPS):
            t0 = time.perf_counter()
            try:
                ws = await asyncio.wait_for(
                    http_session.ws_connect(
                        url,
                        headers=client_headers(bearer),
                        max_msg_size=0,
                        heartbeat=_HEARTBEAT,
                        # aiohttp's default, pinned: it keeps sends uncompressed, so send_bytes
                        # writes the frame before its first await and a cancel cannot lose a
                        # frame the reply was already counted for. JPEG does not compress anyway
                        compress=0,
                    ),
                    self._model._conn_options.timeout,
                )
            except aiohttp.WSServerHandshakeError as e:
                if e.status in (401, 403) and not on_edge:
                    raise _Refused(
                        APIStatusError(
                            "VLM Run refused the realtime connection",
                            status_code=e.status,
                            retryable=False,
                        )
                    ) from None
                # the error's repr carries the request headers, so the bearer token: keep only
                # the status, and drop the chain
                raise _Retry(
                    APIStatusError(
                        "VLM Run failed the realtime connection upgrade",
                        status_code=e.status,
                        retryable=True,
                    ),
                    _retry_after(e.headers),
                ) from None
            try:
                await ws.send_str(json.dumps(self._session_create(audio=audio, prompt=prompt)))
                created = await self._await_created(ws)
            except (_Refused, _Retry) as e:
                await ws.close()
                if (
                    audio
                    and isinstance(e, _Refused)
                    and e.error_type == "invalid_request_error"
                    and _FRAMES_ONLY_REFUSAL in e.message
                ):
                    raise self._no_audio(
                        e.message, e.error.body if isinstance(e.error, APIError) else None
                    ) from None
                if on_edge:
                    raise _Retry(e.error, e.retry_after if isinstance(e, _Retry) else None) from e
                raise
            except BaseException:
                await ws.close()
                raise
            if created.get("type") == "session.redirect":
                await ws.close()
                if not on_edge:
                    # the API key is sent to the fallback, so only the gateway may name it
                    self._fallback = created.get("fallback") or None
                url, bearer, on_edge = created["url"], created["client_secret"], True
                continue
            break
        else:
            raise _Retry(APIConnectionError("VLM Run redirected the realtime session too often"))

        self._fallback = None
        self._report_connection_acquired(time.perf_counter() - t0)
        if created.get("audio") is None:
            if audio:
                await ws.close()
                raise self._no_audio("session.created has no audio")
            self._model._mark_frames_only()
        self._audio = self._model._hears_audio
        self._max_frame_bytes = int(created.get("max_frame_bytes") or self._max_frame_bytes)
        max_fps = created.get("max_fps")
        self._min_frame_gap = 1.0 / float(max_fps) if max_fps else 0.0
        self._frames_sent = 0
        self._prompt = prompt
        self._ws = ws
        self._opened_at = asyncio.get_running_loop().time()
        audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=_AUDIO_BACKLOG_CHUNKS)
        if self._audio:
            while self._held_audio:
                audio_q.put_nowait(self._held_audio.popleft())
        self._held_audio.clear()
        self._audio_q = audio_q
        self._audio_dropped = False
        writer = asyncio.create_task(self._write_audio(ws, audio_q))
        self._connected.set()
        if reconnecting:
            self.emit("session_reconnected", llm.RealtimeSessionReconnectedEvent())
        logger.debug(
            "VLM Run realtime session opened",
            extra={"session_id": created.get("session_id"), "model": created.get("model")},
        )
        try:
            return await self._recv(ws)
        finally:
            self._audio_q = None
            await utils.aio.cancel_and_wait(writer)
            await ws.close()

    def _session_create(self, *, audio: bool, prompt: str) -> dict[str, Any]:
        create: dict[str, Any] = {
            "type": "session.create",
            "version": API_VERSION,
            "model": self._opts.model,
        }
        if prompt:
            create["prompt"] = prompt
        if self._opts.max_tokens is not None:
            create["max_tokens"] = self._opts.max_tokens
        if audio:
            settings: dict[str, Any] = {"sample_rate": _SAMPLE_RATE}
            if self._opts.transcript_context is not None:
                settings["context_s"] = self._opts.transcript_context
            create["audio"] = settings
        return create

    async def _await_created(self, ws: aiohttp.ClientWebSocketResponse) -> dict[str, Any]:
        error: dict[str, Any] | None = None
        while True:
            try:
                msg = await ws.receive(
                    timeout=_OPEN_TIMEOUT if error is None else _CLOSE_AFTER_ERROR_TIMEOUT
                )
            except asyncio.TimeoutError:
                if error is None:
                    raise
                raise self._open_error(error, None) from None
            if msg.type != aiohttp.WSMsgType.TEXT:
                if error is not None:
                    raise self._open_error(error, ws.close_code)
                raise self._close_error(ws.close_code, str(msg.extra or ""))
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

    async def _recv(self, ws: aiohttp.ClientWebSocketResponse) -> str:
        reason = ""
        while True:
            msg = await ws.receive()
            if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING):
                reason = str(msg.extra or "")
                continue
            if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                break
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            event = json.loads(msg.data)
            self.emit("vlmrun_server_event_received", event)
            kind = event.get("type")
            if kind == "realtime.delta.v1alpha":
                content = event.get("content") or {}
                if content.get("object") == _SPEECH:
                    self._on_speech(event, content)
                elif "frame_id" in event:
                    self._on_frame_reply(event, content)
            elif kind == "frame.dropped":
                self._fail_reply(event.get("frame"), f"frame dropped: {event.get('reason')}")
            elif kind == "error":
                if event.get("frame") is not None:
                    self._fail_reply(event["frame"], str(event.get("message")))
                else:
                    self._emit_error(
                        APIError(f"VLM Run realtime error: {event.get('message')}"),
                        recoverable=True,
                    )
        # 1000 is idle, expired, ended, or after session.close; `spent` (the session's spend
        # ceiling) is a refusal and goes to _close_error
        if ws.close_code == _CLOSE_NORMAL and reason != "spent":
            logger.debug("VLM Run realtime session ended", extra={"reason": reason})
            return reason
        raise self._close_error(ws.close_code, reason)

    def _on_frame_reply(self, event: dict[str, Any], content: dict[str, Any]) -> None:
        # the item's frame_id counts images from 0; frame.dropped and error count them from 1
        reply = self._replies.pop(int(event["frame_id"]) + 1, None)
        self._slot_free.set()
        if reply is None or reply.done:
            return
        text = _reply_text(content)
        reply.text_ch.send_nowait(text)
        reply.close()
        self._chat_ctx.add_message(role="assistant", content=text, id=reply.response_id)
        now = time.time()
        self.emit(
            "metrics_collected",
            RealtimeModelMetrics(
                timestamp=reply.sent_at,
                request_id=reply.response_id,
                ttft=now - reply.sent_at,
                duration=now - reply.sent_at,
                cancelled=False,
                label=self._model.label,
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                tokens_per_second=0,
                input_token_details=RealtimeModelMetrics.InputTokenDetails(),
                output_token_details=RealtimeModelMetrics.OutputTokenDetails(),
                metadata=Metadata(
                    model_name=self._model.model, model_provider=self._model.provider
                ),
            ),
        )

    def _fail_reply(self, frame: Any, reason: str) -> None:
        reply = self._replies.pop(int(frame), None) if frame is not None else None
        self._slot_free.set()
        if reply is None or reply.done:
            return
        reply.close()
        self._emit_error(APIError(f"VLM Run did not reply to the frame: {reason}"))

    def _on_speech(self, event: dict[str, Any], content: dict[str, Any]) -> None:
        # the docs send one piece per delta today, but `items` is a list
        key = int(event.get("item_id", 0))
        speech: _Speech | None = None
        for piece in content.get("items") or []:
            if key in self._discarded_speech:
                if piece.get("end_ts") is not None:
                    self._discarded_speech.discard(key)
                continue
            speech = self._speech.get(key)
            if speech is None:
                speech = self._speech[key] = _Speech(item_id=utils.shortuuid("vlmrun-speech-"))
            speech.text += str(piece.get("text") or "")
            if piece.get("end_ts") is not None:
                self._finalize_speech(speech)
                speech = None
        if speech is not None:
            self.emit(
                "input_audio_transcription_completed",
                llm.InputTranscriptionCompleted(
                    item_id=speech.item_id, transcript=speech.text.strip(), is_final=False
                ),
            )

    def _finalize_speech(self, speech: _Speech) -> None:
        if speech.finalize_handle is not None:
            speech.finalize_handle.cancel()
        for key, value in list(self._speech.items()):
            if value is speech:
                # later pieces of the same segment start a new transcript
                del self._speech[key]
        if speech.text.strip():
            self.emit(
                "input_audio_transcription_completed",
                llm.InputTranscriptionCompleted(
                    item_id=speech.item_id, transcript=speech.text.strip(), is_final=True
                ),
            )

    def _end_pending(self) -> None:
        for reply in self._replies.values():
            if reply.done:
                continue
            reply.close()
            if not self._closed:
                self._emit_error(
                    APIConnectionError("the VLM Run realtime session ended before it replied")
                )
        self._replies.clear()
        self._slot_free.set()
        # item ids start over in the next session
        for speech in list(self._speech.values()):
            self._finalize_speech(speech)
        self._discarded_speech.clear()

    def _flush_audio(self) -> None:
        for chunk in self._bstream.flush():
            self._send_audio(chunk.data.tobytes())

    def _send_audio(self, pcm: bytes) -> None:
        queue = self._audio_q
        if queue is None:
            if self._hold_audio:
                self._held_audio.append(pcm)
            return
        try:
            queue.put_nowait(pcm)
        except asyncio.QueueFull:
            if not self._audio_dropped:
                self._audio_dropped = True
                logger.warning("the VLM Run socket is not keeping up; dropping audio")

    async def _write_audio(
        self, ws: aiohttp.ClientWebSocketResponse, queue: asyncio.Queue[bytes]
    ) -> None:
        with contextlib.suppress(aiohttp.ClientError, ConnectionError):
            while True:
                pcm = await queue.get()
                event = {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm).decode("ascii"),
                }
                async with self._send_lock:
                    await ws.send_str(json.dumps(event))

    def _resample(self, frame: rtc.AudioFrame) -> Iterator[rtc.AudioFrame]:
        # AudioResampler keeps the channel count it is given, so a stereo frame is mixed down
        # first; read as mono, its interleaved samples would be twice as long
        if frame.num_channels > 1:
            frame = _downmix(frame)
        if self._resampler is not None and frame.sample_rate != self._resampler._input_rate:
            self._resampler = None
        if self._resampler is None and (
            frame.sample_rate != _SAMPLE_RATE or frame.num_channels != _NUM_CHANNELS
        ):
            self._resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate,
                output_rate=_SAMPLE_RATE,
                num_channels=_NUM_CHANNELS,
            )
        if self._resampler is not None:
            yield from self._resampler.push(frame)
        else:
            yield frame

    def _open_error(self, event: dict[str, Any], code: int | None) -> Exception:
        """Sort an `error` at open by the close after it: 1008 is a refusal (the daily session
        cap included, whose `retry_after` can be hours), and any other close, or none, is
        retried through the count (https://docs.vlm.run/gateway/realtime#close-codes)."""
        error_type = event.get("error_type")
        message = (
            f"VLM Run refused the realtime session ({error_type}, close {code}): "
            f"{event.get('message')}"
        )
        if code == _CLOSE_REFUSED:
            error = APIError(message, body=event, retryable=False)
            return _Refused(error, error_type, str(event.get("message") or ""))
        retry_after = event.get("retry_after")
        return _Retry(
            APIError(message, body=event, retryable=True),
            float(retry_after) if retry_after is not None else None,
        )

    def _close_error(self, code: int | None, reason: str) -> Exception:
        """1008 and `1000 spent` are refusals; any other close is retried with backoff."""
        refused = code == _CLOSE_REFUSED or (code == _CLOSE_NORMAL and reason == "spent")
        error = APIConnectionError(
            f"VLM Run closed the realtime session (code {code}, reason {reason!r})",
            retryable=not refused,
        )
        if refused:
            return _Refused(error)
        return _Retry(error)

    def _emit_error(self, error: Exception, *, recoverable: bool = True) -> None:
        self.emit(
            "error",
            llm.RealtimeModelError(
                timestamp=time.time(),
                label=self._model.label,
                error=error,
                recoverable=recoverable,
            ),
        )


def _downmix(frame: rtc.AudioFrame) -> rtc.AudioFrame:
    samples = np.frombuffer(frame.data, dtype=np.int16).reshape(-1, frame.num_channels)
    return rtc.AudioFrame(
        data=samples.mean(axis=1).astype(np.int16).tobytes(),
        sample_rate=frame.sample_rate,
        num_channels=1,
        samples_per_channel=frame.samples_per_channel,
    )


def _reply_text(content: dict[str, Any]) -> str:
    if content.get("object") in ("img.transcribe.text", "img.ocr.text"):
        return str(content.get("text") or "")
    if content.get("object") == "img.transcribe.json":
        return json.dumps(content.get("data"))
    # a structured model's container, such as img.detect.bboxes
    return json.dumps(content)
