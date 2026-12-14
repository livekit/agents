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
import json
import time
import weakref
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

import aiohttp

from livekit import rtc
from livekit.agents import APIConnectionError, APIError, APIStatusError, llm, utils
from livekit.agents.metrics.base import Metadata, RealtimeModelMetrics
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import images, is_given

from .._common import client_headers, gateway_url, resolve_api_key
from ..log import logger
from ..models import RealtimeModels

# https://docs.vlm.run/gateway/api-reference/ws-realtime
API_VERSION = "v1alpha"
# vlm-run/live-preview and its aliases hear audio; other socket models read frames only and
# refuse a session.create that sets `audio`.
_LIVE_MODELS = frozenset({"vlm-run/live-preview", "vlm-run/live", "live", "live-preview"})
_SAMPLE_RATE = 16000
_NUM_CHANNELS = 1
# about ten audio events a second
_AUDIO_CHUNK_SAMPLES = _SAMPLE_RATE // 10
_SPEECH = "aud.transcribe.segments"
_CLOSE_NORMAL = 1000
_CLOSE_TRY_LATER = 1013
# the gateway holds a queued session for up to 120 s and sends an event only when the place
# in line changes
_OPEN_TIMEOUT = 150.0
_MAX_RETRY_AFTER = 300.0
# a transcript segment ends at the end of a sentence or after a 0.8 s pause; when the user's
# turn is committed before its closing piece arrives, finalize what was heard after this long
_FINALIZE_AFTER_COMMIT = 2.0
_MAX_CONNECT_RETRIES = 3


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
    def __init__(self, error: Exception) -> None:
        self.error = error


class _TryLater(Exception):
    def __init__(self, error: Exception, retry_after: float) -> None:
        self.error = error
        self.retry_after = retry_after


class RealtimeModel(llm.RealtimeModel):
    """A VLM Run realtime model on the gateway's WebSocket API (``wss://gateway.vlm.run/v1/ws``).

    ``vlm-run/live-preview`` hears the room's audio and sees its video in one session. It
    transcribes the user's speech, and each reply answers the agent's instructions about the
    latest camera frame, read with the last ``transcript_context`` seconds of the transcript.
    Replies are text, so the ``AgentSession`` needs a TTS to speak them, and turn detection
    comes from the session (VAD or a turn detector), not the model::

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

    Each reply sends the latest video frame, so a reply needs video input. The model does not
    take tools or earlier conversation turns. A gateway session lasts up to 10 minutes; the
    plugin then opens a new one, and the transcript context starts over.
    """

    def __init__(
        self,
        *,
        model: RealtimeModels | str = "vlm-run/live-preview",
        api_key: str | None = None,
        base_url: str | None = None,
        transcript_context: float | None = 15.0,
        max_tokens: int | None = None,
        image_encode_options: NotGivenOr[images.EncodeOptions] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a VLM Run realtime model.

        Args:
            model: Gateway model id with realtime support. Defaults to
                ``vlm-run/live-preview``, the only model that hears audio. Other models, such
                as ``google/gemma4-e2b-it``, read frames only and need an STT for the user's
                speech.
            api_key: VLM Run API key from a signed-in organization. Defaults to
                ``VLMRUN_API_KEY``.
            base_url: Gateway root URL. Defaults to ``VLMRUN_GATEWAY_BASE_URL``, then
                ``VLMRUN_GATEWAY_URL``, then ``https://gateway.vlm.run``.
            transcript_context: Seconds of the session's transcript each frame is read with,
                0 to 60, on ``vlm-run/live-preview``. ``None`` reads frames without it.
            max_tokens: The most tokens in each reply.
            image_encode_options: How a video frame is encoded before it is sent. Defaults to
                JPEG, fit within 1024x1024.
            http_session: Optional caller-owned aiohttp session. Defaults to the job's HTTP
                session.
        """
        live = model in _LIVE_MODELS
        super().__init__(
            capabilities=llm.RealtimeCapabilities(
                message_truncation=False,
                turn_detection=False,
                user_transcription=live,
                auto_tool_reply_generation=False,
                audio_output=False,
                manual_function_calls=False,
                mutable_instructions=live,
            )
        )
        key = resolve_api_key(api_key)
        if not key:
            raise ValueError(
                "VLMRUN_API_KEY is required, either as argument or set VLMRUN_API_KEY environment variable"  # noqa: E501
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
        self._sessions = weakref.WeakSet[RealtimeSession]()

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "vlmrun"

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        # the model has no server-side turn detection to disable
        sess = RealtimeSession(self)
        self._sessions.add(sess)
        return sess

    async def aclose(self) -> None:
        pass


class RealtimeSession(llm.RealtimeSession[Literal["vlmrun_server_event_received"]]):
    """One VLM Run realtime session, reopened when the gateway ends it (idle or 10 minutes)."""

    def __init__(self, realtime_model: RealtimeModel) -> None:
        super().__init__(realtime_model)
        self._model = realtime_model
        self._opts = realtime_model._opts
        self._live = realtime_model._opts.model in _LIVE_MODELS
        self._instructions = self._opts.instructions
        self._chat_ctx = llm.ChatContext.empty()
        self._tools = llm.ToolContext.empty()

        self._latest_frame: rtc.VideoFrame | None = None
        self._resampler: rtc.AudioResampler | None = None
        self._bstream = utils.audio.AudioByteStream(
            _SAMPLE_RATE, _NUM_CHANNELS, samples_per_channel=_AUDIO_CHUNK_SAMPLES
        )

        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._connected = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self._prompt: str | None = None
        self._max_frame_bytes = 2 * 1024 * 1024
        self._frames_sent = 0
        self._replies: dict[int, _Reply] = {}
        self._speech: dict[int, _Speech] = {}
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

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        # the model reads frames with the session's transcript, not earlier turns
        self._chat_ctx = chat_ctx.copy()

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        if tools:
            logger.warning("VLM Run realtime models do not take tools; ignoring them")
        self._tools = llm.ToolContext(tools)

    def update_options(self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN) -> None:
        pass

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if not self._live or self._closed or not self._connected.is_set():
            return
        for resampled in self._resample(frame):
            for chunk in self._bstream.push(resampled.data):
                self._send_json(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(chunk.data.tobytes()).decode("ascii"),
                    }
                )

    def push_video(self, frame: rtc.VideoFrame) -> None:
        # a reply sends the latest frame, so frames are kept, not streamed
        self._latest_frame = frame

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        fut: asyncio.Future[llm.GenerationCreatedEvent] = asyncio.Future()
        task = asyncio.create_task(
            self._reply(fut, instructions if is_given(instructions) else None)
        )
        self._reply_tasks.add(task)
        task.add_done_callback(self._reply_tasks.discard)
        return fut

    def commit_audio(self) -> None:
        if self._live:
            self._flush_audio()
        loop = asyncio.get_running_loop()
        for speech in self._speech.values():
            if speech.finalize_handle is None:
                speech.finalize_handle = loop.call_later(
                    _FINALIZE_AFTER_COMMIT, self._finalize_speech, speech
                )

    def clear_audio(self) -> None:
        self._bstream.clear()

    def interrupt(self) -> None:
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
        self, fut: asyncio.Future[llm.GenerationCreatedEvent], instructions: str | None
    ) -> None:
        try:
            if self._latest_frame is None:
                raise llm.RealtimeError(
                    "a VLM Run reply needs a video frame; enable video input on the AgentSession"
                )
            if not self._connected.is_set():
                opened = asyncio.ensure_future(self._connected.wait())
                try:
                    await asyncio.wait(
                        {opened, self._main_atask},
                        timeout=_OPEN_TIMEOUT,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    opened.cancel()
                if not self._connected.is_set():
                    raise llm.RealtimeError("the VLM Run realtime session is not open")
            jpeg = images.encode(self._latest_frame, self._opts.image_encode_options)
            if len(jpeg) > self._max_frame_bytes:
                raise llm.RealtimeError("the encoded video frame is larger than VLM Run accepts")

            prompt = instructions if instructions is not None else self._instructions
            async with self._send_lock:
                ws = self._ws
                if ws is None:
                    raise llm.RealtimeError("the VLM Run realtime session closed")
                if self._live and prompt != self._prompt:
                    await ws.send_str(json.dumps({"type": "session.update", "prompt": prompt}))
                    self._prompt = prompt
                self._frames_sent += 1
                reply = _Reply(
                    response_id=utils.shortuuid("vlmrun-reply-"),
                    frame=self._frames_sent,
                    sent_at=time.time(),
                )
                self._replies[reply.frame] = reply
                await ws.send_bytes(jpeg)
        except llm.RealtimeError as e:
            if not fut.done():
                fut.set_exception(e)
            return
        except (aiohttp.ClientError, ConnectionError) as e:
            if not fut.done():
                fut.set_exception(llm.RealtimeError(f"failed to send to VLM Run: {e}"))
            return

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
        if fut.done():  # cancelled while the frame was sent
            reply.close()
            return
        fut.set_result(event)

    @utils.log_exceptions(logger=logger)
    async def _main_task(self) -> None:
        reconnecting = False
        failures = 0
        while not self._closed:
            started = time.monotonic()
            try:
                await self._run_session(reconnecting)
                reconnecting = True
                failures = 0
                if time.monotonic() - started < 5.0:
                    # a session that ends at once should not reopen in a tight loop
                    await asyncio.sleep(1.0)
            except _TryLater as e:
                self._emit_error(e.error, recoverable=True)
                await asyncio.sleep(min(e.retry_after, _MAX_RETRY_AFTER))
            except _Refused as e:
                self._emit_error(e.error, recoverable=False)
                return
            except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError) as e:
                failures += 1
                error = APIConnectionError(f"VLM Run realtime connection failed: {e}")
                if failures > _MAX_CONNECT_RETRIES:
                    self._emit_error(error, recoverable=False)
                    return
                self._emit_error(error, recoverable=True)
                await asyncio.sleep(2.0 ** (failures - 1))
                reconnecting = True
            finally:
                self._connected.clear()
                self._ws = None
                self._end_pending()

    async def _run_session(self, reconnecting: bool) -> None:
        http_session = self._model._http_session or utils.http_context.http_session()
        url, bearer, fallback = self._opts.url, self._opts.api_key, None
        while True:
            t0 = time.perf_counter()
            try:
                ws = await http_session.ws_connect(
                    url, headers=client_headers(bearer), max_msg_size=0
                )
            except aiohttp.WSServerHandshakeError as e:
                if fallback is not None:
                    url, bearer, fallback = fallback, self._opts.api_key, None
                    continue
                if e.status in (401, 403):
                    raise _Refused(
                        APIStatusError(
                            "VLM Run refused the realtime connection",
                            status_code=e.status,
                            retryable=False,
                        )
                    ) from None
                raise
            try:
                await ws.send_str(json.dumps(self._session_create()))
                created = await self._await_created(ws)
            except BaseException:
                await ws.close()
                raise
            if created.get("type") == "session.redirect":
                await ws.close()
                url, bearer = created["url"], created["client_secret"]
                fallback = created.get("fallback")
                continue
            break

        self._report_connection_acquired(time.perf_counter() - t0)
        self._max_frame_bytes = int(created.get("max_frame_bytes") or self._max_frame_bytes)
        self._live = self._live and created.get("audio") is not None
        self._frames_sent = 0
        self._prompt = self._instructions
        self._bstream.clear()
        self._ws = ws
        self._connected.set()
        if reconnecting:
            self.emit("session_reconnected", llm.RealtimeSessionReconnectedEvent())
        logger.debug(
            "VLM Run realtime session opened",
            extra={"session_id": created.get("session_id"), "model": created.get("model")},
        )
        try:
            await self._recv(ws)
        finally:
            await ws.close()

    def _session_create(self) -> dict[str, Any]:
        create: dict[str, Any] = {
            "type": "session.create",
            "version": API_VERSION,
            "model": self._opts.model,
        }
        if self._instructions:
            create["prompt"] = self._instructions
        if self._opts.max_tokens is not None:
            create["max_tokens"] = self._opts.max_tokens
        if self._opts.model in _LIVE_MODELS:
            audio: dict[str, Any] = {"sample_rate": _SAMPLE_RATE}
            if self._opts.transcript_context is not None:
                audio["context_s"] = self._opts.transcript_context
            create["audio"] = audio
        return create

    async def _await_created(self, ws: aiohttp.ClientWebSocketResponse) -> dict[str, Any]:
        while True:
            msg = await ws.receive(timeout=_OPEN_TIMEOUT)
            if msg.type != aiohttp.WSMsgType.TEXT:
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
                raise self._open_error(event)

    async def _recv(self, ws: aiohttp.ClientWebSocketResponse) -> None:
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
        # a close with 1000 (idle, expired, or after session.close) reopens the session;
        # running out of the session's spend ceiling does not
        if ws.close_code == _CLOSE_NORMAL and reason != "spent":
            logger.debug("VLM Run realtime session ended", extra={"reason": reason})
            return
        raise self._close_error(ws.close_code, reason)

    def _on_frame_reply(self, event: dict[str, Any], content: dict[str, Any]) -> None:
        # the item's frame_id counts images from 0; frame.dropped and error count them from 1
        reply = self._replies.pop(int(event["frame_id"]) + 1, None)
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
        if reply is None or reply.done:
            return
        reply.close()
        self._emit_error(APIError(f"VLM Run did not reply to the frame: {reason}"))

    def _on_speech(self, event: dict[str, Any], content: dict[str, Any]) -> None:
        pieces = content.get("items") or []
        if not pieces:
            return
        piece = pieces[0]
        key = int(event.get("item_id", 0))
        speech = self._speech.get(key)
        if speech is None:
            speech = self._speech[key] = _Speech(item_id=utils.shortuuid("vlmrun-speech-"))
        speech.text += str(piece.get("text") or "")
        if piece.get("end_ts") is not None:
            self._finalize_speech(speech)
            return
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
            reply.close()
        self._replies.clear()
        # item ids start over in the next session
        for speech in list(self._speech.values()):
            self._finalize_speech(speech)

    def _flush_audio(self) -> None:
        for chunk in self._bstream.flush():
            self._send_json(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(chunk.data.tobytes()).decode("ascii"),
                }
            )

    def _send_json(self, event: dict[str, Any]) -> None:
        ws = self._ws
        if ws is None or ws.closed:
            return
        task = asyncio.create_task(self._send_str(ws, json.dumps(event)))
        self._reply_tasks.add(task)
        task.add_done_callback(self._reply_tasks.discard)

    async def _send_str(self, ws: aiohttp.ClientWebSocketResponse, data: str) -> None:
        async with self._send_lock:
            with contextlib.suppress(aiohttp.ClientError, ConnectionError):
                await ws.send_str(data)

    def _resample(self, frame: rtc.AudioFrame) -> Iterator[rtc.AudioFrame]:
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

    def _open_error(self, event: dict[str, Any]) -> Exception:
        message = f"VLM Run refused the realtime session: {event.get('message')}"
        retry_after = event.get("retry_after")
        error = APIError(message, body=event, retryable=retry_after is not None)
        if retry_after is not None:
            return _TryLater(error, float(retry_after))
        return _Refused(error)

    def _close_error(self, code: int | None, reason: str) -> Exception:
        error = APIConnectionError(
            f"VLM Run closed the realtime session (code {code}, reason {reason!r})"
        )
        if code == _CLOSE_TRY_LATER:
            return _TryLater(error, 5.0)
        return _Refused(error)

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


def _reply_text(content: dict[str, Any]) -> str:
    if content.get("object") in ("img.transcribe.text", "img.ocr.text"):
        return str(content.get("text") or "")
    if content.get("object") == "img.transcribe.json":
        return json.dumps(content.get("data"))
    # a structured model's container, such as img.detect.bboxes
    return json.dumps(content)
