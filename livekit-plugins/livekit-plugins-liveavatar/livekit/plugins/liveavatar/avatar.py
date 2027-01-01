from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import uuid
from collections.abc import Iterator
from typing import Any, Literal

import aiohttp

from livekit import api, rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    AgentSession,
    APIConnectionError,
    APIConnectOptions,
    NotGivenOr,
    get_job_context,
    utils,
)
from livekit.agents.telemetry.trace_types import ATTR_LK_ERROR
from livekit.agents.utils import is_given
from livekit.agents.voice.avatar import (
    AudioSegmentEnd,
    AvatarSession as BaseAvatarSession,
    QueueAudioOutput,
)
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF

from .api import LiveAvatarAPI, LiveAvatarException
from .log import logger

SAMPLE_RATE = 24000
KEEP_ALIVE_INTERVAL = 60
_AVATAR_AGENT_IDENTITY = "liveavatar-avatar-agent"
_AVATAR_AGENT_NAME = "liveavatar-avatar-agent"

VideoQuality = Literal["very_high", "high", "medium", "low"]


class AvatarSession(BaseAvatarSession):
    """A LiveAvatar avatar session"""

    def __init__(
        self,
        *,
        avatar_id: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        is_sandbox: NotGivenOr[bool] = NOT_GIVEN,
        video_quality: NotGivenOr[VideoQuality] = NOT_GIVEN,
        avatar_participant_identity: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_name: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        super().__init__()
        self._avatar_id = avatar_id if is_given(avatar_id) else os.getenv("LIVEAVATAR_AVATAR_ID")
        self._session_id: str | None = None
        self._session_token: str | None = None
        resolved_api_key = api_key if is_given(api_key) else os.getenv("LIVEAVATAR_API_KEY", "")
        if is_given(api_url):
            self._api = LiveAvatarAPI(
                api_key=resolved_api_key,
                api_url=api_url,
                conn_options=conn_options,
            )
        else:
            self._api = LiveAvatarAPI(
                api_key=resolved_api_key,
                conn_options=conn_options,
            )
        self._is_sandbox = is_sandbox if is_given(is_sandbox) else False
        self._video_quality = video_quality if is_given(video_quality) else None

        self._avatar_participant_identity = avatar_participant_identity or _AVATAR_AGENT_IDENTITY
        self._avatar_participant_name = avatar_participant_name or _AVATAR_AGENT_NAME
        self._tasks: set[asyncio.Task[Any]] = set()
        self._main_atask: asyncio.Task | None = None
        self._stop_atask: asyncio.Task[None] | None = None
        self._audio_buffer: QueueAudioOutput | None = None
        self._audio_resampler: rtc.AudioResampler | None = None
        self._session_data = None
        self._msg_ch = utils.aio.Chan[dict]()
        self._audio_playing = False
        self._avatar_speaking = False
        self._avatar_interrupted = False
        self._playback_position = 0.0
        self._session_connected = asyncio.Event()
        self._chunk_interrupted = asyncio.Event()

    @property
    def avatar_identity(self) -> str:
        return self._avatar_participant_identity

    @property
    def provider(self) -> str:
        return "liveavatar"

    async def start(
        self,
        agent_session: AgentSession,
        room: rtc.Room,
        *,
        livekit_url: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_key: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_secret: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        await super().start(agent_session, room)
        self._agent_session = agent_session
        self._room = room
        livekit_url = livekit_url or (os.getenv("LIVEKIT_URL") or NOT_GIVEN)
        livekit_api_key = livekit_api_key or (os.getenv("LIVEKIT_API_KEY") or NOT_GIVEN)
        livekit_api_secret = livekit_api_secret or (os.getenv("LIVEKIT_API_SECRET") or NOT_GIVEN)
        if not livekit_url:
            raise LiveAvatarException("livekit_url must be set")

        job_ctx = get_job_context(required=False)
        if job_ctx is not None:
            self._local_participant_identity = job_ctx.token_claims().identity
        elif not room.isconnected():
            raise LiveAvatarException("failed to get local participant identity")
        else:
            self._local_participant_identity = room.local_participant.identity

        grants = api.VideoGrants(room_join=True, room=self._room.name)
        attributes = {ATTRIBUTE_PUBLISH_ON_BEHALF: self._local_participant_identity}
        if job_ctx is not None:
            livekit_token = await job_ctx.create_participant_token(
                kind="agent",
                identity=self._avatar_participant_identity,
                name=self._avatar_participant_name,
                grants=grants,
                attributes=attributes,
                api_key=livekit_api_key or None,
                api_secret=livekit_api_secret or None,
            )
        else:
            if not livekit_api_key or not livekit_api_secret:
                raise LiveAvatarException("livekit_api_key and livekit_api_secret must be set")
            livekit_token = (
                api.AccessToken(
                    api_key=livekit_api_key,
                    api_secret=livekit_api_secret,
                )
                .with_kind("agent")
                .with_identity(self._avatar_participant_identity)
                .with_name(self._avatar_participant_name)
                .with_grants(grants)
                .with_attributes(attributes)
                .to_jwt()
            )

        logger.debug("starting avatar session")

        if not self._avatar_id:
            raise LiveAvatarException("avatar_id must be set")

        session_config_data = await self._api.create_streaming_session(
            livekit_url=livekit_url,
            livekit_token=livekit_token,
            room=self._room,
            avatar_id=self._avatar_id,
            is_sandbox=self._is_sandbox,
            video_quality=self._video_quality,
        )
        self._session_id = session_config_data["data"]["session_id"]
        self._session_token = session_config_data["data"]["session_token"]
        logger.info("created a LiveAvatar session", extra={"session_id": self._session_id})

        assert self._session_id is not None
        assert self._session_token is not None
        session_start_data = await self._api.start_streaming_session(
            self._session_id, self._session_token
        )
        self._ws_url = session_start_data["data"]["ws_url"]
        logger.info("LiveAvatar streaming session started")

        self._agent_session.on("agent_state_changed", self._on_agent_state_changed)
        self._agent_session.on("close", self._on_agent_session_close)

        self._audio_buffer = QueueAudioOutput(sample_rate=SAMPLE_RATE, wait_playback_start=True)
        await self._audio_buffer.start()
        self._audio_buffer.on("clear_buffer", self._on_clear_buffer)  # type: ignore[arg-type]

        agent_session.output.replace_audio_tail(self._audio_buffer)
        self._main_atask = asyncio.create_task(self._main_task(), name="AvatarSession._main_task")

    async def aclose(self) -> None:
        if self._agent_session is not None:
            self._agent_session.off("agent_state_changed", self._on_agent_state_changed)
            self._agent_session.off("close", self._on_agent_session_close)

        if self._audio_buffer is not None:
            self._audio_buffer.off("clear_buffer", self._on_clear_buffer)  # type: ignore[arg-type]

        self._msg_ch.close()

        if self._main_atask is not None:
            main_atask, self._main_atask = self._main_atask, None
            await utils.aio.cancel_and_wait(main_atask)

        if self._tasks:
            await utils.aio.cancel_and_wait(*self._tasks)

        if self._audio_playing and self._audio_buffer is not None:
            self._audio_playing = False
            self._avatar_speaking = False
            self._audio_buffer.notify_playback_finished(
                playback_position=self._playback_position,
                interrupted=True,
            )
            self._playback_position = 0.0

        await self._stop_streaming_session()

        if self._audio_buffer is not None:
            await self._audio_buffer.aclose()

        await super().aclose()

    def _on_agent_state_changed(self, ev: Any) -> None:
        if ev.new_state == "idle":
            self.send_event({"type": "agent.stop_listening", "event_id": str(uuid.uuid4())})

    def _on_agent_session_close(self, ev: Any) -> None:
        self._msg_ch.close()

    def _ensure_stop_streaming_session_task(self) -> asyncio.Task[None] | None:
        if self._stop_atask is not None:
            return self._stop_atask

        session_id, session_token = self._session_id, self._session_token
        self._session_id = None
        self._session_token = None
        if not session_id or not session_token:
            return None

        async def _stop() -> None:
            try:
                data = await self._api.stop_streaming_session(session_id, session_token)
                if data["code"] <= 200:
                    logger.info("stopped a LiveAvatar session", extra={"session_id": session_id})
            except Exception:
                logger.warning("failed to stop LiveAvatar session", exc_info=True)

        self._stop_atask = asyncio.create_task(
            _stop(), name="AvatarSession._stop_streaming_session"
        )
        return self._stop_atask

    async def _stop_streaming_session(self, *, shield: bool = False) -> None:
        stop_task = self._ensure_stop_streaming_session_task()
        if stop_task is None:
            return

        if shield:
            await asyncio.shield(stop_task)
        else:
            await stop_task

    def _on_clear_buffer(self) -> None:
        @utils.log_exceptions(logger=logger)
        async def _handle_clear_buffer(audio_playing: bool) -> None:
            if audio_playing and self._audio_buffer is not None:
                self._audio_buffer.notify_playback_finished(
                    playback_position=self._playback_position,
                    interrupted=True,
                )
                if self._avatar_speaking:
                    self.send_event({"type": "agent.interrupt", "event_id": str(uuid.uuid4())})
                self._playback_position = 0.0

        self._chunk_interrupted.set()
        clear_buffer_task = asyncio.create_task(_handle_clear_buffer(self._audio_playing))
        self._tasks.add(clear_buffer_task)
        clear_buffer_task.add_done_callback(self._tasks.discard)
        self._audio_playing = False

    def _resample_audio(self, frame: rtc.AudioFrame) -> Iterator[rtc.AudioFrame]:
        if self._audio_resampler:
            if frame.sample_rate != self._audio_resampler._input_rate:
                self._audio_resampler = None

        if self._audio_resampler is None and (
            frame.sample_rate != SAMPLE_RATE or frame.num_channels != 1
        ):
            self._audio_resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate,
                output_rate=SAMPLE_RATE,
                num_channels=1,
            )

        if self._audio_resampler:
            yield from self._audio_resampler.push(frame)
        else:
            yield frame

    def send_event(self, msg: dict) -> None:
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            self._msg_ch.send_nowait(msg)

    async def _main_task(self) -> None:
        ws_conn = await self._api._ensure_http_session().ws_connect(url=self._ws_url)
        closing = False
        ping_interval = utils.aio.interval(KEEP_ALIVE_INTERVAL)

        async def _forward_audio() -> None:
            await self._session_connected.wait()
            chunk_buf: list[bytes] = []
            chunk_duration = 0.0
            is_first_chunk = True
            first_chunk_threshold = 0.6  # 600ms
            subsequent_chunk_threshold = 1.0  # 1s

            def _flush_chunk() -> None:
                nonlocal chunk_buf, chunk_duration, is_first_chunk
                if not chunk_buf:
                    return
                combined = b"".join(chunk_buf)
                encoded_audio = base64.b64encode(combined).decode("utf-8")
                msg = {
                    "type": "agent.speak",
                    "event_id": str(uuid.uuid4()),
                    "audio": encoded_audio,
                }
                self.send_event(msg)
                self._playback_position += chunk_duration
                chunk_buf = []
                chunk_duration = 0.0
                is_first_chunk = False

            def _discard_chunk() -> None:
                nonlocal chunk_buf, chunk_duration, is_first_chunk
                chunk_buf = []
                chunk_duration = 0.0
                is_first_chunk = True

            assert self._audio_buffer is not None
            async for audio_frame in self._audio_buffer:
                if self._chunk_interrupted.is_set():
                    self._chunk_interrupted.clear()
                    _discard_chunk()

                if isinstance(audio_frame, rtc.AudioFrame):
                    if not self._audio_playing:
                        self._audio_playing = True
                    for resampled_frame in self._resample_audio(audio_frame):
                        chunk_buf.append(resampled_frame.data.tobytes())
                        chunk_duration += resampled_frame.duration
                        threshold = (
                            first_chunk_threshold if is_first_chunk else subsequent_chunk_threshold
                        )
                        if chunk_duration >= threshold:
                            _flush_chunk()
                elif isinstance(audio_frame, AudioSegmentEnd):
                    _flush_chunk()
                    self.send_event({"type": "agent.speak_end", "event_id": str(uuid.uuid4())})
                    self.send_event(
                        {"type": "agent.start_listening", "event_id": str(uuid.uuid4())}
                    )
                    is_first_chunk = True

        async def _keep_alive_task() -> None:
            await self._session_connected.wait()
            try:
                while True:
                    await ping_interval.tick()
                    if closing:
                        break
                    msg = {
                        "type": "session.keep_alive",
                        "event_id": str(uuid.uuid4()),
                    }
                    self.send_event(msg)
            except asyncio.CancelledError:
                return

        @utils.log_exceptions(logger=logger)
        async def _send_task() -> None:
            nonlocal closing

            async for msg in self._msg_ch:
                try:
                    await ws_conn.send_json(data=msg)
                    ping_interval.reset()
                except Exception:
                    break
            closing = True
            await ws_conn.close()

        @utils.log_exceptions(logger=logger)
        async def _recv_task() -> None:
            while True:
                msg = await ws_conn.receive()
                if msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    if closing:
                        return
                    if self._is_sandbox:
                        logger.warning(
                            "the LiveAvatar Sandbox connection surpassed the 1 minute limit"
                        )
                        return
                    else:
                        raise APIConnectionError(
                            message="LiveAvatar connection closed unexpectedly."
                        )
                event = json.loads(msg.data)
                self._handle_server_event(event)

        io_tasks = [
            asyncio.create_task(_forward_audio(), name="_forward_audio_task"),
            asyncio.create_task(_send_task(), name="_send_task"),
            asyncio.create_task(_recv_task(), name="_recv_task"),
            asyncio.create_task(_keep_alive_task(), name="_keep_alive_task"),
        ]
        try:
            done, _ = await asyncio.wait(io_tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            await utils.aio.cancel_and_wait(*io_tasks)
            await utils.aio.cancel_and_wait(*self._tasks)
            await ws_conn.close()
            if self._audio_buffer is not None:
                await self._audio_buffer.aclose()
            await self._stop_streaming_session(shield=True)

    def _handle_server_event(self, event: dict) -> None:
        event_type = event.get("type")
        if event_type == "session.state_updated":
            state = event.get("state")
            logger.debug("received a LiveAvatar session state", extra={"state": state})
            if state == "connected":
                self._session_connected.set()
        elif event_type == "agent.speak_interrupted":
            self._handle_agent_speak_interrupted(event)
        elif event_type == "agent.speak_ended":
            self._handle_agent_speak_ended(event)
        elif event_type == "agent.speak_started":
            self._handle_agent_speak_started(event)
        elif event_type == "agent.state_updated":
            self._handle_agent_state_updated(event)
        elif event_type == "agent.audio_buffer_cleared":
            self._handle_agent_speak_interrupted(event)
        elif event_type == "agent.audio_buffer_appended":
            pass  # one ack per speak chunk, too frequent to log
        elif event_type == "agent.audio_buffer_committed":
            # command ack; playback follows speak_* / agent.state_updated
            logger.debug("received a LiveAvatar lifecycle event", extra={"event_type": event_type})
        elif event_type == "error":
            logger.error(
                "received a LiveAvatar error", extra={ATTR_LK_ERROR: event.get("error", event)}
            )
        elif event_type == "warning":
            logger.warning(
                "received a LiveAvatar warning",
                extra={"lk.pii.warning": event.get("warning", event)},
            )
        else:
            logger.debug("ignored an unhandled LiveAvatar event", extra={"event_type": event_type})

    def _handle_agent_state_updated(self, event: dict) -> None:
        new_state = event.get("new_state", event.get("state"))
        logger.debug(
            "LiveAvatar agent state changed",
            extra={"previous_state": event.get("previous_state"), "state": new_state},
        )
        if new_state == "talking":
            self._handle_agent_speak_started(event)
        elif new_state in ("idle", "listening") and self._avatar_speaking:
            self._handle_agent_speak_ended(event)

    def _handle_agent_speak_interrupted(self, event: dict) -> None:
        self._avatar_interrupted = True

    def _handle_agent_speak_ended(self, event: dict) -> None:
        if not self._avatar_speaking and not self._audio_playing:
            return
        self._avatar_speaking = False
        if not self._avatar_interrupted and self._audio_buffer is not None:
            self._audio_buffer.notify_playback_finished(
                playback_position=self._playback_position,
                interrupted=False,
            )
            self._playback_position = 0.0
            self._audio_playing = False

    def _handle_agent_speak_started(self, event: dict) -> None:
        already_speaking = self._avatar_speaking
        self._avatar_speaking = True
        if not already_speaking:
            # only a new turn clears the latch; a redundant start would otherwise let
            # a second notify_playback_finished through
            self._avatar_interrupted = False
            if self._audio_buffer is not None:
                self._audio_buffer.notify_playback_started()
