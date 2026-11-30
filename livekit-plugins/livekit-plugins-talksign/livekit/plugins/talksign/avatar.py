# Copyright 2026 Talksign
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
import contextlib
from typing import Any

from livekit import rtc
from livekit.agents import NOT_GIVEN, AgentSession, NotGivenOr, get_job_context, utils
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession
from livekit.agents.voice.events import SpeechCreatedEvent
from livekit.agents.voice.io import TextOutput
from livekit.agents.voice.speech_handle import SpeechHandle
from talksign import AsyncTalksign, TalksignError
from talksign.video import EchoFrameSource

from .log import logger

_TRACK_NAME = "talksign_avatar"


def _agent_identity(room: rtc.Room) -> str:
    """The agent participant's identity, without touching ``room.local_participant`` before the
    room is connected (that raises). Empty when not known yet; filled in once connected."""
    job_ctx = get_job_context(required=False)
    if job_ctx is not None:
        with contextlib.suppress(Exception):
            identity = job_ctx.token_claims().identity
            if identity:
                return identity
    if room.isconnected():
        return room.local_participant.identity
    return ""


def _session_started(session: AgentSession) -> bool:
    return bool(getattr(session, "_started", False))


async def _wait_connected(room: rtc.Room) -> None:
    if room.isconnected():
        return
    connected: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    def _on_state(state: rtc.ConnectionState.ValueType) -> None:
        if state == rtc.ConnectionState.CONN_CONNECTED and not connected.done():
            connected.set_result(None)

    room.on("connection_state_changed", _on_state)
    try:
        if not room.isconnected():
            await connected
    finally:
        room.off("connection_state_changed", _on_state)


class TalksignException(Exception):
    """Exception for Talksign errors"""


class _SigningTextOutput(TextOutput):
    """Forwards the agent's transcription unchanged and copies it to Echo."""

    def __init__(self, avatar: AvatarSession, *, next_in_chain: TextOutput | None) -> None:
        super().__init__(label="TalksignAvatar", next_in_chain=next_in_chain)
        self._avatar = avatar

    async def capture_text(self, text: str) -> None:
        self._avatar._push_text(text)
        if self.next_in_chain is not None:
            await self.next_in_chain.capture_text(text)

    def flush(self) -> None:
        self._avatar._flush()
        if self.next_in_chain is not None:
            self.next_in_chain.flush()


class AvatarSession(BaseAvatarSession):
    """A Talksign avatar session: an Echo 2.0 avatar that signs the agent's replies.

    The signing video is published as a camera track by the agent's own participant. The agent's
    reply text is taken from the session's transcription output; audio is left untouched.
    """

    def __init__(
        self,
        *,
        avatar_id: str = "arthur",
        sign_language: str = "asl",
        api_key: NotGivenOr[str | None] = NOT_GIVEN,
        base_url: NotGivenOr[str | None] = NOT_GIVEN,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
        client: AsyncTalksign | None = None,
        source_options: dict[str, Any] | None = None,
    ) -> None:
        """
        Args:
            avatar_id: Talksign avatar id, e.g. ``"arthur"``.
            sign_language: Sign language, e.g. ``"asl"``.
            api_key: Talksign API key. Defaults to the ``TALKSIGN_API_KEY`` environment variable.
            base_url: Talksign API base URL. Defaults to ``TALKSIGN_BASE_URL`` or the public API.
            width: Video width in pixels.
            height: Video height in pixels.
            fps: Video frame rate.
            client: An existing ``talksign.AsyncTalksign`` client (not closed by the session).
            source_options: Extra ``talksign.video.EchoFrameSource`` options (``crossfade_ms``...).
        """
        super().__init__()
        self._avatar_id = avatar_id
        self._sign_language = sign_language
        self._width, self._height, self._fps = int(width), int(height), float(fps)
        self._source_options = dict(source_options or {})
        if client is None:
            try:
                client = AsyncTalksign(
                    api_key=api_key if utils.is_given(api_key) else None,
                    base_url=base_url if utils.is_given(base_url) else None,
                )
            except TalksignError as e:
                raise TalksignException(str(e)) from e
            self._own_client = True
        else:
            self._own_client = False
        self._client = client
        self._source: EchoFrameSource | None = None
        self._video_source: rtc.VideoSource | None = None
        self._publication: rtc.LocalTrackPublication | None = None
        self._video_task: asyncio.Task[None] | None = None
        self._identity = ""
        self._text_out: _SigningTextOutput | None = None
        self._orig_tr_changed: Any = None
        self._session: AgentSession | None = None
        self._closed = False

    @property
    def avatar_identity(self) -> str:
        if not self._identity and self._room is not None and self._room.isconnected():
            self._identity = self._room.local_participant.identity
        return self._identity

    @property
    def provider(self) -> str:
        return "talksign"

    @property
    def is_signing(self) -> bool:
        """True while a sign is playing or queued."""
        return self._source is not None and self._source.is_signing

    async def start(self, agent_session: AgentSession, room: rtc.Room) -> None:
        # Works before the room is connected (the documented order is avatar.start() before
        # session.start(), which connects the room): the job token names the agent.
        self._identity = _agent_identity(room)
        self._source = EchoFrameSource.from_client(
            self._client,
            avatar=self._avatar_id,
            language=self._sign_language,
            width=self._width,
            height=self._height,
            fps=self._fps,
            **self._source_options,
        )
        self._source.start()  # idle lookup + download start before the room handshake
        await super().start(agent_session, room)
        self._session = agent_session

        self._video_source = rtc.VideoSource(self._width, self._height)
        self._attach_text_output(agent_session)
        agent_session.on("speech_created", self._on_speech_created)
        agent_session.on("agent_state_changed", self._on_agent_state_changed)
        self._video_task = asyncio.create_task(self._run(room), name="talksign_avatar_video")
        logger.debug("talksign avatar started", extra={"avatar": self._avatar_id})

    # -- text in ----------------------------------------------------------------------
    def _attach_text_output(self, session: AgentSession) -> None:
        """Puts our text output at the head of the transcription chain, and keeps it there when
        RoomIO (or anything else) replaces the transcription output later.

        Before the session has started there is usually no transcription output yet. Setting one
        then would make ``AgentSession.start`` turn RoomIO's text output off (room participants
        would lose transcripts), so we wait for RoomIO's output and wrap it. If the session starts
        without any transcription output, we attach on our own (see ``_on_agent_state_changed``).
        """
        output = session.output
        self._orig_tr_changed = output._transcription_changed

        def _changed() -> None:
            self._orig_tr_changed()
            if self._closed:
                return
            sink = output.transcription
            if isinstance(sink, _SigningTextOutput):
                return
            if sink is None and not _session_started(session):
                return  # wait for RoomIO's transcription output
            self._text_out = _SigningTextOutput(self, next_in_chain=sink)
            output.transcription = self._text_out

        output._transcription_changed = _changed
        _changed()

    def _on_agent_state_changed(self, _ev: Any) -> None:
        # The session has started: attach now if no transcription output appeared to wrap.
        self._attach_without_sink()

    def _attach_without_sink(self) -> None:
        """Attach with no downstream sink when the session has no transcription output.

        Safe from the first ``speech_created`` on: ``AgentSession.start`` decides on RoomIO's text
        output and sets RoomIO up before the agent activity (and its first reply) starts."""
        session = self._session
        if session is None or self._closed or self._text_out is not None:
            return
        if session.output.transcription is None:
            self._text_out = _SigningTextOutput(self, next_in_chain=None)
            session.output.transcription = self._text_out

    def _detach_text_output(self, session: AgentSession) -> None:
        output = session.output
        if self._orig_tr_changed is not None:
            output._transcription_changed = self._orig_tr_changed
            self._orig_tr_changed = None
        if self._text_out is not None and output.transcription is self._text_out:
            output.transcription = self._text_out.next_in_chain
        self._text_out = None

    def _push_text(self, text: str) -> None:
        if self._source is not None and text:
            self._source.push_text(text)

    def _flush(self) -> None:
        if self._source is not None:
            self._source.flush()

    def _on_speech_created(self, ev: SpeechCreatedEvent) -> None:
        # A greeting from on_enter can start before the session reports "started"; with no
        # transcription output (text_output=False) the reply would otherwise skip the avatar.
        self._attach_without_sink()
        ev.speech_handle.add_done_callback(self._on_speech_done)

    def _on_speech_done(self, handle: SpeechHandle) -> None:
        if self._source is None:
            return
        if handle.interrupted:
            self._source.interrupt()
        else:
            self._source.flush()

    # -- video out --------------------------------------------------------------------
    async def _run(self, room: rtc.Room) -> None:
        assert self._source is not None and self._video_source is not None
        try:
            await _wait_connected(room)  # avatar.start() may run before the room connects
            if not self._identity:
                self._identity = room.local_participant.identity
            track = rtc.LocalVideoTrack.create_video_track(_TRACK_NAME, self._video_source)
            options = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_CAMERA)
            self._publication = await room.local_participant.publish_track(track, options)
            async for image in self._source:
                frame = rtc.VideoFrame(
                    self._width, self._height, rtc.VideoBufferType.RGB24, image.tobytes()
                )
                self._video_source.capture_frame(frame)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("talksign avatar video stopped")

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        room = self._room
        if self._session is not None:
            self._session.off("speech_created", self._on_speech_created)
            self._session.off("agent_state_changed", self._on_agent_state_changed)
            self._detach_text_output(self._session)
            self._session = None
        if self._video_task is not None:
            await utils.aio.cancel_and_wait(self._video_task)
            self._video_task = None
        if self._source is not None:
            with contextlib.suppress(Exception):
                await self._source.aclose()
            self._source = None
        if room is not None and self._publication is not None and room.isconnected():
            with contextlib.suppress(Exception):
                await room.local_participant.unpublish_track(self._publication.sid)
        self._publication = None
        if self._video_source is not None:
            with contextlib.suppress(Exception):
                await self._video_source.aclose()
            self._video_source = None
        if self._own_client:
            with contextlib.suppress(Exception):
                await self._client.aclose()

        # The avatar is the agent's own participant: never let the base class remove it.
        if room is not None:
            room.off("connection_state_changed", self._on_connection_state_changed)
        self._room = None
        await super().aclose()
