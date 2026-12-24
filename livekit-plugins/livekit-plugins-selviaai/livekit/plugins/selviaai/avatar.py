# Copyright 2026 Selvia AI Inc.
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
import os
from typing import Any, Literal

import aiohttp

from livekit import api, rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    AgentSession,
    APIConnectOptions,
    NotGivenOr,
    get_job_context,
    utils,
)
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession
from livekit.agents.voice.io import AudioOutput
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF, _ParticipantAudioOutput

from ._speech import SelviaAIAudioOutput, SpeechNotes, TranscriptTap
from .api import DEFAULT_API_URL, SelviaAIAPI
from .errors import SelviaAIException
from .log import logger
from .types import EXPRESSIONS, Expression

_AVATAR_AGENT_IDENTITY = "selviaai-avatar-agent"
_AVATAR_AGENT_NAME = "selviaai-avatar-agent"

# How long aclose() waits for a start that is still on its way; a job has 10 seconds to shut down.
_CLOSE_TIMEOUT = 4.0
# An ended session has its reason written down a moment after the avatar has left the room.
_REASON_DELAY = 2.0
# How long a reply that was cut off gets to finish.
_REPLY_TIMEOUT = 3.0


class AvatarSession(BaseAvatarSession):
    """A Selvia AI avatar that speaks for your agent.

    Args:
        agent_id: The id of your avatar, from the Selvia AI console or ``GET /v1/agent/list``.
        avatar_id: Another face for this session only (``GET /v1/catalog/faces``).
        look: Another studio look for this session only: any of ``backdrop``, ``cameras``,
            ``camera`` and ``face_light``.
        external_user_id: Your own id for the visitor, given back in the session's record.
        external_session_id: Your own id for this session, given back in the same way.
        api_key: Your Selvia AI API key; ``SELVIAAI_API_KEY`` if not given.
        api_url: ``SELVIAAI_API_URL``, or our public address, if not given.
        avatar_participant_identity: The avatar's identity in the room.
        avatar_participant_name: The avatar's display name in the room.
    """

    def __init__(
        self,
        *,
        agent_id: int,
        avatar_id: NotGivenOr[str] = NOT_GIVEN,
        look: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
        external_user_id: NotGivenOr[str] = NOT_GIVEN,
        external_session_id: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_identity: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_name: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        super().__init__()
        self._request: dict[str, Any] = {"agent_id": agent_id, "mode": "render"}
        for name, value in (
            ("avatar_id", avatar_id),
            ("look", look),
            ("external_user_id", external_user_id),
            ("external_session_id", external_session_id),
        ):
            if utils.is_given(value):
                self._request[name] = value

        api_key_val = api_key or os.getenv("SELVIAAI_API_KEY")
        if not api_key_val:
            raise SelviaAIException(
                "SELVIAAI_API_KEY must be set by arguments or environment variables"
            )
        self._api_key = api_key_val
        self._api_url = api_url or os.getenv("SELVIAAI_API_URL") or DEFAULT_API_URL
        self._conn_options = conn_options
        self._avatar_participant_identity = avatar_participant_identity or _AVATAR_AGENT_IDENTITY
        self._avatar_participant_name = avatar_participant_name or _AVATAR_AGENT_NAME

        self.session_id: str | None = None
        self._start_atask: asyncio.Task[None] | None = None
        self._closed = asyncio.Event()
        self._stop_atask: asyncio.Task[None] | None = None
        self._notes: SpeechNotes | None = None
        self._tapped: AgentSession | None = None
        self._close_atask: asyncio.Task[None] | None = None
        self._left_atask: asyncio.Task[None] | None = None
        self._output: SelviaAIAudioOutput | None = None
        self._cut_off: asyncio.Event | None = None
        self._agent_voice: AudioOutput | None = None
        self._agent_voice_atask: asyncio.Task[None] | None = None
        self._agent_closed = False

    @property
    def avatar_identity(self) -> str:
        return self._avatar_participant_identity

    @property
    def provider(self) -> str:
        return "selviaai"

    async def start(
        self,
        agent_session: AgentSession,
        room: rtc.Room,
        *,
        livekit_url: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_key: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_secret: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """Bring the avatar into the room. Call it before ``AgentSession.start()``.

        Raises:
            SelviaAIException: The avatar couldn't start; ``code`` says why.
        """
        await super().start(agent_session, room)
        # the agent can also close while the avatar is still starting
        self._tapped = agent_session
        agent_session.on("close", self._on_agent_session_close)
        try:
            livekit_url = livekit_url or (os.getenv("LIVEKIT_URL") or NOT_GIVEN)
            if not livekit_url:
                raise SelviaAIException(
                    "livekit_url must be set by arguments or environment variables"
                )
            livekit_token = await self._create_token(
                room, api_key=livekit_api_key or None, api_secret=livekit_api_secret or None
            )
            if self._closed.is_set():
                raise SelviaAIException("the avatar session is closed", code="closed")
            # A task of its own: a request that is on its way can't be taken back. If start() is
            # cancelled it still gets its answer, and the session it opened is ended.
            self._start_atask = asyncio.create_task(
                self._start_session({"url": livekit_url, "token": livekit_token})
            )
            await asyncio.shield(self._start_atask)
            if self._closed.is_set():
                raise SelviaAIException("closed while the avatar was starting", code="closed")
        except BaseException:
            await self.aclose()
            raise

        self._notes = SpeechNotes(room, destination_identity=self._avatar_participant_identity)
        self._output = SelviaAIAudioOutput(
            room,
            destination_identity=self._avatar_participant_identity,
            notes=self._notes,
        )
        # None when the avatar starts first, as it should: then the agent has no track of its own
        self._agent_voice = _tail(agent_session.output.audio)
        agent_session.output.replace_audio_tail(self._output)
        # The transcript output exists only once AgentSession.start() has made it, and setting one
        # before would replace it. Both events come before a reply's first text.
        agent_session.on("agent_state_changed", self._tap_transcript)
        agent_session.on("speech_created", self._tap_transcript)
        self._tap_transcript()
        room.on("participant_disconnected", self._on_participant_disconnected)

    async def _create_token(
        self, room: rtc.Room, *, api_key: str | None, api_secret: str | None
    ) -> str:
        """The avatar's own token for this room; the LiveKit secret itself never leaves the agent."""
        job_ctx = get_job_context()
        return await job_ctx.create_participant_token(
            kind="agent",
            identity=self._avatar_participant_identity,
            name=self._avatar_participant_name,
            grants=api.VideoGrants(
                room_join=True, room=room.name, can_publish=True, can_subscribe=True
            ),
            # the avatar publishes its video and sound on behalf of your agent
            attributes={ATTRIBUTE_PUBLISH_ON_BEHALF: job_ctx.local_participant_identity},
            api_key=api_key,
            api_secret=api_secret,
        )

    async def _start_session(self, livekit: dict[str, str]) -> None:
        async with aiohttp.ClientSession() as http_session:
            started = await self._api(http_session).start_session(
                {**self._request, "livekit": livekit}, closed=self._closed
            )
        self.session_id = started["session_id"]
        logger.debug("avatar session started", extra={"session_id": self.session_id})
        if self._closed.is_set():
            await self._stop_session()

    def _tap_transcript(self, _: Any = None) -> None:
        if self._tapped is None or self._notes is None:
            return
        output = self._tapped.output
        if output.transcription is not None and not isinstance(output.transcription, TranscriptTap):
            output.transcription = TranscriptTap(self._notes, next_in_chain=output.transcription)

    async def set_expression(self, expression: Expression, *, intensity: float = 0.6) -> None:
        """Show an expression from now on, for the sentence the avatar is saying.

        You rarely need it: the avatar's face follows the agent's words by itself. This one wins
        over what the words suggest.

        Args:
            expression: One of :data:`EXPRESSIONS`; any other name is ignored with a warning.
            intensity: 0 to 1.
        """
        if expression not in EXPRESSIONS:
            logger.warning(
                "ignored an expression the avatar doesn't have",
                extra={"expression": expression, "expressions": ", ".join(EXPRESSIONS)},
            )
        elif self._notes is None:
            logger.warning("set_expression() called before start()")
        else:
            self._notes.cue(expression, min(1.0, max(0.0, intensity)))

    async def set_stage(
        self,
        *,
        camera: NotGivenOr[Literal["far", "mid", "close", "auto"]] = NOT_GIVEN,
        backdrop: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """Cut to another camera, or change the backdrop, while the avatar is live.

        Args:
            camera: ``far``, ``mid`` or ``close`` stays until you send ``auto``.
            backdrop: One of ``GET /v1/catalog/backdrops``.
        """
        if self.session_id is None:
            raise SelviaAIException("set_stage() called before start()")
        change = {
            name: value
            for name, value in (("camera", camera), ("backdrop", backdrop))
            if utils.is_given(value)
        }
        async with aiohttp.ClientSession() as http_session:
            await self._api(http_session).change_stage(self.session_id, change)

    async def aclose(self) -> None:
        """End the avatar's session, and with it its billing. An agent that stays in the room goes on
        with its own voice."""
        self._closed.set()
        self._cut_off_reply()
        # Not awaited yet: the agent's next reply must not go to an avatar that is on its way out.
        stop = asyncio.create_task(self._stop())
        if self._room is not None:
            self._room.off("participant_disconnected", self._on_participant_disconnected)
        if self._left_atask is not None:
            await utils.aio.cancel_and_wait(self._left_atask)
        await self._release_agent()
        await stop
        if self._tapped is not None:
            self._tapped.off("close", self._on_agent_session_close)
            self._tapped = None
        if self._notes is not None:
            await self._notes.aclose()
        await super().aclose()

    async def _release_agent(self) -> None:
        """Take the avatar out of the agent's sound and text; the agent is heard in the room again."""
        agent, output = self._tapped, self._output
        if agent is None:
            return
        agent.off("agent_state_changed", self._tap_transcript)
        agent.off("speech_created", self._tap_transcript)
        if self._cut_off is not None:
            # The reply must be over before the switch: the new output would never report the end of
            # a reply it got no sound of, and the agent would wait for it. Another text output in the
            # middle of it would lose what was said so far.
            try:
                await asyncio.wait_for(self._cut_off.wait(), _REPLY_TIMEOUT)
            except asyncio.TimeoutError:
                logger.warning("the reply that lost its avatar did not end in time")
        if isinstance(agent.output.transcription, TranscriptTap):
            agent.output.transcription = agent.output.transcription.next_in_chain
        if output is None or not self._speaks_through(output):
            return
        if self._agent_voice is None:
            assert self._room is not None
            voice = _ParticipantAudioOutput(
                self._room,
                sample_rate=24000,
                num_channels=1,
                track_publish_options=rtc.TrackPublishOptions(
                    source=rtc.TrackSource.SOURCE_MICROPHONE
                ),
            )
            # not awaited: it is over only once somebody has subscribed to the track
            self._agent_voice_atask = asyncio.create_task(voice.start())
            self._agent_voice = voice
            agent.once("close", self._close_agent_voice)
        agent.output.replace_audio_tail(self._agent_voice)
        self._output = None  # only now: aclose() may take over from a switch that is still waiting

    def _cut_off_reply(self) -> None:
        """End the reply the avatar is saying, and only that one: replies queued behind it stay.

        The sound the avatar had received ahead goes with it, so the rest would come with a gap.
        Called at once when the avatar leaves, or the agent would count the reply as fully heard.
        """
        agent, output = self._tapped, self._output
        if self._cut_off is not None or agent is None or output is None:
            return
        reply = agent.current_speech
        # with its sound turned off, an agent is also "speaking" while it writes
        speaking = agent.agent_state == "speaking" and agent.output.audio_enabled
        if reply is not None and self._speaks_through(output) and (output.in_reply or speaking):
            over = self._cut_off = asyncio.Event()
            reply.add_done_callback(lambda _: over.set())
            reply.interrupt(force=True)

    def _speaks_through(self, output: AudioOutput) -> bool:
        """Whether the agent is still there and the app hasn't set another output since."""
        return (
            not self._agent_closed
            and self._room is not None
            and self._room.isconnected()
            and self._tapped is not None
            and _tail(self._tapped.output.audio) is output
        )

    def _close_agent_voice(self, _: Any) -> None:
        async def close(voice: _ParticipantAudioOutput, start: asyncio.Task[None]) -> None:
            await utils.aio.cancel_and_wait(start)
            await voice.aclose()

        assert isinstance(self._agent_voice, _ParticipantAudioOutput)
        assert self._agent_voice_atask is not None
        self._agent_voice_atask = asyncio.create_task(
            close(self._agent_voice, self._agent_voice_atask)
        )

    def _on_agent_session_close(self, _: Any) -> None:
        # the job may stay in the room for a while; an avatar without an agent has nothing to say
        self._agent_closed = True
        self._close_atask = asyncio.create_task(self._stop())

    def _on_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        if participant.identity == self._avatar_participant_identity and not self._closed.is_set():
            self._cut_off_reply()
            self._left_atask = asyncio.create_task(self._go_on_without_avatar())

    async def _go_on_without_avatar(self) -> None:
        """The avatar left before the agent did, for example at a free account's time limit."""
        assert self.session_id is not None
        await self._release_agent()
        reason = None
        await asyncio.sleep(_REASON_DELAY)
        try:
            async with aiohttp.ClientSession() as http_session:
                session = await self._api(http_session).get_session(self.session_id)
            reason = session.get("end_reason")
        except SelviaAIException as e:
            logger.debug("could not ask why the avatar session ended", exc_info=e)
        logger.warning(
            "the avatar has left the room, the agent goes on with its voice only",
            extra={"session_id": self.session_id, "reason": reason},
        )

    async def _stop(self) -> None:
        self._closed.set()
        if self._start_atask is not None:
            # when its answer comes later than this, the start ends its session itself
            done, _ = await asyncio.wait({self._start_atask}, timeout=_CLOSE_TIMEOUT)
            if done and not self._start_atask.cancelled():
                self._start_atask.exception()  # start() has raised it, unless it was cancelled
        await self._stop_session()

    async def _stop_session(self) -> None:
        if self.session_id is None:
            return
        if self._stop_atask is None:
            self._stop_atask = asyncio.create_task(self._request_stop(self.session_id))
        await asyncio.shield(self._stop_atask)

    async def _request_stop(self, session_id: str) -> None:
        try:
            async with aiohttp.ClientSession() as http_session:
                await self._api(http_session).stop_session(session_id)
        except SelviaAIException as e:
            # it also ends by itself, about 15 seconds after the agent or the visitor has left
            logger.warning("could not stop the avatar session", exc_info=e)

    def _api(self, http_session: aiohttp.ClientSession) -> SelviaAIAPI:
        return SelviaAIAPI(
            api_key=self._api_key,
            api_url=self._api_url,
            session=http_session,
            conn_options=self._conn_options,
        )


def _tail(output: AudioOutput | None) -> AudioOutput | None:
    """Where the sound finally goes, below what LiveKit wraps around it."""
    while output is not None and output.next_in_chain is not None:
        output = output.next_in_chain
    return output
