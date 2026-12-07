from __future__ import annotations

import asyncio
import contextlib
import os
import time
from typing import Literal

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
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession, DataStreamAudioOutput
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF

from .api import CallyouraiAPI, CallyouraiAPIError, CallyouraiException
from .log import logger

SAMPLE_RATE = 16000
_AVATAR_IDENTITY = "callyourai-avatar"
_AVATAR_NAME = "Avatar"

MOOD_ATTRIBUTE = "callyourai.mood"
"""Agent participant attribute: the face for what the agent says next."""
ACTION_ATTRIBUTE = "callyourai.action"
"""Agent participant attribute ``<action>:<counter>``: a one-shot gesture."""
ACTIVE_AVATAR_ATTRIBUTE = "callyourai.avatar"
"""Agent participant attribute: identity of the avatar participant that speaks now."""

MOODS = (
    "neutral",
    "friendly",
    "happy",
    "laughing",
    "thoughtful",
    "empathetic",
    "surprised",
    "serious",
)
ACTIONS = (
    "wave",
    "thumbs_up",
    "explain_hands",
    "look_side",
    "tilt_smile",
    "laugh",
    "surprised",
    "angry",
)

# How long start() waits for a free avatar's video when the agent already speaks into the
# room itself. After that the agent starts with its own voice and the avatar takes over
# between two sentences once it is live.
_JOIN_GRACE_SECONDS = 4.0
# How long the avatar may be gone before the plugin asks for another rendering server
# (one that takes the session over on the API's own initiative usually rejoins sooner) ...
_RECOVER_GRACE_SECONDS = 3.0
# ... and how long it keeps asking while no server is free.
_RECOVER_GIVE_UP_SECONDS = 90.0
# Before switching to the HD avatar: time for viewers to receive its first frame ...
_UPGRADE_SETTLE_SECONDS = 1.0
# ... and the longest wait for a pause in the agent's speech before switching mid-sentence.
_PAUSE_WAIT_SECONDS = 30.0

EventTypes = Literal[
    "avatar_queued",
    "avatar_joined",
    "avatar_unavailable",
    "avatar_lost",
    "avatar_recovered",
    "avatar_recovery_failed",
    "avatar_upgrading",
    "avatar_upgraded",
    "avatar_upgrade_failed",
]


class AvatarSession(BaseAvatarSession[EventTypes]):
    """A callyour.ai avatar session: a photo-real face for your voice agent.

    The avatar joins the room as its own participant and publishes video and the agent's
    voice, lip-synced. Create avatars from one photo, or use a ready-made one, with the
    callyour.ai API (https://api.callyour.ai/llms.txt).

    Besides starting the session, the plugin:

    - recovers the avatar on another rendering server if the one it runs on fails mid-call
      (``avatar_lost``, ``avatar_recovered``, ``avatar_recovery_failed``);
    - with ``wait_seconds``, waits in a queue when every avatar is busy (``avatar_queued``,
      ``avatar_joined``, ``avatar_unavailable``). If the agent session already publishes its
      own audio, the agent talks voice-only while it waits;
    - with ``upgrade_to_hd=True``, starts on a normal avatar and switches to Live HD between
      two sentences once an HD server is ready (``avatar_upgrading``, ``avatar_upgraded``,
      ``avatar_upgrade_failed``). The HD avatar joins as ``<identity>-hd``; frontends should
      follow the agent's ``callyourai.avatar`` attribute.
    """

    def __init__(
        self,
        *,
        avatar_id: str,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_identity: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_name: NotGivenOr[str] = NOT_GIVEN,
        max_minutes: float | None = None,
        wait_seconds: int = 0,
        audio_while_waiting: bool = True,
        hd: bool = False,
        upgrade_to_hd: bool = False,
        upgrade_wait_seconds: int = 120,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """
        Args:
            avatar_id: the avatar to render.
            api_key: callyour.ai API key. Defaults to ``CALLYOURAI_API_KEY``.
            api_url: API base URL. Defaults to ``CALLYOURAI_API_URL`` or https://api.callyour.ai.
            avatar_participant_identity: identity of the avatar participant.
            avatar_participant_name: display name of the avatar participant.
            max_minutes: end the session after this many minutes.
            wait_seconds: how long to wait in the queue when every avatar is busy (0-120).
                0 fails at once with ``no_capacity``.
            audio_while_waiting: while queued, let an agent that already publishes its own
                audio keep talking voice-only until the avatar is live.
            hd: start on Live HD (sharper, more expensive).
            upgrade_to_hd: start on a normal avatar and move to Live HD mid-call.
            upgrade_wait_seconds: how long to wait for an HD server (0-120).
            conn_options: retry and timeout settings for the API.
            http_session: an existing aiohttp session for the API.
        """
        super().__init__()
        self._avatar_id = avatar_id
        self._api = CallyouraiAPI(
            api_key=api_key, api_url=api_url, conn_options=conn_options, session=http_session
        )
        self._identity = avatar_participant_identity or _AVATAR_IDENTITY
        self._name = avatar_participant_name or _AVATAR_NAME
        self._max_minutes = max_minutes
        self._wait_seconds = max(0, min(int(wait_seconds), 120))
        self._audio_while_waiting = audio_while_waiting
        self._hd = hd
        self._upgrade_to_hd = upgrade_to_hd and not hd
        self._upgrade_wait_seconds = max(0, min(int(upgrade_wait_seconds), 120))

        self._livekit_url = ""
        self._livekit_api_key: str | None = None
        self._livekit_api_secret: str | None = None
        self._audio: DataStreamAudioOutput | None = None
        self._closing = False
        self._actions = 0
        self._tasks: set[asyncio.Task[None]] = set()
        self._joining: asyncio.Task[None] | None = None
        self._recovering: asyncio.Task[None] | None = None
        self._upgrade_session_id: str | None = None
        self._session_id: str | None = None

    @property
    def avatar_identity(self) -> str:
        """Identity of the avatar participant that speaks now (changes on an upgrade to HD)."""
        return self._identity

    @property
    def provider(self) -> str:
        return "callyourai"

    @property
    def session_id(self) -> str | None:
        return self._session_id

    async def start(
        self,
        agent_session: AgentSession,
        room: rtc.Room,
        *,
        livekit_url: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_key: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_secret: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """Bring the avatar into ``room`` and route the agent's speech to it."""
        await super().start(agent_session, room)

        url = livekit_url or os.getenv("LIVEKIT_URL")
        if not url:
            raise CallyouraiException(
                "livekit_url must be set by arguments or the LIVEKIT_URL environment variable"
            )
        self._livekit_url = url
        self._livekit_api_key = livekit_api_key or None
        self._livekit_api_secret = livekit_api_secret or None

        answer = await self._api.create_session(
            avatar_id=self._avatar_id,
            livekit_url=url,
            livekit_token=await self._token(self._identity),
            max_minutes=self._max_minutes,
            wait_seconds=self._wait_seconds,
            hd=self._hd,
        )
        self._session_id = answer["session_id"]
        room.on("participant_disconnected", self._on_participant_disconnected)
        if self._upgrade_to_hd:
            self._spawn(self._upgrade())

        own_voice = self._audio_while_waiting and agent_session.output.audio is not None
        if answer.get("status") != "queued":
            if not own_voice or await self._wait_for_video(self._identity, _JOIN_GRACE_SECONDS):
                self._attach()
                return
            # a server has the session, but the avatar is still loading
            logger.info(
                "the avatar is still starting; the agent speaks with its own voice until it is live",
                extra={"session_id": self._session_id},
            )
            self._joining = self._spawn(self._join_when_ready())
            return

        logger.info(
            "all avatars are busy; waiting in the queue",
            extra={"session_id": self._session_id, "position": answer.get("queue_position")},
        )
        self.emit("avatar_queued", answer.get("queue_position"))
        if own_voice:
            self._joining = self._spawn(self._join_when_ready())
            return
        if not await self._wait_until_started(self._session_id, self._wait_seconds):
            raise CallyouraiAPIError(
                "no avatar came free within wait_seconds", status_code=503, code="no_capacity"
            )
        self._attach()

    async def set_mood(self, mood: str) -> None:
        """Set the face for what the agent says next, one of ``MOODS``."""
        if mood not in MOODS:
            raise ValueError(f"unknown mood {mood!r}; one of: {', '.join(MOODS)}")
        if self._room is not None:
            await self._room.local_participant.set_attributes({MOOD_ATTRIBUTE: mood})

    async def set_action(self, action: str) -> None:
        """Play a one-shot gesture, one of ``ACTIONS``.

        It shows about three seconds later, lasts a few seconds (also while the agent is
        silent), then the avatar returns to its mood. A gesture asked for while another one
        plays is dropped.
        """
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action!r}; one of: {', '.join(ACTIONS)}")
        if self._room is not None:
            self._actions += 1
            await self._room.local_participant.set_attributes(
                {ACTION_ATTRIBUTE: f"{action}:{self._actions}"}
            )

    async def aclose(self) -> None:
        """End the avatar session. Called on job shutdown."""
        if self._closing:
            return
        self._closing = True
        if self._room is not None:
            self._room.off("participant_disconnected", self._on_participant_disconnected)
        await utils.aio.cancel_and_wait(*self._tasks)
        for session_id in (self._upgrade_session_id, self._session_id):
            if session_id is not None:
                try:
                    await self._api.end_session(session_id)
                except Exception as e:
                    logger.warning(
                        "could not end the avatar session",
                        extra={"session_id": session_id, "lk.pii.error": str(e)},
                    )
        self._upgrade_session_id = self._session_id = None
        await super().aclose()

    def _spawn(self, coro: object) -> asyncio.Task[None]:
        task: asyncio.Task[None] = asyncio.create_task(coro)  # type: ignore[arg-type]
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _token(self, identity: str) -> str:
        """A join token for an avatar participant, fresh for every server that takes the session."""
        assert self._room is not None
        grants = api.VideoGrants(room_join=True, room=self._room.name)
        # the avatar's tracks count as the agent's own for the user's client
        job_ctx = get_job_context()
        attributes = {ATTRIBUTE_PUBLISH_ON_BEHALF: job_ctx.local_participant_identity}
        return await job_ctx.create_participant_token(
            kind="agent",
            identity=identity,
            name=self._name,
            grants=grants,
            attributes=attributes,
            api_key=self._livekit_api_key,
            api_secret=self._livekit_api_secret,
        )

    def _attach(self) -> None:
        """Route the agent's speech to the avatar participant that speaks now."""
        assert self._room is not None and self._agent_session is not None
        self._audio = DataStreamAudioOutput(
            room=self._room,
            destination_identity=self._identity,
            sample_rate=SAMPLE_RATE,
            wait_remote_track=rtc.TrackKind.KIND_VIDEO,
        )
        if self._agent_session.output.audio is None:
            self._agent_session.output.audio = self._audio
        else:
            # keep wrappers such as the transcript synchronizer; swap only the sink
            self._agent_session.output.replace_audio_tail(self._audio)
        self._spawn(self._announce_active())

    async def _announce_active(self) -> None:
        # start() may run before the agent has joined the room
        deadline = time.monotonic() + 30
        while self._room is not None and not self._room.isconnected():
            if self._closing or time.monotonic() >= deadline:
                return
            await asyncio.sleep(0.1)
        if self._room is None:
            return
        try:
            await self._room.local_participant.set_attributes(
                {ACTIVE_AVATAR_ATTRIBUTE: self._identity}
            )
        except Exception as e:  # only a hint for frontends
            logger.debug(
                "could not set the active avatar attribute", extra={"lk.pii.error": str(e)}
            )

    async def _wait_until_started(
        self, session_id: str | None, wait_seconds: int, *, live: bool = False
    ) -> bool:
        """Poll a queued session until a server has it (with ``live``: until it is live)."""
        deadline = time.monotonic() + wait_seconds + 30
        wanted = ("live",) if live else ("starting", "live")
        while not self._closing and session_id is not None and time.monotonic() < deadline:
            status = (await self._api.get_session(session_id)).get("status")
            if status in wanted:
                return True
            if status == "ended":
                return False
            await asyncio.sleep(2)
        return False

    def _has_video(self, identity: str) -> bool:
        participant = self._room.remote_participants.get(identity) if self._room else None
        return participant is not None and any(
            pub.kind == rtc.TrackKind.KIND_VIDEO for pub in participant.track_publications.values()
        )

    async def _wait_for_video(self, identity: str, timeout: float) -> bool:
        """Wait until ``identity`` is in the room and publishes video."""
        deadline = time.monotonic() + timeout
        while not self._closing and time.monotonic() < deadline:
            if self._has_video(identity):
                return True
            await asyncio.sleep(0.1)
        return False

    async def _wait_for_pause(self) -> bool:
        """Wait until the agent is not speaking. False if it talked through the whole wait."""
        deadline = time.monotonic() + _PAUSE_WAIT_SECONDS
        while getattr(self._agent_session, "agent_state", None) == "speaking":
            if self._closing or time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.05)
        return True

    async def _join_when_ready(self) -> None:
        try:
            cut = False
            arrived = await self._wait_until_started(
                self._session_id, self._wait_seconds, live=True
            ) and await self._wait_for_video(self._identity, 20)
            if arrived:
                # what the agent is saying right now is finished in its own voice
                cut = not await self._wait_for_pause()
                arrived = self._has_video(self._identity)  # it may have left meanwhile
            if arrived:
                self._attach()
                logger.info(
                    "avatar joined; the agent's speech goes to it now",
                    extra={"session_id": self._session_id, "mid_sentence": cut},
                )
                self.emit("avatar_joined")
            else:
                logger.warning(
                    "the avatar did not arrive; the agent stays voice-only",
                    extra={"session_id": self._session_id},
                )
                # the agent's own voice stays in place; a session without video is not kept.
                # Its id is dropped only once the API has ended it, so aclose() can still do so.
                if self._session_id is not None and not self._closing:
                    with contextlib.suppress(Exception):
                        await self._api.end_session(self._session_id)
                        self._session_id = None
                self.emit("avatar_unavailable")
        except asyncio.CancelledError:
            raise
        except Exception as e:  # the call goes on voice-only
            logger.error("waiting for the avatar failed", extra={"lk.pii.error": str(e)})
            self.emit("avatar_unavailable")

    async def _upgrade(self) -> None:
        """Bring in the HD avatar next to the normal one, then switch the agent's speech to it."""
        hd_identity = f"{self._identity}-hd"
        old_id = self._session_id
        self.emit("avatar_upgrading")
        try:
            answer = await self._api.create_session(
                avatar_id=self._avatar_id,
                livekit_url=self._livekit_url,
                livekit_token=await self._token(hd_identity),
                max_minutes=self._max_minutes,
                wait_seconds=self._upgrade_wait_seconds,
                upgrade_from=old_id,
            )
            self._upgrade_session_id = answer["session_id"]
            live = await self._wait_until_started(
                self._upgrade_session_id, self._upgrade_wait_seconds, live=True
            ) and await self._wait_for_video(hd_identity, 20)
            if not live:
                raise CallyouraiAPIError(
                    "no Live HD server came free in time", status_code=503, code="no_capacity"
                )
            # the normal avatar must be the one speaking by now (a queued start may still wait)
            if self._joining is not None:
                await asyncio.shield(self._joining)
            await asyncio.sleep(_UPGRADE_SETTLE_SECONDS)
            paused = await self._wait_for_pause()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # the call goes on with the normal avatar
            logger.warning(
                "upgrade to Live HD failed; staying on the normal avatar",
                extra={"session_id": old_id, "lk.pii.error": str(e)},
            )
            if self._upgrade_session_id is not None:
                with contextlib.suppress(Exception):
                    await self._api.end_session(self._upgrade_session_id)
                    self._upgrade_session_id = None
            self.emit("avatar_upgrade_failed", e)
            return

        old_audio = self._audio
        self._identity, self._session_id = hd_identity, self._upgrade_session_id
        self._upgrade_session_id = None
        if old_audio is not None and not paused:
            old_audio.clear_buffer()  # no pause came: the rest of this sentence is cut
        self._attach()
        logger.info(
            "upgraded to Live HD; the agent's speech goes to the HD avatar now",
            extra={"session_id": self._session_id, "replaced": old_id},
        )
        if old_id is not None:
            try:
                await self._api.end_session(old_id)
            except Exception as e:  # it is billed no further either way
                logger.warning(
                    "could not end the replaced session",
                    extra={"session_id": old_id, "lk.pii.error": str(e)},
                )
        self.emit("avatar_upgraded")

    def _on_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        if participant.identity != self._identity or self._closing or self._session_id is None:
            return
        if self._room is None or not self._room.isconnected():
            return
        if self._audio is None:
            return  # the avatar never got the agent's speech (it did not arrive): nothing to recover
        if self._recovering is None or self._recovering.done():
            self._recovering = self._spawn(self._recover())

    async def _recover(self) -> None:
        """The avatar left the room on its own: get it back on another server."""
        logger.warning(
            "avatar left the room unexpectedly; asking for another server",
            extra={"session_id": self._session_id},
        )
        self.emit("avatar_lost")
        if self._audio is not None:
            # what was sent to the old avatar will never play: let the agent's turn finish
            self._audio.flush()
            self._audio.clear_buffer()
            # A fresh output holds what the agent says from now on until the avatar is back
            # and publishes video, instead of sending it to a participant that is gone.
            self._attach()
        await asyncio.sleep(_RECOVER_GRACE_SECONDS)
        give_up = time.monotonic() + _RECOVER_GIVE_UP_SECONDS
        while not self._closing and self._session_id is not None and self._room is not None:
            if self._identity in self._room.remote_participants:
                break  # the API already moved it
            try:
                answer = await self._api.recover_session(
                    self._session_id,
                    livekit_url=self._livekit_url,
                    livekit_token=await self._token(self._identity),
                )
            except CallyouraiAPIError as e:
                if e.code == "no_capacity" and time.monotonic() < give_up:
                    await asyncio.sleep(5)
                    continue
                logger.error(
                    "avatar could not be recovered",
                    extra={"session_id": self._session_id, "lk.pii.error": str(e)},
                )
                self.emit("avatar_recovery_failed", e)
                return
            except APIConnectionError as e:
                if time.monotonic() < give_up:
                    await asyncio.sleep(2)
                    continue
                self.emit("avatar_recovery_failed", e)
                return
            if answer.get("status") == "ended":
                logger.info(
                    "avatar session is over; not recovering", extra={"session_id": self._session_id}
                )
                self.emit("avatar_recovery_failed", None)
                return
            break
        else:
            return
        logger.info(
            "avatar is being put back on another server", extra={"session_id": self._session_id}
        )
        self.emit("avatar_recovered")
