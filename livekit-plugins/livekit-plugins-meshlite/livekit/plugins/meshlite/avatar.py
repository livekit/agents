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
"""MeshLite avatar for LiveKit Agents.

The MeshLite face is drawn on the visitor's own device, by the MeshLite web
SDK in the visitor's page. There is no avatar participant and no video track.

What the agent does (:class:`AvatarSession`):

1. **Starts the MeshLite session.** With the workspace secret key
   (``MESHLITE_API_KEY``), the agent creates the face session on the MeshLite
   control plane (``audio: "livekit"``). The session token is short-lived,
   single-use and bound to the website origin set in the agent configuration
   (``MESHLITE_ORIGIN``, authorized in the MeshLite console) and to the
   publishable key; the page can only open it from that origin.
2. **Hands it to the visitor page only.** The page asks for it with the RPC
   ``meshlite.session_token``. The agent answers the visitor participant
   only (caller identity set by the LiveKit server), one request at a time,
   with a cap per session.
3. **Routes its voice to the page** with the avatar data-stream protocol
   (``lk.audio_stream`` + ``lk.clear_buffer`` / ``lk.playback_*`` RPCs), as
   the other avatar plugins do between the agent and their avatar worker.
4. **Keeps the lips in the agent's language.** After each reply whose
   language is clear, RPC ``meshlite.set_language`` so the lips follow the
   language the agent really speaks.
"""

from __future__ import annotations

import asyncio
import json
import os
import time

import aiohttp

from livekit import rtc
from livekit.agents import AgentSession, ConversationItemAddedEvent, utils
from livekit.agents.metrics.base import AvatarMetrics, Metadata
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession, DataStreamAudioOutput

from .api import (
    DEFAULT_API_URL,
    MeshLiteError,
    create_client_session,
    normalize_api_url,
    normalize_origin,
)
from .languages import lip_language_of, spoken_language_of
from .log import logger

DEFAULT_SAMPLE_RATE = 24000
_MIN_SAMPLE_RATE = 8000
_MAX_SAMPLE_RATE = 48000

SESSION_TOKEN_RPC = "meshlite.session_token"
SET_LANGUAGE_RPC = "meshlite.set_language"
_SET_LANGUAGE_TIMEOUT = 5.0
_LIPS_KEPT = "the avatar speaks this language with its current lips"

# RPC error codes returned to the page (application range, outside 1xxx).
SESSION_FAILED_ERROR = 2001  # refused (not the visitor, or MeshLite said no)
SESSION_BUSY_ERROR = 2002  # retry in a moment
SESSION_LIMIT_ERROR = 2003  # no more sessions for this conversation

DEFAULT_MAX_SESSION_TOKENS = 10
_TOKEN_MIN_INTERVAL = 1.0
_HTTP_TIMEOUT = 8.0

# Reserved identity: MeshLite never joins the room. Reporting a name that no
# participant uses keeps the base cleanup from ever removing the visitor.
_AVATAR_IDENTITY = "meshlite-avatar"


class AvatarSession(BaseAvatarSession):
    """A MeshLite avatar session, drawn on the visitor's device.

    Call :meth:`start` after ``await ctx.connect()`` and **before**
    ``await session.start(...)``.

    Args:
        api_key: MeshLite secret key (``ml_sk_...``). Defaults to
            ``MESHLITE_API_KEY``. Stays in the agent; never sent to the room.
        publishable_key: MeshLite publishable key (``ml_pk_...``), the one the
            page mounts the face with. Defaults to ``MESHLITE_PUBLISHABLE_KEY``.
        origin: origin of the website that shows the face, exactly as
            authorized in the MeshLite console (``https://www.example.com``).
            Defaults to ``MESHLITE_ORIGIN``. Set by you, never read from the
            room.
        avatar_id: MeshLite avatar to show. Defaults to ``MESHLITE_AVATAR_ID``,
            else the workspace default avatar.
        language: language the agent starts in, in any format
            :class:`LanguageCode` accepts (``"en"``, ``"en-US"``, ``"french"``,
            ``"zh"``). Any language works. When the lips stay as they are in this
            language, ``follow_language`` pauses until :meth:`set_language` changes them.
        visitor_identity: identity of the browser participant whose page shows
            the face. When omitted, the first standard (non-agent, non-SIP)
            remote participant. If callers can also join by phone, pass the same identity
            here and as ``participant_identity`` in the room options of ``session.start()``.
        sample_rate: PCM rate sent to the page. 24 kHz matches the engine.
        clear_buffer_timeout: seconds to wait for the page to confirm an
            interruption before the speech is considered stopped.
        follow_language: after each reply, tell the page the language the
            agent spoke (when it is clear) so the lips follow a conversation
            that changes language.
        max_session_tokens: how many times the visitor page may ask for a
            session token during this session (first start, reloads and
            retries). Failed attempts count too.
        api_url: MeshLite control plane. Defaults to ``MESHLITE_API_URL``,
            else ``https://console.meshlite.io``.
        http_session: optional ``aiohttp.ClientSession``; by default the job's
            shared session.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        publishable_key: str | None = None,
        origin: str | None = None,
        avatar_id: str | None = None,
        language: str | None = None,
        visitor_identity: str | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        clear_buffer_timeout: float | None = 2.0,
        follow_language: bool = True,
        max_session_tokens: int = DEFAULT_MAX_SESSION_TOKENS,
        api_url: str | None = None,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        super().__init__()
        api_key = (api_key or os.getenv("MESHLITE_API_KEY") or "").strip()
        publishable_key = (publishable_key or os.getenv("MESHLITE_PUBLISHABLE_KEY") or "").strip()
        origin = origin or os.getenv("MESHLITE_ORIGIN")
        avatar_id = avatar_id or os.getenv("MESHLITE_AVATAR_ID") or None
        api_url = api_url or os.getenv("MESHLITE_API_URL") or DEFAULT_API_URL
        if not api_key:
            raise ValueError("MESHLITE_API_KEY must be set by argument or environment variable")
        if not publishable_key:
            raise ValueError(
                "MESHLITE_PUBLISHABLE_KEY must be set by argument or environment variable"
            )
        if api_key == publishable_key:
            raise ValueError("api_key must be the secret key, not the publishable key")
        if not origin:
            raise ValueError(
                "MESHLITE_ORIGIN must be set: the website origin authorized in the MeshLite console"
            )
        if language is not None:
            lip_language = lip_language_of(language)
            if lip_language is None:
                logger.info(_LIPS_KEPT, extra={"language": language})
        else:
            lip_language = None
        if visitor_identity is not None and (
            not isinstance(visitor_identity, str) or not visitor_identity.strip()
        ):
            raise ValueError("visitor_identity must be a non-empty string")
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, int)
            or not _MIN_SAMPLE_RATE <= sample_rate <= _MAX_SAMPLE_RATE
        ):
            raise ValueError(
                f"sample_rate must be an integer between {_MIN_SAMPLE_RATE} and {_MAX_SAMPLE_RATE}"
            )
        if clear_buffer_timeout is not None and not clear_buffer_timeout >= 0:
            raise ValueError("clear_buffer_timeout must be >= 0 or None")
        if (
            isinstance(max_session_tokens, bool)
            or not isinstance(max_session_tokens, int)
            or max_session_tokens < 1
        ):
            raise ValueError("max_session_tokens must be a positive integer")

        self._api_key = api_key
        self._publishable_key = publishable_key
        self._origin = normalize_origin(origin)
        self._api_url = normalize_api_url(api_url)
        self._avatar_id = avatar_id
        self._start_language = lip_language
        self._visitor_identity = visitor_identity
        self._sample_rate = sample_rate
        self._clear_buffer_timeout = clear_buffer_timeout
        self._follow_language = bool(follow_language)
        self._max_session_tokens = max_session_tokens
        self._http_session = http_session
        self._own_http_session: aiohttp.ClientSession | None = None

        self._starting = False
        self._started = False
        self._closed = False
        self._language: str | None = lip_language
        # The declared language keeps the current lips, so the replies must not
        # change them.
        self._follow_paused = language is not None and lip_language is None
        self._language_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[None]] = set()
        self._token_busy = False
        self._token_attempts = 0
        self._last_token_at = 0.0
        self._session_handed: asyncio.Event = asyncio.Event()

    @property
    def provider(self) -> str:
        return "meshlite"

    @property
    def avatar_identity(self) -> str:
        """Reserved identity, never used by a participant.

        The face is drawn in the visitor's page: MeshLite adds no participant
        to the room, so there is nothing to remove when the session closes.
        """
        return _AVATAR_IDENTITY

    @property
    def visitor_identity(self) -> str | None:
        """Identity of the participant whose page shows the face (known after start)."""
        return self._visitor_identity

    async def start(self, agent_session: AgentSession, room: rtc.Room) -> None:
        if self._closed:
            raise RuntimeError("this MeshLite AvatarSession is closed")
        if self._starting or self._started:
            raise RuntimeError("MeshLite AvatarSession.start() can only be called once")
        self._starting = True
        try:
            if not room.isconnected():
                raise RuntimeError(
                    "connect to the room (await ctx.connect()) before starting the MeshLite avatar"
                )
            identity = self._visitor_identity
            if identity is None:
                logger.debug("waiting for the visitor participant")
                participant = await utils.wait_for_participant(
                    room, kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD
                )
                identity = participant.identity
            if self._closed:
                raise RuntimeError("this MeshLite AvatarSession was closed while starting")
            self._visitor_identity = identity

            await super().start(agent_session, room)

            room.local_participant.register_rpc_method(SESSION_TOKEN_RPC, self._on_session_token)

            output = DataStreamAudioOutput(
                room,
                destination_identity=identity,
                sample_rate=self._sample_rate,
                clear_buffer_timeout=self._clear_buffer_timeout,
                # the page reports when the face really starts speaking
                wait_playback_start=True,
            )
            agent_session.output.replace_audio_tail(output)

            if self._follow_language:
                agent_session.on("conversation_item_added", self._on_reply_language)
            self._started = True
            logger.debug(
                "MeshLite avatar ready for the visitor page",
                extra={"visitor_identity": identity, "origin": self._origin},
            )
        finally:
            self._starting = False

    async def aclose(self) -> None:
        """Stop offering sessions and following the language.

        The visitor stays in the room and the audio output stays in place: what the agent
        says next still goes to the page. Set ``session.output.audio`` to send it elsewhere.
        """
        if self._closed:
            return
        self._closed = True
        room, session = self._room, self._agent_session
        if room is not None and self._started:
            local = room.local_participant
            # Another avatar may have started in this room since: leave its handler.
            if local._rpc_handlers.get(SESSION_TOKEN_RPC) == self._on_session_token:
                local.unregister_rpc_method(SESSION_TOKEN_RPC)
        if session is not None and self._follow_language and self._started:
            session.off("conversation_item_added", self._on_reply_language)
        for task in list(self._tasks):
            task.cancel()
        await super().aclose()
        if self._own_http_session is not None:
            await self._own_http_session.close()
            self._own_http_session = None

    # -- session token -----------------------------------------------------

    def _http(self) -> aiohttp.ClientSession:
        if self._http_session is not None:
            return self._http_session
        try:
            return utils.http_context.http_session()
        except RuntimeError:
            if self._own_http_session is None:
                self._own_http_session = aiohttp.ClientSession()
            return self._own_http_session

    async def _on_session_token(self, data: rtc.RpcInvocationData) -> str:
        # Only the visitor whose page shows the face gets a session. The caller
        # identity is set by the LiveKit server, not by the caller.
        if data.caller_identity != self._visitor_identity or self._closed:
            raise rtc.RpcError(SESSION_FAILED_ERROR, "not the visitor of this avatar")
        if self._token_busy:
            raise rtc.RpcError(SESSION_BUSY_ERROR, "a session is already being created")
        if self._token_attempts >= self._max_session_tokens:
            raise rtc.RpcError(SESSION_LIMIT_ERROR, "session limit reached for this conversation")
        now = time.monotonic()
        if self._token_attempts and now - self._last_token_at < _TOKEN_MIN_INTERVAL:
            raise rtc.RpcError(SESSION_BUSY_ERROR, "too many session requests, retry in a moment")
        self._token_busy = True
        # Counted before the request: a page that retries after errors is paced
        # and capped like any other.
        self._token_attempts += 1
        try:
            session = await create_client_session(
                self._http(),
                api_url=self._api_url,
                api_key=self._api_key,
                publishable_key=self._publishable_key,
                origin=self._origin,
                avatar=self._avatar_id,
                language=self._language or self._start_language,
                timeout=_HTTP_TIMEOUT,
            )
        except MeshLiteError as error:
            logger.warning(
                "MeshLite could not create the avatar session; the page shows no face until it "
                "asks again",
                extra={"code": error.code, "status": error.status},
            )
            raise rtc.RpcError(
                SESSION_FAILED_ERROR,
                "MeshLite session unavailable",
                json.dumps({"code": error.code, "retryable": error.retryable}),
            ) from None
        finally:
            self._last_token_at = time.monotonic()
            self._token_busy = False
        if self._closed:
            raise rtc.RpcError(SESSION_FAILED_ERROR, "this avatar is closed")
        self._session_handed.set()
        logger.debug("MeshLite session handed to the visitor page")
        return json.dumps({"sessionToken": session.session_token, "expiresAt": session.expires_at})

    async def _wait_avatar_join(self) -> None:
        # No avatar participant: the face has started once the visitor page
        # received its MeshLite session.
        started_time = time.time()
        await self._session_handed.wait()
        joined_time = time.time()
        self._emit_metrics(
            AvatarMetrics(
                timestamp=joined_time,
                session_started_time=started_time,
                avatar_joined_time=joined_time,
                metadata=Metadata(model_provider=self.provider),
            )
        )

    # -- language ----------------------------------------------------------

    async def set_language(self, language: str) -> bool:
        """Tell the page which language the agent speaks now.

        Use it when your agent switches language on its own terms; with
        ``follow_language=True`` the plugin already does it after each reply.

        Args:
            language: any language, in any format :class:`LanguageCode` accepts
                (``"en-US"``, ``"french"``, ``"zh"``). When the lips stay as they
                are, ``follow_language`` pauses until a call that changes them.

        Returns:
            ``True`` when the page applied it or already had it, ``False`` when
            the lips did not change (they stay as they are in this language, older
            SDK, page not attached yet, avatar closed meanwhile).
            Waits for a change already sent to the page.

        Raises:
            ValueError: If ``language`` is not a language name or code.
        """
        lip_language = lip_language_of(language)
        if self._closed or not self._started:
            raise RuntimeError("start the MeshLite AvatarSession before setting its language")
        self._follow_paused = lip_language is None
        if lip_language is None:
            logger.info(_LIPS_KEPT, extra={"language": language})
            async with self._language_lock:  # let a change already sent finish
                return False
        return await self._send_language(lip_language)

    async def _send_language(self, language: str, *, following: bool = False) -> bool:
        room, identity = self._room, self._visitor_identity
        if self._closed or not self._started or room is None or identity is None:
            raise RuntimeError("start the MeshLite AvatarSession before setting its language")
        async with self._language_lock:
            if self._closed or (following and self._follow_paused):
                return False
            if language == self._language:
                return True
            try:
                await room.local_participant.perform_rpc(
                    destination_identity=identity,
                    method=SET_LANGUAGE_RPC,
                    payload=json.dumps({"language": language}),
                    response_timeout=_SET_LANGUAGE_TIMEOUT,
                )
            except rtc.RpcError as error:
                if error.code == rtc.RpcError.ErrorCode.UNSUPPORTED_METHOD:
                    logger.info(
                        "the visitor page does not follow the agent language yet "
                        "(MeshLite web SDK 1.11.62 or later, attachLiveKit(room))",
                        extra={"language": language},
                    )
                else:
                    logger.warning(
                        "the visitor page did not change the avatar language",
                        extra={"language": language, "code": error.code},
                    )
                return False
            self._language = language
            return True

    def _on_reply_language(self, event: ConversationItemAddedEvent) -> None:
        item = event.item
        if item.type != "message" or item.role != "assistant":
            return
        text = item.text_content
        language = spoken_language_of(text) if text else None
        if language is None or self._closed or self._follow_paused:
            return
        # Not compared with the current language here: an earlier change may still be on its way.
        task = asyncio.ensure_future(self._follow(language))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _follow(self, language: str) -> None:
        try:
            await self._send_language(language, following=True)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - never break the agent for the lips
            logger.exception("could not send the avatar language")
