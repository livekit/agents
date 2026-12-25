# Copyright 2026 Atmanity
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

"""Atmee speech sessions, shared by both modes.

The WebSocket client of a speech session: atmee.TTS voices replies over one in text mode,
and AvatarSession sends the face's emotions and gestures over one in render mode. Also the
acknowledgments of the playbacks a speech session sends, and the relay to the renderer, over
RPC and in order, of the avatar prompts Atmee makes of emotions and gestures.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, get_args

import aiohttp

from livekit import rtc
from livekit.agents import APIConnectOptions, APIError, utils
from livekit.agents.telemetry.trace_types import ATTR_ERROR_TYPE

from .api import AtmeeAPI, AtmeeException, AtmeeStatusError, _SpeechMode, _SpeechSession
from .log import logger

Emotion = Literal[
    "neutral",
    "calm",
    "thoughtful",
    "curious",
    "amused",
    "playful",
    "warm",
    "happy",
    "excited",
    "proud",
    "grateful",
    "relieved",
    "hopeful",
    "impressed",
    "determined",
    "surprised",
    "confused",
    "skeptical",
    "embarrassed",
    "shy",
    "apologetic",
    "nervous",
    "afraid",
    "worried",
    "sympathetic",
    "sad",
    "disappointed",
    "tired",
    "bored",
    "frustrated",
    "annoyed",
    "angry",
    "disgusted",
]
EMOTIONS: tuple[Emotion, ...] = get_args(Emotion)
MAX_GESTURE_CHARS = 200
MAX_GESTURE_SECONDS = 20.0

AVATAR_EVENT = "causeur.avatar.event"
PLAYBACK_ACK = "causeur.playback.ack"
PROMPT_EVENT = "causeur.avatar.prompt"
PROMPT_RPC = "avatar.set_sealed_prompt"
PLAYBACK_RATE = 24000
SPEECH_MODEL = "causeur"

# `session.closed` reasons that allow a new session; any other is final, since a new
# one would be billed only to end the same way.
CONTINUE_REASONS = frozenset({"expired", "max_duration"})
TRANSIENT_REASONS = frozenset({"server_error", "drained", "stt_disconnected"})
MAX_TRANSIENT = 3
TRANSIENT_WINDOW = 600.0

_RPC_TIMEOUT = 5.0
# the oldest blobs are dropped first; the latest of each mode is cached anyway
_MAX_PENDING_BLOBS = 64
# reservation errors that retrying cannot fix
_FINAL_RESERVATION = frozenset({"speech_unavailable", "embed_disabled"})
# refusals that pass: another session ends, the avatar session frees up
_PASSING_REFUSALS = frozenset({"concurrent_session_limit", "avatar_session_busy"})
_START_TIMEOUT = 15.0


def emotion_event(emotion: str) -> dict[str, Any]:
    """Build an emotion event, validated as Atmee validates it."""
    if not isinstance(emotion, str) or emotion not in EMOTIONS:
        raise ValueError(f"emotion must be one of: {', '.join(EMOTIONS)}; got {emotion!r}")
    return {"type": AVATAR_EVENT, "emotion": emotion}


def gesture_event(gesture: str, seconds: float | None = None) -> dict[str, Any]:
    """Build a gesture event, validated as Atmee validates it."""
    if not isinstance(gesture, str) or not gesture.strip():
        raise ValueError("gesture must be a few words saying what the avatar does")
    gesture = " ".join(gesture.split())
    if len(gesture) > MAX_GESTURE_CHARS:
        raise ValueError(f"gesture must be at most {MAX_GESTURE_CHARS} characters")
    event: dict[str, Any] = {"type": AVATAR_EVENT, "gesture": gesture}
    if seconds is not None:
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, int | float)
            or not math.isfinite(seconds)
            or not 0 < seconds <= MAX_GESTURE_SECONDS
        ):
            raise ValueError(
                f"seconds must be more than 0 and at most {MAX_GESTURE_SECONDS:g}; got {seconds!r}"
            )
        event["seconds"] = seconds
    return event


class SessionEnded(APIError):
    """The speech session closed for a reason a new session would end the same way."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"the Atmee speech session ended ({reason})", retryable=False)


def is_final(error: Exception) -> bool:
    """Whether a new speech session would end, or be refused, the same way as ``error``."""
    if isinstance(error, SessionEnded):
        return True
    if not isinstance(error, AtmeeStatusError) or error.code in _PASSING_REFUSALS:
        return False
    refused = 400 <= error.status_code < 500 and error.status_code not in (408, 429)
    return refused or error.code in _FINAL_RESERVATION


def check_close(reason: str | None, transient_closes: list[float]) -> None:
    """Check whether a new speech session may follow one closed for ``reason``.

    Records a transient close in ``transient_closes``, the times of recent ones.

    Raises:
        SessionEnded: If the close is final.
        APIError: If transient closes are too frequent.
    """
    if reason in CONTINUE_REASONS:
        return
    if reason is None or reason in TRANSIENT_REASONS:
        if record_transient(transient_closes):
            return
        raise APIError(
            f"the Atmee speech connection kept dropping ({reason or 'dropped'})",
            retryable=False,
        )
    # final (limit, balance_exhausted, ended_by_caller) or unknown
    raise SessionEnded(reason)


def record_transient(transient_closes: list[float]) -> bool:
    """Record a transient failure in ``transient_closes``, the times of recent ones, if
    a new session may follow it; return whether it may.

    Bounded, since each new session is reserved, and billed if voiced.
    """
    now = time.monotonic()
    transient_closes[:] = [t for t in transient_closes if now - t < TRANSIENT_WINDOW]
    if len(transient_closes) >= MAX_TRANSIENT:
        return False
    transient_closes.append(now)
    return True


def is_prompt(blob: Any) -> bool:
    """Check the fields of an avatar prompt the plugin reads; the renderer validates the rest."""
    return (
        isinstance(blob, dict)
        and blob.get("mode") in ("talking", "listening")
        and type(blob.get("session")) is int
        and type(blob.get("seq")) is int
    )


async def reserve_speech_session(
    api: AtmeeAPI,
    avatar_id: str,
    *,
    mode: _SpeechMode,
    link: str | None,
    retry_interval: float,
    language: str | None = None,
) -> _SpeechSession:
    """Reserve a speech session, linked to the avatar session ``link`` if given.

    Raises:
        AtmeeStatusError: If Atmee refuses the session.
        AtmeeException: If the avatar session stayed busy or kept being replaced.
    """
    refused: AtmeeStatusError | None = None
    for _ in range(3):
        try:
            info = await api._create_speech_session(
                avatar_id, mode=mode, avatar_session_id=link, language=language
            )
        except AtmeeStatusError as e:
            refused = e
            body = e.body if isinstance(e.body, dict) else {}
            replaced_by = body.get("replacedBy")
            if e.code == "avatar_session_replaced" and isinstance(replaced_by, str) and link:
                link = replaced_by
                continue
            if e.code == "avatar_session_busy":
                await asyncio.sleep(max(retry_interval, 0.1))
                continue
            if e.code == "concurrent_session_limit":
                raise AtmeeStatusError(
                    _no_free_session(mode, linked=bool(link)),
                    status_code=e.status_code,
                    code=e.code,
                    body=e.body,
                    retryable=False,
                ) from e
            raise
        if link and info.avatar_session_id != link:
            logger.warning(
                "the atmee API did not link the speech session to the avatar session; "
                "the avatar shows no emotions or gestures",
                extra={"mode": mode, "session_id": info.session_id},
            )
        logger.info(
            "atmee speech session reserved",
            extra={
                "mode": mode,
                "session_id": info.session_id,
                "avatar_session_id": info.avatar_session_id,
            },
        )
        return info
    assert refused is not None
    raise AtmeeException(
        f"could not reserve the Atmee {mode} session: {refused.message}", code=refused.code
    ) from refused


async def end_speech_sessions(api: AtmeeAPI, session_ids: list[str]) -> None:
    """End the given speech sessions; one that cannot be ended expires on its own."""
    for session_id in session_ids:
        try:
            await api._end_speech_session(session_id)
        except Exception as e:
            logger.debug(
                "could not end an atmee speech session; its end time settles it",
                extra={
                    "session_id": session_id,
                    "lk.pii.error": str(e),
                    ATTR_ERROR_TYPE: type(e).__name__,
                },
            )


def _no_free_session(mode: str, *, linked: bool) -> str:
    """Explain a ``concurrent_session_limit`` refusal."""
    why = (
        f"Atmee refused the {mode} session: the account has no free session (its plan's or "
        "its API key's concurrent-session limit)."
    )
    if linked:
        return why + (
            " Up to two sessions linked to the avatar's render count as the render itself: "
            "end other sessions or raise the limit."
        )
    return why + (
        " This session counts on its own: with an AvatarSession of the same avatar in the "
        "agent's session, it would be linked to the render and count as the render itself."
    )


class PromptRelay:
    """Relays avatar prompts one RPC at a time, so a late one never overtakes a newer one.

    The latest prompt of each mode is cached for a replacement renderer.
    """

    def __init__(self, room: rtc.Room, renderer_identity: str) -> None:
        self._room = room
        self._identity = renderer_identity
        self._latest: dict[str, dict[str, Any]] = {}
        self._pending: deque[dict[str, Any]] = deque(maxlen=_MAX_PENDING_BLOBS)
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._closed = False

    def push(self, blob: dict[str, Any]) -> None:
        """Queue ``blob`` after the prompts already pending."""
        if self._closed or not is_prompt(blob):
            if not self._closed:
                logger.warning("dropping a malformed atmee avatar prompt")
            return
        mode = blob["mode"]
        latest = self._latest.get(mode)
        if latest is None or (blob["session"], blob["seq"]) > (latest["session"], latest["seq"]):
            self._latest[mode] = blob
        self._pending.append(blob)
        self._start()

    def renderer_replaced(self) -> None:
        """Send the cached prompts to a new renderer with the same identity."""
        if self._closed:
            return
        cached = sorted(self._latest.values(), key=lambda b: (b["session"], b["seq"]))
        self._pending.clear()
        self._pending.extend(cached)
        if self._pending:
            self._start()

    def forget(self) -> None:
        """Drop cached and pending prompts, which the next renderer cannot read."""
        self._latest.clear()
        self._pending.clear()

    def _start(self) -> None:
        self._wake.set()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name="atmee_prompt_relay")

    async def _run(self) -> None:
        while not self._closed:
            if not self._pending:
                self._wake.clear()
                await self._wake.wait()
                continue
            await self._renderer_ready()
            if not self._pending:
                continue
            blob = self._pending.popleft()
            await self._relay(blob)

    async def _wait_for_room(self) -> None:
        if self._room.isconnected():
            return
        connected = asyncio.Event()

        def on_state_changed(state: int) -> None:
            if state == rtc.ConnectionState.CONN_CONNECTED:
                connected.set()

        self._room.on("connection_state_changed", on_state_changed)
        try:
            while not self._room.isconnected():
                await connected.wait()
                connected.clear()
        finally:
            self._room.off("connection_state_changed", on_state_changed)

    async def _renderer_ready(self) -> None:
        """Wait for the room connection and the renderer's video track."""
        while True:
            await self._wait_for_room()
            try:
                await utils.wait_for_track_publication(
                    self._room, identity=self._identity, kind=rtc.TrackKind.KIND_VIDEO
                )
                return
            except RuntimeError as e:
                logger.debug(
                    "the atmee avatar renderer left before its video; waiting for the next one",
                    exc_info=e,
                )

    async def _relay(self, blob: dict[str, Any]) -> None:
        try:
            answer = await self._room.local_participant.perform_rpc(
                destination_identity=self._identity,
                method=PROMPT_RPC,
                payload=json.dumps(blob),
                response_timeout=_RPC_TIMEOUT,
            )
        except Exception as e:
            # the renderer left or timed out; a replacement gets the cached prompts
            logger.debug(
                "could not relay an atmee avatar prompt",
                extra={"lk.pii.error": str(e), ATTR_ERROR_TYPE: type(e).__name__},
            )
            return
        try:
            result = json.loads(answer)
        except (TypeError, ValueError) as e:
            logger.debug("ignoring a malformed answer from the atmee avatar renderer", exc_info=e)
            return
        if isinstance(result, dict) and result.get("accepted") is False:
            reason = result.get("reason")
            if reason == "invalid":
                logger.warning(
                    "the atmee avatar renderer refused a prompt as invalid; the avatar does not "
                    "show that emotion or gesture",
                    extra={"mode": blob["mode"], "session": blob["session"], "seq": blob["seq"]},
                )

    async def aclose(self) -> None:
        self._closed = True
        self._pending.clear()
        if self._task is not None:
            await utils.aio.cancel_and_wait(self._task)
            self._task = None


class FaceConnection:
    """Connection to an Atmee speech session in ``render`` or ``text`` mode.

    Each speech session is linked to the avatar session ``link`` returns. After a drop
    or expiry a new one is reserved, within :func:`check_close` limits, and ``on_connected``
    is called before anything else is sent. Messages sent while disconnected are queued.
    """

    def __init__(
        self,
        api: AtmeeAPI,
        *,
        avatar_id: str,
        mode: _SpeechMode,
        link: Callable[[], str | None],
        relay: PromptRelay | None,
        conn_options: APIConnectOptions,
        on_message: Callable[[dict[str, Any]], None] | None = None,
        on_connected: Callable[[bool], None] | None = None,
        on_stopped: Callable[[Exception], None] | None = None,
        language: str | None = None,
        transient_closes: list[float] | None = None,
    ) -> None:
        self._api = api
        self._avatar_id = avatar_id
        self._mode: _SpeechMode = mode
        self._link = link
        self.relay = relay
        self._conn_options = conn_options
        self._on_message = on_message
        self._on_connected = on_connected
        self._on_stopped = on_stopped
        self._language = language
        self._outbox: deque[dict[str, Any]] = deque()
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._started = False
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._closing: set[asyncio.Task[Any]] = set()
        # the speech sessions reserved and not yet ended; the last is the current one
        self._speech_sessions: list[str] = []
        self._transient_closes = transient_closes if transient_closes is not None else []
        self._close_reason: str | None = None
        self._restart = False
        self._closed = False
        self.stopped = False
        # the avatar's emotion, sent again to each new session
        self.emotion: str | None = None
        # bumped per started connection: delivery state from an earlier one is stale
        self.generation = 0

    @property
    def connected(self) -> bool:
        return self._ws is not None and self._started and not self._ws.closed

    @property
    def next_generation(self) -> int:
        """The generation of the session that a message sent now reaches."""
        return self.generation if self.connected and not self._restart else self.generation + 1

    @property
    def opened(self) -> bool:
        """Whether a speech session is open or being opened."""
        return self._task is not None and not self.stopped

    def start(self) -> None:
        if self._task is None and not self._closed:
            self._task = asyncio.create_task(self._run(), name=f"atmee_{self._mode}_session")

    def send(self, message: dict[str, Any]) -> None:
        """Send ``message`` now, or once a connection is up."""
        if self._closed or self.stopped:
            return
        if message.get("type") == AVATAR_EVENT and "emotion" in message:
            self.emotion = message["emotion"]
        self._outbox.append(message)
        self._wake.set()
        self.start()

    def send_now(self, message: dict[str, Any]) -> None:
        """Send ``message`` on the current connection only, if there is one."""
        if not self.connected:
            return
        self._outbox.append(message)
        self._wake.set()

    def drop_queued(self, which: Callable[[dict[str, Any]], bool]) -> None:
        """Drop the queued messages for which ``which`` returns True."""
        kept = [m for m in self._outbox if not which(m)]
        self._outbox.clear()
        self._outbox.extend(kept)

    def reconnect(self) -> None:
        """Replace the speech session with a newly linked one, e.g. for a new renderer."""
        self._restart = True
        if self._ws is not None and not self._ws.closed:
            # keep a reference: the event loop holds tasks only weakly
            task = asyncio.create_task(self._ws.close())
            self._closing.add(task)
            task.add_done_callback(self._closing.discard)

    async def _run(self) -> None:
        error: Exception | None = None
        # whether a session was tried before: the next one follows its drop or close
        tried = False
        try:
            while not self._closed:
                reason, self._close_reason = self._close_reason, None
                if tried and not self._restart:
                    check_close(reason, self._transient_closes)
                tried = True
                ended, self._speech_sessions = self._speech_sessions, []
                await end_speech_sessions(self._api, ended)
                try:
                    ws = await self._connect()
                except (AtmeeException, aiohttp.ClientError, asyncio.TimeoutError) as e:
                    if isinstance(e, AtmeeStatusError) and (
                        e.status_code < 500 or not e.retryable or e.code in _FINAL_RESERVATION
                    ):
                        raise  # retrying would get the same answer
                    # server or network failure: counted as a drop on the next pass
                    self._log_drop("could not open the atmee speech session; trying again", e)
                    await asyncio.sleep(self._conn_options.retry_interval)
                    continue
                if ws is None:
                    continue  # relinked during the reservation; ended on the next pass
                try:
                    # if relinked while connecting, close it and link the next one anew
                    if not self._restart:
                        await self._serve(ws)
                except (AtmeeException, aiohttp.ClientError, ConnectionError) as e:
                    # never started, or a write cut off by the close; counted as a drop
                    self._log_drop("the atmee speech session dropped; trying again", e)
                finally:
                    self._ws, self._started = None, False
                    if not ws.closed:
                        await ws.close()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            error = e
            if self._mode == "text":
                self._log_drop("the atmee speech session stopped; its replies in progress fail", e)
            else:
                self._log_drop(
                    "the atmee speech session for emotions and gestures stopped; later ones are "
                    "dropped",
                    e,
                )
        finally:
            self.stopped = True
            self._outbox.clear()
            # with no error, it was cancelled, which only aclose() does
            if error is not None and not self._closed and self._on_stopped is not None:
                self._on_stopped(error)

    def _log_drop(self, message: str, error: Exception) -> None:
        logger.warning(
            message,
            extra={
                "mode": self._mode,
                "lk.pii.error": str(error),
                ATTR_ERROR_TYPE: type(error).__name__,
            },
        )

    async def _connect(self) -> aiohttp.ClientWebSocketResponse | None:
        """Reserve a speech session and connect; None if relinked during the reservation."""
        # a relink requested from here on makes this reservation stale
        self._restart = False
        info = await reserve_speech_session(
            self._api,
            self._avatar_id,
            mode=self._mode,
            link=self._link(),
            retry_interval=self._conn_options.retry_interval,
            language=self._language,
        )
        self._speech_sessions.append(info.session_id)
        if self._restart:
            return None
        ws = await self._api._connect_speech_session(info)
        await ws.send_json({"type": "session.start", "session": {"model": SPEECH_MODEL}})
        self._ws = ws
        return ws

    async def _serve(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        reader = asyncio.create_task(self._read(ws))
        writer = asyncio.create_task(self._write(ws))
        watchdog = asyncio.create_task(self._watch_start())
        try:
            done, _ = await asyncio.wait(
                {reader, writer, watchdog}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                task.result()
        finally:
            await utils.aio.cancel_and_wait(reader, writer, watchdog)

    async def _watch_start(self) -> None:
        await asyncio.sleep(_START_TIMEOUT)
        if not self._started:
            raise AtmeeException(f"the atmee {self._mode} session never started")
        await asyncio.Future()  # started; wait to be cancelled

    async def _read(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            try:
                event = json.loads(msg.data)
            except ValueError as e:
                logger.debug("ignoring a malformed atmee speech session message", exc_info=e)
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "session.started":
                self.generation += 1
                reconnect = self.generation > 1
                if self._on_connected is not None:
                    self._on_connected(reconnect)
                if reconnect and self.emotion is not None:
                    # a new session starts neutral
                    self._outbox.appendleft(emotion_event(self.emotion))
                self._started = True
                self._wake.set()
            elif kind == "session.closed":
                self._close_reason = str(event.get("reason") or "") or None
                logger.info(
                    "atmee speech session closed",
                    extra={"mode": self._mode, "reason": self._close_reason},
                )
            elif kind == PROMPT_EVENT:
                if self.relay is not None and isinstance(event.get("blob"), dict):
                    self.relay.push(event["blob"])
            elif kind == "error":
                raw = event.get("error")
                error: dict[str, Any] = raw if isinstance(raw, dict) else {}
                logger.warning(
                    "the atmee speech session reported an error; the session stays open",
                    extra={
                        "mode": self._mode,
                        "code": error.get("code"),
                        "lk.pii.error": error.get("message"),
                    },
                )
            if self._on_message is not None and kind != "session.started":
                self._on_message(event)

    async def _write(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        while True:
            # once relinked, what is queued goes to the next session
            if not self._started or self._restart or not self._outbox:
                self._wake.clear()
                await self._wake.wait()
                continue
            message = self._outbox[0]
            await ws.send_json(message)
            self._outbox.popleft()

    async def aclose(self) -> None:
        self._closed = True
        if self._task is not None:
            await utils.aio.cancel_and_wait(self._task)
            self._task = None
        if self._ws is not None and not self._ws.closed:
            await self._ws.close()
        self._ws = None
        if self._closing:
            await asyncio.gather(*self._closing, return_exceptions=True)
        sessions, self._speech_sessions = self._speech_sessions, []
        await end_speech_sessions(self._api, sessions)


@dataclass
class Delivery:
    """An attempt by the speech session to play a range of one playback (a reply)."""

    id: int
    playback_id: Any
    start_sample: int
    reply_id: str | None = None
    received: int = 0
    handed_on: int = 0
    ended: bool = False
    emitted: bool = False
    started: bool = False
    clearing: bool = False
    reported: bool = False
    # whether the renderer reports on it, decided when it is first handed on
    receipts: bool = False
    # where it starts in the agent's audio segment, in samples: the renderer's
    # positions count from the segment's start
    segment_offset: int = 0
    # with receipts: handed on, and the renderer has not yet said where it stopped
    on_renderer: bool = False
    # a renderer finish (played, interrupted) awaiting the server's end or clear
    pending_finish: tuple[int, bool] | None = None
    played: int | None = None
    # some of its audio was dropped: its natural end cannot report every sample sent
    incomplete: bool = False


class Deliveries:
    """Client side of the speech session's playback protocol.

    The server plays one delivery at a time, and fails the session if an ack breaks
    any of these rules:

    - it carries the delivery's ``delivery_id``, ``playback_id`` and ``start_sample``;
    - ``finished`` follows the server's ``end`` or ``clear``;
    - a natural finish reports exactly the samples sent; an interrupted one at most
      that, and only after the server cleared the delivery.

    With ``receipts``, the renderer's positions are forwarded; without, a delivery
    counts as played once its audio is handed on. A delivery keeps the receipts it was
    first handed on with. A position the plugin does not know (an estimate, a renderer
    gone before it said) is reported as unknown, and the server settles the delivery.
    """

    def __init__(
        self,
        send: Callable[[dict[str, Any]], None],
        *,
        cancel: Callable[[Delivery], None] | None = None,
    ) -> None:
        self._send = send
        self._cancel = cancel
        self.receipts = False
        self._current: Delivery | None = None

    def set_receipts(self, receipts: bool) -> None:
        """Set whether the renderer reports on the deliveries handed on from now on."""
        self.receipts = receipts
        delivery = self._current
        if not receipts and delivery is not None and delivery.on_renderer:
            # the renderer went away before it said where it stopped
            delivery.on_renderer = False
            self._unknown(delivery)

    def reset(self) -> None:
        """Forget the current delivery when a new connection starts."""
        self._current = None

    def get(self, delivery_id: object) -> Delivery | None:
        delivery = self._current
        if delivery is None or type(delivery_id) is not int or delivery.id != delivery_id:
            return None
        return delivery

    def start(self, event: dict[str, Any]) -> Delivery | None:
        delivery_id, playback_id = event.get("delivery_id"), event.get("playback_id")
        start = event.get("start_sample", 0)
        if type(delivery_id) is not int or delivery_id <= 0 or type(start) is not int:
            logger.warning("ignoring an invalid atmee playback start; its audio is dropped")
            return None
        rate = event.get("sample_rate", PLAYBACK_RATE)
        if rate != PLAYBACK_RATE:
            logger.warning(
                "ignoring an atmee playback at an unexpected rate; its audio is dropped",
                extra={"rate": rate, "expected_rate": PLAYBACK_RATE},
            )
            return None
        reply_id = event.get("reply_id")
        if self._current is not None:
            self.forget(self._current)
        self._current = Delivery(
            delivery_id, playback_id, start, reply_id if isinstance(reply_id, str) else None
        )
        return self._current

    def audio(self, event: dict[str, Any]) -> tuple[Delivery, bytes] | None:
        delivery = self.get(event.get("delivery_id"))
        if delivery is None or delivery.reported or delivery.clearing:
            return None
        if event.get("offset_samples") != delivery.received:
            logger.debug("ignoring out-of-order atmee playback audio")
            delivery.incomplete = True
            return None
        try:
            data = base64.b64decode(event.get("delta") or "", validate=True)
        except (ValueError, TypeError) as e:
            logger.debug("ignoring undecodable atmee playback audio", exc_info=e)
            delivery.incomplete = True
            return None
        if len(data) % 2:
            delivery.incomplete = True
        if not data or len(data) % 2:
            return None
        delivery.received += len(data) // 2
        return delivery, data

    def record_handed_on(self, delivery: Delivery, samples: int, *, at: int = 0) -> None:
        """Record that ``samples`` more of ``delivery`` were handed on for playback, ``at``
        samples into the agent's audio segment."""
        if delivery.reported:
            return
        delivery.handed_on += samples
        if not delivery.emitted:
            delivery.emitted = True
            delivery.receipts, delivery.segment_offset = self.receipts, at
            if delivery.receipts:
                delivery.on_renderer = True
            elif not delivery.clearing:
                delivery.started = True
                self._ack(delivery, "started")
        self._played_out(delivery)

    def _played_out(self, delivery: Delivery) -> None:
        """Without receipts, finish an ended delivery once all its audio is handed on."""
        if (
            not self._receipts_for(delivery)
            and delivery.ended
            and not delivery.clearing
            and delivery.handed_on >= delivery.received
        ):
            self._finish(delivery, delivery.received, interrupted=False)

    def end(self, event: dict[str, Any]) -> Delivery | None:
        delivery = self.get(event.get("delivery_id"))
        if delivery is None or delivery.ended:
            return delivery
        delivery.ended = True
        if not delivery.emitted and delivery.received == 0 and not delivery.clearing:
            # no audio reaches the renderer, so no receipt would ever settle it
            self._finish(delivery, 0, interrupted=False)
        elif not self._receipts_for(delivery):
            self._played_out(delivery)
        elif delivery.pending_finish is not None and not delivery.pending_finish[1]:
            self._finish(delivery, delivery.received, interrupted=False)
        return delivery

    def clear(self, event: dict[str, Any]) -> Delivery | None:
        delivery = self.get(event.get("delivery_id"))
        if delivery is not None and delivery.played is not None and not delivery.clearing:
            # a natural finish in flight does not answer the clear, so answer it again
            delivery.clearing = True
            self._ack(
                delivery,
                "finished",
                played_samples=delivery.played,
                interrupted=True,
                position_source="renderer_reported",
            )
            return delivery
        if delivery is None or delivery.reported:
            return delivery
        delivery.clearing = True
        if not delivery.emitted:
            self._finish(delivery, 0, interrupted=True, source="not_submitted")
        elif not delivery.receipts:
            self._finish(delivery, min(delivery.handed_on, delivery.received), interrupted=True)
        elif delivery.pending_finish is not None:
            self._finish(delivery, delivery.pending_finish[0], interrupted=True)
        elif not delivery.started:
            self._finish(delivery, 0, interrupted=True, source="not_submitted")
        # otherwise the renderer's finish, prompted by the clear, settles it
        return delivery

    def _receipts_for(self, delivery: Delivery) -> bool:
        return delivery.receipts if delivery.emitted else self.receipts

    def forget(self, delivery: Delivery) -> None:
        """Forget ``delivery``: nothing more is acked for it."""
        delivery.reported = True
        if self._current is delivery:
            self._current = None

    def segment_started(self) -> None:
        """Mark the current delivery as started by the renderer."""
        delivery = self._current
        if delivery is None or not delivery.on_renderer or delivery.reported or delivery.started:
            return
        delivery.started = True
        if not delivery.clearing:
            self._ack(delivery, "started")

    def segment_finished(self, position: float, interrupted: bool, *, reported: bool) -> None:
        """Handle the current segment stopping ``position`` seconds in: by the renderer's
        own ``reported`` receipt, or by an estimate."""
        delivery = self._current
        if delivery is None or not delivery.on_renderer or delivery.reported:
            return
        delivery.on_renderer = False
        if not reported:
            if interrupted and not delivery.clearing and self._cancel is not None:
                self._cancel(delivery)  # the server cuts the reply, and settles where
            self._unknown(delivery)
            return
        if not delivery.started:  # no start was reported (cleared before it played)
            delivery.started = True
            if not interrupted and not delivery.clearing:
                self._ack(delivery, "started")
        at = round(position * PLAYBACK_RATE) - delivery.segment_offset
        played = min(delivery.received, max(0, at))
        if not interrupted:
            if delivery.ended:
                self._finish(delivery, delivery.received, interrupted=False)
            else:
                delivery.pending_finish = (delivery.received, False)
        elif delivery.clearing:
            self._finish(delivery, played, interrupted=True)
        else:
            # interrupted locally: ask the server to clear it; the finish answers the clear
            delivery.pending_finish = (played, True)
            if self._cancel is not None:
                self._cancel(delivery)

    def _finish(
        self,
        delivery: Delivery,
        played: int,
        *,
        interrupted: bool,
        source: str = "renderer_reported",
    ) -> None:
        if delivery.reported:
            return
        if delivery.incomplete and not interrupted:
            # a natural finish must report every sample the server sent
            self._unknown(delivery)
            return
        delivery.reported = True
        if not interrupted and played >= delivery.received:
            delivery.played = played
        self._ack(
            delivery,
            "finished",
            played_samples=played,
            interrupted=interrupted or played < delivery.received,
            position_source=source,
        )

    def _unknown(self, delivery: Delivery) -> None:
        """Report that where ``delivery`` stopped is unknown; the server settles it."""
        if not delivery.reported:
            delivery.reported = True
            self._ack(delivery, "error", position_source="unknown")

    def _ack(self, delivery: Delivery, status: str, **fields: Any) -> None:
        ack = playback_ack(delivery.id, delivery.playback_id, status, **fields)
        self._send({**ack, "start_sample": delivery.start_sample})


class AgentPlaybacks:
    """Reports the playback of the agent's own audio to a render-only speech session, as
    deliveries numbered per connection, so the avatar's face follows when it speaks."""

    def __init__(self, face: FaceConnection) -> None:
        self._face = face
        self._count = 0
        self._generation = 0
        self._last_id = 0
        # the playback started and not yet finished: (generation, delivery id, playback id)
        self._current: tuple[int, int, str] | None = None

    def reset(self) -> None:
        """Forget the current playback, which a new connection knows nothing of."""
        self._current = None

    def started(self) -> None:
        face = self._face
        if not face.connected:
            return
        if self._generation != face.generation:
            self._generation, self._last_id = face.generation, 0
        self._last_id += 1
        self._count += 1
        self._current = (face.generation, self._last_id, f"agent-{self._count}")
        face.send_now(playback_ack(self._last_id, self._current[2], "started"))

    def finished(self, position: float, interrupted: bool, *, reported: bool) -> None:
        """Report the playback finished ``position`` seconds in: by the renderer's
        ``reported`` receipt, or by an estimate."""
        current, self._current = self._current, None
        if current is None or current[0] != self._face.generation:
            return  # its start was not reported on this connection
        ack = playback_ack(
            current[1],
            current[2],
            "finished",
            played_samples=round(position * PLAYBACK_RATE),
            interrupted=interrupted,
            position_source="renderer_reported" if reported else "unknown",
        )
        self._face.send_now(ack)


def playback_ack(delivery_id: int, playback_id: Any, status: str, **fields: Any) -> dict[str, Any]:
    """A playback acknowledgment for the delivery ``delivery_id`` of a playback."""
    return {
        "type": PLAYBACK_ACK,
        "delivery_id": delivery_id,
        "playback_id": playback_id,
        "start_sample": 0,
        "status": status,
        **fields,
    }
