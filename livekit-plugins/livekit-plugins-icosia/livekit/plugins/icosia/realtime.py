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
import contextlib
import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import aiohttp

from .client import IcosiaAPIClient
from .errors import IcosiaCommandError, IcosiaError
from .log import logger
from .types import (
    AspectRatio,
    CommandReceipt,
    IdleMode,
    SessionProfile,
    SessionReadyInfo,
)

WaitLevel = Literal["accepted", "on_air", "done"]


def _consume_future_exception(fut: asyncio.Future[Any]) -> None:
    if not fut.cancelled():
        with contextlib.suppress(BaseException):
            fut.exception()


@dataclass
class _PendingCommand:
    wait_for: WaitLevel
    future: asyncio.Future[CommandReceipt]
    accepted: dict[str, Any] | None = None
    on_air: dict[str, Any] | None = None
    on_accepted_cb: Callable[[dict[str, Any]], None] | None = None
    on_air_cb: Callable[[dict[str, Any]], None] | None = None


class IcosiaRealtimeController:
    """Manages the ICOSIA ``icosia.v1`` control WebSocket for a live session."""

    def __init__(
        self,
        client: IcosiaAPIClient,
        session_id: str,
        *,
        max_reconnect_attempts: int = 3,
        reconnect_base_delay_s: float = 0.5,
        reconnect_ready_timeout_s: float = 10.0,
        on_disconnect: Callable[[IcosiaError], None] | None = None,
        on_connection_lost: Callable[[int | None], None] | None = None,
        on_reconnected: Callable[[], None] | None = None,
    ) -> None:
        self._client = client
        self.session_id = session_id
        self._max_reconnect_attempts = max_reconnect_attempts
        self._reconnect_base_delay_s = reconnect_base_delay_s
        self._reconnect_ready_timeout_s = reconnect_ready_timeout_s
        self._on_disconnect = on_disconnect
        self._on_connection_lost = on_connection_lost
        self._on_reconnected = on_reconnected
        self._ws: aiohttp.ClientWebSocketResponse[Any] | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._reconnect_task: asyncio.Task[None] | None = None
        self._ready_future: asyncio.Future[SessionReadyInfo] | None = None
        self._start_cmd_id: str | None = None
        self._pending: dict[str, _PendingCommand] = {}
        self._closed = False
        self._ready = False
        self._reconnecting = False
        self._ready_event = asyncio.Event()
        self._terminal_event = asyncio.Event()
        self._connection_generation = 0
        self._disconnect_notified = False
        self._last_start_payload: dict[str, Any] | None = None
        self._ready_info: SessionReadyInfo | None = None

    @property
    def is_connected(self) -> bool:
        """Return whether the control WebSocket is currently open."""
        return self._ws is not None and not self._ws.closed

    @property
    def is_ready(self) -> bool:
        """Return whether the control WebSocket is open and has received ``session.ready``."""
        return self.is_connected and self._ready

    @property
    def is_reconnecting(self) -> bool:
        """Return whether the controller is actively attempting to reconnect."""
        return self._reconnecting

    @property
    def ready_event(self) -> asyncio.Event:
        """Event set while the control WebSocket is ready."""
        return self._ready_event

    @property
    def terminal_event(self) -> asyncio.Event:
        """Event set when the controller closes or exhausts reconnect attempts."""
        return self._terminal_event

    @property
    def connection_generation(self) -> int:
        """Monotonically increasing counter incremented each time a new control WebSocket opens."""
        return self._connection_generation

    @property
    def ready_info(self) -> SessionReadyInfo | None:
        """Return the last ``session.ready`` metadata received."""
        return self._ready_info

    async def _open_ws(self) -> aiohttp.ClientWebSocketResponse[Any]:
        http_session = await self._client._get_session()
        url = self._client.ws_url_for_session(self.session_id)
        try:
            ws = await http_session.ws_connect(
                url,
                protocols=("icosia.v1",),
                headers={"Authorization": f"Bearer {self._client.api_key}"},
                heartbeat=20.0,
            )
        except aiohttp.ClientResponseError as exc:
            raise IcosiaError(
                f"ICOSIA control WebSocket handshake failed (HTTP {exc.status})"
            ) from None
        self._connection_generation += 1
        self._ws = ws
        self._ready = False
        self._ready_event.clear()
        self._reader_task = asyncio.create_task(self._read_loop(ws))
        return ws

    async def _close_current_ws(self) -> None:
        current_task = asyncio.current_task()
        ws = self._ws
        self._ws = None
        self._ready = False
        self._ready_event.clear()
        if ws is not None and not ws.closed:
            with contextlib.suppress(Exception):
                await ws.close(code=1000, message=b"reconnect reset")
        if self._reader_task is not None:
            reader_task = self._reader_task
            self._reader_task = None
            if reader_task is not current_task:
                reader_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader_task

    async def connect(self) -> None:
        """Open the ``icosia.v1`` control WebSocket if not already connected."""
        if self.is_connected:
            return
        self._closed = False
        await self._open_ws()

    async def _read_loop(self, ws: aiohttp.ClientWebSocketResponse[Any]) -> None:
        close_code: int | None = None
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        event = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(event, dict):
                        self._handle_event(event)
                elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED):
                    close_code = ws.close_code
                    break
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    break
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.warning("ICOSIA control WebSocket read error", exc_info=exc)
        finally:
            is_current = self._ws is ws
            if is_current:
                self._ws = None
                self._ready = False
                self._ready_event.clear()
            close_code = close_code if close_code is not None else ws.close_code
            if is_current:
                self._fail_pending(f"Control WebSocket closed (code={close_code})")
                if not self._closed and not self._reconnecting:
                    if close_code != 1008 and self._max_reconnect_attempts > 0:
                        if self._reconnect_task is None or self._reconnect_task.done():
                            self._reconnecting = True
                            self._reconnect_task = asyncio.create_task(
                                self._attempt_reconnect(close_code)
                            )
                            self._notify_connection_lost(close_code)
                    else:
                        self._notify_disconnected(
                            IcosiaError(f"ICOSIA control WebSocket closed (code={close_code})")
                        )

    async def _attempt_reconnect(self, close_code: int | None) -> None:
        last_error: Exception | None = None
        self._reconnecting = True
        try:
            for attempt in range(self._max_reconnect_attempts):
                if self._closed:
                    return
                await asyncio.sleep(self._reconnect_base_delay_s * (2**attempt))
                if self._closed:
                    return
                ready_fut: asyncio.Future[SessionReadyInfo] | None = None
                start_id: str | None = None
                try:
                    ws = await self._open_ws()
                    if self._closed:
                        await self._close_current_ws()
                        return
                    if self._last_start_payload is not None:
                        start_id = f"start-{uuid.uuid4().hex[:8]}"
                        payload = {**self._last_start_payload, "id": start_id}
                        loop = asyncio.get_running_loop()
                        ready_fut = loop.create_future()
                        ready_fut.add_done_callback(_consume_future_exception)
                        self._start_cmd_id = start_id
                        self._ready_future = ready_fut
                        await ws.send_json(payload)
                        await asyncio.wait_for(ready_fut, timeout=self._reconnect_ready_timeout_s)
                    else:
                        self._ready = True
                        self._ready_event.set()
                    if not self.is_ready:
                        raise IcosiaError("Control WebSocket closed immediately after reconnect")
                    self._reconnecting = False
                    self._ready_event.set()
                    logger.info(
                        "Reconnected ICOSIA control WebSocket for session %s", self.session_id
                    )
                    self._notify_reconnected()
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "ICOSIA WebSocket reconnect attempt %d failed",
                        attempt + 1,
                        exc_info=exc,
                    )
                    await self._close_current_ws()
                finally:
                    if ready_fut is not None and self._ready_future is ready_fut:
                        self._ready_future = None
                    if start_id is not None and self._start_cmd_id == start_id:
                        self._start_cmd_id = None

            await self._close_current_ws()
            if not self._closed:
                detail = f": {last_error}" if last_error is not None else ""
                self._notify_disconnected(
                    IcosiaError(
                        f"ICOSIA control WebSocket closed (code={close_code}) and failed "
                        f"to reconnect after {self._max_reconnect_attempts} attempts{detail}"
                    )
                )
        finally:
            self._reconnecting = False
            if self._reconnect_task is asyncio.current_task():
                self._reconnect_task = None

    def _notify_connection_lost(self, close_code: int | None) -> None:
        if self._closed or self._on_connection_lost is None:
            return
        try:
            self._on_connection_lost(close_code)
        except Exception:
            logger.exception("Error in ICOSIA WebSocket connection-lost callback")

    def _notify_reconnected(self) -> None:
        if self._closed or self._on_reconnected is None:
            return
        try:
            self._on_reconnected()
        except Exception:
            logger.exception("Error in ICOSIA WebSocket reconnected callback")

    def _notify_disconnected(self, err: IcosiaError) -> None:
        self._terminal_event.set()
        if self._closed or self._disconnect_notified:
            return
        self._disconnect_notified = True
        if self._on_disconnect is not None:
            try:
                self._on_disconnect(err)
            except Exception:
                logger.exception("Error in ICOSIA WebSocket disconnect callback")

    def _fail_pending(self, message: str) -> None:
        err = IcosiaError(message)
        if self._ready_future is not None and not self._ready_future.done():
            self._ready_future.set_exception(err)
        for pending in list(self._pending.values()):
            if not pending.future.done():
                pending.future.set_exception(err)
        self._pending.clear()

    def _handle_event(self, ev: dict[str, Any]) -> None:
        kind = str(ev.get("event", ""))
        cmd_id = str(ev.get("id", ""))

        if kind == "session.ready":
            info = SessionReadyInfo.from_dict(ev)
            self._ready_info = info
            self._ready = True
            self._ready_event.set()
            self._start_cmd_id = None
            if self._ready_future is not None and not self._ready_future.done():
                self._ready_future.set_result(info)
            return

        if kind == "error":
            err = IcosiaCommandError(
                command_id=cmd_id,
                code=str(ev.get("code", "server_error")),
                message=str(ev.get("message", "Server error")),
            )
            if self._ready_future is not None and not self._ready_future.done():
                self._ready_future.set_exception(err)
            elif cmd_id in self._pending:
                pending = self._pending.pop(cmd_id)
                if not pending.future.done():
                    pending.future.set_exception(err)
            return

        if (
            kind == "command.rejected"
            and cmd_id
            and cmd_id == self._start_cmd_id
            and self._ready_future is not None
            and not self._ready_future.done()
        ):
            self._ready_future.set_exception(
                IcosiaCommandError(
                    command_id=cmd_id,
                    code=str(ev.get("code", "rejected")),
                    message=str(ev.get("message", "Command rejected")),
                )
            )
            return

        pending_cmd = self._pending.get(cmd_id)
        if pending_cmd is None:
            return

        if kind == "command.accepted":
            pending_cmd.accepted = ev
            if pending_cmd.on_accepted_cb is not None:
                try:
                    pending_cmd.on_accepted_cb(ev)
                except Exception:
                    logger.exception("Error in ICOSIA command.accepted callback")
            if pending_cmd.wait_for == "accepted" and not pending_cmd.future.done():
                self._pending.pop(cmd_id, None)
                pending_cmd.future.set_result(CommandReceipt(id=cmd_id, accepted=ev))
        elif kind == "command.rejected":
            self._pending.pop(cmd_id, None)
            if not pending_cmd.future.done():
                pending_cmd.future.set_exception(
                    IcosiaCommandError(
                        command_id=cmd_id,
                        code=str(ev.get("code", "rejected")),
                        message=str(ev.get("message", "Command rejected")),
                    )
                )
        elif kind == "command.on_air":
            pending_cmd.on_air = ev
            if pending_cmd.on_air_cb is not None:
                try:
                    pending_cmd.on_air_cb(ev)
                except Exception:
                    logger.exception("Error in ICOSIA command.on_air callback")
            if pending_cmd.wait_for == "on_air" and not pending_cmd.future.done():
                self._pending.pop(cmd_id, None)
                pending_cmd.future.set_result(
                    CommandReceipt(
                        id=cmd_id,
                        accepted=pending_cmd.accepted
                        or {"event": "command.accepted", "id": cmd_id},
                        on_air=ev,
                    )
                )
        elif kind == "command.done":
            self._pending.pop(cmd_id, None)
            if not pending_cmd.future.done():
                pending_cmd.future.set_result(
                    CommandReceipt(
                        id=cmd_id,
                        accepted=pending_cmd.accepted
                        or {"event": "command.accepted", "id": cmd_id},
                        on_air=pending_cmd.on_air,
                        done=ev,
                    )
                )

    async def start_avatar(
        self,
        *,
        avatar_id: str | None = None,
        profile: SessionProfile = "interactive_stream",
        idle_mode: IdleMode = "silent_listen",
        aspect_ratio: AspectRatio | None = None,
        scene_prompt: str | None = None,
        outputs: list[dict[str, Any]] | None = None,
        timeout_s: float = 45.0,
    ) -> SessionReadyInfo:
        """Connect, send ``session.start``, and await ``session.ready``."""
        await self.connect()
        assert self._ws is not None
        start_id = f"start-{uuid.uuid4().hex[:8]}"
        payload: dict[str, Any] = {
            "event": "session.start",
            "id": start_id,
            "profile": profile,
            "idle_mode": idle_mode,
        }
        if avatar_id:
            payload["references"] = [{"role": "identity", "asset": avatar_id}]
        if aspect_ratio:
            payload["aspect_ratio"] = aspect_ratio
        if scene_prompt:
            payload["scene_prompt"] = scene_prompt
        if outputs:
            payload["outputs"] = outputs

        self._last_start_payload = payload
        self._ready = False
        loop = asyncio.get_running_loop()
        ready_fut: asyncio.Future[SessionReadyInfo] = loop.create_future()
        ready_fut.add_done_callback(_consume_future_exception)
        self._start_cmd_id = start_id
        self._ready_future = ready_fut
        try:
            await self._ws.send_json(payload)
            return await asyncio.wait_for(ready_fut, timeout=timeout_s)
        finally:
            if self._ready_future is ready_fut:
                self._ready_future = None
            if self._start_cmd_id == start_id:
                self._start_cmd_id = None

    async def send_command(
        self,
        event: dict[str, Any],
        *,
        wait_for: WaitLevel = "accepted",
        timeout_s: float = 30.0,
        retry_on_busy: int = 2,
    ) -> CommandReceipt:
        """Send a JSON control command and await its receipt."""
        if (
            not self.is_connected
            or self._ws is None
            or (self._last_start_payload is not None and not self._ready)
        ):
            raise IcosiaError(f"Control WebSocket is not ready for session {self.session_id}")

        cmd_id = str(event.get("id") or f"cmd-{uuid.uuid4().hex[:8]}")
        wire = {**event, "id": cmd_id}

        for attempt in range(retry_on_busy + 1):
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[CommandReceipt] = loop.create_future()
            self._pending[cmd_id] = _PendingCommand(wait_for=wait_for, future=fut)
            try:
                await self._ws.send_json(wire)
                return await asyncio.wait_for(fut, timeout=timeout_s)
            except IcosiaCommandError as err:
                if err.code == "busy" and attempt < retry_on_busy:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                raise
            finally:
                self._pending.pop(cmd_id, None)

        raise IcosiaError(f"Command {cmd_id} exhausted busy retries")

    async def open_audio_clip(
        self,
        *,
        clip_id: str | None = None,
        when: Literal["queue", "now"] = "now",
        text: str | None = None,
        wait_for_done: bool = True,
        on_accepted_cb: Callable[[dict[str, Any]], None] | None = None,
        on_air_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[str, asyncio.Future[CommandReceipt]]:
        """Open a streaming ``drive.speech.audio`` clip."""
        if not self.is_ready or self._ws is None:
            raise IcosiaError(f"Control WebSocket is not ready for session {self.session_id}")

        cid = clip_id or f"audio-{uuid.uuid4().hex[:8]}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[CommandReceipt] = loop.create_future()
        fut.add_done_callback(_consume_future_exception)
        self._pending[cid] = _PendingCommand(
            wait_for="done" if wait_for_done else "accepted",
            future=fut,
            on_accepted_cb=on_accepted_cb,
            on_air_cb=on_air_cb,
        )
        payload: dict[str, Any] = {
            "event": "drive.speech.audio.start",
            "id": cid,
            "when": when,
        }
        if text:
            payload["text"] = text
        await self._ws.send_json(payload)
        return cid, fut

    async def send_audio_bytes(self, pcm_24k_mono_le: bytes) -> None:
        """Send raw 24 kHz 16-bit signed LE mono PCM audio bytes."""
        if not pcm_24k_mono_le:
            return
        if len(pcm_24k_mono_le) % 2 != 0:
            raise ValueError("PCM16 audio chunk must have an even number of bytes")
        if not self.is_ready or self._ws is None:
            raise IcosiaError(f"Control WebSocket is not ready for session {self.session_id}")
        await self._ws.send_bytes(pcm_24k_mono_le)

    async def close_audio_clip(self, clip_id: str) -> bool:
        """End an open streaming audio clip. Returns True if sent on a ready WebSocket."""
        if not self.is_ready or self._ws is None:
            return False
        await self._ws.send_json({"event": "drive.speech.audio.end", "id": clip_id})
        return True

    async def aclose(self) -> None:
        """Send ``session.end`` and close the control WebSocket cleanly."""
        self._closed = True
        self._ready = False
        self._reconnecting = False
        self._ready_event.clear()
        self._terminal_event.set()
        current_task = asyncio.current_task()
        if self._reconnect_task is not None:
            reconnect_task = self._reconnect_task
            self._reconnect_task = None
            if reconnect_task is not current_task:
                reconnect_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reconnect_task
        ws = self._ws
        self._ws = None
        if ws is not None and not ws.closed:
            with contextlib.suppress(Exception):
                await ws.send_json({"event": "session.end", "id": f"end-{uuid.uuid4().hex[:8]}"})
            with contextlib.suppress(Exception):
                await ws.close(code=1000, message=b"client closed")
        if self._reader_task is not None:
            reader_task = self._reader_task
            self._reader_task = None
            if reader_task is not current_task:
                reader_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader_task
        self._fail_pending("Control session closed")
