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


@dataclass
class _PendingCommand:
    wait_for: WaitLevel
    future: asyncio.Future[CommandReceipt]
    accepted: dict[str, Any] | None = None
    on_air: dict[str, Any] | None = None


class IcosiaRealtimeController:
    """Manages the ICOSIA ``icosia.v1`` control WebSocket for a live session."""

    def __init__(
        self,
        client: IcosiaAPIClient,
        session_id: str,
        *,
        max_reconnect_attempts: int = 3,
        reconnect_base_delay_s: float = 0.5,
        on_disconnect: Callable[[IcosiaError], None] | None = None,
    ) -> None:
        self._client = client
        self.session_id = session_id
        self._max_reconnect_attempts = max_reconnect_attempts
        self._reconnect_base_delay_s = reconnect_base_delay_s
        self._on_disconnect = on_disconnect
        self._ws: aiohttp.ClientWebSocketResponse[Any] | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._reconnect_task: asyncio.Task[None] | None = None
        self._ready_future: asyncio.Future[SessionReadyInfo] | None = None
        self._pending: dict[str, _PendingCommand] = {}
        self._closed = False
        self._disconnect_notified = False
        self._last_start_payload: dict[str, Any] | None = None
        self._ready_info: SessionReadyInfo | None = None

    @property
    def is_connected(self) -> bool:
        """Return whether the control WebSocket is currently open."""
        return self._ws is not None and not self._ws.closed

    @property
    def ready_info(self) -> SessionReadyInfo | None:
        """Return the last ``session.ready`` metadata received."""
        return self._ready_info

    async def connect(self) -> None:
        """Open the ``icosia.v1`` control WebSocket if not already connected."""
        if self.is_connected:
            return
        self._closed = False
        http_session = await self._client._get_session()
        url = self._client.ws_url_for_session(self.session_id)
        try:
            self._ws = await http_session.ws_connect(
                url,
                protocols=("icosia.v1",),
                headers={"Authorization": f"Bearer {self._client.api_key}"},
                heartbeat=20.0,
            )
        except aiohttp.ClientResponseError as exc:
            raise IcosiaError(
                f"ICOSIA control WebSocket handshake failed (HTTP {exc.status})"
            ) from None
        self._reader_task = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        ws = self._ws
        if ws is None:
            return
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
            if self._ws is ws:
                self._ws = None
            close_code = close_code if close_code is not None else ws.close_code
            self._fail_pending(f"Control WebSocket closed (code={close_code})")
            if not self._closed:
                if close_code != 1008 and self._max_reconnect_attempts > 0:
                    if self._reconnect_task is None or self._reconnect_task.done():
                        self._reconnect_task = asyncio.create_task(
                            self._attempt_reconnect(close_code)
                        )
                else:
                    self._notify_disconnected(
                        IcosiaError(f"ICOSIA control WebSocket closed (code={close_code})")
                    )

    async def _attempt_reconnect(self, close_code: int | None) -> None:
        last_error: Exception | None = None
        try:
            for attempt in range(self._max_reconnect_attempts):
                if self._closed:
                    return
                await asyncio.sleep(self._reconnect_base_delay_s * (2**attempt))
                if self._closed:
                    return
                try:
                    await self.connect()
                    if self._closed:
                        return
                    if self._last_start_payload is not None and self._ws is not None:
                        await self._ws.send_json(self._last_start_payload)
                    if not self.is_connected:
                        raise IcosiaError("Control WebSocket closed immediately after reconnect")
                    logger.info(
                        "Reconnected ICOSIA control WebSocket for session %s", self.session_id
                    )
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

            if not self._closed:
                detail = f": {last_error}" if last_error is not None else ""
                self._notify_disconnected(
                    IcosiaError(
                        f"ICOSIA control WebSocket closed (code={close_code}) and failed "
                        f"to reconnect after {self._max_reconnect_attempts} attempts{detail}"
                    )
                )
        finally:
            if self._reconnect_task is asyncio.current_task():
                self._reconnect_task = None

    def _notify_disconnected(self, err: IcosiaError) -> None:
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

        pending_cmd = self._pending.get(cmd_id)
        if pending_cmd is None:
            return

        if kind == "command.accepted":
            pending_cmd.accepted = ev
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
        payload: dict[str, Any] = {
            "event": "session.start",
            "id": f"start-{uuid.uuid4().hex[:8]}",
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
        loop = asyncio.get_running_loop()
        self._ready_future = loop.create_future()
        await self._ws.send_json(payload)
        return await asyncio.wait_for(self._ready_future, timeout=timeout_s)

    async def send_command(
        self,
        event: dict[str, Any],
        *,
        wait_for: WaitLevel = "accepted",
        timeout_s: float = 30.0,
        retry_on_busy: int = 2,
    ) -> CommandReceipt:
        """Send a JSON control command and await its receipt."""
        if not self.is_connected or self._ws is None:
            raise IcosiaError(f"Control WebSocket is not connected for session {self.session_id}")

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
    ) -> tuple[str, asyncio.Future[CommandReceipt]]:
        """Open a streaming ``drive.speech.audio`` clip."""
        if not self.is_connected or self._ws is None:
            raise IcosiaError(f"Control WebSocket is not connected for session {self.session_id}")

        cid = clip_id or f"audio-{uuid.uuid4().hex[:8]}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[CommandReceipt] = loop.create_future()
        self._pending[cid] = _PendingCommand(
            wait_for="done" if wait_for_done else "accepted",
            future=fut,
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
        if not self.is_connected or self._ws is None:
            raise IcosiaError(f"Control WebSocket is not connected for session {self.session_id}")
        await self._ws.send_bytes(pcm_24k_mono_le)

    async def close_audio_clip(self, clip_id: str) -> None:
        """End an open streaming audio clip."""
        if not self.is_connected or self._ws is None:
            return
        await self._ws.send_json({"event": "drive.speech.audio.end", "id": clip_id})

    async def aclose(self) -> None:
        """Send ``session.end`` and close the control WebSocket cleanly."""
        self._closed = True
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
