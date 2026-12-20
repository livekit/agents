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

"""Bridge avatar media from a private Rooms session into the agent's LiveKit room."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import time
from collections.abc import Callable, Coroutine
from typing import Any
from urllib.parse import quote

import aiohttp
import av

from livekit import rtc
from livekit.agents import AgentSession
from livekit.agents.voice import io

from ._photo import PHOTO_MODEL
from .api import HumanlikeException
from .log import logger

LOCO_MODEL = "humanlike/loco-1"
_FACE_PREFIX = {PHOTO_MODEL: "flashhead", LOCO_MODEL: "loco1"}
VIDEO_NAME = "humanlike-video"
AUDIO_NAME = "humanlike-voice"


def video_runtime() -> Any:
    try:
        return importlib.import_module("aiortc")
    except ImportError as exc:
        raise HumanlikeException(
            "Install livekit-plugins-humanlike[video] to publish avatar video"
        ) from exc


def _face_tracks(join: dict[str, Any], model: str) -> dict[str, str]:
    """The room also contains an agent voice track. Never relay it a second time."""
    prefix = _FACE_PREFIX[model]
    ids = {p["id"] for p in join["others"] if p["identity"] == f"{prefix}-avatar"}
    pull = join["sub"].get("pull") or {}
    selected = [
        (t["kind"], t["mid"])
        for t in pull.get("tracks", [])
        if t.get("participantId") in ids
        and not t.get("errorCode")
        and t.get("mid") is not None
        and (t.get("kind"), t.get("trackName"))
        in {("video", f"{prefix}-video"), ("audio", f"{prefix}-voice")}
    ]
    mids = dict(selected)
    if len(ids) != 1 or len(selected) != 2 or len(set(mids.values())) != 2 or not pull.get("offer"):
        raise HumanlikeException("Missing or ambiguous Humanlike video and voice tracks")
    return mids


class RoomsBridge(io.AudioOutput):
    """Send only synthesized speech to Rooms. Publish the returned camera and voice together."""

    def __init__(
        self,
        http: aiohttp.ClientSession,
        room: rtc.Room,
        session: AgentSession[Any],
        on_lost: Callable[[], None],
        model: str,
    ) -> None:
        super().__init__(
            label="HumanlikeVideo",
            sample_rate=24000,
            capabilities=io.AudioOutputCapabilities(pause=False),
        )
        self._model = model
        self._http = http
        self._room = room
        self._session = session
        self._on_lost = on_lost
        self._tasks: list[asyncio.Task[None]] = []
        self._sockets: list[aiohttp.ClientWebSocketResponse] = []
        self._pc: Any = None
        self._published: list[str] = []
        self._audio: rtc.AudioSource | None = None
        self._video: rtc.VideoSource | None = None
        self._messages: asyncio.Queue[bytes | str] = asyncio.Queue()
        self._length = 0.0
        self._started = 0.0
        self._until = 0.0
        self._pending: dict[asyncio.TimerHandle, tuple[float, float]] = {}
        self._closed = False

    def _agent_closed(self, *_: object) -> None:
        self._on_lost()

    def _run(self, coro: Coroutine[Any, Any, None]) -> None:
        task = asyncio.create_task(coro)
        self._tasks.append(task)
        task.add_done_callback(self._lost)

    def _lost(self, task: asyncio.Task[None]) -> None:
        # Never log a transport exception with an agent URL or viewer token.
        if not task.cancelled():
            task.exception()
        if not self._closed:
            logger.warning("The Humanlike video connection ended")
            self._on_lost()

    async def _request(self, url: str, token: str, payload: dict[str, Any]) -> dict[str, Any]:
        async with self._http.post(
            url, headers={"Authorization": "Bearer " + token}, json=payload, allow_redirects=False
        ) as response:
            if response.status != 200:
                raise HumanlikeException(f"Video subscription failed ({response.status})")
            result: dict[str, Any] = await response.json()
            return result

    async def _watch_socket(
        self, ws: aiohttp.ClientWebSocketResponse, *, wait: bool = False
    ) -> None:
        async for message in ws:
            if message.type != aiohttp.WSMsgType.TEXT:
                continue
            data = message.json()
            if data.get("type") == "error" or data.get("status") == "failed":
                raise HumanlikeException("Humanlike could not start the avatar")
            if wait and data.get("type") == "avatar" and data.get("status") == "ready":
                return
        raise HumanlikeException("The video connection ended")

    async def connect(self, transport: dict[str, Any]) -> None:
        if transport.get("type") != "rooms":
            raise HumanlikeException("Expected a Rooms video session")
        runtime = video_runtime()
        base = transport["url"].rstrip("/") + "/api/rooms/" + quote(transport["room"], safe="")
        brain = await self._http.ws_connect(transport["agent_url"], heartbeat=15)
        self._sockets.append(brain)
        await self._watch_socket(brain, wait=True)
        join = await self._request(base + "/join", transport["viewer_token"], {})
        mids = _face_tracks(join, self._model)
        token = join["memberToken"]
        ws = await self._http.ws_connect(
            base.replace("http", "ws", 1) + "/ws", params={"token": token}, heartbeat=15
        )
        self._sockets.append(ws)
        pc = self._pc = runtime.RTCPeerConnection(runtime.RTCConfiguration(iceServers=[]))
        sub = join["sub"]
        await pc.setRemoteDescription(runtime.RTCSessionDescription(**sub["pull"]["offer"]))
        tracks = {}
        for transceiver in pc.getTransceivers():
            if transceiver.mid == mids.get(transceiver.kind):
                tracks[transceiver.kind] = transceiver.receiver.track
            else:
                transceiver.direction = "inactive"
        if not tracks.get("audio") or not tracks.get("video"):
            raise HumanlikeException("Invalid video track description")
        await pc.setLocalDescription(await pc.createAnswer())
        await self._request(
            base + "/renegotiate",
            token,
            {
                "sessionId": sub["sessionId"],
                "answer": {"type": "answer", "sdp": pc.localDescription.sdp},
            },
        )
        video, audio = tracks["video"], tracks["audio"]
        first = await video.recv()
        self._video = rtc.VideoSource(first.width, first.height)
        self._audio = rtc.AudioSource(48000, 1, queue_size_ms=120)
        for track, source in (
            (
                rtc.LocalVideoTrack.create_video_track(VIDEO_NAME, self._video),
                rtc.TrackSource.SOURCE_CAMERA,
            ),
            (
                rtc.LocalAudioTrack.create_audio_track(AUDIO_NAME, self._audio),
                rtc.TrackSource.SOURCE_MICROPHONE,
            ),
        ):
            publication = await self._room.local_participant.publish_track(
                track, rtc.TrackPublishOptions(source=source)
            )
            self._published.append(publication.sid)
        self._session.output.audio = self
        self._session.on("close", self._agent_closed)
        self._run(self._watch_socket(brain))
        self._run(self._watch_socket(ws))
        self._run(self._send(brain))
        self._run(self._video_frames(video, first, self._video))
        self._run(self._audio_frames(audio, self._audio))

    async def _video_frames(self, incoming: Any, frame: Any, source: rtc.VideoSource) -> None:
        while True:
            # WebRTC decoders normally produce planar YUV. Avoid a round trip through RGB.
            planar = frame.width % 2 == 0 and frame.height % 2 == 0
            source.capture_frame(
                rtc.VideoFrame(
                    frame.width,
                    frame.height,
                    rtc.VideoBufferType.I420 if planar else rtc.VideoBufferType.RGBA,
                    frame.to_ndarray(format="yuv420p" if planar else "rgba").tobytes(),
                )
            )
            frame = await asyncio.wait_for(incoming.recv(), 15)

    async def _audio_frames(self, incoming: Any, source: rtc.AudioSource) -> None:
        # Opus from the face participant arrives at 48 kHz, typically stereo.
        resampler = av.AudioResampler(format="s16", layout="mono", rate=48000)
        while True:
            audio = await asyncio.wait_for(incoming.recv(), 15)
            for frame in resampler.resample(audio):
                await source.capture_frame(
                    rtc.AudioFrame(frame.to_ndarray().tobytes(), 48000, 1, frame.samples)
                )

    async def _send(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        while True:
            item = await self._messages.get()
            if isinstance(item, bytes):
                await ws.send_bytes(item)
            else:
                await ws.send_json({"type": item})

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        if self._closed:
            raise HumanlikeException("The video session ended")
        if frame.sample_rate != 24000 or frame.num_channels != 1:
            raise HumanlikeException("Expected mono 24 kHz speech")
        await super().capture_frame(frame)
        if not self._length:
            self._started = time.monotonic()
            self.on_playback_started(created_at=time.time())
        self._length += frame.duration
        self._messages.put_nowait(bytes(frame.data))

    def flush(self) -> None:
        super().flush()
        if not self._length:
            return
        self._messages.put_nowait("end")
        # Rooms accepts speech faster than realtime and has no end-of-playout acknowledgement.
        # Estimate playout with the same 700 ms allowance as the face worker.
        start = max(self._until, self._started + 0.7)
        self._until = start + self._length
        self._length = 0.0

        def finish() -> None:
            begin, end = self._pending.pop(handle)
            self.on_playback_finished(playback_position=end - begin, interrupted=False)

        handle = asyncio.get_running_loop().call_later(
            max(0, self._until - time.monotonic()), finish
        )
        self._pending[handle] = (start, self._until)

    def clear_buffer(self) -> None:
        super().flush()
        while not self._messages.empty():
            self._messages.get_nowait()
        self._messages.put_nowait("clear")
        if self._audio:
            self._audio.clear_queue()
        now = time.monotonic()
        for handle, (start, end) in self._pending.items():
            handle.cancel()
            self.on_playback_finished(
                playback_position=max(0, min(now, end) - start), interrupted=True
            )
        self._pending.clear()
        if self._length:
            self.on_playback_finished(
                playback_position=max(0, min(self._length, now - self._started - 0.7)),
                interrupted=True,
            )
        self._length = self._until = 0.0

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._session.off("close", self._agent_closed)
        if self._session.output.audio is self:
            self._session.output.audio = None
        self.clear_buffer()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        for sid in self._published:
            if self._room.isconnected():
                with contextlib.suppress(Exception):
                    await self._room.local_participant.unpublish_track(sid)
        for resource in [*self._sockets, self._pc, self._audio, self._video]:
            if resource is not None:
                with contextlib.suppress(Exception):
                    if isinstance(resource, (rtc.AudioSource, rtc.VideoSource)):
                        await resource.aclose()
                    else:
                        await resource.close()
