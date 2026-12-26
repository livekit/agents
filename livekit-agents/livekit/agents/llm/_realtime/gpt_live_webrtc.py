"""The WebRTC transport of the OpenAI GPT-Live API.

A WebRTC session is created by an HTTP request carrying the configuration and an SDP offer. Its
events travel on a data channel and its audio on media tracks, where a WebSocket session carries
both as JSON. Once connected, :class:`WebRTCConnection` takes the same three calls the session
makes on a websocket, so the connection loop, the close handshake and reconnects are shared.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import aiohttp
import av
import numpy as np

from livekit import rtc
from livekit.agents import APIConnectionError, APIStatusError

try:
    from aiortc import (
        MediaStreamTrack,
        RTCConfiguration,
        RTCDataChannel,
        RTCPeerConnection,
        RTCSessionDescription,
    )
    from aiortc.mediastreams import MediaStreamError
except ImportError as e:
    raise ImportError(
        "The 'aiortc' package is required for the GPT-Live WebRTC transport but is not "
        "installed.\n"
        "To fix this, install the optional dependency: pip install 'livekit-agents[webrtc]'"
    ) from e

SAMPLE_RATE = 24000
NUM_CHANNELS = 1

_DATA_CHANNEL_LABEL = "oai-events"
_FRAME_DURATION = 0.02
_FRAME_SAMPLES = int(SAMPLE_RATE * _FRAME_DURATION)
_FRAME_BYTES = _FRAME_SAMPLES * 2 * NUM_CHANNELS
# a track plays out in real time, so audio queued faster than that only adds delay: past this
# much, the oldest is dropped
_MAX_BUFFERED_INPUT_BYTES = 10 * _FRAME_BYTES
_CLOSED = aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None)


class _InputTrack(MediaStreamTrack):
    """The caller's audio, paced out one frame per frame duration, silent when none is queued."""

    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self._buf = bytearray()
        self._started_at: float | None = None
        self._pts = 0

    def push(self, data: bytes) -> None:
        self._buf += data
        if (excess := len(self._buf) - _MAX_BUFFERED_INPUT_BYTES) > 0:
            del self._buf[:excess]

    async def recv(self) -> av.AudioFrame:
        if self.readyState != "live":
            raise MediaStreamError

        loop = asyncio.get_running_loop()
        if self._started_at is None:
            self._started_at = loop.time()
        wait = self._started_at + self._pts / SAMPLE_RATE - loop.time()
        if wait > 0:
            await asyncio.sleep(wait)

        data = bytes(self._buf[:_FRAME_BYTES]).ljust(_FRAME_BYTES, b"\x00")
        del self._buf[:_FRAME_BYTES]
        # the encoder is stereo, and upmixing a mono frame there costs 3 dB: both channels
        # carry the caller instead
        frame = av.AudioFrame(format="s16", layout="stereo", samples=_FRAME_SAMPLES)
        frame.planes[0].update(np.frombuffer(data, dtype=np.int16).repeat(2).tobytes())
        frame.sample_rate = SAMPLE_RATE
        frame.pts = self._pts
        frame.time_base = Fraction(1, SAMPLE_RATE)
        self._pts += _FRAME_SAMPLES
        return frame


class WebRTCConnection:
    """One GPT-Live session over WebRTC, driven like the websocket of a WebSocket session.

    :meth:`connect` makes the HTTP request that creates the session, which carries what
    ``session.start`` carries on a websocket. After it, input audio goes out on the audio track
    and every other client event on the data channel. Server events come back from
    :meth:`receive`; the model's audio is handed to ``on_audio``.
    """

    def __init__(
        self,
        *,
        http_session: aiohttp.ClientSession,
        url: str,
        headers: dict[str, str],
        timeout: float,
        provider_label: str,
        on_audio: Callable[[rtc.AudioFrame], None],
        on_connected: Callable[[float], None],
    ) -> None:
        """
        Args:
            http_session: HTTP session the session-creating request is made on.
            url: HTTP URL of the sessions endpoint.
            headers: Headers of that request, the credentials included.
            timeout: Seconds opening the connection may take, from the offer to an open channel.
            provider_label: Name of the provider in error messages.
            on_audio: Called with each frame of the model's audio, 24 kHz mono.
            on_connected: Called with the seconds it took to create the session.
        """
        self._http_session = http_session
        self._url = url
        self._headers = headers
        self._timeout = timeout
        self._provider_label = provider_label
        self._on_audio = on_audio
        self._on_connected = on_connected

        # host candidates are enough to reach a public endpoint, and gathering them needs no
        # STUN server
        self._pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self._input = _InputTrack()
        self._channel: RTCDataChannel | None = None
        # set once the channel opens, or the peer connection is lost before it could
        self._opened = asyncio.Event()
        self._incoming = asyncio.Queue[aiohttp.WSMessage]()
        self._output_atask: asyncio.Task[None] | None = None
        self._close_atask: asyncio.Task[None] | None = None

    async def send_str(self, data: str) -> None:
        event: dict[str, Any] = json.loads(data)
        etype = event.get("type")
        if etype == "session.start":
            # the request that opened the connection started the session
            return
        elif etype == "session.input_audio.append":
            self._input.push(base64.b64decode(event["audio"]))
        elif self._channel is None or self._channel.readyState != "open":
            raise ConnectionError("the data channel is not open")
        else:
            self._channel.send(data)

    async def receive(self) -> aiohttp.WSMessage:
        return await self._incoming.get()

    async def close(self) -> None:
        # one teardown, shared by every caller and shielded from each: a caller cancelled
        # while it waits must not leave the peer connection half closed
        if self._close_atask is None:
            self._close_atask = asyncio.create_task(self._close(), name="WebRTCConnection._close")
        await asyncio.shield(self._close_atask)

    async def _close(self) -> None:
        if self._output_atask is not None:
            self._output_atask.cancel()
        self._input.stop()
        await self._pc.close()
        # only now, so that whoever reads the end of the stream finds the peer gone
        self._on_disconnected()

    async def connect(self, session: dict[str, Any]) -> None:
        """Create the session and wait until its events channel is open.

        Args:
            session: The session configuration, as ``session.start`` carries it.

        Raises:
            APIStatusError: If the service refuses the request.
            APIConnectionError: If the request fails, the peer connection is lost, or the
                channel is not open within the timeout.
        """
        try:
            await asyncio.wait_for(self._connect(session), self._timeout)
        except asyncio.TimeoutError:
            raise APIConnectionError(f"{self._provider_label} connection timed out") from None

    async def _connect(self, session: dict[str, Any]) -> None:
        pc = self._pc
        # the events channel has to be in the offer: the service does not open one
        self._channel = channel = pc.createDataChannel(_DATA_CHANNEL_LABEL)
        channel.on("open", self._opened.set)
        channel.on("message", self._on_message)
        channel.on("close", self._on_disconnected)
        pc.on("connectionstatechange", self._on_connection_state_change)
        pc.on("track", self._on_track)
        pc.addTrack(self._input)

        t0 = time.perf_counter()
        await pc.setLocalDescription(await pc.createOffer())
        body = {
            "session": session,
            "transport": {"type": "webrtc", "sdp": pc.localDescription.sdp},
        }
        try:
            async with self._http_session.post(self._url, headers=self._headers, json=body) as resp:
                if resp.status >= 400:
                    # the body can repeat the instructions it refuses, so it is not kept
                    raise APIStatusError(
                        f"{self._provider_label} connection error",
                        status_code=resp.status,
                        request_id=resp.headers.get("x-request-id"),
                    )
                answer = await resp.json()
        except aiohttp.ClientError:
            raise APIConnectionError(f"{self._provider_label} connection error") from None

        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=answer["transport"]["sdp"], type="answer")
        )
        # the answer is not yet a channel to talk on: ICE, DTLS and SCTP come first
        await self._opened.wait()
        if channel.readyState != "open":
            raise APIConnectionError(f"{self._provider_label} connection error")
        self._on_connected(time.perf_counter() - t0)

    def _on_message(self, message: str | bytes) -> None:
        if isinstance(message, bytes):
            return
        self._incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, message, None))
        # the service leaves the peer connection to the client once the session has ended
        if json.loads(message).get("type") == "session.closed":
            self._on_disconnected()

    def _on_connection_state_change(self) -> None:
        if self._pc.connectionState in ("failed", "closed"):
            self._on_disconnected()

    def _on_disconnected(self) -> None:
        self._opened.set()
        self._incoming.put_nowait(_CLOSED)

    def _on_track(self, track: MediaStreamTrack) -> None:
        if track.kind == "audio" and self._output_atask is None:
            self._output_atask = asyncio.create_task(
                self._forward_output(track), name="WebRTCConnection._forward_output"
            )

    async def _forward_output(self, track: MediaStreamTrack) -> None:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        while True:
            try:
                frame = await track.recv()
            except MediaStreamError:
                return
            if not isinstance(frame, av.AudioFrame):
                continue
            for resampled in resampler.resample(frame):
                data = resampled.to_ndarray().tobytes()
                self._on_audio(
                    rtc.AudioFrame(
                        data=data,
                        sample_rate=SAMPLE_RATE,
                        num_channels=NUM_CHANNELS,
                        samples_per_channel=len(data) // (2 * NUM_CHANNELS),
                    )
                )
