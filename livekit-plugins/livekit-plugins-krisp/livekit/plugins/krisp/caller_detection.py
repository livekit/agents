# Copyright 2023 LiveKit, Inc.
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

"""Client for the Krisp AI Caller Detection streaming API.

The API tells whether a caller's voice is synthetic (AI-generated or cloned). This
module streams one participant's audio to it over a WebSocket and resolves to a single
:class:`CallerDetectionResult`.

It knows nothing about rooms or SIP: push :class:`rtc.AudioFrame` objects in, await one
result out::

    detector = krisp.AICallerDetector()  # reads KRISP_API_KEY
    async with detector.stream(metadata={"call_id": room_name}) as stream:
        stream.push_frame(frame)
        ...
        result = await stream.result()

Three properties are guaranteed, because the API and the calls it screens depend on them:

- **Real-time pacing.** Audio is sent as one 20 ms message every 20 ms. Gaps in the input
  (mute, hold, packet loss) are filled with silence, and a backlog is trimmed instead of
  sent as a burst. The API closes a session that falls behind real time.
- **A result always arrives.** :meth:`CallerDetectionStream.result` never raises for an
  API or network failure. It resolves to ``verdict="unknown"`` with a ``reason``.
- **Detection never blocks the call.** Nothing here touches the room, and an overall
  deadline bounds how long a result can take.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import asdict, dataclass
from types import TracebackType
from typing import Any, Literal

import aiohttp
import numpy as np

from livekit import rtc
from livekit.agents import utils

from .log import logger

DEFAULT_URL = "wss://streaming.krisp.ai/vs/aicd"

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2  # 16-bit mono
_FRAME_SECONDS = FRAME_MS / 1000

CallerDetectionMode = Literal["screening", "continuous"]
CallerVerdict = Literal["human", "uncertain", "suspicious", "synthetic", "unknown"]

_VERDICTS: frozenset[str] = frozenset({"human", "uncertain", "suspicious", "synthetic", "unknown"})

# Client-side values of ``CallerDetectionResult.reason``. Every other value comes from the
# API: an ``end.reason`` (``screening_complete``, ``end_of_audio``, ...) or an ``error.code``.
REASON_CONNECT_FAILED = "connect_failed"
REASON_CONNECTION_LOST = "connection_lost"
REASON_TIMEOUT = "timeout"
REASON_CANCELLED = "cancelled"
REASON_INTERNAL_ERROR = "client_error"

# Close codes after which a new session can succeed: server fault, restart, no capacity.
_RETRYABLE_CLOSE_CODES: frozenset[int] = frozenset({1011, 1012, 1013})

# Audio the sender waits for before it starts, or restarts after running dry. Input frames
# never arrive exactly on the send schedule; without this cushion a late frame would put a
# silent message in the middle of speech.
_PREBUFFER_BYTES = 2 * FRAME_BYTES

# How far the sender may fall behind its schedule before it re-bases the clock instead of
# catching up. Catching up would send a burst, which the API forbids.
_MAX_SEND_LAG = 0.1


def synthetic_score(verdict: str, confidence: float) -> float | None:
    """Map the API's ``confidence`` to one score: the likelihood the voice is synthetic.

    The API's ``confidence`` changes meaning with the verdict. For ``human`` it is the
    confidence that the voice is human; for ``uncertain``, ``suspicious`` and
    ``synthetic`` it is the probability that the voice is synthetic. A caller applying a
    threshold needs one scale, so ``human`` is inverted.

    This is an approximation until the API returns a single synthetic score, and the one
    place to change when it does.

    Returns:
        A score from 0 to 1, or ``None`` when the verdict is ``unknown`` (nothing was
        decided, which must not be mistaken for a low score).
    """
    if verdict == "unknown" or verdict not in _VERDICTS:
        return None
    confidence = min(1.0, max(0.0, float(confidence)))
    if verdict == "human":
        return round(1.0 - confidence, 6)
    return round(confidence, 6)


@dataclass(frozen=True)
class CallerDetectionResult:
    """The outcome of one detection session."""

    verdict: str
    """``human``, ``uncertain``, ``suspicious``, ``synthetic`` or ``unknown``."""

    synthetic_score: float | None
    """Likelihood from 0 to 1 that the voice is synthetic; ``None`` for ``unknown``."""

    reason: str
    """Why the session ended: an API ``end.reason`` or ``error.code``, or a client-side
    reason such as ``connect_failed`` or ``timeout``."""

    speech_ms: int = 0
    """How much caller speech was checked, in milliseconds."""

    audio_ms: int = 0
    """How much audio the API received, in milliseconds."""

    request_id: str | None = None
    """The API's session ID. Give it to Krisp support to find a session."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CallerDetectionResult:
        """Build a result from :meth:`to_dict` output. Unknown keys are ignored."""
        score = data.get("synthetic_score")
        return cls(
            verdict=str(data.get("verdict", "unknown")),
            synthetic_score=float(score) if score is not None else None,
            reason=str(data.get("reason", "")),
            speech_ms=int(data.get("speech_ms") or 0),
            audio_ms=int(data.get("audio_ms") or 0),
            request_id=data.get("request_id"),
        )


class _SessionError(Exception):
    """One session attempt failed. ``retryable`` says whether a new session can succeed."""

    def __init__(
        self, reason: str, *, retryable: bool, retry_after: float = 0.0, detail: str = ""
    ) -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.retryable = retryable
        self.retry_after = retry_after


class AICallerDetector:
    """Configuration for Krisp AI Caller Detection sessions.

    Create one per process and call :meth:`stream` once per call to screen.

    Args:
        api_key: Krisp project API key. Defaults to the ``KRISP_API_KEY`` environment
            variable. Keep it on the server; session keys are not accepted by the API.
        url: WebSocket endpoint. Defaults to ``KRISP_AICD_URL`` or the production
            endpoint. Use it to select a regional or staging endpoint.
        mode: ``screening`` (default) returns one final verdict at the start of a call.
            ``continuous`` checks the whole call and ends when the input ends.
        http_session: An ``aiohttp`` session to use. Defaults to the agent job's shared
            session.
        result_timeout: Seconds from the first audio frame after which the result is
            forced. Defaults to 30 in ``screening`` mode and to no limit in
            ``continuous`` mode.
        max_retries: How many times a failed session is retried as a new session.
        max_buffer_ms: Cap on audio waiting to be sent. Older audio is dropped first.
        connect_timeout: Seconds allowed for connecting and receiving ``ready``.
        end_timeout: Seconds to wait for the final message after the input ends. The API
            answers within 18 s.
        retry_delay: Minimum seconds between a failed session and its retry. A longer
            wait requested by the API takes precedence.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        url: str | None = None,
        mode: CallerDetectionMode = "screening",
        http_session: aiohttp.ClientSession | None = None,
        result_timeout: float | None = None,
        max_retries: int = 1,
        max_buffer_ms: int = 500,
        connect_timeout: float = 10.0,
        end_timeout: float = 18.0,
        retry_delay: float = 0.5,
    ) -> None:
        resolved_key = api_key or os.getenv("KRISP_API_KEY")
        if not resolved_key:
            raise ValueError("Krisp API key is required. Pass api_key=... or set KRISP_API_KEY.")
        if mode not in ("screening", "continuous"):
            raise ValueError(f"mode must be 'screening' or 'continuous', got {mode!r}")

        self._api_key = resolved_key
        self._url = url or os.getenv("KRISP_AICD_URL") or DEFAULT_URL
        self._mode: CallerDetectionMode = mode
        self._http_session = http_session
        if result_timeout is None and mode == "screening":
            result_timeout = 30.0
        self._result_timeout = result_timeout
        self._max_retries = max(0, max_retries)
        self._max_buffer_bytes = max(
            _PREBUFFER_BYTES + FRAME_BYTES, SAMPLE_RATE * 2 * max_buffer_ms // 1000
        )
        self._connect_timeout = connect_timeout
        self._end_timeout = end_timeout
        self._retry_delay = retry_delay

    @property
    def mode(self) -> CallerDetectionMode:
        return self._mode

    @property
    def url(self) -> str:
        return self._url

    def stream(self, *, metadata: dict[str, Any] | None = None) -> CallerDetectionStream:
        """Start a detection session. Must be called from a running event loop.

        Args:
            metadata: Your own data for the session, for example a call ID. The API
                returns it unchanged and limits it to 4096 bytes as JSON. Don't put
                phone numbers or other personal data in it.
        """
        if metadata is not None and len(json.dumps(metadata).encode()) > 4096:
            raise ValueError("metadata must be at most 4096 bytes as JSON")
        return CallerDetectionStream(self, metadata=metadata)

    async def _connect_ws(self) -> aiohttp.ClientWebSocketResponse:
        session = self._http_session or utils.http_context.http_session()
        return await session.ws_connect(
            self._url,
            headers={"Authorization": f"Api-Key {self._api_key}"},
            max_msg_size=1 << 20,
        )


class CallerDetectionStream:
    """One detection session. Created by :meth:`AICallerDetector.stream`."""

    def __init__(self, detector: AICallerDetector, *, metadata: dict[str, Any] | None) -> None:
        self._detector = detector
        self._metadata = metadata

        self._buf = bytearray()
        self._resampler: rtc.AudioResampler | None = None
        self._resampler_rate = 0
        self._input_ended = False
        self._first_audio = asyncio.Event()
        self._end_timed_out = False
        self._closed = False

        self._request_id: str | None = None
        self._verdict = "unknown"
        self._confidence = 0.0

        self._result_fut: asyncio.Future[CallerDetectionResult] = (
            asyncio.get_running_loop().create_future()
        )
        self._main_task = asyncio.create_task(self._main(), name="krisp_caller_detection")

    # -- input ---------------------------------------------------------------------------

    def push_frame(self, frame: rtc.AudioFrame) -> None:
        """Add caller audio. Any sample rate and channel count; converted to 16 kHz mono."""
        if self._input_ended or self._result_fut.done():
            return

        data = self._to_pcm16k_mono(frame)
        if not data:
            return
        self._buf += data

        overflow = len(self._buf) - self._detector._max_buffer_bytes
        if overflow > 0:
            # Drop the oldest audio rather than burst it; keep whole samples.
            del self._buf[: overflow + (overflow & 1)]

        self._first_audio.set()

    def end_input(self) -> None:
        """Signal that the caller's audio has ended, for example because they hung up.

        The remaining audio is sent, then the API is asked for its final verdict.
        """
        self._input_ended = True
        # Starts the overall deadline even if no audio ever arrived.
        self._first_audio.set()

    def _to_pcm16k_mono(self, frame: rtc.AudioFrame) -> bytes:
        data = bytes(frame.data)
        if frame.num_channels > 1:
            samples = np.frombuffer(data, dtype=np.int16).reshape(-1, frame.num_channels)
            data = samples.mean(axis=1).astype(np.int16).tobytes()

        if frame.sample_rate == SAMPLE_RATE:
            return data

        if self._resampler is None or self._resampler_rate != frame.sample_rate:
            self._resampler = rtc.AudioResampler(frame.sample_rate, SAMPLE_RATE, num_channels=1)
            self._resampler_rate = frame.sample_rate
        mono = rtc.AudioFrame(
            data=data,
            sample_rate=frame.sample_rate,
            num_channels=1,
            samples_per_channel=len(data) // 2,
        )
        return b"".join(bytes(f.data) for f in self._resampler.push(mono))

    # -- output --------------------------------------------------------------------------

    @property
    def request_id(self) -> str | None:
        """The API's session ID, once the session is ready."""
        return self._request_id

    async def result(self) -> CallerDetectionResult:
        """Wait for the result. Never raises for an API or network failure."""
        return await asyncio.shield(self._result_fut)

    async def aclose(self) -> None:
        """Stop the session. A pending result resolves to ``unknown`` / ``cancelled``."""
        if self._closed:
            return
        self._closed = True
        if not self._result_fut.done():
            self._main_task.cancel()
        # Once the result is settled the task is only cleaning up; let it finish so the
        # socket is closed rather than cancelling it a second time.
        await asyncio.gather(self._main_task, return_exceptions=True)
        self._settle(self._make_result(REASON_CANCELLED))

    async def __aenter__(self) -> CallerDetectionStream:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    # -- internals -----------------------------------------------------------------------

    def _make_result(
        self, reason: str, *, speech_ms: int = 0, audio_ms: int = 0
    ) -> CallerDetectionResult:
        return CallerDetectionResult(
            verdict=self._verdict,
            synthetic_score=synthetic_score(self._verdict, self._confidence),
            reason=reason,
            speech_ms=speech_ms,
            audio_ms=audio_ms,
            request_id=self._request_id,
        )

    def _settle(self, result: CallerDetectionResult) -> None:
        if not self._result_fut.done():
            self._result_fut.set_result(result)

    def _set_verdict(self, msg: dict[str, Any]) -> None:
        verdict = msg.get("verdict")
        if isinstance(verdict, str) and verdict in _VERDICTS:
            self._verdict = verdict
            try:
                self._confidence = float(msg.get("confidence") or 0.0)
            except (TypeError, ValueError):
                self._confidence = 0.0

    async def _main(self) -> None:
        run = asyncio.create_task(self._run_with_retry())
        deadline = asyncio.create_task(self._deadline())
        try:
            await asyncio.wait({run, deadline}, return_when=asyncio.FIRST_COMPLETED)
            if run.done():
                try:
                    result = run.result()
                except Exception:
                    logger.exception("caller detection failed unexpectedly")
                    result = self._make_result(REASON_INTERNAL_ERROR)
            else:
                logger.warning("caller detection timed out", extra={"request_id": self._request_id})
                result = self._make_result(REASON_TIMEOUT)
            self._settle(result)
        finally:
            for task in (run, deadline):
                if not task.done():
                    task.cancel()
            await asyncio.gather(run, deadline, return_exceptions=True)

    async def _deadline(self) -> None:
        timeout = self._detector._result_timeout
        if timeout is None:
            await asyncio.Future()  # no overall limit
        await self._first_audio.wait()
        await asyncio.sleep(timeout or 0)

    async def _run_with_retry(self) -> CallerDetectionResult:
        attempt = 0
        while True:
            try:
                return await self._run_session()
            except _SessionError as e:
                if not e.retryable or attempt >= self._detector._max_retries:
                    logger.warning(
                        "caller detection unavailable",
                        extra={"reason": e.reason, "request_id": self._request_id},
                    )
                    return self._make_result(e.reason)
                attempt += 1
                delay = max(self._detector._retry_delay, e.retry_after)
                logger.info(
                    "caller detection session failed, retrying",
                    extra={"reason": e.reason, "retry_in": delay},
                )
                await asyncio.sleep(delay)

    async def _run_session(self) -> CallerDetectionResult:
        detector = self._detector
        self._end_timed_out = False

        try:
            ws = await asyncio.wait_for(detector._connect_ws(), detector._connect_timeout)
        except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as e:
            raise _SessionError(
                REASON_CONNECT_FAILED, retryable=True, detail=type(e).__name__
            ) from e

        send_task: asyncio.Task[None] | None = None
        try:
            hello: dict[str, Any] = {
                "sample_rate": SAMPLE_RATE,
                "channels": 1,
                "audio_format": "pcm_s16le",
                "mode": detector._mode,
            }
            if self._metadata is not None:
                hello["metadata"] = self._metadata
            try:
                await ws.send_str(json.dumps(hello))
                ready = await asyncio.wait_for(self._recv_json(ws), detector._connect_timeout)
            except asyncio.TimeoutError as e:
                raise _SessionError(
                    REASON_CONNECT_FAILED, retryable=True, detail="no ready message"
                ) from e
            except (aiohttp.ClientError, OSError) as e:
                raise _SessionError(
                    REASON_CONNECTION_LOST, retryable=True, detail=type(e).__name__
                ) from e

            if ready.get("type") != "ready":
                raise _SessionError(
                    REASON_CONNECT_FAILED,
                    retryable=False,
                    detail=f"expected ready, got {ready.get('type')!r}",
                )
            request_id = ready.get("request_id")
            self._request_id = request_id if isinstance(request_id, str) else None
            logger.info(
                "caller detection session ready",
                extra={"request_id": self._request_id, "mode": detector._mode},
            )

            send_task = asyncio.create_task(self._send_loop(ws))
            while True:
                msg = await self._recv_json(ws)
                msg_type = msg.get("type")
                if msg_type == "verdict":
                    self._set_verdict(msg)
                elif msg_type == "end":
                    self._set_verdict(msg)
                    return self._make_result(
                        str(msg.get("reason") or "end"),
                        speech_ms=int(msg.get("speech_ms") or 0),
                        audio_ms=int(msg.get("audio_ms") or 0),
                    )
                # Any other message type is ignored, as the API may add new ones.
        except _SessionError:
            if self._end_timed_out:
                # We closed the socket ourselves: the API never sent its final message.
                return self._make_result(REASON_TIMEOUT)
            raise
        finally:
            try:
                if send_task is not None:
                    send_task.cancel()
                    await asyncio.gather(send_task, return_exceptions=True)
            finally:
                if not ws.closed:
                    await ws.close()

    async def _recv_json(self, ws: aiohttp.ClientWebSocketResponse) -> dict[str, Any]:
        """Return the next JSON message. Raise :class:`_SessionError` on error or close."""
        while True:
            msg = await ws.receive()
            if msg.type == aiohttp.WSMsgType.TEXT:
                try:
                    payload = json.loads(msg.data)
                except ValueError:
                    continue
                if not isinstance(payload, dict):
                    continue
                if payload.get("type") == "error":
                    raise self._api_error(payload, ws.close_code)
                return payload
            if msg.type in (
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSING,
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.ERROR,
            ):
                code = ws.close_code
                raise _SessionError(
                    REASON_CONNECTION_LOST,
                    # A clean or policy close without an error message won't improve on retry.
                    retryable=code not in (1000, 1003, 1008, 1009),
                    detail=f"close code {code}",
                )
            # Binary and control messages are not part of the protocol; skip them.

    def _api_error(self, payload: dict[str, Any], close_code: int | None) -> _SessionError:
        request_id = payload.get("request_id")
        if isinstance(request_id, str):
            self._request_id = request_id

        error = payload.get("error")
        error = error if isinstance(error, dict) else {}
        details = error.get("details")
        details = details if isinstance(details, dict) else {}

        retryable = details.get("retryable")
        if not isinstance(retryable, bool):
            retryable = close_code in _RETRYABLE_CLOSE_CODES
        try:
            retry_after = float(details.get("retry_after_ms") or 0) / 1000
        except (TypeError, ValueError):
            retry_after = 0.0

        # Branch on the code only; the message text can change and is not logged as a reason.
        return _SessionError(
            str(error.get("code") or "error"),
            retryable=retryable,
            retry_after=retry_after,
            detail=str(error.get("message") or ""),
        )

    async def _send_loop(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        """Send one 20 ms message every 20 ms, with silence whenever input runs dry."""
        loop = asyncio.get_running_loop()
        start = loop.time()
        sent = 0
        primed = False
        try:
            while True:
                delay = start + sent * _FRAME_SECONDS - loop.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                elif delay < -_MAX_SEND_LAG:
                    # The loop stalled. Re-base instead of bursting to catch up.
                    start = loop.time() - sent * _FRAME_SECONDS

                if self._input_ended and not self._buf:
                    await ws.send_str(json.dumps({"type": "end_of_audio"}))
                    break

                if not primed and len(self._buf) >= _PREBUFFER_BYTES:
                    primed = True

                if self._input_ended:
                    # Drain what is left; the last message is padded to a whole frame.
                    chunk = bytes(self._buf[:FRAME_BYTES])
                    del self._buf[:FRAME_BYTES]
                    chunk = chunk[: len(chunk) & ~1]
                    chunk += bytes(FRAME_BYTES - len(chunk))
                elif primed and len(self._buf) >= FRAME_BYTES:
                    chunk = bytes(self._buf[:FRAME_BYTES])
                    del self._buf[:FRAME_BYTES]
                else:
                    # Waiting for input: keep the stream at real time with silence.
                    primed = False
                    chunk = bytes(FRAME_BYTES)
                await ws.send_bytes(chunk)
                sent += 1

            # The API sends its final message within ``end_timeout``. If it doesn't,
            # close the socket so the receive loop stops waiting.
            await asyncio.sleep(self._detector._end_timeout)
            self._end_timed_out = True
            await ws.close()
        except (aiohttp.ClientError, OSError):
            # The receive loop reports the lost connection.
            return
