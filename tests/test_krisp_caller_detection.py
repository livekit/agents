"""Hermetic tests for the Krisp AI Caller Detection client.

The WebSocket is replaced by an in-process fake, so no network and no API key are needed.
Timing-sensitive tests run on the virtual-time loop: the client paces audio against the
event loop clock, so seconds of streaming complete instantly and deterministically.

Properties under test, each taken from the API's contract:

- the hello is the first message and declares 16 kHz mono ``pcm_s16le``;
- audio is sent at real time in 640-byte messages, with silence filling any gap;
- a backlog is trimmed rather than sent as a burst;
- every outcome, including every failure, resolves to a result and never raises;
- only retryable failures are retried, once, as a new session.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import aiohttp
import pytest

from livekit import rtc
from livekit.plugins.krisp.caller_detection import (
    FRAME_BYTES,
    AICallerDetector,
    CallerDetectionResult,
    CallerDetectionStream,
    synthetic_score,
)

pytestmark = pytest.mark.unit

REQUEST_ID = "6f1c2b8e-0d4a-4b9e-9a51-3c2f7e8d1a90"


class FakeWS:
    """Stand-in for ``aiohttp.ClientWebSocketResponse``.

    Records what the client sends, with the loop time of each audio message, and yields
    scripted server messages from ``receive()``. Answers the hello with ``ready`` unless
    ``auto_ready`` is off.
    """

    def __init__(self, *, auto_ready: bool = True) -> None:
        self.sent_text: list[dict[str, Any]] = []
        self.sent_audio: list[tuple[float, bytes]] = []
        self.order: list[str] = []
        self.closed = False
        self.close_code: int | None = None
        self._auto_ready = auto_ready
        self._incoming: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()

    async def send_str(self, data: str) -> None:
        if self.closed:
            raise ConnectionResetError("ws closed")
        msg = json.loads(data)
        self.sent_text.append(msg)
        self.order.append("text")
        if self._auto_ready and "sample_rate" in msg:
            ready: dict[str, Any] = {"type": "ready", "request_id": REQUEST_ID, "mode": msg["mode"]}
            if "metadata" in msg:
                ready["metadata"] = msg["metadata"]
            self.feed(ready)

    async def send_bytes(self, data: bytes) -> None:
        if self.closed:
            raise ConnectionResetError("ws closed")
        self.sent_audio.append((asyncio.get_running_loop().time(), bytes(data)))
        self.order.append("audio")

    async def receive(self) -> aiohttp.WSMessage:
        return await self._incoming.get()

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.close_code = self.close_code or 1000
            self._incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None))

    def feed(self, payload: dict[str, Any]) -> None:
        self._incoming.put_nowait(
            aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(payload), None)
        )

    def feed_end(
        self, verdict: str, confidence: float, *, reason: str = "screening_complete"
    ) -> None:
        self.feed(
            {
                "type": "end",
                "reason": reason,
                "verdict": verdict,
                "confidence": confidence,
                "audio_ms": 4100,
                "speech_ms": 3880,
            }
        )

    def feed_error(
        self,
        code: str,
        *,
        close_code: int,
        retryable: bool,
        retry_after_ms: int | None = None,
    ) -> None:
        details: dict[str, Any] = {"retryable": retryable}
        if retry_after_ms is not None:
            details["retry_after_ms"] = retry_after_ms
        self.feed(
            {
                "type": "error",
                "request_id": REQUEST_ID,
                "error": {"code": code, "status_code": 503, "message": "x", "details": details},
            }
        )
        self.feed_close(close_code)

    def feed_close(self, code: int) -> None:
        self.close_code = code
        self._incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, code, None))

    @property
    def hello(self) -> dict[str, Any]:
        return self.sent_text[0]

    @property
    def end_of_audio_sent(self) -> bool:
        return {"type": "end_of_audio"} in self.sent_text


class ScriptedDetector(AICallerDetector):
    """Detector whose connect attempts are scripted: a ``FakeWS`` or an exception each."""

    def __init__(self, script: list[FakeWS | BaseException], **kwargs: Any) -> None:
        kwargs.setdefault("api_key", "test-key")
        super().__init__(**kwargs)
        self._script = list(script)
        self.connect_times: list[float] = []

    async def _connect_ws(self) -> aiohttp.ClientWebSocketResponse:
        self.connect_times.append(asyncio.get_running_loop().time())
        if not self._script:
            raise AssertionError("unexpected extra connect attempt")
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item  # type: ignore[return-value]


def make_frame(
    *, ms: int = 20, sample_rate: int = 16000, channels: int = 1, value: int = 1000
) -> rtc.AudioFrame:
    samples = sample_rate * ms // 1000
    data = value.to_bytes(2, "little", signed=True) * (samples * channels)
    return rtc.AudioFrame(
        data=data, sample_rate=sample_rate, num_channels=channels, samples_per_channel=samples
    )


async def push_realtime(stream: CallerDetectionStream, seconds: float) -> None:
    """Push non-silent 20 ms frames at real time for ``seconds``."""
    for _ in range(round(seconds / 0.02)):
        stream.push_frame(make_frame())
        await asyncio.sleep(0.02)


def is_silence(chunk: bytes) -> bool:
    return not any(chunk)


# -- score mapping ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("verdict", "confidence", "expected"),
    [
        ("human", 0.97, 0.03),
        ("human", 0.0, 1.0),
        ("uncertain", 0.4, 0.4),
        ("suspicious", 0.7, 0.7),
        ("synthetic", 0.9696, 0.9696),
        ("unknown", 0.0, None),
        ("something_new", 0.5, None),
        ("synthetic", 1.7, 1.0),
    ],
)
def test_synthetic_score(verdict: str, confidence: float, expected: float | None) -> None:
    score = synthetic_score(verdict, confidence)
    if expected is None:
        assert score is None
    else:
        assert score == pytest.approx(expected)


def test_result_round_trips_through_dict() -> None:
    result = CallerDetectionResult(
        verdict="synthetic",
        synthetic_score=0.9696,
        reason="screening_complete",
        speech_ms=3880,
        audio_ms=4100,
        request_id=REQUEST_ID,
    )
    payload = json.loads(json.dumps({**result.to_dict(), "room": "call-1"}))
    assert CallerDetectionResult.from_dict(payload) == result

    unknown = CallerDetectionResult(verdict="unknown", synthetic_score=None, reason="timeout")
    assert CallerDetectionResult.from_dict(unknown.to_dict()) == unknown


def test_detector_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KRISP_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        AICallerDetector()


def test_detector_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KRISP_API_KEY", "from-env")
    monkeypatch.setenv("KRISP_AICD_URL", "wss://eu.example/vs/aicd")
    assert AICallerDetector().url == "wss://eu.example/vs/aicd"


async def test_metadata_size_is_limited() -> None:
    detector = ScriptedDetector([])
    with pytest.raises(ValueError, match="4096"):
        detector.stream(metadata={"blob": "x" * 5000})


# -- protocol --------------------------------------------------------------------------


@pytest.mark.virtual_time
async def test_hello_is_first_and_declares_format() -> None:
    ws = FakeWS()
    detector = ScriptedDetector([ws])
    async with detector.stream(metadata={"call_id": "room-1"}) as stream:
        await push_realtime(stream, 0.2)
        ws.feed_end("human", 0.97)
        await stream.result()

    assert ws.order[0] == "text"
    assert ws.hello == {
        "sample_rate": 16000,
        "channels": 1,
        "audio_format": "pcm_s16le",
        "mode": "screening",
        "metadata": {"call_id": "room-1"},
    }
    assert stream.request_id == REQUEST_ID


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("verdict", "confidence", "score"),
    [
        ("human", 0.97, 0.03),
        ("uncertain", 0.41, 0.41),
        ("suspicious", 0.72, 0.72),
        ("synthetic", 0.9696, 0.9696),
    ],
)
async def test_screening_result(verdict: str, confidence: float, score: float) -> None:
    ws = FakeWS()
    stream = ScriptedDetector([ws]).stream()
    await push_realtime(stream, 0.1)
    ws.feed({"type": "verdict", "verdict": verdict, "confidence": confidence, "final": True})
    ws.feed_end(verdict, confidence)

    result = await stream.result()
    assert result.verdict == verdict
    assert result.synthetic_score == pytest.approx(score)
    assert result.reason == "screening_complete"
    assert result.speech_ms == 3880
    assert result.audio_ms == 4100
    assert result.request_id == REQUEST_ID
    assert ws.closed
    await stream.aclose()
    # closing after the result must not replace it
    assert (await stream.result()) == result


@pytest.mark.virtual_time
async def test_detector_unavailable_is_a_result_not_an_error() -> None:
    ws = FakeWS()
    detector = ScriptedDetector([ws])
    stream = detector.stream()
    await push_realtime(stream, 0.1)
    ws.feed_end("unknown", 0, reason="detector_unavailable")

    result = await stream.result()
    assert (result.verdict, result.synthetic_score) == ("unknown", None)
    assert result.reason == "detector_unavailable"
    assert len(detector.connect_times) == 1


# -- pacing ----------------------------------------------------------------------------


@pytest.mark.virtual_time
async def test_audio_is_paced_at_real_time_and_gaps_are_silence() -> None:
    ws = FakeWS()
    stream = ScriptedDetector([ws]).stream()
    loop = asyncio.get_running_loop()
    start = loop.time()

    await push_realtime(stream, 3.0)  # speech
    await asyncio.sleep(4.0)  # caller on mute: no frames at all
    await push_realtime(stream, 3.0)  # speech again
    elapsed = loop.time() - start

    chunks = [chunk for _, chunk in ws.sent_audio]
    assert all(len(chunk) == FRAME_BYTES for chunk in chunks)

    # Real time: 20 ms of audio per 20 ms of wall clock, within a couple of frames.
    assert abs(len(chunks) - elapsed / 0.02) <= 2

    # No bursts: consecutive messages are never closer than one frame.
    times = [t for t, _ in ws.sent_audio]
    assert min(b - a for a, b in zip(times, times[1:], strict=False)) >= 0.02 - 1e-6

    # The muted stretch was filled with silence, and the speech around it was kept.
    silent = [is_silence(chunk) for chunk in chunks]
    assert 195 <= sum(silent) <= 210
    # Silence appears only while the sender waits for input: at the very start and during
    # the mute. It never lands in the middle of speech.
    assert not any(silent[5:140])
    assert not any(silent[-140:])
    runs = sum(1 for prev, cur in zip([False] + silent, silent, strict=False) if cur and not prev)
    assert runs == 2

    ws.feed_end("human", 0.9)
    await stream.result()


@pytest.mark.virtual_time
async def test_backlog_is_trimmed_not_burst() -> None:
    ws = FakeWS()
    stream = ScriptedDetector([ws], max_buffer_ms=500).stream()
    await asyncio.sleep(0.1)  # session ready, sender running

    # Two seconds of audio arrive at once, as after a stall upstream.
    for _ in range(100):
        stream.push_frame(make_frame())
    await asyncio.sleep(1.0)

    voiced = [chunk for _, chunk in ws.sent_audio if not is_silence(chunk)]
    # At most the 500 ms cap is sent; the rest was dropped, not flushed.
    assert 20 <= len(voiced) <= 26
    times = [t for t, _ in ws.sent_audio]
    assert min(b - a for a, b in zip(times, times[1:], strict=False)) >= 0.02 - 1e-6

    ws.feed_end("human", 0.9)
    await stream.result()


@pytest.mark.virtual_time
async def test_odd_sized_and_partial_input_still_sends_whole_frames() -> None:
    ws = FakeWS()
    stream = ScriptedDetector([ws]).stream()
    # 7 ms frames never line up with the 20 ms message size.
    for _ in range(50):
        stream.push_frame(make_frame(ms=7))
        await asyncio.sleep(0.007)
    await asyncio.sleep(0.1)

    assert ws.sent_audio
    assert all(len(chunk) == FRAME_BYTES for _, chunk in ws.sent_audio)
    ws.feed_end("human", 0.9)
    await stream.result()


@pytest.mark.virtual_time
async def test_stereo_input_is_downmixed() -> None:
    ws = FakeWS()
    stream = ScriptedDetector([ws]).stream()
    for _ in range(10):
        stream.push_frame(make_frame(channels=2))
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.05)

    voiced = [chunk for _, chunk in ws.sent_audio if not is_silence(chunk)]
    assert 9 <= len(voiced) <= 10  # 10 stereo frames became 10 mono frames, not 20
    assert voiced[0][:2] == (1000).to_bytes(2, "little", signed=True)
    ws.feed_end("human", 0.9)
    await stream.result()


# -- end of input ----------------------------------------------------------------------


@pytest.mark.virtual_time
async def test_caller_leaves_early_sends_end_of_audio() -> None:
    ws = FakeWS()
    stream = ScriptedDetector([ws]).stream()
    await push_realtime(stream, 1.0)
    stream.end_input()
    await asyncio.sleep(0.2)

    assert ws.end_of_audio_sent
    assert ws.order[-1] == "text"  # nothing is sent after end_of_audio
    count = len(ws.sent_audio)
    await asyncio.sleep(1.0)
    assert len(ws.sent_audio) == count

    ws.feed_end("uncertain", 0.3, reason="end_of_audio")
    result = await stream.result()
    assert (result.verdict, result.reason) == ("uncertain", "end_of_audio")
    assert result.synthetic_score == pytest.approx(0.3)


@pytest.mark.virtual_time
async def test_no_final_message_after_end_of_audio_times_out() -> None:
    ws = FakeWS()
    detector = ScriptedDetector([ws], result_timeout=120)
    stream = detector.stream()
    loop = asyncio.get_running_loop()
    await push_realtime(stream, 1.0)
    ws.feed({"type": "verdict", "verdict": "suspicious", "confidence": 0.7, "final": False})
    stream.end_input()
    sent_at = loop.time()

    result = await stream.result()
    assert result.reason == "timeout"
    # The verdict reached so far is kept rather than discarded.
    assert (result.verdict, result.synthetic_score) == ("suspicious", pytest.approx(0.7))
    assert 18 <= loop.time() - sent_at <= 19
    assert len(detector.connect_times) == 1  # a timeout is not retried
    assert ws.closed


@pytest.mark.virtual_time
async def test_overall_deadline_forces_unknown() -> None:
    ws = FakeWS()
    stream = ScriptedDetector([ws], result_timeout=30).stream()
    loop = asyncio.get_running_loop()
    start = loop.time()
    stream.push_frame(make_frame())

    result = await stream.result()  # the fake never answers
    assert (result.verdict, result.synthetic_score, result.reason) == ("unknown", None, "timeout")
    assert 30 <= loop.time() - start <= 31
    await stream.aclose()
    assert ws.closed


@pytest.mark.virtual_time
async def test_continuous_mode_has_no_deadline_by_default() -> None:
    ws = FakeWS()
    stream = ScriptedDetector([ws], mode="continuous").stream()
    await push_realtime(stream, 1.0)
    await asyncio.sleep(600)
    assert ws.hello["mode"] == "continuous"

    ws.feed({"type": "verdict", "verdict": "synthetic", "confidence": 0.96, "final": False})
    stream.end_input()
    await asyncio.sleep(0.1)
    ws.feed_end("synthetic", 0.9691, reason="end_of_audio")
    result = await stream.result()
    assert (result.verdict, result.reason) == ("synthetic", "end_of_audio")


# -- failures and retry ----------------------------------------------------------------


@pytest.mark.virtual_time
async def test_capacity_error_retries_once_after_retry_after() -> None:
    first, second = FakeWS(auto_ready=False), FakeWS()
    first.feed_error("capacity_exhausted", close_code=1013, retryable=True, retry_after_ms=2000)
    detector = ScriptedDetector([first, second])
    stream = detector.stream()
    await push_realtime(stream, 3.0)
    second.feed_end("synthetic", 0.95)

    result = await stream.result()
    assert (result.verdict, result.reason) == ("synthetic", "screening_complete")
    assert len(detector.connect_times) == 2
    assert detector.connect_times[1] - detector.connect_times[0] >= 2.0
    assert second.hello["mode"] == "screening"  # the retry is a new session with a new hello
    assert first.closed


@pytest.mark.virtual_time
async def test_second_failure_gives_unknown() -> None:
    first, second = FakeWS(auto_ready=False), FakeWS(auto_ready=False)
    first.feed_error("model_unavailable", close_code=1013, retryable=True, retry_after_ms=100)
    second.feed_error("model_unavailable", close_code=1013, retryable=True, retry_after_ms=100)
    detector = ScriptedDetector([first, second])
    stream = detector.stream()
    stream.push_frame(make_frame())

    result = await stream.result()
    assert (result.verdict, result.synthetic_score) == ("unknown", None)
    assert result.reason == "model_unavailable"
    assert result.request_id == REQUEST_ID
    assert len(detector.connect_times) == 2


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    "code", ["invalid_api_key", "unauthorized", "concurrency_limit_exceeded", "balance_exhausted"]
)
async def test_account_errors_are_not_retried(code: str) -> None:
    ws = FakeWS(auto_ready=False)
    ws.feed_error(code, close_code=1008, retryable=False)
    detector = ScriptedDetector([ws])
    stream = detector.stream()
    stream.push_frame(make_frame())

    result = await stream.result()
    assert (result.verdict, result.reason) == ("unknown", code)
    assert len(detector.connect_times) == 1


@pytest.mark.virtual_time
async def test_unknown_error_code_follows_close_code() -> None:
    """An error without ``details.retryable`` is classified by the close code."""
    first, second = FakeWS(auto_ready=False), FakeWS()
    first.close_code = 1011
    first.feed({"type": "error", "error": {"code": "brand_new_error"}})
    detector = ScriptedDetector([first, second])
    stream = detector.stream()
    await push_realtime(stream, 1.0)
    second.feed_end("human", 0.9)

    assert (await stream.result()).verdict == "human"
    assert len(detector.connect_times) == 2


@pytest.mark.virtual_time
async def test_connection_dropped_mid_stream_retries_as_new_session() -> None:
    first, second = FakeWS(), FakeWS()
    detector = ScriptedDetector([first, second])
    stream = detector.stream()
    await push_realtime(stream, 1.0)
    first.feed_close(1006)
    await push_realtime(stream, 1.0)
    second.feed_end("human", 0.88)

    result = await stream.result()
    assert (result.verdict, result.reason) == ("human", "screening_complete")
    assert len(detector.connect_times) == 2
    assert second.sent_audio  # audio flows on the new session


@pytest.mark.virtual_time
async def test_connect_failure_retries_then_gives_unknown() -> None:
    detector = ScriptedDetector(
        [aiohttp.ClientConnectionError("refused"), aiohttp.ClientConnectionError("refused")]
    )
    stream = detector.stream()
    stream.push_frame(make_frame())

    result = await stream.result()
    assert (result.verdict, result.reason) == ("unknown", "connect_failed")
    assert result.request_id is None
    assert len(detector.connect_times) == 2


@pytest.mark.virtual_time
async def test_retries_can_be_disabled() -> None:
    detector = ScriptedDetector([aiohttp.ClientConnectionError("refused")], max_retries=0)
    stream = detector.stream()
    stream.push_frame(make_frame())
    assert (await stream.result()).reason == "connect_failed"
    assert len(detector.connect_times) == 1


@pytest.mark.virtual_time
async def test_no_ready_message_is_a_connect_failure() -> None:
    first, second = FakeWS(auto_ready=False), FakeWS()
    detector = ScriptedDetector([first, second], connect_timeout=5)
    stream = detector.stream()
    await push_realtime(stream, 6.0)
    assert not first.sent_audio  # audio is never sent before ready
    second.feed_end("human", 0.9)
    assert (await stream.result()).verdict == "human"
    assert first.closed


@pytest.mark.virtual_time
async def test_malformed_and_unknown_messages_are_ignored() -> None:
    ws = FakeWS()
    stream = ScriptedDetector([ws]).stream()
    await push_realtime(stream, 0.1)
    ws._incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, "not json", None))
    ws._incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, "[1, 2]", None))
    ws._incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.BINARY, b"\x00", None))
    ws.feed({"type": "some_future_message", "x": 1})
    ws.feed({"type": "verdict", "verdict": "not_a_verdict", "confidence": "high"})
    ws.feed_end("human", 0.9)
    assert (await stream.result()).verdict == "human"


@pytest.mark.virtual_time
async def test_aclose_before_result_resolves_cancelled() -> None:
    ws = FakeWS()
    stream = ScriptedDetector([ws]).stream()
    await push_realtime(stream, 0.5)
    waiter = asyncio.create_task(stream.result())
    await stream.aclose()

    result = await waiter
    assert (result.verdict, result.reason) == ("unknown", "cancelled")
    assert ws.closed
    stream.push_frame(make_frame())  # pushing after close is harmless
    await stream.aclose()  # and closing twice too


@pytest.mark.virtual_time
async def test_cancelling_a_waiter_does_not_cancel_the_session() -> None:
    ws = FakeWS()
    stream = ScriptedDetector([ws]).stream()
    await push_realtime(stream, 0.1)
    waiter = asyncio.create_task(stream.result())
    await asyncio.sleep(0.01)
    waiter.cancel()
    await asyncio.gather(waiter, return_exceptions=True)

    ws.feed_end("synthetic", 0.99)
    assert (await stream.result()).verdict == "synthetic"


@pytest.mark.virtual_time
async def test_api_key_and_metadata_stay_out_of_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="livekit.plugins.krisp")
    first, second = FakeWS(auto_ready=False), FakeWS()
    first.feed_error("capacity_exhausted", close_code=1013, retryable=True, retry_after_ms=10)
    detector = ScriptedDetector([first, second], api_key="secret-key-123")
    stream = detector.stream(metadata={"call_id": "sip_+15550100"})
    await push_realtime(stream, 0.5)
    second.feed_end("human", 0.9)
    await stream.result()

    logged = " ".join(f"{r.getMessage()} {r.__dict__}" for r in caplog.records)
    assert caplog.records
    assert "secret-key-123" not in logged
    assert "+15550100" not in logged
