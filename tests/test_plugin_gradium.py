"""Gradium TTS and STT, against scripted fake websockets."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
)
from livekit.plugins.gradium import (
    STT,
    TTS,
    FullDuplexTTS,
    FullDuplexTTSJsonConfig,
    full_duplex_tts,
    speaker_tag,
)
from livekit.plugins.gradium.stt import SpeechStream, STTOptions

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

# no retries unless a test asks for them: they assert on the error of the single attempt
CONN_OPTS = APIConnectOptions(max_retry=0, timeout=5)

# pinned rather than imported: the value is what the API records, so a rename must fail here
API_SOURCE = "livekit-plugin"

SAMPLE_RATE = 48000
# 0.5s of int16 mono silence, enough to fill the emitter's 200ms frames
AUDIO_CHUNK = bytes(SAMPLE_RATE // 2 * 2)

READY = {"type": "ready", "request_id": "req", "model_name": "default", "sample_rate": SAMPLE_RATE}
AUDIO = {
    "type": "audio",
    "audio": base64.b64encode(AUDIO_CHUNK).decode(),
    "start_s": 0,
    "stop_s": 0.5,
}
EOS = {"type": "end_of_stream"}
ERROR = {"type": "error", "message": "Unknown voice 'nope'.", "code": 1011}
# a failure the server closes the socket on with the same, non-retryable code
UNKNOWN_MODEL = {"type": "error", "message": "Unknown model 'nope'.", "code": 1003}


@dataclass
class _Msg:
    type: Any
    data: Any = None
    extra: Any = None


class FakeWebSocket:
    """Scripted server side of one socket carrying any number of sessions.

    `scripts` holds one list of frames per session, consumed in the order the plugin
    sends `setup` messages; when the setup names a client_req_id, the script's frames
    are tagged with it unless they carry one already. Frames are JSON dicts (sent as TEXT),
    the string "close" (a CLOSE frame with `close_code`), the string "timeout"
    (receive() raises asyncio.TimeoutError, as aiohttp does when the receive timeout
    elapses), ("error", exc) (an ERROR frame, with `exc` as the socket's exception) or
    ("raise", exc) (receive() raises `exc`).
    receive() blocks while nothing is queued, like a live socket between replies.

    `fail_send_on` makes send_str raise a connection error for that message type;
    `stall_send_on` makes it block on that type until `release` is set.
    """

    def __init__(
        self,
        scripts: list[list[Any]],
        *,
        close_code: int | None = None,
        close_reason: str = "",
        fail_send_on: str | None = None,
        stall_send_on: str | None = None,
    ) -> None:
        import aiohttp

        self._ws_type = aiohttp.WSMsgType
        self._scripts = [list(script) for script in scripts]
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._fail_send_on = fail_send_on
        self._stall_send_on = stall_send_on
        self.release = asyncio.Event()
        self.close_code = close_code
        self._close_reason = close_reason
        self.closed = False
        self.sent: list[dict[str, Any]] = []
        self._exception: BaseException | None = None

    def exception(self) -> BaseException | None:
        return self._exception

    def queue(self, *frames: Any) -> None:
        """Queue frames the server sends on its own, e.g. for an earlier session."""
        for frame in frames:
            self._queue.put_nowait(frame)

    async def send_str(self, data: str) -> None:
        import aiohttp

        msg = json.loads(data)
        if msg.get("type") == self._fail_send_on:
            raise aiohttp.ClientConnectionResetError("Cannot write to closing transport")
        if msg.get("type") == self._stall_send_on:
            await self.release.wait()
        self.sent.append(msg)
        if msg["type"] == "cancel":
            self._queue.put_nowait({"type": "cancelled", "client_req_id": msg.get("client_req_id")})
        if msg["type"] == "setup":
            script = self._scripts.pop(0) if self._scripts else []
            session_id = msg.get("client_req_id")
            for frame in script:
                tagged = isinstance(frame, dict) and "client_req_id" in frame
                if session_id is not None and isinstance(frame, dict) and not tagged:
                    frame = {**frame, "client_req_id": session_id}
                self._queue.put_nowait(frame)

    async def receive(self, timeout: float | None = None) -> _Msg:
        frame = await self._queue.get()
        if frame == "timeout":
            raise asyncio.TimeoutError
        if frame == "close":
            return _Msg(self._ws_type.CLOSE, self.close_code, self._close_reason)
        if isinstance(frame, tuple) and frame[0] == "error":
            self._exception = frame[1]
            return _Msg(self._ws_type.ERROR, frame[1])
        if isinstance(frame, tuple) and frame[0] == "raise":
            raise frame[1]
        return _Msg(self._ws_type.TEXT, json.dumps(frame))

    async def close(self) -> bool:
        self.closed = True
        return True

    async def __aenter__(self) -> FakeWebSocket:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()


class FakeSession:
    """Hands out `sockets` in order, one per connect; the last one is reused for retries."""

    def __init__(self, *sockets: FakeWebSocket) -> None:
        self._sockets = list(sockets)
        self.connects: list[tuple[str, dict[str, Any]]] = []

    async def ws_connect(self, url: str, **kwargs: Any) -> FakeWebSocket:
        self.connects.append((url, kwargs))
        return self._sockets.pop(0) if len(self._sockets) > 1 else self._sockets[0]


class RejectingSession:
    """A server that refuses the websocket handshake with an HTTP status."""

    def __init__(self, status: int) -> None:
        self.status = status

    async def ws_connect(self, url: str, **kwargs: Any) -> FakeWebSocket:
        import aiohttp

        raise aiohttp.ClientResponseError(
            MagicMock(), (), status=self.status, message="Unauthorized"
        )


class HangingSession:
    """A server that never completes the websocket handshake."""

    async def ws_connect(self, url: str, **kwargs: Any) -> FakeWebSocket:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


_open_tts: list[Any] = []


@pytest.fixture(autouse=True)
async def _close_tts_instances():
    """Every TTS keeps a shared socket and its reader task; close them like the agent does."""
    yield
    for tts in _open_tts:
        await tts.aclose()
    _open_tts.clear()


def _new_tts(http_session: Any, *, tts_cls: type = TTS, **kwargs: Any):
    tts = tts_cls(api_key="test-key", http_session=http_session, **kwargs)
    _open_tts.append(tts)
    return tts


def _make_tts(
    frames: list[Any],
    *,
    close_code: int | None = None,
    tts_kwargs: dict[str, Any] | None = None,
    tts_cls: type = TTS,
    **ws_kwargs: Any,
):
    ws = FakeWebSocket([frames], close_code=close_code, **ws_kwargs)
    session = FakeSession(ws)
    return _new_tts(session, tts_cls=tts_cls, **(tts_kwargs or {})), session, ws


def _make_tts_scripts(scripts: list[list[Any]], **ws_kwargs: Any):
    """A TTS over one fake socket that will carry several sessions."""
    ws = FakeWebSocket(scripts, **ws_kwargs)
    session = FakeSession(ws)
    return _new_tts(session), session, ws


async def _drain(tts, conn_options: APIConnectOptions, text: str = "hello world") -> float:
    """Run one synthesize() and return the audio duration; bounded so a hang fails."""

    async def _go() -> float:
        duration = 0.0
        async for ev in tts.synthesize(text, conn_options=conn_options):
            duration += ev.frame.duration
        return duration

    return await asyncio.wait_for(_go(), timeout=5)


async def _drain_stream(tts, conn_options: APIConnectOptions, *chunks: str) -> float:
    async def _go() -> float:
        duration = 0.0
        async with tts.stream(conn_options=conn_options) as stream:
            for chunk in chunks or ("hello world",):
                stream.push_text(chunk)
            stream.end_input()
            async for ev in stream:
                duration += ev.frame.duration
        return duration

    return await asyncio.wait_for(_go(), timeout=5)


async def test_synthesize_emits_audio_and_sends_eos():
    from livekit.plugins.gradium.tts import WS_HEARTBEAT_S

    tts, session, ws = _make_tts([READY, AUDIO, AUDIO, EOS])

    duration = 0.0
    async for ev in tts.synthesize("hello world", conn_options=CONN_OPTS):
        duration += ev.frame.duration
    # two 0.5s chunks; the emitter may pad the tail by a few ms
    assert 1.0 <= duration <= 1.1

    assert [m["type"] for m in ws.sent] == ["setup", "text", "end_of_stream"]
    assert ws.sent[1]["text"] == "hello world"
    # pings are how a dead socket is noticed while the server is silent waiting for text
    assert session.connects[0][1]["heartbeat"] == WS_HEARTBEAT_S


@pytest.mark.parametrize("streaming", [False, True])
async def test_text_frames_become_timed_transcripts(streaming):
    from livekit.agents.types import USERDATA_TIMED_TRANSCRIPT

    text_frames = [
        {"type": "text", "text": "Hello there!", "start_s": 0.0, "stop_s": 0.8},
        {"type": "text", "text": "world", "start_s": 0.8, "stop_s": 1.0},
    ]
    tts, _, _ = _make_tts([READY, text_frames[0], AUDIO, text_frames[1], AUDIO, EOS])

    timed = []
    if streaming:
        async with tts.stream(conn_options=CONN_OPTS) as stream:
            stream.push_text("Hello there! world")
            stream.end_input()
            async for ev in stream:
                timed += ev.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    else:
        async for ev in tts.synthesize("Hello there! world", conn_options=CONN_OPTS):
            timed += ev.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])

    assert tts.capabilities.aligned_transcript
    assert [(str(t), t.start_time, t.end_time) for t in timed] == [
        ("Hello there! ", 0.0, 0.8),
        ("world ", 0.8, 1.0),
    ]


async def test_synthesize_raises_on_error_frame():
    tts, _, _ = _make_tts([READY, ERROR, "close"], close_code=1011)

    with pytest.raises(APIStatusError, match="Unknown voice 'nope'") as excinfo:
        await _drain(tts, CONN_OPTS)
    # the frame must escape as-is, not wrapped in an APIConnectionError
    assert type(excinfo.value) is APIStatusError
    # the server tags the frame with the session id; the rest is the frame as sent
    assert {k: v for k, v in excinfo.value.body.items() if k != "client_req_id"} == ERROR
    assert excinfo.value.status_code == 1011
    assert excinfo.value.retryable is True


async def test_synthesize_raises_on_close_before_eos():
    tts, _, _ = _make_tts([READY, "close"], close_code=1011, close_reason="Worker failure")

    with pytest.raises(APIStatusError, match="closed unexpectedly: Worker failure") as excinfo:
        await _drain(tts, CONN_OPTS)
    assert type(excinfo.value) is APIStatusError
    assert excinfo.value.status_code == 1011
    assert excinfo.value.retryable is True


async def test_synthesize_is_retried_after_partial_audio():
    """A retryable failure after some audio restarts the synthesis.
    Here the socket dies with the first reply; the retry opens a new one."""
    sockets = [
        FakeWebSocket([[READY, AUDIO, "close"]], close_code=1011),
        FakeWebSocket([[READY, AUDIO, EOS]]),
    ]
    session = FakeSession(*sockets)
    tts = _new_tts(session)

    duration = await _drain(tts, APIConnectOptions(max_retry=2, retry_interval=0.05, timeout=5))
    # the retry's audio, after the first attempt's when that was already played
    assert duration >= 0.5
    assert len(session.connects) == 2
    assert sockets[0].closed


async def test_error_frame_with_client_error_code_is_not_retried():
    error = {"type": "error", "message": "Unknown model 'nope'.", "code": 1003}
    tts, session, _ = _make_tts([READY, error, "close"], close_code=1003)

    with pytest.raises(APIStatusError, match="Unknown model") as excinfo:
        await _drain(tts, APIConnectOptions(max_retry=2, timeout=5))
    assert excinfo.value.retryable is False
    assert len(session.connects) == 1


async def test_error_frame_with_server_error_code_is_retried():
    sockets = [FakeWebSocket([[READY, ERROR, "close"]], close_code=1011) for _ in range(2)]
    session = FakeSession(*sockets)
    tts = _new_tts(session)

    with pytest.raises(APIStatusError, match="Unknown voice 'nope'"):
        await _drain(tts, APIConnectOptions(max_retry=1, timeout=5))
    assert len(session.connects) == 2
    assert all(ws.sent[-1]["type"] == "end_of_stream" for ws in sockets)


async def test_close_with_unsupported_data_code_is_not_retried():
    tts, session, _ = _make_tts([READY, "close"], close_code=1003)

    with pytest.raises(APIStatusError) as excinfo:
        await _drain(tts, APIConnectOptions(max_retry=2, timeout=5))
    assert excinfo.value.status_code == 1003
    assert excinfo.value.retryable is False
    assert len(session.connects) == 1


async def test_concurrency_limit_error_frame_is_retried():
    """The org's concurrency cap (1008) frees up when another session ends."""
    limit = {
        "type": "error",
        "message": "Concurrency limit exceeded: 15 active sessions",
        "code": 1008,
    }
    sockets = [
        FakeWebSocket([[READY, limit, "close"]], close_code=1008),
        FakeWebSocket([[READY, AUDIO, EOS]]),
    ]
    session = FakeSession(*sockets)
    tts = _new_tts(session)

    duration = await _drain(tts, APIConnectOptions(max_retry=1, timeout=5))
    assert 0.5 <= duration <= 0.6
    assert len(session.connects) == 2


async def test_synthesize_raises_on_transport_error():
    err = RuntimeError("frame too large")
    tts, _, _ = _make_tts([READY, ("error", err)])

    with pytest.raises(APIConnectionError) as excinfo:
        await _drain(tts, CONN_OPTS)
    assert excinfo.value.__cause__ is err


async def test_stream_emits_audio_and_sends_words_then_eos():
    tts, _, ws = _make_tts([READY, AUDIO, AUDIO, EOS])

    duration = 0.0
    async with tts.stream(conn_options=CONN_OPTS) as stream:
        stream.push_text("hello ")
        stream.push_text("world")
        stream.end_input()
        async for ev in stream:
            duration += ev.frame.duration
    assert 1.0 <= duration <= 1.1

    assert [m["type"] for m in ws.sent] == ["setup", "text", "text", "end_of_stream"]
    assert [m["text"] for m in ws.sent[1:3]] == ["hello ", "world "]


async def test_every_message_carries_the_session_id():
    tts, _, ws = _make_tts([READY, AUDIO, EOS])
    await _drain_stream(tts, CONN_OPTS)
    ids = {m.get("client_req_id") for m in ws.sent}
    assert len(ids) == 1
    assert None not in ids


async def test_stream_raises_on_error_frame():
    tts, _, _ = _make_tts([READY, ERROR, "close"], close_code=1011)

    with pytest.raises(APIStatusError, match="Unknown voice 'nope'") as excinfo:
        await _drain_stream(tts, CONN_OPTS)
    assert type(excinfo.value) is APIStatusError
    # the server tags the frame with the session id; the rest is the frame as sent
    assert {k: v for k, v in excinfo.value.body.items() if k != "client_req_id"} == ERROR


async def test_stream_raises_on_close_before_eos():
    tts, _, _ = _make_tts([READY, AUDIO, "close"], close_code=1011)

    with pytest.raises(APIStatusError) as excinfo:
        await _drain_stream(tts, CONN_OPTS)
    assert excinfo.value.status_code == 1011


async def test_stream_raises_on_transport_error():
    err = RuntimeError("frame too large")
    tts, _, _ = _make_tts([READY, ("error", err)])

    with pytest.raises(APIConnectionError) as excinfo:
        await _drain_stream(tts, CONN_OPTS)
    assert excinfo.value.__cause__ is err


async def test_close_without_code_is_retryable():
    """A socket that just dies has no close code; that is a transient failure."""
    tts, _, _ = _make_tts([READY, "close"])

    with pytest.raises(APIStatusError) as excinfo:
        await _drain(tts, CONN_OPTS)
    assert excinfo.value.status_code == -1
    assert excinfo.value.retryable is True


async def test_error_frame_without_fields_is_still_an_error():
    tts, _, _ = _make_tts([READY, {"type": "error"}, "close"])

    with pytest.raises(APIStatusError, match="unknown error") as excinfo:
        await _drain(tts, CONN_OPTS)
    assert excinfo.value.status_code == -1
    assert excinfo.value.retryable is True


@pytest.mark.parametrize("drain", [_drain, _drain_stream])
async def test_waiting_for_ready_times_out(drain):
    """The server never answers the setup: fail after conn_options.timeout."""
    tts, _, _ = _make_tts([])

    with pytest.raises(APITimeoutError):
        await drain(tts, APIConnectOptions(max_retry=0, timeout=0.2))


async def test_waiting_for_ready_is_one_deadline():
    """Frames before `ready` do not restart the wait for it."""
    tts, _, ws = _make_tts([])

    async def diagnostics() -> None:
        for _ in range(4):
            await asyncio.sleep(0.15)
            ws.queue({**LOG, "client_req_id": ws.sent[0]["client_req_id"]})

    noise = asyncio.create_task(diagnostics())
    started = asyncio.get_running_loop().time()
    try:
        with pytest.raises(APITimeoutError):
            await _drain(tts, APIConnectOptions(max_retry=0, timeout=0.2))
    finally:
        await noise
    assert asyncio.get_running_loop().time() - started < 0.7


async def test_no_timeout_while_the_text_source_is_open():
    """Once the session is ready, silence is the server waiting for text, not a fault."""
    tts, _, ws = _make_tts([READY])

    async def _go() -> float:
        duration = 0.0
        async with tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=0.2)) as stream:
            stream.push_text("hello ")
            await asyncio.sleep(0.5)  # a slow LLM: longer than the timeout
            client_req_id = ws.sent[0]["client_req_id"]
            ws.queue(
                {**AUDIO, "client_req_id": client_req_id}, {**EOS, "client_req_id": client_req_id}
            )
            stream.push_text("world")
            stream.end_input()
            async for ev in stream:
                duration += ev.frame.duration
        return duration

    assert 0.5 <= await asyncio.wait_for(_go(), timeout=5) <= 0.6


@pytest.mark.parametrize("drain", [_drain, _drain_stream])
async def test_a_stalled_server_times_out_once_the_text_is_out(drain):
    """With all the text sent there is nothing to wait for: a silent server is a fault."""
    tts, _, _ = _make_tts([READY, AUDIO])

    with pytest.raises(APITimeoutError):
        await drain(tts, APIConnectOptions(max_retry=0, timeout=0.2))


@pytest.mark.parametrize("drain", [_drain, _drain_stream])
async def test_rejected_handshake_raises_status_error(drain):
    tts = _new_tts(RejectingSession(401))

    with pytest.raises(APIStatusError, match="Unauthorized") as excinfo:
        await drain(tts, APIConnectOptions(max_retry=2, timeout=5))
    assert excinfo.value.status_code == 401
    # 4xx is final: the base class must not have retried
    assert excinfo.value.retryable is False


@pytest.mark.parametrize("drain", [_drain, _drain_stream])
async def test_malformed_audio_frame_raises_connection_error(drain):
    bad_audio = {"type": "audio", "audio": "abc"}  # not valid base64 (bad padding)
    tts, _, _ = _make_tts([READY, bad_audio, EOS])

    with pytest.raises(APIConnectionError) as excinfo:
        await drain(tts, CONN_OPTS)
    assert isinstance(excinfo.value.__cause__, binascii.Error)


async def test_stream_send_failure_raises_connection_error():
    """A send that fails mid-stream must surface, not hang behind the blocked receive."""
    tts, _, _ = _make_tts([READY], fail_send_on="text")

    with pytest.raises(APIConnectionError) as excinfo:
        await asyncio.wait_for(_drain_stream(tts, CONN_OPTS), timeout=5)
    assert "closing transport" in str(excinfo.value)


@pytest.mark.parametrize("drain", [_drain, _drain_stream])
async def test_connect_sends_api_source_header(drain):
    tts, session, _ = _make_tts([READY, AUDIO, EOS])
    await drain(tts, CONN_OPTS)
    assert session.connects[0][1]["headers"] == {
        "x-api-key": "test-key",
        "x-api-source": API_SOURCE,
    }


async def test_stt_sends_api_source_header():
    recorded: dict[str, Any] = {}

    class _Socket:
        async def send_str(self, message: str) -> None:
            pass

    class _Session:
        async def ws_connect(self, url: str, **kwargs: Any) -> _Socket:
            recorded["headers"] = kwargs["headers"]
            return _Socket()

    def _skip_task(coro, *args, **kwargs):
        coro.close()
        return MagicMock()

    stt = STT(api_key="test-key")
    with patch("livekit.agents.stt.stt.asyncio.create_task", side_effect=_skip_task):
        stream = SpeechStream(
            stt=stt,
            opts=STTOptions(),
            conn_options=DEFAULT_API_CONNECT_OPTIONS,
            api_key="test-key",
            model_endpoint="wss://api.gradium.ai/api/speech/asr",
            model_name="default",
            http_session=_Session(),  # type: ignore[arg-type]
        )
    await stream._connect_ws()

    assert recorded["headers"] == {"x-api-key": "test-key", "x-api-source": API_SOURCE}


@pytest.mark.parametrize("drain", [_drain, _drain_stream])
async def test_hung_connect_times_out(drain):
    """The handshake is bounded by `conn_options.timeout`, not aiohttp's five minutes."""
    tts = _new_tts(HangingSession())
    with pytest.raises(APITimeoutError):
        await drain(tts, APIConnectOptions(max_retry=0, timeout=0.2))


@pytest.mark.parametrize("cls", [TTS, STT])
def test_model_reports_model_name(cls):
    assert cls(api_key="test-key", model_name="my-model").model == "my-model"
    assert cls(api_key="test-key").model == "default"


@pytest.mark.parametrize(
    ("ctor", "update", "expected"),
    [
        # pinned on purpose: the default speaker is user-visible behaviour
        ({}, {}, {"voice_id": "vjFyp2BcCyTlUmYb"}),
        ({"voice": "narrator"}, {}, {"voice": "narrator"}),
        ({"voice_id": "abc"}, {}, {"voice_id": "abc"}),
        ({}, {"voice": "narrator"}, {"voice": "narrator"}),
        ({"voice": "narrator"}, {"voice_id": "abc"}, {"voice_id": "abc"}),
    ],
)
async def test_setup_sends_exactly_one_of_voice_and_voice_id(ctor, update, expected):
    tts, _, ws = _make_tts([READY, AUDIO, EOS], tts_kwargs=ctor)
    tts.update_options(**update)
    await _drain(tts, CONN_OPTS)
    assert {k: v for k, v in ws.sent[0].items() if k in ("voice", "voice_id")} == expected


def test_voice_and_voice_id_are_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        TTS(api_key="test-key", voice="narrator", voice_id="abc")
    with pytest.raises(ValueError, match="mutually exclusive"):
        TTS(api_key="test-key").update_options(voice="narrator", voice_id="abc")


LOG = {"type": "log", "level": "warning", "message": "unused json_config keys: tmep"}


@pytest.mark.parametrize("drain", [_drain, _drain_stream])
async def test_server_log_frames_are_logged_at_their_level(drain, caplog):
    import logging

    tts, _, _ = _make_tts([READY, LOG, {**LOG, "level": "error", "message": "boom"}, AUDIO, EOS])

    with caplog.at_level(logging.DEBUG, logger="livekit.plugins.gradium"):
        await drain(tts, CONN_OPTS)

    diagnostics = [
        (r.levelno, getattr(r, "lk.pii.message"))
        for r in caplog.records
        if r.getMessage() == "received a Gradium diagnostic"
    ]
    assert (logging.WARNING, "unused json_config keys: tmep") in diagnostics
    assert (logging.ERROR, "boom") in diagnostics
    assert not any("unknown Gradium message" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("drain", [_drain, _drain_stream])
@pytest.mark.parametrize(
    ("ctor", "expected"),
    [({}, None), ({"log_level": "warning"}, "warning"), ({"log_level": "error"}, "error")],
)
async def test_setup_asks_for_server_logs_only_when_enabled(drain, ctor, expected):
    tts, _, ws = _make_tts([READY, AUDIO, EOS], tts_kwargs=ctor)
    await drain(tts, CONN_OPTS)
    assert ws.sent[0].get("log_level") == expected


@pytest.mark.parametrize("drain", [_drain, _drain_stream])
async def test_setup_asks_for_48khz_pcm_by_name(drain):
    # a bare "pcm" is the model's own rate, which a self-hosted server may not run at
    tts, _, ws = _make_tts([READY, AUDIO, EOS])
    await drain(tts, CONN_OPTS)
    assert ws.sent[0]["output_format"] == "pcm_48000"
    assert tts.sample_rate == 48000


# --- FullDuplexTTS -------------------------------------------------------------------

VOICES = ["voice-a", "voice-b"]


def _make_full_duplex_tts(frames: list[Any], *, close_code: int | None = None, **tts_kwargs: Any):
    """`_make_tts` for a FullDuplexTTS with two voices unless `voice_ids` is given."""
    tts_kwargs.setdefault("voice_ids", VOICES)
    return _make_tts(frames, close_code=close_code, tts_kwargs=tts_kwargs, tts_cls=FullDuplexTTS)


def _sent_lines(ws: FakeWebSocket) -> list[tuple[int, str]]:
    """The `(speaker_id, text)` of every text message the plugin sent."""
    return [(m["speaker_id"], m["text"]) for m in ws.sent if m["type"] == "text"]


async def test_full_duplex_setup_names_every_voice_and_tags_become_speaker_ids():
    # One session carries the whole script: speaker 0's voice is `voice_id`, the others
    # follow in order, and each tagged turn goes out as a message with that speaker's id,
    # the tag itself removed.
    tts, _, ws = _make_full_duplex_tts(
        [READY, AUDIO, EOS], extra_json_config=FullDuplexTTSJsonConfig(turn_gap=4)
    )
    script = f"{speaker_tag(0)}Hi, I'm Harper. {speaker_tag(1)}[playful] And I'm Russell."
    await _drain(tts, CONN_OPTS, script)

    assert ws.sent[0] == {
        "type": "setup",
        "model_name": "full-duplex-tts",
        "output_format": "pcm_48000",
        "voice_id": "voice-a",
        "additional_voice_ids": ["voice-b"],
        "json_config": json.dumps({"turn_gap": 4, "separate_output_streams": False}),
    }
    assert _sent_lines(ws) == [(0, "Hi, I'm Harper."), (1, "[playful] And I'm Russell.")]
    assert ws.sent[-1] == {"type": "end_of_stream"}


async def test_full_duplex_text_before_the_first_tag_goes_to_the_default_speaker():
    # `speaker` only decides who says the untagged opening; tags take over after it.
    tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS], speaker=1)
    await _drain(tts, CONN_OPTS, f"Hello there {speaker_tag(0)}hi")
    assert _sent_lines(ws) == [(1, "Hello there"), (0, "hi")]


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        # nothing given: the plugin defaults apply
        (None, {"turn_gap": 4, "temp": 0.7}),
        # a dataclass overrides only the fields it sets
        (FullDuplexTTSJsonConfig(turn_gap=20), {"turn_gap": 20, "temp": 0.7}),
        # a dict also carries keys the dataclass does not name, but never separate tracks
        (
            {"turn_gap": 20, "max_padding": 3},
            {"turn_gap": 20, "temp": 0.7, "max_padding": 3},
        ),
        ({"separate_output_streams": False}, {"turn_gap": 4, "temp": 0.7}),
    ],
)
async def test_full_duplex_json_config_merges_defaults_then_caller_config(
    monkeypatch, extra, expected
):
    # The session's json_config is the plugin defaults, overridden by the caller's
    # `extra_json_config`, and always asks for one mixed track since this TTS plays one.
    monkeypatch.setattr(
        full_duplex_tts, "DEFAULT_JSON_CONFIG", FullDuplexTTSJsonConfig(turn_gap=4, temp=0.7)
    )
    tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS], extra_json_config=extra)
    await _drain(tts, CONN_OPTS)
    assert json.loads(ws.sent[0]["json_config"]) == {
        **expected,
        "separate_output_streams": False,
    }


def test_full_duplex_rejects_separate_output_streams_at_construction():
    with pytest.raises(ValueError, match="separate_output_streams=False"):
        _make_full_duplex_tts([], extra_json_config={"separate_output_streams": True})


async def test_full_duplex_rejects_separate_output_streams_without_applying_update():
    tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS])
    with pytest.raises(ValueError, match="separate_output_streams=False"):
        tts.update_options(
            voice_ids=["new-a", "new-b"],
            speaker=1,
            extra_json_config={"turn_gap": 20, "separate_output_streams": True},
        )

    await _drain(tts, CONN_OPTS)
    assert ws.sent[0]["voice_id"] == VOICES[0]
    assert ws.sent[0]["additional_voice_ids"] == VOICES[1:]
    assert json.loads(ws.sent[0]["json_config"]) == {"separate_output_streams": False}
    assert _sent_lines(ws) == [(0, "hello world")]


async def test_full_duplex_stream_parses_tags_split_across_pushes():
    # LLM deltas cut text anywhere. Messages must still end on whitespace (the server
    # reads a message boundary as a word boundary), a tag cut in two must still switch
    # the speaker, and other markup such as a break tag must reach the server whole.
    tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS])
    chunks = [
        "So, ch",
        "ess. <spe",
        'aker id="1',
        '">Same',
        " here.",
        "<break time",
        '="1s"/> Bye.',
    ]
    await _drain_stream(tts, CONN_OPTS, *chunks)

    lines = _sent_lines(ws)
    assert all(text == text.strip() for _, text in lines)
    assert " ".join(text for speaker, text in lines if speaker == 0) == "So, chess."
    assert " ".join(text for speaker, text in lines if speaker == 1) == (
        'Same here.<break time="1s"/> Bye.'
    )
    assert ws.sent[-1] == {"type": "end_of_stream"}


async def test_full_duplex_accepts_single_quoted_and_closing_speaker_tags():
    script = """<speaker id="0">Hi</speaker><speaker id='1'>Hey</speaker> again."""
    expected = [(0, "Hi"), (1, "Hey"), (1, "again.")]
    tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS])
    await _drain(tts, CONN_OPTS, script)
    assert _sent_lines(ws) == [(0, "Hi"), (1, "Hey again.")]

    for chunks in [list(script), *([script[:i], script[i:]] for i in range(1, len(script)))]:
        tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS])
        await _drain_stream(tts, CONN_OPTS, *chunks)
        assert _sent_lines(ws) == expected


@pytest.mark.parametrize("control", ['<break time="1s"/>', "[[oh wow]]", "**very happy**"])
async def test_full_duplex_stream_keeps_controls_whole(control):
    # Whitespace inside a control must never become a message boundary, including when
    # a delta ends immediately after the control. Exercise every two-delta split and
    # character-at-a-time input, reusing the websocket helpers to check actual messages.
    script = f"Hello,{control}"
    chunkings = [[script[:i], script[i:]] for i in range(1, len(script))]
    for chunks in [[script], list(script), *chunkings]:
        tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS])
        await _drain_stream(tts, CONN_OPTS, *chunks)
        assert _sent_lines(ws) == [(0, script)]


@pytest.mark.parametrize("separator", ["", " "])
@pytest.mark.parametrize("word", ["hour,", "**hour**"])
async def test_full_duplex_stream_keeps_listener_reaction_with_its_word(separator, word):
    pair = f"{word}{separator}[[oh wow]]"
    script = f"It took us an {pair} which felt illegal."
    chunkings = ((script[:i], script[i:]) for i in range(1, len(script)))
    for chunks in [(script,), tuple(script), *chunkings]:
        tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS])
        await _drain_stream(tts, CONN_OPTS, *chunks)
        texts = [text for _, text in _sent_lines(ws)]
        assert " ".join(texts) == script
        assert any(pair in text for text in texts)


async def test_full_duplex_lowers_expressive_markup_for_each_speaker():
    from livekit.agents.types import USERDATA_TIMED_TRANSCRIPT

    script = (
        '<speaker id="0"><expr type="expression" label="playful"/> That was '
        '<expr type="prosody" label="emphasis">too loud</expr>[[wow]] today.'
        '<speaker id="1"><expr type="sound" label="laughter"/> '
        '<expr type="break" label="500ms"/> Sorry.'
    )
    expected = [
        (0, "[playful] That was **too loud**[[wow]] today."),
        (1, '[laughter] <break time="0.5s"/> Sorry.'),
    ]
    echoed_words = [
        {"type": "text", "text": "**loud**", "start_s": 0.1, "stop_s": 0.4, "stream_id": 0},
        {"type": "text", "text": "Sorry.", "start_s": 1.0, "stop_s": 1.4, "stream_id": 1},
    ]
    tts, _, ws = _make_full_duplex_tts([READY, *echoed_words, AUDIO, EOS])
    timed = []
    async for ev in tts.synthesize(script, conn_options=CONN_OPTS):
        timed.extend(ev.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, []))
    assert _sent_lines(ws) == expected
    assert [(str(w), w.start_time, w.end_time, w.speaker_id) for w in timed] == [
        ("loud ", 0.1, 0.4, "0"),
        ("Sorry. ", 1.0, 1.4, "1"),
    ]

    for chunks in [(script,), tuple(script)]:
        tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS])
        await _drain_stream(tts, CONN_OPTS, *chunks)
        lines = _sent_lines(ws)
        for speaker, text in expected:
            assert " ".join(line for index, line in lines if index == speaker) == text
        assert any("**too loud**[[wow]]" in line for _, line in lines)


async def test_full_duplex_stream_preserves_emphasis_at_content_limit():
    words = "a " * 63 + "bc"  # 128 characters
    script = f'Hi <expr type="prosody" label="emphasis">{words}</expr> done'
    tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS])

    await _drain_stream(tts, CONN_OPTS, *script)

    assert _sent_lines(ws) == [(0, "Hi"), (0, f"**{words}**"), (0, "done")]


def test_full_duplex_ignores_invalid_expr_labels_and_limits_pauses():
    tts, _, _ = _make_full_duplex_tts([])
    text = (
        '<expr type="expression" label="sad:high"/>Hello '
        '<expr type="sound" label="laughter:2"/>there '
        '<expr type="break" label="10ms"/> '
        '<expr type="break" label="3s"/> '
        '<expr type="break" label="invalid"/>'
    )
    assert tts.markup.convert(text).strip() == 'Hello there <break time="0.1s"/> <break time="2s"/>'


def test_full_duplex_expr_instructions_respect_sound_steering():
    tts, _, _ = _make_full_duplex_tts([])
    instructions = tts.markup.llm_instructions(
        speech_steering={"nonverbal_sounds": {"laughing": False}}
    )
    assert instructions is not None
    assert "laughter" not in instructions
    assert '<expr type="sound" label="breath"/>' in instructions
    assert '<expr type="prosody" label="emphasis">' in instructions


def test_full_duplex_parser_closing_tag_separates_words():
    tts, _, _ = _make_full_duplex_tts([])
    parser = full_duplex_tts._ScriptParser(0, tts.markup)
    assert parser.flush("Hi</speaker>there") == [(0, "Hi there")]
    assert parser.flush("Hey</speaker> again.") == [(0, "Hey again.")]


@pytest.mark.parametrize(
    ("script", "one_shot_text", "streamed_texts"),
    [
        ("Hello</speaker>! Next.", "Hello! Next.", ["Hello!", "Next."]),
        ("Hi</speaker>there", "Hi there", ["Hi", "there"]),
        ("Hi</speaker>**there**", "Hi **there**", ["Hi", "**there**"]),
        (
            'Hi</speaker><expr type="prosody" label="emphasis">there</expr>',
            "Hi **there**",
            ["Hi", "**there**"],
        ),
        (
            'Hi</speaker><expr type="expression" label="happy"/>there',
            "Hi [happy]there",
            ["Hi", "[happy]there"],
        ),
        (
            'A<expr type="prosody" label="emphasis"> big </expr>B',
            "A **big** B",
            ["A **big** B"],
        ),
        ("Hello</speaker>", "Hello", ["Hello"]),
    ],
)
async def test_full_duplex_closing_tag_boundaries(script, one_shot_text, streamed_texts):
    tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS])
    await _drain(tts, CONN_OPTS, script)
    assert _sent_lines(ws) == [(0, one_shot_text)]

    chunkings = ([script[:i], script[i:]] for i in range(1, len(script)))
    for chunks in [[script], list(script), *chunkings]:
        tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS])
        await _drain_stream(tts, CONN_OPTS, *chunks)
        assert _sent_lines(ws) == [(0, text) for text in streamed_texts]


@pytest.mark.parametrize("literal", ["< 5", "<3"])
def test_full_duplex_parser_streams_literal_angle_brackets(literal):
    tts, _, _ = _make_full_duplex_tts([])
    parser = full_duplex_tts._ScriptParser(0, tts.markup)
    assert parser.push("If the value is ") == [(0, "If the value")]
    assert parser.push(f"{literal} we stop. Then ") == [(0, f"is {literal} we stop.")]
    assert parser.flush() == [(0, "Then")]


@pytest.mark.parametrize("opener", ["<break ", "[", "[[", "**"])
def test_full_duplex_parser_recovers_from_unclosed_control(opener):
    tts, _, _ = _make_full_duplex_tts([])
    parser = full_duplex_tts._ScriptParser(0, tts.markup)
    assert parser.push(f"Start {opener}") == []
    prose = "More dialogue follows. " * 10
    released = [text for _, text in parser.push(prose)]
    assert released
    remaining = [text for _, text in parser.flush()]
    assert " ".join(released + remaining) == f"Start {opener}{prose}".strip()


async def test_full_duplex_stream_releases_text_around_controls():
    # Text before and after the reaction still streams with one word of lookahead.
    tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS])
    await _drain_stream(
        tts, CONN_OPTS, "Hello there,[[oh ", "wow]] friend ", speaker_tag(1), "Good bye"
    )
    assert _sent_lines(ws) == [
        (0, "Hello"),
        (0, "there,[[oh wow]]"),
        (0, "friend"),
        (1, "Good"),
        (1, "bye"),
    ]


async def test_full_duplex_stream_finishes_at_flush_and_new_stream_resets_speaker():
    first_ws = FakeWebSocket([[READY, AUDIO, EOS]])
    second_ws = FakeWebSocket([[READY, AUDIO, EOS]])
    session = FakeSession(first_ws, second_ws)
    tts = FullDuplexTTS(
        voice_ids=VOICES,
        api_key="test-key",
        http_session=session,  # type: ignore[arg-type]
    )

    async def synthesize_first_segment():
        async with tts.stream(conn_options=CONN_OPTS) as stream:
            stream.flush()  # An empty flush leaves the stream open for its script.
            stream.push_text(f"{speaker_tag(1)}First.")
            stream.flush()
            return [audio async for audio in stream]

    assert await asyncio.wait_for(synthesize_first_segment(), timeout=1)
    await _drain_stream(tts, CONN_OPTS, "Second.")

    assert len(session.connects) == 2
    assert _sent_lines(first_ws) == [(1, "First.")]
    assert _sent_lines(second_ws) == [(0, "Second.")]
    assert first_ws.sent[-1] == second_ws.sent[-1] == {"type": "end_of_stream"}


async def test_full_duplex_stream_retries_when_dialogue_produces_no_audio():
    first_ws = FakeWebSocket([[READY, EOS]])
    second_ws = FakeWebSocket([[READY, AUDIO, EOS]])
    session = FakeSession(first_ws, second_ws)
    tts = FullDuplexTTS(
        voice_ids=VOICES,
        api_key="test-key",
        http_session=session,  # type: ignore[arg-type]
    )
    opts = APIConnectOptions(max_retry=1, retry_interval=0, timeout=5)

    await _drain_stream(tts, opts, speaker_tag(1), "Hello.", speaker_tag(0))

    assert len(session.connects) == 2
    assert _sent_lines(first_ws) == _sent_lines(second_ws) == [(1, "Hello.")]


async def test_full_duplex_sends_options_and_speaker_ids_unchecked():
    # Beyond the voice count, the plugin does not validate: a speaker without a voice and
    # out-of-range tuning go to the server as given, so the server stays the only judge of
    # what a model accepts.
    tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS], extra_json_config={"turn_gap": 999})
    await _drain(tts, CONN_OPTS, f"hello {speaker_tag(5)}hi")

    assert json.loads(ws.sent[0]["json_config"]) == {
        "turn_gap": 999,
        "separate_output_streams": False,
    }
    assert _sent_lines(ws) == [(0, "hello"), (5, "hi")]


@pytest.mark.parametrize("voice_ids", [[], ["only-one"]])
async def test_full_duplex_needs_at_least_two_voices(voice_ids):
    # A full-duplex session needs speaker 0's voice plus at least one more: fewer fails
    # at construction and in update_options, before any session is opened.
    with pytest.raises(ValueError, match="at least two voice_ids"):
        _make_full_duplex_tts([], voice_ids=voice_ids)

    tts, session, _ = _make_full_duplex_tts([])
    with pytest.raises(ValueError, match="at least two voice_ids"):
        tts.update_options(voice_ids=voice_ids)
    assert session.connects == []


async def test_full_duplex_server_rejection_propagates_as_is():
    # Since the plugin does not validate, a rejected session must surface the server's own
    # error frame unchanged, with the close code that decides whether it is retried.
    error = {"type": "error", "message": "turn_gap should be between 0 and 250", "code": 1011}
    tts, _, _ = _make_full_duplex_tts([error, "close"], close_code=1011)

    with pytest.raises(APIStatusError, match="turn_gap should be between 0 and 250") as excinfo:
        await _drain(tts, CONN_OPTS)
    assert type(excinfo.value) is APIStatusError
    assert excinfo.value.body == error
    assert excinfo.value.status_code == 1011


async def test_full_duplex_update_options_applies_to_the_next_session():
    # Voices, default speaker and tuning changed after construction are what the next
    # session is opened with.
    tts, _, ws = _make_full_duplex_tts([READY, AUDIO, EOS])
    tts.update_options(
        voice_ids=["a", "b", "c"],
        speaker=2,
        extra_json_config=FullDuplexTTSJsonConfig(turn_gap=20),
    )
    await _drain(tts, CONN_OPTS, f"hello {speaker_tag(0)}hi")

    assert ws.sent[0]["voice_id"] == "a"
    assert ws.sent[0]["additional_voice_ids"] == ["b", "c"]
    assert json.loads(ws.sent[0]["json_config"]) == {
        "turn_gap": 20,
        "separate_output_streams": False,
    }
    assert _sent_lines(ws) == [(2, "hello"), (0, "hi")]


# --- TTS multiplexing: one socket per TTS instance, sessions in parallel on it -------


@pytest.mark.parametrize("drain", [_drain, _drain_stream])
async def test_send_failure_retries_on_a_new_socket(drain):
    """A failed send means the transport is gone even if the reader has not seen it yet:
    the retry must open a new socket, not reuse the broken one."""
    sockets = [
        FakeWebSocket([[READY]], fail_send_on="text"),
        FakeWebSocket([[READY, AUDIO, EOS]]),
    ]
    session = FakeSession(*sockets)
    tts = _new_tts(session)

    duration = await drain(tts, APIConnectOptions(max_retry=1, retry_interval=0, timeout=5))
    assert 0.5 <= duration <= 0.6
    assert len(session.connects) == 2
    assert sockets[0].closed


# --- multiplexing: one socket per TTS instance, sessions in parallel on it -----------


async def test_replies_share_one_socket():
    tts, session, ws = _make_tts_scripts([[READY, AUDIO, EOS], [READY, AUDIO, EOS]])

    await _drain(tts, CONN_OPTS)
    await _drain_stream(tts, CONN_OPTS)

    assert len(session.connects) == 1
    setups = [m for m in ws.sent if m["type"] == "setup"]
    assert len(setups) == 2
    assert all(m["close_ws_on_eos"] is False for m in setups)
    assert len({m["client_req_id"] for m in setups}) == 2
    # every message of a session carries its id, including the end_of_stream
    assert all("client_req_id" in m for m in ws.sent)
    assert not ws.closed


async def test_parallel_replies_share_one_socket():
    """Three requests at once: three sessions on the same socket, each gets its audio."""
    tts, session, ws = _make_tts_scripts([[READY, AUDIO, EOS]] * 3)

    durations = await asyncio.gather(
        _drain(tts, CONN_OPTS), _drain_stream(tts, CONN_OPTS), _drain(tts, CONN_OPTS)
    )
    assert all(0.5 <= d <= 0.6 for d in durations)
    assert len(session.connects) == 1
    assert len({m["client_req_id"] for m in ws.sent if m["type"] == "setup"}) == 3


async def test_frames_of_an_unknown_session_are_dropped():
    tts, _, ws = _make_tts_scripts([[READY, AUDIO, EOS]])
    stale = {**AUDIO, "client_req_id": "interrupted-reply"}
    ws.queue(stale, stale, {"type": "end_of_stream", "client_req_id": "interrupted-reply"})

    duration = await _drain(tts, CONN_OPTS)
    # only this session's single chunk, not the stale ones
    assert 0.5 <= duration <= 0.6


async def test_error_frame_of_an_unknown_session_is_logged(caplog):
    earlier_error = {
        "type": "error",
        "message": "worker failed",
        "code": 1011,
        "client_req_id": "earlier",
    }
    tts, _, _ = _make_tts_scripts([[READY, earlier_error, AUDIO, EOS]])

    with caplog.at_level("WARNING", logger="livekit.plugins.gradium"):
        duration = await _drain(tts, CONN_OPTS)
    assert 0.5 <= duration <= 0.6
    assert "earlier session" in caplog.text


async def test_interrupted_reply_is_cancelled_and_the_socket_is_kept():
    """The interrupted session is cancelled server-side; its sibling and the socket
    carry on, and whatever still arrives for it is dropped without a warning."""
    tts, session, ws = _make_tts_scripts([[READY], [READY]])

    interrupted = tts.stream(conn_options=CONN_OPTS)
    interrupted.push_text("hello world ")
    sibling_task = asyncio.create_task(
        _drain_stream(tts, APIConnectOptions(max_retry=0, timeout=5))
    )
    await asyncio.sleep(0.05)  # both sessions are set up
    await interrupted.aclose()  # the agent interrupts the first reply

    first_id = ws.sent[0]["client_req_id"]
    assert ws.sent[0]["type"] == "setup"
    assert ws.sent[-1] == {"type": "cancel", "client_req_id": first_id}
    assert not ws.closed

    # a frame of the cancelled session still in flight, then the sibling's audio
    sibling_id = next(
        m["client_req_id"]
        for m in ws.sent
        if m["type"] == "setup" and m["client_req_id"] != first_id
    )
    ws.queue({**AUDIO, "client_req_id": first_id})
    ws.queue({**AUDIO, "client_req_id": sibling_id}, {**EOS, "client_req_id": sibling_id})
    duration = await sibling_task
    assert 0.5 <= duration <= 0.6
    assert len(session.connects) == 1
    assert ws._queue.empty()


async def test_interrupted_oneshot_is_cancelled():
    tts, session, ws = _make_tts_scripts([[READY], [READY, AUDIO, EOS]])
    stream = tts.synthesize("hello world", conn_options=CONN_OPTS)

    async def consume() -> None:
        async for _ in stream:
            pass

    consumer = asyncio.create_task(consume())
    await asyncio.sleep(0.05)  # setup, text and end_of_stream reach the socket
    await stream.aclose()  # the agent interrupts the one-shot reply
    await consumer

    first_id = ws.sent[0]["client_req_id"]
    assert ws.sent[-1] == {"type": "cancel", "client_req_id": first_id}

    duration = await _drain(tts, APIConnectOptions(max_retry=0, timeout=5))
    assert 0.5 <= duration <= 0.6
    assert len(session.connects) == 1


async def test_failed_session_then_server_close_reconnects():
    """A session error raises for that session; the server then closes the socket
    (once idle) and the next reply opens a new one."""
    sockets = [
        FakeWebSocket([[READY, ERROR, "close"]], close_code=1011),
        FakeWebSocket([[READY, AUDIO, EOS]]),
    ]
    session = FakeSession(*sockets)
    tts = _new_tts(session)

    with pytest.raises(APIStatusError, match="Unknown voice"):
        await _drain(tts, CONN_OPTS)
    await asyncio.sleep(0.05)  # the reader sees the close

    await _drain(tts, APIConnectOptions(max_retry=0, timeout=5))
    assert len(session.connects) == 2
    assert sockets[0].closed
    assert not sockets[1].closed


async def test_a_reply_caught_by_a_sibling_failure_is_retried():
    """The server closes the socket after one session failed. The other session on
    it did nothing wrong: it is retried on a new socket rather than handed the
    sibling's error, here a non-retryable close code."""
    sockets = [
        FakeWebSocket(
            [[READY], [READY, UNKNOWN_MODEL, "close"]],
            close_code=1003,
            close_reason="Unknown model 'nope'.",
        ),
        FakeWebSocket([[READY, AUDIO, EOS]]),
    ]
    session = FakeSession(*sockets)
    tts = _new_tts(session)

    bystander = asyncio.create_task(_drain(tts, APIConnectOptions(max_retry=1, timeout=5)))
    await asyncio.sleep(0.05)  # its session is set up and waiting on the first socket
    with pytest.raises(APIStatusError, match="Unknown model"):
        await _drain(tts, CONN_OPTS)

    assert await bystander > 0
    assert len(session.connects) == 2


async def test_a_reply_caught_by_a_sibling_failure_gets_a_connection_error():
    tts, _, ws = _make_tts_scripts([[READY], [READY, UNKNOWN_MODEL]], close_code=1003)

    bystander = asyncio.create_task(_drain(tts, CONN_OPTS))
    await asyncio.sleep(0.05)
    with pytest.raises(APIStatusError, match="Unknown model"):
        await _drain(tts, CONN_OPTS)
    ws.queue("close")

    with pytest.raises(APIConnectionError, match="after a session on it failed") as exc:
        await bystander
    assert exc.value.retryable


async def test_a_close_unrelated_to_an_earlier_session_failure_keeps_its_code():
    """A session failed but the server kept the socket; a later close with another
    code is not that failure's, and keeps its own (here non-retryable) status."""
    tts, _, ws = _make_tts_scripts([[READY, ERROR], [READY]], close_code=1003)

    with pytest.raises(APIStatusError, match="Unknown voice"):
        await _drain(tts, CONN_OPTS)
    later = asyncio.create_task(_drain(tts, CONN_OPTS))
    await asyncio.sleep(0.05)  # set up and waiting on the same socket
    ws.queue("close")

    with pytest.raises(APIStatusError) as exc:
        await later
    assert exc.value.status_code == 1003
    assert not exc.value.retryable


async def test_connection_loss_reaches_every_open_session():
    tts, _, ws = _make_tts_scripts([[READY], [READY]])

    async def one() -> None:
        async with tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5)) as stream:
            stream.push_text("hello world")
            async for _ in stream:
                pass

    tasks = [asyncio.create_task(one()), asyncio.create_task(one())]
    await asyncio.sleep(0.05)  # both sessions are set up and waiting
    ws.queue("close")

    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert all(isinstance(r, APIStatusError) for r in results), results


async def test_prewarm_opens_the_socket_before_the_first_reply():
    tts, session, _ = _make_tts_scripts([[READY, AUDIO, EOS]])

    tts.prewarm()
    await asyncio.sleep(0.05)
    assert len(session.connects) == 1

    await _drain(tts, CONN_OPTS)
    assert len(session.connects) == 1


async def test_server_close_while_idle_reconnects_silently():
    sockets = [FakeWebSocket([[READY, AUDIO, EOS]]), FakeWebSocket([[READY, AUDIO, EOS]])]
    session = FakeSession(*sockets)
    tts = _new_tts(session)

    await _drain(tts, CONN_OPTS)
    sockets[0].queue("close")  # the server drops the idle socket
    await asyncio.sleep(0.05)

    # no retry, no error: the next reply simply opens a new socket
    await _drain(tts, APIConnectOptions(max_retry=0, timeout=5))
    assert len(session.connects) == 2
    assert sockets[0].closed


async def test_reader_failure_while_idle_reconnects_silently():
    sockets = [FakeWebSocket([[READY, AUDIO, EOS]]), FakeWebSocket([[READY, AUDIO, EOS]])]
    session = FakeSession(*sockets)
    tts = _new_tts(session)

    await _drain(tts, CONN_OPTS)
    sockets[0].queue(("raise", RuntimeError("reader died")))
    await asyncio.sleep(0.05)

    await _drain(tts, APIConnectOptions(max_retry=0, timeout=5))
    assert len(session.connects) == 2


async def test_aclose_closes_the_socket():
    tts, _, ws = _make_tts_scripts([[READY, AUDIO, EOS]])
    await _drain(tts, CONN_OPTS)
    assert not ws.closed

    await tts.aclose()
    assert ws.closed


async def test_aclose_closes_a_socket_still_connecting():
    """A connect in flight when aclose() runs must not leave its socket open after it."""
    ws = FakeWebSocket([])
    release = asyncio.Event()

    class SlowSession(FakeSession):
        async def ws_connect(self, url: str, **kwargs: Any) -> FakeWebSocket:
            await release.wait()
            return await super().ws_connect(url, **kwargs)

    tts = _new_tts(SlowSession(ws))
    connecting = asyncio.create_task(tts._connection(5))
    await asyncio.sleep(0.05)  # the connect holds the lock, waiting for the handshake
    closing = asyncio.create_task(tts.aclose())
    await asyncio.sleep(0.05)
    release.set()

    await asyncio.wait_for(asyncio.gather(connecting, closing), timeout=2)
    assert ws.closed
    assert tts._conn is None


async def test_aclose_fails_an_in_flight_oneshot_instead_of_hanging():
    tts, _, _ = _make_tts_scripts([[READY]])  # the server never finishes this one
    stream = tts.synthesize("hello world", conn_options=CONN_OPTS)

    async def consume() -> list[Any]:
        return [ev async for ev in stream]

    consumer = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    await tts.aclose()
    await asyncio.wait_for(consumer, timeout=2)  # ends, with no audio


async def test_a_malformed_frame_does_not_take_the_session_down():
    tts, _, ws = _make_tts_scripts([[READY, AUDIO, EOS]])
    ws.queue("not json at all", ["not", "an", "object"])

    duration = await _drain(tts, CONN_OPTS)
    assert 0.5 <= duration <= 0.6
    assert not ws.closed


async def test_a_failed_session_is_cancelled_server_side():
    """A reply that times out waiting for ready must not leave its session running on
    the socket while the base class retries."""
    tts, _, ws = _make_tts_scripts([[], [READY, AUDIO, EOS]])

    duration = await _drain(tts, APIConnectOptions(max_retry=1, timeout=0.2))
    assert 0.5 <= duration <= 0.6
    first_id = ws.sent[0]["client_req_id"]
    assert {"type": "cancel", "client_req_id": first_id} in ws.sent
    assert not ws.closed


async def test_a_completed_session_is_not_cancelled():
    tts, _, ws = _make_tts_scripts([[READY, AUDIO, EOS]])
    await _drain_stream(tts, CONN_OPTS)
    assert all(m["type"] != "cancel" for m in ws.sent)


async def test_a_session_that_ended_with_an_error_leaves_nothing_behind():
    """An error frame ends the session; the cancel sent for it changes nothing on the
    server, and the socket carries the next reply."""
    tts, _, ws = _make_tts_scripts([[READY, ERROR], [READY, AUDIO, EOS]])

    with pytest.raises(APIStatusError, match="Unknown voice"):
        await _drain(tts, CONN_OPTS)
    assert tts._conn._sessions == {}

    await _drain(tts, CONN_OPTS)  # the socket is still usable
    assert tts._conn._sessions == {}
    assert not ws.closed


@pytest.mark.parametrize(
    "make_stream", [lambda tts: tts.synthesize("hi"), lambda tts: tts.stream()]
)
async def test_a_session_whose_setup_never_went_out_is_not_cancelled(make_stream):
    """The server answers a message for an id it has never seen with a protocol error
    that closes the socket under every session, so a reply interrupted while its setup
    is still on its way out sends no cancel."""
    tts, _, ws = _make_tts_scripts([[READY, AUDIO, EOS]], stall_send_on="setup")
    stream = make_stream(tts)
    if hasattr(stream, "push_text"):
        stream.push_text("hello world")
        stream.end_input()

    async def consume() -> None:
        async for _ in stream:
            pass

    consumer = asyncio.create_task(consume())
    await asyncio.sleep(0.05)  # the setup is stuck in send_str
    await stream.aclose()
    await asyncio.wait_for(consumer, timeout=2)

    assert ws.sent == []
    assert tts._conn._sessions == {}
    assert not ws.closed

    ws.release.set()  # the socket is unharmed: the next reply runs on it
    duration = await _drain(tts, CONN_OPTS)
    assert 0.5 <= duration <= 0.6


@pytest.mark.parametrize(
    "make_stream", [lambda tts: tts.synthesize("hi"), lambda tts: tts.stream()]
)
async def test_a_reply_interrupted_while_its_setup_drains_is_cancelled(make_stream):
    """The setup goes out shortly after the interruption (the transport drained): the
    session exists on the server, so it is cancelled there."""
    tts, _, ws = _make_tts_scripts([[READY]], stall_send_on="setup")
    stream = make_stream(tts)
    if hasattr(stream, "push_text"):
        stream.push_text("hello world")
        stream.end_input()

    async def consume() -> None:
        async for _ in stream:
            pass

    consumer = asyncio.create_task(consume())
    await asyncio.sleep(0.05)  # the setup is stuck in send_str
    closing = asyncio.create_task(stream.aclose())
    await asyncio.sleep(0.05)
    ws.release.set()
    await asyncio.wait_for(closing, timeout=2)
    await asyncio.wait_for(consumer, timeout=2)

    assert [m["type"] for m in ws.sent] == ["setup", "cancel"]
    assert ws.sent[1]["client_req_id"] == ws.sent[0]["client_req_id"]
    assert tts._conn._sessions == {}
    assert not ws.closed


async def test_server_cancelled_frame_ends_a_live_session():
    """A `cancelled` the plugin did not ask for ends the session instead of hanging it."""
    tts, _, _ = _make_tts_scripts([[READY, {"type": "cancelled"}]])

    with pytest.raises(APIStatusError, match="cancelled the session") as excinfo:
        await _drain(tts, CONN_OPTS)
    assert excinfo.value.retryable is True


async def test_close_code_survives_a_racing_aclose():
    """aiohttp marks the socket closed before the reader sees the CLOSE frame; a
    connection closed in that window still reports the server's close code."""
    sockets = [FakeWebSocket([[READY]], close_code=1003), FakeWebSocket([[READY, AUDIO, EOS]])]
    session = FakeSession(*sockets)
    tts = _new_tts(session)

    task = asyncio.create_task(_drain(tts, APIConnectOptions(max_retry=0, timeout=5)))
    await asyncio.sleep(0.05)  # the session is up and waiting for audio
    sockets[0].closed = True
    sockets[0].queue("close")
    await tts._conn.aclose()  # what a sibling's _connection() does on a closed socket

    with pytest.raises(APIStatusError) as excinfo:
        await task
    assert excinfo.value.status_code == 1003
    assert excinfo.value.retryable is False


async def test_connection_level_error_fails_every_session_and_reconnects():
    """An error frame without a client_req_id is the server rejecting the socket: every
    open session gets it and the next reply opens a new socket."""
    untagged = {"type": "error", "message": "boom", "code": 1011, "client_req_id": None}
    sockets = [
        FakeWebSocket([[READY], [READY, untagged]]),
        FakeWebSocket([[READY, AUDIO, EOS]]),
    ]
    session = FakeSession(*sockets)
    tts = _new_tts(session)

    results = await asyncio.gather(
        _drain(tts, CONN_OPTS), _drain_stream(tts, CONN_OPTS), return_exceptions=True
    )
    assert all(isinstance(r, APIStatusError) and "boom" in str(r) for r in results)
    assert len(session.connects) == 1

    await _drain(tts, CONN_OPTS)
    assert len(session.connects) == 2
