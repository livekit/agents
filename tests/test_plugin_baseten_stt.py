from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import Mock

import aiohttp
import pytest

from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    stt,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.plugins.baseten import STT

from .stt_harness.discovery import provider_by_name
from .stt_harness.drivers import make_audio_segments, open_stream, push_audio
from .stt_harness.server import STTServer
from .stt_reconnect import FakeWebSocket, ReconnectClock, wait_until

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


@pytest.mark.no_concurrent
async def test_internal_reconnect_reanchors_transcript_timing(monkeypatch):
    clock = ReconnectClock(monkeypatch)
    provider = STT(api_key="test-key", model_endpoint="wss://test.invalid/stt", http_session=clock)
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=0))
    try:
        await clock.check(stream, lambda: stream.update_options(language="fr"))
        clock.sockets[-1].respond(
            {
                "is_final": True,
                "segments": [{"text": "hello", "start_time": 0.1, "end_time": 0.4}],
            }
        )
        async with asyncio.timeout(2):
            async for event in stream:
                if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                    assert event.alternatives[0].end_time == pytest.approx(17.4)
                    break
            else:
                pytest.fail("No FINAL_TRANSCRIPT from the restarted stream")
    finally:
        await stream.aclose()
        await provider.aclose()


class _WhisperSocket(FakeWebSocket):
    """Answers end_audio the way a Baseten streaming Whisper runtime does."""

    async def ping(self) -> None:
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.PONG, b"", ""))

    async def send_str(self, data: str) -> None:
        self.sent.append(data)
        if json.loads(data).get("type") == "end_audio":
            self.respond({"type": "end_audio", "body": {"status": "acknowledged"}})
            self.respond({"type": "end_audio", "body": {"status": "finished"}})


async def _run_stream(
    sockets: list[_WhisperSocket], language: NotGivenOr[str] = NOT_GIVEN
) -> list[stt.SpeechEvent]:
    def ws_connect(*args: Any, **kwargs: Any) -> _WhisperSocket:
        sockets.append(_WhisperSocket())
        return sockets[-1]

    session = SimpleNamespace(closed=False, ws_connect=ws_connect)
    provider = STT(api_key="test-key", model_endpoint="wss://test.invalid/ws", http_session=session)
    stream = provider.stream(language=language, conn_options=APIConnectOptions(max_retry=0))
    stream.push_frame(rtc.AudioFrame.create(16000, 1, 512))
    stream.end_input()
    try:
        async with asyncio.timeout(15):
            return [ev async for ev in stream]
    finally:
        await stream.aclose()


async def test_stream_language_overrides_the_configured_language() -> None:
    sockets: list[_WhisperSocket] = []
    await _run_stream(sockets, language="de")

    metadata = json.loads(sockets[0].sent[0])
    assert metadata["whisper_params"]["audio_language"] == "de"


@pytest.mark.real_time
@pytest.mark.no_concurrent
@pytest.mark.usefixtures("job_process")
async def test_slow_flush_still_delivers_the_final_transcript(monkeypatch):
    """An acknowledged Whisper flush can take longer than the former idle poll.

    The shared STT contracts cover final audio, ignored end_audio, missing completion,
    and remote close through the same provider-owned Baseten protocol.
    """
    provider = replace(provider_by_name("baseten"), final_response_timeout=7)
    server = STTServer(provider, segments=make_audio_segments(provider))
    server.release_results.clear()
    async with open_stream(provider, monkeypatch, server=server) as (
        stream,
        collector,
        _,
        events,
        errors,
    ):
        for segment in make_audio_segments(provider):
            push_audio(stream, provider, segment)
        stream.end_input()
        await asyncio.wait_for(server.final_requested.wait(), 1)
        await asyncio.sleep(5.5)
        assert not collector.done()
        server.release_results.set()
        await asyncio.wait_for(collector, 1)
        assert (
            " ".join(
                event.alternatives[0].text
                for event in events
                if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT
            )
            == "first tail"
        )
        assert not errors
        assert bytes(server.received_audio) == server.expected_audio


# Real-time transcription API v2 (model="streaming-v2")

_SAMPLE_RATE = 16000

# reply: a partial and a final per flush. failed: transcription.failed instead.
# split: the turn is cut at the length limit, then finished by the flush.
# empty: a final with no text. at_capacity / invalid_event: an error, then a close.
# drop: go away (1001, a replica shutting down) on the flush, before its final.
# drop_once: drop the first connection that way, then reply on the next.
# drop_second_turn: the first connection answers its first flush, then drops on the next.
# partial_then_drop: the first connection sends a partial on its first flush, then drops.
# drop_on_audio: the first connection drops on its first audio, before any flush.
# A flushed turn with no audio behind it gets an empty final, as from the real server.
_V2Mode = Literal[
    "reply",
    "failed",
    "split",
    "empty",
    "at_capacity",
    "invalid_event",
    "drop",
    "drop_once",
    "drop_second_turn",
    "partial_then_drop",
    "drop_on_audio",
]

_CLOSE_CODES = {"at_capacity": 1013, "invalid_event": 1008}


def _done(turn_id: int, texts: list[str], start_s: float = 0.0, **extra: Any) -> dict[str, Any]:
    """A final whose words start 0.5 s into a turn that starts `start_s` into the socket's audio."""
    segments = [
        {"text": t, "start": start_s + 0.5 + i, "end": start_s + 1.5 + i}
        for i, t in enumerate(texts)
    ]
    return {
        "type": "transcription.done",
        "transcript": {"turn_id": turn_id, "segments": segments, "language": "en"},
        **extra,
    }


class _FakeStreamingV2Server:
    """Speaks the Baseten v2 transcription protocol: session events, base64 audio, flush, close.

    Passed to `STT` as its http session; each `ws_connect` is one connection.
    """

    def __init__(
        self,
        mode: _V2Mode = "reply",
        refusals: list[dict[str, Any]] | None = None,
        max_turn_s: float | None = None,
    ):
        self.mode = mode
        self.refusals = refusals or []
        self.max_turn_s = max_turn_s
        self.session_updates: list[dict[str, Any]] = []
        self.audio_bytes = 0
        self.audio_per_connection: list[int] = []
        self.control: list[str] = []
        self.connections = 0

    def ws_connect(self, *args: Any, **kwargs: Any) -> _V2Socket:
        self.connections += 1
        return _V2Socket(self)


class _V2Socket(FakeWebSocket):
    """One connection to `_FakeStreamingV2Server`, answering each event as the client sends it."""

    def __init__(self, server: _FakeStreamingV2Server) -> None:
        super().__init__()
        self.server = server
        self.connection = server.connections
        self.turn_id = 0
        self.turn_audio = 0
        self.position = 0  # bytes of audio this connection has been sent
        self.turn_start = 0
        self.respond(
            {
                "type": "session.created",
                "session_id": "sess_test",
                "capabilities": {"max_turn_s": server.max_turn_s},
            }
        )
        if server.mode in _CLOSE_CODES:
            self.respond({"type": "error", "code": server.mode, "message": "refused"})
            self.drop(_CLOSE_CODES[server.mode])
            return
        server.audio_per_connection.append(0)

    def drop(self, code: int) -> None:
        """Close from the server's side."""
        self.closed = True
        self.close_code = code
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, code, ""))

    async def ping(self) -> None:
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.PONG, b"", ""))

    async def send_str(self, data: str) -> None:
        if self.closed:
            # gone from the server's side; nothing sent now reaches it
            return
        self.sent.append(data)
        self._handle(json.loads(data))

    def _handle(self, event: dict[str, Any]) -> None:
        server = self.server
        mode = server.mode
        first = self.connection == 1
        kind = event["type"]
        if kind == "session.update":
            server.session_updates.append(event["session"])
            self.respond(
                {"type": "session.updated", "session_id": "sess_test", "refusals": server.refusals}
            )
            return
        if kind == "input_audio_buffer.append":
            n = len(base64.b64decode(event["audio"]))
            server.audio_bytes += n
            server.audio_per_connection[-1] += n
            self.turn_audio += n
            self.position += n
            if mode == "drop_on_audio" and first:
                self.drop(1001)
            return
        server.control.append(kind)
        if kind == "close":
            self.drop(1000)
            return
        if (
            mode == "drop"
            or (mode == "drop_once" and first)
            or (mode == "drop_second_turn" and first and self.turn_id == 1)
        ):
            self.drop(1001)
            return
        # input_audio_buffer.flush
        start_s = self.turn_start / 2 / _SAMPLE_RATE
        self.respond(
            {
                "type": "transcription.delta",
                "transcript": {
                    "turn_id": self.turn_id,
                    "segments": [{"text": "hel", "start": start_s + 0.5, "end": start_s + 1.0}],
                },
            }
        )
        if mode == "partial_then_drop" and first:
            self.drop(1001)
            return
        if mode == "failed":
            self.respond(
                {
                    "type": "transcription.failed",
                    "turn_id": self.turn_id,
                    "code": "decode_failed",
                    "message": "boom",
                }
            )
        elif mode == "empty" or not self.turn_audio:
            self.respond(_done(self.turn_id, [""], start_s))
        elif mode == "split":
            self.respond(_done(self.turn_id, ["hello"], start_s, ended_by="max_turn_length"))
            self.turn_id += 1
            self.respond(_done(self.turn_id, ["again"], start_s))
        else:
            self.respond(_done(self.turn_id, ["hello", " world"], start_s))
        self.turn_id += 1
        self.turn_audio = 0
        self.turn_start = self.position


def _v2_stt(server: _FakeStreamingV2Server, **stt_kwargs: Any) -> STT:
    return STT(
        model="streaming-v2",
        api_key="test-key",
        model_endpoint="wss://test.invalid/ws",
        http_session=server,  # type: ignore[arg-type]
        **stt_kwargs,
    )


def _silence(samples: int) -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=b"\x00\x00" * samples,
        sample_rate=_SAMPLE_RATE,
        num_channels=1,
        samples_per_channel=samples,
    )


async def _recognize(
    server: _FakeStreamingV2Server, samples: int = 512, max_retry: int = 0, **stt_kwargs: Any
) -> stt.SpeechEvent:
    return await asyncio.wait_for(
        _v2_stt(server, **stt_kwargs).recognize(
            [_silence(samples)],
            conn_options=APIConnectOptions(max_retry=max_retry, retry_interval=0.01, timeout=5),
        ),
        timeout=15,
    )


def _v2_stream(
    server: _FakeStreamingV2Server, max_retry: int = 0, **stt_kwargs: Any
) -> stt.RecognizeStream:
    return _v2_stt(server, **stt_kwargs).stream(
        conn_options=APIConnectOptions(max_retry=max_retry, retry_interval=0.01, timeout=5)
    )


async def _collect(stream: stt.RecognizeStream) -> list[stt.SpeechEvent]:
    try:
        return await asyncio.wait_for(_events(stream), timeout=15)
    finally:
        await stream.aclose()


async def _events(stream: stt.RecognizeStream) -> list[stt.SpeechEvent]:
    return [ev async for ev in stream]


async def _run_v2_stream(
    server: _FakeStreamingV2Server,
    samples: int | list[int] = 512,
    max_retry: int = 0,
    **stt_kwargs: Any,
) -> list[stt.SpeechEvent]:
    """Stream `samples` of silence, flushing between pieces when given a list."""
    stream = _v2_stream(server, max_retry, **stt_kwargs)
    pieces = samples if isinstance(samples, list) else [samples]
    for i, n in enumerate(pieces):
        if i:
            stream.flush()
        stream.push_frame(_silence(n))
    stream.end_input()
    return await _collect(stream)


@pytest.mark.parametrize("model", ["whisper", "qwen3-asr", "streaming-v2"])
async def test_websocket_uses_bearer_authentication(
    model: Literal["whisper", "qwen3-asr", "streaming-v2"],
) -> None:
    ws_connect = Mock(side_effect=aiohttp.ClientConnectionError("connection closed"))
    async with STT(
        model=model,
        api_key="test-key",
        model_endpoint="wss://test.invalid/ws",
        http_session=SimpleNamespace(closed=False, ws_connect=ws_connect),
    ) as provider:
        async with provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
            with pytest.raises(APIConnectionError):
                await anext(stream)

    ws_connect.assert_called_once()
    assert ws_connect.call_args.kwargs["headers"]["Authorization"] == "Bearer test-key"


def _types(events: list[stt.SpeechEvent]) -> list[stt.SpeechEventType]:
    return [ev.type for ev in events]


def _v2_final_texts(events: list[stt.SpeechEvent]) -> list[str]:
    """The finals that carry words; empty ones only answer a flush."""
    return [
        ev.alternatives[0].text
        for ev in events
        if ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT and ev.alternatives[0].text
    ]


async def test_default_session_update_leaves_model_defaults_to_the_deployment() -> None:
    server = _FakeStreamingV2Server()
    await _run_v2_stream(server)

    # no language and no vad: the deployment's per-model defaults apply
    assert server.session_updates == [
        {
            "input_format": {"encoding": "pcm_s16le", "sample_rate_hz": 16000, "channels": 1},
            "segmentation_mode": "server_vad",
            "partial_interval_s": 0.5,
        }
    ]


async def test_options_reach_the_session_update() -> None:
    server = _FakeStreamingV2Server()
    await _run_v2_stream(
        server,
        language="en-US",
        vad_threshold=0.6,
        vad_min_silence_duration_ms=400,
        partial_transcript_interval_s=1.0,
    )

    (update,) = server.session_updates
    assert update["language"] == "en-US"
    assert update["partial_interval_s"] == 1.0
    assert update["vad"] == {"threshold": 0.6, "silence_s": 0.4}


async def test_client_flush_sends_no_vad_and_asks_livekit_to_flush(
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = _FakeStreamingV2Server()
    await _run_v2_stream(
        server,
        segmentation_mode="client_flush",
        vad_threshold=0.6,
        enable_partial_transcripts=False,
    )

    # the server refuses vad under client_flush, where no silence ends a turn
    assert server.session_updates == [
        {
            "input_format": {"encoding": "pcm_s16le", "sample_rate_hz": 16000, "channels": 1},
            "segmentation_mode": "client_flush",
        }
    ]
    # dropped, but not quietly
    assert any(getattr(r, "option", None) == "vad_threshold" for r in caplog.records)
    assert STT(
        model="streaming-v2", api_key="k", model_id="m", segmentation_mode="client_flush"
    ).capabilities.manual_flush
    assert not STT(model="streaming-v2", api_key="k", model_id="m").capabilities.manual_flush


def test_every_backend_emits_connection_timestamps() -> None:
    # the stream places each backend's times in the session; none places its own
    assert STT(model="streaming-v2", api_key="k", model_id="m").requires_timestamp_translation
    assert STT(api_key="k", model_endpoint="wss://test.invalid/stt").requires_timestamp_translation
    assert STT(model="qwen3-asr", api_key="k", model_id="m").requires_timestamp_translation


async def test_end_input_flushes_once_then_closes_and_delivers_the_final() -> None:
    server = _FakeStreamingV2Server()
    # 1.5 chunks of 100 ms: the trailing 800 samples only go out when the input ends
    events = await _run_v2_stream(server, samples=2400)

    assert server.audio_bytes == 2400 * 2
    assert server.control == ["input_audio_buffer.flush", "close"]
    assert _types(events) == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.INTERIM_TRANSCRIPT,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]
    final = events[2].alternatives[0]
    # segments carry their own separators, so they join with ""
    assert final.text == "hello world"
    assert final.language == "en"
    # the server sends no confidence, so none is made up
    assert final.confidence == 0.0
    assert final.start_time == pytest.approx(0.5, abs=0.2)
    assert final.end_time == pytest.approx(2.5, abs=0.2)


async def test_failed_turn_closes_the_turn_and_keeps_the_session() -> None:
    server = _FakeStreamingV2Server("failed")
    events = await _run_v2_stream(server)

    assert server.control == ["input_audio_buffer.flush", "close"]
    assert _v2_final_texts(events) == []
    # an empty final, so a flush waiting on the turn is answered
    assert _types(events) == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.INTERIM_TRANSCRIPT,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]


async def test_turn_cut_at_the_length_limit_does_not_end_speech() -> None:
    server = _FakeStreamingV2Server("split")
    events = await _run_v2_stream(server)

    assert _v2_final_texts(events) == ["hello", "again"]
    assert _types(events).count(stt.SpeechEventType.START_OF_SPEECH) == 1
    assert _types(events)[-1] == stt.SpeechEventType.END_OF_SPEECH
    assert _types(events).count(stt.SpeechEventType.END_OF_SPEECH) == 1


async def test_empty_final_answers_the_flush_without_opening_a_turn() -> None:
    server = _FakeStreamingV2Server("empty")
    events = await _run_v2_stream(server, enable_partial_transcripts=False)

    # the framework waits on a final after its flush, but a turn with no words
    # must not start or end speech (under turn_detection="stt" that would
    # commit a turn for the agent to answer)
    assert _types(events) == [stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert events[0].alternatives[0].text == ""


async def test_partials_off_drops_partials_the_server_sends_anyway() -> None:
    server = _FakeStreamingV2Server()
    events = await _run_v2_stream(server, enable_partial_transcripts=False)

    # the fake sends a partial whatever was asked for
    assert "partial_interval_s" not in server.session_updates[0]
    assert _types(events) == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]


async def test_refusals_are_logged_and_the_session_goes_on(
    caplog: pytest.LogCaptureFixture,
) -> None:
    refusal = {
        "parameter": "partial_interval_s",
        "requested": 0.1,
        "granted": 0.3,
        "reason": "below the backend's floor",
    }
    server = _FakeStreamingV2Server(refusals=[refusal])
    events = await _run_v2_stream(server, partial_transcript_interval_s=0.1)

    assert _v2_final_texts(events) == ["hello world"]
    assert any(getattr(r, "option", None) == "partial_interval_s" for r in caplog.records)


async def test_at_capacity_is_retried_on_a_new_connection() -> None:
    server = _FakeStreamingV2Server("at_capacity")
    # the input stays open: a retry of a stream whose input was all read is pointless
    stream = _v2_stream(server, max_retry=1)
    stream.push_frame(_silence(512))
    with pytest.raises(APIConnectionError):
        await _collect(stream)
    assert server.connections == 2


async def test_invalid_event_is_not_retried() -> None:
    # a request the server rejects once is rejected every time
    server = _FakeStreamingV2Server("invalid_event")
    with pytest.raises(APIStatusError) as exc_info:
        await _run_v2_stream(server, max_retry=3)
    assert exc_info.value.status_code == 400
    assert server.connections == 1


@pytest.mark.no_concurrent
async def test_terminal_error_leaves_newly_queued_audio_unread(monkeypatch) -> None:
    from livekit.agents.utils.aio.websocket import WebSocketMonitor

    server = _FakeStreamingV2Server()
    stream = _v2_stream(server)

    def queue_audio() -> None:
        for _ in range(5):
            stream.push_frame(_silence(1600))

    async def receive(monitor):
        asyncio.get_running_loop().call_soon(queue_audio)
        return aiohttp.WSMessage(
            aiohttp.WSMsgType.TEXT,
            json.dumps({"type": "error", "code": "invalid_event", "message": "closing"}),
            "",
        )

    monkeypatch.setattr(WebSocketMonitor, "receive", receive)
    try:
        with pytest.raises(APIStatusError):
            await stream._task
        assert server.audio_bytes == 0
        assert stream._input_ch.qsize() == 5
    finally:
        await stream.aclose()


async def test_close_that_skips_an_owed_final_is_a_connection_error() -> None:
    # the input has ended by then, but only the server's 1000 answer to `close`
    # says every final was delivered
    server = _FakeStreamingV2Server("drop")
    with pytest.raises(APIConnectionError):
        await _run_v2_stream(server)
    assert server.connections == 1


async def test_recognize_resends_the_whole_buffer_after_a_drop() -> None:
    # the first socket takes all the audio and then drops; a stream reconnecting
    # on its own would send the second one nothing and return an empty success
    server = _FakeStreamingV2Server("drop_once")
    event = await _recognize(server, samples=2400, max_retry=1)

    assert server.connections == 2
    assert server.audio_per_connection == [2400 * 2, 2400 * 2]
    assert event.alternatives[0].text == "hello world"


async def test_recognize_reports_a_failed_turn_as_an_error() -> None:
    # not as a successful, empty transcript; and retried like any server fault
    server = _FakeStreamingV2Server("failed")
    with pytest.raises(APIStatusError) as exc_info:
        await _recognize(server)
    assert exc_info.value.status_code == 500

    server = _FakeStreamingV2Server("failed")
    with pytest.raises(APIConnectionError):
        await _recognize(server, max_retry=1)
    assert server.connections == 2


async def test_drop_after_the_last_flush_is_raised_without_a_reconnect() -> None:
    # the first socket took the whole turn and dropped before its final. The turn
    # is not sent again, so a second socket would have nothing to answer
    server = _FakeStreamingV2Server("drop_once")
    with pytest.raises(APIConnectionError):
        await _run_v2_stream(server, samples=2400, max_retry=1)

    assert server.connections == 1
    assert server.audio_per_connection == [2400 * 2]


async def _push_live(stream: stt.RecognizeStream, turns: list[int]) -> float:
    """Push one run of 100 ms frames as a room does, flushing between `turns` samples each.

    Return the run's start on the perf_counter clock. The first two frames go in together,
    so the input clock starts the run exactly 0.2 s before they are pushed. The rest
    follow a fixed schedule, so a late wakeup (with --real-time) neither moves the run
    nor adds up to an input gap.
    """
    loop = asyncio.get_running_loop()
    ends = {sum(turns[: i + 1]) // 1600 for i in range(len(turns) - 1)}
    await asyncio.sleep(0.2)
    stream.push_frame(_silence(1600))
    stream.push_frame(_silence(1600))
    started_at = time.perf_counter() - 0.2
    opened_at = loop.time()
    for i in range(2, sum(turns) // 1600):
        if i in ends:
            stream.flush()
        await asyncio.sleep(max(0.0, opened_at + (i - 1) * 0.1 - loop.time()))
        stream.push_frame(_silence(1600))
    return started_at


@pytest.mark.parametrize("pause_s", [0.0, 5.0], ids=["continuous", "input-pause"])
async def test_reconnect_starts_at_unread_audio_and_keeps_session_times(pause_s: float) -> None:
    # Agent.stt_node starts this stream 40 s into the session, and its first
    # audio comes 1 s later. The first socket finishes turn 1 (3 s) and drops on
    # turn 2's flush (1 s). Turn 2 is not sent again: the second socket starts at
    # turn 3, the first audio it reads, and counts its times from there
    server = _FakeStreamingV2Server("drop_second_turn")
    stream = _v2_stream(server, max_retry=1, segmentation_mode="client_flush")
    stream.start_time_offset = 40.0
    session_start = time.perf_counter() - 40.0
    await asyncio.sleep(1.0)
    if pause_s:
        first = await _push_live(stream, [48000])
        stream.flush()
        await asyncio.sleep(pause_s)
        turn_3 = await _push_live(stream, [16000, 16000]) + 1.0
    else:
        first = await _push_live(stream, [48000, 16000, 16000])
        turn_3 = first + 4.0
    stream.end_input()
    events = await _collect(stream)

    assert server.connections == 2
    assert server.audio_per_connection == [64000 * 2, 16000 * 2]
    finals = [
        ev.alternatives[0] for ev in events if ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    ]
    # turn 2's flush, lost with the first socket, is answered with an empty final
    assert [f.text for f in finals] == ["hello world", "", "hello world"]
    finals = [f for f in finals if f.text]
    # turn 1 starts at 41 s and turn 3 at 45 s plus the pause, give or take the
    # wakeups with real time; words start 0.5 s into each turn
    turn_starts = [first - session_start, turn_3 - session_start]
    assert turn_starts == pytest.approx([41.0, 45.0 + pause_s], abs=0.05)
    assert [f.start_time for f in finals] == [
        pytest.approx(turn_starts[0] + 0.5, abs=1e-3),
        pytest.approx(turn_starts[1] + 0.5, abs=1e-3),
    ]
    assert [f.end_time for f in finals] == [
        pytest.approx(turn_starts[0] + 2.5, abs=1e-3),
        pytest.approx(turn_starts[1] + 2.5, abs=1e-3),
    ]


async def test_drop_mid_turn_ends_the_open_turn() -> None:
    # the turn opened on the first socket is lost with it, so it is closed
    # rather than left for the next socket's first turn to end
    server = _FakeStreamingV2Server("partial_then_drop")
    stream = _v2_stream(server, max_retry=1)
    stream.push_frame(_silence(1600))
    stream.flush()
    await wait_until(lambda: server.connections == 2)
    stream.push_frame(_silence(1600))
    stream.end_input()
    events = await _collect(stream)

    assert server.audio_per_connection == [1600 * 2, 1600 * 2]
    assert _types(events) == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.INTERIM_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.INTERIM_TRANSCRIPT,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]


async def test_client_flush_drop_answers_the_flush_the_socket_took() -> None:
    # under client_flush each flush gets one final; the next socket cannot answer a
    # flush the dropped one took, so it is answered with an empty final
    server = _FakeStreamingV2Server("partial_then_drop")
    stream = _v2_stream(server, max_retry=1, segmentation_mode="client_flush")
    stream.push_frame(_silence(1600))
    stream.flush()
    await wait_until(lambda: server.connections == 2)
    stream.push_frame(_silence(1600))
    stream.end_input()
    events = await _collect(stream)

    assert [(ev.type, ev.alternatives[0].text if ev.alternatives else None) for ev in events] == [
        (stt.SpeechEventType.START_OF_SPEECH, None),
        (stt.SpeechEventType.INTERIM_TRANSCRIPT, "hel"),
        (stt.SpeechEventType.FINAL_TRANSCRIPT, ""),
        (stt.SpeechEventType.END_OF_SPEECH, None),
        (stt.SpeechEventType.START_OF_SPEECH, None),
        (stt.SpeechEventType.INTERIM_TRANSCRIPT, "hel"),
        (stt.SpeechEventType.FINAL_TRANSCRIPT, "hello world"),
        (stt.SpeechEventType.END_OF_SPEECH, None),
    ]


async def test_client_flush_drop_during_its_buffered_audio_answers_the_flush() -> None:
    # the socket takes the flush, then drops while it sends the audio the chunker held
    # for it; the flush is never sent, so it is answered with an empty final
    server = _FakeStreamingV2Server("reply")
    connect = server.ws_connect

    def ws_connect(*args: Any, **kwargs: Any) -> _V2Socket:
        ws = connect(*args, **kwargs)
        if ws.connection == 1:
            send_str = ws.send_str

            async def send_or_drop(data: str) -> None:
                if json.loads(data)["type"] == "input_audio_buffer.append":
                    ws.drop(1001)
                    raise ConnectionResetError("socket dropped")
                await send_str(data)

            ws.send_str = send_or_drop  # type: ignore[method-assign]
        return ws

    server.ws_connect = ws_connect  # type: ignore[method-assign]
    stream = _v2_stream(server, max_retry=1, segmentation_mode="client_flush")
    stream.push_frame(_silence(800))  # less than a chunk: held until the flush
    stream.flush()
    await wait_until(lambda: server.connections == 2)
    stream.push_frame(_silence(1600))
    stream.end_input()
    events = await _collect(stream)

    finals = [ev for ev in events if ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert [ev.alternatives[0].text for ev in finals] == ["", "hello world"]


async def test_partial_chunk_read_by_a_dropped_socket_is_not_sent_again() -> None:
    # 2400 samples go in: one 1600-sample chunk is sent, and the socket drops on
    # it with the other 800 still in its chunker. They were read on that socket's
    # clock, so the next socket starts at the audio pushed after the drop
    server = _FakeStreamingV2Server("drop_on_audio")
    stream = _v2_stream(server, max_retry=1)
    stream.push_frame(_silence(2400))
    await wait_until(lambda: server.connections == 2)
    stream.push_frame(_silence(800))
    stream.end_input()
    await _collect(stream)

    assert server.audio_per_connection == [1600 * 2, 800 * 2]


def test_mulaw_is_rejected() -> None:
    with pytest.raises(ValueError):
        STT(model="streaming-v2", api_key="k", model_id="m", encoding="pcm_mulaw")
