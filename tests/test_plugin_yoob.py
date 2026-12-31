"""Yoob STT, TTS and avatar plugin tests: offline, against a local fake of the API
(``WS /v1/audio/transcriptions/stream``, ``WS /v1/audio/speech/stream``, ``POST /v1/audio/transcriptions``,
``POST /api/v1/avatar/sessions``).

Async tests run by pytest-asyncio (``asyncio_mode = "auto"`` in the repo's pytest config).
"""

from __future__ import annotations

import asyncio
import json
import socket
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import numpy as np
import pytest
from aiohttp import web

from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    stt,
)

pytestmark = pytest.mark.unit

# Tests that need an answer from the local test server before a deadline run on the real clock, with
# short waits: on macOS the loopback reply can arrive a poll later, after virtual time has jumped past it.

_READY = {"type": "ready", "id": "s1", "sample_rate": 16000}


def _frame(ms: int = 100, rate: int = 16000, channels: int = 1) -> rtc.AudioFrame:
    n = rate * ms // 1000
    return rtc.AudioFrame(
        b"\x10\x00" * n * channels, sample_rate=rate, num_channels=channels, samples_per_channel=n
    )


async def _serve(routes: dict[str, Any]) -> tuple[web.AppRunner, str]:
    app = web.Application()
    for path, handler in routes.items():
        if path.endswith("/stream"):
            app.router.add_get(path, handler)
        else:
            app.router.add_post(path, handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}/v1"


async def _stt_stream(ws_handler, *, frames: list[rtc.AudioFrame], timeout: float = 5.0):
    from livekit.plugins.yoob import STT

    runner, base = await _serve({"/v1/audio/transcriptions/stream": ws_handler})
    try:
        async with aiohttp.ClientSession() as session:
            s = STT(api_key="k", base_url=base, http_session=session)
            stream = s.stream(
                conn_options=APIConnectOptions(
                    max_retry=0, timeout=timeout, final_response_timeout=timeout
                )
            )
            for f in frames:
                stream.push_frame(f)
            stream.end_input()
            try:
                return [ev async for ev in stream]
            finally:
                await stream.aclose()
    finally:
        await runner.cleanup()


def _kinds(events: list[stt.SpeechEvent]) -> list[stt.SpeechEventType]:
    return [e.type for e in events if e.type != stt.SpeechEventType.RECOGNITION_USAGE]


# --- STT stream: turns ---


async def test_a_final_after_vad_silence_closes_the_turn_it_belongs_to():
    # VAD start, VAD stop, then the final: one turn (start, final, end), not a second turn opened
    # by the final that would cancel the end of the first.
    async def ws_stt(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str(json.dumps(_READY))
        sent = False
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY and not sent:
                sent = True
                await ws.send_str(json.dumps({"type": "vad", "speech": True}))
                await ws.send_str(
                    json.dumps({"type": "partial", "text": "Hel", "start": 0.0, "end": 0.2})
                )
                await ws.send_str(json.dumps({"type": "vad", "speech": False}))
                # a late partial after VAD silence still belongs to the same turn
                await ws.send_str(
                    json.dumps({"type": "partial", "text": "Hello", "start": 0.0, "end": 0.3})
                )
                await ws.send_str(
                    json.dumps({"type": "final", "text": "Hello.", "start": 0.0, "end": 0.4})
                )
            elif msg.type == aiohttp.WSMsgType.TEXT and json.loads(msg.data)["type"] == "stop":
                await ws.send_str(json.dumps({"type": "done"}))
                await ws.close()
        return ws

    started = time.time()
    events = await _stt_stream(ws_stt, frames=[_frame() for _ in range(5)])
    assert _kinds(events) == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.INTERIM_TRANSCRIPT,
        stt.SpeechEventType.INTERIM_TRANSCRIPT,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]
    final = next(e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT)
    end = next(e for e in events if e.type == stt.SpeechEventType.END_OF_SPEECH)
    assert final.alternatives[0].text == "Hello."
    # The end carries where the speech ended (the final's end, on the wall clock), so endpointing
    # counts from there and not from when the event arrived.
    assert end.speech_end_time is not None
    assert started - 1 < end.speech_end_time < time.time() + 1


async def test_the_turn_ends_where_the_last_word_ends():
    # The final's own end includes the silence the server waits for before it closes the
    # utterance; the words say where speech stopped.
    async def ws_stt(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str(json.dumps(_READY))
        sent = False
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY and not sent:
                sent = True
                await ws.send_str(json.dumps({"type": "vad", "speech": True}))
                await ws.send_str(json.dumps({"type": "vad", "speech": False}))
                await ws.send_str(
                    json.dumps(
                        {
                            "type": "final",
                            "text": "Hello there.",
                            "start": 0.0,
                            "end": 3.0,
                            "words": [["Hello", 0.0, 0.2], ["there.", 0.2, 0.4]],
                        }
                    )
                )
            elif msg.type == aiohttp.WSMsgType.TEXT and json.loads(msg.data)["type"] == "stop":
                await ws.send_str(json.dumps({"type": "done"}))
                await ws.close()
        return ws

    started = time.time()
    events = await _stt_stream(ws_stt, frames=[_frame() for _ in range(5)])
    final = next(e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT)
    end = next(e for e in events if e.type == stt.SpeechEventType.END_OF_SPEECH)
    words = final.alternatives[0].words
    assert words is not None
    assert [str(w) for w in words] == ["Hello", "there."]
    assert [(w.start_time, w.end_time) for w in words] == [(0.0, 0.2), (0.2, 0.4)]
    assert end.speech_end_time is not None
    # 0.4 s after the input started, not the final's 3.0 s
    assert started - 1 < end.speech_end_time < started + 2.0


async def test_new_speech_before_a_final_ends_the_old_turn_first():
    async def ws_stt(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str(json.dumps(_READY))
        sent = False
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY and not sent:
                sent = True
                for speech in (True, False, True):
                    await ws.send_str(json.dumps({"type": "vad", "speech": speech}))
                await ws.send_str(
                    json.dumps({"type": "final", "text": "Again.", "start": 0.5, "end": 0.9})
                )
            elif msg.type == aiohttp.WSMsgType.TEXT and json.loads(msg.data)["type"] == "stop":
                await ws.send_str(json.dumps({"type": "done"}))
                await ws.close()
        return ws

    events = await _stt_stream(ws_stt, frames=[_frame() for _ in range(5)])
    assert _kinds(events) == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.END_OF_SPEECH,
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]


# --- STT stream: audio ---


async def test_stereo_input_is_sent_as_mono_at_its_own_length():
    seen: dict[str, Any] = {"bytes": 0, "first": None}

    async def ws_stt(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str(json.dumps(_READY))
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY:
                seen["bytes"] += len(msg.data)
                if seen["first"] is None:
                    seen["first"] = np.frombuffer(msg.data, dtype=np.int16)[:4].tolist()
            elif json.loads(msg.data)["type"] == "stop":
                await ws.send_str(json.dumps({"type": "done"}))
                await ws.close()
        return ws

    # 16 kHz stereo, left 1000 and right 3000: already at the socket's rate, so nothing resamples it
    n = 1600
    pcm = np.empty(n * 2, dtype=np.int16)
    pcm[0::2], pcm[1::2] = 1000, 3000
    stereo = rtc.AudioFrame(pcm.tobytes(), sample_rate=16000, num_channels=2, samples_per_channel=n)
    await _stt_stream(ws_stt, frames=[stereo] * 5)
    assert seen["bytes"] == 5 * n * 2  # 0.5 s of mono PCM16, not 1 s
    assert seen["first"] == [2000, 2000, 2000, 2000]


# --- STT stream: timeouts and dead sockets ---


@pytest.mark.virtual_time
async def test_no_ready_message_is_a_timeout():
    # A timeout (retryable), not a bare asyncio.TimeoutError that would stop the session's STT.
    async def ws_stt(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for _ in ws:
            pass
        return ws

    with pytest.raises(APITimeoutError):
        await asyncio.wait_for(_stt_stream(ws_stt, frames=[_frame()], timeout=0.5), 10)


async def test_a_stream_that_stalls_after_stop_times_out_for_good():
    # The audio is spent: after "stop", final_response_timeout bounds the wait instead of a hang.
    async def ws_stt(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str(json.dumps(_READY))
        async for _ in ws:
            pass
        return ws

    with pytest.raises(APITimeoutError) as exc:
        await asyncio.wait_for(_stt_stream(ws_stt, frames=[_frame()], timeout=0.5), 10)
    assert "final response" in str(exc.value)


async def test_busy_in_answer_to_stop_is_not_retried():
    # The audio is spent once input ends: a retry would reconnect with nothing to send and
    # end quietly on "done", losing the last results. The caller gets the 429 instead.
    from livekit.plugins.yoob import STT

    connections = 0

    async def ws_stt(request: web.Request) -> web.WebSocketResponse:
        nonlocal connections
        connections += 1
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str(json.dumps(_READY))
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT and json.loads(msg.data).get("type") == "stop":
                if connections == 1:
                    await ws.send_str(json.dumps({"type": "error", "code": "busy"}))
                else:
                    await ws.send_str(json.dumps({"type": "done"}))
        return ws

    runner, base = await _serve({"/v1/audio/transcriptions/stream": ws_stt})
    try:
        async with aiohttp.ClientSession() as session:
            s = STT(api_key="k", base_url=base, http_session=session)
            stream = s.stream(
                conn_options=APIConnectOptions(max_retry=2, retry_interval=0.01, timeout=5.0)
            )
            stream.push_frame(_frame())
            stream.end_input()
            try:
                with pytest.raises(APIStatusError) as exc:
                    await asyncio.wait_for(_drain(stream), 10)
            finally:
                await stream.aclose()
    finally:
        await runner.cleanup()
    assert exc.value.status_code == 429
    assert connections == 1


async def _drain(stream: stt.SpeechStream) -> None:
    async for _ in stream:
        pass


def _live_stt_stream(*, answer_pings: bool) -> tuple[AsyncMock, stt.SpeechStream]:
    """Keep input open against a fake socket, optionally answering the monitor's probes."""
    from livekit.plugins.yoob import STT

    incoming: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
    incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(_READY), ""))
    ws = AsyncMock(spec=aiohttp.ClientWebSocketResponse)
    ws.receive.side_effect = incoming.get

    if answer_pings:

        async def pong() -> None:
            incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.PONG, b"", ""))

        ws.ping.side_effect = pong

    async def connect(url: str, *, autoping: bool, **kwargs: Any) -> AsyncMock:
        assert autoping is False  # the monitor must receive control frames itself
        return ws

    session = MagicMock(spec=aiohttp.ClientSession)
    session.closed = False
    session.ws_connect = connect
    s = STT(api_key="k", http_session=session)
    stream = s.stream(conn_options=APIConnectOptions(max_retry=0, liveness_timeout=1.0))
    stream.push_frame(_frame())
    return ws, stream


@pytest.mark.virtual_time
async def test_a_half_open_socket_fails_within_the_liveness_timeout():
    ws, stream = _live_stt_stream(answer_pings=False)
    try:
        loop = asyncio.get_running_loop()
        started = loop.time()
        with pytest.raises(APIConnectionError, match="WebSocket connection lost"):

            async def drain() -> None:
                async for _ in stream:
                    pass

            await asyncio.wait_for(drain(), 5)
        assert loop.time() - started == pytest.approx(1.0)
        ws.ping.assert_awaited_once()
    finally:
        await stream.aclose()


@pytest.mark.virtual_time
async def test_a_dead_socket_during_the_last_writes_fails_without_a_retry():
    # Input has ended while a write is still blocked; the liveness check then declares the socket
    # dead. The frame being written is gone from the input, so a retry could only transcribe part
    # of the recording: the caller gets the error at once, and the stream never hangs.
    from livekit.plugins.yoob import STT

    connections = 0

    async def connect(url: str, *, autoping: bool, **kwargs: Any) -> AsyncMock:
        nonlocal connections
        connections += 1
        incoming: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
        incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(_READY), ""))
        ws = AsyncMock(spec=aiohttp.ClientWebSocketResponse)
        ws.receive.side_effect = incoming.get

        async def stalled_write(data: bytes) -> None:
            await asyncio.Event().wait()

        ws.send_bytes.side_effect = stalled_write
        return ws

    session = MagicMock(spec=aiohttp.ClientSession)
    session.closed = False
    session.ws_connect = connect
    s = STT(api_key="k", http_session=session)
    stream = s.stream(
        conn_options=APIConnectOptions(max_retry=2, retry_interval=0.01, liveness_timeout=1.0)
    )
    for _ in range(3):
        stream.push_frame(_frame())
    stream.end_input()
    try:
        with pytest.raises(APIConnectionError) as exc:
            await asyncio.wait_for(_drain(stream), 10)
    finally:
        await stream.aclose()
    assert not exc.value.retryable
    assert connections == 1


@pytest.mark.virtual_time
async def test_a_quiet_stream_that_answers_pings_stays_open():
    ws, stream = _live_stt_stream(answer_pings=True)
    events: list[stt.SpeechEvent] = []

    async def collect() -> None:
        async for ev in stream:
            events.append(ev)

    task = asyncio.create_task(collect())
    try:
        await asyncio.sleep(2.5)  # more than two liveness windows without application messages
        assert not task.done()
        assert ws.ping.await_count >= 6
        assert events == []
    finally:
        await stream.aclose()
        await asyncio.gather(task, return_exceptions=True)


# --- STT recognize ---


@pytest.mark.virtual_time
async def test_recognize_honours_the_connect_options_timeout():
    # FallbackAdapter passes its attempt timeout as conn_options.timeout and relies on it.
    from livekit.plugins.yoob import STT

    release = asyncio.Event()

    async def slow(request: web.Request) -> web.Response:
        await release.wait()
        return web.json_response({"text": "late"})

    runner, base = await _serve({"/v1/audio/transcriptions": slow})
    try:
        async with aiohttp.ClientSession() as session:
            s = STT(api_key="k", base_url=base, http_session=session)
            started = asyncio.get_running_loop().time()
            with pytest.raises(APITimeoutError):
                await s.recognize(
                    [_frame()], conn_options=APIConnectOptions(max_retry=0, timeout=0.5)
                )
            assert asyncio.get_running_loop().time() - started < 2
    finally:
        release.set()
        await runner.cleanup()


# --- TTS stream ---


async def _tts_stream(ws_handler, pushes: list[str], *, pause: float = 0.0, timeout: float = 5.0):
    from livekit.plugins.yoob import TTS

    runner, base = await _serve({"/v1/audio/speech/stream": ws_handler})
    try:
        async with aiohttp.ClientSession() as session:
            t = TTS(api_key="k", base_url=base, http_session=session)
            stream = t.stream(conn_options=APIConnectOptions(max_retry=0, timeout=timeout))

            async def feed() -> None:
                for i, text in enumerate(pushes):
                    if i and pause:
                        await asyncio.sleep(pause)
                    stream.push_text(text)
                stream.end_input()

            feeder = asyncio.create_task(feed())
            try:
                return [ev async for ev in stream]
            finally:
                await feeder
                await stream.aclose()
    finally:
        await runner.cleanup()


def _tts_server(*, stall: bool = False):
    async def ws_tts(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive()  # options
        await ws.send_str(json.dumps({"type": "ready", "request_id": "r1"}))
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT and json.loads(msg.data).get("end"):
                if stall:
                    continue  # all text received; never renders, never closes
                await ws.send_bytes(b"\x00\x01" * 4800)  # 100 ms at 48 kHz
                await ws.send_str(json.dumps({"type": "done"}))
                await ws.close()
        return ws

    return ws_tts


async def test_a_stream_asks_for_audio_as_fast_as_it_renders():
    seen: dict[str, Any] = {}

    async def ws_tts(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        seen.update(json.loads((await ws.receive()).data))
        await ws.send_str(json.dumps({"type": "ready", "request_id": "r1"}))
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT and json.loads(msg.data).get("end"):
                await ws.send_bytes(b"\x00\x01" * 4800)
                await ws.send_str(json.dumps({"type": "done"}))
                await ws.close()
        return ws

    events = await asyncio.wait_for(_tts_stream(ws_tts, ["Hello there."]), 10)
    assert events
    assert seen["lead_s"] == 0
    assert seen["response_format"] == "pcm"


@pytest.mark.virtual_time
async def test_a_render_that_stalls_after_the_last_text_times_out():
    with pytest.raises(APITimeoutError):
        await asyncio.wait_for(
            _tts_stream(_tts_server(stall=True), ["Hello there."], timeout=0.5), 10
        )


async def test_a_slow_writer_does_not_time_out_while_text_is_still_coming():
    # Gaps in the LLM's text longer than the timeout are normal before the last text is sent.
    events = await asyncio.wait_for(
        _tts_stream(_tts_server(), ["Hello ", "there."], pause=0.7, timeout=0.5), 10
    )
    assert sum(len(ev.frame.data) for ev in events) > 0


async def test_the_render_deadline_starts_when_the_last_text_is_sent():
    # The writer pauses almost the whole timeout before its last text; the render then needs less than
    # the timeout. The deadline must count from the end message, not from a read started in the pause.
    async def ws_tts(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive()  # options
        await ws.send_str(json.dumps({"type": "ready", "request_id": "r1"}))
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT and json.loads(msg.data).get("end"):
                await asyncio.sleep(0.3)
                await ws.send_bytes(b"\x00\x01" * 4800)
                await ws.send_str(json.dumps({"type": "done"}))
                await ws.close()
        return ws

    events = await asyncio.wait_for(
        _tts_stream(ws_tts, ["Hello ", "there."], pause=0.45, timeout=0.5), 10
    )
    assert sum(len(ev.frame.data) for ev in events) > 0


async def test_a_failed_send_after_end_input_is_not_retried():
    # The failed write already took its frame from the input: no retry with the rest of the recording.
    from livekit.plugins.yoob import STT

    incoming: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
    incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(_READY), ""))
    ws = AsyncMock(spec=aiohttp.ClientWebSocketResponse)
    ws.receive.side_effect = incoming.get
    ws.send_bytes.side_effect = aiohttp.ClientConnectionError("connection reset")

    connects = 0

    async def connect(url: str, *, autoping: bool, **kwargs: Any) -> AsyncMock:
        nonlocal connects
        connects += 1
        return ws

    session = MagicMock(spec=aiohttp.ClientSession)
    session.closed = False
    session.ws_connect = connect
    s = STT(api_key="k", http_session=session)
    stream = s.stream(conn_options=APIConnectOptions(max_retry=2, retry_interval=0.01))
    for _ in range(3):
        stream.push_frame(_frame())
    stream.end_input()
    try:
        with pytest.raises(APIConnectionError) as exc:
            async for _ in stream:
                pass
        assert not exc.value.retryable
        assert connects == 1
    finally:
        await stream.aclose()


@pytest.mark.virtual_time
async def test_recognize_bounds_a_trickling_answer():
    # One budget for the whole request: an answer that trickles in a byte at a time must not reset it.
    from livekit.plugins.yoob import STT

    async def trickle(request: web.Request) -> web.StreamResponse:
        await request.read()
        resp = web.StreamResponse(headers={"Content-Type": "application/json"})
        await resp.prepare(request)
        for ch in json.dumps({"text": "late"}):
            await resp.write(ch.encode())
            await asyncio.sleep(0.2)
        await resp.write_eof()
        return resp

    runner, base = await _serve({"/v1/audio/transcriptions": trickle})
    try:
        async with aiohttp.ClientSession() as session:
            s = STT(api_key="k", base_url=base, http_session=session)
            started = asyncio.get_running_loop().time()
            with pytest.raises(APITimeoutError):
                await s.recognize(
                    [_frame()], conn_options=APIConnectOptions(max_retry=0, timeout=0.5)
                )
            assert asyncio.get_running_loop().time() - started < 2
    finally:
        await runner.cleanup()


# --- STT: model and language ---


async def test_a_stream_uses_the_configured_model_and_language():
    from livekit.plugins.yoob import STT

    seen: dict[str, Any] = {}

    async def ws_stt(request: web.Request) -> web.WebSocketResponse:
        seen["query"] = dict(request.query)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str(json.dumps(_READY))
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT and json.loads(msg.data)["type"] == "stop":
                await ws.send_str(
                    json.dumps({"type": "final", "text": "Guten Tag.", "start": 0.0, "end": 0.4})
                )
                await ws.send_str(json.dumps({"type": "done"}))
                await ws.close()
        return ws

    runner, base = await _serve({"/v1/audio/transcriptions/stream": ws_stt})
    try:
        async with aiohttp.ClientSession() as session:
            s = STT(api_key="k", base_url=base, http_session=session, model="yoob-asr-pro-v1")
            stream = s.stream(language="de", conn_options=APIConnectOptions(max_retry=0))
            stream.push_frame(_frame())
            stream.end_input()
            events = [ev async for ev in stream]
            await stream.aclose()
    finally:
        await runner.cleanup()
    assert seen["query"] == {"model": "yoob-asr-pro-v1", "language": "de"}
    final = next(e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT)
    assert final.alternatives[0].language == "de"


async def test_recognize_sends_the_language_and_reports_the_detected_one():
    from livekit.plugins.yoob import STT

    seen: dict[str, Any] = {}

    async def transcribe(request: web.Request) -> web.Response:
        seen["query"] = dict(request.query)
        await request.read()
        return web.json_response({"text": "Hola.", "language": "spanish", "segments": []})

    runner, base = await _serve({"/v1/audio/transcriptions": transcribe})
    try:
        async with aiohttp.ClientSession() as session:
            s = STT(api_key="k", base_url=base, http_session=session, model="yoob-asr-pro-v1")
            ev = await s.recognize([_frame()], language="es")
    finally:
        await runner.cleanup()
    assert seen["query"]["model"] == "yoob-asr-pro-v1" and seen["query"]["language"] == "es"
    # the plugin doesn't use emotion, so it isn't asked for (and isn't billed)
    assert seen["query"]["emotion"] == "0"
    assert ev.alternatives[0].language == "es"
    # Yoob returns no confidence, so the SpeechData default stays
    assert (
        ev.alternatives[0].confidence
        == stt.SpeechData(language=ev.alternatives[0].language, text="").confidence
    )


async def test_languages_are_normalized_before_they_are_sent():
    from livekit.plugins.yoob import STT

    queries: list[dict[str, str]] = []

    async def ws_stt(request: web.Request) -> web.WebSocketResponse:
        queries.append(dict(request.query))
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str(json.dumps(_READY))
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT and json.loads(msg.data)["type"] == "stop":
                await ws.send_str(json.dumps({"type": "done"}))
                await ws.close()
        return ws

    async def transcribe(request: web.Request) -> web.Response:
        queries.append(dict(request.query))
        await request.read()
        return web.json_response({"text": "Hallo.", "language": "german", "segments": []})

    runner, base = await _serve(
        {"/v1/audio/transcriptions/stream": ws_stt, "/v1/audio/transcriptions": transcribe}
    )
    try:
        async with aiohttp.ClientSession() as session:
            s = STT(api_key="k", base_url=base, http_session=session, language="de_de")
            for lang in (None, "German"):
                stream = s.stream(
                    conn_options=APIConnectOptions(max_retry=0),
                    **({"language": lang} if lang else {}),
                )
                stream.push_frame(_frame())
                stream.end_input()
                _ = [ev async for ev in stream]
                await stream.aclose()
            ev = await s.recognize([_frame()], language="Spanish")
    finally:
        await runner.cleanup()
    assert [q.get("language") for q in queries] == ["de-DE", "de", "es"]
    assert ev.alternatives[0].language == "de"


def _socket(*, fail_writes: bool, final: str = "") -> AsyncMock:
    """A fake transcription socket: ready, then either failing writes or a final and done on stop."""
    incoming: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
    incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(_READY), ""))
    ws = AsyncMock(spec=aiohttp.ClientWebSocketResponse)
    ws.receive.side_effect = incoming.get
    if fail_writes:
        ws.send_bytes.side_effect = aiohttp.ClientConnectionError("connection reset")

    async def send_str(data: str) -> None:
        if json.loads(data).get("type") == "stop":
            for msg in (
                {"type": "final", "text": final, "start": 0.0, "end": 0.2},
                {"type": "done"},
            ):
                incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(msg), ""))

    ws.send_str.side_effect = send_str
    return ws


async def test_a_retry_never_passes_off_part_of_a_recording_as_all_of_it():
    # The first connection fails on its first write after input has ended; the second one would
    # answer for the remaining 200 ms and finish cleanly. The caller must get the error, never a
    # quiet success with the first frame missing.
    from livekit.plugins.yoob import STT

    sockets = [_socket(fail_writes=True), _socket(fail_writes=False, final="the rest")]
    connects = 0

    async def connect(url: str, *, autoping: bool, **kwargs: Any) -> AsyncMock:
        nonlocal connects
        connects += 1
        return sockets[connects - 1]

    session = MagicMock(spec=aiohttp.ClientSession)
    session.closed = False
    session.ws_connect = connect
    s = STT(api_key="k", http_session=session)
    stream = s.stream(conn_options=APIConnectOptions(max_retry=2, retry_interval=0.01))
    for _ in range(3):
        stream.push_frame(_frame())
    stream.end_input()
    events: list[stt.SpeechEvent] = []
    try:
        with pytest.raises(APIConnectionError) as exc:
            async for ev in stream:
                events.append(ev)
    finally:
        await stream.aclose()
    assert not exc.value.retryable
    assert connects == 1
    assert stt.SpeechEventType.FINAL_TRANSCRIPT not in _kinds(events)


async def test_a_connection_that_fails_before_reading_audio_is_retried():
    # Nothing was read from the input yet, so the retry sends the whole recording.
    connections = 0

    async def ws_stt(request: web.Request) -> web.WebSocketResponse:
        nonlocal connections
        connections += 1
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        if connections == 1:
            await ws.close()  # closed before "ready"
            return ws
        await ws.send_str(json.dumps(_READY))
        received = 0
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY:
                received += len(msg.data)
            elif msg.type == aiohttp.WSMsgType.TEXT and json.loads(msg.data).get("type") == "stop":
                text = f"{received} bytes"
                await ws.send_str(
                    json.dumps({"type": "final", "text": text, "start": 0.0, "end": 0.3})
                )
                await ws.send_str(json.dumps({"type": "done"}))
        return ws

    from livekit.plugins.yoob import STT

    runner, base = await _serve({"/v1/audio/transcriptions/stream": ws_stt})
    try:
        async with aiohttp.ClientSession() as session:
            s = STT(api_key="k", base_url=base, http_session=session)
            stream = s.stream(
                conn_options=APIConnectOptions(max_retry=2, retry_interval=0.01, timeout=5.0)
            )
            for _ in range(3):
                stream.push_frame(_frame())
            stream.end_input()
            try:
                events = [ev async for ev in stream]
            finally:
                await stream.aclose()
    finally:
        await runner.cleanup()
    assert connections == 2
    finals = [e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert [f.alternatives[0].text for f in finals] == ["9600 bytes"]  # all three 100 ms frames


# --- AvatarSession: the agent's half of a character rendered on the user's device ---

_FAST = APIConnectOptions(max_retry=2, retry_interval=0.01, timeout=2.0)
_SESSION = {"session_token": "st", "download_token": "dt", "heartbeat_seconds": 15}


class _FakeAvatarApi:
    def __init__(self, statuses: list[int] | None = None, body: str | None = None) -> None:
        self.statuses = statuses or []
        self.body = body
        self.requests: list[dict[str, Any]] = []
        self.headers: list[str] = []

    async def create(self, request: web.Request) -> web.Response:
        self.headers.append(request.headers.get("Authorization", ""))
        self.requests.append(await request.json())
        status = self.statuses.pop(0) if self.statuses else 200
        if status >= 400:
            return web.json_response(
                {"error": "no credit", "code": "payment_required"}, status=status
            )
        return web.Response(
            text=self.body or json.dumps(_SESSION), status=status, content_type="application/json"
        )


async def _serve_avatar_api(fake: _FakeAvatarApi) -> tuple[web.AppRunner, str]:
    app = web.Application()
    app.router.add_post("/api/v1/avatar/sessions", fake.create)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}"


def _participant(kind: int) -> MagicMock:
    participant = MagicMock()
    participant.kind = kind
    return participant


def _room() -> MagicMock:
    room = MagicMock()
    room.isconnected.return_value = True
    room.local_participant.set_attributes = AsyncMock()
    room.remote_participants = {
        "user-1": _participant(rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD),
        "other-agent": _participant(rtc.ParticipantKind.PARTICIPANT_KIND_AGENT),
    }
    return room


def _call(caller: str) -> rtc.RpcInvocationData:
    return rtc.RpcInvocationData(
        request_id="r1",
        caller_identity=caller,
        payload="",
        response_timeout=10.0,
        method="yoob.avatar.session",
    )


@pytest.fixture(autouse=True)
def no_job(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("livekit.plugins.yoob.avatar.get_job_context", lambda *a, **k: None)


async def _avatar(base: str, **kwargs: Any):
    from livekit.plugins.yoob import AvatarSession

    avatar = AvatarSession(api_key="yoob_test_k", api_url=base, conn_options=_FAST, **kwargs)
    avatar._http_session = aiohttp.ClientSession()
    return avatar


async def test_start_announces_the_character_and_answers_the_users_device() -> None:
    fake = _FakeAvatarApi()
    runner, base = await _serve_avatar_api(fake)
    try:
        avatar = await _avatar(base, character="luna-realistic", version="2026.11.15.1")
        room, agent_session = _room(), MagicMock()
        await avatar.start(agent_session, room)

        room.local_participant.set_attributes.assert_awaited_once_with(
            {"yoob.avatar.character": "luna-realistic", "yoob.avatar.version": "2026.11.15.1"}
        )
        (method, handler), _ = room.local_participant.register_rpc_method.call_args
        assert method == "yoob.avatar.session"
        # the agent's own audio is left alone: the device plays it through the character
        agent_session.output.replace_audio_tail.assert_not_called()

        answer = await handler(_call("user-1"))
        assert json.loads(answer) == _SESSION
        assert fake.headers == ["Bearer yoob_test_k"]
        assert fake.requests == [{"characters": ["luna-realistic"]}]
        await avatar.wait_for_join(timeout=0.1)

        await avatar.aclose()
        room.local_participant.unregister_rpc_method.assert_called_once_with("yoob.avatar.session")
        await avatar._http_session.close()
    finally:
        await runner.cleanup()


async def test_only_people_in_the_call_get_sessions() -> None:
    fake = _FakeAvatarApi()
    runner, base = await _serve_avatar_api(fake)
    try:
        avatar = await _avatar(base)
        room = _room()
        await avatar.start(MagicMock(), room)
        for caller in ("other-agent", "not-in-room"):
            with pytest.raises(rtc.RpcError):
                await avatar._on_session_request(_call(caller))
        assert fake.requests == []
        await avatar._http_session.close()
    finally:
        await runner.cleanup()


async def test_sessions_per_minute_are_capped() -> None:
    fake = _FakeAvatarApi()
    runner, base = await _serve_avatar_api(fake)
    try:
        avatar = await _avatar(base, max_sessions_per_minute=2)
        await avatar.start(MagicMock(), _room())
        await avatar._on_session_request(_call("user-1"))
        await avatar._on_session_request(_call("user-1"))
        with pytest.raises(rtc.RpcError) as raised:
            await avatar._on_session_request(_call("user-1"))
        assert "too many" in raised.value.message
        assert len(fake.requests) == 2
        await avatar._http_session.close()
    finally:
        await runner.cleanup()


async def test_refusal_reaches_the_device_and_is_not_retried() -> None:
    fake = _FakeAvatarApi(statuses=[402])
    runner, base = await _serve_avatar_api(fake)
    try:
        avatar = await _avatar(base)
        await avatar.start(MagicMock(), _room())
        with pytest.raises(rtc.RpcError) as raised:
            await avatar._on_session_request(_call("user-1"))
        assert "payment_required" in (raised.value.data or "")
        assert "yoob_test_k" not in (raised.value.data or "") + raised.value.message
        assert len(fake.requests) == 1
        with pytest.raises(TimeoutError):
            await avatar.wait_for_join(timeout=0.05)
        await avatar._http_session.close()
    finally:
        await runner.cleanup()


async def test_server_errors_are_retried() -> None:
    fake = _FakeAvatarApi(statuses=[503, 503])
    runner, base = await _serve_avatar_api(fake)
    try:
        avatar = await _avatar(base)
        await avatar.start(MagicMock(), _room())
        assert json.loads(await avatar._on_session_request(_call("user-1"))) == _SESSION
        assert len(fake.requests) == 3
        await avatar._http_session.close()
    finally:
        await runner.cleanup()


async def test_slow_api_gives_up_before_the_devices_rpc_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The device's RPC call times out after 15 s by default; a 10 s attempt timeout with retries
    # must not outlast it, so the attempts share one budget (shortened here).
    monkeypatch.setattr("livekit.plugins.yoob.avatar._SESSION_BUDGET", 1.0)
    requests = 0
    release = asyncio.Event()

    async def slow(request: web.Request) -> web.Response:
        nonlocal requests
        requests += 1
        await release.wait()
        return web.json_response(_SESSION)

    app = web.Application()
    app.router.add_post("/api/v1/avatar/sessions", slow)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    base = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"  # type: ignore[union-attr]
    try:
        avatar = await _avatar(base)
        avatar._conn_options = APIConnectOptions(max_retry=3, retry_interval=0.01, timeout=10.0)
        await avatar.start(MagicMock(), _room())
        started = asyncio.get_running_loop().time()
        with pytest.raises(rtc.RpcError):
            await avatar._on_session_request(_call("user-1"))
        assert asyncio.get_running_loop().time() - started < 2.0
        assert requests == 1
        await avatar._http_session.close()
    finally:
        release.set()
        await runner.cleanup()


async def test_server_errors_stop_retrying_when_the_budget_runs_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("livekit.plugins.yoob.avatar._SESSION_BUDGET", 1.5)
    fake = _FakeAvatarApi(statuses=[503] * 10)
    runner, base = await _serve_avatar_api(fake)
    try:
        avatar = await _avatar(base)
        avatar._conn_options = APIConnectOptions(max_retry=10, retry_interval=0.4, timeout=10.0)
        await avatar.start(MagicMock(), _room())
        started = asyncio.get_running_loop().time()
        with pytest.raises(rtc.RpcError):
            await avatar._on_session_request(_call("user-1"))
        assert asyncio.get_running_loop().time() - started < 1.5
        assert len(fake.requests) == 2
        await avatar._http_session.close()
    finally:
        await runner.cleanup()


async def test_invalid_session_is_not_retried() -> None:
    fake = _FakeAvatarApi(body="not json")
    runner, base = await _serve_avatar_api(fake)
    try:
        avatar = await _avatar(base)
        await avatar.start(MagicMock(), _room())
        with pytest.raises(rtc.RpcError):
            await avatar._on_session_request(_call("user-1"))
        assert len(fake.requests) == 1
        await avatar._http_session.close()
    finally:
        await runner.cleanup()


@pytest.mark.virtual_time
async def test_unreachable_api_is_an_rpc_error() -> None:
    with socket.socket() as probe:  # a port that was just freed refuses connections at once
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    avatar = await _avatar(f"http://127.0.0.1:{port}")
    avatar._conn_options = APIConnectOptions(max_retry=2, retry_interval=0.01, timeout=0.5)
    await avatar.start(MagicMock(), _room())
    started = asyncio.get_running_loop().time()
    with pytest.raises(rtc.RpcError):
        await avatar._on_session_request(_call("user-1"))
    assert asyncio.get_running_loop().time() - started < 2.0
    await avatar._http_session.close()


async def test_setup_errors_fail_early(monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.plugins.yoob import AvatarSession, YoobAvatarException

    monkeypatch.delenv("YOOB_API_KEY", raising=False)
    with pytest.raises(YoobAvatarException):
        AvatarSession()
    with pytest.raises(YoobAvatarException):
        AvatarSession(api_key="k", character="../astrid")


async def test_start_before_the_room_connects_announces_on_connect() -> None:
    # like the base AvatarSession: avatar.start() may come before ctx.connect()
    from livekit.plugins.yoob import AvatarSession

    room = _room()
    room.isconnected.return_value = False
    avatar = AvatarSession(api_key="k")
    await avatar.start(MagicMock(), room)
    room.local_participant.register_rpc_method.assert_not_called()
    room.local_participant.set_attributes.assert_not_awaited()
    event, on_change = room.on.call_args.args
    assert event == "connection_state_changed"

    room.isconnected.return_value = True
    on_change(rtc.ConnectionState.CONN_CONNECTED)
    await avatar._announce_task
    room.local_participant.register_rpc_method.assert_called_once_with(
        "yoob.avatar.session", avatar._on_session_request
    )
    room.local_participant.set_attributes.assert_awaited_once()

    await avatar.aclose()
    room.off.assert_called_once_with("connection_state_changed", on_change)
    room.local_participant.unregister_rpc_method.assert_called_once_with("yoob.avatar.session")


async def test_closing_before_the_room_connects_leaves_the_room_alone() -> None:
    from livekit.plugins.yoob import AvatarSession

    room = _room()
    room.isconnected.return_value = False
    avatar = AvatarSession(api_key="k")
    await avatar.start(MagicMock(), room)
    await avatar.aclose()
    room.off.assert_called_once()
    room.local_participant.unregister_rpc_method.assert_not_called()
    room.local_participant.set_attributes.assert_not_awaited()
