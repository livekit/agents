from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import (
    NOT_GIVEN,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    stt,
)
from livekit.plugins.rtzr import stt as rtzr_stt
from livekit.plugins.rtzr.rtzrapi import RTZROpenAPIClient, RTZRStatusError

from .fake_stt import attach_provider_audio_channels
from .stt_reconnect import FakeWebSocket, ReconnectClock, wait_until

pytestmark = pytest.mark.unit


@pytest.fixture
def bare_stream() -> rtzr_stt.SpeechStream:
    stream = object.__new__(rtzr_stt.SpeechStream)
    attach_provider_audio_channels(stream, start_time_offset=7.0)
    stream._opts = SimpleNamespace(language=LanguageCode("ko"))
    return stream


@pytest.fixture
def clock(monkeypatch) -> ReconnectClock:
    clock = ReconnectClock(monkeypatch)
    client = SimpleNamespace(
        build_config=lambda **kwargs: {},
        connect_websocket=lambda config, **kwargs: clock.ws_connect(),
        close=AsyncMock(),
    )
    monkeypatch.setattr(rtzr_stt, "RTZROpenAPIClient", lambda **kwargs: client)
    return clock


@pytest.mark.parametrize("duration", [300, 0, None])
def test_endpoint_does_not_use_audio_duration_without_word_timing(bare_stream, duration):
    stream = bare_stream
    message = {"start_at": 100, "final": True, "alternatives": [{"text": "안녕"}]}
    if duration is not None:
        message["duration"] = duration
    events, speaking = stream._process_transcript_event(message, False)
    endpoint = events[-1]
    assert endpoint.type == stt.SpeechEventType.END_OF_SPEECH
    assert not speaking
    assert endpoint.alternatives == []


def test_endpoint_uses_word_timing_relative_to_the_stream(bare_stream):
    stream = bare_stream
    # a second utterance as RTZR returned it: word times count from the stream start
    message = {
        "start_at": 6_625,
        "duration": 3_730,
        "final": True,
        "alternatives": [
            {
                "text": "내일 예약해주세요",
                "words": [
                    {"text": "내일", "start_at": 7_025, "duration": 180},
                    {"text": "예약해주세요", "start_at": 8_565, "duration": 920},
                ],
            }
        ],
    }
    events, _ = stream._process_transcript_event(message, False)
    for event in events:
        stream._event_ch.send_nowait(event)
    transcript, endpoint = stream._event_ch.events[-2:]
    words = transcript.alternatives[0].words
    assert words[0].start_time == pytest.approx(7.0 + 7.025)
    assert words[-1].end_time == pytest.approx(7.0 + 9.485)
    assert transcript.alternatives[0].end_time == pytest.approx(7.0 + 10.355)
    assert endpoint.alternatives[0].end_time == pytest.approx(7.0 + 9.485)


@pytest.mark.no_concurrent
async def test_idle_reconnect_reanchors_after_old_final(clock):
    provider = rtzr_stt.STT(sample_rate=16000)
    stream = provider.stream()
    stream.start_time_offset = 7.0
    stream._idle_timeout = 0.02
    try:
        await clock.push(stream, captured_at=1000.0)
        await wait_until(lambda: len(clock.sockets) == 1)
        first = clock.sockets[0]
        await wait_until(lambda: "EOS" in first.sent)
        clock.now = 1010.04
        stream.push_frame(rtc.AudioFrame.create(16000, 1, 640))
        await asyncio.sleep(0)
        assert stream.start_time_offset == pytest.approx(7.0)
        assert stream._input_ch.qsize() == 1
        first.respond(
            {
                "start_at": 0,
                "duration": 900,
                "final": True,
                "alternatives": [
                    {"text": "one", "words": [{"text": "one", "start_at": 0, "duration": 900}]}
                ],
            }
        )
        first.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, ""))
        async with asyncio.timeout(2):
            async for event in stream:
                if event.type == stt.SpeechEventType.END_OF_SPEECH:
                    assert event.alternatives[0].end_time == pytest.approx(7.9)
                    break
        await wait_until(stream._input_ch.empty)
        clock.now = 1010.1
        stream.push_frame(rtc.AudioFrame.create(16000, 1, 960))
        stream.flush()
        await wait_until(lambda: len(clock.sockets) == 2)
        assert stream.start_time_offset == pytest.approx(17.0)
        second = clock.sockets[1]
        await wait_until(lambda: '{"type":"Finalize"}' in second.sent)
        assert sum(len(x) for x in second.sent if isinstance(x, bytes)) == 3200
        second.respond(
            {
                "start_at": 0,
                "duration": 100,
                "final": True,
                "alternatives": [
                    {"text": "two", "words": [{"text": "two", "start_at": 0, "duration": 100}]}
                ],
            }
        )
        async with asyncio.timeout(2):
            async for event in stream:
                if event.type == stt.SpeechEventType.END_OF_SPEECH:
                    assert event.alternatives[0].end_time == pytest.approx(17.1)
                    break
    finally:
        for ws in clock.sockets:
            await ws.close()
        await stream.aclose()
        await provider.aclose()


@pytest.mark.no_concurrent
async def test_end_input_sends_buffered_tail(clock):
    provider = rtzr_stt.STT(sample_rate=16000)
    stream = provider.stream()
    stream.start_time_offset = 7.0
    try:
        clock.now = 1000.04
        stream.push_frame(rtc.AudioFrame.create(16000, 1, 640))
        stream.end_input()
        await wait_until(lambda: clock.sockets and "EOS" in clock.sockets[0].sent)
        assert stream.start_time_offset == pytest.approx(7.0)
        assert sum(len(x) for x in clock.sockets[0].sent if isinstance(x, bytes)) == 1280
        await clock.sockets[0].close()
        await stream._task
    finally:
        await stream.aclose()
        await provider.aclose()


@pytest.fixture
async def gateway(monkeypatch):
    pongs = asyncio.Queue()

    async def handler(request):
        ws = web.WebSocketResponse(autoping=False)
        await ws.prepare(request)
        await ws.ping(b"probe")
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.PONG:
                pongs.put_nowait(msg.data)
                await ws.send_json({})
                break
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/v1/transcribe:streaming", handler)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        client = RTZROpenAPIClient(client_id="test", client_secret="test", http_session=session)
        client._ws_base = str(server.make_url("")).rstrip("/").replace("http://", "ws://")
        monkeypatch.setattr(client, "get_token", AsyncMock(return_value="test-token"))
        yield client, pongs


async def test_standalone_client_answers_server_ping(gateway):
    client, pongs = gateway
    ws = await client.connect_websocket({})
    try:
        msg = await asyncio.wait_for(ws.receive(), 1)
        assert msg.type == aiohttp.WSMsgType.TEXT
        assert pongs.get_nowait() == b"probe"
    finally:
        await ws.close()


async def test_stt_monitor_answers_server_ping(gateway, monkeypatch):
    client, pongs = gateway
    connect = AsyncMock(wraps=client.connect_websocket)
    monkeypatch.setattr(client, "connect_websocket", connect)
    monkeypatch.setattr(rtzr_stt, "RTZROpenAPIClient", lambda **kwargs: client)
    provider = rtzr_stt.STT()
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=0))
    ws = None
    try:
        ws = await stream._connect_ws()
        await asyncio.wait_for(stream._recv_loop(ws), 1)
        assert pongs.get_nowait() == b"probe"
        assert connect.call_args.kwargs["autoping"] is False
    finally:
        if ws is not None:
            await ws.close()
        await stream.aclose()
        await provider.aclose()


def _frame(value: int, *, samples: int = 160, sample_rate: int = 8000) -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=bytes([value, value]) * samples,
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=samples,
    )


async def test_expiring_token_refresh_is_shared_by_concurrent_callers(monkeypatch) -> None:
    client = RTZROpenAPIClient(client_id="client-id", client_secret="client-secret")
    monkeypatch.setattr("livekit.plugins.rtzr.rtzrapi.time.time", lambda: 10000)
    client._token = {"access_token": "old", "expire_at": 11000}
    refresh_count = 0

    async def refresh_token() -> None:
        nonlocal refresh_count
        refresh_count += 1
        await asyncio.sleep(0)
        client._token = {"access_token": "token", "expire_at": 10**12}

    client._refresh_token = refresh_token  # type: ignore[method-assign]

    assert await asyncio.gather(client.get_token(), client.get_token()) == ["token", "token"]
    assert refresh_count == 1


@asynccontextmanager
async def _stream(monkeypatch, *, max_retry=0, language="ko", final_response_timeout=10.0):
    monkeypatch.setenv("RTZR_CLIENT_ID", "client-id")
    monkeypatch.setenv("RTZR_CLIENT_SECRET", "client-secret")
    plugin = rtzr_stt.STT(model="whisper")
    stream = plugin.stream(
        language=language,
        conn_options=APIConnectOptions(
            max_retry=max_retry,
            retry_interval=0.0,
            final_response_timeout=final_response_timeout,
        ),
    )
    sockets = []

    async def connect():
        ws = FakeWebSocket()
        sockets.append(ws)
        return ws

    monkeypatch.setattr(stream, "_connect_ws", connect)
    try:
        yield plugin, stream, sockets
    finally:
        await stream.aclose()
        await plugin.aclose()


async def test_flush_reuses_connection_and_reports_sent_audio(monkeypatch):
    async with _stream(monkeypatch, language="en") as (plugin, stream, sockets):
        assert plugin.capabilities.manual_flush
        stream.flush()
        first, second = _frame(1, samples=161), _frame(2, samples=1)
        stream.push_frame(first)
        stream.flush()
        await wait_until(lambda: sockets and '{"type":"Finalize"}' in sockets[0].sent)
        ws = sockets[0]
        ws.respond({"final": True, "alternatives": [{"text": "one"}]})
        stream.flush()
        stream.push_frame(second)
        stream.end_input()
        await wait_until(lambda: "EOS" in ws.sent)
        ws.respond({"final": True, "alternatives": [{"text": "two"}]})
        await ws.close()
        events = [event async for event in stream]
        assert len(sockets) == 1
        boundary = ws.sent.index('{"type":"Finalize"}')
        assert b"".join(ws.sent[:boundary]) == first.data.tobytes()
        assert ws.sent[boundary:] == [
            '{"type":"Finalize"}',
            second.data.tobytes(),
            '{"type":"Finalize"}',
            "EOS",
        ]
        assert [
            (ev.alternatives[0].text, ev.alternatives[0].language)
            for ev in events
            if ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT and ev.alternatives[0].text
        ] == [("one", "en"), ("two", "en")]
        assert [ev.recognition_usage.audio_duration for ev in events if ev.recognition_usage] == (
            pytest.approx([first.duration, second.duration])
        )


@pytest.mark.virtual_time
@pytest.mark.parametrize("server_endpointed", [True, False], ids=["epd", "finalize-in-flight"])
async def test_retry_only_sends_new_audio(monkeypatch, server_endpointed):
    async with _stream(monkeypatch, max_retry=1) as (_, stream, sockets):
        first, second = _frame(1, samples=161), _frame(2)
        stream.push_frame(first)
        await wait_until(lambda: sockets and sockets[0].sent)
        if server_endpointed:
            sockets[0].respond({"final": True, "alternatives": [{"text": "one"}]})
        else:
            stream.flush()
            await wait_until(lambda: '{"type":"Finalize"}' in sockets[0].sent)
        sockets[0].incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, ""))
        await wait_until(lambda: sockets[0].closed)
        stream.push_frame(second)
        stream.end_input()
        await wait_until(lambda: len(sockets) == 2 and "EOS" in sockets[1].sent)
        assert sockets[1].sent == [second.data.tobytes(), '{"type":"Finalize"}', "EOS"]
        sockets[1].respond({"final": True, "alternatives": [{"text": "two"}]})
        await sockets[1].close()
        finals = [
            ev.alternatives[0].text
            async for ev in stream
            if ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT and ev.alternatives[0].text
        ]
        assert finals == (["one", "two"] if server_endpointed else ["two"])


@pytest.mark.virtual_time
@pytest.mark.parametrize("after_final", ["nothing", "speech", "window_passed"])
async def test_flush_right_after_final_is_acknowledged(monkeypatch, after_final):
    async with _stream(monkeypatch) as (_, stream, sockets):
        stream.push_frame(_frame(1))
        await wait_until(lambda: sockets and sockets[0].sent)
        sockets[0].respond({"final": True, "alternatives": [{"text": "one"}]})
        await wait_until(lambda: stream._final_at is not None)
        if after_final == "speech":
            sockets[0].respond({"final": False, "alternatives": [{"text": "tw"}]})
            await wait_until(lambda: stream._final_at is None)
        elif after_final == "window_passed":
            await asyncio.sleep(rtzr_stt._RECENT_FINAL_WINDOW + 0.1)
        stream.flush()
        stream.end_input()
        await wait_until(lambda: "EOS" in sockets[0].sent)
        await sockets[0].close()
        finals = [
            ev.alternatives[0].text
            async for ev in stream
            if ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT
        ]
        # one acknowledgement per final: the flush from end_input() is not answered again
        assert finals == (["one", ""] if after_final == "nothing" else ["one"])


@pytest.mark.parametrize(
    ("model", "language", "stream_language", "kept"),
    [
        ("sommers_ko", "en", NOT_GIVEN, True),
        ("sommers_ja", "ja", NOT_GIVEN, False),
        ("whisper", "Korean", NOT_GIVEN, True),
        ("whisper", "ko-KR", NOT_GIVEN, True),
        ("whisper", "en", NOT_GIVEN, False),
        ("whisper", "en", "ko", True),
        ("whisper", "ko", "en", False),
    ],
)
async def test_keywords_are_sent_only_for_korean(
    monkeypatch, model, language, stream_language, kept
):
    monkeypatch.setenv("RTZR_CLIENT_ID", "client-id")
    monkeypatch.setenv("RTZR_CLIENT_SECRET", "client-secret")
    plugin = rtzr_stt.STT(model=model, language=language, keywords=["안녕"])
    stream = plugin.stream(language=stream_language)
    try:
        assert stream._opts.keywords == (["안녕"] if kept else None)
    finally:
        await stream.aclose()
        await plugin.aclose()


async def test_whisper_language_is_sent_as_two_letter_code(monkeypatch):
    monkeypatch.setenv("RTZR_CLIENT_ID", "client-id")
    monkeypatch.setenv("RTZR_CLIENT_SECRET", "client-secret")
    plugin = rtzr_stt.STT(model="whisper", language="ko-KR", keywords=["안녕"])
    stream = plugin.stream()
    configs = []

    async def connect(config, **kwargs):
        configs.append(config)
        return FakeWebSocket()

    monkeypatch.setattr(plugin._client, "connect_websocket", connect)
    try:
        await stream._connect_ws()
        assert configs[0]["language"] == "ko"
        assert configs[0]["keywords"]
    finally:
        await stream.aclose()
        await plugin.aclose()


def test_invalid_keywords_fail_at_construction():
    with pytest.raises(ValueError, match="Korean"):
        rtzr_stt.STT(keywords=["coffee"])


async def test_provider_error_reaches_consumer(monkeypatch):
    async with _stream(monkeypatch) as (_, stream, sockets):
        stream.push_frame(_frame(1))
        await wait_until(lambda: sockets)
        sockets[0].respond({"error": "private transcript"})
        with pytest.raises(APIStatusError) as caught:
            async for _ in stream:
                pass
        assert "private transcript" not in str(caught.value)


@pytest.mark.virtual_time
async def test_drain_timeout_is_reported(monkeypatch):
    async with _stream(monkeypatch, max_retry=1, final_response_timeout=0.01) as (
        _,
        stream,
        sockets,
    ):
        stream.push_frame(_frame(1, samples=400))
        await wait_until(lambda: sockets)
        stream.end_input()
        with pytest.raises(APITimeoutError):
            await asyncio.wait_for(stream._task, 1)
        assert sockets[0].closed
        assert len(sockets) == 1


@pytest.mark.parametrize("statuses,expected_calls", [([401, 200], 2), ([401, 401], 2), ([403], 1)])
async def test_websocket_auth_retry(monkeypatch, statuses, expected_calls):
    session = SimpleNamespace(ws_connect=AsyncMock())
    client = RTZROpenAPIClient(client_id="id", client_secret="secret", http_session=session)
    client._token = {"access_token": "old", "expire_at": 10**12}

    async def refresh_token():
        client._token = {"access_token": "new", "expire_at": 10**12}

    refresh = AsyncMock(side_effect=refresh_token)
    monkeypatch.setattr(client, "_refresh_token", refresh)
    ws = FakeWebSocket()
    session.ws_connect.side_effect = [
        ws
        if status == 200
        else aiohttp.WSServerHandshakeError(None, (), status=status, message="secret")
        for status in statuses
    ]
    if statuses[-1] == 200:
        assert await client.connect_websocket({}) is ws
    else:
        with pytest.raises(RTZRStatusError) as caught:
            await client.connect_websocket({})
        assert "secret" not in str(caught.value)
    assert session.ws_connect.await_count == expected_calls
    assert refresh.await_count == expected_calls - 1
    await client.close()
