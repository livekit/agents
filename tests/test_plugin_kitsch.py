import asyncio
import base64
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest

from livekit import rtc
from livekit.agents import APIConnectOptions, APIStatusError, APITimeoutError, stt
from livekit.plugins.kitsch import STT, TTS
from livekit.plugins.kitsch._client import Client, receive

pytestmark = pytest.mark.unit
PCM = b"\x01\x00" * 2400
OPTIONS = APIConnectOptions(timeout=2, max_retry=1, retry_interval=0)
PREFIX = "conversation.item.input_audio_transcription."


@pytest.fixture
def backend(monkeypatch):
    state = SimpleNamespace(
        posts=0,
        sockets=[],
        fail_http=False,
        fail_stream=False,
        delay_final=False,
        reconnected=asyncio.Event(),
        committed=asyncio.Event(),
    )

    async def chunks(size):
        yield PCM

    @asynccontextmanager
    async def post(client, path, options, **kwargs):
        state.posts += 1
        if state.fail_http and state.posts == 1:
            raise APIStatusError("Temporary failure", status_code=503)
        yield SimpleNamespace(
            content_type="audio/pcm",
            headers={"x-request-id": "test-request"},
            content=SimpleNamespace(iter_chunked=chunks),
            json=AsyncMock(return_value={"text": "안녕하세요"}),
        )

    class Socket:
        def __init__(self, path):
            self.path = path
            self.events = asyncio.Queue()
            self.sent = []
            self.commits = 0
            if "speech-to-text" in path:
                self.emit({"type": "session.created", "session": {"id": "test-session"}})

        def emit(self, value):
            self.events.put_nowait(value)

        def final(self, item):
            self.emit({"type": PREFIX + "completed", "item_id": str(item), "transcript": "안녕"})

        async def close(self):
            self.emit(None)

        async def receive(self, *, timeout):
            value = await self.events.get()
            if value is None:
                return SimpleNamespace(type=aiohttp.WSMsgType.CLOSED)
            if isinstance(value, Exception):
                raise value
            return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(value))

        async def send_json(self, data):
            self.sent.append(data)
            kind = data.get("type")
            if kind == "session.update":
                self.emit({"type": "session.updated", "session": data["session"]})
                self.emit({"type": "error", "error": {"code": "buffer_empty"}})
            elif kind == "input_audio_buffer.append":
                await asyncio.sleep(0)
                if state.fail_stream and len(state.sockets) == 1:
                    self.emit(asyncio.TimeoutError())
                else:
                    if state.delay_final and self.commits == 1:
                        self.final(1)
                    self.emit(
                        {
                            "type": PREFIX + "partial",
                            "item_id": str(self.commits + 1),
                            "stable_text": "안",
                            "provisional_text": "녕",
                        }
                    )
            elif kind == "input_audio_buffer.commit":
                self.commits += 1
                self.emit({"type": "input_audio_buffer.committed", "item_id": str(self.commits)})
                if state.delay_final and self.commits == 1:
                    state.committed.set()
                else:
                    self.final(self.commits)
            elif data.get("text"):
                self.emit({"audio": base64.b64encode(PCM).decode()})
            elif data.get("flush"):
                self.emit({"isFinal": True})

    @asynccontextmanager
    async def websocket(client, path, options, **kwargs):
        socket = Socket(path)
        state.sockets.append(socket)
        if len(state.sockets) == 2:
            state.reconnected.set()
        yield socket

    monkeypatch.setattr(Client, "post", post)
    monkeypatch.setattr(Client, "websocket", websocket)
    return state


async def collect(stream):
    async with stream:
        return [event async for event in stream]


async def test_http_tts_retries_and_produces_audio(backend):
    backend.fail_http = True
    async with TTS(voice_id="minjun", api_key="test-key") as engine:
        events = await collect(engine.synthesize("안녕하세요", conn_options=OPTIONS))
    assert backend.posts == 2
    assert b"".join(bytes(event.frame.data) for event in events) == PCM


async def test_streaming_tts_completes_long_input_and_warns_about_retries(backend, caplog):
    async with TTS(voice_id="minjun", api_key="test-key") as engine:
        async with engine.stream(conn_options=OPTIONS) as stream:
            stream.push_text("안" * 4999)
            stream.push_text("녕PRIVATE customer text")
            stream.end_input()
            events = [event async for event in stream]
    assert events[-1].is_final
    assert "".join(event.get("text", "") for event in backend.sockets[0].sent) == "안" * 4999 + "녕"
    assert "max_retry is set to 0" in caplog.text
    assert "was truncated" in caplog.text
    assert "PRIVATE" not in caplog.text


async def test_file_stt_transcribes_audio(backend):
    async with STT(api_key="test-key", language="ko") as engine:
        result = await engine.recognize(rtc.AudioFrame(PCM, 24000, 1, 2400), conn_options=OPTIONS)
    assert result.alternatives[0].text == "안녕하세요"
    assert result.alternatives[0].language == "ko"
    assert backend.posts == 1


async def test_streaming_stt_sends_audio_while_final_is_pending_and_drains(backend):
    backend.delay_final = True
    async with STT(api_key="test-key") as engine:
        async with engine.stream(conn_options=OPTIONS) as stream:
            consumer = asyncio.create_task(collect(stream))
            try:
                stream.push_frame(rtc.AudioFrame(PCM, 24000, 1, 2400))
                stream.flush()
                await asyncio.wait_for(backend.committed.wait(), 2)
                stream.push_frame(rtc.AudioFrame(PCM, 24000, 1, 2400))
                stream.end_input()
                events = await asyncio.wait_for(consumer, 2)
            finally:
                consumer.cancel()
                await asyncio.gather(consumer, return_exceptions=True)
    finals = [event for event in events if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert [event.alternatives[0].text for event in finals] == ["안녕", "안녕"]
    assert any(event.type == stt.SpeechEventType.INTERIM_TRANSCRIPT for event in events)
    assert len(backend.sockets) == 1
    settings = backend.sockets[0].sent[0]["session"]["audio"]["input"]
    assert settings["turn_detection"] is None


async def test_streaming_stt_reconnects_after_receive_timeout(backend):
    with pytest.raises(APITimeoutError):
        await receive(SimpleNamespace(receive=AsyncMock(side_effect=asyncio.TimeoutError)), 930)
    backend.fail_stream = True
    async with STT(api_key="test-key") as engine:
        async with engine.stream(conn_options=OPTIONS) as stream:
            consumer = asyncio.create_task(collect(stream))
            try:
                stream.push_frame(rtc.AudioFrame(PCM, 24000, 1, 2400))
                await asyncio.wait_for(backend.reconnected.wait(), 2)
                stream.push_frame(rtc.AudioFrame(PCM, 24000, 1, 2400))
                stream.end_input()
                events = await asyncio.wait_for(consumer, 2)
            finally:
                consumer.cancel()
                await asyncio.gather(consumer, return_exceptions=True)
    assert len(backend.sockets) == 2
    assert sum(event.type == stt.SpeechEventType.FINAL_TRANSCRIPT for event in events) == 1
