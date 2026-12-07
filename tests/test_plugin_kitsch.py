import asyncio
import base64
import json
import wave
from contextlib import asynccontextmanager
from dataclasses import replace
from email import policy
from email.parser import BytesParser
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest

from livekit import rtc
from livekit.agents import APIConnectOptions, APITimeoutError, stt
from livekit.plugins.kitsch import STT, TTS
from livekit.plugins.kitsch._client import receive

pytestmark = pytest.mark.unit
PCM = b"\x01\x00" * 2400
OPTIONS = APIConnectOptions(timeout=2, max_retry=1, retry_interval=0)
PREFIX = "conversation.item.input_audio_transcription."


@pytest.fixture
def backend():
    class Socket:
        def __init__(self, owner, url):
            self.owner, self.url = owner, url
            self.events = asyncio.Queue()
            self.sent = []
            self.closed = False
            self.close_code = None
            self._response = SimpleNamespace(history=())
            self.late_ack = None
            self.commits = 0
            self.audio_sent = False
            if "speech-to-text" in url:
                self.emit({"type": "session.created", "session": {"id": str(len(owner.sockets))}})

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            await self.close()

        def emit(self, event):
            self.events.put_nowait(event)

        def final(self, item):
            self.emit({"type": PREFIX + "completed", "item_id": item, "transcript": item})

        def ack(self, request, status, item):
            return {
                "type": "input_audio_buffer.commit_ack",
                "client_event_id": request["event_id"],
                "status": status,
                "item_id": item,
            }

        async def close(self):
            self.closed = True
            self.close_code = 1000
            self.emit(None)

        async def receive(self, *, timeout=None):
            if self.events.empty() and (
                (self.late_ack is not None and self.commits == 2)
                or (self.owner.hold_final and self.commits == 1)
            ):
                self.owner.drained.set()
            event = await self.events.get()
            if event is None:
                return SimpleNamespace(type=aiohttp.WSMsgType.CLOSED, data=1000, extra="")
            if isinstance(event, Exception):
                raise event
            return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(event))

        async def send_json(self, data):
            self.sent.append(data)
            kind = data.get("type")
            if kind == "session.update":
                self.emit({"type": "session.updated", "session": data["session"]})
            elif kind == "input_audio_buffer.append":
                if self.owner.fail_stream and len(self.owner.sockets) == 1:
                    self.emit(asyncio.TimeoutError())
                elif self.owner.crossed:
                    if self.commits == 1:
                        self.owner.audio_before_final = True
                        self.final("A")
                    self.emit(
                        {
                            "type": PREFIX + "partial",
                            "item_id": "A" if not self.commits else "B",
                            "stable_text": "안",
                            "provisional_text": "녕",
                        }
                    )
                else:
                    self.emit({"type": "input_audio_buffer.committed", "item_id": "auto"})
                    if self.owner.hold_final:
                        self.emit(
                            {
                                "type": PREFIX + "partial",
                                "item_id": "auto",
                                "stable_text": "안",
                                "provisional_text": "녕",
                            }
                        )
                    else:
                        self.final("auto")
            elif kind == "input_audio_buffer.commit":
                self.commits += 1
                if not self.owner.crossed:
                    self.emit(self.ack(data, "empty", None))
                elif self.commits == 1:
                    self.emit({"type": "input_audio_buffer.committed", "item_id": "A"})
                    self.late_ack = self.ack(data, "already_committed", "A")
                    self.owner.committed.set()
                else:
                    self.emit({"type": "input_audio_buffer.committed", "item_id": "B"})
                    self.emit(self.ack(data, "committed", "B"))
                    self.final("B")
            elif data.get("text") and not self.audio_sent:
                self.emit({"audio": base64.b64encode(PCM).decode()})
                self.audio_sent = True
            elif data.get("flush"):
                self.emit({"isFinal": True})

    class Session:
        def __init__(self):
            self.posts, self.sockets, self.connections = [], [], []
            self.fail_http = self.fail_stream = self.crossed = False
            self.hold_final = False
            self.audio_before_final = False
            self.committed, self.drained, self.reconnected = (
                asyncio.Event(),
                asyncio.Event(),
                asyncio.Event(),
            )
            self.fields = {}

        @asynccontextmanager
        async def post(self, url, **kwargs):
            self.posts.append((url, kwargs))

            async def chunks(size):
                yield PCM[:17]
                yield PCM[17:]

            if "data" in kwargs:
                payload = kwargs["data"]()
                body = bytearray()
                await payload.write(SimpleNamespace(write=AsyncMock(side_effect=body.extend)))
                message = BytesParser(policy=policy.default).parsebytes(
                    b"Content-Type: " + payload.content_type.encode() + b"\r\n\r\n" + body
                )
                self.fields = {
                    part.get_param("name", header="content-disposition"): part.get_payload(
                        decode=True
                    )
                    for part in message.iter_parts()
                }
            yield SimpleNamespace(
                status=503 if self.fail_http and len(self.posts) == 1 else 200,
                content_type="audio/pcm",
                headers={"x-request-id": "test-request"},
                content=SimpleNamespace(iter_chunked=chunks),
                json=AsyncMock(return_value={"text": "안녕하세요"}),
            )

        async def ws_connect(self, url, **kwargs):
            socket = Socket(self, url)
            self.sockets.append(socket)
            self.connections.append((url, kwargs))
            if len(self.sockets) == 2:
                self.reconnected.set()
            return socket

    return Session()


async def collect(stream):
    return [event async for event in stream]


async def test_http_tts_retries_and_produces_audio(backend):
    backend.fail_http = True
    async with TTS(voice_id="minjun", api_key="test-key", http_session=backend) as engine:
        async with engine.synthesize("안녕하세요", conn_options=OPTIONS) as stream:
            events = await collect(stream)
    assert len(backend.posts) == 2
    url, request = backend.posts[-1]
    assert url == "https://api.kitschlabs.com/v1/text-to-speech/minjun/stream"
    assert request["headers"] == {"Authorization": "Bearer test-key"}
    assert request["json"] == {"text": "안녕하세요"}
    assert request["params"] == {"output_format": "pcm_24000"}
    assert b"".join(bytes(event.frame.data) for event in events) == PCM


async def test_streaming_tts_produces_audio_before_flush_and_completes_long_input(backend, caplog):
    async with TTS(voice_id="minjun", api_key="test-key", http_session=backend) as engine:
        async with engine.stream(conn_options=OPTIONS) as stream:
            stream.push_text("안" * 4999)
            first = await asyncio.wait_for(anext(stream), 2)
            assert first.frame.samples_per_channel > 0
            assert not any(event.get("flush") for event in backend.sockets[0].sent)
            stream.push_text("녕PRIVATE customer text")
            stream.end_input()
            events = [first, *await collect(stream)]
    url, request = backend.connections[0]
    assert url.endswith("/minjun/stream-input")
    assert request["headers"] == {"Authorization": "Bearer test-key"}
    assert events[-1].is_final
    assert b"".join(bytes(event.frame.data) for event in events) == PCM
    assert "".join(event.get("text", "") for event in backend.sockets[0].sent) == "안" * 4999 + "녕"
    assert "max_retry is set to 0" in caplog.text and "was truncated" in caplog.text
    assert "PRIVATE" not in caplog.text and "test-key" not in caplog.text


async def test_file_stt_sends_wav_and_transcribes_audio(backend):
    async with STT(api_key="test-key", language="ko", http_session=backend) as engine:
        result = await engine.recognize(rtc.AudioFrame(PCM, 24000, 1, 2400), conn_options=OPTIONS)
    url, request = backend.posts[0]
    assert url == "https://api.kitschlabs.com/v1/speech-to-text"
    assert request["headers"] == {"Authorization": "Bearer test-key"}
    assert backend.fields["model"] == b"kitsch-stt-v1" and backend.fields["language"] == b"ko"
    with wave.open(BytesIO(backend.fields["file"])) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000)
        assert wav.readframes(wav.getnframes()) == PCM
    assert result.alternatives[0].text == "안녕하세요"
    assert result.alternatives[0].language == "ko"


@pytest.mark.virtual_time
async def test_streaming_stt_correlates_late_ack_and_drains_both_turns(backend):
    backend.crossed = True
    options = (
        replace(OPTIONS, final_response_timeout=0.1)
        if hasattr(OPTIONS, "final_response_timeout")
        else OPTIONS
    )
    async with STT(api_key="test-key", http_session=backend) as engine:
        async with engine.stream(conn_options=options) as stream:
            consumer = asyncio.create_task(collect(stream))
            try:
                stream.push_frame(rtc.AudioFrame(PCM, 24000, 1, 2400))
                stream.flush()
                await asyncio.wait_for(backend.committed.wait(), 2)
                stream.push_frame(rtc.AudioFrame(PCM, 24000, 1, 2400))
                stream.end_input()
                await asyncio.wait_for(backend.drained.wait(), 2)
                await asyncio.sleep(0)
                socket = backend.sockets[0]
                assert backend.audio_before_final and not socket.closed
                close = socket.close

                async def slow_close():
                    await asyncio.sleep(0.2)
                    await close()

                socket.close = slow_close
                socket.emit(socket.late_ack)
                socket.late_ack = None
                events = await asyncio.wait_for(consumer, 2)
            finally:
                consumer.cancel()
                await asyncio.gather(consumer, return_exceptions=True)
    assert [
        e.alternatives[0].text for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    ] == ["A", "B"]
    assert any(e.type == stt.SpeechEventType.INTERIM_TRANSCRIPT for e in events)
    assert backend.connections[0][1]["headers"] == {"Authorization": "Bearer test-key"}
    settings = socket.sent[0]["session"]["audio"]["input"]
    assert settings["turn_detection"] == {"type": "server_vad"}
    assert settings["include_commit_ack"] is True
    commits = [e["event_id"] for e in socket.sent if e.get("type") == "input_audio_buffer.commit"]
    assert len(commits) == len(set(commits)) == 2


async def test_streaming_stt_reconnects_after_timeout_and_accepts_empty_ack(backend):
    with pytest.raises(APITimeoutError):
        await receive(SimpleNamespace(receive=AsyncMock(side_effect=asyncio.TimeoutError)), 930)
    backend.fail_stream = True
    backend.hold_final = True
    async with STT(api_key="test-key", http_session=backend) as engine:
        async with engine.stream(conn_options=OPTIONS) as stream:
            stream.push_frame(rtc.AudioFrame(PCM, 24000, 1, 2400))
            await asyncio.wait_for(backend.reconnected.wait(), 2)
            audio = b"\x02\x00" * 2400
            stream.push_frame(rtc.AudioFrame(audio, 24000, 1, 2400))
            events = []
            async for event in stream:
                events.append(event)
                if event.type == stt.SpeechEventType.INTERIM_TRANSCRIPT:
                    break
            stream.end_input()
            await asyncio.wait_for(backend.drained.wait(), 2)
            await asyncio.sleep(0)
            assert not backend.sockets[1].closed
            backend.sockets[1].final("auto")
            events.extend(await asyncio.wait_for(collect(stream), 2))
    assert len(backend.sockets) == 2
    assert sum(e.type == stt.SpeechEventType.FINAL_TRANSCRIPT for e in events) == 1
    assert (
        b"".join(base64.b64decode(e["audio"]) for e in backend.sockets[1].sent if "audio" in e)
        == audio
    )
