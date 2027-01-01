"""Exercise the PyAI providers through LiveKit's public speech interfaces."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, urlsplit

import aiohttp
import pytest

from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError, stt
from livekit.plugins import pyai

pytestmark = pytest.mark.unit


def _frame():
    return rtc.AudioFrame.create(sample_rate=16000, num_channels=1, samples_per_channel=160)


class _Socket:
    def __init__(self):
        self.audio = []
        self.commits = 0
        self.closed = False
        self.messages = asyncio.Queue()

    async def send_bytes(self, audio):
        self.audio.append(audio)

    async def send_json(self, value):
        assert value == {"type": "commit"}
        self.commits += 1
        # Delay both finals until after the second segment was sent.
        if self.commits == 2:
            for kind, text in [
                ("partial", "one"),
                ("speech_final", "one"),
                ("final", "One."),
                ("final", "Two."),
            ]:
                self.messages.put_nowait({"type": kind, "text": text})

    async def close(self):
        self.closed = True

    async def receive(self):
        data = await self.messages.get()
        return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(data))


async def test_hear_keeps_queued_segments_and_drains_finals():
    socket = _Socket()
    http = MagicMock()
    http.ws_connect = AsyncMock(return_value=socket)
    provider = pyai.STT(api_key="test-token", http_session=http)
    assert provider.capabilities.manual_flush
    async with provider.stream(language="fr") as stream:
        for _ in range(2):
            stream.push_frame(_frame())
            stream.flush()
        stream.end_input()
        events = [event async for event in stream]

    http.ws_connect.assert_awaited_once()
    args, kwargs = http.ws_connect.await_args
    assert kwargs["protocols"] == ["pyai.v1", "pyai-key.test-token"]
    assert "test-token" not in args[0]
    query = parse_qs(urlsplit(args[0]).query)
    assert query["language"] == ["fr"]
    assert query["protocol"] == ["pyai-hear-v1"]
    assert socket.closed and socket.commits == 2 and len(socket.audio) == 2
    event = stt.SpeechEventType
    assert [e.type for e in events] == [
        event.START_OF_SPEECH,
        event.INTERIM_TRANSCRIPT,
        event.INTERIM_TRANSCRIPT,
        event.FINAL_TRANSCRIPT,
        event.END_OF_SPEECH,
        event.START_OF_SPEECH,
        event.FINAL_TRANSCRIPT,
        event.END_OF_SPEECH,
    ]
    assert [e.alternatives[0].text for e in events if e.type == event.FINAL_TRANSCRIPT] == [
        "One.",
        "Two.",
    ]


async def test_hear_transcribes_recorded_audio(monkeypatch):
    monkeypatch.setenv("PYAI_API_KEY", "test-token")
    http = MagicMock()
    response = http.post.return_value.__aenter__.return_value
    response.status = 200
    response.json = AsyncMock(return_value={"text": "Hello.", "language": "en"})
    result = await pyai.STT(http_session=http).recognize(_frame())
    assert result.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    assert result.alternatives[0].text == "Hello."
    assert result.alternatives[0].language == "en"
    assert http.post.call_args.args[0] == "https://api.pyai.com/v1/audio/transcriptions"
    assert http.post.call_args.kwargs["headers"]["Authorization"] == "Bearer test-token"


async def test_speak_delivers_chunked_pcm():
    http = MagicMock()
    response = http.post.return_value.__aenter__.return_value
    response.status = 200
    pcm = b"\x01\x00" * 2400
    response.content = MagicMock()
    response.content.iter_chunked.return_value.__aiter__.return_value = [pcm[:1000], pcm[1000:]]
    provider = pyai.TTS(api_key="test-token", voice="stock_emma_en_gb", http_session=http)
    async with provider.synthesize("Hello.") as stream:
        audio = await stream.collect()
    assert audio.sample_rate == 24000 and audio.num_channels == 1
    assert audio.data.tobytes() == pcm
    assert http.post.call_args.kwargs["json"] == {
        "model": "pyai-speak",
        "voice": "stock_emma_en_gb",
        "input": "Hello.",
        "response_format": "pcm",
        "sample_rate": 24000,
    }


async def test_speak_preserves_auth_failure_status():
    http = MagicMock()
    http.post.return_value.__aenter__.return_value.status = 401
    provider = pyai.TTS(api_key="test-token", voice="stock_emma_en_gb", http_session=http)
    async with provider.synthesize("Hello.") as stream:
        with pytest.raises(APIStatusError) as exc:
            await stream.collect()
    assert exc.value.status_code == 401
    http.post.assert_called_once()


async def test_automatic_final_does_not_acknowledge_a_later_commit():
    socket = _Socket()
    http = MagicMock()
    http.ws_connect = AsyncMock(return_value=socket)
    provider = pyai.STT(api_key="test-token", http_session=http)
    async with provider.stream() as stream:
        stream.push_frame(_frame())
        stream.end_input()
        socket.messages.put_nowait(
            {
                "type": "final",
                "endpoint_reason": "silence_backstop",
                "text": "First.",
                "detected_language": "en",
            }
        )
        assert (await anext(stream)).type == stt.SpeechEventType.START_OF_SPEECH
        first = await anext(stream)
        assert first.alternatives[0].language == "en"
        assert (await anext(stream)).type == stt.SpeechEventType.END_OF_SPEECH
        socket.messages.put_nowait(
            {
                "type": "final",
                "endpoint_reason": "client_commit",
                "text": "Second.",
                "detected_language": "en",
            }
        )
        assert [e.alternatives[0].text async for e in stream if e.alternatives] == ["Second."]


@pytest.mark.virtual_time
@pytest.mark.parametrize("retry_second", [False, True])
async def test_speak_splits_long_text_and_joins_audio_in_order(retry_second):
    http = MagicMock()
    parts = ["Hello. " * 285, "Goodbye."]
    chunks = [b"\x01\x00" * 2400, b"\x02\x00" * 2400]
    requests = []
    for chunk in chunks:
        request = MagicMock()
        response = request.__aenter__.return_value
        response.status = 200
        response.content = MagicMock()
        response.content.iter_chunked.return_value.__aiter__.return_value = [chunk]
        requests.append(request)
    expected = parts.copy()
    if retry_second:
        failed = MagicMock()
        failed.__aenter__.return_value.status = 503
        requests.insert(1, failed)
        expected.insert(1, parts[1])
    http.post.side_effect = requests
    provider = pyai.TTS(api_key="test-token", voice="stock_emma_en_gb", http_session=http)
    async with provider.synthesize(
        "".join(parts), conn_options=APIConnectOptions(max_retry=1)
    ) as stream:
        audio = await stream.collect()
    assert [call.kwargs["json"]["input"] for call in http.post.call_args_list] == expected
    assert audio.data.tobytes() == b"".join(chunks)


@pytest.mark.virtual_time
async def test_speak_cancellation_stops_later_segments_without_retry():
    http = MagicMock()
    first = MagicMock()
    response = first.__aenter__.return_value
    response.status = 200
    response.content = MagicMock()
    response.content.iter_chunked.return_value.__aiter__.return_value = [b"\x01\x00" * 2400]
    cancelled = MagicMock()
    cancelled.__aenter__.return_value.status = 499
    http.post.side_effect = [first, cancelled, cancelled]
    provider = pyai.TTS(api_key="test-token", voice="stock_emma_en_gb", http_session=http)
    async with provider.synthesize(
        "Hello. " * 285 + "Goodbye.", conn_options=APIConnectOptions(max_retry=1)
    ) as stream:
        async for _ in stream:
            pass
    assert http.post.call_count == 2


async def test_speak_does_not_replay_a_partially_delivered_segment():
    async def interrupted_audio():
        yield b"\x01\x00" * 4800
        raise aiohttp.ClientPayloadError("interrupted")

    http = MagicMock()
    response = http.post.return_value.__aenter__.return_value
    response.status = 200
    response.content = MagicMock()
    response.content.iter_chunked.side_effect = lambda size: interrupted_audio()
    provider = pyai.TTS(api_key="test-token", voice="stock_emma_en_gb", http_session=http)
    async with provider.synthesize("Hello.") as stream:
        with pytest.raises(APIConnectionError) as exc:
            await stream.collect()
    assert not exc.value.retryable
    http.post.assert_called_once()
