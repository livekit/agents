from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import replace
from types import SimpleNamespace

import aiohttp
import pytest

from livekit import rtc
from livekit.agents import APIConnectOptions, stt, utils
from livekit.plugins.gladia import stt as gladia_stt

from .stt_harness.discovery import provider_by_name
from .stt_harness.fixtures import assert_control_write_failure, create_transport_fixture

pytestmark = pytest.mark.plugin("gladia")


async def test_update_options_stores_region_for_new_streams():
    from livekit.plugins.gladia import STT

    stt = STT(api_key="test-key", region="eu-west")
    stt.update_options(region="us-west")

    assert stt._opts.region == "us-west"


@pytest.mark.parametrize("translate", [False, True])
@pytest.mark.parametrize("end_time", [0.4, 0.0])
def test_endpoint_preserves_source_timing(translate, end_time):
    stream = object.__new__(gladia_stt.SpeechStream)
    stream._opts = gladia_stt.STT(api_key="test-key")._opts
    stream._opts.translation_config.enabled = translate
    stream._speaking = False
    stream._input_ch = SimpleNamespace(start_time_offset=7.0)
    stream._request_id = "test"
    events = []
    stream._event_ch = SimpleNamespace(send_nowait=events.append)
    utterance = {"text": "hello", "language": "en", "start": 0.1, "end": end_time}
    stream._process_gladia_message(
        {"type": "transcript", "data": {"is_final": True, "utterance": utterance}}
    )
    if translate:
        stream._process_gladia_message(
            {
                "type": "translation",
                "data": {
                    "utterance": utterance,
                    "translated_utterance": {"text": "bonjour", "language": "fr", "end": 9.0},
                },
            }
        )
    endpoint = events[-1]
    assert endpoint.type == stt.SpeechEventType.END_OF_SPEECH
    if end_time:
        assert endpoint.alternatives[0].end_time == pytest.approx(7.4)
    else:
        assert endpoint.alternatives == []


@pytest.mark.no_concurrent
async def test_internal_reconnect_reanchors_audio_clock(monkeypatch):
    from unittest.mock import AsyncMock

    from livekit.agents import APIConnectOptions
    from livekit.plugins.gladia.stt import STT, SpeechStream

    from .stt_reconnect import ReconnectClock

    clock = ReconnectClock(monkeypatch)
    monkeypatch.setattr(
        SpeechStream,
        "_init_live_session",
        AsyncMock(return_value={"url": "wss://test.invalid", "id": "test"}),
    )
    provider = STT(api_key="test-key", http_session=clock)
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=0))
    try:
        await clock.check(stream, lambda: stream.update_options(languages=["fr"]))
    finally:
        await stream.aclose()
        await provider.aclose()


async def test_update_options_rejects_translation_without_target_languages():
    from livekit.plugins.gladia import STT

    stt = STT(api_key="test-key")
    with pytest.raises(ValueError, match="translation_target_languages is required"):
        stt.update_options(translation_enabled=True, region="us-west")
    assert stt._opts.translation_config.enabled is False
    assert stt._opts.region == "eu-west"

    stt = STT(api_key="test-key", translation_enabled=True, translation_target_languages=["fr"])
    with pytest.raises(ValueError, match="translation_target_languages is required"):
        stt.update_options(translation_target_languages=[])
    assert stt._opts.translation_config.target_languages == ["fr"]

    stt.update_options(translation_enabled=False, translation_target_languages=[])
    assert stt._opts.translation_config.enabled is False


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
@pytest.mark.parametrize("completion", ["close", "post_final_transcript", "end_session"])
async def test_gladia_drains_final_transcript_after_input_ends(monkeypatch, completion):
    _, provider, transport = create_transport_fixture(
        provider_by_name("gladia").transport_fixture, monkeypatch
    )
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=0))

    async def collect():
        return [event async for event in stream]

    try:
        stream.end_input()
        await transport.connected.wait()
        socket = transport.sockets[0]
        await _wait_for_stop(socket)
        await asyncio.sleep(0.01)
        socket.messages.put_nowait(
            aiohttp.WSMessage(
                aiohttp.WSMsgType.TEXT,
                json.dumps(
                    {
                        "type": "transcript",
                        "data": {"is_final": True, "utterance": {"text": "final words"}},
                    }
                ),
                "",
            )
        )
        if completion == "close":
            socket.server_close()
        else:
            socket.messages.put_nowait(
                aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps({"type": completion}), "")
            )
        events = await asyncio.wait_for(collect(), 1)
        assert [
            event.alternatives[0].text
            for event in events
            if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT
        ] == ["final words"]
    finally:
        await stream.aclose()
        await provider.aclose()


async def _wait_for_stop(socket):
    async def wait():
        while not any(isinstance(data, str) and "stop_recording" in data for data in socket.writes):
            await asyncio.sleep(0.001)

    await asyncio.wait_for(wait(), 1)


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
async def test_stop_recording_write_failure_is_reported(monkeypatch):
    await assert_control_write_failure(
        provider_by_name("gladia").transport_fixture, monkeypatch, "stop_recording", "end"
    )


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
@pytest.mark.parametrize("first_samples", [320, 1600])
async def test_segment_completion_preserves_queued_audio(monkeypatch, first_samples):
    fixture = replace(
        provider_by_name("gladia").transport_fixture,
        completion_messages=(
            {
                "type": "transcript",
                "data": {
                    "is_final": True,
                    "utterance": {
                        "text": "words",
                        "start": 0,
                        "end": 0.02,
                        "words": [{"word": "words", "start": 0, "end": 0.02}],
                    },
                },
            },
            {"type": "end_session"},
        ),
    )
    _, provider, transport = create_transport_fixture(fixture, monkeypatch)
    transport.auto_reply = True
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=0))
    frames = [
        rtc.AudioFrame(
            data=bytes([value, value]) * samples,
            sample_rate=16000,
            num_channels=1,
            samples_per_channel=samples,
        )
        for value, samples in [(1, first_samples), (2, 1600)]
    ]
    try:
        stream.push_frame(frames[0])
        stream.flush()
        stream.push_frame(frames[1])
        # Close input before either connection runs. Its remaining queue must drain.
        stream.end_input()
        events = [event async for event in stream]
        assert [
            event.alternatives[0].text
            for event in events
            if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT
        ] == ["words", "words"]
        finals = [
            event.alternatives[0]
            for event in events
            if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT
        ]
        # Each session is anchored on its first frame's capture time.
        gap = frames[0].duration
        assert finals[1].start_time - finals[0].start_time == pytest.approx(gap, abs=1e-6)
        assert finals[1].words[0].start_time - finals[0].words[0].start_time == pytest.approx(
            gap, abs=1e-6
        )
        assert len(transport.sockets) == 2
        for socket, frame in zip(transport.sockets, frames, strict=True):
            chunks = [
                base64.b64decode(json.loads(data)["data"]["chunk"])
                for data in socket.writes
                if json.loads(data).get("type") == "audio_chunk"
            ]
            assert b"".join(chunks) == frame.data.tobytes()
        assert stream._num_retries == 0
    finally:
        await stream.aclose()
        await provider.aclose()


async def test_send_audio_forwards_silence_and_flushes_partial_chunk():
    sample_rate = 16000

    def _frame(sample: int, duration_ms: int) -> rtc.AudioFrame:
        num_samples = sample_rate * duration_ms // 1000
        return rtc.AudioFrame(
            data=sample.to_bytes(2, "little", signed=True) * num_samples,
            sample_rate=sample_rate,
            num_channels=1,
            samples_per_channel=num_samples,
        )

    messages: list[dict] = []

    async def _send_str(payload: str) -> None:
        messages.append(json.loads(payload))

    usage: list[float] = []
    stream = object.__new__(gladia_stt.SpeechStream)
    stream._opts = gladia_stt.STT(api_key="test-key", sample_rate=sample_rate)._opts
    stream._ws = SimpleNamespace(send_str=_send_str)
    stream._session = SimpleNamespace(closed=False)
    stream._input_ch = utils.aio.Chan()
    stream._drain_started = asyncio.Event()
    stream._audio_duration_collector = gladia_stt.PeriodicCollector(
        callback=usage.append, duration=5.0
    )

    # speech and silence share 100 ms chunks, and 30 ms of trailing silence stays buffered
    pushed = [_frame(1000, 50), _frame(0, 100), _frame(1000, 50), _frame(0, 30)]
    for frame in pushed:
        stream._input_ch.send_nowait(frame)
    stream._input_ch.send_nowait(gladia_stt.SpeechStream._FlushSentinel())
    stream._input_ch.close()

    await stream._send_audio_task()

    # a flush ends the provider session; the next segment gets its own connection
    assert [m["type"] for m in messages] == [
        "audio_chunk",
        "audio_chunk",
        "audio_chunk",
        "stop_recording",
    ]
    assert stream._drain_started.is_set()
    chunks = [base64.b64decode(m["data"]["chunk"]) for m in messages[:3]]
    assert [len(chunk) for chunk in chunks] == [3200, 3200, 960]
    assert b"".join(chunks) == b"".join(frame.data.tobytes() for frame in pushed)
    assert sum(usage) == pytest.approx(0.23)


@pytest.mark.parametrize("sample_rate", [16000, 24000, 48000])
async def test_recognize_describes_the_buffer_it_sends(sample_rate):
    import aiohttp

    from livekit.plugins.gladia import STT

    sent: list[dict] = []
    session_configs: list[dict] = []

    class _FakeWS:
        async def send_str(self, payload: str) -> None:
            sent.append(json.loads(payload))

        async def __aenter__(self) -> _FakeWS:
            return self

        async def __aexit__(self, *exc_info) -> None:
            return None

        def __aiter__(self):
            async def _messages():
                yield SimpleNamespace(
                    type=aiohttp.WSMsgType.TEXT,
                    data=json.dumps({"type": "post_final_transcript"}),
                )

            return _messages()

    async def _init_live_session(config: dict, conn_options) -> dict:
        session_configs.append(config)
        return {"id": "test", "url": "wss://test.invalid"}

    num_samples = sample_rate // 10
    buffer = [
        rtc.AudioFrame(
            data=b"\x01\x00" * num_samples,
            sample_rate=sample_rate,
            num_channels=1,
            samples_per_channel=num_samples,
        )
    ]
    provider = STT(
        api_key="test-key",
        sample_rate=16000,
        encoding="wav/ulaw",
        http_session=SimpleNamespace(ws_connect=lambda *args, **kwargs: _FakeWS()),  # type: ignore[arg-type]
    )
    provider._init_live_session = _init_live_session  # type: ignore[method-assign]

    await provider.recognize(buffer)

    # the buffer is resampled to the configured rate, which is what the session announces
    assert session_configs[0]["sample_rate"] == 16000
    assert session_configs[0]["encoding"] == "wav/pcm"
    assert session_configs[0]["channels"] == 1
    assert session_configs[0]["bit_depth"] == 16
    audio = b"".join(
        base64.b64decode(m["data"]["chunk"]) for m in sent if m["type"] == "audio_chunk"
    )
    # 100 ms of 16 kHz int16 mono (allowing for resampler edge effects)
    assert abs(len(audio) - 3200) <= 320
