from __future__ import annotations

import asyncio
import base64
import enum
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal, Union

import aiohttp
import numpy as np
import pytest
from pydantic import BaseModel, Field

from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, APIError, llm
from livekit.agents.llm._realtime import gemini_live_duplex as engine
from livekit.agents.utils import images
from livekit.plugins.google import tools as google_tools
from livekit.plugins.google.realtime import GeminiLiveDuplexModel, GeminiLiveDuplexSession

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


class _FakeWS:
    """Accepts everything; answers interaction.create unless told not to."""

    def __init__(self, *, auto_create: bool = True) -> None:
        self.sent: list[dict[str, Any]] = []
        self.incoming: asyncio.Queue[dict[str, Any] | Exception] = asyncio.Queue()
        self.on_disconnect: dict[str, Any] | Exception | None = None
        self.pings = 0
        self.auto_create = auto_create
        self.session: GeminiLiveDuplexSession | None = None

    async def send_str(self, data: str) -> None:
        event = json.loads(data)
        self.sent.append(event)
        if event["event_type"] == "interaction.disconnect" and self.on_disconnect is not None:
            self.incoming.put_nowait(self.on_disconnect)
            self.on_disconnect = None
        if self.session is not None and self.auto_create:
            if event["event_type"] == "interaction.create":
                self.session._handle_event(
                    {"event_type": "interaction.created", "interaction_id": "int_test"}
                )

    async def receive(self) -> aiohttp.WSMessage:
        event = await self.incoming.get()
        if isinstance(event, Exception):
            raise event
        return aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(event), "")

    async def ping(self) -> None:
        self.pings += 1

    async def close(self) -> None:
        pass

    def of_type(self, event_type: str) -> list[dict[str, Any]]:
        return [e for e in self.sent if e["event_type"] == event_type]


@pytest.fixture
def ws(monkeypatch: pytest.MonkeyPatch) -> _FakeWS:
    fake = _FakeWS()

    async def _create_ws_conn(self: GeminiLiveDuplexSession) -> _FakeWS:
        fake.session = self
        return fake

    monkeypatch.setattr(GeminiLiveDuplexSession, "_create_ws_conn", _create_ws_conn)
    return fake


@llm.function_tool
async def get_weather(location: str) -> str:
    """Get the current weather for a city."""
    return "sunny"


async def _start(
    model: GeminiLiveDuplexModel, *, instructions: str = "Be brief.", tools: list[Any] | None = None
) -> GeminiLiveDuplexSession:
    session = model.session()
    await session._update_session(instructions=instructions, tools=tools or [])
    await asyncio.sleep(0.001)
    return session


async def test_create_carries_the_whole_configuration(ws: _FakeWS) -> None:
    model = GeminiLiveDuplexModel(
        api_key="key", voice="Kore", language="en-US", thinking_level="high"
    )
    session = await _start(model, tools=[get_weather, google_tools.GoogleSearch()])

    create = ws.of_type("interaction.create")[0]
    assert create["model"] == "models/gemini-live-duplex-1"
    assert create["store"] is False
    assert create["system_instruction"] == "Be brief."
    assert create["generation_config"] == {
        "speech_config": [{"voice": "Kore", "language": "en-US"}],
        "thinking_level": "high",
    }
    assert create["tools"][0]["type"] == "function"
    assert create["tools"][0]["name"] == "get_weather"
    assert create["tools"][1] == {"type": "google_search"}
    assert session.interaction_id == "int_test"
    await session.aclose()


async def test_model_name_and_defaults(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key", model="gemini-live-duplex-1"))
    create = ws.of_type("interaction.create")[0]
    assert create["model"] == "models/gemini-live-duplex-1"
    assert "generation_config" not in create
    await session.aclose()


async def test_silence_keeps_the_stream_alive(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    await asyncio.sleep(1.0)

    appends = ws.of_type("input.audio.append")
    assert 9 <= len(appends) <= 11
    assert set(base64.b64decode(appends[0]["data"])) == {0}
    await session.aclose()
    assert ws.sent[-1]["event_type"] == "interaction.disconnect"


async def test_input_audio_is_resampled_to_16k(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    frame = rtc.AudioFrame(
        data=b"\x01\x00" * 4800, sample_rate=48000, num_channels=1, samples_per_channel=4800
    )
    for _ in range(3):
        session.push_audio(frame)
    await asyncio.sleep(0.01)
    audio = [base64.b64decode(e["data"]) for e in ws.of_type("input.audio.append")]
    assert any(len(chunk) == 3200 and any(chunk) for chunk in audio)
    await session.aclose()


async def test_transcripts_and_audio_reach_the_adapter(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    events: list[tuple[str, Any]] = []
    for name in (
        "input_speech_started",
        "input_speech_stopped",
        "input_audio_transcription_completed",
        "transcript_delta",
    ):
        session.on(name, lambda ev, name=name: events.append((name, ev)))

    session._handle_event(
        {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"}
    )
    session._handle_event(
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "u1",
            "text": "hel",
            "transcription_type": "INTERIM",
        }
    )
    session._handle_event(
        {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "hello"}
    )
    session._handle_event({"event_type": "output.transcript.stop", "transcript_id": "u1"})
    session._handle_event(
        {"event_type": "output.transcript.start", "transcript_id": "m1", "source": "model"}
    )
    session._handle_event(
        {"event_type": "output.transcript.delta", "transcript_id": "m1", "text": "hi there"}
    )

    names = [name for name, _ in events]
    assert names == [
        "input_speech_started",
        "input_audio_transcription_completed",
        "input_audio_transcription_completed",
        "input_speech_stopped",
        "transcript_delta",
    ]
    final = events[2][1]
    assert final.is_final and final.transcript == "hello"
    assert events[4][1].text == "hi there"

    session._handle_event(
        {
            "event_type": "output.audio.append",
            "mime_type": "audio/pcm;rate=24000",
            "data": base64.b64encode(b"\x00\x00" * 2400).decode(),
        }
    )
    frame = await anext(aiter(session.audio_stream))
    assert frame.frame.sample_rate == 24000
    assert frame.frame.samples_per_channel == 2400
    await session.aclose()


async def test_function_call_round_trip(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"), tools=[get_weather])
    calls: list[llm.FunctionCall] = []
    session.on("function_call", calls.append)

    session._handle_event(
        {
            "event_type": "function_call",
            "call_id": "c1",
            "name": "get_weather",
            "arguments": {"location": "Paris"},
        }
    )
    assert calls[0].call_id != "c1"
    assert json.loads(calls[0].arguments) == {"location": "Paris"}
    assert session.background_work_running

    await session._append_items(
        [
            llm.FunctionCallOutput(
                call_id=calls[0].call_id, name="get_weather", output="sunny", is_error=False
            ),
            llm.ChatMessage(role="user", content=["typed text"]),
        ]
    )
    await asyncio.sleep(0.01)
    result = ws.of_type("function_result")[0]
    assert result == {
        "event_type": "function_result",
        "call_id": "c1",
        "name": "get_weather",
        "is_error": False,
        "result": {"result": "sunny"},
    }
    assert not session.background_work_running
    await session.aclose()


async def test_language_is_normalized(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key", language="en_us"))
    create = ws.of_type("interaction.create")[0]
    assert create["generation_config"]["speech_config"] == [{"language": "en-US"}]
    await session.aclose()


async def test_keepalive_never_splits_the_callers_speech(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    frame = rtc.AudioFrame(
        data=(1).to_bytes(2, "little") * 1600,
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=1600,
    )
    await asyncio.sleep(0.05)
    first = len(ws.of_type("input.audio.append"))
    session.push_audio(frame)
    for _ in range(20):
        # each 100 ms of speech arrives 80 ms late, as with network jitter
        await asyncio.sleep(0.18)
        session.push_audio(frame)
    await asyncio.sleep(0)
    speech = [base64.b64decode(e["data"]) for e in ws.of_type("input.audio.append")[first:]]
    assert len(speech) >= 21
    assert all(any(chunk) for chunk in speech), "silence was spliced into the speech"
    await session.aclose()


async def test_stereo_input_is_mixed_down(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    await asyncio.sleep(0.05)
    first = len(ws.of_type("input.audio.append"))
    # 100 ms of 24 kHz stereo: left 1000, right 3000
    left_right = (1000).to_bytes(2, "little") + (3000).to_bytes(2, "little")
    frame = rtc.AudioFrame(
        data=left_right * 2400, sample_rate=24000, num_channels=2, samples_per_channel=2400
    )
    for _ in range(3):
        session.push_audio(frame)
    await asyncio.sleep(0)
    speech = [base64.b64decode(e["data"]) for e in ws.of_type("input.audio.append")[first:]]
    samples = sum(len(chunk) for chunk in speech) // 2
    # 300 ms at 16 kHz, less up to 100 ms still buffered; read as mono it'd be twice as long
    assert 3200 <= samples <= 4800
    middle = int.from_bytes(speech[1][1600:1602], "little", signed=True)
    assert abs(middle - 2000) < 100
    await session.aclose()


async def test_buffered_speech_goes_out_when_the_caller_stops(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    await asyncio.sleep(0.05)
    first = len(ws.of_type("input.audio.append"))
    # 50 ms: half a chunk, which stays buffered until the caller's audio stops
    frame = rtc.AudioFrame(
        data=(1).to_bytes(2, "little") * 800,
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=800,
    )
    session.push_audio(frame)
    await asyncio.sleep(0.4)
    appends = [base64.b64decode(e["data"]) for e in ws.of_type("input.audio.append")[first:]]
    assert any(appends[0]), "the buffered speech goes out before the silence"
    assert len(appends[0]) == 1600
    await session.aclose()


async def test_a_stalled_connection_is_dropped_and_reconnected(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    reconnected: list[object] = []
    session.on("session_reconnected", reconnected.append)
    # the fake never answers a ping
    await asyncio.sleep(8)
    assert ws.pings >= 1
    assert reconnected
    await session.aclose()


async def test_reconnect_drops_what_the_old_interaction_was_owed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeWS(auto_create=False)

    async def _create_ws_conn(self: GeminiLiveDuplexSession) -> _FakeWS:
        fake.session = self
        return fake

    monkeypatch.setattr(GeminiLiveDuplexSession, "_create_ws_conn", _create_ws_conn)
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    # queued while the interaction does not exist yet (e.g. during an outage)
    session.send_event({"event_type": "input.audio.append", "data": "AAAA"})
    session.send_event({"event_type": "function_result", "call_id": "c1", "result": {}})
    session.send_event({"event_type": "custom.event"})

    session._drop_interaction(lost=True)
    queued = []
    while not session._msg_ch.empty():
        queued.append(session._msg_ch.recv_nowait()["event_type"])
    assert queued == ["custom.event"]
    await session.aclose()


async def test_user_turn_without_settled_text_adds_no_message(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    finals: list[llm.InputTranscriptionCompleted] = []
    stopped: list[object] = []
    session.on("input_audio_transcription_completed", finals.append)
    session.on("input_speech_stopped", stopped.append)
    session._handle_event(
        {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"}
    )
    session._handle_event(
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "u1",
            "transcription_type": "INTERIM",
            "text": "uh",
        }
    )
    session._handle_event({"event_type": "output.transcript.stop", "transcript_id": "u1"})
    assert finals == []
    assert len(stopped) == 1
    await session.aclose()


async def test_error_before_create_is_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeWS(auto_create=False)

    async def _create_ws_conn(self: GeminiLiveDuplexSession) -> _FakeWS:
        fake.session = self
        return fake

    monkeypatch.setattr(GeminiLiveDuplexSession, "_create_ws_conn", _create_ws_conn)
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    error = {"event_type": "error", "error": {"code": 403, "message": "permission denied"}}
    with pytest.raises(APIError) as exc:
        session._handle_event(error)
    assert not exc.value.retryable
    # a transient refusal is retried rather than ending the session
    unavailable = {"event_type": "error", "error": {"code": 503, "status": "UNAVAILABLE"}}
    with pytest.raises(APIError) as exc:
        session._handle_event(unavailable)
    assert exc.value.retryable

    rpc_invalid = {"event_type": "error", "error": {"code": 3, "message": "invalid argument"}}
    with pytest.raises(APIError) as exc:
        session._handle_event(rpc_invalid)
    assert not exc.value.retryable

    session._handle_event({"event_type": "interaction.created", "interaction_id": "int_test"})
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    session._handle_event(rpc_invalid)
    assert errors and errors[0].recoverable
    # a fatal error ends the interaction even once it exists
    with pytest.raises(APIError) as exc:
        session._handle_event({"event_type": "error", "error": {"status": "PERMISSION_DENIED"}})
    assert not exc.value.retryable
    await session.aclose()


async def test_interactions_that_keep_dropping_run_out_of_retries(ws: _FakeWS) -> None:
    # each new interaction is created, then stalls (the fake never answers a ping)
    model = GeminiLiveDuplexModel(
        api_key="key", conn_options=APIConnectOptions(max_retry=2, retry_interval=0.1)
    )
    session = await _start(model)
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    await asyncio.sleep(120)
    assert errors and not errors[-1].recoverable
    assert session._main_atask.done()
    await session.aclose()


async def test_failed_session_takes_no_more_input(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _create_ws_conn(self: GeminiLiveDuplexSession) -> _FakeWS:
        raise APIConnectionError("handshake failed (403)", retryable=False)

    monkeypatch.setattr(GeminiLiveDuplexSession, "_create_ws_conn", _create_ws_conn)
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    await asyncio.sleep(0.1)
    assert session._main_atask.done()
    session.send_event({"event_type": "custom.event"})
    assert session._msg_ch.closed and session._msg_ch.empty()
    # the failure was reported already; closing does not raise it again
    await session.aclose()


async def test_first_connection_retried_is_not_a_reconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeWS()
    attempts = 0

    async def _create_ws_conn(self: GeminiLiveDuplexSession) -> _FakeWS:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise APIConnectionError("connection error")
        fake.session = self
        return fake

    monkeypatch.setattr(GeminiLiveDuplexSession, "_create_ws_conn", _create_ws_conn)
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    reconnected: list[object] = []
    session.on("session_reconnected", reconnected.append)
    await asyncio.sleep(1)
    assert attempts == 2 and fake.of_type("interaction.create")
    assert reconnected == []
    await session.aclose()


async def test_default_tool_choice_is_not_warned_about(
    ws: _FakeWS, caplog: pytest.LogCaptureFixture
) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    with caplog.at_level(logging.WARNING):
        session._update_options(tool_choice=None)
        session._update_options(tool_choice="auto")
        assert "tool_choice" not in caplog.text
        session._update_options(tool_choice="required")
        assert "tool_choice" in caplog.text
    await session.aclose()


class _RefusingWS(_FakeWS):
    """Closes with 1007 instead of creating the interaction."""

    close_code = 1007

    def __init__(self) -> None:
        super().__init__(auto_create=False)
        self.connections = 0

    async def receive(self) -> aiohttp.WSMessage:
        await asyncio.sleep(0.01)
        return aiohttp.WSMessage(
            aiohttp.WSMsgType.CLOSE, 1007, "Request contains an invalid argument."
        )


async def test_a_refused_configuration_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _RefusingWS()

    async def _create_ws_conn(self: GeminiLiveDuplexSession) -> _RefusingWS:
        fake.session = self
        fake.connections += 1
        return fake

    monkeypatch.setattr(GeminiLiveDuplexSession, "_create_ws_conn", _create_ws_conn)
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    await asyncio.sleep(5)
    assert fake.connections == 1
    assert len(errors) == 1 and not errors[0].recoverable
    assert "invalid argument" in str(errors[0].error)
    await session.aclose()


class _ClosedAfterCreationWS(_FakeWS):
    """Creates the interaction, then the first connection closes with ``code``."""

    def __init__(self, code: int = 1007) -> None:
        super().__init__()
        self.connections = 0
        self.code = code

    async def receive(self) -> aiohttp.WSMessage:
        if self.connections > 1:
            await asyncio.Event().wait()
        await asyncio.sleep(0.05)
        return aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, self.code, "closed")


async def test_an_invalid_argument_close_after_creation_is_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _ClosedAfterCreationWS()

    async def _create_ws_conn(self: GeminiLiveDuplexSession) -> _ClosedAfterCreationWS:
        fake.session = self
        fake.connections += 1
        return fake

    monkeypatch.setattr(GeminiLiveDuplexSession, "_create_ws_conn", _create_ws_conn)
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    await asyncio.sleep(5)
    assert fake.connections == 2
    assert len(fake.of_type("interaction.create")) == 2
    assert all(e.recoverable for e in errors)
    await session.aclose()


async def test_a_fatal_close_after_creation_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _ClosedAfterCreationWS(code=1009)

    async def _create_ws_conn(self: GeminiLiveDuplexSession) -> _ClosedAfterCreationWS:
        fake.session = self
        fake.connections += 1
        return fake

    monkeypatch.setattr(GeminiLiveDuplexSession, "_create_ws_conn", _create_ws_conn)
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    await asyncio.sleep(5)
    assert fake.connections == 1
    assert errors and not errors[-1].recoverable
    await session.aclose()


async def test_video_frames_are_sent_as_jpeg_whatever_the_encode_format(ws: _FakeWS) -> None:
    model = GeminiLiveDuplexModel(
        api_key="key", image_encode_options=images.EncodeOptions(format="PNG")
    )
    session = await _start(model)
    frame = rtc.VideoFrame(16, 16, rtc.VideoBufferType.RGBA, bytes(16 * 16 * 4))
    await asyncio.sleep(engine._MIN_VIDEO_INTERVAL)
    session.push_video(frame)
    await asyncio.sleep(0.01)
    video = ws.of_type("input.video.append")
    assert len(video) == 1 and video[0]["mime_type"] == "image/jpeg"
    assert base64.b64decode(video[0]["data"]).startswith(b"\xff\xd8")
    await session.aclose()


async def test_interaction_id_survives_an_event_without_one(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    assert session.interaction_id == "int_test"
    session._handle_event({"event_type": "interaction.connected"})
    assert session.interaction_id == "int_test"
    await session.aclose()


async def test_output_rate_follows_the_mime_type(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    for mime in ("audio/pcm;rate=16000", "audio/pcm", "audio/pcm;rate=0"):
        session._handle_event(
            {
                "event_type": "output.audio.append",
                "mime_type": mime,
                "data": base64.b64encode(bytes(320)).decode(),
            }
        )
    stream = aiter(session.audio_stream)
    assert (await anext(stream)).frame.sample_rate == 16000
    assert (await anext(stream)).frame.sample_rate == 24000
    assert (await anext(stream)).frame.sample_rate == 24000  # rate=0 falls back
    await session.aclose()


async def test_reordered_tools_are_not_a_change(ws: _FakeWS) -> None:
    search = google_tools.GoogleSearch()
    session = await _start(GeminiLiveDuplexModel(api_key="key"), tools=[get_weather, search])
    await session._update_tools([search, get_weather])
    await session.aclose()


def _output_frame(rms: float, duration: float = 0.1) -> rtc.AudioFrame:
    samples = int(24000 * duration)
    level = round(rms * 32768)
    data = np.tile(np.array([-level, level], dtype=np.int16), samples // 2)
    return rtc.AudioFrame(data.tobytes(), 24000, 1, samples)


def _gate_states(gate: llm.AudioGate, rms: float, seconds: float) -> list[bool]:
    return [gate.update(_output_frame(rms)) for _ in range(round(seconds * 10))]


def test_gate_closes_on_the_models_silence_after_opening_on_zeros() -> None:
    # the model opens with digital zeros, then streams faint noise between turns; a gate that
    # learned the zeros as its floor would read that noise as one reply that never ends
    gate = GeminiLiveDuplexModel(api_key="k").audio_gate()
    assert gate is not None
    assert not any(_gate_states(gate, 0.0, 1.0))
    assert not any(_gate_states(gate, 0.0007, 1.0))
    assert all(_gate_states(gate, 0.05, 0.5))
    assert not _gate_states(gate, 0.0007, 1.0)[-1]


def test_api_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError):
        GeminiLiveDuplexModel()
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert GeminiLiveDuplexModel()._opts.api_key == "from-env"


async def test_user_source_is_matched_in_any_case(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    started: list[object] = []
    deltas: list[object] = []
    session.on("input_speech_started", started.append)
    session.on("transcript_delta", deltas.append)
    session._handle_event(
        {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "USER"}
    )
    session._handle_event(
        {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "hi"}
    )
    assert len(started) == 1 and deltas == []
    await session.aclose()


async def test_a_new_user_turn_ends_the_open_one(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    started: list[object] = []
    stopped: list[object] = []
    session.on("input_speech_started", started.append)
    session.on("input_speech_stopped", stopped.append)
    for transcript_id in ("u1", "u1", "u2"):
        session._handle_event(
            {
                "event_type": "output.transcript.start",
                "transcript_id": transcript_id,
                "source": "user",
            }
        )
    assert len(started) == 3 and len(stopped) == 2
    await session.aclose()


async def test_a_lost_interaction_settles_turns_and_calls_at_once(
    ws: _FakeWS, caplog: pytest.LogCaptureFixture
) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"), tools=[get_weather])
    stopped: list[object] = []
    calls: list[llm.FunctionCall] = []
    session.on("input_speech_stopped", stopped.append)
    session.on("function_call", calls.append)
    session._handle_event(
        {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"}
    )
    session._handle_event(
        {"event_type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": {}}
    )
    session._drop_interaction(lost=True)
    assert len(stopped) == 1
    assert not session.background_work_running

    with caplog.at_level(logging.WARNING):
        await session._append_items(
            [
                llm.FunctionCallOutput(
                    call_id=calls[0].call_id, name="get_weather", output="x", is_error=False
                )
            ]
        )
    assert "lost to a reconnect" in caplog.text
    assert "accepts no context" not in caplog.text
    await session.aclose()


async def test_a_timed_out_create_is_not_a_reconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeWS(auto_create=False)

    async def _create_ws_conn(self: GeminiLiveDuplexSession) -> _FakeWS:
        fake.session = self
        return fake

    monkeypatch.setattr(GeminiLiveDuplexSession, "_create_ws_conn", _create_ws_conn)
    # shorter than the liveness timeout, so the create timeout is what ends the first attempt
    monkeypatch.setattr(engine, "_CREATE_TIMEOUT", 2.0)
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    reconnected: list[object] = []
    errors: list[llm.RealtimeModelError] = []
    session.on("session_reconnected", reconnected.append)
    session.on("error", errors.append)
    fake.auto_create = True
    await asyncio.sleep(4)
    assert len(fake.of_type("interaction.create")) == 2
    assert "interaction was not created" in str(errors[0].error)
    assert session.interaction_id == "int_test"
    assert reconnected == []
    await session.aclose()


async def test_closing_does_not_wait_out_a_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _create_ws_conn(self: GeminiLiveDuplexSession) -> _FakeWS:
        raise APIConnectionError("connection error")

    monkeypatch.setattr(GeminiLiveDuplexSession, "_create_ws_conn", _create_ws_conn)
    model = GeminiLiveDuplexModel(
        api_key="key", conn_options=APIConnectOptions(max_retry=5, retry_interval=30)
    )
    session = await _start(model)
    await asyncio.sleep(0.1)
    loop = asyncio.get_running_loop()
    started = loop.time()
    await session.aclose()
    assert loop.time() - started < 1


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ('{"temp": 20}', {"temp": 20}),
        ("1.10", {"result": "1.10"}),
        ("true", {"result": "true"}),
        ("NaN", {"result": "NaN"}),
        ('{"temp": NaN}', {"result": '{"temp": NaN}'}),
        ("sunny", {"result": "sunny"}),
    ],
)
def test_tool_output_keeps_its_text(output: str, expected: dict[str, Any]) -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _to_result

    assert _to_result(output) == expected


async def test_unsupported_language_and_search_options_are_warned(
    ws: _FakeWS, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        GeminiLiveDuplexModel(api_key="key", language="en-US")
        assert "supports en-US only" not in caplog.text
        GeminiLiveDuplexModel(api_key="key", language="fr")
        assert "supports en-US only" in caplog.text
        search = google_tools.GoogleSearch(exclude_domains=["example.com"])
        session = await _start(GeminiLiveDuplexModel(api_key="key"), tools=[search])
        assert "without its options" in caplog.text
    assert ws.of_type("interaction.create")[0]["tools"] == [{"type": "google_search"}]
    await session.aclose()


async def test_a_closed_http_session_is_not_reused() -> None:
    model = GeminiLiveDuplexModel(api_key="key")
    first = model._ensure_http_session()
    await model.aclose()
    assert first.closed
    second = model._ensure_http_session()
    assert second is not first and not second.closed
    await model.aclose()


async def test_only_lost_access_ends_a_live_interaction(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    non_auth = [
        {"code": 3, "message": "bad frame"},
        {"status": "FAILED_PRECONDITION"},
        {"status": "NOT_FOUND"},
        {"code": 14},
        {"code": 503},
        {"code": 429},
        {"message": "unknown"},
    ]
    for error in non_auth:
        session._handle_event({"event_type": "error", "error": error})
    assert len(errors) == len(non_auth) and all(e.recoverable for e in errors)
    with pytest.raises(APIError) as exc:
        session._handle_event({"event_type": "error", "error": {"code": 16}})
    assert not exc.value.retryable
    await session.aclose()


async def test_status_updates_do_not_end_the_interaction(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    for status in ("in_progress", "IDLE", "failed", "completed"):
        session._handle_event({"event_type": "interaction.status_update", "status": status})
    assert not session._main_atask.done()
    await session.aclose()


class _Color(str, enum.Enum):
    RED = "red"
    BLUE = "blue"


class _Address(BaseModel):
    title: str
    city: str


@llm.function_tool
async def ship(color: _Color, address: _Address) -> str:
    """Ship something."""
    return "ok"


def test_tool_parameters_are_inlined_without_titles() -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _build_tools

    params = _build_tools([ship])[0]["parameters"]
    dumped = json.dumps(params)
    assert "$ref" not in dumped and "$defs" not in dumped
    assert '"title": {' in dumped and '"title": "' not in dumped
    assert params["properties"]["color"]["enum"] == ["red", "blue"]
    assert set(params["properties"]["address"]["properties"]) == {"title", "city"}


async def test_a_reused_call_id_is_not_answered_by_a_lost_result(
    ws: _FakeWS, caplog: pytest.LogCaptureFixture
) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"), tools=[get_weather])
    calls: list[llm.FunctionCall] = []
    session.on("function_call", calls.append)
    call = {"event_type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": {}}
    session._handle_event(call)
    session._drop_interaction(lost=True)
    session._handle_event(call)
    old, new = calls
    assert old.call_id != new.call_id

    with caplog.at_level(logging.WARNING):
        await session._append_items(
            [
                llm.FunctionCallOutput(
                    call_id=old.call_id, name="get_weather", output="old", is_error=False
                ),
                llm.FunctionCallOutput(
                    call_id=new.call_id, name="get_weather", output="new", is_error=False
                ),
            ]
        )
    await asyncio.sleep(0.01)
    assert "lost to a reconnect" in caplog.text
    results = ws.of_type("function_result")
    assert len(results) == 1
    assert results[0]["call_id"] == "c1" and results[0]["result"] == {"result": "new"}
    await session.aclose()


async def test_a_queued_result_lost_to_a_drop_is_reported(
    ws: _FakeWS, caplog: pytest.LogCaptureFixture
) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"), tools=[get_weather])
    calls: list[llm.FunctionCall] = []
    session.on("function_call", calls.append)
    session._handle_event(
        {"event_type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": {}}
    )
    await session._append_items(
        [
            llm.FunctionCallOutput(
                call_id=calls[0].call_id, name="get_weather", output="x", is_error=False
            )
        ]
    )
    with caplog.at_level(logging.WARNING):
        session._drop_interaction(lost=True)
    assert "lost to a reconnect" in caplog.text
    assert session._msg_ch.empty() or all(
        e["event_type"] != "function_result" for e in list(session._msg_ch._queue)
    )
    await session.aclose()


async def test_reconnected_is_emitted_when_the_new_interaction_exists(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    reconnected: list[object] = []
    session.on("session_reconnected", reconnected.append)
    session._reconnecting = True
    assert reconnected == []
    session._handle_event({"event_type": "interaction.created", "interaction_id": "int_2"})
    session._handle_event({"event_type": "interaction.created", "interaction_id": "int_2"})
    assert len(reconnected) == 1 and session.interaction_id == "int_2"
    await session.aclose()


async def test_no_caller_input_goes_out_after_close(ws: _FakeWS) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    frame = rtc.AudioFrame(
        data=b"\x01\x00" * 1600, sample_rate=16000, num_channels=1, samples_per_channel=1600
    )
    before = len(ws.of_type("input.audio.append"))
    session.push_audio(frame)
    await session.aclose()
    session.push_audio(frame)
    assert session._msg_ch.empty()
    assert len(ws.of_type("input.audio.append")) == before
    assert ws.sent[-1]["event_type"] == "interaction.disconnect"


def test_schema_literals_and_draft07_refs_are_kept() -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_schema

    schema = {
        "type": "object",
        "title": "Args",
        "properties": {
            "title": {"type": "string", "title": "Title", "default": {"title": "x"}},
            "default": {"$ref": "#/definitions/Mode"},
            "mode": {"type": "string", "enum": ["title"], "examples": [{"title": "t"}]},
        },
        "definitions": {"Mode": {"title": "Mode", "type": "string", "const": "fast"}},
    }
    assert _portable_schema(schema) == {
        "type": "object",
        "properties": {
            "title": {"type": "string", "default": {"title": "x"}},
            "default": {"type": "string", "const": "fast"},
            "mode": {"type": "string", "enum": ["title"], "examples": [{"title": "t"}]},
        },
    }


async def test_results_at_close_are_discarded_without_reconnect_wording(
    ws: _FakeWS, caplog: pytest.LogCaptureFixture
) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"), tools=[get_weather])
    calls: list[llm.FunctionCall] = []
    session.on("function_call", calls.append)
    session._handle_event(
        {"event_type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": {}}
    )
    result = llm.FunctionCallOutput(
        call_id=calls[0].call_id, name="get_weather", output="x", is_error=False
    )
    with caplog.at_level(logging.DEBUG, logger="livekit.agents"):
        await session._append_items([result])
        await session.aclose()
        await session._append_items([result])
    assert "lost to a reconnect" not in caplog.text
    assert "accepts no context" not in caplog.text
    assert session._calls == {}


async def test_a_result_whose_send_failed_is_reported_lost(
    ws: _FakeWS, caplog: pytest.LogCaptureFixture
) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    session._unsent_result = {"event_type": "function_result", "call_id": "c9", "name": "f"}
    with caplog.at_level(logging.WARNING):
        session._drop_interaction(lost=True)
    assert "lost to a reconnect" in caplog.text
    assert session._unsent_result is None
    await session.aclose()


async def test_lost_calls_are_bounded_oldest_first(ws: _FakeWS) -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _MAX_LOST_CALLS

    session = await _start(GeminiLiveDuplexModel(api_key="key"), tools=[get_weather])
    calls: list[llm.FunctionCall] = []
    session.on("function_call", calls.append)
    for i in range(_MAX_LOST_CALLS + 4):
        session._handle_event(
            {"event_type": "function_call", "call_id": f"c{i}", "name": "get_weather"}
        )
        session._drop_interaction(lost=True)
    assert list(session._calls) == [c.call_id for c in calls[4:]]
    await session.aclose()


async def test_tool_warnings_are_logged_once(ws: _FakeWS, caplog: pytest.LogCaptureFixture) -> None:
    session = await _start(
        GeminiLiveDuplexModel(api_key="key"),
        tools=[google_tools.GoogleSearch(exclude_domains=["example.com"])],
    )
    assert "without its options" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        session._create_event()
    assert "without its options" not in caplog.text
    await session.aclose()


class _StuckWS(_FakeWS):
    """Takes the first send after create and never returns from it."""

    async def send_str(self, data: str) -> None:
        await super().send_str(data)
        if json.loads(data)["event_type"] != "interaction.create":
            await asyncio.Event().wait()


async def test_close_is_bounded_when_a_send_is_stuck(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _StuckWS()

    async def _create_ws_conn(self: GeminiLiveDuplexSession) -> _StuckWS:
        fake.session = self
        return fake

    monkeypatch.setattr(GeminiLiveDuplexSession, "_create_ws_conn", _create_ws_conn)
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    await asyncio.sleep(0.5)
    loop = asyncio.get_running_loop()
    started = loop.time()
    await session.aclose()
    assert session._main_atask.done()
    assert loop.time() - started <= 3


async def test_a_socket_connected_as_the_session_closes_is_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeWS()
    closed = asyncio.Event()
    connected = asyncio.Event()

    async def _close() -> None:
        closed.set()

    fake.close = _close  # type: ignore[method-assign]

    async def _create_ws_conn(self: GeminiLiveDuplexSession) -> _FakeWS:
        await asyncio.sleep(1)
        connected.set()
        return fake

    monkeypatch.setattr(GeminiLiveDuplexSession, "_create_ws_conn", _create_ws_conn)
    session = await _start(GeminiLiveDuplexModel(api_key="key"))
    await connected.wait()
    # the connect has finished but the main task has not resumed from it yet
    session._main_atask.cancel()
    await asyncio.wait([session._main_atask])
    assert closed.is_set()
    await session.aclose()


class _Cat(BaseModel):
    kind: Literal["cat"]
    lives: int


class _Dog(BaseModel):
    kind: Literal["dog"]
    good: bool


@llm.function_tool
async def adopt(pet: Annotated[Union[_Cat, _Dog], Field(discriminator="kind")]) -> str:  # noqa: UP007
    """Adopt a pet."""
    return "ok"


def test_discriminated_union_has_no_dangling_refs() -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _build_tools

    params = _build_tools([adopt])[0]["parameters"]
    dumped = json.dumps(params)
    assert "$ref" not in dumped and "$defs" not in dumped and "discriminator" not in dumped
    variants = params["properties"]["pet"]["oneOf"]
    assert {v["properties"]["kind"]["const"] for v in variants} == {"cat", "dog"}


class _ResultStallingWS(_FakeWS):
    """Never finishes sending a function_result, or the goodbye, when told to."""

    def __init__(self, *, stall: set[str]) -> None:
        super().__init__()
        self.stall = stall

    async def send_str(self, data: str) -> None:
        await super().send_str(data)
        if json.loads(data)["event_type"] in self.stall:
            await asyncio.Event().wait()


def _use(monkeypatch: pytest.MonkeyPatch, fake: _FakeWS) -> None:
    async def _create_ws_conn(self: GeminiLiveDuplexSession) -> _FakeWS:
        fake.session = self
        return fake

    monkeypatch.setattr(GeminiLiveDuplexSession, "_create_ws_conn", _create_ws_conn)


async def test_a_failure_that_will_not_be_retried_is_not_a_reconnect(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake = _ResultStallingWS(stall={"function_result"})
    _use(monkeypatch, fake)
    session = await _start(
        GeminiLiveDuplexModel(api_key="key", conn_options=APIConnectOptions(max_retry=0)),
        tools=[get_weather],
    )
    calls: list[llm.FunctionCall] = []
    session.on("function_call", calls.append)
    for call_id in ("c1", "c2"):
        session._handle_event(
            {"event_type": "function_call", "call_id": call_id, "name": "get_weather"}
        )
    # c1's result is still being sent when the interaction fails; c2's arrives after
    await session._append_items(
        [
            llm.FunctionCallOutput(
                call_id=calls[0].call_id, name="get_weather", output="x", is_error=False
            )
        ]
    )
    with caplog.at_level(logging.DEBUG, logger="livekit.agents"):
        # the fake never answers a ping, so the liveness check ends the interaction
        await asyncio.sleep(8)
        assert session._main_atask.done()
        await session._append_items(
            [
                llm.FunctionCallOutput(
                    call_id=calls[1].call_id, name="get_weather", output="y", is_error=False
                )
            ]
        )
    assert not session._reconnecting
    assert "lost to a reconnect" not in caplog.text
    assert "accepts no context" not in caplog.text
    closed = {
        (getattr(r, "call_id", None), getattr(r, "server_call_id", None))
        for r in caplog.records
        if "the session is closed" in r.getMessage()
    }
    assert closed == {(calls[0].call_id, "c1"), (calls[1].call_id, "c2")}
    await session.aclose()


async def test_a_result_at_close_wants_no_reply_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake = _ResultStallingWS(stall={"interaction.disconnect"})
    _use(monkeypatch, fake)
    session = await _start(GeminiLiveDuplexModel(api_key="key"), tools=[get_weather])
    calls: list[llm.FunctionCall] = []
    session.on("function_call", calls.append)
    session._handle_event({"event_type": "function_call", "call_id": "c1", "name": "get_weather"})
    closing = asyncio.create_task(session.aclose())
    await asyncio.sleep(0.5)
    # closing, but the graceful goodbye still holds the interaction open
    assert session._msg_ch.closed and not session._main_atask.done()
    assert calls[0].call_id in session._calls
    with caplog.at_level(logging.WARNING):
        await session._append_items(
            [
                llm.FunctionCallOutput(
                    call_id=calls[0].call_id,
                    name="get_weather",
                    output="x",
                    is_error=False,
                    reply_required=False,
                )
            ]
        )
    await closing
    assert "wants no reply" not in caplog.text
    assert fake.of_type("function_result") == []


def test_boolean_schemas_pass_through() -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_schema

    schema = {
        "type": "object",
        "properties": {
            "strict": {"$ref": "#/$defs/Closed"},
            "anything": {"$ref": "#/$defs/Open"},
            "extra": {"type": "object", "additionalProperties": False},
        },
        "$defs": {"Closed": False, "Open": True},
    }
    assert _portable_schema(schema) == {
        "type": "object",
        "properties": {
            "strict": False,
            "anything": True,
            "extra": {"type": "object", "additionalProperties": False},
        },
    }


def test_refs_resolve_any_local_pointer_and_let_siblings_win() -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_schema

    schema = {
        "type": "object",
        "properties": {
            # a field inside a definition, with an escaped key
            "b": {"$ref": "#/$defs/A/properties/b~1c"},
            # siblings that do not overlap are merged
            "n": {"$ref": "#/$defs/N", "description": "how many"},
            # overlapping siblings win over the referenced schema
            "m": {"$ref": "#/$defs/N", "maximum": 5},
            "anchor": {"$ref": "#Anchor"},
            "ext": {"$ref": "https://example.com/schema.json", "type": "string"},
            "gone": {"$ref": "#/$defs/Missing"},
        },
        "$defs": {
            "A": {"type": "object", "properties": {"b/c": {"type": "integer", "minimum": 1}}},
            "N": {"type": "integer", "maximum": 10},
        },
    }
    assert _portable_schema(schema)["properties"] == {
        "b": {"type": "integer", "minimum": 1},
        "n": {"type": "integer", "maximum": 10, "description": "how many"},
        "m": {"type": "integer", "maximum": 5},
        "anchor": {},
        "ext": {"type": "string"},
        "gone": {},
    }


async def test_a_result_two_interactions_old_never_answers_a_reused_call_id(
    ws: _FakeWS, caplog: pytest.LogCaptureFixture
) -> None:
    session = await _start(GeminiLiveDuplexModel(api_key="key"), tools=[get_weather])
    calls: list[llm.FunctionCall] = []
    session.on("function_call", calls.append)
    call = {"event_type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": {}}
    session._handle_event(call)
    session._drop_interaction(lost=True)
    session._handle_event(call)
    session._drop_interaction(lost=True)
    session._handle_event(call)
    first, second, third = calls
    assert len({first.call_id, second.call_id, third.call_id}) == 3

    with caplog.at_level(logging.WARNING):
        await session._append_items(
            [
                llm.FunctionCallOutput(
                    call_id=c.call_id, name="get_weather", output=out, is_error=False
                )
                for c, out in ((first, "first"), (second, "second"), (third, "third"))
            ]
        )
    await asyncio.sleep(0.01)
    results = ws.of_type("function_result")
    assert results == [
        {
            "event_type": "function_result",
            "call_id": "c1",
            "name": "get_weather",
            "is_error": False,
            "result": {"result": "third"},
        }
    ]
    assert caplog.text.count("lost to a reconnect") == 2
    assert "accepts no context" not in caplog.text
    await session.aclose()


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "#/$defs/Flag", "$defs": {"Flag": False}},
        {"$ref": "#/$defs/Name", "$defs": {"Name": {"type": "string"}}},
    ],
)
def test_top_level_parameters_are_always_an_object(schema: dict[str, Any]) -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_parameters

    assert _portable_parameters(schema, "f", True) == {"type": "object", "properties": {}}


def test_top_level_ref_to_an_object_is_inlined() -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_parameters

    schema = {
        "$ref": "#/$defs/Args",
        "$defs": {"Args": {"properties": {"city": {"type": "string"}}}},
    }
    assert _portable_parameters(schema, "f", True) == {
        "type": "object",
        "properties": {"city": {"type": "string"}},
    }


def test_a_recursive_model_keeps_all_its_properties() -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_parameters

    schema = {
        "$ref": "#/$defs/Node",
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "value": {"type": "integer"},
                    "label": {"type": "string", "enum": ["a", "b"]},
                    "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}},
                },
                "required": ["value"],
            }
        },
    }
    assert _portable_parameters(schema, "f", True) == {
        "type": "object",
        "properties": {
            "value": {"type": "integer"},
            "label": {"type": "string", "enum": ["a", "b"]},
            "children": {"type": "array", "items": {}},
        },
        "required": ["value"],
    }


def test_a_definition_used_twice_is_typed_in_both_places() -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_parameters

    address = {"type": "object", "properties": {"city": {"type": "string"}}}
    schema = {
        "type": "object",
        "properties": {
            "origin": {"$ref": "#/$defs/Address"},
            "destination": {"$ref": "#/$defs/Address", "description": "where to"},
        },
        "$defs": {"Address": address},
    }
    properties = _portable_parameters(schema, "f", True)["properties"]
    assert properties["origin"] == address
    assert properties["destination"] == {**address, "description": "where to"}


def test_a_schema_too_large_to_inline_is_sent_as_defined(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import time

    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_parameters

    # each definition refers to the next twice: inlined, 2^18 copies of the last, within the
    # depth limit
    n = 18
    defs: dict[str, Any] = {
        f"D{i}": {
            "type": "object",
            "properties": {
                "a": {"$ref": f"#/$defs/D{i + 1}"},
                "b": {"$ref": f"#/$defs/D{i + 1}"},
            },
        }
        for i in range(n)
    }
    defs[f"D{n}"] = {"type": "string", "enum": ["x" * 100]}
    schema = {"type": "object", "properties": {"root": {"$ref": "#/$defs/D0"}}, "$defs": defs}
    started = time.perf_counter()
    with caplog.at_level(logging.WARNING):
        result = _portable_parameters(schema, "fan_out", True)
    assert time.perf_counter() - started < 0.1
    assert result is schema
    assert "too large to inline" in caplog.text


async def test_earlier_tool_history_is_ordinary_context(
    ws: _FakeWS, caplog: pytest.LogCaptureFixture
) -> None:
    model = GeminiLiveDuplexModel(api_key="key")
    session = model.session()
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.insert(llm.FunctionCall(call_id="h1", name="get_weather", arguments="{}"))
    chat_ctx.insert(
        llm.FunctionCallOutput(call_id="h1", name="get_weather", output="rain", is_error=False)
    )
    with caplog.at_level(logging.WARNING):
        await session._update_session(instructions="hi", chat_ctx=chat_ctx, tools=[get_weather])
        await asyncio.sleep(0.001)
        await session._append_items(
            [llm.FunctionCallOutput(call_id="h2", name="get_weather", output="x", is_error=False)]
        )
    assert "lost to a reconnect" not in caplog.text
    assert "accepts no context" in caplog.text
    await session.aclose()


def test_an_oversized_top_level_ref_is_still_sent_as_an_object() -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_parameters

    n = 40
    defs: dict[str, Any] = {
        f"D{i}": {
            "type": "object",
            "properties": {"a": {"$ref": f"#/$defs/D{i + 1}"}, "b": {"$ref": f"#/$defs/D{i + 1}"}},
        }
        for i in range(n)
    }
    defs[f"D{n}"] = {"type": "string"}
    schema = {"$ref": "#/$defs/D0", "$defs": defs}
    result = _portable_parameters(schema, "f", False)
    assert result == {**schema, "type": "object"}


def test_a_cyclic_uncacheable_fan_out_falls_back_fast(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import time

    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_parameters

    # every D_i refers to D_{i+1} twice and back to A, so no expansion can be reused; A lists
    # D1 in 400 properties and a 400-wide anyOf. Expanding every entry before checking the
    # size, as before, would walk millions of nodes
    k, width = 10, 400
    defs: dict[str, Any] = {
        f"D{i}": {
            "type": "object",
            "properties": {
                "a": {"$ref": f"#/$defs/D{i + 1}"},
                "b": {"$ref": f"#/$defs/D{i + 1}"},
                "up": {"$ref": "#/$defs/A"},
            },
        }
        for i in range(1, k)
    }
    defs[f"D{k}"] = {"type": "string"}
    defs["A"] = {
        "type": "object",
        "properties": {f"f{j}": {"$ref": "#/$defs/D1"} for j in range(width)},
        "anyOf": [{"$ref": "#/$defs/D1"} for _ in range(width)],
    }
    schema = {"type": "object", "properties": {"root": {"$ref": "#/$defs/A"}}, "$defs": defs}
    monkeypatch.setattr(engine, "_MAX_INLINED_SCHEMA_UNITS", 10_000)
    started = time.perf_counter()
    with caplog.at_level(logging.WARNING):
        result = _portable_parameters(schema, "cyclic", True)
    assert time.perf_counter() - started < 0.1
    assert result is schema
    assert "too large to inline" in caplog.text


def test_a_wide_list_of_consts_is_inlined_fast() -> None:
    import time

    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_parameters

    schema = {
        "type": "object",
        "properties": {"code": {"$ref": "#/$defs/Code"}},
        "$defs": {"Code": {"anyOf": [{"const": i} for i in range(10_000)]}},
    }
    started = time.perf_counter()
    result = _portable_parameters(schema, "f", True)
    assert time.perf_counter() - started < 0.1
    assert len(result["properties"]["code"]["anyOf"]) == 10_000
    assert "$defs" not in result


def test_a_schema_nested_too_deep_is_sent_as_defined(caplog: pytest.LogCaptureFixture) -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_parameters

    n = 100
    defs: dict[str, Any] = {
        f"D{i}": {"type": "object", "properties": {"next": {"$ref": f"#/$defs/D{i + 1}"}}}
        for i in range(n)
    }
    defs[f"D{n}"] = {"type": "string"}
    schema = {"type": "object", "properties": {"root": {"$ref": "#/$defs/D0"}}, "$defs": defs}
    with caplog.at_level(logging.WARNING):
        result = _portable_parameters(schema, "deep", True)
    assert result is schema
    assert "nested too deep to inline" in caplog.text
    assert "too large" not in caplog.text


def test_a_nullable_object_root_keeps_its_properties() -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_parameters

    schema = {
        "type": ["object", "null"],
        "properties": {"city": {"$ref": "#/$defs/City"}},
        "$defs": {"City": {"type": "string"}},
    }
    assert _portable_parameters(schema, "f", True) == {
        "type": ["object", "null"],
        "properties": {"city": {"type": "string"}},
    }


@pytest.mark.parametrize("part", ["\u00b2", "\u0660", "\uff10", "00", "01"])
def test_only_rfc6901_array_indexes_are_followed(part: str) -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_parameters

    schema = {
        "type": "object",
        "properties": {"x": {"$ref": f"#/$defs/L/{part}"}, "y": {"$ref": "#/$defs/L/1"}},
        "$defs": {"L": [{"type": "string"}, {"type": "integer"}]},
    }
    assert _portable_parameters(schema, "f", True) == {
        "type": "object",
        "properties": {"x": {}, "y": {"type": "integer"}},
    }


def _chain(n: int, mid: int | None = None) -> dict[str, Any]:
    defs: dict[str, Any] = {
        f"D{i}": {"type": "object", "properties": {"next": {"$ref": f"#/$defs/D{i + 1}"}}}
        for i in range(n)
    }
    defs[f"D{n}"] = {"type": "string"}
    properties: dict[str, Any] = {}
    if mid is not None:
        properties["mid"] = {"$ref": f"#/$defs/D{mid}"}
    properties["root"] = {"$ref": "#/$defs/D0"}
    return {"type": "object", "properties": properties, "$defs": defs}


@pytest.mark.parametrize("mid", [None, 30])
def test_a_reused_expansion_counts_toward_the_depth_limit(
    mid: int | None, caplog: pytest.LogCaptureFixture
) -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_parameters

    schema = _chain(60, mid)
    with caplog.at_level(logging.WARNING):
        result = _portable_parameters(schema, "deep", True)
    assert result is schema
    assert "nested too deep to inline" in caplog.text


def test_the_order_of_references_does_not_change_the_outcome() -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_parameters

    for mid in (None, 15):
        schema = _chain(30, mid)
        result = _portable_parameters(schema, "f", True)
        assert result is not schema and "$defs" not in result
        assert result["properties"]["root"]["properties"]["next"]["type"] == "object"


def test_a_long_items_chain_falls_back_and_serializes() -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _build_tools

    n = 1200
    defs: dict[str, Any] = {
        f"D{i}": {"type": "array", "items": {"$ref": f"#/$defs/D{i + 1}"}} for i in range(n)
    }
    defs[f"D{n}"] = {"type": "string"}
    schema = {"type": "object", "properties": {"root": {"$ref": "#/$defs/D0"}}, "$defs": defs}
    tool = llm.function_tool(
        raw_schema={"type": "function", "name": "deep", "parameters": schema},
    )(lambda raw_arguments: None)
    [built] = _build_tools([tool])
    assert built["parameters"] is schema
    json.dumps(built)


def test_percent_encoded_refs_are_decoded_before_the_pointer() -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _portable_parameters

    schema = {
        "type": "object",
        "properties": {
            "space": {"$ref": "#/$defs/a%20b"},
            "percent": {"$ref": "#/$defs/50%25"},
            "accent": {"$ref": "#/$defs/caf%C3%A9"},
            "slash": {"$ref": "#/$defs/x~1y"},
        },
        "$defs": {
            "a b": {"type": "string"},
            "50%": {"type": "integer"},
            "café": {"type": "boolean"},
            "x/y": {"type": "number"},
        },
    }
    assert _portable_parameters(schema, "f", True)["properties"] == {
        "space": {"type": "string"},
        "percent": {"type": "integer"},
        "accent": {"type": "boolean"},
        "slash": {"type": "number"},
    }


def test_long_text_counts_toward_the_size_limit(caplog: pytest.LogCaptureFixture) -> None:
    from livekit.agents.llm._realtime.gemini_live_duplex import _build_tools

    # a 4 KB description reached 2^10 times: about 4 MB once inlined
    n = 10
    defs: dict[str, Any] = {
        f"D{i}": {
            "type": "object",
            "properties": {"a": {"$ref": f"#/$defs/D{i + 1}"}, "b": {"$ref": f"#/$defs/D{i + 1}"}},
        }
        for i in range(n)
    }
    defs[f"D{n}"] = {"type": "string", "description": "x" * 4096}
    schema = {"type": "object", "properties": {"root": {"$ref": "#/$defs/D0"}}, "$defs": defs}
    tool = llm.function_tool(
        raw_schema={"type": "function", "name": "wordy", "parameters": schema},
    )(lambda raw_arguments: None)
    with caplog.at_level(logging.WARNING):
        [built] = _build_tools([tool])
    assert built["parameters"] is schema
    assert "too large to inline" in caplog.text
    assert len(json.dumps(built)) < 100_000


@asynccontextmanager
async def _websocket(
    ws: _FakeWS,
    *,
    pause_after_inactivity: float | None = 0.2,
    conn_options: APIConnectOptions | None = None,
    **config: Any,
) -> AsyncIterator[tuple[llm.RealtimeSession, GeminiLiveDuplexSession]]:
    options = conn_options or APIConnectOptions(retry_interval=0)
    model = GeminiLiveDuplexModel(api_key="key", conn_options=options)
    rt = llm.DuplexRealtimeAdapter(model, pause_after_inactivity=pause_after_inactivity).session()
    try:
        await rt._update_session(**config)
        await asyncio.sleep(0.01)
        raw = ws.session
        assert raw
        if raw._duplex_idle:
            raw._duplex_idle.set_vad_available(True)
        yield rt, raw
    finally:
        await rt.aclose()
        await model.aclose()


@pytest.mark.parametrize(
    "status, finish",
    [
        ("in_progress", {"event_type": "interaction.status_update", "status": "idle"}),
        ("requires_action", {"event_type": "interaction.completed"}),
        ("in_progress", {"event_type": "interaction.cancelled"}),
        ("in_progress", ConnectionError()),
    ],
    ids=["idle", "completed", "cancelled", "reconnect"],
)
async def test_idle_waits_for_gemini_to_finish_work(
    ws: _FakeWS, status: str, finish: dict[str, Any] | Exception
) -> None:
    async with _websocket(ws):
        ws.incoming.put_nowait({"event_type": "interaction.status_update", "status": status})
        ws.incoming.put_nowait({"event_type": "interaction.status_update", "usage": {}})
        await asyncio.sleep(0.35)
        assert not ws.of_type("interaction.disconnect")
        ws.incoming.put_nowait(finish)
        await asyncio.sleep(0.1)
        assert not ws.of_type("interaction.disconnect")
        await asyncio.sleep(0.25)
        assert ws.of_type("interaction.disconnect")


async def test_idle_flushes_a_partial_packet_before_disconnect(ws: _FakeWS) -> None:
    async with _websocket(ws, pause_after_inactivity=0.05) as (rt, _):
        # The deadline comes before the next keepalive can flush the last half packet.
        pcm = b"\x01\x00" * 800
        rt.push_audio(rtc.AudioFrame(pcm, 16000, 1, 800))
        await asyncio.sleep(0.4)
        assert ws.of_type("interaction.disconnect")
        audio = [base64.b64decode(e["data"]) for e in ws.of_type("input.audio.append")]
        assert [chunk for chunk in audio if any(chunk)] == [pcm]


async def test_clear_keeps_committed_audio_before_the_sender_runs(ws: _FakeWS) -> None:
    async with _websocket(ws, pause_after_inactivity=1) as (rt, _):
        first = len(ws.of_type("input.audio.append"))
        # Identical partial packets must be kept through the second commit.
        pcm = b"\x01\x00" * 4000
        for _ in range(2):
            rt.push_audio(rtc.AudioFrame(pcm, 16000, 1, 4000))
            rt.commit_audio()
        rt.push_audio(rtc.AudioFrame(b"\x02\x00" * 7200, 16000, 1, 7200))
        rt.clear_audio()
        # Keepalive silence is not due until the committed audio runs out.
        await asyncio.sleep(0.3)
        audio = ws.of_type("input.audio.append")[first:]
        assert b"".join(base64.b64decode(e["data"]) for e in audio) == pcm * 2
        await asyncio.sleep(0.4)
        assert not any(base64.b64decode(ws.of_type("input.audio.append")[-1]["data"]))


async def test_cleared_input_does_not_delay_pause_behind_a_stalled_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _ResultStallingWS(stall={"interaction.update"})
    _use(monkeypatch, ws)
    async with _websocket(ws) as (rt, _):
        await rt.update_tools([adopt])
        await asyncio.sleep(0.05)
        assert ws.of_type("interaction.update")
        rt.push_audio(rtc.AudioFrame(b"\x01\x00" * 800, 16000, 1, 800))
        rt.clear_audio()
        await asyncio.sleep(0.3)
        assert ws.of_type("interaction.disconnect")


async def test_idle_final_usage_reaches_raw_events_and_metrics(ws: _FakeWS) -> None:
    async with _websocket(ws) as (_, raw):
        events: list[dict[str, Any]] = []
        reports: list[float] = []
        raw.on("gemini_server_event_received", events.append)
        raw.on("metrics_collected", lambda ev: reports.append(ev.session_duration))
        ws.incoming.put_nowait(
            {"event_type": "interaction.status_update", "usage": {"total_audio_seconds": 3}}
        )
        ws.on_disconnect = {
            "event_type": "interaction.completed",
            "usage": {"total_audio_seconds": 4},
        }
        await asyncio.sleep(0.5)
        assert raw._paused_for_inactivity
    assert reports == [3, 1]
    assert [e["usage"]["total_audio_seconds"] for e in events] == [3, 4]


@pytest.mark.parametrize("late_start", [False, True])
async def test_idle_finishes_the_user_turn_before_pause(ws: _FakeWS, late_start: bool) -> None:
    async with _websocket(ws) as (rt, raw):
        assert raw._duplex_idle
        events: list[tuple[str, bool]] = []
        rt.on(
            "input_audio_transcription_completed",
            lambda ev: (
                events.append((ev.transcript, raw._paused_for_inactivity)) if ev.is_final else None
            ),
        )
        rt.on(
            "input_speech_stopped",
            lambda ev: events.append(("stopped", raw._paused_for_inactivity)),
        )
        if late_start:
            await asyncio.sleep(0.25)
            assert ws.of_type("interaction.disconnect")
        ws.incoming.put_nowait(
            {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "USER"}
        )
        delta = {"event_type": "output.transcript.delta", "transcript_id": "u1"}
        ws.incoming.put_nowait({**delta, "text": "turn"})
        if late_start:
            ws.incoming.put_nowait(
                {"event_type": "output.transcript.start", "transcript_id": "m1", "source": "model"}
            )
            ws.incoming.put_nowait({**delta, "transcript_id": "m1", "text": "unplayed"})
            ws.incoming.put_nowait({**delta, "text": " left"})
            ws.incoming.put_nowait({"event_type": "output.transcript.stop", "transcript_id": "u1"})
        else:
            ws.on_disconnect = {**delta, "text": " left"}  # No stop before the socket closes.
        await asyncio.sleep(0.5)
        assert events == [("turn left", False), ("stopped", False)]
        assert raw._paused_for_inactivity

        raw._duplex_idle.speech(True)
        await asyncio.sleep(0.05)
        _, fresh = ws.of_type("interaction.create")
        assert [msg["content"][0]["text"] for msg in fresh["input"]] == ["turn left"]
        ws.incoming.put_nowait({"event_type": "output.transcript.stop", "transcript_id": "u1"})
        await asyncio.sleep(0.05)
        assert not raw._paused_for_inactivity
        assert events == [("turn left", False), ("stopped", False)]


async def test_idle_wake_starts_a_new_interaction_with_history_and_current_tools(
    ws: _FakeWS, caplog: pytest.LogCaptureFixture
) -> None:
    history = llm.ChatContext.empty()
    history.add_message(role="user", content="My code is Amber.")
    async with _websocket(ws, instructions="Be brief.", chat_ctx=history) as (rt, raw):
        assert raw._duplex_idle
        reports: list[float] = []
        raw.on("metrics_collected", lambda ev: reports.append(ev.session_duration))
        ws.incoming.put_nowait(
            {"event_type": "interaction.status_update", "usage": {"total_audio_seconds": 9}}
        )
        await asyncio.sleep(0.6)
        assert raw._paused_for_inactivity
        assert len(ws.of_type("interaction.disconnect")) == 1
        quiet = len(ws.sent)
        await rt.update_tools([adopt])
        await rt.update_tools([get_weather])
        await asyncio.sleep(2)
        assert len(ws.sent) == quiet
        caplog.clear()
        raw._duplex_idle.speech(True)
        await asyncio.sleep(0.05)
        assert not ws.of_type("interaction.connect")
        assert not ws.of_type("interaction.update")
        _, fresh = ws.of_type("interaction.create")
        assert fresh["system_instruction"] == "Be brief."
        assert fresh["input_mode"] == "silent"
        assert fresh["input"][0]["content"][0]["text"] == "My code is Amber."
        assert [tool["name"] for tool in fresh["tools"]] == ["get_weather"]
        assert not raw._paused_for_inactivity
        assert not any(r.levelno >= logging.WARNING for r in caplog.records)
        raw._handle_event(
            {"event_type": "interaction.status_update", "usage": {"total_audio_seconds": 4}}
        )
        assert reports == [9, 4]


@pytest.mark.parametrize("error", ["lost", "NOT_FOUND", "PERMISSION_DENIED"])
async def test_idle_disconnect_errors_do_not_reconnect_in_silence(ws: _FakeWS, error: str) -> None:
    ws.on_disconnect = (
        aiohttp.ClientConnectionError("link lost")
        if error == "lost"
        else {"event_type": "error", "error": {"status": error}}
    )
    async with _websocket(ws) as (rt, raw):
        assert raw._duplex_idle
        errors: list[llm.RealtimeModelError] = []
        rt.on("error", errors.append)
        await asyncio.sleep(0.5)
        assert len(ws.of_type("interaction.create")) == 1 and not ws.of_type("interaction.connect")
        if error == "PERMISSION_DENIED":
            assert errors and not errors[-1].recoverable
            return
        assert raw._paused_for_inactivity and not errors
        raw._duplex_idle.speech(True)
        await asyncio.sleep(0.05)
        assert len(ws.of_type("interaction.create")) == 2
        rt.push_audio(rtc.AudioFrame(b"\x01\x00" * 1600, 16000, 1, 1600))
        await asyncio.sleep(0.15)
        assert any(any(base64.b64decode(e["data"])) for e in ws.of_type("input.audio.append"))


@pytest.mark.parametrize("retry", [False, True])
async def test_idle_wake_waits_for_creation_before_sending_speech(ws: _FakeWS, retry: bool) -> None:
    opts = APIConnectOptions(max_retry=int(retry), timeout=1 if retry else 5)
    async with _websocket(ws, conn_options=opts) as (rt, raw):
        assert raw._duplex_idle
        await asyncio.sleep(0.6)
        assert raw._paused_for_inactivity
        ws.auto_create = False
        quiet = len(ws.sent)
        raw._duplex_idle.speech(True)
        pcm = b"\x01\x00" * 1600
        rt.push_audio(rtc.AudioFrame(pcm, 16000, 1, 1600))
        await asyncio.sleep(0.1)
        assert [e["event_type"] for e in ws.sent[quiet:]] == ["interaction.create"]
        if retry:
            ws.auto_create = True
        else:
            await asyncio.sleep(2.5)
            assert raw._paused_for_inactivity and len(ws.sent) == quiet + 1
            ws.incoming.put_nowait({"event_type": "interaction.created", "interaction_id": "new"})
        await asyncio.sleep(1.5 if retry else 0.1)
        assert not raw._paused_for_inactivity
        assert len(ws.of_type("interaction.create")) == (3 if retry else 2)
        audio = [base64.b64decode(e["data"]) for e in ws.of_type("input.audio.append")]
        assert [chunk for chunk in audio if any(chunk)] == [pcm]


async def test_refused_interaction_after_idle_does_not_retry(ws: _FakeWS) -> None:
    async with _websocket(ws) as (rt, raw):
        assert raw._duplex_idle
        errors: list[llm.RealtimeModelError] = []
        rt.on("error", errors.append)
        await asyncio.sleep(0.6)
        ws.auto_create = False
        raw._duplex_idle.speech(True)
        await asyncio.sleep(0.05)
        assert ws.sent[-1]["event_type"] == "interaction.create"
        ws.incoming.put_nowait({"event_type": "error", "error": {"code": 400}})
        await asyncio.sleep(0.5)
        assert len(errors) == 1 and not errors[0].recoverable
        assert len(ws.of_type("interaction.create")) == 2


async def test_idle_wake_keeps_tool_results(ws: _FakeWS) -> None:
    async with _websocket(ws, tools=[get_weather]) as (_, raw):
        assert raw._duplex_idle
        calls: list[llm.FunctionCall] = []
        raw.on("function_call", calls.append)
        call = {"event_type": "function_call", "name": "get_weather", "call_id": "once"}
        raw._handle_event(call)
        await asyncio.sleep(0.35)
        assert not ws.of_type("interaction.disconnect")
        answer = llm.FunctionCallOutput(
            call_id=calls[0].call_id, name="get_weather", output="sunny", is_error=False
        )
        await raw._append_items([answer])
        assert raw.background_work_running  # the result is still in the send queue
        await asyncio.sleep(0.6)
        assert raw._paused_for_inactivity
        raw._duplex_idle.speech(True)
        await asyncio.sleep(0.05)
        _, fresh = ws.of_type("interaction.create")
        results = [s["result"]["result"] for s in fresh["input"] if s["type"] == "function_result"]
        assert results == ["sunny"]
        assert len(ws.of_type("function_result")) == 1
        raw._handle_event(call)
        assert len(calls) == 2 and calls[0].call_id != calls[1].call_id
