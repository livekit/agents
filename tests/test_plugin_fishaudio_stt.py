from __future__ import annotations

import asyncio
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import aiohttp
import msgpack
import pytest

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    AgentTask,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    JobContext,
    TurnHandlingOptions,
    function_tool,
)
from livekit.agents.llm import ChatMessage, FunctionToolCall
from livekit.agents.stt import FallbackAdapter, SpeechEvent, SpeechEventType
from livekit.agents.testing import fake_job_context
from livekit.agents.utils.aio.channel import ChanEmpty
from livekit.agents.voice.events import ConversationItemAddedEvent
from livekit.plugins.fishaudio import STT, TurnDetectionMode
from livekit.plugins.fishaudio.stt import SpeechStream, _close_code_to_status

from .fake_io import FakeAudioInput, FakeAudioOutput
from .fake_llm import FakeLLM, FakeLLMResponse
from .fake_stt import FakeSTT, FakeUserSpeech
from .fake_tts import FakeTTS, FakeTTSResponse
from .fake_vad import FakeVAD
from .stt_reconnect import FakeWebSocket, wait_until

pytestmark = pytest.mark.unit

_INPUT_STARTED_AT = 1_700_000_000.0


def _make_stream(stt: STT | None = None) -> SpeechStream:
    """Build a stream without starting its connection loop."""
    if stt is None:
        stt = STT(api_key="test-key", http_session=MagicMock())

    def _fake_create_task(coro, *args, **kwargs):
        coro.close()
        return MagicMock()

    with patch("livekit.agents.stt.stt.asyncio.create_task", side_effect=_fake_create_task):
        stream = stt.stream()
    stream._input_ch.input_started_at = _INPUT_STARTED_AT
    return stream


def _drain(stream: SpeechStream) -> list[SpeechEvent]:
    events = []
    while True:
        try:
            events.append(stream._event_ch.recv_nowait())
        except ChanEmpty:
            return events


def _committed(**overrides):
    msg = {
        "type": "committed",
        "turn_index": 0,
        "text": "Hi, I'd like to book a table.",
        "words": [
            {"text": "Hi", "start_ms": 500, "end_ms": 900},
            {"text": "table", "start_ms": 2100, "end_ms": 2500},
        ],
        "language_code": "en",
        "audio_start_ms": 256,
        "audio_end_ms": 3600,
        "reason": "eot",
        "degraded": False,
        "user_turn": True,
        "turn_kind": "user",
    }
    msg.update(overrides)
    return msg


def _user_turn(stream: SpeechStream, turn_index: int = 0) -> None:
    stream._process_message({"type": "speech_start", "turn_index": turn_index, "audio_ms": 256})
    stream._process_message({"type": "user_turn_taken", "turn_index": turn_index, "audio_ms": 900})


# ---------------------------------------------------------------------------
# turn events
# ---------------------------------------------------------------------------


async def test_auto_mode_waits_for_user_turn_taken():
    stream = _make_stream()

    stream._process_message({"type": "speech_start", "turn_index": 0, "audio_ms": 256})
    stream._process_message({"type": "draft", "turn_index": 0, "text": "Hi,", "audio_ms": 880})
    assert _drain(stream) == []

    stream._process_message({"type": "user_turn_taken", "turn_index": 0, "audio_ms": 1280})
    events = _drain(stream)
    assert [ev.type for ev in events] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.INTERIM_TRANSCRIPT,
    ]
    # the onset of speech, not the moment the turn was taken
    assert events[0].speech_start_time == pytest.approx(_INPUT_STARTED_AT + 0.256)
    assert events[1].alternatives[0].text == "Hi,"


async def test_auto_mode_turn_events():
    stream = _make_stream()
    _user_turn(stream)
    stream._process_message(
        {"type": "draft", "turn_index": 0, "text": "Hi, I'd like", "audio_ms": 1600}
    )
    stream._process_message(
        {
            "type": "eager_end_of_turn",
            "turn_index": 0,
            "text": "Hi, I'd like to book a table.",
            "language_code": "en",
            "audio_ms": 3000,
        }
    )
    stream._process_message(_committed())

    events = _drain(stream)
    assert [ev.type for ev in events] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.INTERIM_TRANSCRIPT,
        SpeechEventType.PREFLIGHT_TRANSCRIPT,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]
    assert events[2].alternatives[0].text == "Hi, I'd like to book a table."

    final = events[3].alternatives[0]
    assert final.text == "Hi, I'd like to book a table."
    assert final.language == "en"
    assert final.start_time == pytest.approx(0.5)
    assert final.end_time == pytest.approx(2.5)
    assert final.words is not None
    assert [str(word) for word in final.words] == ["Hi", "table"]

    # end of speech carries the last word's end, not the commit time
    end_of_speech = events[4]
    assert end_of_speech.alternatives[0].end_time == pytest.approx(2.5)


async def test_timestamps_follow_the_stream_offset():
    stream = _make_stream()
    stream._input_ch._start_time_offset = 2.0
    _user_turn(stream)
    stream._process_message(_committed())

    events = _drain(stream)
    assert events[0].speech_start_time == pytest.approx(_INPUT_STARTED_AT + 2.0 + 0.256)
    final = events[1].alternatives[0]
    assert final.start_time == pytest.approx(2.5)
    assert final.end_time == pytest.approx(4.5)
    assert final.words is not None
    assert final.words[0].start_time == pytest.approx(2.5)
    assert events[2].alternatives[0].end_time == pytest.approx(4.5)


async def test_auto_mode_ignores_turns_that_are_not_the_users():
    stream = _make_stream()
    stream._process_message({"type": "speech_start", "turn_index": 0, "audio_ms": 256})
    stream._process_message({"type": "draft", "turn_index": 0, "text": "[noise]", "audio_ms": 500})
    stream._process_message(_committed(user_turn=False, turn_kind="other", text="mm"))

    assert _drain(stream) == []
    assert list(stream._history) == []


async def test_non_user_commit_after_start_closes_the_turn():
    stream = _make_stream()
    _user_turn(stream)
    stream._process_message(_committed(user_turn=False, turn_kind="other"))

    events = _drain(stream)
    assert [ev.type for ev in events] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.END_OF_SPEECH,
    ]


async def test_user_commit_without_user_turn_taken_still_starts_the_turn():
    # the protocol sends user_turn_taken first; don't depend on it
    stream = _make_stream()
    stream._process_message({"type": "speech_start", "turn_index": 0, "audio_ms": 256})
    stream._process_message(_committed())

    events = _drain(stream)
    assert [ev.type for ev in events] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]
    assert events[0].speech_start_time == pytest.approx(_INPUT_STARTED_AT + 0.256)


async def test_empty_user_turn_still_sends_a_final_transcript():
    # after a flush, the session waits for a final transcript before committing the turn
    stt = STT(api_key="test-key", http_session=MagicMock(), turn_detection_mode="manual")
    stream = _make_stream(stt)
    stream._process_message({"type": "speech_start", "turn_index": 0, "audio_ms": 256})
    stream._process_message(_committed(text="", words=[], reason="finalize"))

    events = _drain(stream)
    assert [ev.type for ev in events] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]
    assert events[1].alternatives[0].text == ""
    assert list(stream._history) == []


async def test_vad_mode_starts_turn_on_speech_start():
    stt = STT(api_key="test-key", http_session=MagicMock(), turn_detection_mode="vad")
    stream = _make_stream(stt)

    stream._process_message({"type": "speech_start", "turn_index": 0, "audio_ms": 384})
    stream._process_message({"type": "draft", "turn_index": 0, "text": "Hi", "audio_ms": 900})

    events = _drain(stream)
    assert [ev.type for ev in events] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.INTERIM_TRANSCRIPT,
    ]


async def test_messages_for_other_turns_are_ignored():
    stream = _make_stream()
    _user_turn(stream, turn_index=1)
    _drain(stream)

    stream._process_message({"type": "draft", "turn_index": 0, "text": "stale", "audio_ms": 10})
    stream._process_message({"type": "eager_end_of_turn", "turn_index": 0, "text": "stale"})
    assert _drain(stream) == []

    # a late commit for an earlier turn leaves the open turn alone
    stream._process_message(_committed(turn_index=0, user_turn=False, turn_kind="other"))
    stream._process_message({"type": "draft", "turn_index": 1, "text": "still here"})
    events = _drain(stream)
    assert events[-1].type == SpeechEventType.INTERIM_TRANSCRIPT
    assert events[-1].alternatives[0].text == "still here"


async def test_degraded_commit_uses_turn_bounds():
    stream = _make_stream()
    _user_turn(stream)
    msg = _committed(degraded=True)
    del msg["words"]
    stream._process_message(msg)

    events = _drain(stream)
    final = events[1].alternatives[0]
    assert final.words is None
    assert final.start_time == pytest.approx(0.256)
    assert final.end_time == pytest.approx(3.6)
    # no word timings, so no speech end time
    assert events[2].alternatives == []


async def test_committed_user_turn_is_kept_as_context():
    stream = _make_stream()
    stream._process_message(_committed())

    assert list(stream._history) == [{"role": "user", "text": "Hi, I'd like to book a table."}]


async def test_session_started_sets_ids():
    stream = _make_stream()
    assert stream._session_id is None

    stream._process_message({"type": "session_started", "session_id": "s_1", "request_id": "r_1"})
    _user_turn(stream)

    assert stream._session_id == "s_1"
    assert _drain(stream)[0].request_id == "r_1"


async def test_errors():
    stream = _make_stream()

    # recoverable errors and server-ended sessions don't fail the stream
    stream._process_message(
        {"type": "error", "code": 503, "error_type": "engine_error", "recoverable": True}
    )
    stream._process_message(
        {"type": "error", "code": 503, "error_type": "server_restarting", "recoverable": True}
    )
    stream._process_message(
        {
            "type": "error",
            "code": 413,
            "error_type": "max_duration_exceeded",
            "recoverable": False,
        }
    )

    with pytest.raises(APIStatusError) as exc_info:
        stream._process_message(
            {
                "type": "error",
                "code": 400,
                "error_type": "invalid_config",
                "message": "bad config",
                "recoverable": False,
            }
        )
    assert exc_info.value.status_code == 400
    assert not exc_info.value.retryable

    with pytest.raises(APIStatusError) as exc_info:
        stream._process_message(
            {"type": "error", "code": 500, "error_type": "internal", "recoverable": False}
        )
    assert exc_info.value.retryable


def test_close_code_to_status():
    assert _close_code_to_status(4400) == 400
    assert _close_code_to_status(4408) == 408
    assert _close_code_to_status(1006) == -1


# ---------------------------------------------------------------------------
# options
# ---------------------------------------------------------------------------


async def test_default_config():
    stream = _make_stream()
    config = stream._config()

    assert config["type"] == "config"
    assert config["audio"] == {"format": "pcm_s16le", "sample_rate": 16000, "channels": 1}
    assert config["turn_detection"] == {"mode": "auto", "eager": True}
    assert config["results"] == {
        "drafts": True,
        "ignore_timestamps": False,
        "diarize": False,
        "tag_audio_events": False,
    }
    assert "context" not in config


async def test_vad_config():
    stt = STT(
        api_key="test-key",
        http_session=MagicMock(),
        turn_detection_mode="vad",
        silence_timeout_ms=500,
        interim_results=False,
    )
    config = _make_stream(stt)._config()

    # eager end of turn only exists in "auto" mode
    assert config["turn_detection"] == {"mode": "vad", "silence_timeout_ms": 500}
    assert config["results"]["drafts"] is False


def test_sample_rate_validated():
    with pytest.raises(ValueError):
        STT(api_key="test-key", sample_rate=11025)
    STT(api_key="test-key", sample_rate=8000)


def test_silence_timeout_validated_per_mode():
    with pytest.raises(ValueError):
        STT(api_key="test-key", silence_timeout_ms=700)

    STT(api_key="test-key", turn_detection_mode="vad", silence_timeout_ms=700)

    stt = STT(api_key="test-key")
    with pytest.raises(ValueError):
        stt.update_options(silence_timeout_ms=100)


async def test_keyterms_are_sanitized():
    stt = STT(
        api_key="test-key",
        http_session=MagicMock(),
        keyterms=["LiveKit", " LiveKit ", "", "x" * 33, "Fish Audio"],
    )
    config = _make_stream(stt)._config()

    assert config["context"]["terms"] == ["LiveKit", "Fish Audio"]


async def test_keyterms_are_capped():
    terms = [f"term {index}" for index in range(120)]
    stt = STT(api_key="test-key", http_session=MagicMock(), keyterms=terms)

    assert stt._opts.keyterms == terms[:100]


async def test_keyterm_updates_are_sent_to_active_streams():
    stt = STT(api_key="test-key", http_session=MagicMock(), keyterms=["LiveKit"])
    stream = _make_stream(stt)
    stream._ws = MagicMock()

    stt._update_session_keyterms(["Fish Audio"])
    msg = stream._control_queue.get_nowait()
    assert msg == {"type": "configure", "context": {"terms": ["LiveKit", "Fish Audio"]}}

    stt.update_options(keyterms=["Agents"], silence_timeout_ms=4000)
    msg = stream._control_queue.get_nowait()
    assert msg == {
        "type": "configure",
        "turn_detection": {"silence_timeout_ms": 4000},
        "context": {"terms": ["Agents", "Fish Audio"]},
    }


async def test_eager_update_is_dropped_outside_auto_mode():
    stt = STT(api_key="test-key", http_session=MagicMock(), turn_detection_mode="vad")
    stream = _make_stream(stt)
    stream._ws = MagicMock()

    stt.update_options(eager_eot=True)
    assert stream._control_queue.empty()


async def test_agent_replies_are_sent_as_context():
    stt = STT(api_key="test-key", http_session=MagicMock())
    stream = _make_stream(stt)
    stream._ws = MagicMock()

    stt._push_conversation_item(
        ConversationItemAddedEvent(item=ChatMessage(role="user", content=["hello"]))
    )
    stt._push_conversation_item(
        ConversationItemAddedEvent(item=ChatMessage(role="assistant", content=["What time?"]))
    )

    msg = stream._control_queue.get_nowait()
    assert msg == {
        "type": "context_add",
        "items": [{"role": "assistant", "text": "What time?"}],
    }
    assert stream._control_queue.empty()

    # a new stream starts with the agent's replies so far
    config = _make_stream(stt)._config()
    assert config["context"]["history"] == [{"role": "assistant", "text": "What time?"}]


async def test_user_turns_stay_with_their_stream():
    stt = STT(api_key="test-key", http_session=MagicMock())
    first = _make_stream(stt)
    first._process_message(_committed())

    second = _make_stream(stt)
    assert "context" not in second._config()


async def test_context_is_kept_while_disconnected():
    stt = STT(api_key="test-key", http_session=MagicMock())
    stream = _make_stream(stt)

    stt._push_conversation_item(
        ConversationItemAddedEvent(item=ChatMessage(role="assistant", content=["What time?"]))
    )

    # not queued: the next connection's config carries it
    assert stream._control_queue.empty()
    assert stream._config()["context"]["history"] == [{"role": "assistant", "text": "What time?"}]


async def test_history_is_capped():
    stt = STT(api_key="test-key", http_session=MagicMock())
    for index in range(40):
        stt._push_conversation_item(
            ConversationItemAddedEvent(
                item=ChatMessage(role="assistant", content=[f"{index} " + "x" * 2500])
            )
        )

    history = _make_stream(stt)._config()["context"]["history"]
    assert len(history) == 32
    assert all(len(item["text"]) == 2000 for item in history)


# ---------------------------------------------------------------------------
# wire protocol
# ---------------------------------------------------------------------------


class FishSocket(FakeWebSocket):
    def respond(self, data: dict) -> None:
        payload = msgpack.packb(data)
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.BINARY, payload, ""))

    def server_close(self, code: int) -> None:
        self.close_code = code
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, code, ""))

    async def ping(self) -> None:
        pass

    def messages(self) -> list[dict]:
        return [msgpack.unpackb(data) for data in self.sent]

    def types(self) -> list[str]:
        return [msg["type"] for msg in self.messages()]


class BrokenSocket(FishSocket):
    async def send_bytes(self, data: bytes) -> None:
        raise ConnectionResetError("Cannot write to closing transport")


class FishServer:
    def __init__(self, socket_type: type[FishSocket] = FishSocket) -> None:
        self.sockets: list[FishSocket] = []
        self.closed = False
        self._socket_type = socket_type

    def ws_connect(self, *args, **kwargs) -> FishSocket:
        ws = self._socket_type()
        self.sockets.append(ws)
        return ws


def _silence(ms: int, sample_rate: int = 16000) -> rtc.AudioFrame:
    samples = sample_rate * ms // 1000
    return rtc.AudioFrame(b"\x00\x00" * samples, sample_rate, 1, samples)


async def _collect(stream: SpeechStream) -> list[SpeechEvent]:
    events = []
    async for event in stream:
        events.append(event)
    return events


async def test_wire_protocol_in_manual_mode():
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server, turn_detection_mode="manual")
    stream = stt.stream()
    await wait_until(lambda: len(server.sockets) == 1)
    ws = server.sockets[0]

    stream.push_frame(_silence(30))
    stream.flush()
    await wait_until(lambda: "finalize" in ws.types())

    messages = ws.messages()
    assert messages[0]["type"] == "config"
    assert messages[0]["turn_detection"] == {"mode": "manual"}
    # 20 ms chunks as msgpack bin; the flush sends the rest, then finalizes the turn
    assert [msg["type"] for msg in messages[1:]] == ["audio", "audio", "finalize"]
    assert isinstance(messages[1]["data"], bytes)
    assert len(messages[1]["data"]) == 640
    assert len(messages[2]["data"]) == 320

    stream.end_input()
    await wait_until(lambda: "audio_done" in ws.types())
    ws.respond({"type": "session_done", "stats": {"audio_ms": 30, "turns": 0}})
    ws.server_close(1000)

    events = await _collect(stream)
    usage = [event for event in events if event.type == SpeechEventType.RECOGNITION_USAGE]
    assert sum(event.recognition_usage.audio_duration for event in usage) == pytest.approx(0.03)


async def test_flush_finalizes_the_turn_in_auto_mode():
    # the session flushes when its own VAD or turn detector ends the turn
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server)
    stream = stt.stream()
    await wait_until(lambda: len(server.sockets) == 1)
    ws = server.sockets[0]

    stream.push_frame(_silence(20))
    stream.flush()
    await wait_until(lambda: "finalize" in ws.types())

    messages = ws.messages()
    assert messages[0]["turn_detection"]["mode"] == "auto"
    await stream.aclose()


async def test_flush_with_an_open_turn_waits_for_the_commit():
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server)
    stream = stt.stream()
    await wait_until(lambda: len(server.sockets) == 1)
    ws = server.sockets[0]

    ws.respond({"type": "speech_start", "turn_index": 0, "audio_ms": 100})
    await wait_until(lambda: stream._turn is not None)
    stream.push_frame(_silence(20))
    stream.flush()
    await wait_until(lambda: "finalize" in ws.types())
    ws.respond(_committed(reason="finalize"))
    stream.end_input()
    await wait_until(lambda: "audio_done" in ws.types())
    ws.server_close(1000)

    events = await _collect(stream)
    transcripts = [event for event in events if event.type != SpeechEventType.RECOGNITION_USAGE]
    assert [event.type for event in transcripts] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]
    assert transcripts[1].alternatives[0].text == "Hi, I'd like to book a table."


async def test_server_restart_starts_a_new_session_with_the_conversation():
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server)
    stt._push_conversation_item(
        ConversationItemAddedEvent(item=ChatMessage(role="assistant", content=["What time?"]))
    )
    stream = stt.stream()
    await wait_until(lambda: len(server.sockets) == 1)
    first = server.sockets[0]

    first.respond({"type": "session_started", "session_id": "s_1", "request_id": "r_1"})
    first.respond({"type": "speech_start", "turn_index": 0, "audio_ms": 100})
    first.respond({"type": "user_turn_taken", "turn_index": 0, "audio_ms": 300})
    first.respond(_committed(text="Seven thirty."))
    first.respond({"type": "error", "code": 503, "error_type": "server_restarting"})
    first.server_close(1012)

    await wait_until(lambda: len(server.sockets) == 2)
    second = server.sockets[1]
    await wait_until(lambda: len(second.sent) >= 1)
    config = second.messages()[0]
    assert config["type"] == "config"
    assert config["context"]["history"] == [
        {"role": "assistant", "text": "What time?"},
        {"role": "user", "text": "Seven thirty."},
    ]
    await stream.aclose()


async def test_session_ending_before_any_speech_raises_a_retryable_error():
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server)
    stream = stt.stream(conn_options=APIConnectOptions(max_retry=0))
    await wait_until(lambda: len(server.sockets) == 1)
    server.sockets[0].server_close(1012)

    with pytest.raises(APIConnectionError) as exc_info:
        await _collect(stream)
    assert exc_info.value.retryable


async def test_failed_config_send_raises_a_connection_error():
    server = FishServer(socket_type=BrokenSocket)
    stt = STT(api_key="test-key", http_session=server)
    stream = stt.stream(conn_options=APIConnectOptions(max_retry=0))

    with pytest.raises(APIConnectionError):
        await _collect(stream)


async def test_idle_session_at_maximum_duration_starts_a_new_one():
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server)
    stream = stt.stream(conn_options=APIConnectOptions(max_retry=0))
    await wait_until(lambda: len(server.sockets) == 1)
    server.sockets[0].server_close(4413)

    # the new session's sender writes the config after connecting
    await wait_until(lambda: len(server.sockets) == 2 and bool(server.sockets[1].messages()))
    assert server.sockets[1].messages()[0]["type"] == "config"
    await stream.aclose()


async def test_closing_the_stt_closes_its_streams():
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server)
    stream = stt.stream()
    await wait_until(lambda: len(server.sockets) == 1)

    await stt.aclose()
    assert stream._task.done()
    assert server.sockets[0].closed


async def test_invalid_config_close_is_not_retried():
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server)
    stream = stt.stream()
    await wait_until(lambda: len(server.sockets) == 1)
    server.sockets[0].server_close(4400)

    with pytest.raises(APIStatusError) as exc_info:
        await _collect(stream)
    assert exc_info.value.status_code == 400
    assert len(server.sockets) == 1


async def test_dropped_connection_ends_the_open_turn():
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server, turn_detection_mode="vad")
    stream = stt.stream(conn_options=APIConnectOptions(max_retry=0))
    await wait_until(lambda: len(server.sockets) == 1)
    ws = server.sockets[0]

    ws.respond({"type": "speech_start", "turn_index": 0, "audio_ms": 100})
    ws.respond({"type": "draft", "turn_index": 0, "text": "Book a table for"})
    ws.server_close(1006)

    events = []
    # an abnormal close is a retryable transport failure
    with pytest.raises(APIConnectionError):
        async for event in stream:
            events.append(event)

    assert [event.type for event in events] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.INTERIM_TRANSCRIPT,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]
    assert events[2].alternatives[0].text == "Book a table for"


# ---------------------------------------------------------------------------
# agent speech
# ---------------------------------------------------------------------------


@pytest.fixture
def job() -> Iterator[JobContext]:
    room = MagicMock()
    room.name = "fake-room"
    with fake_job_context(room=room) as job_ctx:
        yield job_ctx


class Microphone(FakeAudioInput):
    """Sends audio all the time, as a real one does."""

    async def __anext__(self) -> rtc.AudioFrame:
        await asyncio.sleep(0.02)
        return _silence(20)


async def _start_session(
    stt, *, agent: Agent | None = None, can_pause: bool = False, **options
) -> AgentSession:
    session = AgentSession(
        stt=stt,
        **{
            "tts": FakeTTS(fake_audio_duration=1.0),
            "vad": None,
            "turn_handling": TurnHandlingOptions(turn_detection="stt"),
            "aec_warmup_duration": None,
            **options,
        },
    )
    session.input.audio = Microphone()
    session.output.audio = FakeAudioOutput(can_pause=can_pause)
    await session.start(agent or Agent(instructions=""), record=False)
    return session


async def _connected(server: FishServer, count: int = 1) -> FishSocket:
    await wait_until(lambda: len(server.sockets) == count and "audio" in server.sockets[-1].types())
    return server.sockets[-1]


async def _start_fish_session(**options) -> tuple[AgentSession, FishSocket]:
    server = FishServer()
    session = await _start_session(STT(api_key="test-key", http_session=server), **options)
    return session, await _connected(server)


def _llm(ttft: float, *, reply: str = "Sure.") -> FakeLLM:
    return FakeLLM(
        fake_responses=[
            FakeLLMResponse(input="Book a table.", content=reply, ttft=ttft, duration=ttft)
        ]
    )


def _flags(ws: FishSocket) -> list[bool]:
    return [msg["speaking"] for msg in ws.messages() if msg["type"] == "agent_speaking"]


def _flag_positions(ws: FishSocket) -> list[int]:
    """How many ms of audio the server had received at each change."""
    positions, audio_ms = [], 0
    for msg in ws.messages():
        if msg["type"] == "audio":
            audio_ms += len(msg["data"]) // 32
        elif msg["type"] == "agent_speaking":
            positions.append(audio_ms)
    return positions


async def _user_says(ws: FishSocket, text: str, *, turn_index: int, acknowledges: bool) -> None:
    """Respond as Fish Audio does: an acknowledgement takes the turn unless the agent speaks."""
    told = _flags(ws)
    backchannel = acknowledges and bool(told) and told[-1]
    ws.respond({"type": "speech_start", "turn_index": turn_index, "audio_ms": 1000})
    ws.respond(
        {
            "type": "user_backchannel" if backchannel else "user_turn_taken",
            "turn_index": turn_index,
            "audio_ms": 1500,
        }
    )
    await asyncio.sleep(0.4)
    ws.respond(
        {
            "type": "committed",
            "turn_index": turn_index,
            "text": text,
            "user_turn": not backchannel,
            "turn_kind": "backchannel" if backchannel else "user",
            "audio_start_ms": 1000,
            "audio_end_ms": 1600,
            "words": [],
        }
    )


@pytest.mark.virtual_time
async def test_a_reply_is_reported_while_it_plays(job: JobContext):
    session, ws = await _start_fish_session()
    assert _flags(ws) == []

    speech = session.say("Once upon a time.")
    await wait_until(lambda: session.agent_state == "speaking")
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True]

    await speech
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True, False]
    start, end = _flag_positions(ws)
    assert end - start == pytest.approx(1000, abs=60)
    await session.aclose()


@pytest.mark.virtual_time
async def test_speech_ends_when_the_agent_is_interrupted(job: JobContext):
    class RemoteOutput(FakeAudioOutput):
        """Confirms late that it stopped, as an avatar does."""

        def clear_buffer(self) -> None:
            asyncio.get_running_loop().call_later(0.5, super().clear_buffer)

    session, ws = await _start_fish_session(tts=FakeTTS(fake_audio_duration=5.0))
    session.output.audio = RemoteOutput()

    session.say("Once upon a time.")
    await asyncio.sleep(1.0)
    session.interrupt()
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True, False]
    await asyncio.sleep(1.0)
    await session.aclose()


@pytest.mark.virtual_time
async def test_audio_queued_while_connecting_keeps_its_place(job: JobContext):
    connected = asyncio.Event()

    class SlowServer(FishServer):
        def ws_connect(self, *args, **kwargs):
            async def connect():
                await connected.wait()
                return await super(SlowServer, self).ws_connect(*args, **kwargs)

            return connect()

    server = SlowServer()
    session = await _start_session(STT(api_key="test-key", http_session=server))
    await asyncio.sleep(0.5)
    session.say("Once upon a time.")
    await asyncio.sleep(0.5)
    connected.set()

    # the agent was silent during the first half of the queued audio
    ws = await _connected(server)
    await asyncio.sleep(0.1)
    assert ws.types()[0] == "config"
    assert _flags(ws) == [True]
    assert _flag_positions(ws) == [pytest.approx(500, abs=60)]
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_reply_queued_behind_another_does_not_end_its_speech(job: JobContext):
    session, ws = await _start_fish_session(llm=_llm(0.3), tts=FakeTTS(fake_audio_duration=6.0))

    announcement = session.say("This call is recorded.")
    await asyncio.sleep(0.3)
    session.generate_reply(user_input="Book a table.")
    await asyncio.sleep(3.0)
    assert session.agent_state == "thinking"
    assert _flags(ws) == [True]

    await _user_says(ws, "Mm-hm.", turn_index=0, acknowledges=True)
    await announcement
    assert not announcement.interrupted
    await session.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("acknowledges", [True, False])
async def test_a_reply_paused_by_the_vad_is_still_in_progress(job: JobContext, acknowledges: bool):
    # the VAD hears 0.6 s of speech, more than the 0.5 s after which the session pauses the reply
    user_speech = FakeUserSpeech(start_time=1.0, end_time=1.6, transcript="", stt_delay=0.0)
    session, ws = await _start_fish_session(
        tts=FakeTTS(fake_audio_duration=3.0),
        vad=FakeVAD(fake_user_speeches=[user_speech]),
        can_pause=True,
    )
    states: list[str] = []
    session.on("agent_state_changed", lambda ev: states.append(ev.new_state))

    speech = session.say("Once upon a time.")
    await asyncio.sleep(1.7)
    assert states[-2:] == ["speaking", "listening"]
    assert _flags(ws) == [True]

    text = "Mm-hm." if acknowledges else "Wait, stop."
    await _user_says(ws, text, turn_index=0, acknowledges=acknowledges)
    await speech
    assert speech.interrupted is not acknowledges
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True, False]
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_pause_does_not_extend_the_wait_for_audio(job: JobContext):
    user_speech = FakeUserSpeech(start_time=0.6, end_time=1.3, transcript="", stt_delay=0.0)
    session, ws = await _start_fish_session(
        llm=_llm(7.0), vad=FakeVAD(fake_user_speeches=[user_speech]), can_pause=True
    )
    states: list[str] = []
    session.on("agent_state_changed", lambda ev: states.append(ev.new_state))

    reply = session.generate_reply(user_input="Book a table.")
    await asyncio.sleep(1.4)
    await _user_says(ws, "Mm-hm.", turn_index=0, acknowledges=True)
    await asyncio.sleep(2.9)
    assert states == ["thinking", "listening", "thinking"]
    assert _flags(ws) == [True, False]
    start, end = _flag_positions(ws)
    assert end - start == pytest.approx(2000, abs=60)

    # nothing has been heard, so a short answer is the user's turn
    transcripts: list[str] = []
    session.on("user_input_transcribed", lambda ev: transcripts.append(ev.transcript))
    await _user_says(ws, "Yeah.", turn_index=1, acknowledges=True)
    await asyncio.sleep(0.5)
    assert transcripts == ["Yeah."]
    assert reply.interrupted
    await session.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("source", ["generate_reply", "say"])
async def test_an_acknowledgement_before_the_first_audio_keeps_the_reply(
    job: JobContext, source: str
):
    slow = FakeTTSResponse(input="One moment.", audio_duration=1.0, ttfb=1.5, duration=1.6)
    session, ws = await _start_fish_session(
        llm=_llm(1.5), tts=FakeTTS(fake_audio_duration=1.0, fake_responses=[slow])
    )
    replies = []
    session.on("speech_created", lambda ev: replies.append(ev.speech_handle))

    if source == "say":
        session.say("One moment.")
    else:
        await _user_says(ws, "Book a table.", turn_index=0, acknowledges=False)
        await wait_until(lambda: session.agent_state == "thinking")
    await asyncio.sleep(0.5)
    assert session.agent_state != "speaking"
    assert _flags(ws) == [True]

    await _user_says(ws, "Mm-hm.", turn_index=1, acknowledges=True)
    await wait_until(lambda: session.agent_state == "speaking")
    await replies[0]
    assert len(replies) == 1 and not replies[0].interrupted
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True, False]
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_slow_reply_stops_counting_as_speech_until_it_plays(job: JobContext):
    session, ws = await _start_fish_session(llm=_llm(3.5))

    await _user_says(ws, "Book a table.", turn_index=0, acknowledges=False)
    await wait_until(lambda: session.agent_state == "thinking")
    await asyncio.sleep(1.9)
    assert _flags(ws) == [True]
    await asyncio.sleep(0.2)
    assert _flags(ws) == [True, False]

    await wait_until(lambda: session.agent_state == "speaking")
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True, False, True]
    await session.aclose()


@pytest.mark.virtual_time
async def test_the_next_reply_has_its_own_wait(job: JobContext):
    session, ws = await _start_fish_session(llm=_llm(7.0))
    first = session.generate_reply(user_input="Book a table.")
    session.generate_reply(user_input="Book a table.")
    await asyncio.sleep(1.5)
    first.interrupt()
    await asyncio.sleep(3.0)
    assert _flags(ws) == [True, False]
    start, end = _flag_positions(ws)
    assert end - start == pytest.approx(3500, abs=80)
    await session.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("reset_after", [1.0, 3.0])
async def test_a_new_stream_does_not_restart_the_wait(job: JobContext, reset_after: float):
    server = FishServer()
    session = await _start_session(STT(api_key="test-key", http_session=server), llm=_llm(7.0))
    await _connected(server)
    session.generate_reply(user_input="Book a table.")
    await asyncio.sleep(reset_after)
    session.clear_user_turn()
    ws = await _connected(server, 2)
    await asyncio.sleep(2.5)
    if reset_after < 2.0:
        assert _flags(ws) == [True, False]
        start, end = _flag_positions(ws)
        assert end - start == pytest.approx(1000, abs=80)
    else:
        assert _flags(ws) == []
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_microphone_turned_on_late_does_not_restart_the_wait(job: JobContext):
    session, ws = await _start_fish_session(llm=_llm(7.0))
    session.input.set_audio_enabled(False)
    session.generate_reply(user_input="Book a table.")
    await asyncio.sleep(3.0)
    session.input.set_audio_enabled(True)
    await asyncio.sleep(1.0)
    assert _flags(ws) == []
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_gap_between_replies_is_not_part_of_the_wait(job: JobContext):
    slow = FakeTTSResponse(input="One moment.", audio_duration=1.0, ttfb=9.0, duration=9.1)
    session, ws = await _start_fish_session(
        tts=FakeTTS(fake_audio_duration=1.0, fake_responses=[slow]),
        min_consecutive_speech_delay=1.0,
    )
    session.say("Hello.")
    session.say("One moment.")
    await asyncio.sleep(5.0)
    assert _flags(ws) == [True, False, True, False]
    start, end, next_start, next_end = _flag_positions(ws)
    assert end - start == pytest.approx(1000, abs=60)
    assert next_start - end == pytest.approx(1000, abs=60)
    assert next_end - next_start == pytest.approx(2000, abs=60)
    await session.aclose()


@pytest.mark.virtual_time
async def test_an_empty_reply_ends_the_wait_for_its_audio(job: JobContext):
    session, ws = await _start_fish_session(llm=_llm(0.5, reply=""))

    await _user_says(ws, "Book a table.", turn_index=0, acknowledges=False)
    await wait_until(lambda: session.agent_state == "thinking")
    await asyncio.sleep(0.6)
    assert session.agent_state == "listening"
    assert _flags(ws) == [True, False]
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_reply_prepared_on_a_prediction_is_not_speech(job: JobContext):
    session, ws = await _start_fish_session(llm=_llm(0.2))
    replies = []
    session.on("speech_created", lambda ev: replies.append(ev.speech_handle))

    ws.respond({"type": "speech_start", "turn_index": 0, "audio_ms": 0})
    ws.respond({"type": "user_turn_taken", "turn_index": 0, "audio_ms": 300})
    ws.respond({"type": "eager_end_of_turn", "turn_index": 0, "text": "Book a table."})
    await wait_until(lambda: len(replies) == 1)
    # the user goes on, so the prepared reply is dropped
    await asyncio.sleep(0.5)
    ws.respond({"type": "turn_resumed", "turn_index": 0})
    ws.respond({"type": "draft", "turn_index": 0, "text": "Book a table for two."})
    await asyncio.sleep(0.5)
    assert _flags(ws) == []
    await session.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("moment", ["tool", "muted", "result", "new stream"])
async def test_a_question_before_a_tool_call_can_be_answered(job: JobContext, moment: str):
    @function_tool
    async def look_up() -> str:
        await asyncio.sleep(0.5 if moment in ("result", "new stream") else 10.0)
        return "A table is free."

    call = FunctionToolCall(name="look_up", arguments="{}", call_id="1")
    llm = FakeLLM(
        fake_responses=[
            FakeLLMResponse(
                input="Book a table.", content="For two?", ttft=0.1, duration=0.1, tool_calls=[call]
            ),
            FakeLLMResponse(input="A table is free.", content="Done.", ttft=8.0, duration=8.0),
        ]
    )
    server = FishServer()
    session = await _start_session(
        STT(api_key="test-key", http_session=server),
        llm=llm,
        agent=Agent(instructions="", tools=[look_up]),
    )
    ws = await _connected(server)
    transcripts: list[str] = []
    session.on("user_input_transcribed", lambda ev: transcripts.append(ev.transcript))

    # the question has played after 1.1 seconds
    reply = session.generate_reply(user_input="Book a table.")
    if moment == "muted":
        await asyncio.sleep(0.7)
        session.input.set_audio_enabled(False)
        await asyncio.sleep(4.0)
        session.input.set_audio_enabled(True)
        await asyncio.sleep(0.1)
    elif moment == "new stream":
        await asyncio.sleep(4.0)
        session.clear_user_turn()
        ws = await _connected(server, 2)
        await asyncio.sleep(0.1)
    else:
        await asyncio.sleep(1.3)
    assert session.agent_state == "thinking"
    assert _flags(ws) == ([] if moment == "new stream" else [True, False])

    await _user_says(ws, "Yeah.", turn_index=0, acknowledges=True)
    await asyncio.sleep(0.5)
    assert transcripts == ["Yeah."]
    assert reply.interrupted
    await session.aclose()


@pytest.mark.virtual_time
async def test_the_reply_to_a_tool_result_is_speech_once_it_plays(job: JobContext):
    @function_tool
    async def look_up() -> str:
        return "A table is free."

    call = FunctionToolCall(name="look_up", arguments="{}", call_id="1")
    llm = FakeLLM(
        fake_responses=[
            FakeLLMResponse(
                input="Book a table.", content="", ttft=0.1, duration=0.1, tool_calls=[call]
            ),
            FakeLLMResponse(input="A table is free.", content="Done.", ttft=1.0, duration=1.0),
        ]
    )
    session, ws = await _start_fish_session(llm=llm, agent=Agent(instructions="", tools=[look_up]))

    reply = session.generate_reply(user_input="Book a table.")
    await wait_until(lambda: session.agent_state == "speaking")
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True, False, True]
    await _user_says(ws, "Mm-hm.", turn_index=0, acknowledges=True)
    await reply
    assert not reply.interrupted
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True, False, True, False]
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_rejected_frame_does_not_report_speech(job: JobContext):
    session, ws = await _start_fish_session()
    stream = session.stt._streams.copy().pop()
    session.input.set_audio_enabled(False)
    session.say("Hello.")
    await wait_until(lambda: session.agent_state == "speaking")
    with pytest.raises(ValueError, match="sample rate"):
        stream.push_frame(rtc.AudioFrame(bytes(960), 24000, 1, 480))
    await asyncio.sleep(0.1)
    assert _flags(ws) == []

    stream.push_frame(_silence(20))
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True]
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_question_asked_by_a_tool_can_be_answered(job: JobContext):
    class Ask(AgentTask[str]):
        async def on_enter(self) -> None:
            await self.session.say("Shall I book it?")
            await asyncio.sleep(3.0)
            self.complete("yes")

    @function_tool
    async def book() -> str:
        return await Ask(instructions="")

    call = FunctionToolCall(name="book", arguments="{}", call_id="1")
    llm = FakeLLM(
        fake_responses=[
            FakeLLMResponse(
                input="Book a table.", content="", ttft=0.1, duration=0.1, tool_calls=[call]
            ),
            FakeLLMResponse(input="yes", content="Done.", ttft=1.0, duration=1.0),
        ]
    )
    server = FishServer()
    session = await _start_session(
        STT(api_key="test-key", http_session=server),
        llm=llm,
        agent=Agent(instructions="", tools=[book]),
    )
    ws = await _connected(server)
    reply = session.generate_reply(user_input="Book a table.")
    # the reply isn't done, but it is the user's turn to speak
    await asyncio.sleep(1.5)
    assert not reply.done()
    assert _flags(ws) == [True, False]

    # LiveKit returns to the first agent with a new stream
    await reply
    await asyncio.sleep(0.1)
    ws = await _connected(server, 2)
    assert _flags(ws) == [True, False]
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_running_tool_does_not_extend_the_reply_to_another_turn(job: JobContext):
    @function_tool
    async def look_up() -> str:
        await asyncio.sleep(10.0)
        return "A table is free."

    call = FunctionToolCall(name="look_up", arguments="{}", call_id="1")
    llm = FakeLLM(
        fake_responses=[
            FakeLLMResponse(
                input="Book a table.", content="", ttft=0.1, duration=0.1, tool_calls=[call]
            ),
            FakeLLMResponse(input="Are you open?", content="Yes. For two?", ttft=0.1, duration=0.1),
        ]
    )
    session, ws = await _start_fish_session(llm=llm, agent=Agent(instructions="", tools=[look_up]))

    session.generate_reply(user_input="Book a table.")
    await asyncio.sleep(3.0)
    await session.generate_reply(user_input="Are you open?")
    await asyncio.sleep(0.1)
    # the agent has asked something and waits, although the tool is still running
    assert session.agent_state == "thinking"
    assert _flags(ws) == [True, False, True, False]
    await session.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("session_mode", "agent_mode", "told"),
    [
        (None, None, False),  # the default, LiveKit's turn detector
        ("vad", None, False),
        ("manual", None, False),
        ("stt", "vad", False),
        ("vad", "stt", True),
    ],
)
async def test_agent_speech_is_reported_only_if_the_stt_ends_turns(
    job: JobContext, session_mode: str | None, agent_mode: str | None, told: bool
):
    def turn_handling(mode: str | None) -> TurnHandlingOptions:
        return TurnHandlingOptions(turn_detection=mode) if mode else TurnHandlingOptions()

    session, ws = await _start_fish_session(
        vad=FakeVAD(fake_user_speeches=[]),
        turn_handling=turn_handling(session_mode),
        agent=Agent(instructions="", turn_handling=turn_handling(agent_mode)),
    )
    await session.say("Hello.")
    await asyncio.sleep(0.1)
    assert _flags(ws) == ([True, False] if told else [])
    await session.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("mode", ["vad", "manual"])
async def test_agent_speech_is_reported_only_in_auto_mode(job: JobContext, mode: TurnDetectionMode):
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server, turn_detection_mode=mode)
    session = await _start_session(stt)
    ws = await _connected(server)
    await session.say("Hello.")
    await asyncio.sleep(0.1)
    assert _flags(ws) == []
    await session.aclose()


@pytest.mark.virtual_time
async def test_agent_speech_follows_the_turn_detection_in_use(job: JobContext):
    server = FishServer()
    session = await _start_session(
        STT(api_key="test-key", http_session=server),
        tts=FakeTTS(fake_audio_duration=5.0),
        vad=FakeVAD(fake_user_speeches=[]),
    )
    ws = await _connected(server)

    # all during one reply
    speech = session.say("Once upon a time.")
    flags: list[bool] = []
    for mode, speaking in (("stt", True), ("vad", False), ("stt", True), ("manual", False)):
        session.update_options(turn_detection=mode)
        await asyncio.sleep(0.5)
        flags.append(speaking)
        assert _flags(ws) == flags

    # a new connection is told of the mode in use, not of an earlier one
    ws.server_close(4413)
    ws = await _connected(server, 2)
    assert not speech.done()
    assert _flags(ws) == []
    session.update_options(turn_detection="stt")
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True]
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_text_reply_does_not_count_as_speaking(job: JobContext):
    session, ws = await _start_fish_session(llm=_llm(0.5))
    session.output.set_audio_enabled(False)
    await session.generate_reply(user_input="Book a table.")
    await asyncio.sleep(0.1)
    assert _flags(ws) == []
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_new_connection_is_told_that_the_agent_is_speaking(job: JobContext):
    server = FishServer()
    session = await _start_session(
        STT(api_key="test-key", http_session=server), tts=FakeTTS(fake_audio_duration=3.0)
    )
    ws = await _connected(server)
    session.say("Once upon a time.")
    await asyncio.sleep(0.5)
    ws.server_close(4413)

    ws = await _connected(server, 2)
    assert ws.types()[:3] == ["config", "agent_speaking", "audio"]
    assert _flags(ws) == [True]
    await session.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("speaking", [True, False])
@pytest.mark.parametrize("blocked", ["audio", "agent_speaking"])
async def test_a_change_survives_a_disconnect_while_it_is_sent(speaking: bool, blocked: str):
    writing = asyncio.Event()

    class BlockingSocket(FishSocket):
        blocked: str | None = None

        async def send_bytes(self, data: bytes) -> None:
            if msgpack.unpackb(data)["type"] == self.blocked:
                writing.set()
                await asyncio.Event().wait()
            await super().send_bytes(data)

    server = FishServer(BlockingSocket)
    stream = STT(api_key="test-key", http_session=server).stream()
    with patch.object(stream, "_agent_is_speaking", return_value=not speaking) as state:
        # the last 10 ms are less than a chunk, so they are sent only when the change is
        stream.push_frame(_silence(30))
        ws = await _connected(server)
        assert _flags(ws) == ([] if speaking else [True])

        ws.blocked = blocked
        state.return_value = speaking
        stream.push_frame(_silence(20))
        await asyncio.wait_for(writing.wait(), timeout=2)
        ws.server_close(4413)
        stream.push_frame(_silence(20))
        ws = await _connected(server, 2)
    assert ws.types()[:2] == ["config", "agent_speaking" if speaking else "audio"]
    assert _flags(ws) == ([True] if speaking else [])
    await stream.aclose()


@pytest.mark.virtual_time
async def test_a_new_stream_is_told_that_the_agent_is_speaking(job: JobContext):
    server = FishServer()
    session = await _start_session(
        STT(api_key="test-key", http_session=server), tts=FakeTTS(fake_audio_duration=3.0)
    )
    await _connected(server)
    session.say("Once upon a time.")
    await asyncio.sleep(0.5)

    # the session opens the new stream before it closes the old one
    session.clear_user_turn()
    ws = await _connected(server, 2)
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True]
    await session.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("setup", ["session", "agent", "fallback"])
async def test_the_stt_is_found_where_the_session_uses_it(job: JobContext, setup: str):
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server)
    if setup == "session":
        session = await _start_session(stt)
    elif setup == "agent":
        session = await _start_session(FakeSTT(), agent=Agent(instructions="", stt=stt))
    else:
        session = await _start_session(FallbackAdapter([stt, FakeSTT()], vad=None))
    ws = await _connected(server)

    await session.say("Hello.")
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True, False]
    await session.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("primary_uses", ["the same stt", "a fallback", "another stt"])
async def test_a_stream_is_not_told_of_another_sessions_agent(job: JobContext, primary_uses: str):
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server)
    primary = await _start_session(
        {
            "the same stt": stt,
            # the first one works, so the primary session has no stream with Fish Audio
            "a fallback": FallbackAdapter([FakeSTT(), stt], vad=None),
            "another stt": FakeSTT(),
        }[primary_uses]
    )
    await asyncio.sleep(0.1)
    shared = primary_uses == "the same stt"
    other = await _start_session(stt)
    ws = await _connected(server, 2 if shared else 1)
    assert job.primary_session is primary

    await primary.say("Hello.")
    await asyncio.sleep(0.1)
    assert _flags(ws) == []
    if shared:
        assert _flags(server.sockets[0]) == [True, False]

    # only the primary session is followed
    await other.say("Hello.")
    await asyncio.sleep(0.1)
    assert _flags(ws) == []
    await primary.aclose()
    await other.aclose()


@pytest.mark.virtual_time
async def test_an_agent_that_left_the_stt_is_not_reported_to_another_session(job: JobContext):
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server)
    primary = await _start_session(stt)
    other = await _start_session(stt)
    await _connected(server, 2)

    primary.update_agent(Agent(instructions="", stt=FakeSTT()))
    await wait_until(lambda: server.sockets[0].closed)
    await primary.say("Hello.")
    await asyncio.sleep(0.1)
    assert [_flags(ws) for ws in server.sockets] == [[], []]
    await primary.aclose()
    await other.aclose()


@pytest.mark.virtual_time
async def test_the_last_words_before_a_handoff_to_another_stt_are_speech(job: JobContext):
    session, ws = await _start_fish_session()

    # the old agent says this before the handoff, when the new one is already the current agent
    goodbye = session.say("I'll put you through.")
    session.update_agent(Agent(instructions="", stt=FakeSTT()))
    await wait_until(lambda: session.agent_state == "speaking")
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True]
    await goodbye
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_handoff_that_keeps_the_stt_keeps_reporting(job: JobContext):
    class Greeter(Agent):
        async def on_enter(self) -> None:
            self.session.say("Hello again.")

    session, ws = await _start_fish_session()
    await session.say("One moment.")
    await asyncio.sleep(0.1)
    session.update_agent(Greeter(instructions=""))
    await wait_until(lambda: session.agent_state == "speaking")
    await asyncio.sleep(1.2)
    assert not ws.closed
    assert _flags(ws) == [True, False, True, False]
    await session.aclose()


@pytest.mark.virtual_time
async def test_the_stt_leaves_nothing_on_the_session(job: JobContext):
    server = FishServer()
    session = await _start_session(STT(api_key="test-key", http_session=server))
    await _connected(server)
    events = ("agent_state_changed", "function_tools_executed")

    def listeners() -> list[int]:
        return [len(session._events.get(event, ())) for event in events]

    before = listeners()
    for count in range(2, 5):
        stt = STT(api_key="test-key", http_session=server)
        session.current_agent.update_options(stt=stt)
        await _connected(server, count)
    assert listeners() == before == [0, 0]

    await session.say("Hello.")
    await asyncio.sleep(0.1)
    assert [_flags(ws) for ws in server.sockets] == [[], [], [], [True, False]]
    await session.aclose()


@pytest.mark.virtual_time
async def test_an_stt_can_be_used_in_a_second_job():
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server)
    for count in (1, 2):
        room = MagicMock()
        room.name = "fake-room"
        with fake_job_context(room=room):
            session = await _start_session(stt)
            ws = await _connected(server, count)
            await session.say("Hello.")
            await asyncio.sleep(0.1)
            assert _flags(ws) == [True, False]
            await session.aclose()


async def test_the_stt_works_without_a_session(job: JobContext):
    server = FishServer()
    stream = STT(api_key="test-key", http_session=server).stream()
    stream.push_frame(_silence(20))
    # a session that is still starting has no agent yet
    job._primary_agent_session = AgentSession(stt=FakeSTT())
    stream.push_frame(_silence(20))
    ws = await _connected(server)
    assert _flags(ws) == []
    await stream.aclose()
