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
from livekit.agents.voice.agent_activity import AgentActivity
from livekit.agents.voice.events import ConversationItemAddedEvent
from livekit.plugins.fishaudio import STT
from livekit.plugins.fishaudio.stt import SpeechStream, _close_code_to_status

from .fake_io import FakeAudioInput, FakeAudioOutput
from .fake_llm import FakeLLM, FakeLLMResponse
from .fake_stt import FakeSTT, FakeUserSpeech
from .fake_tts import FakeTTS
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


def _agent_session(job: JobContext, stt, *, agent: Agent | None = None) -> AgentSession:
    """The job's session, with an agent that can be heard, but not started."""
    session = AgentSession(stt=stt, turn_handling=TurnHandlingOptions(turn_detection="stt"))
    session._agent = agent or Agent(instructions="")
    session._activity = AgentActivity(session._agent, session)
    session.output.audio = FakeAudioOutput()
    job._primary_agent_session = session
    return session


def _sent(stream: SpeechStream) -> list[dict]:
    messages = []
    while not stream._control_queue.empty():
        messages.append(stream._control_queue.get_nowait())
    return messages


_SPEAKING = {"type": "agent_speaking", "speaking": True}
_SILENT = {"type": "agent_speaking", "speaking": False}


@pytest.mark.virtual_time
async def test_a_session_reports_the_playback_of_a_reply(job: JobContext):
    server = FishServer()
    session = AgentSession(
        stt=STT(api_key="test-key", http_session=server),
        tts=FakeTTS(fake_audio_duration=1.0),
        vad=None,
        turn_handling=TurnHandlingOptions(turn_detection="stt"),
    )
    session.input.audio = FakeAudioInput()
    session.output.audio = FakeAudioOutput()
    await session.start(Agent(instructions=""), record=False)
    await wait_until(lambda: len(server.sockets) == 1 and server.sockets[0].sent)
    ws = server.sockets[0]

    speech = session.say("Once upon a time.")
    await wait_until(lambda: session.agent_state == "speaking")
    await wait_until(lambda: "agent_speaking" in ws.types())
    assert ws.messages()[-1] == _SPEAKING

    await speech
    await wait_until(lambda: ws.messages()[-1] == _SILENT)
    assert ws.types().count("agent_speaking") == 2
    await session.aclose()


def _flags(ws: FishSocket) -> list[bool]:
    return [msg["speaking"] for msg in ws.messages() if msg["type"] == "agent_speaking"]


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
@pytest.mark.parametrize("acknowledges", [True, False])
async def test_a_reply_paused_by_the_vad_is_still_in_progress(job: JobContext, acknowledges: bool):
    # the VAD hears 0.6 s of speech, more than the 0.5 s after which the session pauses the reply
    user_speech = FakeUserSpeech(start_time=1.0, end_time=1.6, transcript="", stt_delay=0.0)
    server = FishServer()
    session = AgentSession(
        stt=STT(api_key="test-key", http_session=server),
        tts=FakeTTS(fake_audio_duration=3.0),
        vad=FakeVAD(fake_user_speeches=[user_speech]),
        turn_handling=TurnHandlingOptions(turn_detection="stt"),
        aec_warmup_duration=None,
    )
    states: list[str] = []
    session.on("agent_state_changed", lambda ev: states.append(ev.new_state))
    session.input.audio = FakeAudioInput()
    session.output.audio = FakeAudioOutput(can_pause=True)
    await session.start(Agent(instructions=""), record=False)
    await wait_until(lambda: len(server.sockets) == 1 and server.sockets[0].sent)
    ws = server.sockets[0]

    speech = session.say("Once upon a time.")
    session.input.audio.push(0.1)
    await asyncio.sleep(1.7)
    assert states[-2:] == ["speaking", "listening"]
    assert _flags(ws) == [True]

    text = "Mm-hm." if acknowledges else "Wait, stop."
    await _user_says(ws, text, turn_index=0, acknowledges=acknowledges)
    await speech
    assert speech.interrupted is not acknowledges
    await wait_until(lambda: _flags(ws)[-1] is False)
    assert _flags(ws) == [True, False]
    await session.aclose()


async def _start_llm_session(
    server: FishServer,
    *,
    ttft: float = 0.5,
    reply: str = "Sure.",
    llm: FakeLLM | None = None,
    agent: Agent | None = None,
    **stt_options,
) -> tuple[AgentSession, FishSocket]:
    llm = llm or FakeLLM(
        fake_responses=[
            FakeLLMResponse(input="Book a table.", content=reply, ttft=ttft, duration=ttft)
        ]
    )
    session = AgentSession(
        stt=STT(api_key="test-key", http_session=server, **stt_options),
        llm=llm,
        tts=FakeTTS(fake_audio_duration=1.0),
        vad=None,
        turn_handling=TurnHandlingOptions(turn_detection="stt"),
        aec_warmup_duration=None,
    )
    session.input.audio = FakeAudioInput()
    session.output.audio = FakeAudioOutput()
    await session.start(agent or Agent(instructions=""), record=False)
    await wait_until(lambda: len(server.sockets) == 1 and server.sockets[0].sent)
    return session, server.sockets[0]


@pytest.mark.virtual_time
async def test_an_acknowledgement_before_the_first_audio_keeps_the_reply(job: JobContext):
    session, ws = await _start_llm_session(FishServer(), ttft=1.5)
    replies = []
    session.on("speech_created", lambda ev: replies.append(ev.speech_handle))

    await _user_says(ws, "Book a table.", turn_index=0, acknowledges=False)
    await wait_until(lambda: session.agent_state == "thinking")
    await asyncio.sleep(0.5)
    assert _flags(ws) == [True]

    await _user_says(ws, "Mm-hm.", turn_index=1, acknowledges=True)
    await wait_until(lambda: session.agent_state == "speaking")
    await replies[0]
    assert len(replies) == 1 and not replies[0].interrupted
    await wait_until(lambda: _flags(ws) == [True, False])
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_slow_reply_stops_counting_as_speech_until_it_plays(job: JobContext):
    session, ws = await _start_llm_session(FishServer(), ttft=3.5)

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
async def test_an_empty_reply_ends_the_wait_for_its_audio(job: JobContext):
    session, ws = await _start_llm_session(FishServer(), ttft=0.5, reply="")

    await _user_says(ws, "Book a table.", turn_index=0, acknowledges=False)
    await wait_until(lambda: session.agent_state == "thinking")
    await asyncio.sleep(0.6)
    assert session.agent_state == "listening"
    assert _flags(ws) == [True, False]
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_reply_prepared_on_a_prediction_is_not_speech(job: JobContext):
    session, ws = await _start_llm_session(FishServer(), ttft=0.2, eager_eot=True)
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


async def test_speech_ends_when_the_agent_is_interrupted(job: JobContext):
    stt = STT(api_key="test-key", http_session=MagicMock())
    session = _agent_session(job, stt)
    stream = _make_stream(stt)
    stream._ws = MagicMock()

    session._update_agent_state("listening")
    assert _sent(stream) == []

    session._update_agent_state("thinking")
    session._update_agent_state("speaking")
    assert _sent(stream) == [_SPEAKING]

    session._update_agent_state("listening")
    assert _sent(stream) == [_SILENT]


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

    stt = STT(api_key="test-key", http_session=MagicMock())
    session = AgentSession(stt=stt, turn_handling=turn_handling(session_mode))
    session._agent = Agent(instructions="", turn_handling=turn_handling(agent_mode))
    session._activity = AgentActivity(session._agent, session)
    session.output.audio = FakeAudioOutput()
    job._primary_agent_session = session
    stream = _make_stream(stt)
    stream._ws = MagicMock()

    session._update_agent_state("thinking")
    session._update_agent_state("speaking")
    session._update_agent_state("listening")
    assert _sent(stream) == ([_SPEAKING, _SILENT] if told else [])


async def test_a_text_reply_does_not_count_as_speaking(job: JobContext):
    stt = STT(api_key="test-key", http_session=MagicMock())
    session = _agent_session(job, stt)
    stream = _make_stream(stt)
    stream._ws = MagicMock()

    session.output.set_audio_enabled(False)
    session._update_agent_state("thinking")
    session._update_agent_state("speaking")
    session._update_agent_state("listening")
    assert _sent(stream) == []


async def test_a_new_connection_is_told_that_the_agent_is_speaking(job: JobContext):
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server)
    session = _agent_session(job, stt)
    stream = stt.stream()
    await wait_until(lambda: len(server.sockets) == 1)

    session._update_agent_state("speaking")
    await wait_until(lambda: server.sockets[0].messages()[-1] == _SPEAKING)
    server.sockets[0].server_close(4413)

    await wait_until(lambda: len(server.sockets) == 2)
    await wait_until(lambda: len(server.sockets[1].sent) >= 2)
    assert server.sockets[1].types()[0] == "config"
    assert server.sockets[1].messages()[1] == _SPEAKING
    await stream.aclose()


@pytest.mark.parametrize("setup", ["session", "agent", "fallback"])
async def test_the_stt_is_found_where_the_session_uses_it(job: JobContext, setup: str):
    stt = STT(api_key="test-key", http_session=MagicMock())
    if setup == "session":
        session = _agent_session(job, stt)
    elif setup == "agent":
        session = _agent_session(job, FakeSTT(), agent=Agent(instructions="", stt=stt))
    else:
        session = _agent_session(job, FallbackAdapter([FakeSTT(), stt]))
    stream = _make_stream(stt)
    stream._ws = MagicMock()

    session._update_agent_state("speaking")
    assert _sent(stream) == [_SPEAKING]


async def test_a_session_with_another_stt_is_not_followed(job: JobContext):
    stt = STT(api_key="test-key", http_session=MagicMock())
    session = _agent_session(job, FakeSTT())
    stream = _make_stream(stt)
    stream._ws = MagicMock()

    session._update_agent_state("speaking")
    assert _sent(stream) == []


@pytest.mark.virtual_time
async def test_sessions_sharing_an_stt_are_not_told_of_each_others_agents(job: JobContext):
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server)
    sessions = []
    for _ in range(2):
        session = AgentSession(
            stt=stt,
            tts=FakeTTS(fake_audio_duration=1.0),
            vad=None,
            turn_handling=TurnHandlingOptions(turn_detection="stt"),
        )
        session.input.audio = FakeAudioInput()
        session.output.audio = FakeAudioOutput()
        await session.start(Agent(instructions=""), record=False)
        sessions.append(session)
    await wait_until(lambda: len(server.sockets) == 2 and bool(server.sockets[1].sent))
    primary, other = sessions
    assert job.primary_session is primary

    await other.say("Hello.")
    await primary.say("Hello.")
    assert [_flags(ws) for ws in server.sockets] == [[], []]

    # alone again, the primary session is told
    await other.aclose()
    await primary.say("Hello.")
    await wait_until(lambda: _flags(server.sockets[0]) == [True, False])
    assert _flags(server.sockets[1]) == []
    await primary.aclose()


async def test_the_stt_works_without_a_session(job: JobContext):
    stt = STT(api_key="test-key", http_session=MagicMock())
    _make_stream(stt)
    # a session that is still starting has no agent yet
    job._primary_agent_session = AgentSession(stt=stt)
    _make_stream(stt)
    assert stt._agent_session is None


async def test_a_closed_stt_stops_following_the_agent(job: JobContext):
    stt = STT(api_key="test-key", http_session=FishServer())
    session = _agent_session(job, stt)
    stt.stream()
    await stt.aclose()

    session._update_agent_state("speaking")
    assert not stt._agent_speaking


@pytest.mark.virtual_time
async def test_an_agent_that_left_the_stt_is_not_reported_to_another_session(job: JobContext):
    server = FishServer()
    stt = STT(api_key="test-key", http_session=server)
    sessions = []
    for _ in range(2):
        session = AgentSession(
            stt=stt,
            tts=FakeTTS(fake_audio_duration=1.0),
            vad=None,
            turn_handling=TurnHandlingOptions(turn_detection="stt"),
        )
        session.input.audio = FakeAudioInput()
        session.output.audio = FakeAudioOutput()
        await session.start(Agent(instructions=""), record=False)
        sessions.append(session)
    await wait_until(lambda: len(server.sockets) == 2 and bool(server.sockets[1].sent))
    primary, other = sessions

    primary.update_agent(Agent(instructions="", stt=FakeSTT()))
    await wait_until(lambda: server.sockets[0].closed)
    await primary.say("Hello.")
    await asyncio.sleep(0.1)
    assert [_flags(ws) for ws in server.sockets] == [[], []]

    await primary.aclose()
    await other.aclose()


@pytest.mark.virtual_time
async def test_the_last_words_before_a_handoff_to_another_stt_are_speech(job: JobContext):
    session, ws = await _start_llm_session(FishServer(), ttft=0.5)

    # the old agent says this before the handoff, when the new one is already the current agent
    goodbye = session.say("I'll put you through.")
    session.update_agent(Agent(instructions="", stt=FakeSTT()))
    await wait_until(lambda: session.agent_state == "speaking")
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True]
    await goodbye
    await session.aclose()


@pytest.mark.virtual_time
async def test_the_reply_after_a_slow_tool_counts_as_speech(job: JobContext):
    @function_tool
    async def look_up() -> str:
        await asyncio.sleep(4.0)
        flags_during_tool.extend(_flags(ws))
        return "A table is free."

    flags_during_tool: list[bool] = []

    call = FunctionToolCall(name="look_up", arguments="{}", call_id="1")
    llm = FakeLLM(
        fake_responses=[
            FakeLLMResponse(
                input="Book a table.",
                content="Let me look.",
                ttft=0.1,
                duration=0.1,
                tool_calls=[call],
            ),
            FakeLLMResponse(input="A table is free.", content="Done.", ttft=1.0, duration=1.0),
        ]
    )
    session, ws = await _start_llm_session(
        FishServer(), llm=llm, agent=Agent(instructions="", tools=[look_up])
    )
    tools_done = asyncio.Event()
    session.on("function_tools_executed", lambda _: tools_done.set())
    replies = []
    session.on("speech_created", lambda ev: replies.append(ev.speech_handle))

    await _user_says(ws, "Book a table.", turn_index=0, acknowledges=False)
    await tools_done.wait()
    assert flags_during_tool == [True, False]

    # the agent has the result and prepares the second part of its reply
    await asyncio.sleep(0.3)
    assert session.agent_state == "thinking"
    assert _flags(ws) == [True, False, True]

    await _user_says(ws, "Mm-hm.", turn_index=1, acknowledges=True)
    await replies[0]
    assert len(replies) == 1 and not replies[0].interrupted
    await wait_until(lambda: _flags(ws) == [True, False, True, False])
    await session.aclose()


@pytest.mark.virtual_time
async def test_a_quick_tool_does_not_extend_the_wait_for_audio(job: JobContext):
    @function_tool
    async def look_up() -> str:
        await asyncio.sleep(1.4)
        return "A table is free."

    call = FunctionToolCall(name="look_up", arguments="{}", call_id="1")
    llm = FakeLLM(
        fake_responses=[
            FakeLLMResponse(
                input="Book a table.", content="", ttft=0.1, duration=0.1, tool_calls=[call]
            ),
            FakeLLMResponse(input="A table is free.", content="Done.", ttft=1.5, duration=1.5),
        ]
    )
    session, ws = await _start_llm_session(
        FishServer(), llm=llm, agent=Agent(instructions="", tools=[look_up])
    )
    tools_done = asyncio.Event()
    session.on("function_tools_executed", lambda _: tools_done.set())

    await _user_says(ws, "Book a table.", turn_index=0, acknowledges=False)
    await wait_until(lambda: session.agent_state == "thinking")
    await asyncio.sleep(1.9)
    assert tools_done.is_set()
    assert _flags(ws) == [True]

    # nothing has been heard for 2 seconds, although the tool returned in between
    await asyncio.sleep(0.2)
    assert session.agent_state == "thinking"
    assert _flags(ws) == [True, False]

    await wait_until(lambda: session.agent_state == "speaking")
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True, False, True]
    await session.aclose()


@pytest.mark.virtual_time
async def test_agent_speech_is_not_reported_after_a_switch_to_the_vad(job: JobContext):
    server = FishServer()
    session = AgentSession(
        stt=STT(api_key="test-key", http_session=server),
        tts=FakeTTS(fake_audio_duration=1.0),
        vad=FakeVAD(fake_user_speeches=[]),
    )
    session.input.audio = FakeAudioInput()
    session.output.audio = FakeAudioOutput()
    agent = Agent(instructions="", turn_handling=TurnHandlingOptions(turn_detection="stt"))
    await session.start(agent, record=False)
    await wait_until(lambda: len(server.sockets) == 1 and server.sockets[0].sent)
    ws = server.sockets[0]

    await session.say("Hello.")
    await wait_until(lambda: _flags(ws) == [True, False])

    # the agent keeps the setting it was created with
    session.update_options(turn_detection="vad")
    assert agent.turn_detection == "stt"
    await session.say("Hello.")
    await asyncio.sleep(0.1)
    assert _flags(ws) == [True, False]

    session.update_options(turn_detection="stt")
    await session.say("Hello.")
    await wait_until(lambda: _flags(ws) == [True, False, True, False])
    await session.aclose()
