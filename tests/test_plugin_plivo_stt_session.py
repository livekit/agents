"""Plivo STT in an agent session: keyterms, flushes, turn ends, usage and closing."""

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock

import pytest

from livekit.agents.stt import SpeechEvent, SpeechEventType as Type

from .stt_harness.discovery import provider_by_name
from .stt_harness.drivers import make_audio_segments, open_stream, push_audio
from .stt_reconnect import wait_until
from .test_plugin_plivo_stt import SECOND, _finish, _results, _Session, _stt

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


@pytest.fixture
def session() -> _Session:
    return _Session()


def _keyterm(session: _Session, index: int) -> str:
    return session.requests[index][1]["params"].get("keyterm", "")


async def _collect(stream: Any, events: list[SpeechEvent]) -> None:
    async for event in stream:
        events.append(event)


async def test_session_keyterms_join_the_users_on_streams_and_recognize(session: _Session) -> None:
    speech_to_text = _stt(session, keyterms=["Siobhan"])
    stream = speech_to_text.stream()
    await wait_until(lambda: len(session.sockets) == 1)
    speech_to_text._update_session_keyterms(["Siobhan"])  # already the user's: no reconnect

    speech_to_text._update_session_keyterms(["Siobhan", "Velachery"])
    await wait_until(lambda: len(session.sockets) == 2)
    assert _keyterm(session, 1) == "Siobhan,Velachery"

    speech_to_text.update_options(keyterms=["Koramangala"])  # the session's stay
    await wait_until(lambda: len(session.sockets) == 3)
    assert _keyterm(session, 2) == "Koramangala,Siobhan,Velachery"
    await stream.aclose()

    session.body = json.dumps({"language": "en", "channels": [{"transcript": "Hi"}]})
    await speech_to_text.recognize(SECOND)
    assert _keyterm(session, 3) == "Koramangala,Siobhan,Velachery"


async def test_session_keyterms_stay_within_the_servers_word_limit(session: _Session) -> None:
    user = [f"user{index}" for index in range(99)]
    speech_to_text = _stt(session, keyterms=user)

    speech_to_text._update_session_keyterms(["two words", "one"])
    session.body = json.dumps({"language": "en", "channels": [{"transcript": "Hi"}]})
    await speech_to_text.recognize(SECOND)

    assert _keyterm(session, 0).split(",") == [*user, "one"]  # 100 words: "two words" is left out


async def test_an_empty_final_answers_a_finalize(session: _Session) -> None:
    stream = _stt(session).stream()
    await wait_until(lambda: len(session.sockets) == 1)
    ws = session.sockets[0]

    stream.flush()
    ws.respond({**_results("", final=True), "from_finalize": True})
    ws.respond({**_results(".", final=True), "from_finalize": True})  # a late full stop
    ws.respond(_results(".", final=True))  # unasked: still not a transcript
    events = await _finish(stream)

    finals = [e.alternatives[0].text for e in events if e.type == Type.FINAL_TRANSCRIPT]
    assert finals == ["", ""]
    assert Type.START_OF_SPEECH not in [e.type for e in events]


async def test_aclose_closes_the_streams_and_not_the_http_session(session: _Session) -> None:
    session.close = AsyncMock()  # type: ignore[attr-defined]
    speech_to_text = _stt(session)
    streams = [speech_to_text.stream(), speech_to_text.stream()]
    await wait_until(lambda: len(session.sockets) == 2)

    await speech_to_text.aclose()

    assert all(ws.closed for ws in session.sockets)
    assert all(stream._task.done() for stream in streams)
    session.close.assert_not_called()  # type: ignore[attr-defined]


@pytest.mark.parametrize("session_keyterms", [False, True])
async def test_new_options_wait_for_the_end_of_the_speech(
    session: _Session, session_keyterms: bool
) -> None:
    speech_to_text = _stt(session)
    stream = speech_to_text.stream()
    await wait_until(lambda: len(session.sockets) == 1)
    ws = session.sockets[0]
    events: list[SpeechEvent] = []
    collector = asyncio.create_task(_collect(stream, events))

    ws.respond({"type": "SpeechStarted"})
    ws.respond(_results("I want to"))
    await wait_until(lambda: len(events) == 2)
    if session_keyterms:
        speech_to_text._update_session_keyterms(["Plivo"])
    else:
        speech_to_text.update_options(keyterms=["Plivo"])
    await asyncio.sleep(1)
    assert len(session.sockets) == 1  # the user is still speaking

    ws.respond(_results("I want to book a table", final=True, end=True))
    await wait_until(lambda: len(session.sockets) == 2)
    stream.end_input()
    await collector

    assert _keyterm(session, 1) == "Plivo"
    assert [e.type for e in events if e.type != Type.RECOGNITION_USAGE] == [
        Type.START_OF_SPEECH,
        Type.INTERIM_TRANSCRIPT,
        Type.FINAL_TRANSCRIPT,
        Type.END_OF_SPEECH,
    ]


async def test_the_end_of_speech_carries_when_the_speech_ended(session: _Session) -> None:
    stream = _stt(session).stream()
    await wait_until(lambda: len(session.sockets) == 1)
    ws = session.sockets[0]
    stream.start_time_offset = 10.0

    ws.respond(_results("Hello", final=True, end=True))
    ws.respond(
        _results("Hi", final=True, end=True, words=[{"word": "Hi", "start": 1.0, "end": 1.2}])
    )
    ws.respond(_results("again", final=True))
    ws.respond({"type": "UtteranceEnd", "last_word_end": 2.25})
    ws.respond(_results("third", final=True))
    ws.respond({"type": "UtteranceEnd"})  # no last word end: the last final's
    events = [e for e in await _finish(stream) if e.type == Type.END_OF_SPEECH]

    assert [(e.alternatives[0].text, e.alternatives[0].end_time) for e in events] == [
        ("Hello", 11.5),
        ("Hi", 11.2),  # its last word's end, not the result's window
        ("", 12.25),
        ("third", 11.5),
    ]


async def test_usage_is_reported_during_the_stream_and_counted_once(session: _Session) -> None:
    stream = _stt(session).stream()
    await wait_until(lambda: len(session.sockets) == 1)
    ws = session.sockets[0]
    events: list[SpeechEvent] = []
    collector = asyncio.create_task(_collect(stream, events))

    stream.push_frame(SECOND)
    await wait_until(lambda: len(ws.sent) == 20)
    await asyncio.sleep(5)
    usage = [e.recognition_usage.audio_duration for e in events if e.recognition_usage]
    assert usage == pytest.approx([1.0])

    stream.end_input()
    await collector
    usage = [e.recognition_usage.audio_duration for e in events if e.recognition_usage]
    assert usage == pytest.approx([1.0, 0.5])  # the Metadata's 1.5 s in all


async def _wait_for(events: list[SpeechEvent], event_type: Type, count: int = 1) -> SpeechEvent:
    await wait_until(lambda: sum(e.type == event_type for e in events) >= count)
    return [e for e in events if e.type == event_type][count - 1]


@pytest.mark.usefixtures("job_process")
async def test_wire_a_flush_with_nothing_left_gets_its_empty_final(monkeypatch) -> None:
    provider = provider_by_name("plivo")
    async with open_stream(provider, monkeypatch) as (stream, collector, server, events, errors):
        first, tail = make_audio_segments(provider)
        push_audio(stream, provider, first)
        push_audio(stream, provider, tail)
        stream.flush()
        assert (await _wait_for(events, Type.FINAL_TRANSCRIPT)).alternatives[0].text

        stream.flush()

        assert (await _wait_for(events, Type.FINAL_TRANSCRIPT, 2)).alternatives[0].text == ""
        assert not errors


@pytest.mark.usefixtures("job_process")
async def test_wire_an_utterance_end_carries_the_last_words_end(monkeypatch) -> None:
    provider = provider_by_name("plivo")
    async with open_stream(provider, monkeypatch) as (stream, collector, server, events, errors):
        push_audio(stream, provider, make_audio_segments(provider)[0])
        await wait_until(lambda: len(server.connections) == 1)
        server.connections[0].send({"type": "SpeechStarted"})
        server.connections[0].send({"type": "UtteranceEnd", "last_word_end": 0.25})

        end = await _wait_for(events, Type.END_OF_SPEECH)

        assert end.alternatives[0].end_time == stream.start_time_offset + 0.25
        assert not errors


@pytest.mark.usefixtures("job_process")
async def test_wire_session_keyterms_reach_the_handshake(monkeypatch) -> None:
    provider = provider_by_name("plivo")
    async with open_stream(provider, monkeypatch) as (stream, collector, server, events, errors):
        for segment in make_audio_segments(provider):
            push_audio(stream, provider, segment)
        stream.flush()
        await _wait_for(events, Type.FINAL_TRANSCRIPT)

        stream._stt._update_session_keyterms(["Plivo", "Mayna"])

        await wait_until(lambda: len(server.connections) == 2)
        assert server.connections[1].protocol.keyterm == "Plivo,Mayna"
        assert not errors
