from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from livekit import rtc
from livekit.agents import APIConnectionError, stt, vad
from livekit.plugins.google.beta.gemini_stt import STT

pytestmark = [pytest.mark.plugin("google"), pytest.mark.virtual_time]


@pytest.mark.usefixtures("job_process")
@pytest.mark.real_time
async def test_earlier_turn_complete_cannot_replace_the_last_transcript(monkeypatch):
    from dataclasses import replace

    from .stt_harness.discovery import provider_by_name
    from .stt_harness.drivers import make_audio_segments, open_stream, push_audio
    from .stt_harness.server import json_message

    provider = provider_by_name("gemini")

    class EarlierTurn(provider.protocol):
        async def receive(self, message):
            data = json_message(message)
            realtime = data.get("realtimeInput", data.get("realtime_input", {}))
            if realtime.get("audioStreamEnd", realtime.get("audio_stream_end")):
                await self.connection.acknowledge({"serverContent": {"turnComplete": True}})
            await super().receive(message)

    provider = replace(provider, protocol=EarlierTurn)
    async with open_stream(provider, monkeypatch) as (stream, collector, server, events, errors):
        server.release_results.clear()
        for segment in make_audio_segments(provider):
            push_audio(stream, provider, segment)
        stream.end_input()
        await asyncio.wait_for(server.final_requested.wait(), 1)
        await asyncio.sleep(0.05)
        assert not collector.done()
        server.release_results.set()
        await asyncio.wait_for(collector, 1)
        assert _texts(events, stt.SpeechEventType.FINAL_TRANSCRIPT) == ["first tail"]
        assert not errors


@pytest.mark.usefixtures("job_process")
@pytest.mark.real_time
async def test_unanswered_active_turn_is_a_timeout(monkeypatch):
    from livekit.agents import APITimeoutError

    from .stt_harness.discovery import provider_by_name
    from .stt_harness.drivers import make_audio_segments, open_stream, push_audio
    from .stt_harness.protocol import Transcript
    from .stt_harness.server import STTServer

    provider = provider_by_name("gemini")
    first = make_audio_segments(provider)[0]
    server = STTServer(provider, segments=(first,))
    server.processing_stalled = True
    server.release_results.clear()
    async with open_stream(provider, monkeypatch, server=server) as (
        stream,
        collector,
        _,
        events,
        _,
    ):
        push_audio(stream, provider, first)
        await asyncio.wait_for(server.wait_for_audio(len(first.audio)), 1)
        # a partial opens a turn, so the drain must wait for its final
        await server.connections[0].protocol.send_transcript(
            Transcript(first.text, False, 0, 0.4, 0)
        )

        async def wait_for_partial():
            while not any(event.alternatives for event in events):
                await asyncio.sleep(0.01)

        await asyncio.wait_for(wait_for_partial(), 1)
        stream.end_input()
        with pytest.raises(APITimeoutError):
            await asyncio.wait_for(collector, provider.final_response_timeout + 1)


class _Transcription:
    def __init__(
        self,
        text: str | None,
        *,
        finished: bool | None = None,
        language_code: str | None = None,
    ) -> None:
        self.text = text
        self.finished = finished
        self.language_code = language_code


class _ServerContent:
    def __init__(
        self,
        *,
        input_transcription: _Transcription | None = None,
        interim_input_transcription: _Transcription | None = None,
        turn_complete: bool | None = None,
        generation_complete: bool | None = None,
    ) -> None:
        self.input_transcription = input_transcription
        self.interim_input_transcription = interim_input_transcription
        self.turn_complete = turn_complete
        self.generation_complete = generation_complete


class _VoiceActivity:
    def __init__(
        self,
        voice_activity_type: Any,
        *,
        audio_offset: str | None = None,
    ) -> None:
        self.voice_activity_type = voice_activity_type
        self.audio_offset = audio_offset


class _Message:
    def __init__(
        self,
        server_content: _ServerContent | None = None,
        *,
        voice_activity: _VoiceActivity | None = None,
    ) -> None:
        self.server_content = server_content
        self.voice_activity = voice_activity


def _frame() -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=b"\x00" * 320,
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=160,
    )


async def _drain(
    messages: list[_Message], *, complete: bool = True, **stt_kwargs: Any
) -> list[stt.SpeechEvent]:
    """Run a stream against a scripted set of Live API messages."""
    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        mock_client = MagicMock()
        client_cls.return_value = mock_client

        mock_session = AsyncMock()
        mock_client.aio.live.connect.return_value.__aenter__.return_value = mock_session
        remaining = iter(messages)
        completion_sent = False

        async def receive():  # type: ignore[no-untyped-def]
            nonlocal completion_sent
            for message in remaining:
                yield message
                if message.server_content and message.server_content.turn_complete:
                    return
            if complete and not completion_sent:
                completion_sent = True
                yield _Message(_ServerContent(turn_complete=True))
            elif complete:
                await asyncio.Future()

        mock_session.receive = MagicMock(side_effect=receive)

        google_stt = STT(api_key="test-key", **stt_kwargs)
        stream = google_stt.stream()
        stream.push_frame(_frame())
        stream.end_input()

        return [event async for event in stream]


def _texts(events: list[stt.SpeechEvent], event_type: stt.SpeechEventType) -> list[str]:
    return [e.alternatives[0].text for e in events if e.type == event_type]


@pytest.mark.asyncio
async def test_finalized_transcript_is_emitted_on_arrival() -> None:
    """The message shapes captured from a live gemini-3.5-transcribe-live session.

    Both streams carry a complete hypothesis rather than deltas: the interims are
    resent in full while the user speaks, and `input_transcription` is the finalized,
    authoritative transcript for the turn (re-transcribed, so its wording can differ
    from the interims). It is the final -- no accumulation, and no waiting on a
    completion flag.
    """
    events = await _drain(
        [
            _Message(_ServerContent(interim_input_transcription=_Transcription("Greetings."))),
            _Message(
                _ServerContent(interim_input_transcription=_Transcription("Greetings, welcome"))
            ),
            _Message(
                _ServerContent(
                    input_transcription=_Transcription("Greetings, welcome to the age of AI.")
                )
            ),
            _Message(_ServerContent(generation_complete=True)),
        ]
    )

    assert _texts(events, stt.SpeechEventType.FINAL_TRANSCRIPT) == [
        "Greetings, welcome to the age of AI."
    ]
    # the finalized transcript must not also surface as an interim
    assert _texts(events, stt.SpeechEventType.INTERIM_TRANSCRIPT) == [
        "Greetings.",
        "Greetings, welcome",
    ]


@pytest.mark.asyncio
async def test_each_turn_finalizes_separately() -> None:
    """A session yields one `input_transcription` per speech turn.

    Captured live by splitting the sample audio with 3s of silence: two turns, two
    complete transcripts. Accumulating them would concatenate separate utterances.
    """
    events = await _drain(
        [
            _Message(_ServerContent(input_transcription=_Transcription("First utterance."))),
            _Message(_ServerContent(generation_complete=True)),
            _Message(_ServerContent(input_transcription=_Transcription("Second utterance."))),
            _Message(_ServerContent(generation_complete=True)),
        ]
    )

    assert _texts(events, stt.SpeechEventType.FINAL_TRANSCRIPT) == [
        "First utterance.",
        "Second utterance.",
    ]


@pytest.mark.asyncio
async def test_back_to_back_finals_without_completion_between_them() -> None:
    """Two finalized transcripts must stay separate even with no completion signal."""
    events = await _drain(
        [
            _Message(_ServerContent(input_transcription=_Transcription("First utterance."))),
            _Message(_ServerContent(input_transcription=_Transcription("Second utterance."))),
        ]
    )

    assert _texts(events, stt.SpeechEventType.FINAL_TRANSCRIPT) == [
        "First utterance.",
        "Second utterance.",
    ]
    assert _speech_types(events) == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]


@pytest.mark.asyncio
async def test_cumulative_interims_are_not_concatenated() -> None:
    """Each interim is a full snapshot, so it replaces the previous one."""
    events = await _drain(
        [
            _Message(_ServerContent(interim_input_transcription=_Transcription("I am"))),
            _Message(_ServerContent(interim_input_transcription=_Transcription("I am a human"))),
        ]
    )

    assert _texts(events, stt.SpeechEventType.INTERIM_TRANSCRIPT) == ["I am", "I am a human"]


@pytest.mark.asyncio
async def test_interim_only_turn_still_commits() -> None:
    """If no finalized transcript arrives, the turn must not be dropped."""
    events = await _drain(
        [
            _Message(_ServerContent(interim_input_transcription=_Transcription("hello there"))),
            _Message(_ServerContent(generation_complete=True)),
        ]
    )

    assert _texts(events, stt.SpeechEventType.FINAL_TRANSCRIPT) == ["hello there"]


@pytest.mark.asyncio
async def test_completion_after_a_final_does_not_duplicate_it() -> None:
    events = await _drain(
        [
            _Message(_ServerContent(interim_input_transcription=_Transcription("hello"))),
            _Message(_ServerContent(input_transcription=_Transcription("Hello."))),
            _Message(_ServerContent(generation_complete=True)),
        ]
    )

    assert _texts(events, stt.SpeechEventType.FINAL_TRANSCRIPT) == ["Hello."]


@pytest.mark.asyncio
async def test_completion_without_any_transcript_emits_nothing() -> None:
    """A bare generation_complete must not emit an empty final."""
    events = await _drain([_Message(_ServerContent(generation_complete=True))])

    assert _texts(events, stt.SpeechEventType.FINAL_TRANSCRIPT) == []


async def test_interim_followed_by_close_is_not_successful_completion() -> None:
    with pytest.raises(APIConnectionError):
        await _drain(
            [_Message(_ServerContent(interim_input_transcription=_Transcription("unfinished")))],
            complete=False,
        )


@pytest.mark.asyncio
async def test_detected_language_is_reported() -> None:
    events = await _drain(
        [
            _Message(
                _ServerContent(input_transcription=_Transcription("bonjour", language_code="fr-FR"))
            ),
        ]
    )

    finals = [e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert len(finals) == 1
    assert finals[0].alternatives[0].language == "fr-FR"


@pytest.mark.asyncio
async def test_configured_language_is_used_when_none_is_detected() -> None:
    events = await _drain([_Message(_ServerContent(input_transcription=_Transcription("hi")))])

    finals = [e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert finals[0].alternatives[0].language == "en-US"


# The message text Gemini closes a duration-capped session with, from a live session log.
_GOAWAY = (
    "received 1008 (policy violation) Connection aborted because the client failed to "
    "close the connection after receiving a GoAway signal once the session duration "
    "limit was reached"
)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (Exception(_GOAWAY), True),
        (Exception("1008 None. ... after receiving a GoAway signal once the session durat"), True),
        (
            Exception("1007 The requested combination of response modalities is not supported"),
            False,
        ),
        (Exception("429 RESOURCE_EXHAUSTED"), False),
    ],
)
def test_session_duration_close_is_classified(error: Exception, expected: bool) -> None:
    """A duration rollover is routine -- the retry layer reconnects -- so it must not be
    logged as a failure every ten minutes."""
    from livekit.plugins.google.beta.gemini_stt import _is_session_duration_close

    assert _is_session_duration_close(error) is expected


@pytest.mark.parametrize("turn_complete, expected_retries", [(False, 2), (True, 0)])
async def test_provider_progress_resets_retries_without_transcript(turn_complete, expected_retries):
    from types import SimpleNamespace

    from livekit.plugins.google.beta.gemini_stt import RecognizeStream

    class Session:
        async def receive(self):
            yield _Message(_ServerContent(turn_complete=turn_complete))

    stream = RecognizeStream.__new__(RecognizeStream)
    stream._opts = SimpleNamespace(language="en-US", mode=None)
    stream._on_provider_progress = None
    stream._num_retries = 2
    await stream._receive_loop(Session())
    assert stream._num_retries == expected_retries


def _one_turn(*, delay: float = 0.0):  # type: ignore[no-untyped-def]
    """A Live session that completes one empty turn, then stays open (receive() runs
    once per turn)."""
    calls = 0

    async def receive():  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        if calls > 1:
            await asyncio.Future()
        await asyncio.sleep(delay)
        yield _Message(_ServerContent(turn_complete=True))

    return receive


async def test_smart_mode_is_sent_to_the_live_session() -> None:
    from google.genai import types

    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        mock_client = MagicMock()
        client_cls.return_value = mock_client
        mock_session = AsyncMock()
        mock_client.aio.live.connect.return_value.__aenter__.return_value = mock_session

        mock_session.receive = MagicMock(side_effect=_one_turn())

        stream = STT(model="gemini-transcribe-live-1", mode="smart", api_key="k").stream()
        stream.push_frame(_frame())
        stream.end_input()
        _ = [event async for event in stream]

    kwargs = mock_client.aio.live.connect.call_args.kwargs
    assert kwargs["model"] == "gemini-transcribe-live-1"
    transcription = kwargs["config"].input_audio_transcription
    assert transcription.mode == types.AudioTranscriptionConfigMode.SMART


def _live_config(disabled: bool):
    from google.genai import types

    return types.RealtimeInputConfig(
        automatic_activity_detection=types.AutomaticActivityDetection(disabled=disabled)
    )


@pytest.mark.parametrize("framework_flush", [True, False])
async def test_manual_activity_wraps_only_nonempty_segments(framework_flush: bool) -> None:
    from google.genai import types

    ends = asyncio.Queue[None]()

    async def receive() -> AsyncIterator[_Message]:
        while True:
            await ends.get()
            yield _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_END))
            yield _Message(_ServerContent(turn_complete=True))

    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        session = AsyncMock()
        client_cls.return_value.aio.live.connect.return_value.__aenter__.return_value = session
        session.receive = receive
        session.send_realtime_input.side_effect = lambda **kw: (
            ends.put_nowait(None) if "activity_end" in kw else None
        )
        engine = STT(api_key="k", realtime_input_config=_live_config(True))
        if not framework_flush:
            engine.capabilities.manual_flush = False
        async with engine.stream() as stream:
            assert stream.manual_flush is framework_flush
            stream.flush()
            stream.push_frame(_frame())
            stream.push_frame(_speech_frame())
            stream.flush()
            stream.flush()
            stream.push_frame(_speech_frame())
            stream.end_input()
            _ = [event async for event in stream]

    assert [tuple(c.kwargs) for c in session.send_realtime_input.await_args_list] == [
        ("activity_start",),
        ("audio",),
        ("audio",),
        ("activity_end",),
        ("activity_start",),
        ("audio",),
        ("activity_end",),
    ]


@pytest.mark.real_time
async def test_manual_commit_flushes_gemini_without_vad() -> None:
    from livekit.agents import Agent, AgentSession

    audio = asyncio.Event()
    ended = asyncio.Event()

    async def send(**kwargs: Any) -> None:
        if "audio" in kwargs:
            audio.set()
        if "activity_end" in kwargs:
            ended.set()

    async def receive() -> AsyncIterator[_Message]:
        await ended.wait()
        yield _Message(_ServerContent(input_transcription=_Transcription("Hello.")))
        await asyncio.Future()

    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        client_cls.return_value.aio.aclose = AsyncMock()
        live = client_cls.return_value.aio.live.connect.return_value.__aenter__.return_value
        live.send_realtime_input = send
        live.receive = receive
        engine = STT(api_key="k", realtime_input_config=_live_config(True))
        session = AgentSession(
            stt=engine,
            turn_handling={"turn_detection": "manual"},
            session_close_transcript_timeout=0.0,
            aec_warmup_duration=None,
        )
        await session.start(Agent(instructions="test"))
        try:
            assert session._activity and session._activity._audio_recognition
            session._activity._audio_recognition._push_audio(_frame())
            await asyncio.wait_for(audio.wait(), timeout=2)
            assert not ended.is_set()
            assert await session.commit_user_turn(skip_reply=True) == "Hello."
        finally:
            await session.aclose()
            await engine.aclose()


def test_vad_preserves_caller_input_config() -> None:
    from google.genai import types

    config = types.RealtimeInputConfig(
        automatic_activity_detection=types.AutomaticActivityDetection()
    )
    with patch("livekit.plugins.google.beta.gemini_stt.Client"):
        engine = STT(api_key="k", vad=_TestVAD(), realtime_input_config=config)
    assert config.automatic_activity_detection.disabled is None
    assert engine._opts.realtime_input_config.automatic_activity_detection.disabled is True


def test_vad_rejects_conflicting_activity_detection_and_unary_models() -> None:
    with pytest.raises(ValueError, match="automatic activity detection"):
        STT(api_key="k", vad=_TestVAD(), realtime_input_config=_live_config(False))
    with pytest.raises(ValueError, match="Live transcription model"):
        STT(api_key="k", vad=_TestVAD(), model="gemini-transcribe-1")


class _TestVAD(vad.VAD):
    def __init__(self) -> None:
        super().__init__(capabilities=vad.VADCapabilities(update_interval=0.01))

    def stream(self) -> vad.VADStream:
        return _TestVADStream(self)


class _TestVADStream(vad.VADStream):
    """Emit only boundaries. The sender must not depend on VAD audio or timestamps."""

    async def _main_task(self) -> None:
        speaking = False
        async for frame in self._input_ch:
            if not isinstance(frame, rtc.AudioFrame):
                break
            if any(frame.data) == speaking:
                continue
            speaking = not speaking
            self._event_ch.send_nowait(
                vad.VADEvent(
                    type=vad.VADEventType.START_OF_SPEECH
                    if speaking
                    else vad.VADEventType.END_OF_SPEECH,
                    samples_index=0,
                    timestamp=0,
                    speech_duration=0,
                    silence_duration=0,
                )
            )


def _speech_frame() -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=b"\x01\x00" * 160, sample_rate=16000, num_channels=1, samples_per_channel=160
    )


@pytest.mark.parametrize("configured", [False, True])
async def test_local_vad_delays_only_the_next_activity_start(configured: bool) -> None:
    from google.genai import types

    first_end = asyncio.Event()
    next_audio = asyncio.Event()
    starts = asyncio.Queue[None]()
    ends = asyncio.Queue[None]()
    sent: list[str] = []
    audio: list[bytes] = []

    async def send(**kwargs: Any) -> None:
        sent.extend(kwargs)
        if "activity_start" in kwargs:
            starts.put_nowait(None)
        if "audio" in kwargs:
            audio.append(kwargs["audio"].data)
            if first_end.is_set() and kwargs["audio"].data == _speech_frame().data.tobytes():
                next_audio.set()
        if "activity_end" in kwargs:
            first_end.set()
            ends.put_nowait(None)

    async def receive() -> AsyncIterator[_Message]:
        for start, offset in [("0.020s", "0.050s"), ("0.070s", "0.080s")]:
            await starts.get()
            yield _Message(
                voice_activity=_VoiceActivity(
                    types.VoiceActivityType.ACTIVITY_START, audio_offset=start
                )
            )
            await ends.get()
            yield _Message(_ServerContent(generation_complete=True))
            await next_audio.wait()
            sent.append("ack")
            yield _Message(
                voice_activity=_VoiceActivity(
                    types.VoiceActivityType.ACTIVITY_END, audio_offset=offset
                )
            )
        await asyncio.Future()

    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        connect = client_cls.return_value.aio.live.connect
        session = connect.return_value.__aenter__.return_value
        session.receive = receive
        session.send_realtime_input = send
        engine = STT(
            api_key="k",
            vad=_TestVAD(),
            realtime_input_config=_live_config(True) if configured else None,
        )
        async with engine.stream() as stream:
            assert not stream.manual_flush
            for frame in [_frame(), _frame(), _speech_frame(), _speech_frame(), _frame()]:
                stream.push_frame(frame)
            await asyncio.wait_for(first_end.wait(), timeout=1)
            for frame in [_frame(), _frame(), _speech_frame()]:
                stream.push_frame(frame)
            stream.end_input()
            events = [event async for event in stream]
            session_start = stream._session_clock.session_start

    config = connect.call_args.kwargs["config"].realtime_input_config
    assert config.automatic_activity_detection.disabled
    assert session_start is not None
    assert [
        e.speech_start_time - session_start.wall_timestamp
        for e in events
        if e.speech_start_time is not None
    ] == pytest.approx([0.02, 0.07], abs=1e-6)
    assert [
        e.alternatives[0].end_time for e in events if e.type == stt.SpeechEventType.END_OF_SPEECH
    ] == pytest.approx([0.05, 0.08])
    assert sent[0] == "audio"
    assert [s for s in sent if s != "audio"] == [
        "activity_start",
        "activity_end",
        "ack",
        "activity_start",
        "activity_end",
        "ack",
    ]
    silence, speech = _frame().data.tobytes(), _speech_frame().data.tobytes()
    assert audio == [silence, silence, speech, speech, silence, silence, silence, speech]


@pytest.mark.parametrize("next_speech", [False, True])
async def test_vocabulary_reconnect_waits_for_local_speech_during_ack(next_speech: bool) -> None:
    messages = asyncio.Queue[_Message]()
    sent: list[str] = []

    async def send(**kwargs: Any) -> None:
        sent.extend(kwargs)

    async def receive() -> AsyncIterator[_Message]:
        while True:
            yield await messages.get()

    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        connect = client_cls.return_value.aio.live.connect
        session = connect.return_value.__aenter__.return_value
        session.receive = receive
        session.send_realtime_input = send
        engine = STT(api_key="k", vad=_TestVAD())
        async with engine.stream() as stream:
            stream.push_frame(_speech_frame())
            messages.put_nowait(_activity("ACTIVITY_START"))
            await asyncio.sleep(0.01)
            engine._update_session_keyterms(["Paris"])
            stream.push_frame(_frame())
            await asyncio.sleep(0.01)
            assert sent[-1] == "activity_end"

            # The next frames arrive before Gemini acknowledges the first end.
            stream.push_frame(_speech_frame() if next_speech else _frame())
            await asyncio.sleep(0.01)
            assert sent[-1] == "audio"
            assert sent.count("activity_start") == 1
            messages.put_nowait(_Message(_ServerContent(input_transcription=_Transcription("one"))))
            messages.put_nowait(_activity("ACTIVITY_END"))
            await asyncio.sleep(0.01)
            if next_speech:
                assert connect.call_count == 1
                assert sent.count("activity_start") == 2
                messages.put_nowait(_activity("ACTIVITY_START"))
                stream.push_frame(_frame())
                await asyncio.sleep(0.01)
                assert sent[-1] == "activity_end"
                messages.put_nowait(_activity("ACTIVITY_END"))
                await asyncio.sleep(0.01)
                assert connect.call_count == 1
                messages.put_nowait(
                    _Message(_ServerContent(input_transcription=_Transcription("two")))
                )
                await asyncio.sleep(0.01)

            assert connect.call_count == 2
            assert connect.call_args.kwargs[
                "config"
            ].input_audio_transcription.custom_vocabulary == ["Paris"]


async def test_local_vad_streams_silence_without_activity_signals() -> None:
    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        session = AsyncMock()
        client_cls.return_value.aio.live.connect.return_value.__aenter__.return_value = session
        session.receive = MagicMock(side_effect=_one_turn())
        async with STT(api_key="k", vad=_TestVAD()).stream() as stream:
            stream.push_frame(_frame())
            stream.flush()
            stream.flush()
            stream.end_input()
            _ = [event async for event in stream]
        session.send_realtime_input.assert_awaited_once()
        assert (
            session.send_realtime_input.await_args.kwargs["audio"].data == _frame().data.tobytes()
        )


@pytest.mark.parametrize("configured", [False, True])
async def test_automatic_detection_streams_audio_continuously(configured: bool) -> None:
    config = _live_config(False) if configured else None
    if config is not None:
        config.automatic_activity_detection.silence_duration_ms = 300
        config.automatic_activity_detection.prefix_padding_ms = 100
    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        connect = client_cls.return_value.aio.live.connect
        session = AsyncMock()
        connect.return_value.__aenter__.return_value = session
        session.receive = MagicMock(side_effect=_one_turn())
        async with STT(api_key="k", realtime_input_config=config).stream() as stream:
            assert not stream.manual_flush
            stream.push_frame(_frame())
            stream.flush()
            stream.push_frame(_frame())
            stream.end_input()
            _ = [event async for event in stream]

    assert connect.call_args.kwargs["config"].realtime_input_config == config
    assert [tuple(c.kwargs) for c in session.send_realtime_input.await_args_list] == [
        ("audio",),
        ("audio",),
        ("audio_stream_end",),
    ]


@pytest.mark.parametrize("max_retry", [0, 1])
@pytest.mark.parametrize("local_vad", [False, True])
async def test_manual_flush_timeout_preserves_queued_audio_for_retry(
    max_retry: int, local_vad: bool
) -> None:
    from livekit.agents import APIConnectOptions, APITimeoutError

    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        first, retry = AsyncMock(), AsyncMock()
        connect = client_cls.return_value.aio.live.connect
        connect.return_value.__aenter__.side_effect = [first, retry]
        first.receive = MagicMock(side_effect=_one_turn())
        retry.receive = MagicMock(side_effect=_one_turn())
        engine = STT(
            api_key="k",
            vad=_TestVAD() if local_vad else None,
            realtime_input_config=_live_config(True),
        )
        async with engine.stream(
            conn_options=APIConnectOptions(max_retry=max_retry, final_response_timeout=0.5)
        ) as stream:
            stream.push_frame(_speech_frame())
            stream.flush()
            stream.push_frame(_speech_frame())
            stream.end_input()
            if max_retry:
                _ = [event async for event in stream]
            else:
                with pytest.raises(APITimeoutError):
                    _ = [event async for event in stream]

        segment = (
            [("audio",), ("activity_start",), ("activity_end",)]
            if local_vad
            else [("activity_start",), ("audio",), ("activity_end",)]
        )
        assert [tuple(c.kwargs) for c in first.send_realtime_input.await_args_list] == segment
        assert [tuple(c.kwargs) for c in retry.send_realtime_input.await_args_list] == (
            segment if max_retry else []
        )


def test_unary_model_rejects_live_input_config() -> None:
    from google.genai import types

    with pytest.raises(ValueError, match="requires a Live transcription model"):
        STT(model="gemini-transcribe-1", realtime_input_config=types.RealtimeInputConfig())


async def test_smart_live_finals_report_only_what_each_turn_changed() -> None:
    """In smart mode every final is the whole document so far, not the turn."""
    events = await _drain(
        [
            _Message(_ServerContent(interim_input_transcription=_Transcription("book a flight"))),
            _Message(_ServerContent(input_transcription=_Transcription("Book a flight."))),
            _Message(_ServerContent(turn_complete=True)),
            _Message(_ServerContent(interim_input_transcription=_Transcription("to paris"))),
            _Message(_ServerContent(input_transcription=_Transcription("Book a flight to Paris."))),
            _Message(_ServerContent(turn_complete=True)),
            # "delete to Paris": a deletion adds no words, but the document changed
            _Message(_ServerContent(interim_input_transcription=_Transcription("delete that"))),
            _Message(_ServerContent(input_transcription=_Transcription("Book a flight."))),
            _Message(_ServerContent(turn_complete=True)),
            # "clear it": a cleared document leaves the text unset
            _Message(_ServerContent(interim_input_transcription=_Transcription("clear it"))),
            _Message(_ServerContent(input_transcription=_Transcription(None))),
            _Message(_ServerContent(turn_complete=True)),
        ],
        mode="smart",
    )

    finals = [e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert [e.alternatives[0].text for e in finals] == ["Book a flight.", "to Paris.", "", ""]
    assert [e.alternatives[0].metadata for e in finals] == [
        {"document": "Book a flight."},
        {"document": "Book a flight to Paris."},
        {"document": "Book a flight."},
        {"document": ""},
    ]

    # the spoken instruction is cleared before each deletion's final, so a consumer
    # doesn't commit "delete that" as the user's turn
    texts = [(e.type, e.alternatives[0].text) for e in events if e.alternatives]
    for instruction in ("delete that", "clear it"):
        i = texts.index((stt.SpeechEventType.INTERIM_TRANSCRIPT, instruction))
        assert texts[i + 1] == (stt.SpeechEventType.INTERIM_TRANSCRIPT, "")
        assert texts[i + 2] == (stt.SpeechEventType.FINAL_TRANSCRIPT, "")


async def test_smart_mode_does_not_commit_the_spoken_instruction() -> None:
    """In smart mode the interim is the instruction, so completion without a document
    final must not turn it into the user's turn."""
    events = await _drain(
        [
            _Message(_ServerContent(interim_input_transcription=_Transcription("delete that"))),
            _Message(_ServerContent(turn_complete=True)),
        ],
        mode="smart",
    )
    assert _texts(events, stt.SpeechEventType.FINAL_TRANSCRIPT) == []
    # and the instruction doesn't stay the last interim, which a manual commit would
    # send as the user's turn
    assert _texts(events, stt.SpeechEventType.INTERIM_TRANSCRIPT) == ["delete that", ""]


async def test_smart_unchanged_document_clears_the_spoken_instruction() -> None:
    """A document final that changes nothing means the edit was discarded: no final,
    but the instruction mustn't stay the last interim."""
    events = await _drain(
        [
            _Message(_ServerContent(input_transcription=_Transcription("Book a flight."))),
            _Message(_ServerContent(turn_complete=True)),
            _Message(_ServerContent(interim_input_transcription=_Transcription("undo that"))),
            _Message(_ServerContent(input_transcription=_Transcription("Book a flight."))),
            _Message(_ServerContent(turn_complete=True)),
        ],
        mode="smart",
    )
    assert _texts(events, stt.SpeechEventType.FINAL_TRANSCRIPT) == ["Book a flight."]
    assert _texts(events, stt.SpeechEventType.INTERIM_TRANSCRIPT)[-2:] == ["undo that", ""]


@pytest.mark.parametrize(
    "previous, document, expected",
    [
        ("", "Book a flight.", "Book a flight."),
        ("", ".NET is supported.", ".NET is supported."),
        ("Book a flight.", "Book a flight to Paris.", "to Paris."),
        ("Book a flight.", "Book a flight. To Paris.", "To Paris."),
        ("Book a flight to Paris.", "Book a flight to Rome.", "Rome."),
        ("I like Paris.", "I like Parisian.", "Parisian."),
        ("The meeting is Monday in room 42.", "The meeting is Tuesday in room 42.", "Tuesday"),
        ("Take notes. Send them.", "Take notes.", ""),
        ("Hello world.", "Hello", ""),
        ("Hello world.", "", ""),
        # symbols that change a word's meaning are part of it
        ("Use C++.", "Use C#.", "C#."),
        ("The temperature is -5.", "The temperature is 5.", "5."),
        # unspaced scripts are diffed by character, so an append isn't the whole document
        ("\u3002", "\u3002\u3002", "\u3002"),
        (
            "\u6211\u60f3\u8ba2\u673a\u7968\u3002",
            "\u6211\u60f3\u8ba2\u673a\u7968\u3002\u53bb\u5df4\u9ece\u3002",
            "\u53bb\u5df4\u9ece\u3002",
        ),
        (
            "\u6211\u60f3\u53bb\u5df4\u9ece\u3002",
            "\u6211\u60f3\u53bb\u7f57\u9a6c\u3002",
            "\u7f57\u9a6c",
        ),
        (
            "\u6771\u4eac\u306b\u884c\u304d\u305f\u3044\u3002",
            "\u6771\u4eac\u306b\u884c\u304d\u305f\u3044\u3002\u660e\u65e5\u3002",
            "\u660e\u65e5\u3002",
        ),
        (
            "Order \u5bff\u53f8 please.",
            "Order \u5bff\u53f8 and \u5929\u3077\u3089 please.",
            "and \u5929\u3077\u3089",
        ),
        # Thai marks stay on their letter, and a rewrite reports the whole Thai run
        ("\u0e02\u0e49\u0e32\u0e27", "\u0e02\u0e48\u0e32\u0e27", "\u0e02\u0e48\u0e32\u0e27"),
        (
            "\u0e09\u0e31\u0e19\u0e01\u0e34\u0e19\u0e02\u0e49\u0e32\u0e27",
            "\u0e09\u0e31\u0e19\u0e01\u0e34\u0e19\u0e02\u0e49\u0e32\u0e27 \u0e41\u0e25\u0e49\u0e27",
            "\u0e41\u0e25\u0e49\u0e27",
        ),
        # a fullwidth number is reported whole
        (
            "\u5728\u5eab\u306f\uff11\uff15\u500b\u3067\u3059\u3002",
            "\u5728\u5eab\u306f\uff12\uff15\u500b\u3067\u3059\u3002",
            "\uff12\uff15",
        ),
        ("\uff11\uff0e\uff10", "\uff11\uff0e\uff15", "\uff11\uff0e\uff15"),
        # two edits in one Thai phrase are reported once
        (
            "\u0e09\u0e31\u0e19\u0e01\u0e34\u0e19\u0e02\u0e49\u0e32\u0e27\u0e01\u0e31\u0e1a\u0e44\u0e01\u0e48",
            "\u0e09\u0e31\u0e19\u0e0a\u0e2d\u0e1a\u0e02\u0e49\u0e32\u0e27\u0e01\u0e31\u0e1a\u0e44\u0e02\u0e48",
            "\u0e09\u0e31\u0e19\u0e0a\u0e2d\u0e1a\u0e02\u0e49\u0e32\u0e27\u0e01\u0e31\u0e1a\u0e44\u0e02\u0e48",
        ),
        # commas separate fullwidth list items rather than joining a number
        (
            "\u7f16\u53f7\u662f\uff11\uff0c\uff12\uff0c\uff13\u3002",
            "\u7f16\u53f7\u662f\uff11\uff0c\uff13\u3002",
            "",
        ),
        (
            "\u7f16\u53f7\u662f\uff11\uff0c\uff12\u3002",
            "\u7f16\u53f7\u662f\uff11\uff0c\uff12\uff0c\uff13\u3002",
            "\uff13\u3002",
        ),
        # a thousands separator keeps the number whole
        (
            "\u4fa1\u683c\u306f\uff11\uff0c\uff12\uff10\uff10\u5186\u3002",
            "\u4fa1\u683c\u306f\uff11\uff0c\uff13\uff10\uff10\u5186\u3002",
            "\uff11\uff0c\uff13\uff10\uff10",
        ),
        (
            "\u4fa1\u683c\u306f\uff11\uff0c\uff12\uff10\uff10\u5186\u3002",
            "\u4fa1\u683c\u306f\uff12\uff10\uff10\u5186\u3002",
            "\uff12\uff10\uff10",
        ),
        # a deletion among repeated words reports nothing new
        ("Yes. No. Yes. Yes.", "Yes. Yes. Yes.", ""),
        # a period before a digit is part of the number
        ("Take 5 mg.", "Take .5 mg.", ".5"),
        # Khmer and Burmese append per syllable, stacked consonants included
        (
            "\u1781\u17d2\u1789\u17bb\u17c6\u1785\u1784\u17cb",
            "\u1781\u17d2\u1789\u17bb\u17c6\u1785\u1784\u17cb\u1791\u17c5",
            "\u1791\u17c5",
        ),
        (
            "\u1000\u103b\u103d\u1014\u103a",
            "\u1000\u103b\u103d\u1014\u103a\u101e\u103d\u102c\u1038",
            "\u101e\u103d\u102c\u1038",
        ),
        # and a Khmer rewrite reports the whole run, like Thai
        (
            "\u1781\u17d2\u1789\u17bb\u17c6\u1785\u1784\u17cb\u1791\u17c5",
            "\u1781\u17d2\u1789\u17bb\u17c6\u1785\u1784\u17cb\u1798\u1780",
            "\u1781\u17d2\u1789\u17bb\u17c6\u1785\u1784\u17cb\u1798\u1780",
        ),
        # a number in local digits is one token, like a fullwidth one
        (
            "\u1041\u1040\u1040 \u1000\u103b\u1015\u103a",
            "\u1042\u1040\u1040 \u1000\u103b\u1015\u103a",
            "\u1042\u1040\u1040",
        ),
        (
            "\u1041\u1040\u1040 \u1000\u103b\u1015\u103a",
            "\u1041\u1040 \u1000\u103b\u1015\u103a",
            "\u1041\u1040",
        ),
        (
            "\u0e23\u0e32\u0e04\u0e32\u0e51\u0e52\u0e50\u0e1a\u0e32\u0e17",
            "\u0e23\u0e32\u0e04\u0e32\u0e51\u0e53\u0e50\u0e1a\u0e32\u0e17",
            "\u0e51\u0e53\u0e50",
        ),
        ("\u17e1,\u17e2\u17e0\u17e0", "\u17e1,\u17e3\u17e0\u17e0", "\u17e1,\u17e3\u17e0\u17e0"),
    ],
)
def test_smart_turn_text(previous: str, document: str, expected: str) -> None:
    from livekit.plugins.google.beta.gemini_stt import _smart_turn_text

    assert _smart_turn_text(previous, document) == expected


async def test_live_audio_is_reported_as_recognition_usage() -> None:
    """Live returns no token counts, so usage is the audio sent: one report per final,
    plus whatever was sent after the last one, adding up to the whole stream."""
    from livekit.agents.metrics import STTMetrics

    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        mock_client = MagicMock()
        client_cls.return_value = mock_client
        mock_session = AsyncMock()
        mock_client.aio.live.connect.return_value.__aenter__.return_value = mock_session
        sent = asyncio.Event()
        mock_session.send_realtime_input.side_effect = lambda **_: sent.set()

        turns = 0

        async def receive():  # type: ignore[no-untyped-def]
            nonlocal turns
            turns += 1
            if turns > 1:  # the session stays open after its one turn
                await asyncio.Future()
            await sent.wait()  # the final arrives after some audio has gone out
            yield _Message(_ServerContent(input_transcription=_Transcription("hello")))
            yield _Message(_ServerContent(turn_complete=True))

        mock_session.receive = MagicMock(side_effect=receive)

        google_stt = STT(api_key="test-key")
        metrics: list[STTMetrics] = []
        google_stt.on("metrics_collected", metrics.append)

        stream = google_stt.stream()
        for _ in range(3):
            stream.push_frame(_frame())
        stream.end_input()
        events = [event async for event in stream]

    usage = [e for e in events if e.type == stt.SpeechEventType.RECOGNITION_USAGE]
    assert len(_texts(events, stt.SpeechEventType.FINAL_TRANSCRIPT)) == 1
    assert 1 <= len(usage) <= 2  # at the final, and the remainder at teardown
    assert all(e.recognition_usage and e.recognition_usage.audio_duration > 0 for e in usage)
    assert sum(e.recognition_usage.audio_duration for e in usage) == pytest.approx(0.03)

    stt_metrics = [m for m in metrics if m.audio_duration > 0]
    assert sum(m.audio_duration for m in stt_metrics) == pytest.approx(0.03)
    assert all(
        m.streamed and m.metadata and m.metadata.model_name == google_stt.model for m in stt_metrics
    )


async def test_live_usage_is_reported_during_long_silence() -> None:
    """Audio with no final is reported every MAX_UNREPORTED_AUDIO seconds, not only at
    teardown, when the session may have stopped listening for metrics."""
    with (
        patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls,
        patch("livekit.plugins.google.beta.gemini_stt.MAX_UNREPORTED_AUDIO", 0.025),
    ):
        mock_client = MagicMock()
        client_cls.return_value = mock_client
        mock_session = AsyncMock()
        mock_client.aio.live.connect.return_value.__aenter__.return_value = mock_session

        mock_session.receive = MagicMock(side_effect=_one_turn(delay=0.5))

        stream = STT(api_key="k").stream()
        for _ in range(6):
            stream.push_frame(_frame())
        stream.end_input()
        events = [event async for event in stream]

    usage = [e.recognition_usage.audio_duration for e in events if e.recognition_usage]
    assert usage[0] == pytest.approx(0.03)  # reported mid-stream, before teardown
    assert sum(usage) == pytest.approx(0.06)


async def test_client_is_built_once_and_closed() -> None:
    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        mock_client = MagicMock()
        mock_client.aio.aclose = AsyncMock()
        client_cls.return_value = mock_client
        mock_session = AsyncMock()
        mock_client.aio.live.connect.return_value.__aenter__.return_value = mock_session

        mock_session.receive = MagicMock(side_effect=_one_turn())

        google_stt = STT(api_key="k")
        for _ in range(2):
            stream = google_stt.stream()
            stream.push_frame(_frame())
            stream.end_input()
            _ = [event async for event in stream]
        await google_stt.aclose()

    assert client_cls.call_count == 1
    assert mock_client.aio.live.connect.call_count == 2
    mock_client.aio.aclose.assert_awaited_once()


def _api_version(**stt_kwargs: Any) -> str | None:
    """The api_version the Gemini API client is finally built with."""
    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        client_cls.return_value.vertexai = False
        STT(api_key="k", **stt_kwargs)
    http_options = client_cls.call_args.kwargs["http_options"]
    if http_options is None:
        return None
    if isinstance(http_options, dict):
        return http_options.get("api_version")
    return http_options.api_version


def test_gemini_api_client_defaults_to_v1beta(monkeypatch: pytest.MonkeyPatch) -> None:
    """google-genai defaults to v1, where Live transcription 404s on the handshake."""
    monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)
    assert _api_version() == "v1beta"


def test_a_chosen_api_version_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)
    assert _api_version(http_options={"api_version": "v1alpha"}) == "v1alpha"
    monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1alpha")
    assert _api_version() is None  # left to the SDK, which reads the variable
    monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "")
    assert _api_version() == "v1beta"  # blank leaves the SDK on v1, so it doesn't count


def test_vertex_keeps_its_own_api_version(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)
    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        client_cls.return_value.vertexai = True
        STT(vertexai=True, project="p", location="eu")
    assert client_cls.call_count == 1
    assert client_cls.call_args.kwargs["location"] == "eu"


def _word(
    text: str,
    start: str | None,
    end: str | None,
    speaker: str | None = None,
    language_code: str = "en",
) -> SimpleNamespace:
    return SimpleNamespace(
        type="word_info",
        text=text,
        start_offset=start,
        end_offset=end,
        speaker=speaker,
        language_code=language_code,
    )


def _interaction(
    text: str, annotations: list[SimpleNamespace], status: str = "completed"
) -> SimpleNamespace:
    """The shape of an Interactions API transcription result."""
    return SimpleNamespace(
        status=status,
        output_text=text,
        steps=[
            SimpleNamespace(content=[SimpleNamespace(type="audio", annotations=None)]),
            SimpleNamespace(content=[SimpleNamespace(type="text", annotations=annotations)]),
        ],
    )


def _unary_stt(**stt_kwargs: Any) -> tuple[STT, MagicMock]:
    """A gemini-transcribe-1 STT on a mocked client; patch stays active only while built."""
    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        mock_client = MagicMock()
        mock_client.vertexai = False
        client_cls.return_value = mock_client
        google_stt = STT(model="gemini-transcribe-1", api_key="k", **stt_kwargs)
    return google_stt, mock_client


async def _recognize(
    interaction: SimpleNamespace, **stt_kwargs: Any
) -> tuple[stt.SpeechEvent, dict[str, Any]]:
    google_stt, mock_client = _unary_stt(**stt_kwargs)
    mock_client.aio.interactions.create = AsyncMock(return_value=interaction)
    event = await google_stt.recognize([_frame()])
    return event, mock_client.aio.interactions.create.call_args.kwargs


async def test_unary_model_returns_words_with_timestamps_and_speakers() -> None:
    event, kwargs = await _recognize(
        _interaction(
            "hi there",
            [_word("hi", "0.100s", "0.300s", "spk_1"), _word("there", "0.350s", "0.700s", "spk_2")],
        ),
        word_timestamps=True,
        diarization=True,
    )

    assert kwargs["model"] == "gemini-transcribe-1"
    assert kwargs["store"] is False
    assert kwargs["input"][0]["type"] == "audio"
    assert kwargs["input"][0]["mime_type"] == "audio/wav"
    assert kwargs["generation_config"] == {
        "transcription_config": {
            "language_codes": ["en-US"],
            "mode": {
                "type": "verbatim",
                "timestamp_granularities": ["word"],
                "diarization_mode": "speaker",
            },
        }
    }

    assert event.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    data = event.alternatives[0]
    assert data.text == "hi there"
    assert data.words == ["hi", "there"]
    assert [(w.start_time, w.end_time, w.speaker_id) for w in data.words] == [
        (0.1, 0.3, "spk_1"),
        (0.35, 0.7, "spk_2"),
    ]
    assert (data.start_time, data.end_time) == (0.1, 0.7)
    assert data.speaker_id is None  # two speakers, so no single one for the utterance
    assert data.language == "en"


async def test_unary_diarization_asks_for_word_timestamps() -> None:
    """Without timestamps, speaker labels come per segment, which aren't words."""
    _, kwargs = await _recognize(_interaction("hi", []), diarization=True)
    assert kwargs["generation_config"]["transcription_config"]["mode"] == {
        "type": "verbatim",
        "timestamp_granularities": ["word"],
        "diarization_mode": "speaker",
    }


async def test_unary_segment_annotations_are_not_words() -> None:
    event, kwargs = await _recognize(
        _interaction("hola amigos", [_word("hola amigos", None, None, language_code="es")]),
        language=None,
    )
    assert kwargs["generation_config"] == {"transcription_config": {"mode": "verbatim"}}
    assert event.alternatives[0].words is None
    assert event.alternatives[0].language == "es"  # detected, not a configured hint


@pytest.mark.parametrize("status", ["failed", "incomplete"])
async def test_unary_unfinished_interaction_is_an_error(status: str) -> None:
    from livekit.agents import APIConnectOptions

    google_stt, mock_client = _unary_stt()
    mock_client.aio.interactions.create = AsyncMock(
        return_value=_interaction("partial", [], status=status)
    )
    with pytest.raises(APIConnectionError, match=status):
        await google_stt.recognize([_frame()], conn_options=APIConnectOptions(max_retry=0))


async def test_unary_smart_mode_is_sent_as_a_plain_mode() -> None:
    event, kwargs = await _recognize(
        _interaction("Hello world.", []),
        mode="smart",
        language=None,
        custom_vocabulary=["LiveKit"],
    )
    assert kwargs["generation_config"] == {
        "transcription_config": {"custom_vocabulary": ["LiveKit"], "mode": "smart"}
    }
    assert event.alternatives[0].text == "Hello world."
    assert event.alternatives[0].words is None


async def test_unary_language_comes_from_language_codes() -> None:
    event, _ = await _recognize(_interaction("hola", []), language_codes=["es-ES"])
    assert event.alternatives[0].language == "es-ES"  # no annotations, so the hint


@pytest.mark.parametrize("model", ["gemini-transcribe-1", "models/gemini-transcribe-1"])
def test_unary_model_does_not_stream(model: str) -> None:
    with patch("livekit.plugins.google.beta.gemini_stt.Client"):
        google_stt = STT(model=model, api_key="k")
    assert google_stt.capabilities.streaming is False
    assert google_stt.capabilities.offline_recognize is True
    with pytest.raises(NotImplementedError):
        google_stt.stream()


@pytest.mark.parametrize("model", ["gemini-transcribe-live-1", "gemini-3.5-transcribe-live"])
async def test_live_model_does_not_recognize(model: str) -> None:
    with patch("livekit.plugins.google.beta.gemini_stt.Client"):
        live_stt = STT(model=model, api_key="k")
    assert live_stt.capabilities.streaming is True
    assert live_stt.capabilities.offline_recognize is False
    with pytest.raises(NotImplementedError):
        await live_stt.recognize([_frame()])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "gemini-transcribe-live-1", "diarization": True},
        {"model": "gemini-transcribe-live-1", "word_timestamps": True},
        {"model": "gemini-transcribe-1", "mode": "smart", "diarization": True},
        {"model": "gemini-transcribe-1", "diarization": True, "custom_vocabulary": ["x"]},
        {"model": "gemini-transcribe-1", "word_timestamps": True, "custom_vocabulary": ["x"]},
    ],
)
def test_word_options_need_the_unary_model_in_verbatim_mode(kwargs: dict[str, Any]) -> None:
    with patch("livekit.plugins.google.beta.gemini_stt.Client"), pytest.raises(ValueError):
        STT(api_key="k", **kwargs)


@pytest.mark.parametrize(
    "stt_kwargs, limit, message",
    [
        ({"diarization": True}, "MAX_DIARIZATION_DURATION", "diarizes at most"),
        ({}, "MAX_INLINE_REQUEST_BYTES", "inline request limit"),
        ({"word_timestamps": True}, "MAX_INLINE_REQUEST_BYTES", "inline request limit"),
    ],
)
async def test_unary_clip_over_the_limit_is_rejected(
    stt_kwargs: dict[str, Any], limit: str, message: str
) -> None:
    with (
        patch(f"livekit.plugins.google.beta.gemini_stt.{limit}", 0.005),
        pytest.raises(ValueError, match=message),
    ):
        await _recognize(_interaction("hi", []), **stt_kwargs)


@pytest.mark.parametrize("samples, sample_rate", [(160, 16000), (4801, 48000), (0, 16000)])
async def test_unary_encoded_size_is_computed_before_encoding(
    samples: int, sample_rate: int
) -> None:
    """The size check must match the payload that would be sent, without building it."""
    frame = rtc.AudioFrame(
        data=bytes(2 * samples),
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=samples,
    )
    google_stt, mock_client = _unary_stt()
    mock_client.aio.interactions.create = AsyncMock(return_value=_interaction("hi", []))
    await google_stt.recognize([frame])
    sent = len(mock_client.aio.interactions.create.call_args.kwargs["input"][0]["data"])

    # one byte under the real payload size rejects it, without encoding
    with (
        patch("livekit.plugins.google.beta.gemini_stt.MAX_INLINE_REQUEST_BYTES", sent - 1),
        patch.object(rtc.AudioFrame, "to_wav_bytes", side_effect=AssertionError("encoded")),
        pytest.raises(ValueError, match="inline request limit"),
    ):
        await google_stt.recognize([frame])


@pytest.mark.parametrize("status, retryable", [(403, False), (429, True)])
async def test_unary_status_errors_keep_their_http_status(status: int, retryable: bool) -> None:
    from google.genai import _interactions

    from livekit.agents import APIConnectOptions, APIStatusError

    response = SimpleNamespace(status_code=status, request=None)
    error = _interactions.APIStatusError("denied", response=response, body=None)
    google_stt, mock_client = _unary_stt()
    mock_client.aio.interactions.create = AsyncMock(side_effect=error)
    with pytest.raises(APIStatusError) as raised:
        await google_stt.recognize([_frame()], conn_options=APIConnectOptions(max_retry=0))

    assert raised.value.status_code == status
    assert raised.value.retryable is retryable
    assert "denied" not in str(raised.value)


async def test_unary_connection_error_is_a_connection_error() -> None:
    from google.genai import _interactions

    from livekit.agents import APIConnectOptions

    google_stt, mock_client = _unary_stt()
    mock_client.aio.interactions.create = AsyncMock(
        side_effect=_interactions.APIConnectionError(request=None)
    )
    with pytest.raises(APIConnectionError):
        await google_stt.recognize([_frame()], conn_options=APIConnectOptions(max_retry=0))


async def test_unary_audio_is_resampled_to_the_configured_rate() -> None:
    import base64
    import io
    import wave

    frame_48k = rtc.AudioFrame(
        data=bytes(2 * 4800), sample_rate=48000, num_channels=1, samples_per_channel=4800
    )
    google_stt, mock_client = _unary_stt()
    mock_client.aio.interactions.create = AsyncMock(return_value=_interaction("hi", []))
    await google_stt.recognize([frame_48k])

    data = mock_client.aio.interactions.create.call_args.kwargs["input"][0]["data"]
    with wave.open(io.BytesIO(base64.b64decode(data))) as wav:
        assert wav.getframerate() == 16000


@pytest.mark.parametrize(
    "model, location, env_location, expected",
    [
        ("gemini-transcribe-1", None, None, "us"),
        ("gemini-transcribe-1", "eu", None, "eu"),
        ("gemini-transcribe-live-1", None, None, "us"),
        ("gemini-3.5-transcribe-live", None, None, "global"),
        ("gemini-transcribe-live-1", None, "eu", "eu"),
        ("gemini-transcribe-live-1", "us", "eu", "us"),
        ("gemini-transcribe-1", None, "global", "us"),
        ("gemini-transcribe-live-1", None, "global", "us"),
        ("gemini-transcribe-1", None, "us-central1", "us"),
        ("gemini-transcribe-live-1", None, "us-central1", "us"),
        ("gemini-3.5-transcribe-live", None, "us-central1", "us-central1"),
    ],
)
def test_vertex_location_default_depends_on_the_model(
    model: str,
    location: str | None,
    env_location: str | None,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vertex serves gemini-transcribe-1 and gemini-transcribe-live-1 in us and eu, and
    rejects both in global; gemini-3.5-transcribe-live is served in global as well.
    GOOGLE_CLOUD_LOCATION is shared with other Google clients, so the us/eu-only models
    take it only when it's us or eu; location= comes before both."""
    if env_location:
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", env_location)
    else:
        monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    kwargs: dict[str, Any] = {"location": location} if location else {}
    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        client_cls.return_value.vertexai = True
        STT(model=model, vertexai=True, project="p", **kwargs)
    assert client_cls.call_args.kwargs["location"] == expected


def _speech_types(events: list[stt.SpeechEvent]) -> list[stt.SpeechEventType]:
    return [e.type for e in events if e.type != stt.SpeechEventType.RECOGNITION_USAGE]


@pytest.mark.asyncio
async def test_voice_activity_emits_start_and_end_of_speech_before_final() -> None:
    """ACTIVITY_START / ACTIVITY_END emit START_OF_SPEECH / END_OF_SPEECH, and a trailing
    input_transcription + turn_complete for the same turn do not emit duplicate events."""
    from google.genai import types

    events = await _drain(
        [
            _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_START)),
            _Message(_ServerContent(interim_input_transcription=_Transcription("hello"))),
            _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_END)),
            _Message(_ServerContent(input_transcription=_Transcription("Hello."))),
            _Message(_ServerContent(turn_complete=True)),
        ]
    )

    assert _speech_types(events) == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.INTERIM_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
    ]
    assert _texts(events, stt.SpeechEventType.FINAL_TRANSCRIPT) == ["Hello."]


@pytest.mark.asyncio
async def test_voice_activity_preserves_audio_offsets() -> None:
    """audio_offset on ACTIVITY_START and ACTIVITY_END propagates to speech timing fields."""
    from google.genai import types

    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        mock_client = MagicMock()
        client_cls.return_value = mock_client
        mock_session = AsyncMock()
        mock_client.aio.live.connect.return_value.__aenter__.return_value = mock_session

        sent = asyncio.Event()
        mock_session.send_realtime_input.side_effect = lambda **_: sent.set()
        turns = 0

        async def receive():  # type: ignore[no-untyped-def]
            nonlocal turns
            turns += 1
            if turns > 1:
                await asyncio.Future()
            await sent.wait()
            yield _Message(
                voice_activity=_VoiceActivity(
                    types.VoiceActivityType.ACTIVITY_START, audio_offset="0.250s"
                )
            )
            yield _Message(_ServerContent(input_transcription=_Transcription("Hello.")))
            yield _Message(
                voice_activity=_VoiceActivity(
                    types.VoiceActivityType.ACTIVITY_END, audio_offset="1.400s"
                )
            )
            yield _Message(_ServerContent(turn_complete=True))

        mock_session.receive = MagicMock(side_effect=receive)

        stream = STT(api_key="test-key").stream()
        stream.start_time_offset = 7.0
        session_start = stream._session_clock.session_start
        stream.push_frame(_frame())
        stream.end_input()
        events = [event async for event in stream]

    start = next(e for e in events if e.type == stt.SpeechEventType.START_OF_SPEECH)
    end = next(e for e in events if e.type == stt.SpeechEventType.END_OF_SPEECH)
    assert session_start is not None
    assert start.speech_start_time is not None
    assert start.speech_start_time - session_start.wall_timestamp == pytest.approx(
        stream.start_time_offset + 0.25
    )
    assert len(end.alternatives) == 1
    assert end.alternatives[0].end_time == pytest.approx(stream.start_time_offset + 1.4)


@pytest.mark.asyncio
async def test_speech_events_emitted_from_turn_boundaries_without_voice_activity() -> None:
    """Turns without voice_activity still emit paired START_OF_SPEECH and END_OF_SPEECH."""
    events = await _drain(
        [
            _Message(_ServerContent(interim_input_transcription=_Transcription("first"))),
            _Message(_ServerContent(input_transcription=_Transcription("First."))),
            _Message(_ServerContent(generation_complete=True)),
            _Message(_ServerContent(input_transcription=_Transcription("Second."))),
            _Message(_ServerContent(turn_complete=True)),
        ]
    )

    assert _speech_types(events) == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.INTERIM_TRANSCRIPT,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]


@pytest.mark.asyncio
async def test_duplicate_and_late_voice_activity_events_are_handled_cleanly() -> None:
    """Duplicate or unmatched ACTIVITY_START/END are deduplicated and do not suppress the next turn."""
    from google.genai import types

    events = await _drain(
        [
            # stray leading ACTIVITY_END before any speech
            _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_END)),
            # duplicate ACTIVITY_START
            _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_START)),
            _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_START)),
            _Message(_ServerContent(input_transcription=_Transcription("One."))),
            # turn_complete does not close explicit ACTIVITY_START; ACTIVITY_END closes speech
            _Message(_ServerContent(turn_complete=True)),
            _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_END)),
            # next turn without explicit voice_activity still emits START/END
            _Message(_ServerContent(input_transcription=_Transcription("Two."))),
            _Message(_ServerContent(turn_complete=True)),
        ]
    )

    assert _speech_types(events) == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]


@pytest.mark.asyncio
async def test_combined_voice_activity_and_server_content_ordering() -> None:
    """When voice_activity and server_content arrive on the same message, START precedes
    transcripts and END follows transcripts while preserving audio_offset."""
    from google.genai import types

    events = await _drain(
        [
            _Message(
                _ServerContent(interim_input_transcription=_Transcription("hi")),
                voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_START),
            ),
            _Message(
                _ServerContent(
                    input_transcription=_Transcription("Hi."),
                    turn_complete=True,
                ),
                voice_activity=_VoiceActivity(
                    types.VoiceActivityType.ACTIVITY_END, audio_offset="0.800s"
                ),
            ),
        ]
    )

    assert _speech_types(events) == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.INTERIM_TRANSCRIPT,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]
    end = next(e for e in events if e.type == stt.SpeechEventType.END_OF_SPEECH)
    assert len(end.alternatives) == 1
    assert end.alternatives[0].end_time == pytest.approx(0.8)


@pytest.mark.asyncio
async def test_bare_completion_emits_no_speech_events() -> None:
    events = await _drain([_Message(_ServerContent(generation_complete=True))])
    assert _speech_types(events) == []


@pytest.mark.parametrize(
    "va_type, expected_retries",
    [
        ("TYPE_UNSPECIFIED", 2),
        ("ACTIVITY_START", 0),
        ("ACTIVITY_END", 0),
    ],
)
async def test_voice_activity_marks_provider_progress(va_type: str, expected_retries: int) -> None:
    from livekit.agents.utils import aio
    from livekit.plugins.google.beta.gemini_stt import RecognizeStream

    class Session:
        async def receive(self):
            yield _Message(voice_activity=_VoiceActivity(va_type))

    stream = RecognizeStream.__new__(RecognizeStream)
    stream._opts = SimpleNamespace(language="en-US", mode=None)
    stream._on_provider_progress = None
    stream._num_retries = 2
    stream._event_ch = aio.Chan[stt.SpeechEvent]()
    await stream._receive_loop(Session())
    assert stream._num_retries == expected_retries


@pytest.mark.real_time
async def test_stt_turn_detection_works_with_gemini_stt() -> None:
    """AgentSession(..., turn_detection='stt') transitions speaking -> listening and
    commits the user turn from GeminiSTT speech events."""
    from google.genai import types

    from livekit.agents import Agent, AgentSession

    from .fake_llm import FakeLLM, FakeLLMResponse

    audio_received = asyncio.Event()
    committed_turns: list[str] = []
    turn_committed = asyncio.Event()
    user_states: list[str] = []

    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        mock_client = MagicMock()
        mock_client.aio.aclose = AsyncMock()
        client_cls.return_value = mock_client
        mock_session = AsyncMock()
        mock_client.aio.live.connect.return_value.__aenter__.return_value = mock_session
        mock_session.send_realtime_input.side_effect = lambda **_: audio_received.set()

        turns = 0

        async def receive():  # type: ignore[no-untyped-def]
            nonlocal turns
            turns += 1
            if turns > 1:
                await asyncio.Future()
            await audio_received.wait()
            yield _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_START))
            yield _Message(_ServerContent(interim_input_transcription=_Transcription("hello")))
            yield _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_END))
            yield _Message(_ServerContent(input_transcription=_Transcription("Hello there.")))
            yield _Message(_ServerContent(turn_complete=True))

        mock_session.receive = MagicMock(side_effect=receive)

        google_stt = STT(api_key="test-key")
        llm = FakeLLM(
            fake_responses=[
                FakeLLMResponse(input="Hello there.", content="Hi!", ttft=0.0, duration=0.0)
            ]
        )

        class _TestAgent(Agent):
            async def on_user_turn_completed(self, turn_ctx: Any, new_message: Any) -> None:
                committed_turns.append(new_message.text_content)
                turn_committed.set()

        session = AgentSession(
            stt=google_stt,
            llm=llm,
            vad=None,
            turn_handling={
                "turn_detection": "stt",
                "endpointing": {"min_delay": 0.0, "max_delay": 0.1},
            },
            session_close_transcript_timeout=0.0,
            aec_warmup_duration=None,
        )
        session.on("user_state_changed", lambda ev: user_states.append(ev.new_state))
        await session.start(_TestAgent(instructions="test"))
        try:
            assert session._activity is not None
            assert session._activity._audio_recognition is not None
            session._activity._audio_recognition._push_audio(_frame())
            await asyncio.wait_for(turn_committed.wait(), timeout=2.0)
        finally:
            await session.aclose()
            await google_stt.aclose()

    assert committed_turns == ["Hello there."]
    assert "speaking" in user_states
    assert user_states[-1] == "listening"


@pytest.mark.real_time
async def test_late_final_after_activity_end_and_turn_complete_commits_single_turn() -> None:
    """A late final arriving in a subsequent receive() iteration after ACTIVITY_END and
    turn_complete must not reopen START_OF_SPEECH or stall STT turn detection."""
    from google.genai import types

    from livekit.agents import Agent, AgentSession

    from .fake_llm import FakeLLM, FakeLLMResponse

    audio_received = asyncio.Event()
    committed_turns: list[str] = []
    turn_committed = asyncio.Event()
    user_states: list[str] = []

    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        mock_client = MagicMock()
        mock_client.aio.aclose = AsyncMock()
        client_cls.return_value = mock_client
        mock_session = AsyncMock()
        mock_client.aio.live.connect.return_value.__aenter__.return_value = mock_session
        mock_session.send_realtime_input.side_effect = lambda **_: audio_received.set()

        turns = 0

        async def receive():  # type: ignore[no-untyped-def]
            nonlocal turns
            turns += 1
            if turns == 1:
                await audio_received.wait()
                yield _Message(
                    voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_START)
                )
                yield _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_END))
                yield _Message(_ServerContent(turn_complete=True))
            elif turns == 2:
                yield _Message(_ServerContent(input_transcription=_Transcription("Hello there.")))
                yield _Message(_ServerContent(turn_complete=True))
            else:
                await asyncio.Future()

        mock_session.receive = MagicMock(side_effect=receive)

        google_stt = STT(api_key="test-key")
        llm = FakeLLM(
            fake_responses=[
                FakeLLMResponse(input="Hello there.", content="Hi!", ttft=0.0, duration=0.0)
            ]
        )

        class _TestAgent(Agent):
            async def on_user_turn_completed(self, turn_ctx: Any, new_message: Any) -> None:
                committed_turns.append(new_message.text_content)
                turn_committed.set()

        session = AgentSession(
            stt=google_stt,
            llm=llm,
            vad=None,
            turn_handling={
                "turn_detection": "stt",
                "endpointing": {"min_delay": 0.0, "max_delay": 0.1},
            },
            session_close_transcript_timeout=0.0,
            aec_warmup_duration=None,
        )
        session.on("user_state_changed", lambda ev: user_states.append(ev.new_state))
        await session.start(_TestAgent(instructions="test"))
        try:
            assert session._activity is not None
            assert session._activity._audio_recognition is not None
            session._activity._audio_recognition._push_audio(_frame())
            await asyncio.wait_for(turn_committed.wait(), timeout=2.0)
        finally:
            await session.aclose()
            await google_stt.aclose()

    assert committed_turns == ["Hello there."]
    assert user_states.count("speaking") == 1
    assert user_states[-1] == "listening"


@pytest.mark.asyncio
async def test_combined_final_and_activity_end_without_activity_start_preserves_offset() -> None:
    """When a transcript-only turn ends with a combined final + ACTIVITY_END,
    the audio_offset on ACTIVITY_END is preserved on END_OF_SPEECH."""
    from google.genai import types

    events = await _drain(
        [
            _Message(_ServerContent(interim_input_transcription=_Transcription("hi"))),
            _Message(
                _ServerContent(input_transcription=_Transcription("Hi.")),
                voice_activity=_VoiceActivity(
                    types.VoiceActivityType.ACTIVITY_END, audio_offset="1.250s"
                ),
            ),
        ]
    )

    assert _speech_types(events) == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.INTERIM_TRANSCRIPT,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]
    end = next(e for e in events if e.type == stt.SpeechEventType.END_OF_SPEECH)
    assert len(end.alternatives) == 1
    assert end.alternatives[0].end_time == pytest.approx(1.25)


@pytest.mark.asyncio
async def test_smart_unchanged_document_consumes_pending_final_state() -> None:
    """In smart mode, an unchanged-document final after ACTIVITY_END must clear
    pending-final state so a subsequent transcript-only turn emits speech boundaries."""
    from google.genai import types

    events = await _drain(
        [
            _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_START)),
            _Message(_ServerContent(interim_input_transcription=_Transcription("hello"))),
            _Message(_ServerContent(input_transcription=_Transcription("Hello."))),
            _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_END)),
            _Message(_ServerContent(turn_complete=True)),
            # Discarded edit: ACTIVITY_END precedes unchanged-document final
            _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_START)),
            _Message(_ServerContent(interim_input_transcription=_Transcription("undo that"))),
            _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_END)),
            _Message(_ServerContent(input_transcription=_Transcription("Hello."))),
            _Message(_ServerContent(turn_complete=True)),
            # Following transcript-only turn must still emit START/END_OF_SPEECH
            _Message(_ServerContent(input_transcription=_Transcription("Hello. Add a reminder."))),
            _Message(_ServerContent(turn_complete=True)),
        ],
        mode="smart",
    )

    assert _speech_types(events).count(stt.SpeechEventType.START_OF_SPEECH) == 3
    assert _speech_types(events).count(stt.SpeechEventType.END_OF_SPEECH) == 3


@pytest.mark.asyncio
async def test_explicit_activity_waits_for_activity_end_after_generation_complete() -> None:
    """When ACTIVITY_START opened the segment, generation_complete must wait for
    ACTIVITY_END so END_OF_SPEECH preserves the provider's audio_offset."""
    from google.genai import types

    events = await _drain(
        [
            _Message(
                voice_activity=_VoiceActivity(
                    types.VoiceActivityType.ACTIVITY_START, audio_offset="0.200s"
                )
            ),
            _Message(_ServerContent(input_transcription=_Transcription("Hello."))),
            _Message(_ServerContent(generation_complete=True)),
            _Message(
                voice_activity=_VoiceActivity(
                    types.VoiceActivityType.ACTIVITY_END, audio_offset="1.750s"
                )
            ),
        ]
    )

    assert _speech_types(events) == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]
    end = next(e for e in events if e.type == stt.SpeechEventType.END_OF_SPEECH)
    assert len(end.alternatives) == 1
    assert end.alternatives[0].end_time == pytest.approx(1.75)


@pytest.mark.asyncio
async def test_inferred_speech_closes_on_generation_complete_without_voice_activity() -> None:
    """For transcript-inferred starts (explicit=False), generation_complete still
    acts as the fallback to close speech when no final/ACTIVITY_END arrived."""
    events = await _drain(
        [
            _Message(_ServerContent(interim_input_transcription=_Transcription("hello"))),
            _Message(_ServerContent(generation_complete=True)),
        ]
    )

    assert _speech_types(events) == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.INTERIM_TRANSCRIPT,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]
    assert _texts(events, stt.SpeechEventType.FINAL_TRANSCRIPT) == ["hello"]


def _live_stt(**stt_kwargs: Any) -> STT:
    with patch("livekit.plugins.google.beta.gemini_stt.Client"):
        return STT(api_key="test-key", **stt_kwargs)


def test_keyterms_are_supported_unless_word_options_forbid_them() -> None:
    assert _live_stt().capabilities.keyterms
    assert _unary_stt()[0].capabilities.keyterms
    # gemini-transcribe-1 can't combine custom_vocabulary with word timestamps
    assert not _unary_stt(word_timestamps=True)[0].capabilities.keyterms


async def test_session_keyterms_merge_with_the_users_vocabulary() -> None:
    google_stt = _live_stt(custom_vocabulary=["LiveKit", "Rehan"])
    google_stt._update_session_keyterms(["Rehan", "Siren"])
    assert google_stt._opts.custom_vocabulary == ["LiveKit", "Rehan", "Siren"]

    google_stt.update_options(custom_vocabulary=["Pipecat"])
    assert google_stt._opts.custom_vocabulary == ["Pipecat", "Rehan", "Siren"]

    google_stt.update_options(custom_vocabulary=None)
    google_stt._update_session_keyterms([])
    assert google_stt._opts.custom_vocabulary is None


async def test_vocabulary_is_capped_at_the_api_limit() -> None:
    from livekit.plugins.google.beta.gemini_stt import MAX_CUSTOM_VOCABULARY

    user = [f"user{i}" for i in range(10)]
    google_stt = _live_stt(custom_vocabulary=user)
    google_stt._update_session_keyterms([f"term{i}" for i in range(MAX_CUSTOM_VOCABULARY)])
    merged = google_stt._opts.custom_vocabulary
    assert merged is not None and len(merged) == MAX_CUSTOM_VOCABULARY
    # the user's own terms are kept; it is session keyterms that are dropped
    assert merged[:10] == user


async def test_unary_request_carries_session_keyterms() -> None:
    google_stt, mock_client = _unary_stt(custom_vocabulary=["LiveKit"])
    mock_client.aio.interactions.create = AsyncMock(return_value=_interaction("hi", []))
    google_stt._update_session_keyterms(["Siren"])
    await google_stt.recognize([_frame()])
    config = mock_client.aio.interactions.create.call_args.kwargs["generation_config"]
    assert config["transcription_config"]["custom_vocabulary"] == ["LiveKit", "Siren"]


async def test_word_options_still_refuse_a_vocabulary_update() -> None:
    google_stt, _ = _unary_stt(word_timestamps=True)
    with pytest.raises(ValueError):
        google_stt.update_options(custom_vocabulary=["LiveKit"])
    # the framework's keyterms are ignored with the usual warning, not sent
    google_stt._update_session_keyterms(["Siren"])
    assert google_stt._opts.custom_vocabulary is None


def _bare_stream(**opts: Any):  # type: ignore[no-untyped-def]
    from livekit.plugins.google.beta.gemini_stt import RecognizeStream

    stream = RecognizeStream.__new__(RecognizeStream)
    stream._opts = SimpleNamespace(
        **{"language": "en-US", "custom_vocabulary": None, "mode": None, **opts}
    )
    stream._on_provider_progress = None
    stream._reconnect_event = asyncio.Event()
    stream._unreported_audio = 0.0
    stream._document = ""
    stream._event_ch = MagicMock()
    return stream


def _activity(kind: str) -> _Message:
    from google.genai import types

    return _Message(voice_activity=_VoiceActivity(getattr(types.VoiceActivityType, kind)))


class _ScriptedSession:
    """Yields scripted messages; a None entry waits until `go` is set."""

    def __init__(self, script: list[_Message | None]) -> None:
        self.script = script
        self.go = asyncio.Event()

    async def receive(self):  # type: ignore[no-untyped-def]
        for message in self.script:
            if message is None:
                await self.go.wait()
                self.go.clear()
                continue
            yield message


async def _run_until_paused(stream, session: _ScriptedSession):  # type: ignore[no-untyped-def]
    loop = asyncio.create_task(stream._receive_loop(session))
    for _ in range(50):
        await asyncio.sleep(0)
    return loop


async def test_update_waits_for_speech_to_end_and_finalize() -> None:
    stream = _bare_stream()
    session = _ScriptedSession(
        [
            # Gemini heard speech start, but no transcript has arrived yet
            _activity("ACTIVITY_START"),
            None,
            _Message(_ServerContent(interim_input_transcription=_Transcription("my name"))),
            _Message(_ServerContent(input_transcription=_Transcription("my name is Rehan"))),
            None,
            _activity("ACTIVITY_END"),
        ]
    )
    loop = await _run_until_paused(stream, session)

    stream.update_options(custom_vocabulary=["Rehan"])
    # reconnecting mid-speech would cut off the words being said
    assert not stream._reconnect_event.is_set()

    session.go.set()  # transcripts arrive; speech is still open until ACTIVITY_END
    for _ in range(50):
        await asyncio.sleep(0)
    assert not stream._reconnect_event.is_set()

    session.go.set()
    await loop
    assert stream._reconnect_event.is_set()
    assert stream._pending_vocabulary == ["Rehan"]


async def test_update_waits_for_a_final_that_comes_after_speech_ends() -> None:
    stream = _bare_stream()
    session = _ScriptedSession(
        [
            _activity("ACTIVITY_START"),
            _Message(_ServerContent(interim_input_transcription=_Transcription("my name"))),
            _activity("ACTIVITY_END"),
            None,
            _Message(_ServerContent(input_transcription=_Transcription("my name is Rehan"))),
        ]
    )
    loop = await _run_until_paused(stream, session)

    stream.update_options(custom_vocabulary=["Rehan"])
    # speech ended, but its final transcript is still due
    assert not stream._reconnect_event.is_set()

    session.go.set()
    await loop
    assert stream._reconnect_event.is_set()


async def test_update_between_turns_reconnects_at_once() -> None:
    stream = _bare_stream()
    stream.update_options(custom_vocabulary=["Rehan"])
    assert stream._reconnect_event.is_set()


async def test_unchanged_merged_vocabulary_keeps_the_connection() -> None:
    engine = _live_stt(custom_vocabulary=["LiveKit"])
    async with engine.stream() as stream:
        engine._update_session_keyterms(["LiveKit"])
        assert not stream._reconnect_event.is_set()
        engine.update_options(custom_vocabulary=None)
        assert not stream._reconnect_event.is_set()
        engine._update_session_keyterms([])
        assert stream._reconnect_event.is_set()


async def test_reverting_a_deferred_vocabulary_update_cancels_the_reconnect() -> None:
    stream = _bare_stream(custom_vocabulary=["LiveKit"])
    stream._start_speaking(explicit=True)
    stream.update_options(custom_vocabulary=["Siren"])
    stream.update_options(custom_vocabulary=["LiveKit"])
    stream._stop_speaking()
    stream._apply_pending_vocabulary()
    assert not stream._reconnect_event.is_set()


async def test_smart_mode_keeps_its_document_rather_than_reconnect() -> None:
    stream = _bare_stream(mode="smart")
    stream.update_options(custom_vocabulary=["Rehan"])
    assert not stream._reconnect_event.is_set()


async def test_smart_mode_takes_the_update_on_its_next_session(monkeypatch) -> None:
    """A session that drops on its own starts a new document anyway, so the retry uses
    the vocabulary that was held."""
    from livekit.agents import APIConnectionError, APIConnectOptions
    from livekit.plugins.google.beta.gemini_stt import RecognizeStream

    google_stt = _live_stt(custom_vocabulary=["LiveKit"], mode="smart")
    sent: list[list[str] | None] = []

    async def run_session(self, config):  # type: ignore[no-untyped-def]
        sent.append(config.input_audio_transcription.custom_vocabulary)
        if len(sent) == 1:
            google_stt._update_session_keyterms(["Siren"])
            assert not self._reconnect_event.is_set()
            raise APIConnectionError("dropped")
        return False

    monkeypatch.setattr(RecognizeStream, "_run_session", run_session)
    stream = google_stt.stream(conn_options=APIConnectOptions(max_retry=1, retry_interval=0.0))
    stream.push_frame(_frame())
    stream.end_input()
    _ = [event async for event in stream]

    assert sent == [["LiveKit"], ["LiveKit", "Siren"]]


async def test_open_stream_reconnects_with_the_new_vocabulary(monkeypatch) -> None:
    from livekit.plugins.google.beta.gemini_stt import RecognizeStream

    google_stt = _live_stt(custom_vocabulary=["LiveKit"])
    sent: list[list[str] | None] = []

    async def run_session(self, config):  # type: ignore[no-untyped-def]
        sent.append(config.input_audio_transcription.custom_vocabulary)
        await self._input_ch.recv()
        self._start_speaking(audio_offset=0.1)
        self._stop_speaking(audio_offset=0.5)
        if len(sent) == 1:
            await asyncio.sleep(1)
            google_stt._update_session_keyterms(["Siren"])
            assert self._reconnect_event.is_set()
            self.push_frame(_frame())
            self.end_input()
            return True
        return False

    monkeypatch.setattr(RecognizeStream, "_run_session", run_session)
    stream = google_stt.stream()
    stream.push_frame(_frame())
    first_start, first_end, second_start, second_end = [event async for event in stream]

    assert sent == [["LiveKit"], ["LiveKit", "Siren"]]
    start_delta = second_start.speech_start_time - first_start.speech_start_time
    end_delta = second_end.alternatives[0].end_time - first_end.alternatives[0].end_time
    assert start_delta == pytest.approx(1.0, abs=0.001)
    assert end_delta == pytest.approx(1.0, abs=0.001)


async def test_keyterm_update_mid_speech_keeps_the_whole_sentence() -> None:
    """Drives the real connection runner: a keyterm update while the user is speaking
    reconnects only after their final transcript, so no speech is lost."""
    from google.genai import types

    keyterms_sent = asyncio.Event()
    first_turn = [
        _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_START)),
        None,  # wait for the keyterm update
        _Message(_ServerContent(interim_input_transcription=_Transcription("my name"))),
        _Message(_ServerContent(input_transcription=_Transcription("my name is Rehan"))),
        _Message(voice_activity=_VoiceActivity(types.VoiceActivityType.ACTIVITY_END)),
    ]
    configs: list[Any] = []

    def connect(*, model: str, config: Any):  # type: ignore[no-untyped-def]
        configs.append(config)
        session = AsyncMock()
        first = len(configs) == 1
        calls = 0

        async def receive():  # type: ignore[no-untyped-def]
            nonlocal calls
            calls += 1
            if first and calls == 1:
                for message in first_turn:
                    if message is None:
                        await keyterms_sent.wait()
                        continue
                    yield message
                await asyncio.Future()  # the reconnect ends this session
            elif not first and calls == 1:
                yield _Message(_ServerContent(turn_complete=True))
            else:
                await asyncio.Future()

        session.receive = MagicMock(side_effect=receive)
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=session)
        cm.__aexit__ = AsyncMock(return_value=False)
        return cm

    with patch("livekit.plugins.google.beta.gemini_stt.Client") as client_cls:
        client_cls.return_value.aio.live.connect = MagicMock(side_effect=connect)
        google_stt = STT(api_key="test-key")
        stream = google_stt.stream()
        stream.push_frame(_frame())

        async def update_when_speaking() -> None:
            while not getattr(stream, "_speaking", False):
                await asyncio.sleep(0.01)
            google_stt._update_session_keyterms(["Rehan"])
            keyterms_sent.set()
            # the final arrives in the first session; end input once the reconnect started
            while len(configs) < 2:
                await asyncio.sleep(0.01)
            stream.end_input()

        updater = asyncio.create_task(update_when_speaking())
        events = [event async for event in stream]
        await updater

    assert _texts(events, stt.SpeechEventType.FINAL_TRANSCRIPT) == ["my name is Rehan"]
    vocabularies = [c.input_audio_transcription.custom_vocabulary for c in configs]
    assert vocabularies == [None, ["Rehan"]]
