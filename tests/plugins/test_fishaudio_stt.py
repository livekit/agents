"""Fish Audio realtime STT: the msgpack messages of a local WebSocket peer become speech events."""

from __future__ import annotations

import logging
import struct
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, cast

import msgpack
import pytest

from livekit import rtc
from livekit.agents import (
    Agent,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    VoiceSession,
    _core,
)
from livekit.agents.stt import SpeechEvent, SpeechEventType, STTError
from livekit.plugins.fishaudio import STT, SpeechStream
from tests.fakes import FakeAudioInput, FakeAudioOutput, FakeLLM, FakeTTS, last_input, until
from tests.plugins.conftest import Close, Connection, Frame, WsPeer

START = SpeechEventType.START_OF_SPEECH
INTERIM = SpeechEventType.INTERIM_TRANSCRIPT
PREFLIGHT = SpeechEventType.PREFLIGHT_TRANSCRIPT
FINAL = SpeechEventType.FINAL_TRANSCRIPT
END = SpeechEventType.END_OF_SPEECH
NO_RETRY = APIConnectOptions(max_retry=0)

# Any: decoded wire messages, indexed by Fish Audio's documented shape
Wire = dict[str, Any]


def pack(kind: str, **fields: object) -> bytes:
    packed = msgpack.packb({"type": kind, **fields})
    assert isinstance(packed, bytes)
    return packed


def audio(milliseconds: int = 20) -> rtc.AudioFrame:
    samples = 16 * milliseconds
    return rtc.AudioFrame(bytes(2 * samples), 16000, 1, samples)


def stereo(rate: int) -> rtc.AudioFrame:
    """20 ms whose channels average to 2000."""
    samples = rate // 50
    return rtc.AudioFrame(struct.pack("<2h", 1000, 3000) * samples, rate, 2, samples)


def speech_start(turn: int = 0, audio_ms: int = 0) -> bytes:
    return pack("speech_start", turn_index=turn, audio_ms=audio_ms)


def user_turn_taken(turn: int = 0, audio_ms: int = 0) -> bytes:
    return pack("user_turn_taken", turn_index=turn, audio_ms=audio_ms)


def draft(text: str, turn: int = 0, **fields: object) -> bytes:
    return pack("draft", turn_index=turn, text=text, settled_text="", **fields)


def committed(text: str, turn: int = 0, *, user_turn: bool = True, **fields: object) -> bytes:
    fields = {"turn_kind": "user" if user_turn else "other", **fields}
    return pack("committed", turn_index=turn, text=text, user_turn=user_turn, **fields)


def error(error_type: str, code: int, *, recoverable: bool) -> bytes:
    return pack(
        "error",
        error_type=error_type,
        code=code,
        message="the server's words",
        request_id="req-error",
        recoverable=recoverable,
    )


def sent(connection: Connection, kind: str | None = None) -> list[Wire]:
    """The messages the plugin sent on ``connection``, of type ``kind`` when given."""
    messages: list[Wire] = [msgpack.unpackb(m) for m in connection.received]
    return [m for m in messages if kind is None or m["type"] == kind]


def types(connection: Connection) -> list[str]:
    """The types of the messages sent, a run of audio named once."""
    kinds = [m["type"] for m in sent(connection)]
    return [k for i, k in enumerate(kinds) if k != "audio" or kinds[i - 1 : i] != ["audio"]]


@pytest.fixture
def fish(ws_peer: WsPeer) -> WsPeer:
    """Fish Audio: starts each session on its config, and ends it on ``audio_done``."""

    def reply(_: Connection, message: str | bytes) -> list[Frame]:
        assert isinstance(message, bytes), "Fish Audio refuses text frames"
        match msgpack.unpackb(message)["type"]:
            case "config":
                return [pack("session_started", session_id="s-1", request_id="req-1")]
            case "audio_done":
                return [pack("session_done", stats={}), Close(1000)]
            case _:
                return []

    ws_peer.reply = reply
    return ws_peer


@pytest.fixture
async def model(fish: WsPeer) -> AsyncIterator[Callable[..., STT]]:
    """Builds STTs on the peer; closed after."""
    models: list[STT] = []

    def build(**options: Any) -> STT:  # Any: STT's keyword options
        models.append(STT(api_key="key", base_url=fish.url, **options))
        return models[-1]

    yield build
    for built in models:
        await built.aclose()


async def heard(stream: SpeechStream, count: int) -> list[SpeechEvent]:
    """The next ``count`` events, usage aside."""
    events: list[SpeechEvent] = []
    while len(events) < count:
        event = await anext(stream)
        if event.type != SpeechEventType.RECOGNITION_USAGE:
            events.append(event)
    return events


async def rest(stream: SpeechStream) -> list[SpeechEvent]:
    return [e async for e in stream if e.type != SpeechEventType.RECOGNITION_USAGE]


def shown(events: list[SpeechEvent]) -> list[tuple[SpeechEventType, str]]:
    return [(e.type, e.alternatives[0].text if e.alternatives else "") for e in events]


async def connected(fish: WsPeer, stream: SpeechStream, count: int = 1) -> Connection:
    """The ``count``-th session, once it took audio."""
    connection = await fish.connected(count)
    taken = len(sent(connection, "audio"))
    stream.push_frame(audio())
    await until(lambda: len(sent(connection, "audio")) > taken, "the plugin sends audio")
    return connection


# -- turns


async def test_an_auto_turn_starts_once_the_user_took_it(
    fish: WsPeer, model: Callable[..., STT]
) -> None:
    # Catches: noise or another speaker reported as the user's speech, or the words heard before
    # user_turn_taken lost.
    stream = model().stream()
    await connected(fish, stream)
    await fish.send(
        speech_start(audio_ms=500),
        draft("what's"),
        user_turn_taken(audio_ms=900),
        draft("what's the", language_code="en"),
        pack("eager_end_of_turn", turn_index=0, text="What's the time?", language_code="en"),
        pack("turn_resumed", turn_index=0),
        draft("what's the time in"),
        committed("What's the time in Rome?", language_code="en"),
    )
    events = await heard(stream, 7)
    assert shown(events) == [
        (START, ""),
        (INTERIM, "what's"),
        (INTERIM, "what's the"),
        (PREFLIGHT, "What's the time?"),
        (INTERIM, "what's the time in"),
        (FINAL, "What's the time in Rome?"),
        (END, ""),
    ]


@pytest.mark.parametrize("mode", ["vad", "manual"])
async def test_every_turn_is_the_users_outside_auto_mode(
    fish: WsPeer, model: Callable[..., STT], mode: str
) -> None:
    stream = model(turn_detection_mode=mode).stream()
    await connected(fish, stream)
    await fish.send(speech_start(), draft("hello"), committed("Hello."))
    assert shown(await heard(stream, 4)) == [
        (START, ""),
        (INTERIM, "hello"),
        (FINAL, "Hello."),
        (END, ""),
    ]


async def test_turns_that_are_not_the_users_are_ignored(
    fish: WsPeer, model: Callable[..., STT]
) -> None:
    # Catches: a TV's words, or an acknowledgement of the agent, answered as the user's turn.
    stream = model().stream()
    await connected(fish, stream)
    await fish.send(
        speech_start(0),
        draft("and now the news", 0),
        committed("And now the news.", 0, user_turn=False),
        speech_start(1),
        pack("user_backchannel", turn_index=1, audio_ms=10),
        committed("Mm-hm.", 1, user_turn=False, turn_kind="backchannel"),
        # a commit alone still makes a whole turn, and one without user_turn is the user's
        pack("committed", turn_index=2, text="Hello."),
    )
    assert shown(await heard(stream, 3)) == [(START, ""), (FINAL, "Hello."), (END, "")]


@pytest.mark.parametrize(
    ("heard_before", "text", "user_turn", "expected"),
    [
        # nothing was heard: the final is empty
        ([], "", True, [(FINAL, "")]),
        ([], "Hello.", False, [(FINAL, "")]),
        # an empty interim takes the words back, and no final follows
        (["maybe"], "", True, [(INTERIM, "maybe"), (INTERIM, "")]),
        (["maybe"], "Maybe.", False, [(INTERIM, "maybe"), (INTERIM, "")]),
    ],
)
async def test_a_started_turn_without_words_of_the_user_ends(
    fish: WsPeer,
    model: Callable[..., STT],
    heard_before: list[str],
    text: str,
    user_turn: bool,
    expected: list[tuple[SpeechEventType, str]],
) -> None:
    # Catches: a turn left open, or its words answered although Fish Audio took them back.
    stream = model().stream()
    await connected(fish, stream)
    drafts = [draft(words) for words in heard_before]
    await fish.send(
        speech_start(), user_turn_taken(), *drafts, committed(text, user_turn=user_turn)
    )
    events = await heard(stream, len(expected) + 2)
    assert shown(events) == [(START, ""), *expected, (END, "")]


async def test_only_the_users_words_tell_their_language(
    fish: WsPeer, model: Callable[..., STT]
) -> None:
    # Catches: a TV's language given to the user's next words, too short to tell their own.
    stream = model().stream()
    await connected(fish, stream)
    await fish.send(
        speech_start(0),
        draft("bonsoir", 0, language_code="fr"),
        committed("Bonsoir.", 0, user_turn=False, language_code="fr"),
        speech_start(1),
        committed("Hi", 1),
        # words heard before the user took the turn tell it once they are the user's
        speech_start(2),
        draft("hola", 2, language_code="es"),
        user_turn_taken(2),
        committed("Hola.", 2),
    )
    events = [e for e in await heard(stream, 7) if e.alternatives]
    assert [(e.alternatives[0].text, e.alternatives[0].language) for e in events] == [
        ("Hi", LanguageCode("en")),
        ("hola", LanguageCode("es")),
        ("Hola.", LanguageCode("es")),
    ]


async def test_transcripts_carry_the_request_id_of_their_session(
    fish: WsPeer, model: Callable[..., STT]
) -> None:
    def reply(connection: Connection, message: str | bytes) -> list[Frame]:
        if msgpack.unpackb(cast(bytes, message))["type"] != "config":
            return []
        number = fish.connections.index(connection) + 1
        return [pack("session_started", session_id="s", request_id=f"req-{number}")]

    fish.reply = reply
    stream = model().stream(conn_options=NO_RETRY)
    for number in (1, 2):
        await connected(fish, stream, number)
        await fish.send(speech_start(), user_turn_taken(), draft("hi"), committed("Hi."))
        _, *events = await heard(stream, 4)
        assert [event.request_id for event in events] == [f"req-{number}"] * 3
        await fish.send(error("max_duration_exceeded", 413, recoverable=False), Close(4413))


async def test_messages_of_another_turn_are_ignored(
    fish: WsPeer, model: Callable[..., STT]
) -> None:
    stream = model().stream()
    await connected(fish, stream)
    await fish.send(
        speech_start(1),
        user_turn_taken(1),
        draft("stale", 0),
        pack("eager_end_of_turn", turn_index=0, text="stale"),
        draft("fresh", 1),
    )
    assert shown(await heard(stream, 2)) == [(START, ""), (INTERIM, "fresh")]


async def test_the_final_carries_word_timings_and_language(
    fish: WsPeer, model: Callable[..., STT]
) -> None:
    before = time.time()
    stream = model().stream()
    stream.start_time_offset = 10.0
    await connected(fish, stream)
    words = [
        {"text": "Hola", "start_ms": 500, "end_ms": 800},
        {"text": "mundo", "start_ms": 900, "end_ms": 1300},
    ]
    await fish.send(
        speech_start(audio_ms=500),
        user_turn_taken(audio_ms=700),
        committed("Hola mundo", language_code="es", words=words),
        # too short to tell its language, and degraded: no word timings
        committed("Ok", 1, audio_start_ms=2000, audio_end_ms=2500, degraded=True),
    )
    start, first, _, _, second, _ = await heard(stream, 6)
    assert start.speech_start_time is not None
    assert before + 0.5 <= start.speech_start_time <= time.time() + 0.5
    data = first.alternatives[0]
    assert data.language == LanguageCode("es")
    assert (data.start_time, data.end_time) == pytest.approx((10.5, 11.3), abs=0.2)
    assert data.end_time - data.start_time == pytest.approx(0.8)
    assert data.words is not None
    assert [word.text for word in data.words] == ["Hola", "mundo"]
    degraded = second.alternatives[0]
    assert degraded.language == LanguageCode("es")
    assert degraded.end_time - degraded.start_time == pytest.approx(0.5)
    assert degraded.words is None


# -- what the plugin sends


async def test_the_session_is_configured_before_its_audio(
    fish: WsPeer, model: Callable[..., STT]
) -> None:
    stream = model().stream()
    connection = await connected(fish, stream)
    stream.end_input()
    assert await rest(stream) == []
    assert connection.request.path == "/v1/asr/realtime"
    assert connection.request.headers["Authorization"] == "Bearer key"
    assert connection.request.headers["model"] == "transcribe-stream-2"
    assert sent(connection)[0] == {
        "type": "config",
        "protocol_version": 1,
        "audio": {"format": "pcm_s16le", "sample_rate": 16000, "channels": 1},
        "turn_detection": {"mode": "auto", "eager": True},
        "results": {
            "drafts": True,
            "ignore_timestamps": False,
            "diarize": False,
            "tag_audio_events": False,
        },
    }
    assert types(connection) == ["config", "audio", "finalize", "audio_done"]


async def test_options_reach_the_config(fish: WsPeer, model: Callable[..., STT]) -> None:
    stream = model(
        model="transcribe-stream-1",
        sample_rate=24000,
        turn_detection_mode="vad",
        silence_timeout_ms=400,
        interim_results=False,
        tag_audio_events=True,
        keyterms=[" Fish Audio ", "Fish Audio", "", "x" * 33, "LiveKit"],
    ).stream()
    connection = await fish.connected()
    await until(lambda: connection.received, "the plugin sends its config")
    config = sent(connection)[0]
    assert connection.request.headers["model"] == "transcribe-stream-1"
    assert config["audio"]["sample_rate"] == 24000
    assert config["turn_detection"] == {"mode": "vad", "silence_timeout_ms": 400}
    assert config["results"]["drafts"] is False
    assert config["results"]["tag_audio_events"] is True
    assert config["context"] == {"terms": ["Fish Audio", "LiveKit"]}
    await stream.aclose()


async def test_audio_is_sent_in_20_ms_messages_and_a_flush_finalizes(
    fish: WsPeer, model: Callable[..., STT]
) -> None:
    stream = model(turn_detection_mode="manual").stream()
    stream.push_frame(audio(50))
    stream.flush()
    connection = await fish.connected()
    await until(lambda: sent(connection, "finalize"), "the flush finalizes the turn")
    assert [len(m["data"]) for m in sent(connection, "audio")] == [640, 640, 320]
    assert types(connection) == ["config", "audio", "finalize"]


@pytest.mark.parametrize("rate", [16000, 48000])
async def test_audio_is_sent_in_mono(fish: WsPeer, model: Callable[..., STT], rate: int) -> None:
    # Catches: the two channels sent one after the other, which Fish Audio hears at half speed.
    stream = model().stream()
    for _ in range(10):
        stream.push_frame(stereo(rate))
    stream.end_input()
    assert await rest(stream) == []
    data = b"".join(m["data"] for m in sent(fish.connections[0], "audio"))
    samples = struct.unpack(f"<{len(data) // 2}h", data)
    assert len(samples) == pytest.approx(3200, abs=160)
    assert samples[1600] == pytest.approx(2000, abs=20)


READ_LIMIT = APIConnectOptions(max_retry=0, read_timeout=3.0)


async def wait_past_the_read_limit(connection: Connection) -> None:
    # the first keepalive shows that the limit ran out; an attempt that it fails has a moment
    # to finish, which is over by the second
    for _ in range(2):
        kept_alive = len(sent(connection, "keepalive"))
        _core.skip_host_time(10.0)
        await until(lambda n=kept_alive: len(sent(connection, "keepalive")) > n, "10 s go by")


@pytest.mark.parametrize("before_audio", [True, False])
async def test_a_flush_that_nothing_answers_keeps_the_connection(
    fish: WsPeer, model: Callable[..., STT], before_audio: bool
) -> None:
    # Catches: Fish Audio answers no finalize without an open turn, and the read deadline then
    # fails a healthy session; or an empty final made up for it, which a caller that waits for
    # the words still on their way takes for the answer.
    stream = model().stream(conn_options=READ_LIMIT)
    if not before_audio:
        await connected(fish, stream)
    stream.flush()
    stream.flush()
    connection = await connected(fish, stream)
    assert len(sent(connection, "finalize")) == (0 if before_audio else 2)
    await wait_past_the_read_limit(connection)
    await fish.send(speech_start(), user_turn_taken(), committed("Hello."))
    assert shown(await heard(stream, 3)) == [(START, ""), (FINAL, "Hello."), (END, "")]
    assert len(fish.connections) == 1


@pytest.mark.parametrize("answered", [True, False])
async def test_a_flush_waits_for_the_open_turn(
    fish: WsPeer, model: Callable[..., STT], answered: bool
) -> None:
    # Catches: a turn that Fish Audio commits as another speaker's still waited for, or no
    # deadline at all for a turn it never commits.
    stream = model().stream(conn_options=READ_LIMIT)
    connection = await connected(fish, stream)
    await fish.send(speech_start())
    await until(lambda: stream._turn, "the turn opens")
    stream.flush()
    await until(lambda: sent(connection, "finalize"), "the flush finalizes the turn")
    if not answered:
        _core.skip_host_time(4.0)
        with pytest.raises(APITimeoutError):
            await rest(stream)
        return
    await fish.send(committed("The news.", user_turn=False))
    await until(lambda: not stream._turn, "the turn ends")
    await wait_past_the_read_limit(connection)
    await fish.send(speech_start(1), user_turn_taken(1), committed("Hello.", 1))
    assert shown(await heard(stream, 3)) == [(START, ""), (FINAL, "Hello."), (END, "")]


async def test_a_new_connection_does_not_wait_for_the_last_ones_flush(
    fish: WsPeer, model: Callable[..., STT]
) -> None:
    # Catches: each retry failing at the read limit, until the stream is dead.
    options = APIConnectOptions(max_retry=1, retry_interval=0.0, read_timeout=3.0)
    stream = model().stream(conn_options=options)
    connection = await connected(fish, stream)
    await fish.send(speech_start())
    await until(lambda: stream._turn, "the turn opens")
    stream.flush()
    await until(lambda: sent(connection, "finalize"), "the flush finalizes the turn")
    await fish.send(Close(None))
    await wait_past_the_read_limit(await connected(fish, stream, 2))
    await fish.send(speech_start(), user_turn_taken(), committed("Hello."))
    assert shown(await heard(stream, 3)) == [(START, ""), (FINAL, "Hello."), (END, "")]
    assert len(fish.connections) == 2


async def test_an_idle_session_is_kept_alive(fish: WsPeer, model: Callable[..., STT]) -> None:
    model().stream()
    connection = await fish.connected()
    await until(lambda: connection.received, "the plugin sends its config")
    _core.skip_host_time(10.0)
    await until(lambda: sent(connection, "keepalive"), "the plugin keeps the session open")


async def test_option_changes_reach_open_sessions(fish: WsPeer, model: Callable[..., STT]) -> None:
    provider = model(keyterms=["Fish Audio"])
    stream = provider.stream()
    connection = await connected(fish, stream)
    provider.update_options(eager_eot=False, silence_timeout_ms=4000, tag_audio_events=True)
    provider._update_session_keyterms(["LiveKit"])
    provider._update_session_keyterms(["LiveKit"])  # unchanged: nothing to send
    await until(lambda: len(sent(connection, "configure")) == 2, "the changes are sent")
    assert sent(connection, "configure") == [
        {
            "type": "configure",
            "turn_detection": {"eager": False, "silence_timeout_ms": 4000},
            "results": {"tag_audio_events": True},
        },
        {"type": "configure", "context": {"terms": ["Fish Audio", "LiveKit"]}},
    ]
    assert len(fish.connections) == 1


@pytest.mark.parametrize("restarted", [False, True])
async def test_option_changes_before_a_session_go_in_its_config(
    fish: WsPeer, model: Callable[..., STT], restarted: bool
) -> None:
    # Catches: replaced keyterms still sent, after the config that has the latest.
    provider = model()
    stream = provider.stream()
    if restarted:
        await connected(fish, stream)
        stream.on_message(
            {"type": "error", "error_type": "max_duration_exceeded", "recoverable": False}
        )
    provider.update_options(keyterms=["replaced"])
    provider.update_options(keyterms=["last"])
    connection = await connected(fish, stream, 2 if restarted else 1)
    assert types(connection) == ["config", "audio"]
    assert sent(connection)[0]["context"] == {"terms": ["last"]}
    provider.update_options(keyterms=["later"])
    await until(lambda: sent(connection, "configure"), "the change is sent")
    assert sent(connection, "configure") == [{"type": "configure", "context": {"terms": ["later"]}}]


async def test_the_users_turns_are_the_context_of_the_next_session(
    fish: WsPeer, model: Callable[..., STT]
) -> None:
    stream = model().stream(conn_options=NO_RETRY)
    await connected(fish, stream)
    turns = [committed(f"{i} " + "x" * 2000, i) for i in range(33)]
    await fish.send(*turns, error("max_duration_exceeded", 413, recoverable=False), Close(4413))
    second = await connected(fish, stream, 2)
    # Fish Audio takes at most 32 items of 2000 characters
    history = sent(second)[0]["context"]["history"]
    assert [item["role"] for item in history] == ["user"] * 32
    assert {item["text"] for item in history} == {"x" * 2000}


# -- the session's end


async def test_the_end_of_the_input_waits_for_the_last_turn(
    fish: WsPeer, model: Callable[..., STT]
) -> None:
    def reply(_: Connection, message: str | bytes) -> list[Frame]:
        if msgpack.unpackb(cast(bytes, message))["type"] != "audio_done":
            return []
        return [
            speech_start(),
            user_turn_taken(),
            committed("Bye.", reason="audio_done"),
            pack("session_done", stats={}),
        ]

    fish.reply = reply
    stream = model().stream(conn_options=NO_RETRY)
    stream.push_frame(audio())
    stream.end_input()
    assert shown(await rest(stream)) == [(START, ""), (FINAL, "Bye."), (END, "")]


planned_ends = pytest.mark.parametrize(
    ("error_type", "code", "recoverable", "close"),
    [("server_restarting", 503, True, 1012), ("max_duration_exceeded", 413, False, 4413)],
)


@planned_ends
@pytest.mark.parametrize("committed_first", [True, False])
async def test_a_session_the_server_ends_goes_on_in_a_new_one(
    fish: WsPeer,
    model: Callable[..., STT],
    error_type: str,
    code: int,
    recoverable: bool,
    close: int,
    committed_first: bool,
) -> None:
    # Catches: the turn the server commits before it closes lost, a retry spent on a planned
    # restart, or the new session starting without the conversation.
    started = time.time()
    stream = model().stream(conn_options=NO_RETRY)
    stream.start_time_offset = 10.0
    await connected(fish, stream)
    await fish.send(speech_start(), user_turn_taken(), draft("book"))
    await heard(stream, 2)
    ending = [error(error_type, code, recoverable=recoverable), committed("Book a table.")]
    await fish.send(*(reversed(ending) if committed_first else ending), Close(close))
    assert shown(await heard(stream, 2)) == [(FINAL, "Book a table."), (END, "")]
    second = await connected(fish, stream, 2)
    assert sent(second)[0]["context"]["history"] == [{"role": "user", "text": "Book a table."}]
    words = [{"text": "For two.", "start_ms": 100, "end_ms": 400}]
    await fish.send(speech_start(), user_turn_taken(), committed("For two.", words=words))
    events = await heard(stream, 3)
    assert shown(events) == [(START, ""), (FINAL, "For two."), (END, "")]
    # the new session times its audio from 0, and the stream goes on
    assert 10.1 < events[1].alternatives[0].start_time < 10.1 + time.time() - started


async def test_an_idle_session_at_its_maximum_duration_goes_on(
    fish: WsPeer, model: Callable[..., STT]
) -> None:
    stream = model().stream(conn_options=NO_RETRY)
    await connected(fish, stream)
    await fish.send(error("max_duration_exceeded", 413, recoverable=False), Close(4413))
    await connected(fish, stream, 2)


@pytest.mark.parametrize("close", [1000, 1012, 4413])
async def test_a_restart_before_anything_was_heard_is_a_failure(
    fish: WsPeer, model: Callable[..., STT], close: int
) -> None:
    # Catches: a server that restarts every session at once reconnected to without end.
    stream = model().stream(conn_options=NO_RETRY)
    await connected(fish, stream)
    await fish.send(error("server_restarting", 503, recoverable=True), Close(close))
    with pytest.raises(APIError) as failed:
        await rest(stream)
    assert failed.value.retryable
    assert len(fish.connections) == 1


ONE_RETRY = APIConnectOptions(max_retry=1, retry_interval=0.0)
announced = pytest.mark.parametrize(
    ("error_type", "code", "recoverable"),
    [("server_restarting", 503, True), ("max_duration_exceeded", 413, False)],
)


@announced
@pytest.mark.parametrize("close", [1000, 1012, 4413])
async def test_an_announced_close_before_the_reconnect_is_retried(
    fish: WsPeer,
    model: Callable[..., STT],
    error_type: str,
    code: int,
    recoverable: bool,
    close: int,
) -> None:
    # Catches: a call past the maximum duration left without STT, as its close reads as a
    # refused request.
    stream = model().stream(conn_options=ONE_RETRY)
    await connected(fish, stream)
    await fish.send(speech_start(), user_turn_taken(), draft("book"))
    await heard(stream, 2)
    # the open turn is never committed, so no reconnect was asked for
    await fish.send(error(error_type, code, recoverable=recoverable), Close(close))
    assert shown(await heard(stream, 2)) == [(FINAL, "book"), (END, "")]
    await connected(fish, stream, 2)
    await fish.send(speech_start(), user_turn_taken(), committed("For two."))
    assert shown(await heard(stream, 3)) == [(START, ""), (FINAL, "For two."), (END, "")]
    assert len(fish.connections) == 2


async def test_an_announced_close_while_audio_is_written_is_retried(
    fish: WsPeer, model: Callable[..., STT]
) -> None:
    # Catches: the close that comes before the reconnect asked for at the notice ending the stream.
    ending = [error("max_duration_exceeded", 413, recoverable=False), Close(4413)]
    answer = fish.reply

    def reply(connection: Connection, message: str | bytes) -> list[Frame]:
        first = connection is fish.connections[0]
        if first and len(sent(connection, "audio")) == 1:
            return ending
        return cast("list[Frame]", answer(connection, message))

    fish.reply = reply
    stream = model().stream(conn_options=ONE_RETRY)
    stream.push_frame(audio(30_000))
    await connected(fish, stream, 2)
    await fish.send(speech_start(), user_turn_taken(), committed("For two."))
    assert shown(await heard(stream, 3)) == [(START, ""), (FINAL, "For two."), (END, "")]


@pytest.mark.parametrize("after_a_planned_end", [False, True])
async def test_a_close_for_the_duration_that_was_not_announced_is_final(
    fish: WsPeer, model: Callable[..., STT], after_a_planned_end: bool
) -> None:
    # Catches: a refused request sent again, or one session's notice excusing the next one's close.
    stream = model().stream(conn_options=ONE_RETRY)
    await connected(fish, stream)
    if after_a_planned_end:
        await fish.send(error("max_duration_exceeded", 413, recoverable=False), Close(4413))
        await connected(fish, stream, 2)
    await fish.send(Close(4413))
    with pytest.raises(APIConnectionError) as failed:
        await rest(stream)
    assert (failed.value.kind, failed.value.retryable) == ("invalid_request", False)
    assert len(fish.connections) == (2 if after_a_planned_end else 1)


@announced
@pytest.mark.parametrize(
    ("close", "kind"),
    [
        (4401, "auth"),
        (1008, "auth"),
        (4402, "quota"),
        (4400, "invalid_request"),
        (1002, "invalid_request"),
    ],
)
async def test_another_failure_after_the_notice_is_final(
    fish: WsPeer,
    model: Callable[..., STT],
    error_type: str,
    code: int,
    recoverable: bool,
    close: int,
    kind: str,
) -> None:
    # Catches: a refusal retried and reported as a server failure, as the notice came before it.
    stream = model().stream(conn_options=ONE_RETRY)
    await connected(fish, stream)
    await fish.send(speech_start(), user_turn_taken(), draft("book"))
    await heard(stream, 2)
    await fish.send(error(error_type, code, recoverable=recoverable), Close(close))
    with pytest.raises(APIConnectionError) as failed:
        await rest(stream)
    assert (failed.value.kind, failed.value.retryable) == (kind, False)
    assert len(fish.connections) == 1


@announced
@pytest.mark.parametrize("close", [1000, 1012, 4413])
async def test_an_announced_close_after_the_last_audio_is_not_retried(
    fish: WsPeer,
    model: Callable[..., STT],
    error_type: str,
    code: int,
    recoverable: bool,
    close: int,
) -> None:
    # Catches: a finished stream connecting again, or one that ends as if all were heard.
    def reply(_: Connection, message: str | bytes) -> list[Frame]:
        if msgpack.unpackb(cast(bytes, message))["type"] != "audio_done":
            return []
        return [error(error_type, code, recoverable=recoverable), Close(close)]

    fish.reply = reply
    stream = model().stream(conn_options=ONE_RETRY)
    stream.push_frame(audio())
    stream.end_input()
    if (error_type, close) in [("server_restarting", 1012), ("max_duration_exceeded", 4413)]:
        assert await rest(stream) == []
    else:
        with pytest.raises(APIConnectionError) as failed:
            await rest(stream)
        assert failed.value.retryable == (close != 4413)
    assert len(fish.connections) == 1


@announced
async def test_a_planned_end_is_not_a_warning(
    fish: WsPeer,
    model: Callable[..., STT],
    caplog: pytest.LogCaptureFixture,
    error_type: str,
    code: int,
    recoverable: bool,
) -> None:
    stream = model().stream(conn_options=NO_RETRY)
    await connected(fish, stream)
    with caplog.at_level(logging.DEBUG, logger="livekit.plugins.fishaudio"):
        await fish.send(committed("Hello."), error(error_type, code, recoverable=recoverable))
        await connected(fish, stream, 2)
    notices = [r for r in caplog.records if getattr(r, "error_type", None) == error_type]
    assert [r.levelno for r in notices] == [logging.DEBUG]
    assert all(r.levelno < logging.WARNING for r in caplog.records)


@planned_ends
@pytest.mark.parametrize("turn_open", [True, False])
async def test_a_session_the_server_ends_after_the_last_audio_ends_the_stream(
    fish: WsPeer,
    model: Callable[..., STT],
    error_type: str,
    code: int,
    recoverable: bool,
    close: int,
    turn_open: bool,
) -> None:
    # Catches: a finished call failing, or connecting again with nothing left to send; or the
    # words lost that Fish Audio still finds in the last audio, after it said that it closes.
    ending = error(error_type, code, recoverable=recoverable)
    turn = [speech_start(), user_turn_taken()]

    def reply(_: Connection, message: str | bytes) -> list[Frame]:
        if msgpack.unpackb(cast(bytes, message))["type"] != "audio_done":
            return []
        opening = [*turn, ending] if turn_open else [ending, *turn]
        return [*opening, committed("Bye."), Close(close)]

    fish.reply = reply
    stream = model().stream(conn_options=NO_RETRY)
    stream.push_frame(audio())
    stream.end_input()
    assert shown(await rest(stream)) == [(START, ""), (FINAL, "Bye."), (END, "")]
    assert len(fish.connections) == 1


@planned_ends
@pytest.mark.parametrize(
    ("last_words", "broken_by"),
    [
        ([], Close(None)),
        # closed as planned, but without the commit owed first
        ([], None),
        ([committed("Bye.")], Close(None)),
        ([committed("Bye.")], Close(4401)),
    ],
)
async def test_a_planned_end_that_breaks_off_is_a_failure(
    fish: WsPeer,
    model: Callable[..., STT],
    error_type: str,
    code: int,
    recoverable: bool,
    close: int,
    last_words: list[bytes],
    broken_by: Close | None,
) -> None:
    # Catches: the last words lost with the connection, and the stream ending as if all were heard.
    def reply(_: Connection, message: str | bytes) -> list[Frame]:
        if msgpack.unpackb(cast(bytes, message))["type"] != "audio_done":
            return []
        ending = error(error_type, code, recoverable=recoverable)
        opening = [speech_start(), user_turn_taken(), ending]
        return [*opening, *last_words, broken_by or Close(close)]

    fish.reply = reply
    stream = model().stream(conn_options=NO_RETRY)
    stream.push_frame(audio())
    stream.end_input()
    with pytest.raises(APIConnectionError):
        await rest(stream)


@pytest.mark.parametrize("eager", [False, True])
async def test_a_dropped_connection_ends_the_open_turn(
    fish: WsPeer, model: Callable[..., STT], eager: bool
) -> None:
    # the last words heard are the final, a preflight's included
    stream = model().stream(conn_options=APIConnectOptions(max_retry=1, retry_interval=0.0))
    await connected(fish, stream)
    await fish.send(speech_start(), user_turn_taken(), draft("book a"))
    words = [(START, ""), (INTERIM, "book a"), (FINAL, "book a"), (END, "")]
    if eager:
        await fish.send(pack("eager_end_of_turn", turn_index=0, text="Book a table."))
        words[2:3] = [(PREFLIGHT, "Book a table."), (FINAL, "Book a table.")]
    await fish.send(Close(None))
    assert shown(await heard(stream, len(words))) == words
    await connected(fish, stream, 2)


async def test_fatal_and_recoverable_errors(
    fish: WsPeer, model: Callable[..., STT], caplog: pytest.LogCaptureFixture
) -> None:
    provider = model()
    errors: list[STTError] = []
    provider.on("error", errors.append)
    stream = provider.stream()
    await connected(fish, stream)
    with caplog.at_level(logging.WARNING, logger="livekit.plugins.fishaudio"):
        await fish.send(
            error("engine_error", 503, recoverable=True),
            pack("configured", ok=False, message="the server's words"),
            committed("Hello."),
        )
        await heard(stream, 3)
        assert len(caplog.records) == 2
    await fish.send(error("invalid_config", 400, recoverable=False), Close(4400))
    with pytest.raises(APIStatusError) as failed:
        await rest(stream)
    assert (failed.value.status_code, failed.value.retryable) == (400, False)
    assert (failed.value.body, failed.value.request_id) == ("invalid_config", "req-error")
    assert failed.value.detail == "the server's words"
    assert "the server's words" not in str(failed.value)
    assert [(e.error, e.recoverable) for e in errors] == [(failed.value, False)]
    assert len(fish.connections) == 1


@pytest.mark.parametrize("frame", [b"\xc1", pack("draft", text="no turn")])
async def test_a_message_that_breaks_the_protocol_fails(
    fish: WsPeer, model: Callable[..., STT], frame: bytes
) -> None:
    stream = model().stream()
    await connected(fish, stream)
    await fish.send(frame)
    with pytest.raises(APIError) as failed:
        await rest(stream)
    assert failed.value.kind == "protocol"


# -- options


def test_options_are_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FISH_API_KEY", raising=False)
    with pytest.raises(ValueError, match="FISH_API_KEY"):
        STT()
    with pytest.raises(ValueError, match="sample_rate"):
        STT(api_key="key", sample_rate=11025)
    for mode, timeout in (("auto", 2999), ("vad", 299), ("manual", 60001)):
        with pytest.raises(ValueError, match="silence_timeout_ms"):
            STT(api_key="key", turn_detection_mode=cast(Any, mode), silence_timeout_ms=timeout)
    with pytest.raises(ValueError, match="silence_timeout_ms"):
        STT(api_key="key").update_options(silence_timeout_ms=500)


def test_keyterms_are_capped() -> None:
    provider = STT(api_key="key", keyterms=[f"term {i}" for i in range(101)])
    assert provider._opts.keyterms == [f"term {i}" for i in range(100)]


# -- in a session


class Microphone(FakeAudioInput):
    """Always sends audio, as a real one does: silence unless a test pushes something."""

    async def __anext__(self) -> rtc.AudioFrame:
        if self._frames.empty():
            self.push(audio())
        return await super().__anext__()


@pytest.fixture
async def call(model: Callable[..., STT]) -> AsyncIterator[Callable[..., Awaitable[VoiceSession]]]:
    """Starts calls that listen with Fish Audio."""
    sessions: list[VoiceSession] = []

    async def start(**options: Any) -> VoiceSession:  # Any: VoiceSession's keyword options
        settings = {
            "stt": options.pop("stt", None) or model(),
            "llm": FakeLLM(),
            "tts": FakeTTS(),
            "vad": None,
            "turn_handling": {"turn_detection": "stt"},
            "aec_warmup_duration": None,
            **options,
        }
        session = VoiceSession(**settings)
        session.input.audio = Microphone()
        session.output.audio = FakeAudioOutput()
        sessions.append(session)
        await session.start(agent=Agent(instructions=""))
        return session

    yield start
    for session in sessions:
        await session.aclose()


async def listening(fish: WsPeer, count: int = 1) -> Connection:
    connection = await fish.connected(count)
    await until(lambda: sent(connection, "audio"), "the session's audio arrives")
    return connection


@pytest.mark.parametrize("at_once", [True, False])
async def test_calls_that_share_an_stt_do_not_share_what_is_said(
    fish: WsPeer,
    model: Callable[..., STT],
    call: Callable[..., Awaitable[VoiceSession]],
    at_once: bool,
) -> None:
    # Catches: what is said in one call sent to Fish Audio as the context of another.
    provider = model()
    first = await call(stt=provider, llm=FakeLLM(["Noted, Ada."]))
    connections = [await listening(fish)]
    if at_once:
        await call(stt=provider)
        connections.append(await listening(fish, 2))
    replied: list[str] = []
    first.on("conversation_item_added", lambda ev: replied.append(ev.item.role))
    await fish.send(speech_start(), user_turn_taken(), committed("I am Ada."), connection=0)
    await until(lambda: "assistant" in replied, "the agent replies")
    await first.say("Goodbye, Ada.")
    if not at_once:
        await first.aclose()
        await call(stt=provider)
        connections.append(await listening(fish, 2))
    for connection in connections:
        taken = len(sent(connection, "audio"))
        if not connection.socket.closed:
            await until(lambda c=connection, n=taken: len(sent(c, "audio")) > n + 3, "it goes on")
        assert b"Ada" not in b"".join(cast("list[bytes]", connection.received))
    assert types(connections[1]) == ["config", "audio"]


async def test_a_call_goes_on_after_its_session_reached_the_maximum_duration(
    fish: WsPeer, call: Callable[..., Awaitable[VoiceSession]]
) -> None:
    # Catches: the agent deaf for the rest of the call.
    llm = FakeLLM(["For when?"])
    await call(llm=llm)
    await listening(fish)
    await fish.send(
        speech_start(),
        user_turn_taken(),
        error("max_duration_exceeded", 413, recoverable=False),
        Close(4413),
    )
    await listening(fish, 2)
    await fish.send(speech_start(), user_turn_taken(), committed("Book a table."))
    await until(lambda: llm.requests, "the later turn gets its reply")
    assert last_input(llm.requests[0]) == "Book a table."


async def test_a_sessions_stereo_input_is_sent_in_mono(
    fish: WsPeer, call: Callable[..., Awaitable[VoiceSession]]
) -> None:
    session = await call()
    connection = await listening(fish)
    microphone = session.input.audio
    assert isinstance(microphone, Microphone)
    for _ in range(5):
        microphone.push(stereo(16000))
    await until(lambda: any(sent(connection, "audio")[-1]["data"]), "the stereo audio arrives")
    taken = len(sent(connection, "audio"))
    await until(lambda: len(sent(connection, "audio")) > taken + 10, "all of it arrives")
    data = b"".join(m["data"] for m in sent(connection, "audio"))
    assert data.replace(b"\0", b"") == struct.pack("<h", 2000) * 1600


async def test_a_push_to_talk_turn_is_transcribed(
    fish: WsPeer, model: Callable[..., STT], call: Callable[..., Awaitable[VoiceSession]]
) -> None:
    # Catches: manual mode, where only the end of the user's turn commits it, left without a
    # transcript, or the flush before that end answered with an empty one.
    def reply(_: Connection, message: str | bytes) -> list[Frame]:
        if msgpack.unpackb(cast(bytes, message))["type"] != "audio_done":
            return []
        return [
            speech_start(),
            committed("Book a table.", reason="audio_done"),
            pack("session_done", stats={}),
        ]

    fish.reply = reply
    llm = FakeLLM(["For two?"])
    session = await call(
        stt=model(turn_detection_mode="manual"), llm=llm, turn_handling={"push_to_talk": True}
    )
    turn = session.start_user_turn()
    await listening(fish)
    result = await turn.end()
    assert result.message is not None
    assert result.message.text_content == "Book a table."
    await until(lambda: llm.requests, "the turn gets its reply")
    assert last_input(llm.requests[0]) == "Book a table."
