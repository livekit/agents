"""Fish Audio TTS regressions: socket reuse, User-Agent, error events and option updates."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

import msgpack  # type: ignore[import-untyped]  # msgpack ships no type information
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import APIConnectOptions, APIError, http, tts
from livekit.plugins.fishaudio import TTS, __version__
from tests.plugins.conftest import Close

if TYPE_CHECKING:
    from tests.plugins.conftest import Connection, Frame, Wire, WsPeer


async def test_a_short_reply_flushes_on_finish_and_the_next_reuses_its_socket() -> None:
    """A one-chunk reply plays whole when Fish finishes it, and the next reply reuses the socket.

    https://github.com/livekit/agents/pull/6368 (its cold-start prebuffer was dropped by
    https://github.com/livekit/agents/pull/6423: playout starts on the first chunk)
    """
    connections = 0
    pcm = b"\x03\x00" * 2400

    async def speak(request: web.Request) -> web.StreamResponse:
        nonlocal connections
        connections += 1
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            packet = msgpack.unpackb(msg.data, raw=False)
            if packet["event"] == "stop":
                await ws.send_bytes(
                    msgpack.packb({"event": "audio", "audio": pcm}, use_bin_type=True)
                )
                await ws.send_bytes(
                    msgpack.packb({"event": "finish", "reason": "stop"}, use_bin_type=True)
                )
        return ws

    app = web.Application()
    app.router.add_get("/v1/tts/live", speak)
    async with TestServer(app) as server, http.open() as session:
        provider = TTS(
            api_key="key",
            output_format="pcm",
            sample_rate=24000,
            base_url=str(server.make_url("")),
            http_session=session,
        )
        try:
            for _ in range(2):
                async with provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
                    stream.push_text("Hello.")
                    stream.end_input()
                    frames = [ev async for ev in stream]
                assert b"".join(bytes(ev.frame.data) for ev in frames) == pcm
            assert connections == 1
        finally:
            await provider.aclose()


async def test_both_tts_paths_name_the_plugin_in_the_user_agent() -> None:
    """The one-shot POST /v1/tts and the /v1/tts/live socket both send the plugin's User-Agent.

    https://github.com/livekit/agents/pull/9506
    """
    user_agents: dict[str, str] = {}
    pcm = b"\x03\x00" * 2400

    async def synthesize(request: web.Request) -> web.Response:
        user_agents["http"] = request.headers.get("User-Agent", "")
        return web.Response(body=pcm, content_type="audio/pcm")

    async def speak(request: web.Request) -> web.StreamResponse:
        user_agents["ws"] = request.headers.get("User-Agent", "")
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            if msgpack.unpackb(msg.data, raw=False)["event"] == "stop":
                await ws.send_bytes(
                    msgpack.packb({"event": "audio", "audio": pcm}, use_bin_type=True)
                )
                await ws.send_bytes(
                    msgpack.packb({"event": "finish", "reason": "stop"}, use_bin_type=True)
                )
        return ws

    app = web.Application()
    app.router.add_post("/v1/tts", synthesize)
    app.router.add_get("/v1/tts/live", speak)
    async with TestServer(app) as server, http.open() as session:
        provider = TTS(
            api_key="key",
            output_format="pcm",
            sample_rate=24000,
            base_url=str(server.make_url("")),
            http_session=session,
        )
        options = APIConnectOptions(max_retry=0)
        try:
            async with provider.synthesize("Hello.", conn_options=options) as chunked:
                # the last frame is padded to a full frame with silence
                assert b"".join([bytes(ev.frame.data) async for ev in chunked]).startswith(pcm)
            async with provider.stream(conn_options=options) as stream:
                stream.push_text("Hello.")
                stream.end_input()
                assert b"".join([bytes(ev.frame.data) async for ev in stream]) == pcm
        finally:
            await provider.aclose()

    user_agent = f"livekit-plugins-fishaudio/{__version__}"
    assert user_agents == {"http": user_agent, "ws": user_agent}


PCM = b"\x03\x00" * 2400


def _speaks(_: Connection, message: str | bytes) -> list[Frame]:
    """Fish's answer to a session it can serve."""
    if msgpack.unpackb(message)["event"] != "stop":
        return []
    return [
        msgpack.packb({"event": "audio", "audio": PCM}),
        msgpack.packb({"event": "finish", "reason": "stop"}),
    ]


def _fails_then_speaks(peer: WsPeer, failure: Wire, *, closes: bool = False) -> None:
    """The first socket answers its start with ``failure`` and no `finish`, and stays open unless
    ``closes``; every later socket speaks."""

    def reply(connection: Connection, message: str | bytes) -> list[Frame]:
        if connection is not peer.connections[0]:
            return _speaks(connection, message)
        if msgpack.unpackb(message)["event"] != "start":
            return []
        return [msgpack.packb(failure), *([Close(1000)] if closes else [])]

    peer.reply = reply


async def _say(provider: TTS) -> bytes:
    """One turn with a retry left: its audio, or the error that ended it."""
    options = APIConnectOptions(max_retry=1, retry_interval=0)
    async with provider.stream(conn_options=options) as stream:
        stream.push_text("Hello.")
        stream.end_input()
        return b"".join([bytes(ev.frame.data) async for ev in stream])


def _sent(connection: Connection) -> list[Wire]:
    """What the plugin sent on a socket, decoded."""
    return [msgpack.unpackb(message) for message in connection.received]


# the text of every error an `error` event becomes; Fish's own text is only in the detail
REPORTED = "Fish Audio TTS reported an error"

Fish = tuple[TTS, list[tuple[str, str, str | None, bool]]]


@pytest.fixture
async def fish(ws_peer: WsPeer) -> AsyncIterator[Fish]:
    """A TTS on the peer, with the (text, kind, detail, recoverable) of each error it reports."""
    provider = TTS(api_key="key", output_format="pcm", base_url=ws_peer.url)
    errors: list[tuple[str, str, str | None, bool]] = []

    @provider.on("error")
    def _(event: tts.TTSError) -> None:
        assert isinstance(event.error, APIError)
        error = event.error
        errors.append((str(error), error.kind, error.detail, event.recoverable))

    yield provider, errors
    await provider.aclose()


@pytest.mark.parametrize(
    ("text", "closes"),
    [
        ("Reference not found", False),
        ("Reference Audio is not valid, please check your reference audio", False),
        ("reference_id must be 1..=128 chars of [A-Za-z0-9_-]", False),
        ("Invalid sample rate 12345 for format audio/pcm.", False),
        ("Invalid start event: unknown field", True),
    ],
    ids=[
        "missing voice",
        "invalid reference audio",
        "malformed voice id",
        "invalid option",
        "invalid start event",
    ],
)
async def test_an_error_event_for_a_refused_request_fails_the_stream_without_a_retry(
    ws_peer: WsPeer, fish: Fish, text: str, closes: bool
) -> None:
    """Fish's `error` event has no `finish` after it; the stream used to wait for good. The next
    turn doesn't get the socket it failed on.

    https://github.com/livekit/agents/pull/9318
    """
    provider, errors = fish
    _fails_then_speaks(ws_peer, {"event": "error", "error": text}, closes=closes)

    with pytest.raises(APIError) as raised:
        await _say(provider)

    assert str(raised.value) == REPORTED
    assert (raised.value.kind, raised.value.detail) == ("invalid_request", text)
    assert raised.value.body == {"event": "error", "error": text}
    assert errors == [(REPORTED, "invalid_request", text, False)]
    assert len(ws_peer.connections) == 1

    assert await _say(provider) == PCM
    assert len(ws_peer.connections) == 2


async def test_an_error_event_fails_a_stream_whose_input_is_still_open(
    ws_peer: WsPeer, fish: Fish
) -> None:
    """https://github.com/livekit/agents/pull/9318"""
    provider, errors = fish
    _fails_then_speaks(ws_peer, {"event": "error", "error": "Reference not found"})

    async with provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
        stream.push_text("Hello.")
        stream.flush()
        with pytest.raises(APIError):
            async for _ in stream:
                pass

    assert errors == [(REPORTED, "invalid_request", "Reference not found", False)]


@pytest.mark.parametrize(
    ("failure", "closes", "detail"),
    [
        # Fish closes the socket after it refuses a session over the concurrency limit
        (
            {"error": "Concurrency limit exceeded", "max_concurrency": 8},
            True,
            "Concurrency limit exceeded",
        ),
        ({"error": "Failed to decode message"}, False, "Failed to decode message"),
        ({}, False, None),
        ({"error": None}, False, None),
        ({"error": {"code": 1}}, False, None),
        ({"error": b"Reference not found"}, False, None),
    ],
    ids=["concurrency limit", "other text", "no text", "null", "map", "binary"],
)
async def test_any_other_error_event_is_retried_on_a_new_socket(
    ws_peer: WsPeer, fish: Fish, failure: Wire, closes: bool, detail: str | None
) -> None:
    """An error whose text doesn't name a refusal can pass, and one without a text too.

    https://github.com/livekit/agents/pull/9318
    """
    provider, errors = fish
    _fails_then_speaks(ws_peer, {"event": "error", **failure}, closes=closes)
    bodies: list[object] = []

    @provider.on("error")
    def _(event: tts.TTSError) -> None:
        assert isinstance(event.error, APIError)
        bodies.append(event.error.body)

    assert await _say(provider) == PCM

    assert errors == [(REPORTED, "server", detail, True)]
    # only the declared fields: the concurrency limit is not one
    declared = {name: value for name, value in failure.items() if name == "error"}
    assert bodies == [{"event": "error", **declared}]
    assert len(ws_peer.connections) == 2
    # the retry says the whole text, once
    assert [(m["event"], m.get("text")) for m in _sent(ws_peer.connections[1])] == [
        ("start", None),
        ("text", "Hello. "),
        ("flush", None),
        ("stop", None),
    ]


@pytest.mark.parametrize("audio", [PCM[:480], PCM], ids=["10 ms", "100 ms"])
async def test_an_error_event_after_audio_fails_the_stream(
    ws_peer: WsPeer, fish: Fish, audio: bytes
) -> None:
    """The caller hears what Fish sent before the error, however short, and it is not spoken again.

    https://github.com/livekit/agents/pull/9318
    """
    provider, errors = fish
    text = "Failed to decode message"

    def reply(_: Connection, message: str | bytes) -> list[Frame]:
        if msgpack.unpackb(message)["event"] != "stop":
            return []
        return [
            msgpack.packb({"event": "audio", "audio": audio}),
            msgpack.packb({"event": "error", "error": text}),
        ]

    ws_peer.reply = reply
    heard = b""
    options = APIConnectOptions(max_retry=1, retry_interval=0)
    async with provider.stream(conn_options=options) as stream:
        stream.push_text("Hello.")
        stream.end_input()
        with pytest.raises(APIError):
            async for ev in stream:
                heard += bytes(ev.frame.data)

    assert heard == audio
    assert errors == [(REPORTED, "server", text, False)]
    assert len(ws_peer.connections) == 1


async def test_a_refused_language_leaves_every_option_as_it_was(
    ws_peer: WsPeer, fish: Fish
) -> None:
    """https://github.com/livekit/agents/pull/9276"""
    provider, _ = fish
    ws_peer.reply = _speaks
    assert await _say(provider) == PCM
    before = provider.options

    with pytest.raises(UnicodeEncodeError):
        provider.update_options(
            model="drama-3",
            voice_id="another-voice",
            language="\ud800",  # half a character: no text can hold it
            pacing=tts.SentenceStreamPacer(min_remaining_audio=1.25),
        )

    assert provider.options.pacing == before.pacing
    assert await _say(provider) == PCM
    # the next turn repeats the first, on its socket: that one names the old model
    [connection] = ws_peer.connections
    sent = _sent(connection)
    assert sent[: len(sent) // 2] == sent[len(sent) // 2 :]


async def test_a_retry_takes_the_language_set_since_the_first_attempt(
    ws_peer: WsPeer, fish: Fish
) -> None:
    """Fish copies the language when each provider attempt opens, so a change made before a retry
    opens applies to that retry."""
    provider, errors = fish
    provider.update_options(language="en")
    _fails_then_speaks(ws_peer, {"event": "error", "error": "Failed to decode message"})

    @provider.on("error")
    def _(_event: tts.TTSError) -> None:
        provider.update_options(language="es")

    assert await _say(provider) == PCM

    assert errors == [(REPORTED, "server", "Failed to decode message", True)]
    starts = [_sent(connection)[0] for connection in ws_peer.connections]
    assert [start["request"]["language"] for start in starts] == ["en", "es"]
