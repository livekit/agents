"""Tests for the Wittify TTS plugin: configuration, request chunking and wire protocol."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any

import aiohttp
import pytest

from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError, APITimeoutError

pytestmark = pytest.mark.unit

# 10 ms of 48 kHz mono 16-bit PCM.
_PCM = b"\x01\x00" * 480
_SECRET = "رقم الهوية 1234567890"


def _text(event: dict[str, Any]) -> aiohttp.WSMessage:
    return aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(event), None)


def _binary(data: bytes) -> aiohttp.WSMessage:
    return aiohttp.WSMessage(aiohttp.WSMsgType.BINARY, data, None)


_CLOSED = aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None)


def _answer(payload: dict[str, Any], frames: int = 2) -> list[aiohttp.WSMessage]:
    """The server's reply to one synthesize request: start, audio, end."""
    rid = payload["request_id"]
    return [
        _text({"type": "start", "request_id": rid}),
        *[_binary(_PCM) for _ in range(frames)],
        _text({"type": "end", "request_id": rid, "audio_seconds": 0.01 * frames}),
    ]


Responder = Callable[[dict[str, Any]], list[aiohttp.WSMessage]]


class _FakeWS:
    """A scripted endpoint socket: sends a ready frame, then answers each request."""

    def __init__(
        self,
        responder: Responder = _answer,
        *,
        ready: dict[str, Any] | None = None,
        send_ready: bool = True,
    ) -> None:
        self.responder = responder
        self.sent: list[dict[str, Any]] = []
        self.closed = False
        self.close_code: int | None = None
        self.fail_send = False
        self._inbox: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
        if send_ready:
            self._inbox.put_nowait(_text(ready if ready is not None else {"type": "ready"}))

    async def send_str(self, data: str) -> None:
        if self.fail_send or self.closed:
            raise ConnectionResetError("Cannot write to closing transport")
        payload = json.loads(data)
        self.sent.append(payload)
        for message in self.responder(payload):
            self._inbox.put_nowait(message)

    async def receive(self, timeout: float | None = None) -> aiohttp.WSMessage:
        if timeout is None:
            return await self._inbox.get()
        return await asyncio.wait_for(self._inbox.get(), timeout)

    def server_close(self) -> None:
        self.close_code = 1000
        self._inbox.put_nowait(_CLOSED)

    async def close(self) -> bool:
        if not self.closed:
            self.closed = True
            self._inbox.put_nowait(_CLOSED)
        return True

    def exception(self) -> BaseException | None:
        return None


class _PingingWS(_FakeWS):
    """A server that pings every second. Like aiohttp's ``receive(timeout=...)``,
    its ``receive`` answers each ping and keeps reading with a fresh timeout."""

    def __init__(self, responder: Responder = _answer, **kwargs: Any) -> None:
        super().__init__(responder, **kwargs)
        self._pinger = asyncio.ensure_future(self._ping_forever())

    async def _ping_forever(self) -> None:
        while True:
            await asyncio.sleep(1)
            self._inbox.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.PING, b"", None))

    async def receive(self, timeout: float | None = None) -> aiohttp.WSMessage:
        while True:
            message = await super().receive(timeout)
            if message.type is not aiohttp.WSMsgType.PING:
                return message

    async def close(self) -> bool:
        self._pinger.cancel()
        return await super().close()


def _install(
    monkeypatch: pytest.MonkeyPatch,
    tts: Any,
    factory: Callable[[], _FakeWS],
) -> list[_FakeWS]:
    """Route the plugin's handshake to fake sockets; return every socket opened."""
    opened: list[_FakeWS] = []

    async def open_ws(timeout: float) -> _FakeWS:
        ws = factory()
        opened.append(ws)
        return ws

    monkeypatch.setattr(tts, "_open_ws", open_ws)
    return opened


def _make_tts(**kwargs: Any) -> Any:
    from livekit.plugins.wittify import TTS

    kwargs.setdefault("api_key", "test-key")
    return TTS(**kwargs)


async def _run_stream(
    tts: Any, chunks: list[str], *, conn_options: APIConnectOptions | None = None
) -> bytes:
    stream = tts.stream(conn_options=conn_options or APIConnectOptions(max_retry=0, timeout=5))
    for chunk in chunks:
        stream.push_text(chunk)
    stream.end_input()
    audio = b"".join([bytes(ev.frame.data) async for ev in stream])
    await stream.aclose()
    return audio


# ---------------------------------------------------------------- configuration


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("wss://api.wittify.ai/tts", "wss://api.wittify.ai/tts"),
        ("wss://api.wittify.ai/tts/", "wss://api.wittify.ai/tts"),
        ("https://api.wittify.ai/tts", "wss://api.wittify.ai/tts"),
        ("http://127.0.0.1:8795/v1/tts/stream", "ws://127.0.0.1:8795/v1/tts/stream"),
        ("wss://host/tts?region=ksa", "wss://host/tts?region=ksa"),
        ("wss://host/tts/?region=ksa", "wss://host/tts?region=ksa"),
        # a query value ending in "/" is not trimmed
        ("wss://host/tts?next=a/", "wss://host/tts?next=a/"),
        # path parameters survive the http(s) -> ws(s) conversion
        ("https://host/tts;v=2", "wss://host/tts;v=2"),
        ("HTTPS://host/tts", "wss://host/tts"),
    ],
)
def test_ws_url_is_used_as_given(base_url: str, expected: str) -> None:
    from livekit.plugins.wittify.tts import _ws_url

    assert _ws_url(base_url) == expected


@pytest.mark.parametrize("base_url", ["api.wittify.ai/tts", "ftp://host", "wss://"])
def test_ws_url_rejects_non_urls(base_url: str) -> None:
    from livekit.plugins.wittify.tts import _ws_url

    with pytest.raises(ValueError):
        _ws_url(base_url)


def test_defaults_to_the_hosted_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WITTIFY_TTS_URL", raising=False)
    tts = _make_tts()
    assert tts._opts.ws_url == "wss://api.wittify.ai/tts"
    assert tts.model == "wittify-tts"
    assert tts.provider == "Wittify"
    assert tts.sample_rate == 48000
    assert tts.num_channels == 1
    assert tts.capabilities.streaming


def test_url_and_key_fall_back_to_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.plugins.wittify import TTS

    monkeypatch.setenv("WITTIFY_TTS_API_KEY", "env-key")
    monkeypatch.setenv("WITTIFY_TTS_URL", "wss://self-hosted.example/tts")
    tts = TTS()
    assert tts._opts.api_key == "env-key"
    assert tts._opts.ws_url == "wss://self-hosted.example/tts"


def test_api_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.plugins.wittify import TTS

    monkeypatch.delenv("WITTIFY_TTS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="WITTIFY_TTS_API_KEY"):
        TTS()


@pytest.mark.parametrize(
    "kwargs", [{"sample_rate": 0}, {"first_chunk_min_chars": 0}, {"batch_chars": 0}]
)
def test_invalid_options_are_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _make_tts(**kwargs)


def test_constructor_does_no_io(monkeypatch: pytest.MonkeyPatch) -> None:
    """Creating the TTS must not block on the network (it used to probe the server)."""

    def boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("network I/O in the constructor")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    _make_tts()


def test_request_headers_carry_the_key_and_user_agent() -> None:
    from livekit.plugins.wittify import __version__

    headers = _make_tts(api_key="k-123")._request_headers()
    assert headers == {
        "X-API-Key": "k-123",
        "User-Agent": f"livekit-plugins-wittify/{__version__}",
    }


def test_voice_is_sent_only_when_set() -> None:
    tts = _make_tts()
    assert tts._build_request("r1", "مرحبا") == {
        "type": "synthesize",
        "request_id": "r1",
        "text": "مرحبا",
    }
    tts.update_options(voice="layla")
    assert tts.voice == "layla"
    assert tts._build_request("r2", "x")["voice"] == "layla"
    tts.update_options(voice=None)
    assert "voice" not in tts._build_request("r3", "x")


def test_update_options_rejects_a_voice_the_server_did_not_announce() -> None:
    tts = _make_tts(voice="layla")
    tts._server_voices = ("layla", "omar")
    with pytest.raises(ValueError, match="no voice 'nobody'.*layla, omar"):
        tts.update_options(voice="nobody")
    assert tts.voice == "layla"  # unchanged, never silently swapped
    tts.update_options(voice="omar")
    assert tts.voice == "omar"
    tts.update_options()  # not given: unchanged
    assert tts.voice == "omar"
    tts.update_options(voice=None)  # the server's default is always allowed
    assert tts.voice is None


def test_update_options_accepts_any_voice_before_the_first_connection() -> None:
    """The voices aren't known yet; the first connection checks it."""
    tts = _make_tts()
    tts.update_options(voice="anything")
    assert tts.voice == "anything"


@pytest.mark.parametrize(
    "base_url",
    ["ws://10.0.0.5:8795/v1/tts/stream", "ws://tts.example.com/tts", "http://tts.example.com/tts"],
)
def test_an_unencrypted_remote_url_logs_a_warning(
    base_url: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="livekit.plugins.wittify"):
        _make_tts(base_url=base_url)
    assert "not encrypted" in caplog.text
    assert "test-key" not in caplog.text


@pytest.mark.parametrize(
    "base_url",
    [
        "wss://api.wittify.ai/tts",
        "ws://127.0.0.1:8795/v1/tts/stream",
        "ws://localhost:8795",
        "ws://[::1]:8795",
    ],
)
def test_an_encrypted_or_local_url_does_not_warn(
    base_url: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="livekit.plugins.wittify"):
        _make_tts(base_url=base_url)
    assert "not encrypted" not in caplog.text


def test_the_unencrypted_url_warning_hides_url_credentials(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="livekit.plugins.wittify"):
        _make_tts(base_url="ws://alice:s3cret@tts.example.com:8795/tts")
    assert "tts.example.com:8795" in caplog.text
    assert "s3cret" not in caplog.text
    assert "alice" not in caplog.text


def test_an_invalid_url_error_hides_url_credentials() -> None:
    from livekit.plugins.wittify.tts import _ws_url

    with pytest.raises(ValueError) as exc_info:
        _ws_url("ftp://alice:s3cret@host.example/tts")
    assert "s3cret" not in str(exc_info.value)
    assert "alice" not in str(exc_info.value)
    assert "host.example" in str(exc_info.value)


# ---------------------------------------------------------------- text splitting


def test_split_long_leaves_short_text_alone() -> None:
    from livekit.plugins.wittify.tts import _split_long

    assert _split_long("مرحبا بك", 100) == ["مرحبا بك"]


def test_split_long_prefers_clause_breaks_then_spaces() -> None:
    from livekit.plugins.wittify.tts import _split_long

    assert _split_long("aaaa، bbbb cccc", 12) == ["aaaa،", " bbbb cccc"]
    assert _split_long("aaaa bbbb cccc", 10) == ["aaaa bbbb", " cccc"]
    assert _split_long("x" * 25, 10) == ["x" * 10, "x" * 10, "x" * 5]


def test_split_long_pieces_rejoin_to_the_input() -> None:
    from livekit.plugins.wittify.tts import _split_long

    text = "أهلا وسهلا، كيف يمكنني مساعدتك اليوم؟ " * 30
    pieces = _split_long(text, 50)
    assert "".join(pieces) == text
    assert all(len(p) <= 50 for p in pieces)


def _chunker(first: int = 20, batch: int = 150) -> Any:
    from livekit.plugins.wittify.tts import _RequestChunker, _sentence_tokenizer

    return _RequestChunker(_sentence_tokenizer(), first_min_chars=first, batch_chars=batch)


def _feed(chunker: Any, text: str, step: int = 3) -> list[str]:
    requests: list[str] = []
    for i in range(0, len(text), step):
        requests += chunker.push(text[i : i + step])
    return requests + chunker.flush()


def test_chunker_cuts_the_opening_at_an_arabic_comma() -> None:
    chunker = _chunker(first=10)
    text = "شكرا لتواصلك معنا، سأقوم بمراجعة طلبك الآن وإبلاغك بالنتيجة"
    first = []
    for i in range(0, len(text), 3):
        first = chunker.push(text[i : i + 3])
        if first:
            break
    assert first == ["شكرا لتواصلك معنا،"]


def test_chunker_does_not_cut_numbers_or_times() -> None:
    chunker = _chunker(first=1)
    assert chunker.push("The total is 1,000 at 10:30") == []


def test_chunker_sends_a_whole_line_uncut() -> None:
    """A `session.say()` line arrives complete with the end of input behind it."""
    chunker = _chunker(first=5)
    text = "مرحبا، أنا المساعد الآلي، كيف أساعدك؟"
    assert chunker.push(text, more_coming=False) == []
    assert chunker.flush() == [text]


def test_chunker_batches_later_sentences() -> None:
    chunker = _chunker(first=1000, batch=80)
    sentences = [
        "This is the first sentence of the reply. ",
        "Here comes the second sentence, a bit longer. ",
        "And a third sentence follows right after it. ",
        "The fourth sentence is here as well. ",
        "Finally the fifth sentence closes the reply.",
    ]
    text = "".join(sentences)
    requests = _feed(chunker, text)
    assert requests[0].strip() == sentences[0].strip()  # the first sentence is never batched
    assert all(len(r) >= 80 for r in requests[1:-1])
    assert len(requests) < len(sentences)
    assert "".join(requests) == text


@pytest.mark.parametrize("opener", ["مرحبا!", "أهلاً.", "Hi!", "تمام؟"])
def test_chunker_sends_a_short_opener_at_once(opener: str) -> None:
    """A greeting shorter than the tokenizer's old 20-character minimum is its
    own first request, sent as soon as the next sentence starts."""
    chunker = _chunker()
    assert chunker.push(f"{opener} ") == []  # a space alone doesn't end the sentence
    assert chunker.push("كيف") == [opener]
    assert chunker.push(" يمكنني مساعدتك") == []
    assert chunker.flush() == [" كيف يمكنني مساعدتك"]


def test_chunker_waits_for_text_after_trailing_spaces() -> None:
    """Trailing spaces don't show that a new sentence has begun: the next words
    may continue this one, so nothing is sent until they arrive."""
    chunker = _chunker()
    assert chunker.push("Hello...  ") == []
    assert chunker.push("then how are you?") == []
    assert chunker.flush() == ["Hello...  then how are you?"]  # one sentence, one request


@pytest.mark.parametrize(
    "sentence",
    [
        "Thank you for calling our support line, how can I help? ",
        "شكراً لاتصالك بخدمة العملاء، كيف أقدر أساعدك؟ ",
    ],
)
def test_chunker_does_not_cut_a_complete_first_sentence_at_a_comma(sentence: str) -> None:
    """A whole first sentence that arrives in one push (as text queued during
    the handshake does) is sent as one request once the next word arrives."""
    chunker = _chunker()
    assert chunker.push(sentence) == []
    assert chunker.push("Sure") == [sentence.rstrip()]
    assert chunker.flush() == [" Sure"]


def test_chunker_still_cuts_an_unfinished_first_sentence_at_a_comma() -> None:
    chunker = _chunker()
    assert chunker.push("Thank you for calling our support line, how ") == [
        "Thank you for calling our support line,"
    ]
    assert chunker.flush() == [" how "]


@pytest.mark.parametrize(
    "text",
    [
        "Hello...  then how are you? I can help with that.",
        "طيب...  خليني أشوف طلبك الآن. لحظة من فضلك.",
        "Okay!  so the order ships tomorrow. Anything else?",
        "تمام!  الطلب بيوصل بكرة. تحتاج شي ثاني؟",
    ],
)
@pytest.mark.parametrize("step", [1, 2, 5])
def test_chunker_cuts_only_where_the_full_text_has_a_boundary(text: str, step: int) -> None:
    """Streamed in pieces, the first request ends exactly at a sentence boundary
    the tokenizer finds in the complete text, never at one that only appears
    while trailing spaces are the newest input."""
    from livekit.plugins.wittify.tts import _sentence_tokenizer

    boundaries = set()
    end = 0
    for sentence in _sentence_tokenizer().tokenize(text):
        end += len(sentence)
        boundaries.add(end)

    requests = _feed(_chunker(first=1000), text, step)
    assert "".join(requests) == text
    assert len(requests[0]) in boundaries


@pytest.mark.parametrize(
    "text",
    [
        "مرحبا بك في خدمة العملاء، يسعدنا تواصلك. رقم طلبك هو ١٢٣٤٥؛ سيتم شحنه غدا. هل تحتاج شيئا آخر؟",
        "Hello, thanks for calling. Your order, number 1,234, ships at 10:30 tomorrow. Bye!",
        "No punctuation at all in this one",
    ],
)
@pytest.mark.parametrize("step", [1, 4, 17])
def test_chunker_never_loses_or_reorders_text(text: str, step: int) -> None:
    requests = _feed(_chunker(first=10, batch=30), text, step)
    assert "".join(requests) == text


# ---------------------------------------------------------------- streaming protocol


async def test_stream_pushes_audio_and_sends_the_whole_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tts = _make_tts(first_chunk_min_chars=10, batch_chars=30)
    opened = _install(monkeypatch, tts, _FakeWS)
    reply = "مرحبا بك في خدمة العملاء، يسعدنا تواصلك. رقم طلبك جاهز. هل تحتاج شيئا آخر؟"

    audio = await _run_stream(tts, [reply[i : i + 5] for i in range(0, len(reply), 5)])

    sent = opened[0].sent
    assert len(opened) == 1
    assert len(sent) > 1  # pipelined requests on one socket
    assert " ".join(p["text"] for p in sent).split() == reply.split()
    # The emitter pads the last frame with silence, so count the samples sent.
    assert audio.count(b"\x01\x00") == 480 * 2 * len(sent)
    await tts.aclose()


async def test_synthesize_streams_one_shot_text(monkeypatch: pytest.MonkeyPatch) -> None:
    tts = _make_tts(voice="layla")
    opened = _install(monkeypatch, tts, _FakeWS)

    stream = tts.synthesize("مرحبا", conn_options=APIConnectOptions(max_retry=0, timeout=5))
    audio = b"".join([bytes(ev.frame.data) async for ev in stream])

    assert audio.count(b"\x01\x00") == 480 * 2
    assert opened[0].sent[0]["text"] == "مرحبا"
    assert opened[0].sent[0]["voice"] == "layla"
    await tts.aclose()


async def test_long_text_is_split_to_the_servers_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    tts = _make_tts()
    opened = _install(
        monkeypatch, tts, lambda: _FakeWS(ready={"type": "ready", "max_text_chars": 40})
    )
    text = "كلمة " * 30

    stream = tts.synthesize(text, conn_options=APIConnectOptions(max_retry=0, timeout=5))
    [ev async for ev in stream]

    assert len(opened[0].sent) > 1
    assert all(len(p["text"]) <= 40 for p in opened[0].sent)
    await tts.aclose()


async def test_a_socket_is_reused_across_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    tts = _make_tts()
    opened = _install(monkeypatch, tts, _FakeWS)

    await _run_stream(tts, ["الأولى."])
    assert tts._idle_readers  # pooled, with a reader answering server pings
    await _run_stream(tts, ["الثانية."])

    assert len(opened) == 1
    assert [p["text"] for p in opened[0].sent] == ["الأولى.", "الثانية."]
    await tts.aclose()
    assert opened[0].closed


async def test_a_socket_the_server_closed_while_pooled_is_not_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tts = _make_tts()
    opened = _install(monkeypatch, tts, _FakeWS)

    await _run_stream(tts, ["الأولى."])
    opened[0].server_close()
    for _ in range(5):
        await asyncio.sleep(0)
    assert not tts._idle_readers
    await _run_stream(tts, ["الثانية."])

    assert opened[-1].sent[-1]["text"] == "الثانية."
    assert opened[-1] is not opened[0]
    await tts.aclose()


def _two_voices() -> _FakeWS:
    return _FakeWS(ready={"type": "ready", "voices": ["layla", "omar"]})


async def test_a_listed_voice_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    tts = _make_tts(voice="omar")
    opened = _install(monkeypatch, tts, _two_voices)

    await _run_stream(tts, ["مرحبا."])

    assert tts.server_voices == ("layla", "omar")
    assert opened[0].sent[0]["voice"] == "omar"
    await tts.aclose()


async def test_an_unlisted_voice_fails_every_reply_without_falling_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typo must not put a different voice on a live call."""
    tts = _make_tts(voice="omr")
    opened = _install(monkeypatch, tts, _two_voices)
    options = APIConnectOptions(max_retry=2, retry_interval=0)

    for _ in range(2):  # the first reply (connects) and a later one (voices known)
        with pytest.raises(APIStatusError, match="no voice 'omr'.*layla, omar") as exc_info:
            await _run_stream(tts, ["مرحبا."], conn_options=options)
        assert not exc_info.value.retryable

    assert tts.voice == "omr"  # never replaced
    assert all(not ws.sent for ws in opened)  # nothing was synthesized
    await tts.aclose()


async def test_an_unlisted_voice_fails_one_shot_synthesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tts = _make_tts(voice="omr")
    opened = _install(monkeypatch, tts, _two_voices)

    stream = tts.synthesize("مرحبا", conn_options=APIConnectOptions(max_retry=2, retry_interval=0))
    with pytest.raises(APIStatusError, match="no voice 'omr'"):
        [ev async for ev in stream]
    assert all(not ws.sent for ws in opened)
    await tts.aclose()


async def test_wait_until_ready_raises_for_an_unlisted_voice(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Awaiting wait_until_ready() at startup surfaces the typo before any call."""
    tts = _make_tts(voice="omr")
    _install(monkeypatch, tts, _two_voices)

    with caplog.at_level(logging.ERROR, logger="livekit.plugins.wittify"):
        with pytest.raises(APIStatusError, match="no voice 'omr'.*layla, omar"):
            await tts.wait_until_ready()
    assert "tts.unknown_voice" in caplog.text  # also logged, which covers prewarm()
    await tts.aclose()


async def test_wait_until_ready_passes_for_a_listed_or_default_voice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for voice in ("omar", None):
        tts = _make_tts(voice=voice)
        _install(monkeypatch, tts, _two_voices)
        await tts.wait_until_ready()
        await tts.aclose()


async def test_sample_rate_mismatch_fails_without_retrying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tts = _make_tts()
    opened = _install(
        monkeypatch, tts, lambda: _FakeWS(ready={"type": "ready", "sample_rate": 24000})
    )

    with pytest.raises(APIConnectionError, match="sample_rate=24000") as exc_info:
        await _run_stream(
            tts, ["مرحبا."], conn_options=APIConnectOptions(max_retry=2, retry_interval=0)
        )

    assert not exc_info.value.retryable
    assert len(opened) == 1
    await tts.aclose()


async def test_a_missing_ready_frame_is_a_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tts = _make_tts()
    _install(monkeypatch, tts, lambda: _FakeWS(ready={"type": "hello"}))

    with pytest.raises(APIConnectionError, match="ready frame"):
        await _run_stream(tts, ["مرحبا."])
    await tts.aclose()


async def test_a_refused_request_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(payload: dict[str, Any]) -> list[aiohttp.WSMessage]:
        return [
            _text(
                {
                    "type": "error",
                    "code": "text_too_long",
                    "message": "text exceeds limit",
                    "request_id": payload["request_id"],
                }
            )
        ]

    tts = _make_tts()
    opened = _install(monkeypatch, tts, lambda: _FakeWS(refuse))

    with pytest.raises(APIStatusError) as exc_info:
        await _run_stream(
            tts, [f"{_SECRET}."], conn_options=APIConnectOptions(max_retry=2, retry_interval=0)
        )

    assert not exc_info.value.retryable
    assert _SECRET not in str(exc_info.value)
    assert sum(len(ws.sent) for ws in opened) == 1
    await tts.aclose()


async def test_a_server_unknown_voice_error_fails_without_falling_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Also when the ready frame lists no voices and the server refuses the
    request itself: not retried, and never re-sent without the voice."""

    def no_such_voice(payload: dict[str, Any]) -> list[aiohttp.WSMessage]:
        return [
            _text(
                {
                    "type": "error",
                    "code": "unknown_voice",
                    "message": "no such voice",
                    "request_id": payload["request_id"],
                }
            )
        ]

    tts = _make_tts(voice="nobody")
    opened = _install(monkeypatch, tts, lambda: _FakeWS(no_such_voice))

    with pytest.raises(APIStatusError, match="unknown_voice") as exc_info:
        await _run_stream(
            tts, ["مرحبا."], conn_options=APIConnectOptions(max_retry=2, retry_interval=0)
        )

    assert not exc_info.value.retryable
    assert tts.voice == "nobody"
    requests = [p for ws in opened for p in ws.sent]
    assert len(requests) == 1 and requests[0]["voice"] == "nobody"
    await tts.aclose()


async def test_audio_for_another_request_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    def wrong_id(payload: dict[str, Any]) -> list[aiohttp.WSMessage]:
        return _answer({**payload, "request_id": "someone-else"})

    tts = _make_tts()
    _install(monkeypatch, tts, lambda: _FakeWS(wrong_id))

    with pytest.raises(APIConnectionError, match="different request"):
        await _run_stream(tts, ["مرحبا."])
    await tts.aclose()


async def test_audio_outside_a_segment_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    tts = _make_tts()
    _install(monkeypatch, tts, lambda: _FakeWS(lambda payload: [_binary(_PCM)]))

    with pytest.raises(APIConnectionError, match="unrequested audio"):
        await _run_stream(tts, ["مرحبا."])
    await tts.aclose()


async def test_a_dropped_socket_fails_the_turn_and_is_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def drop(payload: dict[str, Any]) -> list[aiohttp.WSMessage]:
        return [_text({"type": "start", "request_id": payload["request_id"]}), _CLOSED]

    tts = _make_tts()
    opened = _install(monkeypatch, tts, lambda: _FakeWS(drop))

    with pytest.raises(APIConnectionError, match="closed the connection") as exc_info:
        await _run_stream(tts, ["مرحبا."])

    assert exc_info.value.retryable
    for _ in range(10):
        await asyncio.sleep(0)
    assert len(opened) == 2  # the replacement was opened in the background
    await tts.aclose()


async def test_a_failed_send_is_a_retryable_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken() -> _FakeWS:
        ws = _FakeWS()
        ws.fail_send = True
        return ws

    tts = _make_tts()
    _install(monkeypatch, tts, broken)

    with pytest.raises(APIConnectionError, match="connection lost") as exc_info:
        await _run_stream(tts, ["مرحبا."])
    assert exc_info.value.retryable
    await tts.aclose()


async def test_no_audio_error_does_not_leak_the_reply_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tts = _make_tts()
    _install(monkeypatch, tts, lambda: _FakeWS(lambda p: _answer(p, frames=0)))

    with pytest.raises(APIConnectionError, match="no audio") as exc_info:
        await _run_stream(tts, [f"{_SECRET}."])
    assert _SECRET not in str(exc_info.value)
    await tts.aclose()


@pytest.mark.virtual_time
async def test_a_stalled_server_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    tts = _make_tts()
    _install(monkeypatch, tts, lambda: _FakeWS(lambda payload: []))

    with pytest.raises(APITimeoutError):
        await _run_stream(tts, ["مرحبا."], conn_options=APIConnectOptions(max_retry=0, timeout=3))
    await tts.aclose()


@pytest.mark.virtual_time
async def test_an_unused_pooled_socket_is_closed_after_the_idle_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from livekit.plugins.wittify import tts as wittify_tts

    tts = _make_tts()
    opened = _install(monkeypatch, tts, _FakeWS)

    await _run_stream(tts, ["مرحبا."])
    assert not opened[0].closed
    await asyncio.sleep(wittify_tts._IDLE_TIMEOUT + 1)

    assert opened[0].closed
    assert not tts._idle_readers
    assert len(opened) == 1  # expired, not replaced
    await tts.aclose()


async def test_a_short_greeting_is_sent_before_the_reply_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tts = _make_tts()
    opened = _install(monkeypatch, tts, _FakeWS)
    stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5))
    stream.push_text("مرحبا! ")
    stream.push_text("كيف يمكنني")

    for _ in range(50):
        await asyncio.sleep(0)
        if opened and opened[0].sent:
            break
    assert opened[0].sent[0]["text"] == "مرحبا!"  # input has not ended yet

    stream.push_text(" مساعدتك؟")
    stream.end_input()
    [ev async for ev in stream]
    await stream.aclose()
    assert [p["text"] for p in opened[0].sent] == ["مرحبا!", "كيف يمكنني مساعدتك؟"]
    await tts.aclose()


@pytest.mark.virtual_time
async def test_pings_do_not_extend_the_ready_frame_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tts = _make_tts()
    opened = _install(monkeypatch, tts, lambda: _PingingWS(send_ready=False))

    with pytest.raises(APITimeoutError, match="ready frame"):
        await asyncio.wait_for(
            _run_stream(tts, ["مرحبا."], conn_options=APIConnectOptions(max_retry=0, timeout=3)),
            60,  # a guard, so a regression fails here instead of hanging
        )
    await tts.aclose()
    for ws in opened:
        await ws.close()


@pytest.mark.virtual_time
async def test_pings_do_not_extend_the_one_shot_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tts = _make_tts()
    opened = _install(monkeypatch, tts, lambda: _PingingWS(lambda payload: []))

    async def synthesize() -> None:
        stream = tts.synthesize("مرحبا", conn_options=APIConnectOptions(max_retry=0, timeout=3))
        [ev async for ev in stream]

    with pytest.raises(APITimeoutError, match="stopped streaming"):
        await asyncio.wait_for(synthesize(), 60)
    await tts.aclose()
    for ws in opened:
        await ws.close()


async def test_aclose_closes_pooled_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    tts = _make_tts()
    opened = _install(monkeypatch, tts, _FakeWS)

    await tts.wait_until_ready()
    assert len(opened) == 1
    await tts.aclose()

    assert opened[0].closed
    assert not tts._background
