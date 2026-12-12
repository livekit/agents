from __future__ import annotations

import asyncio
import base64
import json
from collections import deque
from unittest.mock import MagicMock

import aiohttp
import pytest
from aiohttp import RequestInfo, WSServerHandshakeError
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from livekit.agents import APIConnectionError, APIStatusError

pytestmark = pytest.mark.plugin("cartesia")

SECRET_API_KEY = "cartesia-secret-api-key-do-not-log"


def _handshake_error_with_api_key(api_key: str) -> WSServerHandshakeError:
    url = URL("wss://api.cartesia.ai/tts/websocket")
    headers = CIMultiDict(
        {
            "Host": "api.cartesia.ai",
            "User-Agent": "LiveKit Agents Cartesia Plugin/test",
            "X-API-Key": api_key,
        }
    )
    request_info = RequestInfo(
        url=url, method="GET", headers=CIMultiDictProxy(headers), real_url=url
    )
    return WSServerHandshakeError(request_info, (), status=401, message="Unauthorized")


@pytest.mark.asyncio
async def test_connect_ws_redacts_api_key_from_handshake_error():
    from livekit.plugins.cartesia import TTS

    tts = TTS(api_key=SECRET_API_KEY)

    async def _raise(*_args, **_kwargs):
        raise _handshake_error_with_api_key(SECRET_API_KEY)

    session = MagicMock()
    session.ws_connect = MagicMock(side_effect=_raise)
    tts._session = session

    with pytest.raises(APIStatusError) as exc_info:
        await tts._connect_ws(timeout=5.0)

    err = exc_info.value
    assert err.status_code == 401
    assert SECRET_API_KEY not in repr(err)
    assert err.__cause__ is None


@pytest.mark.asyncio
async def test_connect_ws_generic_error_does_not_chain_cause():
    from livekit.plugins.cartesia import TTS

    tts = TTS(api_key=SECRET_API_KEY)
    leaky = ConnectionError(f"wss://api.cartesia.ai/tts/websocket?api_key={SECRET_API_KEY}")

    async def _raise(*_args, **_kwargs):
        raise leaky

    session = MagicMock()
    session.ws_connect = MagicMock(side_effect=_raise)
    tts._session = session

    with pytest.raises(APIConnectionError) as exc_info:
        await tts._connect_ws(timeout=5.0)

    err = exc_info.value
    assert err.__cause__ is None
    assert str(err) == "ConnectionError"
    assert SECRET_API_KEY not in repr(err)
    assert SECRET_API_KEY not in str(err)


# --- pooled websocket: stale frames/done from previous contexts must be ignored ---


class _FakeMsg:
    def __init__(self, type: aiohttp.WSMsgType, data=None, extra=None) -> None:
        self.type = type
        self.data = data
        self.extra = extra

    @classmethod
    def text(cls, payload: dict) -> _FakeMsg:
        return cls(aiohttp.WSMsgType.TEXT, json.dumps(payload))


class _FakeWS:
    """Yield stale frames/done first, then the current context's frames/done."""

    def __init__(self) -> None:
        self._sent: list[dict] = []
        self._context_id: str | None = None
        self._end_pkt_sent = asyncio.Event()
        self._built = False
        self._queue: deque[_FakeMsg] = deque()

    async def send_str(self, data: str) -> None:
        pkt = json.loads(data)
        self._sent.append(pkt)
        if self._context_id is None and pkt.get("context_id"):
            self._context_id = pkt["context_id"]
        if pkt.get("continue") is False:
            self._end_pkt_sent.set()

    async def receive(self, timeout: float | None = None) -> _FakeMsg:
        if not self._built:
            self._built = True
            stale = "stale-context-id"
            # stale leftovers from the previous context arrive first
            self._queue.append(_FakeMsg.text({"context_id": stale, "data": _b64(b"\x00" * 160)}))
            self._queue.append(_FakeMsg.text({"context_id": stale, "done": True}))

        if self._queue:
            return self._queue.popleft()

        # current frames; delay done until end_pkt so the tokenizer is closed
        ctx = self._context_id or ""
        self._queue.append(_FakeMsg.text({"context_id": ctx, "data": _b64(b"\x01" * 160)}))
        await self._end_pkt_sent.wait()
        self._queue.append(_FakeMsg.text({"context_id": ctx, "done": True}))
        return self._queue.popleft()


class _FakePool:
    def __init__(self, ws: _FakeWS) -> None:
        self._ws = ws
        self.last_acquire_time = 0.0
        self.last_connection_reused = False

    def connection(self, timeout: float):  # noqa: ANN201
        ws = self._ws

        class _Ctx:
            async def __aenter__(self_):  # noqa: N805
                return ws

            async def __aexit__(self_, *exc):  # noqa: N805
                return False

        return _Ctx()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


@pytest.mark.asyncio
async def test_synthesize_skips_stale_frames_from_previous_context():
    """Only the current context's audio is played when stale frames are pooled."""
    from livekit.agents import APIConnectOptions
    from livekit.plugins.cartesia import TTS

    tts = TTS(api_key=SECRET_API_KEY)
    tts._pool = _FakePool(_FakeWS())  # type: ignore[assignment]

    stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5.0))
    stream.push_text("hello world")
    stream.end_input()

    frames: list[bytes] = []
    async for ev in stream:
        frames.append(bytes(ev.frame.data))

    # stale frame (b"\x00") must be dropped; only current audio (b"\x01") is played
    assert frames, "no audio frames were synthesized"
    assert all(f == b"\x01" * 160 for f in frames)


@pytest.mark.asyncio
async def test_update_options_invalidates_the_pool_when_api_version_changes():
    """cartesia_version rides on the websocket URL, so pooled sockets go stale."""
    from livekit.plugins.cartesia import TTS

    tts = TTS(api_key=SECRET_API_KEY)
    invalidated = 0
    original = tts._pool.invalidate

    def counting_invalidate() -> None:
        nonlocal invalidated
        invalidated += 1
        original()

    tts._pool.invalidate = counting_invalidate  # type: ignore[method-assign]

    # a no-op update must not throw away warm connections
    tts.update_options(api_version=tts._opts.api_version)
    assert invalidated == 0, "Expected no invalidation when api_version is unchanged."

    tts.update_options(api_version="2099-01-01")
    assert tts._opts.api_version == "2099-01-01"
    assert invalidated == 1, "Changing api_version must drop pooled connections."

    # unrelated options ride in the per-request body and need no reconnect
    tts.update_options(speed=1.2)
    assert invalidated == 1, "Only connection-bound options should invalidate the pool."

    await tts.aclose()


@pytest.mark.asyncio
async def test_ws_url_carries_the_updated_api_version():
    from livekit.plugins.cartesia import TTS

    tts = TTS(api_key=SECRET_API_KEY)
    tts.update_options(api_version="2099-01-01")

    captured: dict[str, str] = {}

    class _Session:
        def ws_connect(self_, url, **kwargs):  # noqa: ANN001, N805
            captured["url"] = str(url)
            raise ConnectionError("stop here, the URL is what matters")

    tts._ensure_session = lambda: _Session()  # type: ignore[method-assign]

    with pytest.raises(APIConnectionError):
        await tts._connect_ws(timeout=1.0)

    assert "cartesia_version=2099-01-01" in captured["url"], (
        f"Expected the new api_version in the handshake URL, got {captured['url']}"
    )

    await tts.aclose()


@pytest.mark.asyncio
async def test_rest_request_sends_the_configured_api_version_header():
    """The header and the body must agree; the body is shaped by _opts.api_version."""
    from livekit.plugins.cartesia import TTS
    from livekit.plugins.cartesia.tts import API_VERSION_HEADER

    tts = TTS(api_key=SECRET_API_KEY, api_version="2099-01-01")
    captured: dict[str, object] = {}

    class _Resp:
        async def __aenter__(self_):  # noqa: N805
            raise ConnectionError("stop here, the headers are what matter")

        async def __aexit__(self_, *exc):  # noqa: N805
            return False

    class _Session:
        def post(self_, url, *, headers, **kwargs):  # noqa: ANN001, N805
            captured["headers"] = headers
            return _Resp()

    tts._ensure_session = lambda: _Session()  # type: ignore[method-assign]

    stream = tts.synthesize("hello")
    with pytest.raises(APIConnectionError):
        async for _ in stream:
            pass
    await stream.aclose()

    headers = captured.get("headers")
    assert headers is not None, "The REST path never issued a request."
    assert headers[API_VERSION_HEADER] == "2099-01-01", (
        f"Header sent {headers[API_VERSION_HEADER]!r} while the body was built for "
        f"{tts._opts.api_version!r}"
    )

    await tts.aclose()


def test_timestamp_options_are_sent_only_on_the_websocket_when_enabled():
    from livekit.plugins.cartesia import TTS
    from livekit.plugins.cartesia.tts import _to_cartesia_options

    tts = TTS(api_key=SECRET_API_KEY)
    streaming = _to_cartesia_options(tts._opts, streaming=True)
    assert "add_phoneme_timestamps" not in streaming
    assert "use_normalized_timestamps" not in streaming

    tts = TTS(
        api_key=SECRET_API_KEY,
        add_phoneme_timestamps=True,
        use_normalized_timestamps=True,
    )
    streaming = _to_cartesia_options(tts._opts, streaming=True)
    assert streaming["add_phoneme_timestamps"] is True
    assert streaming["use_normalized_timestamps"] is True

    # the bytes endpoint does not accept timestamp options
    rest = _to_cartesia_options(tts._opts, streaming=False)
    assert "add_phoneme_timestamps" not in rest
    assert "use_normalized_timestamps" not in rest


@pytest.mark.parametrize("language", ["ja", "tr", "hi"])
def test_word_timestamps_stay_on_for_languages_beyond_en_de_es_fr(language, caplog):
    from livekit.plugins.cartesia import TTS
    from livekit.plugins.cartesia.tts import _to_cartesia_options

    tts = TTS(api_key=SECRET_API_KEY, model="sonic-3", language=language)

    assert tts.capabilities.aligned_transcript is True
    assert _to_cartesia_options(tts._opts, streaming=True)["add_timestamps"] is True
    assert not [r for r in caplog.records if "word_timestamps" in r.getMessage()]


@pytest.mark.asyncio
async def test_update_options_sets_timestamp_options():
    from livekit.plugins.cartesia import TTS

    tts = TTS(api_key=SECRET_API_KEY)
    tts.update_options(add_phoneme_timestamps=True, use_normalized_timestamps=True)
    assert tts._opts.add_phoneme_timestamps is True
    assert tts._opts.use_normalized_timestamps is True

    tts.update_options(add_phoneme_timestamps=False)
    assert tts._opts.add_phoneme_timestamps is False
    assert tts._opts.use_normalized_timestamps is True

    await tts.aclose()


class _PhonemeFakeWS(_FakeWS):
    """Send a phoneme_timestamps message ahead of the current context's audio."""

    async def receive(self, timeout: float | None = None) -> _FakeMsg:
        if not self._built:
            self._built = True
            await self._end_pkt_sent.wait()
            ctx = self._context_id or ""
            self._queue.append(
                _FakeMsg.text(
                    {
                        "type": "phoneme_timestamps",
                        "context_id": ctx,
                        "phoneme_timestamps": {
                            "phonemes": ["h", "ə"],
                            "start": [0.0, 0.05],
                            "end": [0.05, 0.1],
                        },
                    }
                )
            )
            self._queue.append(_FakeMsg.text({"context_id": ctx, "data": _b64(b"\x01" * 160)}))
            self._queue.append(_FakeMsg.text({"context_id": ctx, "done": True}))
        return self._queue.popleft()


@pytest.mark.asyncio
async def test_phoneme_timestamps_message_is_not_reported_as_unexpected(caplog):
    from livekit.agents import APIConnectOptions
    from livekit.plugins.cartesia import TTS

    tts = TTS(api_key=SECRET_API_KEY, add_phoneme_timestamps=True)
    tts._pool = _FakePool(_PhonemeFakeWS())  # type: ignore[assignment]

    stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5.0))
    stream.push_text("hello")
    stream.end_input()

    frames = [ev async for ev in stream]

    assert frames, "audio after the phoneme message must still be synthesized"
    assert not [r for r in caplog.records if "unexpected message" in r.getMessage()]


@pytest.mark.parametrize("speed", [1, 2, 1.25])
def test_sonic_3_accepts_numeric_speed(speed):
    from livekit.plugins.cartesia import TTS
    from livekit.plugins.cartesia.tts import _to_cartesia_options

    tts = TTS(api_key=SECRET_API_KEY, model="sonic-3", speed=speed)
    options = _to_cartesia_options(tts._opts, streaming=True)
    assert options["generation_config"]["speed"] == speed

    tts.update_options(speed=1)
    assert _to_cartesia_options(tts._opts, streaming=True)["generation_config"]["speed"] == 1


@pytest.mark.parametrize("speed", ["fast", True])
def test_sonic_3_rejects_non_numeric_speed(speed):
    from livekit.plugins.cartesia import TTS

    with pytest.raises(ValueError, match="speed must be a number for sonic-3"):
        TTS(api_key=SECRET_API_KEY, model="sonic-3", speed=speed)


class _WordTimestampsFakeWS(_FakeWS):
    """Return the given words as one word_timestamps message after the input ends."""

    def __init__(self, words: list[str]) -> None:
        super().__init__()
        self._words = words

    async def receive(self, timeout: float | None = None) -> _FakeMsg:
        if not self._built:
            self._built = True
            await self._end_pkt_sent.wait()
            ctx = self._context_id or ""
            n = len(self._words)
            self._queue.append(_FakeMsg.text({"context_id": ctx, "data": _b64(b"\x01" * 160)}))
            self._queue.append(
                _FakeMsg.text(
                    {
                        "type": "timestamps",
                        "context_id": ctx,
                        "word_timestamps": {
                            "words": self._words,
                            "start": [i * 0.1 for i in range(n)],
                            "end": [(i + 1) * 0.1 for i in range(n)],
                        },
                    }
                )
            )
            self._queue.append(_FakeMsg.text({"context_id": ctx, "done": True}))
        return self._queue.popleft()


async def _timed_transcript(text: str, words: list[str]) -> str:
    from livekit.agents import APIConnectOptions
    from livekit.agents.types import USERDATA_TIMED_TRANSCRIPT
    from livekit.plugins.cartesia import TTS

    tts = TTS(api_key=SECRET_API_KEY, use_normalized_timestamps=True)
    tts._pool = _FakePool(_WordTimestampsFakeWS(words))  # type: ignore[assignment]

    stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5.0))
    stream.push_text(text)
    stream.end_input()

    out: list[str] = []
    async for ev in stream:
        out.extend(ev.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, None) or [])
    return "".join(out)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "words", "expected"),
    [
        # the spoken form differs from the text in the middle of a sentence
        (
            "Your total is $249.90, due today.",
            "Your total is two hundred dollars, due today.".split(),
            "Your total is two hundred dollars, due today. ",
        ),
        (
            "Call 555-0123 for help.",
            "Call five, five, five. for help.".split(),
            "Call five, five, five. for help. ",
        ),
        # ... at the first word of the second sentence
        (
            "Thanks for waiting on the line. Dr. Smith will see you now.",
            "Thanks for waiting on the line. doctor Smith will see you now.".split(),
            "Thanks for waiting on the line. doctor Smith will see you now. ",
        ),
        # ... at the first word: there is no space before it to keep
        (
            "Dr. Smith will see you now.",
            "doctor Smith will see you now.".split(),
            "doctor Smith will see you now. ",
        ),
        # one more word than the text: a single space, not the end-of-input padding too
        (
            "Hello world.",
            "Hello world. extra".split(),
            "Hello world. extra ",
        ),
        # nothing was sent: no space before the first word
        ("", ["hello"], "hello "),
        # every word matches the text: unchanged
        (
            "The meeting moved to Friday.",
            "The meeting moved to Friday.".split(),
            "The meeting moved to Friday.",
        ),
    ],
)
async def test_normalized_timestamps_keep_the_space_before_the_first_unmatched_word(
    text: str, words: list[str], expected: str
):
    # a trailing space after the last word is harmless and was there before
    assert (await _timed_transcript(text, words)).rstrip() == expected.rstrip()
