# Copyright 2023 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Neuphonic TTS: settings that are baked into the websocket URL.

``_connect_ws`` builds its url as
``/speak/{lang_code}?speed={speed}&lang_code={lang_code}&encoding=...&voice_id={voice_id}``,
so ``lang_code``, ``speed`` and ``voice_id`` are all fixed at connection time. The
socket then lives in a ``utils.ConnectionPool`` created with
``mark_refreshed_on_get=True``, which restarts ``max_session_duration`` on every
acquire, so a reused connection can outlive a settings change indefinitely. Changing
any of the three must therefore invalidate the pool.

Also tests the retry behavior for streaming synthesis (regression for #7569):
the segments channel must be created per-run so that a retry after a connection
failure gets a fresh channel and does not fail with ChanClosed.
"""

from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import aiohttp
import pytest

from livekit.agents import APIConnectOptions
from livekit.plugins.neuphonic import TTS

pytestmark = pytest.mark.plugin("neuphonic")


def _tts_with_recording_pool() -> tuple[TTS, list[bool]]:
    tts = TTS(api_key="test-key")
    calls: list[bool] = []
    tts._pool.invalidate = lambda: calls.append(True)  # type: ignore[method-assign]
    return tts, calls


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("voice_id", "some-other-voice-id"),
        ("speed", 1.25),
        ("lang_code", "es"),
    ],
)
def test_update_options_invalidates_pool_for_connection_params(field: str, value: object) -> None:
    """Each of the three fields is a url parameter, so each must invalidate."""
    tts, calls = _tts_with_recording_pool()

    tts.update_options(**{field: value})

    assert calls == [True], f"changing {field} must invalidate the pooled connection"


def test_update_options_noop_leaves_pool_alone() -> None:
    """A call that changes nothing must not tear down a healthy pooled connection."""
    tts, calls = _tts_with_recording_pool()

    tts.update_options()

    assert calls == []


def test_update_options_invalidates_once_for_several_changes() -> None:
    """Changing all three together still only needs a single invalidation."""
    tts, calls = _tts_with_recording_pool()

    tts.update_options(lang_code="fr", voice_id="another-voice", speed=0.9)

    assert calls == [True]
    assert tts._opts.voice_id == "another-voice"
    assert tts._opts.speed == 0.9


SR = 22050


class _FakeWS:
    def __init__(self):
        self.sent: list[str] = []
        self.closed = False
        self.close_code = None
        self.q: asyncio.Queue = asyncio.Queue()

    async def send_str(self, data: str) -> None:
        msg = json.loads(data)
        self.sent.append(msg["text"])
        pcm = b"\x01\x00" * int(SR * 0.1)
        for p in (
            {"audio": base64.b64encode(pcm).decode(), "context_id": msg["context_id"]},
            {"audio": "", "context_id": msg["context_id"], "stop": True},
        ):
            self.q.put_nowait(
                SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps({"data": p}))
            )

    async def receive(self, timeout=None):
        return await self.q.get()

    async def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_stream_retry_after_connection_error_does_not_raise_chanclosed() -> None:
    """Regression test for #7569: retry after a connection failure must not fail
    with ChanClosed because the segments channel was already closed by the
    first attempt's tokenizer.

    The first connect raises ClientConnectionError. The second returns a fake
    websocket that answers each <STOP>-terminated message with one audio frame
    and one stop frame.
    """
    tts = TTS(api_key="test-key", sample_rate=SR)
    ws = _FakeWS()
    calls = 0

    async def connect(timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise aiohttp.ClientConnectionError("simulated transient failure")
        return ws

    tts._pool._connect_cb = connect

    stream = tts.stream(conn_options=APIConnectOptions(max_retry=1, retry_interval=0.0))
    stream.push_text("Hello there, this is a single sentence.")
    stream.end_input()

    duration = 0.0
    try:
        async for ev in stream:
            duration += ev.frame.duration
    finally:
        await stream.aclose()
        await tts.aclose()

    assert calls == 2, f"expected 2 connect attempts, got {calls}"
    assert duration > 0, "expected audio output from successful retry"


def _tts_with_fake_ws(ws: _FakeWS) -> TTS:
    tts = TTS(api_key="test-key", sample_rate=SR)

    async def connect(timeout):
        return ws

    tts._pool._connect_cb = connect
    return tts


@pytest.mark.asyncio
async def test_stream_speaks_a_sentence_released_after_the_previous_one_finished() -> None:
    """The sentence tokenizer holds the last sentence until more text or the end of
    input arrives, so the server can finish every sentence sent so far while the next
    one is still being written. The segment must not end at that point: the next
    sentence is still sent, and its audio has to be read and played rather than left
    on the pooled socket.
    """
    ws = _FakeWS()
    tts = _tts_with_fake_ws(ws)
    stream = tts.stream()

    duration = 0.0
    try:
        stream.push_text("Hello there, this is the first sentence. And here")
        ev = await asyncio.wait_for(stream.__anext__(), 1.0)
        duration += ev.frame.duration
        # the first sentence's audio and stop have both been read
        while not ws.q.empty():
            await asyncio.sleep(0)

        stream.push_text(" is the second sentence.")
        stream.end_input()

        async def _drain() -> None:
            nonlocal duration
            async for ev in stream:
                duration += ev.frame.duration

        await asyncio.wait_for(_drain(), 1.0)
    finally:
        await stream.aclose()
        await tts.aclose()

    assert len(ws.sent) == 2
    assert duration == pytest.approx(0.2, abs=0.01), "the second sentence was not played"
    assert ws.q.empty(), "audio was left unread on the pooled connection"


@pytest.mark.asyncio
async def test_stream_ends_a_segment_that_has_no_sentence() -> None:
    """Whitespace-only input opens a segment but sends no sentence, so no stop will
    ever arrive; the segment has to end instead of waiting on the socket.
    """
    ws = _FakeWS()
    tts = _tts_with_fake_ws(ws)
    stream = tts.stream()

    try:
        stream.push_text("  ")
        stream.end_input()

        async def _drain() -> None:
            async for _ in stream:
                pass

        await asyncio.wait_for(_drain(), 1.0)
    finally:
        await stream.aclose()
        await tts.aclose()

    assert ws.sent == []


class _RecordingSession:
    def __init__(self) -> None:
        self.ws_url: str | None = None
        self.post_json: dict | None = None

    async def ws_connect(self, url, headers=None):
        self.ws_url = url
        return _FakeWS()

    def post(self, url, *, json=None, **kwargs):
        self.post_json = json
        raise aiohttp.ClientConnectionError("stop after recording the request")


@pytest.mark.asyncio
async def test_ws_url_omits_speed_when_none() -> None:
    """speed=None means "server default"; it must not reach the url as the string "None"."""
    session = _RecordingSession()
    tts = TTS(api_key="test-key", speed=None, http_session=session)  # type: ignore[arg-type]

    await tts._connect_ws(1.0)

    assert session.ws_url is not None
    query = parse_qs(urlparse(session.ws_url).query)
    assert "speed" not in query
    assert query["lang_code"] == ["en"]
    await tts.aclose()


@pytest.mark.asyncio
async def test_ws_url_sends_speed_and_escapes_values() -> None:
    session = _RecordingSession()
    tts = TTS(
        api_key="test-key",
        speed=1.25,
        voice_id="a&b=c",
        jwt_token="x.y&z",
        http_session=session,  # type: ignore[arg-type]
    )

    await tts._connect_ws(1.0)

    assert session.ws_url is not None
    query = parse_qs(urlparse(session.ws_url).query)
    assert query["speed"] == ["1.25"]
    assert query["voice_id"] == ["a&b=c"]
    assert query["jwt_token"] == ["x.y&z"]
    await tts.aclose()


@pytest.mark.asyncio
async def test_sse_payload_omits_speed_when_none() -> None:
    session = _RecordingSession()
    tts = TTS(api_key="test-key", speed=None, http_session=session)  # type: ignore[arg-type]

    stream = tts.synthesize("hello", conn_options=APIConnectOptions(max_retry=0))
    with pytest.raises(Exception):  # noqa: B017
        async for _ in stream:
            pass
    await stream.aclose()

    assert session.post_json is not None
    assert "speed" not in session.post_json
    await tts.aclose()
