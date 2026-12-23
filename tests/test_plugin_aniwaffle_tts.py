from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import re
import runpy
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    tokenize,
)
from livekit.agents.tts import SynthesizedAudio
from livekit.agents.voice.transcription.filters import filter_emoji, filter_markdown
from livekit.plugins import aniwaffle
from livekit.plugins.aniwaffle.utils import _MarkupFilter

pytestmark = pytest.mark.unit

NO_RETRY = APIConnectOptions(max_retry=0, timeout=2.0)
# the default tokenizer joins short sentences
EACH_SENTENCE = tokenize.blingfire.SentenceTokenizer(min_sentence_len=1)


class FakeAniwaffle:
    """In-memory aiohttp session. A stop produces 60 ms of PCM or a scripted API error."""

    def __init__(
        self,
        *,
        error: dict[str, Any] | None = None,
        handshake_status: int | None = None,
    ) -> None:
        self.error = error
        self.handshake_status = handshake_status
        self.events: list[dict[str, Any]] = []
        self.pcm = b"\x01\x00" * 24000
        self.bodies: list[dict[str, Any]] = []
        self.flushed = asyncio.Event()
        self.closed = 0
        self.auto_reply = True
        self.socket: FakeSocket
        self.disconnect = False
        self.audio_overrides: dict[str, Any] = {}
        self.headers = {
            "Content-Type": "audio/pcm;rate=24000;channels=1",
            "X-Audio-Format": "pcm_24000",
            "X-Audio-Channels": "1",
            "X-Request-Id": "rq_1",
        }

    async def ws_connect(
        self, url: str, *, headers: dict[str, str], **kwargs: object
    ) -> FakeSocket:
        assert url == "wss://aniwaffle.com/v1/tts/stream"
        assert headers["Authorization"] == "Bearer test-key"
        if self.handshake_status:
            raise aiohttp.WSServerHandshakeError(Mock(), (), status=self.handshake_status)
        self.socket = FakeSocket(self)
        return self.socket

    @contextlib.asynccontextmanager
    async def post(
        self, url: str, *, headers: dict[str, str], json: dict[str, Any], **kwargs: object
    ) -> AsyncIterator[Mock]:
        assert url == "https://aniwaffle.com/v1/tts"
        assert headers["Authorization"] == "Bearer test-key"
        assert kwargs["allow_redirects"] is False
        self.bodies.append(json)

        async def chunks() -> AsyncIterator[tuple[bytes, bool]]:
            yield self.pcm, True

        response = Mock(
            status=400 if self.error else 200,
            headers=self.headers,
            content_type=self.headers["Content-Type"].split(";")[0],
        )
        response.json = AsyncMock(return_value={"request_id": "rq_1", **(self.error or {})})
        response.content.iter_chunks = chunks
        yield response

    def texts(self) -> list[str]:
        return [e.get("text", "|") for e in self.events if e["event"] in ("text", "flush")]


class FakeSocket:
    close_code = 1000

    def __init__(self, api: FakeAniwaffle) -> None:
        self.api = api
        self.inbox: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
        self.request: dict[str, Any] = {}

    async def __aenter__(self) -> FakeSocket:
        return self

    async def __aexit__(self, *args: object) -> None:
        self.api.closed += 1

    def emit(self, event: str, **data: Any) -> None:
        payload = json.dumps({"event": event, "request_id": "rq_1", **data})
        self.inbox.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, payload, ""))

    async def send_json(self, event: dict[str, Any]) -> None:
        self.api.events.append(event)
        if event["event"] == "start":
            self.request = event["request"]
        elif event["event"] == "flush":
            self.api.flushed.set()
        elif event["event"] == "stop" and self.api.auto_reply:
            if self.api.disconnect:
                self.inbox.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, 1000, ""))
            elif self.api.error:
                self.emit("error", **self.api.error)
            else:
                fmt = self.request["output_format"]
                channels = 2 if "stereo" in self.request["model"] else 1
                size = int(fmt.split("_")[1]) // 50 * channels
                data: dict[str, Any] = {
                    "format": fmt,
                    "audio": base64.b64encode(b"\x01\x00" * size).decode(),
                }
                if channels == 2:
                    data["channels"] = 2
                data.update(self.api.audio_overrides)
                for seq in range(1, 4):
                    self.emit("audio", seq=seq, **data)
                self.emit("usage", usage={"chars": 1})
                self.emit("finish", reason="stop")

    async def receive(self, *, timeout: float | None = None) -> aiohttp.WSMessage:
        return await asyncio.wait_for(self.inbox.get(), timeout=timeout)


@contextlib.asynccontextmanager
async def serve(fake: FakeAniwaffle, **kwargs: Any) -> AsyncIterator[aniwaffle.TTS]:
    tts = aniwaffle.TTS(
        api_key="test-key", http_session=cast(aiohttp.ClientSession, fake), **kwargs
    )
    try:
        yield tts
    finally:
        await tts.aclose()


async def _speak(
    tts: aniwaffle.TTS, *chunks: str, conn_options: APIConnectOptions = NO_RETRY
) -> list[SynthesizedAudio]:
    stream = tts.stream(conn_options=conn_options)
    for i, chunk in enumerate(chunks):
        if i:
            await asyncio.sleep(0)  # let the stream send what it can between tokens
        stream.push_text(chunk)
    stream.end_input()
    async with stream:
        return [ev async for ev in stream]


async def test_stream_flushes_at_sentence_ends_outside_spans() -> None:
    fake = FakeAniwaffle()
    async with serve(fake, tokenizer=EACH_SENTENCE) as tts:
        chunks = ["<hap", "py>やった！", "本当に", "ありがとう。", "</happy>", "また明日ね。"]
        frames = await _speak(tts, *chunks)
    assert sum(ev.frame.duration for ev in frames) == pytest.approx(0.06)
    assert fake.events[0] == {
        "event": "start",
        "request": {
            "voice_id": "builtin_voice_062",
            "model": "waffle:0.1-flash-preview",
            "output_format": "pcm_24000",
        },
    }
    # the span stays open across its two sentences, so the first flush is after it closes
    assert fake.texts() == ["<happy>やった！本当にありがとう。</happy>", "|", "また明日ね。", "|"]
    assert fake.events[-1] == {"event": "stop"}


async def test_stream_closes_spans_left_open() -> None:
    fake = FakeAniwaffle()
    async with serve(fake, tokenizer=EACH_SENTENCE) as tts:
        await _speak(tts, "Sure. <whispering>It's a ", "secret. Don't tell")
    assert "".join(t for t in fake.texts() if t != "|") == (
        "Sure. <whispering>It's a secret. Don't tell</whispering>"
    )
    assert fake.texts().count("|") == 2  # after "Sure. " and at the end


async def test_empty_reply_is_silent_and_sends_no_stop() -> None:
    fake = FakeAniwaffle()
    async with serve(fake) as tts:
        assert await _speak(tts) == []
    assert fake.events == [{"event": "start", "request": fake.events[0]["request"]}]


async def test_flush_before_text_does_not_end_the_stream() -> None:
    fake = FakeAniwaffle()
    async with serve(fake) as tts:
        async with tts.stream(conn_options=NO_RETRY) as stream:
            stream.flush()
            stream.push_text("Hello.")
            stream.end_input()
            assert [ev async for ev in stream]
    assert fake.texts() == ["Hello.", "|"]
    assert fake.events.count({"event": "stop"}) == 1


@pytest.mark.virtual_time
@pytest.mark.parametrize("more_text", [False, True])
async def test_stream_ends_at_the_first_flush_after_text(
    more_text: bool, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeAniwaffle()
    async with serve(fake) as tts:
        async with tts.stream(conn_options=NO_RETRY) as stream:
            stream.push_text("First part. ")
            stream.flush()
            if more_text:
                stream.push_text("Second part.")

            async def collect() -> list[SynthesizedAudio]:
                return [ev async for ev in stream]

            # end_input() is never called
            frames = await asyncio.wait_for(collect(), 5)
    assert fake.texts() == ["First part. ", "|"]
    assert fake.events[-1] == {"event": "stop"}
    assert sum(ev.is_final for ev in frames) == 1
    # the framework drops the second part before it reaches the plugin
    assert ("multiple segments" in caplog.text) is more_text


async def test_interruption_closes_the_socket_without_stop() -> None:
    fake = FakeAniwaffle()
    async with serve(fake) as tts:
        stream = tts.stream(conn_options=NO_RETRY)
        stream.push_text("This is a whole sentence. This is half of")
        await fake.flushed.wait()
        await stream.aclose()
        assert fake.closed == 1
    # the first sentence is generated before the reply ends; closing the socket stops that
    assert fake.texts() == ["This is a whole sentence. ", "|"]
    assert {"event": "stop"} not in fake.events


async def test_tokenizer_error_ends_the_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer = tokenize.blingfire.SentenceTokenizer()
    sentences = tokenizer.stream()
    monkeypatch.setattr(sentences, "push_text", Mock(side_effect=RuntimeError))
    monkeypatch.setattr(sentences, "end_input", Mock(side_effect=RuntimeError))
    monkeypatch.setattr(tokenizer, "stream", lambda: sentences)
    fake = FakeAniwaffle()
    async with serve(fake, tokenizer=tokenizer) as tts:
        with pytest.raises(APIConnectionError):
            await asyncio.wait_for(_speak(tts, "Hello there."), 5)
    assert fake.closed == 1


async def test_stereo_model_returns_two_channels() -> None:
    fake = FakeAniwaffle()
    async with serve(fake, model="waffle:0.1-stereo-preview", sample_rate=48000) as tts:
        assert tts.num_channels == 2
        frames = await _speak(tts, "<left:near>こっちだよ。</left:near>")
    assert {ev.frame.num_channels for ev in frames} == {2}
    assert fake.texts() == ["<left:near>こっちだよ。</left:near>", "|"]


FLASH, MONO, STEREO = (
    "waffle:0.1-flash-preview",
    "waffle:0.1-preview",
    "waffle:0.1-stereo-preview",
)


@pytest.mark.parametrize(
    ("model", "new_model", "switched"),
    [(FLASH, MONO, True), (MONO, FLASH, True), (FLASH, STEREO, False), (STEREO, MONO, False)],
)
async def test_update_options_keeps_the_channel_count(
    model: str, new_model: str, switched: bool, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeAniwaffle()
    async with serve(fake, model=model) as tts:
        channels = tts.num_channels
        tts.update_options(voice="my_voice", model=new_model)
        assert tts.model == (new_model if switched else model)
        assert tts.num_channels == channels
        frames = await _speak(tts, "Hello.")
    # the voice changes either way
    request = fake.events[0]["request"]
    assert (request["voice_id"], request["model"]) == ("my_voice", tts.model)
    assert {ev.frame.num_channels for ev in frames} == {channels}
    assert ("keeping the current model" in caplog.text) is not switched


@pytest.mark.virtual_time
@pytest.mark.parametrize(("more_audio", "finish"), [(False, False), (True, False), (True, True)])
async def test_stream_idle_timeout_starts_at_stop(more_audio: bool, finish: bool) -> None:
    fake = FakeAniwaffle()
    fake.auto_reply = False
    loop = asyncio.get_running_loop()
    packets = [b"\x01\x00" * 4800, b"\x02\x00" * 4800]

    def audio(seq: int) -> None:
        fake.socket.emit(
            "audio", seq=seq, format="pcm_24000", audio=base64.b64encode(packets[seq - 1]).decode()
        )

    async with serve(fake) as tts:
        async with tts.stream(conn_options=NO_RETRY) as stream:
            stream.push_text("The first sentence is complete. The LLM is slow")
            await fake.flushed.wait()
            audio(1)
            first = await anext(stream)
            assert first.frame.duration > 0

            # Idle while the LLM is still writing. The receive pending at stop has
            # just 0.1 s left, but the provider gets a fresh 2 s from stop.
            start = loop.time()
            loop.call_later(3.9, stream.end_input)
            if more_audio:
                loop.call_later(5.8, audio, 2)
            if finish:
                loop.call_later(7.7, fake.socket.emit, "finish")
                frames = [first] + [ev async for ev in stream]
                assert frames[-1].is_final and sum(ev.is_final for ev in frames) == 1
                # After a long idle gap the SDK can append a 10 ms silent end marker.
                pcm = b"".join(bytes(ev.frame.data) for ev in frames)
                expected = b"".join(packets)
                assert pcm in (expected, expected + b"\0\0" * 240)
            else:
                with pytest.raises(APITimeoutError):
                    async for _ in stream:
                        pass
                assert loop.time() - start == pytest.approx(7.8 if more_audio else 5.9, abs=1e-4)
    assert fake.events[-1] == {"event": "stop"}
    assert fake.closed == 1


async def test_finish_before_stop_rejects_partial_audio() -> None:
    fake = FakeAniwaffle()
    fake.auto_reply = False
    async with serve(fake) as tts:
        async with tts.stream(conn_options=NO_RETRY) as stream:
            stream.push_text("The first sentence is complete. Next")
            await fake.flushed.wait()
            fake.socket.emit(
                "audio", seq=1, format="pcm_24000", audio=base64.b64encode(fake.pcm).decode()
            )
            assert (await anext(stream)).frame.duration > 0
            fake.socket.emit("finish", reason="stop")
            with pytest.raises(APIConnectionError):
                async for _ in stream:
                    pass
    assert {"event": "stop"} not in fake.events
    assert fake.closed == 1


@pytest.mark.virtual_time
@pytest.mark.parametrize("stalled", [False, True])
async def test_finish_during_stop_waits_for_write(
    monkeypatch: pytest.MonkeyPatch, stalled: bool
) -> None:
    fake = FakeAniwaffle()
    send = FakeSocket.send_json
    written = False

    async def slow_send(socket: FakeSocket, event: dict[str, Any]) -> None:
        nonlocal written
        await send(socket, event)
        if event["event"] == "stop":
            # The server has replied, but the local transport is still draining.
            await asyncio.sleep(3 if stalled else 0.1)
            written = True

    monkeypatch.setattr(FakeSocket, "send_json", slow_send)
    async with serve(fake) as tts:
        if stalled:
            with pytest.raises(APITimeoutError):
                await _speak(tts, "Hello.")
        else:
            assert await _speak(tts, "Hello.")
    assert written is not stalled
    assert fake.closed == 1


async def test_disconnect_before_finish() -> None:
    fake = FakeAniwaffle()
    fake.disconnect = True
    async with serve(fake) as tts:
        with pytest.raises(APIConnectionError):
            await _speak(tts, "Hello.")
    assert fake.closed == 1


@pytest.mark.parametrize(
    "override",
    [
        {"channels": 2},
        {"format": "pcm_48000"},
        {"format": None},
        {"audio": "***"},
        {"audio": ""},
        {"audio": "AQ=="},
    ],
)
async def test_rejects_malformed_stream_audio(override: dict[str, Any]) -> None:
    fake = FakeAniwaffle()
    fake.audio_overrides.update(override)
    async with serve(fake) as tts:
        with pytest.raises(APIError) as exc:
            await _speak(tts, "Hello.")
    assert not exc.value.retryable


@pytest.mark.parametrize(
    ("error", "status", "retryable"),
    [
        ({"code": "invalid_request", "retryable": False, "detail": "Bad tag."}, 400, False),
        ({"code": "rate_limited", "retryable": True, "detail": None}, 429, True),
        ({"code": "provider_unavailable", "retryable": True}, 500, True),
    ],
)
async def test_stream_errors_map_to_status(error: dict, status: int, retryable: bool) -> None:
    fake = FakeAniwaffle(error=error)
    async with serve(fake) as tts:
        with pytest.raises(APIStatusError) as exc:
            await _speak(tts, "Hello there.")
    assert (exc.value.status_code, exc.value.retryable) == (status, retryable)
    assert (exc.value.body, exc.value.request_id) == (error["code"], "rq_1")
    detail = error.get("detail")
    assert exc.value.message == f"Aniwaffle error: {error['code']}" + (
        f": {detail}" if detail else ""
    )


async def test_rejected_key_fails_the_handshake() -> None:
    fake = FakeAniwaffle(handshake_status=401)
    async with serve(fake) as tts:
        with pytest.raises(APIStatusError) as exc:
            await _speak(tts, "Hello there.")
    assert (exc.value.status_code, exc.value.retryable) == (401, False)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Use x<limit for the first check, then allow incoming requests when retries>0.",
            r"Use x\<limit for the first check, then allow incoming requests when retries>0.",
        ),
        ("<details open>Reset instructions</details>", "Reset instructions"),
        ("<input type=checkbox checked name=cheese disabled> Cheese", " Cheese"),
        ('<VIDEO controls muted poster="a b">Intro</VIDEO>', "Intro"),
        ("<div hidden>Text</div>", "Text"),
        ("<a href=/>Home</a>", "Home"),
        ("x<limit hidden>0.", r"x\<limit hidden>0."),
        ("x<limit open>0.", r"x\<limit open>0."),
        ("x<a and b>0.", r"x\<a and b>0."),
        ("x<limit and retries>0.", r"x\<limit and retries>0."),
        ("x<limit and n=1 when retries>0.", r"x\<limit and n=1 when retries>0."),
        (
            'See <a href="https://docs.example.com/accounts/reset-your-password/faq">the guide</a>.',
            "See the guide.",
        ),
        ("<span lang='en US' id=demo>Hi!</span>", "Hi!"),
        ("Meet at [5 p.m.].", r"Meet at \[5 p.m.]."),
        ("次は[東京駅]です。", r"次は\[東京駅]です。"),
        ("See [  Note: A-17  ].", r"See \[  Note: A-17  ]."),
        ("[moaning]Hi", "Hi"),
        ("<aroused>Hi</aroused>[panting][licking]", "<aroused>Hi</aroused>[panting][licking]"),
        ("Go [applause] now.", r"Go \[applause] now."),
        (r"Path \\[docs]\a", r"Path \\\\\[docs]\\a"),
        ("[face:joy][笑]<happy>はい！</happy>", "<happy>はい！</happy>"),
        (
            "[sighing][gasping][sniffing][ LAUGHING ][groaning][crying][coughing]",
            "[sighing][gasping][sniffing][laughing][groaning][crying][coughing]",
        ),
    ],
)
@pytest.mark.parametrize("streaming", [False, True], ids=["http", "ws"])
async def test_literal_text_and_markup(text: str, expected: str, streaming: bool) -> None:
    fake = FakeAniwaffle()
    async with serve(fake) as tts:
        if streaming:
            # Split every cue and literal bracket across tokens.
            await _speak(tts, *text)
            actual = "".join(e["text"] for e in fake.events if e["event"] == "text")
        else:
            await tts.synthesize(text, conn_options=NO_RETRY).collect()
            actual = fake.bodies[0]["text"]
    assert actual == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("First. Meet at [5 p.m. tomorrow]. Next.", r"First. |Meet at \[5 p.m. tomorrow]. |Next."),
        (
            "次は。[東京駅。北口！]です。次は渋谷駅です。",
            r"次は。|\[東京駅。北口！]です。|次は渋谷駅です。",
        ),
        ("[x. <a b]> hi. Next.", r"\[x. \<a b]> hi. |Next."),
        (r"[A < B! C\D] here. Next.", r"\[A \< B! C\\D] here. |Next."),
    ],
)
@pytest.mark.parametrize("chunked", [False, True])
async def test_stream_flushes_around_bracketed_phrases(
    text: str, expected: str, chunked: bool
) -> None:
    fake = FakeAniwaffle()
    async with serve(fake, tokenizer=EACH_SENTENCE) as tts:
        chunks = list(text) if chunked else [text]
        await _speak(tts, *chunks)

    # fake.texts() inserts a pipe for each flush
    assert "".join(fake.texts()) == expected + "|"
    assert fake.events[-1] == {"event": "stop"}


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (
            "[Type <code here] [then >",
            " and <Enter>]",
            r"\[Type \<code here] \[then > and \<Enter>]",
        ),
        ('<span title="["> <happy title="]', '">Hello</happy>', " <happy>Hello</happy>"),
    ],
)
async def test_openers_inside_markup_do_not_steal_a_later_token(
    first: str, second: str, expected: str
) -> None:
    fake = FakeAniwaffle()
    async with serve(fake) as tts:
        await _speak(tts, first, second)
    assert "".join(fake.texts()) == expected + "|"


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ('a href="https://docs.example.com/accounts/reset-your-password/faq"', ""),
        ("a" * 64 + " a=" + "x" * 62, ""),
        ("a" * 65, r"\<" + "a" * 65 + ">"),
        ("tag a=" + "x" * 63, r"\<tag a=" + "x" * 63 + ">"),
    ],
)
def test_tag_name_and_attributes_have_separate_limits(tag: str, expected: str) -> None:
    text = f"See <{tag}>the guide</a>."
    for chunks in ([text], list(text)):
        markup = _MarkupFilter(stereo=False)
        for chunk in chunks:
            markup.push(chunk)
        markup.end()
        assert markup.rest() == f"See {expected}the guide."


async def test_synthesize_posts_filtered_text() -> None:
    fake = FakeAniwaffle()
    async with serve(fake, voice="my_voice", model="waffle:0.1-flash-preview") as tts:
        frame = await tts.synthesize("[笑] <happy>Hi!", conn_options=NO_RETRY).collect()
        fake.error = {"code": "invalid_voice", "retryable": False, "detail": "No such voice."}
        with pytest.raises(APIStatusError) as exc:
            await tts.synthesize("Hello.", conn_options=NO_RETRY).collect()
    assert frame.duration == 1.0
    assert bytes(frame.data) == b"\x01\x00" * 24000
    assert fake.bodies[0] == {
        "text": " <happy>Hi!</happy>",
        "realtime": True,
        "voice_id": "my_voice",
        "model": "waffle:0.1-flash-preview",
        "output_format": "pcm_24000",
    }
    assert (exc.value.status_code, exc.value.body) == (400, "invalid_voice")
    assert exc.value.message == "Aniwaffle error: invalid_voice: No such voice."


@pytest.mark.parametrize(
    "headers",
    [
        {"Content-Type": "application/json"},
        {"Content-Type": "audio/pcm;rate=44100"},
        {"Content-Type": "audio/pcm;channels=2"},
        {"X-Audio-Format": "pcm_48000"},
        {"X-Audio-Channels": "2"},
    ],
)
async def test_rejects_inconsistent_pcm_headers(headers: dict[str, str]) -> None:
    fake = FakeAniwaffle()
    fake.headers.update(headers)
    async with serve(fake) as tts:
        with pytest.raises(APIError) as exc:
            await tts.synthesize("Hello.", conn_options=NO_RETRY).collect()
    assert not exc.value.retryable


@pytest.mark.parametrize("pcm", [b"", b"\x01"])
async def test_invalid_pcm_length(pcm: bytes) -> None:
    fake = FakeAniwaffle()
    fake.pcm = pcm
    async with serve(fake) as tts:
        with pytest.raises(APIError) as exc:
            await tts.synthesize("Hello.", conn_options=NO_RETRY).collect()
    assert not exc.value.retryable


def test_reads_the_environment_key_for_any_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANIWAFFLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ANIWAFFLE_API_KEY"):
        aniwaffle.TTS()
    monkeypatch.setenv("ANIWAFFLE_API_KEY", "environment-key")
    for url in (
        "https://aniwaffle.com",
        "https://jp.aniwaffle.com/",
        "https://custom.invalid",
        "http://127.0.0.1:9889",
    ):
        assert aniwaffle.TTS(base_url=url)._opts.api_key == "environment-key"
        tts = aniwaffle.TTS(base_url=url, api_key="explicit-key")
        assert tts._opts.api_key == "explicit-key"
        assert "explicit-key" not in repr(tts._opts)


@pytest.mark.parametrize(
    "url",
    [
        "http://aniwaffle.com",
        "https://local@custom.invalid",
        "https://custom.invalid?test=1",
        "https://custom.invalid#test",
        "file:///voice",
    ],
)
def test_rejects_invalid_base_urls(url: str) -> None:
    with pytest.raises(ValueError):
        aniwaffle.TTS(base_url=url, api_key="test-key")


@pytest.mark.parametrize(
    ("text", "stereo", "expected"),
    [
        # Waffle tags are kept, other markup is removed
        (
            "<happy>Hi</happy> [laughing] [笑]<think>ok</think>",
            False,
            "<happy>Hi</happy> [laughing] ok",
        ),
        ("[face:joy]<Whispering>Psst</Whispering>", False, "<whispering>Psst</whispering>"),
        ('<expr type="expression" label="happy"/>Hi<happy/>', False, "Hi"),
        # literal markup characters are escaped
        ("1 < 2 \\ [", False, "1 \\< 2 \\\\ \\["),
        # out-of-order nesting drops the inner span, stray closers are dropped
        ("<whispering><happy>a</happy></whispering>", False, "<whispering>a</whispering>"),
        ("<happy><sad>a</sad></happy>b</sad>", False, "<happy>a</happy>b"),
        # closing an outer span closes the spans inside it; open spans are closed at the end
        (
            "<happy><whispering>a</happy> <sad>b",
            False,
            "<happy><whispering>a</whispering></happy> <sad>b</sad>",
        ),
        # position spans need Waffle Stereo
        ("<left:near>a</left:near>", False, "a"),
        (
            "<left:near><happy>a</happy></left:near>",
            True,
            "<left:near><happy>a</happy></left:near>",
        ),
    ],
)
def test_markup_filter(text: str, stereo: bool, expected: str) -> None:
    markup = _MarkupFilter(stereo=stereo)
    markup.push(text)
    markup.end()
    assert markup.rest() == expected


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize(
    "tokenizer", [tokenize.blingfire.SentenceTokenizer(), EACH_SENTENCE], ids=["default", "each"]
)
async def test_stream_divides_text_like_the_tokenizer(
    tokenizer: tokenize.SentenceTokenizer, chunked: bool
) -> None:
    text = (
        "No. Never mind. Dr. Smith can see you at 3 p.m. on Monday. Meet me at 3 p.m. New York "
        "time. He left the U.S. Embassy.\nIt costs 3.5 dollars! はい。わかりました。今日はいい天気"
        "ですね。散歩に行きましょう。"
    )
    chunks = list(text) if chunked else [text]
    sentences = tokenizer.stream()
    for chunk in chunks:
        sentences.push_text(chunk)
    sentences.end_input()
    expected = ["".join(sentence.token.split()) async for sentence in sentences]

    fake = FakeAniwaffle()
    async with serve(fake, tokenizer=tokenizer) as tts:
        await _speak(tts, *chunks)
    *parts, last = "".join(fake.texts()).split("|")
    assert last == ""
    assert ["".join(part.split()) for part in parts] == expected
    assert "".join(parts) == text
    assert len(parts) > 3


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # whole short sentences and abbreviations with the default tokenizer
        ("No. Never mind.", "No. Never mind."),
        ("Meet me at 3 p.m. New York time.", "Meet me at 3 p.m. New York time."),
        # one span per sentence does not hold the reply back
        (
            "<happy>Yes, of course I will!</happy> <sad>But I am so sorry about it.</sad> "
            "<happy>Anyway, let us go now!</happy> Bye.",
            "<happy>Yes, of course I will!</happy> |<sad>But I am so sorry about it.</sad> "
            "|<happy>Anyway, let us go now!</happy> |Bye.",
        ),
        (
            "<happy>Yes, of course I will!</happy><sad>But I am so sorry about it.</sad>",
            "<happy>Yes, of course I will!</happy>|<sad>But I am so sorry about it.</sad>",
        ),
        # a tag separates sentences that have no space between them
        (
            "That sounds like a great idea!<sad>But I am busy today.</sad>",
            "That sounds like a great idea!|<sad>But I am busy today.</sad>",
        ),
        (
            "That sounds like a great idea![laughing]But I am busy today.",
            "That sounds like a great idea!|[laughing]But I am busy today.",
        ),
        # a span is never divided
        (
            "<sad>I am so sorry about that. It was my fault, really.</sad> Shall we go for lunch?",
            "<sad>I am so sorry about that. It was my fault, really.</sad> |Shall we go for lunch?",
        ),
        # a sound belongs to the sentence after it
        (
            "I really like your new hat. [laughing] Where did you get it?",
            "I really like your new hat. |[laughing] Where did you get it?",
        ),
        ("[laughing]", "[laughing]"),
        # unless it ends a span or the reply
        (
            "<happy>That is such wonderful news! [laughing]</happy> <sad>But I have to go home now. "
            "[sighing] </sad>That is so funny, my friend. [laughing]",
            "<happy>That is such wonderful news! [laughing]</happy> |<sad>But I have to go home now. "
            "[sighing] </sad>|That is so funny, my friend. [laughing]",
        ),
        # an opening quote belongs to the sentence after it
        (
            'He left for work this morning. "See you tonight," he said.',
            'He left for work this morning. |"See you tonight," he said.',
        ),
        (
            '<happy>He left for work this morning.</happy>"See you tonight," he said.',
            '<happy>He left for work this morning.</happy>|"See you tonight," he said.',
        ),
        (
            '<happy>"I will see you tonight!"</happy>He left for work this morning. "<sad>But I am sad.</sad>"',
            '<happy>"I will see you tonight!"</happy>|He left for work this morning. |"<sad>But I am sad.</sad>"',
        ),
        (
            '"I will see you tonight," he said. "Do not be late!" Then he left for work.',
            '"I will see you tonight," he said. |"Do not be late!" Then he left for work.',
        ),
        # closing punctuation belongs to the sentence before it, also after a tag
        (
            '"<happy>I will see you tonight!</happy>" he said. (<sad>But not for long.</sad>) Bye.',
            '"<happy>I will see you tonight!</happy>" |he said. (<sad>But not for long.</sad>) |Bye.',
        ),
        (
            "(最新版をご覧になってはいかがでしょうか。)",
            "(最新版をご覧になってはいかがでしょうか。)",
        ),
        (
            "“最新版をご覧になってはいかがでしょうか。”",
            "“最新版をご覧になってはいかがでしょうか。”",
        ),
        (
            "本当に明日の朝までに終わるんでしょうか？！",
            "本当に明日の朝までに終わるんでしょうか？！",
        ),
        (
            "明日はみんなで海に行けるから楽しみですね！♪",
            "明日はみんなで海に行けるから楽しみですね！♪",
        ),
        # and counts towards the length of its sentence
        (
            "今から『吾輩は猫である』を読み上げます。聞いてください。",
            "今から『吾輩は猫である』を読み上げます。|聞いてください。",
        ),
        # a symbol stays inside its span, and otherwise goes with the next word
        (
            "<happy>明日みんなで海に行けるなんて、楽しみだね！♪</happy><sad>でも、天気が心配だ。</sad>",
            "<happy>明日みんなで海に行けるなんて、楽しみだね！♪</happy>|<sad>でも、天気が心配だ。</sad>",
        ),
        (
            "<happy>I will see you tonight!</happy> :D How are you doing today?",
            "<happy>I will see you tonight!</happy> |:D How are you doing today?",
        ),
        # other sentence ends before a tag
        (
            "<sad>I thought you were going to stay…</sad><happy>Oh, you are still here!</happy>",
            "<sad>I thought you were going to stay…</sad>|<happy>Oh, you are still here!</happy>",
        ),
        (
            "<sad>'I will see you tonight.'</sad><happy>But I will be happy!</happy>",
            "<sad>'I will see you tonight.'</sad>|<happy>But I will be happy!</happy>",
        ),
        # tags do not count towards the length of a sentence
        (
            "<happy>はい、もちろん！</happy>明日の朝九時に会おう。待ってるよ。じゃあね。",
            "<happy>はい、もちろん！</happy>明日の朝九時に会おう。待ってるよ。|じゃあね。",
        ),
        # text with nothing to speak is not sent alone
        (
            "明日もまた、よろしくお願いいたしますね！(^^)",
            "明日もまた、よろしくお願いいたしますね！",
        ),
        (
            "明日もまた、よろしくお願いいたしますね！<sad>",
            "明日もまた、よろしくお願いいたしますね！",
        ),
        (
            "明日もまた、よろしくお願いいたしますね！<3 wins>",
            r"明日もまた、よろしくお願いいたしますね！|\<3 wins>",
        ),
        ("……", "……"),
        # a quote after a space opens, whatever came before it
        (
            '"The 27" monitor is great!" <happy>"I will buy it now!"</happy><sad>But I cannot.</sad>',
            '"The 27" monitor is great!" |<happy>"I will buy it now!"</happy>|<sad>But I cannot.</sad>',
        ),
        # an unfinished tag at the end is part of the last sentence
        ("Use x <limit in the first check", r"Use x \<limit in the first check"),
        ("That is all for today. <3", r"That is all for today. \<3"),
        ("Use x <limit [laughing]", r"Use x \<limit [laughing]"),
        ("<happy>See you at [home!</happy>", r"<happy>See you at \[home!</happy>"),
    ],
)
@pytest.mark.parametrize("chunked", [False, True])
async def test_stream_keeps_markup_with_its_sentence(
    text: str, expected: str, chunked: bool
) -> None:
    fake = FakeAniwaffle()
    async with serve(fake) as tts:
        await _speak(tts, *(list(text) if chunked else [text]))
    assert "".join(fake.texts()) == expected + "|"


@pytest.mark.parametrize("chunked", [False, True])
async def test_stream_tags_do_not_change_where_the_tokenizer_divides(chunked: bool) -> None:
    text = (
        '«I will see you tonight?!» "<sad>The whole trip costs about fifty dollars!</sad>" '
        '(<happy>It is such a lovely day.</happy>) <sad>"He left for work this morning."</sad> Bye.'
    )
    plain = re.sub(r"</?\w+>", "", text)
    sentences = EACH_SENTENCE.stream()
    for chunk in list(plain) if chunked else [plain]:
        sentences.push_text(chunk)
    sentences.end_input()
    expected = ["".join(sentence.token.split()) async for sentence in sentences]

    fake = FakeAniwaffle()
    async with serve(fake, tokenizer=EACH_SENTENCE) as tts:
        await _speak(tts, *(list(text) if chunked else [text]))
    parts = re.sub(r"</?\w+>", "", "".join(fake.texts())).split("|")[:-1]
    assert ["".join(part.split()) for part in parts] == expected
    assert len(parts) > 2


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("だめ。[laughing]うん、いいよ。", "だめ。|[laughing]うん、いいよ。"),
        (
            "<happy>はい。</happy><sad>だめ。</sad>明日また話そうね。",
            "<happy>はい。</happy>|<sad>だめ。</sad>|明日また話そうね。",
        ),
        # closing punctuation stays with the text before it, also around the end of a span
        (
            "<happy>「やった！」</happy>次は君の番だよ。",
            "<happy>「やった！」</happy>|次は君の番だよ。",
        ),
        ("「やった！」って言った。次は君の番だよ。", "「やった！」|って言った。|次は君の番だよ。"),
        (
            "「はい。」「いいえ。」「そうですか。」わかりました。",
            "「はい。」|「いいえ。」|「そうですか。」|わかりました。",
        ),
        ("『「はい。」』え？！本当に？", "『「はい。」』|え？！|本当に？"),
        ("「<happy>やった！</happy>」次は君だよ。", "「<happy>やった！</happy>」|次は君だよ。"),
        # and an opening one with the text after it, also before a span
        (
            "「三時に会議があるそうです。」“<sad>もう行かないといけません。</sad>”またね。",
            "「三時に会議があるそうです。」|“<sad>もう行かないといけません。</sad>”|またね。",
        ),
        # a straight quote closes or opens
        (
            '"はい。"と答えた。"<sad>だめ。</sad>""どうして？"わからない。',
            '"はい。"|と答えた。|"<sad>だめ。</sad>"|"どうして？"|わからない。',
        ),
        (
            '27"のモニターです。"大きいね。"と言った。',
            '27"のモニターです。|"大きいね。"|と言った。',
        ),
        (
            '彼は"はいと言った。 "そうですね。"と答えた。',
            '彼は"はいと言った。 |"そうですね。"|と答えた。',
        ),
        (
            "'はい。''<sad>だめ。</sad>'\nわからないんです。",
            "'はい。'|'<sad>だめ。</sad>'\n|わからないんです。",
        ),
        (
            '"面白い！ [laughing]"と言った。"次は君だ。"と続けた。',
            '"面白い！ |[laughing]"と言った。|"次は君だ。"|と続けた。',
        ),
        ("やった！♪\n次は君だよ。", "やった！♪\n|次は君だよ。"),
        ("楽しみですね！:D 次は君の番だよ。", "楽しみですね！|:D 次は君の番だよ。"),
        # an opening bracket starts the next sentence, and 「？！」 has nothing to speak
        (
            "彼は言った。「……そうですね。」「？！」$5でした。……とても安いです。",
            "彼は言った。|「……そうですね。」|「？！」$5でした。|……とても安いです。",
        ),
    ],
)
async def test_stream_divides_short_japanese_sentences(text: str, expected: str) -> None:
    fake = FakeAniwaffle()
    async with serve(fake, tokenizer=EACH_SENTENCE) as tts:
        await _speak(tts, *text)
    assert "".join(fake.texts()) == expected + "|"


@pytest.mark.parametrize("chunked", [False, True])
async def test_voice_example_keeps_code_but_drops_html(chunked: bool) -> None:
    plugin = Path(__file__).resolve().parents[1] / "livekit-plugins" / "livekit-plugins-aniwaffle"
    example = runpy.run_path(str(plugin / "examples" / "voice_agent.py"))

    async def tokens() -> AsyncIterator[str]:
        text = "Use `<details open>` for <details open>instructions</details>. See `items[0]`."
        for token in list(text) if chunked else [text]:
            yield token

    speech = example["pronounce_inline_code"](tokens())
    chunks = [chunk async for chunk in filter_emoji(filter_markdown(speech))]
    fake = FakeAniwaffle()
    async with serve(fake) as tts:
        await _speak(tts, *chunks)
    actual = "".join(e["text"] for e in fake.events if e["event"] == "text")
    assert actual == (
        "Use open angle bracket details open close angle bracket for instructions. "
        "See items open square bracket 0 close square bracket."
    )
