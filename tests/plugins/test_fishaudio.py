"""Fish Audio plugin: what the TTS sends."""

from __future__ import annotations

from typing import TYPE_CHECKING, get_args

import msgpack
import pytest
from aiohttp import web

from livekit.agents import APIConnectOptions
from livekit.agents.types import NOT_GIVEN
from livekit.plugins.fishaudio import TTS, TTSModels
from livekit.plugins.fishaudio.tts import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    _build_tts_request,
    _TTSOptions,
)

if TYPE_CHECKING:
    from tests.plugins.conftest import Connection, Frame, Wire, WsPeer


def test_normalize_loudness_with_speed_and_volume() -> None:
    """https://github.com/livekit/agents/pull/6520"""
    opts = _TTSOptions(
        model=DEFAULT_MODEL,
        output_format="wav",
        sample_rate=24000,
        voice_id=NOT_GIVEN,
        language=NOT_GIVEN,
        base_url=DEFAULT_BASE_URL,
        api_key="test-key",
        latency_mode="balanced",
        chunk_length=100,
        speed=1.2,
        volume=-3.0,
        temperature=0.7,
        top_p=0.7,
        mp3_bitrate=64,
        opus_bitrate=64000,
        normalize=True,
        normalize_loudness=True,
        max_new_tokens=NOT_GIVEN,
        min_chunk_length=NOT_GIVEN,
        condition_on_previous_chunks=NOT_GIVEN,
        early_stop_threshold=NOT_GIVEN,
    )

    prosody = _build_tts_request(opts, text="hi")["prosody"]

    assert prosody == {"speed": 1.2, "volume": -3.0, "normalize_loudness": True}


def test_the_models_offered() -> None:
    """https://github.com/livekit/agents/pull/7799
    https://github.com/livekit/agents/pull/8822
    https://github.com/livekit/agents/pull/9709
    """
    assert set(get_args(TTSModels)) == {"s2-pro", "s2.1-pro", "s3-pro", "drama-3"}


@pytest.mark.parametrize("switch", [False, True], ids=["constructor", "update_options"])
async def test_the_deprecated_s1_warns_once_and_is_sent_as_is(
    ws_peer: WsPeer, caplog: pytest.LogCaptureFixture, switch: bool
) -> None:
    """Fish decides what serves s1, so the name and the loudness setting reach it unchanged.

    https://github.com/livekit/agents/pull/9709
    """
    pcm = b"\x03\x00" * 2400
    requests: list[tuple[str, Wire]] = []

    async def synthesize(request: web.Request) -> web.Response:
        body = msgpack.unpackb(await request.read())
        requests.append((request.headers["model"], body["prosody"]))
        return web.Response(body=pcm, content_type="audio/pcm")

    def speak(connection: Connection, message: str | bytes) -> list[Frame]:
        packet = msgpack.unpackb(message)
        if packet["event"] == "start":
            requests.append((connection.request.headers["model"], packet["request"]["prosody"]))
        if packet["event"] != "stop":
            return []
        return [
            msgpack.packb({"event": "audio", "audio": pcm}),
            msgpack.packb({"event": "finish", "reason": "stop"}),
        ]

    ws_peer.http = synthesize
    ws_peer.reply = speak

    provider = TTS(
        api_key="key",
        model="s3-pro" if switch else "s1",
        normalize_loudness=False,
        output_format="pcm",
        base_url=ws_peer.url,
    )
    options = APIConnectOptions(max_retry=0)
    try:
        # the constructor's choice repeated is not a second one
        provider.update_options(model="s1")
        async with provider.synthesize("Hello.", conn_options=options) as chunked:
            assert [ev async for ev in chunked]
        provider.update_options(normalize_loudness=True)
        async with provider.stream(conn_options=options) as stream:
            stream.push_text("Hello.")
            stream.end_input()
            assert [ev async for ev in stream]
    finally:
        await provider.aclose()

    assert requests == [
        ("s1", {"normalize_loudness": False}),
        ("s1", {"normalize_loudness": True}),
    ]
    [warning] = [r.getMessage() for r in caplog.records if "s1" in r.getMessage()]
    assert "deprecated" in warning and "s3-pro" in warning


@pytest.mark.parametrize("path", ["/v1/tts", "/v1/tts/live"])
async def test_the_model_and_language_of_each_request(ws_peer: WsPeer, path: str) -> None:
    """Each request names its model in a header, s3-pro unless set, and its language as a BCP-47
    tag; without one, Fish detects it from the text. An update reaches the next request.

    https://github.com/livekit/agents/pull/8822
    https://github.com/livekit/agents/pull/9276
    """
    pcm = b"\x03\x00" * 2400
    requests: list[tuple[str, str]] = []

    def received(request: web.Request, body: Wire) -> None:
        assert request.path == path
        requests.append((request.headers["model"], body.get("language", "(left out)")))

    async def synthesize(request: web.Request) -> web.Response:
        received(request, msgpack.unpackb(await request.read()))
        return web.Response(body=pcm, content_type="audio/pcm")

    def speak(connection: Connection, message: str | bytes) -> list[Frame]:
        packet = msgpack.unpackb(message)
        if packet["event"] == "start":
            received(connection.request, packet["request"])
        if packet["event"] != "stop":
            return []
        return [
            msgpack.packb({"event": "audio", "audio": pcm}),
            msgpack.packb({"event": "finish", "reason": "stop"}),
        ]

    ws_peer.http = synthesize
    ws_peer.reply = speak

    async def say(provider: TTS) -> None:
        options = APIConnectOptions(max_retry=0)
        if path == "/v1/tts":
            async with provider.synthesize("Hello.", conn_options=options) as chunked:
                assert [ev async for ev in chunked]
        else:
            async with provider.stream(conn_options=options) as stream:
                stream.push_text("Hello.")
                stream.end_input()
                assert [ev async for ev in stream]

    provider = TTS(api_key="key", output_format="pcm", base_url=ws_peer.url)
    configured = TTS(
        api_key="key",
        model="s2.1-pro",
        language="pt_br",
        output_format="pcm",
        base_url=ws_peer.url,
    )
    try:
        await say(provider)
        provider.update_options(language="es_mx")
        await say(provider)
        provider.update_options(model="drama-3", language="zh-TW")
        await say(provider)
        await say(configured)
    finally:
        await provider.aclose()
        await configured.aclose()

    assert requests == [
        ("s3-pro", "(left out)"),
        ("s3-pro", "es-MX"),
        ("drama-3", "zh-TW"),
        ("s2.1-pro", "pt-BR"),
    ]
