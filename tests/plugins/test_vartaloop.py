"""Vartaloop TTS: the utterances it sends and the events it reads, against a local peer."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import APIConnectOptions, APIStatusError, http
from livekit.plugins.vartaloop import TTS

PCM = b"\x01\x02" * 2400  # 100 ms at 24 kHz
NO_RETRY = APIConnectOptions(max_retry=0)

# what the peer sends for one utterance; a dict is merged with the utterance's request_id
Reply = bytes | dict[str, object]
SPOKEN: list[Reply] = [{"type": "start"}, {"type": "chunk", "chunk": 0}, PCM, {"type": "end"}]


@dataclass
class Vartaloop:
    """The local Vartaloop: how it answers an utterance, and what it received."""

    base_url: str = ""
    connections: int = 0
    utterances: list[dict[str, object]] = field(default_factory=list)
    posts: list[dict[str, object]] = field(default_factory=list)
    answer: Callable[[dict[str, object]], list[Reply]] = lambda _: SPOKEN
    status: int = 200


@pytest.fixture
async def vartaloop() -> AsyncIterator[Vartaloop]:
    peer = Vartaloop()

    async def websocket(request: web.Request) -> web.WebSocketResponse:
        peer.connections += 1
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        async for message in socket:
            utterance = json.loads(message.data)
            peer.utterances.append(utterance)
            for reply in peer.answer(utterance):
                if isinstance(reply, bytes):
                    await socket.send_bytes(reply)
                else:
                    await socket.send_json({"request_id": utterance["request_id"], **reply})
        return socket

    async def synthesize(request: web.Request) -> web.StreamResponse:
        peer.posts.append(await request.json())
        if peer.status != 200:
            return web.json_response(
                {"error": "every worker is busy"},
                status=peer.status,
                headers={"x-request-id": "req-1", "retry-after": "2"},
            )
        response = web.StreamResponse(headers={"x-request-id": "req-1"})
        await response.prepare(request)
        await response.write(PCM)
        await response.write(PCM)
        return response

    app = web.Application()
    app.router.add_get("/v1/tts/stream", websocket)
    app.router.add_post("/v1/tts", synthesize)
    async with TestServer(app) as server, http.open():
        peer.base_url = str(server.make_url("")).rstrip("/")
        yield peer


async def _speak(tts: TTS, *texts: str, options: APIConnectOptions = NO_RETRY) -> int:
    """Streams ``texts`` as one segment; the bytes of audio it plays."""
    async with tts.stream(conn_options=options) as stream:
        for text in texts:
            stream.push_text(text)
        stream.end_input()
        return sum([len(audio.frame.data.tobytes()) async for audio in stream])


async def test_each_sentence_is_an_utterance_of_its_own_carrying_only_what_was_set(
    vartaloop: Vartaloop,
) -> None:
    """A stream sends its sentences in order on one socket, each with what differs from the
    server's defaults, and plays the audio of each."""
    tts = TTS(api_key="key", base_url=vartaloop.base_url, sample_rate=8000, speed=1.2)

    sentences = [
        "नमस्ते, आपका ऑर्डर कल पहुँच जाएगा।",
        "Kya main aur madad karun?",
        "Thank you so much!",
    ]
    played = await _speak(tts, *(f"{sentence} " for sentence in sentences))
    await tts.aclose()

    assert [u["text"] for u in vartaloop.utterances] == sentences
    first = vartaloop.utterances[0]
    assert {k: v for k, v in first.items() if k not in ("text", "request_id")} == {
        "voice": "saanvi",
        "format": "pcm16",
        "digits": "auto",
        "speed": 1.2,
        "sample_rate": 8000,
    }
    assert len({u["request_id"] for u in vartaloop.utterances}) == 3
    assert played == 3 * len(PCM)
    assert vartaloop.connections == 1


async def test_an_update_between_two_streams_keeps_the_socket(vartaloop: Vartaloop) -> None:
    """Every option travels in the utterance: a change reaches the next one on the same socket."""
    tts = TTS(api_key="key", base_url=vartaloop.base_url)

    await _speak(tts, "Hello there.")
    tts.update_options(voice="sahil", expression="excited", profile="telephony", raw=True)
    await _speak(tts, "Hello again.")
    await tts.aclose()

    before, after = vartaloop.utterances
    assert before["voice"] == "saanvi" and "style" not in before
    assert after["voice"] == "sahil"
    assert after["style"] == "excited"  # the API's name for the expression
    assert after["profile"] == "telephony"
    assert after["raw"] is True
    assert vartaloop.connections == 1


@pytest.mark.parametrize("voice", ["hx6_bela", "hx_bela", "x_becca"])
async def test_an_expressive_voice_is_never_sent_a_style(
    voice: str, vartaloop: Vartaloop, caplog: pytest.LogCaptureFixture
) -> None:
    """An expressive voice refuses ``style``: it is left out, and the user is told."""
    tts = TTS(api_key="key", base_url=vartaloop.base_url, voice=voice, expression="whisper")

    await _speak(tts, "Ek raaz.")
    await tts.aclose()

    assert "style" not in vartaloop.utterances[0]
    assert "it will play neutral" in caplog.text


async def test_text_with_nothing_to_say_is_not_sent(vartaloop: Vartaloop) -> None:
    """The API refuses an utterance of punctuation alone: it is not sent, and the segment plays
    a short silence instead of failing."""
    tts = TTS(api_key="key", base_url=vartaloop.base_url)

    played = await _speak(tts, "... ")
    await tts.aclose()

    assert vartaloop.utterances == []
    assert 0 < played < len(PCM)


async def test_a_refused_utterance_fails_the_stream_without_a_retry(vartaloop: Vartaloop) -> None:
    """A 4xx ``error`` event is final, names the utterance and keeps the server's text out of
    the message."""
    vartaloop.answer = lambda _: [{"type": "error", "status": 400, "error": "unknown voice"}]
    tts = TTS(api_key="key", base_url=vartaloop.base_url)
    options = APIConnectOptions(max_retry=3, retry_interval=0.0)

    with pytest.raises(APIStatusError) as caught:
        await _speak(tts, "Hello there.", options=options)
    await tts.aclose()

    assert caught.value.status_code == 400
    assert caught.value.retryable is False
    assert caught.value.request_id == vartaloop.utterances[0]["request_id"]
    assert caught.value.detail == "unknown voice"
    assert "unknown voice" not in str(caught.value)
    assert len(vartaloop.utterances) == 1


async def test_a_busy_server_is_retried_after_the_wait_it_names(vartaloop: Vartaloop) -> None:
    """A 503 ``error`` event before any audio is retried; the stream then plays."""
    busy: list[Reply] = [{"type": "error", "status": 503, "retry_after": 0, "error": "busy"}]
    vartaloop.answer = lambda _: busy if len(vartaloop.utterances) == 1 else SPOKEN
    tts = TTS(api_key="key", base_url=vartaloop.base_url)
    options = APIConnectOptions(max_retry=1, retry_interval=0.0)

    played = await _speak(tts, "Hello there.", options=options)
    await tts.aclose()

    assert [u["text"] for u in vartaloop.utterances] == ["Hello there.", "Hello there."]
    assert played == len(PCM)


async def test_an_error_after_audio_fails_the_stream(vartaloop: Vartaloop) -> None:
    """An engine error mid-utterance (no status) is a server error, not replayed over the audio
    already played."""
    vartaloop.answer = lambda _: [{"type": "start"}, PCM, {"type": "error", "error": "engine"}]
    tts = TTS(api_key="key", base_url=vartaloop.base_url)
    options = APIConnectOptions(max_retry=3, retry_interval=0.0)

    with pytest.raises(APIStatusError) as caught:
        await _speak(tts, "Hello there.", options=options)
    await tts.aclose()

    assert caught.value.status_code == 500
    assert len(vartaloop.utterances) == 1


async def test_synthesize_posts_the_text_and_forwards_the_body(vartaloop: Vartaloop) -> None:
    tts = TTS(api_key="key", base_url=vartaloop.base_url, sample_rate=16000)

    frames = [audio async for audio in tts.synthesize("Hello there.", conn_options=NO_RETRY)]
    await tts.aclose()

    request_id = vartaloop.posts[0].pop("request_id")
    assert isinstance(request_id, str) and request_id
    assert vartaloop.posts == [
        {
            "text": "Hello there.",
            "voice": "saanvi",
            "format": "pcm16",
            "digits": "auto",
            "sample_rate": 16000,
            "stream": True,
        }
    ]
    # the frames carry the whole body (the last one padded to a frame)
    assert sum(len(f.frame.data.tobytes()) for f in frames) >= 2 * len(PCM)
    assert {f.frame.sample_rate for f in frames} == {16000}
    assert [i for f in frames for i in f.provider_request_ids] == ["req-1"]


async def test_a_refused_synthesis_carries_the_status_and_the_wait(vartaloop: Vartaloop) -> None:
    vartaloop.status = 503
    tts = TTS(api_key="key", base_url=vartaloop.base_url)

    with pytest.raises(APIStatusError) as caught:
        async for _ in tts.synthesize("Hello there.", conn_options=NO_RETRY):
            pass
    await tts.aclose()

    assert caught.value.status_code == 503
    assert caught.value.retryable is True
    assert caught.value.retry_after == 2.0
    assert caught.value.request_id == "req-1"
    assert "every worker is busy" not in str(caught.value)


async def test_a_refused_option_is_named_and_changes_nothing(vartaloop: Vartaloop) -> None:
    """An option the API would refuse on every request is refused up front, and an update that
    is refused leaves the options that were given with it unapplied."""
    for refused in (
        {"speed": 3.0},
        {"temperature": -1.0},
        {"digits": "fr"},
        {"profile": "studio"},
        {"roman_hindi": "on"},
        {"expression": "angry"},
        {"sample_rate": 44100},
    ):
        with pytest.raises(ValueError, match=next(iter(refused))):
            TTS(api_key="key", **refused)
    tts = TTS(api_key="key", base_url=vartaloop.base_url)

    with pytest.raises(ValueError, match="speed"):
        tts.update_options(voice="sahil", speed=3.0)
    await _speak(tts, "Hello there.")
    await tts.aclose()

    assert vartaloop.utterances[0]["voice"] == "saanvi"


def test_the_api_key_comes_from_the_argument_or_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VARTALOOP_API_KEY", raising=False)
    with pytest.raises(ValueError, match="VARTALOOP_API_KEY"):
        TTS()
    monkeypatch.setenv("VARTALOOP_API_KEY", "key")
    assert TTS().provider == "vartaloop"
