from __future__ import annotations

import asyncio
import base64
import io
import json
from itertools import permutations
from typing import Any, Literal, cast
from unittest.mock import AsyncMock, Mock

import aiohttp
import av
import pytest
from multidict import CIMultiDict
from yarl import URL

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    tts,
)
from livekit.agents.types import USERDATA_TIMED_TRANSCRIPT
from livekit.agents.voice.transcription.synchronizer import _SpeakingRateData
from livekit.plugins import byteplus
from livekit.plugins.byteplus.tts import _connect_ws

from .test_plugin_byteplus_tts import _encode_mp3, byteplus_test_endpoint as byteplus_test_endpoint

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

_OPTIONS = APIConnectOptions(max_retry=0, timeout=1)
_RETRY = APIConnectOptions(max_retry=1, timeout=1)
_VOICE = "multi_female_tuanzi_v3_uranus_bigtts"
_PCM = b"\x12\x34" * 2400


class _Socket:
    def __init__(self) -> None:
        self.inbound = asyncio.Queue[aiohttp.WSMessage]()
        self.outbound = asyncio.Queue[dict[str, Any]]()
        self.sent: list[str] = []
        self.closed = False
        self.readers = 0
        self.stall_cleanup = False

    async def send_json(self, message: dict[str, Any]) -> None:
        assert not self.closed
        self.sent.append(message["event"])
        self.outbound.put_nowait(message)
        if message["event"] == "interrupt" and self.stall_cleanup:
            await asyncio.Future[None]()

    async def receive(self) -> aiohttp.WSMessage:
        self.readers += 1
        try:
            assert self.readers == 1
            return await self.inbound.get()
        finally:
            self.readers -= 1

    async def close(self) -> None:
        self.closed = True
        if self.stall_cleanup:
            await asyncio.Future[None]()

    async def expect(self, kind: str) -> dict[str, Any]:
        message = await asyncio.wait_for(self.outbound.get(), 2)
        assert message["event"] == kind
        return message

    def event(self, kind: str, **data: Any) -> None:
        raw = json.dumps({"event": kind, **data})
        self.inbound.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, raw, ""))

    def audio(self, data: bytes = _PCM) -> None:
        self.event("audio", audio=base64.b64encode(data).decode("ascii"))

    def final(self, reason: str) -> None:
        self.event("final", reason=f"TTS_STREAM_FINAL_REASON_{reason}", is_final=True)

    def rate_limit(self) -> None:
        self.event(
            "error",
            error={
                "type": "rate_limit_error",
                "code": "concurrent_limit_exceeded",
                "message": "busy",
                "request_id": "provider-request",
            },
        )


class _Session:
    def __init__(self, *sockets: _Socket) -> None:
        self.sockets = list(sockets)
        self.connections: list[tuple[str, dict[str, str]]] = []
        self.connecting = asyncio.Event()
        self.cancelled = False
        self.closed = False
        self.trace_configs: list[aiohttp.TraceConfig] = []

    async def ws_connect(self, url: str, *, headers: dict[str, str], **kwargs: Any) -> _Socket:
        self.connections.append((url, headers))
        self.connecting.set()
        if not self.sockets:
            try:
                await asyncio.Future[None]()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return self.sockets.pop(0)

    async def close(self) -> None:
        self.closed = True


def _provider(
    session: _Session,
    *,
    audio_format: Literal["mp3", "pcm", "ogg_opus"] = "pcm",
    subtitle: bool = False,
) -> byteplus.TTS:
    return byteplus.TTS(
        model="dola-seed-tts-3.0",
        voice=_VOICE,
        api_key="fake",
        audio_format=audio_format,
        sample_rate=48000 if audio_format == "ogg_opus" else 24000,
        enable_subtitle=subtitle,
        request_timeout=3,
        http_session=cast(aiohttp.ClientSession, session),
    )


async def _drain(stream: tts.SynthesizeStream) -> list[tts.SynthesizedAudio]:
    return [audio async for audio in stream]


@pytest.mark.parametrize("sentence", ["The weather is sunny today.", "我们明天去公园。"])
async def test_first_sentence_can_play_while_waiting_for_more_llm_text(sentence: str) -> None:
    ws = _Socket()
    provider = byteplus.TTS(
        api_key="fake",
        http_session=cast(aiohttp.ClientSession, _Session(ws)),
        first_sentence_flush=True,
    )
    async with provider, provider.stream(conn_options=_OPTIONS) as stream:
        stream.push_text(sentence[:-1])
        await ws.expect("init")
        ws.event("ready")
        assert (await ws.expect("text"))["content"] == sentence[:-1]
        await asyncio.sleep(1)
        assert ws.outbound.empty()  # a mid-word pause must not submit partial text
        stream.push_text(sentence[-1])
        assert (await ws.expect("text"))["content"] == sentence[-1]
        await ws.expect("flush")  # this peer only synthesizes after a batch is submitted
        ws.audio()
        ws.final("FLUSHED")
        assert (await anext(stream)).frame.duration > 0
        stream.flush()  # already submitted: no duplicate wire request
        stream.push_text(" Next.")
        assert (await ws.expect("text"))["content"] == " Next."
        await asyncio.sleep(1)
        assert ws.outbound.empty()  # only the first sentence gets this optimization
        stream.end_input()
        await ws.expect("close")
        ws.audio()
        ws.final("CLOSED")
        assert await _drain(stream)


async def test_automatic_flush_preserves_abbreviations_and_explicit_end() -> None:
    ws = _Socket()
    provider = byteplus.TTS(
        api_key="fake",
        http_session=cast(aiohttp.ClientSession, _Session(ws)),
        first_sentence_flush=True,
    )
    async with provider, provider.stream(conn_options=_OPTIONS) as stream:
        stream.push_text("Contact Prof.")
        await ws.expect("init")
        ws.event("ready")
        assert (await ws.expect("text"))["content"] == "Contact Prof."
        await asyncio.sleep(1)
        assert ws.outbound.empty()
        stream.push_text(" Miller today.")
        stream.end_input()
        assert (await ws.expect("text"))["content"] == " Miller today."
        await ws.expect("close")
        ws.audio()
        ws.final("CLOSED")
        assert await _drain(stream)
    assert ws.sent == ["init", "text", "text", "close"]


async def test_incremental_audio_before_end_input_and_late_alignment() -> None:
    ws = _Socket()
    session = _Session(ws)
    provider = _provider(session, subtitle=True)
    async with provider, provider.stream(conn_options=_OPTIONS) as stream:
        stream.push_text("First token")
        init = await ws.expect("init")
        assert init["model_id"] == "dola-seed-tts-3.0"
        assert init["enable_subtitle"] is True
        assert session.connections[0][0].endswith(f"/{_VOICE}/streaming-input")
        assert ws.outbound.empty()
        ws.event("ready", session_id="server-session")
        assert (await ws.expect("text"))["content"] == "First token"
        ws.audio()
        first = await asyncio.wait_for(anext(stream), 1)
        assert bytes(first.frame.data).startswith(_PCM[:100])

        # Neither a pause in token production nor a submitted batch ends the session.
        await asyncio.sleep(10)
        stream.flush()
        await ws.expect("flush")
        ws.final("FLUSHED")
        stream.end_input()
        await ws.expect("close")
        ws.event("alignment", text="last", words=[{"word": "last", "startTime": 0, "endTime": 0.1}])
        ws.final("CLOSED")
        frames = await asyncio.wait_for(_drain(stream), 2)
        marks = [word for ev in frames for word in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]]
        assert [(str(w), w.start_time, w.end_time) for w in marks] == [("last", 0, 0.1)]
        assert frames[-1].is_final
    assert ws.sent == ["init", "text", "flush", "close"]
    assert ws.closed and not session.closed


@pytest.mark.parametrize("alignment_first", [True, False], ids=["before-flushed", "after-flushed"])
async def test_drained_pcm_delivers_alignment_while_input_is_open(alignment_first: bool) -> None:
    ws = _Socket()
    provider = _provider(_Session(ws), subtitle=True)
    async with provider, provider.stream(conn_options=_OPTIONS) as stream:
        stream.push_text("Hello.")
        stream.flush()
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        await ws.expect("flush")
        ws.audio(_PCM)
        if not alignment_first:
            ws.final("FLUSHED")

        first_batch_samples = 0
        while first_batch_samples < len(_PCM) // 2:
            first_batch = await asyncio.wait_for(anext(stream), 1)
            first_batch_samples += first_batch.frame.samples_per_channel
        ws.event(
            "alignment",
            text="Hello.",
            words=[{"word": "Hello.", "startTime": 0, "endTime": 0.1}],
        )
        if alignment_first:
            ws.final("FLUSHED")

        caption = await asyncio.wait_for(anext(stream), 1)
        assert caption.frame.samples_per_channel == 0
        assert caption.frame.duration == 0
        marks = caption.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        assert [(str(word), word.start_time, word.end_time) for word in marks] == [
            ("Hello.", 0, 0.1)
        ]
        assert first_batch_samples == len(_PCM) // 2

        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        remaining = await _drain(stream)
        assert not any(ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT] for ev in remaining)


async def test_alignment_queued_with_audio_and_flushed_does_not_wait_for_closed() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("Hello.")
        stream.flush()
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        await ws.expect("flush")
        ws.audio()
        ws.final("FLUSHED")
        ws.event(
            "alignment", text="Hello.", words=[{"word": "Hello.", "startTime": 0, "endTime": 0.1}]
        )
        samples = 0
        while True:
            frame = (await asyncio.wait_for(anext(stream), 1)).frame
            samples += frame.samples_per_channel
            if marks := frame.userdata[USERDATA_TIMED_TRANSCRIPT]:
                assert list(marks) == ["Hello."]
                break
        assert samples == len(_PCM) // 2


async def test_mixed_word_packet_releases_covered_prefix_while_pcm_is_idle() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("One two.")
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        ws.audio()
        samples = 0
        while samples < 2400:
            samples += (await asyncio.wait_for(anext(stream), 1)).frame.samples_per_channel
        ws.event(
            "alignment",
            text="One two.",
            words=[
                {"word": "One", "startTime": 0, "endTime": 0.1},
                {"word": "two.", "startTime": 0.1, "endTime": 0.2},
            ],
        )
        prefix = (await asyncio.wait_for(anext(stream), 1)).frame
        assert prefix.samples_per_channel == 0
        assert list(prefix.userdata[USERDATA_TIMED_TRANSCRIPT]) == ["One"]
        ws.audio()
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        frames = await _drain(stream)
        marks = [w for ev in frames for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]]
        assert [(str(w), w.start_time, w.end_time) for w in marks] == [(" two.", 0.1, 0.2)]


@pytest.mark.parametrize("missing", [0, 1, 2])
@pytest.mark.parametrize("late", [False, True], ids=["missing", "late"])
async def test_played_batch_without_alignment_keeps_its_place_in_transcript(
    missing: int, late: bool
) -> None:
    texts = ["First. ", "Next. ", "Last."]
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        for text in texts:
            stream.push_text(text)
            stream.flush()
        await ws.expect("init")
        ws.event("ready")
        for kind in ("text", "flush") * 3:
            await ws.expect(kind)

        def alignment(i: int) -> None:
            word = texts[i].strip()
            ws.event(
                "alignment",
                text=word,
                words=[{"word": word, "startTime": i / 10, "endTime": (10 * i + 9) / 100}],
            )

        for i in range(3):
            ws.audio()
            ws.final("FLUSHED")
            if i != missing:
                alignment(i)
        marks = []
        if late:
            alignment(missing)
            # All three real captions are now known. The producer may keep input
            # open indefinitely; completing the gap must not require CLOSED.
            while len(marks) < 3:
                event = await asyncio.wait_for(anext(stream), 1)
                marks.extend(event.frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        frames = await _drain(stream)
        marks.extend(w for ev in frames for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        assert [(str(w), w.start_time, w.end_time) for w in marks] == [
            (text, i / 10, (i + 1) / 10 if not late and i == missing else (10 * i + 9) / 100)
            for i, text in enumerate(texts)
        ]


async def test_late_alignment_without_word_timings_uses_only_its_spoken_batch() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("Click.")
        stream.flush()
        stream.push_text(" 继续。")
        stream.flush()
        await ws.expect("init")
        ws.event("ready")
        for kind in ("text", "flush", "text", "flush"):
            await ws.expect(kind)

        ws.audio()
        ws.final("FLUSHED")
        ws.event(
            "alignment", text="Click.", words=[{"word": "Click.", "startTime": 0, "endTime": 0.1}]
        )
        ws.audio()
        ws.final("FLUSHED")
        ws.event("alignment", text="继续。", words=[])
        marks = []
        while len(marks) < 2:
            frame = (await asyncio.wait_for(anext(stream), 1)).frame
            marks.extend(frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        assert "".join(marks) == "Click. 继续。"
        assert [(w.start_time, w.end_time) for w in marks] == [(0, 0.1), (0.1, 0.2)]


@pytest.mark.parametrize("words_only", [True, False])
@pytest.mark.parametrize("last_first", [True, False])
async def test_alignment_covering_two_batches_does_not_hold_the_following_caption(
    words_only: bool, last_first: bool
) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        for text in ("One. ", "Two. ", "Three."):
            stream.push_text(text)
            stream.flush()
        await ws.expect("init")
        ws.event("ready")
        for kind in ("text", "flush") * 3:
            await ws.expect(kind)
        for _ in range(3):
            ws.audio()
            ws.final("FLUSHED")

        def combined() -> None:
            ws.event(
                "alignment",
                **({} if words_only else {"text": "One. Two."}),
                words=[
                    {"word": "One.", "startTime": 0.0, "endTime": 0.1},
                    {"word": "Two.", "startTime": 0.1, "endTime": 0.2},
                ],
            )

        if not last_first:
            combined()
        ws.event(
            "alignment", text="Three.", words=[{"word": "Three.", "startTime": 0.2, "endTime": 0.3}]
        )
        if last_first:
            combined()
        marks = []
        while len(marks) < 3:
            event = await asyncio.wait_for(anext(stream), 1)
            marks.extend(event.frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        marks.extend(
            w for ev in await _drain(stream) for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        )
        assert "".join(marks) == "One. Two. Three."


async def test_partial_batch_cannot_be_overtaken_by_next_batch_caption() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("One two. ")
        stream.flush()
        stream.push_text("Three.")
        stream.flush()
        await ws.expect("init")
        ws.event("ready")
        for kind in ("text", "flush") * 2:
            await ws.expect(kind)
        for _ in range(2):
            ws.audio()
            ws.final("FLUSHED")
        for text, start, end in [("One", 0, 0.04), ("Three.", 0.1, 0.2), ("two.", 0.04, 0.1)]:
            ws.event(
                "alignment", text=text, words=[{"word": text, "startTime": start, "endTime": end}]
            )
        marks = []
        while len(marks) < 3:
            event = await asyncio.wait_for(anext(stream), 1)
            marks.extend(event.frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        assert "".join(marks) == "One two. Three."
        assert [w.start_time for w in marks] == [0, 0.04, 0.1]


async def test_closed_can_confirm_one_outstanding_spoken_batch() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        for text in ("First. ", "Last."):
            stream.push_text(text)
            stream.flush()
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        for kind in ("text", "flush", "text", "flush", "close"):
            await ws.expect(kind)
        ws.audio()
        ws.final("FLUSHED")
        ws.event(
            "alignment", text="First.", words=[{"word": "First.", "startTime": 0, "endTime": 0.1}]
        )
        ws.audio()
        ws.final("CLOSED")
        marks = [
            w for ev in await _drain(stream) for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        ]
        assert [(str(w), w.start_time, w.end_time) for w in marks] == [
            ("First. ", 0, 0.1),
            ("Last.", 0.1, 0.2),
        ]


def _caption(text: str, start: float, end: float) -> dict[str, Any]:
    return {"text": text, "words": [{"word": text.strip(), "startTime": start, "endTime": end}]}


async def _acknowledge_pcm_batches(
    ws: _Socket, stream: tts.SynthesizeStream, batches: tuple[str, ...], *, pcm: bytes = _PCM
) -> None:
    for batch in batches:
        stream.push_text(batch)
        stream.flush()
    await ws.expect("init")
    ws.event("ready")
    for batch in batches:
        assert (await ws.expect("text"))["content"] == batch
        await ws.expect("flush")
    for _ in batches:
        ws.audio(pcm)
        ws.final("FLUSHED")


@pytest.mark.parametrize("order", list(permutations(range(3))))
@pytest.mark.parametrize("boundary_first", [True, False])
async def test_repeated_caption_occurrences_use_audio_order_within_a_batch(
    order: tuple[int, ...], boundary_first: bool
) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        source = "Go. Wait. Go.\nGo."
        stream.push_text(source)
        stream.flush()
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        await ws.expect("flush")
        ws.audio(_PCM * 4)
        if boundary_first:
            ws.final("FLUSHED")
        events = [_caption("Go.", start, start + 0.05) for start in (0.01, 0.21, 0.31)]
        ws.event("alignment", **_caption("Wait.", 0.11, 0.16))
        for index in order:
            ws.event("alignment", **events[index])
        if not boundary_first:
            ws.final("FLUSHED")
        marks = []
        while len(marks) < 4:  # all occurrences known: don't wait for CLOSED
            frame = (await asyncio.wait_for(anext(stream), 1)).frame
            marks.extend(frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        marks.extend(
            w for ev in await _drain(stream) for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        )
    assert "".join(marks) == source
    assert [w.start_time for w in marks] == [0.01, 0.11, 0.21, 0.31]
    assert [w.end_time for w in marks] == pytest.approx([0.06, 0.16, 0.26, 0.36])


@pytest.mark.parametrize("split_first", [False, True])
async def test_repeated_phrases_with_different_packet_sizes_resolve_before_close(
    split_first: bool,
) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        await _acknowledge_pcm_batches(ws, stream, ("Take care. Take care.",), pcm=_PCM * 2)
        split_at, whole_at = (0.01, 0.11) if split_first else (0.11, 0.01)
        events = [
            _caption("Take", split_at, split_at + 0.02),
            _caption("care.", split_at + 0.04, split_at + 0.06),
            _caption("Take care.", whole_at, whole_at + 0.08),
        ]
        for e in sorted(events, key=lambda e: e["words"][0]["startTime"], reverse=True):
            ws.event("alignment", **e)
        marks = []
        while len(marks) < 3:
            frame = (await asyncio.wait_for(anext(stream), 1)).frame
            marks.extend(frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        marks.extend(
            w for ev in await _drain(stream) for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        )
    assert "".join(marks) == "Take care. Take care."
    assert [w.start_time for w in marks] == sorted([split_at, split_at + 0.04, whole_at])


async def test_later_batch_cannot_resolve_duplicates_in_the_current_batch() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        await _acknowledge_pcm_batches(ws, stream, ("Go. Go. ", "Go."), pcm=_PCM * 2)
        for start in (0.22, 0.12, 0.02):
            ws.event("alignment", **_caption("Go.", start, start + 0.04))
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        marks = [
            w for ev in await _drain(stream) for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        ]
    assert "".join(marks) == "Go. Go. Go."
    assert [w.start_time for w in marks] == [0.02, 0.12, 0.22]


async def test_distinct_word_boundaries_do_not_delay_an_unambiguous_caption() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        await _acknowledge_pcm_batches(ws, stream, ("any one or anyone.",))
        ws.event("alignment", **_caption("any one", 0.01, 0.03))
        marks = []
        while not marks:
            frame = (await asyncio.wait_for(anext(stream), 1)).frame
            marks.extend(frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        assert [(str(w), w.start_time, w.end_time) for w in marks] == [("any one ", 0.01, 0.03)]
        ws.event("alignment", **_caption("or anyone.", 0.04, 0.09))
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        marks.extend(
            w for ev in await _drain(stream) for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        )
    assert "".join(marks) == "any one or anyone."


@pytest.mark.parametrize(
    ("separator", "supplied"),
    [
        (" ", ""),
        ("\n", ""),
        (" \n", ""),
        ("", ""),
        (" ", " "),
        (" \n", " "),
        (" \n", " \n"),
    ],
)
@pytest.mark.parametrize("word_end", [0.08, 0.1])
async def test_normalized_batch_restores_source_separator_despite_trailing_silence(
    separator: str, supplied: str, word_end: float
) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        await _acknowledge_pcm_batches(ws, stream, ("2." + separator, "Done."))
        ws.event("alignment", **_caption("Two." + supplied, 0, word_end))
        ws.event("alignment", **_caption("Done.", 0.1, 0.18))
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        marks = [
            w for ev in await _drain(stream) for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        ]
    assert "".join(marks) == "Two." + separator + "Done."
    assert [(w.start_time, w.end_time) for w in marks if w.strip()] == [(0, word_end), (0.1, 0.18)]


@pytest.mark.parametrize("first", ["2. ", "Two. "])
@pytest.mark.parametrize("reverse", [False, True])
async def test_pcm_timestamps_disambiguate_repeated_normalized_text(
    first: str, reverse: bool
) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        await _acknowledge_pcm_batches(ws, stream, (first, "Two."))
        events = [_caption("Two.", 0, 0.1), _caption("Two.", 0.1, 0.2)]
        for event in reversed(events) if reverse else events:
            ws.event("alignment", **event)
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        frames = await _drain(stream)
    marks = [w for ev in frames for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]]
    # LiveKit can append 10 ms of silence solely to carry its terminal marker.
    assert b"".join(bytes(ev.frame.data) for ev in frames).rstrip(b"\0") == _PCM * 2
    assert [(str(w).strip(), w.start_time, w.end_time) for w in marks] == [
        ("Two.", 0, 0.1),
        ("Two.", 0.1, 0.2),
    ]
    assert "".join(marks) == "Two. Two."


@pytest.mark.parametrize("first", ["One. ", "1. "], ids=["literal", "normalized"])
async def test_pcm_rounding_does_not_move_captions_to_the_previous_batch(first: str) -> None:
    ws = _Socket()
    # Captured boundary: provider rounds the end of this batch down in alignment.
    pcm = _PCM * 16 + _PCM[:14]
    boundary = 1.6002916
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        await _acknowledge_pcm_batches(ws, stream, (first, "Take care."), pcm=pcm)
        first_end = boundary if first == "1. " else 1.2
        ws.event(
            "alignment",
            text="Take care.",
            words=[
                {"word": "Take", "startTime": boundary, "endTime": 1.88},
                {"word": "care.", "startTime": 1.88, "endTime": 2.12},
            ],
        )
        ws.event("alignment", **_caption("One.", 0, first_end))
        marks = []
        # All audio has been delivered. Neither caption should need CLOSED.
        while len(marks) < 3:
            frame = (await asyncio.wait_for(anext(stream), 1)).frame
            marks.extend(frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        marks.extend(
            w for ev in await _drain(stream) for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        )
    assert [(str(w), w.start_time, w.end_time) for w in marks] == [
        ("One. ", 0, first_end),
        ("Take", boundary, 1.88),
        (" care.", 1.88, 2.12),
    ]


@pytest.mark.parametrize("late_first", [False, True])
async def test_ambiguous_untimed_prefix_waits_for_batch_evidence(late_first: bool) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        await _acknowledge_pcm_batches(ws, stream, ("Take care. ", "Take action."))
        first = _caption("Take care.", 0, 0.1)
        second = [{"text": "Take", "words": []}, _caption("action.", 0.15, 0.2)]
        for event in [*second, first] if late_first else [first, *second]:
            ws.event("alignment", **event)
        marks = []
        while len(marks) < 3:
            ev = await asyncio.wait_for(anext(stream), 1)
            marks.extend(ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        marks.extend(
            w for ev in await _drain(stream) for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        )
    assert [(str(w), w.start_time, w.end_time) for w in marks] == [
        ("Take care. ", 0, 0.1),
        ("Take ", 0.1, 0.15),
        ("action.", 0.15, 0.2),
    ]


async def test_missing_alignment_fallback_only_covers_the_unmatched_source_suffix() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        await _acknowledge_pcm_batches(ws, stream, ("One. ", "Two. ", "Three four."))
        ws.event(
            "alignment",
            text="Two. Three",
            words=[
                {"word": "Two.", "startTime": 0.1, "endTime": 0.19},
                {"word": "Three", "startTime": 0.2, "endTime": 0.25},
            ],
        )
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        frames = await _drain(stream)
    marks = [w for ev in frames for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]]
    assert b"".join(bytes(ev.frame.data) for ev in frames).rstrip(b"\0") == _PCM * 3
    assert "".join(marks) == "One. Two. Three four."
    assert [(w.start_time, w.end_time) for w in marks] == [
        (0, 0.1),
        (0.1, 0.19),
        (0.2, 0.25),
        (0.25, 0.3),
    ]


async def test_timed_normalized_packet_can_cover_multiple_pcm_batches() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        await _acknowledge_pcm_batches(ws, stream, ("2. ", "3. ", "Done."))
        ws.event(
            "alignment",
            text="Two. Three.",
            words=[
                {"word": "Two.", "startTime": 0, "endTime": 0.1},
                {"word": "Three.", "startTime": 0.1, "endTime": 0.2},
            ],
        )
        ws.event("alignment", **_caption("Done.", 0.2, 0.3))
        marks = []
        while len(marks) < 3:
            ev = await asyncio.wait_for(anext(stream), 1)
            marks.extend(ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        marks.extend(
            w for ev in await _drain(stream) for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        )
    assert [(str(w), w.start_time, w.end_time) for w in marks] == [
        ("Two.", 0, 0.1),
        (" Three. ", 0.1, 0.2),
        ("Done.", 0.2, 0.3),
    ]


@pytest.mark.parametrize(
    ("batches", "events", "expected"),
    [
        (
            ("2. 3.",),
            [{"text": "Two. ", "words": []}, {"text": "Three.", "words": []}],
            [("Two. Three.", 0.0, 0.1)],
        ),
        (
            ("2. ", "3. ", "Done."),
            [
                _caption("Done.", 0.2, 0.3),
                {"text": "Two. ", "words": []},
                {"text": "Three. ", "words": []},
            ],
            [("Two. Three. ", 0, 0.2), ("Done.", 0.2, 0.3)],
        ),
        (("One two.",), [_caption("two.", 0.05, 0.1)], [("One ", 0.0, 0.05), ("two.", 0.05, 0.1)]),
    ],
    ids=["normalized-untimed-segments", "ambiguous-span-before-anchor", "missing-prefix"],
)
async def test_completed_batch_preserves_all_returned_segments(
    batches: tuple[str, ...],
    events: list[dict[str, Any]],
    expected: list[tuple[str, float, float]],
) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        await _acknowledge_pcm_batches(ws, stream, batches)
        for event in events:
            ws.event("alignment", **event)
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        frames = await _drain(stream)
    assert [
        (str(w), w.start_time, w.end_time)
        for ev in frames
        for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
    ] == expected


@pytest.mark.parametrize("batches", [("One. ", "Two."), ("One. Two.",)])
async def test_untimed_caption_uses_both_source_boundaries(batches: tuple[str, ...]) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        for batch in batches:
            stream.push_text(batch)
            stream.flush()
        await ws.expect("init")
        ws.event("ready")
        for _ in batches:
            await ws.expect("text")
            await ws.expect("flush")
        for _ in batches:
            ws.audio(_PCM * (2 // len(batches)))
            ws.final("FLUSHED")
        ws.event("alignment", text="One. Two.", words=[])
        marks = []
        while not marks:
            ev = await asyncio.wait_for(anext(stream), 1)
            marks.extend(ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT])
    assert [(str(w), w.start_time, w.end_time) for w in marks] == [("One. Two.", 0, 0.2)]


@pytest.mark.parametrize("before_flush", [False, True])
@pytest.mark.parametrize("first", ["2. ", "Two. ", "[sighs]"])
async def test_resolved_batch_does_not_delay_the_next_caption(
    first: str, before_flush: bool
) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text(first)
        stream.flush()
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        await ws.expect("flush")
        ws.audio()
        if not before_flush:
            ws.final("FLUSHED")
        if first != "[sighs]":
            ws.event("alignment", **_caption("Two.", 0, 0.1))
        if before_flush:
            ws.final("FLUSHED")
        stream.push_text("Done.")
        stream.flush()
        await ws.expect("text")
        await ws.expect("flush")
        ws.audio()
        ws.final("FLUSHED")
        ws.event("alignment", **_caption("Done.", 0.1, 0.2))

        marks = []
        samples = 0
        while "Done." not in marks:
            ev = await asyncio.wait_for(anext(stream), 1)
            samples += ev.frame.samples_per_channel
            marks.extend(ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        assert samples == 4800
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        marks.extend(
            w for ev in await _drain(stream) for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        )
    assert "".join(marks) == ("Done." if first == "[sighs]" else "Two. Done.")


@pytest.mark.parametrize(("first", "second"), [("2.", " Done."), ("2. \n", "Done.")])
async def test_timed_normalized_caption_arrives_before_submitting_current_text(
    first: str, second: str
) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text(first)
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        ws.audio()
        samples = 0
        while samples < 2400:
            frame = (await asyncio.wait_for(anext(stream), 1)).frame
            samples += frame.samples_per_channel
        ws.event("alignment", **_caption("Two.", 0, 0.1))
        frame = (await asyncio.wait_for(anext(stream), 1)).frame
        assert frame.samples_per_channel == 0
        assert [
            (str(w), w.start_time, w.end_time) for w in frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        ] == [("Two.", 0, 0.1)]
        stream.flush()
        await ws.expect("flush")
        ws.final("FLUSHED")
        stream.push_text(second)
        stream.flush()
        await ws.expect("text")
        await ws.expect("flush")
        ws.audio()
        ws.final("FLUSHED")
        ws.event("alignment", **_caption("Done.", 0.1, 0.2))
        marks = []
        while not "".join(marks).endswith("Done."):
            frame = (await asyncio.wait_for(anext(stream), 1)).frame
            marks.extend(frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        assert "".join(marks) == first[2:] + second
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        assert not any(ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT] for ev in await _drain(stream))


@pytest.mark.parametrize("reverse", [True, False])
async def test_normalized_suffix_does_not_consume_earlier_unresolved_audio(reverse: bool) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        await _acknowledge_pcm_batches(ws, stream, ("First. 2.",))
        events = [_caption("First.", 0, 0.05), _caption("Two.", 0.05, 0.1)]
        for event in reversed(events) if reverse else events:
            ws.event("alignment", **event)
        marks = []
        while len(marks) < 2:
            frame = (await asyncio.wait_for(anext(stream), 1)).frame
            marks.extend(frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        marks.extend(
            w for ev in await _drain(stream) for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        )
    assert [(str(w), w.start_time, w.end_time) for w in marks] == [
        ("First. ", 0, 0.05),
        ("Two.", 0.05, 0.1),
    ]


async def test_partial_word_times_disambiguate_a_segment_without_rendering_them() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        await _acknowledge_pcm_batches(ws, stream, ("Take care. ", "Take care."))
        ws.event(
            "alignment",
            text="Take care.",
            words=[{"word": "care.", "startTime": 0.15, "endTime": 0.2}],
        )
        ws.event(
            "alignment",
            text="Take care.",
            words=[
                {"word": "Take", "startTime": 0, "endTime": 0.04},
                {"word": "care.", "startTime": 0.04, "endTime": 0.1},
            ],
        )
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        frames = await _drain(stream)
    marks = [w for ev in frames for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]]
    assert [(str(w), w.start_time, w.end_time) for w in marks] == [
        ("Take", 0, 0.04),
        (" care. ", 0.04, 0.1),
        ("Take care.", 0.1, 0.2),
    ]


@pytest.mark.parametrize("following", ["timed", "untimed", "closed"])
@pytest.mark.parametrize("suffix", ["", " \n"])
@pytest.mark.parametrize("prefix", ["", "[happy]"])
async def test_late_untimed_caption_waits_for_its_end_boundary(
    following: str, suffix: str, prefix: str
) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        text = "One. Two." + suffix
        stream.push_text(prefix + text)
        stream.flush()
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        await ws.expect("flush")
        ws.audio()
        ws.final("FLUSHED")

        pcm = bytearray()
        while len(pcm) < len(_PCM):
            frame = (await asyncio.wait_for(anext(stream), 1)).frame
            pcm.extend(frame.data)
        assert pcm == _PCM

        next_caption = asyncio.create_task(anext(stream))
        try:
            ws.event("alignment", text="One.", words=[])
            await asyncio.sleep(0.01)
            assert not next_caption.done(), "partial caption consumed the whole audio batch"

            if following == "closed":
                stream.end_input()
                await ws.expect("close")
                ws.final("CLOSED")
                # CLOSED proves the remaining text was not captioned. The
                # confirmed audio range covers both halves of this batch.
                expected_text = text
            else:
                words = (
                    [{"word": "Two.", "startTime": 0.05, "endTime": 0.1}]
                    if following == "timed"
                    else []
                )
                ws.event("alignment", text="Two.", words=words)
                expected_text = text

            frame = (await asyncio.wait_for(next_caption, 1)).frame
            marks = list(frame.userdata[USERDATA_TIMED_TRANSCRIPT])
            if following != "closed":
                assert frame.samples_per_channel == 0
            while "".join(marks) != expected_text:
                frame = (await asyncio.wait_for(anext(stream), 1)).frame
                assert frame.samples_per_channel == 0
                marks.extend(frame.userdata[USERDATA_TIMED_TRANSCRIPT])

            expected = (
                [("One. ", 0, 0.05), ("Two." + suffix, 0.05, 0.1)]
                if following == "timed"
                else [(expected_text, 0, 0.1)]
            )
            assert [(str(w), w.start_time, w.end_time) for w in marks] == expected
            if following == "timed":
                rate = _SpeakingRateData()
                for word in marks:
                    rate.add_by_annotation(
                        text=word, start_time=word.start_time, end_time=word.end_time
                    )
                assert rate.timestamps == sorted(rate.timestamps)
                assert rate.accumulate_to(0.025) == pytest.approx(2.5)

            if following != "closed":
                # All captions are delivered while the session is still open.
                stream.end_input()
                await ws.expect("close")
                ws.final("CLOSED")
            await _drain(stream)
        finally:
            next_caption.cancel()
            await asyncio.gather(next_caption, return_exceptions=True)


async def test_complete_untimed_caption_does_not_wait_for_later_batch() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("One. \n")
        stream.flush()
        stream.push_text("Two.")
        stream.flush()
        await ws.expect("init")
        ws.event("ready")
        for kind in ("text", "flush", "text", "flush"):
            await ws.expect(kind)
        ws.audio()
        ws.final("FLUSHED")
        ws.event("alignment", text="One.", words=[])
        marks = []
        while not marks:
            frame = (await asyncio.wait_for(anext(stream), 1)).frame
            marks.extend(frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        assert [(str(w), w.start_time, w.end_time) for w in marks] == [("One. \n", 0, 0.1)]


@pytest.mark.parametrize("first_end", [0.08, 0.1])
@pytest.mark.parametrize("second_text", ["Two.", "2."])
async def test_next_batch_untimed_subtitles_wait_for_their_audio(
    first_end: float, second_text: str
) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("One.")
        stream.flush()
        stream.push_text(second_text)
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        for kind in ("text", "flush", "text", "close"):
            await ws.expect(kind)
        ws.audio()
        ws.final("FLUSHED")
        ws.event(
            "alignment", text="One.", words=[{"word": "One.", "startTime": 0, "endTime": first_end}]
        )
        marks = []
        while not marks:
            marks.extend((await anext(stream)).frame.userdata[USERDATA_TIMED_TRANSCRIPT])
        ws.event("alignment", text="Two.", words=[])
        next_audio = asyncio.create_task(anext(stream))
        try:
            await asyncio.sleep(0.01)
            assert not next_audio.done(), "next batch subtitles escaped on previous batch audio"
            ws.audio()
            ws.final("CLOSED")
            frames = [await next_audio, *await _drain(stream)]
            marks.extend(
                mark for ev in frames for mark in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
            )
        finally:
            next_audio.cancel()
            await asyncio.gather(next_audio, return_exceptions=True)
        assert "".join(marks) == "One.Two."
        assert [(w.start_time, w.end_time) for w in marks] == [(0, first_end), (0.1, 0.2)]


@pytest.mark.parametrize("prior_samples", [0, 2400], ids=["no-audio", "earlier-audio-drained"])
async def test_alignment_before_its_audio_is_not_exposed_on_a_metadata_carrier(
    prior_samples: int,
) -> None:
    ws = _Socket()
    provider = _provider(_Session(ws), subtitle=True)
    async with provider, provider.stream(conn_options=_OPTIONS) as stream:
        stream.push_text("Not synthesized yet")
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        if prior_samples:
            ws.audio(_PCM[: prior_samples * 2])
            received = 0
            while received < prior_samples:
                received += (await asyncio.wait_for(anext(stream), 1)).frame.samples_per_channel
        start = prior_samples / provider.sample_rate
        next_event = asyncio.create_task(anext(stream))
        ws.event(
            "alignment",
            text="Not synthesized yet",
            words=[{"word": "Not synthesized yet", "startTime": start, "endTime": start + 0.1}],
        )
        await asyncio.sleep(1)
        assert not next_event.done()

        stream.end_input()
        await ws.expect("close")
        ws.audio()
        ws.final("CLOSED")
        first = await asyncio.wait_for(next_event, 1)
        assert first.frame.samples_per_channel > 0
        marks = first.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        assert [str(word) for word in marks] == ["Not synthesized yet"]
        await _drain(stream)


async def test_split_tags_and_unterminated_brackets_preserve_incremental_text() -> None:
    ws = _Socket()
    provider = _provider(_Session(ws))
    async with provider, provider.stream(conn_options=_OPTIONS) as stream:
        stream.push_text("Hello [in")
        await ws.expect("init")
        ws.event("ready")
        assert (await ws.expect("text"))["content"] == "Hello "
        stream.push_text("hales de")
        stream.push_text("eply]world")
        chunks = [(await ws.expect("text"))["content"]]
        assert chunks[0].startswith("[inhales deeply]")
        if chunks[0] != "[inhales deeply]world":
            chunks.append((await ws.expect("text"))["content"])
        assert "".join(chunks) == "[inhales deeply]world"
        ordinary = "[" + "x" * 512
        stream.push_text(ordinary)
        assert (await ws.expect("text"))["content"] == ordinary
        stream.push_text("[hap")
        stream.end_input()
        assert (await ws.expect("text"))["content"] == "[hap"
        await ws.expect("close")
        ws.audio()
        ws.final("CLOSED")
        assert await _drain(stream)
    assert "flush" not in ws.sent


@pytest.mark.parametrize("separator", [" ", "\n\n", ""])
async def test_alignment_batch_boundaries_preserve_original_whitespace(separator: str) -> None:
    # The real Markdown filter appends a newline to each alignment.text, even
    # when the next LLM token starts with a space or there is no separator.
    ws = _Socket()
    async with _provider(_Session(ws), subtitle=True) as provider, provider.stream() as stream:
        stream.push_text("Hello.")
        stream.flush()
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        await ws.expect("flush")
        ws.audio()
        ws.final("FLUSHED")
        ws.event(
            "alignment", text="Hello.\n", words=[{"word": "Hello.", "startTime": 0, "endTime": 0.1}]
        )
        stream.push_text(separator + "Again.")
        stream.end_input()
        assert (await ws.expect("text"))["content"] == separator + "Again."
        await ws.expect("close")
        ws.audio()
        ws.event(
            "alignment",
            text="Again.\n",
            words=[{"word": "Again.", "startTime": 0.1, "endTime": 0.2}],
        )
        ws.final("CLOSED")
        marks = [
            word
            async for event in stream
            for word in event.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
        ]
    assert "".join(marks) == "Hello." + separator + "Again."
    assert [(w.start_time, w.end_time) for w in marks] == [(0, 0.1), (0.1, 0.2)]


@pytest.mark.parametrize("input_open", [True, False])
async def test_retry_before_audio_replays_buffered_text_on_fresh_socket(input_open: bool) -> None:
    first, second = _Socket(), _Socket()
    session = _Session(first, second)
    provider = _provider(session)
    async with provider, provider.stream(conn_options=_RETRY) as stream:
        stream.push_text("one")
        await first.expect("init")
        first.event("ready")
        assert (await first.expect("text"))["content"] == "one"
        first.rate_limit()
        stream.push_text(" two")
        if not input_open:
            stream.end_input()
        await second.expect("init")
        assert first.closed and not first.readers
        second.event("ready")
        assert (await second.expect("text"))["content"] == "one"
        assert (await second.expect("text"))["content"] == " two"
        if input_open:
            stream.push_text(" three")
            assert (await second.expect("text"))["content"] == " three"
            stream.end_input()
        await second.expect("close")
        second.audio()
        second.final("CLOSED")
        assert await _drain(stream)
    assert len(session.connections) == 2
    assert session.connections[0][1]["X-Request-Id"] != session.connections[1][1]["X-Request-Id"]


async def test_sender_pipelines_next_text_and_close_before_flushed() -> None:
    ws = _Socket()
    provider = byteplus.TTS(api_key="fake", http_session=cast(aiohttp.ClientSession, _Session(ws)))
    async with provider, provider.stream(conn_options=_OPTIONS) as stream:
        stream.push_text("one")
        await ws.expect("init")
        ws.event("ready")
        assert (await ws.expect("text"))["content"] == "one"
        stream.push_text(" more")
        assert (await ws.expect("text"))["content"] == " more"
        ws.audio()
        assert (await asyncio.wait_for(anext(stream), 1)).frame.duration > 0
        stream.flush()
        await ws.expect("flush")
        # This peer does not acknowledge batch one until it sees the remaining input.
        stream.push_text("two")
        assert (await ws.expect("text"))["content"] == "two"
        stream.end_input()
        await ws.expect("close")
        ws.audio()
        ws.final("FLUSHED")
        ws.audio()
        ws.final("CLOSED")
        assert await _drain(stream)
    assert ws.sent == ["init", "text", "text", "flush", "text", "close"]


async def test_first_audio_is_delivered_while_queued_tokens_are_still_sending() -> None:
    class FastPeer(_Socket):
        async def send_json(self, message: dict[str, Any]) -> None:
            await super().send_json(message)
            if message["event"] == "text" and message["content"] == "first":
                self.audio()
            elif message["event"] == "close":
                self.final("CLOSED")

    ws = FastPeer()
    async with (
        _provider(_Session(ws)) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("first")
        for _ in range(256):
            stream.push_text(" next")
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        first = await anext(stream)
        assert bytes(first.frame.data).startswith(_PCM[:100])
        assert ws.sent.count("text") < 257, "the entire send backlog ran ahead of the first audio"
        await _drain(stream)
    assert ws.sent.count("text") == 257


@pytest.mark.parametrize("audio_format", ["mp3", "ogg_opus"])
@pytest.mark.parametrize("rate_limit", [True, False])
async def test_compressed_header_only_does_not_prevent_pre_audio_retry(
    audio_format: Literal["mp3", "ogg_opus"], rate_limit: bool
) -> None:
    if audio_format == "mp3":
        complete = _encode_mp3(sample_rate=24000, duration=0.5)
        header = complete[: complete.index(b"\xff")]
        assert header.startswith(b"ID3")
    else:
        header, body = _ogg_batches()
        complete = header + body

    class BatchPeer(_Socket):
        def __init__(self, *, fail: bool) -> None:
            super().__init__()
            self.fail = fail

        async def send_json(self, message: dict[str, Any]) -> None:
            await super().send_json(message)
            if message["event"] == "init":
                self.event("ready")
            elif message["event"] == "close":
                self.audio(header if self.fail else complete)
                if self.fail and rate_limit:
                    self.rate_limit()
                else:
                    self.final("CLOSED")

    first, throttled, last = BatchPeer(fail=True), _Socket(), BatchPeer(fail=False)
    throttled.rate_limit()  # The next handshake fails before even sending text.
    async with (
        _provider(_Session(first, throttled, last), audio_format=audio_format) as provider,
        provider.stream(conn_options=APIConnectOptions(max_retry=2, timeout=1)) as stream,
    ):
        stream.push_text("retry me")
        stream.end_input()
        frames = await _drain(stream)
    assert sum(f.frame.duration for f in frames) == pytest.approx(0.5, abs=0.05)
    assert first.closed and throttled.closed and last.closed
    assert throttled.sent == ["init"]


async def test_queued_audio_followed_immediately_by_error_is_not_replayed() -> None:
    ws = _Socket()
    session = _Session(ws)
    provider = _provider(session)
    async with provider, provider.stream(conn_options=_RETRY) as stream:
        stream.push_text("partial")
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        ws.audio(b"\x12\x34")
        ws.rate_limit()
        with pytest.raises(APIStatusError) as caught:
            await asyncio.wait_for(_drain(stream), 2)
    assert not caught.value.retryable and caught.value.status_code == 429
    assert len(session.connections) == 1


async def test_incomplete_pcm_sample_still_allows_pre_audio_retry() -> None:
    first, second = _Socket(), _Socket()
    session = _Session(first, second)
    async with _provider(session) as provider, provider.stream(conn_options=_RETRY) as stream:
        stream.push_text("retry me")
        stream.end_input()
        for ws in (first, second):
            await ws.expect("init")
            ws.event("ready")
            await ws.expect("text")
            await ws.expect("close")
            if ws is first:
                ws.audio(b"\x01")
                ws.rate_limit()
            else:
                # Odd transport chunks within one batch still form one valid PCM sample.
                ws.audio(b"\x12")
                ws.audio(b"\x34")
                ws.final("CLOSED")
        frames = await _drain(stream)
    assert b"".join(bytes(item.frame.data) for item in frames) == b"\x12\x34"
    assert len(session.connections) == 2


async def test_partial_pcm_samples_cannot_bridge_two_batches() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws)) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("first")
        stream.flush()
        stream.push_text("second")
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        for kind in ("text", "flush", "text", "close"):
            await ws.expect(kind)
        ws.audio(_PCM + b"\x01")
        ws.final("FLUSHED")
        ws.audio(b"\x02")
        ws.final("CLOSED")
        with pytest.raises(APIConnectionError, match="spoken batch without audio"):
            await _drain(stream)


@pytest.mark.parametrize("completed_batch", [False, True])
async def test_no_retry_after_audio_in_partial_or_completed_batch(completed_batch: bool) -> None:
    ws = _Socket()
    session = _Session(ws)
    provider = _provider(session)
    async with provider, provider.stream(conn_options=_RETRY) as stream:
        stream.push_text("first")
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        ws.audio()
        assert (await asyncio.wait_for(anext(stream), 1)).frame.duration > 0
        if completed_batch:
            stream.flush()
            await ws.expect("flush")
            ws.final("FLUSHED")
            stream.push_text("second")
            assert (await ws.expect("text"))["content"] == "second"
        ws.rate_limit()
        with pytest.raises(APIStatusError) as caught:
            await asyncio.wait_for(_drain(stream), 3)
        assert caught.value.status_code == 429
        assert not caught.value.retryable
    assert len(session.connections) == 1
    assert ws.closed and not ws.readers


@pytest.mark.parametrize("timeout", [False, True])
async def test_acquisition_is_cancellable_and_timed(timeout: bool) -> None:
    session = _Session()
    provider = _provider(session)
    async with provider, provider.stream(conn_options=_OPTIONS) as stream:
        stream.push_text("waiting")
        await asyncio.wait_for(session.connecting.wait(), 1)
        if timeout:
            with pytest.raises(APITimeoutError):
                await asyncio.wait_for(_drain(stream), 2)
    assert session.cancelled and not session.closed


async def test_interruption_bounds_cleanup_and_never_reuses_socket() -> None:
    first, second = _Socket(), _Socket()
    first.stall_cleanup = True
    session = _Session(first, second)
    async with _provider(session) as provider:
        async with provider.stream(conn_options=_OPTIONS) as stream:
            stream.push_text("interrupted")
            await first.expect("init")
            first.event("ready")
            await first.expect("text")
            await asyncio.wait_for(stream.aclose(), 5)
        assert first.sent == ["init", "text", "interrupt"]
        assert first.closed and not first.readers
        async with provider.stream(conn_options=_OPTIONS) as stream:
            stream.push_text("next")
            stream.end_input()
            await second.expect("init")
            second.event("ready")
            assert (await second.expect("text"))["content"] == "next"
            await second.expect("close")
            second.audio()
            second.final("CLOSED")
            assert await _drain(stream)
    assert not session.closed


@pytest.mark.parametrize("protocol_final", [False, True])
async def test_early_peer_close_does_not_wait_for_more_input(protocol_final: bool) -> None:
    ws = _Socket()
    provider = _provider(_Session(ws))
    async with provider, provider.stream(conn_options=_OPTIONS) as stream:
        stream.push_text("waiting")
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        if protocol_final:
            ws.final("CLOSED")
        else:
            ws.inbound.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, 1000, ""))
        with pytest.raises(APIConnectionError):
            await asyncio.wait_for(_drain(stream), 2)
    assert ws.closed and not ws.readers


async def test_silent_peer_after_explicit_flush_times_out_while_input_stays_open() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws)) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("First batch")
        stream.flush()
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        await ws.expect("flush")
        with pytest.raises(APITimeoutError):
            await asyncio.wait_for(anext(stream), 5)
        assert ws.closed


async def test_response_deadline_tracks_progress_then_disarms_for_idle_producer() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws)) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("First batch")
        stream.flush()
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        await ws.expect("flush")
        for _ in range(2):  # Total time exceeds the three-second progress timeout.
            await asyncio.sleep(2)
            ws.audio()
        ws.final("FLUSHED")
        await asyncio.sleep(5)
        stream.push_text("Second batch")
        await ws.expect("text")
        stream.end_input()
        await ws.expect("close")
        ws.audio()
        ws.final("CLOSED")
        assert await _drain(stream)


async def test_missing_closed_after_end_input_times_out() -> None:
    ws = _Socket()
    provider = _provider(_Session(ws))
    async with provider, provider.stream(conn_options=_OPTIONS) as stream:
        stream.push_text("missing final")
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        await ws.expect("close")
        with pytest.raises(APITimeoutError):
            await asyncio.wait_for(_drain(stream), 4)


async def test_handshake_error_before_ready_is_not_synthesized_or_retried() -> None:
    ws = _Socket()
    session = _Session(ws)
    async with _provider(session) as provider, provider.stream(conn_options=_RETRY) as stream:
        stream.push_text("not authorized")
        stream.end_input()
        await ws.expect("init")
        ws.event(
            "error",
            error={"type": "authorization_error", "code": "voice_access_denied", "message": "no"},
        )
        with pytest.raises(APIStatusError) as caught:
            await asyncio.wait_for(_drain(stream), 2)
        assert caught.value.status_code == 403
        assert not caught.value.retryable
    assert ws.sent == ["init"] and len(session.connections) == 1


@pytest.mark.parametrize("rewrite_id", [False, True])
async def test_ws_handshake_rejects_redirect_without_retrying(rewrite_id: bool) -> None:
    response = Mock(spec=aiohttp.ClientResponse, status=302)
    existing_trace = aiohttp.TraceConfig()

    class RedirectedSession(_Session):
        async def ws_connect(self, url: str, *, headers: dict[str, str], **kwargs: Any) -> _Socket:
            self.connections.append((url, headers))
            contexts = []
            mutable_headers = CIMultiDict(headers)
            for trace in self.trace_configs:
                context = trace.trace_config_ctx()
                contexts.append((trace, context))
                await trace.on_request_start.send(
                    self,
                    context,
                    aiohttp.TraceRequestStartParams("GET", URL(url), mutable_headers),
                )
            if rewrite_id:
                mutable_headers["X-Request-Id"] = "caller-id"
            for trace, context in contexts:
                await trace.on_request_redirect.send(
                    self,
                    context,
                    aiohttp.TraceRequestRedirectParams("GET", URL(url), mutable_headers, response),
                )
            pytest.fail("the client did not reject the handshake redirect")

    session = RedirectedSession()
    existing_trace.freeze()
    session.trace_configs.append(existing_trace)
    async with _provider(session) as provider, provider.stream(conn_options=_RETRY) as stream:
        stream.push_text("not synthesized")
        stream.end_input()
        with pytest.raises(APIStatusError, match="redirect") as caught:
            await _drain(stream)
    assert caught.value.status_code == 302 and not caught.value.retryable
    assert len(session.connections) == 1
    assert session.trace_configs[0] is existing_trace
    response.close.assert_called_once()


@pytest.mark.parametrize("finishing_handshake", [False, True])
async def test_handshake_does_not_disrupt_concurrent_session_callbacks(
    monkeypatch: pytest.MonkeyPatch, finishing_handshake: bool
) -> None:
    callbacks: list[str] = []
    entered, resume = asyncio.Event(), asyncio.Event()
    ws_connecting, release_ws = asyncio.Event(), asyncio.Event()

    async def first(_session: Any, _context: Any, params: Any) -> None:
        if params.url.path == "/unrelated":
            callbacks.append("first")
            if not resume.is_set():
                entered.set()
                await resume.wait()

    async def second(_session: Any, _context: Any, params: Any) -> None:
        if params.url.path == "/unrelated":
            callbacks.append("second")

    async def no_transport(_connector: Any, req: Any, **_kwargs: Any) -> None:
        if req.url.path != "/unrelated":
            ws_connecting.set()
            await release_ws.wait()
        raise aiohttp.ClientConnectionError("offline test")

    one, two = aiohttp.TraceConfig(), aiohttp.TraceConfig()
    one.on_request_start.append(first)
    two.on_request_start.append(second)
    monkeypatch.setattr(aiohttp.TCPConnector, "connect", no_transport)
    async with aiohttp.ClientSession(trace_configs=[one, two]) as session:
        provider = byteplus.TTS(api_key="fake", http_session=session)
        if finishing_handshake:
            ws = asyncio.create_task(_connect_ws(session, provider._opts, "ws"))
            await ws_connecting.wait()
        http = asyncio.create_task(session.get("https://unused.invalid/unrelated"))
        await entered.wait()
        if not finishing_handshake:
            ws = asyncio.create_task(_connect_ws(session, provider._opts, "ws"))
            await ws_connecting.wait()
        else:
            release_ws.set()
            await asyncio.gather(ws, return_exceptions=True)
        resume.set()
        await asyncio.gather(http, return_exceptions=True)
        release_ws.set()
        await asyncio.gather(ws, return_exceptions=True)
    assert callbacks == ["first", "second"]


async def test_concurrent_handshakes_have_separate_guards_and_leave_http_unguarded() -> None:
    both_started = asyncio.Event()
    contexts = []

    class Session(_Session):
        async def ws_connect(self, url: str, *, headers: dict[str, str], **kwargs: Any) -> _Socket:
            self.connections.append((url, headers))
            trace = self.trace_configs[-1]
            context = trace.trace_config_ctx()
            await trace.on_request_start.send(
                self,
                context,
                aiohttp.TraceRequestStartParams("GET", URL(url), CIMultiDict(headers)),
            )
            contexts.append(context)
            if len(contexts) == 2:
                both_started.set()
            await both_started.wait()
            response = Mock(spec=aiohttp.ClientResponse, status=302)
            await trace.on_request_redirect.send(
                self,
                context,
                aiohttp.TraceRequestRedirectParams("GET", URL(url), CIMultiDict(), response),
            )
            pytest.fail("redirect allowed")

    session = Session()
    provider = _provider(session)
    results = await asyncio.gather(
        _connect_ws(cast(aiohttp.ClientSession, session), provider._opts, "one"),
        _connect_ws(cast(aiohttp.ClientSession, session), provider._opts, "two"),
        return_exceptions=True,
    )
    assert [error.request_id for error in results] == ["one", "two"]
    assert len(session.trace_configs) == 1
    # Repeat in this task as well to check context reset on an exception.
    with pytest.raises(APIStatusError):
        await _connect_ws(cast(aiohttp.ClientSession, session), provider._opts, "three")
    assert len(session.trace_configs) == 1
    # A normal request using the same session must still be allowed to redirect.
    trace = session.trace_configs[0]
    context = trace.trace_config_ctx()
    url = URL(session.connections[-1][0])
    await trace.on_request_start.send(
        session, context, aiohttp.TraceRequestStartParams("GET", url, CIMultiDict())
    )
    await trace.on_request_redirect.send(
        session,
        context,
        aiohttp.TraceRequestRedirectParams(
            "GET", url, CIMultiDict(), Mock(spec=aiohttp.ClientResponse, status=302)
        ),
    )


async def test_remote_handshake_499_is_not_a_successful_empty_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rejection = aiohttp.WSServerHandshakeError(
        request_info=Mock(spec=aiohttp.RequestInfo),
        history=(),
        status=499,
        message="Client Closed Request",
    )
    session = _Session()
    connect = AsyncMock(side_effect=rejection)
    monkeypatch.setattr(session, "ws_connect", connect)
    async with _provider(session) as provider, provider.stream(conn_options=_RETRY) as stream:
        stream.push_text("not synthesized")
        stream.end_input()
        with pytest.raises(APIConnectionError, match="499") as caught:
            await _drain(stream)
    assert caught.value.__cause__ is rejection and not caught.value.retryable
    connect.assert_awaited_once()


async def test_init_uses_options_at_stream_creation() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws)) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        provider.update_options(speed=1.5)
        stream.push_text("original speed")
        assert (await ws.expect("init"))["voice_settings"]["speed"] == 1.0


async def test_ready_obeys_the_shorter_operation_timeout() -> None:
    ws = _Socket()
    async with (
        byteplus.TTS(
            api_key="fake",
            request_timeout=0.05,
            http_session=cast(aiohttp.ClientSession, _Session(ws)),
        ) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        start = asyncio.get_running_loop().time()
        stream.push_text("Hello.")
        stream.end_input()
        await ws.expect("init")
        with pytest.raises(APITimeoutError):
            await _drain(stream)
        assert asyncio.get_running_loop().time() - start == pytest.approx(0.05)


async def test_mp3_batches_decode_each_file_header_and_preserve_late_alignment() -> None:
    mp3 = _encode_mp3(sample_rate=24000, duration=0.5)
    ws = _Socket()
    provider = _provider(_Session(ws), audio_format="mp3", subtitle=True)
    async with provider, provider.stream(conn_options=_OPTIONS) as stream:
        stream.push_text("first")
        stream.flush()
        stream.push_text("second")
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        assert (await ws.expect("text"))["content"] == "first"
        await ws.expect("flush")
        ws.audio(mp3)
        ws.final("FLUSHED")
        assert (await ws.expect("text"))["content"] == "second"
        await ws.expect("close")
        ws.audio(mp3)
        ws.event("alignment", words=[{"word": "second", "startTime": 0.5, "endTime": 1}])
        ws.final("CLOSED")
        frames = await _drain(stream)
    assert sum(f.frame.duration for f in frames) == pytest.approx(1.0, abs=0.1)
    marks = [w for f in frames for w in f.frame.userdata[USERDATA_TIMED_TRANSCRIPT]]
    # The first MP3 has encoder padding. Its fallback must not overlap the
    # provider's second-word timestamp, even if the decoded boundary does.
    assert [(str(w), w.start_time, w.end_time) for w in marks] == [
        ("first", 0.0, 0.5),
        ("second", 0.5, 1.0),
    ]


async def test_mp3_rate_limit_after_playable_audio_is_not_retried() -> None:
    ws = _Socket()
    session = _Session(ws)
    async with (
        _provider(session, audio_format="mp3") as provider,
        provider.stream(conn_options=_RETRY) as stream,
    ):
        stream.push_text("first")
        stream.flush()
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        await ws.expect("flush")
        ws.audio(_encode_mp3(sample_rate=24000, duration=0.5))
        ws.final("FLUSHED")
        assert (await anext(stream)).frame.samples_per_channel > 0
        ws.rate_limit()
        with pytest.raises(APIStatusError) as caught:
            await _drain(stream)
    assert caught.value.status_code == 429 and not caught.value.retryable
    assert len(session.connections) == 1


async def test_mp3_batch_without_decoded_samples_does_not_return_partial_success() -> None:
    ws = _Socket()
    session = _Session(ws)
    mp3 = _encode_mp3(sample_rate=24000, duration=0.5)
    async with (
        _provider(session, audio_format="mp3") as provider,
        provider.stream(conn_options=_RETRY) as stream,
    ):
        stream.push_text("first")
        stream.flush()
        stream.push_text("second")
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        await ws.expect("flush")
        await ws.expect("text")
        await ws.expect("close")
        ws.audio(mp3)
        ws.final("FLUSHED")
        ws.audio(mp3[: mp3.index(b"\xff")])  # ID3 tag, no MPEG frames
        ws.final("CLOSED")
        assert (await anext(stream)).frame.samples_per_channel > 0
        with pytest.raises(APIConnectionError, match="MP3 batch") as caught:
            await _drain(stream)
    assert not caught.value.retryable and len(session.connections) == 1


async def test_mp3_first_batch_with_no_samples_retries_before_forwarding_second_batch() -> None:
    first, second = _Socket(), _Socket()
    session = _Session(first, second)
    mp3 = _encode_mp3(sample_rate=24000, duration=0.5)
    async with (
        _provider(session, audio_format="mp3") as provider,
        provider.stream(conn_options=_RETRY) as stream,
    ):
        stream.push_text("first")
        stream.flush()
        stream.push_text("second")
        stream.end_input()
        await first.expect("init")
        got_audio = asyncio.create_task(anext(stream))
        got_retry = asyncio.create_task(second.outbound.get())
        try:
            for ws in (first, second):
                if ws is second:
                    ready, _ = await asyncio.wait(
                        (got_retry, got_audio), return_when=asyncio.FIRST_COMPLETED
                    )
                    assert got_retry in ready and got_retry.result()["event"] == "init"
                    assert not got_audio.done()
                ws.event("ready")
                for kind in ("text", "flush", "text", "close"):
                    await ws.expect(kind)
                ws.audio(mp3[: mp3.index(b"\xff")] if ws is first else mp3)
                ws.final("FLUSHED")
                ws.audio(mp3)
                ws.final("CLOSED")
            frames = [await got_audio, *await _drain(stream)]
        finally:
            got_audio.cancel()
            got_retry.cancel()
            await asyncio.gather(got_audio, got_retry, return_exceptions=True)
    assert len(session.connections) == 2
    assert sum(f.frame.duration for f in frames) == pytest.approx(1, abs=0.1)


@pytest.mark.parametrize("middle", [False, True], ids=["final", "middle"])
@pytest.mark.parametrize("audio_format", ["pcm", "mp3", "ogg_opus"])
async def test_spoken_batch_omitted_after_audio_fails_synthesis(
    audio_format: Literal["pcm", "mp3", "ogg_opus"], middle: bool
) -> None:
    audio = _PCM
    if audio_format == "mp3":
        audio = _encode_mp3(sample_rate=24000, duration=0.5)
    elif audio_format == "ogg_opus":
        audio = b"".join(_ogg_batches(samples=96000))  # Multiple pages before decoder EOF.
    ws = _Socket()
    session = _Session(ws)
    async with (
        _provider(session, audio_format=audio_format, subtitle=True) as provider,
        provider.stream(conn_options=_RETRY) as stream,
    ):
        stream.push_text("first")
        stream.flush()
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        await ws.expect("flush")
        ws.audio(audio)
        ws.final("FLUSHED")
        assert (await anext(stream)).frame.samples_per_channel > 0

        stream.push_text("第二句")
        if middle:
            stream.flush()
            stream.push_text("third")
        stream.end_input()
        assert (await ws.expect("text"))["content"] == "第二句"
        if middle:
            await ws.expect("flush")
            assert (await ws.expect("text"))["content"] == "third"
        await ws.expect("close")
        ws.event("alignment", words=[{"word": "first", "startTime": 0, "endTime": 0.1}])
        if middle:
            ws.final("FLUSHED")
            ws.audio(audio)
        ws.final("CLOSED")
        with pytest.raises(APIConnectionError, match="spoken batch without audio") as caught:
            await _drain(stream)
        assert not caught.value.retryable
    assert len(session.connections) == 1


async def test_omitted_first_spoken_flush_can_retry_before_playback() -> None:
    first, second = _Socket(), _Socket()
    async with (
        _provider(_Session(first, second)) as provider,
        provider.stream(conn_options=_RETRY) as stream,
    ):
        stream.push_text("replay this")
        stream.flush()
        await first.expect("init")
        first.event("ready")
        await first.expect("text")
        await first.expect("flush")
        first.final("FLUSHED")  # No audio and producer still open.
        await second.expect("init")
        second.event("ready")
        assert (await second.expect("text"))["content"] == "replay this"
        await second.expect("flush")
        second.audio()
        second.final("FLUSHED")
        assert (await anext(stream)).frame.samples_per_channel > 0
        stream.end_input()
        await second.expect("close")
        second.final("CLOSED")
        assert (await _drain(stream))[-1].is_final


async def test_closed_without_intermediate_ack_cannot_assign_audio_to_one_batch() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws)) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("first")
        stream.flush()
        stream.push_text("second")
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        for kind in ("text", "flush", "text", "close"):
            await ws.expect(kind)
        ws.audio()
        ws.final("CLOSED")
        assert (await _drain(stream))[-1].is_final


@pytest.mark.parametrize("text", ["", " \t", "…?!", "[happy][whispering]"])
async def test_silent_batch_and_empty_close_can_finish_without_audio(text: str) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws)) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text(text)
        stream.flush()
        stream.end_input()
        if text.strip():
            await ws.expect("init")
            ws.event("ready")
            assert (await ws.expect("text"))["content"] == text
            await ws.expect("flush")
            ws.final("FLUSHED")
            await ws.expect("close")
            ws.final("CLOSED")
        assert await _drain(stream) == []
    if not text.strip():
        assert ws.sent == []


async def test_pipelined_silent_batches_do_not_require_audio_or_consume_late_alignment() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws), subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("first")
        stream.flush()
        stream.push_text("[hap")
        stream.push_text("py]…")
        stream.flush()
        stream.push_text("last")
        stream.flush()
        stream.push_text(" ! ")
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        for text in ("first", "[happy]…", "last"):
            assert (await ws.expect("text"))["content"] == text
            await ws.expect("flush")
        assert (await ws.expect("text"))["content"] == " ! "
        await ws.expect("close")
        ws.audio()
        ws.final("FLUSHED")
        ws.event("alignment", words=[{"word": "first", "startTime": 0, "endTime": 0.1}])
        ws.final("FLUSHED")
        ws.audio()
        ws.final("FLUSHED")
        ws.final("CLOSED")
        frames = await _drain(stream)
    assert [str(w) for f in frames for w in f.frame.userdata[USERDATA_TIMED_TRANSCRIPT]] == [
        "first",
        "last",
    ]


def _ogg_batches(*, samples: int = 24000) -> tuple[bytes, bytes]:
    ogg = io.BytesIO()
    with av.open(ogg, mode="w", format="ogg") as container:
        encoder = container.add_stream("libopus", rate=48000)
        frame = av.AudioFrame(format="s16", layout="mono", samples=samples)
        frame.sample_rate = 48000
        frame.planes[0].update(b"\x01\x00" * frame.samples)
        for packet in [*encoder.encode(frame), *encoder.encode(None)]:
            container.mux(packet)
    data = ogg.getvalue()
    boundary = data.index(b"OggS", data.index(b"OpusTags"))
    return data[:boundary], data[boundary:]


@pytest.mark.parametrize("flush_last", [False, True])
async def test_ogg_headers_alone_cannot_complete_last_spoken_batch(flush_last: bool) -> None:
    header, body = _ogg_batches()
    ws = _Socket()
    async with (
        _provider(_Session(ws), audio_format="ogg_opus") as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("First.")
        stream.flush()
        stream.push_text("Last.")
        if flush_last:
            stream.flush()
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        for kind in ("text", "flush", "text"):
            await ws.expect(kind)
        if flush_last:
            await ws.expect("flush")
        await ws.expect("close")
        ws.audio(header + body)
        ws.final("FLUSHED")
        ws.audio(header[:6])
        ws.audio(header[6:])
        if flush_last:
            ws.final("FLUSHED")
        ws.final("CLOSED")
        with pytest.raises(APIConnectionError) as error:
            await _drain(stream)
        assert not error.value.retryable


@pytest.mark.parametrize("tag", ["[inhales deeply]", "[sighs]"])
@pytest.mark.parametrize("already_played", [False, True])
async def test_missing_vocal_tag_audio_is_an_error(tag: str, already_played: bool) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws)) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        if already_played:
            stream.push_text("Welcome.")
            stream.flush()
        stream.push_text(tag[:3])
        stream.push_text(tag[3:])
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        if already_played:
            await ws.expect("text")
            await ws.expect("flush")
            ws.audio()
            ws.final("FLUSHED")
        assert (await ws.expect("text"))["content"] == tag
        await ws.expect("close")
        ws.final("CLOSED")
        with pytest.raises(APIConnectionError) as error:
            await _drain(stream)
        assert error.value.retryable == (not already_played)


@pytest.mark.parametrize("boundary", ["between-pages", "header", "lacing", "body"])
async def test_ogg_batch_boundary_preserves_partial_pages(boundary: str) -> None:
    header, body = _ogg_batches()
    data = header + body
    split = {
        "between-pages": len(header),
        "header": 8,
        "lacing": len(header) + 27,
        "body": len(header) + len(body) // 2,
    }[boundary]
    ws = _Socket()
    provider = _provider(_Session(ws), audio_format="ogg_opus")
    async with provider, provider.stream(conn_options=_OPTIONS) as stream:
        stream.push_text("one")
        stream.flush()
        stream.push_text(" two")
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        await ws.expect("text")
        await ws.expect("flush")
        ws.audio(data[:split])
        ws.final("FLUSHED")
        await ws.expect("text")
        await ws.expect("close")
        ws.audio(data[split:])
        ws.final("CLOSED")
        frames = await _drain(stream)
    assert sum(f.frame.duration for f in frames) == pytest.approx(0.5, abs=0.04)


@pytest.mark.parametrize("auto_first_sentence", [False, True])
@pytest.mark.parametrize("cut", range(1, len("[laughs]") + 1))
async def test_laugh_waits_for_spoken_text_across_token_and_flush_boundaries(
    auto_first_sentence: bool, cut: int
) -> None:
    ws = _Socket()
    async with (
        byteplus.TTS(
            api_key="fake",
            http_session=cast(aiohttp.ClientSession, _Session(ws)),
            enable_subtitle=True,
            first_sentence_flush=auto_first_sentence,
        ) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        await ws.expect("init")
        ws.event("ready")
        stream.push_text("[laughs]"[:cut])
        stream.flush()
        stream.push_text("[laughs]"[cut:])
        stream.push_text("\n")
        stream.flush()
        await asyncio.sleep(0.3)
        assert ws.outbound.empty()
        stream.push_text("开始吧。")
        assert (await ws.expect("text"))["content"] == "[laughs]\n开始吧。"
        stream.end_input()
        await ws.expect("close")
        ws.audio()
        ws.event("alignment", **_caption("开始吧。", 0, 0.1))
        ws.final("CLOSED")
        frames = await _drain(stream)
    assert "".join(w for ev in frames for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]) == (
        "\n开始吧。"
    )


@pytest.mark.parametrize("explicit_flush", [False, True])
@pytest.mark.parametrize("connected", [False, True])
async def test_laugh_only_turn_does_not_submit_an_empty_request(
    explicit_flush: bool, connected: bool
) -> None:
    ws = _Socket()
    session = _Session(ws)
    async with _provider(session) as provider, provider.stream(conn_options=_RETRY) as stream:
        if connected:
            await ws.expect("init")
            ws.event("ready")
        for fragment in (" ", "[laughs]", "\n", "[la", "ughs]\t"):
            stream.push_text(fragment)
        if explicit_flush:
            stream.flush()
        stream.end_input()
        assert await asyncio.wait_for(_drain(stream), 1) == []
    assert ws.sent == (["init"] if connected else []) and ws.closed == connected
    assert len(session.connections) == int(connected)


@pytest.mark.parametrize("stage", ["connect", "ready", "rejected"])
async def test_empty_turn_does_not_depend_on_the_handshake(stage: str) -> None:
    ws = _Socket()
    session = _Session() if stage == "connect" else _Session(ws)
    async with _provider(session) as provider, provider.stream(conn_options=_OPTIONS) as stream:
        errors = []
        provider.on("error", errors.append)
        stream.push_text(" \n")
        stream.flush()
        stream.push_text("[laughs]")
        await session.connecting.wait()
        if stage != "connect":
            await ws.expect("init")
        if stage == "rejected":
            ws.rate_limit()
        stream.end_input()
        assert await asyncio.wait_for(_drain(stream), 0.5) == []
        assert not errors
    assert len(session.connections) == 1
    if stage == "connect":
        assert session.cancelled
    else:
        assert ws.closed and not ws.readers and ws.sent == ["init"]


@pytest.mark.parametrize("later_text", ["", "We can begin."])
async def test_speculative_handshake_failure_only_matters_for_real_text(later_text: str) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws)) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        errors = []
        provider.on("error", errors.append)
        await ws.expect("init")
        stream.push_text("[laughs]")
        ws.rate_limit()
        await asyncio.sleep(0.1)
        assert not errors
        stream.push_text(later_text)
        stream.end_input()
        if later_text:
            with pytest.raises(APIStatusError) as caught:
                await _drain(stream)
            assert caught.value.status_code == 429 and len(errors) == 1
        else:
            assert await _drain(stream) == [] and not errors
    assert ws.closed and not ws.readers and ws.sent == ["init"]


async def test_whitespace_flush_preserves_the_separator_for_the_next_spoken_text() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws)) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text(" \n")
        stream.flush()
        stream.push_text("[laughs]")
        stream.flush()
        stream.push_text("Hello.")
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        assert (await ws.expect("text"))["content"] == " \n[laughs]Hello."
        await ws.expect("close")
        ws.audio()
        ws.final("CLOSED")
        assert await _drain(stream)


async def test_style_tag_is_not_spoken_text_for_a_pending_laugh() -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws)) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("[laughs] [hap")
        stream.flush()
        stream.push_text("py]… ")
        stream.flush()
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        assert (await ws.expect("text"))["content"] == " [happy]… "
        await ws.expect("close")
        ws.final("CLOSED")
        assert await _drain(stream) == []


async def test_retry_replays_the_joined_laugh_with_its_text_once() -> None:
    first, replay = _Socket(), _Socket()
    async with (
        _provider(_Session(first, replay)) as provider,
        provider.stream(conn_options=_RETRY) as stream,
    ):
        stream.push_text("[laughs]")
        stream.flush()
        stream.push_text(" We can begin.")
        stream.flush()
        stream.end_input()
        for ws in (first, replay):
            await ws.expect("init")
            ws.event("ready")
            assert (await ws.expect("text"))["content"] == "[laughs] We can begin."
            await ws.expect("flush")
            await ws.expect("close")
            if ws is first:
                ws.rate_limit()
            else:
                ws.audio()
                ws.final("FLUSHED")
                ws.final("CLOSED")
        frames = await _drain(stream)
    actual = b"".join(bytes(ev.frame.data) for ev in frames)
    assert actual[: len(_PCM)] == _PCM and actual[len(_PCM) :] in (b"", bytes(480))


@pytest.mark.parametrize("following", ["", "Continue."])
async def test_flush_submits_prior_speech_but_not_a_loose_laugh(following: str) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws)) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("Welcome.")
        await ws.expect("init")
        ws.event("ready")
        assert (await ws.expect("text"))["content"] == "Welcome."
        stream.push_text("[laughs]")
        stream.flush()
        await ws.expect("flush")
        ws.audio()
        ws.final("FLUSHED")
        if following:
            stream.push_text(following)
            assert (await ws.expect("text"))["content"] == "[laughs]" + following
        stream.end_input()
        await ws.expect("close")
        if following:
            ws.audio()
        ws.final("CLOSED")
        assert await _drain(stream)


@pytest.mark.parametrize("text", ["Welcome [laughs]", "[laughs] Welcome.", "Hi [laughs] there."])
async def test_inline_laugh_preserves_text_and_requires_audio(text: str) -> None:
    ws = _Socket()
    async with (
        _provider(_Session(ws)) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text(text)
        await ws.expect("init")
        ws.event("ready")
        assert (await ws.expect("text"))["content"] == text
        stream.end_input()
        await ws.expect("close")
        ws.final("CLOSED")
        with pytest.raises(APIConnectionError, match="spoken batch without audio"):
            await _drain(stream)  # a tag must not make missing ordinary speech optional


async def test_missing_first_vocal_tag_retries_and_plays_the_sound_once() -> None:
    empty, played = _Socket(), _Socket()
    async with (
        _provider(_Session(empty, played)) as provider,
        provider.stream(conn_options=_RETRY) as stream,
    ):
        stream.push_text("[sighs]")
        stream.end_input()
        for ws in (empty, played):
            await ws.expect("init")
            ws.event("ready")
            assert (await ws.expect("text"))["content"] == "[sighs]"
            await ws.expect("close")
            if ws is played:
                ws.audio(_PCM)
            ws.final("CLOSED")
        frames = await _drain(stream)
        assert b"".join(bytes(ev.frame.data) for ev in frames) == _PCM


async def test_ogg_header_boundary_keeps_untimed_captions_until_audio_decodes() -> None:
    header, body = _ogg_batches()
    ws = _Socket()
    async with (
        _provider(_Session(ws), audio_format="ogg_opus", subtitle=True) as provider,
        provider.stream(conn_options=_OPTIONS) as stream,
    ):
        stream.push_text("One.")
        stream.flush()
        stream.push_text("Two.")
        stream.end_input()
        await ws.expect("init")
        ws.event("ready")
        for kind in ("text", "flush", "text", "close"):
            await ws.expect(kind)
        ws.audio(header)
        ws.event("alignment", text="One.", words=[])
        ws.final("FLUSHED")
        ws.audio(body)
        ws.event("alignment", text="Two.", words=[])
        ws.final("CLOSED")
        frames = await _drain(stream)
    marks = [mark for ev in frames for mark in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]]
    assert "".join(marks) == "One.Two."
    assert all(0 <= mark.start_time <= mark.end_time <= 0.5 for mark in marks)
