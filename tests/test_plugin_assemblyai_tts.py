"""Tests for the AssemblyAI Streaming TTS plugin, run against a local fake of the protocol."""

from __future__ import annotations

import asyncio
import base64
import functools
import json
import logging
import re
import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import aiohttp
import pytest
from aiohttp import web

from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError, utils
from livekit.agents.types import USERDATA_TIMED_TRANSCRIPT

pytestmark = pytest.mark.plugin("assemblyai")

MONTGOMERY = "aai-montgomery"  # the default voice

SAMPLE_RATE = 24000
# 80 ms per Audio frame at 24 kHz pcm_s16le, as the service sends
FRAME_BYTES = SAMPLE_RATE * 2 * 80 // 1000


def _error(code: int, text: str, **fields: Any) -> dict[str, Any]:
    """An Error frame; servers older than the documented API send only code and text."""
    return {"type": "Error", "error_code": code, "error": text, **fields}


def _pcm(num_bytes: int, seed: int) -> bytes:
    samples = num_bytes // 2
    return struct.pack(f"<{samples}h", *(((i * 97 + seed) % 2000) - 1000 for i in range(samples)))


# the server's default model in every language, and the model the `latest` alias names
DEFAULT_MODEL = "assemblyai-tts-1-1"


def _session_model(params: dict[str, str]) -> str:
    """Begin.configuration.model: the model `model_id` names, else the server's default."""
    model = params.get("model_id")
    return DEFAULT_MODEL if model in (None, "latest") else model


_HAN_KANA = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
# a Han, hiragana or katakana character, or a run of anything else
_UNIT_PIECE = re.compile(rf"[{_HAN_KANA}]|[^{_HAN_KANA}]+")
# the marks of a run around its letters or digits: (leading, core, trailing)
_RUN_PARTS = re.compile(r"(\W*)(.*?\w)?(\W*)$", re.S)
_OPENING_MARKS = '「『（([{"“‘'


def _split_opening(marks: str) -> tuple[str, str]:
    """`marks` as (the rest, the opening marks it ends with)."""
    end = len(marks)
    while end and marks[end - 1] in _OPENING_MARKS:
        end -= 1
    return marks[:end], marks[end:]


def _word_units(text: str, language: str) -> list[str]:
    """The units of a WordTimestamps frame, as the service returns them.

    Whitespace-delimited tokens. In Japanese, Chinese and Cantonese a token is split into
    its Han and kana characters and the runs between them: a run with letters or digits
    (``iPhone15``, ``3.5``) is a unit of its own, and a run's marks join a neighbour, the
    opening marks it ends with the unit after it and the others the unit before it. Live,
    ``「はい」「……」と`` comes back as ``「は``, ``い」「……」``, ``と``.
    """
    tokens = text.split()
    if language not in ("japanese", "chinese", "cantonese"):
        return tokens
    return [unit for token in tokens for unit in _token_units(token)]


def _token_units(token: str) -> list[str]:
    units: list[str] = []
    carry = ""  # marks waiting for the unit after them

    def attach_before(marks: str) -> str:
        """Join `marks` to the unit before them; returns what is left to carry."""
        if units:
            units[-1] += marks
            return ""
        return marks

    for piece in _UNIT_PIECE.findall(token):
        if re.fullmatch(f"[{_HAN_KANA}]", piece):
            units.append(carry + piece)
            carry = ""
            continue
        m = _RUN_PARTS.match(piece)
        assert m is not None
        leading, core, trailing = m.group(1), m.group(2), m.group(3)
        before, opening = _split_opening(leading)
        carry += attach_before(before) + opening
        if core is None:  # marks only
            continue
        close, opening_after = _split_opening(trailing)
        units.append(carry + core + close)
        carry = opening_after
    if carry:
        if units:
            units[-1] += carry
        else:
            units.append(carry)
    return units


def _bool_param(value: str | None) -> bool | None:
    """A boolean query parameter as the service reads it (true/false/1/0, in any case);
    None when it isn't sent."""
    return None if value is None else value.lower() in ("true", "1")


@dataclass
class _Session:
    params: dict[str, str]
    authorization: str | None
    received: list[dict[str, Any]] = field(default_factory=list)
    ws: web.WebSocketResponse | None = None
    # the type of the frame the session's word timings are sent in; None when they're off
    word_timings_frame: str | None = None


class _FakeServer:
    """A local stand-in for wss://tts.us.assemblyai.com/v1/ws.

    Each Flush is answered with `frames_per_request` Audio frames, a FlushDone and
    (unless disabled) a WordTimestamps frame with one entry per unit (_word_units()). The
    remaining knobs reproduce the orderings the protocol allows and the plugin must survive.

    As the service does, a session that sends `word_timestamps` gets WordTimestamps frames
    and `word_timestamps` in Begin, and one that sends `word_boundaries`, or neither, the
    earlier names: WordBoundaries and `word_boundaries`. With `legacy_names` the fake is a
    server that predates `word_timestamps`: it ignores the parameter and always answers
    with the earlier names.

    `flush_id_model` picks how request ids continue after a Cancel:
    - "live": what the production service does today. The next request takes the id of
      the cancelled request in flight plus one, reusing the ids of discarded requests.
    - "documented": what the API reference specifies. Every Flush and every Cancel
      advances the id, so the next request's id counts both frames sent before it.
    """

    def __init__(
        self,
        *,
        frames_per_request: int = 3,
        frame_delay: float = 0.0,
        word_timestamps: bool = True,
        drop_word_timestamps: bool | set[int] = False,
        connect_error: dict[str, Any] | None = None,
        error_after_begin: dict[str, Any] | None = None,
        tail_frames_after_cancel: int = 0,
        cancelled_delay: float = 0.0,
        late_word_timestamps: bool = False,
        hold_late_word_timestamps: bool = False,
        error_after_flush_dones: tuple[int, dict[str, Any]] | None = None,
        begin_delay: float = 0.0,
        flush_id_model: Literal["live", "documented"] = "live",
        session_seconds: float = 3600,
        word_timestamps_after_cancelled: bool = False,
        silent_texts: frozenset[str] = frozenset(),
        legacy_names: bool = False,
        answer_pings: bool = True,
        before_begin: Sequence[Literal["ping", "pong"]] = (),
    ) -> None:
        self.frames_per_request = frames_per_request
        # False: an idle client can't tell the server from one that is gone
        self.answer_pings = answer_pings
        # control frames sent ahead of Begin, `begin_delay` apart
        self.before_begin = before_begin
        # requests synthesized without any audio (and so without WordTimestamps)
        self.silent_texts = silent_texts
        self.frame_delay = frame_delay
        # False: the service can't supply word timings, and Begin says so
        self.word_timestamps = word_timestamps
        self.legacy_names = legacy_names
        self.drop_word_timestamps = drop_word_timestamps
        self.connect_error = connect_error
        self.error_after_begin = error_after_begin
        # Audio frames of the cancelled request still sent between Cancel and Cancelled
        self.tail_frames_after_cancel = tail_frames_after_cancel
        self.cancelled_delay = cancelled_delay
        # send WordTimestamps(N) after the first Audio of request N+1
        self.late_word_timestamps = late_word_timestamps
        # keep a late WordTimestamps for the next request even when none is queued, so it
        # can outlast the stream that owns it
        self.hold_late_word_timestamps = hold_late_word_timestamps
        # (count, Error frame): Error + close after that many FlushDone frames
        self.error_after_flush_dones = error_after_flush_dones
        self.begin_delay = begin_delay
        self.flush_id_model = flush_id_model
        self.session_seconds = session_seconds
        # echoed in Begin as if the account set it; the fake doesn't enforce it
        # hold the WordTimestamps of completed requests until the first Cancel, then send
        # them right after its Cancelled
        self.word_timestamps_after_cancelled = word_timestamps_after_cancelled
        self._held_word_timestamps: list[dict[str, Any]] = []
        self.sessions: list[_Session] = []
        self.flush_dones = 0
        # audio of every request, in order, for asserting what reached the client
        self.audio_by_request: list[bytes] = []

    async def __aenter__(self) -> _FakeServer:
        app = web.Application()
        app.router.add_get("/v1/ws", self._handler)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = self._runner.addresses[0][1]
        self.base_url = f"ws://127.0.0.1:{port}"
        self.http = aiohttp.ClientSession()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.http.close()
        await self._runner.cleanup()

    def frames(self, kind: str) -> list[dict[str, Any]]:
        return [m for s in self.sessions for m in s.received if m.get("type") == kind]

    async def _handler(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(autoping=self.answer_pings)
        await ws.prepare(request)
        session = _Session(
            params=dict(request.query),
            authorization=request.headers.get("Authorization"),
            ws=ws,
        )
        self.sessions.append(session)

        if self.connect_error is not None:
            await ws.send_json(self.connect_error)
            await ws.close(
                code=self.connect_error["error_code"], message=b"See Error message for details"
            )
            return ws

        # the parameter the client names decides the names it gets back
        timestamps = (
            None if self.legacy_names else _bool_param(session.params.get("word_timestamps"))
        )
        boundaries = _bool_param(session.params.get("word_boundaries"))
        name = "word_boundaries" if timestamps is None else "word_timestamps"
        requested = next((v for v in (timestamps, boundaries) if v is not None), True)
        if self.word_timestamps and requested:
            session.word_timings_frame = (
                "WordBoundaries" if timestamps is None else "WordTimestamps"
            )

        for frame in self.before_begin:
            await (ws.ping() if frame == "ping" else ws.pong())
            await asyncio.sleep(self.begin_delay)
        if self.begin_delay:
            await asyncio.sleep(self.begin_delay)
        await ws.send_json(
            {
                "type": "Begin",
                "id": f"session-{len(self.sessions)}",
                "expires_at": int(time.time() + self.session_seconds),
                "configuration": {
                    "voice": session.params.get("voice_id", "jane"),
                    "language": session.params.get("language", "english"),
                    "model": _session_model(session.params),
                    "sample_rate": int(session.params.get("sample_rate", SAMPLE_RATE)),
                    "encoding": session.params.get("encoding"),
                    "inactivity_timeout": None,
                    name: session.word_timings_frame is not None,
                    f"{name}_requested": requested,
                    "voice_clone": False,
                    "voice_clone_preprocess": False,
                },
            }
        )

        if self.error_after_begin is not None:
            await asyncio.sleep(0.05)
            await ws.send_json(self.error_after_begin)
            await ws.close(
                code=self.error_after_begin["error_code"], message=b"See Error message for details"
            )
            return ws

        # flush_id: the request in flight ("live") or the next one to be flushed ("documented")
        state = {"flush_id": 0, "timeline_ms": 0, "in_flight": 0}
        buffer: list[str] = []
        queue: asyncio.Queue[tuple[int | None, str] | None] = asyncio.Queue()
        worker = asyncio.create_task(self._synthesize(ws, queue, state, session))

        try:
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                data = json.loads(msg.data)
                session.received.append(data)
                kind = data.get("type")
                if kind == "Generate":
                    buffer.append(data["text"])
                elif kind == "Flush":
                    if self.flush_id_model == "documented":
                        await queue.put((state["flush_id"], "".join(buffer)))
                        state["flush_id"] += 1
                    else:
                        await queue.put((None, "".join(buffer)))
                    buffer.clear()
                elif kind == "Cancel":
                    buffer.clear()
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                    while not queue.empty():
                        queue.get_nowait()
                    for _ in range(self.tail_frames_after_cancel):
                        await ws.send_json(
                            {
                                "type": "Audio",
                                "audio": base64.b64encode(_pcm(FRAME_BYTES, seed=777)).decode(),
                                "flush_id": state["in_flight"],
                            }
                        )
                        state["timeline_ms"] += 80
                    state["flush_id"] += 1
                    if self.cancelled_delay:
                        await asyncio.sleep(self.cancelled_delay)
                    await ws.send_json({"type": "Cancelled", "audio_duration_seconds": 0.0})
                    if self.word_timestamps_after_cancelled:
                        self.word_timestamps_after_cancelled = False
                        for held in self._held_word_timestamps:
                            await ws.send_json(held)
                    worker = asyncio.create_task(self._synthesize(ws, queue, state, session))
                elif kind == "Terminate":
                    break
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        return ws

    async def _synthesize(
        self,
        ws: web.WebSocketResponse,
        queue: asyncio.Queue[tuple[int | None, str] | None],
        state: dict[str, int],
        session: _Session,
    ) -> None:
        language = session.params.get("language", "english")
        late: dict[str, Any] | None = None
        while True:
            if late is not None and queue.empty() and not self.hold_late_word_timestamps:
                # nothing follows to trail behind
                await ws.send_json(late)
                late = None
            item = await queue.get()
            if item is None:
                return
            assigned, text = item
            flush_id = state["flush_id"] if assigned is None else assigned
            state["in_flight"] = flush_id
            audio_start_ms = state["timeline_ms"]
            num_frames = 0 if text.strip() in self.silent_texts else self.frames_per_request
            frames = [_pcm(FRAME_BYTES, seed=flush_id) for _ in range(num_frames)]
            for i, frame in enumerate(frames):
                if self.frame_delay:
                    await asyncio.sleep(self.frame_delay)
                await ws.send_json(
                    {
                        "type": "Audio",
                        "audio": base64.b64encode(frame).decode(),
                        "flush_id": flush_id,
                    }
                )
                # the session timeline counts every byte sent, cancelled audio included
                state["timeline_ms"] += 80
                if i == 0 and late is not None:
                    await ws.send_json(late)
                    late = None
            self.audio_by_request.append(b"".join(frames))
            duration_ms = num_frames * 80
            if assigned is None:
                state["flush_id"] += 1
            self.flush_dones += 1
            await ws.send_json(
                {"type": "FlushDone", "flush_id": flush_id, "audio_duration_ms": duration_ms}
            )
            if self.error_after_flush_dones and self.error_after_flush_dones[0] == self.flush_dones:
                error = self.error_after_flush_dones[1]
                await ws.send_json(error)
                await ws.close(code=error["error_code"], message=b"See Error message for details")
                return
            dropped = self.drop_word_timestamps
            if (
                session.word_timings_frame is not None
                and num_frames
                and not (dropped is True or (isinstance(dropped, set) and flush_id in dropped))
            ):
                tokens = _word_units(text, language)
                step = duration_ms // max(len(tokens), 1)
                word_timestamps = {
                    "type": session.word_timings_frame,
                    "flush_id": flush_id,
                    "audio_start_ms": audio_start_ms,
                    "words": [
                        {
                            "word": token,
                            "start": audio_start_ms + i * step,
                            "end": audio_start_ms + (i + 1) * step,
                            "confidence": 0.9,
                        }
                        for i, token in enumerate(tokens)
                    ],
                }
                if self.word_timestamps_after_cancelled:
                    self._held_word_timestamps.append(word_timestamps)
                elif self.late_word_timestamps:
                    late = word_timestamps
                else:
                    await ws.send_json(word_timestamps)


def _make_tts(srv: _FakeServer, **kwargs: Any):  # noqa: ANN202
    from livekit.plugins.assemblyai import TTS

    return TTS(api_key="test-key", base_url=srv.base_url, http_session=srv.http, **kwargs)


async def _speak(tts, chunks: list[str], *, max_retry: int = 0):  # noqa: ANN001, ANN202
    """Run one stream to completion; returns (audio, timed transcripts, segment ids)."""
    audio = bytearray()
    timed: list[Any] = []
    segments: set[str] = set()
    async with tts.stream(conn_options=APIConnectOptions(max_retry=max_retry, timeout=5)) as s:
        for chunk in chunks:
            s.push_text(chunk)
        s.end_input()
        async for ev in s:
            audio += ev.frame.data.tobytes()
            timed.extend(ev.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, []))
            segments.add(ev.segment_id)
    return bytes(audio), timed, segments


def _strip_padding(audio: bytes, expected_len: int) -> bytes:
    assert set(audio[expected_len:]) <= {0}
    return audio[:expected_len]


# --- configuration ---------------------------------------------------------------------


def test_voice_and_language() -> None:
    from livekit.plugins.assemblyai import TTS
    from livekit.plugins.assemblyai.tts import _voice_id

    # nothing given: Montgomery, the server's default language (English) and its default model
    tts = TTS(api_key="k")
    assert (tts._opts.voice, tts._opts.language, tts._opts.model) == (None, None, None)
    assert _voice_id(tts._opts) == MONTGOMERY
    # the server's default model, until a session's Begin names the model it runs
    assert tts.model == "assemblyai-tts-1-1"

    # Montgomery for English, set or not; another language gets the server's default voice
    for language in ("en", "en-US", "english"):
        assert _voice_id(TTS(api_key="k", language=language)._opts) == MONTGOMERY
    assert _voice_id(TTS(api_key="k", language="es")._opts) is None
    assert _voice_id(TTS(api_key="k", language="ja")._opts) is None

    # None is the same as leaving the option out, as in update_options()
    tts = TTS(api_key="k", voice=None, language=None, model=None)
    assert (tts._opts.voice, tts._opts.language, tts._opts.model) == (None, None, None)

    # voices pass through; the language is never inferred from one
    tts = TTS(api_key="k", voice=" aai-vera ")
    assert (tts._opts.voice, tts._opts.language) == ("aai-vera", None)
    assert _voice_id(TTS(api_key="k", voice="aai-vera", language="en")._opts) == "aai-vera"

    # any code or English name becomes the name the API takes
    for language in ("spanish", "Spanish", "es", "es-MX", "spa"):
        assert TTS(api_key="k", language=language)._opts.language == "spanish"
    assert TTS(api_key="k", language="pt-BR")._opts.language == "portuguese"
    assert TTS(api_key="k", language="ja")._opts.language == "japanese"
    # a language the service may add later passes through
    assert TTS(api_key="k", language="Klingon")._opts.language == "klingon"

    with pytest.raises(ValueError, match="voice"):
        TTS(api_key="k", voice=" ")
    with pytest.raises(ValueError, match="language"):
        TTS(api_key="k", language="")


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        # Cantonese has its own language name; Hong Kong and Macau Chinese are read as it
        ("yue", "cantonese"),
        ("yue-HK", "cantonese"),
        ("zh-HK", "cantonese"),
        ("zh_hk", "cantonese"),
        ("zh-Hant-HK", "cantonese"),
        ("zh-MO", "cantonese"),
        ("Cantonese", "cantonese"),
        # every other Chinese code is Mandarin
        ("zh", "chinese"),
        ("zh-CN", "chinese"),
        ("zh-TW", "chinese"),
        ("zh-Hant", "chinese"),
        ("cmn", "chinese"),
        ("mandarin", "chinese"),
        ("Mandarin", "chinese"),
        # a tag that names the variety wins over the region
        ("cmn-HK", "chinese"),
        ("cmn-Hans-HK", "chinese"),
        ("cmn-Hant-MO", "chinese"),
        ("zh-cmn-HK", "chinese"),
        ("zh-yue", "cantonese"),
        ("zh-yue-HK", "cantonese"),
        # Bokmål, Nynorsk and the macrolanguage are all the API's Norwegian
        ("no", "norwegian"),
        ("nb", "norwegian"),
        ("nb-NO", "norwegian"),
        ("nn", "norwegian"),
        ("nob", "norwegian"),
        ("nno", "norwegian"),
        ("norwegian", "norwegian"),
        # the current and the former code for Hebrew
        ("he", "hebrew"),
        ("he-IL", "hebrew"),
        ("iw", "hebrew"),
        ("iw-IL", "hebrew"),
        # the other new languages go through LanguageCode
        ("vi", "vietnamese"),
        ("sv", "swedish"),
        ("nl", "dutch"),
        ("ru", "russian"),
        ("da", "danish"),
        ("hi", "hindi"),
        ("ar", "arabic"),
        ("ro", "romanian"),
        ("fi", "finnish"),
        ("ko", "korean"),
        ("ur", "urdu"),
        ("ca", "catalan"),
        ("tr", "turkish"),
        ("af", "afrikaans"),
    ],
)
def test_language_codes_map_to_the_api_names(language: str, expected: str) -> None:
    from livekit.plugins.assemblyai.tts import _language_name

    assert _language_name(language) == expected


def test_custom_voice_and_model() -> None:
    from livekit.plugins.assemblyai import TTS

    # a custom voice is a voice like any other; it speaks its clip's language by default
    clone = "01a142a4-66f3-7315-b15f-668b6edfb595"
    tts = TTS(api_key="k", voice=f" {clone} ")
    assert (tts._opts.voice, tts._opts.language, tts._opts.model) == (clone, None, None)

    tts = TTS(api_key="k", voice="my-voice", language="es", model="latest")
    assert (tts._opts.voice, tts._opts.language, tts.model) == ("my-voice", "spanish", "latest")

    with pytest.raises(ValueError, match="model"):
        TTS(api_key="k", model=" ")


def test_update_options() -> None:
    from livekit.plugins.assemblyai import TTS

    tts = TTS(api_key="k", voice="aai-vera", language="es")
    tts.update_options(voice="clone", language="fr", model="latest")
    assert (tts._opts.voice, tts._opts.language, tts.model) == ("clone", "french", "latest")
    tts.update_options(language=None)  # back to the server's default
    assert (tts._opts.voice, tts._opts.language) == ("clone", None)
    tts.update_options(voice=None, model=None)  # back to the defaults
    assert (tts._opts.voice, tts._opts.model, tts.model) == (None, None, "assemblyai-tts-1-1")
    with pytest.raises(ValueError, match="voice"):
        tts.update_options(voice=" ")
    with pytest.raises(ValueError, match="model"):
        tts.update_options(model="")


def test_invalid_sample_rate() -> None:
    from livekit.plugins.assemblyai import TTS

    with pytest.raises(ValueError, match="sample_rate"):
        TTS(api_key="k", sample_rate=12345)


def test_api_key_required(monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.plugins.assemblyai import TTS

    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        TTS()
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "from-env")
    assert TTS()._opts.api_key == "from-env"


def test_update_options_sets_each_field_on_its_own() -> None:
    from livekit.plugins.assemblyai import TTS

    tts = TTS(api_key="k", voice="aai-anna")
    tts.update_options(language="fr")  # the voice is kept: the server judges the pair
    assert (tts._opts.voice, tts._opts.language) == ("aai-anna", "french")
    tts.update_options(voice="aai-montgomery")
    assert (tts._opts.voice, tts._opts.language) == ("aai-montgomery", "french")


def test_split_request_text() -> None:
    from livekit.plugins.assemblyai.tts import _MAX_REQUEST_CHARS, _split_request_text

    assert _split_request_text("  hello there  ") == ["hello there"]
    assert _split_request_text("   ") == []

    words = " ".join(["word"] * 1000)  # 4999 chars
    pieces = _split_request_text(words)
    assert all(len(p) <= _MAX_REQUEST_CHARS for p in pieces)
    assert " ".join(pieces) == words

    # a long run without spaces is sent whole: the server speaks it
    blob = "é" * 85
    assert _split_request_text(f"The digest is {blob}.") == [f"The digest is {blob}."]

    # text written without spaces is cut at the limit, in code points
    chinese = "我用拍照。" * 900  # 4500 chars
    pieces = _split_request_text(chinese)
    assert [len(p) for p in pieces] == [_MAX_REQUEST_CHARS, _MAX_REQUEST_CHARS, 500]
    assert "".join(pieces) == chinese

    # any whitespace is a place to cut, not just a space
    lines = "\n".join(["w" * 39] * 100)
    pieces = _split_request_text(lines)
    assert len(pieces) > 1
    assert all(len(p) <= _MAX_REQUEST_CHARS for p in pieces)
    assert [len(run) for p in pieces for run in p.split()] == [39] * 100


@pytest.mark.parametrize(
    ("text", "units", "expected"),
    [
        # space-separated text: each word with the space after it, as before
        (
            "Hi, thanks for calling.",
            ["Hi,", "thanks", "for", "calling."],
            ["Hi, ", "thanks ", "for ", "calling. "],
        ),
        # Chinese and Japanese: units cut inside a run without spaces, which stays unspaced
        (
            "我用iPhone15拍照。",
            ["我", "用", "iPhone15", "拍", "照。"],
            ["我", "用", "iPhone15", "拍", "照。"],
        ),
        (
            "今日は 晴れ",
            ["今", "日", "は", "晴", "れ"],
            ["今", "日", "は ", "晴", "れ"],
        ),
        # the spacing of the text sent is kept
        ("one  two\nthree", ["one", "two", "three"], ["one  ", "two\n", "three "]),
        # text the units leave out at the end stays with the last one
        ("one two three", ["one", "two"], ["one ", "two three "]),
        # a unit that is not in the text: it and the rest each get a space, as the server sent
        ("one two three", ["one", "too", "three"], ["one ", "too ", "three "]),
        # ... also right after a unit that ends inside a token
        (
            "Hi, thanks for calling.",
            ["Hi", "thanks", "for", "calling"],
            ["Hi ", "thanks ", "for ", "calling "],
        ),
        ("anything", [], []),
    ],
    ids=[
        "english",
        "chinese",
        "japanese",
        "spacing",
        "remainder",
        "mismatch",
        "mismatch-mid-token",
        "no-units",
    ],
)
def test_word_texts_are_sliced_from_the_request(
    text: str, units: list[str], expected: list[str]
) -> None:
    from livekit.plugins.assemblyai.tts import _request_separator, _word_texts

    assert _word_texts(text, units, _request_separator(text)) == expected


def test_word_texts_end_with_the_separator() -> None:
    from livekit.plugins.assemblyai.tts import _word_texts

    assert _word_texts("你好。", ["你", "好。"], " ") == ["你", "好。 "]
    assert _word_texts("Hello.", ["Hello."], "\n") == ["Hello.\n"]


@pytest.mark.parametrize(
    ("text", "separator"),
    [
        ("Hello.", " "),
        ('He said "hi."', " "),
        ("你好。", ""),
        # trailing punctuation doesn't decide, the last letter or digit does
        ("他说：“好的，我们明天见。”", ""),
        ("好的……", ""),
        ("ありがとうございます!また来てね?", ""),
        # CJK punctuation decides on its own
        ("我用iPhone15。", ""),
        ("Hello」", ""),
        ("...", " "),
    ],
)
def test_request_separator(text: str, separator: str) -> None:
    from livekit.plugins.assemblyai.tts import _request_separator

    assert _request_separator(text) == separator


@pytest.mark.parametrize(
    ("text", "units"),
    [
        # as the service returned them live
        (
            "「はい」「……」と彼は言った。",
            ["「は", "い」「……」", "と", "彼", "は", "言", "っ", "た。"],
        ),
        ("気温は3.5度です。", ["気", "温", "は", "3.5", "度", "で", "す。"]),
        ("我用iPhone15拍照。", ["我", "用", "iPhone15", "拍", "照。"]),
        ("你好。「Your", ["你", "好。", "「Your"]),
    ],
)
def test_fake_word_units(text: str, units: list[str]) -> None:
    lang = "japanese" if re.search("[\u3040-\u30ff]", text) else "chinese"
    assert _word_units(text, lang) == units
    assert "".join(units) == "".join(text.split())


# --- streaming -------------------------------------------------------------------------


async def test_stream_sends_one_request_per_sentence() -> None:
    async with _FakeServer() as srv:
        tts = _make_tts(srv, voice="aai-anna", language="en")
        audio, timed, segments = await _speak(
            tts, ["Hi, thanks for ", "calling. How can I ", "help you today?"]
        )
        await tts.aclose()

    session = srv.sessions[0]
    assert session.authorization == "test-key"  # raw key, no "Bearer"
    # no model_id: the server runs its default model
    assert session.params == {
        "voice_id": "aai-anna",
        "language": "english",
        "sample_rate": "24000",
        "encoding": "pcm_s16le",
        "word_timestamps": "true",
    }

    generates = [f["text"] for f in srv.frames("Generate")]
    assert generates == ["Hi, thanks for calling.", "How can I help you today?"]
    assert len(srv.frames("Flush")) == 2

    expected = b"".join(srv.audio_by_request)
    assert _strip_padding(audio, len(expected)) == expected
    assert len(segments) == 1

    # word timings are moved from the session timeline onto the segment's own audio
    assert [str(t) for t in timed] == [
        *("Hi, ", "thanks ", "for ", "calling. "),
        *("How ", "can ", "I ", "help ", "you ", "today? "),
    ]
    starts = [w.start_time for w in timed]
    assert starts == sorted(starts)
    assert starts[0] == pytest.approx(0.0)
    second_request_start = srv.frames_per_request * 0.08
    assert timed[4].start_time == pytest.approx(second_request_start)  # "How"
    assert timed[-1].end_time == pytest.approx(2 * second_request_start)


async def test_connection_is_reused_and_stale_frames_are_dropped() -> None:
    async with _FakeServer() as srv:
        tts = _make_tts(srv)
        audio1, timed1, _ = await _speak(tts, ["First reply here."])
        audio2, timed2, _ = await _speak(tts, ["Second reply here."])
        await tts.aclose()

    assert len(srv.sessions) == 1
    assert srv.frames("Cancel") == []  # nothing was outstanding
    first, second = srv.audio_by_request
    assert _strip_padding(audio1, len(first)) == first
    assert _strip_padding(audio2, len(second)) == second
    assert "".join(timed1) == "First reply here. "
    assert "".join(timed2) == "Second reply here. "
    # the second stream's timings are relative to its own audio, not the session's
    assert timed2[0].start_time == pytest.approx(0.0)


FLUSH_ID_MODELS = pytest.mark.parametrize("flush_id_model", ["live", "documented"])


@FLUSH_ID_MODELS
async def test_interrupted_stream_cancels_and_frees_the_socket(flush_id_model: str) -> None:
    async with _FakeServer(
        frames_per_request=40, frame_delay=0.01, flush_id_model=flush_id_model
    ) as srv:
        tts = _make_tts(srv)
        stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5))
        stream.push_text("This reply gets interrupted by the user.")
        stream.end_input()
        async for _ in stream:
            break  # first audio arrived; barge in
        await stream.aclose()

        srv.frames_per_request = 2
        srv.frame_delay = 0.0
        audio, timed, _ = await _speak(tts, ["After the interruption."])
        await tts.aclose()

    assert len(srv.sessions) == 1, "the socket should go back to the pool after Cancel"
    assert len(srv.frames("Cancel")) == 1
    # no tail of the cancelled request may leak into the next reply
    expected = srv.audio_by_request[-1]
    assert _strip_padding(audio, len(expected)) == expected
    assert "".join(timed) == "After the interruption. "


async def test_missing_word_timestamps_fall_back_to_sentence_timing() -> None:
    async with _FakeServer(drop_word_timestamps=True) as srv:
        tts = _make_tts(srv)
        _, timed, _ = await _speak(
            tts, ["The first sentence is right here. The second one is over there."]
        )
        await tts.aclose()

    assert [str(t) for t in timed] == [
        "The first sentence is right here. ",
        "The second one is over there. ",
    ]
    assert timed[0].start_time == pytest.approx(0.0)
    assert timed[1].start_time == pytest.approx(srv.frames_per_request * 0.08)


async def test_one_missing_word_timestamps_keeps_transcript_order() -> None:
    async with _FakeServer(drop_word_timestamps={0}) as srv:
        tts = _make_tts(srv)
        _, timed, _ = await _speak(
            tts, ["The first sentence is right here. The second one is over there."]
        )
        await tts.aclose()

    assert [str(t) for t in timed] == [
        "The first sentence is right here. ",
        *(f"{w} " for w in "The second one is over there.".split()),
    ]
    starts = [w.start_time for w in timed]
    assert starts == sorted(starts)


EARLIER_NAMES = pytest.mark.parametrize(
    "legacy_names", [False, True], ids=["word_timestamps", "word_boundaries"]
)


@EARLIER_NAMES
async def test_word_timings_under_either_name(
    legacy_names: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """A server that predates `word_timestamps` sends the same timings under the earlier
    names: WordBoundaries frames, and `word_boundaries` in Begin."""
    async with _FakeServer(legacy_names=legacy_names) as srv:
        tts = _make_tts(srv)
        with caplog.at_level(logging.WARNING):
            _, timed, _ = await _speak(tts, ["The first sentence. The second one."])
        await tts.aclose()

    session = srv.sessions[0]
    assert session.params["word_timestamps"] == "true"
    assert "word_boundaries" not in session.params
    assert session.word_timings_frame == ("WordBoundaries" if legacy_names else "WordTimestamps")
    # one entry per word: the frames' timings, not the per-sentence fallback
    assert [str(t) for t in timed] == ["The ", "first ", "sentence. ", "The ", "second ", "one. "]
    assert "cannot supply word timings" not in caplog.text


@EARLIER_NAMES
async def test_session_without_word_timestamps_paces_per_sentence(
    legacy_names: bool, caplog: pytest.LogCaptureFixture
) -> None:
    async with _FakeServer(word_timestamps=False, legacy_names=legacy_names) as srv:
        tts = _make_tts(srv)
        with caplog.at_level(logging.WARNING):
            _, timed, _ = await _speak(
                tts, ["The first sentence is right here. The second one is over there."]
            )
        await tts.aclose()

    assert [str(t) for t in timed] == [
        "The first sentence is right here. ",
        "The second one is over there. ",
    ]
    assert "cannot supply word timings" in caplog.text


@EARLIER_NAMES
async def test_word_timestamps_disabled(legacy_names: bool) -> None:
    async with _FakeServer(legacy_names=legacy_names) as srv:
        tts = _make_tts(srv, word_timestamps=False)
        assert tts.capabilities.aligned_transcript is False
        _, timed, _ = await _speak(tts, ["Nothing timed here."])
        await tts.aclose()

    assert srv.sessions[0].params["word_timestamps"] == "false"
    # a server that predates the parameter ignores it and sends timings anyway
    assert srv.sessions[0].word_timings_frame == ("WordBoundaries" if legacy_names else None)
    assert timed == []


async def test_synthesize() -> None:
    async with _FakeServer() as srv:
        tts = _make_tts(srv)
        frame = await tts.synthesize("A one-shot synthesis.").collect()
        await tts.aclose()

    assert frame.sample_rate == SAMPLE_RATE
    expected = srv.audio_by_request[0]
    assert _strip_padding(frame.data.tobytes(), len(expected)) == expected


async def test_long_sentence_is_split_into_requests() -> None:
    from livekit.plugins.assemblyai.tts import _MAX_REQUEST_CHARS

    text = " ".join(["word"] * 900) + "."  # one 4500-char "sentence"
    async with _FakeServer(frames_per_request=1) as srv:
        tts = _make_tts(srv)
        await _speak(tts, [text])
        await tts.aclose()

    generates = [f["text"] for f in srv.frames("Generate")]
    assert len(generates) == 3
    assert all(len(g) <= _MAX_REQUEST_CHARS for g in generates)
    assert len(srv.frames("Flush")) == 3


async def test_update_options_opens_a_new_session() -> None:
    async with _FakeServer() as srv:
        tts = _make_tts(srv)
        await _speak(tts, ["Hello."])
        tts.update_options(voice="aai-paul", language="it")
        await _speak(tts, ["Ciao."])
        await tts.aclose()

    assert [(s.params.get("voice_id"), s.params.get("language")) for s in srv.sessions] == [
        (MONTGOMERY, None),
        ("aai-paul", "italian"),
    ]


async def test_voice_and_model_are_sent_at_connect() -> None:
    async with _FakeServer() as srv:
        tts = _make_tts(srv, voice="clone", model="some-model")
        await _speak(tts, ["Hello."])
        tts.update_options(voice="aai-jane", model="assemblyai-tts-1")
        await _speak(tts, ["Hello again."])
        tts.update_options(model=None)
        await _speak(tts, ["And again."])
        await tts.aclose()

    keys = ("voice", "voice_id", "language", "model_id")
    assert [tuple(s.params.get(k) for k in keys) for s in srv.sessions] == [
        (None, "clone", None, "some-model"),
        (None, "aai-jane", None, "assemblyai-tts-1"),
        (None, "aai-jane", None, None),
    ]


async def test_model_is_left_to_the_server_unless_set() -> None:
    async with _FakeServer() as srv:
        tts = _make_tts(srv, language="ja")
        assert tts.model == "assemblyai-tts-1-1"  # the default, before any Begin
        await _speak(tts, ["こんにちは。"])
        # the server ran its default model and named it in Begin
        assert tts.model == "assemblyai-tts-1-1"

        tts.update_options(language="es", model="assemblyai-tts-1")
        # the previous session's model, until a session opens with the new options
        assert tts.model == "assemblyai-tts-1-1"
        await _speak(tts, ["Hola."])
        assert tts.model == "assemblyai-tts-1"

        tts.update_options(model="latest")
        await _speak(tts, ["Hola otra vez."])
        assert tts.model == "assemblyai-tts-1-1"  # the alias, as the server resolved it

        tts.update_options(model=None)
        await _speak(tts, ["Hola de nuevo."])
        assert tts.model == "assemblyai-tts-1-1"
        await tts.aclose()

    assert [s.params.get("model_id") for s in srv.sessions] == [
        None,
        "assemblyai-tts-1",
        "latest",
        None,
    ]


async def test_a_reply_keeps_the_model_of_its_session_after_update_options() -> None:
    async with _FakeServer(frame_delay=0.05) as srv:
        tts = _make_tts(srv)
        models: list[str] = []
        tts.on("metrics_collected", lambda m: models.append(m.metadata.model_name))
        async with tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5)) as s:
            s.push_text("Hello there.")
            s.end_input()
            events = s.__aiter__()
            await asyncio.wait_for(events.__anext__(), 5)  # speaking
            # the next session may run another model; this reply finishes on its own
            tts.update_options(language="es")
            async for _ in events:
                pass
        await asyncio.sleep(0.05)
        await tts.aclose()

    assert models == [DEFAULT_MODEL]


async def test_model_not_taken_from_a_session_opened_before_update_options() -> None:
    async with _FakeServer(begin_delay=0.5) as srv:
        tts = _make_tts(srv)
        tts.prewarm()
        await asyncio.sleep(0.2)  # still waiting for Begin
        tts.update_options(model="assemblyai-tts-1")
        await asyncio.sleep(0.6)
        # Begin named the server's default, for the options before the update
        assert tts.model == "assemblyai-tts-1"
        await tts.aclose()


async def test_language_without_voice_gets_the_languages_default_voice() -> None:
    async with _FakeServer() as srv:
        tts = _make_tts(srv)  # neither set: Montgomery
        await _speak(tts, ["Hello."])
        tts.update_options(language="ja")  # the server picks the language's voice
        await _speak(tts, ["こんにちは。"])
        tts.update_options(voice="aai-anna")  # a voice that is set is always sent
        await _speak(tts, ["こんにちは。"])
        tts.update_options(voice=None, language=None)
        await _speak(tts, ["Hello again."])
        await tts.aclose()

    assert [(s.params.get("voice_id"), s.params.get("language")) for s in srv.sessions] == [
        (MONTGOMERY, None),
        (None, "japanese"),
        ("aai-anna", "japanese"),
        (MONTGOMERY, None),
    ]


@pytest.mark.parametrize(
    ("language", "sentences"),
    [
        (
            "ja",
            [
                "今日はいい天気ですね。",
                "東京タワーに行きました！",
            ],
        ),
        (
            "zh",
            [
                "我用iPhone15拍照。",
                "「你好」，他说。",
            ],
        ),
        (
            "yue",
            [
                "我哋今日去飲茶。",
                "「你好」，佢話。",
            ],
        ),
    ],
)
async def test_cjk_aligned_transcript_is_not_spaced(language: str, sentences: list[str]) -> None:
    from livekit.agents import tokenize

    async with _FakeServer() as srv:
        tts = _make_tts(
            srv,
            language=language,
            # splits at every sentence end, so each sentence is a request of its own
            tokenizer=tokenize.blingfire.SentenceTokenizer(min_sentence_len=1),
        )
        _, timed, _ = await _speak(tts, ["".join(sentences)])
        await tts.aclose()

    assert [f["text"] for f in srv.frames("Generate")] == sentences
    # one entry per unit, sliced from the text: no space after a character or a sentence
    api_language = srv.sessions[0].params["language"]
    assert [str(t) for t in timed] == [u for s in sentences for u in _word_units(s, api_language)]
    assert "".join(timed) == "".join(sentences)
    starts = [t.start_time for t in timed]
    assert starts == sorted(starts)


async def test_cjk_transcript_without_word_timings_is_not_spaced() -> None:
    from livekit.agents import tokenize

    sentences = ["我用iPhone15拍照。", "你好，世界！"]
    async with _FakeServer(drop_word_timestamps=True) as srv:
        tts = _make_tts(
            srv, language="zh", tokenizer=tokenize.blingfire.SentenceTokenizer(min_sentence_len=1)
        )
        _, timed, _ = await _speak(tts, ["".join(sentences)])
        await tts.aclose()

    assert [str(t) for t in timed] == sentences


@pytest.mark.parametrize("drop_word_timestamps", [False, True], ids=["timed", "untimed"])
@pytest.mark.parametrize(
    ("language", "text", "transcript"),
    [
        # a bilingual reply: the line breaks between its sentences are kept
        (
            "zh",
            "您的订单已经确认。\n明天就会送达。\nYour order is confirmed.\n请留意配送通知。",
            None,
        ),
        # a sentence that starts with a digit or a quote: what the text has between them
        ("ja", "ご予約ありがとうございます。12時にお越しください。", None),
        ("zh", "你好。「Your order is confirmed.」好的。", None),
        ("zh", "你好。 「Your order is confirmed.」 好的。", None),
        # spacing kept as written; at the end of the input, a space after a spaced
        # script, as before
        ("en", "Hi, thanks for calling.  How can I help you today?", "{} "),
    ],
    ids=["mixed-lines", "ja-digit", "zh-quote", "zh-quote-spaced", "english"],
)
async def test_transcript_keeps_the_input_spacing(
    language: str, text: str, transcript: str | None, drop_word_timestamps: bool
) -> None:
    from livekit.agents import tokenize

    async with _FakeServer(drop_word_timestamps=drop_word_timestamps) as srv:
        tts = _make_tts(
            srv,
            language=language,
            # splits at every sentence end, so each sentence is a request of its own
            tokenizer=tokenize.blingfire.SentenceTokenizer(min_sentence_len=1),
        )
        _, timed, _ = await _speak(tts, [text])
        await tts.aclose()

    assert len(srv.frames("Generate")) > 1  # one request per sentence
    assert "".join(timed) == (transcript or "{}").format(text)


@pytest.mark.parametrize("drop_word_timestamps", [False, True], ids=["timed", "untimed"])
async def test_transcript_drops_the_space_the_tokenizer_joins_sentences_with(
    drop_word_timestamps: bool,
) -> None:
    from livekit.agents import tokenize

    async with _FakeServer(drop_word_timestamps=drop_word_timestamps) as srv:
        tts = _make_tts(
            srv, language="zh", tokenizer=tokenize.blingfire.SentenceTokenizer(min_sentence_len=1)
        )
        # shorter than the tokenizer's context: both sentences come out at the end of the
        # input, joined with a space
        _, timed, _ = await _speak(tts, ["你好。世界。"])
        await tts.aclose()

    # the request sent has whitespace the input doesn't (the tokenizer's join)
    sent = "".join(f["text"] for f in srv.frames("Generate"))
    assert sent != "你好。世界。" and "".join(sent.split()) == "你好。世界。"
    assert "".join(timed) == "你好。世界。"


class _EagerTokenizer:
    """A sentence tokenizer that emits a sentence as soon as its end is pushed, before
    any text after it arrives (LiveKit's own tokenizers wait for the next sentence)."""

    def stream(self, *, language: str | None = None):  # noqa: ANN201
        from livekit.agents import tokenize

        class _Stream(tokenize.SentenceStream):
            def __init__(self) -> None:
                super().__init__()
                self._buf = ""

            def push_text(self, text: str) -> None:
                self._buf += text
                while (m := re.search(r"[.?!。？！]", self._buf)) is not None:
                    sentence, self._buf = self._buf[: m.end()].strip(), self._buf[m.end() :]
                    if sentence:
                        self._event_ch.send_nowait(tokenize.TokenData(token=sentence))

            def flush(self) -> None:
                if self._buf.strip():
                    self._event_ch.send_nowait(tokenize.TokenData(token=self._buf.strip()))
                self._buf = ""

            def end_input(self) -> None:
                self.flush()
                self._event_ch.close()

            async def aclose(self) -> None:
                self._event_ch.close()

        return _Stream()


@pytest.mark.parametrize(
    ("language", "chunks"),
    [
        ("zh", ["你好。", " Hello there.", " 世界。"]),
        ("en", ["Hello there.", "\nHow are you?", "\nFine."]),
    ],
    ids=["mixed", "english"],
)
async def test_transcript_spacing_does_not_depend_on_when_text_arrives(
    language: str, chunks: list[str]
) -> None:
    # with word timings, a sentence's transcript is pushed as soon as they arrive, which
    # here is before the text after it (without them, transcripts wait for the end)
    async with _FakeServer() as srv:
        tts = _make_tts(srv, language=language, tokenizer=_EagerTokenizer())
        timed: list[Any] = []
        async with tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5)) as s:
            events = s.__aiter__()
            for chunk in chunks[:-1]:
                s.push_text(chunk)
                # wait for this sentence's transcript before pushing the text after it
                pushed = len(timed)
                while len(timed) == pushed:
                    ev = await asyncio.wait_for(events.__anext__(), 5)
                    timed.extend(ev.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, []))
            s.push_text(chunks[-1])
            s.end_input()
            async for ev in events:
                timed.extend(ev.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, []))
        await tts.aclose()

    from livekit.plugins.assemblyai.tts import _request_separator

    # the whitespace between the sentences as written, whenever it arrived
    assert "".join(timed) == "".join(chunks) + _request_separator(chunks[-1])


async def _speak_eagerly(
    tts,  # noqa: ANN001
    chunks: list[str],
    *,
    wait_after: set[int],
    flush_first: bool = False,
) -> str:
    """Push `chunks`, waiting for a transcript after each index in `wait_after`; returns
    the transcript."""
    timed: list[Any] = []
    async with tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5)) as s:
        events = s.__aiter__()
        if flush_first:
            s.flush()
        for i, chunk in enumerate(chunks):
            s.push_text(chunk)
            if i in wait_after:
                pushed = len(timed)
                while len(timed) == pushed:
                    ev = await asyncio.wait_for(events.__anext__(), 5)
                    timed.extend(ev.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, []))
        s.end_input()
        async for ev in events:
            timed.extend(ev.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, []))
    return "".join(timed)


async def test_whitespace_after_the_last_request_ends_the_transcript() -> None:
    async with _FakeServer() as srv:
        tts = _make_tts(srv, tokenizer=_EagerTokenizer())
        # the line break arrives after the sentence's transcript, and nothing follows it
        transcript = await _speak_eagerly(tts, ["Hello there.", "\n"], wait_after={0})
        await tts.aclose()

    assert transcript == "Hello there. "  # as at the end of the input


async def test_whitespace_owed_skips_a_request_without_audio() -> None:
    async with _FakeServer(silent_texts=frozenset({"."})) as srv:
        tts = _make_tts(srv, tokenizer=_EagerTokenizer())
        transcript = await _speak_eagerly(
            tts, ["Hello there.", " .", " How are you?"], wait_after={0}
        )
        await tts.aclose()

    # "." has no audio and so no transcript; the space owed after the first sentence
    # still goes before the next transcript pushed
    assert transcript == "Hello there. How are you? "


@pytest.mark.parametrize(
    ("language", "chunks"),
    [
        ("zh", ["你好。", " Hello there.", " 世界。"]),
        ("en", ["Hello there.", "\n\nHow are you?"]),
    ],
    ids=["mixed", "english"],
)
async def test_flush_before_any_text_does_not_end_the_input(
    language: str, chunks: list[str]
) -> None:
    async with _FakeServer() as srv:
        tts = _make_tts(srv, language=language, tokenizer=_EagerTokenizer())
        transcript = await _speak_eagerly(
            tts, chunks, wait_after=set(range(len(chunks) - 1)), flush_first=True
        )
        await tts.aclose()

    from livekit.plugins.assemblyai.tts import _request_separator

    assert transcript == "".join(chunks) + _request_separator(chunks[-1])


@pytest.mark.parametrize("drop_word_timestamps", [False, True], ids=["timed", "untimed"])
async def test_transcript_falls_back_to_the_text_sent_when_the_tokenizer_rewrites_it(
    drop_word_timestamps: bool, caplog: pytest.LogCaptureFixture
) -> None:
    from livekit.agents import tokenize
    from livekit.agents.tokenize import blingfire, token_stream

    class _Rewriting(tokenize.SentenceTokenizer):
        def tokenize(self, text: str, *, language: str | None = None) -> list[str]:
            raise NotImplementedError

        def stream(self, *, language: str | None = None) -> tokenize.SentenceStream:
            def split(text: str) -> list[tuple[str, int, int]]:
                return [
                    (s.replace("&", "and"), a, b) for s, a, b in blingfire._split_sentences(text, 1)
                ]

            return token_stream.BufferedSentenceStream(
                tokenizer=split, min_token_len=1, min_ctx_len=1
            )

    async with _FakeServer(drop_word_timestamps=drop_word_timestamps) as srv:
        tts = _make_tts(srv, language="zh", tokenizer=_Rewriting())
        with caplog.at_level(logging.DEBUG, logger="livekit.plugins.assemblyai"):
            _, timed, _ = await _speak(tts, ["你好。\nTom & Jerry.\n世界。\nBye."])
        await tts.aclose()

    # the first request keeps the input's spacing; from the rewritten one on, each is its
    # own text, followed by a space unless it ends in a script written without spaces
    assert "".join(timed) == "你好。\nTom and Jerry. 世界。Bye. "
    assert sum("changed the text" in r.getMessage() for r in caplog.records) == 1


def test_input_text_locates_requests() -> None:
    from livekit.plugins.assemblyai.tts import _InputText

    source = _InputText()
    source.push("Hello  there.\nHow ")
    source.push("are you?")
    # whitespace differs, characters match in order
    assert source.locate("Hello there.") == (0, 13)
    assert source.separator_after(13) == "\n"
    assert source.locate("How are you?") == (14, 26)
    assert source.separator_after(26) is None  # nothing follows yet
    source.push("  Fine.")
    assert source.separator_after(26) == "  "
    assert source.locate("   ") is None  # nothing to locate


def test_input_text_gives_up_after_a_mismatch() -> None:
    from livekit.plugins.assemblyai.tts import _InputText

    source = _InputText()
    source.push("Hello there. How are you?")
    # a tokenizer that changes more than whitespace
    assert source.locate("HELLO there.") is None
    # it stays off: the position in the input is no longer known
    assert source.locate("How are you?") is None


async def test_socket_closed_while_idle_is_replaced() -> None:
    async with _FakeServer() as srv:
        tts = _make_tts(srv)
        await _speak(tts, ["Hello."])
        # the server ends the idle session (inactivity timeout, expiry, network drop)
        ws = srv.sessions[0].ws
        assert ws is not None
        await ws.send_json(
            _error(
                3008,
                "Session reached its maximum duration; open a new connection to continue",
                error_type="session_expired",
                retryable=True,
            )
        )
        await ws.close(code=3008)
        await asyncio.sleep(0.05)
        audio, _, _ = await _speak(tts, ["Still here."])
        await tts.aclose()

    assert len(srv.sessions) == 2
    assert audio


async def test_socket_lost_without_a_close_is_replaced_while_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply that got a dead socket would wait for its timeout in silence."""
    monitor = functools.partial(utils.aio.WebSocketMonitor, liveness_timeout=0.1)
    monkeypatch.setattr(utils.aio, "WebSocketMonitor", monitor)
    async with _FakeServer(answer_pings=False) as srv:
        tts = _make_tts(srv)
        await _speak(tts, ["Hello."])
        await asyncio.sleep(0.15)
        await _speak(tts, ["Still here."])
        await tts.aclose()

    assert len(srv.sessions) == 2


@pytest.mark.parametrize("frame", ["ping", "pong"])
async def test_control_frame_before_begin_does_not_fail_the_connection(
    frame: Literal["ping", "pong"],
) -> None:
    async with _FakeServer(before_begin=[frame]) as srv:
        tts = _make_tts(srv)
        audio, _, _ = await _speak(tts, ["Hello."])
        await tts.aclose()

    assert audio
    assert len(srv.sessions) == 1


async def test_pings_before_begin_do_not_extend_the_timeout() -> None:
    async with _FakeServer(before_begin=["ping"] * 10, begin_delay=0.1) as srv:
        tts = _make_tts(srv)
        with pytest.raises(APIConnectionError, match="timed out waiting for AssemblyAI TTS Begin"):
            await tts._connect(timeout=0.5)
        await tts.aclose()


@FLUSH_ID_MODELS
async def test_next_holder_waits_for_cancelled_and_drops_the_tail(flush_id_model: str) -> None:
    """A reply that starts while the previous one's Cancel is unanswered gets none of its tail."""
    async with _FakeServer(
        frames_per_request=40,
        frame_delay=0.01,
        tail_frames_after_cancel=3,
        cancelled_delay=0.2,
        flush_id_model=flush_id_model,
    ) as srv:
        tts = _make_tts(srv)
        stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5))
        stream.push_text("This reply gets interrupted by the user.")
        stream.end_input()
        async for _ in stream:
            break
        await stream.aclose()

        (conn,) = tts._pool._available
        assert conn._cancels_pending == 1

        srv.frames_per_request = 2
        srv.frame_delay = 0.0
        audio, timed, _ = await _speak(tts, ["After the interruption."])
        await tts.aclose()

    assert len(srv.sessions) == 1
    expected = srv.audio_by_request[-1]
    assert _strip_padding(audio, len(expected)) == expected
    assert "".join(timed) == "After the interruption. "
    # re-anchored although the session timeline holds the cancelled audio and its tail
    assert timed[0].start_time == pytest.approx(0.0)


@FLUSH_ID_MODELS
async def test_second_interrupt_before_the_first_cancelled(flush_id_model: str) -> None:
    """A reply interrupted before it heard anything adds a Cancel; the next one waits for both."""
    async with _FakeServer(
        frames_per_request=40,
        frame_delay=0.01,
        cancelled_delay=0.3,
        flush_id_model=flush_id_model,
    ) as srv:
        tts = _make_tts(srv)
        stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5))
        stream.push_text("The first reply gets interrupted.")
        stream.end_input()
        async for _ in stream:
            break
        await stream.aclose()

        # still waiting for the first Cancelled: this reply hears nothing and is cut too
        stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5))
        stream.push_text("The second reply never gets a word in.")
        stream.end_input()
        await asyncio.sleep(0.1)
        await stream.aclose()

        srv.frames_per_request = 2
        srv.frame_delay = 0.0
        srv.cancelled_delay = 0.0
        audio, timed, _ = await _speak(tts, ["The third reply is heard."])
        await tts.aclose()

    assert len(srv.sessions) == 1
    assert len(srv.frames("Cancel")) == 2
    expected = srv.audio_by_request[-1]
    assert _strip_padding(audio, len(expected)) == expected
    assert "".join(timed) == "The third reply is heard. "


@FLUSH_ID_MODELS
async def test_word_timestamps_after_cancelled_are_dropped(flush_id_model: str) -> None:
    """Timings of a completed request that trail the Cancel don't reach the next reply."""
    async with _FakeServer(
        frames_per_request=10,
        frame_delay=0.03,
        word_timestamps_after_cancelled=True,
        flush_id_model=flush_id_model,
    ) as srv:
        tts = _make_tts(srv)
        stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5))
        stream.push_text("The first sentence finishes playing. The second one is cut off.")
        stream.end_input()
        received = 0
        async for ev in stream:
            received += len(ev.frame.data.tobytes())
            if received > 12 * FRAME_BYTES:  # well into the second request
                break
        await stream.aclose()

        srv.frames_per_request = 2
        srv.frame_delay = 0.0
        audio, timed, _ = await _speak(tts, ["A fresh reply."])
        await tts.aclose()

    assert len(srv.frames("Cancel")) == 1
    expected = srv.audio_by_request[-1]
    assert _strip_padding(audio, len(expected)) == expected
    assert "".join(timed) == "A fresh reply. "
    assert timed[0].start_time == pytest.approx(0.0)


@FLUSH_ID_MODELS
async def test_cancel_after_some_requests_completed(flush_id_model: str) -> None:
    """FlushDone(0) arrives, then a Cancel cuts request 1; the next reply's id is learned."""
    # request 1 runs until ~0.6s at the fake; the Cancel lands at ~0.4s
    async with _FakeServer(
        frames_per_request=10, frame_delay=0.03, flush_id_model=flush_id_model
    ) as srv:
        tts = _make_tts(srv)
        stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5))
        stream.push_text("The first sentence finishes playing. The second one is cut off.")
        stream.end_input()
        received = 0
        async for ev in stream:
            received += len(ev.frame.data.tobytes())
            if received > 12 * FRAME_BYTES:  # well into the second request
                break
        await stream.aclose()

        srv.frames_per_request = 2
        srv.frame_delay = 0.0
        audio, timed, _ = await _speak(tts, ["A fresh reply."])
        await tts.aclose()

    assert len(srv.frames("Cancel")) == 1
    expected = srv.audio_by_request[-1]
    assert _strip_padding(audio, len(expected)) == expected
    assert "".join(timed) == "A fresh reply. "


async def test_word_timings_arrive_while_waiting_for_more_text() -> None:
    """A sentence's trailing WordTimestamps are read during the pause before the next one."""
    async with _FakeServer() as srv:
        tts = _make_tts(srv)
        timed: list[Any] = []
        async with tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5)) as s:
            s.push_text("The first sentence. ")
            s.flush()  # the LLM pauses here; no more text yet

            async def until_the_sentence_is_timed() -> None:
                async for ev in s:
                    timed.extend(ev.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, []))
                    if "".join(timed) == "The first sentence. ":
                        return

            await asyncio.wait_for(until_the_sentence_is_timed(), 2)
            s.end_input()
        await tts.aclose()

    assert all(isinstance(t.start_time, float) for t in timed)
    assert len(timed) == 3  # one per word: the WordTimestamps, not the untimed fallback


async def test_word_timestamps_from_the_previous_stream_are_ignored(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The last request's timings outlast the grace and land in the next stream."""
    async with _FakeServer(late_word_timestamps=True, hold_late_word_timestamps=True) as srv:
        tts = _make_tts(srv)
        await _speak(tts, ["The first reply."])
        with caplog.at_level(logging.WARNING):
            _, timed, _ = await _speak(tts, ["The second reply."])
        await tts.aclose()

    assert len(srv.sessions) == 1
    assert "".join(timed) == "The second reply. "
    assert "unknown request" not in caplog.text


async def test_word_timestamps_trailing_the_next_requests_audio() -> None:
    async with _FakeServer(late_word_timestamps=True) as srv:
        tts = _make_tts(srv)
        _, timed, _ = await _speak(
            tts,
            ["The first sentence is right here. The second one is over there. And a third."],
        )
        await tts.aclose()

    assert "".join(timed) == (
        "The first sentence is right here. The second one is over there. And a third. "
    )
    starts = [w.start_time for w in timed]
    assert starts == sorted(starts)
    request_duration = srv.frames_per_request * 0.08
    assert timed[6].start_time == pytest.approx(request_duration)  # "The" of the second
    assert timed[-1].end_time == pytest.approx(3 * request_duration)


async def test_missing_word_timestamps_do_not_hold_back_audio() -> None:
    """Only the end-of-segment marker waits for timings; the audio itself is released."""
    async with _FakeServer(drop_word_timestamps=True) as srv:
        tts = _make_tts(srv)
        loop = asyncio.get_running_loop()
        stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5))
        t0 = loop.time()
        stream.push_text("A short reply that ends the turn.")
        stream.end_input()
        received = 0
        all_audio_at = None
        async for ev in stream:
            received += len(ev.frame.data.tobytes())
            if all_audio_at is None and received >= srv.frames_per_request * FRAME_BYTES:
                all_audio_at = loop.time() - t0
        await stream.aclose()
        await tts.aclose()

    from livekit.plugins.assemblyai.tts import _WORD_TIMESTAMPS_GRACE

    assert all_audio_at is not None
    assert all_audio_at < _WORD_TIMESTAMPS_GRACE / 2


async def test_interrupt_while_connecting_leaks_no_tasks() -> None:
    async with _FakeServer(begin_delay=0.3) as srv:
        tts = _make_tts(srv, text_pacing=True)
        for _ in range(3):
            stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5))
            stream.push_text("Interrupted before the session opens.")
            await asyncio.sleep(0.05)
            await stream.aclose()
        await tts.aclose()
        await asyncio.sleep(0)

    leaked = [
        t.get_name()
        for t in asyncio.all_tasks()
        if t is not asyncio.current_task()
        and not t.done()
        and ("StreamPacer" in repr(t.get_coro()) or "AssemblyAITTS" in t.get_name())
    ]
    assert leaked == []


# --- errors ----------------------------------------------------------------------------


async def test_rejected_credential_is_not_retried() -> None:
    async with _FakeServer(connect_error=_error(1008, "Unauthorized: Invalid API key")) as srv:
        tts = _make_tts(srv)
        with pytest.raises(APIStatusError) as exc_info:
            await _speak(tts, ["Hello."], max_retry=2)
        await tts.aclose()

    assert exc_info.value.status_code == 1008
    assert exc_info.value.retryable is False
    assert "Invalid API key" in str(exc_info.value)
    assert len(srv.sessions) == 1


async def test_unsupported_voice_error_after_begin() -> None:
    error = _error(
        3006, "Unsupported preset voice 'nobody'. Available on this connection: ['jane']."
    )
    async with _FakeServer(error_after_begin=error) as srv:
        tts = _make_tts(srv, voice="nobody")
        with pytest.raises(APIStatusError) as exc_info:
            await _speak(tts, ["Hello."], max_retry=2)
        await tts.aclose()

    assert exc_info.value.status_code == 3006
    assert exc_info.value.retryable is False
    assert len(srv.sessions) == 1


@pytest.mark.parametrize("model", [None, "assemblyai-tts-1-1"])
async def test_voice_not_paired_names_the_model_to_set(model: str | None) -> None:
    error = _error(
        3014,
        "Voice clone has no ready pairing with model assemblyai-tts-1-1.",
        error_type="voice_not_paired",
        retryable=False,
    )
    async with _FakeServer(connect_error=error) as srv:
        tts = _make_tts(srv, voice="clone", model=model)
        with pytest.raises(APIStatusError) as exc_info:
            await _speak(tts, ["Hello."], max_retry=2)
        await tts.aclose()

    assert exc_info.value.status_code == 3014
    assert exc_info.value.retryable is False
    # without a model, the session ran the default model, which an older clone isn't
    # ready on: the error says how to keep the model the plugin used before
    assert ('model="assemblyai-tts-1"' in str(exc_info.value)) is (model is None)
    assert len(srv.sessions) == 1


async def test_transient_error_is_retried_on_a_new_session() -> None:
    error = _error(3005, "The TTS service is temporarily unavailable; please reconnect and retry")
    async with _FakeServer(connect_error=error) as srv:
        tts = _make_tts(srv)
        with pytest.raises(APIStatusError) as exc_info:
            await _speak(tts, ["Hello."], max_retry=1)
        await tts.aclose()

    assert exc_info.value.retryable is True
    assert len(srv.sessions) == 2


@pytest.mark.parametrize(
    ("frame", "retryable"),
    [
        # servers that send only the code and the text
        (_error(3006, "Generate text is 2500 characters, over the 2000-character limit."), False),
        (_error(3010, "Input text rate exceeded"), False),
        (_error(3009, "Too many sessions opened for this account"), True),
        (_error(3012, "The requested voice was not found."), False),
        (_error(3014, "Voice v has no ready pairing with model m"), False),
        # the documented frame: `retryable` decides, whatever the code or text
        (_error(3006, "reworded", error_type="inactivity_timeout", retryable=True), True),
        (_error(3005, "The server is out of room", error_type="at_capacity", retryable=True), True),
        (
            _error(3011, "Audio consumption too slow", error_type="audio_backlog", retryable=False),
            False,
        ),
        (_error(4321, "A code added later", error_type="something_new", retryable=False), False),
    ],
)
def test_error_retryability(frame: dict[str, Any], retryable: bool) -> None:
    from livekit.plugins.assemblyai.tts import _error_from_frame

    err = _error_from_frame(frame, session_id="s")
    assert err.retryable is retryable
    assert err.request_id == "s"
    if "error_type" in frame:
        assert frame["error_type"] in err.message


async def test_retry_after_is_honoured_before_the_next_session() -> None:
    error = _error(
        3009,
        "Too many sessions opened for this account in the last minute (allowance 5 per minute); retry in 1 s.",
        error_type="rate_limited",
        retryable=True,
        retry_after_seconds=0.5,
    )
    async with _FakeServer(connect_error=error) as srv:
        tts = _make_tts(srv)
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        with pytest.raises(APIStatusError):
            await _speak(tts, ["Hello."], max_retry=1)
        elapsed = loop.time() - t0
        await tts.aclose()

    assert len(srv.sessions) == 2
    assert elapsed >= 0.5


async def test_retry_after_longer_than_the_timeout_ends_the_retries() -> None:
    error = _error(
        3009,
        "Too many sessions opened for this account in the last minute (allowance 5 per minute); retry in 30 s.",
        error_type="rate_limited",
        retryable=True,
        retry_after_seconds=30,
    )
    async with _FakeServer(connect_error=error) as srv:
        tts = _make_tts(srv)
        with pytest.raises(APIConnectionError) as exc_info:
            await _speak(tts, ["Hello."], max_retry=2)
        await tts.aclose()

    assert exc_info.value.retryable is False
    assert len(srv.sessions) == 1  # no session start spent on a retry that can't succeed


async def test_session_unusable_on_arrival_is_not_replaced_in_a_loop() -> None:
    async with _FakeServer(session_seconds=-1) as srv:  # already past its expires_at
        tts = _make_tts(srv)
        with pytest.raises(APIConnectionError, match="unusable as soon as it opened"):
            await _speak(tts, ["Hello."], max_retry=1)
        await tts.aclose()

    assert len(srv.sessions) == 2  # one per attempt


async def test_short_session_is_still_used() -> None:
    """A session shorter than twice the expiry margin (a capped token) is not discarded."""
    async with _FakeServer(session_seconds=60) as srv:
        tts = _make_tts(srv)
        audio, _, _ = await _speak(tts, ["Hello."])
        await tts.aclose()

    assert len(srv.sessions) == 1
    assert audio


async def test_long_unbroken_run_is_sent_whole() -> None:
    digest = "f" * 1900  # the server speaks a run this long, so it is not broken up
    async with _FakeServer(frames_per_request=1) as srv:
        tts = _make_tts(srv)
        await _speak(tts, [f"The digest is {digest}."])
        await tts.aclose()

    assert [f["text"] for f in srv.frames("Generate")] == [f"The digest is {digest}."]


async def test_error_mid_stream_is_raised_after_partial_audio() -> None:
    error = _error(3005, "The TTS service is temporarily unavailable; please reconnect and retry")
    async with _FakeServer(error_after_flush_dones=(1, error)) as srv:
        tts = _make_tts(srv)
        with pytest.raises(APIStatusError) as exc_info:
            await _speak(
                tts,
                ["The first sentence is right here. The second one is over there."],
                max_retry=2,
            )
        assert not tts._pool._available  # the failed session is not reused
        await tts.aclose()

    assert exc_info.value.status_code == 3005
    assert exc_info.value.retryable is True
    # audio already reached the user, so the framework does not retry
    assert len(srv.sessions) == 1
