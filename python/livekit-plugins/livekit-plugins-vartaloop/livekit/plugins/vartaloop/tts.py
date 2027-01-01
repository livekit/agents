# Copyright 2026 LiveKit, Inc.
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

"""Text-to-speech over the Vartaloop API.

Two paths, both 16-bit PCM mono at 24 kHz (16 or 8 kHz on request):

* :class:`ChunkedStream` (``synthesize()``): one ``POST /v1/tts`` per text, the chunked body is
  forwarded as it arrives.
* :class:`SynthesizeStream` (``stream()``): a pooled ``WS /v1/tts/stream`` connection. Every
  sentence the framework cuts is sent as its own utterance; the server queues them in order on the
  connection and streams the audio of each one back as binary frames, so sentence N+1 is
  synthesised while N is still playing.

The server answers with the first 80 ms frame as soon as it is decoded (tens of milliseconds on a
warm engine); nothing here waits for a whole utterance.
"""

from __future__ import annotations

import os
import weakref
from collections import deque
from dataclasses import dataclass, replace
from typing import Annotated, Literal, NotRequired, assert_never, get_args

from pydantic import Field, JsonValue
from typing_extensions import TypedDict  # the one pydantic reads on Python 3.11

from livekit.agents import APIConnectOptions, APIError, APIStatusError, http, tokenize, tts, utils
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from .log import logger
from .models import TTSDigits, TTSExpressions, TTSProfiles, TTSRomanHindi, TTSVoices
from .version import __version__

DEFAULT_BASE_URL = "https://api.vartaloop.ai"
MODEL = "narad"  # reported for telemetry; the voice picks the model on the server
DEFAULT_VOICE = "saanvi"
API_KEY_ENV = "VARTALOOP_API_KEY"
SAMPLE_RATE = 24000
# Output rates the API delivers; anything but 24000 is resampled on the server.
SAMPLE_RATES = (8000, 16000, 24000)
EXPRESSIONS: tuple[str, ...] = get_args(TTSExpressions)
# Voice ids of the expressive models: they take direction as tags in the text and refuse `style`.
_EXPRESSIVE_PREFIXES = ("hx6_", "hx_", "x_")
NUM_CHANNELS = 1
USER_AGENT = f"livekit-plugins-vartaloop/{__version__}"
REQUEST_ID_HEADER = "x-request-id"

# A pooled socket takes no new stream after this long, so one call cannot pin a connection.
_MAX_SESSION_DURATION = 300.0
# WebSocket pings, which also keep a socket open while it idles between turns in the pool.
_PING_INTERVAL = 20.0


def _has_speech(text: str) -> bool:
    """Whether ``text`` has something to say: the API answers 400 `nothing to say after
    normalisation` to an utterance of punctuation alone."""
    return any(c.isalnum() for c in text)


@dataclass
class _TTSOptions:
    voice: TTSVoices | str
    expression: TTSExpressions | str
    digits: TTSDigits | str
    speed: float | None
    temperature: float | None
    seed: int | None
    postfx: bool | None
    profile: TTSProfiles | str | None
    roman_hindi: TTSRomanHindi | str | None
    raw: bool
    sample_rate: int
    api_key: str
    base_url: str

    def http_url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def ws_url(self) -> str:
        return f"{self.base_url.replace('http', 'ws', 1)}/v1/tts/stream"

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "User-Agent": USER_AGENT}


def _check_options(o: _TTSOptions) -> None:
    if o.speed is not None and not 0.5 <= o.speed <= 2.0:
        raise ValueError("speed must be between 0.5 and 2.0")
    if o.temperature is not None and not 0.0 <= o.temperature <= 2.0:
        raise ValueError("temperature must be between 0 and 2")
    if o.digits not in ("auto", "hi", "mixed", "en"):
        raise ValueError("digits must be auto, hi, mixed or en")
    if o.profile is not None and o.profile not in ("default", "telephony"):
        raise ValueError("profile must be default or telephony")
    if o.roman_hindi is not None and o.roman_hindi not in ("auto", "off"):
        raise ValueError("roman_hindi must be auto or off")
    if o.expression not in EXPRESSIONS:
        # the API answers 400 `unknown style` for every request: refuse it up front
        raise ValueError(f"expression must be one of {', '.join(EXPRESSIONS)}")
    if o.expression != "neutral" and o.voice.startswith(_EXPRESSIVE_PREFIXES):
        logger.warning(
            "expression is not supported on expressive voices (hx6_, hx_, x_), it will play neutral"
        )


class _Utterance(TypedDict):
    """One utterance, as the REST body and as the socket's message."""

    text: str
    voice: str
    format: str
    request_id: str
    style: NotRequired[str]
    digits: NotRequired[str]
    speed: NotRequired[float]
    temperature: NotRequired[float]
    seed: NotRequired[int]
    postfx: NotRequired[bool]
    profile: NotRequired[str]
    roman_hindi: NotRequired[str]
    sample_rate: NotRequired[int]
    raw: NotRequired[bool]
    stream: NotRequired[bool]


def _utterance(opts: _TTSOptions, *, text: str, request_id: str) -> _Utterance:
    """The JSON of one utterance, shared by the REST and the WebSocket path.

    Only fields that differ from the server's defaults are sent, so the request log stays
    readable and the server's own default for anything unset keeps applying.
    """
    body = _Utterance(text=text, voice=opts.voice, format="pcm16", request_id=request_id)
    if (
        opts.expression
        and opts.expression != "neutral"
        and not opts.voice.startswith(_EXPRESSIVE_PREFIXES)
    ):
        # an expressive voice refuses `style` and plays neutral instead
        body["style"] = opts.expression
    if opts.digits:
        body["digits"] = opts.digits
    if opts.speed is not None:
        body["speed"] = opts.speed
    if opts.temperature is not None:
        body["temperature"] = opts.temperature
    if opts.seed is not None:
        body["seed"] = opts.seed
    if opts.postfx is not None:
        body["postfx"] = opts.postfx
    if opts.profile is not None and opts.profile != "default":
        body["profile"] = opts.profile
    if opts.roman_hindi is not None and opts.roman_hindi != "auto":
        body["roman_hindi"] = opts.roman_hindi
    if opts.sample_rate != SAMPLE_RATE:
        body["sample_rate"] = opts.sample_rate
    if opts.raw:
        body["raw"] = True
    return body


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        voice: TTSVoices | str = DEFAULT_VOICE,
        expression: TTSExpressions | str = "neutral",
        digits: TTSDigits | str = "auto",
        speed: float | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        postfx: bool | None = None,
        profile: TTSProfiles | str | None = None,
        roman_hindi: TTSRomanHindi | str | None = None,
        raw: bool = False,
        sample_rate: int = SAMPLE_RATE,
        base_url: str = DEFAULT_BASE_URL,
        http_session: http.HttpSession | None = None,
    ) -> None:
        """Create a new instance of Vartaloop TTS.

        See https://docs.vartaloop.ai/api/tts/ for the API this plugin speaks.

        Args:
            api_key (str, optional): The Vartaloop API key (``vt_live_…``). Read from the
                ``VARTALOOP_API_KEY`` environment variable when not given.
            voice (TTSVoices | str, optional): The voice id. Defaults to ``saanvi``. The voice
                decides the language and so the text normaliser: Hinglish text to a Hinglish voice,
                English text to an English one. ``GET /v1/voices`` lists the ids.
            expression (TTSExpressions | str, optional): Delivery of the voice: ``neutral``
                (default), ``excited``, ``sad`` or ``whisper``. A voice without that expression
                plays neutral; any other name is refused.
            digits (TTSDigits | str, optional): The language digits are read in for Hinglish
                voices: ``auto`` (default), ``hi``, ``mixed`` or ``en``.
            speed (float, optional): Speaking pace, 0.5 to 2.0; the pitch stays the same. Unset
                plays the voice's natural pace.
            temperature (float, optional): Sampling noise, 0 to 2 (server default 0.3).
            seed (int, optional): Fixes the sampling noise for reproducible output.
            postfx (bool, optional): The server's output chain (loudness to -16 LUFS, high-pass,
                true-peak limiter). Unset keeps the server default (on).
            profile (TTSProfiles | str, optional): ``default`` or ``telephony``; the latter shapes
                the audio for 8 kHz mu-law delivery.
            roman_hindi (TTSRomanHindi | str, optional): ``auto`` (server default) reads typed
                Roman Hindi ("aapka order kal aayega") as Hindi; ``off`` reads Latin words as
                written.
            raw (bool, optional): Skip the server's text normaliser (the text is already
                normalised). Defaults to False.
            sample_rate (int, optional): Output sample rate: 24000 (default, the model's own),
                16000 or 8000, resampled on the server.
            base_url (str, optional): The API base URL. Defaults to ``https://api.vartaloop.ai``.
            http_session (http.HttpSession | None, optional): An existing session to use for
                ``synthesize()`` and ``list_voices()``. If not provided, the job's shared session
                is used.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True, aligned_transcript=False),
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
        )
        vartaloop_api_key = api_key or os.environ.get(API_KEY_ENV)
        if not vartaloop_api_key:
            raise ValueError(
                "Vartaloop API key is required, either as argument or set"
                f" {API_KEY_ENV} environment variable"
            )
        if sample_rate not in SAMPLE_RATES:
            raise ValueError("sample_rate must be 24000, 16000 or 8000")

        self._opts = _TTSOptions(
            voice=voice,
            expression=expression,
            digits=digits,
            speed=speed,
            temperature=temperature,
            seed=seed,
            postfx=postfx,
            profile=profile,
            roman_hindi=roman_hindi,
            raw=raw,
            sample_rate=sample_rate,
            api_key=vartaloop_api_key,
            base_url=base_url.rstrip("/"),
        )
        _check_options(self._opts)

        self._session = http_session
        self._streams = weakref.WeakSet[SynthesizeStream]()
        self._mux = _Pool(self)

    @property
    def model(self) -> str:
        return MODEL

    @property
    def provider(self) -> str:
        return "vartaloop"

    def _ensure_session(self) -> http.HttpSession:
        if not self._session:
            self._session = http.http_session()
        # a refused request names the server's id for it
        return self._session.with_request_id(REQUEST_ID_HEADER)

    def prewarm(self) -> None:
        """Open the pooled WebSocket ahead of the first turn so the greeting does not pay the
        TCP + TLS handshake."""
        self._mux.prewarm()

    async def list_voices(self) -> list[dict[str, JsonValue]]:
        """``GET /v1/voices``: the voices this key may use, with ``language``, ``gender``,
        ``styles`` (the expressions a voice carries), ``speed`` and ``model``."""
        async with self._ensure_session().get(
            self._opts.http_url("/v1/voices"), headers=self._opts.headers()
        ) as resp:
            await resp.raise_for_status()
            data = await resp.json()
        voices = data.get("voices") if isinstance(data, dict) else None
        if not isinstance(voices, list):
            return []
        return [voice for voice in voices if isinstance(voice, dict)]

    def update_options(
        self,
        *,
        voice: NotGivenOr[TTSVoices | str] = NOT_GIVEN,
        expression: NotGivenOr[TTSExpressions | str] = NOT_GIVEN,
        digits: NotGivenOr[TTSDigits | str] = NOT_GIVEN,
        speed: NotGivenOr[float | None] = NOT_GIVEN,
        temperature: NotGivenOr[float | None] = NOT_GIVEN,
        seed: NotGivenOr[int | None] = NOT_GIVEN,
        postfx: NotGivenOr[bool | None] = NOT_GIVEN,
        profile: NotGivenOr[TTSProfiles | str | None] = NOT_GIVEN,
        roman_hindi: NotGivenOr[TTSRomanHindi | str | None] = NOT_GIVEN,
        raw: NotGivenOr[bool] = NOT_GIVEN,
        sentence_tokenizer: NotGivenOr[tokenize.SentenceTokenizer] = NOT_GIVEN,
        pacing: NotGivenOr[tts.SentenceStreamPacer | None] = NOT_GIVEN,
    ) -> None:
        """Update the TTS options.

        Every option travels in the body of each utterance, so a change applies from the next
        sentence on and the pooled WebSocket is kept. Options not given keep their value; an
        update that is refused changes nothing.

        Args:
            voice (TTSVoices | str, optional): The voice id.
            expression (TTSExpressions | str, optional): ``neutral``, ``excited``, ``sad``,
                ``whisper``.
            digits (TTSDigits | str, optional): ``auto``, ``hi``, ``mixed`` or ``en``.
            speed (float | None, optional): Pace 0.5 to 2.0; ``None`` returns to the voice's pace.
            temperature (float | None, optional): Sampling noise 0 to 2.
            seed (int | None, optional): Fixed sampling seed.
            postfx (bool | None, optional): The output chain on or off.
            profile (TTSProfiles | str | None, optional): ``default`` or ``telephony``.
            roman_hindi (TTSRomanHindi | str | None, optional): ``auto`` or ``off``.
            raw (bool, optional): Skip the normaliser.
            sentence_tokenizer (tokenize.SentenceTokenizer, optional): What splits the text into
                the utterances sent.
            pacing (tts.SentenceStreamPacer | None, optional): Holds later sentences until the
                audio plays out; ``None`` sends each as soon as it is split.
        """
        with self._updating_options(sentence_tokenizer=sentence_tokenizer, pacing=pacing):
            opts = replace(self._opts)
            if is_given(voice):
                opts.voice = voice
            if is_given(expression):
                opts.expression = expression
            if is_given(digits):
                opts.digits = digits
            if is_given(speed):
                opts.speed = speed
            if is_given(temperature):
                opts.temperature = temperature
            if is_given(seed):
                opts.seed = seed
            if is_given(postfx):
                opts.postfx = postfx
            if is_given(profile):
                opts.profile = profile
            if is_given(roman_hindi):
                opts.roman_hindi = roman_hindi
            if is_given(raw):
                opts.raw = raw
            _check_options(opts)
        self._opts = opts

    def _synthesize(
        self, chunk: tts.SpeechChunk, *, conn_options: APIConnectOptions
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=chunk.text, conn_options=conn_options)

    def _stream(self, *, conn_options: APIConnectOptions) -> SynthesizeStream:
        stream = SynthesizeStream(tts=self, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()
        self._streams.clear()
        await self._mux.aclose()


class ChunkedStream(tts.ChunkedStream):
    """Synthesize one text over ``POST /v1/tts``, forwarding the chunked PCM body as it arrives."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._session = tts._ensure_session()
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        body = _utterance(self._opts, text=self._input_text, request_id=request_id)
        body["stream"] = True

        async with self._session.post(
            self._opts.http_url("/v1/tts"),
            headers=self._opts.headers(),
            json=body,
            conn_options=self._conn_options,
        ) as resp:
            # the server's id for the request, its own when it was sent none it accepts
            server_id = resp.headers.get(REQUEST_ID_HEADER, request_id)
            if resp.status != 200:
                raise _status_error(
                    resp.status,
                    await resp.text(),
                    request_id=server_id,
                    retry_after=resp.headers.get("retry-after"),
                )

            output_emitter.initialize(
                request_id=request_id,
                sample_rate=self._opts.sample_rate,
                num_channels=NUM_CHANNELS,
                mime_type="audio/pcm",
            )
            output_emitter.provider_request_id(server_id)
            # each transfer chunk as it lands: the first one is the first 80 ms frame, the rest
            # follow ahead of real time
            async for data in resp.iter_bytes():
                if data:
                    output_emitter.push(data)
            output_emitter.flush()


# The socket's messages. Binary frames are the PCM of the utterance in progress; `start` and `end`
# delimit it. Each message declares only the fields read; the progress events between them
# (`chunk`, `first_audio_ms`, `chunk_end`) are not read.


class _Start(TypedDict):
    type: Literal["start"]
    request_id: str


class _End(TypedDict):
    type: Literal["end"]
    request_id: str


class _Error(TypedDict):
    type: Literal["error"]
    request_id: NotRequired[str | None]
    status: NotRequired[int | None]
    error: NotRequired[JsonValue]
    retry_after: NotRequired[JsonValue]


_Message = Annotated[bytes | _Start | _End | _Error, Field(discriminator="type")]


class _Pool(tts.WebSocketMultiplexer[_Message, _Utterance]):
    """Vartaloop sockets, one stream at a time each. Every option travels in the utterance, so a
    socket needs no setup and is reused by the next stream whatever the options are by then."""

    routed = False
    max_session_duration = _MAX_SESSION_DURATION
    ping_interval = _PING_INTERVAL

    def __init__(self, tts: TTS) -> None:
        self._tts = tts

    async def connect(self, conn_options: APIConnectOptions) -> tts.WebSocketTarget:
        opts = self._tts._opts
        return tts.WebSocketTarget(
            opts.ws_url(), headers=opts.headers(), request_id_header=REQUEST_ID_HEADER
        )


class SynthesizeStream(tts.WebSocketStream[_Message, _Utterance]):
    """Streamed synthesis on a pooled ``WS /v1/tts/stream`` connection.

    Each sentence is one utterance message with its own ``request_id``. The server serves them in
    order on the connection, so the next sentence is already being synthesised while the current
    one plays.
    """

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self._vartaloop = tts
        self.multiplexer = tts._mux
        # the utterances sent and not yet ended, in the order the server answers them:
        # (request_id, segment_id)
        self._sent = deque[tuple[str, str]]()
        # the segment of the utterance whose audio is arriving, the segments an utterance was
        # sent for, and the segments whose text ended
        self._speaking: str | None = None
        self._spoken: set[str] = set()
        self._ended: set[str] = set()

    def encode(self, item: tts.SegmentInput | tts.EndOfText) -> _Utterance | None:
        match item:
            case tts.SegmentStart() | tts.EndOfText():
                return None
            case tts.SegmentText():
                text = item.chunk.text.strip()
                if not _has_speech(text):
                    # nothing to say is refused by the API: it is not sent
                    return None
                request_id = utils.shortuuid()
                self._sent.append((request_id, item.segment_id))
                self._spoken.add(item.segment_id)
                # the owning TTS's current options: an update_options() between two sentences
                # applies to the next one, the socket stays
                return _utterance(self._vartaloop._opts, text=text, request_id=request_id)
            case tts.SegmentEnd():
                self._ended.add(item.segment_id)
                self._complete(item.segment_id)
                return None
            case _:
                assert_never(item)

    def _complete(self, segment_id: str) -> None:
        """The segment is done once its text ended and each of its utterances did."""
        if segment_id not in self._ended or any(sent == segment_id for _, sent in self._sent):
            return
        self._ended.discard(segment_id)
        if segment_id not in self._spoken:
            # a segment with nothing to say plays a short silence: every segment has audio
            silence = b"\0" * (self._vartaloop.sample_rate // 100 * 2 * NUM_CHANNELS)  # 10 ms
            self.report(tts.SegmentAudio(segment_id, silence))
        self._spoken.discard(segment_id)
        self.report(tts.SegmentDone(segment_id))

    def on_message(self, message: _Message) -> None:
        if isinstance(message, bytes):
            if message and self._speaking is not None:
                self.report(tts.SegmentAudio(self._speaking, message))
        elif message["type"] == "error":
            raise _event_error(message)
        elif not self._sent or message["request_id"] != self._sent[0][0]:
            # an event of an utterance that is not the one being answered
            self._skip_unknown_message(message)
        elif message["type"] == "start":
            self._speaking = self._sent[0][1]
            self.report(tts.ProviderRequestId(message["request_id"]))
        elif message["type"] == "end":
            _, segment_id = self._sent.popleft()
            self._speaking = None
            self._complete(segment_id)
        else:
            self._skip_unknown_message(message)


def _event_error(message: _Error) -> APIError:
    """An ``error`` event. The server ends the failed utterance; the stream fails with it."""
    detail = message.get("error")
    return _status_error(
        message.get("status") or 500,
        None if detail is None else str(detail),
        request_id=message.get("request_id"),
        retry_after=message.get("retry_after"),
    )


def _status_error(
    status: int, body: str | None, *, request_id: str | None, retry_after: object = None
) -> APIStatusError:
    """An API error with the server's status, whose kind decides the retry: 5xx (503 is every
    worker busy, retried after ``retry_after``), 408 and 429 are retried; the other 4xx (bad text,
    voice, key, credits) are not. The server's own text is the error's ``detail``."""
    try:
        seconds = float(retry_after) if isinstance(retry_after, str | int | float) else None
    except ValueError:
        seconds = None
    return APIStatusError(
        "Vartaloop TTS request failed",
        status_code=status,
        request_id=request_id,
        detail=body,
        retry_after=seconds,
    )
