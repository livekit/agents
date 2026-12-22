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

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os
import re
import unicodedata
import weakref
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import urlsplit

import aiohttp

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    tokenize,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from .models import TTSModels, TTSSampleRates

BASE_URL = "https://aniwaffle.com"
DEFAULT_VOICE = "builtin_voice_062"  # Nagi
DEFAULT_MODEL = "waffle:0.1-flash-preview"  # Waffle Mono Flash
# POST /v1/tts answers once the whole utterance is generated
HTTP_READ_TIMEOUT = 60.0

# HTTP status for each error code, as documented at https://aniwaffle.com/docs/errors
_ERROR_STATUS = {
    "invalid_request": 400,
    "invalid_voice": 400,
    "unsupported_output_format": 400,
    "unauthorized": 401,
    "api_key_disabled": 401,
    "insufficient_credit": 402,
    "capability_disabled": 403,
    "organization_suspended": 403,
    "rate_limited": 429,
}


@dataclass
class _TTSOptions:
    voice: str
    model: TTSModels | str
    sample_rate: int
    api_key: str = field(repr=False)
    base_url: str

    @property
    def num_channels(self) -> int:
        return _num_channels(self.model)

    def request(self) -> dict[str, Any]:
        return {
            "voice_id": self.voice,
            "model": self.model,
            "output_format": f"pcm_{self.sample_rate}",
        }


def _num_channels(model: str) -> int:
    # Waffle Stereo returns two interleaved channels, the other models one
    return 2 if "stereo" in model else 1


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        voice: str = DEFAULT_VOICE,
        model: TTSModels | str = DEFAULT_MODEL,
        sample_rate: TTSSampleRates = 24000,
        api_key: str | None = None,
        base_url: str = BASE_URL,
        tokenizer: NotGivenOr[tokenize.SentenceTokenizer] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """
        Create a new instance of Aniwaffle TTS.

        Text may carry Waffle tags such as ``<happy>...</happy>``, ``<whispering>...</whispering>``
        or ``[laughing]``. Other markup is removed before synthesis, and spans left open at the
        end of the text are closed.

        Args:
            voice (str): Voice ID, from `GET /v1/voices`. Defaults to the built-in voice Nagi.
            model (TTSModels | str): Waffle model. Defaults to "waffle:0.1-flash-preview" (Waffle Mono Flash).
                "waffle:0.1-stereo-preview" returns two-channel audio and accepts position tags.
            sample_rate (TTSSampleRates): Output sample rate in Hz: 24000, 44100 or 48000.
                Defaults to 24000.
            api_key (str): Aniwaffle API key. Defaults to the ANIWAFFLE_API_KEY environment
                variable.
            base_url (str): HTTPS API base URL. Custom endpoints require an explicit key.
                HTTP is only supported on loopback for local testing.
            tokenizer (tokenize.SentenceTokenizer): Decides where a streamed reply is divided for
                synthesis. It must keep the words as they are. Tagged spans are never divided.
                Defaults to `livekit.agents.tokenize.blingfire.SentenceTokenizer`.
            http_session (aiohttp.ClientSession): Optional aiohttp session to use for requests.
        """
        if sample_rate not in (24000, 44100, 48000):
            raise ValueError("Aniwaffle sample_rate must be 24000, 44100 or 48000.")

        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True),
            sample_rate=sample_rate,
            num_channels=_num_channels(model),
        )

        base_url = base_url.rstrip("/")
        endpoint = urlsplit(base_url)
        local = endpoint.hostname in {"127.0.0.1", "localhost", "::1"}
        if (
            not endpoint.hostname
            or endpoint.username is not None
            or endpoint.password is not None
            or endpoint.query
            or endpoint.fragment
            or (endpoint.scheme != "https" and not (local and endpoint.scheme == "http"))
        ):
            raise ValueError("Aniwaffle requires HTTPS or a loopback HTTP endpoint.")
        if not api_key and base_url in (BASE_URL, "https://jp.aniwaffle.com"):
            api_key = os.environ.get("ANIWAFFLE_API_KEY")
        if not api_key:
            raise ValueError(
                "Aniwaffle API key required. Provide api_key explicitly for custom endpoints."
            )

        self._opts = _TTSOptions(
            voice=voice,
            model=model,
            sample_rate=sample_rate,
            api_key=api_key,
            base_url=base_url,
        )
        self._sentence_tokenizer = (
            tokenizer if is_given(tokenizer) else tokenize.blingfire.SentenceTokenizer()
        )
        self._session = http_session
        self._streams = weakref.WeakSet[SynthesizeStream]()

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Aniwaffle"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def update_options(
        self,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[TTSModels | str] = NOT_GIVEN,
    ) -> None:
        """
        Update the voice or model. Replies already being synthesized keep the old ones.

        Args:
            voice (str): Voice ID, from `GET /v1/voices`.
            model (TTSModels | str): Waffle model.
        """
        if is_given(voice):
            self._opts.voice = voice
        if is_given(model):
            self._opts.model = model
            self._num_channels = _num_channels(model)

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        stream = SynthesizeStream(tts=self, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()
        self._streams.clear()


class ChunkedStream(tts.ChunkedStream):
    """Synthesizes the whole text with one `POST /v1/tts`, which returns raw PCM."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._opts.sample_rate,
            num_channels=self._opts.num_channels,
            mime_type="audio/pcm",
        )
        markup = _MarkupFilter(stereo=self._opts.num_channels == 2)
        markup.push(self._input_text)
        markup.end()
        text = markup.rest()
        if not text.strip():
            return  # the API rejects blank text, and there is nothing to say

        try:
            async with self._tts._ensure_session().post(
                f"{self._opts.base_url}/v1/tts",
                headers={"Authorization": f"Bearer {self._opts.api_key}"},
                json={"text": text, **self._opts.request()},
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(
                    sock_connect=self._conn_options.timeout, sock_read=HTTP_READ_TIMEOUT
                ),
            ) as resp:
                if resp.status != 200:
                    try:
                        error = await resp.json(content_type=None)
                    except Exception:
                        error = {}
                    raise _status_error(error, status=resp.status)

                mime = aiohttp.helpers.parse_mimetype(resp.headers.get("Content-Type", ""))
                expected_rate = str(self._opts.sample_rate)
                expected_channels = str(self._opts.num_channels)
                if (
                    (mime.type, mime.subtype) != ("audio", "pcm")
                    or mime.parameters.get("rate", expected_rate) != expected_rate
                    or mime.parameters.get("channels", expected_channels) != expected_channels
                    or resp.headers.get("X-Audio-Format", "pcm_" + expected_rate)
                    != "pcm_" + expected_rate
                    or resp.headers.get("X-Audio-Channels", expected_channels) != expected_channels
                ):
                    raise APIError("Unexpected Aniwaffle PCM format", retryable=False)
                output_emitter._note_provider_request_id(resp.headers.get("X-Request-Id", ""))
                size = 0
                async for data, _ in resp.content.iter_chunks():
                    size += len(data)
                    output_emitter.push(data)
                if size == 0 or size % (2 * self._opts.num_channels):
                    raise APIError("Invalid Aniwaffle PCM length", retryable=False)
                # ChunkedStream ends input on return. An extra flush adds a 10 ms silent marker.
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except APIError:
            raise
        except Exception as e:
            raise APIConnectionError() from e


class SynthesizeStream(tts.SynthesizeStream):
    """Streams one reply over a `WSS /v1/tts/stream` connection, which carries one request.
    The sentence tokenizer divides the text, and a flush after each part lets audio start while
    the reply is still being written."""

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._opts.sample_rate,
            num_channels=self._opts.num_channels,
            mime_type="audio/pcm",
            stream=True,
        )
        output_emitter.start_segment(segment_id=request_id)

        url = f"{self._opts.base_url.replace('http', 'ws', 1)}/v1/tts/stream"
        try:
            # connect before the first text arrives, so the handshake overlaps the LLM
            ws = await asyncio.wait_for(
                self._tts._ensure_session().ws_connect(
                    url, headers={"Authorization": f"Bearer {self._opts.api_key}"}
                ),
                self._conn_options.timeout,
            )
            async with ws:  # closing the socket early stops generation
                await self._run_ws(ws, output_emitter)
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.WSServerHandshakeError as e:
            raise APIStatusError(e.message, status_code=e.status) from None
        except APIError:
            raise
        except Exception as e:
            raise APIConnectionError() from e

        output_emitter.end_segment()

    async def _run_ws(
        self, ws: aiohttp.ClientWebSocketResponse, output_emitter: tts.AudioEmitter
    ) -> None:
        markup = _MarkupFilter(stereo=self._opts.num_channels == 2)
        stopping = False
        timeout = self._conn_options.timeout

        async def _send_task() -> bool:
            """Forward the reply's text and return whether there was any."""
            nonlocal stopping
            await ws.send_json({"event": "start", "request": self._opts.request()})
            sentences = self._tts._sentence_tokenizer.stream()
            sent = False
            silent = ""  # text with nothing to speak, for the next part

            async def _read_input() -> None:
                has_input = False
                try:
                    async for data in self._input_ch:
                        if isinstance(data, self._FlushSentinel):
                            if has_input:
                                break  # a stream carries one non-empty segment
                            continue
                        has_input = True
                        sentences.push_text(markup.push(data))
                    sentences.push_text(markup.end())
                    sentences.end_input()
                finally:
                    await sentences.aclose()  # also ends the loop below after an error

            async def _send_text(text: str, *, last: bool = False) -> None:
                nonlocal sent, silent
                text, silent = silent + text, ""
                if not _speaks(text) and (sent or not last):
                    silent = text  # sent alone, it would add a short noise
                elif text.strip():
                    self._mark_started()
                    sent = True
                    await ws.send_json({"event": "text", "text": text})
                    await ws.send_json({"event": "flush"})  # generate this part now

            read = asyncio.create_task(_read_input())
            try:
                async for sentence in sentences:
                    await _send_text(markup.take(sentence.token))
                await read
            finally:
                await utils.aio.cancel_and_wait(read)
            await _send_text(markup.rest(), last=True)
            if sent:
                stopping = True
                await asyncio.wait_for(ws.send_json({"event": "stop"}), timeout)
            return sent

        async def _receive() -> aiohttp.WSMessage | None:
            if send.done():
                return await ws.receive(timeout=timeout) if send.result() else None

            # The LLM can pause for longer than the provider timeout. Keep a single
            # read pending and start its timeout only once stop has been written.
            read = asyncio.create_task(ws.receive())
            try:
                await asyncio.wait((read, send), return_when=asyncio.FIRST_COMPLETED)
                if send.done() and not send.result():
                    return None
                return await asyncio.wait_for(read, timeout)
            finally:
                # Both directions may fail together. Drain any outstanding read.
                read.cancel()
                await asyncio.gather(read, return_exceptions=True)

        send = asyncio.create_task(_send_task())
        try:
            while (msg := await _receive()) is not None:
                if msg.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.ERROR,
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    raise APIConnectionError(
                        f"Aniwaffle connection closed unexpectedly (code {ws.close_code})"
                    )
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue

                event = json.loads(msg.data)
                output_emitter._note_provider_request_id(event.get("request_id") or "")
                if event["event"] == "audio":
                    if event.get("channels", 1) != self._opts.num_channels:
                        raise APIError(
                            f"Aniwaffle sent {event.get('channels', 1)}-channel audio, "
                            f"expected {self._opts.num_channels}",
                            retryable=False,
                        )
                    if event.get("format") != f"pcm_{self._opts.sample_rate}":
                        raise APIError("Unexpected Aniwaffle PCM format", retryable=False)
                    try:
                        pcm = base64.b64decode(event["audio"], validate=True)
                    except (binascii.Error, ValueError, TypeError, KeyError):
                        raise APIError("Invalid Aniwaffle audio data", retryable=False) from None
                    if not pcm or len(pcm) % (2 * self._opts.num_channels):
                        raise APIError("Invalid Aniwaffle PCM length", retryable=False)
                    output_emitter.push(pcm)
                elif event["event"] == "finish":
                    if not stopping:
                        raise APIConnectionError("Aniwaffle finished before stop")
                    # A fast peer may reply while the stop write is still draining.
                    await send
                    return
                elif event["event"] == "error":
                    raise _status_error(event)
        finally:
            send.cancel()
            await asyncio.gather(send, return_exceptions=True)


def _status_error(error: dict[str, Any], *, status: int | None = None) -> APIStatusError:
    code = error.get("code") or "unknown_error"
    return APIStatusError(
        f"Aniwaffle error: {code}",
        status_code=status or _ERROR_STATUS.get(code, 500),
        request_id=error.get("request_id"),
        body=code,
        retryable=error.get("retryable"),
    )


# Waffle tags (https://aniwaffle.com/docs/emotion-tags). Spans nest position, then emotion,
# then delivery, so the rank of a span is its depth in that order.
_SPAN_RANKS = {
    **dict.fromkeys(
        ("happy", "sad", "angry", "afraid", "disgusted", "surprised", "embarrassed"), 1
    ),
    **dict.fromkeys(("whispering", "shouting"), 2),
}
_POSITION_RANKS = dict.fromkeys(("center", "left:near", "left:far", "right:near", "right:far"), 0)
_SOUNDS = frozenset(
    ("sighing", "gasping", "sniffing", "laughing", "groaning", "crying", "coughing")
)
# Known non-speech cues and restricted sounds are omitted. Other bracketed
# phrases may contain ordinary speech, e.g. a meeting time or a place name.
_SKIP_CUES = frozenset(("笑", "face:joy", "aroused", "panting", "licking", "moaning"))
# Match complete markup and a possible unfinished suffix in the same left-to-right
# scan. A "<" inside a bracketed phrase (or "[" inside an attribute) belongs to
# that match and cannot start another one. Bound how much text can be held back.
_TAG_NAME = r"[^\W\d_][\w:-]{0,63}"
_TAG_SUFFIX = r"(?:\s[^<>\n]{0,64})?/?"
_MARKUP_RE = re.compile(
    rf"<(/?)({_TAG_NAME})({_TAG_SUFFIX})>"
    r"|\[([^\[\]\n]{1,32})\]"
    rf"|(?P<pending></?(?:{_TAG_NAME}{_TAG_SUFFIX})?"
    r"|\[[^\[\]\n]{0,32})\Z"
)
# A candidate may also be prose between comparisons, as in x<limit and y>0.
# Bare words must be recognized flags, not arbitrary HTML-style attributes.
_ATTRIBUTE_RE = re.compile(r"""\s+([\w:.-]+)(?:\s*=\s*("[^"]*"|'[^']*'|[^\s"'=<>`]+))?""")
_GLOBAL_FLAGS = {"hidden", "inert", "autofocus", "itemscope"}
_MEDIA_FLAGS = {"autoplay", "controls", "loop", "muted"}
_HTML_FLAGS = {
    "audio": _MEDIA_FLAGS,
    "video": _MEDIA_FLAGS | {"playsinline"},
    "button": {"disabled", "formnovalidate"},
    "details": {"open"},
    "dialog": {"open"},
    "fieldset": {"disabled"},
    "form": {"novalidate"},
    "iframe": {"allowfullscreen"},
    "img": {"ismap"},
    "input": {"checked", "disabled", "formnovalidate", "multiple", "readonly", "required"},
    "link": {"disabled"},
    "ol": {"reversed"},
    "optgroup": {"disabled"},
    "option": {"disabled", "selected"},
    "script": {"async", "defer", "nomodule"},
    "select": {"disabled", "multiple", "required"},
    "textarea": {"disabled", "readonly", "required"},
    "track": {"default"},
}
_HTML_TAGS = _HTML_FLAGS.keys() | set(
    "a abbr address area article aside b base bdi bdo blockquote body br canvas caption cite "
    "code col colgroup data datalist dd del dfn div dl dt em embed figcaption figure footer "
    "h1 h2 h3 h4 h5 h6 head header hgroup hr html i ins kbd label legend li main map mark menu "
    "meta meter nav noscript object output p picture pre progress q rp rt ruby s samp search "
    "section slot small source span strong style sub summary sup table tbody td template tfoot "
    "th thead time title tr u ul var wbr".split()
)
# Waffle reads these as markup unless escaped
_ESCAPES = {"\\": "\\\\", "<": "\\<", "[": "\\["}
# Stand in for tags in the words for the tokenizer, where some of them become a space.
# A sound counts as a closing tag.
_OPEN_TAG, _CLOSE_TAG = _TAGS = ("\x1f", "\x1e")
# The tokenizer divides right after each of these. After other sentence ends it needs a space.
_FULL_STOPS = "。！？"
_STOPS = _FULL_STOPS + ".!?…‼‽⁇⁈⁉؟۔।॥｡．"
# Characters that belong to the text before them, besides closing quotes and brackets
_CLOSERS = _FULL_STOPS + ",:;!?、，\"'" + _CLOSE_TAG


def _valid_attributes(name: str, suffix: str) -> bool:
    pos = 0
    while pos < len(suffix):
        attr = _ATTRIBUTE_RE.match(suffix, pos)
        if not attr:
            # A trailing slash may already belong to a value such as href=/.
            return suffix[pos:].strip() in ("", "/")
        if attr.group(2) is None:
            key = attr.group(1).lower()
            if key not in _HTML_FLAGS.get(name, set()) and not (
                name in _HTML_TAGS and key in _GLOBAL_FLAGS
            ):
                return False
        pos = attr.end()
    return True


@dataclass
class _Piece:
    text: str  # as sent to Waffle
    size: int = 0  # how many visible characters of the spoken words it covers
    depth: int = 0  # 1 if it opens a span, -1 if it closes one
    trailing: bool = False  # belongs to the text before it


def _speaks(text: str) -> bool:
    return any(ch.isalnum() for ch in re.sub(r"(?<!\\)<[^<>]*>", "", text))


def _visible(text: str) -> int:
    # Tokenizers may trim or join whitespace, so positions are counted without it
    return len("".join(text.split()))


class _SentenceEnds:
    """Prepares the spoken words for the sentence tokenizer, which divides right after every 。, ！
    and ？. That would leave the end of 「はい。」 or え？！ to the next sentence, and a tag would do the
    same in "Yes!</happy>)". So hold a sentence end back until a space or a word follows, and let
    the tokenizer divide there. It gets as many visible characters as there are in the text."""

    def __init__(self) -> None:
        self._held = ""  # a sentence end, or a tag after one, and the punctuation that follows
        self._ended = False  # a sentence has ended, and no space or word has followed
        self._quoted = False  # inside straight double quotes
        self._prev = ""

    def push(self, words: str) -> str:
        result = ""
        for ch in words:
            follows = self._follows_sentence(ch)
            if ch in _FULL_STOPS or (self._held and not follows) or (self._ended and ch in _TAGS):
                self._held += ch
            elif ch not in _TAGS:
                result += self._release(ch) + ch
            self._ended = ch in _STOPS or (self._ended and not follows)
            if ch != _OPEN_TAG or not self._prev.isspace():  # a quote after " <happy>" opens
                self._prev = ch
        return result

    def end(self) -> str:
        return self._release("")

    def _follows_sentence(self, ch: str) -> bool:
        """Whether a sentence end is over when ``ch`` comes after it."""
        if ch in _TAGS:
            return False
        if ch == '"':
            if self._prev.isspace() and self._prev not in _TAGS:
                self._quoted = True
            elif self._quoted or not self._prev.isdigit():  # not an inch mark
                self._quoted = not self._quoted
            return self._quoted
        return ch.isspace() or ch.isalnum() or unicodedata.category(ch) in ("Ps", "Pi")

    def _release(self, following: str) -> str:
        held, self._held = self._held, ""
        if not held:
            return ""
        size = len(held)
        touching = following and not following.isspace()
        if touching:
            # The punctuation after the last closing character is part of the next word, as in $5
            if held.rstrip(_OPEN_TAG).endswith((":", ";", "'")):
                size = len(held.rstrip(_OPEN_TAG)) - 1  # as in :D
            while size and not _is_closer(held[size - 1]):
                size -= 1
        ending = "".join(held[:size].split())
        if any(ch in _FULL_STOPS for ch in ending):
            # Only the length matters here, and that there is one place to divide
            ending = "、" * (len(ending) - 1) + "。"
        elif touching:
            ending += " "  # stands in for the tag
        return ending + "".join(held[size:].split())


def _is_closer(ch: str) -> bool:
    return ch in _CLOSERS or unicodedata.category(ch) in ("Pe", "Pf")


class _MarkupFilter:
    """Makes LLM text safe to send to Waffle, which rejects (and so does not speak) text with
    unknown tags, unclosed spans or spans nested out of order.

    Keep Waffle tags and escape literal text, including bracketed phrases. Drop unknown
    XML tags and spans that would nest out of order.

    Where a sentence ends is up to the sentence tokenizer. It gets the spoken words from
    ``push``, and ``take`` returns the same words with their markup, whole spans at a time.
    The two are matched by counting visible characters.
    """

    def __init__(self, *, stereo: bool) -> None:
        self._ranks = {**_SPAN_RANKS, **_POSITION_RANKS} if stereo else _SPAN_RANKS
        self._open: list[str] = []
        self._pending = ""  # a tag that may still be arriving
        self._ends = _SentenceEnds()
        self._pieces = deque[_Piece]()  # filtered text that has not been taken
        self._taken = ""  # taken from the pieces, but inside a span or a bracketed phrase
        self._depth = 0  # spans open at the end of that text
        self._due = 0  # visible characters to take; negative inside a bracketed phrase

    def push(self, text: str) -> str:
        """Filter the next piece of text. Returns spoken words for the tokenizer."""
        return self._ends.push(self._filter(text))

    def _filter(self, text: str) -> str:
        text = self._pending + text
        self._pending = ""
        words = ""
        pos = 0
        for match in _MARKUP_RE.finditer(text):
            words += self._text(text[pos : match.start()])
            pos = match.end()
            if match.lastgroup == "pending":
                self._pending = match.group(0)
                break
            words += self._tag(match)
        return words + self._text(text[pos:])

    def take(self, sentence: str) -> str:
        """Return the filtered text up to the end of ``sentence``, the next one from the
        tokenizer. Returns nothing while a span or a bracketed phrase continues after it, and
        the text then comes with a later sentence."""
        self._due += _visible(sentence)
        while self._pieces and (self._due > 0 or self._pieces[0].trailing):
            piece = self._pieces.popleft()
            self._taken += piece.text
            self._depth += piece.depth
            self._due -= piece.size
        if self._depth or self._due < 0:
            return ""
        text, self._taken = self._taken, ""
        return text

    def end(self) -> str:
        """End the text and close the spans still open. Returns the last spoken words."""
        words = ""
        while pending := self._pending:
            # The tag stays unfinished, so its first character is literal text
            self._pending = ""
            words += self._text(pending[0]) + self._filter(pending[1:])
        while self._open:
            self._close()
        self._keep_sounds()
        return self._ends.push(words) + self._ends.end()

    def rest(self) -> str:
        """Return the filtered text that has not been taken."""
        text = self._taken + "".join(piece.text for piece in self._pieces)
        self._taken = ""
        self._pieces.clear()
        return text

    def _keep_sounds(self) -> None:
        # Sounds at the end of a span or of the reply stay with the words before them
        for piece in reversed(self._pieces):
            if piece.size or piece.depth > 0:
                break
            piece.trailing = True

    def _close(self) -> str:
        self._keep_sounds()
        name = self._open.pop()
        self._pieces.append(_Piece(f"</{name}>", depth=-1, trailing=True))
        return name

    def _text(self, text: str) -> str:
        for ch in text:
            space = ch.isspace()
            self._pieces.append(_Piece(_ESCAPES.get(ch, ch), size=not space, trailing=space))
        return text

    def _tag(self, match: re.Match[str]) -> str:
        closing, name, suffix, sound, _ = match.groups()
        if sound is not None:
            sound = sound.strip().lower()
            if sound in _SOUNDS:
                self._pieces.append(_Piece(f"[{sound}]"))
                return _CLOSE_TAG
            if sound in _SKIP_CUES:
                return ""
            # A literal phrase like [5 p.m. tomorrow] is one unit, never divided
            phrase = match.group(0)
            escaped = "".join(_ESCAPES.get(ch, ch) for ch in phrase)
            self._pieces.append(_Piece(escaped, size=_visible(phrase)))
            return re.sub(f"[{_FULL_STOPS}]", "、", phrase)

        name = name.lower()
        if suffix and not _valid_attributes(name, suffix):
            return self._text(match.group(0))

        rank = self._ranks.get(name)
        if rank is None or match.group(0).endswith("/>"):
            return ""
        if closing:
            if name not in self._open:
                return ""
            while self._close() != name:
                pass
            return _CLOSE_TAG
        if self._open and self._ranks[self._open[-1]] >= rank:
            return ""
        self._open.append(name)
        self._pieces.append(_Piece(f"<{name}>", depth=1))
        return _OPEN_TAG
