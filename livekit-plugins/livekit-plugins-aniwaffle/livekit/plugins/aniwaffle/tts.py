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
import weakref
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
        text = "".join(markup.push(self._input_text)) + markup.end()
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
    Text is forwarded as it arrives and flushed at sentence ends outside any tag span, so audio
    starts while the reply is still being written."""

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
            sent = False
            has_input = False
            async for data in self._input_ch:
                if isinstance(data, self._FlushSentinel):
                    if has_input:
                        break  # a stream carries one non-empty segment
                    continue
                has_input = True  # markup may buffer the entire first token
                for i, text in enumerate(markup.push(data)):
                    if i:
                        await ws.send_json({"event": "flush"})
                    if text:
                        self._mark_started()
                        sent = True
                        await ws.send_json({"event": "text", "text": text})

            text = markup.end()
            if text:
                sent = True
                await ws.send_json({"event": "text", "text": text})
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
_SENTENCE_ENDS = frozenset("。！？!?…♪\n")
# closing quotes and brackets: a sentence end before one counts only if a space follows,
# so 「やった！」って。 stays one sentence
_CLOSERS = frozenset("」』）)】\"'”’")
# Tells a full stop that ends a sentence from one in "Dr. Smith" or "3 p.m. on Monday"
_SENTENCES = tokenize.blingfire.SentenceTokenizer(min_sentence_len=1, retain_format=True)
_WORD_RE = re.compile(r"[A-Za-z\u00c0-\u024f]{1,32}")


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


class _MarkupFilter:
    """Makes LLM text safe to send to Waffle, which rejects (and so does not speak) text with
    unknown tags, unclosed spans or spans nested out of order.

    Keep Waffle tags and escape literal text, including bracketed phrases. Drop unknown
    XML tags and spans that would nest out of order. Split at sentence ends outside
    spans, where a stream can flush.
    """

    def __init__(self, *, stereo: bool) -> None:
        self._ranks = {**_SPAN_RANKS, **_POSITION_RANKS} if stereo else _SPAN_RANKS
        self._open: list[str] = []
        self._pending = ""  # a tag, or a word after a full stop, that may still be arriving
        self._end = 0  # 2 at a sentence end, 1 where a following space would make one
        self._period = False  # that end is a full stop, which may belong to an abbreviation
        self._sentence = ""  # the words since the last split, without markup

    def push(self, text: str) -> list[str]:
        """Filter the next piece of text. Returns what can be sent now, split where a flush
        may go between the parts."""
        text = self._pending + text
        self._pending = ""
        parts = [""]
        pos = 0
        for match in _MARKUP_RE.finditer(text):
            self._text(text[pos : match.start()], parts)
            if match.lastgroup == "pending":
                self._pending = match.group(0)
                return parts
            self._tag(match, parts)
            pos = match.end()
        self._text(text[pos:], parts, more=True)
        return parts

    def end(self) -> str:
        """Return the rest of the text, closing the spans still open."""
        parts = [""]
        self._text(self._pending, parts)  # an unfinished tag is literal text
        self._pending = ""
        closing = "".join(f"</{name}>" for name in reversed(self._open))
        self._open.clear()
        return "".join(parts) + closing

    def _split(self, parts: list[str], following: str) -> None:
        """Start a new part if the text so far ends a sentence outside any span.

        ``following`` is the start of the text that comes next.
        """
        if self._end == 2 and not self._open and self._ends_sentence(following):
            parts.append("")
            self._sentence = ""
        self._end = 0
        self._period = False

    def _ends_sentence(self, following: str) -> bool:
        if not self._period:
            return True
        last = _SENTENCES.tokenize(self._sentence + following)[-1]
        return last.strip() == following.strip()

    def _text(self, text: str, parts: list[str], *, more: bool = False) -> None:
        for i, ch in enumerate(text):
            if ch in _SENTENCE_ENDS:
                self._end = 2
                self._period = False
            elif ch == ".":
                # a sentence end only if a space follows and it is not an abbreviation
                self._period = self._period or not self._end
                self._end = max(self._end, 1)
            elif ch in _CLOSERS:
                self._end = min(self._end, 1)
            elif ch.isspace():
                if self._end == 1:
                    self._end = 2
            else:
                following = ch
                if self._end == 2 and not self._open and not self._ends_sentence(ch):
                    # "No. N" may go on as "No. Never mind.", so decide on the whole word
                    word = _WORD_RE.match(text, i)
                    if word:
                        if more and word.end() == len(text) and len(word.group()) < 32:
                            self._pending = text[i:]
                            return
                        following = word.group() + " "
                self._split(parts, following)
            parts[-1] += _ESCAPES.get(ch, ch)
            self._sentence += ch

    def _tag(self, match: re.Match[str], parts: list[str]) -> None:
        closing, name, suffix, sound, _ = match.groups()
        if sound is not None:
            sound = sound.strip().lower()
            if sound in _SOUNDS:
                self._split(parts, "[")
                parts[-1] += f"[{sound}]"
            elif sound not in _SKIP_CUES:
                # A literal phrase like [5 p.m. tomorrow] is one unit. Honor
                # any sentence boundary before it, but never flush inside it.
                self._split(parts, "[")
                parts[-1] += "".join(_ESCAPES.get(ch, ch) for ch in match.group(0))
                self._sentence += match.group(0)
            return

        name = name.lower()
        if suffix and not _valid_attributes(name, suffix):
            self._text(match.group(0), parts)
            return

        rank = self._ranks.get(name)
        if rank is None or match.group(0).endswith("/>"):
            return
        if closing:
            if name in self._open:
                while (top := self._open.pop()) != name:
                    parts[-1] += f"</{top}>"
                parts[-1] += f"</{name}>"
        elif not self._open or self._ranks[self._open[-1]] < rank:
            # The words inside the span are not known yet. Assume they start with a capital.
            self._split(parts, "A")
            self._open.append(name)
            parts[-1] += f"<{name}>"
