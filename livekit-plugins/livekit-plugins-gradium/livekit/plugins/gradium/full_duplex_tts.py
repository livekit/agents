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

"""Full-duplex TTS: several Gradium voices generated together in one session.

The model speaks a whole conversation in one websocket session, each
speaker hearing the others. Every text message names its speaker; here the speaker is
picked inline with a `<speaker id="N">` tag, so the TTS can sit behind an LLM like any other.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Sequence
from contextlib import aclosing
from dataclasses import dataclass, replace
from typing import Any

import aiohttp

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from .api import ws_headers
from .log import log_server_message, logger
from .models import FullDuplexTTSJsonConfig, LogLevel, _FullDuplexSetup
from .tts import _api_error, _close_error, _timed_text

DEFAULT_MODEL = "full-duplex-tts"
SAMPLE_RATE = 48000
# Pin the server output to the emitter's sample rate, including custom endpoints.
OUTPUT_FORMAT = f"pcm_{SAMPLE_RATE}"
# applied first; the caller's `extra_json_config` overrides it field by field
DEFAULT_JSON_CONFIG = FullDuplexTTSJsonConfig()

_SPEAKER_TAG = re.compile(
    r"""<speaker\s+id\s*=\s*(?P<quote>["']?)(?P<id>\d+)(?P=quote)\s*/?>|</speaker\s*>"""
)
_EXPR_TAG_START = re.compile(r"<expr(?=[\s/>])")
# Allow controls to span deltas, but treat an opener as literal text if its
# closing delimiter doesn't arrive within this many characters of content.
_MAX_CONTROL_CONTENT = 128
_SCRIPT_TOKEN = re.compile(
    rf"(?P<reaction>\[\[.{{0,{_MAX_CONTROL_CONTENT}}}?(?:\]\]|\]?\Z))"
    rf'|(?P<expr_span><expr\b(?=[^>]*type="(?:prosody|spell)")[^>]*(?<!/)>'
    rf".{{0,{_MAX_CONTROL_CONTENT}}}?"
    r"(?:</expr\s*>|(?:</expr|</exp|</ex|</e|</|<)?\Z))"
    rf"|<(?=[a-zA-Z/])[^>]{{0,{_MAX_CONTROL_CONTENT}}}(?:>|\Z)"
    rf"|\[(?!\[)[^\]]{{0,{_MAX_CONTROL_CONTENT}}}(?:\]|\Z)"
    rf"|(?P<stress>\*\*.{{0,{_MAX_CONTROL_CONTENT}}}?(?:\*\*|\*?\Z))"
    # no-break spaces never end a message; a run of them is one token to keep rescans cheap
    r"|(?P<space>[^\S\u00a0\u2007\u202f]+)|(?P<text>[^<\[*\s]+)|[\u00a0\u2007\u202f]+"
    r"|\[\[|\*\*|.",
    re.DOTALL,
)

Line = tuple[int, str]  # (speaker_id, text)


def speaker_tag(speaker_id: int) -> str:
    """The inline tag that hands the text after it to `speaker_id`."""
    return f'<speaker id="{speaker_id}">'


class _ScriptParser:
    """Turns text into `(speaker_id, text)` lines, removing the speaker tags.

    While streaming, keep the last spoken word buffered so a reaction in a later
    push can still be sent in the same message.
    """

    def __init__(self, speaker: int, markup: tts.TTS.Markup) -> None:
        self._speaker = speaker
        self._markup = markup
        self._buf = ""

    def push(self, text: str) -> list[Line]:
        self._buf += text
        lines = self._split_tags()
        boundary = self._stream_boundary()
        if boundary is not None:
            self._add(lines, self._buf[: boundary.start()])
            self._buf = self._buf[boundary.end() :]
        return lines

    def _stream_boundary(self) -> re.Match[str] | None:
        boundary = space = None
        has_word = False
        for token in _SCRIPT_TOKEN.finditer(self._buf):
            if token.lastgroup == "space":
                # Keep any leading controls with the next word.
                space = space or token
            elif token.lastgroup == "reaction":
                space = None
            elif token.lastgroup in ("text", "stress", "expr_span"):
                word = token[0]
                if token.lastgroup == "stress":
                    if not word.endswith("**"):
                        continue
                    word = word[2:-2]
                elif token.lastgroup == "expr_span":
                    # The span counts as a word once its closing tag arrives.
                    if not word.endswith(">"):
                        continue
                    word = word.partition(">")[2].rpartition("</expr")[0]
                if any(char.isalnum() for char in word):
                    if has_word and space is not None:
                        boundary = space
                    has_word = True
                    space = None
        return boundary

    def flush(self, text: str = "") -> list[Line]:
        """Release everything buffered, plus `text`."""
        self._buf += text
        lines = self._split_tags(final=True)
        self._add(lines, self._buf)
        self._buf = ""
        return lines

    def _split_tags(self, *, final: bool = False) -> list[Line]:
        lines: list[Line] = []
        while m := _SPEAKER_TAG.search(self._buf):
            speaker_id = m["id"]
            if speaker_id is None:
                before, after = self._buf[: m.start()], self._buf[m.end() :]
                # Wait if a word or the rest of an expression tag might arrive next.
                if not final and "<expr".startswith(after):
                    break
                starts_word = (
                    after[:1].isalnum()
                    or after.startswith("*")
                    or _EXPR_TAG_START.match(after) is not None
                )
                if before and not before[-1].isspace() and starts_word:
                    before += " "
                self._buf = before + after
                continue
            self._add(lines, self._buf[: m.start()])
            self._speaker = int(speaker_id)
            self._buf = self._buf[m.end() :]
        return lines

    def _add(self, lines: list[Line], text: str) -> None:
        text = self._markup.convert(self._markup.normalize(text))
        if text := text.strip():
            lines.append((self._speaker, text))


@dataclass
class _FullDuplexOptions:
    voice_id: str
    additional_voice_ids: list[str]
    speaker: int
    pronunciation_id: str | None
    json_config: dict[str, Any]
    log_level: LogLevel | None


def _split_voices(voice_ids: Sequence[str]) -> tuple[str, list[str]]:
    """Speaker 0's voice and the voices of the other speakers, in order."""
    if len(voice_ids) < 2:
        raise ValueError(
            f"FullDuplexTTS needs at least two voice_ids, got {len(voice_ids)}: "
            "use gradium.TTS for a single voice"
        )
    return voice_ids[0], list(voice_ids[1:])


def _build_json_config(
    extra_json_config: FullDuplexTTSJsonConfig | dict[str, Any] | None,
) -> dict[str, Any]:
    if isinstance(extra_json_config, FullDuplexTTSJsonConfig):
        extra = extra_json_config.to_dict()
    else:
        extra = dict(extra_json_config or {})
    if extra.get("separate_output_streams", False) is not False:
        raise ValueError(
            "FullDuplexTTS requires separate_output_streams=False because it emits one mixed track"
        )
    return {**DEFAULT_JSON_CONFIG.to_dict(), **extra, "separate_output_streams": False}


class FullDuplexTTS(tts.TTS):
    class Markup(tts.TTS.Markup):
        def _provider_key(self) -> str:
            return "gradium_full_duplex"

    def __init__(
        self,
        *,
        voice_ids: Sequence[str],
        api_key: str | None = None,
        model_endpoint: str | None = None,
        model_name: str = DEFAULT_MODEL,
        speaker: int = 0,
        pronunciation_id: str | None = None,
        extra_json_config: FullDuplexTTSJsonConfig | dict[str, Any] | None = None,
        log_level: LogLevel | None = None,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """
        Gradium full-duplex TTS: one mixed audio track of several voices that hear each
        other, generated in one session.

        The text picks its speaker with inline tags (see `speaker_tag`)::

            <speaker id="0">So, chess.[[ha]] I keep losing. <speaker id="1">[playful] Same.

        Text before the first tag goes to `speaker`. Gradium's script markup passes through
        as-is. Speakers only hear each other within one session: one `synthesize` call or
        one stream instance. The plugin requires at least two voices and a single mixed
        output track. The server validates the remaining synthesis options and tags.

        Args:
            voice_ids (Sequence[str]): One voice ID per speaker, in speaker order: two or
                three.
            api_key (str): Gradium API key, or `GRADIUM_API_KEY` env var.
            model_endpoint (str): Gradium TTS endpoint, or `GRADIUM_MODEL_ENDPOINT` env var.
            model_name (str): Model name, `full-duplex-tts` by default.
            speaker (int): Speaker of the text before the first tag. Defaults to 0.
            pronunciation_id (str): Pronunciation dictionary, applied to every speaker.
            extra_json_config (FullDuplexTTSJsonConfig | dict): Session tuning, such as
                `FullDuplexTTSJsonConfig(turn_gap=4)`. Its fields override the plugin
                defaults; a dict is sent as-is, for keys the dataclass does not name.
            log_level (LogLevel): Opt in to the server's log messages, written to the
                `livekit.plugins.gradium` logger.
            http_session (aiohttp.ClientSession): Optional session to open websockets with.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True, aligned_transcript=True),
            sample_rate=SAMPLE_RATE,
            num_channels=1,
        )

        api_key = api_key or os.environ.get("GRADIUM_API_KEY")
        if not api_key:
            raise ValueError(
                "Gradium API key is required. "
                "Pass one in via the `api_key` parameter, "
                "or set it as the `GRADIUM_API_KEY` environment variable"
            )

        self._api_key = api_key
        self._model_endpoint = (
            model_endpoint
            or os.environ.get("GRADIUM_MODEL_ENDPOINT")
            or "wss://api.gradium.ai/api/speech/tts"
        )
        self._model_name = model_name
        voice_id, additional_voice_ids = _split_voices(voice_ids)
        self._opts = _FullDuplexOptions(
            voice_id=voice_id,
            additional_voice_ids=additional_voice_ids,
            speaker=speaker,
            pronunciation_id=pronunciation_id,
            json_config=_build_json_config(extra_json_config),
            log_level=log_level,
        )
        self._session = http_session

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return "Gradium"

    def update_options(
        self,
        *,
        voice_ids: NotGivenOr[Sequence[str]] = NOT_GIVEN,
        speaker: NotGivenOr[int] = NOT_GIVEN,
        extra_json_config: NotGivenOr[FullDuplexTTSJsonConfig | dict[str, Any]] = NOT_GIVEN,
    ) -> None:
        """Change options for the sessions opened from now on."""
        json_config = (
            _build_json_config(extra_json_config)
            if isinstance(extra_json_config, (FullDuplexTTSJsonConfig, dict))
            else None
        )
        if is_given(voice_ids):
            self._opts.voice_id, self._opts.additional_voice_ids = _split_voices(voice_ids)
        if is_given(speaker):
            self._opts.speaker = speaker
        if json_config is not None:
            self._opts.json_config = json_config

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FullDuplexSynthesizeStream:
        """Create a stream for one script. Use a fresh stream for each segment."""
        return FullDuplexSynthesizeStream(tts=self, conn_options=conn_options)

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FullDuplexChunkedStream:
        return FullDuplexChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    async def _run_session(
        self,
        opts: _FullDuplexOptions,
        lines: AsyncIterable[Line],
        output_emitter: tts.AudioEmitter,
        *,
        timeout: float,
        on_text_sent: Callable[[], None] | None = None,
    ) -> None:
        """Run one session: send `lines`, push the mixed audio until the server's end."""
        setup = _FullDuplexSetup(
            model_name=self._model_name,
            output_format=OUTPUT_FORMAT,
            json_config=opts.json_config,
            voice_id=opts.voice_id,
            additional_voice_ids=opts.additional_voice_ids,
            pronunciation_id=opts.pronunciation_id,
            log_level=opts.log_level,
        )

        async def send_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            await ws.send_str(setup.to_json())
            async for speaker, text in lines:
                if on_text_sent is not None:
                    on_text_sent()
                await ws.send_str(json.dumps({"type": "text", "text": text, "speaker_id": speaker}))
            await ws.send_str(json.dumps({"type": "end_of_stream"}))

        async def recv_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            while True:
                msg = await ws.receive()
                if msg.type == aiohttp.WSMsgType.ERROR:
                    raise APIConnectionError("WebSocket error") from ws.exception()
                if msg.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    raise _close_error(
                        "Connection closed unexpectedly",
                        code=ws.close_code,
                        body=f"{msg.data=} {msg.extra=}",
                        reason=msg.extra,
                    )
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue

                data = json.loads(msg.data)
                type_ = data.get("type")
                if type_ == "audio":
                    output_emitter.push(base64.b64decode(data["audio"]))
                elif type_ == "text":
                    word = _timed_text({**data, "text": data["text"].replace("**", "")})
                    # `stream_id` is the speaker's number, as sent in `speaker_id`
                    if (stream_id := data.get("stream_id")) is not None:
                        word.speaker_id = str(stream_id)
                    output_emitter.push_timed_transcript(word)
                elif type_ == "end_of_stream":
                    return
                elif type_ == "error":
                    raise _api_error(data)
                elif type_ == "log":
                    log_server_message(data)
                elif type_ not in ("ready", "flushed"):
                    logger.debug(
                        "ignored an unknown Gradium message",
                        extra={"lk.pii.message_type": type_},
                    )

        ws = await asyncio.wait_for(
            self._ensure_session().ws_connect(
                self._model_endpoint,
                headers=ws_headers(self._api_key),
                timeout=aiohttp.ClientWSTimeout(ws_receive=timeout, ws_close=10),
            ),
            timeout,
        )
        async with ws:
            tasks = [asyncio.create_task(send_task(ws)), asyncio.create_task(recv_task(ws))]
            try:
                await asyncio.gather(*tasks)
            finally:
                await utils.aio.gracefully_cancel(*tasks)


def _to_api_error(e: Exception, request_id: str | None = None) -> APIError:
    if isinstance(e, asyncio.TimeoutError):
        return APITimeoutError()
    if isinstance(e, aiohttp.ClientResponseError):
        return APIStatusError(
            message=e.message, status_code=e.status, request_id=request_id, body=None
        )
    return APIConnectionError()


class FullDuplexChunkedStream(tts.ChunkedStream):
    def __init__(self, *, tts: FullDuplexTTS, input_text: str, conn_options: APIConnectOptions):
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: FullDuplexTTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=SAMPLE_RATE,
            num_channels=1,
            mime_type="audio/pcm",
        )
        lines = utils.aio.Chan[Line]()
        for line in _ScriptParser(self._opts.speaker, self._tts.markup).flush(self._input_text):
            lines.send_nowait(line)
        lines.close()
        try:
            await self._tts._run_session(
                self._opts, lines, output_emitter, timeout=self._conn_options.timeout
            )
        except APIError:
            raise
        except Exception as e:
            raise _to_api_error(e) from e
        output_emitter.flush()


class FullDuplexSynthesizeStream(tts.SynthesizeStream):
    """A single Gradium session for a script with at least one dialogue line."""

    def __init__(self, *, tts: FullDuplexTTS, conn_options: APIConnectOptions):
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: FullDuplexTTS = tts
        self._opts = replace(tts._opts)

    async def _parse_lines(self) -> AsyncGenerator[Line, None]:
        parser = _ScriptParser(self._opts.speaker, self._tts.markup)
        has_input = False
        async for data in self._input_ch:
            if isinstance(data, str):
                has_input = True
                for line in parser.push(data):
                    yield line
            elif has_input:
                break
        for line in parser.flush():
            yield line

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=SAMPLE_RATE,
            num_channels=1,
            mime_type="audio/pcm",
            stream=True,
        )
        try:
            async with aclosing(self._parse_lines()) as lines:
                first_line = await anext(lines, None)
                if first_line is None:
                    return

                async def all_lines(first: Line) -> AsyncGenerator[Line, None]:
                    yield first
                    async for line in lines:
                        yield line

                output_emitter.start_segment(segment_id=utils.shortuuid())
                await self._tts._run_session(
                    self._opts,
                    all_lines(first_line),
                    output_emitter,
                    timeout=self._conn_options.timeout,
                    on_text_sent=self._mark_started,
                )
            output_emitter.end_segment()
        except APIError:
            raise
        except Exception as e:
            raise _to_api_error(e, request_id) from e
