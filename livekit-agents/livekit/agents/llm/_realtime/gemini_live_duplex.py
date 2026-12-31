"""Gemini Live Duplex, a full-duplex voice model on the Live Interactions API.

The model listens and speaks at once and owns turn-taking, so it runs as a
:class:`~livekit.agents.llm.DuplexModel`. It is served on the ``/v1beta/interactions/live``
WebSocket only, not on ``BidiGenerateContent``.

This engine is shared by the Google plugin, which connects to Google with an API key, and by
LiveKit Inference, which relays the same Live Interactions messages through its gateway.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import time
from collections.abc import AsyncIterable, Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal
from urllib.parse import unquote

import aiohttp
import numpy as np

from livekit import rtc
from livekit.agents import APIConnectionError, APIError, LanguageCode, llm, utils
from livekit.agents.log import logger
from livekit.agents.metrics import RealtimeModelMetrics
from livekit.agents.metrics.base import Metadata
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import images, is_given, resolve_env_int
from livekit.agents.utils.aio.websocket import WebSocketCloseError

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
NUM_CHANNELS = 1

# the model advances on an unbroken input stream: a gap stalls it, and 60 s of nothing closes it
_KEEPALIVE_INTERVAL = 0.1
# silence fills in only once the caller's audio has stopped for this long, so a late frame of
# speech is never split by it
_KEEPALIVE_IDLE = 0.2
_KEEPALIVE_SAMPLES = INPUT_SAMPLE_RATE // 10
_SILENCE_CHUNK = base64.b64encode(bytes(_KEEPALIVE_SAMPLES * 2 * NUM_CHANNELS)).decode("ascii")
# video is taken at 1 FPS; faster frames are dropped
_MIN_VIDEO_INTERVAL = 1.0
_CREATE_TIMEOUT = 10.0
# an interaction that lasted this long counts as working: the next failure starts the retries
# over. One that fails sooner keeps counting, so a server that drops every new interaction
# runs out of retries instead of being reconnected forever
_STABLE_INTERACTION = 10.0
# how long a goodbye to a stalled peer may hold up shutdown
_CLOSE_TIMEOUT = 1.0
# a policy violation close: the API key's project is not allowed this model
_WS_CLOSE_POLICY_VIOLATION = 1008
# the server refused the request ("Request contains an invalid argument"); before the
# interaction exists that is the configuration, which a retry would send again
_WS_CLOSE_INVALID_ARGUMENT = 1007
# errors a retry would get again: the key, the project or the configuration is wrong
_FATAL_ERROR_STATUSES = frozenset(
    {
        "INVALID_ARGUMENT",
        "UNAUTHENTICATED",
        "PERMISSION_DENIED",
        "NOT_FOUND",
        "FAILED_PRECONDITION",
    }
)
_FATAL_ERROR_CODES = frozenset({400, 401, 403, 404})
# the same refusals as google.rpc codes: INVALID_ARGUMENT, NOT_FOUND, PERMISSION_DENIED,
# FAILED_PRECONDITION, UNAUTHENTICATED
_FATAL_RPC_CODES = frozenset({3, 5, 7, 9, 16})
# once the interaction exists, only lost access ends the session; other error events refuse one
# request, and the interaction ends only when its connection does
_AUTH_ERROR_STATUSES = frozenset({"UNAUTHENTICATED", "PERMISSION_DENIED"})
_AUTH_ERROR_CODES = frozenset({401, 403, 7, 16})
_SUPPORTED_LANGUAGE = "en-US"
# calls of lost interactions kept to recognize their late results, oldest evicted first
_MAX_LOST_CALLS = 256
# tool parameters whose inlined schema would weigh more, or nest deeper, are sent as defined,
# refs and all. Every node weighs one unit, and a string one more per _SCHEMA_UNIT_CHARS
# characters, so the limit bounds the bytes sent
_MAX_INLINED_SCHEMA_UNITS = 50_000
_SCHEMA_UNIT_CHARS = 16
_MAX_INLINED_SCHEMA_DEPTH = 64
# the model's own silence: digital zeros at connect, then noise up to this RMS between turns.
# An adaptive gate would learn the zeros as its floor and never close on the noise.
_OUTPUT_SILENCE_RMS = 0.0007
# events for the interaction a dropped connection carried: the next one never heard that input,
# and is created with the tools an update carried
_STALE_ON_RECONNECT = frozenset({"input.audio.append", "input.video.append", "interaction.update"})
_USAGE_EVENTS = ("interaction.status_update", "interaction.completed", "interaction.cancelled")

DEFAULT_IMAGE_ENCODE_OPTIONS = images.EncodeOptions(
    format="JPEG",
    quality=80,
    resize_options=images.ResizeOptions(width=640, height=640, strategy="scale_aspect_fit"),
)

ThinkingLevel = Literal["low", "medium", "high"]

lk_google_debug = resolve_env_int("LK_GOOGLE_DEBUG")


@dataclass
class _Transcript:
    source: Literal["user", "model"]
    message_id: str
    # the turn's place in the history, filled in when it ends
    item: llm.ChatMessage
    text: str = ""
    started_at: float = field(default_factory=time.time)


@dataclass
class _DuplexOptions:
    model: str
    voice: str | None
    language: LanguageCode | None
    thinking_level: ThinkingLevel | str | None
    api_key: str
    base_url: str
    image_encode_options: images.EncodeOptions
    conn_options: APIConnectOptions


class GeminiLiveDuplexModel(llm.DuplexModel):
    """Gemini Live Duplex full-duplex voice model on the Live Interactions API."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str = "",
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        thinking_level: NotGivenOr[ThinkingLevel | str] = NOT_GIVEN,
        image_encode_options: NotGivenOr[images.EncodeOptions] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Instructions, voice and provider tools are fixed once the session starts; function tools
        can change. The model takes no text mid-session: the conversation so far is seeded when an
        interaction is created, and the model greets the caller only if its instructions say to.

        Args:
            model: Model name, sent as ``models/<model>``.
            base_url: WebSocket URL of the Live Interactions endpoint.
            api_key: Gemini API key, sent as ``x-goog-api-key`` unless the session connects
                with its own headers.
            voice: Prebuilt voice such as ``Kore`` or ``Puck``. The server default is ``Fola``.
            language: Spoken language; only ``en-US`` is supported.
            thinking_level: Depth of the bundled background reasoning model. The server default
                is ``medium``.
            image_encode_options: How video frames are encoded to JPEG before sending.
            http_session: Optional shared HTTP session.
            conn_options: Retry/backoff and connection settings.
        """
        super().__init__(
            capabilities=llm.DuplexCapabilities(
                user_transcription=True,
                # the bundled reasoning model speaks the result of a call on its own
                auto_tool_reply_generation=True,
                # the reasoning model waits on the result, so it goes out as soon as the tool
                # returns rather than after the filler that carried the call
                eager_tool_outputs=True,
                mutable_chat_context=False,
                mutable_instructions=False,
                # function tools can change mid-session; Google Search and instructions cannot
                mutable_tools=True,
            )
        )
        if is_given(language) and LanguageCode(language) != LanguageCode(_SUPPORTED_LANGUAGE):
            logger.warning(
                f"Gemini Live Duplex supports {_SUPPORTED_LANGUAGE} only; the server may refuse "
                f"language={language!r}"
            )
        self._opts = _DuplexOptions(
            model=model,
            voice=voice if is_given(voice) else None,
            language=LanguageCode(language) if is_given(language) else None,
            thinking_level=thinking_level if is_given(thinking_level) else None,
            api_key=api_key,
            base_url=base_url,
            image_encode_options=image_encode_options
            if is_given(image_encode_options)
            else DEFAULT_IMAGE_ENCODE_OPTIONS,
            conn_options=conn_options,
        )
        self._http_session = http_session
        self._http_session_owned = False

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Gemini"

    def _ensure_http_session(self) -> aiohttp.ClientSession:
        if self._http_session is None or self._http_session.closed:
            self._http_session_owned = False
            try:
                self._http_session = utils.http_context.http_session()
            except RuntimeError:
                self._http_session = aiohttp.ClientSession()
                self._http_session_owned = True
        return self._http_session

    def audio_gate(self) -> llm.AudioGate:
        # the silence is known, so the gate need not learn it; see _OUTPUT_SILENCE_RMS
        return llm.FixedGate(_OUTPUT_SILENCE_RMS)

    def session(self) -> GeminiLiveDuplexSession:
        return GeminiLiveDuplexSession(self)

    async def aclose(self) -> None:
        if self._http_session_owned and self._http_session:
            await self._http_session.close()
            self._http_session = None
            self._http_session_owned = False


class GeminiLiveDuplexSession(
    llm.DuplexSession[Literal["gemini_server_event_received", "gemini_client_event_queued"]]
):
    """A Gemini Live Duplex session, reached with ``Agent.duplex_session``.

    Exposes these extra events:
    - gemini_server_event_received: raw server events
    - gemini_client_event_queued: raw client events sent to the server
    """

    def __init__(self, duplex_model: GeminiLiveDuplexModel) -> None:
        super().__init__(duplex_model)
        self._duplex_model_impl = duplex_model
        self._opts = replace(duplex_model._opts)
        self._tools = llm.ToolContext.empty()
        self._instructions: str | None = None
        self._msg_ch = utils.aio.Chan[dict[str, Any]]()
        self._audio_ch = utils.aio.Chan[llm.DuplexAudioFrame]()
        self._input_resampler: rtc.AudioResampler | None = None
        self._bstream = utils.audio.AudioByteStream(
            INPUT_SAMPLE_RATE, NUM_CHANNELS, samples_per_channel=_KEEPALIVE_SAMPLES
        )

        # interaction.create carries the whole configuration; only function tools change after it
        self._create_sent = False
        self._created_fut: asyncio.Future[None] = asyncio.Future()
        self._interaction_id: str | None = None
        self._interaction_busy = False
        # where the input audio sent so far reaches, on the perf_counter clock
        self._audio_sent_until = 0.0
        self._last_audio_pushed_at = float("-inf")
        # the caller's audio may still be buffered in the resampler or the chunker
        self._input_pending = False
        self._last_video_at = 0.0
        self._num_retries = 0
        self._created_at: float | None = None

        self._transcripts: dict[str, _Transcript] = {}
        # function calls by the framework's call_id, each the interaction's own id and the
        # interaction it came from; a result reaches only the interaction that made the call
        self._calls: dict[str, tuple[str, int]] = {}
        self._epoch = 0
        # a result taken off the queue whose send did not complete
        self._unsent_result: dict[str, Any] | None = None
        # the framework's call_id of each queued result, by the interaction's
        self._result_lk_ids: dict[str, str] = {}
        self._tools_warned = False
        # the conversation so far, seeded into every interaction this session creates
        self._history = llm.ChatContext.empty()
        # the server announced it will close the connection; that close is no failure
        self._draining = False
        # the interaction's cumulative usage as last reported
        self._usage: dict[str, Any] = {}
        self._reconnecting = False
        # the main task is connecting or backing off, so closing need not wait for it
        self._between_interactions = True

        self._main_atask = asyncio.create_task(self._main_task(), name="GeminiLiveDuplex._main")

    # outbound

    def send_event(self, event: dict[str, Any]) -> None:
        if idle := self._duplex_idle:
            if event.get("event_type") not in _STALE_ON_RECONNECT:
                idle.wake()
            elif self._idle_requested:
                return
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            self._msg_ch.send_nowait(event)

    def _create_event(self) -> dict[str, Any]:
        model = self._opts.model
        event: dict[str, Any] = {
            "event_type": "interaction.create",
            "model": model if model.startswith("models/") else f"models/{model}",
            # required: the model refuses stored sessions
            "store": False,
        }
        if self._instructions:
            event["system_instruction"] = self._instructions
        if tools := _build_tools(
            self._tools.flatten(),
            warn=not self._tools_warned,
            provider_tool=self._provider_tool_schema,
        ):
            event["tools"] = tools
        self._tools_warned = True
        # a new interaction knows nothing of the conversation unless it is told at creation
        if steps := _input_steps(self._history):
            event["input"] = steps
            event["input_mode"] = "silent"

        generation_config: dict[str, Any] = {}
        if self._opts.voice or self._opts.language:
            speech: dict[str, str] = {}
            if self._opts.voice:
                speech["voice"] = self._opts.voice
            if self._opts.language:
                speech["language"] = self._opts.language
            # an array of one; a flat object fails validation
            generation_config["speech_config"] = [speech]
        if self._opts.thinking_level:
            generation_config["thinking_level"] = self._opts.thinking_level
        if generation_config:
            event["generation_config"] = generation_config
        return event

    # connection loop

    @utils.log_exceptions(logger=logger)
    async def _main_task(self) -> None:
        max_retries = self._opts.conn_options.max_retry

        try:
            while not self._msg_ch.closed:
                try:
                    self._between_interactions = True
                    connect = asyncio.ensure_future(self._create_ws_conn())
                    try:
                        ws_conn = await asyncio.shield(connect)
                    except asyncio.CancelledError:
                        connect.cancel()
                        await asyncio.wait([connect])
                        if not connect.cancelled() and connect.exception() is None:
                            await _close_quietly(connect.result())
                        raise
                    if self._closing:
                        await _close_quietly(ws_conn)
                        return
                    self._between_interactions = False
                    await self._run_ws(ws_conn)
                    if self._duplex_idle is not None and self._idle_requested:
                        self._between_interactions = True
                        self._created_at = None
                        self._draining = False
                        self._num_retries = 0
                        self._reconnecting = True
                        self._drop_interaction(lost=True)
                        self._created_fut = asyncio.Future()
                        if not await self._duplex_idle.wait_for_resume():
                            return
                except APIError as e:
                    self._between_interactions = True
                    created_at, self._created_at = self._created_at, None
                    draining, self._draining = self._draining, False
                    if self._closing:
                        # the framework is done with the session; there is nothing to retry for
                        return
                    if (
                        created_at is not None
                        and time.perf_counter() - created_at >= _STABLE_INTERACTION
                    ):
                        self._num_retries = 0
                    if draining and created_at is not None:
                        # the server retired the connection; a new interaction picks up the
                        # conversation at once, with no retry spent
                        logger.info("Gemini Live Duplex moving to a new interaction")
                        self._reconnecting = True
                        self._drop_interaction(lost=True)
                        self._created_fut = asyncio.Future()
                        continue
                    retries_left = 0 < max_retries and self._num_retries < max_retries
                    if not (e.retryable and retries_left):
                        self._emit_error(e, recoverable=False)
                        if e.retryable and max_retries > 0:
                            raise APIConnectionError(
                                f"Gemini Live Duplex connection failed after "
                                f"{self._num_retries} attempts"
                            ) from e
                        raise
                    if created_at is not None:
                        # only an interaction that existed can be lost and come back
                        self._reconnecting = True
                        self._drop_interaction(lost=True)
                    # nothing is queued for the next interaction until it exists
                    self._created_fut = asyncio.Future()
                    self._emit_error(e, recoverable=True)
                    interval = self._opts.conn_options._interval_for_retry(self._num_retries)
                    logger.warning(
                        f"Gemini Live Duplex connection failed, retrying in {interval}s",
                        exc_info=e,
                    )
                    await asyncio.sleep(interval)
                    self._num_retries += 1
                except Exception as e:
                    logger.error("Gemini Live Duplex session failed", exc_info=e)
                    error = APIConnectionError("Gemini Live Duplex session failed", retryable=False)
                    self._emit_error(error, recoverable=False)
                    raise error from None
        finally:
            # nothing reads the input any more, so it must not pile up
            self._msg_ch.close()
            self._audio_ch.close()
            self._drop_interaction(lost=False)

    def _drop_interaction(self, *, lost: bool) -> None:
        """Settle what the interaction left open: the caller's turn and its calls.

        ``lost`` is a dropped interaction a new one replaces; otherwise the session is over.
        """
        for transcript in list(self._transcripts.values()):
            self._end_transcript(transcript)
        self._transcripts.clear()
        self._interaction_busy = False
        if idle := self._duplex_idle:
            idle.reset_input()
        self._epoch += 1
        # every call is now a lost one, kept until its result arrives or it is evicted
        while len(self._calls) > _MAX_LOST_CALLS:
            del self._calls[next(iter(self._calls))]
        queued: list[dict[str, Any]] = []
        if self._unsent_result is not None:
            queued.append(self._unsent_result)
            self._unsent_result = None
        while not self._msg_ch.empty():
            queued.append(self._msg_ch.recv_nowait())
        for event in queued:
            if event.get("event_type") == "function_result":
                self._log_unsent_result(event, lost=lost)
            elif lost and event.get("event_type") not in _STALE_ON_RECONNECT:
                self.send_event(event)
        self._result_lk_ids.clear()

    def _log_unsent_result(self, event: dict[str, Any], *, lost: bool) -> None:
        call_id = event.get("call_id", "")
        _log_dropped_result(
            event.get("name"), self._result_lk_ids.pop(call_id, None), call_id, lost=lost
        )

    def _reset_for_reconnect(self) -> None:
        # a new connection is a new interaction, seeded with the conversation's text; what it
        # heard and the calls it had open are gone
        if self._paused_for_inactivity:
            self._audio_sent_until = 0.0
        else:
            logger.warning(
                "Gemini Live Duplex reconnected as a new interaction; it knows the conversation so "
                "far, but not calls still running",
                extra={"interaction_id": self._interaction_id},
            )
        self._reset_input()
        self._interaction_id = None

    def _reset_input(self) -> None:
        self._bstream.clear()
        self._input_resampler = None
        self._input_pending = False

    def _create_ws_url_and_headers(self) -> tuple[str, dict[str, str]]:
        """The URL and headers of a new connection; each connection asks again."""
        return self._opts.base_url, {
            "x-goog-api-key": self._opts.api_key,
            "User-Agent": "LiveKit Agents",
        }

    def _create_ws_handshake_error(self, error: aiohttp.WSServerHandshakeError) -> APIError:
        """The error a refused handshake raises."""
        # 400 is a key the API does not accept; 403 and 404 mean the key's project is not
        # no access to the model
        return APIConnectionError(
            f"Gemini Live Duplex handshake failed ({error.status})",
            retryable=error.status not in _FATAL_ERROR_CODES,
        )

    def _provider_tool_schema(self, tool: llm.ProviderTool, warn: bool) -> dict[str, Any] | None:
        """A provider tool's wire form, or None to leave it out as unsupported.

        ``warn`` says whether to warn about options the wire form leaves out.
        """
        return None

    async def _create_ws_conn(self) -> aiohttp.ClientWebSocketResponse:
        url, headers = self._create_ws_url_and_headers()
        t0 = time.perf_counter()
        try:
            ws = await asyncio.wait_for(
                self._duplex_model_impl._ensure_http_session().ws_connect(
                    # pings are WebSocketMonitor's, so a stalled connection is noticed
                    url,
                    headers=headers,
                    autoping=False,
                ),
                self._opts.conn_options.timeout,
            )
        except aiohttp.WSServerHandshakeError as e:
            raise self._create_ws_handshake_error(e) from None
        except (aiohttp.ClientError, asyncio.TimeoutError):
            raise APIConnectionError("Gemini Live Duplex connection error") from None
        self._report_connection_acquired(time.perf_counter() - t0)
        return ws

    async def _run_ws(self, ws_conn: aiohttp.ClientWebSocketResponse) -> None:
        closing = False
        idle = self._duplex_idle

        async def _send_task() -> None:
            nonlocal closing
            # instructions, voice and tools are immutable once the interaction exists
            await self._configured.wait()
            if self._closing:
                closing = True
                return
            self._create_sent = True
            await self._ws_send(ws_conn, self._create_event())
            created = self._created_fut
            timeout = (
                self._opts.conn_options.timeout if self._paused_for_inactivity else _CREATE_TIMEOUT
            )
            await asyncio.wait([created], timeout=timeout)
            if created.cancelled():
                closing = True
                return
            if not created.done():
                raise APIConnectionError("Gemini Live Duplex interaction was not created")
            if idle is not None:
                idle.connected()

            async for msg in self._msg_ch:
                if self._closing:
                    # what is still queued is the caller's, for a session that has ended
                    if msg.get("event_type") == "function_result":
                        self._log_unsent_result(msg, lost=False)
                    break
                is_result = msg.get("event_type") == "function_result"
                if is_result:
                    self._unsent_result = msg
                await self._ws_send(ws_conn, msg)
                if idle is not None:
                    idle.input_done(msg)
                if is_result:
                    self._unsent_result = None
                    self._result_lk_ids.pop(msg.get("call_id", ""), None)
                    if idle is not None:
                        idle.activity()

            await _disconnect()

        async def _disconnect() -> None:
            nonlocal closing
            closing = True
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    self._ws_send(ws_conn, {"event_type": "interaction.disconnect"}),
                    _CLOSE_TIMEOUT,
                )

        async def _keepalive_task() -> None:
            # silence fills any gap in the caller's audio, from creation until disconnect, so the
            # model can speak first and never stalls while the microphone is muted
            created = self._created_fut
            await asyncio.wait([created])
            if created.cancelled():
                return
            while True:
                # topped up before it runs dry, so the stream never falls behind real time
                now = time.perf_counter()
                if now - self._last_audio_pushed_at >= _KEEPALIVE_IDLE and (
                    idle is None or idle.accepting_audio
                ):
                    # the caller's last words, still buffered, go out before any silence
                    self._flush_input()
                    if now + _KEEPALIVE_INTERVAL / 2 >= self._audio_sent_until:
                        self._send_audio(_SILENCE_CHUNK, _KEEPALIVE_SAMPLES)
                await asyncio.sleep(_KEEPALIVE_INTERVAL / 2)

        monitor = utils.aio.WebSocketMonitor(
            ws_conn, liveness_timeout=self._opts.conn_options.liveness_timeout
        )

        def _closed_error(
            code: int | None, extra: object, *, retryable: bool = True
        ) -> APIConnectionError:
            reason = f": {extra}" if isinstance(extra, str) and extra else ""
            if code == _WS_CLOSE_INVALID_ARGUMENT:
                retryable = self._created_fut.done()
            elif code == _WS_CLOSE_POLICY_VIOLATION:
                retryable = False
            return APIConnectionError(
                f"Gemini Live Duplex connection closed unexpectedly (code {code}){reason}",
                retryable=retryable,
            )

        async def _recv_task() -> None:
            while True:
                try:
                    # raises APIConnectionError once the peer stops answering pings
                    msg = await monitor.receive()
                except WebSocketCloseError as e:
                    if closing:
                        return
                    raise _closed_error(e.close_code, e.body, retryable=e.retryable) from None
                except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError):
                    raise APIConnectionError("Gemini Live Duplex receive failed") from None
                if msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    if closing:
                        return
                    raise _closed_error(ws_conn.close_code, msg.extra)
                if msg.type not in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                    continue

                try:
                    event = json.loads(msg.data)
                except ValueError:
                    logger.warning("Gemini Live Duplex sent a frame that is not JSON; ignoring it")
                    continue
                if not isinstance(event, dict):
                    continue
                if self._closing:
                    # the framework is done with the session: a call or turn now has no one to
                    # handle it
                    continue
                if self._idle_requested:
                    kind = event.get("event_type")
                    if kind == "output.transcript.start":
                        if str(event.get("source", "")).lower() != "user":
                            continue
                    elif kind in ("output.transcript.delta", "output.transcript.stop"):
                        turn = self._transcripts.get(event.get("transcript_id", ""))
                        if turn is None or turn.source != "user":
                            continue
                    elif kind != "error" and kind not in _USAGE_EVENTS:
                        continue
                self.emit("gemini_server_event_received", event)
                try:
                    self._handle_event(event)
                except APIError:
                    raise
                except Exception as e:
                    logger.warning(
                        "failed to handle Gemini Live Duplex event",
                        extra={"type": event.get("event_type"), "error_type": type(e).__name__},
                    )

        send_task = asyncio.create_task(_send_task(), name="_send_task")
        recv_task = asyncio.create_task(_recv_task(), name="_recv_task")
        keepalive_task = asyncio.create_task(_keepalive_task(), name="_keepalive_task")
        tasks: list[asyncio.Task[Any]] = [send_task, recv_task, keepalive_task]
        if idle is not None:
            tasks.append(asyncio.create_task(idle.requested.wait()))
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
            if self._idle_requested and not self._closing:
                await utils.aio.cancel_and_wait(send_task, keepalive_task)
                await _disconnect()
                # The server may finish the user transcript and report final usage.
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(recv_task, 0.25)
        except APIConnectionError as e:
            if not self._idle_requested or not e.retryable:
                raise
        finally:
            if idle is not None:
                idle.disconnected()
            await utils.aio.cancel_and_wait(*tasks)
            await _close_quietly(ws_conn)

    async def _ws_send(
        self, ws_conn: aiohttp.ClientWebSocketResponse, event: dict[str, Any]
    ) -> None:
        self.emit("gemini_client_event_queued", event)
        etype = event.get("event_type")
        if lk_google_debug and etype not in ("input.audio.append", "input.video.append"):
            logger.debug("Gemini Live Duplex client event", extra={"lk.pii.event": event})
        try:
            await ws_conn.send_str(json.dumps(event))
        except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError):
            raise APIConnectionError("Gemini Live Duplex send failed") from None

    # inbound events

    def _handle_event(self, event: dict[str, Any]) -> None:
        etype = event.get("event_type", "")
        if lk_google_debug and etype != "output.audio.append":
            logger.debug("Gemini Live Duplex server event", extra={"lk.pii.event": event})

        if etype in ("interaction.created", "interaction.connected"):
            if self._reconnecting:
                self._reconnecting = False
                self._reset_for_reconnect()
                self.emit("session_reconnected", llm.RealtimeSessionReconnectedEvent())
            interaction_id = event.get("interaction_id") or event.get("id") or self._interaction_id
            if interaction_id != self._interaction_id:
                # usage is cumulative per interaction, so a new one counts from zero
                self._usage = {}
            self._interaction_id = interaction_id
            if self._created_at is None:
                self._created_at = time.perf_counter()
            if not self._created_fut.done():
                self._created_fut.set_result(None)
        elif etype == "output.audio.append":
            self._handle_output_audio(event)
        elif etype == "output.transcript.start":
            self._handle_transcript_start(event)
        elif etype == "output.transcript.delta":
            self._handle_transcript_delta(event)
        elif etype == "output.transcript.stop":
            if (
                transcript := self._transcripts.pop(event.get("transcript_id", ""), None)
            ) is not None:
                self._end_transcript(transcript)
        elif etype == "function_call":
            self._handle_function_call(event)
        elif etype == "error":
            self._handle_error(event)
        elif etype == "interaction.requires_reconnection":
            # a clean close follows; the next interaction is seeded with the conversation
            logger.debug("Gemini Live Duplex connection is draining")
            self._draining = True
        elif etype in _USAGE_EVENTS:
            status = event.get("status") if etype == "interaction.status_update" else "idle"
            if self._duplex_idle is not None and status:
                busy = str(status).lower() in ("in_progress", "requires_action")
                if busy != self._interaction_busy:
                    self._interaction_busy = busy
                    self._duplex_idle.activity()
            if isinstance(usage := event.get("usage"), dict):
                self._handle_usage(usage, cancelled=etype == "interaction.cancelled")
        elif lk_google_debug:
            logger.debug("unhandled Gemini Live Duplex event", extra={"type": etype})

    def _handle_output_audio(self, event: dict[str, Any]) -> None:
        # every frame is published, silence included: the adapter decides what plays
        if not (data := base64.b64decode(event.get("data") or "")):
            return
        frame = rtc.AudioFrame(
            data=data,
            sample_rate=_pcm_rate(event.get("mime_type")),
            num_channels=NUM_CHANNELS,
            samples_per_channel=len(data) // 2,
        )
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            self._audio_ch.send_nowait(llm.DuplexAudioFrame(frame=frame))

    def _handle_transcript_start(self, event: dict[str, Any]) -> None:
        transcript_id = event.get("transcript_id")
        if not transcript_id:
            return
        source: Literal["user", "model"] = (
            "user" if str(event.get("source", "")).lower() == "user" else "model"
        )
        if source == "user":
            # one caller turn at a time: a new one ends whatever is still open
            for open_id, open_transcript in list(self._transcripts.items()):
                if open_transcript.source == "user":
                    del self._transcripts[open_id]
                    self._end_transcript(open_transcript)
        elif (previous := self._transcripts.pop(transcript_id, None)) is not None:
            self._end_transcript(previous)
        transcript = self._transcripts[transcript_id] = _Transcript(
            source=source,
            message_id=utils.shortuuid("speech_"),
            # placed when it starts, so overlapping turns keep the order they were spoken in
            item=self._history.add_message(
                role="user" if source == "user" else "assistant", content=[]
            ),
        )
        if transcript.source == "user":
            self.emit("input_speech_started", llm.InputSpeechStartedEvent())

    def _handle_transcript_delta(self, event: dict[str, Any]) -> None:
        # interim deltas are revised later; only the settled text is kept
        if str(event.get("transcription_type", "")).lower() == "interim":
            return
        if not (text := event.get("text")):
            return
        transcript = self._transcripts.get(event.get("transcript_id", ""))
        if transcript is None:
            return
        transcript.text += text
        if transcript.source == "user":
            self.emit(
                "input_audio_transcription_completed",
                llm.InputTranscriptionCompleted(
                    item_id=transcript.message_id,
                    transcript=transcript.text,
                    is_final=False,
                    turn_started_at=transcript.started_at,
                ),
            )
        else:
            self.emit("transcript_delta", llm.DuplexOutputTranscriptDelta(text=text))

    def _end_transcript(self, transcript: _Transcript) -> None:
        if text := transcript.text.strip():
            transcript.item.content = [text]
        if transcript.source != "user":
            return
        if transcript.text:
            self.emit(
                "input_audio_transcription_completed",
                llm.InputTranscriptionCompleted(
                    item_id=transcript.message_id,
                    transcript=transcript.text,
                    is_final=True,
                    turn_started_at=transcript.started_at,
                ),
            )
        self.emit(
            "input_speech_stopped", llm.InputSpeechStoppedEvent(user_transcription_enabled=False)
        )

    def _handle_function_call(self, event: dict[str, Any]) -> None:
        call_id, name = event.get("call_id"), event.get("name")
        if not call_id or not name:
            logger.warning(
                "Gemini Live Duplex dropping function call with missing fields",
                extra={"call_id": call_id, "function": name},
            )
            return
        if (call_id, self._epoch) in self._calls.values():
            return
        lk_call_id = utils.shortuuid("call_")
        self._calls[lk_call_id] = (call_id, self._epoch)
        arguments = event.get("arguments")
        fnc_call = llm.FunctionCall(
            call_id=lk_call_id,
            name=name,
            arguments=arguments if isinstance(arguments, str) else json.dumps(arguments or {}),
        )
        self._history.items.append(fnc_call)
        self.emit("function_call", fnc_call)

    def _handle_error(self, event: dict[str, Any]) -> None:
        error = event.get("error", event)
        logger.error("Gemini Live Duplex returned an error", extra={"lk.pii.error": error})
        message = error.get("message") if isinstance(error, dict) else None
        kind = _classify_error(error, created=self._created_fut.done())
        api_error = APIError(
            message=f"Gemini Live Duplex returned an error: {message or error}",
            body=error,
            retryable=kind != "fatal",
        )
        if kind != "request":
            raise api_error
        if self._idle_requested:
            return
        self._emit_error(api_error, recoverable=True)

    def _handle_usage(self, usage: dict[str, Any], *, cancelled: bool) -> None:
        # reported cumulatively per interaction, so only the delta goes to the collectors
        previous, self._usage = self._usage, usage

        def _delta(key: str) -> int:
            now, before = usage.get(key), previous.get(key)
            if not isinstance(now, (int, float)):
                return 0
            return max(0, int(now) - (int(before) if isinstance(before, (int, float)) else 0))

        def _by_modality(key: str) -> dict[str, int]:
            tokens = {"audio_tokens": 0, "text_tokens": 0, "image_tokens": 0}
            for counts, sign in ((usage.get(key), 1), (previous.get(key), -1)):
                for entry in counts if isinstance(counts, list) else []:
                    name = f"{str(entry.get('modality', '')).lower()}_tokens"
                    if name in tokens and isinstance(entry.get("tokens"), int):
                        tokens[name] += sign * entry["tokens"]
            return {name: max(0, n) for name, n in tokens.items()}

        # duplex bills per second of the session, with video at its own rate
        seconds = _delta("total_audio_seconds") + _delta("total_audio_video_seconds")
        # thoughts and tool prompts bill as output and input, and count in the total
        input_tokens = _delta("total_input_tokens") + _delta("total_tool_use_tokens")
        output_tokens = _delta("total_output_tokens") + _delta("total_thought_tokens")
        total_tokens = _delta("total_tokens")
        if not (seconds or input_tokens or output_tokens or total_tokens):
            return
        self.emit(
            "metrics_collected",
            RealtimeModelMetrics(
                timestamp=time.time(),
                request_id=self._interaction_id or "",
                label=self._duplex_model_impl.label,
                session_duration=float(seconds),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                cancelled=cancelled,
                input_token_details=RealtimeModelMetrics.InputTokenDetails(
                    **_by_modality("input_tokens_by_modality"),
                    cached_tokens=_delta("total_cached_tokens"),
                ),
                output_token_details=RealtimeModelMetrics.OutputTokenDetails(
                    **_by_modality("output_tokens_by_modality")
                ),
                metadata=Metadata(
                    model_name=self._duplex_model_impl.model,
                    model_provider=self._duplex_model_impl.provider,
                ),
            ),
        )

    def _emit_error(self, error: Exception, recoverable: bool) -> None:
        self.emit(
            "error",
            llm.RealtimeModelError(
                timestamp=time.time(),
                label=self._duplex_model_impl.label,
                error=error,
                recoverable=recoverable,
            ),
        )

    # DuplexSession interface

    @property
    def interaction_id(self) -> str | None:
        """The service's id for the current interaction."""
        return self._interaction_id

    @property
    def audio_stream(self) -> AsyncIterable[llm.DuplexAudioFrame]:
        return self._audio_ch

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools.copy()

    @property
    def background_work_running(self) -> bool:
        if self._duplex_idle is not None and (self._interaction_busy or self._result_lk_ids):
            return True
        return any(epoch == self._epoch for _, epoch in self._calls.values())

    def _accepts_input(self) -> bool:
        # audio before the interaction exists would reach it as one stale burst
        return (
            not self._msg_ch.closed
            and self._created_fut.done()
            and not self._created_fut.cancelled()
        )

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if not self._accepts_input():
            return
        self._last_audio_pushed_at = time.perf_counter()
        self._input_pending = True
        if frame.num_channels != NUM_CHANNELS:
            # the resampler changes the rate only, so the channels are mixed down first
            frame = _downmix(frame)
        if self._input_resampler and frame.sample_rate != self._input_resampler._input_rate:
            self._flush_resampler()
        if self._input_resampler is None and frame.sample_rate != INPUT_SAMPLE_RATE:
            self._input_resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate,
                output_rate=INPUT_SAMPLE_RATE,
                num_channels=NUM_CHANNELS,
            )
        frames = self._input_resampler.push(frame) if self._input_resampler else [frame]
        for f in frames:
            for nf in self._bstream.write(f.data.tobytes()):
                self._send_frame(nf)

    def _clear_idle_audio(self) -> None:
        self._reset_input()
        if idle := self._duplex_idle:
            dropped = idle.clear_queued_audio(
                self._msg_ch, lambda msg: msg.get("event_type") == "input.audio.append"
            )
            # Keepalive must still account for the audio that survived the clear.
            size = sum(len(base64.b64decode(msg["data"])) for msg in dropped)
            self._audio_sent_until -= size / (2 * NUM_CHANNELS * INPUT_SAMPLE_RATE)

    def _flush_input(self) -> None:
        if not self._input_pending:
            return
        self._input_pending = False
        self._flush_resampler()
        for nf in self._bstream.flush():
            self._send_frame(nf)

    def _flush_resampler(self) -> None:
        if self._input_resampler is None:
            return
        for f in self._input_resampler.flush():
            for nf in self._bstream.write(f.data.tobytes()):
                self._send_frame(nf)
        # a flushed resampler starts over on the next audio
        self._input_resampler = None

    def _send_frame(self, frame: rtc.AudioFrame) -> None:
        data = base64.b64encode(frame.data).decode("ascii")
        msg = self._send_audio(data, frame.samples_per_channel)
        if idle := self._duplex_idle:
            idle.last_input = msg

    def _send_audio(self, data: str, samples: int) -> dict[str, Any]:
        now = time.perf_counter()
        self._audio_sent_until = max(self._audio_sent_until, now) + samples / INPUT_SAMPLE_RATE
        event = {"event_type": "input.audio.append", "data": data}
        self.send_event(event)
        return event

    def push_video(self, frame: rtc.VideoFrame) -> None:
        if not self._accepts_input():
            return
        now = time.perf_counter()
        if now - self._last_video_at < _MIN_VIDEO_INTERVAL:
            return
        self._last_video_at = now
        encoded = images.encode(frame, replace(self._opts.image_encode_options, format="JPEG"))
        self.send_event(
            {
                "event_type": "input.video.append",
                "mime_type": "image/jpeg",
                "data": base64.b64encode(encoded).decode("ascii"),
            }
        )

    async def aclose(self) -> None:
        await super().aclose()
        if not self._created_fut.done():
            self._created_fut.cancel()
        self._msg_ch.close()
        if self._between_interactions:
            self._main_atask.cancel()
        # waited on rather than awaited, so the caller's own cancellation still reaches it
        await asyncio.wait([self._main_atask], timeout=_CLOSE_TIMEOUT)
        if not self._main_atask.done():
            # a send held up by a peer that stopped reading
            self._main_atask.cancel()
            await asyncio.wait([self._main_atask])
        if not self._main_atask.cancelled():
            # a failure was already reported as an error event
            self._main_atask.exception()

    # framework hooks

    async def _update_instructions(self, instructions: str) -> None:
        if self._create_sent and instructions != self._instructions:
            raise llm.RealtimeError(
                "Gemini Live Duplex instructions are immutable after the interaction starts"
            )
        self._instructions = instructions

    async def _update_tools(self, tools: list[llm.Tool]) -> None:
        new_tools = llm.ToolContext(tools)
        if self._create_sent and new_tools != self._tools:
            # the server refuses to add or remove a hosted tool mid-session
            if {t.id for t in new_tools.provider_tools} != {
                t.id for t in self._tools.provider_tools
            }:
                raise llm.RealtimeError(
                    "Gemini Live Duplex hosted tools such as Google Search are immutable after "
                    "the interaction starts; only function tools can change"
                )
            tools_wire = _build_tools(
                new_tools.flatten(), warn=False, provider_tool=self._provider_tool_schema
            )
            self.send_event({"event_type": "interaction.update", "tools": tools_wire})
        self._tools = new_tools

    async def _append_items(self, items: list[llm.ChatItem]) -> None:
        # tool results answer the model's calls; before the interaction exists, the conversation
        # seeds it, and after that there is no other way to add to its context
        dropped: list[str] = []
        for item in items:
            if not self._create_sent and (
                isinstance(item, (llm.FunctionCall, llm.FunctionCallOutput))
                or (isinstance(item, llm.ChatMessage) and item.role in ("user", "assistant"))
            ):
                self._history.items.append(item)
                continue
            if isinstance(item, llm.FunctionCallOutput) and (self._closing or self._msg_ch.closed):
                call = self._calls.pop(item.call_id, None)
                _log_dropped_result(item.name, item.call_id, call[0] if call else None, lost=False)
            elif isinstance(item, llm.FunctionCallOutput) and item.call_id in self._calls:
                call_id, epoch = self._calls.pop(item.call_id)
                if epoch != self._epoch:
                    _log_dropped_result(item.name, item.call_id, call_id, lost=True)
                    continue
                self._result_lk_ids[call_id] = item.call_id
                self._history.items.append(item)
                if not item.reply_required:
                    logger.warning(
                        "a tool result wants no reply, but Gemini Live Duplex may speak about it "
                        "anyway: the API has no way to send a result silently",
                        extra={"function": item.name},
                    )
                self.send_event(
                    {
                        "event_type": "function_result",
                        "call_id": call_id,
                        "name": item.name,
                        "is_error": item.is_error,
                        "result": _to_result(item.output),
                    }
                )
            elif isinstance(item, (llm.ChatMessage, llm.FunctionCall, llm.FunctionCallOutput)):
                dropped.append(item.id)
        if dropped:
            logger.warning(
                "Gemini Live Duplex accepts no context besides tool results; ignoring items",
                extra={"item_ids": dropped},
            )

    def _update_options(
        self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN
    ) -> None:
        # the framework passes its own setting on every options update, usually None
        if is_given(tool_choice) and tool_choice not in (None, "auto"):
            logger.warning("tool_choice is not supported by Gemini Live Duplex, ignoring")


def _build_tools(
    tools: list[llm.Tool],
    *,
    warn: bool = True,
    provider_tool: Callable[[llm.ProviderTool, bool], dict[str, Any] | None] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tool in tools:
        if isinstance(tool, llm.FunctionTool):
            schema = llm.utils.build_legacy_openai_schema(tool, internally_tagged=True)
            schema["parameters"] = _portable_parameters(schema["parameters"], schema["name"], warn)
            out.append(schema)
        elif isinstance(tool, llm.RawFunctionTool):
            schema = dict(tool.info.raw_schema)
            schema.pop("meta", None)
            schema["type"] = "function"
            if isinstance(schema.get("parameters"), dict):
                schema["parameters"] = _portable_parameters(
                    schema["parameters"], schema.get("name"), warn
                )
            out.append(schema)
        elif (
            isinstance(tool, llm.ProviderTool)
            and provider_tool is not None
            and (wire := provider_tool(tool, warn)) is not None
        ):
            out.append(wire)
        elif warn:
            logger.warning(
                "Gemini Live Duplex ignores unsupported tool", extra={"tool": type(tool).__name__}
            )
    return out


async def _close_quietly(ws_conn: aiohttp.ClientWebSocketResponse) -> None:
    with contextlib.suppress(Exception):
        await asyncio.wait_for(ws_conn.close(), _CLOSE_TIMEOUT)


def _log_dropped_result(
    name: Any, call_id: str | None, server_call_id: str | None, *, lost: bool
) -> None:
    """``call_id`` is the framework's, ``server_call_id`` the interaction's."""
    extra = {"function": name, "call_id": call_id, "server_call_id": server_call_id}
    if lost:
        logger.warning(
            "Gemini Live Duplex dropping a tool result: the interaction that made the call was "
            "lost to a reconnect",
            extra=extra,
        )
    else:
        logger.debug(
            "Gemini Live Duplex discarding a tool result: the session is closed", extra=extra
        )


def _input_steps(chat_ctx: llm.ChatContext) -> list[dict[str, Any]]:
    """The conversation as the ``input`` steps that seed a new interaction."""
    outputs = {
        item.call_id: item for item in chat_ctx.items if isinstance(item, llm.FunctionCallOutput)
    }
    steps: list[dict[str, Any]] = []
    for item in chat_ctx.items:
        if isinstance(item, llm.ChatMessage) and (text := (item.text_content or "").strip()):
            kind = "user_input" if item.role == "user" else "model_output"
            steps.append({"type": kind, "content": [{"type": "text", "text": text}]})
        elif isinstance(item, llm.FunctionCall) and (output := outputs.get(item.call_id)):
            # a call goes in only with its result, as the new interaction never ran it
            steps.append(
                {
                    "type": "function_call",
                    "id": item.call_id,
                    "name": item.name,
                    "arguments": _to_result(item.arguments or "{}"),
                }
            )
            steps.append(
                {
                    "type": "function_result",
                    "call_id": item.call_id,
                    "name": item.name,
                    "is_error": output.is_error,
                    "result": _to_result(output.output),
                }
            )
    return steps


_SCHEMA_DEFS = ("$defs", "definitions")
_SCHEMA_MAPS = ("properties", "patternProperties")
_SCHEMA_LITERALS = ("default", "enum", "const", "examples")


_MISSING = object()


class _TooLarge(Exception):
    pass


class _TooDeep(Exception):
    pass


def _portable_parameters(schema: dict[str, Any], name: Any, warn: bool) -> dict[str, Any]:
    """Tool parameters as an object schema with its local ``$ref``s inlined.

    One that is too large or nested too deep to inline is sent as defined instead.
    """
    try:
        portable = _portable_schema(schema)
    except Exception as e:
        if warn:
            error_type = type(e)
            reason = (
                "too large to inline"
                if issubclass(error_type, _TooLarge)
                else "nested too deep to inline"
                if issubclass(error_type, _TooDeep)
                else "not inlinable"
            )
            logger.warning(
                f"Gemini Live Duplex sends a tool's parameters with their $refs: {reason}",
                extra={"function": name},
            )
        return schema if _is_object_schema(schema) else {**schema, "type": "object"}
    if not isinstance(portable, dict) or not _is_object_schema(portable, default=True):
        logger.debug("Gemini Live Duplex sends tool parameters that are not an object as empty")
        return {"type": "object", "properties": {}}
    return portable if "type" in portable else {**portable, "type": "object"}


def _weight(value: Any) -> int:
    return 1 + len(value) // _SCHEMA_UNIT_CHARS if isinstance(value, str) else 1


def _is_array_index(part: str) -> bool:
    """RFC 6901: ``0``, or ASCII digits without a leading zero."""
    return part == "0" or (part.isascii() and part.isdigit() and part[0] != "0")


def _is_object_schema(schema: dict[str, Any], *, default: bool = False) -> bool:
    kind = schema.get("type")
    if kind is None:
        return default
    return kind == "object" or (isinstance(kind, list) and "object" in kind)


def _portable_schema(schema: dict[str, Any]) -> Any:
    """The JSON Schema with its local ``$ref``s inlined and pydantic's ``title``s dropped.

    A ``$ref``'s sibling keywords win over the schema it names. A reference that is external, an
    anchor, missing, or back to a definition being expanded is left open. Raises ``_TooLarge``
    once it would weigh more than ``_MAX_INLINED_SCHEMA_UNITS``, and ``_TooDeep`` past
    ``_MAX_INLINED_SCHEMA_DEPTH`` nested levels.
    """
    # a definition's expansion, its weight and its height, kept only when it left no
    # definition being expanded around it open, so it reads the same wherever it is reused
    expanded: dict[str, tuple[Any, int, int]] = {}
    targets: dict[str, Any] = {}
    nodes = 0
    # the deepest level the walk has reached so far
    reached = 0

    def _count(n: int) -> None:
        nonlocal nodes
        nodes += n
        if nodes > _MAX_INLINED_SCHEMA_UNITS:
            raise _TooLarge

    def _count_literal(value: Any) -> int:
        if isinstance(value, dict):
            return 1 + sum(_weight(k) + _count_literal(v) for k, v in value.items())
        if isinstance(value, list):
            return 1 + sum(_count_literal(v) for v in value)
        return _weight(value)

    def _pointer(ref: str) -> Any:
        if ref not in targets:
            targets[ref] = _follow(ref)
        return targets[ref]

    def _follow(ref: str) -> Any:
        # a $ref fragment is percent-encoded before it is a JSON pointer
        pointer = unquote(ref[1:]) if ref.startswith("#") else None
        if pointer is None or (pointer and not pointer.startswith("/")):
            return _MISSING
        node: Any = schema
        for part in pointer[1:].split("/") if pointer else []:
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif isinstance(node, list) and _is_array_index(part) and int(part) < len(node):
                node = node[int(part)]
            else:
                return _MISSING
        return node

    def _walk(node: Any, path: frozenset[str], depth: int) -> tuple[Any, frozenset[str]]:
        nonlocal reached
        if depth > _MAX_INLINED_SCHEMA_DEPTH:
            raise _TooDeep
        reached = max(reached, depth)
        if isinstance(node, list):
            _count(1)
            items: list[Any] = []
            cut: frozenset[str] = frozenset()
            for item in node:
                value, c = _walk(item, path, depth + 1)
                items.append(value)
                cut |= c
            return items, cut
        if not isinstance(node, dict):
            # boolean schemas included
            _count(_weight(node))
            return node, frozenset()
        ref = node.get("$ref")
        if isinstance(ref, str):
            cut = frozenset()
            if ref in expanded:
                resolved, size, height = expanded[ref]
                if depth + 1 + height > _MAX_INLINED_SCHEMA_DEPTH:
                    raise _TooDeep
                reached = max(reached, depth + 1 + height)
                _count(size)
            elif ref in path:
                resolved, cut = {}, frozenset({ref})
            elif (target := _pointer(ref)) is _MISSING:
                logger.debug(
                    "Gemini Live Duplex leaves a tool schema $ref open", extra={"ref": ref}
                )
                resolved = {}
            else:
                before, outer_reached, reached = nodes, reached, depth + 1
                resolved, cut = _walk(target, path | {ref}, depth + 1)
                height, reached = reached - (depth + 1), max(outer_reached, reached)
                cut -= {ref}
                if not cut:
                    expanded[ref] = (resolved, nodes - before, height)
            siblings, sibling_cut = _walk(
                {k: v for k, v in node.items() if k != "$ref"}, path, depth
            )
            cut |= sibling_cut
            if not siblings:
                return resolved, cut
            if not isinstance(resolved, dict):
                return (siblings, cut) if resolved is True else (resolved, cut)
            return {**resolved, **siblings}, cut
        _count(1)
        out: dict[str, Any] = {}
        cut = frozenset()
        for key, value in node.items():
            # a discriminator names the union's $defs, which are inlined away
            if key in _SCHEMA_DEFS or key in ("title", "discriminator"):
                continue
            _count(_weight(key))
            if key in _SCHEMA_LITERALS:
                _count(_count_literal(value))
                out[key] = value
            elif key in _SCHEMA_MAPS and isinstance(value, dict):
                _count(1)
                props: dict[str, Any] = {}
                for name, prop in value.items():
                    _count(_weight(name))
                    props[name], c = _walk(prop, path, depth + 1)
                    cut |= c
                out[key] = props
            else:
                out[key], c = _walk(value, path, depth + 1)
                cut |= c
        return out, cut

    return _walk(schema, frozenset(), 0)[0]


def _pcm_rate(mime_type: Any) -> int:
    """The sample rate of ``audio/pcm;rate=N``, or the documented 24 kHz."""
    if isinstance(mime_type, str):
        for param in mime_type.split(";")[1:]:
            key, _, value = param.strip().partition("=")
            if key == "rate" and value.isdigit() and int(value) > 0:
                return int(value)
    return OUTPUT_SAMPLE_RATE


def _to_result(output: str) -> dict[str, Any]:
    """A tool output as the JSON object ``function_result`` carries."""
    try:
        parsed = json.loads(output, parse_constant=_reject_constant)
    except (TypeError, ValueError):
        return {"result": output}
    return parsed if isinstance(parsed, dict) else {"result": output}


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def _classify_error(error: object, *, created: bool) -> Literal["fatal", "retry", "request"]:
    """What an error event means for the session.

    Before the interaction exists, a refusal is fatal unless transient (``retry``). Once it
    exists, lost access is fatal and anything else refused one ``request``.
    """
    status: Any = None
    code: Any = None
    if isinstance(error, dict):
        status, code = error.get("status"), error.get("code")
        if isinstance(code, str):
            status, code = status or code, None
    status = status.upper() if isinstance(status, str) else None
    code = code if isinstance(code, int) else None

    def _matches(statuses: frozenset[str], codes: frozenset[int]) -> bool:
        return status in statuses or code in codes

    if not created:
        if _matches(_FATAL_ERROR_STATUSES, _FATAL_ERROR_CODES | _FATAL_RPC_CODES):
            return "fatal"
        return "retry"
    if _matches(_AUTH_ERROR_STATUSES, _AUTH_ERROR_CODES):
        return "fatal"
    return "request"


def _downmix(frame: rtc.AudioFrame) -> rtc.AudioFrame:
    samples = np.frombuffer(frame.data, dtype=np.int16).reshape(-1, frame.num_channels)
    mono = samples.mean(axis=1).astype(np.int16)
    return rtc.AudioFrame(
        data=mono.tobytes(),
        sample_rate=frame.sample_rate,
        num_channels=1,
        samples_per_channel=len(mono),
    )
