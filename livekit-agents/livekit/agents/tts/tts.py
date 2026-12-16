from __future__ import annotations

import asyncio
import contextlib
import datetime
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterable, AsyncIterator, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import TracebackType
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, TypeVar

from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field

from livekit import rtc
from livekit.agents.metrics.base import Metadata

from .._exceptions import APIError, APIStatusError
from ..log import _api_error_log_fields, logger
from ..metrics import TTSMetrics
from ..telemetry import gen_ai as gen_ai_telemetry, trace_types, tracer
from ..types import (
    DEFAULT_API_CONNECT_OPTIONS,
    USERDATA_TIMED_TRANSCRIPT,
    USERDATA_TTS_STARTED_TIME,
    APIConnectOptions,
)
from ..utils import aio, audio, codecs, log_exceptions, resolve_env_int, shortuuid

if TYPE_CHECKING:
    from ..llm.chat_context import MetricsMetadata
    from ..voice.agent_session import SpeechSteeringOptions
    from ..voice.io import TimedString

lk_dump_tts = resolve_env_int("LK_DUMP_TTS")


@dataclass
class SynthesizedAudio:
    frame: rtc.AudioFrame
    """Synthesized audio frame"""
    request_id: str
    """Request ID (one segment could be made up of multiple requests)"""
    is_final: bool = False
    """Whether this is latest frame of the segment"""
    segment_id: str = ""
    """Segment ID, each segment is separated by a flush (streaming only)"""
    delta_text: str = ""
    """Current segment of the synthesized audio (streaming only)"""


@dataclass
class TTSCapabilities:
    streaming: bool
    """Whether this TTS supports streaming (generally using websockets)"""
    aligned_transcript: bool = False
    """Whether this TTS supports aligned transcripts with word timestamps"""


# set inside a FallbackAdapter's recovery probes and inherited by what they start, so a probe's
# failure is not emitted on the instance; TTS.emit clears it while listeners run
_in_recovery_probe: ContextVar[bool] = ContextVar("tts_fallback_in_recovery_probe", default=False)


class _ProbeDispatch(threading.local):
    # while TTS.emit runs listeners: whether the event came from a recovery probe (plain state,
    # so a wrapper re-emitting synchronously keeps it and a task a listener starts does not)
    from_probe: bool = False


_probe_dispatch = _ProbeDispatch()


def _event_from_probe() -> bool:
    """Whether the event whose listeners are running came from a recovery probe."""
    return _probe_dispatch.from_probe


@dataclass
class MarkupInfo:
    """What the expressive markup pipeline can do with a given voice."""

    nonverbals: dict[str, list[str]] = field(default_factory=dict)
    """``NonverbalOptions`` field -> the labels it governs; an absent field is a no-op"""


class TTSError(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    type: Literal["tts_error"] = "tts_error"
    timestamp: float
    label: str
    error: Exception = Field(..., exclude=True)
    recoverable: bool


TEvent = TypeVar("TEvent")


class TTS(
    ABC,
    rtc.EventEmitter[Literal["metrics_collected", "error"] | TEvent],
    Generic[TEvent],
):
    class Markup:
        """Declares TTS markup capabilities for the expressive pipeline.

        Plugins override this inner class to declare which markup dialect the TTS speaks:
        what the LLM is taught to write, and how those markers are normalized and lowered
        to the provider's native syntax before synthesis. Stripping markup back out is not
        here — the transcript sinks do it provider-agnostically (see
        ``_provider_format.split_all_markup``).
        """

        def __init__(self, tts: TTS) -> None:
            self._tts = tts

        def _provider_key(self) -> str:
            """Key into the shared ``_provider_format`` markup tables, or "" for none.

            Plugins override this to opt into markup support; the default ("") means
            no markup instructions, normalization, or conversion are applied. The other
            markup methods delegate through this key, so a plugin only needs to override
            ``_provider_key``.
            """
            return ""

        @property
        def info(self) -> MarkupInfo:
            """The queryable markup matrix for this voice."""
            from ._provider_format import supported_nonverbals

            return MarkupInfo(nonverbals=supported_nonverbals(self._provider_key()))

        def llm_instructions(
            self, *, speech_steering: SpeechSteeringOptions | None = None
        ) -> str | None:
            """Return instructions for the LLM describing available markup tags.

            The framework injects this into the LLM system prompt when expressive mode
            is active. Returns ``None`` if this TTS has no markup support. When
            *speech_steering* is given, sounds it disables are omitted from the
            advertised vocabulary.
            """
            from ._provider_format import llm_instructions

            return llm_instructions(self._provider_key(), speech_steering)

        def normalize(self, text: str) -> str:
            """Fix common LLM markup mistakes (e.g. unclosed self-closing tags)."""
            from ._provider_format import normalize_markup

            return normalize_markup(self._provider_key(), text)

        def convert(self, text: str) -> str:
            """Convert framework-standard markup to the provider's native format.

            Called before text is sent to the TTS; a no-op when the provider declares
            no markup. Plugins that use non-XML formats (e.g. square brackets) opt in
            via ``_provider_key`` so ``<expression value="..."/>`` becomes native syntax.
            """
            from ._provider_format import convert_markup

            return convert_markup(self._provider_key(), text)

    def __init__(
        self,
        *,
        capabilities: TTSCapabilities,
        sample_rate: int,
        num_channels: int,
    ) -> None:
        super().__init__()
        self._capabilities = capabilities
        self._sample_rate = sample_rate
        self._num_channels = num_channels
        self._label = f"{type(self).__module__}.{type(self).__name__}"
        self._markup = self.Markup(self)
        # Whether expressive is active for the current turn, set by the framework
        # before each synthesis. TTS implementations that tokenize their own input
        # read this to batch into larger chunks (continuous prosody); False (the
        # default) means per-sentence chunking. See `_set_expressive`.
        self._expressive: bool = False

    def emit(self, event: Literal["metrics_collected", "error"] | TEvent, *args: Any) -> None:
        # listeners never run as part of a recovery probe (see `_in_recovery_probe`); they can
        # still tell a probe's events apart through `_event_from_probe`
        outer_from_probe = _probe_dispatch.from_probe
        probe_token = _in_recovery_probe.set(False)
        _probe_dispatch.from_probe = probe_token.old_value is True or outer_from_probe
        try:
            super().emit(event, *args)
        finally:
            _probe_dispatch.from_probe = outer_from_probe
            _in_recovery_probe.reset(probe_token)

    @property
    def _supports_synthesize(self) -> bool:
        """Whether ``synthesize()`` works. A streaming-only TTS returns False, and a
        FallbackAdapter then checks its recovery with ``stream()``."""
        return True

    def _recovery_text(self) -> str:
        """The text a FallbackAdapter synthesizes to check whether this TTS has recovered.

        A short fixed phrase. A TTS that only accepts input in a specific format (such as
        SSML) overrides this to return the phrase in that format.
        """
        return "Hello world, this is a recovery test."

    @property
    def markup(self) -> Markup:
        """Access TTS markup capabilities (instructions for LLM, text stripping)."""
        return self._markup

    def _set_expressive(self, enabled: bool) -> None:
        """Framework-internal: mark whether expressive is active for this turn.

        Called by the voice pipeline before each synthesis. TTS implementations widen
        their input chunking when enabled; a no-op for TTS that don't tokenize their
        own input.
        """
        self._expressive = enabled

    @property
    def label(self) -> str:
        return self._label

    @property
    def model(self) -> str:
        """Get the model name/identifier for this TTS instance.

        Returns:
            The model name if available, "unknown" otherwise.

        Note:
            Plugins should override this property to provide their model information.
        """
        return "unknown"

    @property
    def provider(self) -> str:
        """Get the provider name/identifier for this TTS instance.

        Returns:
            The provider name if available, "unknown" otherwise.

        Note:
            Plugins should override this property to provide their provider information.
        """
        return "unknown"

    @property
    def metrics_metadata(self) -> MetricsMetadata:
        """Metadata used to label turn metrics emitted for this TTS instance."""
        return {"model_name": self.model, "model_provider": self.provider}

    @property
    def capabilities(self) -> TTSCapabilities:
        return self._capabilities

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def num_channels(self) -> int:
        return self._num_channels

    @abstractmethod
    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream: ...

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        raise NotImplementedError(
            "streaming is not supported by this TTS, please use a different TTS or use a StreamAdapter"  # noqa: E501
        )

    def _synthesize_with_stream(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        """Helper method to implement synthesize() using stream() for TTS providers
        that only support streaming inference.

        This creates a stream, pushes the text as a single chunk, ends the input,
        and returns a ChunkedStream wrapper around it.
        """
        return _ChunkedStreamFromStream(
            tts=self,
            input_text=text,
            conn_options=conn_options,
        )

    def prewarm(self) -> None:
        """Pre-warm connection to the TTS service"""
        pass

    async def aclose(self) -> None: ...

    async def __aenter__(self) -> TTS:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()


@contextlib.contextmanager
def _attempt_span(name: str | None, tts: TTS) -> Iterator[trace.Span]:
    """One retry attempt's span, or the request span itself when ``name`` is None."""
    if name is None:
        yield trace.get_current_span()
        return

    with tracer.start_as_current_span(name) as span:
        # a failed attempt names the model it asked without opening its parent
        gen_ai_telemetry.set_request_attributes(
            span, operation=None, provider=tts.provider, model=tts.model
        )
        yield span


class ChunkedStream(ABC):
    """Used by the non-streamed synthesize API, some providers support chunked http responses"""

    _tts_request_span_name: ClassVar[str] = "tts_request"
    # None runs each attempt in the request span (an adapter whose wrapped streams have their own)
    _tts_attempt_span_name: ClassVar[str | None] = "tts_request_run"

    def __init__(
        self,
        *,
        tts: TTS,
        input_text: str,
        conn_options: APIConnectOptions,
    ) -> None:
        self._input_text = input_text
        self._tts = tts
        self._conn_options = conn_options
        # created inside a FallbackAdapter recovery check: never retried, whatever the
        # options a TTS built this stream with
        self._in_recovery_check = _in_recovery_probe.get()
        # Direct consumers can discard stale frames by request_id; adapters that forward
        # frames under a single outer request_id opt out of retrying once audio is emitted.
        self._retry_after_audio = True
        # the full text is submitted to the provider at creation time
        self._started_time: float = time.perf_counter()
        self._event_ch = aio.Chan[SynthesizedAudio]()
        self._input_tokens = 0
        self._output_tokens = 0
        self._acquire_time: float = 0.0
        self._connection_reused: bool = False

        self._tee = aio.itertools.tee(self._event_ch, 2)
        self._event_aiter, monitor_aiter = self._tee
        self._current_attempt_has_error = False
        self._metrics_task = asyncio.create_task(
            self._metrics_monitor_task(monitor_aiter), name="TTS._metrics_task"
        )

        async def _traceable_main_task() -> None:
            with tracer.start_as_current_span(self._tts_request_span_name, end_on_exit=False):
                await self._main_task()

        self._synthesize_task = asyncio.create_task(
            _traceable_main_task(), name="TTS._synthesize_task"
        )
        self._synthesize_task.add_done_callback(lambda _: self._event_ch.close())

        self._tts_request_span: trace.Span | None = None

    @property
    def input_text(self) -> str:
        return self._input_text

    @property
    def done(self) -> bool:
        return self._synthesize_task.done()

    @property
    def exception(self) -> BaseException | None:
        return self._synthesize_task.exception()

    def _set_token_usage(self, *, input_tokens: int = 0, output_tokens: int = 0) -> None:
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens

    async def _metrics_monitor_task(self, event_aiter: AsyncIterable[SynthesizedAudio]) -> None:
        """Task used to collect metrics"""

        start_time = time.perf_counter()
        audio_duration = 0.0
        ttfb = -1.0
        request_id = ""

        async for ev in event_aiter:
            request_id = ev.request_id
            if ttfb == -1.0:
                ttfb = time.perf_counter() - start_time

            audio_duration += ev.frame.duration

        duration = time.perf_counter() - start_time

        if self._current_attempt_has_error:
            return

        metrics = TTSMetrics(
            timestamp=time.time(),
            request_id=request_id,
            ttfb=ttfb,
            duration=duration,
            characters_count=len(self._input_text),
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            audio_duration=audio_duration,
            cancelled=self._synthesize_task.cancelled(),
            label=self._tts._label,
            streamed=False,
            acquire_time=self._acquire_time,
            connection_reused=self._connection_reused,
            metadata=Metadata(model_name=self._tts.model, model_provider=self._tts.provider),
        )
        if self._tts_request_span:
            self._tts_request_span.set_attribute(
                trace_types.ATTR_TTS_METRICS, metrics.model_dump_json()
            )
        self._tts.emit("metrics_collected", metrics)

    async def collect(self) -> rtc.AudioFrame:
        """Utility method to collect every frame in a single call"""
        frames = []
        async for ev in self:
            frames.append(ev.frame)

        return rtc.combine_audio_frames(frames)

    @abstractmethod
    async def _run(self, output_emitter: AudioEmitter) -> None: ...

    async def _main_task(self) -> None:
        self._tts_request_span = current_span = trace.get_current_span()
        current_span.set_attributes(
            {
                trace_types.ATTR_TTS_STREAMING: False,
                trace_types.ATTR_TTS_LABEL: self._tts.label,
            }
        )
        # an adapter names the instance expected to serve; the one that did is its response
        gen_ai_telemetry.set_request_attributes(
            current_span, operation=None, provider=self._tts.provider, model=self._tts.model
        )

        max_retry = 0 if self._in_recovery_check else self._conn_options.max_retry
        for i in range(max_retry + 1):
            output_emitter = AudioEmitter(label=self._tts.label, dst_ch=self._event_ch)
            try:
                with _attempt_span(self._tts_attempt_span_name, self._tts) as attempt_span:
                    attempt_span.set_attribute(trace_types.ATTR_RETRY_COUNT, i)
                    await self._run(output_emitter)

                output_emitter.end_input()
                # wait for all audio frames to be pushed & propagate errors
                await output_emitter.join()

                if self._input_text.strip() and output_emitter.pushed_duration() <= 0.0:
                    raise APIError(f"no audio frames were pushed for text: {self._input_text}")

                current_span.set_attribute(trace_types.ATTR_TTS_INPUT_TEXT, self._input_text)
                return
            except APIError as e:
                # 499 (Client Closed Request) - close gracefully without raising
                if isinstance(e, APIStatusError) and e.status_code == 499:
                    return

                # settle the emitter so no frames from this attempt are delivered after
                # the retry starts; the retry restarts the synthesis under a fresh
                # request_id, signaling downstream that any partial audio is stale
                await output_emitter.aclose()

                pushed_duration = output_emitter._total_pushed_duration()
                should_retry = (
                    e.retryable
                    and (self._retry_after_audio or pushed_duration == 0.0)
                    and max_retry > 0
                    and i < max_retry
                )

                if not should_retry:
                    if (
                        not self._retry_after_audio
                        and pushed_duration > 0.0
                        and e.retryable
                        and i < max_retry
                    ):
                        logger.error(
                            "TTS failed after partial audio was already sent to the user, skip retrying",
                            extra={
                                "tts": self._tts._label,
                                "streamed": False,
                                "pushed_duration": pushed_duration,
                            },
                        )
                    self._emit_error(e, recoverable=False)
                    raise

                retry_interval = self._conn_options._interval_for_retry(i)
                self._emit_error(e, recoverable=True)
                logger.warning(
                    "failed to synthesize speech; retrying",
                    extra={
                        "tts": self._tts._label,
                        "attempt": i + 1,
                        "streamed": False,
                        "retry_interval_s": retry_interval,
                        **_api_error_log_fields(e),
                    },
                    exc_info=e,
                )

                await asyncio.sleep(retry_interval)
                # Reset the flag when retrying
                self._current_attempt_has_error = False
            finally:
                await output_emitter.aclose()

    def _emit_error(self, api_error: Exception, recoverable: bool) -> None:
        self._current_attempt_has_error = True
        if _in_recovery_probe.get():
            return
        self._tts.emit(
            "error",
            TTSError(
                timestamp=time.time(),
                label=self._tts._label,
                error=api_error,
                recoverable=recoverable,
            ),
        )

    async def aclose(self) -> None:
        """Close is automatically called if the stream is completely collected"""
        await aio.cancel_and_wait(self._synthesize_task)
        self._event_ch.close()
        await self._metrics_task
        await self._tee.aclose()
        if self._tts_request_span:
            self._tts_request_span.end()
            self._tts_request_span = None

    async def __anext__(self) -> SynthesizedAudio:
        try:
            val = await self._event_aiter.__anext__()
        except StopAsyncIteration:
            if not self._synthesize_task.cancelled() and (exc := self._synthesize_task.exception()):
                raise exc  # noqa: B904

            raise StopAsyncIteration from None

        val.frame.userdata[USERDATA_TTS_STARTED_TIME] = self._started_time
        return val

    def __aiter__(self) -> AsyncIterator[SynthesizedAudio]:
        return self

    async def __aenter__(self) -> ChunkedStream:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()


class _ChunkedStreamFromStream(ChunkedStream):
    """Implementation of ChunkedStream that wraps a SynthesizeStream.

    Used by TTS providers that only support streaming inference to implement
    the synthesize() method.
    """

    def __init__(
        self,
        *,
        tts: TTS,
        input_text: str,
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(
            tts=tts,
            input_text=input_text,
            conn_options=conn_options,
        )

    async def _run(self, output_emitter: AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=shortuuid(),
            sample_rate=self._tts.sample_rate,
            num_channels=self._tts.num_channels,
            mime_type="audio/pcm",
            stream=False,
        )
        async with self._tts.stream(
            conn_options=APIConnectOptions(max_retry=0, timeout=self._conn_options.timeout)
        ) as stream:
            stream.push_text(self._input_text)
            stream.end_input()
            async for ev in stream:
                output_emitter.push(ev.frame.data.tobytes())
                if timed_transcripts := ev.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT):
                    output_emitter.push_timed_transcript(timed_transcripts)

        output_emitter.flush()

    async def _metrics_monitor_task(self, event_aiter: AsyncIterable[SynthesizedAudio]) -> None:
        # the inner stream reports this request's usage
        async for _ in event_aiter:
            pass


class SynthesizeStream(ABC):
    _tts_request_span_name: ClassVar[str] = "tts_request"
    # None runs each attempt in the request span (an adapter whose wrapped streams have their own)
    _tts_attempt_span_name: ClassVar[str | None] = "tts_request_run"

    class _FlushSentinel: ...

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__()
        self._tts = tts
        self._conn_options = conn_options
        # created inside a FallbackAdapter recovery check: never retried, whatever the
        # options a TTS built this stream with
        self._in_recovery_check = _in_recovery_probe.get()
        self._input_ch = aio.Chan[str | SynthesizeStream._FlushSentinel]()
        self._event_ch = aio.Chan[SynthesizedAudio]()
        self._tee = aio.itertools.tee(self._event_ch, 2)
        self._event_aiter, self._monitor_aiter = self._tee

        async def _traceable_main_task() -> None:
            with tracer.start_as_current_span(self._tts_request_span_name, end_on_exit=False):
                await self._main_task()

        self._task = asyncio.create_task(_traceable_main_task(), name="TTS._main_task")
        self._task.add_done_callback(lambda _: self._event_ch.close())
        self._metrics_task: asyncio.Task[None] | None = None  # started on first push
        self._current_attempt_has_error = False
        self._started_time: float = 0
        self._pushed_text: str = ""

        # buffered input events for retry replay
        self._input_buffer: list[str | SynthesizeStream._FlushSentinel] = []
        self._input_ended = False

        # used to track metrics
        self._mtc_pending_texts: list[str] = []
        self._mtc_text = ""
        self._num_segments = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._acquire_time: float = 0.0
        self._connection_reused: bool = False

        self._tts_request_span: trace.Span | None = None

    def _set_token_usage(self, *, input_tokens: int = 0, output_tokens: int = 0) -> None:
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens

    @abstractmethod
    async def _run(self, output_emitter: AudioEmitter) -> None: ...

    async def _main_task(self) -> None:
        self._tts_request_span = current_span = trace.get_current_span()
        current_span.set_attributes(
            {
                trace_types.ATTR_TTS_STREAMING: True,
                trace_types.ATTR_TTS_LABEL: self._tts.label,
            }
        )
        # an adapter names the instance expected to serve; the one that did is its response
        gen_ai_telemetry.set_request_attributes(
            current_span, operation=None, provider=self._tts.provider, model=self._tts.model
        )

        max_retry = 0 if self._in_recovery_check else self._conn_options.max_retry
        for i in range(max_retry + 1):
            output_emitter = AudioEmitter(label=self._tts.label, dst_ch=self._event_ch)
            try:
                with _attempt_span(self._tts_attempt_span_name, self._tts) as attempt_span:
                    attempt_span.set_attribute(trace_types.ATTR_RETRY_COUNT, i)
                    await self._run(output_emitter)

                output_emitter.end_input()
                # wait for all audio frames to be pushed & propagate errors
                await output_emitter.join()

                if self._pushed_text.strip():
                    if output_emitter.pushed_duration(idx=-1) <= 0.0:
                        raise APIError(f"no audio frames were pushed for text: {self._pushed_text}")

                    if self._num_segments != output_emitter.num_segments:
                        raise APIError(
                            f"number of segments mismatch: expected {self._num_segments}, "
                            f"but got {output_emitter.num_segments}"
                        )

                current_span.set_attribute(trace_types.ATTR_TTS_INPUT_TEXT, self._pushed_text)
                return
            except APIError as e:
                # 499 (Client Closed Request) - close gracefully without raising
                if isinstance(e, APIStatusError) and e.status_code == 499:
                    return

                pushed_duration = output_emitter.pushed_duration()
                should_retry = (
                    e.retryable and pushed_duration == 0.0 and max_retry > 0 and i < max_retry
                )

                if not should_retry:
                    if pushed_duration > 0.0:
                        logger.error(
                            "TTS failed after partial audio was already sent to the user, skip retrying",
                            extra={
                                "tts": self._tts._label,
                                "streamed": True,
                                "pushed_duration": pushed_duration,
                            },
                        )
                    self._emit_error(e, recoverable=False)
                    raise

                retry_interval = self._conn_options._interval_for_retry(i)
                self._emit_error(e, recoverable=True)
                logger.warning(
                    "failed to synthesize speech; retrying",
                    extra={
                        "tts": self._tts._label,
                        "attempt": i + 1,
                        "streamed": True,
                        "retry_interval_s": retry_interval,
                        **_api_error_log_fields(e),
                    },
                    exc_info=e,
                )

                await asyncio.sleep(retry_interval)

                # replay buffered input into a fresh channel for retry
                self._input_ch = aio.Chan[str | SynthesizeStream._FlushSentinel]()
                for event in self._input_buffer:
                    self._input_ch.send_nowait(event)
                if self._input_ended:
                    self._input_ch.close()

                # Reset the flag when retrying
                self._current_attempt_has_error = False
            finally:
                await output_emitter.aclose()

    def _emit_error(self, api_error: Exception, recoverable: bool) -> None:
        self._current_attempt_has_error = True
        if _in_recovery_probe.get():
            return
        self._tts.emit(
            "error",
            TTSError(
                timestamp=time.time(),
                label=self._tts._label,
                error=api_error,
                recoverable=recoverable,
            ),
        )

    def _mark_started(self) -> None:
        # only set the started time once, it'll get reset after we emit metrics
        if self._started_time == 0:
            self._started_time = time.perf_counter()

    async def _metrics_monitor_task(self, event_aiter: AsyncIterable[SynthesizedAudio]) -> None:
        """Task used to collect metrics"""
        audio_duration = 0.0
        ttfb = -1.0
        request_id = ""
        segment_id = ""

        def _emit_metrics() -> None:
            nonlocal audio_duration, ttfb, request_id, segment_id

            if not self._started_time or self._current_attempt_has_error:
                return

            duration = time.perf_counter() - self._started_time

            if not self._mtc_pending_texts:
                return

            text = self._mtc_pending_texts.pop(0)
            if not text:
                return

            metrics = TTSMetrics(
                timestamp=time.time(),
                request_id=request_id,
                segment_id=segment_id,
                ttfb=ttfb,
                duration=duration,
                characters_count=len(text),
                input_tokens=self._input_tokens,
                output_tokens=self._output_tokens,
                audio_duration=audio_duration,
                cancelled=self._task.cancelled(),
                label=self._tts._label,
                streamed=True,
                acquire_time=self._acquire_time,
                connection_reused=self._connection_reused,
                metadata=Metadata(model_name=self._tts.model, model_provider=self._tts.provider),
            )
            if self._tts_request_span:
                self._tts_request_span.set_attribute(
                    trace_types.ATTR_TTS_METRICS, metrics.model_dump_json()
                )
            self._tts.emit("metrics_collected", metrics)

            audio_duration = 0.0
            ttfb = -1.0
            request_id = ""
            self._started_time = 0

        async for ev in event_aiter:
            if ttfb == -1.0:
                ttfb = time.perf_counter() - self._started_time

            audio_duration += ev.frame.duration
            request_id = ev.request_id
            segment_id = ev.segment_id

            if ev.is_final:
                _emit_metrics()

        # the stream ended before the final audio of the pushed text
        if self._started_time and self._mtc_text:
            self._mtc_pending_texts.append(self._mtc_text)
            self._mtc_text = ""
        if self._mtc_pending_texts:
            _emit_metrics()

    def push_text(self, token: str) -> None:
        """Push some text to be synthesized"""
        if not token or self._input_ch.closed:
            return

        self._pushed_text += token

        if self._metrics_task is None:
            self._metrics_task = asyncio.create_task(
                self._metrics_monitor_task(self._monitor_aiter), name="TTS._metrics_task"
            )

        if not self._mtc_text:
            if self._num_segments >= 1:
                logger.warning(
                    "SynthesizeStream: handling multiple segments in a single instance is "
                    "deprecated. Please create a new SynthesizeStream instance for each segment. "
                    "Most TTS plugins now use pooled WebSocket connections via ConnectionPool"
                )
                return

            self._num_segments += 1

        self._mtc_text += token
        self._input_ch.send_nowait(token)
        self._input_buffer.append(token)

    def flush(self) -> None:
        """Mark the end of the current segment"""
        if self._input_ch.closed:
            return

        if self._mtc_text:
            self._mtc_pending_texts.append(self._mtc_text)
            self._mtc_text = ""

        sentinel = self._FlushSentinel()
        self._input_ch.send_nowait(sentinel)
        self._input_buffer.append(sentinel)

    def end_input(self) -> None:
        """Mark the end of input, no more text will be pushed"""
        self.flush()
        self._input_ch.close()
        self._input_ended = True

    async def aclose(self) -> None:
        """Close ths stream immediately"""
        await aio.cancel_and_wait(self._task)
        self._event_ch.close()
        self._input_ch.close()

        if self._metrics_task is not None:
            await self._metrics_task

        await self._tee.aclose()

        if self._tts_request_span:
            self._tts_request_span.end()
            self._tts_request_span = None

    async def __anext__(self) -> SynthesizedAudio:
        try:
            val = await self._event_aiter.__anext__()
        except StopAsyncIteration:
            if not self._task.cancelled() and (exc := self._task.exception()):
                raise exc  # noqa: B904

            raise StopAsyncIteration from None

        # _started_time is 0 until _mark_started() (first text sent to the provider);
        # it is also reset to 0 between segments after metrics are emitted
        if self._started_time:
            val.frame.userdata[USERDATA_TTS_STARTED_TIME] = self._started_time
        return val

    def __aiter__(self) -> AsyncIterator[SynthesizedAudio]:
        return self

    async def __aenter__(self) -> SynthesizeStream:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()


class AudioEmitter:
    class _FlushSegment:
        pass

    @dataclass
    class _StartSegment:
        segment_id: str

    class _EndSegment:
        pass

    @dataclass
    class _SegmentContext:
        segment_id: str
        audio_duration: float = 0.0

    def __init__(
        self,
        *,
        label: str,
        dst_ch: aio.Chan[SynthesizedAudio],
    ) -> None:
        self._dst_ch = dst_ch
        self._label = label
        self._request_id: str = ""
        self._started = False
        self._num_segments = 0
        self._audio_durations: list[float] = []  # track durations per segment
        self._provider_request_ids: list[str] = []  # deduped provider-known segment ids

    def pushed_duration(self, idx: int = -1) -> float:
        return (
            self._audio_durations[idx]
            if -len(self._audio_durations) <= idx < len(self._audio_durations)
            else 0.0
        )

    def _total_pushed_duration(self) -> float:
        return sum(self._audio_durations)

    @property
    def num_segments(self) -> int:
        return self._num_segments

    def initialize(
        self,
        *,
        request_id: str,
        sample_rate: int,
        num_channels: int,
        mime_type: str,
        frame_size_ms: int = 200,
        stream: bool = False,
    ) -> None:
        if self._started:
            raise RuntimeError("AudioEmitter already started")

        self._is_raw_pcm = False
        if mime_type:
            mt = mime_type.lower().strip()
            self._is_raw_pcm = mt.startswith("audio/pcm") or mt.startswith("audio/raw")

        self._mime_type = mime_type

        if not request_id:
            logger.warning("TTS did not provide a request ID", extra={"tts": self._label})
            request_id = "unknown"

        self._started = True
        self._request_id = request_id
        self._frame_size_ms = frame_size_ms
        self._sample_rate = sample_rate
        self._num_channels = num_channels
        self._streaming = stream

        from ..voice.io import TimedString

        self._write_ch = aio.Chan[
            bytes
            | rtc.AudioFrame
            | AudioEmitter._FlushSegment
            | AudioEmitter._StartSegment
            | AudioEmitter._EndSegment
            | TimedString
        ]()
        self._main_atask = asyncio.create_task(self._main_task(), name="AudioEmitter._main_task")

        if not self._streaming:
            self.__start_segment(segment_id="")  # always start a segment with stream=False

    def start_segment(self, *, segment_id: str) -> None:
        if not self._streaming:
            raise RuntimeError(
                "start_segment() can only be called when SynthesizeStream is initialized "
                "with stream=True"
            )

        self._note_provider_request_id(segment_id)
        return self.__start_segment(segment_id=segment_id)

    def _note_provider_request_id(self, context_id: str) -> None:
        """Record a provider-known id for this stream on the current span.

        Exposed on the `tts_request_run` span as `lk.provider_request_ids` so users
        can correlate traces with the provider's server-side logs for debugging.
        `start_segment()` calls this automatically; plugins can also call it when
        the provider-known id becomes available later (e.g. from a response
        message's `request_id`/`session_id` field after start_segment).
        """
        if not context_id or context_id in self._provider_request_ids:
            return
        self._provider_request_ids.append(context_id)
        current_span = trace.get_current_span()
        if current_span.is_recording():
            current_span.set_attribute(
                trace_types.ATTR_PROVIDER_REQUEST_IDS, self._provider_request_ids
            )

    def __start_segment(self, *, segment_id: str) -> None:
        if not self._started:
            raise RuntimeError("AudioEmitter isn't started")

        if self._write_ch.closed:
            return

        self._num_segments += 1
        self._write_ch.send_nowait(self._StartSegment(segment_id=segment_id))

    def end_segment(self) -> None:
        if not self._streaming:
            raise RuntimeError(
                "end_segment() can only be called when SynthesizeStream is initialized "
                "with stream=True"
            )

        return self.__end_segment()

    def __end_segment(self) -> None:
        if not self._started:
            raise RuntimeError("AudioEmitter isn't started")

        if self._write_ch.closed:
            return

        self._write_ch.send_nowait(self._EndSegment())

    def push(self, data: bytes) -> None:
        if not self._started:
            raise RuntimeError("AudioEmitter isn't started")

        if self._write_ch.closed:
            return

        self._write_ch.send_nowait(data)

    def push_frame(self, frame: rtc.AudioFrame) -> None:
        """Forward an already-framed chunk as-is, skipping the progressive re-chunking of
        :meth:`push`. For adapters wrapping a TTS whose emitter already framed the audio."""
        if not self._started:
            raise RuntimeError("AudioEmitter isn't started")

        if self._write_ch.closed:
            return

        self._write_ch.send_nowait(frame)

    def push_timed_transcript(self, delta_text: TimedString | list[TimedString]) -> None:
        if not self._started:
            raise RuntimeError("AudioEmitter isn't started")

        if self._write_ch.closed:
            return

        if isinstance(delta_text, list):
            for text in delta_text:
                self._write_ch.send_nowait(text)
        else:
            self._write_ch.send_nowait(delta_text)

    def flush(self) -> None:
        if not self._started:
            raise RuntimeError("AudioEmitter isn't started")

        if self._write_ch.closed:
            return

        self._write_ch.send_nowait(self._FlushSegment())

    def end_input(self) -> None:
        if not self._started:
            raise RuntimeError("AudioEmitter isn't started")

        if self._write_ch.closed:
            return

        self.__end_segment()
        self._write_ch.close()

    async def join(self) -> None:
        if not self._started:
            raise RuntimeError("AudioEmitter isn't started")

        await self._main_atask

    async def aclose(self) -> None:
        if not self._started:
            return

        await aio.cancel_and_wait(self._main_atask)

    @log_exceptions(logger=logger)
    async def _main_task(self) -> None:
        from ..voice.io import TimedString

        audio_decoder: codecs.AudioStreamDecoder | None = None
        decode_atask: asyncio.Task | None = None
        segment_ctx: AudioEmitter._SegmentContext | None = None
        last_frame: rtc.AudioFrame | None = None
        debug_frames: list[rtc.AudioFrame] = []
        timed_transcripts: list[TimedString] = []

        flush_timer: asyncio.TimerHandle | None = None
        playout_end = 0.0
        event_loop = asyncio.get_event_loop()

        def _schedule_flush() -> None:
            nonlocal flush_timer
            if flush_timer is not None:
                flush_timer.cancel()

            def _flush() -> None:
                self.flush()
                logger.debug("flush audio emitter due to slow audio generation")

            # Release buffered audio before the estimated downstream playback runs out.
            delay = max(0.0, playout_end - event_loop.time() - 0.02)
            flush_timer = event_loop.call_later(delay, _flush)

        def _send_audio(ev: SynthesizedAudio, *, flush_if_delayed: bool = False) -> None:
            nonlocal playout_end, flush_timer
            self._dst_ch.send_nowait(ev)
            playout_end = max(playout_end, event_loop.time()) + ev.frame.duration
            if flush_if_delayed:
                _schedule_flush()
            elif flush_timer is not None:
                flush_timer.cancel()
                flush_timer = None

        # Number of samples held back in last_frame so we can tag is_final
        # on the very last audio of a segment.  10 ms is small enough to be
        # imperceptible but avoids holding a full-sized frame.
        _TAIL_SAMPLES = max(1, self._sample_rate * 10 // 1000)

        def _split_tail(frame: rtc.AudioFrame) -> tuple[rtc.AudioFrame | None, rtc.AudioFrame]:
            """Split *frame* into (head, tail) where tail is exactly _TAIL_SAMPLES.

            If the frame is too small to split, returns (None, frame).
            """
            if frame.samples_per_channel <= _TAIL_SAMPLES:
                return None, frame
            head_samples = frame.samples_per_channel - _TAIL_SAMPLES
            # frame.data is a memoryview of int16 — slice by sample * num_channels
            split_idx = head_samples * frame.num_channels
            head = rtc.AudioFrame(
                data=frame.data[:split_idx],
                sample_rate=frame.sample_rate,
                num_channels=frame.num_channels,
                samples_per_channel=head_samples,
            )
            tail = rtc.AudioFrame(
                data=frame.data[split_idx:],
                sample_rate=frame.sample_rate,
                num_channels=frame.num_channels,
                samples_per_channel=_TAIL_SAMPLES,
            )
            return head, tail

        def _do_send(frame: rtc.AudioFrame, *, is_final: bool) -> None:
            """Send a frame downstream and update bookkeeping."""
            nonlocal segment_ctx, timed_transcripts
            assert segment_ctx is not None

            frame.userdata[USERDATA_TIMED_TRANSCRIPT] = timed_transcripts
            timed_transcripts = []
            _send_audio(
                SynthesizedAudio(
                    frame=frame,
                    request_id=self._request_id,
                    segment_id=segment_ctx.segment_id,
                    is_final=is_final,
                ),
                flush_if_delayed=not is_final,
            )
            segment_ctx.audio_duration += frame.duration
            self._audio_durations[-1] += frame.duration
            if lk_dump_tts:
                debug_frames.append(frame)

        def _emit_frame(frame: rtc.AudioFrame | None = None, *, is_final: bool = False) -> None:
            nonlocal last_frame, segment_ctx, timed_transcripts
            assert segment_ctx is not None

            if is_final:
                # end of segment — flush everything
                if last_frame is not None and frame is not None:
                    # merge last_frame + frame, send as final
                    combined = rtc.combine_audio_frames([last_frame, frame])
                    _do_send(combined, is_final=True)
                    last_frame = None
                elif last_frame is not None:
                    _do_send(last_frame, is_final=True)
                    last_frame = None
                elif frame is not None:
                    _do_send(frame, is_final=True)
                elif segment_ctx.audio_duration > 0:
                    # TODO: Signal segment completion without adding silent audio after a flush.
                    # no frame but segment had audio — send a tiny empty marker
                    # without updating duration tracking (it's synthetic silence)
                    marker_samples = max(1, self._sample_rate // 100)
                    marker = rtc.AudioFrame(
                        data=b"\0\0" * (marker_samples * self._num_channels),
                        sample_rate=self._sample_rate,
                        num_channels=self._num_channels,
                        samples_per_channel=marker_samples,
                    )
                    marker.userdata[USERDATA_TIMED_TRANSCRIPT] = timed_transcripts
                    timed_transcripts = []
                    _send_audio(
                        SynthesizedAudio(
                            frame=marker,
                            request_id=self._request_id,
                            segment_id=segment_ctx.segment_id,
                            is_final=True,
                        ),
                        flush_if_delayed=False,
                    )
                return

            if frame is None:
                return

            # Normal (non-final) frame: send as much as possible, hold back
            # only a small tail so we can mark the last audio as is_final.
            if last_frame is not None:
                # combine previous tail with new frame before splitting
                combined = rtc.combine_audio_frames([last_frame, frame])
            else:
                combined = frame

            head, tail = _split_tail(combined)
            if head is not None:
                _do_send(head, is_final=False)
            last_frame = tail

        def _flush_frame() -> None:
            nonlocal last_frame, segment_ctx, timed_transcripts
            assert segment_ctx is not None

            if last_frame is None:
                return

            last_frame.userdata[USERDATA_TIMED_TRANSCRIPT] = timed_transcripts
            _send_audio(
                SynthesizedAudio(
                    frame=last_frame,
                    request_id=self._request_id,
                    segment_id=segment_ctx.segment_id,
                    is_final=False,  # flush isn't final
                ),
                flush_if_delayed=False,  # don't flush again before new frames are pushed
            )
            timed_transcripts = []
            segment_ctx.audio_duration += last_frame.duration
            self._audio_durations[-1] += last_frame.duration

            if lk_dump_tts:
                debug_frames.append(last_frame)

            last_frame = None

        def dump_segment() -> None:
            nonlocal segment_ctx
            assert segment_ctx is not None

            if not lk_dump_tts or not debug_frames:
                return

            ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            fname = (
                f"lk_dump/{self._label}_{self._request_id}_{segment_ctx.segment_id}_{ts}.wav"
                if self._streaming
                else f"lk_dump/{self._label}_{self._request_id}_{ts}.wav"
            )
            with open(fname, "wb") as f:
                f.write(rtc.combine_audio_frames(debug_frames).to_wav_bytes())

            debug_frames.clear()

        @log_exceptions(logger=logger)
        async def _decode_task() -> None:
            nonlocal audio_decoder, segment_ctx
            assert segment_ctx is not None
            assert audio_decoder is not None

            audio_byte_stream: audio.AudioByteStream | None = None
            async for frame in audio_decoder:
                if audio_byte_stream is None:
                    audio_byte_stream = audio.AudioByteStream(
                        sample_rate=frame.sample_rate,
                        num_channels=frame.num_channels,
                        samples_per_channel=max(1, frame.sample_rate * self._frame_size_ms // 1000),
                        progressive=True,
                    )
                for f in audio_byte_stream.push(frame.data):
                    _emit_frame(f)

            if audio_byte_stream:
                for f in audio_byte_stream.flush():
                    _emit_frame(f)

            await audio_decoder.aclose()

        audio_byte_stream: audio.AudioByteStream | None = None
        try:
            async for data in self._write_ch:
                if isinstance(data, TimedString):
                    timed_transcripts.append(data)
                    continue

                if isinstance(data, AudioEmitter._StartSegment):
                    if segment_ctx:
                        raise RuntimeError(
                            "start_segment() called before the previous segment was ended"
                        )

                    self._audio_durations.append(0.0)
                    segment_ctx = AudioEmitter._SegmentContext(segment_id=data.segment_id)
                    continue

                if not segment_ctx:
                    if self._streaming:
                        if isinstance(data, (AudioEmitter._EndSegment, AudioEmitter._FlushSegment)):
                            continue  # empty segment, ignore

                        raise RuntimeError(
                            "start_segment() must be called before pushing audio data"
                        )

                if self._is_raw_pcm:
                    if isinstance(data, rtc.AudioFrame):
                        _emit_frame(data)
                        _schedule_flush()
                    elif isinstance(data, bytes):
                        if audio_byte_stream is None:
                            audio_byte_stream = audio.AudioByteStream(
                                sample_rate=self._sample_rate,
                                num_channels=self._num_channels,
                                samples_per_channel=max(
                                    1, self._sample_rate * self._frame_size_ms // 1000
                                ),
                                progressive=True,
                            )

                        for f in audio_byte_stream.push(data):
                            _emit_frame(f)
                        _schedule_flush()
                    elif isinstance(data, AudioEmitter._FlushSegment):
                        if audio_byte_stream:
                            for f in audio_byte_stream.flush():
                                _emit_frame(f)
                            # More bytes can follow this flush. Keep any partial PCM sample.
                            audio_byte_stream.reset_progressive()
                        _flush_frame()

                    elif isinstance(data, AudioEmitter._EndSegment):
                        if audio_byte_stream:
                            for f in audio_byte_stream.flush():
                                _emit_frame(f)
                            if audio_byte_stream.buffered_duration > 0:
                                logger.warning(
                                    "incomplete PCM sample at end of segment, "
                                    "discarding trailing bytes",
                                    extra={"tts": self._label, "request_id": self._request_id},
                                )

                        _emit_frame(is_final=True)
                        dump_segment()
                        segment_ctx = audio_byte_stream = last_frame = None
                    else:
                        logger.debug(
                            "ignored an unsupported TTS data type",
                            extra={"data_type": type(data).__name__},
                        )
                else:
                    if isinstance(data, bytes):
                        if not audio_decoder:
                            audio_decoder = codecs.AudioStreamDecoder(
                                sample_rate=self._sample_rate,
                                num_channels=self._num_channels,
                                format=self._mime_type,
                            )
                            decode_atask = asyncio.create_task(_decode_task())
                        audio_decoder.push(data)
                    elif decode_atask:
                        if isinstance(data, AudioEmitter._FlushSegment):
                            # don't tear the decoder down here. flush_if_delayed
                            # can fire mid-stream while a stateful codec
                            # (WAV/OGG/MP3) is in the middle of a file; ending
                            # input would discard the parser, and the next
                            # bytes — a pure PCM/Opus packet continuation
                            # without a fresh container header — would fail to
                            # parse against a freshly-created decoder. The only
                            # purpose of FlushSegment here is to release the
                            # held-back tail so a slow upstream doesn't starve
                            # the consumer.
                            _flush_frame()

                        elif isinstance(data, AudioEmitter._EndSegment) and segment_ctx:
                            if audio_decoder:
                                audio_decoder.end_input()
                                await decode_atask
                            _emit_frame(is_final=True)
                            dump_segment()
                            audio_decoder = segment_ctx = audio_byte_stream = last_frame = None
                        else:
                            logger.debug(
                                "ignored an unsupported TTS data type",
                                extra={"data_type": type(data).__name__},
                            )

        finally:
            if flush_timer is not None:
                flush_timer.cancel()

            if audio_decoder and decode_atask:
                await audio_decoder.aclose()
                await aio.cancel_and_wait(decode_atask)
