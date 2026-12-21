from __future__ import annotations

import asyncio
import dataclasses
import re
import time
from collections.abc import AsyncGenerator, AsyncIterable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from opentelemetry import trace

from livekit import rtc

from .. import utils
from .._exceptions import APIConnectionError
from ..log import logger
from ..telemetry import trace_types
from ..types import DEFAULT_API_CONNECT_OPTIONS, USERDATA_TIMED_TRANSCRIPT, APIConnectOptions
from ..utils import aio
from ._provider_format import TranscriptMarkupStripper, foreign_brackets
from .stream_adapter import StreamAdapter
from .tts import (
    TTS,
    AudioEmitter,
    ChunkedStream,
    SynthesizedAudio,
    SynthesizeStream,
    TTSCapabilities,
)

if TYPE_CHECKING:
    from ..llm.chat_context import MetricsMetadata

# don't retry when using the fallback adapter
DEFAULT_FALLBACK_API_CONNECT_OPTIONS = APIConnectOptions(
    max_retry=0, timeout=DEFAULT_API_CONNECT_OPTIONS.timeout
)

# set inside recovery probes; the child streams they open inherit it, so their notices are
# told apart from a user attempt's on the same instance
_in_recovery_probe: ContextVar[bool] = ContextVar("tts_fallback_in_recovery_probe", default=False)


@dataclass
class _TTSStatus:
    available: bool
    # One slot per recovery path, mirroring `_STTStatus`. A single shared slot let a probe in
    # flight on one path suppress probing on the other, and let the second path to run drop the
    # first path's task so `aclose()` could no longer cancel it.
    recovering_synthesize_task: asyncio.Task[None] | None
    recovering_stream_task: asyncio.Task[None] | None
    needs_resampling: bool
    # user attempts in flight; only their notices are forwarded (a probe's audio is discarded)
    serving: int = 0


@dataclass
class AvailabilityChangedEvent:
    tts: TTS
    available: bool


class FallbackAdapter(
    TTS[Literal["tts_availability_changed", "fallback_activated"]],
):
    """Agent Fallback Adapter for TTS. Manages multiple TTS instances with automatic fallback
    when the primary provider fails.
    """

    def __init__(
        self,
        tts: list[TTS],
        *,
        max_retry_per_tts: int = 2,
        sample_rate: int | None = None,
    ) -> None:
        """
        Initialize a FallbackAdapter that manages multiple TTS instances.

        Args:
            tts (list[TTS]): A list of TTS instances to use for fallback.
            max_retry_per_tts (int, optional): Maximum number of retries per TTS instance. Defaults to 2.
            sample_rate (int | None, optional): Desired sample rate for the synthesized audio. If None, uses the maximum sample rate among the TTS instances.

        Raises:
            ValueError: If less than one TTS instance is provided.
            ValueError: If TTS instances have different numbers of channels.
        """  # noqa: E501

        if len(tts) < 1:
            raise ValueError("at least one TTS instance must be provided.")

        if len({t.num_channels for t in tts}) != 1:
            raise ValueError("all TTS must have the same number of channels")

        if sample_rate is None:
            sample_rate = max(t.sample_rate for t in tts)

        num_channels = tts[0].num_channels

        super().__init__(
            capabilities=TTSCapabilities(
                streaming=any(t.capabilities.streaming for t in tts),
                aligned_transcript=all(t.capabilities.aligned_transcript for t in tts),
            ),
            sample_rate=sample_rate,
            num_channels=num_channels,
        )

        self._tts_instances = tts
        self._max_retry_per_tts = max_retry_per_tts
        self._closed = False

        # the instance that most recently served a request; used to label metrics & traces
        self._active_instance: TTS = self._tts_instances[0]

        self._status: list[_TTSStatus] = []
        self._fallback_forwarders: list[Callable[..., None]] = []
        for t in tts:
            needs_resampling = sample_rate != t.sample_rate
            if needs_resampling:
                logger.info(
                    "resampling TTS audio",
                    extra={
                        "tts": t.label,
                        "input_sample_rate_hz": t.sample_rate,
                        "output_sample_rate_hz": sample_rate,
                    },
                )

            self._status.append(
                _TTSStatus(
                    available=True,
                    recovering_synthesize_task=None,
                    recovering_stream_task=None,
                    needs_resampling=needs_resampling,
                )
            )

            t.on("metrics_collected", self._on_metrics_collected)
            forwarder = self._fallback_forwarder(self._status[-1])
            self._fallback_forwarders.append(forwarder)
            t.on("fallback_activated", forwarder)

    class Markup(TTS.Markup):
        def _native_markup(self) -> tuple[list[str], re.Pattern[str] | None]:
            # any instance may speak a say(), so strip what every one of them reads
            from ._provider_format import union_native_markup

            assert isinstance(self._tts, FallbackAdapter)
            return union_native_markup(
                [t.markup._native_markup() for t in self._tts._tts_instances]
            )

        # each instance gets <expr/> converted to its own dialect by the adapter's
        # streams, so the markers pass through the adapter unchanged
        def normalize(self, text: str) -> str:
            return text

        def convert(self, text: str) -> str:
            return text

    def _child_stripper(self, tts: TTS, *, strip_expr: bool) -> TranscriptMarkupStripper | None:
        """Strips what *tts* can't read from a say(): the other instances' native markup,
        and ``<expr/>`` markers when *strip_expr*. None when nothing needs stripping."""
        all_tags, all_brackets = self.markup._native_markup()
        own_tags, own_brackets = tts.markup._native_markup()
        foreign = [tag for tag in all_tags if tag not in own_tags]
        brackets = foreign_brackets(all_brackets, own_brackets)
        if not foreign and brackets is None and not strip_expr:
            return None
        return TranscriptMarkupStripper(xml_tags=foreign, brackets=brackets, strip_expr=strip_expr)

    def _next_instance(self) -> TTS:
        """The instance the next request goes to first: the first one marked available, or
        the primary once all are down (they are then all retried, primary first). A failed
        instance's recovery task flips it back to available, so a recovered primary is
        reported again before it has served."""
        for instance, status in zip(self._tts_instances, self._status, strict=True):
            if status.available:
                return instance
        return self._tts_instances[0]

    @property
    def model(self) -> str:
        """The model of the instance that serves next (see :meth:`_next_instance`). Spans and
        metrics read this, so a failover shows the model expected to answer rather than the
        adapter; the instance that actually served is stamped per request by the stream."""
        return self._next_instance().model

    @property
    def provider(self) -> str:
        """The provider of the instance that serves next (see :attr:`model`)."""
        return self._next_instance().provider

    @property
    def metrics_metadata(self) -> MetricsMetadata:
        """Metadata of the instance that most recently served a request (the primary before any traffic)."""  # noqa: E501
        return self._active_instance.metrics_metadata

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_FALLBACK_API_CONNECT_OPTIONS
    ) -> FallbackChunkedStream:
        return FallbackChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_FALLBACK_API_CONNECT_OPTIONS
    ) -> FallbackSynthesizeStream:
        return FallbackSynthesizeStream(tts=self, conn_options=conn_options)

    def prewarm(self) -> None:
        if self._tts_instances:
            self._tts_instances[0].prewarm()

    def _on_metrics_collected(self, *args: Any, **kwargs: Any) -> None:
        self.emit("metrics_collected", *args, **kwargs)

    def _fallback_forwarder(self, status: _TTSStatus) -> Callable[..., None]:
        def forward(*args: Any, **kwargs: Any) -> None:
            if status.serving and not _in_recovery_probe.get():
                self.emit("fallback_activated", *args, **kwargs)

        return forward

    async def aclose(self) -> None:
        # set before the sweep: _try_recovery is synchronous, so a probe is
        # either already in a slot (and cancelled below) or refused by this
        # flag. A stream still in flight runs its finally after this returns,
        # and must not start a probe that nothing is left to cancel
        self._closed = True

        for tts_status in self._status:
            if tts_status.recovering_synthesize_task is not None:
                await aio.cancel_and_wait(tts_status.recovering_synthesize_task)

            if tts_status.recovering_stream_task is not None:
                await aio.cancel_and_wait(tts_status.recovering_stream_task)

        for t, forwarder in zip(self._tts_instances, self._fallback_forwarders, strict=True):
            t.off("metrics_collected", self._on_metrics_collected)
            t.off("fallback_activated", forwarder)


def _record_fallback_served(
    tts: TTS, index: int, request_span: trace.Span | None, caller_span: trace.Span
) -> None:
    """The instance that served: its label and position on the adapter's request span, and
    the response side there and on the caller's (tts_node). From ``tts``, not the adapter:
    concurrent requests may be served by different instances."""
    response_attrs: dict[str, Any] = {trace_types.ATTR_GEN_AI_RESPONSE_MODEL: tts.model}
    if (normalized := trace_types.gen_ai_provider_name(tts.provider)) is not None:
        response_attrs[trace_types.ATTR_GEN_AI_PROVIDER_NAME] = normalized
    if request_span is not None:
        request_span.set_attributes(
            {
                trace_types.ATTR_FALLBACK_LABEL: tts.label,
                trace_types.ATTR_FALLBACK_INDEX: index,
                **response_attrs,
            }
        )
    caller_span.set_attributes(response_attrs)


def _converts_input(tts: TTS) -> bool:
    """Whether *tts* converts ``<expr/>`` markers in its own synthesize() input: the
    gateway TTS, and a nested FallbackAdapter (also behind a StreamAdapter, whose
    synthesize() goes straight to the TTS it wraps)."""
    from ..inference import TTS as InferenceTTS

    if isinstance(tts, StreamAdapter):
        return _converts_input(tts._wrapped_tts)
    return isinstance(tts, (InferenceTTS, FallbackAdapter))


def _mark_recovery(stream: ChunkedStream | SynthesizeStream) -> None:
    # the probe nests beside the request's real attempts; tell them apart
    if stream._tts_request_span is not None:
        stream._tts_request_span.set_attribute(trace_types.ATTR_FALLBACK_RECOVERY, True)


class FallbackChunkedStream(ChunkedStream):
    _tts_request_span_name: ClassVar[str] = "tts_fallback_adapter"
    # each instance's request span nests directly under the adapter's
    _tts_attempt_span_name: ClassVar[str | None] = None

    def __init__(
        self, *, tts: FallbackAdapter, input_text: str, conn_options: APIConnectOptions
    ) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._fallback_adapter = tts
        # the span this request was made under (tts_node); see _record_fallback_served
        self._caller_span = trace.get_current_span()
        # snapshot: the flag is set synchronously just before this stream is made
        self._markup_input = tts._markup_input

    async def _metrics_monitor_task(self, event_aiter: AsyncIterable[SynthesizedAudio]) -> None:
        async for _ in event_aiter:
            pass

    def _child_text(self, tts: TTS) -> str:
        """The input text in *tts*'s own dialect.

        Converted on every turn, as the StreamAdapter does; the other instances' native
        markup can only come from a say(), so it is stripped only then.
        """
        text = self._input_text
        if self._markup_input and (
            stripper := self._fallback_adapter._child_stripper(tts, strip_expr=False)
        ):
            text = stripper.push(text) + stripper.flush()
        if not _converts_input(tts):
            text = tts.markup.convert(tts.markup.normalize(text))
        return text

    async def _try_synthesize(
        self, *, tts: TTS, recovering: bool = False
    ) -> AsyncGenerator[SynthesizedAudio, None]:
        try:
            # a nested adapter or gateway TTS converts for itself: hand it the flag,
            # synchronously before synthesize() snapshots it
            tts._set_markup_input(self._markup_input)
            async with tts.synthesize(
                self._child_text(tts),
                conn_options=dataclasses.replace(
                    self._conn_options,
                    max_retry=self._fallback_adapter._max_retry_per_tts,
                    timeout=self._conn_options.timeout,
                    retry_interval=self._conn_options.retry_interval,
                ),
            ) as stream:
                should_set_active = not recovering
                try:
                    async for audio in stream:
                        if should_set_active:
                            should_set_active = False
                            self._fallback_adapter._active_instance = tts
                        yield audio
                finally:
                    if recovering:
                        _mark_recovery(stream)

        except Exception as e:
            if recovering:
                logger.warning(
                    "TTS recovery failed",
                    extra={"streamed": False, "tts": tts.label},
                    exc_info=e,
                )
                raise

            logger.warning(
                "TTS failed; switching to the next model",
                extra={"streamed": False, "tts": tts.label},
            )
            raise

    def _try_recovery(self, tts: TTS) -> None:
        assert isinstance(self._tts, FallbackAdapter)

        if self._tts._closed:
            # nothing would cancel a probe started from here
            return

        tts_status = self._tts._status[self._tts._tts_instances.index(tts)]
        recovering_task = tts_status.recovering_synthesize_task
        if recovering_task is None or recovering_task.done():

            async def _recover_tts_task(tts: TTS) -> None:
                _in_recovery_probe.set(True)
                try:
                    async for _ in self._try_synthesize(tts=tts, recovering=True):
                        pass

                    tts_status.available = True
                    logger.info("TTS recovered", extra={"tts": tts.label})
                    self._tts.emit(
                        "tts_availability_changed",
                        AvailabilityChangedEvent(tts=tts, available=True),
                    )
                except Exception:  # exceptions already logged inside _try_synthesize
                    return

            tts_status.recovering_synthesize_task = asyncio.create_task(_recover_tts_task(tts))

    async def _run(self, output_emitter: AudioEmitter) -> None:
        assert isinstance(self._tts, FallbackAdapter)

        start_time = time.time()

        all_failed = all(not tts_status.available for tts_status in self._tts._status)
        if all_failed:
            logger.error("all TTSs are unavailable, retrying")

        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._tts.sample_rate,
            num_channels=self._tts.num_channels,
            mime_type="audio/pcm",
        )

        for i, tts in enumerate(self._tts._tts_instances):
            tts_status = self._tts._status[i]
            if tts_status.available or all_failed:
                tts_status.serving += 1
                try:
                    resampler = (
                        rtc.AudioResampler(
                            input_rate=tts.sample_rate,
                            output_rate=self._tts.sample_rate,
                            num_channels=self._tts.num_channels,
                        )
                        if tts_status.needs_resampling
                        else None
                    )
                    async for synthesized_audio in self._try_synthesize(tts=tts, recovering=False):
                        if texts := synthesized_audio.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT):
                            output_emitter.push_timed_transcript(texts)

                        if resampler is not None:
                            for rf in resampler.push(synthesized_audio.frame):
                                output_emitter.push_frame(rf)
                        else:
                            output_emitter.push_frame(synthesized_audio.frame)

                    if resampler is not None:
                        for rf in resampler.flush():
                            output_emitter.push_frame(rf)

                    _record_fallback_served(tts, i, self._tts_request_span, self._caller_span)
                    return
                except Exception:  # exceptions already logged inside _try_synthesize
                    if tts_status.available:
                        tts_status.available = False
                        self._tts.emit(
                            "tts_availability_changed",
                            AvailabilityChangedEvent(tts=tts, available=False),
                        )

                    if output_emitter.pushed_duration() > 0.0:
                        logger.warning(
                            "TTS produced audio before failing; skipping fallback",
                            extra={"tts": tts.label},
                        )
                        # the caller heard this instance's audio: it served, partially
                        _record_fallback_served(tts, i, self._tts_request_span, self._caller_span)
                        return
                finally:
                    tts_status.serving -= 1

            self._try_recovery(tts)

        raise APIConnectionError(
            f"all TTSs failed ({[tts.label for tts in self._tts._tts_instances]}) after {time.time() - start_time} seconds"  # noqa: E501
        )


class FallbackSynthesizeStream(SynthesizeStream):
    _tts_request_span_name: ClassVar[str] = "tts_fallback_adapter"
    # each instance's request span nests directly under the adapter's
    _tts_attempt_span_name: ClassVar[str | None] = None

    def __init__(self, *, tts: FallbackAdapter, conn_options: APIConnectOptions):
        super().__init__(tts=tts, conn_options=conn_options)
        self._fallback_adapter = tts
        self._caller_span = trace.get_current_span()
        self._pushed_tokens: list[str] = []
        # snapshot: the flag is set synchronously just before this stream is made
        self._markup_input = tts._markup_input

    async def _metrics_monitor_task(self, event_aiter: AsyncIterable[SynthesizedAudio]) -> None:
        async for _ in event_aiter:
            pass

    async def _try_synthesize(
        self,
        *,
        tts: TTS,
        input_ch: aio.ChanReceiver[str | SynthesizeStream._FlushSentinel],
        conn_options: APIConnectOptions,
        recovering: bool = False,
    ) -> AsyncGenerator[SynthesizedAudio, None]:
        # each instance gets the input in its own dialect. The flag is handed over
        # synchronously before stream() snapshots it, so the instance converts <expr/>
        # itself where it can.
        tts._set_markup_input(self._markup_input)
        # If TTS doesn't support streaming, wrap it with StreamAdapter
        temporary_adapter: StreamAdapter | None = None
        if tts.capabilities.streaming:
            stream = tts.stream(conn_options=conn_options)
        else:
            # the default tokenizer: xml-aware while markup can appear, so a marker is
            # never split across two requests
            temporary_adapter = StreamAdapter(tts=tts)
            stream = temporary_adapter.stream(conn_options=conn_options)

        stripper: TranscriptMarkupStripper | None = None
        if self._markup_input:
            # a natively streaming plugin sends its input as-is: drop the markers there
            lowers = temporary_adapter is not None or isinstance(tts, StreamAdapter)
            stripper = self._fallback_adapter._child_stripper(
                tts, strip_expr=not (lowers or _converts_input(tts))
            )

        @utils.log_exceptions(logger=logger)
        async def _forward_input_task() -> None:
            try:
                async for data in input_ch:
                    if isinstance(data, str):
                        if stripper is not None:
                            data = stripper.push(data)
                        if data:
                            stream.push_text(data)
                    elif isinstance(data, self._FlushSentinel):
                        if stripper is not None and (rest := stripper.flush()):
                            stream.push_text(rest)
                        stream.flush()
                if stripper is not None and (rest := stripper.flush()):
                    stream.push_text(rest)
            finally:
                stream.end_input()

        input_task = asyncio.create_task(_forward_input_task())

        def _capture_started_time() -> None:
            # ttfb measures the fallback adapter as a whole: anchor on the first time a
            # sentence was handed to any underlying TTS — even one that failed before
            # emitting audio — and never overwrite it when falling back to another TTS
            if not recovering and not self._started_time and stream._started_time:
                self._started_time = stream._started_time

        try:
            async with stream:
                should_set_active = not recovering
                try:
                    async for audio in stream:
                        _capture_started_time()
                        if should_set_active:
                            should_set_active = False
                            self._fallback_adapter._active_instance = tts
                        yield audio
                finally:
                    if recovering:
                        _mark_recovery(stream)
        except Exception as e:
            if recovering:
                logger.warning(
                    "TTS recovery failed",
                    extra={"streamed": True, "tts": tts.label},
                    exc_info=e,
                )
                raise

            logger.exception(
                "TTS failed; switching to the next model",
                extra={"streamed": True, "tts": tts.label},
            )
            raise
        finally:
            _capture_started_time()
            try:
                await utils.aio.cancel_and_wait(input_task)
            finally:
                if temporary_adapter is not None:
                    await temporary_adapter.aclose()

    async def _run(self, output_emitter: AudioEmitter) -> None:
        start_time = time.time()

        all_failed = all(not tts_status.available for tts_status in self._fallback_adapter._status)
        if all_failed:
            logger.error("all TTSs are unavailable, retrying")

        # a retry (SynthesizeStream._main_task) replays the whole input into a fresh
        # _input_ch, which _forward_input_task below records again: start empty, or the
        # text an earlier attempt read is sent to the TTS a second time
        self._pushed_tokens = []

        new_input_ch: aio.Chan[str | SynthesizeStream._FlushSentinel] | None = None
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._fallback_adapter.sample_rate,
            num_channels=self._fallback_adapter.num_channels,
            mime_type="audio/pcm",
            stream=True,
        )
        output_emitter.start_segment(segment_id=utils.shortuuid())

        async def _forward_input_task() -> None:
            nonlocal new_input_ch

            async for data in self._input_ch:
                if new_input_ch:
                    new_input_ch.send_nowait(data)

                if isinstance(data, str) and data:
                    self._pushed_tokens.append(data)

            if new_input_ch:
                new_input_ch.close()

        input_task = asyncio.create_task(_forward_input_task())

        # a probe needs text to synthesize, and _pushed_tokens is only filled
        # once _forward_input_task has run: an instance that is skipped because
        # it is already unavailable is reached before that happens, so the
        # probes are started below, after the input has been consumed
        pending_recovery: list[TTS] = []

        try:
            for i, tts in enumerate(self._fallback_adapter._tts_instances):
                tts_status = self._fallback_adapter._status[i]
                if tts_status.available or all_failed:
                    tts_status.serving += 1
                    try:
                        new_input_ch = aio.Chan[str | SynthesizeStream._FlushSentinel]()

                        for text in self._pushed_tokens:
                            new_input_ch.send_nowait(text)

                        if input_task.done():
                            new_input_ch.close()

                        resampler = (
                            rtc.AudioResampler(
                                input_rate=tts.sample_rate,
                                output_rate=self._fallback_adapter.sample_rate,
                                num_channels=self._fallback_adapter.num_channels,
                            )
                            if tts_status.needs_resampling
                            else None
                        )
                        async for synthesized_audio in self._try_synthesize(
                            tts=tts,
                            input_ch=new_input_ch,
                            conn_options=dataclasses.replace(
                                self._conn_options,
                                max_retry=self._fallback_adapter._max_retry_per_tts,
                                timeout=self._conn_options.timeout,
                                retry_interval=self._conn_options.retry_interval,
                            ),
                            recovering=False,
                        ):
                            if texts := synthesized_audio.frame.userdata.get(
                                USERDATA_TIMED_TRANSCRIPT
                            ):
                                output_emitter.push_timed_transcript(texts)

                            if resampler is not None:
                                for resampled_frame in resampler.push(synthesized_audio.frame):
                                    output_emitter.push_frame(resampled_frame)

                                if synthesized_audio.is_final:
                                    for resampled_frame in resampler.flush():
                                        output_emitter.push_frame(resampled_frame)
                            else:
                                output_emitter.push_frame(synthesized_audio.frame)

                        _record_fallback_served(tts, i, self._tts_request_span, self._caller_span)
                        return
                    except Exception:
                        if tts_status.available:
                            tts_status.available = False
                            self._tts.emit(
                                "tts_availability_changed",
                                AvailabilityChangedEvent(tts=tts, available=False),
                            )

                        if output_emitter.pushed_duration() > 0.0:
                            logger.warning(
                                "TTS produced audio before failing; skipping fallback for this segment",
                                extra={"tts": tts.label},
                            )
                            # the caller heard this instance's audio: it served, partially
                            _record_fallback_served(
                                tts, i, self._tts_request_span, self._caller_span
                            )
                            return
                    finally:
                        tts_status.serving -= 1

                pending_recovery.append(tts)

            raise APIConnectionError(
                f"all TTSs failed ({[tts.label for tts in self._fallback_adapter._tts_instances]}) after {time.time() - start_time} seconds"  # noqa: E501
            )
        finally:
            await utils.aio.cancel_and_wait(input_task)

            for tts in pending_recovery:
                self._try_recovery(tts)

    def _try_recovery(self, tts: TTS) -> None:
        assert isinstance(self._tts, FallbackAdapter)

        if self._tts._closed:
            # a stream still in flight when the adapter closed runs its finally
            # after the sweep, and nothing would cancel a probe started here
            return

        retry_text = self._pushed_tokens.copy()
        if not retry_text:
            return

        tts_status = self._tts._status[self._tts._tts_instances.index(tts)]
        recovering_task = tts_status.recovering_stream_task
        if recovering_task is None or recovering_task.done():

            async def _recover_tts_task(tts: TTS) -> None:
                _in_recovery_probe.set(True)
                try:
                    input_ch = aio.Chan[str | SynthesizeStream._FlushSentinel]()
                    for t in retry_text:
                        input_ch.send_nowait(t)

                    input_ch.close()

                    async for _ in self._try_synthesize(
                        tts=tts,
                        input_ch=input_ch,
                        recovering=True,
                        conn_options=dataclasses.replace(
                            self._conn_options,
                            max_retry=0,
                            timeout=self._conn_options.timeout,
                            retry_interval=self._conn_options.retry_interval,
                        ),
                    ):
                        pass

                    tts_status.available = True
                    logger.info("TTS recovered", extra={"tts": tts.label})
                    self._tts.emit(
                        "tts_availability_changed",
                        AvailabilityChangedEvent(tts=tts, available=True),
                    )
                except Exception:
                    return

            tts_status.recovering_stream_task = asyncio.create_task(_recover_tts_task(tts))
