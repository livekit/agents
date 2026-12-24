from __future__ import annotations

import asyncio
import dataclasses
import math
import random
import time
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from opentelemetry import trace

from livekit import rtc

from .. import utils
from .._exceptions import APIConnectionError, APIError
from ..log import logger
from ..metrics import TTSMetrics
from ..telemetry import trace_types
from ..types import DEFAULT_API_CONNECT_OPTIONS, USERDATA_TIMED_TRANSCRIPT, APIConnectOptions
from ..utils import aio
from .stream_adapter import StreamAdapter
from .tts import (
    TTS,
    AudioEmitter,
    ChunkedStream,
    SynthesizedAudio,
    SynthesizeStream,
    TTSCapabilities,
    _event_from_probe,
    _in_recovery_probe,
)

if TYPE_CHECKING:
    from ..llm.chat_context import MetricsMetadata
    from ..voice.io import TimedString

# don't retry when using the fallback adapter
DEFAULT_FALLBACK_API_CONNECT_OPTIONS = APIConnectOptions(
    max_retry=0, timeout=DEFAULT_API_CONNECT_OPTIONS.timeout
)

# a recovery check that has not finished by then has failed
_RECOVERY_CHECK_TIMEOUT = 10.0


@dataclass
class _TTSStatus:
    available: bool
    needs_resampling: bool
    # the recovery check in flight, at most one per instance whichever path started it
    recovering_task: asyncio.Task[None] | None = None
    # the backoff window after the latest failed check (before jitter; 0 until a check fails),
    # and the loop time before which no new check starts
    recovery_window: float = 0.0
    next_check_at: float = 0.0
    # counts restorations; a check started in an earlier unavailable episode has no say
    recovery_generation: int = 0
    # whether a synthesize() request failed on it since it last became unavailable: checks
    # then use synthesize(), which can fail while stream() works (separate APIs)
    synthesize_failed: bool = False
    # user attempts in flight; only their notices are forwarded (a probe's audio is discarded)
    serving: int = 0
    # the latest user attempt that selected this instance and has not failed (sticky routing);
    # shared by the synthesize and stream paths
    selection_id: int = 0


@dataclass
class AvailabilityChangedEvent:
    tts: TTS
    available: bool


class FallbackAdapter(
    TTS[Literal["tts_availability_changed", "fallback_activated"]],
):
    """Agent Fallback Adapter for TTS. Manages multiple TTS instances with automatic fallback
    when the primary provider fails.

    When an instance fails, requests skip it, and the adapter checks in the background whether
    it has recovered by synthesizing a short phrase on it and discarding the audio. Checks are
    started by requests (an idle adapter sends none), run one at a time per instance and back
    off after each failure (see ``recovery_delay``). Providers may bill them.
    """

    def __init__(
        self,
        tts: list[TTS],
        *,
        max_retry_per_tts: int = 2,
        sample_rate: int | None = None,
        sticky: bool = False,
        recovery_delay: float = 1.0,
        max_recovery_delay: float = 30.0,
    ) -> None:
        """
        Initialize a FallbackAdapter that manages multiple TTS instances.

        Args:
            tts (list[TTS]): A list of TTS instances to use for fallback.
            max_retry_per_tts (int, optional): Maximum number of retries per TTS instance. Defaults to 2.
            sample_rate (int | None, optional): Desired sample rate for the synthesized audio. If None, uses the maximum sample rate among the TTS instances.
            sticky (bool, optional): Keep using the current TTS until it fails, even if a
                higher-priority TTS recovers. On failure, try the remaining TTS instances in the
                given order. Defaults to False.
            recovery_delay (float, optional): Base backoff in seconds between recovery checks
                of an unavailable instance: after the n-th consecutive failed check, the next
                waits ``recovery_delay`` times 2^(n-1) (randomized to between half and all of
                it). A finite number of 0 or more; 0 means no backoff. Defaults to 1.0.
            max_recovery_delay (float, optional): Upper bound in seconds on that wait. A
                finite number of 0 or more. Defaults to 30.0.

        Raises:
            ValueError: If less than one TTS instance is provided.
            ValueError: If TTS instances have different numbers of channels.
            ValueError: If ``recovery_delay`` or ``max_recovery_delay`` is negative or not
                finite.
        """  # noqa: E501

        if len(tts) < 1:
            raise ValueError("at least one TTS instance must be provided.")

        if len({t.num_channels for t in tts}) != 1:
            raise ValueError("all TTS must have the same number of channels")

        for name, value in (
            ("recovery_delay", recovery_delay),
            ("max_recovery_delay", max_recovery_delay),
        ):
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be a finite number of 0 or more, got {value}")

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
        self._sticky = sticky
        self._recovery_delay = recovery_delay
        self._max_recovery_delay = max_recovery_delay
        # the jitter source; tests replace it
        self._random: Callable[[], float] = random.random
        self._attempt_id = 0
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

            self._status.append(_TTSStatus(available=True, needs_resampling=needs_resampling))

            t.on("metrics_collected", self._on_metrics_collected)
            forwarder = self._fallback_forwarder(self._status[-1])
            self._fallback_forwarders.append(forwarder)
            t.on("fallback_activated", forwarder)

    def _tts_order(self) -> list[int]:
        """The order a request tries the instances in: the given order, or with ``sticky`` the
        most recently selected available instance first, then the rest in the given order."""
        order = list(range(len(self._tts_instances)))
        if self._sticky:
            selected = max(
                order,
                key=lambda i: self._status[i].selection_id if self._status[i].available else 0,
            )
            order.remove(selected)
            order.insert(0, selected)
        return order

    def _check_unreached(self, unreached: Iterator[int]) -> None:
        """Check the instances a request never reached (the rest of its order). Without
        ``sticky`` these come after the instance that served and are left alone; with it, a
        recovered higher-priority instance would otherwise never be checked."""
        if self._sticky:
            for i in unreached:
                self._try_recovery(self._tts_instances[i])

    def _next_instance(self) -> TTS:
        """The first available instance in request order, or the primary if all are down
        (they are then all retried, primary first). Without ``sticky``, a failed instance's
        recovery task flips it back to available, so a recovered primary is reported again
        before it has served."""
        for i in self._tts_order():
            if self._status[i].available:
                return self._tts_instances[i]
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

    def _begin_attempt(self, status: _TTSStatus) -> int:
        status.serving += 1
        self._attempt_id += 1
        status.selection_id = self._attempt_id
        return self._attempt_id

    def _on_attempt_failed(self, tts: TTS, status: _TTSStatus, *, synthesize: bool) -> None:
        status.selection_id = 0
        if synthesize:
            status.synthesize_failed = True
        if status.available:
            status.available = False
            self.emit(
                "tts_availability_changed", AvailabilityChangedEvent(tts=tts, available=False)
            )

    def _on_attempt_succeeded(self, tts: TTS, status: _TTSStatus, attempt_id: int) -> None:
        # Restore this selection after concurrent failures without outranking a newer
        # selection that has not failed.
        status.selection_id = max(status.selection_id, attempt_id)
        # once the adapter is closed, a request still finishing restores nothing
        if self._sticky and not status.available and not self._closed:
            status.available = True
            self._reset_recovery_backoff(status)
            self.emit("tts_availability_changed", AvailabilityChangedEvent(tts=tts, available=True))

    def _next_recovery_window(self, window: float) -> float:
        """The backoff window after one more failed check, given the current one:
        ``recovery_delay`` after the first, then doubled, capped at ``max_recovery_delay``."""
        return min(window * 2 if window else self._recovery_delay, self._max_recovery_delay)

    def _jittered(self, window: float) -> float:
        """Equal jitter: half to all of the window."""
        return window * (0.5 + self._random() / 2)

    @staticmethod
    def _reset_recovery_backoff(status: _TTSStatus) -> None:
        status.recovery_window = 0.0
        status.next_check_at = 0.0
        status.recovery_generation += 1
        status.synthesize_failed = False

    def _try_recovery(self, tts: TTS) -> None:
        """Start a background recovery check of ``tts``, which a request found unavailable,
        unless it is available again, a check is running, or its backoff window has not
        passed."""
        if self._closed:
            # nothing would cancel a check started now
            return

        status = self._status[self._tts_instances.index(tts)]
        if status.available:
            # recovered since the request found it unavailable
            return
        if status.recovering_task is not None and not status.recovering_task.done():
            return
        if asyncio.get_running_loop().time() < status.next_check_at:
            return

        status.recovering_task = asyncio.create_task(self._recover(tts, status))

    async def _recover(self, tts: TTS, status: _TTSStatus) -> None:
        _in_recovery_probe.set(True)
        generation = status.recovery_generation
        try:
            await asyncio.wait_for(
                self._run_recovery_check(
                    tts,
                    # synthesize() and stream() can fail independently (an HTTP and a
                    # WebSocket API, say): check synthesize() if it failed, unless the instance
                    # cannot synthesize() at all
                    streamed=not (status.synthesize_failed and tts._supports_synthesize),
                ),
                _RECOVERY_CHECK_TIMEOUT,
            )
        except Exception as e:
            if status.available or status.recovery_generation != generation:
                # a sticky request restored it while this check ran; if it has failed again
                # since, that is a new episode this result says nothing about
                return
            status.recovery_window = self._next_recovery_window(status.recovery_window)
            status.next_check_at = asyncio.get_running_loop().time() + self._jittered(
                status.recovery_window
            )
            logger.warning("TTS recovery failed", extra={"tts": tts.label}, exc_info=e)
            return

        if status.recovery_generation != generation and not status.available:
            # restored and then failed again while this check ran: the newer failure stands
            return
        self._reset_recovery_backoff(status)
        # a sticky request may have restored it while this check ran
        if not status.available:
            status.available = True
            logger.info("TTS recovered", extra={"tts": tts.label})
            self.emit("tts_availability_changed", AvailabilityChangedEvent(tts=tts, available=True))

    @staticmethod
    async def _run_recovery_check(tts: TTS, *, streamed: bool) -> None:
        conn_options = APIConnectOptions(max_retry=0, timeout=_RECOVERY_CHECK_TIMEOUT)
        text = tts._recovery_text()
        stream: ChunkedStream | SynthesizeStream
        # an instance that does not stream serves stream() requests with synthesize() (through
        # a StreamAdapter), so it is checked with synthesize() either way
        if tts.capabilities.streaming and streamed:
            stream = tts.stream(conn_options=conn_options)
            stream.push_text(text)
            stream.end_input()
        else:
            stream = tts.synthesize(text, conn_options=conn_options)

        received = False
        async with stream:
            try:
                async for _ in stream:
                    received = True
            finally:
                _mark_recovery(stream)
        if not received:
            raise APIError("recovery check returned no audio")

    def _on_metrics_collected(self, *args: Any, **kwargs: Any) -> None:
        # a recovery probe's metrics are forwarded as a marked copy: the probe runs in the
        # context of the speech whose request started it, but produced none of its audio. A
        # listener on the instance itself may already have stamped that speech on the original
        if args and isinstance(args[0], TTSMetrics) and _event_from_probe():
            args = (args[0].model_copy(update={"recovery": True, "speech_id": None}), *args[1:])
        self.emit("metrics_collected", *args, **kwargs)

    def _fallback_forwarder(self, status: _TTSStatus) -> Callable[..., None]:
        def forward(*args: Any, **kwargs: Any) -> None:
            if status.serving and not _event_from_probe():
                self.emit("fallback_activated", *args, **kwargs)

        return forward

    async def aclose(self) -> None:
        # set before the sweep: _try_recovery is synchronous, so a check is
        # either already in its slot (and cancelled below) or refused by this
        # flag. A stream still in flight runs its finally after this returns,
        # and must not start a check that nothing is left to cancel
        self._closed = True

        for tts_status in self._status:
            if tts_status.recovering_task is not None:
                await aio.cancel_and_wait(tts_status.recovering_task)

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
        # StreamAdapter can synthesize the next sentence while the caller is still reading the
        # previous one. Until the caller first reads this stream, hold its output so a failed
        # attempt can still be replaced without the caller hearing any of it.
        self._unread: list[rtc.AudioFrame | TimedString] | None = []
        self._output_emitter: AudioEmitter | None = None

    def _forward_frame(self, frame: rtc.AudioFrame) -> None:
        if self._unread is not None:
            self._unread.append(frame)
        else:
            assert self._output_emitter is not None
            self._output_emitter.push_frame(frame)

    def _forward_timed_transcripts(self, texts: list[TimedString]) -> None:
        if self._unread is not None:
            self._unread.extend(texts)
        else:
            assert self._output_emitter is not None
            self._output_emitter.push_timed_transcript(texts)

    def _release_audio(self) -> None:
        unread = self._unread
        if unread is None:
            return

        self._unread = None
        if self._output_emitter is None:
            assert not unread
            return

        for item in unread:
            if isinstance(item, rtc.AudioFrame):
                self._output_emitter.push_frame(item)
            else:
                self._output_emitter.push_timed_transcript(item)

    async def __anext__(self) -> SynthesizedAudio:
        self._release_audio()
        return await super().__anext__()

    async def _metrics_monitor_task(self, event_aiter: AsyncIterable[SynthesizedAudio]) -> None:
        async for _ in event_aiter:
            pass

    async def _try_synthesize(self, *, tts: TTS) -> AsyncGenerator[SynthesizedAudio, None]:
        try:
            async with tts.synthesize(
                self._input_text,
                conn_options=dataclasses.replace(
                    self._conn_options,
                    max_retry=self._fallback_adapter._max_retry_per_tts,
                    timeout=self._conn_options.timeout,
                    retry_interval=self._conn_options.retry_interval,
                ),
            ) as stream:
                should_set_active = True
                async for audio in stream:
                    if should_set_active:
                        should_set_active = False
                        self._fallback_adapter._active_instance = tts
                    yield audio

        except Exception:
            logger.warning(
                "TTS failed; switching to the next model",
                extra={"streamed": False, "tts": tts.label},
            )
            raise

    async def _run(self, output_emitter: AudioEmitter) -> None:
        assert isinstance(self._tts, FallbackAdapter)
        self._output_emitter = output_emitter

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

        # the rest of the order: what a request served or closed early never reached
        remaining = iter(self._tts._tts_order())
        try:
            for i in remaining:
                tts = self._tts._tts_instances[i]
                tts_status = self._tts._status[i]
                if tts_status.available or all_failed:
                    attempt_id = self._tts._begin_attempt(tts_status)
                    try:
                        saw_raw_audio = False
                        resampler = (
                            rtc.AudioResampler(
                                input_rate=tts.sample_rate,
                                output_rate=self._tts.sample_rate,
                                num_channels=self._tts.num_channels,
                            )
                            if tts_status.needs_resampling
                            else None
                        )
                        async for synthesized_audio in self._try_synthesize(tts=tts):
                            saw_raw_audio = True
                            if texts := synthesized_audio.frame.userdata.get(
                                USERDATA_TIMED_TRANSCRIPT
                            ):
                                self._forward_timed_transcripts(texts)

                            if resampler is not None:
                                for rf in resampler.push(synthesized_audio.frame):
                                    self._forward_frame(rf)
                            else:
                                self._forward_frame(synthesized_audio.frame)

                        if resampler is not None:
                            for rf in resampler.flush():
                                self._forward_frame(rf)

                        self._release_audio()
                        self._tts._on_attempt_succeeded(tts, tts_status, attempt_id)
                        _record_fallback_served(tts, i, self._tts_request_span, self._caller_span)
                        return
                    except asyncio.CancelledError:
                        # closed by the caller (barge-in): an instance that already spoke worked
                        if output_emitter.pushed_duration() > 0.0:
                            self._tts._on_attempt_succeeded(tts, tts_status, attempt_id)
                        raise
                    except Exception:  # exceptions already logged inside _try_synthesize
                        self._tts._on_attempt_failed(tts, tts_status, synthesize=True)

                        # Audio the caller has not read can still be dropped and replaced.
                        unread = self._unread is not None
                        if self._unread is not None:
                            self._unread.clear()
                        if saw_raw_audio and not unread:
                            logger.warning(
                                "TTS produced audio before failing; skipping fallback",
                                extra={"tts": tts.label},
                            )
                            # the caller heard this instance's audio: it served, partially
                            _record_fallback_served(
                                tts, i, self._tts_request_span, self._caller_span
                            )
                            # it still failed: check it, as for any failure
                            self._tts._try_recovery(tts)
                            return
                    finally:
                        tts_status.serving -= 1

                self._tts._try_recovery(tts)

            raise APIConnectionError(
                f"all TTSs failed ({[tts.label for tts in self._tts._tts_instances]}) after {time.time() - start_time} seconds"  # noqa: E501
            )
        finally:
            self._tts._check_unreached(remaining)


class FallbackSynthesizeStream(SynthesizeStream):
    _tts_request_span_name: ClassVar[str] = "tts_fallback_adapter"
    # each instance's request span nests directly under the adapter's
    _tts_attempt_span_name: ClassVar[str | None] = None

    def __init__(self, *, tts: FallbackAdapter, conn_options: APIConnectOptions):
        super().__init__(tts=tts, conn_options=conn_options)
        self._fallback_adapter = tts
        self._caller_span = trace.get_current_span()
        self._pushed_tokens: list[str] = []

    async def _metrics_monitor_task(self, event_aiter: AsyncIterable[SynthesizedAudio]) -> None:
        async for _ in event_aiter:
            pass

    async def _try_synthesize(
        self,
        *,
        tts: TTS,
        input_ch: aio.ChanReceiver[str | SynthesizeStream._FlushSentinel],
        conn_options: APIConnectOptions,
    ) -> AsyncGenerator[SynthesizedAudio, None]:
        # If TTS doesn't support streaming, wrap it with StreamAdapter
        temporary_adapter: StreamAdapter | None = None
        if tts.capabilities.streaming:
            stream = tts.stream(conn_options=conn_options)
        else:
            from .. import tokenize

            temporary_adapter = StreamAdapter(
                tts=tts,
                sentence_tokenizer=tokenize.blingfire.SentenceTokenizer(retain_format=True),
            )
            stream = temporary_adapter.stream(conn_options=conn_options)

        @utils.log_exceptions(logger=logger)
        async def _forward_input_task() -> None:
            try:
                async for data in input_ch:
                    if isinstance(data, str):
                        stream.push_text(data)
                    elif isinstance(data, self._FlushSentinel):
                        stream.flush()
            finally:
                stream.end_input()

        input_task = asyncio.create_task(_forward_input_task())

        def _capture_started_time() -> None:
            # ttfb measures the fallback adapter as a whole: anchor on the first time a
            # sentence was handed to any underlying TTS — even one that failed before
            # emitting audio — and never overwrite it when falling back to another TTS
            if not self._started_time and stream._started_time:
                self._started_time = stream._started_time

        try:
            async with stream:
                should_set_active = True
                async for audio in stream:
                    _capture_started_time()
                    if should_set_active:
                        should_set_active = False
                        self._fallback_adapter._active_instance = tts
                    yield audio
        except Exception:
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

        # the instances to probe once this request ends
        pending_recovery: list[TTS] = []

        # the rest of the order: what a request served or closed early never reached
        remaining = iter(self._fallback_adapter._tts_order())
        try:
            for i in remaining:
                tts = self._fallback_adapter._tts_instances[i]
                tts_status = self._fallback_adapter._status[i]
                if tts_status.available or all_failed:
                    attempt_id = self._fallback_adapter._begin_attempt(tts_status)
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

                        self._fallback_adapter._on_attempt_succeeded(tts, tts_status, attempt_id)
                        _record_fallback_served(tts, i, self._tts_request_span, self._caller_span)
                        return
                    except asyncio.CancelledError:
                        # closed by the caller (barge-in): an instance that already spoke worked
                        if output_emitter.pushed_duration() > 0.0:
                            self._fallback_adapter._on_attempt_succeeded(
                                tts, tts_status, attempt_id
                            )
                        raise
                    except Exception:
                        self._fallback_adapter._on_attempt_failed(tts, tts_status, synthesize=False)

                        if output_emitter.pushed_duration() > 0.0:
                            logger.warning(
                                "TTS produced audio before failing; skipping fallback for this segment",
                                extra={"tts": tts.label},
                            )
                            # the caller heard this instance's audio: it served, partially
                            _record_fallback_served(
                                tts, i, self._tts_request_span, self._caller_span
                            )
                            # it still failed: check it, as for any failure
                            pending_recovery.append(tts)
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
                self._fallback_adapter._try_recovery(tts)
            self._fallback_adapter._check_unreached(remaining)
