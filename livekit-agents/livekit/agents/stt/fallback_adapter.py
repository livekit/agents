from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import time
from collections.abc import AsyncIterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from livekit import rtc

from .. import utils
from .._exceptions import APIConnectionError, APIError
from ..log import logger
from ..types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, APIConnectOptions, NotGivenOr
from ..utils import aio
from ..utils.audio import AudioBuffer
from ..utils.backoff import RecoveryBackoff, RecoveryTracker, retry_after_from_exception
from ..vad import VAD
from .stt import STT, RecognizeStream, SpeechEvent, SpeechEventType, STTCapabilities

if TYPE_CHECKING:
    from ..llm.chat_context import MetricsMetadata
    from ..voice.events import ConversationItemAddedEvent

# don't retry when using the fallback adapter
DEFAULT_FALLBACK_API_CONNECT_OPTIONS = APIConnectOptions(
    max_retry=0, timeout=DEFAULT_API_CONNECT_OPTIONS.timeout
)


@dataclass
class AvailabilityChangedEvent:
    stt: STT
    available: bool


@dataclass
class _STTStatus:
    available: bool
    recovering_recognize_task: asyncio.Task[None] | None
    recovering_stream_task: asyncio.Task[None] | None


class FallbackAdapter(
    STT[Literal["stt_availability_changed"]],
):
    """Agent Fallback Adapter for STT. Manages multiple STT instances with automatic fallback
    when the primary provider fails.

    ``recovery_backoff`` enables exponential backoff between recovery probes of an
    unavailable STT; ``None`` (the default) probes after every failure, as before. A
    ``Retry-After`` hint from the provider overrides the computed delay.
    """

    def __init__(
        self,
        stt: list[STT],
        *,
        vad: VAD | None = None,
        attempt_timeout: float = 10.0,
        max_retry_per_stt: int = 1,
        retry_interval: float = 5,
        recovery_backoff: RecoveryBackoff | None = None,
    ) -> None:
        if len(stt) < 1:
            raise ValueError("At least one STT instance must be provided.")

        owned_stream_adapters: list[STT] = []
        non_streaming_stt = [t for t in stt if not t.capabilities.streaming]
        if non_streaming_stt:
            if vad is None:
                labels = ", ".join(t.label for t in non_streaming_stt)
                raise ValueError(
                    f"STTs do not support streaming: {labels}. "
                    "Provide a VAD to enable stt.StreamAdapter automatically "
                    "or wrap them with stt.StreamAdapter before using this adapter."
                )
            from ..stt import StreamAdapter

            adapted_stt: list[STT] = []
            for stt_instance in stt:
                if not stt_instance.capabilities.streaming:
                    stt_instance = StreamAdapter(stt=stt_instance, vad=vad)
                    owned_stream_adapters.append(stt_instance)
                adapted_stt.append(stt_instance)
            stt = adapted_stt

        # Use the primary STT's aligned_transcript if all providers support it, since
        # the SDK only checks truthiness, not the specific granularity.
        aligned_transcript: Literal["word", "chunk", False] = False
        if all(t.capabilities.aligned_transcript for t in stt):
            aligned_transcript = stt[0].capabilities.aligned_transcript

        super().__init__(
            capabilities=STTCapabilities(
                streaming=True,
                interim_results=all(t.capabilities.interim_results for t in stt),
                diarization=all(t.capabilities.diarization for t in stt),
                aligned_transcript=aligned_transcript,
                keyterms=any(t.capabilities.keyterms for t in stt),
                chat_context=any(t.capabilities.chat_context for t in stt),
                manual_flush=all(t.capabilities.manual_flush for t in stt),
            )
        )

        self._stt_instances = stt
        self._owned_stream_adapters = owned_stream_adapters
        self._attempt_timeout = attempt_timeout
        self._max_retry_per_stt = max_retry_per_stt
        self._retry_interval = retry_interval

        self._status: list[_STTStatus] = [
            _STTStatus(
                available=True,
                recovering_recognize_task=None,
                recovering_stream_task=None,
            )
            for _ in self._stt_instances
        ]
        self._recovery = RecoveryTracker(recovery_backoff)

        # the instance that most recently served a request; used to label metrics & traces
        self._active_instance: STT = self._stt_instances[0]

        for stt_instance in self._stt_instances:
            stt_instance.on("metrics_collected", self._on_metrics_collected)
        self._recognize_metrics_needed = False  # don't emit metrics via fallback adapter

    def _next_instance(self) -> STT:
        """The instance the next request goes to first: the first one marked available, or
        the primary once all are down (they are then all retried, primary first). A failed
        instance's recovery task flips it back to available, so a recovered primary is
        reported again before it has served."""
        for instance, status in zip(self._stt_instances, self._status, strict=True):
            if status.available:
                return instance
        return self._stt_instances[0]

    @property
    def capabilities(self) -> STTCapabilities:
        # update manual_flush as instance might be updated
        self._capabilities.manual_flush = all(
            instance.capabilities.manual_flush for instance in self._stt_instances
        )
        return self._capabilities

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

    def _update_session_keyterms(self, keyterms: list[str]) -> None:
        # forward to every underlying STT; unsupported ones warn-and-skip internally
        for stt_instance in self._stt_instances:
            stt_instance._update_session_keyterms(keyterms)

    def _push_conversation_item(self, ev: ConversationItemAddedEvent) -> None:
        # forward to every underlying STT; unsupported ones warn-and-skip internally
        for stt_instance in self._stt_instances:
            stt_instance._push_conversation_item(ev)

    async def _try_recognize(
        self,
        *,
        stt: STT,
        buffer: utils.AudioBuffer,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
        recovering: bool = False,
    ) -> SpeechEvent:
        try:
            return await stt.recognize(
                buffer,
                language=language,
                conn_options=dataclasses.replace(
                    conn_options,
                    max_retry=self._max_retry_per_stt,
                    timeout=self._attempt_timeout,
                    retry_interval=self._retry_interval,
                ),
            )
        except asyncio.TimeoutError:
            if recovering:
                logger.warning(
                    "STT recovery timed out", extra={"streamed": False, "stt": stt.label}
                )
                raise

            logger.warning(
                "STT timed out; switching to the next model",
                extra={"streamed": False, "stt": stt.label},
            )

            raise
        except APIError as e:
            if recovering:
                logger.warning(
                    "STT recovery failed",
                    extra={"streamed": False, "stt": stt.label},
                    exc_info=e,
                )
                raise

            logger.warning(
                "STT failed; switching to next model",
                extra={"streamed": False, "stt": stt.label},
                exc_info=e,
            )
            raise
        except Exception:
            if recovering:
                logger.exception("STT recovery failed", extra={"streamed": False, "stt": stt.label})
                raise

            logger.exception(
                "STT failed; switching to the next model",
                extra={"streamed": False, "stt": stt.label},
            )
            raise

    def _try_recovery(
        self,
        *,
        stt: STT,
        buffer: utils.AudioBuffer,
        language: NotGivenOr[str],
        conn_options: APIConnectOptions,
    ) -> None:
        idx = self._stt_instances.index(stt)
        stt_status = self._status[idx]
        if (
            stt_status.recovering_recognize_task is None
            or stt_status.recovering_recognize_task.done()
        ):
            if not self._recovery.ready(idx):
                return

            async def _recover_stt_task(stt: STT) -> None:
                try:
                    await self._try_recognize(
                        stt=stt,
                        buffer=buffer,
                        language=language,
                        conn_options=conn_options,
                        recovering=True,
                    )

                    self._recovery.record_success(idx)
                    stt_status.available = True
                    logger.info("STT recovered", extra={"stt": stt.label})
                    self.emit(
                        "stt_availability_changed",
                        AvailabilityChangedEvent(stt=stt, available=True),
                    )
                except Exception as e:
                    self._recovery.record_failure(idx, retry_after=retry_after_from_exception(e))
                    logger.debug(
                        "STT recovery attempt failed",
                        exc_info=e,
                        extra={"stt": stt.label},
                    )
                    return

            stt_status.recovering_recognize_task = asyncio.create_task(_recover_stt_task(stt))

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> SpeechEvent:
        start_time = time.time()

        all_failed = all(not stt_status.available for stt_status in self._status)
        if all_failed:
            logger.error("all STTs are unavailable, retrying")

        for i, stt in enumerate(self._stt_instances):
            stt_status = self._status[i]
            if stt_status.available or all_failed:
                try:
                    event = await self._try_recognize(
                        stt=stt,
                        buffer=buffer,
                        language=language,
                        conn_options=conn_options,
                        recovering=False,
                    )
                    self._active_instance = stt
                    return event
                except Exception:  # exceptions already logged inside _try_recognize
                    if stt_status.available:
                        stt_status.available = False
                        self.emit(
                            "stt_availability_changed",
                            AvailabilityChangedEvent(stt=stt, available=False),
                        )

            self._try_recovery(stt=stt, buffer=buffer, language=language, conn_options=conn_options)

        raise APIConnectionError(
            f"all STTs failed ({[stt.label for stt in self._stt_instances]}) after {time.time() - start_time} seconds"  # noqa: E501
        )

    async def recognize(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_FALLBACK_API_CONNECT_OPTIONS,
    ) -> SpeechEvent:
        return await super().recognize(buffer, language=language, conn_options=conn_options)

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_FALLBACK_API_CONNECT_OPTIONS,
    ) -> RecognizeStream:
        return FallbackRecognizeStream(stt=self, language=language, conn_options=conn_options)

    def prewarm(self) -> None:
        """Pre-warm the primary STT.

        Only the first instance is prewarmed; the remaining instances are not expected to
        serve traffic unless the primary fails.
        """
        if self._stt_instances:
            self._stt_instances[0].prewarm()

    async def aclose(self) -> None:
        for stt_status in self._status:
            if stt_status.recovering_recognize_task is not None:
                await aio.cancel_and_wait(stt_status.recovering_recognize_task)

            if stt_status.recovering_stream_task is not None:
                await aio.cancel_and_wait(stt_status.recovering_stream_task)

        for stt in self._stt_instances:
            stt.off("metrics_collected", self._on_metrics_collected)

        for stream_adapter in self._owned_stream_adapters:
            await stream_adapter.aclose()

    def _on_metrics_collected(self, *args: Any, **kwargs: Any) -> None:
        self.emit("metrics_collected", *args, **kwargs)


class FallbackRecognizeStream(RecognizeStream):
    def __init__(
        self,
        *,
        stt: FallbackAdapter,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ):
        super().__init__(
            stt=stt, conn_options=conn_options, sample_rate=NOT_GIVEN, num_channels=None
        )
        self._language = language
        self._fallback_adapter = stt
        self._recovering_streams: list[RecognizeStream] = []
        self._main_stream: RecognizeStream | None = None

    @property
    def manual_flush(self) -> bool:
        # the live child decides: its need is fixed at creation and outlives an option change
        if self._main_stream is not None:
            return self._main_stream.manual_flush
        return super().manual_flush

    async def _run(self) -> None:
        start_time = time.time()

        all_failed = all(not stt_status.available for stt_status in self._fallback_adapter._status)
        if all_failed:
            logger.error("all STTs are unavailable, retrying")

        main_stream: RecognizeStream | None = None
        # the leg that continues this stream's timeline; a leg created before the timeline
        # has a start is seeded when its first frame is forwarded
        seeded_stream: RecognizeStream | None = None
        forward_input_task: asyncio.Task[None] | None = None

        def _seed(stream: RecognizeStream) -> None:
            nonlocal seeded_stream
            if (origin := self._input_ch.input_started_at) is not None:
                stream.start_time_offset = time.time() - origin
                seeded_stream = stream

        async def _forward_input_task() -> None:
            async for data in self._input_ch:
                for stream in list(self._recovering_streams):
                    try:
                        if isinstance(data, rtc.AudioFrame):
                            stream.push_frame(data)
                        elif isinstance(data, self._FlushSentinel):
                            stream.flush()
                    except Exception:
                        pass

                if main_stream is not None:
                    try:
                        if isinstance(data, rtc.AudioFrame):
                            if main_stream is not seeded_stream:
                                _seed(main_stream)
                            main_stream.push_frame(data)
                        elif isinstance(data, self._FlushSentinel):
                            main_stream.flush()
                    except Exception:
                        logger.exception(
                            "error happened in forwarding input", extra={"streamed": True}
                        )

            if main_stream is not None:
                with contextlib.suppress(RuntimeError):
                    main_stream.end_input()

        for i, stt in enumerate(self._fallback_adapter._stt_instances):
            stt_status = self._fallback_adapter._status[i]
            if stt_status.available or all_failed:
                try:
                    main_stream = stt.stream(
                        language=self._language,
                        conn_options=dataclasses.replace(
                            self._conn_options,
                            max_retry=self._fallback_adapter._max_retry_per_stt,
                            timeout=self._fallback_adapter._attempt_timeout,
                            retry_interval=self._fallback_adapter._retry_interval,
                        ),
                    )
                    self._main_stream = main_stream
                    main_stream._on_provider_progress = self._mark_provider_progress
                    _seed(main_stream)

                    if forward_input_task is None or forward_input_task.done():
                        forward_input_task = asyncio.create_task(_forward_input_task())

                    try:
                        should_set_active = True
                        async with main_stream:
                            async for ev in main_stream:
                                if should_set_active:
                                    should_set_active = False
                                    self._fallback_adapter._active_instance = stt
                                self._event_ch.send_nowait(ev)

                    except asyncio.TimeoutError:
                        logger.warning(
                            "STT timed out; switching to the next model",
                            extra={"streamed": True, "stt": stt.label},
                        )
                        raise
                    except APIError as e:
                        logger.warning(
                            "STT failed; switching to next model",
                            extra={"streamed": True, "stt": stt.label},
                            exc_info=e,
                        )
                        raise
                    except Exception:
                        logger.exception(
                            "STT failed; switching to the next model",
                            extra={"streamed": True, "stt": stt.label},
                        )
                        raise

                    return
                except Exception:
                    if stt_status.available:
                        stt_status.available = False
                        self._stt.emit(
                            "stt_availability_changed",
                            AvailabilityChangedEvent(stt=stt, available=False),
                        )

            self._try_recovery(stt)

        if forward_input_task is not None:
            await aio.cancel_and_wait(forward_input_task)

        await asyncio.gather(*[stream.aclose() for stream in self._recovering_streams])

        raise APIConnectionError(
            f"all STTs failed ({[stt.label for stt in self._fallback_adapter._stt_instances]}) after {time.time() - start_time} seconds"  # noqa: E501
        )

    def _try_recovery(self, stt: STT) -> None:
        idx = self._fallback_adapter._stt_instances.index(stt)
        stt_status = self._fallback_adapter._status[idx]
        if stt_status.recovering_stream_task is None or stt_status.recovering_stream_task.done():
            if not self._fallback_adapter._recovery.ready(idx):
                return
            stream = stt.stream(
                language=self._language,
                conn_options=dataclasses.replace(
                    self._conn_options,
                    max_retry=0,
                    timeout=self._fallback_adapter._attempt_timeout,
                ),
            )
            self._recovering_streams.append(stream)

            async def _recover_stt_task() -> None:
                try:
                    nb_transcript = 0
                    async with stream:
                        async for ev in stream:
                            if ev.type == SpeechEventType.FINAL_TRANSCRIPT:
                                if not ev.alternatives or not ev.alternatives[0].text:
                                    continue

                                nb_transcript += 1
                                break

                    if nb_transcript == 0:
                        self._fallback_adapter._recovery.record_failure(idx)
                        return

                    self._fallback_adapter._recovery.record_success(idx)
                    stt_status.available = True
                    logger.info("STT recovered", extra={"stt": stt.label})
                    self._fallback_adapter.emit(
                        "stt_availability_changed",
                        AvailabilityChangedEvent(stt=stt, available=True),
                    )

                except asyncio.TimeoutError:
                    self._fallback_adapter._recovery.record_failure(idx)
                    logger.warning(
                        "STT recovery timed out", extra={"streamed": True, "stt": stream._stt.label}
                    )
                except APIError as e:
                    self._fallback_adapter._recovery.record_failure(
                        idx, retry_after=retry_after_from_exception(e)
                    )
                    logger.warning(
                        "STT recovery failed",
                        extra={"streamed": True, "stt": stream._stt.label},
                        exc_info=e,
                    )
                except Exception as e:
                    self._fallback_adapter._recovery.record_failure(
                        idx, retry_after=retry_after_from_exception(e)
                    )
                    logger.exception(
                        "STT recovery failed", extra={"streamed": True, "stt": stream._stt.label}
                    )
                    raise

            stt_status.recovering_stream_task = task = asyncio.create_task(_recover_stt_task())
            task.add_done_callback(lambda _: self._recovering_streams.remove(stream))

    async def _metrics_monitor_task(self, event_aiter: AsyncIterable[SpeechEvent]) -> None:
        async for _ in event_aiter:
            pass
