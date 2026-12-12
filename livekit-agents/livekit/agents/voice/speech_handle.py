from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from opentelemetry import context as otel_context, trace

from .. import llm, utils
from ..log import logger
from ..telemetry import trace_types

INTERRUPTION_TIMEOUT = 5.0  # seconds


@dataclass
class InputDetails:
    modality: Literal["text", "audio"]


DEFAULT_INPUT_DETAILS = InputDetails(modality="audio")


InterruptionSource = Literal["audio_activity", "user_turn", "programmatic"]
"""Why a speech was interrupted, for the ``agent_turn`` trace: the user started talking over
it (``audio_activity``), a committed user turn preempted it (``user_turn``), or code did
(``programmatic``: ``session.interrupt()``, a tool, teardown)."""


class SpeechHandle:
    SPEECH_PRIORITY_LOW = 0
    """Priority for messages that should be played after all other messages in the queue"""
    SPEECH_PRIORITY_NORMAL = 5
    """Every speech generates by the VoiceAgent defaults to this priority."""
    SPEECH_PRIORITY_HIGH = 10
    """Priority for important messages that should be played before others."""

    def __init__(
        self, *, speech_id: str, allow_interruptions: bool, input_details: InputDetails
    ) -> None:
        self._id = speech_id
        self._allow_interruptions = allow_interruptions
        self._interruption_holds = 0
        self._interruption_holds_restore = allow_interruptions
        self._input_details = input_details

        self._interrupt_fut = asyncio.Future[None]()
        self._done_fut = asyncio.Future[None]()
        self._scheduled_fut = asyncio.Future[None]()
        self._authorize_event = asyncio.Event()
        # set for a speech that AMD starts itself, which plays while AMD holds other replies
        self._bypass_authorization_pause = False

        self._generations: list[asyncio.Future[None]] = []

        # internal tasks used by this generation
        self._tasks: list[asyncio.Task] = []
        self._chat_items: list[llm.ChatItem] = []
        self._num_steps = 1
        # one agent_turn span for the whole speech, however many generations (LLM steps) it
        # takes; opened by the first reply task, ended with the speech in _mark_done
        self._agent_turn_span: trace.Span | None = None
        self._agent_turn_context: otel_context.Context | None = None
        self._agent_turn_started_at: float | None = None
        self._agent_turn_agent_name: str | None = None
        self._scheduled_at: float | None = None
        self._authorized_at: float | None = None
        self._interrupt_source: InterruptionSource | None = None  # first interrupt's cause
        self._played_texts: list[str] = []
        self._playback_position = 0.0

        self._interrupt_timeout_handle: asyncio.TimerHandle | None = None

        self._item_added_callbacks: set[Callable[[llm.ChatItem], None]] = set()
        self._done_callbacks: set[Callable[[SpeechHandle], None]] = set()

        def _on_done(_: asyncio.Future[None]) -> None:
            for cb in list(self._done_callbacks):
                try:
                    cb(self)
                except Exception as e:
                    logger.warning(
                        "speech done callback failed",
                        exc_info=e,
                        extra={"callback_name": getattr(cb, "__name__", type(cb).__name__)},
                    )

        self._done_fut.add_done_callback(_on_done)
        self._maybe_run_final_output: Any = None  # kept private
        self._error: BaseException | None = None

    @staticmethod
    def create(
        allow_interruptions: bool = True,
        input_details: InputDetails = DEFAULT_INPUT_DETAILS,
    ) -> SpeechHandle:
        return SpeechHandle(
            speech_id=utils.shortuuid("speech_"),
            allow_interruptions=allow_interruptions,
            input_details=input_details,
        )

    @property
    def num_steps(self) -> int:
        return self._num_steps

    @property
    def id(self) -> str:
        return self._id

    @property
    def input_details(self) -> InputDetails:
        return self._input_details

    @property
    def _generation_id(self) -> str:
        return f"{self._id}_{self._num_steps}"

    @property
    def _parent_generation_id(self) -> str | None:
        if self._num_steps <= 1:
            return None
        return f"{self._id}_{self._num_steps - 1}"

    @property
    def scheduled(self) -> bool:
        return self._scheduled_fut.done()

    @property
    def interrupted(self) -> bool:
        return self._interrupt_fut.done()

    @property
    def allow_interruptions(self) -> bool:
        return self._allow_interruptions

    @allow_interruptions.setter
    def allow_interruptions(self, value: bool) -> None:
        """Allow or disallow interruptions on this SpeechHandle.

        When set to False, the SpeechHandle will no longer accept any incoming
        interruption requests until re-enabled. If the handle is already
        interrupted, clearing interruptions is not allowed.

        Args:
            value (bool): True to allow interruptions, False to disallow.

        Raises:
            RuntimeError: If attempting to disable interruptions when already interrupted.
        """
        if self.interrupted and not value:
            raise RuntimeError(
                "Cannot set allow_interruptions to False, the SpeechHandle is already interrupted"
            )

        self._allow_interruptions = value

    def _hold_interruptions(self) -> None:
        """Disallow interruptions until every hold taken here is released.

        Counted rather than set, because the holders of one speech are not serialised
        against each other: the inline tasks awaited from a turn's parallel tool calls run
        one at a time, and a hold released between them would let the user turns of one
        task's sub-conversation interrupt the speech the rest are still anchored to. An
        interrupted handle can no longer disallow interruptions, so those tasks could then
        never run. The first holder owns the value the last one restores.
        """
        if self._interruption_holds == 0:
            self._interruption_holds_restore = self._allow_interruptions
            self.allow_interruptions = False

        self._interruption_holds += 1

    def _release_interruptions(self) -> None:
        self._interruption_holds -= 1
        if self._interruption_holds == 0:
            # a forced interrupt lands regardless of the hold, and leaves nothing to restore
            with contextlib.suppress(RuntimeError):
                self.allow_interruptions = self._interruption_holds_restore

    @property
    def chat_items(self) -> list[llm.ChatItem]:
        return self._chat_items

    @property
    def played_text(self) -> str:
        """The text of this speech that reached the user, including speech that isn't added
        to the chat context (``say(..., add_to_chat_ctx=False)``).

        If the speech was interrupted, this is the transcript synchronized with the audio up
        to the interruption when transcription sync is enabled, otherwise the text forwarded
        so far. The text of each step of a multi-step reply is joined with a space.
        It is final once the speech is done.
        """
        return " ".join(self._played_texts)

    @property
    def playback_position(self) -> float:
        """How many seconds of this speech's audio played out, summed over its steps.

        ``0.0`` if none of it played or the session has no audio output. With
        ``interrupted``, it tells how far the user got before cutting in.
        It is final once the speech is done.
        """
        return self._playback_position

    def done(self) -> bool:
        return self._done_fut.done()

    def exception(self) -> BaseException | None:
        """Return the error that caused this speech to fail, if any.

        Awaiting a SpeechHandle never raises; call this method after the handle
        is done to check whether the generation failed (e.g. ``llm.RealtimeError``
        when a realtime reply timed out).

        Raises:
            asyncio.InvalidStateError: If the speech is not done yet.

        Returns:
            BaseException | None: The error the generation failed with, or None.
        """
        if not self._done_fut.done():
            raise asyncio.InvalidStateError("SpeechHandle is not done yet")

        return self._error

    def interrupt(
        self, *, force: bool = False, source: InterruptionSource = "programmatic"
    ) -> SpeechHandle:
        """Interrupt the current speech generation.

        Args:
            force: Interrupt even if this speech disallows interruptions.
            source: Why, for the ``agent_turn`` trace (see ``InterruptionSource``). The first
                interruption's cause is the one recorded.

        Raises:
            RuntimeError: If this speech handle is still running and does not allow
                interruptions.

        Returns:
            SpeechHandle: The same speech handle that was interrupted.
        """
        if self.interrupted or self.done():
            # already cancelled or finished: nothing to interrupt, and protection is moot
            return self

        if not force and not self._allow_interruptions:
            raise RuntimeError("This generation handle does not allow interruptions")

        self._interrupt_source = source  # first interrupt only: later calls return above
        self._cancel()
        return self

    async def wait_for_playout(self) -> None:
        """Waits for the entire assistant turn to complete playback.

        This method waits until the assistant has fully finished speaking,
        including any finalization steps beyond initial response generation.
        This is appropriate to call when you want to ensure the speech output
        has entirely played out, including any tool calls and response follow-ups."""

        # raise an error to avoid developer mistakes
        from .agent import _get_activity_task_info

        if task := asyncio.current_task():
            info = _get_activity_task_info(task)
            if (
                info
                and info.function_call
                and info.speech_handle == self
                and not info.function_call.extra.get("__livekit_agents_tool_non_blocking", False)
            ):
                raise RuntimeError(
                    f"cannot call `SpeechHandle.wait_for_playout()` from inside the function tool `{info.function_call.name}` that owns this SpeechHandle. "
                    "This creates a circular wait: the speech handle is waiting for the function tool to complete, "
                    "while the function tool is simultaneously waiting for the speech handle.\n"
                    "To wait for the assistant’s spoken response prior to running this tool, use `RunContext.wait_for_playout()` instead."
                )

        await asyncio.shield(self._done_fut)

    def __await__(self) -> Generator[None, None, SpeechHandle]:
        async def _await_impl() -> SpeechHandle:
            await self.wait_for_playout()
            return self

        return _await_impl().__await__()

    def add_done_callback(self, callback: Callable[[SpeechHandle], None]) -> None:
        if self.done():
            asyncio.get_running_loop().call_soon(callback, self)
            return

        self._done_callbacks.add(callback)

    def remove_done_callback(self, callback: Callable[[SpeechHandle], None]) -> None:
        self._done_callbacks.discard(callback)

    async def wait_if_not_interrupted(self, aw: list[asyncio.futures.Future[Any]]) -> None:
        # wrap each future in shield so we don't cancel them when we cancel the gather future
        gather_fut = asyncio.gather(*[asyncio.shield(fut) for fut in aw], return_exceptions=True)
        fs: set[asyncio.Future[Any]] = {gather_fut, self._interrupt_fut}
        _, pending = await asyncio.wait(fs, return_when=asyncio.FIRST_COMPLETED)
        if gather_fut in pending:
            with contextlib.suppress(asyncio.CancelledError):
                gather_fut.cancel()
                await gather_fut

    def _cancel(self) -> SpeechHandle:
        if self.done():
            return self

        if not self._interrupt_fut.done():
            self._interrupt_fut.set_result(None)

            def _on_timeout() -> None:
                logger.error(
                    "speech not done in time after interruption, cancelling the speech arbitrarily",
                    extra={"speech_id": self._id, "timeout": INTERRUPTION_TIMEOUT},
                )
                for task in self._tasks:
                    task.cancel()
                self._mark_done()

            self._interrupt_timeout_handle = asyncio.get_event_loop().call_later(
                INTERRUPTION_TIMEOUT, _on_timeout
            )

        return self

    def _add_item_added_callback(self, callback: Callable[[llm.ChatItem], Any]) -> None:
        self._item_added_callbacks.add(callback)

    def _remove_item_added_callback(self, callback: Callable[[llm.ChatItem], Any]) -> None:
        """Stop notifying the callback when this speech records a chat item."""
        self._item_added_callbacks.discard(callback)

    def _played_out(self, text: str, playback_position: float) -> None:
        from ..tts._provider_format import strip_all_markup

        # the text keeps expressive markup for the chat context, the user doesn't hear it
        if text := strip_all_markup(text):
            self._played_texts.append(text)
        self._playback_position += playback_position

    def _item_added(self, items: Sequence[llm.ChatItem]) -> None:
        for item in items:
            for cb in list(self._item_added_callbacks):
                try:
                    cb(item)
                except Exception as e:
                    logger.warning(
                        "speech item added callback failed",
                        exc_info=e,
                        extra={"callback_name": getattr(cb, "__name__", type(cb).__name__)},
                    )

            self._chat_items.append(item)

    def _authorize_generation(self) -> None:
        fut = asyncio.Future[None]()
        self._generations.append(fut)
        if self._authorized_at is None:
            self._authorized_at = time.perf_counter()
        self._authorize_event.set()

    def _clear_authorization(self) -> None:
        self._authorize_event.clear()

    async def _wait_for_authorization(self) -> None:
        await self._authorize_event.wait()

    async def _wait_for_generation(self, step_idx: int = -1) -> None:
        if not self._generations:
            raise RuntimeError("cannot use wait_for_generation: no active generation is running.")

        await asyncio.shield(self._generations[step_idx])

    async def _wait_for_scheduled(self) -> None:
        await asyncio.shield(self._scheduled_fut)

    def _mark_generation_done(self) -> None:
        if not self._generations:
            raise RuntimeError("cannot use mark_generation_done: no active generation is running.")

        with contextlib.suppress(asyncio.InvalidStateError):
            self._generations[-1].set_result(None)

    def _mark_done(self, error: BaseException | None = None) -> None:
        # the error is kept out of _done_fut so awaiting the handle never raises
        # (most handles are never awaited); it is exposed via exception() instead
        if not self._done_fut.done():
            if error is not None:
                self._error = error
            self._done_fut.set_result(None)
        # a pipeline LLM failure is stored on the handle before the tasks finish
        self._end_agent_turn(error if error is not None else self._error)

        if self._generations:
            self._mark_generation_done()

        if self._interrupt_timeout_handle is not None:
            self._interrupt_timeout_handle.cancel()
            self._interrupt_timeout_handle = None

    def _take_agent_turn(self) -> tuple[trace.Span, float | None, str | None] | None:
        """Detach this speech's open ``agent_turn`` so a successor can continue it.

        Used when a preemptive generation is discarded for another speech answering the same
        user turn: the wasted generation stays visible under the one turn instead of becoming
        a turn of its own. After this the speech ends without touching the span."""
        span = self._agent_turn_span
        if span is None:
            return None
        carry = (span, self._agent_turn_started_at, self._agent_turn_agent_name)
        self._agent_turn_span = None
        self._agent_turn_context = None
        self._agent_turn_started_at = None
        self._agent_turn_agent_name = None
        return carry

    def _continue_agent_turn(
        self, carry: tuple[trace.Span, float | None, str | None], *, discarded: SpeechHandle
    ) -> None:
        """Adopt the ``agent_turn`` taken from ``discarded`` (see ``_take_agent_turn``)."""
        # adopted even when sampled out: the duration metric still needs the start time
        span, started_at, agent_name = carry
        span.add_event(
            "preemptive_generation_discarded", {trace_types.ATTR_SPEECH_ID: discarded.id}
        )
        span.set_attribute(trace_types.ATTR_SPEECH_ID, self.id)
        self._agent_turn_span = span
        self._agent_turn_context = trace.set_span_in_context(span)
        self._agent_turn_started_at = started_at
        self._agent_turn_agent_name = agent_name

    def _end_agent_turn(self, error: BaseException | None) -> None:
        """Close the speech's ``agent_turn`` span: the speech is done, whatever step it was on."""
        span, self._agent_turn_span = self._agent_turn_span, None
        if span is None:
            return
        from ..telemetry import otel_metrics, utils as trace_utils

        # the duration metric does not depend on the span being sampled in
        if self._agent_turn_started_at is not None and self._agent_turn_agent_name is not None:
            otel_metrics.record_invoke_agent_duration(
                time.perf_counter() - self._agent_turn_started_at,
                agent_name=self._agent_turn_agent_name,
            )
        if not span.is_recording():
            return
        if isinstance(error, Exception):
            trace_utils.record_exception(span, error)
        span.end()

    def _mark_scheduled(self) -> None:
        if self._scheduled_at is None:
            self._scheduled_at = time.perf_counter()
        with contextlib.suppress(asyncio.InvalidStateError):
            self._scheduled_fut.set_result(None)

    def _queue_wait(self) -> float | None:
        """Seconds between scheduling and the first generation authorization, once known."""
        if self._scheduled_at is None or self._authorized_at is None:
            return None
        return max(self._authorized_at - self._scheduled_at, 0.0)
