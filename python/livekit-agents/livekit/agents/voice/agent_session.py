"""``VoiceSession``: the developer's handle on a session the Rust core runs.

The core (``_core.VoiceSession``) owns the whole session: turn detection, scheduling, generation,
tools' ordering, interruptions, the room's io. This class turns the constructor's arguments into
the core's, forwards each call as one command, mirrors the core's events into the public event
classes and answers the core's hook calls by running the ``Agent``'s methods.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import weakref
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any, Generic, Literal, cast, overload

from typing_extensions import Unpack

from livekit import rtc

from .. import _core, llm, stt, tts
from .._generated import (
    facades_voice_agent_session as _facades,
    public_voice_agent_session as _public,
)
from .._generated.delegation import DelegationOptions
from .._generated.public_voice_agent_session import *  # noqa: F403
from .._generated.public_voice_amd import AMDLifecycle
from .._generated.session_options import SessionKwargs
from .._generated.session_wire import (
    FloorChangedWire,
    HostWire,
    SessionErrorWire,
)
from .._generated.vad import VAD
from .._generated.voice_session import UpdateAgentArgs
from ..llm import (
    ChatContext,
    ChatItem,
    Tool,
    ToolChoice,
    Toolset,
)
from ..log import logger
from ..stt import STT
from ..tts import TTS
from ..types import (
    NOT_GIVEN,
    NotGivenOr,
)
from ..utils import aio, is_given
from . import Agent, Output_T, io
from ._session_bindings import (
    LLMNode as LLMNode,
    SessionAdapter,
    STTNode as STTNode,
    TranscriptionNode as TranscriptionNode,
    TTSNode as TTSNode,
    UserTurnCompletedHook as UserTurnCompletedHook,
    UserTurnExceededHook as UserTurnExceededHook,
    _CallbackT,
    _stt_model,
    _tts_model,
    initialize,
)
from ._session_callbacks import (
    DefaultPipeline as DefaultPipeline,
    _AgentHooks as _AgentHooks,
    _DynamicInstructions as _DynamicInstructions,
    _live_binding as _live_binding,
    _origin as _origin,
    _SessionNodes as _SessionNodes,
)
from .events import (
    AgentEvent,
    AgentState,
    Context_T,
    EventTypes,
    UserState,
)
from .room_io import (
    AudioInputOptions,
    RoomBinding,
    RoomOptions,
    TextInputCallback,
)
from .run_result import RunResult

if TYPE_CHECKING:
    from .._core import VoiceSession as _NativeSession, _core_SessionState as _SessionState
    from .._generated.agent_run import RunFinished
    from ..beta.guardrail import DecisionGuardrail
    from ..storage import Thread
    from ..storage.context import ContextStore, _SessionBinding
    from ..storage.session_state import BoundContext
    from ._session_bindings import SessionHost
    from .amd import AMD
    from .io import TurnHandlingOptions

# The session and the state of the event its callbacks are handling.
_delivered: contextvars.ContextVar[tuple[VoiceSession[Any], _SessionState]] = (
    contextvars.ContextVar("lk_session_delivered")
)


class VoiceSession(_facades.VoiceSession, rtc.EventEmitter[EventTypes], Generic[Context_T]):
    _context: Context_T
    _delegation: DelegationOptions | None
    _thread: Thread | None
    _execution_id: str
    _conn_options: SessionConnectOptions
    _session_options: _core.SessionOptions
    _native: _core._core_SessionOwner
    # the native owner holds these weakly: they reach the session, which owns it
    _host: SessionHost | None
    _hooks: _AgentHooks | None
    _stt_context: STTContextOptions | None
    _llm: llm.LLM | llm.RealtimeModel | None
    _tools: list[Tool | Toolset]
    _default_vad: VAD | None
    _turn_detector: Any
    _video_sampler: VoiceActivityVideoSampler | None
    _input: io.AgentInput
    _output: io.AgentOutput
    _store: ContextStore | None
    _bound_context: BoundContext[Context_T] | None
    _session_binding: _SessionBinding | None
    _room: rtc.Room | None
    _guardrail: DecisionGuardrail | None
    _floor_speech_id: str | None
    _rt_turn_detection_enabled: bool
    _duplex_session: weakref.ref[llm.DuplexSession] | None
    # what only the core's events settle: failed if they end first
    _event_settled: set[asyncio.Future[Any]]
    _event_snapshots: deque[dict[str, Any]]
    _root_span_context: Any
    _text_input_cb: TextInputCallback | None
    _steps: dict[str, Callable[..., Any]]
    _audio_input_options: AudioInputOptions | None
    _tasks: aio.TaskSet
    # the running AMD, and its DTMF tool: kept after detach, so a reply AMD allowed still runs it
    _amd: AMD | None = None
    _amd_tools: list[Tool] = []  # noqa: RUF012 - replaced, never mutated
    # each AMD run's delivery, until its completion and the close of the models it created
    _amd_runs: set[asyncio.Task[None]]

    def __init__(
        self,
        *,
        stt: NotGivenOr[stt.STT | str] = NOT_GIVEN,
        vad: NotGivenOr[VAD | None] = NOT_GIVEN,
        llm: NotGivenOr[llm.LLM | llm.RealtimeModel | llm.DuplexModel | str] = NOT_GIVEN,
        tts: NotGivenOr[tts.TTS | str] = NOT_GIVEN,
        tools: NotGivenOr[list[Tool | Toolset]] = NOT_GIVEN,
        context: Context_T | BoundContext[Context_T] | None = None,
        thread: Thread | None = None,
        delegation: DelegationOptions | None = None,
        video_sampler: NotGivenOr[VoiceActivityVideoSampler | None] = NOT_GIVEN,
        conn_options: NotGivenOr[SessionConnectOptions] = NOT_GIVEN,
        stt_context_options: NotGivenOr[STTContextOptions | None] = NOT_GIVEN,
        **options: Unpack[SessionKwargs],
    ) -> None:
        """A voice session over the Rust core.

        Args:
            stt, vad, llm, tts: The providers, or a LiveKit Inference model string. ``vad``
                defaults to ``inference.VAD(model="silero")``; ``vad=None`` opts out.
            tools: Tools shared by every agent of the session. A name an agent's own tool
                also has is refused with ``ValueError`` when that agent runs.
            context: Application context read by tools through ``RunContext``. Pass a store
                binding to restore and checkpoint the conversation; plain context keeps session
                state in memory. Ordinary application fields still require explicit saves.
            thread: Optional thread association. A store binding supplies its own thread;
                an explicit thread must match that binding. Association alone does not activate
                session persistence. Failure to load bound state fails ``start()`` with its
                ``StorageError``.
            delegation: Conversation-wide delegation policy. Configure a separate routing
                model to recognize responses to remote questions before forwarding them.
            video_sampler: How often camera frames reach the model; ``None`` sends every frame.
            conn_options: Each leg's connection policy.
            stt_context_options: The keyterms and context the STT is biased toward.
            options: The session options the core resolves: ``turn_handling``,
                ``max_tool_steps``, ``min_consecutive_speech_delay``, ``expressive``,
                ``aec_warmup_duration``, ``user_away_timeout``, ``transcription_timeout``,
                ``session_close_transcript_timeout``.
        """
        super().__init__()
        self._delegation = delegation
        self._adapter = SessionAdapter(self)
        initialize(
            self,
            stt=stt,
            vad=vad,
            llm=llm,
            tts=tts,
            tools=tools,
            context=context,
            thread=thread,
            video_sampler=video_sampler,
            conn_options=conn_options,
            stt_context_options=stt_context_options,
            options=options,
        )

    # --- state ---------------------------------------------------------------------------

    @property
    def store(self) -> ContextStore:
        """The call's store for explicit ``load_context`` and ``save_context``: its thread's
        partition, or the session's memory without a thread."""
        if self._store is None:
            raise RuntimeError("VoiceSession isn't running")
        return self._store

    @property
    def context(self) -> Context_T:
        """Application data and services supplied for this session."""
        return self._context

    @property
    def thread(self) -> Thread | None:
        """The call's thread: the supplied one; ``None`` for a call in memory."""
        return self._thread

    @property
    def llm(self) -> llm.LLM | llm.RealtimeModel | None:
        return self._llm

    @property
    def tools(self) -> list[Tool | Toolset]:
        return list(self._tools)

    @property
    def conn_options(self) -> SessionConnectOptions:
        return self._conn_options

    @property
    def amd(self) -> AMD | None:
        """The running ``AMD``, or ``None``. ``None`` from its completing prediction on: the session
        takes direct speech and handoffs again before AMD's models close."""
        amd = self._amd
        return None if amd is None or amd.lifecycle is AMDLifecycle.FINISHED else amd

    @property
    def input(self) -> io.AgentInput:
        return self._input

    @property
    def output(self) -> io.AgentOutput:
        return self._output

    @property
    def history(self) -> ChatContext:
        """The call's conversation: a new ``ChatContext`` over the session's own item objects,
        which every event and run naming an item hand back too. Inside an event callback, and
        the tasks it starts, it is the history as of that event, without the items added after
        it; anywhere else it is the latest the session's events delivered. Before ``start()``
        it is empty. Editing the returned context does not change the session."""
        return ChatContext(cast(list[ChatItem], self._state.history))

    @property
    def _state(self) -> _SessionState:
        """The session as the event being handled left it, else as the last delivered one."""
        delivered = _delivered.get(None)
        if delivered is not None and delivered[0] is self:
            return delivered[1]
        return self._native.state

    @property
    def guardrail(self) -> DecisionGuardrail | None:
        """The decision guardrail attached to this session, if any."""
        return self._guardrail

    @property
    def agent_state(self) -> AgentState:
        """``"initializing"`` until the agent's first state change; read as ``history`` is, as
        of the event being handled inside a callback and the latest delivered elsewhere."""
        return self._state.agent_state

    @property
    def user_state(self) -> UserState:
        """``"listening"`` until the person's first state change; read as ``history`` is."""
        return self._state.user_state

    @property
    def _options(self) -> _core.SessionOptions:
        return self._session_options

    @property
    def _core(self) -> _NativeSession:
        return cast("_NativeSession", self._native.session)

    @property
    def _running(self) -> _NativeSession:
        if self._core is None:
            raise RuntimeError("VoiceSession isn't running")
        return self._core

    # --- the pipeline ----------------------------------------------------------------------

    @property
    def default(self) -> DefaultPipeline:
        """The built-in steps, for a registered callback to wrap."""
        return DefaultPipeline(self)

    def llm_node(self, f: LLMNode[Context_T]) -> LLMNode[Context_T]:
        """Register the model request of every reply."""
        self._adapter._register("llm_node", f)
        return f

    def stt_node(self, f: STTNode[Context_T]) -> STTNode[Context_T]:
        """Register the recognition of the person's audio."""
        self._adapter._register("stt_node", f)
        return f

    def tts_node(self, f: TTSNode[Context_T]) -> TTSNode[Context_T]:
        """Register the synthesis of each spoken segment."""
        self._adapter._register("tts_node", f)
        return f

    def transcription_node(self, f: TranscriptionNode[Context_T]) -> TranscriptionNode[Context_T]:
        """Register the transcript of each spoken segment, before the transcription output."""
        self._adapter._register("transcription_node", f)
        return f

    def on_user_turn_completed(
        self, f: UserTurnCompletedHook[Context_T]
    ) -> UserTurnCompletedHook[Context_T]:
        """Register the hook run when the person's turn ends, before the reply; it edits the turn
        in place, or raises ``StopResponse`` to skip the reply."""
        self._adapter._register("on_user_turn_completed", f)
        return f

    def on_user_turn_exceeded(
        self, f: UserTurnExceededHook[Context_T]
    ) -> UserTurnExceededHook[Context_T]:
        """Register the hook run when the person spoke past the turn limit without a reply,
        in place of the default short reply."""
        self._adapter._register("on_user_turn_exceeded", f)
        return f

    # --- lifecycle -----------------------------------------------------------------------

    async def start(
        self,
        agent: Agent,
        *,
        room: NotGivenOr[rtc.Room | None] = NOT_GIVEN,
        io: RoomBinding | None = None,
        room_options: NotGivenOr[RoomOptions] = NOT_GIVEN,
        chat_ctx: ChatContext | None = None,
    ) -> None:
        """Start the session on ``room`` (the job's room by default, an offline room without
        one) with ``agent`` driving.

        Raises:
            StorageError: The call's thread did not load (``ThreadNotFound``,
                ``StorageUnavailable``, ...); the session is closed.
        """
        from opentelemetry import context as otel_context

        from .._generated.session_owner import SessionJobInfo
        from ..job import get_job_context
        from ..telemetry import _activate, _context
        from ._session_bindings import SessionHost

        if io is not None and is_given(room):
            raise ValueError("pass either room= or io=, not both")

        # a start joining one already under way runs on that start's host
        if self._host is None:
            self._host = SessionHost(self, agent, room, room_options, chat_ctx, io)
        host = self._host
        ctx = get_job_context(required=False)
        job = (
            SessionJobInfo(
                id=ctx.job.id,
                dispatch_id=ctx.job.dispatch_id or None,
                worker_id=ctx.worker_id or None,
                agent_id=ctx.job.state.agent_id or None,
            )
            if ctx is not None
            else None
        )
        await self._native.start(host.storage, host, job=job)
        if self.thread is None and ctx is not None and not ctx.is_fake_job():
            from ..a2a import _RemoteTool

            # a delegate without a token of its own shares the call's thread
            delegates = [
                tool.id
                for tool in [*agent.tools, *self.tools]
                if isinstance(tool, _RemoteTool) and tool._agent._token is None
            ]
            if delegates:
                logger.warning(
                    "this call has no thread, so its delegates will refuse it; dispatch the "
                    "call with thread_id to delegate",
                    extra={"delegates": delegates},
                )
        # the session's span is the caller's current span from here: the entrypoint's own spans
        # and the job's RPC handlers nest under it. It stays attached for the rest of the
        # entrypoint, which outlives the session's start; the job's context ends with the job.
        if (span := self._native.span) is not None:
            self._root_span_context = _context(span)
            otel_context.attach(self._root_span_context)
        _activate(None, host.storage.thread_id, self._native.channel)

    async def __aenter__(self) -> VoiceSession[Context_T]:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # --- commands ------------------------------------------------------------------------

    def _run(self, *, user_input: str) -> Awaitable[RunResult[Any]]:
        """Reply to typed ``user_input`` now; awaited, the run settles as a text run does (the
        remote session's text input and the voice conformance tests)."""
        settled: asyncio.Future[RunFinished] = asyncio.get_running_loop().create_future()
        self._settled_by_events(settled)
        self._running.run(user_input=user_input, origin=_origin(), host=settled)

        async def result() -> RunResult[Any]:
            return (await asyncio.shield(settled)).result

        return result()

    def say(
        self,
        text: str | AsyncIterable[str],
        *,
        audio: NotGivenOr[AsyncIterable[rtc.AudioFrame]] = NOT_GIVEN,
        allow_interruptions: NotGivenOr[bool] = NOT_GIVEN,
        add_to_chat_ctx: bool = True,
    ) -> io.SpeechHandle:
        """Speak ``text`` without the LLM; see ``_facades.VoiceSession.say``. Raises
        ``RuntimeError`` while AMD runs: its opening options are the way to speak first."""
        if self.amd is not None:
            # AMD would hold the speech and play it after detection
            raise RuntimeError("say() is not supported while AMD is running")
        return super().say(
            text,
            audio=audio,
            allow_interruptions=allow_interruptions,
            add_to_chat_ctx=add_to_chat_ctx,
        )

    def generate_reply(
        self,
        *,
        user_input: NotGivenOr[str] = NOT_GIVEN,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[Sequence[str]] = NOT_GIVEN,
        allow_interruptions: NotGivenOr[bool] = NOT_GIVEN,
        chat_ctx: NotGivenOr[ChatContext] = NOT_GIVEN,
    ) -> io.SpeechHandle:
        """Reply now; see ``_facades.VoiceSession.generate_reply``. Raises ``RuntimeError`` while
        AMD runs: AMD decides each reply."""
        if self.amd is not None:
            # AMD would hold the reply and play it after detection
            raise RuntimeError("generate_reply() is not supported while AMD is running")
        return super().generate_reply(
            user_input=user_input,
            instructions=instructions,
            tool_choice=tool_choice,
            tools=tools,
            allow_interruptions=allow_interruptions,
            chat_ctx=chat_ctx,
        )

    def update_agent(self, agent: Agent, *, chat_ctx: ChatContext | None = None) -> None:
        """Hand the conversation to ``agent``; the session and its history stay. ``chat_ctx`` is
        the context ``agent`` works on instead of the conversation carried forward; before
        ``start()``, the history the session starts on unless ``start()`` names its own. Raises
        ``RuntimeError`` while AMD runs."""
        if self.amd is not None:
            raise RuntimeError("agent handoffs are not supported while AMD is running")
        frame = self._frame(agent) if self._core is not None else None
        items = chat_ctx.items if chat_ctx is not None else None
        self._native.update_agent(agent, frame, chat_ctx=items)

    def _agent_chat_ctx(self) -> ChatContext:
        """The driving agent's own context, as the core keeps it."""
        return ChatContext(list(self._running.agent_chat_ctx()))

    @contextlib.asynccontextmanager
    async def override_options(
        self,
        *,
        stt: NotGivenOr[STT | str | None] = NOT_GIVEN,
        tts: NotGivenOr[TTS | str | None] = NOT_GIVEN,
        vad: NotGivenOr[VAD | None] = NOT_GIVEN,
        turn_handling: NotGivenOr[TurnHandlingOptions] = NOT_GIVEN,
        min_consecutive_speech_delay: NotGivenOr[float] = NOT_GIVEN,
    ) -> AsyncIterator[None]:
        """Layer settings over the session's for the block: each takes its value from the
        topmost layer that sets it, else from the base, and the layer is released when the
        block ends, however it ends. Refused as ``update_options`` refuses."""
        layer = self._native.override_options(
            stt=_stt_model(stt),
            tts=_tts_model(tts),
            vad=vad,
            turn_handling=turn_handling,
            min_consecutive_speech_delay=min_consecutive_speech_delay,
        )
        failure: BaseException | None = None
        try:
            yield
        except BaseException as error:
            failure = error
            raise
        finally:
            try:
                self._native.release_override(layer)
            except _core.SessionClosing as refused:
                # a closed session has nothing left to restore; the block's own error is the one
                # to raise
                if failure is not None:
                    failure.add_note(f"restoring the overridden providers: {refused}")

    # --- frames --------------------------------------------------------------------------

    def _frame(self, agent: Agent, *, task: bool = False) -> UpdateAgentArgs:
        return self._adapter._frame(agent, task=task)

    # --- the core's events ---------------------------------------------------------------

    def _core_event(self, wire: HostWire, state: _SessionState) -> None:
        from ._session_callbacks import dispatch

        # the event's callbacks, and the tasks they start, read the session as of the event
        token = _delivered.set((self, state))
        try:
            if isinstance(wire, FloorChangedWire):
                self._floor_speech_id = wire.speech_id
            dispatch(self, wire)
        finally:
            _delivered.reset(token)

    def _core_events_ended(self) -> None:
        """The core's events ended, however the session did: whatever only they would settle
        settles now, so nothing awaits a session that is gone."""
        ended = RuntimeError("the voice session ended")
        for future in list(self._event_settled):
            if not future.done():
                future.set_exception(ended)

    def _settled_by_events(self, future: asyncio.Future[Any]) -> None:
        """Fails ``future`` when the core's events end before one settles it."""
        self._event_settled.add(future)
        future.add_done_callback(self._event_settled.discard)

    def _core_history_items(self, items: list[ChatItem]) -> list[ChatItem]:
        """The objects the history holds for ``items``: these, as the binding made them."""
        return items

    def _core_error_message(self, wire: SessionErrorWire) -> str:
        from ._session_callbacks import _core_error_message

        return _core_error_message(self, wire)

    @overload
    def on(self, event: EventTypes, callback: _CallbackT) -> _CallbackT: ...

    @overload
    def on(
        self, event: EventTypes, callback: None = None
    ) -> Callable[[_CallbackT], _CallbackT]: ...

    @overload
    def on(
        self, event: EventTypes, callback: Callable[..., object] | None = None
    ) -> Callable[..., object]: ...

    def on(
        self,
        event: EventTypes | Literal["metrics_collected"],
        callback: Callable[..., object] | None = None,
    ) -> Callable[..., object]:
        if event == "metrics_collected":
            raise ValueError(
                "VoiceSession has no 'metrics_collected' event in 2.0: use "
                "session.usage for usage, ChatMessage.metrics for per-turn latency, "
                "or a provider's own 'metrics_collected' (llm, stt, tts, vad)"
            )
        return super().on(event, callback)

    def _report_event_snapshots(self) -> list[dict[str, Any]]:
        from ._session_callbacks import report_snapshots

        return report_snapshots(self)

    @property
    def _recorded_events(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(event) for event in self._report_event_snapshots()]

    def emit(self, event: EventTypes, *args: AgentEvent) -> None:
        from ._session_callbacks import record_snapshot

        for arg in args:
            record_snapshot(self, arg)
        super().emit(event, *args)


class VoiceTask(Generic[Output_T, Context_T]):
    """One bounded live interaction run by ``agent`` on the active ``VoiceSession``.

    Like ``TextSession``, a ``VoiceTask`` is not an ``Agent``: it runs one. Await ``run()``
    inside a tool of the agent holding the call: ``agent`` takes the floor (its ``on_enter``,
    or a first reply without one) and ``run()`` returns once one of its tools returns
    ``Completed(value)``, validated against its ``output_type``, or raises ``VoiceTaskFailed``
    once one returns ``Failed(reason)``. The waiting agent then gets the floor back without its
    ``on_exit`` or ``on_enter``. Cancelling the await, or closing the session, ends the task.
    """

    def __init__(self, *, agent: Agent[Context_T, Output_T]) -> None:
        self._agent = agent

    @property
    def agent(self) -> Agent[Context_T, Output_T]:
        return self._agent

    async def run(self) -> Output_T:
        binding = _live_binding("VoiceTask.run()")
        session, agent = binding.session, self._agent
        reply = session._running.run_voice_task(
            session._frame(agent, task=True),
            origin=binding.origin,
            opens_with_reply=not agent._has_on_enter(),
        )
        output = cast(Output_T, await reply)
        return output


__all__ = [
    "VoiceSession",
]
__all__ += _public.__all__
