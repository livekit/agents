"""Decision-model checks that can block or steer the agent's replies."""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import time
import types
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from pydantic import BaseModel, ValidationError

from livekit import rtc

from .. import inference, llm
from ..llm import utils as llm_utils
from ..llm.decisions import (
    Decision,
    DecisionModel,
    DecisionResponse,
    _format_transcript,
    _validate_decisions,
)
from ..llm.tool_context import CONFIRM_DUPLICATE_PARAM
from ..log import _exception_log_fields, logger
from ..tokenize.blingfire import SentenceTokenizer
from ..types import NOT_GIVEN, FlushSentinel, NotGivenOr
from ..utils import aio
from ..utils.misc import is_given

if TYPE_CHECKING:
    from ..voice.agent_session import AgentSession
    from ..voice.events import (
        ConversationItemAddedEvent,
        UserInputTranscribedEvent,
        UserStateChangedEvent,
    )

GuardrailHook = Literal["user_turn", "agent_sentence", "agent_turn"]
GuardrailInput = Literal["turn", "history"]
GuardrailOnError = Literal["allow", "block"]

# the session reports speech after it starts, a cloud STT's start of speech up to seconds
# later: this much audio is kept from before it, to reach back to the reported start
_PREROLL_BUFFER = 2.0
# audio kept from before the reported start of speech, or before the report when the start
# time isn't known, so the first word isn't cut
_TURN_AUDIO_PREROLL = 0.5
# the longest recording a user turn sends to an audio decision model; a longer turn keeps
# its end, the audio closest to the reply
_MAX_TURN_AUDIO = 60.0


@dataclass(frozen=True)
class BlockResponse:
    """Do not let the reply, or the rest of it, be spoken.

    Args:
        say: Optional replacement spoken in place of the blocked reply.
    """

    say: str | None = None


@dataclass(frozen=True)
class SteerResponse:
    """Let the reply go ahead, changed for this turn only.

    Set any mix of the fields. With all three, the tools in ``tool_calls`` run first, then
    the LLM replies with ``instructions`` and has to call ``tool_choice``.

    A steered turn never uses a reply that was generated before the end of the turn
    (preemptive generation), so its reply starts later than an unsteered one.

    Args:
        instructions: Extra instructions for the LLM. Empty instructions add nothing.
        tool_calls: Tools to run before the LLM replies, without asking the LLM: one name,
            a list of names, or a mapping of each name to its arguments. They run
            concurrently, are recorded like the LLM's own tool calls, and count as one
            step towards ``max_tool_steps``. The LLM then replies as it does after its own
            calls: it answers a tool that returns a result, and says nothing when no tool
            returns one, such as a tool that returns ``None`` or only hands off to another
            agent. ``instructions`` don't change that, so a tool has to return something,
            such as a short confirmation, for the LLM to reply: instructions that go
            unused are logged as a warning. Not supported with a realtime model.
        tool_choice: Name of the one tool the LLM has to call in its first step. The LLM
            writes the arguments. The LLM always gets that step after ``tool_calls``,
            whatever they return, unless one of them hands off.

    A ``SteerResponse`` with nothing in it, such as ``SteerResponse("")``, is ignored with
    a warning.

    A tool the active agent doesn't have, or arguments the tool rejects, fail the check:
    the handler's ``on_error`` decides whether the reply goes ahead unsteered. The
    arguments of a tool defined with ``raw_schema`` are only checked for the parameters
    its schema requires.
    """

    instructions: str | None = None
    tool_calls: str | Sequence[str] | Mapping[str, Mapping[str, Any]] | None = None
    tool_choice: str | None = None

    def __post_init__(self) -> None:
        if self.instructions is None and not self.tool_calls and self.tool_choice is None:
            raise ValueError("SteerResponse needs instructions, tool_calls or tool_choice")

    @property
    def _llm_tool_choice(self) -> NotGivenOr[llm.ToolChoice]:
        """``tool_choice`` as the named choice an LLM request takes."""
        if self.tool_choice is None:
            return NOT_GIVEN
        return {"type": "function", "function": {"name": self.tool_choice}}

    def _tool_call_arguments(self) -> dict[str, dict[str, Any]]:
        """``tool_calls`` as one mapping of tool name to arguments, in the order given."""
        if self.tool_calls is None:
            return {}
        if isinstance(self.tool_calls, str):
            return {self.tool_calls: {}}
        if isinstance(self.tool_calls, Mapping):
            return {name: dict(arguments) for name, arguments in self.tool_calls.items()}
        return {name: {} for name in self.tool_calls}


class GuardrailDecisionEvent(BaseModel):
    type: Literal["guardrail_decision"] = "guardrail_decision"
    hook: GuardrailHook
    response: DecisionResponse
    input_text: str
    """The text the decisions were evaluated on: the user turn, the reply so far, or the
    complete reply. With ``input="history"``, the conversation was sent before it."""
    speech_id: str | None = None
    """The reply this check applies to, for ``agent_sentence`` and ``agent_turn``."""
    item_id: str | None = None
    """The chat message that was checked, for ``agent_turn``."""

    def get(self, name: str, default: Any = None) -> Any:
        """The result for ``name``, or ``default`` if that decision has no result."""
        result = self.response.results.get(name)
        return default if result is None else result.value


_Verdict = BlockResponse | SteerResponse | None
UserTurnHandler = Callable[[GuardrailDecisionEvent], _Verdict]
AgentSentenceHandler = Callable[[GuardrailDecisionEvent], BlockResponse | None]
AgentTurnHandler = Callable[[GuardrailDecisionEvent], None]

_UserTurnHandlerT = TypeVar("_UserTurnHandlerT", bound=UserTurnHandler)
_AgentSentenceHandlerT = TypeVar("_AgentSentenceHandlerT", bound=AgentSentenceHandler)
_AgentTurnHandlerT = TypeVar("_AgentTurnHandlerT", bound=AgentTurnHandler)


@dataclass
class _Check:
    hook: GuardrailHook
    handler: Callable[[GuardrailDecisionEvent], Any]
    decisions: Mapping[str, Decision]
    input: GuardrailInput
    timeout: float
    on_error: GuardrailOnError
    eager: bool = False
    enabled: bool = True

    @property
    def name(self) -> str:
        return getattr(self.handler, "__qualname__", repr(self.handler))


@dataclass
class _EagerEvaluation:
    input: str  # the text the model received, so reuse can check it is still the same
    decisions: Mapping[str, Decision]  # what it evaluated, in case they were updated since
    task: asyncio.Task[DecisionResponse]
    # with audio, the speech it heard (see DecisionGuardrail._speech_segments): the user
    # speaking again after the transcript is audio the model hasn't heard
    speech_segments: int | None = None


@dataclass
class _UserTurn:
    """What the guardrail collected for a user turn that ended (see ``_take_turn``)."""

    eager: dict[int, _EagerEvaluation]
    audio: rtc.AudioFrame | None = None  # the user's speech, for an audio decision model

    def cancel(self) -> None:
        """Cancel the eager evaluations the checks didn't reuse."""
        for eager in self.eager.values():
            eager.task.cancel()


class _TurnRecording:
    """The user's audio for the turn in progress.

    Until the user starts speaking, the last ``_PREROLL_BUFFER`` seconds are kept. At the
    start of speech, the audio from before it is cut to ``_TURN_AUDIO_PREROLL`` seconds;
    from then to the end of the turn, everything is kept, up to the last
    ``_MAX_TURN_AUDIO`` seconds.
    """

    def __init__(self) -> None:
        # each frame with the time it was received, which is when it ended
        self._frames: deque[tuple[float, rtc.AudioFrame]] = deque()
        self._duration = 0.0
        self._recording = False

    @property
    def recording(self) -> bool:
        return self._recording

    def push(self, frame: rtc.AudioFrame, *, received_at: float) -> None:
        if self._frames and (
            self._frames[0][1].sample_rate != frame.sample_rate
            or self._frames[0][1].num_channels != frame.num_channels
        ):
            # the input changed format: frames of both can't be combined into one recording
            self._clear()
        self._frames.append((received_at, frame))
        self._duration += frame.duration
        self._trim(_MAX_TURN_AUDIO if self._recording else _PREROLL_BUFFER)

    def start(self, speech_start: float | None = None) -> None:
        """Keep everything from the start of speech, ``speech_start`` when it's known."""
        if self._recording:
            return
        self._recording = True
        if speech_start is None:
            self._trim(_TURN_AUDIO_PREROLL)
            return
        while self._frames and self._frames[0][0] <= speech_start - _TURN_AUDIO_PREROLL:
            self._duration -= self._frames.popleft()[1].duration

    def stop(self) -> None:
        """Drop the speech so far: it wasn't the start of a turn."""
        self._recording = False
        self._trim(_PREROLL_BUFFER)

    def peek(self) -> rtc.AudioFrame | None:
        """The turn's audio so far, or None if the user hasn't started speaking."""
        if not self._recording or not self._frames:
            return None
        return rtc.combine_audio_frames([frame for _, frame in self._frames])

    def take(self, *, keep_recording: bool = False) -> rtc.AudioFrame | None:
        """The turn's audio, and start the next turn empty.

        ``keep_recording`` for a user still speaking: the next turn starts with the
        rest of their speech, which no new start of speech will report.
        """
        audio = self.peek()
        self._clear()
        self._recording = keep_recording
        return audio

    def _clear(self) -> None:
        self._frames.clear()
        self._duration = 0.0

    def _trim(self, limit: float) -> None:
        # a frame's worth of rounding: durations add up in floats
        while (
            len(self._frames) > 1 and self._duration - self._frames[0][1].duration >= limit - 1e-6
        ):
            self._duration -= self._frames.popleft()[1].duration


class DecisionGuardrail:
    """Runs decision-model checks on a session and lets them block or steer replies.

    A session has at most one guardrail. Register all its checks on it with the
    decorators; each check can evaluate any mix of decisions:

    - :meth:`on_user_turn` runs before the agent replies to a user turn. Its handlers can
      return :class:`BlockResponse` (no reply for this turn) or :class:`SteerResponse`
      (extra instructions for this reply, tools to run before it, or a tool the LLM has to
      call). With a decision model that takes audio, it also hears the user's speech.
    - :meth:`on_agent_sentence` runs on each sentence of the agent's reply before it is
      spoken. Its handlers can return :class:`BlockResponse` to stop the reply at that sentence.
    - :meth:`on_agent_turn` runs on each complete agent message. It can't change anything.

    Handlers are synchronous functions, so they add no latency to the reply. For async work
    before a reply, use :meth:`Agent.on_user_turn_completed`.

    Example::

        guardrail = DecisionGuardrail(session, model="openai/gpt-6-luna-decisions")

        @guardrail.on_user_turn(decisions={
            "abusive": Probability("The user is abusive or threatening."),
        })
        def before_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
            if ev.get("abusive", 0.0) > 0.8:
                return BlockResponse(say="I'm going to end the call here.")
            return None

    Args:
        session: The session to check.
        model: The decision model, or an inference model string.
        timeout: Default time a check may hold up the reply, in seconds.
    """

    def __init__(
        self,
        session: AgentSession,
        *,
        model: inference.DecisionModels | str | DecisionModel,
        timeout: float = 1.0,
    ) -> None:
        if session._guardrail is not None:
            # a second guardrail would run unnoticed next to the first: add its checks there
            raise RuntimeError(
                "this session already has a DecisionGuardrail, register the checks on it"
            )
        self._session = session
        self._owns_model = isinstance(model, str)
        self._model: DecisionModel = (
            inference.DecisionModel(model) if isinstance(model, str) else model
        )
        # only then is the user's audio recorded (see _push_audio)
        self._takes_audio = "audio" in self._model.capabilities.input_modalities
        self._timeout = timeout
        self._checks: list[_Check] = []
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

        # the user turn in progress, accumulated from final transcripts (eager checks)
        self._turn_text = ""
        self._eager: dict[int, _EagerEvaluation] = {}
        self._warned_rt_turn_detection = False
        self._warned_empty_turn = False
        self._warned_no_audio = False
        # the user's speech, sent to on_user_turn checks when the model takes audio
        self._recording = _TurnRecording()
        # counts the times the user started speaking, to tell if an eager evaluation heard
        # all of the turn's speech
        self._speech_segments = 0
        self._speech_ended_at: float | None = None

        session.on("user_input_transcribed", self._on_user_input_transcribed)
        session.on("user_state_changed", self._on_user_state_changed)
        session.on("conversation_item_added", self._on_conversation_item_added)
        session._guardrail = self

    @property
    def model(self) -> DecisionModel:
        return self._model

    def on_user_turn(
        self,
        *,
        decisions: Mapping[str, Decision],
        input: GuardrailInput = "turn",
        timeout: NotGivenOr[float] = NOT_GIVEN,
        on_error: GuardrailOnError = "allow",
        eager: bool = True,
    ) -> Callable[[_UserTurnHandlerT], _UserTurnHandlerT]:
        """Check each user turn before the agent replies.

        Spoken turns and typed ones are checked: any ``generate_reply(user_input=...)``
        or ``run(user_input=...)`` counts as a user turn, whoever wrote the text.

        When the model takes audio (``"audio"`` in ``capabilities.input_modalities``), a
        spoken turn also sends the user's speech, from shortly before the user started
        speaking to the end of the turn, at most the last 60 seconds. Without a VAD,
        speech may not be reported, so a turn sends everything since the last one. A
        typed turn has no audio: a model that takes only audio can't check it, so
        ``on_error`` applies.

        Args:
            decisions: Evaluated together in one request.
            input: ``"turn"`` sends the user's turn; ``"history"`` also sends the
                conversation before it.
            timeout: Longest the check may delay the reply. Defaults to the guardrail's.
            on_error: ``"block"`` treats a failed or timed-out check as :class:`BlockResponse`;
                ``"allow"`` lets the reply go ahead. A :class:`SteerResponse` the reply can't
                apply fails the check too.
            eager: Re-evaluate on every final transcript so the result is usually ready
                by the end of the turn.
        """

        def decorator(handler: _UserTurnHandlerT) -> _UserTurnHandlerT:
            self._add_check("user_turn", handler, decisions, input, timeout, on_error, eager=eager)
            return handler

        return decorator

    def on_agent_sentence(
        self,
        *,
        decisions: Mapping[str, Decision],
        input: GuardrailInput = "turn",
        timeout: NotGivenOr[float] = NOT_GIVEN,
        on_error: GuardrailOnError = "allow",
    ) -> Callable[[_AgentSentenceHandlerT], _AgentSentenceHandlerT]:
        """Check each sentence of the agent's reply before it is spoken.

        The input is the reply so far, ending with the sentence being checked. Write the
        decisions about its last sentence.

        Args:
            decisions: Evaluated together in one request per sentence.
            input: ``"turn"`` sends the reply so far; ``"history"`` also sends the
                conversation before it.
            timeout: Longest one sentence may wait. Defaults to the guardrail's.
            on_error: ``"block"`` treats a failed or timed-out check as :class:`BlockResponse`;
                ``"allow"`` lets the sentence through.
        """

        def decorator(handler: _AgentSentenceHandlerT) -> _AgentSentenceHandlerT:
            self._add_check("agent_sentence", handler, decisions, input, timeout, on_error)
            return handler

        return decorator

    def on_agent_turn(
        self,
        *,
        decisions: Mapping[str, Decision],
        input: GuardrailInput = "turn",
        timeout: NotGivenOr[float] = NOT_GIVEN,
    ) -> Callable[[_AgentTurnHandlerT], _AgentTurnHandlerT]:
        """Check each complete agent message, after it was spoken.

        Args:
            decisions: Evaluated together in one request per message.
            input: ``"turn"`` sends the message; ``"history"`` sends the conversation
                ending with it.
            timeout: Longest the evaluation may take. Defaults to the guardrail's.
        """

        def decorator(handler: _AgentTurnHandlerT) -> _AgentTurnHandlerT:
            self._add_check("agent_turn", handler, decisions, input, timeout, "allow")
            return handler

        return decorator

    def update_options(
        self,
        handler: Callable[..., Any],
        /,
        *,
        decisions: NotGivenOr[Mapping[str, Decision]] = NOT_GIVEN,
        input: NotGivenOr[GuardrailInput] = NOT_GIVEN,
        timeout: NotGivenOr[float] = NOT_GIVEN,
        on_error: NotGivenOr[GuardrailOnError] = NOT_GIVEN,
        enabled: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        """Change a registered check. Options left out keep their current value.

        Can be called from any handler, including the check's own, for example to stop
        asking about something already settled. A request already sent keeps its
        ``decisions`` and ``input``; the new ones apply from the next evaluation.
        ``timeout`` and ``on_error`` are read when a check starts waiting for its result,
        so they also apply to an eager request that a turn reuses.

        Args:
            handler: The function the check was registered with.
            decisions: The new decisions, evaluated together in one request.
            input: ``"turn"`` or ``"history"``, as at registration.
            timeout: The new timeout, in seconds.
            on_error: ``"allow"`` or ``"block"``. ``on_agent_turn`` checks don't use it.
            enabled: ``False`` stops running the check until it is enabled again.
        """
        if is_given(decisions):
            self._validate(decisions)
        checks = self._checks_for(handler=handler)
        if not checks:
            raise ValueError(f"no guardrail check is registered with {handler!r}")
        for check in checks:
            if is_given(decisions):
                check.decisions = dict(decisions)
            if is_given(input):
                check.input = input
            if is_given(timeout):
                check.timeout = timeout
            if is_given(on_error):
                check.on_error = on_error
            if is_given(enabled):
                check.enabled = enabled
            # an eager evaluation of the old input or decisions can't be reused
            if is_given(decisions) or is_given(input) or is_given(enabled):
                if (eager := self._eager.pop(id(check), None)) is not None:
                    eager.task.cancel()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._session.off("user_input_transcribed", self._on_user_input_transcribed)
        self._session.off("user_state_changed", self._on_user_state_changed)
        self._session.off("conversation_item_added", self._on_conversation_item_added)
        if self._session._guardrail is self:
            self._session._guardrail = None
        self._take_turn().cancel()
        # on_agent_turn checks of the last replies still report: each one ends within its
        # timeout, so the close waits for them rather than cancelling them
        if pending := list(self._tasks):
            # asyncio.wait, unlike gather, leaves them running if this close is cancelled
            await asyncio.wait(pending)
        if self._owns_model:
            await self._model.aclose()

    # region: internals

    def _add_check(
        self,
        hook: GuardrailHook,
        handler: Callable[[GuardrailDecisionEvent], Any],
        decisions: Mapping[str, Decision],
        input: GuardrailInput,
        timeout: NotGivenOr[float],
        on_error: GuardrailOnError,
        *,
        eager: bool = False,
    ) -> None:
        if inspect.iscoroutinefunction(handler):
            raise TypeError("guardrail handlers must be synchronous functions")
        if hook != "user_turn" and "text" not in self._model.capabilities.input_modalities:
            # these hooks send the agent's text only: every evaluation would fail
            raise ValueError(
                f"on_{hook} checks send text, and this decision model takes only audio"
            )
        self._validate(decisions)
        self._checks.append(
            _Check(
                hook=hook,
                handler=handler,
                decisions=dict(decisions),
                input=input,
                timeout=timeout if is_given(timeout) else self._timeout,
                on_error=on_error,
                eager=eager,
            )
        )

    def _validate(self, decisions: Mapping[str, Decision]) -> None:
        # fail at registration rather than on every evaluation, behind on_error's fallback
        if not decisions:
            raise ValueError("a guardrail check needs at least one decision")
        _validate_decisions(decisions, capabilities=self._model.capabilities)

    def _checks_for(
        self,
        hook: GuardrailHook | None = None,
        *,
        handler: Callable[..., Any] | None = None,
    ) -> list[_Check]:
        """The enabled checks on ``hook``, or every check registered with ``handler``."""
        if handler is not None:
            # is, not ==: two handlers that compare equal are still two checks. A bound
            # method, built-in ones too, is a new object on every access: its == compares
            # the object it is bound to by identity
            return [
                check
                for check in self._checks
                if check.handler is handler
                or (
                    isinstance(handler, (types.MethodType, types.BuiltinMethodType))
                    and type(check.handler) is type(handler)
                    and check.handler == handler
                )
            ]
        return [check for check in self._checks if check.enabled and check.hook == hook]

    def _take_turn(self, *, audio: bool = True) -> _UserTurn:
        """End the user turn in progress and hand over its eager evaluations and audio.

        Called as soon as the turn ends, before anything can return early, so the next
        turn always starts empty. The caller cancels whatever it doesn't reuse.

        Args:
            audio: False when the turn's audio was already taken, at a realtime model's
                manual commit: the recording since then belongs to the next turn.
        """
        turn = _UserTurn(eager=self._eager, audio=self._take_audio() if audio else None)
        self._eager = {}
        self._turn_text = ""
        return turn

    def _push_audio(self, frame: rtc.AudioFrame) -> None:
        """Record the user's audio, as the session's STT receives it."""
        if self._closed or not self._takes_audio or not self._checks_for("user_turn"):
            return
        activity = self._session._activity
        if activity is not None:
            if activity.vad is None:
                # nothing may report when the user speaks: a turn is everything since the
                # last one
                self._recording.start()
        self._recording.push(frame, received_at=time.time())

    def _take_audio(self) -> rtc.AudioFrame | None:
        """The user turn's audio, and start the next turn's recording empty."""
        return self._recording.take(keep_recording=self._session.user_state == "speaking")

    def _on_user_state_changed(self, ev: UserStateChangedEvent) -> None:
        activity = self._session._activity
        if ev.new_state == "speaking":
            if (
                self._recording.recording
                and self._speech_ended_at is not None
                and (activity is None or activity._turn_detection != "manual")
                and time.time() - self._speech_ended_at > self._max_endpointing_delay()
            ):
                # the speech before ended long enough ago to have ended a turn, and none
                # ended: it wasn't one, e.g. a cough the STT didn't transcribe
                self._recording.stop()
            self._speech_segments += 1
            self._speech_ended_at = None
            self._recording.start(ev.speech_timestamp)
        elif ev.old_state == "speaking":
            self._speech_ended_at = time.time()

    def _drop_server_turn(self) -> None:
        """The realtime model ended the user turn and replies without the checks.

        Its audio is dropped: an explicit commit only checks the speech after it. A local
        VAD may still report speech, as one segment across the server's turns.
        """
        if self._takes_audio:
            self._take_audio()

    def _max_endpointing_delay(self) -> float:
        """The longest pause the session waits for before it ends a turn."""
        activity = self._session._activity
        if activity is None:
            return self._session.options.endpointing["max_delay"]
        if activity._audio_recognition is not None:
            # the agent's own settings, and any changed since with update_options
            return activity._audio_recognition._endpointing.max_delay
        return activity.max_endpointing_delay

    def _on_user_input_transcribed(self, ev: UserInputTranscribedEvent) -> None:
        if self._closed or not ev.is_final or not ev.transcript:
            return
        eager_checks = [c for c in self._checks_for("user_turn") if c.eager]
        if not eager_checks:
            return
        activity = self._session._activity
        if activity is not None and activity._rt_turn_detection_enabled:
            # the realtime model ends turns itself, so on_user_turn checks never run
            if not self._warned_rt_turn_detection:
                self._warned_rt_turn_detection = True
                logger.warning(
                    "on_user_turn guardrail checks don't run with a realtime model's "
                    "server-side turn detection"
                )
            return

        self._turn_text = f"{self._turn_text} {ev.transcript}".strip()
        audio = self._recording.peek()
        for check in eager_checks:
            # only the newest transcript matters: drop the evaluation still running
            if (previous := self._eager.get(id(check))) is not None:
                previous.task.cancel()
            evaluate_input: str | llm.ChatContext = self._turn_text
            input_text = self._turn_text
            if check.input == "history":
                # the context the reply is generated from, before on_user_turn_completed
                # edits it; outside a running agent, the session history
                try:
                    history = self._session.current_agent.chat_ctx
                except RuntimeError:
                    history = self._session.history
                chat_ctx = history.copy()
                chat_ctx.add_message(role="user", content=self._turn_text)
                evaluate_input, input_text = chat_ctx, _format_transcript(chat_ctx)
            task = asyncio.ensure_future(
                self._model.evaluate(input=evaluate_input, decisions=check.decisions, audio=audio)
            )
            task.add_done_callback(_retrieve_exception)
            self._eager[id(check)] = _EagerEvaluation(
                input=input_text,
                decisions=check.decisions,
                task=task,
                speech_segments=self._speech_segments if audio is not None else None,
            )

    def _on_conversation_item_added(self, ev: ConversationItemAddedEvent) -> None:
        if self._closed or not isinstance(ev.item, llm.ChatMessage):
            return
        if ev.item.role == "assistant" and (text := ev.item.text_content):
            # the message is added while its reply is still the current speech
            speech = self._session.current_speech
            for check in self._checks_for("agent_turn"):
                evaluate_input: str | llm.ChatContext = text
                if check.input == "history":
                    evaluate_input = self._session.history.copy()
                task = asyncio.ensure_future(
                    self._run_check(
                        check,
                        evaluate_input,
                        input_text=text,
                        speech_id=speech.id if speech is not None else None,
                        item_id=ev.item.id,
                    )
                )
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)

    @staticmethod
    def _user_turn_input(
        check: _Check, text: str, history: llm.ChatContext
    ) -> str | llm.ChatContext:
        if check.input == "turn":
            return text
        chat_ctx = history.copy()
        chat_ctx.add_message(role="user", content=text)
        return chat_ctx

    async def _run_check(
        self,
        check: _Check,
        evaluate_input: str | llm.ChatContext,
        *,
        input_text: str,
        speech_id: str | None = None,
        item_id: str | None = None,
        evaluation: asyncio.Task[DecisionResponse] | None = None,
        validate_steer: Callable[[SteerResponse], None] | None = None,
        audio: rtc.AudioFrame | None = None,
    ) -> _Verdict:
        failed: _Verdict = BlockResponse() if check.on_error == "block" else None
        if evaluation is None:
            evaluation = asyncio.ensure_future(
                self._model.evaluate(input=evaluate_input, decisions=check.decisions, audio=audio)
            )
        try:
            response = await asyncio.wait_for(evaluation, timeout=check.timeout)
        except Exception as e:
            logger.warning(
                "guardrail check failed",
                extra={"hook": check.hook, "handler": check.name, **_exception_log_fields(e)},
            )
            return failed

        if response.errors:
            # a decision without a result fails the whole check: a handler reading its
            # default could otherwise let through what on_error="block" should stop
            logger.warning(
                "guardrail check failed",
                extra={
                    "hook": check.hook,
                    "handler": check.name,
                    "failed_decisions": sorted(response.errors),
                },
            )
            return failed

        ev = GuardrailDecisionEvent(
            hook=check.hook,
            response=response,
            input_text=input_text,
            speech_id=speech_id,
            item_id=item_id,
        )
        try:
            verdict = check.handler(ev)
        except Exception:
            logger.exception(
                "error in guardrail handler", extra={"hook": check.hook, "handler": check.name}
            )
            return failed

        if verdict is None:
            return None
        if isinstance(verdict, BlockResponse) and check.hook in ("user_turn", "agent_sentence"):
            return verdict
        if isinstance(verdict, SteerResponse) and check.hook == "user_turn":
            if not verdict.instructions and not verdict.tool_calls and verdict.tool_choice is None:
                # e.g. instructions built from data that turned out empty
                logger.warning(
                    "guardrail handler returned a SteerResponse with nothing in it, ignoring it",
                    extra={"hook": check.hook, "handler": check.name},
                )
                return None
            if validate_steer is not None:
                try:
                    validate_steer(verdict)
                except Exception as e:
                    # checked here, before the reply is touched: a steer that can't be
                    # applied fails like any other check instead of half-applying
                    logger.error(
                        "guardrail handler returned a SteerResponse the reply can't apply",
                        extra={
                            "hook": check.hook,
                            "handler": check.name,
                            **_exception_log_fields(e),
                        },
                    )
                    return failed
            return verdict
        # a handler bug, such as returning the BlockResponse class: the check failed, so
        # on_error applies as it does when the handler raises. Only the type is logged:
        # BlockResponse/SteerResponse carry text that may quote the conversation
        logger.warning(
            "guardrail handler returned a result its hook doesn't support, the check failed",
            extra={
                "hook": check.hook,
                "handler": check.name,
                "result_type": type(verdict).__name__,
            },
        )
        return failed

    async def _run_user_turn_checks(
        self,
        *,
        chat_ctx: llm.ChatContext,
        user_message: llm.ChatMessage,
        eager: dict[int, _EagerEvaluation],
        tool_ctx: llm.ToolContext,
        direct_tool_calls: bool,
        audio: rtc.AudioFrame | None = None,
    ) -> BlockResponse | SteerResponse | None:
        """Run every ``on_user_turn`` check and combine their results.

        ``eager`` is the turn's state from :meth:`_take_turn`. Evaluations
        reused here are removed from it; the caller cancels the rest.

        Args:
            tool_ctx: The tools the reply will have, to check a :class:`SteerResponse`
                against.
            direct_tool_calls: Whether the reply can run ``SteerResponse.tool_calls``.
            audio: The user's speech for the turn, sent when the model takes audio. None
                for a typed turn.
        """
        checks = self._checks_for("user_turn")
        if not checks:
            return None
        if audio is None and "text" not in self._model.capabilities.input_modalities:
            # e.g. a typed turn: there is nothing the model can hear
            if not self._warned_no_audio:
                self._warned_no_audio = True
                logger.warning(
                    "on_user_turn guardrail checks got a turn without audio, applying "
                    "on_error; the decision model takes only audio, so a typed turn, or one "
                    "with no recorded speech, can't be checked"
                )
            return _combine([BlockResponse() if c.on_error == "block" else None for c in checks])
        if audio is None and not (user_message.text_content or "").strip():
            # nothing to check: a realtime model without an STT, which transcribes the turn
            # itself after replying, or a typed message with no text, such as an image.
            # Classifying empty text would pass anything
            if not self._warned_empty_turn:
                self._warned_empty_turn = True
                logger.warning(
                    "on_user_turn guardrail checks got a turn without text, applying "
                    "on_error; a realtime model's turns need an STT in the session to be checked"
                )
            return _combine([BlockResponse() if c.on_error == "block" else None for c in checks])
        validate_steer = functools.partial(
            _validate_steer, tool_ctx=tool_ctx, direct_tool_calls=direct_tool_calls
        )
        transcript = user_message.text_content or ""
        pending: list[Awaitable[_Verdict]] = []
        for check in checks:
            evaluate_input = self._user_turn_input(check, transcript, chat_ctx)
            evaluation: asyncio.Task[DecisionResponse] | None = None
            if (prior := eager.pop(id(check), None)) is not None:
                # reuse only if the model saw the same input, including any changes the
                # agent's on_user_turn_completed made to the context, and the same
                # decisions. A failed one is evaluated again rather than falling to on_error
                task = prior.task
                failed = task.done() and (
                    task.cancelled() or task.exception() is not None or bool(task.result().errors)
                )
                input_text = (
                    evaluate_input
                    if isinstance(evaluate_input, str)
                    else _format_transcript(evaluate_input)
                )
                if (
                    prior.decisions is check.decisions
                    and not failed
                    and " ".join(prior.input.split()) == " ".join(input_text.split())
                    # with audio, it heard all of the turn's speech
                    and (audio is None or prior.speech_segments == self._speech_segments)
                ):
                    evaluation = task
                else:
                    task.cancel()
            pending.append(
                self._run_check(
                    check,
                    evaluate_input,
                    input_text=transcript,
                    evaluation=evaluation,
                    validate_steer=validate_steer,
                    audio=audio,
                )
            )
        return _combine(list(await asyncio.gather(*pending)))

    async def _gate_agent_sentences(
        self,
        text: AsyncIterable[str | FlushSentinel],
        *,
        chat_ctx: llm.ChatContext,
        speech_id: str,
        on_block: Callable[[BlockResponse], Awaitable[None]],
    ) -> AsyncGenerator[str | FlushSentinel, None]:
        """Release the reply text one checked sentence at a time.

        Every sentence is checked as soon as it is complete, so later sentences are checked
        while earlier ones are spoken. Sentences are released in order. When one is blocked,
        nothing from it onwards is released and ``on_block`` is awaited.
        """
        # every sentence is checked on its own, however short: the default merges short
        # ones into the next, so a check about the last sentence would skip them
        tokenizer = SentenceTokenizer(min_sentence_len=1, retain_format=True)
        queue = aio.Chan[_SentenceItem]()
        checks: set[asyncio.Task[BlockResponse | None]] = set()
        reply = ""

        async def _check(reply_so_far: str) -> BlockResponse | None:
            pending: list[Awaitable[_Verdict]] = []
            for check in self._checks_for("agent_sentence"):
                evaluate_input: str | llm.ChatContext = reply_so_far
                if check.input == "history":
                    evaluate_input = chat_ctx.copy()
                    evaluate_input.add_message(role="assistant", content=reply_so_far)
                pending.append(
                    self._run_check(
                        check, evaluate_input, input_text=reply_so_far, speech_id=speech_id
                    )
                )
            verdict = _combine(list(await asyncio.gather(*pending)))
            return verdict if isinstance(verdict, BlockResponse) else None

        def _submit(text: str) -> None:
            nonlocal reply
            reply += text
            if not text.strip():
                queue.send_nowait((text, None))
                return
            task = asyncio.create_task(_check(reply))
            checks.add(task)
            queue.send_nowait((text, task))

        def _submit_all(pending: str) -> None:
            # the text is complete: every boundary in it is final
            sentences = tokenizer.tokenize(pending)
            for sentence in sentences if "".join(sentences) == pending else [pending]:
                _submit(sentence)

        async def _split() -> None:
            pending = ""
            try:
                async for chunk in text:
                    if isinstance(chunk, FlushSentinel):
                        if pending:
                            _submit_all(pending)
                        pending = ""
                        queue.send_nowait(chunk)
                        continue
                    pending += chunk
                    sentences = tokenizer.tokenize(pending)
                    # every sentence but the last is complete; the last may still grow. A
                    # boundary after a "." is only final once the next sentence has a second
                    # word: "Okay. U" splits, but "Okay. U.S. refunds" is one sentence. Other
                    # boundaries ("!", "?", "。") are final, which keeps unspaced text flowing
                    if len(sentences) > 1 and "".join(sentences) == pending:
                        # while the last boundary isn't final, the sentence before it is
                        # held back too; the ones before that are complete either way
                        held = 1
                        if sentences[-2].rstrip().endswith(".") and len(sentences[-1].split()) <= 1:
                            held = 2
                        for sentence in sentences[:-held]:
                            _submit(sentence)
                        pending = "".join(sentences[-held:])
                if pending:
                    _submit_all(pending)
            finally:
                queue.close()

        split_task = asyncio.create_task(_split())
        try:
            async for item in queue:
                if isinstance(item, FlushSentinel):
                    yield item
                    continue
                sentence, task = item
                if task is not None and (block := await task) is not None:
                    logger.debug(
                        "guardrail blocked the agent's reply",
                        extra={"speech_id": speech_id, "lk.pii.text": sentence},
                    )
                    await on_block(block)
                    return
                yield sentence
        finally:
            await aio.cancel_and_wait(split_task, *checks)

    # endregion


def _combine(verdicts: list[_Verdict]) -> BlockResponse | SteerResponse | None:
    """The first BlockResponse wins; otherwise every SteerResponse applies, in order.

    Instructions and tool calls add up. Where two handlers disagree on one tool's
    arguments or on the tool choice, the first registered handler wins.
    """
    for verdict in verdicts:
        if isinstance(verdict, BlockResponse):
            return verdict
    steers = [v for v in verdicts if isinstance(v, SteerResponse)]
    if len(steers) <= 1:
        return steers[0] if steers else None

    tool_calls: dict[str, dict[str, Any]] = {}
    tool_choice: str | None = None
    for steer in steers:
        for name, arguments in steer._tool_call_arguments().items():
            if tool_calls.setdefault(name, arguments) != arguments:
                logger.warning(
                    "guardrail handlers called the same tool with different arguments, "
                    "keeping the first",
                    extra={"tool": name},
                )
        if steer.tool_choice is None:
            continue
        if tool_choice is None:
            tool_choice = steer.tool_choice
        elif tool_choice != steer.tool_choice:
            logger.warning(
                "guardrail handlers set different tool choices, keeping the first",
                extra={"tool_choice": tool_choice, "ignored_tool_choice": steer.tool_choice},
            )
    return SteerResponse(
        instructions="\n".join(s.instructions for s in steers if s.instructions) or None,
        tool_calls=tool_calls or None,
        tool_choice=tool_choice,
    )


def _validate_steer(
    steer: SteerResponse, *, tool_ctx: llm.ToolContext, direct_tool_calls: bool
) -> None:
    """Raise ``ValueError`` if a reply with the tools in ``tool_ctx`` can't apply ``steer``.

    The message names tools and parameters only: argument values may quote the user.
    """
    try:
        calls = steer._tool_call_arguments()
    except (TypeError, ValueError):
        raise ValueError(
            "tool_calls has to be a tool name, a list of names, "
            "or a mapping of each name to its arguments"
        ) from None
    if calls and not direct_tool_calls:
        raise ValueError("tool_calls is not supported with a realtime model")

    names = [*calls, *([steer.tool_choice] if steer.tool_choice is not None else [])]
    for name in names:
        if not isinstance(
            tool_ctx.function_tools.get(name), llm.FunctionTool | llm.RawFunctionTool
        ):
            raise ValueError(
                f"the active agent has no function tool `{name}`, "
                f"available tools: {', '.join(tool_ctx.function_tools)}"
            )

    for name, arguments in calls.items():
        tool = tool_ctx.function_tools[name]
        try:
            # the tool gets the arguments the way an LLM sends them, as JSON
            arguments = json.loads(json.dumps(arguments))
        except (ValueError, TypeError):
            raise ValueError(f"the arguments for tool `{name}` are not JSON") from None
        try:
            if isinstance(tool, llm.FunctionTool):
                parameters = llm_utils.function_arguments_to_pydantic_model(tool).model_fields
                if unknown := sorted(set(arguments) - set(parameters)):
                    raise ValueError(f"unknown parameters {', '.join(unknown)}")
                llm_utils.validated_arguments(tool, arguments)
            else:
                # a raw schema is the provider's to enforce: only its required list is
                # checked here
                required = set(tool.info.raw_schema.get("parameters", {}).get("required", []))
                if tool.info.on_duplicate == "confirm":
                    # this mode adds a required parameter, and the tool executor fills it
                    # in when a call leaves it out
                    required.discard(CONFIRM_DUPLICATE_PARAM)
                if missing := sorted(required - set(arguments)):
                    raise ValueError(f"missing parameters {', '.join(missing)}")
        except ValidationError as e:
            # the parameter and the kind of error only: a validator's own message, or a
            # key inside a parameter, can repeat the value
            problems = sorted(
                {
                    f"{error['loc'][0] if error['loc'] else 'arguments'}: {error['type']}"
                    for error in e.errors(include_url=False, include_input=False)
                }
            )
            raise ValueError(
                f"invalid arguments for tool `{name}`: {'; '.join(problems)}"
            ) from None
        except ValueError as e:
            raise ValueError(f"invalid arguments for tool `{name}`: {e}") from None


# a sentence with its pending check (None for whitespace, which isn't checked), or a
# segment boundary passed through unchanged
_SentenceItem = tuple[str, "asyncio.Task[BlockResponse | None] | None"] | FlushSentinel


def _retrieve_exception(task: asyncio.Task[Any]) -> None:
    # eager evaluations are often cancelled or never awaited; failures surface when used
    if not task.cancelled():
        task.exception()


__all__ = [
    "BlockResponse",
    "GuardrailDecisionEvent",
    "DecisionGuardrail",
    "SteerResponse",
]
