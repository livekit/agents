"""Decision-model checks that can block or steer the agent's replies."""

from __future__ import annotations

import inspect
import json
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from pydantic import BaseModel, ValidationError

from .. import _core, inference, llm
from .._bindings import chat_request
from .._generated.guardrail import GuardrailCheck, GuardrailHook, GuardrailResult, GuardrailUpdate
from .._generated.user_turn import GuardrailAction
from ..llm import utils as llm_utils
from ..llm.decisions import (
    Decision,
    DecisionModel,
    DecisionResponse,
)
from ..llm.tool_context import CONFIRM_DUPLICATE_PARAM
from ..log import logger
from ..types import NOT_GIVEN, NotGivenOr
from ..utils import is_given, shortuuid

if TYPE_CHECKING:
    from ..voice.agent_session import VoiceSession
    from ..voice.events import ConversationItemAddedEvent

GuardrailInput = Literal["turn", "history"]
GuardrailOnError = Literal["allow", "block"]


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
class _Handler:
    callback: Callable[[GuardrailDecisionEvent], Any]

    def matches(self, handler: Callable[..., Any]) -> bool:
        # Accessing a bound method creates a new object. Other callables may
        # compare equal even though the application registered them separately.
        return self.callback is handler or (
            isinstance(handler, (types.MethodType, types.BuiltinMethodType))
            and type(self.callback) is type(handler)
            and self.callback == handler
        )

    async def _core_decide(
        self, result: GuardrailResult, request: _core.ChatRequest, direct: bool
    ) -> GuardrailAction | None:
        event = GuardrailDecisionEvent(
            hook=result.hook,
            response=result.response,
            input_text=result.input_text,
            speech_id=result.speech_id,
            item_id=result.item_id,
        )
        fields = {
            "hook": result.hook,
            "handler": getattr(self.callback, "__qualname__", repr(self.callback)),
        }
        verdict = self.callback(event)
        if verdict is None:
            return None
        if isinstance(verdict, BlockResponse):
            return GuardrailAction(True, verdict.say, None, None, [])
        if not isinstance(verdict, SteerResponse):
            logger.warning("guardrail handler returned an unsupported result", extra=fields)
            raise TypeError("unsupported guardrail result")
        if not verdict.instructions and not verdict.tool_calls and verdict.tool_choice is None:
            logger.warning(
                "guardrail handler returned a SteerResponse with nothing in it, ignoring it",
                extra=fields,
            )
            return None
        if verdict.tool_calls or verdict.tool_choice is not None:
            try:
                _, tools = chat_request(request)
                _validate_steer(verdict, tool_ctx=llm.ToolContext(tools), direct_tool_calls=direct)
            except Exception as exc:
                logger.error(
                    "guardrail handler returned a SteerResponse the reply can't apply",
                    extra={**fields, "error_type": type(exc).__name__, "lk.pii.error": str(exc)},
                )
                raise
        calls = [
            llm.FunctionToolCall(name=name, arguments=json.dumps(args), call_id=shortuuid("call_"))
            for name, args in verdict._tool_call_arguments().items()
        ]
        choice = verdict._llm_tool_choice
        return GuardrailAction(
            False, None, verdict.instructions or None, choice if is_given(choice) else None, calls
        )


class DecisionGuardrail:
    """Runs decision-model checks on a session and lets them block or steer replies.

    A session supports one guardrail. Attach it before startup to cover the first
    turn. Each check can ask several questions. The model must accept text.

    - :meth:`on_user_turn` runs before the agent replies to a user turn. Its handlers can
      return :class:`BlockResponse` (no reply for this turn) or :class:`SteerResponse`
      (extra instructions for this reply, tools to run before it, or a tool the LLM has to
      call).
    - :meth:`on_agent_sentence` runs on each sentence of the agent's reply before it is
      spoken. Its handlers can return :class:`BlockResponse` to stop the reply at that sentence.
    - :meth:`on_agent_turn` runs on each complete agent message. It can't change anything.

    Keep handlers short and synchronous. Use :meth:`VoiceSession.on_user_turn_completed`
    for async work. A corrected transcript can trigger another check for the same turn.

    Use :class:`~livekit.agents.llm.Choice` to steer a reply by intent.
    This handler changes the reply only for requests to modify a booking::

        from livekit.agents import llm
        from livekit.agents.beta import DecisionGuardrail, GuardrailDecisionEvent, SteerResponse

        guardrail = DecisionGuardrail(session, model="openai/gpt-6-luna-decisions")
        intent = llm.Choice(
            "What does the caller want to do?",
            options={"change": "Change an existing booking", "other": "Anything else"},
        )

        @guardrail.on_user_turn(decisions={"intent": intent})
        def before_reply(ev: GuardrailDecisionEvent) -> SteerResponse | None:
            if ev.get("intent") == "change":
                return SteerResponse("Ask for the booking reference if it is missing.")
            return None

    Args:
        session: The session to check.
        model: The decision model, or an inference model string.
        timeout: Default time a check may hold up the reply, in seconds.
    """

    def __init__(
        self,
        session: VoiceSession,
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
        self._timeout = timeout
        self._handlers: list[_Handler] = []
        self._native = _core.DecisionGuardrail(self._model)
        self._closed = False

        session.on("conversation_item_added", self._on_conversation_item_added)
        session._guardrail = self
        self._sync_session()

    def _sync_session(self) -> None:
        if self._session._core is not None and self._session._guardrail is self:
            self._session._core.set_guardrail(self._native)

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
        indices = [i for i, registered in enumerate(self._handlers) if registered.matches(handler)]
        if not indices:
            raise ValueError(f"no guardrail check is registered with {handler!r}")
        self._native.update(
            indices,
            GuardrailUpdate(
                decisions=dict(decisions) if is_given(decisions) else None,
                history=input == "history" if is_given(input) else None,
                timeout=timeout if is_given(timeout) else None,
                block_on_error=on_error == "block" if is_given(on_error) else None,
                enabled=enabled if is_given(enabled) else None,
            ),
        )

        if is_given(enabled):
            self._sync_session()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._session.off("conversation_item_added", self._on_conversation_item_added)
        if self._session._guardrail is self:
            self._session._guardrail = None
            if self._session._core is not None:
                self._session._core.set_guardrail(None)
        await self._native.aclose()
        self._handlers.clear()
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
        registered = _Handler(handler)
        self._native.register(
            registered,
            GuardrailCheck(
                handler=getattr(handler, "__qualname__", type(handler).__name__),
                hook=hook,
                decisions=dict(decisions),
                history=input == "history",
                timeout=timeout if is_given(timeout) else self._timeout,
                block_on_error=on_error == "block",
                eager=eager,
                enabled=True,
            ),
        )
        self._handlers.append(registered)
        if hook == "user_turn":
            self._sync_session()

    def _on_conversation_item_added(self, ev: ConversationItemAddedEvent) -> None:
        if isinstance(ev.item, llm.ChatMessage) and self._native.enabled("agent_turn"):
            self._native.observe(
                ev.item, self._session.history.items, self._session._floor_speech_id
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
