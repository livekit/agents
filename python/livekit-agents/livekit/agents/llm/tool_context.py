from __future__ import annotations

import asyncio
import functools
import inspect
import itertools
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Generic,
    Literal,
    Protocol,
    Self,
    TypeGuard,
    get_type_hints,
    overload,
)

from pydantic import Field, JsonValue
from typing_extensions import ParamSpec, TypeVar, Unpack

from .. import _core
from .._generated.provider_data import TOOL_BEHAVIOR, ProviderFormat
from .._generated.public_llm_tool_context import *  # noqa: F403
from .._generated.tool_context import (
    CONFIRM_DUPLICATE_DESCRIPTION,
    CONFIRM_DUPLICATE_PARAM as CONFIRM_DUPLICATE_PARAM,
)

if TYPE_CHECKING:
    from .._generated.agent_authoring import ToolOptionsKwargs
    from .._generated.llm import LLM
    from ..voice.events import RunContext


class Tool(ABC):
    @property
    @abstractmethod
    def id(self) -> str: ...


class ProviderTool(Tool):
    provider: ClassVar[str | None] = None

    def __init__(self, *, id: str) -> None:
        self._id = id

    @property
    def id(self) -> str:
        return self._id

    def to_dict(self) -> dict[str, JsonValue] | None:
        """Return a native wire declaration, when this tool supports a native transport."""
        return None


class Toolset:
    def __init__(self, *, id: str, tools: Sequence[Tool | Toolset] | None = None) -> None:
        self._id = id
        self._tools: Sequence[Tool | Toolset] = list(tools) if tools is not None else []
        self._tools.extend(find_function_tools(self))
        self._lifetime = _core._core_ToolsetLifetime()
        self._children: _core._core_ToolsetGroup | None = None

    @property
    def id(self) -> str:
        return self._id

    @property
    def tools(self) -> Sequence[Tool | Toolset]:
        return self._tools

    def _toolset_dependencies(self) -> Sequence[Toolset]:
        """Resources acquired by setup, independently of the tools offered to the model."""
        return [tool for tool in self.tools if isinstance(tool, Toolset)]

    async def setup(self) -> Self:
        """Connect the toolset and its nested toolsets, when a run or a call starts using it.

        A failed setup closes the nested toolsets that did set up before raising.
        """
        self._children = _core._core_ToolsetGroup(self._toolset_dependencies())
        await self._children.start()
        return self

    async def aclose(self) -> None:
        """Release nested toolsets acquired by the default setup.

        Called after the last run or activation using the toolset ends.
        """
        if self._children is not None:
            await self._children.aclose()

    def for_run(self, ctx: RunContext[Any]) -> Toolset:
        """The toolset one run or call uses: this one, unless its tools depend on the run, as an
        MCP server's per-user credentials do. A run resolves it once, before setup."""
        return self

    def filtered(self, predicate: Callable[[Tool], bool]) -> Toolset:
        """This toolset's tools for which ``predicate`` is true, nested toolsets filtered alike, as
        a toolset that sets up and closes with this one.

        Example::

            rewards.filtered(lambda tool: tool.info.name in {"balance", "redeem"})
        """
        return _FilteredToolset(self, predicate)


ToolChoice = NamedToolChoice | Literal["auto", "required", "none"]


Transition_T = TypeVar("Transition_T", default=object, covariant=True)


@dataclass(frozen=True)
class Completed(Generic[Transition_T]):
    """The task is done: ``value`` is its result, and its last message when it is text.
    ``verbatim`` makes that text reach the person exactly as written."""

    value: Transition_T
    verbatim: bool = field(default=False, kw_only=True)


Transition = Completed[object] | Failed | Rejected | InputRequired | Working
"""What a tool or a hook returns to change the state of the turn or the task."""


ReadBack = Callable[..., "str | InputRequired | Awaitable[str | InputRequired]"]
"""``needs_approval=`` as a function: the read-back the person approves. It takes the tool's
own parameters, ``self`` and the context included, and is called with the call's arguments.
An ``InputRequired`` instead asks for what is missing before there is anything to approve."""


APPROVAL_CHECK_INSTRUCTIONS = (
    "You check one change before it is made. You get the end of a conversation between a person "
    "and an agent, the agent's read-back with the person's reply to it, and the change about to "
    "be made: a tool name and its exact arguments. Answer with one JSON object and nothing else: "
    '{"agreed": true or false, "values_match": true or false, "mismatch": "..."}. '
    "agreed: true only when the reply clearly accepts this change; a sound of listening, a "
    "question, a correction, a different request, or a condition the change does not meet is not "
    "agreement; the conversation can be in any language. values_match: true only when every "
    "concrete value in the arguments matches what was read back and what the person agreed to, "
    "with no value extra, missing or different; differences of spelling, case or format alone "
    "are not mismatches. mismatch: when values_match is false, one sentence naming each value "
    "that differs, otherwise an empty string."
)
"""The default ``ApprovalCheck.instructions``."""

APPROVAL_POLICY_INSTRUCTIONS = (
    "You also get a policy and the results of the records looked up earlier, most recent "
    "first. Add two fields to the JSON object: "
    '"policy_ok": true or false, "policy_reason": "...". '
    "policy_ok: true only when the policy allows this change for this person now, given the "
    "records looked up; when it does not, policy_reason names the rule in one sentence, "
    "otherwise it is an empty string."
)
"""Added to the checking model's instructions when ``ApprovalCheck.policy`` is set."""

APPROVAL_PROCEDURE_INSTRUCTIONS = (
    "You also get the procedure in progress, as tracked in this conversation: the steps done, the "
    "steps that remain in order, and the conditions the policy names for a transfer. A step listed "
    "as remaining has not been done. Judge policy_ok with it."
)
"""Added to the checking model's instructions when ``ApprovalCheck.policy_context`` is set."""


@dataclass(frozen=True)
class ApprovalCheck:
    """``needs_approval=ApprovalCheck(...)``: approval with a model check of the person's answer.

    The tool asks for approval as with ``needs_approval=True`` (or ``read_back=``). When the model
    repeats the call after the person answered, ``llm`` reads the read-back, the person's reply,
    the end of the conversation and the call's exact validated arguments, and the body runs only
    when it finds that the person agreed and that every value matches. Otherwise the call does
    not run, its answer is spent, and the model is told why: the person did not agree, which
    value differs, or that the answer could not be checked (an error, a timeout, or an answer
    that is not the JSON asked for).

    With ``policy`` set, the model also reads the policy and the results of the run's earlier
    tool calls, and the body runs only when it also finds that the policy allows the change; a
    change the policy does not allow does not run, and the model is told the rule. With
    ``policy_context`` set, the model also reads the text it returns for the call, with the policy
    fields asked for in the same way.
    """

    llm: LLM
    """The model that checks the answer."""
    timeout: float = 10.0
    """Seconds the check may take; a check that takes longer holds the call."""
    read_back: ReadBack | None = None
    """The read-back function, as ``needs_approval=`` takes one; the default read-back when
    ``None``."""
    instructions: str = APPROVAL_CHECK_INSTRUCTIONS
    """The checking model's instructions; its answer must be the JSON object they ask for."""
    turns: int = 8
    """How many of the conversation's last messages the check reads."""
    policy: str | None = None
    """The policy the change must follow; ``None`` checks the answer alone."""
    tool_results_chars: int = 6000
    """With ``policy``, how many characters of earlier tool results the check reads, most
    recent first."""
    policy_context: Callable[[str, object], str | Awaitable[str]] | None = None
    """Called with the tool's name and its validated arguments when a granted call is checked;
    its text, such as a tracker's remaining steps and transfer conditions
    (``PlanTracker.approval_context``), is read beside the policy, and the policy fields are
    asked for as with ``policy``. A call whose context cannot be built is held."""

    def __post_init__(self) -> None:
        if not self.timeout > 0:
            raise ValueError(f"timeout must be positive, got {self.timeout!r}")
        if self.turns < 0:
            raise ValueError(f"turns must be non-negative, got {self.turns!r}")
        if self.tool_results_chars < 0:
            raise ValueError(
                f"tool_results_chars must be non-negative, got {self.tool_results_chars!r}"
            )


def _approval(
    needs_approval: bool | ReadBack | ApprovalCheck,
) -> tuple[bool, ReadBack | None, ApprovalCheck | None]:
    """``needs_approval=`` as the tool info's fields: required, read-back function, check."""
    if isinstance(needs_approval, ApprovalCheck):
        return True, needs_approval.read_back, needs_approval
    if callable(needs_approval):
        return True, needs_approval, None
    return bool(needs_approval), None, None


_InfoT = TypeVar("_InfoT", FunctionToolInfo, RawFunctionToolInfo)


_P = ParamSpec("_P", default=...)


_R = TypeVar("_R", default=object, covariant=True)

# the function a `function_tool` decorator is applied to
_DecoratedP = ParamSpec("_DecoratedP")
_DecoratedR = TypeVar("_DecoratedR")


class _BaseFunctionTool(Tool, Generic[_InfoT, _P, _R]):
    def __init__(self, func: Callable[_P, _R], info: _InfoT, instance: Any = None) -> None:
        functools.update_wrapper(self, func)
        # bound to `instance`, it takes the instance first
        self._func: Callable[..., _R] = func
        self._info: _InfoT = info
        self._instance = instance

    @property
    def id(self) -> str:
        return self._info.name

    @property
    def info(self) -> _InfoT:
        return self._info

    def __get__(self, obj: object, objtype: type | None = None) -> Self:
        if obj is None:
            return self

        bound_tool = self.__class__(self._func, self._info, instance=obj)
        sig = inspect.signature(self._func)
        params = list(sig.parameters.values())[1:]
        bound_tool.__signature__ = sig.replace(parameters=params)  # type: ignore[attr-defined]
        return bound_tool

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        if self._instance is not None:
            return self._func(self._instance, *args, **kwargs)
        return self._func(*args, **kwargs)


class FunctionTool(_BaseFunctionTool[FunctionToolInfo, _P, _R]):
    """Wrapper for a function decorated with @function_tool"""


class RawFunctionTool(_BaseFunctionTool[RawFunctionToolInfo, _P, _R]):
    """Wrapper for a function decorated with @function_tool(raw_schema=...)"""


class _RawToolDecorator(Protocol):
    """``@function_tool(raw_schema=..)``: turns the function it decorates into a raw tool."""

    def __call__(
        self, func: Callable[_DecoratedP, _DecoratedR], /
    ) -> RawFunctionTool[_DecoratedP, _DecoratedR]: ...


class _FunctionToolDecorator(Protocol):
    """``@function_tool(..)``: turns the function it decorates into a tool."""

    def __call__(
        self, func: Callable[_DecoratedP, _DecoratedR], /
    ) -> FunctionTool[_DecoratedP, _DecoratedR]: ...


@overload
def function_tool(
    f: Callable[_P, _R],
    *,
    raw_schema: RawFunctionDescription | dict[str, JsonValue],
    flags: ToolFlag = ToolFlag.NONE,
    on_duplicate: DuplicateMode = "allow",
    duplicate_scope: DuplicateScope = "name",
    needs_approval: bool | ReadBack | ApprovalCheck = False,
    retries: int | None = None,
) -> RawFunctionTool[_P, _R]: ...


@overload
def function_tool(
    f: None = None,
    *,
    raw_schema: RawFunctionDescription | dict[str, JsonValue],
    flags: ToolFlag = ToolFlag.NONE,
    on_duplicate: DuplicateMode = "allow",
    duplicate_scope: DuplicateScope = "name",
    needs_approval: bool | ReadBack | ApprovalCheck = False,
    retries: int | None = None,
) -> _RawToolDecorator: ...


@overload
def function_tool(
    f: Callable[_P, _R],
    *,
    name: str | None = None,
    description: str | None = None,
    flags: ToolFlag = ToolFlag.NONE,
    on_duplicate: DuplicateMode = "allow",
    duplicate_scope: DuplicateScope = "name",
    needs_approval: bool | ReadBack | ApprovalCheck = False,
    retries: int | None = None,
) -> FunctionTool[_P, _R]: ...


@overload
def function_tool(
    f: None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    flags: ToolFlag = ToolFlag.NONE,
    on_duplicate: DuplicateMode = "allow",
    duplicate_scope: DuplicateScope = "name",
    needs_approval: bool | ReadBack | ApprovalCheck = False,
    retries: int | None = None,
) -> _FunctionToolDecorator: ...


@overload
def function_tool(
    f: Callable[_P, _R], **options: Unpack[ToolOptionsKwargs]
) -> FunctionTool[_P, _R] | RawFunctionTool[_P, _R]: ...


def function_tool(
    f: Callable[..., object] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    raw_schema: RawFunctionDescription | dict[str, JsonValue] | None = None,
    flags: ToolFlag = ToolFlag.NONE,
    on_duplicate: DuplicateMode = "allow",
    duplicate_scope: DuplicateScope = "name",
    needs_approval: bool | ReadBack | ApprovalCheck = False,
    retries: int | None = None,
) -> (
    FunctionTool[..., object]
    | RawFunctionTool[..., object]
    | _RawToolDecorator
    | _FunctionToolDecorator
):
    """Turn a function into a tool the model can call.

    Args:
        needs_approval: Ask the person to confirm each call with a read-back; the body runs
            only on a repeat of the same validated call after the answer. ``True`` reads back
            the description and the arguments; a ``ReadBack`` function writes it; an
            ``ApprovalCheck`` also has a model check the answer before the body runs. A raw
            tool's call is identified by its arguments as sent.
        retries: Consecutive retries the model gets for this tool (invalid arguments,
            ``ModelRetry``) before the run fails; the agent's ``retries['tools']`` when ``None``.
    """

    if retries is not None and (isinstance(retries, bool) or retries < 0):
        raise ValueError(f"retries must be a non-negative integer, got {retries!r}")

    def deco_raw(
        func: Callable[_DecoratedP, _DecoratedR],
    ) -> RawFunctionTool[_DecoratedP, _DecoratedR]:
        assert raw_schema is not None

        name = raw_schema.get("name")
        if not name or not isinstance(name, str):
            raise ValueError("raw function name must be a non-empty string")

        if "parameters" not in raw_schema:
            raise ValueError("raw function description must contain a parameters key")

        schema = {**raw_schema}
        if on_duplicate == "confirm":
            schema["parameters"] = _core.inject_confirm_duplicate(schema["parameters"])

        required, read_back, check = _approval(needs_approval)
        info = RawFunctionToolInfo(
            name=name,
            raw_schema=schema,
            flags=flags,
            on_duplicate=on_duplicate,
            duplicate_scope=duplicate_scope,
            needs_approval=required,
            read_back=read_back,
            approval_check=check,
            retries=retries,
        )
        return RawFunctionTool(func, info)

    def deco_func(
        func: Callable[_DecoratedP, _DecoratedR],
    ) -> FunctionTool[_DecoratedP, _DecoratedR]:
        from docstring_parser import parse_from_object

        wrapped: Callable[..., Any] = func
        if on_duplicate == "confirm":
            wrapped = _wrap_with_confirm_duplicate(func)

        docstring = parse_from_object(func)
        required, read_back, check = _approval(needs_approval)
        info = FunctionToolInfo(
            name=name or func.__name__,
            description=description or docstring.description,
            flags=flags,
            on_duplicate=on_duplicate,
            duplicate_scope=duplicate_scope,
            needs_approval=required,
            read_back=read_back,
            approval_check=check,
            retries=retries,
        )
        return FunctionTool(wrapped, info)

    if f is not None:
        return deco_raw(f) if raw_schema is not None else deco_func(f)
    return deco_raw if raw_schema is not None else deco_func


def _wrap_with_confirm_duplicate(func: Callable[..., object]) -> Callable[..., object]:
    # the extra kwarg is stripped before delegating so direct calls with the original args work
    try:
        resolved = get_type_hints(func, include_extras=True)
    except Exception:
        resolved = dict(getattr(func, "__annotations__", {}))

    annotation = Annotated[
        bool | None, Field(default=False, description=CONFIRM_DUPLICATE_DESCRIPTION)
    ]
    new_annotations = {**resolved, CONFIRM_DUPLICATE_PARAM: annotation}

    @functools.wraps(func)
    async def wrapper(*args: object, **kwargs: object) -> object:
        kwargs.pop(CONFIRM_DUPLICATE_PARAM, None)
        result = func(*args, **kwargs)
        if asyncio.iscoroutine(result):
            return await result
        return result

    sig = inspect.signature(func)
    extra = inspect.Parameter(
        CONFIRM_DUPLICATE_PARAM,
        inspect.Parameter.KEYWORD_ONLY,
        default=False,
        annotation=annotation,
    )
    wrapper.__signature__ = sig.replace(parameters=[*sig.parameters.values(), extra])  # type: ignore[attr-defined]
    # PEP 649: set __annotations__ (<=3.13) then __annotate__ (3.14+); assigning
    # __annotations__ nulls __annotate__ on 3.14, so order matters.
    wrapper.__annotations__ = new_annotations
    wrapper.__annotate__ = lambda _format=1: dict(new_annotations)  # type: ignore[attr-defined]
    return wrapper


def is_function_tool(f: object) -> TypeGuard[FunctionTool]:
    return isinstance(f, FunctionTool)


def is_raw_function_tool(f: object) -> TypeGuard[RawFunctionTool]:
    return isinstance(f, RawFunctionTool)


def find_function_tools(cls_or_obj: object) -> list[FunctionTool | RawFunctionTool]:
    """The ``@function_tool`` methods of a class, bound to ``cls_or_obj`` when it is an instance.

    Candidates are found on the class, so an instance property that raises outside a binding
    (``agent.session``, ``agent.chat_ctx``) is never evaluated.
    """
    cls = cls_or_obj if isinstance(cls_or_obj, type) else type(cls_or_obj)
    return [
        getattr(cls_or_obj, name)
        for name, member in inspect.getmembers(cls)
        if isinstance(member, (FunctionTool, RawFunctionTool))
    ]


class ToolContext:
    """Stateless container for a set of AI functions"""

    def __init__(self, tools: Sequence[Tool | Toolset]) -> None:
        self.update_tools(tools)

    @classmethod
    def empty(cls) -> ToolContext:
        return cls([])

    @property
    def function_tools(self) -> dict[str, FunctionTool | RawFunctionTool]:
        """A copy of all function tools in the tool context, including those in tool sets."""
        return self._fnc_tools_map.copy()

    @property
    def provider_tools(self) -> list[ProviderTool]:
        """All provider tools in the tool context, including those in tool sets."""
        return self._provider_tools

    @property
    def toolsets(self) -> list[Toolset]:
        """All tool sets in the tool context."""
        return self._tool_sets

    def flatten(self) -> list[Tool]:
        """Flatten the tool context to a list of tools."""
        tools: list[Tool] = []
        tools.extend(list(self._fnc_tools_map.values()))
        tools.extend(self._provider_tools)
        return tools

    def get_function_tool(self, name: str) -> FunctionTool | RawFunctionTool | None:
        return self._fnc_tools_map.get(name)

    def __eq__(self, other: object) -> bool:
        """The same tools: the same instances under the same names."""
        if not isinstance(other, ToolContext):
            return False
        mine, theirs = self._fnc_tools_map, other._fnc_tools_map
        return (
            mine.keys() == theirs.keys()
            and all(tool is theirs[name] for name, tool in mine.items())
            and len(self._provider_tools) == len(other._provider_tools)
            and {id(t) for t in self._provider_tools} == {id(t) for t in other._provider_tools}
            and {id(t) for t in self._tool_sets} == {id(t) for t in other._tool_sets}
        )

    def update_tools(self, tools: Sequence[Tool | Toolset]) -> None:
        """Replace the tools. Raises ``ValueError`` when two different tools share a name; the
        same tool listed twice is one tool."""
        functions: dict[int, FunctionTool | RawFunctionTool] = {}
        provider_tools: list[ProviderTool] = []
        tool_sets: list[Toolset] = []

        def add_tool(tool: Tool | Toolset) -> None:
            if isinstance(tool, ProviderTool):
                provider_tools.append(tool)
            elif isinstance(tool, (FunctionTool, RawFunctionTool)):
                functions.setdefault(id(tool), tool)
            elif isinstance(tool, Toolset):
                for t in tool.tools:
                    add_tool(t)
                tool_sets.append(tool)
            else:
                raise ValueError(
                    f"unknown tool type: {type(tool)}; a wrapped function tool is not one: wrap "
                    "the original function before converting it to a function tool"
                )

        for tool in itertools.chain(tools, find_function_tools(self)):
            add_tool(tool)
        _core.check_tool_names([tool.info.name for tool in functions.values()])
        fnc_tools_map = {tool.info.name: tool for tool in functions.values()}

        collisions = set(fnc_tools_map).intersection(tool.id for tool in provider_tools)
        if collisions:
            raise ValueError(
                "provider tool ID conflicts with function name: " + ", ".join(sorted(collisions))
            )
        self._tools = list(tools)
        self._fnc_tools_map = fnc_tools_map
        self._provider_tools = provider_tools
        self._tool_sets = tool_sets

    def copy(self) -> ToolContext:
        return ToolContext(self._tools.copy())

    @overload
    def parse_function_tools(
        self, format: Literal["openai"], *, strict: bool = True
    ) -> list[dict[str, object]]: ...

    @overload
    def parse_function_tools(
        self,
        format: Literal["openai.responses"],
        *,
        strict: bool = True,
        provider_tool_type: type[ProviderTool] | None = None,
    ) -> list[dict[str, object]]: ...

    @overload
    def parse_function_tools(
        self,
        format: Literal["google"],
        *,
        tool_behavior: TOOL_BEHAVIOR | None = None,
        use_parameters_json_schema: bool = True,
    ) -> list[dict[str, object]]: ...

    @overload
    def parse_function_tools(self, format: Literal["aws"]) -> list[dict[str, object]]: ...

    @overload
    def parse_function_tools(
        self, format: Literal["anthropic"], *, strict: bool = True
    ) -> list[dict[str, object]]: ...

    def parse_function_tools(
        self,
        format: ProviderFormat,
        *,
        strict: bool = True,
        provider_tool_type: type[ProviderTool] | None = None,
        tool_behavior: TOOL_BEHAVIOR | None = None,
        use_parameters_json_schema: bool = True,
    ) -> list[dict[str, object]]:
        """Parse the function tools to a provider-specific schema."""
        from .utils import to_fnc_ctx

        return to_fnc_ctx(
            self,
            format,
            strict=strict,
            provider_tool_type=provider_tool_type,
            tool_behavior=tool_behavior,
            use_parameters_json_schema=use_parameters_json_schema,
        )


class AsyncToolset(Toolset):
    """Session-scoped toolset whose tools survive agent handoff.

    Background updates from these tools reach whichever agent is current at delivery time,
    so a ``ctx.update()`` started under agent A still completes after a handoff to agent B.
    Tools on ``Agent(tools=...)`` are instead cancelled or awaited on handoff.
    ``tool_handling`` overrides the agent's templates for this toolset's tools.

    Example::

        @function_tool(on_duplicate="confirm")
        async def book_flight(ctx, origin: str, destination: str) -> dict:
            await ctx.update(f"Looking up flights {origin} to {destination}...")
            flights = await search(origin, destination)
            await ctx.update(f"Found {len(flights)}, picking the best...")
            return await book_best(flights)

        session = VoiceSession(tools=[AsyncToolset(id="booking", tools=[book_flight])])
    """

    def __init__(
        self,
        *,
        id: str,
        tools: Sequence[Tool] | None = None,
        tool_handling: ToolHandlingOptions | None = None,
    ) -> None:
        super().__init__(id=id, tools=tools)
        self._tool_handling = tool_handling


class _FilteredToolset(AsyncToolset):
    def __init__(self, inner: Toolset, predicate: Callable[[Tool], bool]) -> None:
        handling = inner._tool_handling if isinstance(inner, AsyncToolset) else None
        super().__init__(id=inner.id, tool_handling=handling)
        self._inner = inner
        self._predicate = predicate
        self._views: dict[int, tuple[Toolset, _FilteredToolset]] = {}

    @property
    def tools(self) -> Sequence[Tool | Toolset]:
        kept: list[Tool | Toolset] = []
        for tool in self._inner.tools:
            if isinstance(tool, Toolset):
                cached = self._views.get(id(tool))
                if cached is None or cached[0] is not tool:
                    cached = self._views[id(tool)] = (tool, _FilteredToolset(tool, self._predicate))
                kept.append(cached[1])
            elif self._predicate(tool):
                kept.append(tool)
        return kept

    def _toolset_dependencies(self) -> Sequence[Toolset]:
        return [self._inner]

    def for_run(self, ctx: RunContext[Any]) -> Toolset:
        inner = self._inner.for_run(ctx)
        if inner is self._inner:
            return self
        cached = self._views.get(id(inner))
        if cached is None or cached[0] is not inner:
            cached = self._views[id(inner)] = (inner, _FilteredToolset(inner, self._predicate))
        return cached[1]


def tools_for_run(tools: Sequence[Tool | Toolset], ctx: RunContext[Any]) -> list[Tool | Toolset]:
    """``tools`` as the run or call of ``ctx`` uses them: each toolset's ``for_run``."""
    return [tool.for_run(ctx) if isinstance(tool, Toolset) else tool for tool in tools]
