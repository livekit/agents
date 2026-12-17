"""Policy plans: the ordered steps of the procedure an agent follows, and which of them are done.

A policy says, for each situation a person can be in, which checks and fixes to work through and
when to hand the person to a human. A model that reads the whole policy on every request loses its
place in a long procedure: it offers a transfer while steps remain, or repeats one already done.
A plan keeps the procedure as data, and a tracker keeps what the call has done of it:

- ``Procedure``: a situation's steps in order, each done by the agent with one of its tools or by
  the person on their side, with the conditions the policy names for a transfer.
- ``write_plan``: the tool the delegate agent calls itself when it starts a procedure from the
  policy, before its first step. The agent reads the policy and writes the steps; there is no
  separate model call. ``PlanProgress.plan_tool(tools)`` builds it.
- ``PlanTracker``: the active situations and, per procedure, the steps done. A step the agent does
  is done when one of its tools returns a successful result; a failed result does not count. A step
  the person does is done when the frontend records it with ``record_step`` (``person_step_tool``),
  after the person told it the result.
- ``PlanProgress``: the tracker's events in the thread's database (``agent_plan_progress``), shared
  by the frontend and its delegate the way the task ledger is.
- ``PolicyPlan``: procedures compiled ahead of time in the map format (``from_map_json``), with
  follow-ups that fire on a tool's result.

``TaskLedger(store, plans=True)`` shows the active procedure in the frontend's note and in
``plan_note()`` for the delegate's request; ``ApprovalCheck(policy_context=...)`` gives a checked
call the remaining steps and the transfer conditions.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeAlias

from ..llm import LLM, ChatContext, LLMStream, ToolError
from ..llm.tool_context import Tool, ToolChoice, function_tool
from ..log import logger
from ..storage.context import Row
from ..types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, APIConnectOptions, NotGivenOr

__all__ = [
    "PLAN_TABLE",
    "PERSON_STEP_TOOL",
    "WRITE_PLAN_TOOL",
    "WRITE_PLAN_DESCRIPTION",
    "Followup",
    "field_values",
    "PersonStepDone",
    "PlanEvent",
    "PlanProgress",
    "PlanStep",
    "PlanTracker",
    "PlanWritten",
    "PolicyPlan",
    "PolicyPlanError",
    "Procedure",
    "Situation",
    "SituationChosen",
    "ToolSucceeded",
    "TransferCondition",
    "policy_sha256",
]

PLAN_TABLE = "agent_plan_progress"
"""The table in the thread's database that holds the plan's events."""

WRITE_PLAN_TOOL = "write_plan"
PERSON_STEP_TOOL = "record_step"

WRITE_PLAN_DESCRIPTION = (
    "Write the plan for the procedure you are about to follow, from the policy. Call it once when "
    "you start a procedure the policy gives for the person's situation, before its first step, and "
    "again when the situation changes or the plan was wrong; a new plan for the same situation "
    "replaces the old one. List every step the policy gives for this situation, in the policy's "
    "order: a check or fix you do names the one tool of yours that does it (by: agent); a step the "
    "person does on their side, such as a setting on their device, has no tool (by: person). Leave "
    "out steps that are only things to say. transfer_when lists the policy's conditions for a "
    "transfer to a human in this situation, word for word. The result lists the steps that remain."
)
"""The ``write_plan`` tool's description."""

PERSON_STEP_DESCRIPTION = (
    "Record a step of the current procedure that the person did on their side, once they told you "
    "its result. Name the step as the procedure lists it. The result lists the steps that remain."
)

PLAN_NOTE_INSTRUCTIONS = (
    "Work through the remaining steps in this order. Before you offer a transfer, close the "
    "conversation or say the problem is solved, do the next remaining step: call its tool, or ask "
    "the person to do it and tell you the result. Offer a transfer only when no step remains, a "
    "transfer condition above is met, or the person asks for a human again after hearing what "
    "remains."
)

RESULT_CHARS = 4000
"""How much of a tool's result a ``ToolSucceeded`` keeps for step conditions."""

# how much of a step's quote the note shows
_QUOTE_CHARS = 160


class PolicyPlanError(ValueError):
    """A plan that cannot be used: a map of another policy, or a map that is not one."""


# --- the plan ------------------------------------------------------------------------------


@dataclass(frozen=True)
class StepCondition:
    """A step applies only when the latest successful result of ``tool`` has ``field`` at least
    the sum of ``at_least``, or equal to ``equals``."""

    tool: str
    field: str
    at_least: tuple[str, ...] = ()
    equals: str | None = None

    def holds(self, result: str) -> bool | None:
        """On a JSON result: whether it holds, ``None`` when the result does not tell."""
        try:
            data = json.loads(result)
        except (TypeError, ValueError):
            return None
        check = Followup(
            tool=self.tool,
            quote="",
            then="",
            when=FollowupCondition(self.field, self.at_least, self.equals),
        )
        return check.holds(data)

    def text(self) -> str:
        if self.equals is not None:
            return f"{self.tool} shows {self.field} = {self.equals}"
        return f"{self.tool} shows {self.field} at least {' + '.join(self.at_least) or '0'}"


@dataclass(frozen=True)
class PlanStep:
    """One step of a procedure: the agent does it with one of ``tools``, or the person does it
    on their side when ``tools`` is empty."""

    name: str
    tools: tuple[str, ...] = ()
    quote: str = ""
    """The policy's sentence for the step, when known."""
    by: Literal["agent", "person"] | None = None
    """Who does the step; ``None``: the person when ``tools`` is empty, else the agent."""
    when: StepCondition | None = None
    """The step applies only when this holds on a tool's result; ``None``: always."""
    after: tuple[str, ...] = ()
    """Steps, by name, that must be done first."""
    words: tuple[str, ...] = ()
    """A few words that name the step when it is said (``PlanTracker.heard``)."""

    @property
    def by_person(self) -> bool:
        return self.by == "person" if self.by is not None else not self.tools


@dataclass(frozen=True)
class TransferCondition:
    """A condition under which the policy says to transfer instead of going on."""

    quote: str
    words: tuple[str, ...] = ()


@dataclass(frozen=True)
class FollowupCondition:
    """``field`` at least the sum of ``at_least``, or ``field`` equal to ``equals``."""

    field: str
    at_least: tuple[str, ...] = ()
    equals: str | None = None


def _text(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value).strip().lower()


def field_values(record: Mapping[str, Any], path: str) -> list[Any]:
    """The values at a dotted field path of a record: ``a.b`` reads ``b`` of the object ``a``, or of
    each object in the list ``a``. Empty when the path is absent."""
    found: list[Any] = [record]
    for part in path.split("."):
        nxt: list[Any] = []
        for value in found:
            items = value if isinstance(value, list) else [value]
            nxt += [item[part] for item in items if isinstance(item, dict) and part in item]
        found = nxt
        if not found:
            return []
    return found


@dataclass(frozen=True)
class Followup:
    """A next step the policy ties to a tool's result."""

    tool: str
    quote: str
    then: str
    """A tool for the agent to call, or what the person does on their side."""
    by: Literal["agent", "person"] = "agent"
    when: FollowupCondition | None = None
    """The condition bound to result fields. ``None`` with no ``phrase``: the follow-up applies to
    every successful result."""
    phrase: str = ""
    """The condition in the policy's own words, until it is bound to result fields; a follow-up
    with a phrase and no binding never fires."""

    @property
    def bound(self) -> bool:
        return self.when is not None or not self.phrase

    def holds(self, result: object) -> bool | None:
        """Whether the condition holds on a decoded result; ``None`` when its fields are absent
        or the condition is not bound. A list holds when any of its records does; a field may be a
        dotted path (``plan.price``), through objects and lists."""
        when = self.when
        if when is None:
            return None if self.phrase else True
        if isinstance(result, list):
            verdicts = [self.holds(item) for item in result]
            known = [v for v in verdicts if v is not None]
            return any(known) if known else None
        if not isinstance(result, dict):
            return None
        values = field_values(result, when.field)
        if not values:
            return None
        if when.equals is not None:
            wanted = when.equals.strip().lower()
            return any(_text(value) == wanted for value in values)
        limits = [field_values(result, name) for name in when.at_least]
        if any(not found for found in limits):
            return None
        try:
            limit = sum(float(found[0] or 0) for found in limits)
            return any(float(value) >= limit for value in values if value is not None)
        except (TypeError, ValueError):
            return None

    def text(self) -> str:
        if self.by == "person":
            action = f"the person does this on their side: {self.then}"
        else:
            action = f"call {self.then}"
        return f'Policy follow-up: "{self.quote}" Next: {action}.'


@dataclass(frozen=True)
class Procedure:
    """A situation's steps in order, the facts to ask first, and the policy's conditions for a
    transfer."""

    situation: str
    steps: tuple[PlanStep, ...] = ()
    ask_first: tuple[str, ...] = ()
    transfer_when: tuple[TransferCondition, ...] = ()
    requires: tuple[str, ...] = ()
    """Situations whose steps the policy says come first."""


@dataclass(frozen=True)
class Situation:
    heading: str
    phrases: tuple[str, ...] = ()


@dataclass(frozen=True)
class PolicyPlan:
    """Procedures prepared ahead of time for one policy, in the map format."""

    policy_sha256: str = ""
    tool_names: tuple[str, ...] = ()
    situations: tuple[Situation, ...] = ()
    procedures: tuple[Procedure, ...] = ()
    followups: tuple[Followup, ...] = ()
    transfer_sentences: tuple[str, ...] = ()
    """Every sentence of the policy about transfers, word for word."""
    digest: tuple[str, ...] = ()
    model: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict, compare=False)
    """Map keys this type does not read; ``to_map_json`` writes them back."""

    def procedure(self, situation: str) -> Procedure | None:
        return next((p for p in self.procedures if p.situation == situation), None)

    def situation_for(self, label: str) -> str | None:
        """The plan's situation a label names: the label itself, or the last part of a heading
        path (``"A > B > C"``) that is a situation, compared without case or extra spaces."""
        known = {_fold(p.situation): p.situation for p in self.procedures}
        known.update({_fold(s.heading): s.heading for s in self.situations if s.heading})
        for part in reversed([label, *label.split(" > ")]):
            found = known.get(_fold(part))
            if found is not None and self.procedure(found) is not None:
                return found
        return None

    def followups_for(self, tool: str, result: str) -> list[str]:
        """The follow-up texts for ``tool`` whose conditions hold on its JSON ``result``; a
        follow-up whose fields the result lacks says nothing."""
        mine = [f for f in self.followups if f.tool == tool]
        if not mine:
            return []
        try:
            data = json.loads(result)
        except (TypeError, ValueError):
            return []
        return [f.text() for f in mine if f.holds(data) is True]

    @classmethod
    def from_map_json(
        cls, source: str | bytes | Path | Mapping[str, Any], *, policy: str | None = None
    ) -> PolicyPlan:
        """A plan from a compiled policy map: a path, its JSON text, or the decoded object.

        With ``policy``, the map must be of that policy: its ``policy_sha256`` is the policy's, or
        the policy appears at the end of ``policy`` from the start of one of its lines (a prompt
        that wraps the policy after its own instructions). Steps, questions, transfer conditions
        and follow-ups whose quotes the policy does not hold are left out. Raises
        ``PolicyPlanError`` for a map of another policy.
        """
        if isinstance(source, Path):
            data: object = json.loads(source.read_text())
        elif isinstance(source, str | bytes):
            data = json.loads(source)
        else:
            data = dict(source)
        if not isinstance(data, dict):
            raise PolicyPlanError("a policy map is a JSON object")
        sha = str(data.get("policy_sha256") or "")
        flat: str | None = None
        if policy is not None:
            found = _policy_in(policy, sha)
            if found is None:
                raise PolicyPlanError("the map was compiled from another policy")
            flat = _normalised(found)

        def said(quote: object) -> bool:
            return (
                isinstance(quote, str)
                and bool(quote)
                and (flat is None or _normalised(quote) in flat)
            )

        procedures = []
        for item in _dicts(data.get("procedures")):
            steps = tuple(
                PlanStep(
                    name=str(step.get("name") or "").strip(),
                    tools=tuple(str(t) for t in step.get("agent_tools") or []),
                    quote=str(step.get("quote") or "").strip(),
                    words=tuple(str(w) for w in step.get("words") or []),
                    when=_condition(step.get("if")),
                    after=tuple(str(a) for a in step.get("after") or []),
                )
                for step in _dicts(item.get("steps"))
                if step.get("name") and said(step.get("quote"))
            )
            procedures.append(
                Procedure(
                    situation=str(item.get("situation") or ""),
                    steps=steps,
                    ask_first=tuple(str(q) for q in item.get("ask_first") or [] if said(q)),
                    transfer_when=tuple(
                        TransferCondition(
                            str(e["quote"]), tuple(str(w) for w in e.get("words") or [])
                        )
                        for e in _dicts(item.get("escalate"))
                        if said(e.get("quote"))
                    ),
                    requires=tuple(str(r) for r in item.get("requires") or []),
                )
            )
        followups = []
        for item in _dicts(data.get("followups")):
            if not said(item.get("quote")) or not item.get("tool") or not item.get("then"):
                continue
            cond = item.get("if")
            when = None
            if isinstance(cond, dict) and cond.get("field"):
                equals = cond.get("equals")
                when = FollowupCondition(
                    field=str(cond["field"]),
                    at_least=tuple(str(f) for f in cond.get("at_least") or []),
                    equals=(
                        ("true" if equals else "false")
                        if isinstance(equals, bool)
                        else str(equals)
                        if isinstance(equals, str | int | float)
                        else None
                    ),
                )
            phrase = item.get("when")
            followups.append(
                Followup(
                    tool=str(item["tool"]),
                    quote=str(item["quote"]),
                    then=str(item["then"]),
                    by="person" if item.get("who") in ("caller", "person") else "agent",
                    when=when,
                    phrase=phrase.strip() if isinstance(phrase, str) else "",
                )
            )
        known = {
            "procedures", "followups", "situations", "handoff", "digest", "tool_names",
            "policy_sha256", "model",
        }  # fmt: skip
        return cls(
            policy_sha256=sha,
            tool_names=tuple(str(t) for t in data.get("tool_names") or []),
            situations=tuple(
                Situation(
                    str(s.get("heading") or ""), tuple(str(p) for p in s.get("phrases") or [])
                )
                for s in _dicts(data.get("situations"))
            ),
            procedures=tuple(procedures),
            followups=tuple(followups),
            transfer_sentences=tuple(str(h) for h in data.get("handoff") or [] if said(h)),
            digest=tuple(str(d) for d in data.get("digest") or []),
            model=str(data.get("model") or ""),
            extra={k: v for k, v in data.items() if k not in known},
        )

    def to_map_json(self) -> dict[str, Any]:
        """The plan in the map format ``from_map_json`` reads."""
        return {
            **self.extra,
            "situations": [
                {"heading": s.heading, "phrases": list(s.phrases)} for s in self.situations
            ],
            "handoff": list(self.transfer_sentences),
            "digest": list(self.digest),
            "procedures": [_procedure_json(p) for p in self.procedures],
            "followups": [_followup_json(f) for f in self.followups],
            "tool_names": list(self.tool_names),
            "policy_sha256": self.policy_sha256,
            "model": self.model,
        }


def _procedure_json(procedure: Procedure) -> dict[str, Any]:
    return {
        "situation": procedure.situation,
        "ask_first": list(procedure.ask_first),
        "steps": [
            {
                "name": s.name,
                "quote": s.quote,
                "agent_tools": list(s.tools),
                "words": list(s.words),
                **({"by": s.by} if s.by is not None else {}),
                **({"if": _condition_json(s.when)} if s.when is not None else {}),
                **({"after": list(s.after)} if s.after else {}),
            }
            for s in procedure.steps
        ],
        "escalate": [{"quote": c.quote, "words": list(c.words)} for c in procedure.transfer_when],
        "requires": list(procedure.requires),
    }


def _followup_json(followup: Followup) -> dict[str, Any]:
    when = followup.when
    cond: dict[str, Any] | None = None
    if when is not None:
        cond = {"field": when.field}
        if when.equals is not None:
            cond["equals"] = when.equals
        else:
            cond["at_least"] = list(when.at_least)
    return {
        "tool": followup.tool,
        "quote": followup.quote,
        "if": cond,
        "then": followup.then,
        "who": "caller" if followup.by == "person" else "agent",
        **({"when": followup.phrase} if followup.phrase else {}),
    }


def _procedure_from_json(data: Mapping[str, Any]) -> Procedure:
    return Procedure(
        situation=str(data.get("situation") or ""),
        steps=tuple(
            PlanStep(
                name=str(s.get("name") or ""),
                tools=tuple(str(t) for t in s.get("agent_tools") or []),
                quote=str(s.get("quote") or ""),
                by="person"
                if s.get("by") == "person"
                else "agent"
                if s.get("by") == "agent"
                else None,
                when=_condition(s.get("if")),
                after=tuple(str(a) for a in s.get("after") or []),
            )
            for s in _dicts(data.get("steps"))
        ),
        ask_first=tuple(str(q) for q in data.get("ask_first") or []),
        transfer_when=tuple(
            TransferCondition(
                str(e.get("quote") or ""), tuple(str(w) for w in e.get("words") or [])
            )
            for e in _dicts(data.get("escalate"))
        ),
        requires=tuple(str(r) for r in data.get("requires") or []),
    )


def _condition(value: object) -> StepCondition | None:
    """A step's ``if`` in the map format: ``{"tool", "field", "at_least": [...]}`` or with
    ``"equals"``; anything else is no condition."""
    if not isinstance(value, dict) or not value.get("tool") or not value.get("field"):
        return None
    equals = value.get("equals")
    at_least = value.get("at_least")
    if equals is None and not isinstance(at_least, list):
        return None
    return StepCondition(
        tool=str(value["tool"]),
        field=str(value["field"]),
        at_least=tuple(str(f) for f in at_least or []),
        equals=None if equals is None else str(equals),
    )


def _condition_json(condition: StepCondition) -> dict[str, Any]:
    out: dict[str, Any] = {"tool": condition.tool, "field": condition.field}
    if condition.equals is not None:
        out["equals"] = condition.equals
    else:
        out["at_least"] = list(condition.at_least)
    return out


def _dicts(value: object) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _fold(text: str) -> str:
    return " ".join(text.replace("...", " ").split()).casefold()


def _normalised(text: str) -> str:
    """Whitespace collapsed and markdown emphasis removed, for matching a quote to the policy."""
    return " ".join(re.sub(r"[*_`]", "", text).split())


def policy_sha256(policy: str) -> str:
    return hashlib.sha256(policy.encode()).hexdigest()


def _policy_in(text: str, sha: str) -> str | None:
    """The policy whose digest is ``sha``: ``text`` itself, or its end from the start of a line,
    with or without one trailing newline (a template may strip it)."""
    if not sha:
        return None
    starts = [0] + [i + 1 for i, ch in enumerate(text) if ch == "\n"]
    for start in starts:
        tail = text[start:]
        for candidate in (tail, tail + "\n"):
            if policy_sha256(candidate) == sha:
                return candidate
    return None


# --- the tracker -----------------------------------------------------------------------------


@dataclass(frozen=True)
class SituationChosen:
    """The conversation is in ``situation`` now."""

    situation: str


@dataclass(frozen=True)
class PlanWritten:
    """The agent wrote the plan for a situation; it replaces an earlier plan for the same one."""

    procedure: Procedure


@dataclass(frozen=True)
class ToolSucceeded:
    """A tool returned a successful result; ``result`` is its text, cut to ``RESULT_CHARS``, for
    the steps whose conditions read it."""

    tool: str
    result: str = field(default="", compare=False)


@dataclass(frozen=True)
class PersonStepDone:
    """The person did a step of ``situation`` on their side, as the frontend heard."""

    situation: str
    step: str


PlanEvent: TypeAlias = SituationChosen | PlanWritten | ToolSucceeded | PersonStepDone
"""What changes a tracker; ``PlanTracker.apply`` takes one."""


class PlanTracker:
    """The procedures a conversation follows and the steps it has done, from its events.

    A procedure is the last one written for its situation (``PlanWritten``), else the prepared
    plan's. Its done steps are computed from every event, in order: a ``ToolSucceeded`` marks the
    first step not yet done that lists the tool in the current procedure (the last one chosen or
    written before it, with the procedures it requires), so a step of another procedure is never
    marked by work on this one; a success before any procedure was chosen counts for whichever
    is chosen, and a rewritten plan keeps what was already done. A ``PersonStepDone`` marks a
    step the person does, by name.

    A step with a condition (``PlanStep.when``) applies only when the latest successful result of
    its tool satisfies it: it is not remaining when the result rules it out, and it is listed as
    conditional while no result tells.
    """

    def __init__(self, plan: PolicyPlan | None = None, events: Iterable[PlanEvent] = ()) -> None:
        self.plan = plan
        self._events: list[PlanEvent] = list(events)

    @property
    def events(self) -> list[PlanEvent]:
        return list(self._events)

    def apply(self, event: PlanEvent) -> None:
        self._events.append(event)

    def procedure(self, situation: str) -> Procedure | None:
        for event in reversed(self._events):
            if isinstance(event, PlanWritten) and event.procedure.situation == situation:
                return event.procedure
        return self.plan.procedure(situation) if self.plan is not None else None

    @property
    def active(self) -> list[str]:
        """The situations chosen or planned, most recent first."""
        found: list[str] = []
        for event in reversed(self._events):
            if isinstance(event, SituationChosen):
                name = event.situation
            elif isinstance(event, PlanWritten):
                name = event.procedure.situation
            else:
                continue
            if name not in found:
                found.append(name)
        return found

    def chain(self, situation: str) -> list[Procedure]:
        """The situation's procedure after those it requires, each once."""
        out: list[Procedure] = []

        def visit(name: str, seen: frozenset[str]) -> None:
            procedure = self.procedure(name)
            if procedure is None or name in seen:
                return
            for required in procedure.requires:
                visit(required, seen | {name})
            if procedure not in out:
                out.append(procedure)

        visit(situation, frozenset())
        return out

    def _done(self, procedure: Procedure) -> set[int]:
        return self._marks().get(procedure.situation, set())

    def _marks(self) -> dict[str, set[int]]:
        """The done steps of every procedure, by situation, from the events in order.

        A ``ToolSucceeded`` marks one step: the first step not yet done that lists the tool,
        across the current procedure's chain in order (the procedures it requires first), so one
        lookup never marks two steps. Before any procedure is current, it marks one step in each
        procedure. A ``PersonStepDone`` marks the person's step of that name."""
        marks: dict[str, set[int]] = {}
        current: str | None = None
        for event in self._events:
            if isinstance(event, SituationChosen | PlanWritten):
                name = (
                    event.situation
                    if isinstance(event, SituationChosen)
                    else event.procedure.situation
                )
                # a situation with no procedure leaves the current one current
                if self.procedure(name) is not None:
                    current = name
            elif isinstance(event, ToolSucceeded):
                procedures = self.chain(current) if current is not None else self._all_procedures()
                for procedure in procedures:
                    done = marks.setdefault(procedure.situation, set())
                    at = next(
                        (
                            n
                            for n, st in enumerate(procedure.steps)
                            if n not in done and event.tool in st.tools
                        ),
                        None,
                    )
                    if at is not None:
                        done.add(at)
                        if current is not None:
                            break
            elif isinstance(event, PersonStepDone):
                owner = self.procedure(event.situation)
                if owner is None:
                    continue
                done = marks.setdefault(owner.situation, set())
                for at, step in enumerate(owner.steps):
                    if step.by_person and _fold(step.name) == _fold(event.step):
                        done.add(at)
        return marks

    def _all_procedures(self) -> list[Procedure]:
        found: list[Procedure] = []
        names = [p.situation for p in self.plan.procedures] if self.plan is not None else []
        names += [e.procedure.situation for e in self._events if isinstance(e, PlanWritten)]
        for name in dict.fromkeys(names):
            procedure = self.procedure(name)
            if procedure is not None:
                found.append(procedure)
        return found

    @property
    def current(self) -> str | None:
        """The most recent active situation that has a procedure."""
        return next((name for name in self.active if self.procedure(name) is not None), None)

    def next_steps(self, situation: str | None = None, count: int = 2) -> list[PlanStep]:
        """The next ``count`` remaining steps of ``situation`` (the current one by default), in
        order: steps a result ruled out are left out."""
        name = situation or self.current
        return self.remaining(name)[:count] if name else []

    def heard(self, text: str) -> list[PersonStepDone]:
        """The person's steps of the current procedure's chain that ``text`` (what was said in the
        conversation) shows were done or tried: every word of the step (its ``words``, else its
        name's words of four letters or more) appears in the text. Returns the events to record;
        it records nothing itself."""
        name = self.current
        if name is None:
            return []
        said = {w[:5] for w in re.findall(r"[a-z0-9]+", text.lower())}
        found: list[PersonStepDone] = []
        for procedure in self.chain(name):
            done = self._done(procedure)
            for at, step in enumerate(procedure.steps):
                if at in done or not step.by_person:
                    continue
                words = [
                    w
                    for w in (step.words or tuple(re.findall(r"[a-z0-9]+", step.name.lower())))
                    if len(w) >= 4
                ]
                if words and all(w[:5] in said for w in words):
                    found.append(PersonStepDone(procedure.situation, step.name))
        return found

    def handoff_hold(self) -> str | None:
        """What a transfer is told while the current procedure has steps that certainly remain:
        the next steps and the transfer conditions; ``None`` when nothing remains."""
        name = self.current
        if name is None:
            return None
        left = [step for step in self.remaining(name) if self.applies(step) is True]
        if not left:
            return None
        lines = [
            f"NOT DONE: the procedure for {name} still has steps before a transfer. Do the next "
            "step now: ask the person to do it when it is theirs, or run its tool."
        ]
        lines += [_step_line(step) for step in left[:3]]
        conditions = self.transfer_conditions()
        if conditions:
            lines.append("Transfer now only if one of these holds:")
            lines += [f"- {c}" for c in conditions]
        lines.append(
            "If the person asks for a person again after hearing what remains, call the transfer again."
        )
        return "\n".join(lines)

    def done(self, situation: str) -> list[PlanStep]:
        out = []
        for procedure in self.chain(situation):
            marked = self._done(procedure)
            out += [step for at, step in enumerate(procedure.steps) if at in marked]
        return out

    def remaining(self, situation: str) -> list[PlanStep]:
        """The steps not done, in order: those of the procedures it requires first. A step whose
        condition a result ruled out is left out."""
        out = []
        for procedure in self.chain(situation):
            marked = self._done(procedure)
            out += [
                step
                for at, step in enumerate(procedure.steps)
                if at not in marked and self.applies(step) is not False
            ]
        return out

    def applies(self, step: PlanStep) -> bool | None:
        """Whether a step applies: ``True`` without a condition or when the latest result of its
        tool satisfies it, ``False`` when that result rules it out, ``None`` while no result of
        the tool tells."""
        condition = step.when
        if condition is None:
            return True
        for event in reversed(self._events):
            if isinstance(event, ToolSucceeded) and event.tool == condition.tool and event.result:
                return condition.holds(event.result)
        return None

    def tool_result(self, tool: str, *, ok: bool, result: str = "") -> ToolSucceeded | None:
        """Record a tool's result; a failed one changes nothing. Returns the event to persist."""
        if not ok:
            return None
        event = ToolSucceeded(tool, result[:RESULT_CHARS])
        self.apply(event)
        return event

    def person_done(self, step: str, situation: str | None = None) -> PersonStepDone | None:
        """Record a step the person did: the remaining step without a tool whose name matches
        ``step``, of ``situation`` or of the active situations, most recent first. The name
        matches exactly, else closely: the one remaining step sharing the most of its words with
        ``step`` (at least half of the shorter name's words). ``None`` when no step matches."""
        candidates: list[tuple[str, PlanStep]] = []
        for name in [situation] if situation else self.active:
            for procedure in self.chain(name):
                marked = self._done(procedure)
                for at, planned in enumerate(procedure.steps):
                    if at not in marked and planned.by_person:
                        candidates.append((procedure.situation, planned))
        exact = next((c for c in candidates if _fold(c[1].name) == _fold(step)), None)
        chosen = exact or _closest(step, candidates)
        if chosen is None:
            return None
        event = PersonStepDone(chosen[0], chosen[1].name)
        self.apply(event)
        return event

    def person_steps(self) -> list[PlanStep]:
        """The current procedure's remaining steps the person does themselves, in order."""
        name = self.current
        return [s for s in self.remaining(name) if s.by_person] if name else []

    def confirmed(self, turns: Sequence[tuple[str, str]]) -> list[PersonStepDone]:
        """The person's steps their own turns confirm, from a conversation in order (``(role,
        text)``, role ``user`` for the person, ``assistant`` for the agent). A step counts only
        when an agent turn asked for it (named its words) and a later turn of the person, before
        the agent moves on to ask for another step, names the step's object (shares one of its
        words) and reports rather than asks (``_reports``). The agent's own words never count.
        Returns the events to record; it records nothing itself."""
        name = self.current
        if name is None:
            return []
        open_steps = [
            (procedure.situation, step)
            for procedure in self.chain(name)
            for at, step in enumerate(procedure.steps)
            if step.by_person and at not in self._done(procedure)
        ]
        found: dict[tuple[str, str], PersonStepDone] = {}
        asked: list[tuple[str, PlanStep]] = []
        for role, text in turns:
            words = _stems(text)
            if role != "user":
                named = [
                    (sit, st) for sit, st in open_steps if _step_words(st) and _asks_for(st, words)
                ]
                if named:
                    asked = named
                continue
            if not asked or not _reports(text):
                continue
            for situation, step in asked:
                if _step_words(step) & words:
                    found.setdefault((situation, step.name), PersonStepDone(situation, step.name))
        return list(found.values())

    def transfer_conditions(self) -> list[str]:
        """The transfer conditions of the active procedures, then the policy's sentences about
        transfers, each once."""
        found: dict[str, None] = {}
        for name in self.active:
            for procedure in self.chain(name):
                for condition in procedure.transfer_when:
                    found.setdefault(condition.quote, None)
        if self.plan is not None:
            for sentence in self.plan.transfer_sentences:
                found.setdefault(sentence, None)
        return list(found)

    def _planned(self) -> list[str]:
        return [name for name in self.active if self.chain(name)]

    def approval_context(self) -> str:
        """What a checked call reads: per active procedure, the steps done and those remaining,
        then the transfer conditions."""
        lines: list[str] = []
        for name in self._planned():
            lines.append(f"Procedure: {name}")
            done = self.done(name)
            lines.append("Done:")
            lines += [f"- {step.name}" for step in done] or ["(none)"]
            lines.append("Remaining, in order:")
            lines += [_step_line(step) for step in self.remaining(name)] or ["(none)"]
            lines.append("")
        if not lines:
            lines = ["No procedure has been planned for this conversation.", ""]
        conditions = self.transfer_conditions()
        if conditions:
            lines.append("Conditions the policy names for a transfer:")
            lines += [f"- {c}" for c in conditions]
        return "\n".join(lines).strip()

    def render(self, *, person_tool: str | None = None) -> str:
        """The note on a request: each active procedure with its done and remaining steps, the
        transfer conditions and how to proceed. Empty when nothing is planned."""
        planned = self._planned()
        if not planned:
            return ""
        lines = ["Procedure in progress (from the policy plan):"]
        for name in planned:
            lines.append(f"[{name}]")
            done = self.done(name)
            if done:
                lines.append("Done: " + "; ".join(step.name for step in done))
            remaining = self.remaining(name)
            if remaining:
                lines.append(f"Next step: {_step_line(remaining[0])[2:]}")
                lines.append("Remaining, in order:")
                lines += [f"{n}. {_step_line(step)[2:]}" for n, step in enumerate(remaining, 1)]
            else:
                lines.append("Every step is done.")
        conditions = self.transfer_conditions()
        if conditions:
            lines.append("Transfer conditions:")
            lines += [f"- {c}" for c in conditions]
        lines.append(PLAN_NOTE_INSTRUCTIONS)
        if person_tool:
            own = self.person_steps()
            if own:
                lines.append(
                    "Steps the caller does themselves: " + "; ".join(s.name for s in own) + "."
                )
            lines.append(
                f"When the caller tells you they did one of these, call {person_tool} with its "
                "name before you reply."
            )
        return "\n".join(lines)


def _stems(text: str) -> set[str]:
    """Word stems of ``text``: lowercase words of three letters or more, cut to five letters."""
    return {w[:5] for w in re.findall(r"[^\W_]+", text.lower()) if len(w) >= 3}


def _step_words(step: PlanStep) -> set[str]:
    """The stems that name a step: its map words, else its name's words."""
    return _stems(" ".join(step.words)) if step.words else _stems(step.name)


def _asks_for(step: PlanStep, said: set[str]) -> bool:
    """An agent turn asks for ``step`` when it names at least half of the step's words."""
    own = _step_words(step)
    return bool(own) and len(own & said) * 2 >= len(own)


def _reports(text: str) -> bool:
    """Whether a person's turn reports (a result, a state, that something was done) rather than
    asks. The one language-dependent check of ``PlanTracker.confirmed``: a turn whose last
    sentence ends in a question mark asks."""
    stripped = text.strip()
    return bool(stripped) and not stripped.endswith(("?", "？", "¿"))


def _closest(name: str, candidates: Sequence[tuple[str, PlanStep]]) -> tuple[str, PlanStep] | None:
    """The candidate whose name shares the most stems with ``name``, at least half of the shorter
    name's; ``None`` when none does or two tie."""
    wanted = _stems(name)
    scored = []
    for situation, step in candidates:
        own = _stems(step.name)
        shared = len(own & wanted)
        if own and wanted and shared * 2 >= min(len(own), len(wanted)):
            scored.append((shared, situation, step))
    scored.sort(key=lambda item: -item[0])
    if not scored or (len(scored) > 1 and scored[0][0] == scored[1][0]):
        return None
    return scored[0][1], scored[0][2]


def _step_line(step: PlanStep) -> str:
    if step.by_person:
        how = "the person does this on their side"
    elif step.tools:
        how = "tool: " + ", ".join(step.tools)
    else:
        how = "the agent does this; no tool result marks it done"
    if step.when is not None:
        how += f"; only if {step.when.text()}"
    if step.after:
        how += "; after " + ", ".join(step.after)
    quote = f' — "{step.quote[:_QUOTE_CHARS]}"' if step.quote else ""
    return f"- {step.name} ({how}){quote}"


# --- shared progress -------------------------------------------------------------------------

_CREATE = (
    f"CREATE TABLE IF NOT EXISTS {PLAN_TABLE} ("
    "event_id TEXT PRIMARY KEY, at REAL NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL)"
)
_INSERT = f"INSERT INTO {PLAN_TABLE} (event_id, at, kind, body) VALUES (?, ?, ?, ?)"
_SELECT = f"SELECT kind, body FROM {PLAN_TABLE} ORDER BY at, rowid"


def _event_row(event: PlanEvent) -> tuple[str, str]:
    if isinstance(event, SituationChosen):
        return "situation", json.dumps({"situation": event.situation})
    if isinstance(event, PlanWritten):
        return "plan", json.dumps(_procedure_json(event.procedure))
    if isinstance(event, ToolSucceeded):
        return "tool", json.dumps({"tool": event.tool, "result": event.result[:RESULT_CHARS]})
    return "person", json.dumps({"situation": event.situation, "step": event.step})


def _event(row: Row) -> PlanEvent | None:
    kind = str(row[0])
    try:
        body = json.loads(str(row[1]))
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    if kind == "situation":
        return SituationChosen(str(body.get("situation") or ""))
    if kind == "plan":
        return PlanWritten(_procedure_from_json(body))
    if kind == "tool":
        return ToolSucceeded(str(body.get("tool") or ""), str(body.get("result") or ""))
    if kind == "person":
        return PersonStepDone(str(body.get("situation") or ""), str(body.get("step") or ""))
    return None


OnPlanChange: TypeAlias = Callable[[PlanEvent, PlanTracker], None]


class PlanProgress:
    """A conversation's plan events in its thread's database, and the tracker built from them.

    Every side of the thread appends to the same table, each event in its own independent
    transaction, so an event outlives the turn that recorded it. ``load`` reads every event;
    ``record`` appends one and applies it to ``tracker``. ``plan`` is the prepared plan, or a
    function returning the latest one; ``on_change`` sees each recorded event with the tracker
    after it. With ``required``, a run whose situation (``require``) has no plan is made to
    write one: ``forcing_llm`` forces ``write_plan`` on its requests until it does.
    """

    def __init__(
        self,
        store: Any,
        plan: PolicyPlan | Callable[[], PolicyPlan | None] | None = None,
        *,
        on_change: OnPlanChange | None = None,
        required: bool = False,
    ) -> None:
        self._store = store
        self.plan_required = required
        self._plan = plan
        self._on_change = on_change
        self._table_ready = False
        self.tracker = PlanTracker(self._current_plan())
        # `require`: the situation the current run must have a plan for, and the requests this
        # object forced per situation
        self._required: str | None = None
        self._forced: dict[str, int] = {}
        self._forced_at: float | None = None

    async def require(self, situation: str) -> None:
        """Require a plan for ``situation`` in the runs that follow: while the thread has none,
        a model request through ``forcing_llm`` must call ``write_plan``, and the plan it writes
        is recorded under ``situation``. An empty situation requires nothing."""
        await self.load()
        self._required = situation.strip() or None

    @property
    def required(self) -> str | None:
        return self._required

    def needs_plan(self) -> bool:
        """Whether the required situation has no plan yet, written or prepared."""
        required = self._required
        return required is not None and self.tracker.procedure(required) is None

    def forced_request_ms(self) -> float | None:
        """Milliseconds since the last forced request was sent; ``None`` when none was."""
        if self._forced_at is None:
            return None
        return (time.monotonic() - self._forced_at) * 1000

    def _force(self, tools: Sequence[Tool] | None, max_forced: int) -> bool:
        if not self.needs_plan() or not any(t.id == WRITE_PLAN_TOOL for t in tools or ()):
            return False
        situation = self._required
        assert situation is not None
        sent = self._forced.get(situation, 0)
        if sent >= max_forced:
            if sent == max_forced:
                logger.warning(
                    "no plan written after the forced requests; going on without one",
                    extra={"situation": situation, "forced": sent},
                )
                self._forced[situation] = sent + 1
            return False
        self._forced[situation] = sent + 1
        self._forced_at = time.monotonic()
        return True

    def forcing_llm(self, llm: LLM, *, max_forced: int = 2) -> LLM:
        """``llm`` for the agent that writes the plan: while ``require`` names a situation with no
        plan, each request that offers ``write_plan`` is sent with ``tool_choice`` forcing it, at
        most ``max_forced`` times per situation (a plan ``write_plan`` refused leaves none, so the
        next request is forced again); after that, requests go as they are and a warning is
        logged. Every other request is sent unchanged. Without ``required`` (an advisory plan),
        ``llm`` itself."""
        if not self.plan_required:
            return llm
        return _PlanForcingLLM(llm, self, max_forced)

    def _current_plan(self) -> PolicyPlan | None:
        plan = self._plan
        if plan is None or isinstance(plan, PolicyPlan):
            return plan
        return plan()

    async def _ensure_table(self) -> None:
        if self._table_ready:
            return
        async with self._store.independent_transaction() as tx:
            await tx.execute(_CREATE)
        self._table_ready = True

    async def events(self) -> list[PlanEvent]:
        """Every recorded event, oldest first."""
        await self._ensure_table()
        async with self._store.independent_transaction() as tx:
            rows = await tx.fetch(_SELECT)
        return [event for event in map(_event, rows) if event is not None]

    async def load(self) -> PlanTracker:
        """The tracker rebuilt from every recorded event and the latest plan."""
        self.tracker = PlanTracker(self._current_plan(), await self.events())
        return self.tracker

    async def record(self, event: PlanEvent, *, reload: bool = False) -> None:
        """Append ``event`` and apply it to ``tracker``; with ``reload``, rebuild ``tracker`` from
        the stored events instead, which include it."""
        await self._ensure_table()
        kind, body = _event_row(event)
        async with self._store.independent_transaction() as tx:
            await tx.execute(_INSERT, [uuid.uuid4().hex, time.time(), kind, body])
        if reload:
            await self.load()
        else:
            self.tracker.plan = self._current_plan()
            self.tracker.apply(event)
        if self._on_change is not None:
            try:
                self._on_change(event, self.tracker)
            except Exception:
                logger.exception("plan change callback failed")

    async def tool_result(self, tool: str, *, ok: bool, result: str = "") -> None:
        """Record a tool's result, with its text for step conditions; a failed one is not
        recorded."""
        if ok:
            await self.record(ToolSucceeded(tool, result[:RESULT_CHARS]))

    def plan_tool(self, tools: Iterable[str]) -> Tool:
        """The ``write_plan`` tool for the agent that follows the procedure: it records the steps
        the agent wrote. ``tools`` names the agent's tools a step may name."""
        names = sorted(set(tools))
        schema = {
            "name": WRITE_PLAN_TOOL,
            "description": WRITE_PLAN_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {
                    "situation": {
                        "type": "string",
                        "description": "The person's situation, as the policy's heading names it.",
                    },
                    "steps": {
                        "type": "array",
                        "description": "Every step of the procedure, in the policy's order.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "A few words."},
                                "tool": {
                                    "type": "string",
                                    "description": "The tool that does the step; empty when the "
                                    "person does it.",
                                },
                                "by": {"type": "string", "enum": ["agent", "person"]},
                                "if": {
                                    "type": "object",
                                    "description": "Only when the policy makes the step depend "
                                    "on a looked-up value: the tool whose result shows it, the "
                                    "result field, and at_least (fields whose sum the field must "
                                    "reach) or equals (the value it must have).",
                                    "properties": {
                                        "tool": {"type": "string"},
                                        "field": {"type": "string"},
                                        "at_least": {"type": "array", "items": {"type": "string"}},
                                        "equals": {"type": "string"},
                                    },
                                },
                                "after": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Names of steps that must be done first, "
                                    "when the policy says so.",
                                },
                            },
                            "required": ["name", "tool", "by"],
                        },
                    },
                    "transfer_when": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "The policy's conditions for a transfer here, word for word.",
                    },
                },
                "required": ["situation", "steps"],
            },
        }

        async def write_plan(raw_arguments: dict[str, object]) -> str:
            procedure = _written(raw_arguments, names)
            if self._required is not None and self.needs_plan():
                # the plan for the required situation, under the name the run gave it
                procedure = Procedure(
                    situation=self._required,
                    steps=procedure.steps,
                    transfer_when=procedure.transfer_when,
                )
            await self.record(PlanWritten(procedure))
            self._forced_at = None
            remaining = self.tracker.remaining(procedure.situation)
            listed = "\n".join(_step_line(step) for step in remaining) or "(none)"
            return f"Plan recorded for {procedure.situation}. Remaining, in order:\n{listed}"

        return function_tool(write_plan, raw_schema=schema)

    def person_step_tool(self) -> Tool:
        """The ``record_step`` tool for the agent that hears the person: it records a step the
        person did on their side."""
        schema = {
            "name": PERSON_STEP_TOOL,
            "description": PERSON_STEP_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {
                    "step": {"type": "string", "description": "The step's name, as listed."}
                },
                "required": ["step"],
            },
        }

        async def record_step(raw_arguments: dict[str, object]) -> str:
            tracker = await self.load()
            step = str(raw_arguments.get("step") or "").strip()
            open_steps = [
                s.name for name in tracker.active for s in tracker.remaining(name) if s.by_person
            ]
            event = tracker.person_done(step)
            if event is None:
                choices = ", ".join(open_steps) or "none"
                raise ToolError(
                    f"not recorded: {step!r} is not a remaining step the person does. "
                    f"Those are: {choices}."
                )
            # `person_done` applied it to the loaded tracker; `record` stores it and applies it to
            # the tracker it rebuilds from the store's events
            await self.record(event, reload=True)
            remaining = self.tracker.remaining(event.situation)
            listed = "\n".join(_step_line(s) for s in remaining) or "(none)"
            return f"Step recorded: {event.step}. Remaining, in order:\n{listed}"

        return function_tool(record_step, raw_schema=schema)


def _written(raw_arguments: Mapping[str, object], tools: Sequence[str]) -> Procedure:
    """The procedure a ``write_plan`` call wrote. It refuses only a plan without steps and a step
    naming a tool the agent does not have, with a ``ToolError`` that lists the agent's tools."""
    situation = str(raw_arguments.get("situation") or "").strip() or "current request"
    raw_steps = raw_arguments.get("steps")
    items = (
        [item for item in raw_steps if isinstance(item, dict)]
        if isinstance(raw_steps, list)
        else []
    )
    if not items:
        raise ToolError("not recorded: a plan needs at least one step.")
    steps: list[PlanStep] = []
    unknown: list[str] = []
    for n, item in enumerate(items, 1):
        tool = str(item.get("tool") or "").strip()
        name = str(item.get("name") or "").strip() or tool or f"step {n}"
        by: Literal["agent", "person"] = (
            "person"
            if item.get("by") == "person" or (not tool and item.get("by") != "agent")
            else "agent"
        )
        if tool and tool not in tools:
            unknown.append(tool)
            continue
        when = _condition(item.get("if"))
        if when is not None and when.tool not in tools:
            unknown.append(when.tool)
            continue
        raw_after = item.get("after")
        after = tuple(
            str(a).strip()
            for a in (raw_after if isinstance(raw_after, list) else [])
            if str(a).strip()
        )
        steps.append(
            PlanStep(name=name, tools=(tool,) if tool else (), by=by, when=when, after=after)
        )
    if unknown:
        raise ToolError(
            f"not recorded: {', '.join(dict.fromkeys(unknown))} is not one of your tools. "
            f"Your tools: {', '.join(tools)}."
        )
    conditions = raw_arguments.get("transfer_when")
    transfer_when = tuple(
        TransferCondition(str(c).strip())
        for c in (conditions if isinstance(conditions, list) else [])
        if str(c).strip()
    )
    return Procedure(situation=situation, steps=tuple(steps), transfer_when=transfer_when)


_FORCE_WRITE_PLAN: ToolChoice = {"type": "function", "function": {"name": WRITE_PLAN_TOOL}}


class _PlanForcingLLM(LLM):
    """The delegate's model with ``write_plan`` forced while its required plan is missing.

    An agent run has no per-request hook of its own (a voice session's ``llm_node`` is one); the
    run calls its model's ``chat`` for each request, so the model is the place to choose that
    request's ``tool_choice``.
    """

    def __init__(self, inner: LLM, progress: PlanProgress, max_forced: int) -> None:
        super().__init__()
        self._inner = inner
        self._progress = progress
        self._max_forced = max_forced

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def provider(self) -> str:
        return self._inner.provider

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> LLMStream:
        if self._progress._force(tools, self._max_forced):
            tool_choice = _FORCE_WRITE_PLAN
            logger.info(
                "plan request forced",
                extra={"situation": self._progress.required},
            )
        return self._inner.chat(
            chat_ctx=chat_ctx,
            tools=tools,
            conn_options=conn_options,
            parallel_tool_calls=parallel_tool_calls,
            tool_choice=tool_choice,
            extra_kwargs=extra_kwargs,
        )

    def _core_retries_itself(self) -> bool:
        # the wrapped model's retry policy stays the one layer that retries
        return self._inner._core_retries_itself()

    def prewarm(self, *, loop: Any = None) -> None:
        self._inner.prewarm(loop=loop)
