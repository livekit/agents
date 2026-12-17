"""Binding a follow-up's condition, written in the policy's words, to a tool's result fields.

A knowledge graph built without the field names of tool results states each follow-up's condition
as a phrase from the policy ("the line is not roaming enabled"). The first time the tool returns,
the phrase is bound to that result's fields: in code when the words decide it, else by one short
model call that sees the phrase, the tool and the result's field names with their value types,
never the values. A binding is checked against the result's fields before it is kept; a phrase
that cannot be bound stays inactive and never fires on a guess. ``FollowupBinder`` does this for
a graph and stores what it bound back on the graph's row, so later calls bind in code from the
row.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..llm import LLM, ChatContext
from ..log import logger
from ..types import APIConnectOptions

__all__ = [
    "BIND_SYSTEM",
    "Binding",
    "FollowupBinder",
    "bind_in_code",
    "bind_with_model",
    "result_field_types",
    "valid_binding",
]

_STOP = frozenset(
    "the a an is are was were be been being of to for in on at by with has have had its their his "
    "her this that it they than then and or if when does do did any all some there s".split()
)
_NEGATION = frozenset("not no isn isnt without never none false off nor".split())
# words that negate and name the opposite state at once
_OPPOSITE = {"disabled": "enabled", "inactive": "active", "unpaid": "paid", "off": "on"}
_AT_LEAST = frozenset(
    "exceed exceeds exceeded over more greater above reach reaches reached least beyond surpass "
    "surpasses surpassed".split()
)
_UNITS = frozenset("gb mb kb tb usd eur pct ms sec".split())
_WORD = re.compile(r"[A-Za-z][a-z]*|[A-Z]+(?![a-z])|\d+")
_QUOTED = re.compile(r"""['"“‘]([^'"”’]{1,40})['"”’]""")
_MIN_SCORE = 0.5


def _stem(word: str) -> str:
    word = word.lower()
    for suffix in ("ing", "ed", "age", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 2:
            return word[: -len(suffix)]
    return word


def _words(text: str) -> list[str]:
    """Lowercase words of text or a field name: snake_case, camelCase and dotted paths split."""
    return [w.lower() for w in _WORD.findall(text.replace("_", " ").replace(".", " "))]


def _tokens(words: list[str]) -> list[str]:
    return [_stem(w) for w in words if w not in _STOP]


_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _type_of(value: object) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, str):
        # many tools write numbers as text ("15.1"); a condition compares them as numbers
        return "number" if _NUMBER.fullmatch(value.strip()) else "string"
    if value is None:
        return "null"
    return "object"


def result_field_types(result: object) -> dict[str, str]:
    """The field names of a decoded JSON result with their value types (``boolean``, ``number``,
    ``string``, ``null``), never their values: top-level fields, ``parent.child`` for an object's
    scalar fields and for the scalar fields of a list's objects. A list result contributes its
    objects' fields; the first non-null value decides a field's type."""
    types: dict[str, str] = {}

    def add(name: str, value: object) -> None:
        kind = _type_of(value)
        if types.get(name) in (None, "null"):
            types[name] = kind

    for item in result if isinstance(result, list) else [result]:
        if not isinstance(item, dict):
            continue
        for key, value in item.items():
            children = value if isinstance(value, list) else [value]
            if isinstance(value, dict | list):
                for child in children:
                    if isinstance(child, dict):
                        for name, inner in child.items():
                            if not isinstance(inner, dict | list):
                                add(f"{key}.{name}", inner)
            else:
                add(str(key), value)
    return types


@dataclass(frozen=True)
class Binding:
    """A condition bound to result fields: ``field`` equal to ``equals``, or at least the sum of
    the ``at_least`` fields; ``how`` is ``code`` or ``model``."""

    field: str
    equals: str | None = None
    at_least: tuple[str, ...] = ()
    how: str = "code"

    def condition(self) -> dict[str, Any]:
        if self.equals is not None:
            return {"field": self.field, "equals": self.equals}
        return {"field": self.field, "at_least": list(self.at_least)}

    def text(self) -> str:
        if self.equals is not None:
            return f"{self.field} == {self.equals}"
        return f"{self.field} >= {' + '.join(self.at_least)}"


def valid_binding(binding: Binding, types: Mapping[str, str]) -> bool:
    """The field is one the result carries; an ``at_least`` comparison is between numbers; a
    boolean field is compared with true or false."""
    kind = types.get(binding.field)
    if kind is None:
        return False
    if binding.equals is None:
        if not binding.at_least or kind != "number":
            return False
        return all(types.get(name) == "number" for name in binding.at_least)
    if kind == "boolean":
        return binding.equals in ("true", "false")
    if kind == "number":
        try:
            float(binding.equals)
        except ValueError:
            return False
    return True


def _scores(tokens: set[str], types: Mapping[str, str], kinds: set[str]) -> list[tuple[float, str]]:
    """Each field of a kind in ``kinds``: the share of its name's words among ``tokens``, best
    first."""
    scored = []
    for name, kind in types.items():
        if kind not in kinds:
            continue
        own = [t for t in _tokens(_words(name)) if t not in _UNITS]
        if not own:
            continue
        score = sum(1 for t in own if t in tokens) / len(own)
        if score >= _MIN_SCORE:
            scored.append((score, name))
    scored.sort(key=lambda item: -item[0])
    return scored


def _best(tokens: set[str], types: Mapping[str, str], kinds: set[str]) -> str | None:
    """The one field that matches ``tokens`` best; ``None`` when none does or two tie."""
    scored = _scores(tokens, types, kinds)
    if not scored or (len(scored) > 1 and scored[1][0] == scored[0][0]):
        return None
    return scored[0][1]


def bind_in_code(phrase: str, types: Mapping[str, str], record: object = None) -> Binding | None:
    """Bind ``phrase`` to the fields in ``types`` when its words decide it; ``None`` otherwise.

    - A comparison word (exceeds, over, more than, at least, reaches) splits the phrase: the
      number field the words before it name is at least the sum of the number fields the words
      after it name fully.
    - A quoted or capitalised value equals the text field the other words name.
    - A word of the phrase that is the value of a text field in ``record`` (a status such as
      suspended) equals that field: the phrase's word is kept, not the record's value.
    - Otherwise the field the words name best: a boolean equals false when the phrase negates it
      (not, no, disabled), else true; a number equals 0 when negated.
    """
    raw = _words(phrase)
    opposite = [w for w in raw if w in _OPPOSITE]
    negated = bool(opposite) or any(w in _NEGATION for w in raw)
    words = [_OPPOSITE.get(w, w) for w in raw if w not in _NEGATION]
    tokens = _tokens(words)

    at = next(
        (i for i, t in enumerate(tokens) if t in _AT_LEAST or t in {_stem(w) for w in _AT_LEAST}),
        None,
    )
    if at is not None:
        left, right = set(tokens[:at]), set(tokens[at + 1 :])
        field = _best(left, types, {"number"})
        others = [name for score, name in _scores(right, types, {"number"}) if score == 1.0]
        others = [name for name in others if name != field]
        if field is None or not others:
            return None
        binding = Binding(field, at_least=tuple(others))
        return binding if valid_binding(binding, types) else None

    quoted = [m.group(1).strip() for m in _QUOTED.finditer(phrase)]
    # a capitalised word that does not open the phrase reads as a value
    capitals = [m.group() for m in re.finditer(r"\b[A-Z][a-zA-Z]+\b", phrase) if m.start() > 0]
    for value in quoted + capitals:
        rest = set(_tokens([w for w in words if w.lower() not in _words(value)]))
        field = _best(rest, types, {"string"})
        if field is not None:
            return Binding(field, equals=value)

    if isinstance(record, dict | list):
        from .policy_plan import field_values

        records = record if isinstance(record, list) else [record]
        matches: dict[str, str] = {}
        for name, kind in types.items():
            if kind != "string":
                continue
            for item in records:
                if not isinstance(item, dict):
                    continue
                for value in field_values(item, name):
                    if not isinstance(value, str):
                        continue
                    stem = _stem(value.strip())
                    word = next((w for w in words if _stem(w) == stem), None)
                    if word is not None:
                        matches[name] = word
        if len(matches) == 1:
            name, word = next(iter(matches.items()))
            return Binding(name, equals=word)

    field = _best(set(tokens), types, {"boolean", "number"})
    if field is None:
        return None
    if types[field] == "boolean":
        return Binding(field, equals="false" if negated else "true")
    if negated:
        return Binding(field, equals="0")
    return None


BIND_SYSTEM = (
    "You bind one condition, written in a policy's words, to the fields of a tool's JSON result. You "
    "get the condition, the tool, and each field of its result with its value type, never its value. "
    'Answer with JSON only: {"field": "<field>", "equals": <value>} or {"field": "<field>", '
    '"at_least": ["<field>", ...]} or {"none": true}. Use only the fields listed, named exactly. '
    "equals is true or false for a boolean field, a number for a number field, and for a text field "
    "the value as the condition states it. at_least means the field is at least the sum of the "
    'listed number fields. Answer {"none": true} when no listed field shows the condition.'
)


async def bind_with_model(
    phrase: str, tool: str, types: Mapping[str, str], llm: LLM, *, timeout: float = 30.0
) -> Binding | None:
    """One short model call for a phrase code could not bind: it sees the phrase, the tool and the
    field names with their types, never values. ``None`` when the answer is none, unreadable, or
    not a valid binding."""
    lines = [f"Condition: {phrase}", f"Tool: {tool}", "Result fields:"]
    lines += [f"- {name}: {kind}" for name, kind in types.items()]
    chat = ChatContext()
    chat.add_message(role="system", content=BIND_SYSTEM)
    chat.add_message(role="user", content="\n".join(lines))

    async def run() -> str:
        parts: list[str] = []
        options = APIConnectOptions(read_timeout=timeout)
        async with llm.chat(chat_ctx=chat, conn_options=options) as stream:
            async for chunk in stream:
                if chunk.delta is not None and chunk.delta.content:
                    parts.append(chunk.delta.content)
        return "".join(parts)

    try:
        text = await asyncio.wait_for(run(), timeout)
        data = json.loads(text[text.find("{") : text.rfind("}") + 1])
    except Exception as e:  # a failed call leaves the phrase unbound
        logger.warning(f"follow-up binding: the model gave no answer: {type(e).__name__}: {e}")
        return None
    if not isinstance(data, dict) or data.get("none") or not isinstance(data.get("field"), str):
        logger.info(f"follow-up binding: the model found no field for {tool} '{phrase}'")
        return None
    equals = data.get("equals")
    at_least = data.get("at_least")
    if isinstance(at_least, list) and at_least:
        binding = Binding(data["field"], at_least=tuple(str(f) for f in at_least), how="model")
    elif isinstance(equals, bool):
        binding = Binding(data["field"], equals="true" if equals else "false", how="model")
    elif isinstance(equals, int | float | str):
        binding = Binding(data["field"], equals=str(equals), how="model")
    else:
        logger.info(
            f"follow-up binding: the model's answer for {tool} '{phrase}' is no binding: {text[:200]!r}"
        )
        return None
    if not valid_binding(binding, types):
        logger.info(
            f"follow-up binding: the model's answer for {tool} '{phrase}' does not fit the result: "
            f"{binding.text()}"
        )
        return None
    return binding


LLMSource = LLM | Callable[[], LLM] | None


class FollowupBinder:
    """Binds a knowledge graph's phrase conditions as results arrive, and keeps what it bound.

    ``followups_for(tool, result)`` binds the unbound phrases of ``tool``'s follow-ups against the
    result (code first, else one call of ``llm``, once per phrase in this process), then returns
    the follow-up texts whose conditions hold. Each new binding is stored on the graph's row
    (``store``, a ``KnowledgeGraphStore``), with the version raised and how each rule was bound."""

    def __init__(self, graph: Any, *, store: Any = None, llm: LLMSource = None) -> None:
        self._graph = graph
        self._plan = graph.plan
        self._store = store
        self._llm = llm
        self._tried: set[tuple[str, str]] = set()
        self._lock = asyncio.Lock()

    @property
    def graph(self) -> Any:
        return self._graph

    @graph.setter
    def graph(self, graph: Any) -> None:
        self._graph = graph
        self._plan = graph.plan

    @property
    def plan(self) -> Any:
        return self._plan

    def _model(self) -> LLM | None:
        source = self._llm
        if source is None or isinstance(source, LLM):
            return source
        return source()

    async def followups_for(self, tool: str, result: str) -> list[str]:
        try:
            record = json.loads(result)
        except (TypeError, ValueError):
            return []
        unbound = [
            f
            for f in self.plan.followups
            if f.tool == tool and not f.bound and (tool, f.phrase) not in self._tried
        ]
        if unbound:
            await self._bind(tool, record, unbound)
        found: list[str] = self.plan.followups_for(tool, result)
        return found

    async def _bind(self, tool: str, record: object, unbound: list[Any]) -> None:
        types = result_field_types(record)
        bound: dict[str, Binding] = {}
        async with self._lock:
            for followup in unbound:
                key = (tool, followup.phrase)
                if key in self._tried:
                    continue
                binding = bind_in_code(followup.phrase, types, record)
                if binding is None and (model := self._model()) is not None:
                    self._tried.add(key)
                    binding = await bind_with_model(followup.phrase, tool, types, model)
                elif binding is None:
                    self._tried.add(key)
                if binding is None:
                    logger.info(
                        f"follow-up unresolved: {tool} '{followup.phrase}' (stays inactive)"
                    )
                    continue
                self._tried.add(key)
                bound[followup.phrase] = binding
                logger.info(
                    f"follow-up bound: {tool} '{followup.phrase}' -> {binding.text()} ({binding.how})"
                )
            if bound:
                self.graph = with_bindings(self.graph, tool, bound)
                await self._save(tool, bound)

    async def _save(self, tool: str, bound: Mapping[str, Binding]) -> None:
        store = self._store
        if store is None:
            return
        try:
            current = await store.get_for(self.graph.policy, refresh=True)
            base = (
                current
                if current is not None and current.policy == self.graph.policy
                else self.graph
            )
            await store.put(with_bindings(base, tool, bound))
        except Exception as e:  # a binding that is not stored is bound again by a later call
            logger.warning(f"follow-up bindings not stored: {type(e).__name__}: {e}")


def with_bindings(graph: Any, tool: str, bound: Mapping[str, Binding]) -> Any:
    """``graph`` (a ``KnowledgeGraph``) with ``tool``'s phrase conditions in ``bound`` bound, its
    version raised and each binding recorded in its provenance."""
    import dataclasses
    import time

    data = dict(graph.graph)
    followups = []
    for f in data.get("followups") or []:
        if (
            isinstance(f, dict)
            and f.get("tool") == tool
            and not f.get("if")
            and f.get("when") in bound
        ):
            binding = bound[f["when"]]
            f = {**f, "if": binding.condition(), "bound": binding.how}
        followups.append(f)
    provenance = dict(data.get("provenance") or {})
    provenance["version"] = int(provenance.get("version") or 1) + 1
    provenance["bindings"] = [
        *(provenance.get("bindings") or []),
        *(
            {"tool": tool, "when": phrase, "if": b.condition(), "how": b.how}
            for phrase, b in bound.items()
        ),
    ]
    data["followups"] = followups
    data["provenance"] = provenance
    return dataclasses.replace(graph, graph=data, built_at=time.time())
