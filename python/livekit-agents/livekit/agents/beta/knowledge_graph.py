"""Knowledge graphs: a policy compiled once, at deploy time, into procedures an agent follows.

A policy read whole on every request loses a small model in a long procedure. A knowledge graph is
the policy prepared ahead of time: its situations, each procedure's ordered steps with the tools
that perform them (or the person, for steps on their side), the conditions for a transfer, the
follow-ups a tool's result calls for, and its limits and tables. It is the map format
``PolicyPlan.from_map_json`` reads, so a call tracks it with ``PlanTracker`` like a written plan.

- ``build_knowledge_graph(policy, tools, llm)`` compiles it with a reasoning model in focused
  passes: an outline, one pass per situation, one per tool with follow-ups, and one for limits and
  tables. Its only inputs are the policy text and the tool schemas. Before anything is kept,
  every quoted sentence must appear word for word in the policy and every tool must exist; what
  fails is dropped and logged.
- ``KnowledgeGraphStore(database_id)`` keeps graphs in a project database (``DB_...``):
  ``put`` at deploy time, ``get_for(prompt)`` at a call's start, read only. A graph serves a call
  when the policy it was built from appears, word for word, in the call's prompt.
- ``python -m livekit.agents.beta.knowledge_graph deploy ...`` builds, validates and stores one.

Nothing here runs during a call except ``get_for``, which reads.
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..llm import LLM, ChatContext
from ..log import logger
from ..types import APIConnectOptions
from ..utils import aio
from .policy_plan import PolicyPlan, PolicyPlanError

__all__ = [
    "BUILD_REQUEST_KIND",
    "COMPILER_VERSION",
    "DEFAULT_BUILDER_MODEL",
    "DEFAULT_BUILDER_REASONING",
    "FIELDS_TABLE",
    "DelegatedBuild",
    "KnowledgeGraphBuilder",
    "MAX_BUILD_FAILURES",
    "build_request",
    "rebuild_followups",
    "result_fields_of",
    "GRAPH_TABLE",
    "DetachedBuild",
    "EnsuredGraph",
    "KnowledgeGraph",
    "KnowledgeGraphStore",
    "LEASE_TABLE",
    "LocalKnowledgeGraphs",
    "build_knowledge_graph",
    "validate_graph",
]

COMPILER_VERSION = "1"
"""Changes when the passes or their prompts change; stored with each graph."""

GRAPH_TABLE = "knowledge_graphs"

DIGEST_MAX_RULES = 8

OUTLINE_SYSTEM = (
    "You prepare a customer-service agent's policy for use during calls. You see the full policy, "
    "its section headings, and each tool's name and description. Answer with JSON only, with four "
    "keys.\n"
    '"tools": {"<tool>": ["<heading>", ...]}: for each tool, the headings of at most two sections '
    "whose rules the agent must follow when it calls that tool or acts on its result, most specific "
    "first; an empty list when no section states such rules.\n"
    '"situations": [{"heading": "<heading>", "phrases": ["...", ...]}]: the sections that tell the '
    "agent what to do when a caller describes a particular problem or request, with three to six "
    "short ways a caller might describe it in their own words. Name the section that covers the "
    "whole problem (for example the section that holds all the checks for one kind of fault), not "
    "each of its subsections.\n"
    '"handoff": ["..."]: every sentence of the policy that says when the agent may or must transfer '
    "or escalate to a human, copied word for word.\n"
    f'"digest": ["..."]: the policy\'s most important rules as at most {DIGEST_MAX_RULES} short '
    "imperative sentences, in the policy's own terms."
)

PROCEDURE_SYSTEM = (
    "You prepare one situation of a customer-service agent's policy for use during calls. You see "
    "the full policy, the situation's heading, the other situations' headings and the tool list. "
    'Answer with JSON only: {"procedure": null} when the policy gives no checks or fixes to work '
    'through for this situation, else {"procedure": {"steps": [{"name": "...", "quote": "...", '
    '"agent_tools": ["<tool>"], "words": ["..."]}], "ask_first": ["..."], "escalate": [{"quote": '
    '"...", "words": ["..."]}], "requires": ["<heading>"]}}.\n'
    "steps: every check or fix in the order the policy gives, including the steps in sections this "
    "situation refers to. name is short; quote is the policy sentence that states the step, copied "
    "word for word; agent_tools are the listed tools the agent itself calls for it (empty when the "
    "customer does it on their own device); words are two or three short lowercase words the agent "
    "would say when raising this step and no other.\n"
    "ask_first: sentences, word for word, naming facts about the customer that decide which steps "
    "apply.\n"
    "escalate: sentences, word for word, naming conditions under which the policy says to transfer "
    "instead of continuing, each with one or two lowercase words that show the condition in a tool "
    "result or the customer's words.\n"
    "requires: headings, from the list given, of other situations whose steps the policy says must "
    "work first."
)

FOLLOWUP_SYSTEM = (
    "You prepare a customer-service agent's policy for use during calls. You see the full policy and "
    'the tool list. Answer with JSON only: {"followups": [{"tool": "<tool>", "quote": "...", "when": '
    '"..." or null, "if": {"field": "...", "at_least": ["...", ...]} or {"field": "...", "equals": '
    '"<value>"} or null, "then": "...", "who": "agent" or "caller"}]}: every rule of the form "when '
    'this tool\'s result shows X, do Y" or "after this tool succeeds, Y must also happen", with the '
    "policy sentence copied word for word as quote. This includes a state that a lookup reveals and "
    "that the policy says to resolve, even when it offers the customer options (then names the "
    "listed tool for the first option the agent can carry out), and a step the customer must take on "
    "their device after an agent tool succeeds. when states the condition on the tool's result as a "
    "short phrase in the policy's own words (for example: the line is not roaming enabled; the data "
    "used exceeds the data limit), and is null when the rule applies to every successful result. if "
    "names result fields only when the tool's result fields are listed: field at least the sum of "
    "the at_least fields, or field equal to a value the policy names, with the fields named exactly "
    "as listed; otherwise if is null. then names a listed tool when who is agent, or the action the "
    "customer takes on their own device when who is caller. An empty list when the policy has no "
    "such rule."
)

LIMITS_SYSTEM = (
    "You prepare a customer-service agent's policy for use during calls. You see the full policy, "
    'the tool list and the fields of tool results. Answer with JSON only: {"limits": [{"tools": '
    '["<tool>", ...], "key": "<argument>", "quote": "..."}], "effects": [...], "requirements": '
    '[...], "tables": [{"name": "...", "row_field": "<result field>", "quote": "...", "rows": '
    '{"<value>": {"<column>": <number>, ...}}}]}.\n'
    "limits: rules that let a group of listed tools act only once on one target (for example once "
    "per account), with the argument that names the target and the policy sentence copied word for "
    "word as quote.\n"
    "tables: small tables of numbers the policy states per value of something a tool result carries "
    "(for example an allowance per customer tier and plan): row_field is that result field, rows "
    "map each value as the result would show it, in lowercase, to its numbers per column, and quote "
    "is one sentence of the table, word for word.\n"
    'effects: [{"tool": "<tool>", "key": "<argument>", "field": "<result field>", "becomes": '
    '"<value>", "quote": "..."}]: what a write sets a field of its target to (for example a '
    "status), with the value and the sentence word for word.\n"
    'requirements: [{"tool": "<tool>", "key": "<argument>", "field": "<result field>", "equals": '
    '"<value>", "quote": "..."}]: the value a field must have for a write to be allowed on its '
    "target, with the sentence word for word.\n"
    "Empty lists when the policy has none."
)


class _Complete(Protocol):
    async def __call__(self, system: str, user: str) -> str: ...


# --- the data ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class KnowledgeGraph:
    """A compiled policy and what it was built from."""

    graph: Mapping[str, Any]
    """The validated graph in the map format."""
    policy: str
    """The policy text it was built from, exactly."""
    tool_names: tuple[str, ...]
    model: str
    compiler_version: str = COMPILER_VERSION
    built_at: float = 0.0

    @property
    def policy_sha256(self) -> str:
        return hashlib.sha256(self.policy.encode()).hexdigest()

    @property
    def version(self) -> int:
        provenance = self.graph.get("provenance")
        version = provenance.get("version") if isinstance(provenance, Mapping) else None
        return version if isinstance(version, int) else 1

    @property
    def result_fields(self) -> dict[str, list[str]]:
        """The result field names the graph was built with, by tool."""
        provenance = self.graph.get("provenance")
        fields = provenance.get("result_fields") if isinstance(provenance, Mapping) else None
        if not isinstance(fields, Mapping):
            return {}
        return {str(t): [str(f) for f in v] for t, v in fields.items() if isinstance(v, list)}

    def named_tools(self) -> set[str]:
        """The tools a step or a follow-up of the graph names."""
        tools: set[str] = set()
        for procedure in _dicts(self.graph.get("procedures")):
            for step in _dicts(procedure.get("steps")):
                tools.update(str(t) for t in step.get("agent_tools") or [])
        tools.update(
            str(f.get("tool")) for f in _dicts(self.graph.get("followups")) if f.get("tool")
        )
        return tools

    @property
    def plan(self) -> PolicyPlan:
        return PolicyPlan.from_map_json(self.graph, policy=self.policy)

    def matches(self, prompt: str) -> bool:
        """Whether the policy appears word for word in ``prompt``, outer whitespace aside."""
        text = self.policy.strip()
        return bool(text) and text in prompt


# --- building ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Section:
    title: str
    level: int
    body: str


def _sections(text: str) -> list[_Section]:
    """Markdown sections; each runs to the next heading of the same or a higher level."""
    lines = text.splitlines()
    heads = []
    for at, line in enumerate(lines):
        found = re.match(r"^(#{1,6})\s+(.*\S)", line)
        if found:
            heads.append((at, len(found.group(1)), found.group(2).strip()))
    out = []
    for k, (at, level, title) in enumerate(heads):
        end = next((j for j, lvl, _ in heads[k + 1 :] if lvl <= level), len(lines))
        out.append(_Section(title, level, "\n".join(lines[at:end]).strip()))
    return out


def _tool_pairs(tools: Sequence[Mapping[str, Any]]) -> list[tuple[str, str]]:
    """``(name, description)`` of each tool schema: ``{"name", "description", ...}`` or the
    OpenAI form ``{"type": "function", "function": {...}}``."""
    pairs = []
    for schema in tools:
        inner = schema.get("function") if isinstance(schema.get("function"), Mapping) else schema
        assert isinstance(inner, Mapping)
        name = str(inner.get("name") or "")
        if name:
            pairs.append((name, str(inner.get("description") or "")))
    return pairs


def _request(
    sections: list[_Section],
    tools: list[tuple[str, str]],
    policy: str,
    result_fields: Mapping[str, Sequence[str]] | None = None,
) -> str:
    lines = ["# Policy", policy, "", "# Section headings"]
    lines += [f"- [{'#' * s.level}] {s.title}" for s in sections]
    lines.append("\n# Tools")
    lines += [f"- {name}: {description[:240]}" for name, description in tools]
    if result_fields:
        lines.append("\n# Tool results (the fields each tool's JSON result carries)")
        lines += [
            f"- {name}: {', '.join(fields)}" for name, fields in result_fields.items() if fields
        ]
    return "\n".join(lines)


MAX_FIELDS_PER_TOOL = 80
"""How many result field names are kept per tool."""


def result_fields_of(result: str) -> list[str]:
    """The field names of a tool's JSON result, never its values: top-level keys of an object (or
    of each object in a list), and ``parent.child`` for an object's scalar fields; a field holding
    a list of objects adds its items' scalar fields as ``parent.child``. Empty when the result is
    not JSON."""
    try:
        data = json.loads(result)
    except (TypeError, ValueError):
        return []
    found: dict[str, None] = {}
    for item in data if isinstance(data, list) else [data]:
        if not isinstance(item, dict):
            continue
        for key, value in item.items():
            if isinstance(value, dict):
                for child, inner in value.items():
                    if not isinstance(inner, dict | list):
                        found.setdefault(f"{key}.{child}", None)
            elif isinstance(value, list):
                for element in value:
                    if isinstance(element, dict):
                        for child, inner in element.items():
                            if not isinstance(inner, dict | list):
                                found.setdefault(f"{key}.{child}", None)
            else:
                found.setdefault(str(key), None)
    return list(found)[:MAX_FIELDS_PER_TOOL]


def _json_object(raw: str) -> dict[str, Any]:
    data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    return data


def _strings(value: object) -> list[str]:
    return [str(v).strip() for v in value if str(v).strip()] if isinstance(value, list) else []


def _dicts(value: object) -> list[dict[str, Any]]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _parse(raw: Mapping[str, Any], sections: list[_Section], names: set[str]) -> dict[str, Any]:
    """The passes' answers in the map format: known headings and tools only."""
    titles = {s.title for s in sections}
    tool_map = raw.get("tools")
    mapping = {
        name: [t for t in heads if t in titles][:2]
        for name, heads in (tool_map.items() if isinstance(tool_map, dict) else [])
        if name in names and isinstance(heads, list)
    }
    situations = [
        {"heading": item["heading"], "phrases": _strings(item.get("phrases"))}
        for item in _dicts(raw.get("situations"))
        if item.get("heading") in titles
    ]
    situation_titles = {s["heading"] for s in situations} or titles
    procedures = []
    for item in _dicts(raw.get("procedures")):
        if item.get("situation") not in situation_titles:
            continue
        steps = [
            {
                "name": str(step.get("name") or "").strip(),
                "quote": str(step.get("quote") or "").strip(),
                "agent_tools": [t for t in step.get("agent_tools") or [] if t in names],
                "words": [w.lower() for w in _strings(step.get("words"))],
            }
            for step in _dicts(item.get("steps"))
            if step.get("name") and step.get("quote")
        ]
        escalate = [
            {
                "quote": str(e["quote"]).strip(),
                "words": [w.lower() for w in _strings(e.get("words"))],
            }
            for e in _dicts(item.get("escalate"))
            if e.get("quote")
        ]
        requires = [
            r for r in _strings(item.get("requires")) if r in titles and r != item["situation"]
        ]
        procedures.append(
            {
                "situation": item["situation"],
                "ask_first": _strings(item.get("ask_first")),
                "steps": steps,
                "escalate": escalate,
                "requires": requires,
            }
        )
    followups = []
    for item in _dicts(raw.get("followups")):
        if item.get("tool") not in names or not item.get("quote") or not item.get("then"):
            _parse_dropped("follow-up", item, "names an unknown tool, or has no quote or next step")
            continue
        who = "caller" if item.get("who") == "caller" else "agent"
        if who == "agent" and item["then"] not in names:
            _parse_dropped("follow-up", item, f"its next step {item['then']!r} is not a tool")
            continue
        cond = _condition(item.get("if"))
        if cond is False:
            if not isinstance(item.get("when"), str) or not item["when"].strip():
                _parse_dropped("follow-up", item, "its condition is not a field test")
                continue
            cond = None  # its phrase is bound to result fields later
        phrase = item.get("when")
        followups.append(
            {
                "tool": item["tool"],
                "quote": str(item["quote"]).strip(),
                "if": cond or None,
                "then": str(item["then"]),
                "who": who,
                **({"when": phrase.strip()} if isinstance(phrase, str) and phrase.strip() else {}),
            }
        )
    return {
        "tools": {k: v for k, v in mapping.items() if v},
        "situations": [s for s in situations if s["phrases"]],
        "handoff": _strings(raw.get("handoff")),
        "digest": _strings(raw.get("digest"))[:DIGEST_MAX_RULES],
        "procedures": procedures,
        "followups": followups,
        "limits": _dicts(raw.get("limits")),
        "tables": _dicts(raw.get("tables")),
        "effects": _dicts(raw.get("effects")),
        "requirements": _dicts(raw.get("requirements")),
        "tool_names": sorted(names),
    }


def _scalar(value: object) -> str | None:
    """A condition's value as text: JSON booleans as ``true``/``false``, numbers as written."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, str):
        return value
    return None


def _condition(cond: object) -> dict[str, Any] | None | bool:
    """A follow-up's ``if`` as the map format keeps it: ``{"field", "equals": text}`` or
    ``{"field", "at_least": [...]}``; ``None`` for no condition; ``False`` when it is not a field
    test. A model writes ``equals`` as a JSON boolean or number as often as text."""
    if cond is None:
        return None
    if not isinstance(cond, dict) or not cond.get("field"):
        return False
    field = str(cond["field"])
    if isinstance(cond.get("at_least"), list):
        return {"field": field, "at_least": [str(f) for f in cond["at_least"]]}
    equals = _scalar(cond.get("equals"))
    if equals is None:
        return False
    return {"field": field, "equals": equals}


def _parse_dropped(what: str, item: Mapping[str, Any], why: str) -> None:
    logger.warning(f"knowledge graph: dropped {what} of {item.get('tool')!r}: {why}")


def _normalised(text: str) -> str:
    return " ".join(re.sub(r"[*_`]", "", text).split())


QUOTE_OVERLAP = 0.9
"""The share of a quote's words that must appear, in order, within one policy sentence for a
quote that is not word for word to count as that sentence's."""
QUOTE_MIN_WORDS = 5
"""Quotes shorter than this must appear word for word."""

_WORD = re.compile(r"[^\W_]+")
# where a policy sentence ends: after . ! ? : with space, at a blank line, or before a list item
# or a heading on the next line
_SENTENCE_END = re.compile(r"(?<=[.!?:])\s+|\n\s*\n|\n(?=\s*(?:[-*+#]|\d+[.)])\s)")


def _word(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


class _PolicyQuotes:
    """Finds the policy text a quote stands for. Words are compared after Unicode NFKC and case
    folding; punctuation, markdown emphasis, backticks and whitespace are ignored.

    A quote counts when its words appear contiguously in the policy, or, for a quote of at least
    ``QUOTE_MIN_WORDS`` words, when at least ``QUOTE_OVERLAP`` of them appear in order within one
    policy sentence (a quote the model trimmed, or stitched from clauses of one sentence), and the
    sentence span they cover is at most twice the quote's length plus five words. The policy text
    returned is the exact span matched, from its first word to its last, with the sentence's
    closing punctuation when it ends there."""

    def __init__(self, policy: str) -> None:
        self.policy = policy
        self.words: list[tuple[str, int, int]] = [
            (_word(m.group()), m.start(), m.end()) for m in _WORD.finditer(policy)
        ]
        # each word's sentence: the number of sentence ends before it
        ends = [m.end() for m in _SENTENCE_END.finditer(policy)]
        self.sentences: list[tuple[int, int]] = []
        for at, (_, start, _) in enumerate(self.words):
            sentence = bisect.bisect_right(ends, start)
            if at and bisect.bisect_right(ends, self.words[at - 1][1]) == sentence:
                self.sentences[-1] = (self.sentences[-1][0], at + 1)
            else:
                self.sentences.append((at, at + 1))

    def _text(self, first: int, last: int) -> str:
        start, end = self.words[first][1], self.words[last][2]
        if end < len(self.policy) and self.policy[end] in ".!?":
            end += 1
        return self.policy[start:end]

    def find(self, quote: str) -> str | None:
        wanted = [_word(m.group()) for m in _WORD.finditer(quote)]
        if not wanted:
            return None
        names = [w for w, _, _ in self.words]
        n = len(wanted)
        for at in range(len(names) - n + 1):
            if names[at] == wanted[0] and names[at : at + n] == wanted:
                return self._text(at, at + n - 1)
        if n < QUOTE_MIN_WORDS:
            return None
        needed = QUOTE_OVERLAP * n
        best: tuple[int, int, int] | None = None
        for first, last in self.sentences:
            sentence = names[first:last]
            if sum(1 for w in wanted if w in sentence) < needed:
                continue
            matched = _in_order(wanted, sentence)
            if len(matched) < needed:
                continue
            span = matched[-1] - matched[0] + 1
            if span > 2 * n + 5:
                continue
            if best is None or len(matched) > best[0]:
                best = (len(matched), first + matched[0], first + matched[-1])
        return self._text(best[1], best[2]) if best is not None else None


def _in_order(quote: list[str], sentence: list[str]) -> list[int]:
    """Positions in ``sentence`` of the longest run of ``quote``'s words found there in order
    (a longest common subsequence)."""
    rows, cols = len(quote), len(sentence)
    table = [[0] * (cols + 1) for _ in range(rows + 1)]
    for r in range(rows - 1, -1, -1):
        for c in range(cols - 1, -1, -1):
            if quote[r] == sentence[c]:
                table[r][c] = table[r + 1][c + 1] + 1
            else:
                table[r][c] = max(table[r + 1][c], table[r][c + 1])
    positions: list[int] = []
    r = c = 0
    while r < rows and c < cols:
        if quote[r] == sentence[c]:
            positions.append(c)
            r += 1
            c += 1
        elif table[r + 1][c] >= table[r][c + 1]:
            r += 1
        else:
            c += 1
    return positions


def validate_graph(
    graph: Mapping[str, Any],
    policy: str,
    tool_names: Sequence[str],
    result_fields: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """The graph with only what the policy and the tools back, and what was dropped.

    Every step, question, transfer condition, follow-up, limit, effect, requirement and table
    quote must stand for policy text (``_PolicyQuotes``: word for word, or nearly all its words in
    order within one sentence), and is replaced by the exact policy text it stands for; every tool
    a step, follow-up, limit, effect or requirement names must be one of ``tool_names``; a
    procedure left without steps is dropped. With ``result_fields``, a follow-up whose condition
    names a field its tool is not known to return is dropped, for each tool whose fields are known.
    """
    quotes = _PolicyQuotes(policy)
    names = set(tool_names)
    dropped: list[str] = []

    def said(quote: object, what: str) -> str | None:
        found = quotes.find(quote) if isinstance(quote, str) and quote.strip() else None
        if found is None:
            dropped.append(f"{what}: quote not in the policy: {str(quote)[:160]!r}")
        return found

    def with_quote(item: Mapping[str, Any], what: str) -> dict[str, Any] | None:
        found = said(item.get("quote"), what)
        return {**item, "quote": found} if found is not None else None

    def known(tool: object, what: str) -> bool:
        ok = isinstance(tool, str) and tool in names
        if not ok:
            dropped.append(f"{what}: unknown tool {tool!r}")
        return ok

    procedures = []
    for item in _dicts(graph.get("procedures")):
        situation = str(item.get("situation") or "")
        steps = []
        for step in _dicts(item.get("steps")):
            label = f"step {step.get('name')!r} of {situation!r}"
            tools = [t for t in step.get("agent_tools") or [] if known(t, label)]
            kept = with_quote(step, label)
            if kept is not None:
                steps.append({**kept, "agent_tools": tools})
        if not steps:
            dropped.append(f"procedure {situation!r}: no step left")
            continue
        questions = [said(q, f"question of {situation!r}") for q in _strings(item.get("ask_first"))]
        conditions = [
            with_quote(e, f"transfer condition of {situation!r}")
            for e in _dicts(item.get("escalate"))
        ]
        procedures.append(
            {
                **item,
                "steps": steps,
                "ask_first": [q for q in questions if q is not None],
                "escalate": [e for e in conditions if e is not None],
            }
        )
    known_fields = {tool: set(fields) for tool, fields in (result_fields or {}).items() if fields}

    def fields_known(f: Mapping[str, Any]) -> bool:
        cond = f.get("if")
        fields = known_fields.get(str(f.get("tool")))
        if not isinstance(cond, dict) or fields is None:
            return True
        named = [str(cond.get("field") or "")] + [str(x) for x in cond.get("at_least") or []]
        unknown = [name for name in named if name and name not in fields]
        if unknown:
            dropped.append(
                f"follow-up of {f.get('tool')}: {', '.join(unknown)} is not a field its result carries"
            )
        return not unknown

    def present(items: list[dict[str, Any] | None]) -> list[dict[str, Any]]:
        return [item for item in items if item is not None]

    followups = present(
        [
            with_quote(f, f"follow-up of {f.get('tool')}")
            for f in _dicts(graph.get("followups"))
            if fields_known(f)
            and known(f.get("tool"), "follow-up")
            and (f.get("who") == "caller" or known(f.get("then"), "follow-up"))
        ]
    )
    limits = present(
        [
            with_quote(x, "limit")
            for x in _dicts(graph.get("limits"))
            if all(known(t, "limit") for t in x.get("tools") or [])
        ]
    )
    effects = present(
        [
            with_quote(x, "effect")
            for x in _dicts(graph.get("effects"))
            if known(x.get("tool"), "effect")
        ]
    )
    requirements = present(
        [
            with_quote(x, "requirement")
            for x in _dicts(graph.get("requirements"))
            if known(x.get("tool"), "requirement")
        ]
    )
    tables = present([with_quote(x, "table") for x in _dicts(graph.get("tables"))])
    sentences = [said(h, "transfer sentence") for h in _strings(graph.get("handoff"))]
    clean = {
        **graph,
        "procedures": procedures,
        "followups": followups,
        "limits": limits,
        "effects": effects,
        "requirements": requirements,
        "tables": tables,
        "handoff": [h for h in sentences if h is not None],
        "tool_names": sorted(names),
        "policy_sha256": hashlib.sha256(policy.encode()).hexdigest(),
    }
    return clean, dropped


async def _complete_with(llm: LLM, system: str, user: str, timeout: float) -> str:
    chat = ChatContext()
    chat.add_message(role="system", content=system)
    chat.add_message(role="user", content=user)

    async def run() -> str:
        parts: list[str] = []
        options = APIConnectOptions(read_timeout=timeout)
        async with llm.chat(chat_ctx=chat, conn_options=options) as stream:
            async for chunk in stream:
                if chunk.delta is not None and chunk.delta.content:
                    parts.append(chunk.delta.content)
        return "".join(parts)

    return await asyncio.wait_for(run(), timeout)


async def _followup_pass(
    ask: Callable[[str, str], Awaitable[dict[str, Any]]],
    request: str,
    names: Sequence[str],
    result_fields: Mapping[str, Sequence[str]] | None,
) -> list[dict[str, Any]]:
    """The follow-up rules: one pass per tool whose result fields are known, naming that tool's
    fields, or one pass over all tools; merged, one per tool, next step and condition field."""
    targets: list[str | None] = [n for n in names if (result_fields or {}).get(n)] or [None]

    async def one(tool: str | None) -> list[dict[str, Any]]:
        user = request
        if tool is not None:
            fields = ", ".join((result_fields or {}).get(tool) or [])
            user = (
                f"{request}\n\n# Tool\n{tool}\nresult fields: {fields}\n"
                "List only the rules about this tool's result or about what must follow this tool."
            )
        try:
            return _dicts((await ask(FOLLOWUP_SYSTEM, user)).get("followups"))
        except (TimeoutError, ValueError, TypeError) as e:
            logger.warning(
                "knowledge graph: a follow-up pass gave nothing", extra={"error": str(e)}
            )
            return []

    merged: list[dict[str, Any]] = []
    seen: set[tuple[object, object, object]] = set()
    for found in await asyncio.gather(*(one(t) for t in targets)):
        for f in found:
            cond = f.get("if")
            key = (
                f.get("tool"),
                f.get("then"),
                cond.get("field") if isinstance(cond, dict) else None,
            )
            if key not in seen:
                seen.add(key)
                merged.append(f)
    return merged


def _provenance(version: int, result_fields: Mapping[str, Sequence[str]] | None) -> dict[str, Any]:
    return {
        "version": version,
        "result_fields": {
            tool: list(fields) for tool, fields in (result_fields or {}).items() if fields
        },
    }


async def build_knowledge_graph(
    policy: str,
    tools: Sequence[Mapping[str, Any]],
    llm: LLM,
    *,
    result_fields: Mapping[str, Sequence[str]] | None = None,
    timeout: float = 300.0,
) -> KnowledgeGraph:
    """Compile ``policy`` for an agent with ``tools`` (their schemas) with ``llm``.

    The outline pass names the sections each tool's rules live in, the situations with caller
    phrasings, the transfer sentences and a digest; then, in parallel, one pass per situation
    reads its procedure, one pass reads the follow-ups and one the limits, effects, requirements
    and tables. With ``result_fields`` (tool name to the field NAMES its results carry, never values)
    every pass reads them, and the follow-ups are read one pass per tool whose fields are known.
    The result is validated (``validate_graph``) and each dropped item logged. Raises
    ``PolicyPlanError`` when the outline is not the JSON asked for.
    """
    pairs = _tool_pairs(tools)
    names = {name for name, _ in pairs}
    result_fields = {t: list(f) for t, f in (result_fields or {}).items() if t in names and f}
    sections = _sections(policy)
    request = _request(sections, pairs, policy, result_fields)

    async def ask(system: str, user: str) -> dict[str, Any]:
        return _json_object(await _complete_with(llm, system, user, timeout))

    try:
        outline = await ask(OUTLINE_SYSTEM, request)
    except ValueError as e:
        raise PolicyPlanError(f"the outline pass did not answer with JSON: {e}") from e
    titles = {section.title for section in sections}
    # a heading the policy does not have is no situation: no pass is spent on it
    headings = [
        str(item.get("heading"))
        for item in _dicts(outline.get("situations"))
        if item.get("heading") in titles
    ]

    async def procedure(heading: str) -> dict[str, Any] | None:
        others = "\n".join(f"- {h}" for h in headings if h != heading)
        user = f"{request}\n\n# Other situations\n{others}\n\n# Situation\n{heading}"
        try:
            found = (await ask(PROCEDURE_SYSTEM, user)).get("procedure")
        except (TimeoutError, ValueError, TypeError) as e:
            logger.warning(
                "knowledge graph: no procedure for a situation",
                extra={"situation": heading, "error": str(e)},
            )
            return None
        return {**found, "situation": heading} if isinstance(found, dict) else None

    async def optional(system: str) -> dict[str, Any]:
        try:
            return await ask(system, request)
        except (TimeoutError, ValueError, TypeError) as e:
            logger.warning("knowledge graph: a pass gave nothing", extra={"error": str(e)})
            return {}

    found = await asyncio.gather(
        *(procedure(h) for h in headings),
        _followup_pass(ask, request, sorted(names), result_fields),
        optional(LIMITS_SYSTEM),
    )
    procedures = [p for p in found[: len(headings)] if isinstance(p, dict)]
    followups = found[-2]
    limits = found[-1]
    assert isinstance(followups, list) and isinstance(limits, dict)
    raw = {
        **outline,
        "procedures": procedures,
        "followups": followups,
        **{k: limits.get(k) or [] for k in ("limits", "tables", "effects", "requirements")},
    }
    parsed = _parse(raw, sections, names)
    clean, dropped = validate_graph(parsed, policy, sorted(names), result_fields)
    for item in dropped:
        logger.warning(f"knowledge graph: dropped {item}")
    clean["model"] = llm.model
    clean["provenance"] = _provenance(1, result_fields)
    return KnowledgeGraph(
        graph=clean,
        policy=policy,
        tool_names=tuple(sorted(names)),
        model=llm.model,
        built_at=time.time(),
    )


async def rebuild_followups(
    graph: KnowledgeGraph,
    tools: Sequence[Mapping[str, Any]],
    llm: LLM,
    *,
    result_fields: Mapping[str, Sequence[str]],
    timeout: float = 300.0,
) -> KnowledgeGraph:
    """``graph`` with its follow-ups read again, now with the result fields known; everything else
    is kept. The new version records the fields it used."""
    pairs = _tool_pairs(tools)
    names = {name for name, _ in pairs}
    fields = {t: list(f) for t, f in result_fields.items() if t in names and f}
    sections = _sections(graph.policy)
    request = _request(sections, pairs, graph.policy, fields)

    async def ask(system: str, user: str) -> dict[str, Any]:
        return _json_object(await _complete_with(llm, system, user, timeout))

    raw = await _followup_pass(ask, request, sorted(names), fields)
    parsed = _parse({"followups": raw}, sections, names)
    merged = {**dict(graph.graph), "followups": parsed["followups"]}
    clean, dropped = validate_graph(merged, graph.policy, sorted(names), fields)
    for item in dropped:
        logger.warning(f"knowledge graph: dropped {item}")
    clean["model"] = llm.model
    clean["provenance"] = _provenance(graph.version + 1, fields)
    return KnowledgeGraph(
        graph=clean,
        policy=graph.policy,
        tool_names=tuple(sorted(names)),
        model=llm.model,
        built_at=time.time(),
    )


# --- storing --------------------------------------------------------------------------------


class GraphDatabase(Protocol):
    """What the store needs of a project database (``ProjectDatabase``)."""

    async def execute(self, sql: str, params: Sequence[Any] | None = None) -> int: ...

    async def fetch(self, sql: str, params: Sequence[Any] | None = None) -> list[list[Any]]: ...


_COLUMNS = "policy_sha256, policy, graph, tool_names, model, compiler_version, built_at"

LEASE_TABLE = "knowledge_graph_builds"
"""One row per prompt being built: its lease, its failed attempts, and the prompt and tool schemas
the builder reads (so a build request carries ids only)."""
FIELDS_TABLE = "knowledge_graph_fields"
"""The result field names (never values) calls have seen, by tool."""
LEASE_TTL_S = 600.0
"""How long a build lease holds: a builder that crashed is retried by a call after it expires."""
MAX_BUILD_FAILURES = 3
"""Failed builds of one prompt after which no call starts another."""

# graphs read per database and namespace, in this process
_CACHE: dict[tuple[str, str], list[KnowledgeGraph]] = {}


def _table(base: str, namespace: str) -> str:
    """A namespace's table: ``base`` itself for the default namespace, else ``base__<namespace>``
    (letters, digits and underscores only)."""
    if not namespace:
        return base
    if not re.fullmatch(r"[A-Za-z0-9_]{1,48}", namespace):
        raise ValueError(f"a namespace is 1-48 letters, digits or underscores, not {namespace!r}")
    return f"{base}__{namespace}"


def _row_graph(row: Sequence[Any]) -> KnowledgeGraph | None:
    try:
        graph = json.loads(str(row[2]))
        names = json.loads(str(row[3]))
    except ValueError:
        return None
    if not isinstance(graph, dict) or not isinstance(names, list):
        return None
    return KnowledgeGraph(
        graph=graph,
        policy=str(row[1]),
        tool_names=tuple(str(n) for n in names),
        model=str(row[4]),
        compiler_version=str(row[5]),
        built_at=float(row[6]) if isinstance(row[6], int | float) else 0.0,
    )


def _best(graphs: Sequence[KnowledgeGraph], prompt: str) -> KnowledgeGraph | None:
    """The graph whose policy appears in ``prompt``; the longest such policy when several do."""
    found = [g for g in graphs if g.matches(prompt)]
    return max(found, key=lambda g: len(g.policy.strip())) if found else None


@dataclass(frozen=True)
class EnsuredGraph:
    """What ``KnowledgeGraphStore.ensure`` found or did."""

    graph: KnowledgeGraph | None
    status: str
    """``"present"``: the graph serves this prompt; ``"started"``: this call won the build lease
    and started the build; ``"building"``: another call holds the lease; ``"gave_up"``: the
    prompt's builds failed ``MAX_BUILD_FAILURES`` times and none is started."""
    lease: str = ""
    rebuilding: bool = False
    """With a present graph: this call started a follow-up-only rebuild with result fields."""


StartBuild = Callable[[str, Sequence[Mapping[str, Any]], str], "Awaitable[None] | None"]
"""Starts a build that outlives the caller: ``(prompt, tool schemas, lease token)``. A coroutine
it returns runs in the background; the caller never waits for it."""

# starts that are coroutines: owned by one task set for the process, so they outlive the store
# and the call that made them, and kept until they settle
_STARTS: aio.TaskSet | None = None
_RUNNING: set[asyncio.Task[None]] = set()


def _spawn_start(start: Awaitable[None]) -> None:
    global _STARTS
    if _STARTS is None or _STARTS.closed:
        _STARTS = aio.TaskSet()
    task = _STARTS.spawn(start)
    _RUNNING.add(task)
    task.add_done_callback(_RUNNING.discard)


async def settled_starts() -> None:
    """Wait for the build starts in flight (for tests and shutdown)."""
    while _RUNNING:
        await asyncio.gather(*_RUNNING, return_exceptions=True)


class KnowledgeGraphStore:
    """Knowledge graphs in one project database, one row per policy (by its sha256), in one
    namespace: each namespace has its own tables, so runs that must not share graphs do not.

    Follow-up conditions in the policy's words are bound to result fields as results arrive
    (``condition_binding.FollowupBinder``). ``rebuild_with_fields`` turns on the older way:
    rebuilding a graph's follow-ups once calls have recorded its tools' result fields."""

    def __init__(
        self,
        database_id: str,
        *,
        namespace: str = "",
        database: GraphDatabase | None = None,
        rebuild_with_fields: bool = False,
    ) -> None:
        self.rebuild_with_fields = rebuild_with_fields
        self.database_id = database_id
        self.namespace = namespace
        self._graphs = _table(GRAPH_TABLE, namespace)
        self._leases = _table(LEASE_TABLE, namespace)
        self._fields = _table(FIELDS_TABLE, namespace)
        self._database = database

    def _db(self) -> GraphDatabase:
        if self._database is None:
            from ..storage.project_database import ProjectDatabase

            self._database = ProjectDatabase(self.database_id)
        return self._database

    async def aclose(self) -> None:
        close = getattr(self._database, "aclose", None)
        if close is not None:
            await close()

    async def _ready(self) -> GraphDatabase:
        db = self._db()
        await db.execute(
            f"CREATE TABLE IF NOT EXISTS {self._graphs} (policy_sha256 TEXT PRIMARY KEY, policy "
            "TEXT NOT NULL, graph TEXT NOT NULL, tool_names TEXT NOT NULL, model TEXT NOT NULL, "
            "compiler_version TEXT NOT NULL, built_at REAL NOT NULL)"
        )
        return db

    async def has(self, policy: str) -> bool:
        db = await self._ready()
        sha = hashlib.sha256(policy.encode()).hexdigest()
        rows = await db.fetch(f"SELECT 1 FROM {self._graphs} WHERE policy_sha256 = ?", [sha])
        return bool(rows)

    async def put(self, graph: KnowledgeGraph) -> None:
        """Store ``graph``, replacing the graph of the same policy."""
        db = await self._ready()
        await db.execute(
            f"INSERT OR REPLACE INTO {self._graphs} ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                graph.policy_sha256,
                graph.policy,
                json.dumps(dict(graph.graph)),
                json.dumps(list(graph.tool_names)),
                graph.model,
                graph.compiler_version,
                graph.built_at,
            ],
        )
        _CACHE.pop((self.database_id, self.namespace), None)

    async def all(self, *, refresh: bool = False) -> list[KnowledgeGraph]:
        """Every stored graph, read once per process unless ``refresh``."""
        key = (self.database_id, self.namespace)
        cached = _CACHE.get(key)
        if cached is not None and not refresh:
            return cached
        db = await self._ready()
        rows = await db.fetch(f"SELECT {_COLUMNS} FROM {self._graphs}")
        graphs = [g for g in map(_row_graph, rows) if g is not None]
        _CACHE[key] = graphs
        return graphs

    async def get_for(self, prompt: str, *, refresh: bool = False) -> KnowledgeGraph | None:
        """The graph whose policy appears word for word in ``prompt``; ``None`` when none does."""
        return _best(await self.all(refresh=refresh), prompt)

    # --- building on a first call ----------------------------------------------------------

    async def _leases_ready(self) -> GraphDatabase:
        db = self._db()
        await db.execute(
            f"CREATE TABLE IF NOT EXISTS {self._leases} (prompt_sha256 TEXT PRIMARY KEY, token "
            "TEXT, expires_at REAL NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0, "
            "prompt TEXT NOT NULL DEFAULT '', tools TEXT NOT NULL DEFAULT '[]', "
            "mode TEXT NOT NULL DEFAULT 'full')"
        )
        return db

    # --- the result fields calls have seen -----------------------------------------------

    async def _fields_ready(self) -> GraphDatabase:
        db = self._db()
        await db.execute(
            f"CREATE TABLE IF NOT EXISTS {self._fields} (tool TEXT NOT NULL, field TEXT NOT NULL, "
            "PRIMARY KEY (tool, field))"
        )
        return db

    async def record_fields(self, tool: str, result: str) -> list[str]:
        """Record the field names of one successful result of ``tool`` (``result_fields_of``):
        names only, never values, at most ``MAX_FIELDS_PER_TOOL`` per tool. Returns the names
        newly recorded."""
        names = result_fields_of(result)
        if not names:
            return []
        db = await self._fields_ready()
        rows = await db.fetch(f"SELECT field FROM {self._fields} WHERE tool = ?", [tool])
        known = {str(r[0]) for r in rows}
        new = [n for n in names if n not in known][: max(0, MAX_FIELDS_PER_TOOL - len(known))]
        for name in new:
            await db.execute(
                f"INSERT INTO {self._fields} (tool, field) VALUES (?, ?) "
                "ON CONFLICT(tool, field) DO NOTHING",
                [tool, name],
            )
        return new

    async def known_fields(self) -> dict[str, list[str]]:
        """The result field names recorded so far, by tool."""
        db = await self._fields_ready()
        rows = await db.fetch(f"SELECT tool, field FROM {self._fields} ORDER BY tool, rowid")
        fields: dict[str, list[str]] = {}
        for tool, field in rows:
            fields.setdefault(str(tool), []).append(str(field))
        return fields

    async def failures(self, prompt: str) -> int:
        """The failed build attempts of ``prompt``."""
        db = await self._leases_ready()
        sha = hashlib.sha256(prompt.encode()).hexdigest()
        rows = await db.fetch(f"SELECT failures FROM {self._leases} WHERE prompt_sha256 = ?", [sha])
        return int(rows[0][0]) if rows and isinstance(rows[0][0], int) else 0

    async def claim(
        self,
        prompt: str,
        tools: Sequence[Mapping[str, Any]] = (),
        *,
        ttl: float = LEASE_TTL_S,
        mode: str = "full",
    ) -> str | None:
        """Claim the build of ``prompt``'s graph: a lease token when this caller won, ``None``
        when another holds an unexpired lease or the prompt's builds failed
        ``MAX_BUILD_FAILURES`` times. The prompt and tools are saved with the lease for the
        builder. The lease is taken by one conditional update and its owner read back, so of
        callers racing, exactly one wins; an expired lease is taken over."""
        db = await self._leases_ready()
        sha = hashlib.sha256(prompt.encode()).hexdigest()
        now = time.time()
        token = uuid.uuid4().hex
        await db.execute(
            f"INSERT INTO {self._leases} (prompt_sha256, token, expires_at, failures, prompt, tools) "
            "VALUES (?, NULL, 0, 0, '', '[]') ON CONFLICT(prompt_sha256) DO NOTHING",
            [sha],
        )
        await db.execute(
            f"UPDATE {self._leases} SET token = ?, expires_at = ?, prompt = ?, tools = ?, mode = ? "
            "WHERE prompt_sha256 = ? AND failures < ? AND (token IS NULL OR expires_at < ?)",
            [token, now + ttl, prompt, json.dumps(list(tools)), mode, sha, MAX_BUILD_FAILURES, now],
        )
        rows = await db.fetch(f"SELECT token FROM {self._leases} WHERE prompt_sha256 = ?", [sha])
        return token if rows and rows[0][0] == token else None

    async def leased(self, token: str) -> tuple[str, list[dict[str, Any]], str] | None:
        """The prompt, tool schemas and build mode (``full`` or ``followups``) a live lease was
        taken for; ``None`` when the lease is no longer held (released, expired and taken over, or
        unknown)."""
        db = await self._leases_ready()
        rows = await db.fetch(
            f"SELECT prompt, tools, expires_at, mode FROM {self._leases} WHERE token = ?", [token]
        )
        if not rows:
            return None
        prompt, tools, expires_at, mode = rows[0]
        if isinstance(expires_at, int | float) and expires_at < time.time():
            return None
        try:
            schemas = json.loads(str(tools))
        except ValueError:
            schemas = []
        return str(prompt), [t for t in schemas if isinstance(t, dict)], str(mode or "full")

    async def release(self, token: str, *, failed: bool = False) -> None:
        """Give up a build lease: done, the row goes; failed, the attempt is counted and a later
        call can claim the build again, until ``MAX_BUILD_FAILURES``."""
        db = await self._leases_ready()
        if failed:
            await db.execute(
                f"UPDATE {self._leases} SET token = NULL, expires_at = 0, failures = failures + 1 "
                "WHERE token = ?",
                [token],
            )
        else:
            await db.execute(f"DELETE FROM {self._leases} WHERE token = ?", [token])

    async def ensure(
        self, prompt: str, tools: Sequence[Mapping[str, Any]], start_build: StartBuild
    ) -> EnsuredGraph:
        """The graph for ``prompt``, or the start of its build; never waits for a build.

        A stored graph whose policy appears in ``prompt`` serves it. Otherwise the caller claims
        the build lease for this exact prompt; the winner calls ``start_build(prompt, tools,
        token)``, which starts a build that outlives the call (``DelegatedBuild``, a request to
        the builder agent; ``DetachedBuild``, a local process) and releases the lease when it
        ends. A coroutine it returns runs in the background. The prompt itself is the policy the
        graph is built from and matched by, so later calls with the same prompt find it."""
        found = await self.get_for(prompt)
        if found is None:
            found = await self.get_for(prompt, refresh=True)
        if found is not None:
            rebuilding = self.rebuild_with_fields and await self._rebuild_followups(
                found, prompt, tools, start_build
            )
            return EnsuredGraph(found, "present", rebuilding=rebuilding)
        token = await self.claim(prompt, tools)
        if token is None:
            failures = await self.failures(prompt)
            if failures >= MAX_BUILD_FAILURES:
                logger.error(
                    "knowledge graph: builds of this prompt failed; no more are started",
                    extra={
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12],
                        "failures": failures,
                    },
                )
                return EnsuredGraph(None, "gave_up")
            return EnsuredGraph(None, "building")
        try:
            started = start_build(prompt, tools, token)
        except Exception:
            await self.release(token)
            raise
        if started is not None:
            _spawn_start(self._settle_start(started, token))
        return EnsuredGraph(None, "started", token)

    async def _rebuild_followups(
        self,
        graph: KnowledgeGraph,
        prompt: str,
        tools: Sequence[Mapping[str, Any]],
        start_build: StartBuild,
    ) -> bool:
        """Start a follow-up-only rebuild of ``graph`` when calls now know the result fields of
        more tools than it was built with, and of every tool its steps and follow-ups name. Same
        lease and failure rules as a build; ``True`` when this call started one."""
        known = await self.known_fields()
        used = set(graph.result_fields)
        named = graph.named_tools()
        known_tools = {tool for tool, fields in known.items() if fields}
        if not named or not named <= known_tools or not (known_tools & named) - used:
            return False
        token = await self.claim(prompt, tools, mode="followups")
        if token is None:
            return False
        logger.info(
            "knowledge graph: rebuilding the follow-ups with result fields",
            extra={"version": graph.version, "tools": sorted(known_tools & named)},
        )
        try:
            started = start_build(prompt, tools, token)
        except Exception:
            await self.release(token)
            raise
        if started is not None:
            _spawn_start(self._settle_start(started, token))
        return True

    async def _settle_start(self, started: Awaitable[None], token: str) -> None:
        """A background start: a start that fails lets the lease go, uncounted, since no build
        ran."""
        try:
            await started
        except Exception as e:
            logger.warning(
                f"knowledge graph: the build could not be started: {type(e).__name__}: {e}"
            )
            try:
                await self.release(token)
            except Exception:
                logger.exception("knowledge graph: build lease not released")

    async def clear(self) -> None:
        """Delete this namespace's graphs and leases."""
        db = self._db()
        await db.execute(f"DROP TABLE IF EXISTS {self._graphs}")
        await db.execute(f"DROP TABLE IF EXISTS {self._leases}")
        await db.execute(f"DROP TABLE IF EXISTS {self._fields}")
        _CACHE.pop((self.database_id, self.namespace), None)


@dataclass(frozen=True)
class DetachedBuild:
    """Starts ``deploy`` in its own process session, so the build survives the call's process.

    The prompt and the tools go to files in ``workdir``; the build's output goes to
    ``kg-build-<prompt sha256[:12]>.log`` there; the build releases its lease when it ends."""

    database_id: str
    model: str
    reasoning: str | None = None
    namespace: str = ""
    workdir: str = ""
    python: str = sys.executable

    def command(self, prompt_file: str, tools_file: str, token: str) -> list[str]:
        command = [
            self.python, "-m", "livekit.agents.beta.knowledge_graph", "deploy",
            "--policy", prompt_file, "--tools", tools_file, "--model", self.model,
            "--database", self.database_id, "--lease", token,
        ]  # fmt: skip
        if self.reasoning:
            command += ["--reasoning", self.reasoning]
        if self.namespace:
            command += ["--namespace", self.namespace]
        return command

    def log_path(self, prompt: str, folder: Path) -> Path:
        return folder / f"kg-build-{hashlib.sha256(prompt.encode()).hexdigest()[:12]}.log"

    def __call__(self, prompt: str, tools: Sequence[Mapping[str, Any]], token: str) -> None:
        folder = Path(self.workdir or tempfile.mkdtemp(prefix="kg-build-"))
        folder.mkdir(parents=True, exist_ok=True)
        prompt_file = folder / f"prompt-{token}.md"
        tools_file = folder / f"tools-{token}.json"
        prompt_file.write_text(prompt)
        tools_file.write_text(json.dumps(list(tools)))
        log = self.log_path(prompt, folder).open("ab")
        try:
            subprocess.Popen(  # noqa: S603 - the command is this module, with file arguments
                self.command(str(prompt_file), str(tools_file), token),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            log.close()


class LocalKnowledgeGraphs:
    """Graphs in a folder of JSON files, matched against a prompt like the store's: a stored row
    (``{"policy": ..., "graph": {...}}``, as ``deploy --out`` writes it), or a bare map that
    carries its ``policy`` text or has it beside it (``<name>.policy.md``). A bare map without its
    policy text matches only when the policy whose digest it records is the prompt's end from the
    start of a line."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)

    def get_for(self, prompt: str) -> KnowledgeGraph | None:
        graphs: list[KnowledgeGraph] = []
        for path in sorted(self.folder.glob("*.json")):
            try:
                data = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            inner = data.get("graph")
            graph: dict[str, Any] = inner if isinstance(inner, dict) else data
            policy = data.get("policy") if isinstance(data.get("policy"), str) else None
            beside = path.with_suffix(".policy.md")
            if policy is None and beside.exists():
                policy = beside.read_text()
            if policy is None:
                try:
                    plan = PolicyPlan.from_map_json(graph, policy=prompt)
                except PolicyPlanError:
                    continue
                policy = _matched_policy(prompt, plan.policy_sha256)
                if policy is None:
                    continue
            graphs.append(
                KnowledgeGraph(
                    graph=graph,
                    policy=policy,
                    tool_names=tuple(str(n) for n in graph.get("tool_names") or []),
                    model=str(data.get("model") or graph.get("model") or ""),
                )
            )
        return _best(graphs, prompt)


def _matched_policy(prompt: str, sha: str) -> str | None:
    starts = [0] + [i + 1 for i, ch in enumerate(prompt) if ch == "\n"]
    for start in starts:
        tail = prompt[start:]
        for candidate in (tail, tail + "\n"):
            if hashlib.sha256(candidate.encode()).hexdigest() == sha:
                return candidate
    return None


BUILD_REQUEST_KIND = "knowledge_graph_build"

DEFAULT_BUILDER_MODEL = "google/gemini-4-neon"
DEFAULT_BUILDER_REASONING = "low"
"""The builder's default model and effort: on one policy ``low`` took about 30 s against 263 s
for ``high``; result fields, not effort, recover the follow-ups on result values."""


def default_builder_llm() -> LLM:
    """``DEFAULT_BUILDER_MODEL`` at ``DEFAULT_BUILDER_REASONING``."""
    return _cli_llm(DEFAULT_BUILDER_MODEL, DEFAULT_BUILDER_REASONING)


@dataclass(frozen=True)
class DelegatedBuild:
    """Asks the knowledge graph builder agent (``KnowledgeGraphBuilder``) to build, as a request
    in a thread of its own, and stops observing once the builder accepted it: the build runs as
    the builder's own job and outlives the call.

    The request names the lease only (``build_request``): the builder reads the prompt and the
    tools from the lease's row, so no caller conversation reaches it and the message stays small.
    ``url`` is the builder endpoint's delegation URL (``A2AEndpoint.delegation_url``) or a function
    returning it; ``token`` a grant that may create a thread, or a function minting one."""

    url: str | Callable[[], str]
    database_id: str
    namespace: str = ""
    token: str | Callable[[], str] | None = None
    accept_timeout: float = 30.0
    client: Callable[..., Any] | None = None
    """Makes the A2A client: ``AgentClient`` by default."""

    def request(self, prompt: str, lease: str) -> str:
        return build_request(self.database_id, self.namespace, prompt, lease)

    async def __call__(self, prompt: str, tools: Sequence[Mapping[str, Any]], lease: str) -> None:
        from .._generated.public_a2a import AgentClient

        url = self.url() if callable(self.url) else self.url
        token = self.token() if callable(self.token) else self.token
        client = (self.client or AgentClient)(url, token=token)
        try:
            # no thread id: a new thread, so the call's own thread sees no second request
            reply = await client.send(self.request(prompt, lease))
            try:
                update = await asyncio.wait_for(reply.__anext__(), self.accept_timeout)
                logger.info(
                    "knowledge graph: build requested",
                    extra={
                        "task_id": reply.task_id,
                        "thread_id": reply.thread_id,
                        "state": str(getattr(update, "state", "")),
                    },
                )
            finally:
                # closing the reply ends observation only; the builder's task goes on
                await reply.aclose()
        finally:
            await client.aclose()


def build_request(database_id: str, namespace: str, prompt: str, lease: str) -> str:
    """The text of a build request: the store and the lease, nothing of any conversation."""
    return json.dumps(
        {
            "kind": BUILD_REQUEST_KIND,
            "database_id": database_id,
            "namespace": namespace,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "lease": lease,
        }
    )


class KnowledgeGraphBuilder:
    """The agent that builds a knowledge graph on request: serve ``handle`` as an A2A endpoint.

    A request names a store and a lease (``build_request``). The builder reads the prompt and
    the tools saved with the lease, builds with its model, validates and stores the graph in the
    lease's namespace, and lets the lease go; a failure counts an attempt. It answers with a
    summary, or raises, which fails the task. It reads nothing else of any conversation.

    ``llm`` is the compiling model, or a function making one per build. ``databases`` restricts
    the stores a request may name; ``store`` opens one (for tests)."""

    def __init__(
        self,
        llm: LLM | Callable[[], LLM] | None = None,
        *,
        databases: Sequence[str] | None = None,
        store: Callable[[str, str], KnowledgeGraphStore] | None = None,
        timeout: float = 300.0,
    ) -> None:
        self._llm = llm if llm is not None else default_builder_llm
        self._databases = set(databases) if databases is not None else None
        self._store = store or (
            lambda database_id, namespace: KnowledgeGraphStore(database_id, namespace=namespace)
        )
        self._timeout = timeout

    async def handle(self, text: str) -> str:
        try:
            request = json.loads(text)
        except ValueError as e:
            raise ValueError("not a knowledge graph build request") from e
        if not isinstance(request, dict) or request.get("kind") != BUILD_REQUEST_KIND:
            raise ValueError("not a knowledge graph build request")
        database_id = str(request.get("database_id") or "")
        namespace = str(request.get("namespace") or "")
        lease = str(request.get("lease") or "")
        sha = str(request.get("prompt_sha256") or "")[:12]
        if self._databases is not None and database_id not in self._databases:
            raise PermissionError(f"this builder does not build into {database_id!r}")
        store = self._store(database_id, namespace)
        try:
            leased = await store.leased(lease)
            if leased is None:
                logger.warning(
                    f"knowledge graph builder: lease of {sha} is no longer held; not building"
                )
                return f"not built: the lease of {sha} is no longer held"
            prompt, tools, mode = leased
            logger.info(
                f"knowledge graph builder: building {sha} (namespace {namespace or '-'}, {mode})"
            )
            started = time.monotonic()
            try:
                llm = (
                    self._llm()
                    if callable(self._llm) and not isinstance(self._llm, LLM)
                    else self._llm
                )
                assert isinstance(llm, LLM)
                fields = await store.known_fields()
                current = await store.get_for(prompt, refresh=True) if mode == "followups" else None
                if current is not None:
                    graph = await rebuild_followups(
                        current, tools, llm, result_fields=fields, timeout=self._timeout
                    )
                else:
                    graph = await build_knowledge_graph(
                        prompt, tools, llm, result_fields=fields, timeout=self._timeout
                    )
                await store.put(graph)
            except Exception as e:
                logger.error(f"knowledge graph builder: failed: {type(e).__name__}: {e}")
                await store.release(lease, failed=True)
                raise
            await store.release(lease)
            procedures = len(graph.graph.get("procedures") or [])
            followups = len(graph.graph.get("followups") or [])
            elapsed = time.monotonic() - started
            said = (
                f"built: {procedures} procedures, {followups} follow-ups in {elapsed:.0f} s "
                f"(version {graph.version}, fields of {len(graph.result_fields)} tools)"
            )
            logger.info(f"knowledge graph builder: {said}")
            return said
        finally:
            await store.aclose()


# --- the deploy command ----------------------------------------------------------------------


def _cli_llm(model: str, reasoning: str | None) -> LLM:
    from ..inference import LLM as InferenceLLM

    if reasoning:
        return InferenceLLM(model, extra_kwargs={"reasoning_effort": reasoning})
    return InferenceLLM(model)


async def _create_database() -> str:
    from ..storage.project_database import create_project_database

    return await create_project_database()


def _open_store(database_id: str, namespace: str = "") -> KnowledgeGraphStore:
    return KnowledgeGraphStore(database_id, namespace=namespace)


async def _cli_main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m livekit.agents.beta.knowledge_graph")
    commands = parser.add_subparsers(dest="command", required=True)
    deploy = commands.add_parser("deploy", help="build a policy's knowledge graph and store it")
    deploy.add_argument("--policy", help="the policy text file")
    deploy.add_argument("--tools", help="a JSON list of the agent's tool schemas")
    deploy.add_argument(
        "--model",
        default=DEFAULT_BUILDER_MODEL,
        help=f"the compiling model (default {DEFAULT_BUILDER_MODEL})",
    )
    deploy.add_argument(
        "--fields",
        default=None,
        help="a JSON object of tool name to the field names its results carry (names, not values)",
    )
    deploy.add_argument(
        "--from",
        dest="source",
        default=None,
        help="store a graph already built (a row --out wrote) instead of building one",
    )
    deploy.add_argument(
        "--reasoning",
        default=DEFAULT_BUILDER_REASONING,
        help=f"its reasoning effort (default {DEFAULT_BUILDER_REASONING}); 'none' sends none",
    )
    deploy.add_argument(
        "--database", default=None, help="the project database (DB_...); created when absent"
    )
    deploy.add_argument(
        "--rebuild", action="store_true", help="build even when the policy has a graph"
    )
    deploy.add_argument(
        "--out", default=None, help="also write the graph row to this JSON file, before storing it"
    )
    deploy.add_argument("--namespace", default="", help="the namespace the graph is stored in")
    deploy.add_argument(
        "--lease", default=None, help="the build lease this run holds; released when it ends"
    )
    clear = commands.add_parser("clear", help="delete one namespace's graphs and build leases")
    clear.add_argument("--database", required=True, help="the project database (DB_...)")
    clear.add_argument("--namespace", required=True, help="the namespace to clear")
    args = parser.parse_args(list(argv))

    if args.command == "clear":
        if not args.namespace:
            print("clear needs a non-empty --namespace", file=sys.stderr)
            return 2
        store = _open_store(args.database, args.namespace)
        try:
            await store.clear()
        finally:
            await store.aclose()
        print(f"{args.database}: cleared namespace {args.namespace}")
        return 0
    if args.lease:
        failed = True
        try:
            code = await _deploy(args)
            failed = code != 0
            return code
        finally:
            # done or failed, the lease goes, so a later call can build again; a failure counts
            store = _open_store(args.database or "", args.namespace)
            try:
                await store.release(args.lease, failed=failed)
            except Exception as e:
                print(f"lease not released: {type(e).__name__}: {e}", file=sys.stderr)
            finally:
                await store.aclose()
    return await _deploy(args)


async def _deploy(args: argparse.Namespace) -> int:

    if args.source is None and not (args.policy and args.tools and args.model):
        print("deploy needs --policy, --tools and --model, or --from FILE", file=sys.stderr)
        return 2
    database_id = args.database
    if not database_id:
        database_id = await _create_database()
        print(f"created database {database_id}")

    if args.source is not None:
        known = Path(args.policy).read_text() if args.policy else None
        graph = _graph_from_file(Path(args.source), known)
        if graph is None:
            print(f"{args.source} holds no graph row (policy and graph)", file=sys.stderr)
            return 2
        await _store(database_id, graph, args.namespace)
        _summary(database_id, graph, "stored")
        print(database_id)
        return 0

    policy = Path(args.policy).read_text()
    tools = json.loads(Path(args.tools).read_text())
    if not isinstance(tools, list):
        print("--tools must hold a JSON list of tool schemas", file=sys.stderr)
        return 2
    # the lookup's connection is closed before the build, which takes minutes
    store = _open_store(database_id, args.namespace)
    try:
        stored = await store.has(policy)
    finally:
        await store.aclose()
    if stored and not args.rebuild:
        print(f"{database_id}: a graph of this policy is stored; skipped (--rebuild to build)")
        return 0
    fields: dict[str, list[str]] | None = None
    if args.fields:
        loaded = json.loads(Path(args.fields).read_text())
        if not isinstance(loaded, dict):
            print("--fields must hold a JSON object of tool name to field names", file=sys.stderr)
            return 2
        fields = {str(t): [str(f) for f in v] for t, v in loaded.items() if isinstance(v, list)}
    reasoning = None if (args.reasoning or "").lower() in ("", "none") else args.reasoning
    llm = _cli_llm(args.model, reasoning)
    started = time.monotonic()
    graph = await build_knowledge_graph(policy, tools, llm, result_fields=fields)
    # written before the store, so a failed store never loses the build (deploy --from FILE)
    if args.out:
        Path(args.out).write_text(json.dumps(_row(graph), indent=2) + "\n")
        print(f"wrote the graph to {args.out}")
    elapsed = time.monotonic() - started
    procedures = len(graph.graph.get("procedures") or [])
    print(f"knowledge graph built: {procedures} procedures in {elapsed:.0f} s")
    _summary(database_id, graph, f"built in {elapsed:.0f} s")
    await _store(database_id, graph, args.namespace)
    _summary(database_id, graph, "stored")
    print(database_id)
    return 0


def _row(graph: KnowledgeGraph) -> dict[str, Any]:
    return {
        "policy": graph.policy,
        "graph": dict(graph.graph),
        "tool_names": list(graph.tool_names),
        "model": graph.model,
        "compiler_version": graph.compiler_version,
        "built_at": graph.built_at,
    }


def _graph_from_file(path: Path, policy_text: str | None = None) -> KnowledgeGraph | None:
    """A graph row as ``--out`` writes it, or a bare map with ``policy_text`` (``--policy``); the
    graph is validated against its policy again."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        return None
    policy, graph = data.get("policy"), data.get("graph")
    if graph is None and "procedures" in data:
        policy, graph = policy if isinstance(policy, str) else policy_text, data
    if not isinstance(policy, str) or not isinstance(graph, dict):
        return None
    names = [str(n) for n in data.get("tool_names") or graph.get("tool_names") or []]
    clean, dropped = validate_graph(graph, policy, names)
    for item in dropped:
        logger.warning(f"knowledge graph: dropped {item}")
    model = str(data.get("model") or graph.get("model") or "")
    clean["model"] = model
    built_at = data.get("built_at")
    return KnowledgeGraph(
        graph=clean,
        policy=policy,
        tool_names=tuple(sorted(names)),
        model=model,
        compiler_version=str(data.get("compiler_version") or COMPILER_VERSION),
        built_at=float(built_at) if isinstance(built_at, int | float) else time.time(),
    )


async def _store(database_id: str, graph: KnowledgeGraph, namespace: str = "") -> None:
    store = _open_store(database_id, namespace)
    try:
        await store.put(graph)
    finally:
        await store.aclose()


def _summary(database_id: str, graph: KnowledgeGraph, what: str) -> None:
    procedures = [p for p in graph.graph.get("procedures") or [] if isinstance(p, dict)]
    steps = sum(len(p.get("steps") or []) for p in procedures)
    print(
        f"{database_id}: graph of policy {graph.policy_sha256[:12]} {what}: "
        f"{len(procedures)} procedures, {steps} steps, "
        f"{len(graph.graph.get('followups') or [])} follow-ups, model {graph.model}"
    )


def main() -> None:
    sys.exit(asyncio.run(_cli_main(sys.argv[1:])))


if __name__ == "__main__":
    main()
