from __future__ import annotations

import ast
import json
import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..llm import ChatContext, FunctionCall, FunctionCallOutput
from ..llm.tool_context import function_tool
from ..voice.events import RunContext

# One tool call the agent made earlier: the tool's name, its arguments, and the text it returned.
LookupRecord = tuple[str, dict[str, Any], str]

# One option in a record: an object, or a list of objects that together make one choice (a
# connection of several trains, for example).
Option = dict[str, Any] | list[dict[str, Any]]

# The fields that name an option, in the order they are tried; after them, any field whose name
# ends in "_id".
DEFAULT_ID_FIELDS: tuple[str, ...] = ("id",)

# The fields that say whether an option can be chosen.
_AVAILABILITY_FIELDS = ("available", "status")

# The sub-objects of an option that hold the attributes a customer picks between (size, color).
_ATTRIBUTE_FIELDS = ("options", "attributes", "features", "specs")

# The most options one reply lists for ``pick="all"``.
_LIST_LIMIT = 20

# The tool's own calls are not lookups, so they are left out of the records.
_TOOL_NAME = "choose_from_lookup"

_CLOCK = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(?:\+(\d+))?\s*$")
# A number at the start of a text, with its digits grouped by commas or not. A text whose number
# is grouped some other way ("1,20") has none.
_LEADING = re.compile(r"^\s*\$?(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\d,])")
_DATE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}")
_MINUTES_PER_DAY = 1440


class KeptAttribute(BaseModel):
    """One attribute every option must have."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="The attribute, for example size.")
    value: str = Field(description="Its value, written as text, for example 9.")


# Reads the earlier lookups from the call's history, so it runs on a VoiceSession only: a text
# run's tools do not see the run's own tool results. Elsewhere, or to name options by fields
# other than DEFAULT_ID_FIELDS, write a tool that calls choose_from_records with your own records
# (records_from_history turns a chat history into them).
@function_tool()
async def choose_from_lookup(
    ctx: RunContext,
    lookup: str,
    lookup_value: str,
    keep_same: list[KeptAttribute],
    pick: Literal["highest", "lowest", "all"],
    by: str,
    same_as: str = "",
) -> str:
    """Pick an option from a record you already looked up, by a test done in code.

    Returns the available option with the highest or lowest value of a field, among the options
    that keep the attributes the customer wants unchanged, or every such option when pick is
    "all". Use it whenever the customer asks for the most expensive, cheapest, shortest, largest
    or a similar choice, or for "the same but in another size", instead of comparing the
    options yourself. Then read the chosen option back to the customer before you change
    anything.

    Args:
        lookup: The name of the tool whose result holds the options.
        lookup_value: One argument value of that lookup, to say which of its calls you mean.
            When calls with different arguments share that value, name the argument instead,
            for example "date=2025-03-02", with several pairs separated by ";".
        keep_same: Attributes every option must have, each a name and a value written as text,
            for example [{"name": "size", "value": "9"}]. Empty when nothing must stay the same.
        pick: "highest" or "lowest" for one option by the field in by, or "all" for every
            available option that keeps the attributes.
        by: The field to compare, for example price. Use a dotted path such as prices.member
            when the name appears in two places. For a length of time, subtract two clock-time
            fields: "arrival_field - departure_field" (a connection counts from its first
            departure to its last arrival). Empty only with pick "all".
        same_as: The id of an option from an earlier lookup whose attributes the customer wants
            to keep, for example the item they already own. Its attributes become the defaults
            for keep_same; an attribute given in keep_same replaces the original's value.
    """
    if ctx.live_session is None:
        raise RuntimeError(
            "choose_from_lookup reads the call's history and runs on a VoiceSession only; "
            "elsewhere call choose_from_records with your own records"
        )
    records = records_from_history(ctx.agent.chat_ctx)
    return choose_from_records(
        records,
        {
            "lookup": lookup,
            "lookup_value": lookup_value,
            "keep_same": {a.name: a.value for a in keep_same},
            "pick": pick,
            "by": by,
            "same_as": same_as,
        },
    )


def records_from_history(chat_ctx: ChatContext) -> list[LookupRecord]:
    """The tool calls in a chat history that returned a result, oldest first.

    Each output is paired with its call by call id. Outputs marked as errors and the calls of
    ``choose_from_lookup`` itself are left out.
    """
    calls: dict[str, FunctionCall] = {}
    for item in chat_ctx.items:
        if isinstance(item, FunctionCall):
            calls[item.call_id] = item
    records: list[LookupRecord] = []
    for item in chat_ctx.items:
        if not isinstance(item, FunctionCallOutput) or item.is_error:
            continue
        call = calls.get(item.call_id)
        if call is None or call.name == _TOOL_NAME:
            continue
        try:
            arguments = json.loads(call.arguments or "{}")
        except ValueError:
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        records.append((call.name, arguments, item.output))
    return records


def choose_from_records(
    records: list[LookupRecord],
    arguments: dict[str, Any],
    *,
    id_fields: Sequence[str] = DEFAULT_ID_FIELDS,
) -> str:
    """The option a looked-up record holds with the highest or lowest value of a field, among the
    available options that keep the given attributes; every such option for ``pick="all"``; or
    what stops the choice.

    ``records`` holds the tool calls that ran, oldest first, as (tool name, arguments, output
    text). ``arguments`` holds the arguments of :func:`choose_from_lookup`: ``lookup``,
    ``lookup_value``, ``keep_same`` (a mapping of attribute name to value), ``pick``, ``by`` and
    ``same_as``. ``id_fields`` names the fields that identify an option, in the order they are
    tried; after them, any field whose name ends in ``_id`` does. An option without one is named
    by its key or position.

    Example:
        ```python
        records = [
            ("get_product", {"product_id": "P1"}, json.dumps(product)),
        ]
        reply = choose_from_records(
            records,
            {"lookup": "get_product", "lookup_value": "P1",
             "keep_same": {"size": "9"}, "pick": "lowest", "by": "price"},
        )
        # reply starts with "Chosen: V5, price 147.05, the lowest of 3 available option(s)"
        ```
    """
    lookup = str(arguments.get("lookup") or "")
    wanted = str(arguments.get("lookup_value") or "").strip().lower()
    keep: dict[str, Any] = dict(arguments.get("keep_same") or {})
    pick = str(arguments.get("pick") or "highest").lower()
    by = str(arguments.get("by") or "").strip()
    same_as = str(arguments.get("same_as") or "").strip()

    kept_from = ""
    if same_as:
        original = _find_option(records, same_as, id_fields)
        if original is None:
            return (
                f"No option with id {same_as!r} is in any lookup result of this call. "
                "Look it up first."
            )
        defaults = _attributes(original, id_fields)
        kept_from = ", ".join(
            f"{name} {value}" for name, value in defaults.items() if name not in keep
        )
        keep = {**defaults, **keep}

    matching = _matching_calls(records, lookup, wanted)
    if not matching:
        done = sorted({f"{name} {_values_text(args)}".strip() for name, args, _ in records})
        return (
            f"No {lookup} lookup with {arguments.get('lookup_value')!r} ran in this call. "
            "Look it up first. Lookups that ran: " + ("; ".join(done) or "none")
        )
    # A repeated call with the same arguments only refreshes the result, so the latest one
    # counts; calls with different arguments are different results, and the value has to say
    # which one is meant.
    distinct = {json.dumps(args, sort_keys=True, default=str): args for _, args, _ in matching}
    if len(distinct) > 1:
        calls = "; ".join(_values_text(args) for args in distinct.values())
        name, value = _telling_apart(list(distinct.values()))
        return (
            f"More than one {lookup} lookup matches {arguments.get('lookup_value')!r}: {calls}. "
            "Call again with lookup_value as name=value pairs, separated by ';', that match only "
            f"the one you mean, for example '{name}={value}'."
        )
    data = _parse(matching[-1][2])
    if data is None:
        return f"The {lookup} result is not a list of options, so nothing can be chosen from it."
    options = _options(data, id_fields)
    if not options:
        return f"The {lookup} result has no list of options to choose from."

    names = [s.strip() for s in by.split(" - ")] if " - " in by else [by] if by else []
    for name in names:
        paths = sorted({p for _, o in options for part in _parts(o) for p in _field(part, name)[0]})
        if len(paths) > 1:
            return (
                f"'{name}' appears in more than one place: {', '.join(paths)}. "
                "Call again with one of these paths in by."
            )

    keeping = _values_text(keep) if keep else "nothing fixed"
    origin = (
        f"\nKept from {same_as}: {kept_from or 'nothing, every attribute was given'}."
        if same_as
        else ""
    )
    seen: dict[str, set[str]] = {str(name): set() for name in keep}
    kept = [(label, o) for label, o in options if _available(o) and _keeps(o, keep, seen)]
    if not kept:
        listed = "; ".join(
            f"{name}: {', '.join(sorted(vals)) or 'none'}" for name, vals in seen.items()
        )
        return (
            f"No available option keeps {keeping}. The values that exist are {listed}. "
            "Ask the customer which one they want." + origin
        )

    if pick == "all":
        return _list_all(kept, by, names, keeping) + origin

    scored = [(v, label, o) for label, o in kept if (v := _value(o, by)) is not None]
    if not scored:
        fields = _numeric_fields(_parts(kept[0][1])[0])
        return (
            f"No option has a number for '{by}'. Fields with numbers or clock times: "
            f"{', '.join(fields)}. For a length of time, subtract two clock times, for example "
            "'arrival_field - departure_field'."
        )
    scored.sort(key=lambda s: s[0], reverse=(pick != "lowest"))
    value, label, option = scored[0]
    unit = _unit(option, by, names)
    rest = ", ".join(f"{name} ({_fmt(v)})" for v, name, _ in scored[1:4])
    return (
        f"Chosen: {label}, {by} {_fmt(value)}{unit}, the {pick} of {len(scored)} available "
        f"option(s) that keep {keeping}.\n{json.dumps(option)}"
        + (f"\nNext: {rest}." if rest else "")
        + origin
    )


def _matching_calls(records: list[LookupRecord], lookup: str, wanted: str) -> list[LookupRecord]:
    """The records of a lookup whose arguments match ``wanted``: any argument value equal to it,
    or, written as ``name=value`` pairs separated by ``;``, each named argument equal to its
    value. Matched without regard to case."""
    calls = [r for r in records if r[0].lower() == lookup.lower()]
    if not wanted:
        return calls
    if "=" in wanted:
        pairs = [p.split("=", 1) for p in wanted.split(";") if p.strip()]
        if all(len(p) == 2 for p in pairs):
            named = [
                r
                for r in calls
                if all(
                    any(
                        str(k).strip().lower() == n.strip() and _same(v, value)
                        for k, v in r[1].items()
                    )
                    for n, value in pairs
                )
            ]
            if named:
                return named
    return [r for r in calls if any(_same(v, wanted) for v in r[1].values())]


def _telling_apart(calls: list[dict[str, Any]]) -> tuple[str, Any]:
    """An argument of the latest call, with its value, that another call does not share."""
    latest = calls[-1]
    for name, value in latest.items():
        if any(not _same(other.get(name), value) for other in calls[:-1]):
            return name, value
    name = next(iter(latest), "name")
    return name, latest.get(name, "value")


def _parse(output: str) -> Any:
    """A tool's output as data: JSON, or the text Python writes for a list or dict, which is what
    the history holds when a tool returns one. None when it is neither."""
    try:
        return json.loads(output)
    except ValueError:
        pass
    try:
        data = ast.literal_eval(output)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None
    return data if isinstance(data, (list, dict)) else None


def _list_all(kept: list[tuple[str, Option]], by: str, names: list[str], keeping: str) -> str:
    """Every kept option on its own line, best first by ``by`` when one is given."""
    rows: list[tuple[float | None, str, Option]] = [
        (_value(o, by) if by else None, label, o) for label, o in kept
    ]
    if by:
        rows.sort(key=lambda r: (r[0] is None, -(r[0] or 0.0)))
    lines = []
    for value, label, option in rows[:_LIST_LIMIT]:
        measure = f", {by} {_fmt(value)}{_unit(option, by, names)}" if value is not None else ""
        lines.append(f"{label}{measure}: {json.dumps(option)}")
    head = f"{len(kept)} available option(s) keep {keeping}"
    head += f", by {by} from highest:" if by else ":"
    note = ""
    if len(kept) > _LIST_LIMIT:
        note = (
            f"\nShowing {_LIST_LIMIT} of {len(kept)}. Add attributes to keep_same to narrow "
            "the list."
        )
    return head + "\n" + "\n".join(lines) + note


def _unit(option: Option, by: str, names: list[str]) -> str:
    if " - " not in by:
        return ""
    values = _field(_parts(option)[0], names[-1])[1]
    return " minutes" if any(_is_clock(v) for v in values) else ""


def _numeric_fields(part: dict[str, Any]) -> list[str]:
    """The dotted paths in an object whose values are numbers or clock times."""
    fields: list[str] = []

    def walk(node: dict[str, Any], prefix: str) -> None:
        for k, v in node.items():
            here = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                walk(v, here)
            elif _number(v) is not None and here not in fields:
                fields.append(here)

    walk(part, "")
    return fields


def _find_option(
    records: list[LookupRecord], wanted: str, id_fields: Sequence[str]
) -> dict[str, Any] | None:
    """The object in any record whose id field or key equals ``wanted``, from the latest record."""
    target = wanted.strip().lower()

    def visit(node: Any, key: str) -> dict[str, Any] | None:
        if isinstance(node, dict):
            if key.strip().lower() == target or any(
                _same(node[name], wanted) for name in _id_names(node, id_fields)
            ):
                return node
            for k, v in node.items():
                found = visit(v, str(k))
                if found is not None:
                    return found
        elif isinstance(node, list):
            for v in node:
                found = visit(v, "")
                if found is not None:
                    return found
        return None

    for _, _, output in reversed(records):
        data = _parse(output)
        if data is None:
            continue
        found = visit(data, "")
        if found is not None:
            return found
    return None


def _attributes(option: dict[str, Any], id_fields: Sequence[str]) -> dict[str, Any]:
    """The attributes of an option that another option can keep: the scalar values under its
    attribute sub-object, or its own scalar fields apart from its id and availability."""
    for name in _ATTRIBUTE_FIELDS:
        sub = option.get(name)
        if isinstance(sub, dict) and sub:
            return {k: v for k, v in sub.items() if _scalar(v)}
    skip = set(_id_names(option, id_fields)) | set(_AVAILABILITY_FIELDS)
    return {k: v for k, v in option.items() if k not in skip and _scalar(v)}


def _id_names(option: dict[str, Any], id_fields: Sequence[str]) -> list[str]:
    """The fields of an option that name it, in the order they are tried: those in
    ``id_fields``, then any other whose name ends in ``_id``."""
    named = [name for name in id_fields if name in option]
    named += [str(k) for k in option if str(k).endswith("_id") and k not in named]
    return named


def _scalar(value: Any) -> bool:
    return value is not None and not isinstance(value, (dict, list))


def _values_text(arguments: dict[str, Any]) -> str:
    return ", ".join(
        f"{k.replace('_', ' ')} {v}" for k, v in arguments.items() if v not in (None, "", [], {})
    )


def _options(data: Any, id_fields: Sequence[str]) -> list[tuple[str, Option]]:
    """The largest set of options in a record: a list of objects, an object whose values are
    objects, or a list of connections (each a list of objects, taken as one option).

    An option is an object with at least one plain value of its own, so a wrapper around a set
    (``{"variants": {...}}``) is not taken for an option. A set, once found, is not searched
    further: the lists inside its options (the legs of a connection, the reviews of a hotel) are
    parts of those options, not options to compare."""
    best: list[tuple[str, Option]] = []

    def label(key: str, value: Option) -> str:
        if isinstance(value, list):
            return "+".join(label(key, part) for part in value)
        for name in _id_names(value, id_fields):
            if isinstance(value.get(name), (str, int)):
                return str(value[name])
        return key

    def option(node: Any) -> bool:
        return isinstance(node, dict) and any(_scalar(v) for v in node.values())

    def connection(node: Any) -> bool:
        return isinstance(node, list) and bool(node) and all(isinstance(x, dict) for x in node)

    def visit(node: Any) -> None:
        nonlocal best
        found: list[tuple[str, Option]] = []
        if isinstance(node, list) and node and all(option(x) for x in node):
            found = [(label(str(i), x), x) for i, x in enumerate(node)]
        elif isinstance(node, list) and node and all(connection(x) for x in node):
            found = [(label(str(i), x), x) for i, x in enumerate(node)]
        elif isinstance(node, dict) and node and all(option(x) for x in node.values()):
            found = [(label(str(k), x), x) for k, x in node.items()]
        if found:
            if len(found) > len(best):
                best = found
            return
        children = (
            node.values() if isinstance(node, dict) else node if isinstance(node, list) else []
        )
        for child in children:
            visit(child)

    visit(data)
    return best


def _field(option: dict[str, Any], path: str) -> tuple[list[str], list[Any]]:
    """The paths and values under a field name anywhere in an option, or the one value at a
    dotted path."""
    if "." in path:
        node: Any = option
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return [], []
            node = node[part]
        return [path], [node]
    paths: list[str] = []
    values: list[Any] = []

    def visit(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                here = f"{prefix}.{k}" if prefix else k
                if k.lower() == path.lower():
                    paths.append(here)
                    values.append(v)
                visit(v, here)

    visit(option, "")
    return paths, values


def _number(value: Any) -> float | None:
    """A value as a number: numbers as they are, a clock time (with a +N day suffix) as minutes,
    or the number a text starts with. A date is not a number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        clock = _CLOCK.match(value)
        if clock:
            hours, minutes, _, days = clock.groups()
            return int(hours) * 60 + int(minutes) + int(days or 0) * _MINUTES_PER_DAY
        if _DATE.match(value):
            return None
        lead = _LEADING.match(value)
        if lead:
            return float(lead.group(1).replace(",", ""))
    return None


def _parts(option: Option) -> list[dict[str, Any]]:
    return option if isinstance(option, list) else [option]


def _value(option: Option, by: str) -> float | None:
    """The number to compare for an option. ``A - B`` is A of its last part minus B of its first
    part; a plain field adds up over the parts, except clock times, which come from the last
    part."""
    if " - " in by:
        later, earlier = (s.strip() for s in by.split(" - ", 1))

        parts = _parts(option)
        ends = [found for p in parts if (found := _first_number(p, later)) is not None]
        starts = [found for p in parts if (found := _first_number(p, earlier)) is not None]
        if len(ends) < len(parts) or len(starts) < len(parts):
            return None
        end_values = [n for _, n in ends]
        start_values = [n for _, n in starts]
        if not all(_is_clock(v) for v, _ in ends + starts):
            return end_values[-1] - start_values[0]
        # Clock times: add each part and each wait between parts. A step that runs backwards
        # crossed midnight without a day mark, so it runs forward to the next day instead; a
        # step that a day mark makes a day or longer keeps its whole days.
        total = 0.0
        for i in range(len(parts)):
            total += _forward(end_values[i] - start_values[i])
            if i + 1 < len(parts):
                total += _forward(start_values[i + 1] - end_values[i])
        return total
    numbers: list[float] = []
    clock = False
    for part in _parts(option):
        found = _first_number(part, by)
        if found is None:
            return None
        clock = clock or _is_clock(found[0])
        numbers.append(found[1])
    if not numbers:
        return None
    return numbers[-1] if clock else sum(numbers)


def _forward(minutes: float) -> float:
    return minutes % _MINUTES_PER_DAY if minutes < 0 else minutes


def _first_number(part: dict[str, Any], name: str) -> tuple[Any, float] | None:
    """The first value under a field name that is a number, with that number."""
    for value in _field(part, name)[1]:
        number = _number(value)
        if number is not None:
            return value, number
    return None


def _is_clock(value: Any) -> bool:
    return isinstance(value, str) and _CLOCK.match(value) is not None


def _same(value: Any, wanted: Any) -> bool:
    return str(value).strip().lower() == str(wanted).strip().lower()


def _available(option: Option) -> bool:
    for part in _parts(option):
        if part.get("available") is False:
            return False
        status = part.get("status")
        if status is not None and str(status).lower() not in ("available", "active", "true"):
            return False
    return True


def _keeps(option: Option, keep: dict[str, Any], seen: dict[str, set[str]]) -> bool:
    """Whether every part of an option has each attribute in ``keep`` with the wanted value.
    The values each attribute takes across the options are collected into ``seen``."""
    ok = True
    for name, value in keep.items():
        for part in _parts(option):
            values = _field(part, str(name))[1]
            seen[str(name)].update(str(v) for v in values if not isinstance(v, (dict, list)))
            if not any(_same(v, value) for v in values):
                ok = False
    return ok


def _fmt(n: float) -> str:
    return str(int(n)) if n == int(n) else f"{n:.2f}"
