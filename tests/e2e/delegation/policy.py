"""What a sensible model does with each request of a delegation, from the text the scenario put in
it: the person's words, which the test's intent (`Utterance`) gives a meaning, and the text the
backends' tools produced. It reads that text, the chat roles and the facts `agent.py` found in the
framework's notes (`notes`), never the framework's wording, and judges nothing; `agent.py` turns
its intents into the framework's tools and routing calls."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from livekit.agents.llm import ChatContext, ChatItem, ChatMessage

from .director import Part, QuestionsShown, Task, TasksShown, Verdict

if TYPE_CHECKING:
    from .director import Director

# what the frontend says once new work it started is under way
ACKNOWLEDGEMENT = "One moment."
# what a backend's model reports of its tool's steps; a question reaches the person without it
REPORTED = ("update", "say", "result", "fail")


def default(
    director: Director,
    agent: str,
    role: str,
    chat_ctx: ChatContext,
    tools: list[str],
    notes: Mapping[str, list[str]],
) -> list[Part]:
    """A reply as a list of parts: text, a call `{"call": name, "arguments": {...}}`, an intent
    (`start`, `send`, `cancel`) or a router's verdict; the first rule of the model's role that fits
    the request gives it, and none fitting gives an empty reply."""
    if role == "router":
        prompt = chat_ctx.items[-1].text_content or ""  # type: ignore[union-attr]
        return [_route(director, json.loads(prompt))]
    if role == "backend":
        return _backend(director, agent, chat_ctx, tools)
    return _frontend(director, chat_ctx, tools, notes)


def _frontend(
    director: Director, chat_ctx: ChatContext, tools: list[str], notes: Mapping[str, list[str]]
) -> list[Part]:
    """The frontend acts on the person's words, says what the backends' tools produced, and
    acknowledges new work."""
    forwarded, mentioned = notes["forwarded"], notes["mentioned"]
    shown = "\n".join(_text(item) for item in chat_ctx.items)
    said = [
        (index, item.text_content or "")
        for index, item in enumerate(chat_ctx.items)
        if isinstance(item, ChatMessage) and item.role == "user"
    ]
    at, text = said[-1] if said else (-1, "")
    utterance = director.meant(text, [words for _, words in said].count(text))
    # 1. the person's latest words, with no reply or call for them yet, are acted on by meaning
    # (history can hold a call for earlier words after later ones, so any call does not count)
    if utterance is not None and not any(
        (isinstance(item, ChatMessage) and item.role == "assistant")
        or (
            item.type == "function_call"
            and (text in item.arguments or any(t.id in item.arguments for t in utterance.cancels))
        )
        for item in chat_ctx.items[at + 1 :]
    ):
        calls: list[Part] = []
        reached = [_reached(meant, tools) for meant in utterance.answers + utterance.changes]
        # 1a. words that answer or change a task go to it, or to the task above it this model
        # called, by its ID once the request showed that ID; not through a tool the request says
        # the session already forwards them to by itself
        for task in reached:
            if task is not None and task.backend.name not in forwarded:
                known = task.id if task.id in shown else None
                calls.append({"send": task.backend.name, "request": text, "task": known})
        # 1b. words that cancel a task cancel it by its ID, once the request showed that ID
        for meant in utterance.cancels:
            task = _reached(meant, tools)
            if task is not None and task.id in shown:
                calls.append({"cancel": task.backend.name, "task": task.id})
        # 1c. words that start work on a backend call it with the words as the request
        for backend in utterance.starts:
            if backend.name in tools and backend.name not in forwarded:
                calls.append({"start": backend.name, "request": text})
        if calls:
            return calls
        # 1d. else the reply the test gave, then each result or failure that the request shows
        # after the person's words and it has not said, then each question it was given to ask and
        # has not asked; one the list of open tasks only mentions is not asked again
        reply = [] if utterance.reply is None else [utterance.reply]
        after = "\n".join(_text(item) for item in chat_ctx.items[at + 1 :])
        reply += [t for t in _unsaid(director, chat_ctx, ("result", "fail")) if t in after]
        if reply := reply + _unsaid(director, chat_ctx, ("ask",), mentioned):
            return [" ".join(reply)]
        # 1e. else words the session forwards by itself are acknowledged
        if any(task is not None and task.backend.name in forwarded for task in reached):
            return [ACKNOWLEDGEMENT]
        return []
    # 2. text the tools produced that it was shown and has not said is said, in shown order,
    # except a question the list of open tasks only mentions
    if unsaid := _unsaid(director, chat_ctx, ("ask", *REPORTED), mentioned):
        return [" ".join(unsaid)]
    # 3. the output of a call that failed, or of one that is no backend's tool (a cancel), is said
    # as it was shown, unless it holds text a tool produced, which rule 2 says
    replies = [_text(i) for i in chat_ctx.items if i.type == "message" and i.role == "assistant"]
    called = {item.call_id: item.name for item in chat_ctx.items if item.type == "function_call"}
    outcomes = [
        item.output
        for item in chat_ctx.items
        if item.type == "function_call_output"
        and item.output
        and (item.is_error or called.get(item.call_id) not in director.backends)
        and not any(text in item.output for text, _ in director.produced)
    ]
    if due := [
        outcome
        for outcome in dict.fromkeys(outcomes)
        if sum(outcome in reply for reply in replies) < outcomes.count(outcome)
    ]:
        return [" ".join(due)]
    # 4. the output of a call that started new work (it names no task) is acknowledged; an
    # instruction for this request alone can follow it
    last = next(
        (
            item
            for item in reversed(chat_ctx.items)
            if not (isinstance(item, ChatMessage) and item.role in ("system", "developer"))
        ),
        None,
    )
    call = next(
        (
            item
            for item in chat_ctx.items
            if item.type == "function_call"
            and last is not None
            and last.type == "function_call_output"
            and item.call_id == last.call_id
        ),
        None,
    )
    tasks = [task for backend in director.backends.values() for task in backend.tasks.values()]
    if call is not None and not any(task.id in call.arguments for task in tasks):
        return [ACKNOWLEDGEMENT]
    return []


def _reached(meant: Task, tools: list[str]) -> Task | None:
    """The task the person means, or the task above it, whose backend this model calls."""
    return next((task for task in meant.lineage if task.backend.name in tools), None)


def _unsaid(
    director: Director,
    chat_ctx: ChatContext,
    kinds: tuple[str, ...],
    mentioned: Sequence[str] = (),
) -> list[str]:
    """Text of `kinds` the tools produced that the request shows, beyond the questions it only
    `mentioned`, and this model said fewer times than it was produced, in the order shown."""
    said = [
        item.text_content or ""
        for item in chat_ctx.items
        if isinstance(item, ChatMessage) and item.role == "assistant"
    ]
    shown = "\n".join(
        _text(item)
        for item in chat_ctx.items
        if not (isinstance(item, ChatMessage) and item.role == "assistant")
    )
    due = {
        text
        for (text, kind), count in director.produced.items()
        if kind in kinds
        and shown.count(text) > sum(question.count(text) for question in mentioned)
        and sum(text in reply for reply in said) < count
    }
    return sorted(due, key=shown.index)


def _text(item: ChatItem) -> str:
    if isinstance(item, ChatMessage):
        return item.text_content or ""
    if item.type == "function_call":
        return item.arguments
    if item.type == "function_call_output":
        return item.output
    return ""


def _route(director: Director, prompt: QuestionsShown | TasksShown) -> Verdict:
    """A router judges the latest time the person said these words: which presented questions
    they answer, or where a call carrying them goes."""
    said = director.utterances.get(prompt["words"])
    utterance = said[-1] if said else None
    if "questions" in prompt:
        # 1. words the test marked unclear are unclear
        if utterance is not None and utterance.unclear:
            return {"answers": [], "unclear": True}
        # 2. else they answer the questions asked by the tasks they answer, or tasks below those
        asked = {
            question
            for task in (utterance.answers if utterance is not None else ())
            for reached in task.lineage
            for question in reached.asked
        }
        return {"answers": [q for q in prompt["questions"] if q in asked], "unclear": False}
    aimed = {
        reached.id
        for task in (utterance.answers + utterance.changes if utterance is not None else ())
        for reached in task.lineage
    }
    # 3. a call reaches the task it names, else a task the words are meant for: it responds
    # with the answer that task holds when that is these words, else continues the task
    for task, held in prompt["tasks"].items():
        if task == prompt["selected"] or (prompt["selected"] is None and task in aimed):
            return {"route": "respond" if prompt["words"] in held else "continue", "task": task}
    # 4. else it is new work
    return {"route": "new"}


def _backend(director: Director, agent: str, chat_ctx: ChatContext, tools: list[str]) -> list[Part]:
    """A backend hands each message to its tool, passes a nested backend's work on, and reports what
    its tool produced."""
    # an instruction for this request alone can follow the message or output it answers
    last = next(
        item
        for item in reversed(chat_ctx.items)
        if not (isinstance(item, ChatMessage) and item.role in ("system", "developer"))
    )
    calls = [item for item in chat_ctx.items if item.type == "function_call"]
    shown = "\n".join(_text(item) for item in chat_ctx.items)
    if isinstance(last, ChatMessage) and last.role == "user":
        text = last.text_content or ""
        said = director.utterances.get(text, [])
        # words for several of this backend's tasks reach it once per task
        copies = sum(
            isinstance(item, ChatMessage) and item.role == "user" and item.text_content == text
            for item in chat_ctx.items
        )
        utterance = said[-1] if said else None
        for meant in said:
            aimed = meant.answers + meant.changes
            copies -= max(1, sum(any(r.backend.name == agent for r in t.lineage) for t in aimed))
            if copies <= 0:
                utterance = meant
                break
        meant_tasks = (utterance.answers + utterance.changes) if utterance is not None else ()
        below = [
            task
            for meant in meant_tasks
            if (task := _reached(meant, tools)) is not None and task.backend.name != agent
        ]
        acts = [call for call in calls if call.name == "act"]
        # 1. the person's yes to its proposed action calls the protected tool again, unchanged
        if (
            acts
            and utterance is not None
            and any(t.backend.name == agent for t in utterance.approves)
        ):
            return [{"call": "act", "arguments": json.loads(acts[-1].arguments)}]
        # 2. words for a task it started on a nested backend go to that task
        if below:
            return [
                {"send": t.backend.name, "request": text, "task": t.id if t.id in shown else None}
                for t in below
            ]
        # 3. a change to its own task while its tool holds the task is noted: a second call
        # would wait for steps the test gives the first
        if utterance is not None and any(
            task.backend.name == agent and not task.idle for task in utterance.changes
        ):
            # its own words reach the person as a tool's text does
            director.produced[f"Noted: {text}", "result"] += 1
            return [f"Noted: {text}"]
        # 4. any other message goes to its tool
        return [{"call": "work", "arguments": {"request": text}}]
    # 5. a request its tool handed over is a call of that nested backend
    for backend, request in director.handed:
        if backend in tools and request in shown and not any(request in c.arguments for c in calls):
            return [{"start": backend, "request": request}]
    # 6. an action its tool proposed is a call of the protected tool
    for action in director.proposed:
        if action in shown and not any(action in call.arguments for call in calls):
            return [{"call": "act", "arguments": {"action": action}}]
    # 7. text its tool produced that it was shown and has not said is said
    if unsaid := _unsaid(director, chat_ctx, REPORTED):
        return [" ".join(unsaid)]
    return []
