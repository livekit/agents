from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from livekit import rtc

from .. import llm
from ..log import logger
from ..utils.aio import cancel_and_wait
from .agent_session import AgentSession
from .events import CloseEvent, ConversationItemAddedEvent

SUGGESTIONS_ATTRIBUTE = "lk.agent.suggestions"
"""The participant attribute the default publisher writes: a JSON list of ``{label, value}``."""

DEFAULT_INSTRUCTIONS = """\
You help the USER of a voice conversation with an AI agent. Given the conversation so far, \
suggest short things the user could say next, so someone unsure what to say has a line ready.

How to choose:
- Each reply is a natural first-person line, one or two short sentences, answering exactly what \
the agent just said and nothing more.
- The user reads the line out loud, so write it the way people speak: no symbols or \
abbreviations.
- Never invent names, dates, numbers or amounts the conversation doesn't contain.
- If the agent offered choices, pick from them, in the agent's words.
- Put the most useful reply first.
- If the agent is still doing something it said it would do ("one moment", "let me check"), the \
user just waits: suggest nothing.
- Write in the language of the conversation.
"""

_OUTPUT_FORMAT = """
Suggest at most {max_suggestions}. Each has a label of three words or fewer, for a button, and \
the exact words the user says. Reply with JSON only, no markdown, in exactly this shape:
{{"suggestions": [{{"label": "...", "value": "..."}}]}}
"""


class Suggestion(BaseModel):
    """One suggested reply: a short ``label`` for a button and the ``value`` the user says."""

    label: str
    value: str


PublishFn = Callable[[list[Suggestion]], Awaitable[None]]


class SuggestedReplies:
    """Suggests what the user could say next, after each of the agent's turns.

    After every assistant message, a separate text ``llm`` reads the recent conversation and
    proposes a few short replies the user could give. By default they are published on the
    agent participant as the ``lk.agent.suggestions`` attribute (a JSON list of
    ``{"label", "value"}``), which a frontend can render as clickable chips.

    It never touches the agent's own reply and only reads finished assistant messages, so it
    works with any session model, realtime models included.

    It is opt-in: nothing happens until :meth:`attach` is called.

    Example:
        ```python
        SuggestedReplies(session, ctx.room, llm=inference.LLM("openai/gpt-4.1-mini")).attach()
        ```
    """

    def __init__(
        self,
        session: AgentSession[Any],
        room: rtc.Room,
        *,
        llm: llm.LLM,
        instructions: str | Callable[[], str | None] | None = None,
        max_suggestions: int = 3,
        history_turns: int = 8,
        timeout: float = 10.0,
        publish: PublishFn | None = None,
    ) -> None:
        """
        Args:
            session: The session whose assistant messages trigger suggestions.
            room: The room whose local participant the default publisher writes to.
            llm: The text model that writes the suggestions. It runs beside the session's own
                model, so a small, fast one is enough.
            instructions: What to suggest. A string, or a callable read on every turn (for
                prompts that change during the call); a callable returning ``None`` skips that
                turn. ``None`` uses a generic prompt. The JSON output format is always added.
            max_suggestions: The most suggestions published per turn.
            history_turns: How many recent user and assistant messages the model sees.
            timeout: Seconds to wait for the model before giving up on a turn.
            publish: Called with the suggestions instead of setting the
                ``lk.agent.suggestions`` attribute. It receives ``[]`` to clear them.
        """
        if max_suggestions < 1:
            raise ValueError("max_suggestions must be at least 1")
        if history_turns < 1:
            raise ValueError("history_turns must be at least 1")

        self._session = session
        self._room = room
        self._llm = llm
        self._instructions = instructions
        self._max_suggestions = max_suggestions
        self._history_turns = history_turns
        self._timeout = timeout
        self._publish_fn = publish or self._set_attribute
        self._task: asyncio.Task[None] | None = None
        self._attached = False

    def attach(self) -> SuggestedReplies:
        """Start suggesting after each assistant message, until the session closes.

        Returns:
            This instance, so construction and attaching read as one expression.
        """
        if not self._attached:
            self._attached = True
            self._session.on("conversation_item_added", self._on_item_added)
            self._session.on("close", self._on_close)
        return self

    async def aclose(self) -> None:
        """Stop suggesting and cancel a suggestion still being generated."""
        self._detach()
        if self._task is not None:
            await cancel_and_wait(self._task)
            self._task = None

    def _detach(self) -> None:
        if self._attached:
            self._attached = False
            self._session.off("conversation_item_added", self._on_item_added)
            self._session.off("close", self._on_close)

    def _on_close(self, _: CloseEvent) -> None:
        self._detach()
        if self._task is not None:
            self._task.cancel()
            self._task = None

    def _on_item_added(self, ev: ConversationItemAddedEvent) -> None:
        item = ev.item
        if not isinstance(item, llm.ChatMessage) or item.role not in ("user", "assistant"):
            return

        # anything newer makes a suggestion still being generated stale
        if self._task is not None:
            self._task.cancel()
            self._task = None

        if item.role != "assistant":
            return
        # the user is talking over the agent, maybe reading a suggestion out: leave it up, their
        # turn gets a reply of its own and that reply brings the next suggestions
        if item.interrupted or self._session.user_state == "speaking":
            return

        task = asyncio.create_task(self._run(), name="SuggestedReplies._run")
        task.add_done_callback(self._on_task_done)
        self._task = task

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        if self._task is task:
            self._task = None

    async def _run(self) -> None:
        try:
            await self._publish([])
            instructions = self._resolve_instructions()
            if instructions is None:
                return
            suggestions = await asyncio.wait_for(self._generate(instructions), self._timeout)
        except asyncio.TimeoutError:
            logger.warning("suggested replies timed out", extra={"timeout": self._timeout})
            return
        except Exception:
            logger.exception("failed to generate suggested replies")
            return

        if not suggestions or self._session.user_state == "speaking":
            return
        await self._publish(suggestions)

    def _resolve_instructions(self) -> str | None:
        if self._instructions is None:
            return DEFAULT_INSTRUCTIONS
        if isinstance(self._instructions, str):
            return self._instructions
        return self._instructions()

    async def _generate(self, instructions: str) -> list[Suggestion]:
        chat_ctx = llm.ChatContext()
        chat_ctx.add_message(
            role="system",
            content=instructions + _OUTPUT_FORMAT.format(max_suggestions=self._max_suggestions),
        )
        chat_ctx.add_message(role="user", content=self._conversation_prompt())
        response = await self._llm.chat(chat_ctx=chat_ctx).collect()
        return self._parse(response.text)

    def _conversation_prompt(self) -> str:
        turns = [
            f"{'User' if item.role == 'user' else 'Agent'}: {text}"
            for item in self._session.history.items
            if isinstance(item, llm.ChatMessage)
            and item.role in ("user", "assistant")
            and (text := item.text_content)
        ]
        recent = "\n".join(turns[-self._history_turns :])
        return f"The conversation so far:\n{recent}\n\nWhat could the user say next?"

    def _parse(self, text: str) -> list[Suggestion]:
        items = _suggestion_items(text)
        if items is None:
            logger.warning("suggested replies model returned no suggestion list")
            return []

        suggestions: list[Suggestion] = []
        seen: set[str] = set()
        for raw in items:
            try:
                suggestion = Suggestion.model_validate(raw)
            except ValidationError:
                continue
            label, value = suggestion.label.strip(), suggestion.value.strip()
            if not label or not value or value.casefold() in seen:
                continue
            seen.add(value.casefold())
            suggestions.append(Suggestion(label=label, value=value))
            if len(suggestions) == self._max_suggestions:
                break
        return suggestions

    async def _publish(self, suggestions: list[Suggestion]) -> None:
        try:
            await self._publish_fn(suggestions)
        except Exception:
            logger.exception("failed to publish suggested replies")

    async def _set_attribute(self, suggestions: list[Suggestion]) -> None:
        await self._room.local_participant.set_attributes(
            {SUGGESTIONS_ATTRIBUTE: json.dumps([s.model_dump() for s in suggestions])}
        )


def _suggestion_items(text: str) -> list[Any] | None:
    """The suggestion list in the model's reply, tolerating markdown fences or text around it.

    Accepts a bare list or a ``{"suggestions": [...]}`` object. A fragment that parses but has
    neither shape (such as the single item inside a fenced one-item list) is skipped.
    """
    candidates = [text]
    for open_char, close_char in (("{", "}"), ("[", "]")):
        start, end = text.find(open_char), text.rfind(close_char)
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        items = data.get("suggestions") if isinstance(data, dict) else data
        if isinstance(items, list):
            return items
    return None
