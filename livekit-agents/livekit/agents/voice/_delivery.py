from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from .. import llm, utils
from ..llm.duplex_adapter import _DuplexRealtimeSession
from ..log import logger

if TYPE_CHECKING:
    from .agent_activity import AgentActivity
    from .speech_handle import SpeechHandle

_MAX_RESULT_CHARS = 400


def _truncate(text: str, limit: int = _MAX_RESULT_CHARS) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return f"{text[: limit - 3]}..."


def _spoken_text(speech: SpeechHandle) -> str:
    last_tool_idx = -1
    for idx, item in enumerate(speech.chat_items):
        if item.type == "function_call_output":
            last_tool_idx = idx
    parts = [
        item.text_content
        for item in speech.chat_items[last_tool_idx + 1 :]
        if isinstance(item, llm.ChatMessage) and item.role == "assistant" and item.text_content
    ]
    return " ".join(parts).strip()


def _format_delivery_note(
    items: Sequence[_PendingDelivery], *, heard: str, include_content: bool = False
) -> str:
    tool_items = [item for item in items if item.kind == "tool"]
    delegation_items = [item for item in items if item.kind == "delegation"]
    parts: list[str] = []

    if heard:
        parts.append(
            f'Your last reply was cut off after the user heard: "{_truncate(heard)}". '
            "Do not repeat what they already heard; still deliver only the remaining part."
        )
    else:
        parts.append(
            "Your reply was cut off before the user heard it (or the user spoke before you started)."
        )

    if tool_items:
        names = ", ".join(dict.fromkeys(item.name or item.id for item in tool_items))
        tool_note = (
            f"The completed tool call(s) ({names}) are already done—do not call them again. "
            "Still tell the user the result."
        )
        if include_content:
            summaries = "; ".join(
                f"{item.name or item.id}: {_truncate(item.content)}"
                for item in tool_items
                if item.content
            )
            if summaries:
                tool_note = f"{tool_note} Result(s): {summaries}"
        parts.append(tool_note)

    if delegation_items:
        if include_content:
            responses = "; ".join(
                _truncate(item.content) for item in delegation_items if item.content
            )
            parts.append(f"Still deliver the delegated response to the user: {responses}")
        else:
            parts.append("Still deliver the delegated response to the user.")

    return " ".join(parts)


@dataclass
class _PendingDelivery:
    kind: Literal["tool", "delegation"]
    id: str
    name: str | None
    content: str
    speech: SpeechHandle | None = None
    noted_floor_taken: bool = False


class _DeliveryTracker:
    """Tracks tool and delegation results until a speech telling them completes uninterrupted."""

    def __init__(self, activity: AgentActivity) -> None:
        self._activity = activity
        self._pending: list[_PendingDelivery] = []
        self._watched_speeches: set[SpeechHandle] = set()
        self._sync_tasks: set[asyncio.Task[None]] = set()
        self._pending_note: str | None = None
        self._rt_note_id: str | None = None
        self._closed = False

    def note_for_speech(self, speech: SpeechHandle) -> str | None:
        if self._closed or self._pending_note is None:
            return None
        if any(p.speech is speech or p.speech is None for p in self._pending):
            return self._pending_note
        return None

    def track_tool_outputs(
        self, outputs: Sequence[llm.FunctionCallOutput], *, speech: SpeechHandle | None
    ) -> None:
        if self._closed:
            return
        added = False
        for out in outputs:
            if not out.reply_required:
                continue
            existing = next(
                (p for p in self._pending if p.kind == "tool" and p.id == out.call_id), None
            )
            if existing is not None:
                existing.speech = speech
                existing.noted_floor_taken = False
            else:
                self._pending.append(
                    _PendingDelivery(
                        kind="tool",
                        id=out.call_id,
                        name=out.name or out.call_id,
                        content=out.output,
                        speech=speech,
                    )
                )
            added = True

        if not added:
            return

        if speech is not None:
            self._watch_speech(speech)
        elif self._activity._session.user_state == "speaking":
            self._notify_floor_taken()

    def record_interrupted_tool_outputs(self, outputs: Sequence[llm.FunctionCallOutput]) -> None:
        if self._closed or not outputs:
            return
        new_items: list[_PendingDelivery] = []
        for out in outputs:
            if any(p.kind == "tool" and p.id == out.call_id for p in self._pending):
                continue
            item = _PendingDelivery(
                kind="tool",
                id=out.call_id,
                name=out.name or out.call_id,
                content=out.output,
                speech=None,
                noted_floor_taken=True,
            )
            self._pending.append(item)
            new_items.append(item)

        if new_items:
            self._send_note(new_items, heard="")

    def track_delegated_response(self, delegation_id: str | None, text: str) -> None:
        if self._closed or not text:
            return
        item_id = delegation_id or utils.shortuuid("del_")
        self._pending.append(
            _PendingDelivery(
                kind="delegation",
                id=item_id,
                name=None,
                content=text,
                speech=None,
            )
        )
        if self._activity._session.user_state == "speaking":
            self._notify_floor_taken()

    def on_speech_started(self, speech: SpeechHandle) -> None:
        if self._closed or not self._pending:
            return
        bound = False
        for item in self._pending:
            if item.speech is None:
                item.speech = speech
                item.noted_floor_taken = False
                bound = True
        if bound:
            self._watch_speech(speech)

    def on_user_state_changed(self, new_state: str) -> None:
        if self._closed or new_state != "speaking":
            return
        self._notify_floor_taken()

    def _watch_speech(self, speech: SpeechHandle) -> None:
        if speech in self._watched_speeches:
            return
        if speech.done():
            self._on_speech_done(speech)
            return
        self._watched_speeches.add(speech)
        speech.add_done_callback(self._on_speech_done)

    def _on_speech_done(self, speech: SpeechHandle) -> None:
        self._watched_speeches.discard(speech)
        if self._closed:
            return
        items = [p for p in self._pending if p.speech is speech]
        if not items:
            return

        duplex_cutoff = (
            self._activity._rt_overlapping_speech_enabled
            and self._activity._session.user_state == "speaking"
        )
        if not speech.interrupted and not duplex_cutoff:
            if _spoken_text(speech):
                item_ids = {id(item) for item in items}
                self._pending = [p for p in self._pending if id(p) not in item_ids]
                if not self._pending:
                    self._clear_note()
            else:
                for item in items:
                    item.speech = None
                    item.noted_floor_taken = True
            return

        heard = _spoken_text(speech)
        for item in items:
            item.speech = None
            item.noted_floor_taken = True
        self._send_note(items, heard=heard)

    def _notify_floor_taken(self) -> None:
        items = [p for p in self._pending if p.speech is None and not p.noted_floor_taken]
        if not items:
            return
        for item in items:
            item.noted_floor_taken = True
        self._send_note(items, heard="")

    def _send_note(self, items: Sequence[_PendingDelivery], *, heard: str) -> None:
        rt_session = self._activity._rt_session

        if isinstance(rt_session, _DuplexRealtimeSession):
            note = _format_delivery_note(items, heard=heard, include_content=True)
            rt_session.duplex_session._send_delivery_note(note)
            return

        note = _format_delivery_note(items, heard=heard, include_content=False)
        self._pending_note = note

        if (
            rt_session is not None
            and isinstance(self._activity.llm, llm.RealtimeModel)
            and self._activity.llm.capabilities.mutable_chat_context
            and self._activity.llm.capabilities.auto_tool_reply_generation
        ):
            self._schedule_rt_sync()

    def _clear_note(self) -> None:
        self._pending_note = None
        if self._rt_note_id is not None:
            self._schedule_rt_sync()

    def _schedule_rt_sync(self) -> None:
        task = asyncio.create_task(
            self._sync_rt_chat_ctx(), name="DeliveryTracker.sync_rt_chat_ctx"
        )
        self._sync_tasks.add(task)
        task.add_done_callback(self._sync_tasks.discard)

    async def _sync_rt_chat_ctx(self) -> None:
        rt_session = self._activity._rt_session
        if rt_session is None:
            return
        try:
            async with self._activity._rt_chat_ctx_lock:
                chat_ctx = rt_session.chat_ctx.copy()
                if self._rt_note_id is not None:
                    chat_ctx.items[:] = [
                        item for item in chat_ctx.items if item.id != self._rt_note_id
                    ]
                    self._rt_note_id = None
                if self._pending_note is not None:
                    msg = llm.ChatMessage(role="system", content=[self._pending_note])
                    self._rt_note_id = msg.id
                    chat_ctx.items.append(msg)
                await rt_session.update_chat_ctx(chat_ctx)
        except llm.RealtimeError as e:
            logger.warning(
                "failed to sync delivery note to realtime session",
                extra={"error": str(e)},
            )

    def detach(self) -> None:
        for task in list(self._sync_tasks):
            task.cancel()
        self._sync_tasks.clear()

    def aclose(self) -> None:
        self._closed = True
        self._pending.clear()
        self._watched_speeches.clear()
        self._pending_note = None
        self._rt_note_id = None
        self.detach()
