from __future__ import annotations

import contextvars
import inspect
import logging
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from typing import cast

from .. import _core
from .._generated.a2a_client import Message
from .._generated.run_result import _Settled
from .._generated.storage_class import TaskRecord
from .._generated.storage_turn import HandlerOutput, ToolExecution, TurnContext
from ..llm import ChatContext, ChatMessage
from ..log import logger
from ..voice.agent_run import RunHooks, reset_run_hooks, set_run_hooks
from . import StorageError, Thread
from .context import ContextStore

_Handler = Callable[["A2ASessionContext"], Awaitable[object] | AsyncIterator[str]]


class A2ASessionContext:
    """What an ``@server.a2a_session`` handler receives: the turn as loaded, and the ways to
    report back. ``message`` is the batch as one user message, ``messages`` each message with its
    channel and time; ``message_history`` the partition's history; ``store`` supports explicit
    context persistence; ``caller_history`` a delegating caller's conversation when it
    sent one."""

    def __init__(
        self,
        turn: TurnContext,
        reports: _core._core_HandlerTurn,
        *,
        store: ContextStore,
        thread: Thread,
    ) -> None:
        self.message = cast(ChatMessage, turn.message)
        self.messages: list[Message] = list(turn.batch)
        self.message_history: ChatContext = ChatContext([row.payload for row in turn.history])
        self.store = store
        self.thread = thread
        self.task_id = turn.task_id
        self.tasks: list[TaskRecord] = list(turn.tasks)
        self.caller_history: ChatContext | None = (
            ChatContext.from_dict(turn.caller_history) if turn.caller_history is not None else None
        )
        self._events: list[ToolExecution] = []
        self._interrupted = False
        self._reports = reports

    async def update(self, text: str) -> None:
        """A ``working`` status frame to the client: progress, as the person hears it. Waits
        while the turn holds 64 unread reports."""
        self._events.append(ToolExecution(phase="update", text=text))
        await self._reports.progress(text)

    async def stream(self, source: AsyncIterable[str]) -> str:
        """Forward tokens as they arrive, after a checkpoint before the first one."""
        if await self._reports.checkpoint():
            self._interrupted = True
            return ""

        parts: list[str] = []
        async for text in source:
            parts.append(text)
            await self._reports.token(text)

        return "".join(parts)


class _TurnLogHandler(logging.Handler):
    """Only forward logs from this context's handler or one of its run callbacks."""

    active = contextvars.ContextVar["_TurnLogHandler | None"]("turn_log_handler", default=None)

    def filter(self, record: logging.LogRecord) -> bool:
        return self.active.get() is self and not getattr(record, "telemetry_export", False)

    def emit(self, record: logging.LogRecord) -> None:
        from .. import cli, telemetry
        from ..voice.agent_run import _run_hooks

        job = telemetry._callback_job.get()
        if job is None or _run_hooks.get() is None:
            return
        try:
            normalized = cli._job_log_record(record, self.formatter or logging.Formatter())
            job.record_log(normalized, telemetry._current())
        except Exception:
            self.handleError(record)


class _TurnHost:
    def __init__(self, handler: _Handler, *, thread: Thread) -> None:
        self._handler = handler
        self._thread = thread

    async def _core_handle(
        self, ctx: TurnContext, reports: _core._core_HandlerTurn
    ) -> HandlerOutput:
        thread = self._thread
        if thread.id != ctx.thread_id:
            thread = Thread(thread._storage, ctx.thread_id, partition_key=ctx.partition_key)
        activation = await _core._core_ContextStores(thread._storage.threads).turn(
            ctx.thread_id,
            ctx.partition_key,
            ctx.context_scopes,
            routing_state=ctx.state,
            read_only=ctx.read_only,
        )
        activation.set_session_sink(reports)
        context = A2ASessionContext(
            ctx,
            reports,
            store=ContextStore(activation=activation, scope_id=ctx.context_scope_id, thread=thread),
            thread=thread,
        )
        results: list[_Settled] = []
        hooks = RunHooks(
            checkpoint=reports.checkpoint,
            on_result=results.append,
            output=reports,
            on_token=reports.token,
            thread=thread,
            task_id=ctx.task_id,
            channel=ctx.channel,
            store=context.store,
            delegated=ctx.delegated,
            delegation_chain=tuple(
                entry
                for message in ctx.batch
                for entry in _core._core_delegation_chain(
                    message.metadata.application or {} if message.metadata is not None else {}
                )
            ),
        )

        token = set_run_hooks(hooks)
        try:
            call = self._handler(context)
            if inspect.isasyncgen(call):
                async with aclosing(call):
                    text = await context.stream(_texts(call))
                # the outcome is the last run the handler streamed, else the text it yielded
                output: object = results[-1] if results else text
            else:
                output = await cast(Awaitable[object], call)
        except StorageError:
            raise
        except Exception as e:
            logger.exception(
                "the a2a_session handler raised; the task fails",
                extra={"partition_key": ctx.partition_key, "taskId": ctx.task_id},
            )
            return self._output(
                context,
                None,
                results,
                interrupted=hooks.interrupted,
                error=f"{type(e).__name__}: {e}",
            )
        finally:
            reset_run_hooks(token)
            context.store._close()

        return self._output(context, output, results, interrupted=hooks.interrupted)

    def _output(
        self,
        ctx: A2ASessionContext,
        output: object,
        results: list[_Settled],
        *,
        interrupted: bool,
        error: str | None = None,
    ) -> HandlerOutput:
        return _core.normalize_handler_output(
            HandlerOutput(
                output=None,
                new_items=[],
                state=ctx.store._activation.session_state,
                scope_writes=ctx.store._scope_writes,
                app_writes=ctx.store._statements,
                usage=[],
                input_required=None,
                pending_call=None,
                interrupted=ctx._interrupted or interrupted,
                metadata={},
                tool_executions=list(ctx._events),
                error=error,
                status=None,
            ),
            output,
            results,
        )


async def _texts(handler: AsyncIterator[object]) -> AsyncIterator[str]:
    async for chunk in handler:
        if not isinstance(chunk, str):
            raise TypeError(
                f"an a2a_session handler yields the answer's text as str, not {type(chunk).__name__}"
            )
        yield chunk


__all__ = [
    "A2ASessionContext",
]
