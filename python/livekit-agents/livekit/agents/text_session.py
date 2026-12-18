from __future__ import annotations

import asyncio
import contextvars
import weakref
from dataclasses import replace
from typing import Any, Generic

from . import _core, llm, utils
from ._generated import public_text_session as _public, text_session as records
from ._generated.delegation import DelegationOptions
from ._generated.public_text_session import *  # noqa: F403
from ._generated.recording_options import RecordingOptions
from ._generated.run_result import Output_T
from ._recording import recording_request
from .storage.session_state import BoundContext
from .types import DEFAULT_API_CONNECT_OPTIONS
from .voice import Agent, AgentRetries, _BindingContextVar, _LocalAgentTool
from .voice.agent_run import RunHooks, _TextRun, door_hooks, run_resources, settled_result
from .voice.events import Context_T
from .voice.run_result import RunResult, RunStream, _Started


class TextSession(Generic[Context_T, Output_T]):
    """A text conversation. In an A2A handler, ``record`` overrides the server's Cloud
    recording settings for each run. Standalone runs have no Cloud recording target.
    """

    def __init__(
        self,
        *,
        agent: Agent[Context_T, Output_T],
        max_depth: int = 8,
        record: bool | RecordingOptions | None = None,
        delegation: DelegationOptions | None = None,
    ) -> None:
        self._record = recording_request(record)
        self._active: weakref.WeakSet[_TextRun[Any]] = weakref.WeakSet()
        self._agent = agent
        self._max_depth = max_depth
        self._delegation = delegation

    def update_options(self, *, record: bool | RecordingOptions) -> None:
        """Change Cloud recording for active and future A2A runs.

        The final transcript setting covers the whole turn and its report chat items.
        Trace changes apply as spans end. Redaction is fixed at startup.
        """
        patch = recording_request(record)
        if patch.redaction is not None:
            raise ValueError("redaction is fixed at startup")
        if self._record is None or isinstance(record, bool):
            self._record = replace(
                patch, redaction=self._record.redaction if self._record else None
            )
        else:
            self._record = replace(self._record, **record)
        for run in self._active:
            if isinstance(run.runner, _core.TextSessionRunner):
                run.runner.update_recording(patch)

    async def run(
        self,
        message: str | llm.ChatMessage,
        *,
        context: Context_T | BoundContext[Context_T] | None = None,
        retries: int | AgentRetries | None = None,
    ) -> RunResult[Output_T]:
        """One turn of the conversation. ``retries`` overrides every agent's retry budgets
        for this turn (``AgentRetries``); an int sets both."""
        hooks = door_hooks()
        async with self.run_stream(message, context=context, retries=retries) as stream:
            async for text in stream.stream_text(delta=True):
                if hooks is not None and hooks.on_token is not None:
                    await hooks.on_token(text)
            return await stream.result()

    def run_stream(
        self,
        message: str | llm.ChatMessage,
        *,
        context: Context_T | BoundContext[Context_T] | None = None,
        retries: int | AgentRetries | None = None,
    ) -> RunStream[RunResult[Output_T]]:
        async def start(stream: _core._core_RunStream) -> _Started[RunResult[Output_T]]:

            hooks = door_hooks()
            binding = None
            app = context.context if isinstance(context, BoundContext) else context
            if isinstance(context, BoundContext):
                if (
                    hooks is not None
                    and hooks.store is not None
                    and hooks.store is not context.store
                ):
                    raise ValueError("the context belongs to a different execution store")
                binding = context.store._bind_session(app)
                hooks = (
                    replace(hooks, store=context.store)
                    if hooks is not None
                    else RunHooks(store=context.store)
                )
            resources: _core._core_RunResources | None = None
            try:
                if isinstance(message, str):
                    incoming = llm.ChatMessage(role="user", content=[message])
                else:
                    incoming = message
                # every frame reads the request's context; runs resolve their toolsets (Toolset.for_run) from the request's context
                frames = [
                    _TextRun(
                        agent,
                        history=[],
                        context=app,
                        hooks=hooks,
                        conn_options=DEFAULT_API_CONNECT_OPTIONS,
                    )
                    for agent in _agents(self._agent)
                ]
                runs: dict[str, _TextRun[Any]] = {}
                resources = run_resources(self._agent, hooks, frames)
                if binding is not None:
                    resources.retain_binding(binding)
                await resources.open()
                bindings = []
                shared_thread = None
                shared_store = None
                for run in frames:
                    agent = run.agent
                    run.bind_resources(
                        resources,
                        thread=shared_thread,
                        store=shared_store,
                    )
                    if not runs:
                        shared_thread = run.thread
                        shared_store = run.store
                    run.tools = llm.ToolContext(run.agent_tools)
                    captured = contextvars.copy_context()
                    captured.run(_BindingContextVar.set, run)
                    runs[agent.name] = run
                    bindings.append(
                        records.TextSessionAgent(
                            definition=agent._definition(run.tools, retries),
                            llm=run.llm,
                            host=agent._host,
                            output_type_explicit=agent._output_type_explicit,
                            agent_tools={
                                name: tool.routing
                                for name, tool in run.tools.function_tools.items()
                                if isinstance(tool, _LocalAgentTool)
                            },
                            host_context=(asyncio.get_running_loop(), captured),
                            tools_host=run.tools.flatten(),
                        )
                    )
                runner = _core.TextSessionRunner(
                    self._agent.name, bindings, self._max_depth, self._delegation
                )
                for run in runs.values():
                    run.runner = runner
                self._active.add(frames[0])
                runner.run_stream(
                    records.TextSessionRequest(
                        record=self._record,
                        output=hooks.output if hooks is not None else None,
                        session_sink=binding._native if binding is not None else None,
                        session_id=utils.shortuuid("session_"),
                        execution_id=utils.shortuuid("execution_"),
                        task_id=hooks.task_id if hooks is not None else None,
                        message=incoming,
                        delegated=hooks.delegated if hooks is not None else False,
                        conn_options=DEFAULT_API_CONNECT_OPTIONS,
                    ),
                    stream,
                    resources,
                )

                def settle(finished: records.TextSessionFinished) -> RunResult[Output_T]:
                    frame = finished.state.frames[finished.state.active_frame_id]
                    result = settled_result(finished.run, runs[frame.agent_name].hooks)
                    if hooks is not None and hooks.on_result is not None:
                        hooks.on_result(result)
                    return result

                return _Started(settle=settle)

            except BaseException:
                if binding is not None:
                    binding.close()
                if resources is not None:
                    await resources.rollback()
                raise

        return RunStream(start)


def _agents(root: Agent[Any, Any]) -> list[Agent[Any, Any]]:
    """The agents reachable from ``root``; the core refuses two that share a name."""
    agents: list[Agent[Any, Any]] = []
    todo = [root]
    while todo:
        agent = todo.pop()
        if any(agent is seen for seen in agents):
            continue
        agents.append(agent)
        todo.extend(
            tool.agent
            for tool in llm.ToolContext(agent.tools).function_tools.values()
            if isinstance(tool, _LocalAgentTool)
        )
    return agents


__all__ = [
    "TextSession",
]
__all__ += _public.__all__
