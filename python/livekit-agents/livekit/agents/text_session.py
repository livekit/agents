from __future__ import annotations

import asyncio
import contextvars
from dataclasses import replace
from typing import Any, Generic

from . import _core, llm, utils
from ._generated import public_text_session as _public, text_session as records
from ._generated.delegation import DelegationOptions
from ._generated.public_text_session import *  # noqa: F403
from ._generated.run_result import Output_T
from .storage.session_state import BoundContext
from .types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from .voice import Agent, AgentRetries, _BindingContextVar, _LocalAgentTool
from .voice.agent_run import RunHooks, _TextRun, door_hooks, run_resources, settled_result
from .voice.events import Context_T
from .voice.run_result import RunResult, RunStream, _Started


class TextSession(Generic[Context_T, Output_T]):
    def __init__(
        self,
        *,
        agent: Agent[Context_T, Output_T],
        max_depth: int = 8,
        delegation: DelegationOptions | None = None,
        conn_options: APIConnectOptions | None = None,
    ) -> None:
        """``conn_options`` are every model request's connection options, retries and timeouts;
        the framework default when omitted."""
        self._agent = agent
        self._max_depth = max_depth
        self._delegation = delegation
        self._conn_options = conn_options or DEFAULT_API_CONNECT_OPTIONS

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
                        conn_options=self._conn_options,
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
                runner.run_stream(
                    records.TextSessionRequest(
                        output=hooks.output if hooks is not None else None,
                        session_sink=binding._native if binding is not None else None,
                        session_id=utils.shortuuid("session_"),
                        execution_id=utils.shortuuid("execution_"),
                        task_id=hooks.task_id if hooks is not None else None,
                        message=incoming,
                        delegated=hooks.delegated if hooks is not None else False,
                        conn_options=self._conn_options,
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
