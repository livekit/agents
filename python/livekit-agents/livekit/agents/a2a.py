from __future__ import annotations

import asyncio
import dataclasses
import json
import weakref
from collections.abc import Callable, Sequence
from typing import Self, cast

from pydantic import JsonValue
from typing_extensions import Unpack

from . import _core
from ._core import AgentClient, ServerConfig, _core_a2a_agent_card
from ._generated import public_a2a as _public
from ._generated.a2a_card import EndpointDescriptor
from ._generated.a2a_client import AgentCard
from ._generated.a2a_door import DoorConfig
from ._generated.a2a_metadata import RPC_PATH
from ._generated.a2a_remote import (
    DelegationInput,
    DelegationPartition,
    RemoteEventInputRequired,
    RemoteEventOutcome,
)
from ._generated.api_errors import APIStatusError
from ._generated.public_a2a import *  # noqa: F403
from ._generated.recording_options import RecordingOptions
from ._generated.session_input import InputRequestRef
from ._generated.storage_options import TurnOptions, TurnOptionsKwargs
from ._generated.telemetry import RecordingRequest
from ._generated.tool_report import ToolOutcomeInputRequired, ToolOutcomeUpdate, ToolReport
from ._recording import recording_request
from .job import _server_credentials
from .llm.tool_context import (
    InputRequired,
    RawFunctionTool,
    Tool,
    ToolError,
    Toolset,
    function_tool,
)
from .log import logger
from .storage import DEFAULT_PARTITION_KEY, Storage, Thread
from .storage.session import A2ASessionContext, _Handler, _TurnHost
from .storage.session_state import ToolCallRef
from .types import APIConnectOptions
from .voice.events import RunContext


class RemoteAgent:
    """An A2A endpoint as a delegation tool: an endpoint in this codebase, or a URL.

    ``name`` and ``description`` override the endpoint's own. A URL given without both reads
    them, and the tool's input schema, from the remote card when a run first sets the tool up.
    ``id`` is the stable saved-state and voice eligibility key; it defaults to the canonical URL.
    Give distinct IDs to configurations with different credentials at the same URL.

    LiveKit peers receive recent caller and frontend dialogue as separate context.
    New work gets the last five caller turns with the frontend's replies. Follow-ups
    get unsent lines and corrections for that task, oldest first. Each send carries
    up to 16 lines and 4,096 characters across both speakers. Remaining lines stay
    eligible for later follow-ups while they are in the session history.
    Set ``share_transcript=False`` to send only the tool request or matched answer.
    """

    def __init__(
        self,
        target: A2AEndpoint | str,
        *,
        id: str | None = None,
        share_transcript: bool = True,
        name: str | None = None,
        description: str | None = None,
        token: str | None = None,
        conn_options: APIConnectOptions | None = None,
    ) -> None:
        if id is not None and not id.strip():
            raise ValueError("a remote agent id must be nonempty")
        self._id = id
        self._share_transcript = share_transcript
        self._token = token
        self._conn_options = conn_options
        self._name = name
        self._description = description
        self._card: AgentCard | None = None
        if isinstance(target, str):
            url = target
            self._url: Callable[[], str] = lambda: url
            if name is not None and description is not None:
                self._card = _core._core_delegation_tool(name, description)
        else:
            self._url = target.delegation_url
            self._card = _core._core_delegation_tool(
                name or target.name, description or target.description
            )
            _referenced.add(target)

    @property
    def id(self) -> str:
        """The stable identity used by saved remote state and voice eligibility."""
        return _core._core_remote_id(self._url(), self._id)

    async def _resolved_card(self) -> AgentCard:
        """The tool's card: declared in code, else the remote card's, read once."""
        if self._card is None:
            client = AgentClient(self._url(), token=self._token, conn_options=self._conn_options)
            try:
                card = await client.connect()
            finally:
                await client.aclose()
            self._card = dataclasses.replace(
                card,
                name=self._name or card.name,
                description=self._description or card.description,
            )
        return self._card

    def as_tool(self) -> Toolset:
        return _RemoteTool(self)


# endpoints a RemoteAgent targets; servers in this process warn about any they do not serve
_referenced: weakref.WeakSet[A2AEndpoint] = weakref.WeakSet()


class _ExpertTool(RawFunctionTool):
    def __init__(self, tool: RawFunctionTool, agent: RemoteAgent) -> None:
        super().__init__(tool._func, tool.info)
        self._agent = agent

    @property
    def remote_id(self) -> str:
        return self._agent.id


class _RemoteTool(Toolset):
    """The remote tool, and its sibling that cancels one of its tasks."""

    def __init__(self, agent: RemoteAgent) -> None:
        self._agent = agent
        self._tool: _ExpertTool | None = None
        self._cancel: RawFunctionTool | None = None
        if agent._card is not None:
            self._define(agent._card)
        super().__init__(id=agent._card.name if agent._card is not None else agent._url())

    def _define(self, card: AgentCard) -> None:
        tool = function_tool(
            self._invoke,
            raw_schema={
                "name": card.name,
                "description": card.description,
                "parameters": card.input_schema,
            },
        )
        self._tool = _ExpertTool(tool, self._agent)
        cancel = _core._core_cancel_tool(card.name)
        self._cancel = function_tool(
            self._invoke_cancel,
            raw_schema={
                "name": cancel.name,
                "description": cancel.description,
                "parameters": cancel.input_schema,
            },
        )

    async def setup(self) -> Self:
        if self._tool is None:
            self._define(await self._agent._resolved_card())
        return await super().setup()

    @property
    def tools(self) -> Sequence[Tool | Toolset]:
        # a URL's card is read when a run first sets the tool up
        if self._tool is None or self._cancel is None:
            return []
        return [self._tool, self._cancel]

    async def _invoke(self, ctx: RunContext, raw_arguments: dict[str, object]) -> ToolReport:
        agent = self._agent
        assert agent._card is not None and self._tool is not None
        url = agent._url()
        owner = _owner(ctx)
        # Bound conversations select from their current snapshot at dispatch, including
        # live answers that bypass this tool. Only unbound runs need a history copy.
        history = None
        if agent._share_transcript:
            history = [] if owner is not None or ctx._run is None else ctx._run.chat_ctx.items
        project = _server_credentials()
        interaction = _core._core_RemoteInteraction(
            url,
            ctx.function_call,
            *project,
            agent.id,
        )
        # with no token of its own, the call shares its thread under a grant minted for it
        thread = ctx._run.thread if ctx._run is not None else ctx._call().thread
        if thread is not None:
            from .voice.agent_run import door_hooks

            hooks = ctx._run.hooks if ctx._run is not None else door_hooks()
            chain = list(hooks.delegation_chain) if hooks is not None else []
            chain.append(
                DelegationPartition(
                    storage_location=thread._storage._core.location,
                    storage_project=thread._storage._core.project_id,
                    thread_id=thread.id,
                    partition_key=thread._partition_key,
                )
            )
            interaction.set_partition_chain(chain)
        thread_id = thread.id if agent._token is None and thread is not None else None
        try:
            event = await interaction.run(
                _Delegation(ctx),
                raw_arguments,
                agent._card.structured_input,
                history,
                agent._token,
                thread_id,
                agent._conn_options,
                ctx._session is not None,
                owner,
                ToolCallRef(agent_id=ctx._run.frame_id.value, call_id=ctx.function_call.id)
                if ctx._run is not None and ctx._run.frame_id is not None
                else None,
            )
        except APIStatusError as e:
            if e.status_code != 403 or agent._token is not None or thread is not None:
                raise
            # a call without a thread holds no grant the expert can start its work under
            logger.error(
                f"{agent._card.name} refused this call because it has no thread: dispatch the "
                "call with thread_id, or give RemoteAgent a token=",
                extra={"lk.pii.endpoint": url},
                exc_info=e,
            )
            raise ToolError(f"{agent._card.name} is not available") from e
        except asyncio.CancelledError:
            # Stop local observation and join its cleanup; remote business work continues.
            interaction.cancelled()
            ctx.function_call.extra.update(_json_object(interaction.extra))
            await interaction.settled()
            raise
        if isinstance(event, RemoteEventInputRequired):
            transition = InputRequired(event.question, verbatim=event.verbatim_full)
            return ToolReport(
                outcome=event.outcome, input_request=event.input_request, transition=transition
            )
        assert isinstance(event, RemoteEventOutcome)
        return ToolReport(outcome=event.outcome)

    async def _invoke_cancel(self, ctx: RunContext, raw_arguments: dict[str, object]) -> ToolReport:
        agent = self._agent
        interaction = _core._core_RemoteInteraction(
            agent._url(), ctx.function_call, *_server_credentials(), agent.id
        )
        thread = ctx._run.thread if ctx._run is not None else ctx._call().thread
        outcome = await interaction.cancel_task(
            raw_arguments,
            thread.id if agent._token is None and thread is not None else None,
            _owner(ctx),
        )
        return ToolReport(outcome=outcome)


def _owner(ctx: RunContext) -> _core.TextSessionRunner | _core.VoiceSession | None:
    """The native conversation owner of this call: the live session, or a bound text run's."""
    if ctx._session is not None:
        return ctx._session._running
    if ctx._run is not None and isinstance(ctx._run.runner, _core.TextSessionRunner):
        return ctx._run.runner
    return None


class _Delegation:
    def __init__(self, ctx: RunContext) -> None:
        self._ctx = ctx

    async def _core_progress(
        self, text: str | None, extra: dict[str, object], reply_required: bool = True
    ) -> None:
        self._ctx.function_call.extra.update(_json_object(extra))
        if text is not None:
            await self._ctx.update(text, silent=not reply_required)

    async def _core_say(self, text: str, extra: dict[str, object]) -> None:
        self._ctx.function_call.extra.update(_json_object(extra))
        # Admission at this hop is enough to keep observing the business task. The native say
        # owner retains its exact delivery; stock A2A provides no end-to-end audio receipt.
        self._ctx.say(text)

    async def _core_delegated(self, fact: str) -> None:
        # Release the tool's step with a fact for normal planning, without queuing an
        # announcement. The frontend model decides whether and how to acknowledge it.
        self._ctx._tool_update(ToolReport(outcome=ToolOutcomeUpdate(message=fact, raw="")))

    async def _core_question(
        self, question: str, verbatim: bool, input_request: InputRequestRef | None
    ) -> None:
        self._ctx._tool_update(
            ToolReport(
                outcome=ToolOutcomeInputRequired(question=question, verbatim=verbatim),
                input_request=input_request,
            )
        )

    async def _core_ask(
        self, question: str, verbatim: bool, input_request: InputRequestRef | None
    ) -> DelegationInput:
        ctx = self._ctx
        assert ctx._session is not None
        ctx._expert_answer = asyncio.get_running_loop().create_future()
        ctx._session._settled_by_events(ctx._expert_answer)
        outcome = ToolOutcomeInputRequired(question=question, verbatim=verbatim)
        try:
            ctx._tool_update(ToolReport(outcome=outcome, input_request=input_request))
            return await ctx._expert_answer
        finally:
            ctx._expert_answer = None


def _json_object(value: dict[str, object]) -> dict[str, JsonValue]:
    """The core's JSON object; its stub types every JSON output as ``object``."""
    return cast("dict[str, JsonValue]", value)


class A2ASessionOptions(TurnOptionsKwargs, total=False):
    """Optional parameters of ``a2a_session``."""

    storage: Storage | None
    """This endpoint's storage when it is not the server's."""
    partition_key: str
    """Saved history and state within a thread; defaults to ``default``."""
    record: bool | RecordingOptions | None
    """What this endpoint's sessions upload to Cloud, over the server's ``record``. A dictionary
    changes only the supplied keys. A2A never records audio."""
    version: str | None
    """The card's version; by default the deployment the worker registered under, else
    ``LIVEKIT_AGENT_VERSION`` for a local worker."""


def a2a_session(
    *, endpoint: str, description: str, **options: Unpack[A2ASessionOptions]
) -> Callable[[_Handler], A2AEndpoint]:
    """Declare an A2A text endpoint for ``AgentServer.add()`` to serve.

    Args:
        endpoint: The last path segment of the endpoint's URL.
        description: What another agent reads to decide whether to call it.
    """
    return lambda handler: A2AEndpoint(
        handler, endpoint=endpoint, description=description, **options
    )


class A2AEndpoint:
    """What ``@server.a2a_session`` returns: the handler, plus its name, card, visibility and a
    ``url`` resolved at runtime. Pass it wherever a delegate or a client wants an endpoint."""

    def __init__(
        self,
        handler: _Handler,
        *,
        endpoint: str,
        description: str,
        storage: Storage | None = None,
        record: bool | RecordingOptions | None = None,
        version: str | None = None,
        partition_key: str = DEFAULT_PARTITION_KEY,
        **turn: Unpack[TurnOptionsKwargs],
    ) -> None:
        if not endpoint or "/" in endpoint:
            raise ValueError("endpoint is one path segment, the last of the endpoint's URL")
        if not isinstance(partition_key, str) or not partition_key:
            raise ValueError("partition_key must be a non-empty string")
        self.handler = handler
        self.name = endpoint
        self.description = description
        self.turn_options = TurnOptions(**turn)
        self.version = version or ""
        self.partition_key = partition_key
        self._storage = storage
        self._native: _core._core_A2ADoor | None = None
        self._url: str | None = None
        self._config: ServerConfig | None = None
        self._record = recording_request(record)
        self._server_record: RecordingRequest | None = None

    def bind(
        self, *, storage: Storage, config: ServerConfig, record: RecordingRequest | None = None
    ) -> None:
        """Attach the endpoint to a server's storage and configuration."""
        self._storage = self._storage or storage
        self._config = config
        self._server_record = record

    def _card_version(self) -> str:
        return self.version or (self._config.card_version if self._config is not None else "")

    def _door(self) -> _core._core_A2ADoor:
        if self._config is None or self._storage is None:
            raise RuntimeError(f"endpoint {self.name!r} is not attached to a server yet")
        if self._native is None:
            partition_key = self.partition_key
            self._native = _core._core_A2ADoor(
                self._storage._core,
                DoorConfig(
                    server_record=self._server_record,
                    record=self._record,
                    partition_key=partition_key,
                    holder=self._storage.holder,
                    endpoint=EndpointDescriptor(
                        name=self.name,
                        description=self.description,
                        version=self._card_version(),
                        url=self.url or f"/{self.name}/v1",
                    ),
                    options=self.turn_options,
                ),
                _TurnHost(
                    self.handler, thread=Thread(self._storage, "", partition_key=partition_key)
                ),
                server=self._config,
            )
        return self._native

    @property
    def url(self) -> str | None:
        """``https://<project>.livekit.cloud/agents/<agent>/<deployment>/<endpoint>`` when
        LiveKit Cloud routes the endpoint; its path when the worker serves it itself."""
        if self._url:
            return self._url
        return self._config.endpoint_url(self.name) if self._config is not None else None

    @url.setter
    def url(self, value: str | None) -> None:
        self._url = value

    async def _run_console(self, connect_addr: str, agent_name: str) -> None:
        await self._door().run_console(connect_addr, self.delegation_url(), agent_name)

    def delegation_url(self) -> str:
        """Where the worker serving this endpoint delegates to it: Cloud, in the worker's own
        deployment, or the worker's public listener."""
        if self._config is None:
            raise RuntimeError(
                f"endpoint {self.name!r} is not served by any AgentServer in this process: "
                "add it with server.add(...), or use RemoteAgent(url, name=, description=)"
            )
        return self._config.delegation_url(self.name)

    def card(self, base_url: str | None = None) -> dict[str, JsonValue]:
        """The agent card as JSON, as the endpoint serves it.

        Args:
            base_url: Where the endpoint is reached when its own ``url`` is unknown.
        """
        url = self.url
        cloud = url if url and not url.startswith("/") else None
        root = (cloud or base_url or f"/{self.name}").rstrip("/")
        descriptor = EndpointDescriptor(
            name=self.name,
            description=self.description,
            version=self._card_version(),
            url=root + RPC_PATH,
        )
        return cast("dict[str, JsonValue]", json.loads(_core_a2a_agent_card(descriptor)))


__all__ = [
    "a2a_session",
    "A2ASessionContext",
    "RemoteAgent",
    "A2AEndpoint",
]
__all__ += _public.__all__
