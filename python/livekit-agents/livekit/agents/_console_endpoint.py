"""Adapt the Python launcher's console socket to a local A2A endpoint."""

from __future__ import annotations

import asyncio
import uuid
from contextlib import aclosing

from a2a.types import a2a_pb2 as pb

from livekit.protocol.agent_pb import agent_session as ipc

from . import _core
from ._generated.a2a_client import Message, TextPart
from .a2a import A2AEndpoint
from .llm import ChatItem, FunctionCall, FunctionCallOutput
from .storage.session import _TurnHost
from .utils.aio import TaskSet

_MAX_FRAME = 1 << 20  # lk's pkg/ipc limit


async def _write(writer: asyncio.StreamWriter, message: ipc.AgentSessionMessage) -> None:
    data = message.SerializeToString()
    if len(data) > _MAX_FRAME:
        raise ValueError("console message exceeds 1 MiB")
    writer.write(len(data).to_bytes(4, "big") + data)
    await writer.drain()


async def _state(writer: asyncio.StreamWriter, old: ipc.AgentState, new: ipc.AgentState) -> None:
    frame = ipc.AgentSessionMessage()
    frame.event.created_at.GetCurrentTime()
    frame.event.agent_state_changed.old_state = old
    frame.event.agent_state_changed.new_state = new
    await _write(writer, frame)


class _EndpointSession:
    """One AgentClient per console connection keeps successive inputs on the same thread."""

    def __init__(self, client: _core.AgentClient, name: str, host: _TurnHost) -> None:
        self.host = host
        self.client = client
        self.name = name
        self.history = ipc.ChatContext()
        self.pending_task: str | None = None

    async def _turn(self, writer: asyncio.StreamWriter, text: str) -> None:
        message_id = await self._message(writer, ipc.USER, text)
        message = Message(parts=[TextPart(text=text)], message_id=message_id)
        with self.host.capture_turn(message_id) as items:
            try:
                answer = await self._send(writer, message)
            finally:
                await self._tools(writer, items)
        if answer:
            await self._message(writer, ipc.ASSISTANT, answer)

    async def _send(self, writer: asyncio.StreamWriter, message: Message) -> str:
        reply = await self.client.send(message, task_id=self.pending_task)
        async with aclosing(reply):
            async for update in reply:
                if update.state == pb.TASK_STATE_WORKING:
                    # Tool say() is a standalone message. Ordinary progress and token
                    # updates are not additional assistant replies.
                    exact = update.metadata.get("livekit/verbatim")
                    if update.progress and isinstance(exact, str) and exact:
                        await self._message(writer, ipc.ASSISTANT, exact)
                    continue
                if update.state == pb.TASK_STATE_INPUT_REQUIRED:
                    self.pending_task = update.task_id
                    return update.text
                if update.state == pb.TASK_STATE_COMPLETED:
                    self.pending_task = None
                    return update.text
                if update.state in (
                    pb.TASK_STATE_FAILED,
                    pb.TASK_STATE_CANCELED,
                    pb.TASK_STATE_REJECTED,
                    pb.TASK_STATE_AUTH_REQUIRED,
                ):
                    self.pending_task = None
                    raise RuntimeError(f"{pb.TaskState.Name(update.state)}: {update.text}")
        raise RuntimeError("endpoint closed without a final reply")

    async def _tools(self, writer: asyncio.StreamWriter, items: list[ChatItem]) -> None:
        # Parallel calls can finish out of order. Only publish a call once it has a result.
        pending: dict[str, FunctionCall] = {}
        for item in items:
            if isinstance(item, FunctionCall):
                pending[item.call_id] = item
            elif isinstance(item, FunctionCallOutput):
                call = pending.pop(item.call_id, None)
                if call is None:
                    continue
                frame = ipc.AgentSessionMessage()
                tools = frame.event.function_tools_executed
                fc = tools.function_calls.add(
                    id=call.id, call_id=call.call_id, name=call.name, arguments=call.arguments
                )
                fc.created_at.FromMicroseconds(round(call.created_at * 1_000_000))
                output = tools.function_call_outputs.add(
                    id=item.id,
                    call_id=item.call_id,
                    name=item.name,
                    output=item.output,
                    is_error=item.is_error,
                )
                output.created_at.FromMicroseconds(round(item.created_at * 1_000_000))
                frame.event.created_at.CopyFrom(output.created_at)
                # An oversized tool payload must not swallow the assistant's answer.
                if frame.ByteSize() > _MAX_FRAME:
                    output.output = "[tool output omitted: console frame exceeds 1 MiB]"
                    if frame.ByteSize() > _MAX_FRAME:
                        fc.arguments = "[arguments omitted: console frame exceeds 1 MiB]"
                await _write(writer, frame)
                self.history.items.add().function_call.CopyFrom(fc)
                self.history.items.add().function_call_output.CopyFrom(output)

    async def _message(self, writer: asyncio.StreamWriter, role: ipc.ChatRole, text: str) -> str:
        item = ipc.ChatContext.ChatItem()
        item.message.id = uuid.uuid4().hex
        item.message.role = role
        item.message.content.add(text=text)
        item.message.created_at.GetCurrentTime()
        frame = ipc.AgentSessionMessage()
        frame.event.created_at.CopyFrom(item.message.created_at)
        frame.event.conversation_item_added.item.CopyFrom(item)
        await _write(writer, frame)
        self.history.items.append(item)
        return item.message.id

    def _history_response(self, frame: ipc.AgentSessionMessage) -> None:
        history = frame.response.get_chat_history
        items = self.history.items
        if self.history.ByteSize() <= _MAX_FRAME:
            history.SetInParent()
            history.items.extend(items)
            if frame.ByteSize() <= _MAX_FRAME:
                return
            history.Clear()

        # Report a partial result on the response, without adding synthetic chat items.
        frame.response.error = "Earlier history omitted to fit the 1 MiB limit."
        history.SetInParent()
        # At 1 MiB the two enclosing protobuf lengths can each grow by two bytes.
        remaining = _MAX_FRAME - frame.ByteSize() - 4
        start = len(items)
        while start:
            item = items[start - 1]
            remaining -= ipc.ChatContext(items=[item]).ByteSize()
            if remaining < 0:
                break
            start -= 1
        # _tools always appends a call immediately followed by its output.
        if start < len(items) and items[start].HasField("function_call_output"):
            start += 1
        history.items.extend(items[start:])

    async def handle(self, writer: asyncio.StreamWriter, req: ipc.SessionRequest) -> None:
        frame = ipc.AgentSessionMessage()
        response = frame.response
        response.request_id = req.request_id
        match req.WhichOneof("request"):
            case "ping":
                response.pong.SetInParent()
            case "update_io":
                response.update_io.SetInParent()
            case "get_agent_info":
                response.get_agent_info.id = self.name
            case "get_chat_history":
                self._history_response(frame)
            case "run_input":
                start = len(self.history.items)
                text = req.run_input.text
                await _state(writer, ipc.AS_LISTENING, ipc.AS_THINKING)
                try:
                    await self._turn(writer, text)
                except Exception as exc:
                    # This task owns the reply. An uncaught exception leaves lk waiting
                    # for the request ID forever. Cancellation still propagates.
                    response.error = str(exc) or type(exc).__name__
                finally:
                    if not writer.is_closing():
                        await _state(writer, ipc.AS_THINKING, ipc.AS_LISTENING)
                response.run_input.SetInParent()
                turn = self.history.items[start:]
                response.run_input.items.extend(turn)
                if frame.ByteSize() > _MAX_FRAME:
                    # The CLI already received each tool event in its own frame.
                    response.run_input.Clear()
                    response.run_input.items.extend(i for i in turn if i.HasField("message"))
            case _:
                response.error = "unsupported request for a text endpoint"
        if frame.ByteSize() > _MAX_FRAME:
            response.Clear()
            response.request_id = req.request_id
            response.error = "console response exceeds 1 MiB"
            if req.HasField("run_input"):
                response.run_input.SetInParent()
        await _write(writer, frame)

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        # The debugger distinguishes agent and control connections by the first frame.
        await _state(writer, ipc.AS_INITIALIZING, ipc.AS_LISTENING)
        # Keep status, history and disconnects responsive even during long model calls.
        turn: asyncio.Task[None] | None = None
        async with TaskSet() as tasks:
            while True:
                header = await reader.readexactly(4)
                size = int.from_bytes(header, "big")
                if size > _MAX_FRAME:
                    raise ValueError("console request exceeds 1 MiB")
                frame = ipc.AgentSessionMessage.FromString(await reader.readexactly(size))
                if not frame.HasField("request"):
                    continue
                req = frame.request
                if not req.HasField("run_input"):
                    await self.handle(writer, req)
                elif turn is None or turn.done():
                    turn = tasks.spawn(self.handle(writer, req), name="console_input")
                else:
                    busy = ipc.AgentSessionMessage()
                    busy.response.request_id = req.request_id
                    busy.response.run_input.SetInParent()
                    busy.response.error = "an endpoint turn is already running"
                    await _write(writer, busy)


async def run_endpoint(endpoint: A2AEndpoint, connect_addr: str, agent_name: str) -> None:
    # Resolve only after the unregistered worker has bound its private listener.
    if endpoint._host is None:
        raise RuntimeError("console endpoint has no active handler")
    url = endpoint.delegation_url()
    if not url.startswith("http://127.0.0.1:"):
        raise RuntimeError("console requires a loopback endpoint")
    host, port = connect_addr.rsplit(":", 1)
    async with aclosing(_core.AgentClient(url)) as client:
        await client.connect()
        reader, writer = await asyncio.open_connection(host.strip("[]"), int(port))
        try:
            await _EndpointSession(client, agent_name, endpoint._host).serve(reader, writer)
        except (asyncio.IncompleteReadError, ConnectionError):
            return
        finally:
            writer.close()
            await writer.wait_closed()
