"""Tests for LangGraph LLMAdapter stream_mode support."""

from __future__ import annotations

from itertools import cycle
from typing import Annotated

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import StreamWriter
from typing_extensions import TypedDict

from livekit.agents.llm import ChatContext
from livekit.plugins.langchain import LLMAdapter

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]

# --- State definitions ---


class MessagesState(TypedDict):
    messages: Annotated[list, add_messages]


class CustomState(TypedDict):
    messages: Annotated[list, add_messages]
    custom_output: str


# --- Graph builders ---


def build_messages_graph():
    """Graph with fake LLM that streams AIMessageChunk tokens."""
    fake_llm = GenericFakeChatModel(messages=cycle([AIMessage(content="Hello world from fake")]))

    def chat_node(state: MessagesState):
        response = fake_llm.invoke(state["messages"])
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("chat", chat_node)
    graph.add_edge(START, "chat")
    graph.add_edge("chat", END)
    return graph.compile()


def build_custom_graph():
    """Graph with StreamWriter that emits custom payloads."""

    def stream_node(state: CustomState, writer: StreamWriter):
        writer("chunk1")
        writer("chunk2")
        writer({"content": "chunk3"})
        return {"custom_output": "done"}

    graph = StateGraph(CustomState)
    graph.add_node("stream", stream_node)
    graph.add_edge(START, "stream")
    graph.add_edge("stream", END)
    return graph.compile()


def build_combined_graph():
    """Graph with both fake LLM and StreamWriter for multi-mode testing."""
    fake_llm = GenericFakeChatModel(messages=cycle([AIMessage(content="LLM response")]))

    def chat_node(state: CustomState):
        response = fake_llm.invoke(state["messages"])
        return {"messages": [response]}

    def stream_node(state: CustomState, writer: StreamWriter):
        writer("custom chunk")
        return {"custom_output": "done"}

    graph = StateGraph(CustomState)
    graph.add_node("chat", chat_node)
    graph.add_node("stream", stream_node)
    graph.add_edge(START, "chat")
    graph.add_edge("chat", "stream")
    graph.add_edge("stream", END)
    return graph.compile()


# --- Helper ---


async def collect_chunks(stream) -> list[str]:
    """Collect all content chunks from a stream."""
    chunks = []
    async for chunk in stream:
        if chunk.delta and chunk.delta.content:
            chunks.append(chunk.delta.content)
    return chunks


# --- Tests: messages mode ---


@pytest.mark.asyncio
async def test_messages_mode():
    """Test stream_mode='messages' with fake LLM producing AIMessageChunk tokens."""
    graph = build_messages_graph()
    adapter = LLMAdapter(graph, stream_mode="messages")

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    stream = adapter.chat(chat_ctx=chat_ctx)
    chunks = await collect_chunks(stream)

    # GenericFakeChatModel splits "Hello world from fake" on whitespace
    assert len(chunks) > 0
    combined = "".join(chunks)
    assert "Hello" in combined
    assert "world" in combined


@pytest.mark.asyncio
async def test_messages_mode_is_default():
    """Test that messages mode is the default behavior."""
    graph = build_messages_graph()
    adapter = LLMAdapter(graph)  # No stream_mode specified

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    stream = adapter.chat(chat_ctx=chat_ctx)
    chunks = await collect_chunks(stream)

    assert len(chunks) > 0
    combined = "".join(chunks)
    assert "Hello" in combined


# --- Tests: custom mode ---


@pytest.mark.asyncio
async def test_custom_mode_string():
    """Test stream_mode='custom' with string payloads from StreamWriter."""
    graph = build_custom_graph()
    adapter = LLMAdapter(graph, stream_mode="custom")

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    stream = adapter.chat(chat_ctx=chat_ctx)
    chunks = await collect_chunks(stream)

    assert "chunk1" in chunks
    assert "chunk2" in chunks


@pytest.mark.asyncio
async def test_custom_mode_dict():
    """Test stream_mode='custom' with dict payload containing 'content' key."""
    graph = build_custom_graph()
    adapter = LLMAdapter(graph, stream_mode="custom")

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    stream = adapter.chat(chat_ctx=chat_ctx)
    chunks = await collect_chunks(stream)

    # {"content": "chunk3"} should be converted to "chunk3"
    assert "chunk3" in chunks


# --- Tests: multi mode ---


@pytest.mark.asyncio
async def test_multi_mode():
    """Test stream_mode=['messages', 'custom'] handles both formats."""
    graph = build_combined_graph()
    adapter = LLMAdapter(graph, stream_mode=["messages", "custom"])

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    stream = adapter.chat(chat_ctx=chat_ctx)
    chunks = await collect_chunks(stream)

    combined = "".join(chunks)
    # Should have chunks from both messages mode (LLM) and custom mode (StreamWriter)
    assert "LLM" in combined or "response" in combined  # From fake LLM
    assert "custom chunk" in combined  # From StreamWriter


# --- Tests: validation ---


def test_validation_rejects_unsupported_mode():
    """Test that unsupported stream modes are rejected."""
    graph = build_messages_graph()

    with pytest.raises(ValueError, match="Unsupported stream mode"):
        LLMAdapter(graph, stream_mode="values")


def test_validation_rejects_unsupported_in_list():
    """Test that unsupported modes in a list are rejected."""
    graph = build_messages_graph()

    with pytest.raises(ValueError, match="Unsupported stream mode"):
        LLMAdapter(graph, stream_mode=["messages", "updates"])


def test_validation_accepts_supported_modes():
    """Test that supported modes are accepted."""
    graph = build_messages_graph()

    # Should not raise
    LLMAdapter(graph, stream_mode="messages")
    LLMAdapter(graph, stream_mode="custom")
    LLMAdapter(graph, stream_mode=["messages", "custom"])


# --- Tests: mode isolation ---


@pytest.mark.asyncio
async def test_empty_stream_mode_disables_streaming():
    """Test stream_mode=[] produces no output (opt-out of streaming)."""
    graph = build_combined_graph()  # Has both LLM and StreamWriter
    adapter = LLMAdapter(graph, stream_mode=[])

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    stream = adapter.chat(chat_ctx=chat_ctx)
    chunks = await collect_chunks(stream)

    assert chunks == []


@pytest.mark.asyncio
async def test_custom_mode_no_messages_output():
    """Test stream_mode='custom' produces nothing when graph only has LLM."""
    graph = build_messages_graph()  # LLM only, no StreamWriter
    adapter = LLMAdapter(graph, stream_mode="custom")

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    stream = adapter.chat(chat_ctx=chat_ctx)
    chunks = await collect_chunks(stream)

    assert chunks == []


@pytest.mark.asyncio
async def test_messages_mode_no_custom_output():
    """Test stream_mode='messages' produces nothing when graph only has StreamWriter."""
    graph = build_custom_graph()  # StreamWriter only, no LLM
    adapter = LLMAdapter(graph, stream_mode="messages")

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    stream = adapter.chat(chat_ctx=chat_ctx)
    chunks = await collect_chunks(stream)

    assert chunks == []


def build_tool_graph():
    """ReAct-style graph: the model calls a tool, a ToolNode runs it, the model answers."""
    from langchain_core.tools import tool
    from langgraph.prebuilt import ToolNode, tools_condition

    @tool
    def get_weather(city: str) -> str:
        """Get the weather for a city."""
        return '{"city": "Paris", "temp_c": 21}'

    fake_llm = GenericFakeChatModel(messages=iter([AIMessage(content="It is 21 degrees")]))

    def chat_node(state: MessagesState):
        if not any(m.type == "tool" for m in state["messages"]):
            call = {"name": "get_weather", "args": {"city": "Paris"}, "id": "call_1"}
            return {"messages": [AIMessage(content="", tool_calls=[call])]}
        return {"messages": [fake_llm.invoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("chat", chat_node)
    graph.add_node("tools", ToolNode([get_weather]))
    graph.add_edge(START, "chat")
    graph.add_conditional_edges("chat", tools_condition)
    graph.add_edge("tools", "chat")
    return graph.compile()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_mode", ["messages", ["messages", "custom"]])
async def test_messages_mode_does_not_stream_tool_results(stream_mode):
    """A ToolNode's ToolMessage holds the raw tool result; it is not part of the reply."""
    adapter = LLMAdapter(build_tool_graph(), stream_mode=stream_mode)

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Weather in Paris?")
    chunks = await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    assert "".join(chunks) == "It is 21 degrees"


@pytest.mark.asyncio
async def test_messages_mode_streams_ai_message_returned_by_node():
    """A node may return a complete AIMessage instead of streaming one; it is still spoken."""

    def canned_node(state: MessagesState):
        return {"messages": [AIMessage(content="Canned reply")]}

    builder = StateGraph(MessagesState)
    builder.add_node("canned", canned_node)
    builder.add_edge(START, "canned")
    builder.add_edge("canned", END)
    adapter = LLMAdapter(builder.compile())

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    chunks = await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    assert chunks == ["Canned reply"]


# --- Tests: checkpointed graphs ---


@pytest.mark.asyncio
async def test_checkpointed_graph_does_not_duplicate_prior_replies():
    """A graph with a checkpointer already holds earlier turns, so only the new turn is sent."""
    from langgraph.checkpoint.memory import InMemorySaver

    fake_llm = GenericFakeChatModel(
        messages=iter(AIMessage(content=f"reply {n}", id=f"graph-reply-{n}") for n in (1, 2))
    )

    def chat_node(state: MessagesState):
        return {"messages": [fake_llm.invoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat_node)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t1"}}
    adapter = LLMAdapter(graph, config=config)

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="system", content="Be brief.")
    chat_ctx.add_message(role="user", content="first")
    await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    # AgentSession records its own copy of the reply, with a different id
    chat_ctx.add_message(role="assistant", content="reply 1")
    chat_ctx.add_message(role="user", content="second")
    await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    state = await graph.aget_state(config)
    assert [m.content for m in state.values["messages"]] == [
        "Be brief.",
        "first",
        "reply 1",
        "second",
        "reply 2",
    ]


@pytest.mark.asyncio
async def test_checkpointed_graph_receives_replies_it_did_not_produce():
    """session.say() and interrupted replies: send the former, not a prefix of a stored reply."""
    from langgraph.checkpoint.memory import InMemorySaver

    seen: list[list[str]] = []

    def chat_node(state: MessagesState):
        seen.append([m.content for m in state["messages"]])
        return {"messages": [AIMessage(content="a long reply", id=f"graph-reply-{len(seen)}")]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat_node)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    adapter = LLMAdapter(
        builder.compile(checkpointer=InMemorySaver()),
        config={"configurable": {"thread_id": "t1"}},
    )

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="assistant", content="Welcome!")
    chat_ctx.add_message(role="user", content="first")
    await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    chat_ctx.add_message(role="assistant", content="a long")  # interrupted playback
    chat_ctx.add_message(role="user", content="second")
    await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    assert seen == [
        ["Welcome!", "first"],
        ["Welcome!", "first", "a long reply", "second"],
    ]


@pytest.mark.asyncio
async def test_checkpointed_graph_receives_say_that_prefixes_a_stored_reply():
    from langgraph.checkpoint.memory import InMemorySaver

    seen: list[list[str]] = []

    def chat_node(state: MessagesState):
        seen.append([m.content for m in state["messages"]])
        return {"messages": [AIMessage(content="Hello there", id=f"graph-reply-{len(seen)}")]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat_node)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    adapter = LLMAdapter(
        builder.compile(checkpointer=InMemorySaver()),
        config={"configurable": {"thread_id": "t1"}},
    )

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="first")
    await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    chat_ctx.add_message(role="assistant", content="Hello there")  # copy of the graph reply
    chat_ctx.add_message(role="assistant", content="Hello")  # session.say()
    chat_ctx.add_message(role="user", content="second")
    await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    assert seen[1] == ["first", "Hello there", "Hello", "second"]


@pytest.mark.asyncio
async def test_graph_without_checkpointer_still_receives_prior_replies():
    seen: list[list[str]] = []

    def chat_node(state: MessagesState):
        seen.append([m.content for m in state["messages"]])
        return {"messages": [AIMessage(content="ok")]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat_node)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    adapter = LLMAdapter(builder.compile())

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="first")
    chat_ctx.add_message(role="assistant", content="reply 1")
    chat_ctx.add_message(role="user", content="second")
    await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    assert seen == [["first", "reply 1", "second"]]
