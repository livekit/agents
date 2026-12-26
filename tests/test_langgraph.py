"""Tests for LangGraph LLMAdapter stream_mode support."""

from __future__ import annotations

from itertools import cycle
from typing import Annotated, Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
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


# --- Subgraph builders & fake graphs ---


def build_subgraph_graph(*, nested: bool = False):
    """Graph with root node and compiled subgraph(s) emitting both LLM tokens and custom payloads."""

    def make_node(label: str):
        fake_llm = GenericFakeChatModel(messages=cycle([AIMessage(content=f"{label} token")]))

        def node(state: CustomState, writer: StreamWriter):
            writer(f"{label.lower()} custom")
            response = fake_llm.invoke(state["messages"])
            return {"messages": [response], "custom_output": label}

        return node

    if nested:
        inner = StateGraph(CustomState)
        inner.add_node("inner_node", make_node("Inner"))
        inner.add_edge(START, "inner_node")
        inner.add_edge("inner_node", END)

        sub = StateGraph(CustomState)
        sub.add_node("outer_node", make_node("Outer"))
        sub.add_node("inner", inner.compile())
        sub.add_edge(START, "outer_node")
        sub.add_edge("outer_node", "inner")
        sub.add_edge("inner", END)
    else:
        sub = StateGraph(CustomState)
        sub.add_node("sub_node", make_node("Sub"))
        sub.add_edge(START, "sub_node")
        sub.add_edge("sub_node", END)

    root = StateGraph(CustomState)
    root.add_node("root_node", make_node("Root"))
    root.add_node("sub", sub.compile())
    root.add_edge(START, "root_node")
    root.add_edge("root_node", "sub")
    root.add_edge("sub", END)
    return root.compile()


def build_custom_subgraph_graph():
    """Graph with root and subgraph nodes emitting varied and ignored custom payloads."""

    def root_node(state: CustomState, writer: StreamWriter):
        writer("root str")
        writer({"content": "root dict"})
        writer(AIMessageChunk(content="root msg chunk"))
        writer(("ignored", "root_tuple"))
        writer({"status": "ignored", "other": "content"})
        return {"custom_output": "root"}

    def sub_node(state: CustomState, writer: StreamWriter):
        writer("sub str")
        writer({"content": "sub dict"})
        writer(AIMessageChunk(content="sub msg chunk"))
        writer(("ignored", "sub_tuple"))
        writer({"status": "ignored", "other": "content"})
        return {"custom_output": "sub"}

    sub = StateGraph(CustomState)
    sub.add_node("sub_node", sub_node)
    sub.add_edge(START, "sub_node")
    sub.add_edge("sub_node", END)

    root = StateGraph(CustomState)
    root.add_node("root_node", root_node)
    root.add_node("sub", sub.compile())
    root.add_edge(START, "root_node")
    root.add_edge("root_node", "sub")
    root.add_edge("sub", END)
    return root.compile()


class _LegacyGraph:
    """Fake graph whose astream rejects subgraphs/context kwargs with TypeError."""

    def __init__(self, items: list[Any]) -> None:
        self._items = items
        self.calls: list[dict[str, Any]] = []

    async def astream(
        self,
        state: dict[str, Any],
        config: Any = None,
        *,
        stream_mode: Any = "messages",
    ):
        self.calls.append({"stream_mode": stream_mode})
        for item in self._items:
            yield item


# --- Tests: subgraphs ---


@pytest.mark.asyncio
async def test_subgraphs_messages_mode():
    """Test subgraphs=True with stream_mode='messages' emits root and subgraph tokens."""
    graph = build_subgraph_graph()
    adapter = LLMAdapter(graph, subgraphs=True, stream_mode="messages")

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    chunks = await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    combined = "".join(chunks)
    assert "Root token" in combined
    assert "Sub token" in combined
    assert "root custom" not in combined
    assert "sub custom" not in combined


@pytest.mark.asyncio
async def test_subgraphs_custom_mode_payloads_and_ignored_values():
    """Test subgraphs=True with stream_mode='custom' handles valid payloads and ignores non-content values."""
    graph = build_custom_subgraph_graph()
    adapter = LLMAdapter(graph, subgraphs=True, stream_mode="custom")

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    chunks = await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    assert chunks == [
        "root str",
        "root dict",
        "root msg chunk",
        "sub str",
        "sub dict",
        "sub msg chunk",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_mode", [["messages", "custom"], ["custom", "messages"]])
async def test_subgraphs_multi_mode(stream_mode: list[str]):
    """Test subgraphs=True with multi-mode lists emits tokens and custom payloads from root and subgraph."""
    graph = build_subgraph_graph()
    adapter = LLMAdapter(graph, subgraphs=True, stream_mode=stream_mode)  # type: ignore[arg-type]

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    chunks = await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    combined = "".join(chunks)
    assert "Root token" in combined
    assert "Sub token" in combined
    assert "root custom" in chunks
    assert "sub custom" in chunks


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_mode", ["messages", "custom", ["messages", "custom"]])
async def test_nested_subgraphs_emit_all_levels(stream_mode: str | list[str]):
    """Test subgraphs=True with nested subgraphs (outer -> inner) emits across all nesting depths."""
    graph = build_subgraph_graph(nested=True)
    adapter = LLMAdapter(graph, subgraphs=True, stream_mode=stream_mode)  # type: ignore[arg-type]

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    chunks = await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    combined = "".join(chunks)
    if stream_mode == "messages" or "messages" in stream_mode:
        assert "Root token" in combined
        assert "Outer token" in combined
        assert "Inner token" in combined
    else:
        assert "Root token" not in combined
        assert "Outer token" not in combined
        assert "Inner token" not in combined

    if stream_mode == "custom" or "custom" in stream_mode:
        assert "root custom" in chunks
        assert "outer custom" in chunks
        assert "inner custom" in chunks
    else:
        assert "root custom" not in chunks
        assert "outer custom" not in chunks
        assert "inner custom" not in chunks


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stream_mode", "expected_present", "expected_absent"),
    [
        (["custom"], ["root custom", "sub custom"], ["Root token", "Sub token"]),
        (["messages"], ["Root token", "Sub token"], ["root custom", "sub custom"]),
    ],
)
async def test_subgraphs_single_element_list_modes(
    stream_mode: list[str],
    expected_present: list[str],
    expected_absent: list[str],
):
    """Test subgraphs=True with single-element list modes unwraps (ns, mode, data) and isolates modes."""
    graph = build_subgraph_graph()
    adapter = LLMAdapter(graph, subgraphs=True, stream_mode=stream_mode)  # type: ignore[arg-type]

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    chunks = await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    combined = "".join(chunks)
    for expected in expected_present:
        assert expected in combined
    for absent in expected_absent:
        assert absent not in combined


@pytest.mark.asyncio
async def test_subgraphs_empty_stream_mode_disables_streaming():
    """Test subgraphs=True with stream_mode=[] yields empty output."""
    graph = build_subgraph_graph()
    adapter = LLMAdapter(graph, subgraphs=True, stream_mode=[])

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    chunks = await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    assert chunks == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stream_mode", "items", "expected"),
    [
        (
            "messages",
            [(AIMessageChunk(content="fallback msg"), {"langgraph_node": "chat"})],
            ["fallback msg"],
        ),
        (
            "custom",
            ["fallback custom", ("a", "b"), {"content": "fallback dict"}],
            ["fallback custom", "fallback dict"],
        ),
        (
            ["messages", "custom"],
            [
                ("messages", (AIMessageChunk(content="fallback multi msg"), {})),
                ("custom", "fallback multi custom"),
                ("custom", ("a", "b")),
            ],
            ["fallback multi msg", "fallback multi custom"],
        ),
    ],
)
async def test_subgraphs_typeerror_fallback_preserves_payloads(
    stream_mode: str | list[str],
    items: list[Any],
    expected: list[str],
):
    """Test TypeError fallback when astream rejects subgraphs/context kwargs does not strip payloads."""
    graph = _LegacyGraph(items)
    adapter = LLMAdapter(graph, subgraphs=True, stream_mode=stream_mode)  # type: ignore[arg-type]

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    chunks = await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    assert chunks == expected
    assert graph.calls == [{"stream_mode": stream_mode}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stream_mode", "expected_present", "expected_absent"),
    [
        ("messages", ["Root token"], ["root custom", "sub custom"]),
        ("custom", ["root custom"], ["sub custom", "Root token"]),
        (["messages", "custom"], ["Root token", "root custom"], ["sub custom"]),
    ],
)
async def test_subgraphs_false_regression_with_compiled_subgraph(
    stream_mode: str | list[str],
    expected_present: list[str],
    expected_absent: list[str],
):
    """Test subgraphs=False preserves non-subgraph streaming behavior on a graph with a subgraph."""
    graph = build_subgraph_graph()
    adapter = LLMAdapter(graph, subgraphs=False, stream_mode=stream_mode)  # type: ignore[arg-type]

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    chunks = await collect_chunks(adapter.chat(chat_ctx=chat_ctx))

    combined = "".join(chunks)
    for expected in expected_present:
        assert expected in combined
    for absent in expected_absent:
        assert absent not in combined
