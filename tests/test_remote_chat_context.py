from __future__ import annotations

import pytest

from livekit.agents.llm import ChatMessage
from livekit.agents.llm.remote_chat_context import RemoteChatContext

pytestmark = pytest.mark.unit


def _msg(item_id: str, text: str) -> ChatMessage:
    return ChatMessage(id=item_id, role="user", content=[text])


def test_insert_order_and_tail_id() -> None:
    ctx = RemoteChatContext()
    assert ctx.tail_id is None

    ctx.insert(None, _msg("m1", "first"))
    ctx.insert("m1", _msg("m3", "third"))
    ctx.insert("m1", _msg("m2", "second"))
    ctx.insert(None, _msg("m0", "zero"))

    assert [item.id for item in ctx.to_chat_ctx().items] == ["m0", "m1", "m2", "m3"]
    assert ctx.tail_id == "m3"


def test_delete_head_middle_tail_and_single_node() -> None:
    ctx = RemoteChatContext()
    ctx.insert(None, _msg("m1", "first"))
    ctx.insert("m1", _msg("m2", "second"))
    ctx.insert("m2", _msg("m3", "third"))

    ctx.delete("m2")
    assert [item.id for item in ctx.to_chat_ctx().items] == ["m1", "m3"]
    assert ctx.tail_id == "m3"

    ctx.delete("m1")
    assert [item.id for item in ctx.to_chat_ctx().items] == ["m3"]
    assert ctx.tail_id == "m3"

    ctx.delete("m3")
    assert ctx.to_chat_ctx().items == []
    assert ctx.tail_id is None


def test_duplicate_and_missing_ids_raise() -> None:
    ctx = RemoteChatContext()
    ctx.insert(None, _msg("m1", "first"))

    with pytest.raises(ValueError, match="already exists"):
        ctx.insert("m1", _msg("m1", "dup"))

    with pytest.raises(ValueError, match="not found"):
        ctx.insert("missing", _msg("m2", "second"))

    with pytest.raises(ValueError, match="not found"):
        ctx.delete("missing")


def test_linked_nodes_equality_does_not_recurse() -> None:
    m1 = _msg("m1", "first")
    m2 = _msg("m2", "second")

    ctx_a = RemoteChatContext()
    ctx_a.insert(None, m1)
    ctx_a.insert("m1", m2)

    ctx_b = RemoteChatContext()
    ctx_b.insert(None, m1)
    ctx_b.insert("m1", m2)

    node_a = ctx_a.get("m1")
    node_b = ctx_b.get("m1")
    assert node_a is not None and node_b is not None
    assert node_a == node_b
