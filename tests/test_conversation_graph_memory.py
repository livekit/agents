import pytest

from livekit.agents.voice.graph_memory import (
    ConversationGraphMemory,
    GraphFact,
    MemoryScope,
)

pytestmark = pytest.mark.unit


def test_isolation_consent_expiry_and_deletion():
    now = [0.0]
    store = ConversationGraphMemory(clock=lambda: now[0])
    a, b = MemoryScope("tenant-a", "user"), MemoryScope("tenant-b", "user")
    fact = GraphFact("user", "prefers", "email", "approved-1")
    with pytest.raises(PermissionError):
        store.remember(a, [fact], consent=False, ttl_seconds=10)
    store.remember(a, [fact], consent=True, ttl_seconds=10)
    assert store.recall(a) == (fact,)
    assert store.recall(b) == ()
    now[0] = 10
    assert store.recall(a) == ()
    store.remember(a, [fact], consent=True, ttl_seconds=10)
    store.forget(a)
    assert store.recall(a) == ()


def test_capacity_rejects_batch_atomically():
    scope = MemoryScope("t", "u")
    store = ConversationGraphMemory(max_facts=1)
    first = GraphFact("a", "r", "b", "s")
    second = GraphFact("b", "r", "c", "s")
    store.remember(scope, [first], consent=True, ttl_seconds=10)
    with pytest.raises(OverflowError):
        store.remember(scope, [second], consent=True, ttl_seconds=10)
    assert store.recall(scope, limit=1) == (first,)

    assert store.recall(scope) == (first,)
    with pytest.raises(ValueError):
        store.recall(scope, limit=2)
    with pytest.raises(ValueError):
        store.recall(scope, limit=0)
