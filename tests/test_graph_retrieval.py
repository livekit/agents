import asyncio
import json

import pytest

from livekit.agents.voice.graph_retrieval import Edge, LocalGraph, retrieve_context

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_multi_hop_cycle_and_provenance():
    graph = LocalGraph([
        Edge("alice", "works_for", "acme", "s1"),
        Edge("acme", "located_in", "delhi", "s2"),
        Edge("delhi", "related_to", "alice", "s3"),
    ])
    result = await retrieve_context(graph, "Where does Alice work?", max_hops=2)
    assert result.status == "ok"
    assert result.source_ids == ("s1", "s2")
    assert len(json.loads(result.context)) == 2
    small = await retrieve_context(graph, "Alice", max_bytes=2)
    assert small.status == "empty"


@pytest.mark.asyncio
async def test_deadline_and_cancellation():
    class Slow:
        async def retrieve(self, query, **kwargs):
            await asyncio.Event().wait()

    assert (await retrieve_context(Slow(), "test", timeout=0.01)).status == "timeout"
    task = asyncio.create_task(retrieve_context(Slow(), "test"))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_asyncio_timeout_is_classified_on_supported_python_versions():
    class DeadlineProvider:
        async def retrieve(self, query, **kwargs):
            raise asyncio.TimeoutError()

    assert (await retrieve_context(DeadlineProvider(), "test")).status == "timeout"


@pytest.mark.parametrize(
    ("query", "sources"),
    [
        ("Is the office in York new?", ("york",)),
        ("York, York is new", ("york",)),
        ("Tell me about New York.", ("new-york", "york")),
        ("New, new York!", ("new-york", "york")),
        ("Yorkshire is new", ()),
    ],
)
@pytest.mark.asyncio
async def test_entities_match_as_contiguous_ordered_words(query, sources):
    graph = LocalGraph([
        Edge("New York", "is_a", "city", "new-york"),
        Edge("York", "is_a", "town", "york"),
    ])
    result = await retrieve_context(graph, query)
    assert result.source_ids == sources


@pytest.mark.asyncio
async def test_seed_lookup_uses_subjects_normalized_at_construction():
    graph = LocalGraph(Edge(f"customer_{i}", "has", "plan", f"s{i}") for i in range(2000))
    assert graph._subjects["customer_1"] == [(("customer_1",), "customer_1")]
    result = await retrieve_context(graph, "customer_1", max_edges=1)
    assert result.source_ids == ("s1",)


@pytest.mark.asyncio
async def test_result_completed_after_deadline_is_a_timeout(monkeypatch):
    clock = [0.0]

    class Blocking:
        async def retrieve(self, query, **kwargs):
            clock[0] += 1.0  # synchronous work the event-loop timer cannot interrupt
            return [Edge("a", "b", "c", "s")]

    monkeypatch.setattr(
        "livekit.agents.voice.graph_retrieval.time.monotonic", lambda: clock[0]
    )
    assert (await retrieve_context(Blocking(), "a", timeout=0.5)).status == "timeout"
    assert (await retrieve_context(Blocking(), "a", timeout=2)).status == "ok"
