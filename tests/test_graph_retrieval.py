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
