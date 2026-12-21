"""Vector search in application SQL on the local backend: sqlite-vec's scalar functions, as AgentDB
serves them, through ``Transaction.execute`` and ``fetch``. Embeddings travel as JSON text, since
a transaction binds no BLOBs: ``vec_f32(?)`` stores one and builds the query vector."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest

from livekit.agents import _core
from livekit.agents.storage import Storage, Thread
from livekit.agents.storage.context import ContextStore

MEMORIES = [
    (1, "likes tea", [0.9, 0.1, 0.0]),
    (2, "lives in Paris", [0.0, 1.0, 0.1]),
    (3, "drinks coffee", [0.8, 0.3, 0.1]),
    (4, "has a cat", [0.1, 0.0, 1.0]),
]


@pytest.fixture
async def store(thread_storage: Storage) -> AsyncIterator[ContextStore]:
    """A context store bound to a fresh local thread, whose transactions run application SQL."""
    thread_id = (await thread_storage.threads.create_thread()).thread_id
    activation = await _core._core_ContextStores(thread_storage.threads).bound(thread_id, "desk")
    store = ContextStore(activation=activation, thread=Thread(thread_storage, thread_id))
    yield store
    store._close()


async def test_application_sql_finds_the_nearest_embeddings(store: ContextStore) -> None:
    """Rows stored with ``vec_f32`` come back nearest first by cosine distance, top k only."""
    async with store.independent_transaction() as tx:
        await tx.execute(
            "CREATE TABLE memories (id INTEGER PRIMARY KEY, text TEXT, embedding BLOB)"
        )
        for id, text, embedding in MEMORIES:
            await tx.execute(
                "INSERT INTO memories VALUES (?, ?, vec_f32(?))", [id, text, json.dumps(embedding)]
            )

    async with store.independent_transaction() as tx:
        nearest = await tx.fetch(
            "SELECT id, text FROM memories "
            "ORDER BY vec_distance_cosine(embedding, vec_f32(?)) LIMIT 2",
            [json.dumps([1.0, 0.2, 0.0])],
        )
        measured = await tx.fetch_one(
            "SELECT vec_distance_l2(vec_f32('[0, 0]'), vec_f32('[3, 4]')), vec_length(embedding) "
            "FROM memories WHERE id = 1"
        )

    assert nearest == [[1, "likes tea"], [3, "drinks coffee"]]
    assert measured == [5.0, 3]


async def test_a_vec0_index_is_refused(store: ContextStore) -> None:
    """Only the scalar functions are served: a ``vec0`` virtual table is not authorized, an
    invalid statement whose transaction commits nothing."""
    with pytest.raises(ValueError, match="sqlite: not authorized"):
        async with store.independent_transaction() as tx:
            await tx.execute("CREATE VIRTUAL TABLE near USING vec0(embedding float[3])")
