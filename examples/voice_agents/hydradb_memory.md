# Durable conversation graph memory with HydraDB

This optional example targets HydraDB's documented Neo4j-compatible Bolt
protocol: https://github.com/hydra-db/hydradb/blob/main/USING-HYDRADB.md.

Install the optional neo4j driver in your application environment. Use a
dedicated authorized graph, reserve numeric IDs for scopes and facts, and
allocate fact IDs durably. Never reuse a fact ID for different data or another
scope. Authentication and tenant authorization are application responsibilities.
No raw transcripts are stored.

```python
import os
import time
from neo4j import AsyncGraphDatabase
from livekit.agents.voice.hydradb_memory import DurableFact, HydraDBMemory

async def smoke():
    async with AsyncGraphDatabase.driver(
        os.environ["HYDRADB_BOLT_URI"],
        auth=("neo4j", os.environ["HYDRADB_TOKEN"]),
    ) as driver:
        memory = HydraDBMemory(driver, graph_id=os.environ["HYDRADB_GRAPH"])
        # IDs below are disposable fixtures; use an empty test graph only.
        fact = DurableFact(200, "prefers", "email", "approved-1", int(time.time()) + 60)
        try:
            await memory.remember(100, fact, consent=True)
            await memory.remember(100, fact, consent=True)
            other_worker = HydraDBMemory(driver, graph_id=os.environ["HYDRADB_GRAPH"])
            assert await other_worker.recall(100) == (fact,)
            assert await other_worker.recall(101) == ()
        finally:
            await memory.forget(100, 200)
```

Use neo4j+s:// for deployed TLS endpoints. The scope node remains after deleting
the fact; clean up fixture scope IDs separately in the disposable graph.
Recall expiry is not physical deletion; enforce retention using a separate
application job. This proposal does not implement distributed authorization,
write conflict resolution, automatic memory extraction or background deletion.
The unit tests use a fake driver and verify request construction; the smoke
recipe must be run against HydraDB before claiming server compatibility.
