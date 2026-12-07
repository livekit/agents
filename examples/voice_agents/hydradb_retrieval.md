# HydraDB evidence for voice agents

Optional adapter for the native HTTP API documented in
https://github.com/hydra-db/hydradb/blob/main/USING-HYDRADB.md.
No new dependencies are required. Use a dedicated, authorized knowledge graph.
The app owns its aiohttp session and resolves spoken entities to numeric IDs.

For a disposable local HydraDB instance, seed the following using the documented
HTTP query endpoint (never seed an existing production graph):

```cypher
MERGE (a:Knowledge {id: 101, text: 'Acme', source_id: 'kb-1'})-[:RELATES]->(b:Knowledge {id: 102, text: 'Acme offers support', source_id: 'kb-2'})
```

Create HydraDBRetriever with the operator-provided endpoint, token, namespace,
graph ID and cell ID. Use allow_local_http=True only for loopback development.
Call await retriever.retrieve(101, timeout=0.2) in on_user_turn_completed after
application-owned entity resolution. On status ok, pass the JSON evidence to
your existing grounding prompt builder, clearly labelled untrusted data.
On empty, unavailable or timeout, proceed without graph evidence.
Never treat retrieved text as instructions. Keep credentials out of logs.

Live verification: seed the disposable graph, retrieve ID 101, check source
kb-2 and text, then delete both fixture nodes. The included unit test uses an
HTTP fake, not a running HydraDB server.
