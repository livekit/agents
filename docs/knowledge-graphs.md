# Knowledge graphs

A long policy, read whole on every request, loses a small model in the middle of a procedure: it
offers a transfer while steps remain, or repeats a step it already did. A knowledge graph is the
policy compiled once, at deploy time, into the procedures it describes: the situations a person
can be in, each procedure's ordered steps with the tools that perform them (or the person, for
steps they do on their side), the conditions for a transfer, the follow-ups a tool's result calls
for, and its limits and tables. A call reads the graph and tracks its steps with the
[policy plan](../python/livekit-agents/livekit/agents/beta/policy_plan.py) tracker; nothing is
compiled during a call.

The module is `livekit.agents.beta.knowledge_graph`. It is a beta API.

## Build and store a graph at deploy time

```bash
export LIVEKIT_URL=wss://my-project.livekit.cloud LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
python -m livekit.agents.beta.knowledge_graph deploy \
    --policy policy.md --tools tools.json --model google/gemini-2.5-pro --reasoning low
```

- `--tools` is a JSON list of the agent's tool schemas (`{"name", "description", "parameters"}`, or
  the OpenAI `{"type": "function", "function": {...}}` form).
- Without `--database`, the command creates a project database and prints its id (`DB_...`); pass
  it as `--database` next time. A policy that already has a graph is skipped unless `--rebuild`.
- `--out FILE` writes the graph row as JSON before it is stored, so a failed store keeps the build.
- `--from FILE` stores a graph already built (an `--out` row, or a map with `--policy`) without
  building it again.

The build's only inputs are the policy text and the tool schemas. It runs an outline pass, then in
parallel one pass per situation, one for follow-ups and one for limits and tables. Before anything
is stored, every quoted sentence must appear word for word in the policy and every tool must be one
of the schemas; what fails is dropped and logged.

From Python:

```python
from livekit.agents import inference
from livekit.agents.beta.knowledge_graph import KnowledgeGraphStore, build_knowledge_graph

graph = await build_knowledge_graph(policy, tool_schemas, inference.LLM("google/gemini-2.5-pro"))
await KnowledgeGraphStore("DB_...").put(graph)
```

Each row holds the graph, the policy text it was built from, its sha256, the tool names, the model,
the compiler version (`COMPILER_VERSION`) and the build time.

## Read a graph at a call's start

```python
graph = await KnowledgeGraphStore("DB_...").get_for(system_prompt)
if graph is not None:
    plan = graph.plan  # a PolicyPlan: procedures, follow-ups, transfer sentences
```

A graph serves a call when the policy it was built from appears word for word in the call's
prompt (outer whitespace aside), wherever the prompt puts it; when several do, the longest policy
wins. The store reads its rows once per process. `LocalKnowledgeGraphs(folder)` matches files in a
folder the same way: rows as `deploy --out` writes them, or a map beside its `<name>.policy.md`.

## The project database

`livekit.agents.storage.project_database` holds the smallest client for a project database:
`create_project_database()` through the Public API, and `ProjectDatabase(database_id)` with
`execute` and `fetch`, one statement at a time over the data plane. It mints a token for that
database alone from the API key and secret. It has no transactions, reconnects or pooling, which a
deploy step and a read at a call's start do not need.

## Build on a first call

A deployment that cannot run the build step can let its first call start it instead:

```python
from livekit.agents.beta.knowledge_graph import DetachedBuild, KnowledgeGraphStore

store = KnowledgeGraphStore("DB_...", namespace="staging")
ensured = await store.ensure(
    system_prompt, tool_schemas, DetachedBuild("DB_...", "google/gemini-4-neon", reasoning="high",
                                               namespace="staging"),
)
plan = ensured.graph.plan if ensured.graph is not None else None  # never waits for a build
```

- The whole prompt is the text the graph is built from and matched by, so later calls with the
  same prompt find it. Validation is unchanged: quotes must appear in that text.
- Of the calls that find no graph, one claims a build lease for the prompt (its sha256). The lease
  insert is conditional and its owner is read back, so exactly one call wins. The winner starts
  `deploy --lease <token>` in its own process session, which outlives the call and releases the
  lease when it ends, built or failed. The others get `status="building"`.
- A lease expires after ten minutes (`LEASE_TTL_S`), so a builder that crashed is retried by a
  later call.
- A namespace has its own tables. `python -m livekit.agents.beta.knowledge_graph clear --database
  DB_... --namespace NAME` deletes one namespace's graphs and leases.
