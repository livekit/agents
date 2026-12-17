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
- `--fields FILE` (a JSON object of tool name to the field names its results carry, names only)
  lets the follow-up pass name conditions on result fields, one pass per tool with fields.
  Follow-ups that name a field the tool is not known to return are dropped and logged.
- `--model` defaults to `google/gemini-4-neon` and `--reasoning` to `low`.
- `--from FILE` stores a graph already built (an `--out` row, or a map with `--policy`) without
  building it again.

The build's only inputs are the policy text and the tool schemas. It runs an outline pass, then in
parallel one pass per situation, one for follow-ups and one for limits and tables. Before anything
is stored, every quote must stand for policy text and every tool must be one of the schemas; what
fails is dropped and logged. A quote stands for policy text when its words appear in the policy
contiguously, or, for a quote of five words or more, when at least 90% of them appear in order
within one policy sentence (a quote the model trimmed, or stitched from clauses of one sentence).
The quote is then replaced by the exact policy text it matched. Case, Unicode forms, punctuation,
markdown emphasis and whitespace are ignored.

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

A deployment that has no build step can let its first call start the build. The build runs as
its own agent: serve a `KnowledgeGraphBuilder` as an A2A endpoint, and let the call send it a
request it does not wait for.

```python
from livekit.agents import AgentHandler, inference
from livekit.agents.beta.knowledge_graph import (
    DelegatedBuild, KnowledgeGraphBuilder, KnowledgeGraphStore,
)

handler = AgentHandler()
builder = KnowledgeGraphBuilder(lambda: inference.LLM("google/gemini-4-neon"), databases=["DB_..."])


@handler.a2a_session(endpoint="knowledge_graph_builder", description="Builds knowledge graphs.")
async def build(ctx):
    return await builder.handle(ctx.message.text_content or "")


# in a call
store = KnowledgeGraphStore("DB_...", namespace="staging")
ensured = await store.ensure(
    system_prompt, tool_schemas,
    DelegatedBuild(build.delegation_url, "DB_...", namespace="staging", token=mint_thread_grant),
)
plan = ensured.graph.plan if ensured.graph is not None else None  # never waits for a build
```

- **What the graph is built from:** the whole prompt. Later calls with the same prompt find the
  graph, because it is matched against that text. Validation is unchanged: quotes must appear in
  that text.
- **Who builds:** of the calls that find no graph, exactly one wins the prompt's build lease. The
  lease is a row keyed by the prompt's sha256, taken by a single conditional update whose owner
  is read back. The winner saves the prompt and the tools with the lease.
- **The request:** it is sent to the builder in a thread of its own and names only the store and
  the lease (`build_request`). The call stops observing once the builder accepts it, and the
  builder's task goes on. The builder reads the prompt and tools from the lease row. It never sees
  a conversation, and the message stays small.
- **When the build ends:** the builder stores the graph in the lease's namespace and releases the
  lease. A failed build releases the lease too, and counts an attempt.
- **Retries:** after `MAX_BUILD_FAILURES` (3) failed attempts, no call starts another build for
  that prompt, and `ensure` logs an error. A lease expires after ten minutes (`LEASE_TTL_S`), so a
  builder that crashed is retried by a later call.
- **Local builds:** `DetachedBuild` runs `deploy --lease` as a local process session instead of a
  request to a builder agent.
- **Namespaces:** each namespace has its own tables. `python -m livekit.agents.beta.knowledge_graph
  clear --database DB_... --namespace NAME` deletes one namespace's graphs and builds.

## Result fields learned from calls

Without the field names of tool results, the compiler misses the follow-ups conditioned on result
values (a status, a usage over a limit) and can invent a field. `store.record_fields(tool, result)`
records the field names of a successful result in `knowledge_graph_fields__<namespace>`. Nested
objects are recorded as `parent.child`, list items' fields are recorded too, values are never
recorded, and each tool keeps at most `MAX_FIELDS_PER_TOOL` names.

Calls learn fields after a graph was built. Once every tool the graph names has known fields, and
the graph was built with fields for fewer of those tools than are now known, the next `ensure`
requests a follow-up-only rebuild. It goes to the same builder under the same lease and failure
rules. The new row keeps the graph's procedures and records `provenance: {version, result_fields}`.

## Conditions bound to result fields

A graph built without result field names states each follow-up's condition as a short phrase in the
policy's own words, such as `"when": "the line is not roaming enabled"`. A follow-up with a phrase
and no binding never fires. `FollowupBinder(graph, store=..., llm=...)` binds the phrases of a tool's
follow-ups the first time that tool returns, then returns the follow-ups that apply:

```python
from livekit.agents.beta.condition_binding import FollowupBinder

binder = FollowupBinder(graph, store=store, llm=builder_model)
notes = await binder.followups_for("get_details_by_id", result_json)
```

- **In code first.** The binder splits the phrase and the field names into words (snake_case,
  camelCase and dotted paths), stems them lightly and drops stopwords. It then reads the
  comparison:
  - A comparison word (exceeds, over, more than, at least, reaches) gives `at_least` against the
    number fields named after it.
  - A quoted or capitalised value gives `equals` on the text field the other words name.
  - A word that is a text field's value in the result, such as a status, gives `equals` with that
    word.
  - Otherwise the best-named field is used: a boolean equals false when the phrase negates it and
    true otherwise, and a negated number equals 0.
  - Ties and weak matches bind nothing.
- **Else one model call.** The phrase, the tool, and the result's field names with their value
  types go to the model, never the values. The answer must name fields the result carries, and
  `at_least` must compare numbers. A phrase that cannot be bound stays inactive and is logged.
  Each phrase is asked about at most once per process.
- **Stored back.** Each binding is stored on the graph's row with the version raised. The
  provenance records how each rule was bound (`code` or `model`). Later calls read the bound
  conditions from the row.

`deploy --fields` still produces bound conditions directly. The older path, which rebuilds the
follow-ups once calls have recorded field names, is off unless
`KnowledgeGraphStore(..., rebuild_with_fields=True)` turns it on.
