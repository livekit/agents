# Storage

Every thread has its own database containing transport history, the journal,
A2A tasks, and explicitly saved application fields. The framework loads and
commits transport records around each managed turn. Applications explicitly
load and save persisted context and routing state. A new worker continues
from committed records; in-memory changes are lost on a crash.

Application-facing field saves and independently committed business records
follow the [context transaction contract](../persistence.md#application-records-and-transactions).
The storage sections below define how managed transport writes are implemented.

## Task storage separation (proposed)

The [task design](../proposals/a2a-tasks.md) changes the current transport coupling described
below. It is a docs-only target, not a schema migration. Admission and retry deduplication
must use request receipts even when no task exists; execution attempts retain their own
IDs. Logical task identity is optional until work is accepted and stable across attempts.

Persist task input, serializable continuation, pending-input occurrence, terminal output,
handler/state version, wakeup facts and fenced execution ownership. Create/transition state
before publishing it. Promotion links the existing receipt to one task atomically; retries
on another worker return the same context and saved Message or task. A stale owner cannot
complete or resume canceled work. Do not silently merge waiting work into a new message's task.

A waiting task holds no lease, process, browser object or stream. Independent execution
ownership redispatches recorded work after a valid input/event/timer. Define storage parity,
durable wakeups, retention beyond thread idle TTL, and handler migration before claiming
week-long execution. Task records alone are not a workflow executor. External effects still
need operation-specific idempotency.

A managed tool returning TaskHandle also needs a durable conversation attachment. Persist
originating calls, task reference, observed revisions/cursor and pending-input correlation
before acknowledging the tool result. Reconcile task snapshots with new events to cover
completion racing subscription. Recover start-before-return through accepted request/origin
receipts; do not launch another task after an ambiguous start. Repeated attachment must not
multiply deliveries, and answer reservation must remain single-consumption across observers.
The exact storage/transaction design remains part of implementation review.

The table/schema and per-message TaskWrite path below describe the current implementation.
Their migration must preserve history, request batching, authorization, fencing and
worker-loss handling while removing mandatory task rows. Exact schema/resume APIs await review.

## Configuration

`Storage` is a host-neutral Rust trait, exposed as the public abstract storage
type accepted by `AgentServer(storage=)` and `a2a_session(storage=)`.
`AgentDBStorage` and `SQLiteStorage` implement the same contract. Handlers,
thread handles, and context stores depend on that contract rather than a
concrete backend. Python classes configure and wrap Rust implementations;
Python inheritance is not the backend extension mechanism.

```python
from livekit.agents.storage import AgentDBStorage, SQLiteStorage

# LiveKit Cloud.
server = AgentServer(storage=AgentDBStorage())

# Local development or self-hosting, with persistence on this machine.
server = AgentServer(storage=SQLiteStorage())
```

`a2a_session(storage=)` overrides the server's choice for one text door. A
call uses the server's storage and receives its thread as `ctx.thread`.
Participants sharing a thread must use the same storage namespace: the same
Cloud project or the same local directory. A local thread id does not identify
a thread in Cloud storage.

A server with no storage still speaks standard A2A: every message still
gets an A2A task id, and a text run has no `ctx.thread`. A call is never
without a thread: a `VoiceSession` given none runs on a new thread of the
local `SQLiteStorage()`, in its default directory. A supplied thread whose
partition does not load fails the start with its `StorageError` (`NotFound`,
`Unavailable`, ...); no other thread replaces it (see
[voice-session.md](../voice-session.md#the-calls-thread)).

How each text request and call names its thread is specified in
[threads.md](../threads.md#how-a-thread-is-found).

## Rust interface

Storage follows the [component ownership contract](components.md#storage-and-a2a).

The engine has three layers:

| Layer                                      | Responsibility                                                                               |
| ------------------------------------------ | -------------------------------------------------------------------------------------------- |
| `Storage`                                  | Thread lifecycle and opening a thread; implemented by AgentDB and local SQLite backends      |
| Shared `Thread`, `Partition`, `Run` and `Lease` | Typed reads, submission, partition acquisition and renewal, fencing and managed commits           |
| `ThreadDbConnection`                       | Execute the shared engine's reads and atomic statement batches against Cloud or local SQLite |

`lk-agents-storage` is a plain async crate that owns all database interaction and knows
nothing about sessions, voice or chat routing: a run's state is opaque JSON, written only
when its bytes changed, beside immutable keyed values the state may refer to. It owns
both backends, retries, fencing, lease renewal, resolution of lost
acknowledgments, pools and resources, reaching the network through
`lk-agents-net`. Every failure is a precise typed error: a database failure is
`Uncertain`, `Rejected { running_task_id }`, `LeaseLost`, `Unavailable`,
`NotFound` or `VersionConflict`; a request the caller made wrongly is `Invalid`,
`NotSerializable`, `TooLarge` or `Unauthorized`; the handler's own save refused
through its turn is `Refused(HostError)`; a cancelled turn is `Cancelled`. The A2A task decisions (deduplication, arrival order, inbox
policy, task transitions) live in `lk_agents_core::a2a` over request/result
records and error types declared in ABI; core does not depend on storage. The
runtime's A2A door executes core's storage effects by calling storage and feeds
the typed results back. The backends share the schema. Host-visible records and bindings are generated from
Rust declarations through the ABI machinery.

The crate groups implementation by responsibility:

| Location     | Responsibility                                                                                                                                                                         |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `backends/`  | Backend contracts; `agentdb/` and `sqlite/` each hold the backend (`mod.rs`) and its connection (`connection.rs`), and SQLite its cross-process `lifecycle.rs`                         |
| `thread/`    | `Thread` (`mod.rs`), `Partition` (`partition.rs`), `Run` and its commit (`run.rs`), lease ownership (`lease.rs`), batched operations (`db.rs`) and every thread-database statement (`schema.rs`) |
| `context.rs` | Context scope rows, the state size budget and application statements                                                                                                                  |
| `storage.rs` | The host's `Storage` class, `ctx.thread`, and the thread and run handles                                                                                                               |
| `http/`      | Generated ThreadService contract, request handling and the local listener                                                                                                              |
| `sql.rs`     | Bound statements, typed results, row decoding and schema splitting                                                                                                                     |
| `cursor.rs`  | Opaque page cursors                                                                                                                                                                    |
| `testing.rs` | Test support: temporary local storage and thread fixtures                                                                                                                              |

The session layer over it lives in `lk-agents-runtime`: `persistence/` holds the field store
(`context/`), the routing state (`session_state/`), its compact snapshot (`snapshot.rs`:
`SessionRun` hydrates a run's state as it opens and packs it as it writes) and the bindings;
`voice/store/` is the voice session's store.

SQL is declared with `statement!` beside the database it runs on: the thread database's in
`thread/schema.rs`, the local registry's in `backends/sqlite/mod.rs`.

Backend helpers stay with their implementation. Tests sit beside their subject; Cargo declares
the integration targets explicitly.

The internal adapter deliberately targets SQLite semantics. A future non-SQL
backend could implement the public storage contract with a different engine,
but would have to satisfy the same thread, read and managed-turn guarantees.
The SQL adapter does not promise compatibility with arbitrary databases.

### Thread lifecycle

The server-facing `Storage` trait opens shared engine handles. Thread
metadata crosses as the threads service's own `livekit-protocol` records
(`livekit_protocol::agent::agent_thread`): `CreateRequest`, `UpdateRequest`,
`ListRequest`/`ListResponse` and `Thread` (named `ThreadRecord` in the crate, where
`Thread` is the engine's handle), the same messages the Cloud threads
service speaks, on both backends.

```rust
#[async_trait]
pub trait Storage: Send + Sync {
    async fn create_thread(&self, request: CreateRequest) -> Result<ThreadRecord, StorageError>;
    async fn get_thread(&self, thread_id: &str) -> Result<ThreadRecord, StorageError>;
    async fn list_threads(&self, request: ListRequest) -> Result<ListResponse, StorageError>;
    async fn update_thread(&self, request: UpdateRequest) -> Result<ThreadRecord, StorageError>;
    async fn delete_thread(&self, thread_id: &str) -> Result<(), StorageError>;
    async fn open(&self, thread_id: &str) -> Result<Thread, StorageError>;
    async fn get_thread_items(&self, id: &str, partition: Option<&str>, after: Option<&str>, limit: i64)
        -> Result<ThreadItemPage, StorageError>;
    async fn get_thread_tasks(&self, id: &str, status: Option<TaskState>)
        -> Result<Vec<ThreadTask>, StorageError>;
    async fn close(&self);
}
```

| Operation                              | Contract                                                                                                                                                                   |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `create_thread`                        | Accept optional scope, attributes and idle TTL; mint an `AT_` id and return only after its metadata and database exist. A partially created thread must not become usable. |
| `get_thread`                           | Return thread metadata; unknown, deleted or expired threads fail with `NotFound` (Python `ThreadNotFound`).                                                                |
| `list_threads`                         | Page live threads, in an unspecified order stable across pages, of one scope or (empty scope) the project; 50 a page by default, 100 at most; rows leave activity and expiry unset. |
| `update_thread`                        | Merge attributes (an empty value deletes the key) and apply an idle-TTL update, returning the updated metadata. This is the activity boundary that moves expiry.           |
| `delete_thread`                        | Make the thread unavailable, coordinate with active handles, and reclaim its metadata and database; repeating deletion is safe.                                            |
| `open`                                 | Resolve an existing thread and return the shared engine's `Thread` handle. Opening alone does not acquire a partition lease; each lease names the owner that takes it.          |
| `get_thread_items`, `get_thread_tasks` | Namespace reads of one thread's items and tasks through the backend's read interface; the default borrows the thread with `open` and releases it on either result.         |
| `close`                                | Release backend-owned resources after active handles have settled; repeated close is safe.                                                                                 |

Thread creation/deletion spans registry and database resources. Backends must
recover partial lifecycle operations; the trait does not imply a SQL transaction
can span a Cloud service and a thread database. Expiry uses the same visibility
and deletion rules. Cloud runs its service sweeper; SQLite checks expiry on
access and performs local cleanup without requiring a running worker to make
expired threads invisible.

### SQLite execution

`ThreadDbConnection` is internal to the storage backends. AgentDB executes over its
WebSocket data plane; local SQLite executes against a file without blocking the
async executor. A `Statement` is SQL with positional `?N` parameters and the
`SqlValue`s they bind (`Null`, `Int`, `Double`, `Text`, `Blob`); a `Row` is the
values of one result row in select order; neither depends on a backend's wire
format or driver types.

```rust
#[async_trait]
pub trait ThreadDbConnection: Send + Sync {
    async fn query(&self, statement: Statement) -> Result<Vec<Row>, StorageError>;
    async fn batch(&self, statements: Vec<Statement>) -> Result<BatchResult, StorageError>;
    async fn close(&self);
}
```

| Operation | Contract                                                                                                                                                                       |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `query`   | Execute a read and return its rows, without changing the database.                                                                                                             |
| `batch`   | Execute ordered statements in one atomic transaction, returning each statement's rows, including `RETURNING`, and affected-row count. Success means the transaction committed. |
| `close`   | Release this connection; repeated close is safe. Backend cleanup also handles cancellation and exceptional exit.                                                               |

Connections preserve the distinction between a rejected write and a commit
whose acknowledgment was lost. A timeout or disconnect must not be reported as
proof of rollback. The engine applies the existing run-id idempotency and
version/fence rules when resolving uncertain outcomes and reports an outcome it
cannot resolve as `Uncertain`. Both backends enforce
the same schema compatibility, serialization limits and storage error contract.

### Write retry contract

- Writes use `Resend` with the same idempotency key across retries.
- Only a connection that actually sent a write constructs `Unacknowledged::sent`; other
  layers preserve the uncertainty they receive.
- Lease-free writes check the run's `run_ended` state so repeated application adds no effects.
- Resending an already-applied write returns success.
- `Uncertain` reaches the caller only after retries are exhausted and the outcome is still unknown.

## Reading thread items and tasks

Opening a thread returns a handle with typed content reads. These are shared
engine operations implemented using `ThreadDbConnection`; callers do not write
SQL and backends do not implement a separate history/task repository.

| Thread operation                  | Returns                                                                                                    |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `list_items(partition, cursor, limit)` | A page of chat items with an optional partition filter, an opaque continuation cursor and a bounded limit       |
| `list_tasks(TaskQuery)`           | A page of task records with partition/status filters and explicit paging and ordering for the requested listing |
| `task(task_id)`                   | One task record, or no record if it does not exist in this thread                                          |
| `journal(after_id, limit)`        | A page of journal events for authorized runtime/operations callers                                         |

Python's `ctx.thread` exposes the same three content reads under the same
names, `list_items`, `list_tasks` and `task` ([threads](../threads.md)), with
`journal` beside them.

Content reads require neither an active agent run nor a partition lease. A backend
can open a thread solely for reading. Reads observe committed records; staged
context writes and in-flight history are not exposed.

Item pagination uses insertion position (`items.pos`), with an optional partition
filter. Task queries distinguish insertion-order thread browsing (`tasks.pos`)
from A2A `tasks/list`'s last-updated ordering. Each listing has a stable
tie-breaker and an opaque cursor bound to its filters/order; a cursor is not
an offset, and paging across calls does not promise a frozen snapshot while
other runs commit. Request/response records and their host bindings are
declared in Rust.

`GetThreadItems` and `GetThreadTasks` are the Cloud threads service's external
API operations. They remain available with their existing authorization and
wire contracts; they project these same stored item/task records. They are
distinct from the A2A endpoint's task listing.

### Frontend access

Backend read capabilities are shared; a hosted browser-facing API is a Cloud
capability. With AgentDB, a frontend can call `GetThreadItems` and
`GetThreadTasks` through the threads service to render a conversation, using
an authorized thread read grant. Project API secrets stay on the backend.

| Caller                        | AgentDBStorage                                  | SQLiteStorage                                                 |
| ----------------------------- | ----------------------------------------------- | ------------------------------------------------------------- |
| Worker or application backend | Typed reads through the thread handle           | The same typed reads against local files                      |
| Browser frontend              | Cloud threads API with an authorized read grant | An application-provided HTTP API that calls the thread handle |

Local SQLite files live on the worker's machine. The browser cannot use the
Cloud threads API to read those files, and a local thread id is not registered
in Cloud. To render a local conversation, the application serves authorized
read routes from a process that can access the same storage directory. Those
routes validate caller access and return item/task pages from the thread
handle. SQLiteStorage does not automatically expose HTTP routes or provide
Cloud's token validation, grant enforcement or hosted read service.

Providing a built-in local HTTP facade is outside this storage contract.
Applications can build one without writing SQL or invoking an agent. Their
frontend uses the application API rather than assuming the Cloud threads
service exists for every storage backend.

Conveniences such as `chat_history(partition_key=)` and `partition(...).history()` can
assemble the corresponding pages. They do not replace the paginated read
operations needed for large conversations and task listings. Saved application
fields and the operations journal retain their separate access boundaries;
external item/task reads do not grant access to either.

## What is saved

The database holds one partition per configured handler that took part (see
[partition mechanics](#partitions)) and one journal for the thread.

| Record  | Scope and contents                                                     | Ownership                                                      |
| ------- | ---------------------------------------------------------------------- | -------------------------------------------------------------- |
| History | Per partition: messages, tool calls and results                             | Application-editable model context                             |
| State   | Explicitly saved context fields and routing state, identified by scope | Application chooses load/save; framework validates and commits |
| Tasks   | Per partition: A2A status, question, result and transport history           | Framework                                                      |
| Inbox   | Per partition: transport messages waiting under the `batch` policy          | Framework                                                      |
| Journal | Per thread: append-only events                                         | Framework; see [journal](#journal)                             |

Unmarked context values, including runtime clients, are not saved. Python
stack frames and local variables are not restored between turns. Media bytes
are stored separately from thread records. Attachment references belong to
the application, which resolves and authorizes access to their content.

Payloads are JSON and queryable in place. Schema changes require compatibility
validation and explicit migrations where needed; adding a key is not sufficient
to guarantee compatibility. State is JSON-shaped and under 64 KiB: a field that cannot be written as JSON raises
`NotSerializable` naming it, a larger state raises `TooLarge`.
The byte budget counts the complete keyed map of saved fields in the partition's
referenced scopes and saved routing state, once per scope. Schema manifests
and revisions are metadata, separate from application values.

## Partitions

A partition is a storage and concurrency boundary within a thread.
`a2a_session(partition_key=...)` and `rtc_session(partition_key=...)` select it;
both default to the protocol's `DEFAULT_PARTITION_KEY` (`"default"`). The framework
resolves omitted keys before issuing SQL. Every stored row requires an explicit,
non-empty key, so a missing internal key fails instead of silently sharing history.
Agent, handler and endpoint names do not select
persistence identity. It holds transport history and tasks. A local agent
invocation does not allocate a partition merely because it has another agent name.

Local routing frames and their private histories are saved by an explicit session binding.
An optional application SessionState field exposes a read-only view. Several frames may reference the same agent
definition while remaining separate conversations.

```
thread AT_...                one database
├─ partition "front-desk"         history, application data, tasks of the front desk
├─ partition "eligibility"        the same for the expert it delegates to
└─ journal                   every event from every partition, append-only
```

The database and journal are shared by all partitions. History, tasks, inbox and
lease ownership are per partition; saved fields retain their explicit context-scope
identity. See [what is saved](#what-is-saved).

A call and a text endpoint share transport history when they select the same
partition in the same thread. Their application data remains subject to explicit
load/save. The grouping handler supplies no partition identity.

Each direct `agent.run()` executes the selected agent. An optional
[TextSession](../text-session.md) owns local routing frames and private histories;
the application opts into incremental routing persistence with `ctx.store.bind(app)`. Remote endpoints using
the same project thread own their configured partitions.

Context sharing is explicit. Shared persisted scopes serialize updates;
separate child contexts have independent fields. See
[application context](../context.md).

The partition inbox batches incoming transport messages. The live session's
[conversation-owned inbox](../voice-session.md#conversation-owned-inbox) holds
expert events and reply correlation in process for the originating frontend
conversation. It is push-driven and does not require AgentDB. Persistence for
frontend event recovery is optional and separate from partition request batching.
Sharing a partition or thread database does not share that frontend queue. Neither
mechanism requires application code to manage another public queue API.

### One writer at a time

A partition has exactly one writer at a time, held two ways:

- **The lease.** A run takes the partition's lease before it loads anything and
  keeps it until its commit. The lease lives for 30 seconds. Every fenced
  checkpoint renews it, and the holder sends a renewal only after 10 seconds
  without one. Both durations are storage options. The renewal interval must be
  positive and less than half the TTL, leaving room for a renewal request
  before expiry. A worker that dies stops renewing, allowing takeover after expiry:
  within 30 seconds of its last write or renewal.
- **The fence.** Every commit is conditional on the version the run loaded
  and on its lease token, and bumps the version. A run that outlived its
  ownership and finds its token or version replaced gets `VersionConflict`
  and writes nothing. Taking over replaces the token before the new owner
  commits, so an unchanged version cannot authorize the previous owner's write.

Renewal uses monotonic deadlines anchored immediately before the database
request starts, including the initial acquisition. Time waiting for an acknowledgment
consumes the ownership budget. Requests run on a start-to-start cadence and are bounded
by both the renewal interval and the remaining budget; retryable failures never extend
that budget. A successful renewal or checkpoint received before the deadline establishes a
new budget from that request's start time, and the next renewal waits a full interval from
it.

Once the local ownership deadline passes, or the database reports that the token
was replaced or released, the handle reports `LeaseLost`. Loss is terminal for that
handle: restarting its renewal cannot revive it. The handler checks ownership before
starting or continuing work, and a ready loss notification takes priority over a ready
checkpoint, token or output. Cleanup still settles. Resuming execution requires a fresh
acquisition and state load.

Database expiry permits takeover; it does not itself replace the token. A conditional
database renewal can succeed while the token is unchanged, but a late acknowledgment
does not revive a locally expired handle. The atomic token/version check remains the
authority for managed commits and fenced cleanup.

The lease coordinates run admission; the database fence rejects stale managed
writes after takeover, including when a paused former owner resumes before
learning it lost ownership. Observed lease loss stops new conversational work
and cancels the run's invocation while preserving cleanup responsibility.
It cannot forcibly stop application code or undo an already-started action.

Independent application writes and external actions use their receiving
system's conditional-write, fencing and idempotency contracts. Idempotency
deduplicates an operation; it does not by itself reject a stale owner's action.
The partition's unique token is checked against its database row; it is not a monotonically
increasing fencing epoch that an independent downstream service can order.
Uncertain effects require reconciliation. Sharing a thread database or taking
its partition lease does not extend the managed fence to another transaction or
service. See [application records and transactions](../persistence.md#application-records-and-transactions).

Runs waiting for a partition execute in the order their messages arrived: each
message's `submitted` row is written before its run waits for the lease,
and the rows' order is the order the waiters run in. A waiter confirms its row's
`updated_at_ms` while it waits; a row not confirmed for 60 seconds is a dead waiter's and
no longer holds back newer messages. Under `queue`, a waiter that has not taken the partition within 60 seconds gives up,
and its task fails with `livekit/reason` `lease-timeout`, unless it continues a task that is still open or a waiting message continues its own. Under `batch` a
waiter keeps waiting: the run that drains the inbox owns its messages.

The `concurrent` policy is the one exception: its runs take no lease and
commit append-only, with no fence, and write no state.

### Voice and text share a partition

A store-bound `VoiceSession` and a text endpoint selecting the same thread and
partition share the database's ownership boundary. Voice acquires ownership when
a speech starts or an accepted turn with no reply saves; overlapping speeches can keep
the same run alive until their work settles. Text requests wait under the
endpoint's admission policy while that ownership is held. Each acquisition
reconciles committed transport history before execution. Application code must
reload marked context fields before using updates saved by another activation.
See [session checkpoints](#session-checkpoints-and-reconciliation) for voice timing
and [context binding](../persistence.md#session-state-and-explicit-binding) for opting in;
a `thread=` association alone does not activate session persistence.

### Two brains, one thread

When a call delegates to an expert that shares the caller's thread (under
[explicit authority](../protocol/a2a.md#delegation-and-conversation-data); the
card's `capabilities.extensions` entry is only a capability hint), the
caller's worker writes the caller's partition and the expert's worker writes the
expert's. Neither writes the other's rows. The expert's result reaches the caller through the delegate tool; the
expert's own turns stay in its partition. A tool reads another agent's history
with `ctx.thread.partition(partition_key).history()`; the journal, shared, orders every
partition's events in one sequence.

## The unit of work

A managed turn is a unit of work for framework records and explicitly staged
context writes. Independently committed application transactions and external
effects have their own commit boundaries.

- **Load.** Taking the partition's lease loads its history, state and
  journal events in one acquire/load batch. The whole history is loaded;
  compaction, when a conversation outgrows a context window, sits in front of the run and is
  not part of storage.
- **Commit.** Leaving the run writes the history, explicitly staged context/routing writes,
  the events, the task rows and the usage in one write,
  fenced on the version loaded and the lease token, and releases the lease.
  A run that lost its lease meanwhile gets `VersionConflict` and writes
  nothing.
- **Checkpoint.** A bound session writes accepted conversation progress under its existing
  fence without advancing the partition version, ending its task, saving ordinary application
  fields or releasing the lease. It renews the lease, and leaves the routing state as stored
  when it did not change. The routing state's root history refers to the partition's
  `items` rows written with it, so a voice conversation is stored once in `items` and once in
  the journal; a row carries every field of its item (metrics and a call's group the protocol
  has no field for ride its `extra`), so it reads back as written. Other content (private
  frames, a dialogue ordered apart from the rows, remote work) is immutable `value` journal
  entries keyed by a hash of their JSON: equal content is one entry, written once, and a
  private fork can retain an older revision of an edited item. Only the compact routing state
  and its references count against the context-state budget.
- **Fail.** A run that raises discards its uncommitted suffix and staged app writes, records
  `run_ended` and releases the lease. Previously committed conversation checkpoints remain.
  When it raised a storage error (the database lost, or
  the handler's own save refused: a stale save, a field that is not JSON, a
  state too large), its task then ends `failed` `storage-unavailable`. A
  failure no task row can carry (a `reject` message whose row was never
  written) is answered with the database's error instead.
- **A rejected save** ends the task `failed` with `livekit/reason`
  `storage-unavailable`; its staged turn changes were not committed.
- **A lost acknowledgment** is not a failure. The task stays `working` while
  the runtime checks the database for that run; the request returns the
  current task after a bounded wait, and `tasks/get` later shows the real
  outcome. The framework never reports a failure it did not
  observe.
- **No double answers.** A message is identified by its `messageId`, unique
  per partition: a resend returns the task the first send created, finished or
  still running, and runs nothing new. A run id that already committed
  yields a closed run that writes nothing.
- **An early row.** Each message's task row is written `submitted` before
  its run waits for the lease, so `tasks/get` from any worker finds it at
  once; it goes `working` when the run takes the partition and reaches its
  terminal state in the commit. A commit writes no answer, question, failure or
  `Working` reply to a task while another message that names it waits for its turn: that message's row is still
  `submitted`, or the `live` owner that picked it up names the task in the commit, which then
  writes no cancellation or rejection by another turn either.
- **A dead worker.** A run whose worker died is not run again: its task
  fails `worker-lost` when the next holder finds it, and the client resends.

Text streaming checkpoints coalesce at 250 ms or 64 KiB of new text and flush at execution
boundaries. Incomplete replies retain their stable item id and are marked interrupted. Voice
records heard speech within 5 seconds of its being heard, not per segment; final delivery and
truncation ride the turn's commit, replacing the partial item. A crash mid-reply loses at most
the last 5 seconds of what was heard. Generated but unheard text is never stored as speech. A stored
tool call without a result requires reconciliation before new execution; recovery does not
replay its body automatically.

### Session checkpoints and reconciliation

Persistence serves both session kinds. A session decides when its state is ready
to save and how it is packed; storage owns database runs, item diffs, fencing and retries.

Voice's `agent_session::storage` coordinator owns checkpoint timing and receipt
barriers for delivered speech and tool steps. The runtime's `VoiceStore` is the
storage adapter for overlapping speech owners.
`SessionBinding` owns explicit binding, live session views and text checkpoint
publication through `ContextStore` and native `SessionState`. Both adapters use
the shared `Run` for database history baselines, item diffs, fenced writes and
write identity. Runtime executes correlated effects and returns acknowledgments,
including task death.

A voice turn's durable points are its acquire, each tool's intent and result, heard speech and
its commit. Recognition is not saved before its turn is accepted, and the accepted user item is
saved with the turn's first checkpoint or its commit: a crash before then loses the user's
words, never what the agent said. A turn accepted without a reply still saves.

The [public persistence contract](../persistence.md) defines binding, snapshots,
explicit application saves and transaction boundaries. Both session adapters
use the shared run/checkpoint machinery below.

Voice additionally checkpoints delivered playback. A save carries concrete
items and a submission sequence, rather than asking storage to guess which user turn to save.
The database compares stable IDs, payloads and positions against the run's loaded baseline.
Already stored items are unchanged unless their accepted revision or position changed.

Acquisition always reads and reconciles under ownership before releasing the next model read.
Explicit local history is not proof that unseen database rows were deleted. A concurrent
writer's rows survive the first acquisition; an unchanged stored baseline permits local edits,
while another writer's changed version wins reconciliation. Progress and terminal voice saves
share a submission order so a delayed older operation cannot overwrite newer history.

Success receipts mean the included checkpoint is durable, even if another speech still owns
the shared run. Only a receipt marks edits saved. Failed or lost work returns a typed result;
a bound session closes on storage failure. Closing waits for outstanding conversation saves.

SQLite uses WAL with `synchronous=NORMAL`. A successful checkpoint survives process crashes;
power loss can lose recent commits that have not reached stable storage. No numeric loss
window is promised. Immutable history revisions and message/task receipts remain for the
thread's lifetime. Consumed inbox rows are deleted in a fenced commit once their task is terminal;
retries still resolve through the retained task receipt. Nonterminal rows are retained.
Internal applied-write receipts have a 24-hour horizon, exceeding the bounded write-resolution
period. History pruning must preserve every referenced item revision and ordered history list,
and the `items` rows a routing state's root history refers to.

### Application writes and failure boundaries

The [application transaction contract](../persistence.md#application-records-and-transactions)
defines SQL access and managed versus independent commits. Storage executes
that choice through `ContextStore` and `Run`; it keeps no SQL transaction open
across model or tool network calls. Fencing protects managed writes only.
Independent transactions and external effects retain their own durable
boundaries and idempotency requirements.

## Backends

### Local SQLite storage

`SQLiteStorage()` defaults to `~/.livekit/agent-threads/<project_id>`, alongside
the LiveKit CLI's `~/.livekit/cli-config.yaml`. The `LIVEKIT_AGENT_THREADS_DIR`
environment variable replaces `~/.livekit/agent-threads` (the test suite points
it at a temporary directory); `SQLiteStorage(directory=...)` overrides the whole
location. Relative paths resolve against the working directory once at
initialization, before workers start. The resolved absolute path is logged at
startup and passed unchanged to job processes. Reusing the directory restores
saved threads across restarts; choosing another directory creates a separate
storage namespace.

The default directory is shared by local workers for this OS user. A local
storage failure is reported; it never causes a fallback to Cloud.

```text
~/.livekit/agent-threads/default/
├─ lifecycle.lock
├─ registry.sqlite
├─ streams.sqlite      # with durable streams: every thread's task streams
└─ threads/
   ├─ AT_abc.sqlite
   └─ AT_def.sqlite
```

The registry holds thread metadata for lookup, listing and lifecycle operations.
Each thread has one database file named `<thread_id>.sqlite`, containing all
its partitions, history, saved application fields, tasks, inbox and journal. With
durable streams on, the events of every thread's tasks are kept in the directory's
`streams.sqlite` instead, beside the registry. SQLite may create its own WAL and
shared-memory sidecar files alongside these files.

The local backend mints `AT_` ids and creates the thread database when creating
a thread. It validates ids before constructing paths; a supplied id is never
treated as an arbitrary filesystem path. Unknown ids follow the common
`NotFound` contract.

Separate processes on the same machine can share a directory and use the
shared engine's database-backed leases and fences. Thread database operations
hold a shared lock on `lifecycle.lock` and check registry visibility before
accessing SQLite. Deletion takes the exclusive lock, waits for in-flight
operations, removes the registry row and reclaims the files, then deletes the
thread's task streams from `streams.sqlite` when the file exists, with streams on
or not. Existing handles
then fail with `NotFound`; expiry is checked on every operation as well. The
lock file remains in place so all processes keep locking the same inode.
Local disk storage provides
no replication across machines. Local storage requires no Cloud account or
running agent-db service.

### Cloud AgentDB storage

`AgentDBStorage` uses LiveKit Cloud's agentstore: agent-db holds thread
databases and the threads service mints `AT_` ids and manages thread metadata.

| Argument                | Environment variable when omitted                                                                                   |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `api_key`, `api_secret` | `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`                                                                             |
| `lease_ttl`             | a `timedelta`; `LIVEKIT_AGENTDB_LEASE_TTL` in seconds, else 30 seconds                                              |
| `renew_interval`        | a `timedelta`; `LIVEKIT_AGENTDB_RENEW_INTERVAL` in seconds, else 10 seconds; positive and less than half `lease_ttl` |
| `holder`                | this worker's lease holder id, `<hostname>-<pid>` by default                                                        |

AgentDB sends uncompressed requests by default. If the server supports compressed requests,
set `LIVEKIT_AGENTDB_COMPRESSION=true` before connecting. The client then compresses
`Exec`, `Query` and `Batch` messages of at least 1 KiB with zstd. It accepts compressed
responses regardless of this setting.

#### Connection and authentication

Every worker using `AgentDBStorage` reaches agentstore through LiveKit's public
API, at one base URL derived from `LIVEKIT_URL`
(`wss://<project>.staging.livekit.cloud` uses
`https://beta-api.staging.livekit.cloud`, `wss://<project>.livekit.cloud`
`https://beta-api.livekit.cloud`).

| Service                      | Under the base URL          |
| ---------------------------- | --------------------------- |
| the data plane, a WebSocket  | `/v0/agentstore/db`         |
| threads, `ThreadService`     | `/v0/projects/p_/threads`   |
| databases, `DatabaseService` | `/v0/projects/p_/databases` |
| task streams, with durable streams on | `/v0/agentstore/streams` |

`p_` is the project of the request's token. The worker mints its own tokens
from the project's key and secret: the data plane takes a token for the one
database it dials, one hour, minted per dial: a thread's database, which has the
thread's id, through `agentThread` with `sql` ([auth](../auth.md#threads-and-databases)); the threads and
databases services a short-lived one per request. HTTP requests carry it as
`Authorization: Bearer`; the data plane carries it as `access_token` on
the WebSocket upgrade, so a proxy admits the connection before the first
frame, and again in its `Hello`.

With durable streams on (`LIVEKIT_AGENT_DURABLE_STREAMS=1`), each A2A task's stream is
`/v0/agentstore/streams/<task id>`; `LIVEKIT_AGENT_STREAMS_URL` replaces that collection's URL,
to reach streams on another host. Each request carries a token minted for it, good for one
hour, for the one stream: a reader's has read on it; a writer's also has write on it and on its
thread, since the writer names the thread the stream belongs to and deleting the thread deletes
the stream.

The threads service owns lifecycle operations and expiry. Updates through
`UpdateThread` move expiry according to `idle_ttl`; managed turn commits do not
implicitly touch a thread.

## The tables

The schema is livekit/protocol `livekit/agent/thread_schema_v1.sql`, which
`livekit-protocol` carries as `agent::THREAD_SCHEMA_V1`; the framework runs it
on a database's first write. The framework adds its private `context_scopes`
table for persisted application fields. Every stored timestamp is a Unix millisecond
integer, including leases, inbox arrivals and application write receipts.
JSONB columns hold JSON. The file
tags each column with who reads it: the platform (the threads service's
GetThreadItems and GetThreadTasks), the A2A methods, or the framework.
The stored `partition_key` names a history/state/write-ownership partition; it is
independent of the destination endpoint. `tasks.endpoint` records that destination
once, and inbox dispatch joins it by `(partition_key, task_id)`. Request acceptance must
retain the destination on retries, and batching must not cross endpoint boundaries.
`events.event_key` optionally identifies an incremental recording write so it can
be retried without appending twice. These columns do not define SQL session frames
or change the typed routing-state format.

Indexes cover model-context order, insertion pagination, task status, message
deduplication, inbox dispatch and journal reads. The run-receipt index contains
only `run_ended` events, so ordinary journal events do not pay for that lookup.
A separate `(updated_at_ms, task_id)` index serves A2A's task listing order.
Payload contents have no indexes: these typed documents are loaded by their row
keys, rather than searched by arbitrary JSON fields.

SQLite item pages use separate query branches for an entire thread and a single
partition, so the partition index can seek past unrelated history in either
direction. The local registry indexes `(scope, last_active, thread_id)` for thread
listings. Writes already use WAL and batch each commit in one transaction.

`items.seq` is the item's position in its partition's conversation: the lease holder writes
every row with its place in the whole history it holds, so a row written early (a checkpoint)
moves to its place when a later write puts something before it, and history reads order by
`(seq, pos)`, never by write order. A run without the lease only appends: its rows take their
place after what it loaded, ties going in insertion order. `pos` on `items` and `tasks` is the
insertion order, never reused, the platform's page cursor; `id` on `events` and `inbox` is the
insertion order.

| Table            | One row per                   | Columns                                                                                                                                                              |
| ---------------- | ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `schema_version` | database                      | `version`                                                                                                                                                            |
| `items`          | history item                  | `pos`, `id` (the item's id), `partition_key`, `seq`, `message_id`, `payload`: the item as `livekit.agent.ChatContext.ChatItem` protobuf JSON, which the threads service reads |
| `tasks`          | A2A task                      | `pos`, `task_id`, `partition_key`, `endpoint`, `name` (an optional application task label), `message_id`, `status`, `updated_at_ms`, `data`, `internal` |
| `partitions` | partition | `partition_key`, `version`, `state`, `lease_holder`, `lease_token`, `lease_expires_at_ms`, `drained_id` (the last inbox `id` a run consumed)                                |
| `events`         | journal entry                 | `id`, `occurred_at_ms`, `partition_key`, `run_id`, `event_key`, `type`, `payload` |
| `inbox`          | message received during a run | `id`, `partition_key`, `task_id`, `message_id`, `message`, `received_at_ms`                                                                                                      |
| `context_scopes` | persisted application scope   | `scope_id`, `partition_key` (the committing owner), `revision`, `fields`, `contracts`, `manifests`                                                                            |

An item's `payload` keeps what the model needs to see the conversation
again: messages and their text, function calls with their `extra`, function
call outputs. It does not keep image or audio content, `group_id`,
a tool output's `reply_required`, or the message ids an inbox batch merged
into one user message (those are on the tasks, as `livekit/mergedInto`). A
row in any other shape fails the load. Each `extra` value (the protobuf's
string map) is stored as its JSON text, a string as a quoted JSON string, so it
reads back exactly; a value that is not JSON, as rows written before stored a
string, reads as that string.

A task row is the A2A `Task`: `id` is `task_id`, `contextId` the thread id,
`status` is assembled from `status`, `data.status_message` and `updated_at_ms`.
`data` also holds `history`, `artifacts` and `metadata`.
`message_id` is optional: it links the initiating incoming message for retry
deduplication. Tasks initiated without an incoming message leave it `NULL`.
`internal` holds framework transport metadata, including the pending question
(`ask`), `deadline`, `parent`, `answered` when a handler answered the turn `Working`, and
`replies`, each reply to a follow-up under the `messageId` it answers. For open delegated tasks,
the private `caller_transcript` field retains bounded caller lines by ID across questions. The
write that stores the task as ended clears it, and an ended task keeps only the replies.
`undelivered` holds the outcomes that a newer message overtook, each with its `status`, its `text`
and the session `questions` it asked. The write that publishes an outcome of the task clears it.
The task id is minted by the framework; with durable streams on, it is also the id of the
task's stream, so the row keeps no reference to it. A row found `working` when a new run picks it up
belonged to a worker that died, unless a handler answered it `Working`: no run holds that one.

## Journal

Every thread keeps two records of itself. The **history** is what the model
sees: messages, tool calls and results, one per partition, owned by the developer
and editable, since truncating it, inserting a summary or deleting an item
are the developer's tools for managing context. The **journal** is what
happened, owned by the framework and append-only: who ran, when, on which
channel, what a tool did. A developer cannot edit it, which is the point.

### Why it exists

- **Derivations that must be trusted.** A run that started and never ended,
  the channel each request came on, the order of events across agents: all
  derived from the journal, never from the editable history. Who is
  speaking in a text-session conversation is recorded in the application's session state.
- **A record that survives compaction.** After a long conversation is
  summarized, the history is short and the journal still holds every turn.
- **The same events for every observer.** The journal's events are the
  same `AgentSessionEvent` objects the voice runtime emits to the console,
  dashboards and evals. A thread opened later replays the same objects
  production recorded.
- **Debugging a thread after the fact.** Opening a thread's journal shows
  what the agent did and why, tool by tool, including what a crash left
  unfinished.

### What is in it

One journal per thread, shared by every partition. Each event carries:

| Field     | What                                 |
| --------- | ------------------------------------ |
| `id`      | its position in the thread's journal |
| `occurred_at_ms`   | when it was written, in milliseconds |
| `partition_key`    | the agent it belongs to              |
| `run_id`  | the run it happened in               |
| `event_key` | optional retry identity for incremental writes |
| `type`    | one of the types below               |
| `payload` | the event, as JSON                   |

| Event                     | What it records                                                                                                       |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `run_started`             | a run began: its optional task id and channel. A `run_started` with no `run_ended` after it is how an interrupted run is found |
| `run_ended`               | how the run ended: `outcome` (`completed`, `input-required`, `failed`, `canceled`, `rejected`) and `reason`           |
| `usage`                   | the run's model requests, tokens and tool calls                                                                       |
| `conversation_item_added` | an item entered the history: a message, a function call, a function call output                                       |
| `value`                   | an immutable value a partition's state refers to by key: the session snapshot's item revisions and revision lists |
| `tool_execution_updated`  | one call's lifecycle: started, a progress update from `ctx.update()`, ended                                           |
| `error`                   | a failure the runtime recorded                                                                                        |

Each type is one declared record (`lk_agents_abi::storage::journal::JournalEvent`)
that the core or storage producing the event builds; a stored payload of the
wrong shape for its type is refused when read.

On a call, the voice runtime's own events are recorded as well: agent and
user state changes, transcripts, interruptions, end-of-turn and
answering-machine detection. They are the same `AgentSessionEvent`
payloads exposed by live session events and are not listed here.

### Reading it

Inside a run, `await ctx.thread.journal(after_id=0, limit=100)` returns one
page in order; pass the last `id` to read the next. Outside the agent the
journal is readable only through the admin-only
[admin API](../clients.md#admin-reads); the public
threads API and A2A do not expose it.

### What is not in it

Audio and images; persisted application fields and routing state, which are explicit snapshots
rather than a stream of edits; and anything the developer writes to the history by
hand, which is why the two are separate.

## Verification

Run the same storage contract suite against real SQLite and AgentDB, each
backend configured through the host's `Storage` namespace, so the A2A door's
tests run its one construction path. A fake
AgentDB server injects faults (disconnects, lost acknowledgments, rejections,
slow responses) to reach every typed error; AgentDB integration tests use a
Cloud project; local tests need only a temporary directory. Core, runtime and
storage component tests cover A2A execution and typed errors. The DST covers
voice and room simulations over fakes. Cover:

- Thread lifecycle, expiry visibility, paging, and recovery from partial
  creation or deletion.
- Persistence across restart, schema compatibility, explicit context saves,
  serialization limits, and application transactions joined to or
  independent of the managed commit.
- Competing processes, paused owners resuming after takeover, lease renewal/loss,
  cancellation and stopped admission after observed loss, stale revisions and
  fenced commits. Application action fixtures verify their declared
  conditional-write, fencing and idempotency behavior separately.
- Duplicate messages, arrival order, inbox handling, commit failure, worker
  loss, pending human input, and uncertain commit acknowledgments.

Assert authoritative committed records as well as caller outcomes. A rejected
staged write and a committed write whose acknowledgment was lost are different
cases. Backend tests must establish both.
