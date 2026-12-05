use lk_agents_abi::storage::context::{AppStatement, ContextScope, ContextScopeWrite};
use lk_agents_abi::storage::journal::JournalEvent;
pub use lk_agents_abi::storage::thread::TaskOrder;
use serde_json::{Map, Value};

use crate::cursor::Cursor;
use crate::sql::{BatchResult, Bind, Cells, FromCell, Row, SqlValue, Statement, Table, first_cell};
use crate::thread::run::TaskState;
use crate::thread::schema::*;
use crate::{StorageError, TaskPickup, TaskWrite, ThreadDbConnection};

/// The largest `tasks/list` page A2A allows.
const MAX_TASK_PAGE: i64 = 100;
/// The largest state, in bytes.
pub const STATE_LIMIT: usize = 64 * 1024;

/// A task listing's filters, order and position: A2A `tasks/list`, or browsing a thread.
#[derive(Debug, Clone, Default)]
pub struct TaskQuery {
    /// Only this partition's tasks when given.
    pub partition_key: Option<String>,
    pub status: Option<TaskState>,
    pub order: TaskOrder,
    /// Unix milliseconds: only tasks updated after it.
    pub updated_after: i64,
    pub page_size: i64,
    /// The previous page's `next_page_token`; none for the first page.
    pub page_token: Option<String>,
}

/// One page of a task listing.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TaskPage {
    pub tasks: Vec<TaskRow>,
    /// Empty on the last page.
    pub next_page_token: String,
    pub page_size: i64,
    /// Every page's tasks, in all.
    pub total_size: i64,
}

/// One journal entry a commit appends, stamped by the caller.
#[derive(Debug, Clone, Default)]
pub struct EventWrite {
    pub occurred_at_ms: i64,
    pub r#type: String,
    pub payload: Value,
}

impl EventWrite {
    pub fn new(occurred_at_ms: i64, event: JournalEvent) -> Self {
        let (r#type, payload) = event.into_row();
        Self { occurred_at_ms, r#type, payload }
    }
}

/// The partition ownership a lease grants: who holds it, under which token, at which version. Every
/// managed write is fenced on `(version, token)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fence {
    pub partition_key: String,
    pub holder: crate::Holder,
    pub token: String,
    pub version: i64,
}

/// Every write of a run, as one batch.
#[derive(Debug, Default)]
pub struct Commit {
    pub(crate) session_items: Vec<crate::session_snapshot::SessionItemWrite>,
    pub run_id: String,
    pub items: Vec<crate::thread::run::PlacedItem>,
    pub delete_items: Vec<String>,
    pub events: Vec<EventWrite>,
    pub tasks: Vec<TaskWrite>,
    /// `None` keeps the stored snapshot.
    pub state: Option<Value>,
    /// The unchanged routing snapshot still counts toward the aggregate state budget.
    pub loaded_state: Option<Value>,
    /// The partition's loaded scopes; staged replacements are substituted before size accounting.
    pub context_scopes: Vec<ContextScope>,
    pub scope_writes: Vec<ContextScopeWrite>,
    /// Application statements a managed turn staged: applied first, and only while the fence
    /// holds.
    pub app_writes: Vec<AppStatement>,
    pub drained_id: Option<i64>,
    pub run_ended: EventWrite,
    /// A task row to read back after the writes, in the same batch: the answer's record.
    pub read_task: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Committed {
    /// The version after the bump; the current one for an unfenced write.
    pub version: i64,
    /// `read_task`'s row after the commit.
    pub task: Option<TaskRow>,
}

/// A batch under construction; `add` answers the index of the statement's result.
#[derive(Default)]
struct Batch(Vec<Statement>);

impl Batch {
    fn add<S: Bind>(&mut self, s: S) -> usize {
        self.0.push(s.bind());
        self.0.len() - 1
    }
}

/// The DDL and the `schema_version` row of a database no SDK wrote yet.
pub fn bootstrap() -> Vec<Statement> {
    let mut out: Vec<Statement> =
        crate::sql::schema_statements(THREAD_SCHEMA).map(Statement::ddl).collect();
    out.push(InsertSchemaVersion { version: THREAD_SCHEMA_VERSION }.bind());
    out.extend(framework_schema());
    out
}

/// [`FRAMEWORK_SCHEMA`]'s statements.
pub(crate) fn framework_schema() -> impl Iterator<Item = Statement> {
    crate::sql::schema_statements(FRAMEWORK_SCHEMA).map(Statement::ddl)
}

/// The schema version the database holds, `None` before any SDK wrote it; the catalog is probed
/// first, so a missing table is never provoked. A version this client does not write is
/// refused, behind or ahead.
pub(crate) async fn schema_version(
    conn: &dyn ThreadDbConnection,
) -> Result<Option<i64>, StorageError> {
    let catalog = conn.query(SelectSchemaExists {}.bind()).await?;
    match catalog.as_slice() {
        [row] if row.as_slice() == [SqlValue::Int(0)] => return Ok(None),
        [row] if row.as_slice() == [SqlValue::Int(1)] => {}
        _ => {
            return Err(StorageError::Invalid(
                "schema catalog probe did not return one boolean".into(),
            ));
        }
    }
    let rows = conn.query(SelectSchemaVersion {}.bind()).await?;
    match first_cell(&rows).and_then(SqlValue::as_i64) {
        Some(v) if v == THREAD_SCHEMA_VERSION => Ok(Some(v)),
        Some(v) => Err(StorageError::Invalid(format!(
            "database schema is version {v}, this client writes {THREAD_SCHEMA_VERSION}"
        ))),
        None => Err(StorageError::Invalid("schema_version has no valid version".into())),
    }
}

/// What an acquire writes and loads besides the lease.
pub struct Acquire<'a> {
    pub partition_key: &'a str,
    pub holder: &'a str,
    /// The fresh lease token this attempt writes.
    pub token: &'a str,
    pub lease_ms: i64,
    /// How long a waiting `submitted` row keeps its place in the arrival order.
    pub wait_ms: i64,
    pub run_id: &'a str,
    /// The run's task: a `submitted` row of it orders the acquire behind older waiters; empty
    /// for a run with no row (a voice turn).
    pub task_id: &'a str,
    pub run_started: EventWrite,
    /// What the batch does with `task_id`'s row under the lease.
    pub pickup: TaskPickup,
    /// Load the partition's newest task rows, this many.
    pub tasks_limit: i64,
}

/// What an acquire loaded, under the lease it took.
#[derive(Debug)]
pub struct Acquired {
    /// The partition's version under the lease taken.
    pub version: i64,
    /// This `run_id` already committed; the caller releases without running.
    pub already_committed: bool,
    pub partition_key: PartitionRow,
    /// The whole history, in the same snapshot as the lease, the state and the tasks.
    pub items: Vec<ItemRow>,
    /// The newest task rows, newest first.
    pub tasks: Vec<TaskRow>,
    pub context_scopes: Vec<ContextScope>,
    /// Whether `pickup` moved the row to `working`; `false` when it is terminal or missing.
    pub picked_up: bool,
}

/// The lease a partition had when an acquire tried it, on the database's clock (Unix milliseconds).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LeaseBefore {
    pub holder: Option<String>,
    pub token: Option<String>,
    pub until: i64,
    pub now: i64,
}

impl LeaseBefore {
    /// Another holder's lease that lapsed without a release.
    pub(crate) fn lapsed(&self, holder: &str) -> bool {
        self.token.is_some() && self.holder.as_deref() != Some(holder) && self.until < self.now
    }

    /// Another holder's live lease, not renewed for longer than `stale` (`ttl` the lease length).
    pub(crate) fn ownerless(&self, holder: &str, ttl: i64, stale: std::time::Duration) -> bool {
        let renewed_ago = (self.now - (self.until - ttl)) as f64;
        self.token.is_some()
            && self.holder.as_deref() != Some(holder)
            && self.until >= self.now
            && renewed_ago > stale.as_secs_f64() * 1000.0
    }
}

/// Takes the lease and loads the partition, one atomic batch, `schema` prepended for a fresh
/// database; `None` while another holder has the partition. A retried `run_id` loads as
/// `already_committed` and writes nothing.
pub(crate) async fn acquire(
    conn: &dyn ThreadDbConnection,
    req: &Acquire<'_>,
    schema: Vec<Statement>,
) -> Result<(Option<Acquired>, LeaseBefore), StorageError> {
    let (partition_key, token) = (req.partition_key, req.token);
    let mut b = Batch(schema);
    b.0.extend(framework_schema());
    b.add(PruneAppliedWrites {});
    b.add(InsertPartition { partition_key });
    let before = b.add(SelectLeaseBefore { partition_key });
    let take = b.add(TakeLease {
        partition_key,
        holder: req.holder,
        token,
        lease_ms: req.lease_ms,
        task_id: req.task_id,
        wait_ms: req.wait_ms,
    });
    b.add(InsertRunStarted {
        partition_key,
        token,
        occurred_at_ms: req.run_started.occurred_at_ms,
        run_id: req.run_id,
        payload: SqlValue::json(&req.run_started.payload),
    });
    let committed = b.add(SelectCommittedRun { partition_key, run_id: req.run_id });
    let pickup = (req.pickup == TaskPickup::Claim)
        .then(|| b.add(PickupTaskHeld { partition_key, token, task_id: req.task_id }));
    let items = b.add(SelectItems { partition_key });
    let partition_row = b.add(SelectPartition { partition_key });
    let tasks = b.add(SelectTasks { partition_key, limit: req.tasks_limit });
    b.0.push(crate::thread::schema::SelectScopes { partition_key }.bind());
    let context_scopes = b.0.len() - 1;
    let out = conn.batch(b.0).await?;
    let before = match out.at(before)?.rows().first() {
        Some(row) => LeaseBefore {
            holder: row[0].as_str().map(str::to_owned),
            token: row[1].as_str().map(str::to_owned),
            until: row[2].as_i64().unwrap_or(0),
            now: row[3].as_i64().unwrap_or(0),
        },
        None => LeaseBefore::default(),
    };

    let Some(version) = out.at(take)?.first_int() else {
        return Ok((None, before)); // the reads are discarded
    };
    let partition_row = out
        .at(partition_row)?
        .rows()
        .first()
        .ok_or_else(|| StorageError::Invalid("acquire: no partition_key row".into()))?;
    let picked_up = match pickup {
        Some(i) => out.at(i)?.rows_affected() > 0,
        None => false,
    };
    let acquired = Acquired {
        version,
        already_committed: !out.at(committed)?.rows().is_empty(),
        partition_key: PartitionRow::from_row(partition_row)?,
        items: rows(&out, items, ItemRow::from_row)?,
        tasks: rows(&out, tasks, TaskRow::from_row)?,
        context_scopes: crate::context::scopes_from_rows(out.at(context_scopes)?.rows())?,
        picked_up,
    };
    Ok((Some(acquired), before))
}

fn rows<T>(
    out: &BatchResult,
    i: usize,
    decode: fn(&[SqlValue]) -> Result<T, StorageError>,
) -> Result<Vec<T>, StorageError> {
    out.at(i)?.rows().iter().map(|row| decode(row)).collect()
}

/// What the inbox receive answers.
#[derive(Debug, Clone, PartialEq)]
pub enum Receive {
    /// The row went in; the lease's version when this worker took it and is the runner.
    Received(Option<i64>),
    /// The `messageId` was in the inbox already: nothing inserted; the task it belongs to.
    Duplicate(Option<String>),
}

/// The message a receive inserts, with its `submitted` task row.
#[derive(Clone, Copy)]
pub struct ReceiveInput<'a> {
    pub task_id: &'a str,
    pub message: &'a a2a::Message,
    pub data: &'a TaskData,
    pub internal: Option<&'a TaskInternal>,
}

/// The inbox receive, one atomic batch: the inbox row, the `submitted` task row and the lease
/// attempt under `token`.
pub(crate) async fn receive(
    conn: &dyn ThreadDbConnection,
    partition_key: &str,
    holder: &str,
    token: &str,
    lease_ms: i64,
    endpoint: Option<&str>,
    input: ReceiveInput<'_>,
) -> Result<Receive, StorageError> {
    let ReceiveInput { task_id, message, data, internal } = input;
    let message_id = message.message_id.as_str();
    let mut b = Batch::default();
    b.add(InsertPartition { partition_key });
    let inbox =
        b.add(InsertInbox { partition_key, task_id, message_id, message: SqlValue::json(message) });
    b.add(InsertSubmittedTaskForMessage {
        endpoint,
        partition_key,
        task_id,
        message_id,
        data: SqlValue::json(data),
        internal: internal.map(SqlValue::json).unwrap_or(SqlValue::Null),
    });
    let take =
        b.add(TakeLeaseForMessage { partition_key, holder, token, lease_ms, message_id, task_id });
    let existing = b.add(SelectInboxTask { partition_key, message_id });
    let out = conn.batch(b.0).await?;

    let crate::sql::StatementResult::Exec { rows_affected, .. } = out.at(inbox)? else {
        return Err(StorageError::Invalid("receive: the inbox insert answered rows".into()));
    };
    if *rows_affected == 0 {
        let task_id =
            first_cell(out.at(existing)?.rows()).and_then(SqlValue::as_str).map(str::to_owned);
        return Ok(Receive::Duplicate(task_id));
    }
    Ok(Receive::Received(out.at(take)?.first_int()))
}

/// A cancellation checkpoint: the task's current status.
pub(crate) async fn checkpoint(
    conn: &dyn ThreadDbConnection,
    partition_key: &str,
    task_id: &str,
) -> Result<Option<TaskState>, StorageError> {
    let rows = conn.query(SelectTaskStatus { partition_key, task_id }.bind()).await?;
    first_cell(&rows).map(TaskState::from_cell).transpose()
}

/// Takes a `submitted` or `working` row to `working`, one atomic batch. The status the row had
/// (`working` means a dead holder had it); `None` when it is terminal or missing.
pub(crate) async fn pickup(
    conn: &dyn ThreadDbConnection,
    partition_key: &str,
    task_id: &str,
) -> Result<Option<TaskState>, StorageError> {
    let mut b = Batch::default();
    let before = b.add(SelectPickupStatus { partition_key, task_id });
    let moved = b.add(PickupTask { partition_key, task_id });
    let out = conn.batch(b.0).await?;
    if out.at(moved)?.rows_affected() == 0 {
        return Ok(None);
    }
    first_cell(out.at(before)?.rows()).map(TaskState::from_cell).transpose()
}

/// `tasks/cancel`, one batch: the conditional transition, then the row as it is after:
/// `canceled`, or unchanged when it was already terminal; `None` when the partition has no such task.
pub(crate) async fn cancel(
    conn: &dyn ThreadDbConnection,
    partition_key: &str,
    task_id: &str,
    metadata: &Map<String, Value>,
) -> Result<Option<TaskRow>, StorageError> {
    let mut b = Batch::default();
    b.add(CancelTask { partition_key, task_id, metadata: SqlValue::json(metadata) });
    let row = b.add(SelectTask { partition_key, task_id });
    let out = conn.batch(b.0).await?;
    out.at(row)?.rows().first().map(|row| TaskRow::from_row(row)).transpose()
}

/// A lease and how long it lasts, for a fenced commit.
pub struct Fenced<'a> {
    pub fence: &'a Fence,
    /// Extend the lease by `lease_ms` instead of releasing it.
    pub keep: Option<i64>,
}

/// A run's writes, one batch: fenced on the lease (and renewing it when kept), else
/// append-only. A state over [`STATE_LIMIT`] is refused before anything is sent.
/// `VersionConflict` when the fenced run outlived its lease: nothing was written.
pub(crate) async fn commit(
    conn: &dyn ThreadDbConnection,
    partition_key: &str,
    c: &Commit,
    fenced: Option<Fenced<'_>>,
) -> Result<Committed, StorageError> {
    let mut scopes: std::collections::BTreeMap<_, _> =
        c.context_scopes.iter().map(|scope| (&scope.scope_id, scope)).collect();
    for write in &c.scope_writes {
        scopes.insert(&write.scope.scope_id, &write.scope);
    }
    crate::context::check_state_size(
        c.state.as_ref().or(c.loaded_state.as_ref()),
        scopes.into_values(),
    )?;
    if fenced.is_none() && !c.scope_writes.is_empty() {
        return Err(StorageError::Invalid(
            "context writes require an exclusive managed turn".into(),
        ));
    }
    let fence = fenced.as_ref().map(|fenced| fenced.fence);
    let mut b = Batch::default();
    add_app_writes(&mut b, partition_key, c, fence)?;
    match fence {
        Some(fence) => add_fenced_rows(&mut b, partition_key, fence, c, true)?,
        None => add_unfenced_rows(&mut b, partition_key, c),
    }
    let reads = add_partition_commit(&mut b, partition_key, c, fenced.as_ref());
    let out = conn.batch(b.0).await?;
    reads.committed(&out, partition_key, fence)
}

/// A fenced intermediate write. It excludes application saves and does not end the run.
pub(crate) async fn session_checkpoint(
    conn: &dyn ThreadDbConnection,
    partition_key: &str,
    fence: &Fence,
    id: &str,
    commit: &Commit,
) -> Result<(), StorageError> {
    crate::context::check_state_size(commit.state.as_ref(), commit.context_scopes.iter())?;
    let mut batch = Batch::default();
    batch.add(AssertFence { partition_key, version: fence.version, token: &fence.token });
    batch.add(RecordAppliedWrite { id });
    add_fenced_rows(&mut batch, partition_key, fence, commit, false)?;
    batch.add(CheckpointState {
        partition_key,
        version: fence.version,
        token: &fence.token,
        state: SqlValue::opt_json(commit.state.as_ref()),
    });
    match conn.batch(batch.0).await {
        Err(StorageError::Invalid(error)) => Err(refused(conn, partition_key, fence, error).await),
        result => result.map(drop),
    }
}

/// Fails a `working` row, behind the run's fence when it holds one: whether this write failed it.
/// `VersionConflict` when another holder took the partition: nothing was written.
pub(crate) async fn fail_orphan(
    conn: &dyn ThreadDbConnection,
    partition_key: &str,
    task_id: &str,
    status_message: &a2a::Message,
    fence: Option<&Fence>,
) -> Result<bool, StorageError> {
    let mut b = Batch::default();
    if let Some(fence) = fence {
        b.add(AssertFence { partition_key, version: fence.version, token: &fence.token });
    }
    let message = SqlValue::json(status_message);
    let fail = b.add(FailOrphan { partition_key, task_id, status_message: message });
    match (conn.batch(b.0).await, fence) {
        (Err(StorageError::Invalid(error)), Some(fence)) => {
            Err(refused(conn, partition_key, fence, error).await)
        }
        (out, _) => Ok(out?.at(fail)?.rows_affected() > 0),
    }
}

/// Why a fenced batch was aborted: `VersionConflict` once the partition moved past `fence`.
async fn refused(
    conn: &dyn ThreadDbConnection,
    partition_key: &str,
    fence: &Fence,
    error: String,
) -> StorageError {
    let rows = match conn.query(SelectFence { partition_key }.bind()).await {
        Ok(rows) => rows,
        Err(read) => return read,
    };
    let current = rows.first().is_some_and(|row| {
        row[0].as_i64() == Some(fence.version) && row[1].as_str() == Some(fence.token.as_str())
    });
    if current {
        StorageError::Invalid(error)
    } else {
        StorageError::VersionConflict {
            partition_key: partition_key.to_owned(),
            expected: fence.version,
        }
    }
}

/// The application's own statements, first, behind a fence check when the run holds one.
fn add_app_writes(
    b: &mut Batch,
    partition_key: &str,
    c: &Commit,
    fence: Option<&Fence>,
) -> Result<(), StorageError> {
    if c.app_writes.is_empty() {
        return Ok(());
    }
    if let Some(fence) = fence {
        // arbitrary SQL cannot be made conditional on the fence: abort the batch instead
        b.add(AssertFence { partition_key, version: fence.version, token: fence.token.as_str() });
    }
    for write in &c.app_writes {
        b.0.push(crate::context::transaction::statement(write)?);
    }
    Ok(())
}

/// Context writes, items, deletions, events (`run_ended` last) and tasks, each on the fence.
fn add_fenced_rows(
    b: &mut Batch,
    partition_key: &str,
    fence: &Fence,
    c: &Commit,
    terminal: bool,
) -> Result<(), StorageError> {
    let (version, token) = (fence.version, fence.token.as_str());
    for item in &c.session_items {
        b.add(InsertSessionItem {
            partition_key,
            version,
            token,
            key: &item.key,
            run_id: &c.run_id,
            occurred_at_ms: c.run_ended.occurred_at_ms,
            value: SqlValue::json(&item.value),
        });
    }
    for write in &c.scope_writes {
        b.0.push(crate::context::scope_write(partition_key, write, Some(fence))?);
    }
    for item in &c.items {
        b.add(InsertItem {
            partition_key,
            version,
            token,
            id: &item.row.id,
            seq: item.seq,
            message_id: item.row.message_id.as_deref(),
            payload: SqlValue::json(&item.row.payload),
        });
    }
    for id in &c.delete_items {
        b.add(DeleteItem { partition_key, version, token, id });
    }
    for e in c.events.iter().chain(terminal.then_some(&c.run_ended)) {
        b.add(InsertEvent {
            partition_key,
            version,
            token,
            occurred_at_ms: e.occurred_at_ms,
            run_id: &c.run_id,
            event_type: &e.r#type,
            payload: SqlValue::json(&e.payload),
        });
    }
    for t in &c.tasks {
        b.add(UpsertTask {
            partition_key,
            version,
            token,
            task_id: &t.task_id,
            name: t.name.as_deref(),
            message_id: t.message_id.as_deref(),
            status: t.status.as_str(),
            data: SqlValue::json(&t.data),
            internal: SqlValue::opt_json(t.internal.as_ref()),
        });
    }
    if terminal {
        b.add(PruneInbox { partition_key, version, token, drained_id: c.drained_id });
    }
    Ok(())
}

/// The append-only rows of a run without a lease, after creating the partition row. Each is guarded on
/// the run's `run_ended`, written last: a commit re-sent after a lost acknowledgment, or applied
/// twice, writes nothing the second time.
fn add_unfenced_rows(b: &mut Batch, partition_key: &str, c: &Commit) {
    // no lease was taken, so nothing created the partition row yet
    b.add(InsertPartition { partition_key });
    let run_id = c.run_id.as_str();
    for item in &c.items {
        b.add(InsertItemUnfenced {
            partition_key,
            run_id,
            id: &item.row.id,
            seq: item.seq,
            message_id: item.row.message_id.as_deref(),
            payload: SqlValue::json(&item.row.payload),
        });
    }
    for id in &c.delete_items {
        b.add(DeleteItemUnfenced { partition_key, run_id, id });
    }
    for t in &c.tasks {
        b.add(UpsertTaskUnfenced {
            partition_key,
            run_id,
            task_id: &t.task_id,
            name: t.name.as_deref(),
            message_id: t.message_id.as_deref(),
            status: t.status.as_str(),
            data: SqlValue::json(&t.data),
            internal: SqlValue::opt_json(t.internal.as_ref()),
        });
    }
    for e in c.events.iter().chain([&c.run_ended]) {
        b.add(InsertEventUnfenced {
            partition_key,
            occurred_at_ms: e.occurred_at_ms,
            run_id,
            event_type: &e.r#type,
            payload: SqlValue::json(&e.payload),
        });
    }
}

/// The partition row's update (fenced: commit, then extend or release the lease) or read, then
/// the answer task's read.
fn add_partition_commit(
    b: &mut Batch,
    partition_key: &str,
    c: &Commit,
    fenced: Option<&Fenced<'_>>,
) -> CommitReads {
    let state = || SqlValue::opt_json(c.state.as_ref());
    let partition_row = match fenced {
        Some(Fenced { fence, keep: Some(lease_ms) }) => b.add(CommitAndExtend {
            partition_key,
            version: fence.version,
            token: fence.token.as_str(),
            state: state(),
            drained_id: c.drained_id,
            lease_ms: *lease_ms,
        }),
        Some(Fenced { fence, keep: None }) => b.add(CommitAndRelease {
            partition_key,
            version: fence.version,
            token: fence.token.as_str(),
            state: state(),
            drained_id: c.drained_id,
        }),
        None => b.add(SelectPartition { partition_key }),
    };
    let task = c.read_task.as_ref().map(|id| b.add(SelectTask { partition_key, task_id: id }));
    CommitReads { partition_row, task }
}

/// Where a commit's batch answers with the partition's new version and the answer task.
struct CommitReads {
    partition_row: usize,
    task: Option<usize>,
}

impl CommitReads {
    fn committed(
        self,
        out: &BatchResult,
        partition_key: &str,
        fence: Option<&Fence>,
    ) -> Result<Committed, StorageError> {
        let version = match fence {
            Some(_) => out.at(self.partition_row)?.first_int(),
            None => {
                let row = out.at(self.partition_row)?.rows().first();
                row.map(|row| PartitionRow::from_row(row)).transpose()?.map(|l| l.version)
            }
        };
        let task = match self.task {
            Some(i) => out.at(i)?.rows().first().map(|row| TaskRow::from_row(row)).transpose()?,
            None => None,
        };
        match (fence, version) {
            (_, Some(version)) => Ok(Committed { version, task }),
            (Some(fence), None) => Err(StorageError::VersionConflict {
                partition_key: partition_key.to_owned(),
                expected: fence.version,
            }),
            (None, None) => Err(StorageError::Invalid("commit: no partition_key row".into())),
        }
    }
}

/// What a commit whose acknowledgment was lost turned out to be.
#[derive(Debug, Clone, PartialEq)]
pub enum Resolution {
    /// The run's `run_ended` is there: it committed, making `version`, with `task` read back.
    Committed(Box<Committed>),
    /// Not committed, and the fence still holds: sending the same commit again is safe.
    NotApplied,
    /// Not committed, and the partition moved on without it: its staged writes are absent.
    Rejected,
}

/// Looks up the authoritative record of `run_id` after a lost acknowledgment, one batch: its
/// `run_ended`, the partition's fence, and the answer task.
pub(crate) async fn resolve_commit(
    conn: &dyn ThreadDbConnection,
    partition_key: &str,
    run_id: &str,
    fence: Option<&Fence>,
    read_task: Option<&str>,
) -> Result<Resolution, StorageError> {
    let mut b = Batch::default();
    let committed = b.add(SelectCommittedRun { partition_key, run_id });
    let partition_fence = b.add(SelectFence { partition_key });
    let task = read_task.map(|task_id| b.add(SelectTask { partition_key, task_id }));
    let out = conn.read_batch(b.0).await?;
    let committed = !out.at(committed)?.rows().is_empty();
    let task = match task {
        Some(i) if committed => {
            out.at(i)?.rows().first().map(|row| TaskRow::from_row(row)).transpose()?
        }
        _ => None,
    };
    resolution(fence, committed, out.at(partition_fence)?.rows().first(), task)
}

/// The resolution of a run whose `run_ended` is there (`committed`) or not, given the partition's
/// fence row as it stands now.
fn resolution(
    fence: Option<&Fence>,
    committed: bool,
    partition_key: Option<&Row>,
    task: Option<TaskRow>,
) -> Result<Resolution, StorageError> {
    let (version, token) = match partition_key {
        Some(row) => {
            let cells = Cells::new(row, &["version", "lease_token", "lease_expires_at_ms"])?;
            (cells.get::<i64>(0)?, cells.get::<Option<String>>(1)?)
        }
        None => (0, None),
    };
    if committed {
        // the version this run's commit made, not the partition's now: others may have committed
        // since
        let version = fence.map_or(version, |f| f.version + 1);
        return Ok(Resolution::Committed(Box::new(Committed { version, task })));
    }
    Ok(match fence {
        // an append-only batch that did not land can be sent again
        None => Resolution::NotApplied,
        Some(f) if f.version == version && token.as_deref() == Some(f.token.as_str()) => {
            Resolution::NotApplied
        }
        Some(_) => Resolution::Rejected,
    })
}

/// One page of the thread's tasks in `q.order`. A page token is opaque, bound to the filters
/// and order it was made under: another listing's token is refused.
pub(crate) async fn list_tasks(
    conn: &dyn ThreadDbConnection,
    q: &TaskQuery,
) -> Result<TaskPage, StorageError> {
    let order = match q.order {
        TaskOrder::Updated => "u",
        TaskOrder::Inserted => "i",
    };
    let status = q.status.map_or("*", TaskState::as_str);
    let filters = ("tasks", order, status, q.updated_after, q.partition_key.as_deref());
    let (partition_key, status, updated_after) =
        (q.partition_key.as_deref(), q.status.map(TaskState::as_str), q.updated_after);
    let page_size = q.page_size.clamp(1, MAX_TASK_PAGE);
    let mut b = Batch::default();
    let page = match q.order {
        TaskOrder::Updated => {
            let (before_at, before_id) =
                Cursor::position(q.page_token.as_deref(), filters, (i64::MAX, String::new()))?;
            b.add(SelectThreadTasksPage {
                partition_key,
                status,
                updated_after,
                before_at,
                before_id: &before_id,
                limit: page_size + 1,
            })
        }
        TaskOrder::Inserted => {
            let after = Cursor::position(q.page_token.as_deref(), filters, 0_i64)?;
            b.add(SelectThreadTasksInserted {
                partition_key,
                status,
                updated_after,
                after,
                limit: page_size + 1,
            })
        }
    };
    let count = b.add(CountThreadTasks { partition_key, status, updated_after });
    let out = conn.read_batch(b.0).await?;

    let (mut tasks, mut positions) = (Vec::new(), Vec::new());
    for row in out.at(page)?.rows() {
        match q.order {
            TaskOrder::Updated => tasks.push(TaskRow::from_row(row)?),
            TaskOrder::Inserted => {
                let (cells, task) = Cells::followed_by::<TaskRow>(row, &["rowid"])?;
                positions.push(cells.get::<i64>(0)?);
                tasks.push(task);
            }
        }
    }
    let more = tasks.len() as i64 > page_size;
    tasks.truncate(page_size as usize);
    let next_page_token = match (tasks.last(), q.order) {
        (Some(last), TaskOrder::Updated) if more => {
            Cursor::encode(filters, (last.updated_at_ms, &last.task_id))
        }
        (Some(_), TaskOrder::Inserted) if more => {
            Cursor::encode(filters, positions[tasks.len() - 1])
        }
        _ => String::new(),
    };
    let total_size = out.at(count)?.first_int().unwrap_or(0);
    Ok(TaskPage { tasks, next_page_token, page_size, total_size })
}

/// One page of the thread's items in insertion order, and the cursor of the next page when
/// there is one.
#[derive(Debug, Clone, PartialEq)]
pub struct ItemPage {
    pub items: Vec<PagedItem>,
    pub next: Option<String>,
}

/// An item of a page: its position in the thread's history and its partition.
#[derive(Debug, Clone, PartialEq)]
pub struct PagedItem {
    pub seq: i64,
    pub partition_key: String,
    pub item: ItemRow,
}

/// The largest item page.
const MAX_ITEM_PAGE: i64 = 500;

/// One page of the thread's items after `cursor`, of `partition_key` when given. A cursor, opaque to
/// callers, is bound to the partition filter it was made under: another filter's is refused.
pub(crate) async fn list_items(
    conn: &dyn ThreadDbConnection,
    partition_key: Option<&str>,
    cursor: Option<&str>,
    limit: i64,
) -> Result<ItemPage, StorageError> {
    let scope = ("items", partition_key);
    let after = Cursor::position(cursor, scope, 0_i64)?;
    let limit = limit.clamp(1, MAX_ITEM_PAGE);
    let rows =
        conn.query(SelectItemsAfter { partition_key, after, limit: limit + 1 }.bind()).await?;
    let mut items = Vec::new();
    let mut last = 0;
    for row in &rows {
        let (cells, item) = Cells::followed_by::<ItemRow>(row, &["rowid", "partition_key", "seq"])?;
        let pos: i64 = cells.get(0)?;
        if items.len() as i64 == limit {
            return Ok(ItemPage { items, next: Some(Cursor::encode(scope, last)) });
        }
        items.push(PagedItem { seq: cells.get(2)?, partition_key: cells.get(1)?, item });
        last = pos;
    }
    Ok(ItemPage { items, next: None })
}

/// A turn's `submitted` row, before the lease is tried; changes nothing when its task or message
/// id already had one.
pub(crate) fn submitted_task<'a>(
    partition_key: &'a str,
    task: &'a TaskWrite,
    endpoint: Option<&'a str>,
) -> InsertSubmittedTask<'a> {
    InsertSubmittedTask {
        endpoint,
        partition_key,
        task_id: &task.task_id,
        name: task.name.as_deref(),
        message_id: task.message_id.as_deref(),
        data: SqlValue::json(&task.data),
        internal: SqlValue::opt_json(task.internal.as_ref()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fence() -> Fence {
        Fence {
            partition_key: "front-desk".into(),
            holder: crate::Holder::new("w1"),
            token: "lease_a".into(),
            version: 3,
        }
    }

    fn partition(version: i64, token: Option<&str>) -> Row {
        vec![SqlValue::Int(version), token.map_or(SqlValue::Null, Into::into), SqlValue::Int(0)]
    }

    fn resolve(fence: Option<&Fence>, committed: bool, partition_key: Row) -> Resolution {
        resolution(fence, committed, Some(&partition_key), None).unwrap()
    }

    // A lost acknowledgment is decided by the run's own record, never guessed.
    #[test]
    fn a_lost_commit_resolves_by_its_run_ended_and_the_fence() {
        let f = fence();
        let committed = Resolution::Committed(Box::new(Committed { version: 4, task: None }));
        assert_eq!(resolve(Some(&f), true, partition(4, None)), committed);
        // The partition moved on after the lost commit; the run still reports its own commit's version.
        assert_eq!(resolve(Some(&f), true, partition(9, Some("lease_c"))), committed);
        assert_eq!(resolve(Some(&f), false, partition(3, Some("lease_a"))), Resolution::NotApplied);
        assert_eq!(resolve(Some(&f), false, partition(3, Some("lease_b"))), Resolution::Rejected);
        assert_eq!(resolve(Some(&f), false, partition(4, None)), Resolution::Rejected);
        assert_eq!(resolve(None, false, partition(0, None)), Resolution::NotApplied);
    }

    /// Answers every batch with no results.
    struct Short;

    #[async_trait::async_trait]
    impl ThreadDbConnection for Short {
        async fn query(&self, _: Statement) -> Result<Vec<Row>, StorageError> {
            Ok(Vec::new())
        }
        async fn batch(&self, _: Vec<Statement>) -> Result<BatchResult, StorageError> {
            Ok(BatchResult { results: Vec::new() })
        }
        async fn close(&self) {}
    }

    /// An answer missing a statement's result is malformed, never an empty success: a lost
    /// commit is not resolved as not applied, nor a commit as made.
    #[tokio::test]
    async fn a_batch_answer_missing_a_statement_is_invalid() {
        let f = fence();
        let resolved = resolve_commit(&Short, "front-desk", "r1", Some(&f), None).await;
        assert!(matches!(resolved, Err(StorageError::Invalid(_))), "{resolved:?}");
        let fenced = Some(Fenced { fence: &f, keep: None });
        let committed = commit(&Short, "front-desk", &Commit::default(), fenced).await;
        assert!(matches!(committed, Err(StorageError::Invalid(_))), "{committed:?}");
    }
}
