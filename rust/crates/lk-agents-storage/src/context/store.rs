use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use lk_agents_abi::storage::context::{
    AppStatement, ContextActivation as HostContextActivation, ContextField, ContextScope,
    ContextScopeWrite, ContextValues,
};
use parking_lot::Mutex;
use serde_json::Value;

use super::ContextActivation as Activation;
use super::transaction::Transaction;
use crate::backends::with_thread;
use crate::sql::{Bind as _, Row, Statement};
use crate::telemetry::Cx;
use crate::thread::run::RunOutcome;
use crate::thread::schema::{RecordAppliedWrite, SelectAppliedWrite};
use crate::{CommitOptions, Holder, RunOptions, Storage, StorageError, Thread, shortuuid};
use lk_agents_abi::storage::thread::AbandonReason;

#[path = "store_control.rs"]
mod control;
#[path = "store_session.rs"]
mod session;

type SessionSink = Arc<dyn lk_agents_abi::a2a::turn::HandlerPort>;

/// Detaches only this execution's sink, including when startup is canceled.
pub struct SessionSinkGuard {
    slot: Arc<Mutex<Option<SessionSink>>>,
    sink: SessionSink,
}

impl Drop for SessionSinkGuard {
    fn drop(&mut self) {
        let removed = {
            let mut slot = self.slot.lock();
            if slot.as_ref().is_some_and(|sink| Arc::ptr_eq(sink, &self.sink)) {
                slot.take()
            } else {
                None
            }
        };
        drop(removed);
    }
}

#[derive(Clone)]
pub struct ContextStore {
    pub(crate) session_view: Arc<Mutex<Option<crate::session_state::SessionState>>>,
    owned_session: Arc<tokio::sync::Mutex<Option<session::OwnedSession>>>,
    control_attempts: Arc<
        Mutex<
            std::collections::BTreeMap<
                lk_agents_abi::session::control::RemoteControlRef,
                std::sync::Weak<dyn lk_agents_abi::session::control::RemoteCancellation>,
            >,
        >,
    >,
    session_sink: Arc<Mutex<Option<SessionSink>>>,
    /// Serializes caller flushes; the owning transport serializes its actual database writes.
    session_flush: Arc<tokio::sync::Mutex<()>>,
    /// A transport receipt advances this before releasing its write owner. An older caller
    /// returning from that transport must not acknowledge over a later checkpoint or reload.
    session_receipts: Arc<AtomicU64>,
    activation: Arc<Mutex<Activation>>,
    control_closed: Arc<lk_agents_net::signal::Producer<bool>>,
    control_process: lk_agents_net::env::ProcessStamp,
    database: Option<Database>,
    operation: Arc<tokio::sync::Mutex<()>>,
    managed: Arc<AtomicBool>,
    /// Bumped as each managed turn begins and ends: a transaction joins only the turn it began
    /// in.
    turn: Arc<AtomicU64>,
    /// What managed transactions staged for the turn's commit.
    statements: Arc<Mutex<Vec<AppStatement>>>,
    /// A direct save whose outcome stayed unknown at its deadline: the next save reloads the
    /// committed scopes first.
    lost_save: Arc<AtomicBool>,
}

/// The partition's thread database: direct saves outside a managed turn, and application SQL.
#[derive(Clone)]
pub(crate) struct Database {
    storage: Arc<dyn Storage>,
    thread_id: String,
    partition_key: String,
    /// The store's direct saves, one owner of the partition.
    holder: Holder,
    /// The operation the store serves: its writes' health metrics record under it.
    cx: Cx,
}

impl Database {
    fn new(storage: Arc<dyn Storage>, thread_id: String, partition_key: String, cx: Cx) -> Self {
        Self { storage, thread_id, partition_key, holder: Holder::new("context"), cx }
    }

    async fn open(&self) -> Result<Thread, StorageError> {
        Ok(self.storage.open(&self.thread_id).await?.with_telemetry(self.cx.clone()))
    }

    /// `f` over the thread opened for it, its schema applied, then closed.
    async fn with_thread<T>(
        &self,
        f: impl AsyncFnOnce(&Thread) -> Result<T, StorageError>,
    ) -> Result<T, StorageError> {
        let thread = self.open().await?;
        let result = async {
            thread.ensure_schema().await?;
            f(&thread).await
        }
        .await;
        thread.close().await;
        result
    }

    /// One read over committed records.
    pub(crate) async fn query(&self, read: Statement) -> Result<Vec<Row>, StorageError> {
        self.with_thread(async |thread| thread.conn().query(read).await).await
    }

    /// An application transaction's statements in one atomic batch, applied once: the batch
    /// records its request id first, so a resend after a lost acknowledgment that finds the
    /// record reports the commit instead of applying it again.
    pub(crate) async fn batch(&self, statements: Vec<Statement>) -> Result<(), StorageError> {
        let id = shortuuid("write_");
        let (id, statements) = (id.as_str(), &statements);
        self.with_thread(async |thread| {
            let conn = &**thread.conn();
            let write = || async move {
                let mut batch = vec![RecordAppliedWrite { id }.bind()];
                batch.extend(statements.iter().cloned());
                conn.batch(batch).await.map(drop)
            };
            let applied = || async move {
                let rows = conn.query(SelectAppliedWrite { id }.bind()).await?;
                Ok((!rows.is_empty()).then_some(()))
            };
            thread.resend(crate::telemetry::StorageWrite::Context).probed(write, applied).await
        })
        .await
    }

    async fn snapshot(&self) -> Result<(Vec<ContextScope>, Option<Value>), StorageError> {
        with_thread(&*self.storage, &self.thread_id, async |thread| {
            let scopes = thread.context_scopes(&self.partition_key).await?;
            let routing = thread
                .partition(&self.partition_key)
                .info()
                .await?
                .and_then(|partition_key| partition_key.state);
            let (routing, _) =
                crate::session_snapshot::hydrate(&**thread.conn(), &self.partition_key, routing)
                    .await?;
            Ok((scopes, routing))
        })
        .await
    }

    /// A direct save, one fenced run. One whose outcome stayed unknown at its deadline is
    /// `Uncertain`; its dropped run's lease is released by token, which fences it out if it
    /// never applied.
    async fn commit(
        &self,
        writes: Vec<ContextScopeWrite>,
        session: Option<Value>,
    ) -> Result<(), StorageError> {
        let thread = self.open().await?;
        let out = match self.stage(&thread, writes).await {
            Ok(mut run) => {
                if let Some(session) = session {
                    run.set_state(session);
                }
                run.commit(CommitOptions::default()).await.map(drop)
            }
            Err(error) => Err(error),
        };
        thread.close().await;
        out
    }

    /// The direct save's run, its writes staged once the lease confirmed their revisions.
    async fn stage(
        &self,
        thread: &Thread,
        writes: Vec<ContextScopeWrite>,
    ) -> Result<crate::Run, StorageError> {
        let mut options = RunOptions::new(shortuuid("context_"), "");
        options.channel = Some("context".into());
        options.kind = crate::thread::run::PartitionKind::Context;
        let mut run = thread.partition(&self.partition_key).open(options, &self.holder).await?;
        // The lease serializes direct and conversational saves for this scope's partition.
        // Check before any writes so a stale direct save has a typed refusal.
        for write in &writes {
            let revision = run
                .context_scopes()
                .iter()
                .find(|scope| scope.scope_id == write.scope.scope_id)
                .map_or(0, |scope| scope.revision);
            if revision != write.expected_revision {
                run.abandon(RunOutcome::Failed, AbandonReason::ContextVersionConflict.as_str())
                    .await?;
                return Err(StorageError::VersionConflict {
                    partition_key: self.partition_key.clone(),
                    expected: write.expected_revision,
                });
            }
        }
        run.stage_scopes(writes);
        Ok(run)
    }
}

impl ContextStore {
    pub(crate) fn ensure_control_process(&self) -> Result<(), StorageError> {
        self.control_process.check().map_err(|_| StorageError::Invalid(
            "an inherited context store cannot control tasks; create and bind a current-process store".into(),
        ))
    }

    pub(crate) fn same_activation(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.activation, &other.activation)
    }

    pub(crate) fn committed_session(&self) -> Option<Value> {
        self.activation.lock().committed_session()
    }

    pub(crate) fn session_commands(
        &self,
    ) -> Result<Option<Arc<dyn lk_agents_abi::session::SessionCommands>>, StorageError> {
        self.activation.lock().ensure_open()?;
        let sink = self.session_sink.lock().clone();
        sink.map(|sink| sink.session_commands()).transpose().map(Option::flatten)
    }

    pub(crate) fn session_checkpoint_port(
        &self,
    ) -> Result<Option<Arc<dyn lk_agents_abi::text_session::SessionCheckpointPort>>, StorageError>
    {
        self.ensure_control_process()?;
        self.activation.lock().ensure_open()?;
        let sink = self.session_sink.lock().clone();
        sink.map(|sink| sink.session_checkpoint_port()).transpose().map(Option::flatten)
    }

    pub(crate) fn acknowledge_session_checkpoint(&self, state: Value) -> Result<(), StorageError> {
        self.ensure_control_process()?;
        let checked = crate::session_state::SessionState::from_value(state.clone())?;
        let view = self.session_view.lock().clone();
        let mut activation = self.activation.lock();
        if activation.closed() {
            return Ok(());
        }
        activation.stage_session(state.clone())?;
        activation.acknowledge_session(Some(state));
        self.session_receipts.fetch_add(1, Ordering::AcqRel);
        drop(activation);
        if let Some(view) = view {
            view.assign(&checked);
        }
        Ok(())
    }

    pub(crate) fn session_inbox_policy(&self) -> lk_agents_abi::a2a::options::Policy {
        self.session_sink
            .lock()
            .as_ref()
            .map_or(lk_agents_abi::a2a::options::Policy::Queue, |sink| sink.inbox_policy())
    }

    pub(crate) fn live_origin(&self) -> Option<lk_agents_abi::text_session::LiveTurnOrigin> {
        self.session_sink.lock().as_ref().and_then(|sink| sink.live_origin())
    }

    pub(crate) fn retain_session(
        &self,
        task: lk_agents_abi::OwnedTask,
    ) -> Result<(), StorageError> {
        self.activation.lock().ensure_open()?;
        let sink =
            self.session_sink.lock().clone().ok_or_else(|| {
                StorageError::Invalid("the managed execution sink has ended".into())
            })?;
        sink.retain_session(task)
    }

    pub(crate) fn attach_session_commands(
        &self,
        commands: std::sync::Weak<dyn lk_agents_abi::session::SessionCommands>,
    ) -> Result<(), StorageError> {
        self.activation.lock().ensure_open()?;
        let sink = self.session_sink.lock().clone();
        if let Some(sink) = sink {
            sink.attach_session(commands)?;
        }
        Ok(())
    }

    pub(crate) async fn live_turn(
        &self,
        report: lk_agents_abi::text_session::LiveTurnReport,
    ) -> Result<lk_agents_abi::text_session::LiveTurnCommit, StorageError> {
        self.activation.lock().ensure_open()?;
        let sink = self
            .session_sink
            .lock()
            .clone()
            .ok_or_else(|| StorageError::Invalid("the live execution sink has ended".into()))?;
        sink.live_turn(report).await
    }

    pub(crate) async fn voice_checkpoint(
        &self,
        history: lk_agents_abi::storage::voice::VoiceHistory,
    ) -> Result<Arc<dyn lk_agents_abi::session::SessionCheckpoint>, StorageError> {
        self.activation.lock().ensure_open()?;
        let sink = self.session_sink.lock().clone();
        match sink {
            Some(sink) => sink.acquire_session_checkpoint(history).await,
            None if self.database.is_none() => {
                Ok(Arc::new(super::checkpoint::Checkpoint::memory(self.clone())))
            }
            None => {
                Err(StorageError::Invalid("voice checkpoints require their execution sink".into()))
            }
        }
    }

    /// Lend an activation to one execution owner without closing it when that owner ends.
    pub fn attach_session_sink(&self, sink: SessionSink) -> Result<SessionSinkGuard, StorageError> {
        self.activation.lock().ensure_open()?;
        let mut slot = self.session_sink.lock();
        if slot.is_some() {
            return Err(StorageError::Invalid(
                "this context already has an active execution sink".into(),
            ));
        }
        *slot = Some(Arc::clone(&sink));
        Ok(SessionSinkGuard { slot: Arc::clone(&self.session_sink), sink })
    }

    /// A binding supplies the current agent's saved model context, independently of the
    /// partition's delivered history. A plain thread association does not select this state.
    pub fn bound_history(&self) -> Result<Option<Vec<lk_agents_abi::ChatItem>>, StorageError> {
        use lk_agents_abi::storage::session::PersistedSessionState as _;
        let value = self.activation.lock().session_state();
        let Some(value) = value else { return Ok(None) };
        let view = crate::session_state::SessionState::from_value(value)?;
        let Some(agent) = view.current_agent()? else {
            return Ok(None);
        };
        Ok(Some(agent.chat_ctx))
    }

    /// Publish the snapshot actually written without rolling back state admitted during I/O.
    pub(crate) fn checkpointed_session(
        &self,
        expected: Option<Value>,
        saved: Value,
    ) -> Result<(), StorageError> {
        let view = self.session_view.lock().clone();
        let checked = view
            .as_ref()
            .map(|_| crate::session_state::SessionState::from_value(saved.clone()))
            .transpose()?;
        let mut activation = self.activation.lock();
        if activation.session_state() == expected {
            activation.stage_session(saved.clone())?;
            if let Some((view, checked)) = view.zip(checked) {
                view.assign(&checked);
            }
        }
        activation.acknowledge_session(Some(saved));
        self.session_receipts.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    pub(crate) fn matches_partition(&self, thread_id: &str, partition_key: &str) -> bool {
        self.database
            .as_ref()
            .is_some_and(|db| db.thread_id == thread_id && db.partition_key == partition_key)
    }

    fn with(activation: Activation, database: Option<Database>, managed: bool) -> Self {
        Self {
            session_view: Arc::default(),
            owned_session: Arc::default(),
            control_attempts: Arc::default(),
            session_sink: Arc::default(),
            session_flush: Arc::default(),
            session_receipts: Arc::default(),
            activation: Arc::new(Mutex::new(activation)),
            control_closed: Arc::new(lk_agents_net::signal::signal(false).0),
            control_process: lk_agents_net::env::ProcessStamp::current(),
            database,
            operation: Arc::new(tokio::sync::Mutex::new(())),
            managed: Arc::new(AtomicBool::new(managed)),
            turn: Arc::new(AtomicU64::new(0)),
            statements: Arc::default(),
            lost_save: Arc::default(),
        }
    }

    /// A managed turn's store over the scopes and routing state its run loaded: saves and
    /// joining transactions stage for that turn's commit.
    pub async fn turn(
        storage: Arc<dyn Storage>,
        thread_id: String,
        partition_key: String,
        scopes: Vec<ContextScope>,
        routing: Option<Value>,
        read_only: bool,
        cx: Cx,
    ) -> Result<Self, StorageError> {
        let activation = Activation::new(scopes, routing, read_only)?;
        Ok(Self::with(activation, Some(Database::new(storage, thread_id, partition_key, cx)), true))
    }

    /// Stages a joining transaction's writes, unless its managed turn has ended.
    pub(crate) async fn join_turn(
        &self,
        turn: u64,
        writes: Vec<AppStatement>,
    ) -> Result<(), StorageError> {
        let _operation = self.operation.lock().await;
        if !self.managed.load(Ordering::Acquire) || self.turn.load(Ordering::Acquire) != turn {
            return Err(StorageError::Invalid(
                "the managed turn this transaction joined has ended; nothing was written".into(),
            ));
        }
        self.statements.lock().extend(writes);
        Ok(())
    }

    fn clear_statements(&self) {
        self.statements.lock().clear();
    }

    /// Reloads the committed scopes over a direct save whose outcome stayed unknown, before
    /// anything stages over it: the database's committed state is the truth. A save that lands
    /// after the read is caught by the next save's revision check under its lease.
    async fn settle_lost_save(&self, database: &Database) -> Result<(), StorageError> {
        if !self.lost_save.load(Ordering::Acquire) {
            return Ok(());
        }
        let (scopes, routing) = database.snapshot().await?;
        *self.activation.lock() = Activation::new(scopes, routing, false)?;
        self.lost_save.store(false, Ordering::Release);
        Ok(())
    }

    /// Waits, bounded, for the releases its direct saves' dropped leases left.
    pub(crate) async fn wait_released(&self) -> bool {
        match &self.database {
            Some(database) => {
                database.holder.wait_released(&*database.storage.background().clock).await
            }
            None => true,
        }
    }

    pub(crate) async fn lock_managed(&self) -> tokio::sync::OwnedMutexGuard<()> {
        self.operation.clone().lock_owned().await
    }

    pub(crate) fn begin_managed(
        &self,
        scopes: Vec<ContextScope>,
        routing: Option<Value>,
        operation: &tokio::sync::OwnedMutexGuard<()>,
    ) -> Result<(), StorageError> {
        self.rebase_checkpoint(scopes, routing, operation)?;
        self.assume_managed(operation);
        Ok(())
    }

    pub(crate) fn rebase_checkpoint(
        &self,
        scopes: Vec<ContextScope>,
        routing: Option<Value>,
        _operation: &tokio::sync::OwnedMutexGuard<()>,
    ) -> Result<(), StorageError> {
        let mut activation = self.activation.lock();
        activation.rebase(scopes, routing)?;
        self.session_receipts.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    pub(crate) fn assume_managed(&self, _operation: &tokio::sync::OwnedMutexGuard<()>) {
        self.clear_statements();
        self.turn.fetch_add(1, Ordering::AcqRel);
        self.managed.store(true, Ordering::Release);
    }

    pub(crate) fn end_checkpoint(
        &self,
        saved_session: Option<Value>,
        _operation: tokio::sync::OwnedMutexGuard<()>,
    ) {
        let mut activation = self.activation.lock();
        activation.acknowledge_session(saved_session);
        self.session_receipts.fetch_add(1, Ordering::AcqRel);
    }

    pub(crate) fn end_managed(
        &self,
        committed: bool,
        saved_session: Option<Value>,
        _operation: tokio::sync::OwnedMutexGuard<()>,
    ) {
        let mut activation = self.activation.lock();
        if committed {
            activation.acknowledge();
            activation.acknowledge_session(saved_session);
        } else {
            activation.abandon();
        }
        self.session_receipts.fetch_add(1, Ordering::AcqRel);
        self.clear_statements();
        self.turn.fetch_add(1, Ordering::AcqRel);
        self.managed.store(false, Ordering::Release);
    }

    /// The partition's context, its writes' health metrics recorded under `cx`.
    pub async fn bound(
        storage: Arc<dyn Storage>,
        thread_id: String,
        partition_key: String,
        cx: Cx,
    ) -> Result<Self, StorageError> {
        let database = Database::new(storage, thread_id, partition_key, cx);
        let (scopes, routing) = database.snapshot().await?;
        Ok(Self::with(Activation::new(scopes, routing, false)?, Some(database), false))
    }
}

impl HostContextActivation for ContextStore {
    type Transaction = Transaction;
    type View = crate::session_state::SessionState;

    fn new(
        scopes: Vec<ContextScope>,
        routing_state: Option<Value>,
        read_only: bool,
    ) -> Result<Self, StorageError> {
        Ok(Self::with(Activation::new(scopes, routing_state, read_only)?, None, false))
    }

    async fn load(
        &self,
        scope_id: String,
        identity: String,
        fields: Vec<ContextField>,
    ) -> Result<ContextValues, StorageError> {
        let _operation = self.operation.lock().await;
        if let Some(database) = &self.database
            && !self.managed.load(Ordering::Acquire)
        {
            self.settle_lost_save(database).await?;
            let (scopes, routing) = database.snapshot().await?;
            self.activation.lock().rebase(scopes, routing)?;
        }
        self.activation.lock().load(&scope_id, &identity, &fields)
    }

    async fn save(
        &self,
        scope_id: String,
        identity: String,
        revision: i64,
        fields: Vec<ContextField>,
        session: Option<Value>,
    ) -> Result<ContextValues, StorageError> {
        let _operation = self.operation.lock().await;
        let direct = self.database.as_ref().filter(|_| !self.managed.load(Ordering::Acquire));
        if let Some(database) = direct {
            self.settle_lost_save(database).await?;
        }
        if let Some(state) = &session {
            crate::session_state::SessionState::from_value(state.clone())?;
            if self.session_view.lock().is_some() {
                return Err(StorageError::Invalid(
                    "cannot replace session state while it is bound".into(),
                ));
            }
        }
        let values = self.activation.lock().save(
            &scope_id,
            &identity,
            revision,
            &fields,
            session.clone(),
        )?;
        // a sibling source of the same owner may have committed the scope since this load
        let managed = self.database.as_ref().filter(|_| self.managed.load(Ordering::Acquire));
        let values = match managed {
            Some(database) => {
                let read = with_thread(&*database.storage, &database.thread_id, async |thread| {
                    thread.context_scopes(&database.partition_key).await
                })
                .await;
                match read {
                    Ok(scopes) => {
                        let stored = scopes.into_iter().find(|scope| scope.scope_id == scope_id);
                        self.activation.lock().rebase_save(&scope_id, stored)?
                    }
                    // the commit's own revision check still guards an unread scope
                    Err(_) => values,
                }
            }
            None => values,
        };
        if let Some(database) = direct {
            let writes = self.activation.lock().writes();
            match database.commit(writes, session).await {
                Ok(()) => self.activation.lock().acknowledge(),
                Err(StorageError::Uncertain(why)) => {
                    self.lost_save.store(true, Ordering::Release);
                    return Err(StorageError::Uncertain(why));
                }
                // The refused values never stand: the committed ones do, until the next load
                // reloads the partition.
                Err(error) => {
                    self.activation.lock().abandon();
                    return Err(error);
                }
            }
        } else if self.database.is_none() && session.is_some() {
            self.activation.lock().acknowledge_session(session);
        }
        Ok(values)
    }

    async fn load_session(&self) -> Result<Option<Value>, StorageError> {
        self.activation.lock().ensure_open()?;
        match &self.database {
            Some(database) => Ok(database.snapshot().await?.1),
            None => Ok(self.activation.lock().committed_session()),
        }
    }

    async fn load_session_snapshot(&self) -> Result<String, StorageError> {
        let value = self
            .load_session()
            .await?
            .unwrap_or_else(|| serde_json::json!({"version":1,"kind":"empty"}));
        serde_json::to_string(&value).map_err(|error| StorageError::Invalid(error.to_string()))
    }

    fn declare_binding(
        &self,
        context: lk_agents_abi::HostRef,
        store: lk_agents_abi::HostRef,
        view: Option<Self::View>,
    ) -> Result<lk_agents_abi::storage::session::BoundContext, StorageError> {
        self.ensure_control_process()?;
        if let Some(view) = &view {
            view.ensure_control_process()?;
        }
        self.activation.lock().ensure_open()?;
        if let Some(view) = view {
            view.bind_control(self.clone())?;
        }
        Ok(lk_agents_abi::storage::session::BoundContext { context, store })
    }

    async fn flush_bound_session(
        &self,
        history: Option<Vec<lk_agents_abi::ChatItem>>,
    ) -> Result<(), StorageError> {
        self.activation.lock().ensure_open()?;
        let view = self.session_view.lock().clone();
        let Some(view) = view else { return Ok(()) };
        let history = match history {
            Some(history) => history,
            None => view.root_history()?,
        };
        self.flush_session(history).await
    }

    fn set_session_sink(
        &self,
        sink: Arc<dyn lk_agents_abi::a2a::turn::HandlerPort>,
    ) -> Result<(), StorageError> {
        self.activation.lock().ensure_open()?;
        let previous = self.session_sink.lock().replace(sink);
        drop(previous);
        Ok(())
    }

    async fn flush_session(
        &self,
        history: Vec<lk_agents_abi::ChatItem>,
    ) -> Result<(), StorageError> {
        let _flush = self.session_flush.lock().await;
        let (state, receipt) = {
            let activation = self.activation.lock();
            activation.ensure_open()?;
            (activation.session_state(), self.session_receipts.load(Ordering::Acquire))
        };
        let Some(state) = state else { return Ok(()) };
        let sink = self.session_sink.lock().clone();
        let saved = if let Some(sink) = sink {
            sink.save_session(state, history).await?
        } else if self.database.is_some() {
            self.checkpoint_owned_session(state.clone(), history).await?;
            state
        } else {
            state
        };
        let mut activation = self.activation.lock();
        if self.session_receipts.load(Ordering::Acquire) == receipt {
            activation.acknowledge_session(Some(saved));
            self.session_receipts.fetch_add(1, Ordering::AcqRel);
        }
        Ok(())
    }

    fn stage_session(&self, state: Value) -> Result<(), StorageError> {
        let view = self.session_view.lock().clone();
        let mut activation = self.activation.lock();
        let checked = view
            .as_ref()
            .map(|_| crate::session_state::SessionState::from_value(state.clone()))
            .transpose()?;
        activation.stage_session(state)?;
        if self.database.is_none() {
            let saved = activation.session_state();
            activation.acknowledge_session(saved);
            self.session_receipts.fetch_add(1, Ordering::AcqRel);
        }
        if let Some((view, checked)) = view.zip(checked) {
            view.assign(&checked);
        }
        Ok(())
    }

    fn session_state(&self) -> Option<Value> {
        self.activation.lock().session_state()
    }

    fn writes(&self) -> Vec<ContextScopeWrite> {
        self.activation.lock().writes()
    }

    fn statements(&self) -> Vec<AppStatement> {
        self.statements.lock().clone()
    }

    async fn transaction(&self, independent: bool) -> Result<Transaction, StorageError> {
        self.activation.lock().ensure_open()?;
        let database = self.database.clone().ok_or_else(|| {
            StorageError::Invalid("this context store has no thread database".into())
        })?;
        // Outside a managed turn, a joining transaction commits like an independent one.
        let _operation = self.operation.lock().await;
        let joins = (!independent && self.managed.load(Ordering::Acquire))
            .then(|| (self.clone(), self.turn.load(Ordering::Acquire)));
        Ok(Transaction::new(database, joins))
    }

    fn acknowledge(&self) {
        self.activation.lock().acknowledge();
        self.clear_statements();
    }

    fn closed(&self) -> bool {
        self.activation.lock().closed()
    }

    fn close(&self) {
        self.activation.lock().close();
        self.control_closed.set(true);
    }
}

#[cfg(test)]
#[path = "store_tests.rs"]
mod tests;
