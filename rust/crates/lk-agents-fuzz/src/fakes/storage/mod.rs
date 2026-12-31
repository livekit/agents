use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, UNIX_EPOCH};

use parking_lot::Mutex;

use super::Registry;
use crate::drive::StorageSetup;
use crate::record::{DurableWrite, StorageOperation, StorageStep};
use lk_agents_abi::SpawnerExt as _;
use lk_agents_abi::llm::chat_context::protocol::{decode_chat_item, encode_chat_item};
use lk_agents_abi::storage::{StorageError, Unacknowledged, Unapplied};
use lk_agents_abi::telemetry::Cx;
use lk_agents_abi::voice::store::{
    StorageWork, VoiceHistory, VoiceStorage, VoiceStorageCommand, VoiceStorageEvent,
    VoiceStore as _,
};
use lk_agents_abi::{ChatItem, ChatMessage, Clock, Role, StreamInput, Ts};
use lk_agents_runtime::net::owned::Background;
use lk_agents_runtime::net::signal;
use lk_agents_runtime::storage::backends::sqlite::{FileConnection, SqliteStorage, Workers};
use lk_agents_runtime::storage::sql::{BatchResult, Row, SqlValue, Statement, StatementKind};
use lk_agents_runtime::storage::testing::{Dying, TempDir, Wrapped, lessee};
use lk_agents_runtime::storage::thread::LeaseTiming;
use lk_agents_runtime::storage::thread::lease::Holder;
use lk_agents_runtime::storage::{
    CommitOptions, ItemRow, PartitionAccess, RunOptions, Storage as _, Thread, ThreadDbConnection,
    WhenHeld,
};
use lk_agents_runtime::voice::store::VoiceStore;

// The voice partition runs on storage's own code (`VoiceStore`, `Partition`, `Lease`, renewal, fenced
// commit) over the production SQLite backend in a directory of the run's own: its workers are
// tasks on the run's scheduler, its `unixepoch()` the run's clock. Each thread connection is
// wrapped: it answers late, loses answers, refuses and goes down, and observes which lease holds
// the partition. A worker can also die with requests queued, at the scheduler. `layer` adds SQLite
// refusals, clock jumps, crashes and another worker on the partition.

mod layer;
pub(crate) mod text;
pub use layer::storage_faults;

const PARTITION_KEY: &str = "voice";

/// Database workers that died in this process's runs: the survey's evidence the fault is reached.
static WORKER_DEATHS: AtomicU64 = AtomicU64::new(0);

pub fn worker_deaths() -> u64 {
    WORKER_DEATHS.load(Ordering::Relaxed)
}

/// Batches a worker death left `Uncertain`, and those a resend of the same batch then answered.
static DEATHS_UNCERTAIN: AtomicU64 = AtomicU64::new(0);
static DEATHS_RESENT: AtomicU64 = AtomicU64::new(0);

/// `(uncertain, resolved by a resend)` over this process's runs.
pub fn death_resends() -> (u64, u64) {
    (DEATHS_UNCERTAIN.load(Ordering::Relaxed), DEATHS_RESENT.load(Ordering::Relaxed))
}

/// The call's partition: the production store, the recording port the session is handed, and the
/// database under both.
pub struct FakeStore {
    voice: Arc<VoiceStore>,
    pub port: Arc<dyn VoiceStorage>,
    database: Arc<FakeDatabase>,
    _session_sink: lk_agents_runtime::persistence::context::store::SessionSinkGuard,
}

impl FakeStore {
    /// The production bound view, over the same activation the voice store checkpoints.
    pub fn session_sink(&self) -> Arc<dyn lk_agents_abi::text_session::SessionStateSink> {
        use lk_agents_abi::storage::session::{PersistedSessionState as _, SessionBinding as _};
        let view = lk_agents_runtime::persistence::session_state::SessionState::new(None)
            .expect("an empty conversation view is valid");
        Arc::new(
            lk_agents_runtime::persistence::session_binding::SessionBinding::new(
                self.voice.activation(),
                view,
            )
            .expect("the call is the activation's only execution owner"),
        )
    }

    /// `VoiceStore::bound` over a fresh partition, as `Namespace::voice_store` builds it.
    pub async fn open(
        setup: StorageSetup,
        seed: u64,
        registry: Arc<Registry>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        let dir = TempDir::new("lk-agents-fuzz-");
        let dying = Arc::new(Dying::new(registry.world.clone()));
        let skew = Arc::new(layer::Skewed::new(clock));
        let clock: Arc<dyn Clock> = skew.clone();
        // The storage's own work (lease renewals and releases, deferred closes) on Tokio, as before:
        // on the run's gated `Tasks` it passes every case, but drives one storage_fault seed past
        // the test thread's 2 MiB stack in `VoiceRuntime::start_speech`'s spawn.
        let spawner = Arc::new(lk_agents_runtime::net::task::TokioSpawner::current());
        let background = Background::new(Arc::default(), spawner, clock.clone());
        let observer_workers =
            Workers { spawner: registry.world.clone(), background: background.clone() };
        let workers = Workers { spawner: dying.clone(), background };
        let storage = SqliteStorage::open(&dir.0, LeaseTiming::default(), workers);
        let storage = Arc::new(storage.await.expect("a storage directory"));
        let thread = storage.create_thread(Default::default()).await.expect("a thread");
        // Read-back observes faults; it is not itself a target of the dying database worker.
        let observer = FileConnection::open(
            dir.0.join("threads").join(format!("{}.sqlite", thread.thread_id)),
            false,
            observer_workers,
        )
        .await
        .expect("an observer");
        let database = Arc::new(FakeDatabase::new(
            setup,
            seed,
            registry.clone(),
            clock,
            (storage.clone(), thread.thread_id.clone(), observer),
            (dying, skew),
            dir,
        ));
        let calls = database.clone();
        let wrap = move |inner: FileConnection| {
            Arc::new(FakeConnection { inner, db: calls.clone() }) as Arc<dyn ThreadDbConnection>
        };
        let backend = Arc::new(Wrapped { storage, wrap });
        let voice =
            VoiceStore::bound(backend, thread.thread_id, PARTITION_KEY.into(), None, Cx::NONE)
                .await
                .expect("a fresh partition_key loads");
        // A bound call (`store.bind(app)`): its store carries the call's session state from the
        // start, so each turn's start writes the partition too.
        let initial = serde_json::json!({"version": 1, "kind": "empty"});
        lk_agents_abi::storage::context::ContextActivation::stage_session(
            &voice.activation(),
            initial,
        )
        .expect("an empty voice session state stages");
        let voice = Arc::new(voice);
        let session_sink = voice
            .activation()
            .attach_session_sink(voice.session_sink())
            .expect("a fake voice execution owns its native sink");
        database.state.lock().armed = true;
        let port =
            Arc::new(RecordedStore { store: voice.clone(), registry, database: database.clone() });
        Self { voice, port, database, _session_sink: session_sink }
    }

    /// The host's `aclose()` once the session ended, then what it left in the database.
    pub async fn close(&self) {
        let _ = self.voice.aclose().await;
        self.database.settle().await;
        WORKER_DEATHS.fetch_add(self.database.dying.deaths(), Ordering::Relaxed);
        // A checkpoint's write may have finished while its recording read is still in flight.
        // The observer and its directory stay with those ports; their final owner drops the
        // connection's worker after every remaining read releases the database.
        self.database.storage.close().await;
    }

    /// An acquire's lease take applied and its answer still owed: the instant a dropped caller
    /// leaves the partition taken with no `Lease` to release it.
    pub fn take_unanswered(&self) -> bool {
        self.database.state.lock().taking > 0
    }

    pub fn read_unanswered(&self) -> bool {
        self.database.state.lock().reading > 0
    }

    /// Hold one selected immutable read after SQLite returned its payload. Its receipt is
    /// released by the authored story, independently of all provider/storage latency draws.
    pub fn hold_next_read(&self) -> (signal::Cell<Option<()>>, signal::Producer<Option<()>>) {
        let (entered, observed) = signal::once();
        let (release, released) = signal::once();
        let mut state = self.database.state.lock();
        assert!(state.read_gate.is_none(), "one authored read is held at a time");
        state.read_gate = Some(ReadGate { entered, release: released });
        (observed, release)
    }

    /// An authored foreign writer controls its exact history, through a real fenced run over
    /// the same database. Random foreign turns stop when this explicit schedule takes over.
    pub async fn foreign_history(&self, items: Vec<ChatItem>) -> Result<(), StorageError> {
        let serial = {
            let mut state = self.database.state.lock();
            state.text_turn_every = u32::MAX;
            state.authored_history += 1;
            state.authored_history
        };
        let thread = self.database.thread().await.ok_or_else(|| {
            StorageError::Unavailable(Unapplied::local(
                "the authored foreign thread could not open",
            ))
        })?;
        let result = async {
            let mut options = RunOptions::new(format!("authored_foreign_{serial}"), "");
            options.access = PartitionAccess::Exclusive(WhenHeld::Reject);
            let mut run = thread
                .partition(PARTITION_KEY)
                .open(options, &Holder::new("authored_foreign"))
                .await?;
            let before = run
                .history()
                .iter()
                .map(|row| decode_chat_item(row.payload.clone()).map_err(StorageError::from))
                .collect::<Result<Vec<_>, _>>()?;
            *run.history_mut() = items
                .iter()
                .map(|item| ItemRow {
                    id: item.id().to_owned(),
                    message_id: None,
                    payload: encode_chat_item(item),
                })
                .collect();
            run.commit(CommitOptions::default()).await?;
            self.database.registry.record_storage(StorageStep::ForeignCommitted { before, items });
            Ok(())
        }
        .await;
        thread.close().await;
        result
    }
}

/// The thread's database as every connection to it meets it: seeded latency and faults, and what
/// was observed of its leases.
struct FakeDatabase {
    storage: Arc<SqliteStorage>,
    thread_id: String,
    /// A connection of the observer's own, never faulted.
    observer: FileConnection,
    dying: Arc<Dying>,
    /// The database's view of time: the run's clock, its wall skewed by `layer`'s jumps.
    clock: Arc<dyn Clock>,
    skew: Arc<layer::Skewed>,
    registry: Arc<Registry>,
    setup: StorageSetup,
    state: Mutex<State>,
    /// Last to drop, after the observer and every production connection using its files.
    _dir: TempDir,
}

struct ReadGate {
    entered: signal::Producer<Option<()>>,
    release: signal::Cell<Option<()>>,
}

struct State {
    read_gate: Option<ReadGate>,
    authored_history: u64,
    rng: fastrand::Rng,
    jitter: fastrand::Rng,
    /// Faults and latency start once the store is open.
    armed: bool,
    commit_answer_lost: bool,
    down_until: Ts,
    /// A fault that may cost ownership was injected: an outage or a write never applied.
    faulted: bool,
    /// When each lease's owner last sent a request carrying its token, or took it.
    touched: BTreeMap<String, Ts>,
    takes: u32,
    /// Every this many lease takes, a text turn moved the partition first.
    text_turn_every: u32,
    /// Lease takes applied whose answers are still owed.
    taking: u32,
    /// Snapshot-content queries applied whose answers are still owed.
    reading: u32,
    /// `layer`'s own draws.
    layer: fastrand::Rng,
    /// Another worker's connection is on the partition, and how many came.
    intruding: bool,
    intruders: u32,
    /// The call's lease tokens another worker overwrote.
    stolen: Vec<String>,
    /// Batches a worker death left `Uncertain`, until a resend of one is answered.
    uncertain: Vec<Vec<Statement>>,
}

/// When a transport stops waiting for an answer `latency` away: then, unless the operation's
/// deadline comes first. Whether the answer came in time.
fn answer_at(clock: &dyn Clock, latency: Duration) -> (Ts, bool) {
    let deadline = lk_agents_runtime::storage::deadline::or_default(clock);
    let answer = clock.now().saturating_add(latency);
    (answer.min(deadline), answer <= deadline)
}

/// What one request meets: its latency on either side of the apply, and how it fails.
struct Plan {
    before: Duration,
    after: Duration,
    refused: Option<StorageError>,
    answer_lost: bool,
    /// The database's worker dies with this write queued.
    worker_dies: bool,
    /// `after` is the deliberate slow answer, recorded as it starts.
    slowed: bool,
}

impl FakeDatabase {
    fn new(
        setup: StorageSetup,
        seed: u64,
        registry: Arc<Registry>,
        clock: Arc<dyn Clock>,
        (storage, thread_id, observer): (Arc<SqliteStorage>, String, FileConnection),
        (dying, skew): (Arc<Dying>, Arc<layer::Skewed>),
        dir: TempDir,
    ) -> Self {
        // Mixed: neighbouring seeds' streams stay correlated at one position for a while.
        let mut rng =
            fastrand::Rng::with_seed((seed ^ 0x6c61_6e65).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        // Drawn either way, so `alone` leaves the rest of the stream as it was.
        let drawn = rng.u32(2..=6);
        let text_turn_every = if setup.alone { u32::MAX } else { drawn };
        let state = State {
            read_gate: None,
            authored_history: 0,
            rng,
            jitter: fastrand::Rng::with_seed(seed),
            armed: false,
            commit_answer_lost: false,
            down_until: Ts::ZERO,
            faulted: false,
            touched: BTreeMap::new(),
            takes: 0,
            text_turn_every,
            taking: 0,
            reading: 0,
            layer: fastrand::Rng::with_seed(seed ^ 0x006c_6179_6572),
            intruding: false,
            intruders: 0,
            stolen: Vec::new(),
            uncertain: Vec::new(),
        };
        let state = Mutex::new(state);
        Self { storage, thread_id, observer, dying, clock, skew, registry, setup, state, _dir: dir }
    }

    /// Stress frequencies, not measured rates.
    fn plan(&self, write: bool, take: bool, carried: Option<&str>) -> Plan {
        let now = self.clock.now();
        let mut state = self.state.lock();
        if let Some(token) = carried {
            state.touched.insert(token.to_owned(), now);
        }
        let mut plan = Plan {
            before: Duration::ZERO,
            after: Duration::ZERO,
            refused: None,
            answer_lost: false,
            worker_dies: false,
            slowed: false,
        };
        if !state.armed {
            return plan;
        }
        let State { rng, down_until, .. } = &mut *state;
        let ms = Duration::from_millis;
        (plan.before, plan.after) = if rng.u32(0..32) == 0 {
            (ms(rng.u64(0..=50)), ms(rng.u64(250..=1500)))
        } else {
            (ms(rng.u64(0..=2)), ms(rng.u64(1..=5)))
        };
        if take && let Some(answer) = self.setup.take_answer_ms {
            plan.after = ms(answer);
        }
        if self.setup.faults {
            // Answered after an interruption's watchdog gave up on the speech waiting for it.
            if take && rng.u32(0..4) == 0 {
                plan.after = ms(rng.u64(5_500..=8_000));
                plan.slowed = true;
            }
            if now >= *down_until && rng.u32(0..128) == 0 {
                // Mostly a blip; a quarter outlast the lease's TTL.
                let down = if rng.u32(0..4) == 0 {
                    rng.u64(10_500..=15_000)
                } else {
                    rng.u64(100..=3_000)
                };
                *down_until = now.saturating_add(ms(down));
            }
            match rng.u32(0..128) {
                0 if write => plan.answer_lost = true,
                2 if write => plan.worker_dies = true,
                1 if write => {
                    plan.refused =
                        Some(StorageError::Uncertain(Unacknowledged::sent("lost before")))
                }
                _ => {}
            }
        }
        let within = |window: Option<(u64, u64)>| {
            window.is_some_and(|(from, len)| {
                (from..from + len).contains(&(now.as_nanos() / 1_000_000))
            })
        };
        plan.answer_lost |= write && within(self.setup.lost_answers);
        let scheduled = within(self.setup.outage);
        if scheduled || now < state.down_until {
            plan.refused =
                Some(StorageError::Unavailable(Unapplied::local("the database is unreachable")));
        }
        state.faulted |= plan.refused.is_some();
        plan
    }

    /// Notes a batch a worker death left `Uncertain`, and a later identical batch answered.
    fn count_resend(
        &self,
        died: bool,
        sent: Vec<Statement>,
        result: &Result<BatchResult, StorageError>,
    ) {
        let mut state = self.state.lock();
        match result {
            Err(StorageError::Uncertain(_)) if died => {
                DEATHS_UNCERTAIN.fetch_add(1, Ordering::Relaxed);
                state.uncertain.push(sent);
            }
            Ok(_) => {
                if let Some(at) = state.uncertain.iter().position(|batch| *batch == sent) {
                    state.uncertain.swap_remove(at);
                    DEATHS_RESENT.fetch_add(1, Ordering::Relaxed);
                }
            }
            Err(_) => {}
        }
    }

    /// A request refused or left unacknowledged is sent again by storage's own resend, on its
    /// clock and never past its operation's deadline: the store owes the answer until then.
    fn owe_resend<T>(&self, result: &Result<T, StorageError>) {
        if matches!(result, Err(StorageError::Unavailable(_) | StorageError::Uncertain(_))) {
            let deadline = lk_agents_runtime::storage::deadline::or_default(&*self.clock);
            self.registry.storage_due(deadline);
        }
    }

    /// Waits `latency` as the transport does: whether the answer came in time.
    async fn wait(&self, latency: Duration) -> bool {
        if latency.is_zero() {
            return true;
        }
        let (until, in_time) = answer_at(&*self.clock, latency);
        self.registry.storage_due(until);
        self.clock.wait_until(until).await;
        in_time
    }

    /// The lease holding the partition now, as `(token, until)` in database milliseconds.
    async fn lessee(&self) -> Option<(String, i64)> {
        lessee(&self.observer, PARTITION_KEY).await
    }

    /// The partition as an applied write left it, recorded with what the write did.
    async fn trace_write(&self, took: bool, committed: bool) {
        let lessee = self.lessee().await;
        let write = match (took, committed, lessee.is_some()) {
            (true, _, _) => DurableWrite::Acquire,
            (false, true, true) => DurableWrite::Checkpoint,
            (false, true, false) => DurableWrite::Commit,
            (false, false, true) => DurableWrite::Renewal,
            (false, false, false) => DurableWrite::Release,
        };
        let items =
            lk_agents_runtime::storage::testing::conversation(&self.observer, PARTITION_KEY)
                .await
                .expect("the partition reads back");
        let journal = lk_agents_runtime::storage::testing::journal(&self.observer, PARTITION_KEY)
            .await
            .expect("the journal reads back");
        let lease_until_ms = lessee.map(|(_, until)| until);
        self.registry.record_storage(StorageStep::Wrote { write, items, journal, lease_until_ms });
    }

    /// Another worker's handle on the same database, beside the call's.
    async fn thread(&self) -> Option<Thread> {
        self.storage.open(&self.thread_id).await.ok()
    }

    fn unix_millis(&self) -> i64 {
        self.clock.wall().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as i64
    }

    /// After a lease take applied: the taker's lease is touched, or the partition was held, and by an
    /// owner that last spoke this long ago.
    async fn observe_take(&self, takes: &[Statement]) {
        let Some((token, until)) = self.lessee().await else { return };
        let now = self.clock.now();
        let taken = SqlValue::Text(token.clone());
        let ours = takes.iter().any(|s| s.params().contains(&taken));
        let mut state = self.state.lock();
        if ours {
            state.touched.insert(token, now);
        } else if until >= self.unix_millis() {
            let spoke = state.touched.get(&token).copied().unwrap_or(Ts::ZERO);
            let idle_ms = now.saturating_duration_since(spoke).as_millis() as u64;
            drop(state);
            self.registry.record_storage(StorageStep::PartitionHeld { idle_ms });
        }
    }

    /// A text turn between voice turns, by another worker over the same database: it takes the
    /// partition only if free, edits the history and commits.
    async fn text_turn(&self, turn: u32, what: u32) {
        let Some(thread) = self.thread().await else { return };
        let mut options = RunOptions::new(format!("text_{turn}"), "");
        options.access = PartitionAccess::Exclusive(WhenHeld::Reject);
        if let Ok(mut run) =
            thread.partition(PARTITION_KEY).open(options, &Holder::new("text")).await
        {
            let rows = run.history().to_vec();
            let mut items: Vec<ChatItem> =
                rows.iter().filter_map(|row| decode_chat_item(row.payload.clone()).ok()).collect();
            let before = items.clone();
            edit(&mut items, turn, what);
            let message_id =
                |id: &str| rows.iter().find(|row| row.id == id).and_then(|r| r.message_id.clone());
            *run.history_mut() = items
                .iter()
                .map(|item| ItemRow {
                    id: item.id().to_owned(),
                    message_id: message_id(item.id()),
                    payload: encode_chat_item(item),
                })
                .collect();
            // A failed foreign commit establishes no new baseline.
            if run.commit(CommitOptions::default()).await.is_ok() {
                self.registry.record_storage(StorageStep::ForeignCommitted { before, items });
            }
        }
        thread.close().await;
    }

    /// Once the store closed: runs started and never ended, and a lease still held.
    async fn settle(&self) {
        let Some(thread) = self.thread().await else { return };
        let partition_key = thread.partition(PARTITION_KEY);
        let runs = partition_key.runs(usize::MAX).await.unwrap_or_default();
        let unended = runs.iter().filter(|run| run.interrupted()).count() as u32;
        // Another worker's lease is its own to release.
        let held = self.lessee().await.is_some_and(|(token, until)| {
            until >= self.unix_millis() && !token.starts_with(layer::INTRUDER)
        });
        let faulted = self.state.lock().faulted;
        self.registry.record_storage(StorageStep::PartitionSettled { unended, held, faulted });
        // The thread reads its rows back in their positions in the conversation.
        let rows = partition_key.history().await.unwrap_or_default();
        let items = rows
            .into_iter()
            .map(|row| decode_chat_item(row.payload).expect("a saved conversation item decodes"))
            .collect();
        self.registry.record_storage(StorageStep::Saved { items });
        thread.close().await;
    }
}

/// One worker's connection to the database, as [`FakeDatabase`] faults it.
struct FakeConnection {
    inner: FileConnection,
    db: Arc<FakeDatabase>,
}

/// Counts a lease take whose answer is still owed, until it is answered or dropped.
struct Taking<'a>(&'a Mutex<State>);

impl Drop for Taking<'_> {
    fn drop(&mut self) {
        self.0.lock().taking -= 1;
    }
}

/// A query whose database work is complete but whose receipt can still be canceled.
struct Reading<'a>(&'a Mutex<State>);

impl Drop for Reading<'_> {
    fn drop(&mut self) {
        self.0.lock().reading -= 1;
    }
}

#[async_trait::async_trait]
impl ThreadDbConnection for FakeConnection {
    fn retry_seed(&self) -> u64 {
        self.db.state.lock().jitter.u64(..)
    }

    async fn query(&self, statement: Statement) -> Result<Vec<Row>, StorageError> {
        let rows = self.query_once(statement).await;
        self.db.owe_resend(&rows);
        rows
    }

    async fn batch(&self, statements: Vec<Statement>) -> Result<BatchResult, StorageError> {
        let result = self.batch_once(statements).await;
        self.db.owe_resend(&result);
        result
    }

    async fn close(&self) {
        self.inner.close().await;
    }
}

impl FakeConnection {
    async fn query_once(&self, statement: Statement) -> Result<Vec<Row>, StorageError> {
        let db = &self.db;
        let session_read = statement.kind() == Some(StatementKind::ValuesRead);
        let plan = db.plan(false, false, None);
        let layer = db.layer(false, false);
        if !db.wait(plan.before).await {
            return Err(StorageError::Unavailable(Unapplied::local(
                "the operation's deadline passed",
            )));
        }
        if let Some(error) = plan.refused.or(layer.refused) {
            return Err(error);
        }
        let rows = self.inner.query(statement).await;
        let _reading = if session_read && db.state.lock().armed {
            db.state.lock().reading += 1;
            Some(Reading(&db.state))
        } else {
            None
        };
        let gate = session_read.then(|| db.state.lock().read_gate.take()).flatten();
        if let Some(ReadGate { entered, release }) = gate {
            entered.resolve(());
            release
                .wait()
                .await
                .map_err(|_| StorageError::Cancelled("the authored read owner ended".into()))?;
        }
        if session_read
            && let Some(ms) = db.setup.session_read_answer_ms
            && !db.wait(Duration::from_millis(ms)).await
        {
            return Err(StorageError::Unavailable(Unapplied::local(
                "the session read's deadline passed",
            )));
        }
        if !db.wait(plan.after).await {
            return Err(StorageError::Uncertain(Unacknowledged::sent("the deadline passed")));
        }
        rows
    }

    async fn batch_once(&self, statements: Vec<Statement>) -> Result<BatchResult, StorageError> {
        let db = &self.db;
        let takes: Vec<Statement> = statements
            .iter()
            .filter(|s| s.kind() == Some(StatementKind::LeaseTake))
            .cloned()
            .collect();
        if !takes.is_empty() {
            let turn = {
                let mut state = db.state.lock();
                state.takes += 1;
                let turn = state.takes;
                (state.armed && turn.is_multiple_of(state.text_turn_every))
                    .then(|| (turn, state.rng.u32(0..4)))
            };
            if let Some((turn, what)) = turn {
                db.text_turn(turn, what).await;
            }
        }
        // A request carrying the holding lease's token is its owner speaking: a renewal, a
        // commit or a release.
        let carried = db.lessee().await.map(|(token, _)| token).filter(|token| {
            let token = SqlValue::Text(token.clone());
            statements.iter().any(|s| s.params().contains(&token))
        });
        let mut plan = db.plan(true, !takes.is_empty(), carried.as_deref());
        let layer = db.layer(true, !takes.is_empty());
        if let Some(steal) = layer.intrude {
            db.registry.world.spawn_detached(db.clone().intrude(steal));
        }
        if !db.wait(plan.before).await {
            return Err(StorageError::Unavailable(Unapplied::local(
                "the operation's deadline passed",
            )));
        }
        if let Some(error) = plan.refused.or(layer.refused) {
            return Err(error);
        }
        if plan.worker_dies {
            // This fault can lose the run's final bookkeeping even after its lease releases.
            db.state.lock().faulted = true;
            db.dying.die_next_poll();
        }
        let commits = statements.iter().any(|s| s.kind() == Some(StatementKind::Commit));
        if commits && let Some(ms) = db.setup.commit_answer_ms {
            plan.after = Duration::from_millis(ms);
        }
        let sent = statements.clone();
        let result = if db.carries_stolen(&statements) {
            db.fenced(self.inner.batch(statements)).await
        } else {
            self.inner.batch(statements).await
        };
        db.count_resend(plan.worker_dies, sent, &result);
        if db.setup.trace_writes && result.is_ok() {
            db.trace_write(!takes.is_empty(), commits).await;
        }
        if layer.crash && result.is_ok() {
            return Err(db.crash());
        }
        let _taking = if takes.is_empty() {
            None
        } else {
            db.observe_take(&takes).await;
            db.state.lock().taking += 1;
            Some(Taking(&db.state))
        };
        if plan.slowed {
            let ms = plan.after.as_millis() as u64;
            db.registry.record_storage(StorageStep::Slowed { ms });
        }
        let lose_commit = result.is_ok()
            && commits
            && db
                .setup
                .lose_commit_answer_at
                .is_some_and(|at| db.clock.now().as_nanos() / 1_000_000 >= at)
            && {
                let mut state = db.state.lock();
                !std::mem::replace(&mut state.commit_answer_lost, true)
            };
        if lose_commit {
            db.registry.record_storage(StorageStep::CommitAnswerLost);
        }
        if !db.wait(plan.after).await || (plan.answer_lost || lose_commit) && result.is_ok() {
            return Err(StorageError::Uncertain(Unacknowledged::sent("the answer was lost")));
        }
        result
    }
}

/// The session's storage port: the production store, every request and answer recorded.
struct RecordedStore {
    store: Arc<VoiceStore>,
    registry: Arc<Registry>,
    database: Arc<FakeDatabase>,
}

impl RecordedStore {
    async fn record_checkpoint(&self, sequence: u64) {
        let items = lk_agents_runtime::storage::testing::conversation(
            &self.database.observer,
            PARTITION_KEY,
        )
        .await
        .expect("the checkpoint content reads");
        self.registry.record_storage(StorageStep::ConversationCheckpoint { sequence, items });
    }
}

impl VoiceStorage for RecordedStore {
    fn bind_session_commands(&self, commands: Arc<dyn lk_agents_abi::session::SessionCommands>) {
        self.store.bind_session_commands(commands);
    }

    fn conversation(
        &self,
        progress: lk_agents_abi::voice::store::VoiceConversationProgress,
    ) -> StorageWork<'_, VoiceHistory> {
        let sequence = progress.sequence;
        self.registry
            .record_storage(StorageStep::ConversationRequested { progress: progress.clone() });
        Box::pin(async move {
            let result = self.store.conversation(progress).await;
            if result.is_ok() {
                self.record_checkpoint(sequence).await;
            }
            self.registry.record_storage(StorageStep::ConversationAnswered {
                sequence,
                result: result.as_ref().map(|_| ()).map_err(Clone::clone),
            });
            result
        })
    }
    fn dispatch(
        self: Arc<Self>,
        command: VoiceStorageCommand,
        events: Arc<dyn StreamInput<VoiceStorageEvent>>,
    ) -> Result<(), StorageError> {
        if let VoiceStorageCommand::Settle { speech, sequence, history } = &command {
            self.registry.record_storage(StorageStep::HistorySubmitted {
                speech: *speech,
                sequence: *sequence,
                history: history.items.clone(),
            });
        }
        let requested = match &command {
            VoiceStorageCommand::Settle { speech, .. } => Some((*speech, StorageOperation::Settle)),
            VoiceStorageCommand::Abort { speech } => Some((*speech, StorageOperation::Abandon)),
            VoiceStorageCommand::ObserveLoss { .. } => None,
        };
        if let Some((speech, operation)) = requested {
            self.registry.record_storage(StorageStep::Requested { speech, operation });
        }
        let events = Arc::new(RecordedEvents { events, registry: self.registry.clone() });
        self.store.clone().dispatch(command, events)
    }

    fn acquire(&self, speech: u64, local: VoiceHistory) -> StorageWork<'_, VoiceHistory> {
        let operation = StorageOperation::Acquire;
        self.registry.record_storage(StorageStep::Requested { speech, operation });
        let pending = self.registry.storage_pending();
        Box::pin(async move {
            let _pending = pending;
            let result = self.store.acquire(speech, local).await;
            self.registry.record_storage(StorageStep::Answered {
                speech,
                operation,
                result: result.as_ref().map(|_| ()).map_err(Clone::clone),
                delivered: true,
            });
            result
        })
    }

    fn checkpoint(
        &self,
        speech: u64,
        sequence: u64,
        agent: String,
        history: VoiceHistory,
    ) -> StorageWork<'_, VoiceHistory> {
        let operation = StorageOperation::Checkpoint;
        self.registry.record_storage(StorageStep::HistorySubmitted {
            speech,
            sequence,
            history: history.items.clone(),
        });
        self.registry.record_storage(StorageStep::Requested { speech, operation });
        Box::pin(async move {
            let result = self.store.checkpoint(speech, sequence, agent, history).await;
            if result.is_ok() {
                self.record_checkpoint(sequence).await;
            }
            if let Some((selected, ms)) = self.database.setup.checkpoint_answer_ms
                && selected == sequence
            {
                let clock = &self.database.clock;
                clock.wait_until(clock.now().saturating_add(Duration::from_millis(ms))).await;
            }
            self.registry.record_storage(StorageStep::Answered {
                speech,
                operation,
                result: result.as_ref().map(|_| ()).map_err(Clone::clone),
                delivered: true,
            });
            result
        })
    }

    fn lease_lost(&self) -> bool {
        self.store.lease_lost()
    }
}

struct RecordedEvents {
    events: Arc<dyn StreamInput<VoiceStorageEvent>>,
    registry: Arc<Registry>,
}

impl StreamInput<VoiceStorageEvent> for RecordedEvents {
    fn push(&self, event: VoiceStorageEvent) -> Result<(), lk_agents_abi::errors::ProviderError> {
        let (speech, operation, result) = match &event {
            VoiceStorageEvent::Settled { speech, result, .. } => (
                *speech,
                StorageOperation::Settle,
                result.as_ref().map(|_| ()).map_err(Clone::clone),
            ),
            VoiceStorageEvent::Abandoned { speech, result } => {
                (*speech, StorageOperation::Abandon, result.clone())
            }
            VoiceStorageEvent::LeaseLost { speech } => {
                (*speech, StorageOperation::ObserveLoss, Ok(()))
            }
        };
        let pushed = self.events.push(event);
        let delivered = pushed.is_ok();
        self.registry.record_storage(StorageStep::Answered {
            speech,
            operation,
            result,
            delivered,
        });
        pushed
    }

    fn flush(&self) -> Result<(), lk_agents_abi::errors::ProviderError> {
        self.events.flush()
    }

    fn end_input(&self) {
        self.events.end_input()
    }
}

/// A text turn's edit: an agent answer rewritten (`what` 0), the two oldest plain messages
/// compacted into a summary (1), or an exchange appended. Tool items are never rewritten.
fn edit(partition_key: &mut Vec<ChatItem>, turn: u32, what: u32) {
    let plain = |item: &ChatItem| {
        item.as_message().is_some_and(|m| matches!(m.role, Role::User | Role::Assistant))
    };
    let said =
        |id: String, role, text: &str, at| ChatItem::Message(ChatMessage::text(id, role, text, at));
    match what {
        0 => {
            let answer = partition_key
                .iter_mut()
                .find(|item| item.as_message().is_some_and(|m| m.role == Role::Assistant));
            if let Some(answer) = answer {
                *answer = said(
                    answer.id().to_owned(),
                    Role::Assistant,
                    "Sure, edited.",
                    answer.created_at(),
                );
                return;
            }
        }
        1 => {
            let oldest: Vec<usize> = partition_key
                .iter()
                .enumerate()
                .filter(|(_, item)| plain(item))
                .map(|(i, _)| i)
                .take(2)
                .collect();
            if let [first, second] = oldest[..] {
                let at = partition_key[first].created_at();
                partition_key.remove(second);
                partition_key[first] = said(
                    format!("partition_summary_{turn}"),
                    Role::Assistant,
                    "Summary of the start.",
                    at,
                );
                return;
            }
        }
        _ => {}
    }
    let at = partition_key.iter().map(ChatItem::created_at).max().unwrap_or(UNIX_EPOCH);
    partition_key.push(said(
        format!("partition_text_{turn}_user"),
        Role::User,
        "can you also text me the address?",
        at,
    ));
    partition_key.push(said(
        format!("partition_text_{turn}_agent"),
        Role::Assistant,
        "Sure, I've sent it.",
        at,
    ));
}
