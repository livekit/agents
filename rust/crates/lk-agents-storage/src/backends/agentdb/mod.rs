pub mod connection;
mod rows;
pub mod streams;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use parking_lot::Mutex;

use crate::sql::{BatchResult, Row, Statement};
use async_trait::async_trait;
use livekit_api::services::threads::ThreadClient;
use livekit_api::services::{
    LiveKitApi, ServerError, ServerErrorCode, ServiceError, public_api_url,
};
use livekit_protocol::agent::agent_task::{GetTasksRequest, Status as TaskStatus};
use livekit_protocol::agent::agent_thread::{
    CreateRequest, ListRequest, ListResponse, Thread as ThreadRecord, UpdateRequest,
};
use lk_agents_abi::storage::Unacknowledged;
use lk_agents_abi::storage::agentdb_error::ErrorCode;
use lk_agents_abi::{Clock, Ts};
use lk_agents_net::env::ProcessEnv;
use lk_agents_net::owned::Background;

use crate::backends::thread_page_limit;
use crate::telemetry::{self, Cx, StorageOp, StorageOutcome, StorageRetryReason, StorageWrite};
use crate::thread::{LeaseTiming, Resend, Retry, SchemaCell, Thread};
use crate::{Storage, StorageError, ThreadDbConnection, Unapplied};
pub use connection::{Conn, Options as ConnOptions, WriteError, WsdbError};

// The threads service owns thread metadata; agent-db holds each thread's database, over `wsdb`.

fn task_status(state: crate::TaskState) -> TaskStatus {
    match state {
        crate::TaskState::Submitted => TaskStatus::Submitted,
        crate::TaskState::Working => TaskStatus::Working,
        crate::TaskState::InputRequired => TaskStatus::InputRequired,
        crate::TaskState::Completed => TaskStatus::Completed,
        crate::TaskState::Failed => TaskStatus::Failed,
        crate::TaskState::Canceled => TaskStatus::Canceled,
        crate::TaskState::Rejected => TaskStatus::Rejected,
    }
}

fn task_state(status: i32) -> Result<crate::TaskState, StorageError> {
    match TaskStatus::try_from(status) {
        Ok(TaskStatus::Submitted) => Ok(crate::TaskState::Submitted),
        Ok(TaskStatus::Working) => Ok(crate::TaskState::Working),
        Ok(TaskStatus::InputRequired) => Ok(crate::TaskState::InputRequired),
        Ok(TaskStatus::Completed) => Ok(crate::TaskState::Completed),
        Ok(TaskStatus::Failed) => Ok(crate::TaskState::Failed),
        Ok(TaskStatus::Canceled) => Ok(crate::TaskState::Canceled),
        Ok(TaskStatus::Rejected) => Ok(crate::TaskState::Rejected),
        Ok(TaskStatus::Unspecified) | Err(_) => {
            Err(StorageError::Invalid(format!("unknown task state {status}")))
        }
    }
}

/// The agent-db code a management call's REST error body `code` answers, as agent-store's
/// `errcode.OfStatus` maps its gRPC status; a code that says nothing of its request's effect is
/// unknown: maybe applied, final.
fn api_code(code: &str) -> ErrorCode {
    type T = ServerErrorCode;
    match code {
        T::NOT_FOUND => ErrorCode::NOT_FOUND,
        T::PERMISSION_DENIED => ErrorCode::PERMISSION_DENIED,
        T::UNAUTHENTICATED => ErrorCode::UNAUTHENTICATED,
        T::INVALID_ARGUMENT
        | T::MALFORMED
        | T::BAD_ROUTE
        | T::FAILED_PRECONDITION
        | T::OUT_OF_RANGE
        | T::ALREADY_EXISTS
        | T::UNIMPLEMENTED => ErrorCode::INVALID_ARGUMENT,
        // a conflict with a concurrent change, or pressure that passes: nothing applied
        T::ABORTED | T::RESOURCE_EXHAUSTED => ErrorCode::RETRY,
        T::UNAVAILABLE | T::DEADLINE_EXCEEDED | T::CANCELED => ErrorCode::COMMIT_UNKNOWN_RESULT,
        T::INTERNAL | T::DATA_LOSS => ErrorCode::INTERNAL,
        _ => ErrorCode(0),
    }
}

/// A server's refusal of a request that changed nothing, by its code: the codes naming a cause of
/// their own as it, one that may succeed if sent again `Unavailable` for its reason, any other
/// final (`too_large` included: no caller branches on it, its description names the limit).
fn refused(code: ErrorCode, message: String) -> StorageError {
    match (code, code.retry()) {
        (ErrorCode::NOT_FOUND, _) => StorageError::NotFound(message),
        (ErrorCode::UNAUTHENTICATED | ErrorCode::PERMISSION_DENIED, _) => {
            StorageError::Unauthorized(message)
        }
        (_, Some(reason)) => {
            StorageError::Unavailable(Unapplied::new(reason, format!("{code}: {message}")))
        }
        (_, None) => StorageError::Invalid(format!("{code}: {message}")),
    }
}

impl WsdbError {
    /// Why a request it refused unapplied may be sent again, or a socket it ended redialed.
    pub(crate) fn retry_reason(&self) -> StorageRetryReason {
        match self {
            Self::Server { code, .. } => code.retry().unwrap_or(StorageRetryReason::Unavailable),
            Self::Closed => StorageRetryReason::Local,
            Self::Drained => StorageRetryReason::Drained,
            _ => StorageRetryReason::Transport,
        }
    }

    /// Who owns a request's outcome when it failed with this: an answer's by its code; a drain the
    /// move's; an answer that did not decode the server's; a lost or overrun answer no one's said.
    pub(crate) fn class(&self) -> StorageOutcome {
        match self {
            Self::Server { code, .. } => code.class(),
            Self::Drained => StorageOutcome::Redirect,
            Self::Closed | Self::TooLarge(_) => StorageOutcome::Client,
            Self::Protocol(_) => StorageOutcome::Server,
            Self::Disconnected | Self::Io(_) | Self::Timeout | Self::Overrun => {
                StorageOutcome::Unknown
            }
        }
    }
}

impl WriteError {
    /// What failed, sent or not.
    pub(crate) fn error(&self) -> &WsdbError {
        let (Self::NotSent(error) | Self::Sent(error)) = self;
        error
    }
}

/// A failure of a request that changed nothing: a read, or a write never sent. A lost
/// connection, or a code that may succeed if sent again, may be retried.
impl From<WsdbError> for StorageError {
    fn from(e: WsdbError) -> Self {
        match e {
            WsdbError::Closed
            | WsdbError::Disconnected
            | WsdbError::Timeout
            | WsdbError::Io(_)
            | WsdbError::Drained
            | WsdbError::Overrun => StorageError::Unavailable(Unapplied::new(e.retry_reason(), e)),
            WsdbError::Server { code, message } => refused(code, message),
            WsdbError::Protocol(m) => StorageError::Invalid(m),
            WsdbError::TooLarge(_) => {
                StorageError::TooLarge { what: "request".into(), limit: connection::MAX_FRAME }
            }
        }
    }
}

/// A sent write answered with a code that applied nothing, or drained unanswered (the server's
/// notice says it applied nothing), is refused, as an unsent one is; one
/// answered with a code that may have applied, or never answered (a dropped or closed socket, a
/// timeout, a malformed answer, a server going away), may have committed: `Uncertain`. Only a
/// sent write can be.
impl From<WriteError> for StorageError {
    fn from(e: WriteError) -> Self {
        match e {
            WriteError::NotSent(e) | WriteError::Sent(e @ WsdbError::Drained) => e.into(),
            WriteError::Sent(e @ WsdbError::Server { code, .. }) if !code.maybe_applied() => {
                e.into()
            }
            WriteError::Sent(e) => StorageError::Uncertain(Unacknowledged::sent(e)),
        }
    }
}

/// A `livekit-api` failure as a storage error: a lost request is `Unavailable`, an answered one
/// is refused by the agent-db code its REST error body's `code` answers.
pub fn service_error(e: ServiceError) -> StorageError {
    match e {
        ServiceError::Twirp(ServerError::Request(e)) => {
            StorageError::Unavailable(Unapplied::new(StorageRetryReason::Transport, e))
        }
        ServiceError::Twirp(ServerError::Twirp(c)) => refused(api_code(&c.code), c.msg),
        ServiceError::Twirp(e) => StorageError::Invalid(e.to_string()),
        other => StorageError::Invalid(other.to_string()),
    }
}

/// Who owns a threads-service call's outcome: an answered error is classed by the agent-db code its
/// REST error body answers; a lost request, a wait run out or an answer that did not decode said
/// nothing.
fn service_class<T>(out: &Option<Result<T, ServiceError>>) -> StorageOutcome {
    match out {
        Some(Ok(_)) => StorageOutcome::Ok,
        Some(Err(ServiceError::Twirp(ServerError::Twirp(c)))) => api_code(&c.code).class(),
        Some(Err(_)) | None => StorageOutcome::Unknown,
    }
}

/// A thread write's failure: one sent and never answered, or answered with a code that may have
/// applied, is `Uncertain`, never retryable.
fn service_write_error(e: ServiceError) -> StorageError {
    match e {
        ServiceError::Twirp(ServerError::Request(e)) if !e.is_connect() && !e.is_builder() => {
            StorageError::Uncertain(Unacknowledged::sent(e))
        }
        ServiceError::Twirp(ServerError::Twirp(c)) if api_code(&c.code).maybe_applied() => {
            StorageError::Uncertain(Unacknowledged::sent(format!("{}: {}", c.code, c.msg)))
        }
        e => service_error(e),
    }
}

/// Where agentstore is and how leases behave. The data plane is
/// `wss://<public API>/v0/agentstore/db`.
#[derive(Debug, Clone)]
pub struct AgentDbOptions {
    /// The project's public API, `https://host`.
    pub url: String,
    pub reconnect: connection::Reconnect,
    pub lease: LeaseTiming,
    /// Where tasks' durable streams are, `None` when tasks publish none.
    pub streams: Option<String>,
}

impl AgentDbOptions {
    /// `project_url` is the project's `LIVEKIT_URL`; its public API is derived from it.
    pub fn new(project_url: &str) -> Self {
        Self {
            url: public_api_url(project_url),
            reconnect: connection::Reconnect::default(),
            lease: LeaseTiming::default(),
            streams: None,
        }
    }
}

/// The Cloud backend a worker holds: credentials and URLs, one `livekit-api`
/// client for threads and databases, and the connections closed threads parked.
#[derive(Clone)]
pub struct AgentDbStorage {
    opts: AgentDbOptions,
    data_plane: String,
    minter: TokenMinter,
    api: Arc<LiveKitApi>,
    pool: Arc<DbPool>,
    /// Its own tasks, on the process's executor and clock: its connections run there.
    background: Background,
    /// Where its health metrics go.
    cx: Cx,
    /// Tasks' durable streams, when configured.
    streams: Option<streams::TaskStreams>,
}

impl AgentDbStorage {
    /// Its connections run on the process's executor and clock, in a task set of its own.
    pub fn new(
        opts: AgentDbOptions,
        minter: TokenMinter,
        env: &ProcessEnv,
    ) -> Result<Self, StorageError> {
        let unavailable = |what: &str, e: lk_agents_net::env::ProcessError| {
            StorageError::Unavailable(Unapplied::local(format!("{what}: {e}")))
        };
        let spawner = (env.spawner)().map_err(|e| unavailable("storage runtime", e))?;
        let background = Background::new(Arc::default(), spawner, env.clock.clone());
        let url = &opts.url;
        let data_plane = match (url.strip_prefix("https://"), url.strip_prefix("http://")) {
            (Some(host), _) => format!("wss://{host}/v0/agentstore/db"),
            (_, Some(host)) => format!("ws://{host}/v0/agentstore/db"),
            _ => return Err(StorageError::Invalid(format!("agentstore url {url} is not http(s)"))),
        };
        let http = (env.http)().map_err(|e| unavailable("storage HTTP client", e))?;
        let api = Arc::new(LiveKitApi::with_api_key_and_client(
            &opts.url,
            minter.api_key(),
            minter.api_secret(),
            http.client(),
        ));
        let cx = env.tracer.root();
        let pool = Arc::new(DbPool::new(env.clock.clone(), cx.clone()));
        let streams = opts.streams.as_ref().map(|base| {
            streams::TaskStreams::new(base.clone(), minter.clone(), http.clone(), env.clock.clone())
        });
        Ok(Self { data_plane, opts, minter, api, pool, background, cx, streams })
    }

    /// Tasks' durable streams, `None` when tasks publish none.
    pub fn task_streams(&self) -> Option<&streams::TaskStreams> {
        self.streams.as_ref()
    }

    pub fn options(&self) -> &AgentDbOptions {
        &self.opts
    }

    /// The service consumes the request key on create and keeps it out of thread metadata.
    pub(crate) async fn resolve_thread(
        &self,
        scope: &str,
        key: &str,
    ) -> Result<ThreadRecord, StorageError> {
        self.create_thread(CreateRequest {
            scope: scope.into(),
            attributes: [("lk.a2a.first_message.v1".into(), key.into())].into(),
            ..Default::default()
        })
        .await
    }

    /// The threads service: map its errors with [`service_error`].
    pub fn threads(&self) -> &ThreadClient {
        self.api.threads()
    }

    /// `call` under the storage deadline: past it, `None`. Measured as `op`.
    async fn bounded<T>(
        &self,
        op: StorageOp,
        call: impl Future<Output = Result<T, ServiceError>>,
    ) -> Option<Result<T, ServiceError>> {
        let clock = &*self.background.clock;
        let started = clock.now();
        let out =
            lk_agents_abi::before(clock, Some(crate::deadline::or_default(clock)), call).await.ok();
        let took = clock.now().saturating_duration_since(started);
        telemetry::request(&self.cx, op, service_class(&out), took);
        out
    }

    /// A threads-service read under the storage deadline, sent again while it is refused
    /// unapplied or its request is lost.
    async fn read<T, F>(&self, op: StorageOp, call: impl Fn() -> F) -> Result<T, StorageError>
    where
        F: Future<Output = Result<T, ServiceError>>,
    {
        let read = || async {
            match self.bounded(op, call()).await {
                Some(out) => out.map_err(service_error),
                None => Err(StorageError::Unavailable(Unapplied::new(
                    StorageRetryReason::Transport,
                    "threads service: no answer in time",
                ))),
            }
        };
        Retry::new(self.background.clock.clone(), &self.cx).send(read).await
    }

    /// A threads-service write under the storage deadline, sent again only while it is refused
    /// unapplied: one sent and unanswered by then is `Uncertain`.
    async fn write<T, F>(&self, op: StorageOp, call: impl Fn() -> F) -> Result<T, StorageError>
    where
        F: Future<Output = Result<T, ServiceError>>,
    {
        let write = || async {
            match self.bounded(op, call()).await {
                Some(out) => out.map_err(service_write_error),
                None => Err(StorageError::Uncertain(Unacknowledged::sent(
                    "threads service: no answer in time",
                ))),
            }
        };
        let clock = self.background.clock.clone();
        Resend::new(clock, &self.cx, StorageWrite::Thread).send(write).await
    }

    /// Dials the thread's database, again while it is unreachable, until the storage deadline;
    /// a refusal redialing cannot repair is final.
    async fn dial(&self, thread_id: &str) -> Result<Conn, StorageError> {
        let dial = || async {
            let mut opts = connection::Options::new(self.data_plane.clone(), thread_id);
            opts.reconnect = self.opts.reconnect.clone();
            let (spawner, clock) = (self.background.spawner.clone(), self.background.clock.clone());
            // boxed: the dial's future is large, and the open holds it across its resends
            let dial = Conn::dial(opts, self.minter.clone(), spawner, clock, self.cx.clone());
            match Box::pin(dial).await {
                Ok(conn) => Ok(conn),
                Err(e) if e.is_final() => Err(e.into()),
                Err(e) => Err(StorageError::Unavailable(Unapplied::new(e.retry_reason(), e))),
            }
        };
        let clock = &*self.background.clock;
        let bounded = || async {
            let deadline = Some(crate::deadline::or_default(clock));
            let timed_out = |_| {
                let why = format!("dial {thread_id}: no answer in time");
                StorageError::Unavailable(Unapplied::new(StorageRetryReason::Transport, why))
            };
            lk_agents_abi::before(clock, deadline, dial()).await.map_err(timed_out)?
        };
        Retry::new(self.background.clock.clone(), &self.cx).send(bounded).await
    }
}

#[async_trait]
impl Storage for AgentDbStorage {
    /// Sent again while refused unapplied; the create carries no idempotency key (the threads
    /// service takes none), so a lost response is `Uncertain`.
    async fn create_thread(&self, request: CreateRequest) -> Result<ThreadRecord, StorageError> {
        self.write(StorageOp::ThreadCreate, || self.threads().create(request.clone())).await
    }

    async fn get_thread(&self, thread_id: &str) -> Result<ThreadRecord, StorageError> {
        self.read(StorageOp::ThreadGet, || self.threads().get(thread_id)).await
    }

    async fn list_threads(&self, request: ListRequest) -> Result<ListResponse, StorageError> {
        let request = ListRequest { limit: thread_page_limit(request.limit), ..request };
        let mut page =
            self.read(StorageOp::ThreadList, || self.threads().list(request.clone())).await?;
        for thread in &mut page.threads {
            (thread.last_active, thread.expires_at) = (None, None);
        }
        Ok(page)
    }

    /// Sent again while refused unapplied; a lost response is `Uncertain`, never sent again: a
    /// later update could otherwise be overwritten by this one landing after it.
    async fn update_thread(&self, request: UpdateRequest) -> Result<ThreadRecord, StorageError> {
        self.write(StorageOp::ThreadUpdate, || self.threads().update(request.clone())).await
    }

    /// Repeat-safe: a thread already gone is deleted.
    async fn delete_thread(&self, thread_id: &str) -> Result<(), StorageError> {
        match self.write(StorageOp::ThreadDelete, || self.threads().delete(thread_id)).await {
            Err(StorageError::NotFound(_)) => Ok(()),
            out => out,
        }
    }

    /// One connection to the thread's database, which has the thread's id, parked for the next
    /// open when the thread closes. An unknown thread is the `Hello`'s `not_found`.
    async fn open(&self, thread_id: &str) -> Result<Thread, StorageError> {
        let (conn, schema) = match self.pool.take(thread_id) {
            Some(idle) => (idle.conn, idle.schema),
            None => (self.dial(thread_id).await?, SchemaCell::default()),
        };
        let pooled = Pooled {
            conn,
            schema: schema.clone(),
            pool: self.pool.clone(),
            closed: AtomicBool::new(false),
        };
        let background = self.background.clone();
        let thread =
            Thread::new(Arc::new(pooled), thread_id, self.opts.lease, schema, background).await?;
        Ok(thread.with_telemetry(self.cx.clone()))
    }

    async fn get_thread_items(
        &self,
        id: &str,
        partition_key: Option<&str>,
        after: Option<&str>,
        limit: i64,
    ) -> Result<lk_agents_abi::storage::ThreadItemPage, StorageError> {
        use lk_agents_abi::storage::{ThreadItem, ThreadItemPage};
        let request = livekit_protocol::agent::agent_thread::GetItemsRequest {
            thread_id: id.into(),
            agent: partition_key.unwrap_or_default().into(),
            page_token: after.unwrap_or_default().into(),
            limit: limit.clamp(1, 500) as i32,
            ..Default::default()
        };
        let page =
            self.read(StorageOp::ThreadItems, || self.threads().items(request.clone())).await?;
        let items = page
            .items
            .into_iter()
            .map(|item| {
                Ok(ThreadItem {
                    agent: item.agent,
                    seq: item.seq,
                    message_id: item.message_id,
                    item: lk_agents_abi::llm::chat_context::protocol::decode_chat_item(
                        item.item.unwrap_or_default(),
                    )?,
                })
            })
            .collect::<Result<_, StorageError>>()?;
        Ok(ThreadItemPage { items, after: page.next_page_token })
    }

    async fn get_thread_tasks(
        &self,
        id: &str,
        status: Option<crate::TaskState>,
    ) -> Result<Vec<lk_agents_abi::storage::ThreadTask>, StorageError> {
        use lk_agents_abi::storage::ThreadTask;
        let mut tasks = Vec::new();
        let mut page_token = String::new();
        loop {
            let request = GetTasksRequest {
                thread_id: id.into(),
                status: status.map(|state| task_status(state) as i32),
                page_token,
                ..Default::default()
            };
            let page =
                self.read(StorageOp::ThreadTasks, || self.threads().tasks(request.clone())).await?;
            for task in page.tasks {
                let state = task_state(task.status)?;
                tasks.push(ThreadTask {
                    task_id: task.task_id,
                    thread_id: task.thread_id,
                    name: task.name,
                    status: state,
                    updated_at: task.updated_at.map_or(0, |t| t.seconds),
                });
            }
            if page.next_page_token.is_empty() {
                return Ok(tasks);
            }
            page_token = page.next_page_token;
        }
    }

    fn background(&self) -> &Background {
        &self.background
    }

    async fn close(&self) {
        crate::backends::settle(&self.background).await;
        self.pool.clear().await;
    }
}

/// The API key and secret, held for the life of the client; a token is minted on every dial.
#[derive(Clone)]
pub struct TokenMinter {
    api_key: String,
    api_secret: String,
}

impl std::fmt::Debug for TokenMinter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenMinter").field("api_key", &self.api_key).finish_non_exhaustive()
    }
}

impl TokenMinter {
    pub fn new(
        api_key: impl Into<String>,
        api_secret: impl Into<String>,
    ) -> Result<Self, StorageError> {
        let (api_key, api_secret) = (api_key.into(), api_secret.into());
        if api_key.is_empty() || api_secret.is_empty() {
            return Err(StorageError::Invalid(
                "LIVEKIT_API_KEY and LIVEKIT_API_SECRET are required".into(),
            ));
        }
        Ok(Self { api_key, api_secret })
    }

    pub fn api_key(&self) -> &str {
        &self.api_key
    }

    pub fn api_secret(&self) -> &str {
        &self.api_secret
    }

    /// A fresh data-plane token for `database_id` alone, signed by net.
    pub fn mint(&self, database_id: &str) -> Result<String, StorageError> {
        lk_agents_net::token::database_token(&self.api_key, &self.api_secret, database_id)
            .map_err(|e| StorageError::Invalid(format!("token: {e}")))
    }
}

/// A connection on loan from the pool: closing parks it, with what is known of its schema.
struct Pooled {
    conn: Conn,
    schema: SchemaCell,
    pool: Arc<DbPool>,
    closed: AtomicBool,
}

#[async_trait]
impl ThreadDbConnection for Pooled {
    async fn query(&self, statement: Statement) -> Result<Vec<Row>, StorageError> {
        self.read(|| self.conn.query_all(&statement, self.conn.deadline())).await
    }

    /// A code that may have applied or that this build does not know is final, as on any read.
    async fn read_batch(&self, statements: Vec<Statement>) -> Result<BatchResult, StorageError> {
        let read = || async {
            match self.conn.batch(&statements, self.conn.deadline()).await {
                Ok(result) => Ok(result),
                Err(WriteError::NotSent(e) | WriteError::Sent(e)) => Err(e),
            }
        };
        self.read(read).await
    }

    /// A closed connection is final: every write sent again on it would be refused alike.
    async fn batch(&self, statements: Vec<Statement>) -> Result<BatchResult, StorageError> {
        self.live()?;
        match self.conn.batch(&statements, self.conn.deadline()).await {
            Err(WriteError::NotSent(error @ WsdbError::Closed)) => {
                Err(StorageError::Invalid(error.to_string()))
            }
            out => Ok(out?),
        }
    }

    async fn close(&self) {
        if !self.closed.swap(true, Ordering::AcqRel) {
            self.pool.put(self.conn.clone(), self.schema.clone());
        }
    }
}

impl Pooled {
    /// A read waits for the socket and the answer until the caller's deadline, sent again while
    /// it is refused unapplied or its connection is lost; a connection that gave up is final.
    async fn read<T, R>(&self, mut read: impl FnMut() -> R) -> Result<T, StorageError>
    where
        R: Future<Output = Result<T, WsdbError>>,
    {
        let mut retry = Retry::new(self.pool.clock.clone(), &self.pool.cx);
        loop {
            self.live()?;
            match retry.attempt(read()).await {
                Ok(out) => return Ok(out),
                Err(error @ WsdbError::Closed) => return Err(error.into()),
                Err(error) => match StorageError::from(error) {
                    StorageError::Unavailable(why) if retry.wait(&why).await => {}
                    error => return Err(error),
                },
            }
        }
    }

    /// A parked connection is no longer this handle's.
    fn live(&self) -> Result<(), StorageError> {
        match self.closed.load(Ordering::Acquire) {
            true => Err(StorageError::Unavailable(Unapplied::local("the database is closed"))),
            false => Ok(()),
        }
    }
}

/// How long a parked connection waits for the thread's next turn before it is closed, on the
/// storage's clock.
const IDLE_TTL: Duration = Duration::from_secs(60);
/// Parked connections per database, and in all.
const IDLE_PER_DATABASE: usize = 2;
const IDLE_TOTAL: usize = 64;

/// The connections closed threads left behind, by database id: a thread's next turn takes one
/// back, with the schema version it knew, instead of dialing and probing again.
struct DbPool {
    idle: Mutex<Vec<(String, Idle)>>,
    clock: Arc<dyn Clock>,
    /// Where its connections' resends are counted.
    cx: Cx,
}

struct Idle {
    conn: Conn,
    schema: SchemaCell,
    since: Ts,
}

impl Idle {
    fn usable(&self, now: Ts) -> bool {
        now.saturating_duration_since(self.since) < IDLE_TTL && self.conn.is_idle()
    }
}

impl DbPool {
    fn new(clock: Arc<dyn Clock>, cx: Cx) -> Self {
        Self { idle: Mutex::default(), clock, cx }
    }

    fn take(&self, database_id: &str) -> Option<Idle> {
        let now = self.clock.now();
        let mut idle = self.idle.lock();
        while let Some(i) = idle.iter().rposition(|(id, _)| id == database_id) {
            let (_, entry) = idle.remove(i);
            if entry.usable(now) {
                return Some(entry);
            }
            entry.conn.close();
        }
        None
    }

    fn put(&self, conn: Conn, schema: SchemaCell) {
        let now = self.clock.now();
        let mut idle = self.idle.lock();
        idle.retain(|(_, entry)| {
            let keep = entry.usable(now);
            if !keep {
                entry.conn.close();
            }
            keep
        });
        let database_id = conn.database_id().to_owned();
        let parked = idle.iter().filter(|(id, _)| *id == database_id).count();
        if !conn.is_idle() || parked >= IDLE_PER_DATABASE || idle.len() >= IDLE_TOTAL {
            conn.close();
            return;
        }
        idle.push((database_id, Idle { conn, schema, since: now }));
    }

    async fn clear(&self) {
        let idle = std::mem::take(&mut *self.idle.lock());
        for (_, entry) in idle {
            entry.conn.aclose().await;
        }
    }
}

#[cfg(test)]
#[path = "agentdb_tests.rs"]
mod tests;
