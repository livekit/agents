mod console;
pub mod serve;
pub(crate) mod stream;

use crate::a2a::Turn;
use crate::telemetry;
use a2a::JsonRpcId;
use lk_agents_abi::Spawner;
use lk_agents_abi::a2a::auth::{AuthOperation, AuthPrincipal};
use lk_agents_abi::a2a::card::EndpointDescriptor;
use lk_agents_abi::a2a::door::{
    A2ADoor, DoorConfig, DoorError, DoorFrame, TextEndpoint, TextServing,
};
use lk_agents_abi::a2a::turn::TurnHost;
use lk_agents_abi::errors::HostError;
use lk_agents_abi::storage::{
    Storage as _, StorageError, StorageNamespace, TASK_TERMINAL, TaskState, Unapplied,
};
use lk_agents_abi::worker::http::EndpointExchange;
use lk_agents_core::a2a::auth::{authorize, first_message_scope};
use lk_agents_core::a2a::rpc::{self, Call, Request, TaskRef};
use lk_agents_core::a2a::wire;
use lk_agents_net::clock::unix_now_ms;
use lk_agents_net::env::{ProcessEnv, ProcessError};
use lk_agents_net::task::TaskSet;
use lk_agents_storage::storage::Namespace;
use lk_agents_storage::streams as task_streams;
use lk_agents_storage::thread::db::TaskQuery;
use lk_agents_storage::thread::schema::TaskRow;
use lk_agents_storage::{Thread, shortuuid};
use parking_lot::Mutex as BudgetMutex;
use std::any::Any;
use std::sync::Arc;
use stream::Sender;
use tokio::sync::{Mutex, mpsc};
use tokio_util::sync::CancellationToken;

// Dropping a response's observer leaves accepted work owned by the door.

const RESPONSE_CAPACITY: usize = 64;
/// How long a terminal task's open stream is watched for its turn's last events before a
/// subscription ends with the stored status.
const SETTLE: std::time::Duration = std::time::Duration::from_secs(5);
/// An SSE comment: a client ignores it, and writing it tells whether the client is still there.
const KEEP_ALIVE_COMMENT: &str = ": keep-alive\n\n";
/// How long a subscription without a cursor reads on to its stream's end before it begins with
/// the task as it stands, for a stream that grows as fast as it is read.
const SNAPSHOT_WAIT: std::time::Duration = std::time::Duration::from_secs(1);
/// How often a subscription to an open task looks again for a stream not created yet, for up to
/// `SETTLE`.
const CREATE_POLL: std::time::Duration = std::time::Duration::from_millis(100);

/// What a sent message's turn runs its handler in.
struct TurnCall<'a> {
    serving: TextServing,
    span: &'a mut telemetry::ScopedSpan<telemetry::A2aRequest>,
}
/// The transport's database frame ceiling also bounds one decoded door payload.
pub const MAX_PAYLOAD_BYTES: usize = 16 << 20;

pub struct Door {
    env: ProcessEnv,
    inner: Arc<Inner>,
    /// What the card publishes; its URL is the request's.
    endpoint: EndpointDescriptor,
    /// Accepted operations, which `aclose` waits out.
    tasks: Arc<TaskSet>,
    spawner: Arc<dyn Spawner>,
    admission: Admission,
}

struct Inner {
    server: Option<std::sync::Weak<dyn lk_agents_abi::worker::server_host::ServerConfiguration>>,
    /// The host's namespace, whose backend opens on first use.
    namespace: Arc<Namespace>,
    endpoint_name: String,
    partition_key: String,
    holder: String,
    host: Arc<console::Host>,
    options: lk_agents_core::a2a::TurnOptions,
    /// The namespace's A2A work, which counts this door's operations too.
    owner: Arc<TaskSet>,
    clock: Arc<dyn lk_agents_abi::Clock>,
    spawner: fn() -> Result<Arc<dyn Spawner>, ProcessError>,
    /// The runtime `spawner` resolved to when the door opened: tasks' streams are written on it.
    runtime: Arc<dyn Spawner>,
    tracer: telemetry::Tracer,
}

impl A2ADoor for Door {
    type Env = ProcessEnv;

    fn new(
        env: &ProcessEnv,
        storage: Arc<dyn StorageNamespace>,
        config: DoorConfig,
        host: Arc<dyn TurnHost>,
        server: Option<Arc<dyn lk_agents_abi::worker::server_host::ServerConfiguration>>,
    ) -> Result<Self, StorageError> {
        let storage: Arc<dyn Any + Send + Sync> = storage;
        let namespace = storage.downcast::<Namespace>().map_err(|_| {
            StorageError::Invalid("an A2A door needs this process's Storage".into())
        })?;
        let spawner = (env.spawner)().map_err(|error| {
            StorageError::Unavailable(Unapplied::local(format!("A2A runtime: {error}")))
        })?;
        lk_agents_core::a2a::card::agent_card(config.endpoint.clone())
            .map_err(|e| StorageError::Invalid(e.to_string()))?;
        if config.partition_key.is_empty() {
            return Err(StorageError::Invalid("an A2A door requires a partition_key".into()));
        }
        Ok(Self {
            env: env.clone(),
            inner: Arc::new(Inner {
                server: server.as_ref().map(Arc::downgrade),
                owner: namespace.a2a_tasks(),
                namespace,
                endpoint_name: config.endpoint.name.clone(),
                partition_key: config.partition_key,
                holder: config.holder,
                host: Arc::new(console::Host::new(host)),
                options: config.options,
                clock: env.clock.clone(),
                spawner: env.spawner,
                runtime: spawner.clone(),
                tracer: env.tracer.clone(),
            }),
            endpoint: config.endpoint,
            tasks: Arc::default(),
            spawner,
            admission: Admission::default(),
        })
    }

    fn max_payload_bytes(&self) -> usize {
        MAX_PAYLOAD_BYTES
    }

    async fn run_console(
        &self,
        connect_addr: String,
        endpoint_url: String,
        agent_name: String,
    ) -> Result<(), HostError> {
        console::run(self, connect_addr, endpoint_url, agent_name).await
    }

    async fn aclose(&self) {
        let clock = &*self.inner.clock;
        let deadline = clock.now().saturating_add(lk_agents_abi::HOST_TEARDOWN_TIMEOUT);
        if !self.tasks.wait_empty(clock, Some(deadline)).await {
            log::error!(target: lk_agents_abi::LOG_TARGET, "A2A door cleanup missed its deadline; runtime retains accepted operations");
        }
    }
}

impl TextEndpoint for Door {
    fn name(&self) -> &str {
        &self.endpoint.name
    }
    fn recovery_handler(
        &self,
        location: &str,
        project: &str,
        partition_key: &str,
    ) -> Option<Arc<dyn TurnHost>> {
        (self.inner.namespace.location() == location
            && self.inner.namespace.project_id() == project
            && self.inner.partition_key == partition_key)
            .then(|| self.inner.host.clone() as Arc<dyn TurnHost>)
    }

    fn serve(
        &self,
        cx: &telemetry::Cx,
        exchange: Arc<dyn EndpointExchange>,
        serving: TextServing,
    ) -> lk_agents_abi::BoxFuture<'_, Result<(), HostError>> {
        let cx = cx.clone();
        Box::pin(async move {
            let exchange: Arc<dyn Any + Send + Sync> = exchange;
            let exchange = exchange
                .downcast::<lk_agents_worker::http::Exchange>()
                .map_err(|_| HostError::new("expected the worker's HTTP exchange"))?;
            serve::serve(self, &*exchange, serving, cx).await
        })
    }
}

impl Door {
    /// One JSON-RPC request; `body_size` is what the request carried, past a body cut at the
    /// payload budget. Its `a2a_request` opens under `parent`, the exchange's `http_request`, or
    /// at the door's root.
    #[allow(clippy::too_many_arguments, reason = "one request's exchange")]
    pub async fn dispatch(
        &self,
        body: Vec<u8>,
        principal: AuthPrincipal,
        version: Option<String>,
        last_event_id: Option<String>,
        body_size: Option<usize>,
        host_context: Option<lk_agents_abi::HostRef>,
        parent: Option<telemetry::Cx>,
    ) -> Response {
        self.dispatch_serving(
            body,
            principal,
            version,
            last_event_id,
            body_size,
            TextServing { host_context, ..Default::default() },
            parent,
        )
    }

    #[allow(clippy::too_many_arguments, reason = "one request's exchange")]
    fn dispatch_serving(
        &self,
        body: Vec<u8>,
        principal: AuthPrincipal,
        version: Option<String>,
        last_event_id: Option<String>,
        body_size: Option<usize>,
        serving: TextServing,
        parent: Option<telemetry::Cx>,
    ) -> Response {
        let body_size = body_size.unwrap_or(body.len()).max(body.len());
        let admission = self.admission.try_exchange(body_size);
        let decoded = rpc::admit(
            &body,
            body_size,
            MAX_PAYLOAD_BYTES,
            admission.is_some(),
            version.as_deref(),
        );
        let streaming = decoded.as_ref().is_ok_and(Request::is_streaming);
        let (sender, receiver) = lk_agents_net::outbox::outbox(RESPONSE_CAPACITY);
        let cancel = CancellationToken::new();
        let request = match decoded {
            Ok(request) => request,
            Err(refusal) => {
                let sent =
                    sender.try_send(Ok(wire::frame(rpc::failure(refusal.id, refusal.error), None)));
                debug_assert!(sent, "a new response queue has room");
                return Response { streaming, receiver: Mutex::new(receiver), cancel };
            }
        };
        let inner = self.inner.clone();
        let ownership = self.inner.owner.track("a2a operation");
        self.tasks.spawn(&*self.spawner, "a2a operation", async move {
            let _ownership = ownership;
            let _admission = admission;
            let id = request.id.clone();
            if let Err(error) =
                inner.execute(request, principal, last_event_id, sender.clone(), serving, parent).await
                && !sender.try_send(match error {
                    DoorError::Storage(error) => Ok(rpc::storage_failure(id, &error)),
                    auth => Err(auth),
                })
            {
                log::warn!(target: lk_agents_abi::LOG_TARGET, capacity = RESPONSE_CAPACITY; "A2A response queue full while reporting a request failure");
            }
        });
        Response { streaming, receiver: Mutex::new(receiver), cancel }
    }
}

pub struct Response {
    streaming: bool,
    receiver: Mutex<mpsc::Receiver<Result<DoorFrame, DoorError>>>,
    cancel: CancellationToken,
}

impl Response {
    pub fn streaming(&self) -> bool {
        self.streaming
    }
    pub async fn next(&self) -> Result<Option<DoorFrame>, DoorError> {
        let mut receiver = self.receiver.lock().await;
        tokio::select! {
            _ = self.cancel.cancelled() => Ok(None),
            item = receiver.recv() => item.transpose(),
        }
    }
    pub async fn aclose(&self) {
        self.cancel.cancel();
        self.receiver.lock().await.close();
    }
}

impl Drop for Response {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

impl Inner {
    async fn thread(
        &self,
        principal: &AuthPrincipal,
        id: &str,
        operation: AuthOperation,
    ) -> Result<Thread, DoorError> {
        let storage = self.namespace.storage().await?;
        let info = storage.get_thread(id).await?;
        authorize(principal, operation, id, Some(&info.scope))?;
        Ok(storage.open(id).await?)
    }

    async fn execute(
        &self,
        request: Request,
        principal: AuthPrincipal,
        last_event_id: Option<String>,
        sender: Sender,
        serving: TextServing,
        parent: Option<telemetry::Cx>,
    ) -> Result<(), DoorError> {
        let id = request.id;
        let frame = match request.call {
            Call::Send { message, history_length, streaming } => {
                let parent = parent.unwrap_or_else(|| self.tracer.root());
                let mut span = telemetry::start(
                    &parent,
                    telemetry::A2aRequest {
                        operation: telemetry::GenAiOperation::InvokeAgent,
                        agent_name: self.endpoint_name.clone(),
                        task_id: message.task_id.clone().unwrap_or_default(),
                    },
                );
                span.set_channel(&lk_agents_core::a2a::policy::channel_of(&message));
                let call = TurnCall { serving, span: &mut span };
                let sent =
                    self.send(id, &principal, message, history_length, streaming, &sender, call);
                let sent = sent.await;
                telemetry::end(span, sent.as_ref().map(|_| ()));
                let frames = sent?;
                for frame in frames {
                    sender.send(Ok(frame)).await;
                }
                return Ok(());
            }
            Call::Subscribe { task, offset } => {
                // A reconnecting EventSource names where it stopped in `Last-Event-ID`.
                let offset = offset.or(last_event_id);
                return self.subscribe(id, &principal, &task, offset, &sender).await;
            }
            Call::Get { task, history_length } => {
                let thread = self.thread(&principal, &task.context_id, AuthOperation::Read).await?;
                let row = thread.task(&task.id).await;
                thread.close().await;
                rpc::got(id, &task, row?.as_ref(), history_length)
            }
            Call::List(query) => {
                let thread =
                    self.thread(&principal, &query.context_id, AuthOperation::Read).await?;
                let page = thread
                    .list_tasks(&TaskQuery {
                        status: query.status,
                        updated_after: query.updated_after,
                        page_size: query.page_size,
                        page_token: query.page_token.clone(),
                        ..TaskQuery::default()
                    })
                    .await;
                thread.close().await;
                let page = page?;
                let (token, size, total) = (page.next_page_token, page.page_size, page.total_size);
                rpc::listed(id, &query, &page.tasks, token, size, total)
            }
            Call::Cancel { task, reason } => {
                let thread =
                    self.thread(&principal, &task.context_id, AuthOperation::Write).await?;
                let after = self.cancel(&thread, &task, reason).await;
                thread.close().await;
                rpc::canceled(id, &task, after?.as_ref())
            }
        };
        sender.send(Ok(frame)).await;
        Ok(())
    }

    /// `SubscribeToTask`: the task's events after `offset`, as its stream keeps them, each with
    /// its cursor; without one, as A2A asks, the task as it stands, its stream up to now folded
    /// into one task at the cursor of its last event. Then the events it publishes later, until its terminal
    /// status closes the stream, it waits on a question at the stream's end, or the observer
    /// leaves. A task that kept no stream, or a door whose tasks keep none, answers that
    /// subscriptions are unsupported.
    ///
    /// The stream is not the only way a task ends: a cancel, a lost worker or a failed turn ends
    /// it without closing the stream, and a stream that failed a write is closed early. A question
    /// leaves it open for the answer's turn. So a read that waits out its long-poll with nothing
    /// new, or ends at a question, looks at the task, and a subscription that ends without having
    /// sent the status it ends at sends the task's status as stored, without a cursor. A turn
    /// stores its terminal status before its last events reach the stream, so a terminal task
    /// whose stream is open ends the subscription only once [`SETTLE`] passes with nothing new.
    async fn subscribe(
        &self,
        id: JsonRpcId,
        principal: &AuthPrincipal,
        task: &TaskRef,
        offset: Option<String>,
        sender: &Sender,
    ) -> Result<(), DoorError> {
        let Some(streams) = self.namespace.task_streams().await? else {
            sender.send(Ok(rpc::subscription_unsupported(id))).await;
            return Ok(());
        };
        // The thread's read grant covers its tasks; the task must be the thread's, so a stream
        // is read only through the thread it belongs to.
        let Some(found) = self.task_row(principal, task).await? else {
            sender.send(Ok(rpc::got(id, task, None, None))).await;
            return Ok(());
        };
        // A task's row is stored before its stream's first event: an open task whose stream is
        // not there yet may still be creating it.
        let creating = !found.terminal();
        let created_by = self.clock.now().saturating_add(SETTLE);
        // Without a cursor, the first event is the task as it stands: the stream up to its end,
        // folded, sent with the cursor of its last event, so what follows is what came after.
        let mut snapshot = offset.is_none();
        let mut offset = offset.unwrap_or_else(|| task_streams::START.to_owned());
        // What the stream holds last, up to where this subscription reads: from a cursor, the
        // record there. A task waits on a question only while that is the question: events after
        // it are its answer's turn, running while the task's row still says it waits.
        let mut at = Last::Other;
        if !found.terminal()
            && let Some(before) = previous(&offset)
            && let Ok(batch) = streams.read(&task.id, &before, false).await
            && let Some((cursor, record)) = batch.records.first()
            && cursor == &offset
        {
            at = stream::last_of(record);
        }
        // A task that ended, or waits on the question the stream ends at, is read through, not
        // waited on: its turn's last events, if still on their way, are what `settled` waits for,
        // and a reader resuming at the question gets it at once. Otherwise the stream is waited
        // on.
        let waits = |state: TaskState, at: &Last| {
            state.is_terminal()
                || (state == TaskState::InputRequired && matches!(at, Last::Question(_)))
        };
        let mut live = !waits(found.status, &at);
        // What the last event this subscription sent was.
        let mut last = Last::Other;
        // Whether the response has begun. Until it has, a read does not wait: a refusal, a bad
        // offset or a stream that never appears is answered as an error before any event.
        let mut started = false;
        loop {
            let batch = tokio::select! {
                () = sender.closed() => return Ok(()),
                batch = streams.read(&task.id, &offset, live && started) => batch,
            };
            let batch = match batch {
                Ok(batch) => batch,
                Err(StorageError::NotFound(_)) if creating && self.clock.now() < created_by => {
                    let poll = self.clock.now().saturating_add(CREATE_POLL).min(created_by);
                    tokio::select! {
                        () = sender.closed() => return Ok(()),
                        () = self.clock.wait_until(poll) => continue,
                    }
                }
                Err(StorageError::NotFound(_)) => {
                    sender.send(Ok(rpc::subscription_unsupported(id))).await;
                    return Ok(());
                }
                Err(StorageError::Invalid(why)) => {
                    let error = rpc::rpc_error(a2a::error_code::INVALID_PARAMS, why);
                    sender.send(Ok(wire::frame(rpc::failure(id, error), None))).await;
                    return Ok(());
                }
                Err(error) => return Err(error.into()),
            };
            let idle = batch.records.is_empty();
            if snapshot && !idle {
                snapshot = false;
                offset = batch.next;
                let records = batch.records;
                let (ended, stored) = self
                    .begin_with_task(
                        &id,
                        principal,
                        task,
                        &streams,
                        records,
                        batch.closed,
                        &mut offset,
                        &mut last,
                        sender,
                    )
                    .await?;
                if ended {
                    return Ok(());
                }
                at = last.clone();
                started = true;
                if let Some(state) = stored {
                    live = !waits(state, &at);
                }
                continue;
            }
            for (cursor, record) in batch.records {
                last = stream::last_of(&record);
                at = last.clone();
                sender.send(Ok(wire::success(id.clone(), record, Some(&cursor)))).await;
                started = true;
            }
            // Nothing yet: the response begins with a keep-alive, so the caller has its head
            // while the stream is waited on, or a terminal task's last events are settled for.
            if !started && idle && !batch.closed {
                let comment = DoorFrame {
                    json: String::new(),
                    sse: KEEP_ALIVE_COMMENT.into(),
                    is_error: false,
                };
                sender.send(Ok(comment)).await;
                started = true;
            }
            offset = batch.next;
            let row = if batch.closed || idle || matches!(at, Last::Question(_)) {
                self.task_row(principal, task).await?
            } else {
                None
            };
            let stored = row.as_ref().map(|row| row.status);
            let terminal = stored.is_some_and(TaskState::is_terminal);
            // Waiting on the question the stream ends at: not on one its answer's turn follows.
            let questioned =
                stored == Some(TaskState::InputRequired) && matches!(at, Last::Question(_));
            if let Some(state) = stored {
                live = !waits(state, &at);
            }
            // A terminal or waiting task ends the subscription once nothing follows in the
            // stream: its last events may still be on their way, and an earlier question,
            // replayed, is followed by its answer's turn.
            let settled = batch.closed
                || !(terminal || questioned)
                || self.settled(&streams, &task.id, &offset, terminal).await;
            if batch.closed || ((terminal || questioned) && settled) {
                // Whether the last event sent was the status it ends at. A stream closed under a
                // task that neither ended nor waits says nothing current: its stored status does.
                // A question is the task's only if it is the one stored: an answer's turn may
                // have asked another, not yet in the stream.
                let told = if terminal {
                    last == Last::Terminal
                } else if questioned {
                    let stored = row.as_ref().and_then(|row| row.data.status_message.as_ref());
                    matches!(&last, Last::Question(Some(asked)) if stored.is_some_and(|m| &m.message_id == asked))
                } else {
                    false
                };
                if let Some(row) = row.filter(|_| !told) {
                    // Without a cursor, nothing sent yet: the subscription is still owed the task
                    // as it stands, as it is stored, the stream having nothing to say.
                    let last = if (terminal || questioned) && !snapshot {
                        wire::final_status(&row, &task.context_id)
                    } else {
                        a2a::StreamResponse::Task(wire::task(&row, &task.context_id, Some(0), true))
                    };
                    sender.send(Ok(wire::success(id, last, None))).await;
                }
                return Ok(());
            }
        }
    }

    /// Begins a subscription without a cursor with the task as it stands, as A2A asks: `records`,
    /// the stream as its first read found it, folded into one task, sent with the cursor of the
    /// last; later records follow as events. The stream is not the only word on the task: a
    /// task that ended without its stream saying so (a cancel, a lost worker, a failed turn), or
    /// that waits on a question the stream lacks, or whose stream was closed early at a gap,
    /// takes its stored status. One that ended has its turn's last events, still on their way,
    /// waited for through [`SETTLE`] and folded in first. Nothing follows a task that ended or a
    /// closed stream, so the subscription ends there. Whether it ended, and the task's stored
    /// state.
    #[allow(clippy::too_many_arguments, reason = "the subscription's state it carries on with")]
    async fn begin_with_task(
        &self,
        id: &JsonRpcId,
        principal: &AuthPrincipal,
        task: &TaskRef,
        streams: &task_streams::TaskStreams,
        records: Vec<(String, serde_json::Value)>,
        mut closed: bool,
        offset: &mut String,
        last: &mut Last,
        sender: &Sender,
    ) -> Result<(bool, Option<TaskState>), DoorError> {
        let mut folded = None;
        let mut tail = None;
        let mut fold = |records: Vec<(String, serde_json::Value)>, last: &mut Last| {
            for (cursor, record) in records {
                *last = stream::last_of(&record);
                if let Ok(event) = serde_json::from_value(record) {
                    wire::fold(&mut folded, event);
                }
                tail = Some(cursor);
            }
        };
        fold(records, last);
        // The rest of the stream as it stands, read on without waiting: a long one is more than
        // one read. One that grows as fast as it is read is caught up with for `SNAPSHOT_WAIT`
        // at most, so the subscription begins; what it did not fold follows as events.
        let by = self.clock.now().saturating_add(SNAPSHOT_WAIT);
        while !closed && self.clock.now() < by {
            let batch = streams.read(&task.id, offset, false).await?;
            closed = batch.closed;
            *offset = batch.next;
            if batch.records.is_empty() {
                break;
            }
            fold(batch.records, last);
        }
        let row = self.task_row(principal, task).await?;
        let ended = row.as_ref().is_some_and(TaskRow::terminal);
        if ended && *last != Last::Terminal && !closed {
            let comment =
                DoorFrame { json: String::new(), sse: KEEP_ALIVE_COMMENT.into(), is_error: false };
            sender.send(Ok(comment)).await;
            while !closed {
                let read = streams.read(&task.id, offset, true);
                match lk_agents_abi::timeout(&*self.clock, SETTLE, read).await {
                    Ok(Ok(batch)) if !batch.records.is_empty() || batch.closed => {
                        closed = batch.closed;
                        *offset = batch.next;
                        fold(batch.records, last);
                    }
                    Ok(Err(error)) => return Err(error.into()),
                    // Nothing more within it: the row has the rest.
                    _ => break,
                }
            }
        }
        let Some(row) = row else {
            sender.send(Ok(rpc::got(id.clone(), task, None, None))).await;
            return Ok((true, None));
        };
        let mut now = folded.unwrap_or_else(|| wire::task(&row, &task.context_id, Some(0), true));
        let stored = wire::task(&row, &task.context_id, Some(0), true);
        let asked = row.data.status_message.as_ref().map(|message| &message.message_id);
        if ended && *last != Last::Terminal {
            // Its output too, when the stream lacks it: one closed at a gap ends before it.
            if stored.artifacts.as_ref().is_some_and(|artifacts| !artifacts.is_empty()) {
                now.artifacts = stored.artifacts;
            }
            if stored.metadata.is_some() {
                now.metadata = stored.metadata;
            }
            now.status = stored.status;
            *last = Last::Terminal;
        } else if closed {
            // Closed early, at a gap: nothing follows, and the row has what came after it.
            now.status = stored.status;
        } else if row.status == TaskState::InputRequired
            && matches!(&*last, Last::Question(question) if question.as_ref() != asked)
        {
            *last = Last::Question(asked.cloned());
            now.status = stored.status;
        } else if now.status.state == a2a::TaskState::Submitted && row.status == TaskState::Working
        {
            // A turn that streams its answer without progress says nothing after it was
            // submitted: the row has it working.
            now.status = stored.status;
        }
        let event = a2a::StreamResponse::Task(now);
        sender.send(Ok(wire::success(id.clone(), event, tail.as_deref()))).await;
        Ok((ended || closed, Some(row.status)))
    }

    /// Whether `task_id`'s stream has nothing after `offset`: now, for a question; for a
    /// terminal task, through [`SETTLE`], so a turn's last events reach it first. A read that
    /// fails is not settled: the next long-poll reports its error.
    async fn settled(
        &self,
        streams: &task_streams::TaskStreams,
        task_id: &str,
        offset: &str,
        terminal: bool,
    ) -> bool {
        let after = if terminal {
            match lk_agents_abi::timeout(&*self.clock, SETTLE, streams.read(task_id, offset, true))
                .await
            {
                Ok(after) => after,
                // Nothing came within it.
                Err(_) => return true,
            }
        } else {
            streams.read(task_id, offset, false).await
        };
        match after {
            Ok(after) => after.records.is_empty() && !after.closed,
            Err(error) => {
                log::debug!(target: lk_agents_abi::LOG_TARGET, taskId = task_id, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "A2A task stream look-ahead failed");
                false
            }
        }
    }

    /// `task`'s row, read through its thread under the caller's read grant; `None` when the
    /// thread has no such task.
    async fn task_row(
        &self,
        principal: &AuthPrincipal,
        task: &TaskRef,
    ) -> Result<Option<TaskRow>, DoorError> {
        let thread = self.thread(principal, &task.context_id, AuthOperation::Read).await?;
        let row = thread.task(&task.id).await;
        thread.close().await;
        Ok(row?)
    }

    /// The row after a client's cancel; a terminal row stays as it is.
    async fn cancel(
        &self,
        thread: &Thread,
        task: &TaskRef,
        reason: Option<String>,
    ) -> Result<Option<TaskRow>, StorageError> {
        let Some(row) = thread.task(&task.id).await? else { return Ok(None) };
        match rpc::cancellation(&row, reason) {
            Some(metadata) => {
                thread.partition(&row.partition_key).cancel_task(&task.id, metadata).await
            }
            None => Ok(Some(row)),
        }
    }

    /// Worker and JSON-RPC IDs can change between deliveries. The storage backend
    /// scopes the key to the project and authorized thread scope.
    fn first_message_key(&self, serving: &TextServing, caller: &str, message_id: &str) -> String {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        for field in [
            self.namespace.project_id().as_str(),
            &serving.agent_name,
            &serving.deployment,
            &self.endpoint_name,
            &self.partition_key,
            caller,
            message_id,
        ] {
            hash.update((field.len() as u64).to_be_bytes());
            hash.update(field.as_bytes());
        }
        format!("{:x}", hash.finalize())
    }

    /// A named thread must exist. A first message creates or recovers its own thread.
    async fn context(
        &self,
        principal: &AuthPrincipal,
        message: &a2a::Message,
        serving: &TextServing,
    ) -> Result<Option<String>, DoorError> {
        let (id, scope) = match message.context_id.as_deref() {
            None => {
                let scope = first_message_scope(principal)?;
                let key = self.first_message_key(serving, &principal.identity, &message.message_id);
                let info = self.namespace.resolve_thread(scope, &key).await?;
                (info.thread_id, Some(info.scope))
            }
            Some(context) => match self.namespace.storage().await?.get_thread(context).await {
                Ok(info) => (context.to_owned(), Some(info.scope)),
                Err(StorageError::NotFound(_)) => (context.to_owned(), None),
                Err(error) => return Err(error.into()),
            },
        };
        authorize(principal, AuthOperation::Write, &id, scope.as_deref())?;
        Ok(scope.is_some().then_some(id))
    }

    #[allow(clippy::too_many_arguments, reason = "one request's exchange")]
    async fn send(
        &self,
        id: JsonRpcId,
        principal: &AuthPrincipal,
        mut message: a2a::Message,
        history: Option<usize>,
        streaming: bool,
        sender: &Sender,
        call: TurnCall<'_>,
    ) -> Result<Vec<DoorFrame>, DoorError> {
        let context = match self.context(principal, &message, &call.serving).await? {
            Some(context) => context,
            None => {
                let unknown = message.context_id.unwrap_or_default();
                let row = rpc::unknown_thread_task(
                    &shortuuid("AST_"),
                    &self.partition_key,
                    unix_now_ms(),
                    shortuuid("msg_"),
                );
                return Ok(rpc::unpersisted(id, &row, &unknown, streaming, history));
            }
        };
        // The turn's entry: the request's span is in the thread storage resolved.
        call.span.set_thread(&context);
        let target = lk_agents_abi::a2a::remote::DelegationPartition {
            storage_location: lk_agents_abi::storage::Storage::location(&*self.namespace),
            storage_project: lk_agents_abi::storage::Storage::project_id(&*self.namespace),
            thread_id: context.clone(),
            partition_key: self.partition_key.clone(),
        };
        let metadata = message
            .metadata
            .as_ref()
            .map(|metadata| {
                metadata.iter().map(|(key, value)| (key.clone(), value.clone())).collect()
            })
            .unwrap_or_default();
        lk_agents_core::delegation::remote::validate_partition_delegation(&metadata, &target)?;
        message.context_id = Some(context.clone());
        let thread = self.namespace.storage().await?.open(&context).await?;
        // A continuation's task, and the id of the stored question it answers.
        let (continuing, asked) = match message.task_id.clone() {
            None => (None, None),
            Some(task_id) => {
                let task = TaskRef { id: task_id, context_id: context.clone() };
                let row = thread.task(&task.id).await?;
                let asked = row
                    .as_ref()
                    .and_then(|row| row.data.status_message.as_ref())
                    .map(|message| message.message_id.clone());
                match rpc::follow_up(id.clone(), &task, row.as_ref(), &self.partition_key) {
                    Ok(continuing) => (continuing, asked),
                    Err(refused) => {
                        // a resend of an admitted message still gets its task's saved result
                        let receipt = thread
                            .partition(&self.partition_key)
                            .task_for_message(&message.message_id)
                            .await?;
                        let admitted = receipt.is_some_and(|row| {
                            row.data.history.iter().any(|sent| {
                                sent.message_id == message.message_id
                                    && sent.task_id == message.task_id
                            })
                        });
                        if !admitted {
                            thread.close().await;
                            return Ok(vec![refused]);
                        }
                        (None, None)
                    }
                }
            }
        };
        let streams = match self.namespace.task_streams().await {
            Ok(streams) => streams,
            Err(error) => {
                thread.close().await;
                return Err(error.into());
            }
        };
        let publisher = Arc::new(stream::Publisher::new(
            id.clone(),
            context.clone(),
            continuing,
            streaming.then_some(sender.clone()),
            streams.map(|streams| stream::Keeping {
                asked,
                message_id: message.message_id.clone(),
                streams,
                spawner: &*self.runtime,
                owner: &self.owner,
                clock: self.clock.clone(),
            }),
        ));
        let turn = Turn {
            server: self.server.clone(),
            namespace: Some(self.namespace.clone()),
            endpoint: Some(self.endpoint_name.clone()),
            publisher: Some(publisher.clone()),
            host_context: call.serving.host_context,
            span: call.span.cx().span(),
            cancels: self.owner.clone(),
            ..Turn::new(
                thread.clone(),
                &self.holder,
                &self.partition_key,
                self.host.clone(),
                self.clock.clone(),
                self.spawner,
                self.options.clone(),
            )
        };
        let target = message.task_id.clone();
        let result = turn.run_message(message, None).await;
        // the task ended while its message was admitted, so the refusal names its state
        let refused = match (&result, target) {
            (Err(StorageError::Invalid(reason)), Some(task_id)) if reason == TASK_TERMINAL => {
                let task = TaskRef { id: task_id, context_id: context.clone() };
                thread.task(&task.id).await.ok().and_then(|row| {
                    rpc::follow_up(id.clone(), &task, row.as_ref(), &self.partition_key).err()
                })
            }
            _ => None,
        };
        thread.close().await;
        match result {
            Ok(result) => {
                publisher.finish(&result).await;
                let answer = rpc::sent(id, &result.task, &context, history);
                Ok(if streaming { Vec::new() } else { vec![answer] })
            }
            Err(error) => {
                // Its error follows the events it published.
                publisher.flush().await;
                refused.map_or_else(|| Err(error.into()), |refused| Ok(vec![refused]))
            }
        }
    }
}

/// The cursor before `cursor`: offsets are fixed-width record counts. `None` for the start, or
/// a cursor not of that form.
fn previous(cursor: &str) -> Option<String> {
    let before = cursor.parse::<u64>().ok()?.checked_sub(1)?;
    Some(format!("{before:0width$}", width = cursor.len()))
}

/// What a stream record is, as a subscription tells events apart.
#[derive(Clone, PartialEq)]
enum Last {
    /// A terminal status.
    Terminal,
    /// A question: input or auth required, with its status message's id.
    Question(Option<String>),
    /// Anything else, or nothing yet.
    Other,
}

#[derive(Default)]
struct Budget {
    handlers: usize,
    bytes: usize,
}

#[derive(Clone)]
struct Admission {
    budget: Arc<BudgetMutex<Budget>>,
    max_handlers: usize,
    max_bytes: usize,
}

impl Default for Admission {
    fn default() -> Self {
        Self { budget: Arc::default(), max_handlers: 256, max_bytes: 512 << 20 }
    }
}

impl Admission {
    fn try_exchange(&self, bytes: usize) -> Option<Reservation> {
        let mut budget = self.budget.lock();
        let total = budget.bytes.checked_add(bytes)?;
        if budget.handlers >= self.max_handlers || total > self.max_bytes {
            return None;
        }
        budget.handlers += 1;
        budget.bytes = total;
        Some(Reservation { budget: self.budget.clone(), bytes })
    }
}

struct Reservation {
    budget: Arc<BudgetMutex<Budget>>,
    bytes: usize,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut budget = self.budget.lock();
        budget.bytes -= self.bytes;
        budget.handlers -= 1;
    }
}

#[cfg(test)]
#[path = "door_tests.rs"]
mod tests;
