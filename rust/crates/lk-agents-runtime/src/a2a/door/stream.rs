use a2a::{JsonRpcId, StreamResponse};
use lk_agents_abi::a2a::door::{DoorError, DoorFrame};
use lk_agents_abi::a2a::turn::TurnEvent;
use lk_agents_abi::errors::HostError;
use lk_agents_abi::{Clock, Spawner, Ts};
use lk_agents_core::a2a::wire::{self, Delivery, Publication};
use lk_agents_net::clock::unix_now_ms;
use lk_agents_net::task::TaskSet;
use lk_agents_storage::shortuuid;
use lk_agents_storage::streams::{StreamWriter, TaskStreams};
use lk_agents_storage::thread::schema::TaskRow;
use parking_lot::Mutex;
use serde::Deserialize as _;
use std::sync::{Arc, Weak};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};

/// A response's frames; a client that stopped reading needs none of them.
pub type Sender = lk_agents_net::outbox::Outbox<Result<DoorFrame, DoorError>>;

/// The most events one append carries.
const BATCH: usize = 256;
/// The writer's queue holds this many events before a publishing turn waits for it to take
/// some: an append slow but successful paces the turn rather than growing the queue.
const BACKLOG: usize = 4 * BATCH;
/// How long the stream's writer waits, in all, on an observer that stays behind, before it is
/// detached as one that cannot keep up: the stream is written no slower than that.
const ROOM_WAIT: Duration = Duration::from_secs(5);

/// Where a publisher keeps its task's events: in the namespace's streams, by a writer of the
/// owner's set on the runtime, waiting on the injected clock.
pub struct Keeping<'a> {
    /// For a continuation, the id of the stored question's status message it answers.
    pub asked: Option<String>,
    /// The id of the message the publisher answers: only the task it received, or the task
    /// whose question it answers, is this publisher's to keep.
    pub message_id: String,
    pub streams: TaskStreams,
    pub spawner: &'a dyn Spawner,
    pub owner: &'a Arc<TaskSet>,
    pub clock: Arc<dyn Clock>,
}

/// Each request has a unique receipt, even when it continues another task.
#[derive(Default)]
pub(super) struct Observers(parking_lot::Mutex<std::collections::HashMap<String, Weak<Publisher>>>);

pub struct Publisher {
    observers: Option<(Arc<Observers>, String)>,
    request_id: JsonRpcId,
    context: String,
    /// The task a continuation names, announced in place of its receipt.
    continuing: Option<String>,
    /// A named request may refer to a running task without continuing a question.
    requested: Option<String>,
    /// Held only between awaits: events are published and queued under it, in order.
    shared: Arc<Mutex<Shared>>,
    /// The writer of the task's durable stream; `None` when tasks keep none, and events go
    /// straight to their observer.
    writer: Option<mpsc::UnboundedSender<Job>>,
    /// The writer's queue's free places, in events (`BACKLOG`). An event is queued under
    /// `shared`, which cannot wait, so one queued without a place is waited for after it: the
    /// queue holds at most `BACKLOG` and the events of the publications in progress.
    places: Arc<tokio::sync::Semaphore>,
    /// The id of the message it answers, when it keeps a stream.
    message_id: Option<String>,
}

struct Shared {
    publication: Publication,
    observer: Option<Sender>,
    unary: Option<(Sender, Option<usize>)>,
    /// The message was received for a task of its own, or answers its task's question, so its
    /// events go in the task's stream. A resent message's answer is the original's, already kept
    /// there, and a message joining a task another turn runs is that turn's to keep: theirs go
    /// only to their observer.
    kept: bool,
    finished: bool,
    last_question: Option<String>,
}

impl Shared {
    fn finish(&mut self, reply: Option<(Sender, DoorFrame)>) {
        self.observer.take();
        if let Some((sender, frame)) = reply {
            sender.try_send(Ok(frame));
        }
    }
}

/// What the stream's writer is given, in order.
enum Job {
    Event(Box<Queued>),
    /// Told once everything queued before it was sent.
    Flush(oneshot::Sender<()>),
    /// Close this response after its final events, without blocking the lease owner.
    Finish(Option<(Sender, DoorFrame)>),
}

/// An event waiting for its stream: its observer gets it once it is kept.
struct Queued {
    event: StreamResponse,
    task_id: String,
    /// The task's terminal status: the stream closes after it.
    close: bool,
    /// A source-owned exact output: refused, not kept, once its observer left.
    exact: bool,
    /// Told once the event was sent: whether its observer took it.
    sent: Option<oneshot::Sender<bool>>,
}

impl Queued {
    fn event(task_id: &str, event: StreamResponse, close: bool) -> Self {
        Self { event, task_id: task_id.to_owned(), close, exact: false, sent: None }
    }
}

/// Where a publisher's events are kept for a resubscribing reader.
enum TaskStream {
    /// The first event opens the stream. A continuation can follow consecutive questions
    /// but must stop at any intervening event.
    Ready(TaskStreams, Option<Option<String>>),
    /// The next append must claim this cursor after asking or continuing a question.
    Open(TaskStreams, Box<StreamWriter>, Option<String>),
    /// Closed with the task's terminal status: nothing follows.
    Closed,
    /// An append failed, and may or may not have applied. The stream is closed in its place, so
    /// no writer, this one or a continuation's, appends after the gap, and a reader ends at it
    /// with the task's stored status. Its observer still gets every event, without a cursor.
    Failed,
}

impl Drop for Publisher {
    fn drop(&mut self) {
        if let Some((observers, id)) = &self.observers {
            observers.0.lock().remove(id);
        }
    }
}

impl Publisher {
    pub(super) fn register(
        mut self,
        observers: Arc<Observers>,
        id: String,
        requested: Option<String>,
    ) -> Arc<Self> {
        self.requested = requested;
        self.observers = Some((observers.clone(), id.clone()));
        let publisher = Arc::new(self);
        observers.0.lock().insert(id, Arc::downgrade(&publisher));
        publisher
    }

    pub(crate) fn for_receipt(self: &Arc<Self>, id: &str) -> Option<Arc<Self>> {
        let Some((observers, own)) = &self.observers else { return Some(self.clone()) };
        if id == own {
            return Some(self.clone());
        }
        let peer = observers.0.lock().get(id).and_then(Weak::upgrade);
        peer.filter(|peer| peer.context == self.context)
    }

    /// With `streams`, a writer of the owner's set keeps each event in the task's stream before
    /// its observer gets it, batching what is published while an append is in flight; the turn
    /// waits for an append only once `BACKLOG` events are queued behind it.
    pub fn new(
        request_id: JsonRpcId,
        context: String,
        continuing: Option<String>,
        sender: Option<Sender>,
        keeping: Option<Keeping<'_>>,
    ) -> Self {
        let shared = Arc::new(Mutex::new(Shared {
            publication: Publication::new(shortuuid("art_")),
            observer: sender,
            unary: None,
            kept: false,
            finished: false,
            last_question: None,
        }));
        let message_id = keeping.as_ref().map(|keeping| keeping.message_id.clone());
        let places = Arc::new(tokio::sync::Semaphore::new(BACKLOG));
        let writer =
            keeping.and_then(|Keeping { streams, spawner, owner, clock, asked, .. }| {
                // Bounded by `places`: see there.
                let (writer, queue) = mpsc::unbounded_channel();
                let work = write(
                    TaskStream::Ready(streams, continuing.is_some().then_some(asked)),
                    context.clone(),
                    request_id.clone(),
                    shared.clone(),
                    queue,
                    places.clone(),
                    clock,
                );
                owner.try_spawn(spawner, "a2a task stream", work).then_some(writer)
            });
        Self {
            observers: None,
            requested: continuing.clone(),
            request_id,
            context,
            continuing,
            shared,
            writer,
            places,
            message_id,
        }
    }

    /// Hands `queued` to the stream's writer, or straight to the observer when it is not kept.
    /// Whether it was queued without a place in the writer's queue, to wait for once `shared`
    /// is released.
    fn queue(&self, shared: &mut Shared, queued: Queued) -> bool {
        let queued = match &self.writer {
            Some(writer) if shared.kept => match writer.send(Job::Event(Box::new(queued))) {
                Ok(()) => return self.places.try_acquire().map(|place| place.forget()).is_err(),
                // The writer's set was cancelled: the event is sent without a cursor.
                Err(mpsc::error::SendError(Job::Event(queued))) => *queued,
                Err(mpsc::error::SendError(Job::Flush(_) | Job::Finish(_))) => return false,
            },
            _ => queued,
        };
        let taken = deliver(shared, &self.request_id, queued.event, None, queued.exact, false);
        if let Some(sent) = queued.sent {
            let _ = sent.send(taken);
        }
        false
    }

    /// Until the writer took enough to make `owed` places, or stopped.
    async fn wait_room(&self, owed: usize) {
        let Some(writer) = self.writer.as_ref().filter(|_| owed > 0) else { return };
        let owed = u32::try_from(owed).unwrap_or(u32::MAX);
        tokio::select! {
            places = self.places.acquire_many(owed) => {
                if let Ok(places) = places {
                    places.forget();
                }
            }
            () = writer.closed() => {}
        }
    }

    /// Until every event published so far was sent: a turn that fails reports its error after
    /// its events, as one that ends reports its final status.
    pub async fn flush(&self) {
        let Some(writer) = &self.writer else { return };
        let (done, flushed) = oneshot::channel();
        if writer.send(Job::Flush(done)).is_ok() && flushed.await.is_err() {
            log::warn!(target: lk_agents_abi::LOG_TARGET, "A2A task stream writer stopped before sending its events");
        }
    }

    pub(super) fn unary(&self, sender: Sender, history: Option<usize>) {
        self.shared.lock().unary = Some((sender, history));
    }

    pub(super) fn take_reply(&self) -> Option<Sender> {
        let mut shared = self.shared.lock();
        if shared.finished {
            return None;
        }
        shared.observer.take().or_else(|| shared.unary.take().map(|(sender, _)| sender))
    }

    /// The returned answer can repeat a settlement already published at commit.
    pub fn finish(&self, task: &TaskRow, overtaken: bool) {
        let mut shared = self.shared.lock();
        if !shared.finished {
            self.publish(&mut shared, task, overtaken);
        }
    }

    /// Sibling tools can settle the same task after a question ended this response.
    pub async fn committed(&self, task: &TaskRow, overtaken: bool) {
        self.announce_registered(&task.task_id).await;
        let mut shared = self.shared.lock();
        if shared.finished {
            // The peer can observe this same row by polling before the commit returns.
            let Some(previous) = &shared.last_question else { return };
            if !shared.kept
                || self.writer.is_none()
                || (task.status == lk_agents_abi::storage::TaskState::InputRequired
                    && task.data.status_message.as_ref().is_some_and(|m| &m.message_id == previous))
            {
                return;
            }
        }
        self.publish(&mut shared, task, overtaken);
    }

    fn publish(&self, shared: &mut Shared, task: &TaskRow, overtaken: bool) {
        shared.last_question = if task.status == lk_agents_abi::storage::TaskState::InputRequired {
            task.data.status_message.as_ref().map(|m| m.message_id.clone())
        } else {
            None
        };
        let events = shared.publication.finish_task(task, overtaken, &self.context, unix_now_ms());
        let count = events.len();
        for (index, event) in events.into_iter().enumerate() {
            let close = task.status.is_terminal() && index + 1 == count;
            self.queue(shared, Queued::event(&task.task_id, event, close));
        }
        if shared.finished {
            return;
        }
        shared.finished = true;
        let reply = shared.unary.take().map(|(sender, history)| {
            (sender, super::rpc::sent(self.request_id.clone(), task, &self.context, history))
        });
        if let Some(writer) = &self.writer
            && shared.kept
        {
            if let Err(mpsc::error::SendError(Job::Finish(reply))) = writer.send(Job::Finish(reply))
            {
                shared.finish(reply);
            }
        } else {
            shared.finish(reply);
        }
    }

    /// The message's task is durable, before admission waits or application work.
    pub async fn accepted(&self, task: &TaskRow) {
        let task_id = self.continuing.as_deref().unwrap_or(&task.task_id);
        let own = task.message_id.is_some() && task.message_id == self.message_id;
        self.announce(task_id, self.continuing.is_some() || own).await;
    }

    async fn announce(&self, task_id: &str, kept: bool) {
        let owed = {
            let mut shared = self.shared.lock();
            let Some(event) = shared.publication.announce(task_id, &self.context, unix_now_ms())
            else {
                return;
            };
            shared.kept = kept;
            self.queue(&mut shared, Queued::event(task_id, event, false))
        };
        self.wait_room(usize::from(owed)).await;
    }

    // A peer can pick up the inbox row before this request reads its acceptance.
    async fn announce_registered(&self, task_id: &str) {
        if self
            .observers
            .as_ref()
            .is_some_and(|(_, own)| self.requested.as_ref().unwrap_or(own) == task_id)
        {
            self.announce(task_id, self.requested.is_none() || self.continuing.is_some()).await;
        }
    }

    /// The stored reply to the message it answers, announcing the task of a resent one: only
    /// `accepted` makes its events the task's stream's to keep.
    pub async fn reply(&self, task_id: &str, text: String) {
        let event = TurnEvent::Progress { task_id: task_id.into(), text, reply_required: true };
        self.announce(task_id, false).await;
        self.event(&event).await;
    }

    /// A source-owned exact output. Success means this local A2A observer boundary accepted
    /// the frame, or the task's stream kept it for the observer to resume, not that a frontend
    /// spoke it. Missing, closed or detached observers are failures, and an output refused before
    /// it is kept is not in the task's stream.
    pub async fn exact(
        &self,
        task_id: &str,
        message: &lk_agents_abi::ChatMessage,
    ) -> Result<(), HostError> {
        self.announce_registered(task_id).await;
        let event =
            TurnEvent::Exact { task_id: task_id.into(), message: Box::new(message.clone()) };
        let sent = {
            let mut shared = self.shared.lock();
            if shared.observer.as_ref().is_some_and(Sender::is_closed) {
                shared.observer = None;
            }
            if shared.finished || shared.observer.is_none() {
                return Err(HostError::new("the exact A2A output has no live observer"));
            }
            let published = shared
                .publication
                .event(&event, &self.context, shortuuid("msg_"), unix_now_ms())
                .ok_or_else(|| {
                    HostError::new("the exact A2A output is not admitted for this task")
                })?;
            let (tell, sent) = oneshot::channel();
            let queued = Queued {
                event: published,
                task_id: task_id.to_owned(),
                close: false,
                exact: true,
                sent: Some(tell),
            };
            let owed = self.queue(&mut shared, queued);
            (sent, owed)
        };
        let (sent, owed) = sent;
        self.wait_room(usize::from(owed)).await;
        if sent.await.unwrap_or(false) {
            Ok(())
        } else {
            Err(HostError::new("the exact A2A output observer detached before handoff"))
        }
    }

    /// A handler's progress or answer token; it does not wait for the task's stream.
    pub async fn event(&self, event: &TurnEvent) {
        let (TurnEvent::Progress { task_id, .. }
        | TurnEvent::Exact { task_id, .. }
        | TurnEvent::Token { task_id, .. }) = event;
        self.announce_registered(task_id).await;
        let owed = {
            let mut shared = self.shared.lock();
            if shared.finished {
                return;
            }
            let Some(event) =
                shared.publication.event(event, &self.context, shortuuid("msg_"), unix_now_ms())
            else {
                return;
            };
            self.queue(&mut shared, Queued::event(task_id, event, false))
        };
        self.wait_room(usize::from(owed)).await;
    }
}

/// Hands `event` to the observer, detaching one that cannot keep up, or that stayed behind too
/// long (`late`): whether it took it. An exact output is handed off, never left waiting behind a
/// full outbox.
fn deliver(
    shared: &mut Shared,
    request_id: &JsonRpcId,
    event: StreamResponse,
    cursor: Option<&str>,
    exact: bool,
    late: bool,
) -> bool {
    let Some(sender) = shared.observer.as_ref() else { return false };
    let frame = wire::success(request_id.clone(), event, cursor);
    let room = if late { 0 } else { sender.capacity() };
    let taken = match wire::deliver(request_id.clone(), frame, room) {
        Delivery::Send(frame) if exact => sender.try_handoff(Ok(frame)),
        Delivery::Send(frame) => sender.try_send(Ok(frame)),
        Delivery::Detach(failure) => {
            let sent = sender.try_send(Ok(failure));
            debug_assert!(sent, "the last slot is kept for the detaching error");
            log::warn!(target: lk_agents_abi::LOG_TARGET, "detached a slow A2A observer");
            false
        }
    };
    if !taken {
        shared.observer = None;
    }
    taken
}

/// The stream's writer: each batch of what was queued while the last append was in flight is
/// kept in one append, then sent with its cursors. It ends once its publisher is gone and
/// everything queued is written.
async fn write(
    mut stream: TaskStream,
    context: String,
    request_id: JsonRpcId,
    shared: Arc<Mutex<Shared>>,
    mut queue: mpsc::UnboundedReceiver<Job>,
    places: Arc<tokio::sync::Semaphore>,
    clock: Arc<dyn Clock>,
) {
    let mut batch = Vec::with_capacity(BATCH);
    let mut flushes = Vec::new();
    // Since when its observer has had no room at once.
    let mut behind = None;
    while let Some(first) = queue.recv().await {
        let mut finish = None;
        let ready = std::iter::from_fn(|| queue.try_recv().ok());
        for job in std::iter::once(first).chain(ready).take(BATCH) {
            match job {
                Job::Event(queued) => batch.push(*queued),
                Job::Flush(done) => flushes.push(done),
                Job::Finish(reply) => {
                    // Later settlements go only to storage, after detaching this observer.
                    finish = Some(reply);
                    break;
                }
            }
        }
        places.add_permits(batch.len());
        // An exact output is kept only for an observer still reading: one that left, or closed,
        // has no use for it.
        let gone = shared.lock().observer.as_ref().is_none_or(Sender::is_closed);
        batch.retain_mut(|queued| {
            let refused = queued.exact && gone;
            if refused && let Some(sent) = queued.sent.take() {
                let _ = sent.send(false);
            }
            !refused
        });
        let mut cursors = Vec::with_capacity(batch.len());
        let mut start = 0;
        while start < batch.len() {
            let mut end = start + 1;
            while end < batch.len()
                && batch[end].task_id == batch[start].task_id
                && !batch[end - 1].close
            {
                end += 1;
            }
            let run = &batch[start..end];
            let close = run.last().is_some_and(|queued| queued.close);
            cursors.extend(persist(&mut stream, &context, run, close, &*clock).await);
            start = end;
        }
        for (queued, cursor) in batch.drain(..).zip(cursors) {
            let late = !room(&shared, &*clock, &mut behind).await;
            if late {
                log::debug!(target: lk_agents_abi::LOG_TARGET, "an A2A observer stayed behind for {ROOM_WAIT:?}");
            }
            let taken = deliver(
                &mut shared.lock(),
                &request_id,
                queued.event,
                cursor.as_deref(),
                queued.exact,
                late,
            );
            // A kept exact output was delivered to the stream, whatever its observer did since:
            // a replay sends it, so its source must not say it again.
            let kept_exact = queued.exact && cursor.is_some();
            if let Some(sent) = queued.sent {
                let _ = sent.send(taken || kept_exact);
            }
        }
        if let Some(reply) = finish {
            shared.lock().finish(reply);
        }
        for done in flushes.drain(..) {
            let _ = done.send(());
        }
    }
}

/// Until the observer has room for an event and the detaching error behind it: a burst goes as
/// fast as its observer reads. One is behind from when its outbox is over half full until it is
/// no longer, however often it reads a frame; one behind for [`ROOM_WAIT`] in all is detached by
/// the delivery that finds no room. Whether it has room, or left.
async fn room(shared: &Mutex<Shared>, clock: &dyn Clock, behind: &mut Option<Ts>) -> bool {
    let Some(observer) = shared.lock().observer.clone() else { return true };
    if observer.capacity() >= (observer.max_capacity() / 2).max(2) {
        *behind = None;
        return true;
    }
    let since = *behind.get_or_insert_with(|| clock.now());
    let left = ROOM_WAIT.saturating_sub(clock.now().saturating_duration_since(since));
    if left.is_zero() {
        return false;
    }
    lk_agents_abi::timeout(clock, left, observer.room(2)).await.unwrap_or(false)
}

/// Appends `run`, events of one task, to its stream, closing it after them with `close`: the
/// cursor of each, `None` for an event not kept.
async fn persist(
    stream: &mut TaskStream,
    context: &str,
    run: &[Queued],
    close: bool,
    clock: &dyn Clock,
) -> Vec<Option<String>> {
    let kept_none = vec![None; run.len()];
    let Some(task_id) = run.first().map(|queued| queued.task_id.as_str()) else {
        return kept_none;
    };
    if let TaskStream::Ready(streams, continuing) = stream {
        let claim = match continuing {
            None => None,
            Some(asked) => match question(streams, task_id, asked.as_deref(), clock).await {
                // The claim tells whether another answer continues it already.
                Question::At(at) => Some(at),
                Question::Taken => {
                    log::warn!(target: lk_agents_abi::LOG_TARGET, taskId = task_id; "another answer continues the task's question; this continuation's events are not kept");
                    *stream = TaskStream::Failed;
                    return kept_none;
                }
                Question::Closed => {
                    log::warn!(target: lk_agents_abi::LOG_TARGET, taskId = task_id; "A2A task stream closed before the task's question; the continuation's events are not kept");
                    *stream = TaskStream::Failed;
                    return kept_none;
                }
                // Not kept, or not read: the stream ends here, so no later answer continues it
                // across this one's events.
                Question::Missing => {
                    log::warn!(target: lk_agents_abi::LOG_TARGET, taskId = task_id; "A2A task stream does not hold the task's question; the continuation's events are not kept");
                    close_at_gap(streams, task_id, context, None).await;
                    *stream = TaskStream::Failed;
                    return kept_none;
                }
            },
        };
        let writer = streams.writer(task_id, context, shortuuid("prd_"));
        *stream = TaskStream::Open(streams.clone(), Box::new(writer), claim);
    }
    let TaskStream::Open(streams, writer, claim) = stream else { return kept_none };
    if writer.task_id() != task_id {
        return kept_none;
    }
    let records: Result<Vec<_>, _> =
        run.iter().map(|queued| serde_json::to_value(&queued.event)).collect();
    let mut after = claim.take();
    let appended = match (records, &mut after) {
        (Ok(records), None) => writer.append(&records, close).await.map(Some),
        (Ok(records), Some(at)) => loop {
            // Only a new answer may follow a sibling question that won the claim after
            // lookup. A late settlement must stop at its original cursor.
            match writer.append_after(at, &records, close).await {
                Ok(None) if matches!(run[0].event, StreamResponse::Task(_)) => {}
                result => break result,
            }
            let batch = match streams.read(task_id, at, false).await {
                Ok(batch) => batch,
                Err(error) => break Err(error),
            };
            let Some((next, _)) = batch.records.last() else { break Ok(None) };
            if batch.closed
                || !batch
                    .records
                    .iter()
                    .all(|(_, record)| matches!(last_of(record), super::Last::Question(_)))
            {
                break Ok(None);
            }
            at.clone_from(next);
        },
        (Err(error), _) => Err(lk_agents_storage::StorageError::NotSerializable(
            "A2A event".into(),
            error.to_string(),
        )),
    };
    match appended {
        Ok(None) => {
            log::warn!(target: lk_agents_abi::LOG_TARGET, taskId = task_id; "another answer continues the task's question; this continuation's events are not kept");
            *stream = TaskStream::Failed;
            kept_none
        }
        Ok(Some(cursors)) => {
            if close {
                *stream = TaskStream::Closed;
            } else if let Some(Queued { event: StreamResponse::StatusUpdate(update), .. }) =
                run.last()
                && update.status.state == a2a::TaskState::InputRequired
            {
                // A new answer and this handler's next settlement race for the same cursor.
                *claim = cursors.last().cloned();
            }
            cursors.into_iter().map(Some).collect()
        }
        Err(error) => {
            log::warn!(target: lk_agents_abi::LOG_TARGET, taskId = task_id, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "A2A task stream write failed; its later events are not kept");
            close_at_gap(streams, task_id, context, after.as_deref()).await;
            *stream = TaskStream::Failed;
            kept_none
        }
    }
}

/// Closes `task_id`'s stream after a gap, so no reader resumes across it. A new producer: a
/// failed one's sequence may or may not have advanced.
async fn close_at_gap(streams: &TaskStreams, task_id: &str, context: &str, after: Option<&str>) {
    let mut closer = streams.writer(task_id, context, shortuuid("prd_"));
    // A failed conditional append must never close a newer writer's stream.
    let closed = match after {
        Some(cursor) => closer.append_after(cursor, &[], true).await.map(drop),
        None => closer.append(&[], true).await.map(drop),
    };
    if let Err(error) = closed {
        log::warn!(target: lk_agents_abi::LOG_TARGET, taskId = task_id, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "A2A task stream not closed after a gap");
    }
}

/// Where a continued task's question is in its stream.
enum Question {
    /// At this cursor, the stream's last record.
    At(String),
    /// Followed by other records: another answer continues it.
    Taken,
    /// The stream is closed without it, at a gap.
    Closed,
    /// Not there within [`SETTLE`](super::SETTLE), or the stream cannot be read.
    Missing,
}

/// Finds the last consecutive question starting at the status message ID `asked`.
/// Without an ID, finds the last question in the stream. The task row can appear before
/// the question reaches the stream, so wait up to [`SETTLE`](super::SETTLE).
async fn question(
    streams: &TaskStreams,
    task_id: &str,
    asked: Option<&str>,
    clock: &dyn Clock,
) -> Question {
    let deadline = clock.now().saturating_add(super::SETTLE);
    let mut offset = lk_agents_storage::streams::START.to_owned();
    let mut found: Option<String> = None;
    let mut taken = false;
    let settled = |found: &Option<String>, taken: bool| match found {
        Some(_) if taken => Some(Question::Taken),
        Some(at) => Some(Question::At(at.clone())),
        None => None,
    };
    // Read through, then wait at the end for what is still to come.
    let mut live = false;
    loop {
        let batch = if live {
            let left = deadline.saturating_duration_since(clock.now());
            if left.is_zero() {
                return settled(&found, taken).unwrap_or(Question::Missing);
            }
            let read = streams.read(task_id, &offset, true);
            match lk_agents_abi::timeout(clock, left, read).await {
                Ok(batch) => batch,
                Err(_) => return settled(&found, taken).unwrap_or(Question::Missing),
            }
        } else {
            streams.read(task_id, &offset, false).await
        };
        let batch = match batch {
            Ok(batch) => batch,
            // The asking turn creates the stream after the task's row: an answer read from the
            // row may come first. It is polled for until the deadline, not closed under that turn.
            Err(lk_agents_storage::StorageError::NotFound(_)) if clock.now() < deadline => {
                let poll = clock.now().saturating_add(super::CREATE_POLL).min(deadline);
                clock.wait_until(poll).await;
                continue;
            }
            Err(error) => {
                log::warn!(target: lk_agents_abi::LOG_TARGET, taskId = task_id, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "A2A task stream not read before its continuation");
                return Question::Missing;
            }
        };
        if batch.closed {
            return Question::Closed;
        }
        for (cursor, record) in &batch.records {
            // Consecutive questions belong to one response. A submitted answer or any
            // other intervening event ends that run, even if a later turn asks again.
            let this = matches!(
                last_of(record),
                super::Last::Question(id) if (found.is_some() && !taken)
                    || asked.is_none_or(|asked| id.as_deref() == Some(asked))
            );
            if this {
                found = Some(cursor.clone());
                taken = false;
            } else if found.is_some() {
                taken = true;
            }
        }
        // At the end of the stream, or waiting there: what was found is where it stands now.
        if batch.records.is_empty() || live {
            if let Some(question) = settled(&found, taken) {
                return question;
            }
            live = true;
        }
        offset = batch.next;
    }
}

/// What `record` is, as a subscription tells events apart, decoded once.
pub(super) fn last_of(record: &serde_json::Value) -> super::Last {
    match StreamResponse::deserialize(record) {
        Ok(StreamResponse::StatusUpdate(update)) if update.status.state.is_terminal() => {
            super::Last::Terminal
        }
        Ok(StreamResponse::StatusUpdate(update))
            if matches!(
                update.status.state,
                a2a::TaskState::InputRequired | a2a::TaskState::AuthRequired
            ) =>
        {
            super::Last::Question(update.status.message.map(|m| m.message_id))
        }
        _ => super::Last::Other,
    }
}

#[cfg(test)]
#[path = "stream_tests.rs"]
mod tests;
