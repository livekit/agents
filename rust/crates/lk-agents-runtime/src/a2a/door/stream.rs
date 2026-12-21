use a2a::{JsonRpcId, StreamResponse};
use lk_agents_abi::a2a::door::{DoorError, DoorFrame};
use lk_agents_abi::a2a::turn::TurnEvent;
use lk_agents_core::a2a::TurnResult;
use lk_agents_core::a2a::wire::{self, Delivery, Publication};
use lk_agents_storage::streams::{StreamWriter, TaskStreams};
use lk_agents_storage::thread::schema::TaskRow;
use tokio::sync::Mutex;

use lk_agents_net::clock::unix_now_ms;
use lk_agents_storage::shortuuid;

/// A response's frames; a client that stopped reading needs none of them.
pub type Sender = lk_agents_net::outbox::Outbox<Result<DoorFrame, DoorError>>;

pub struct Publisher {
    request_id: JsonRpcId,
    context: String,
    /// The task a continuation names, announced in place of its receipt.
    continuing: Option<String>,
    /// Lock order: `stream`, then `state`.
    state: Mutex<(Publication, Option<Sender>)>,
    /// The task's durable stream. Held across an append, it also keeps every event in the order
    /// it is published: an event is in the stream before its observer sees it.
    stream: Mutex<TaskStream>,
}

/// Where a publisher's events are kept for a resubscribing reader.
enum TaskStream {
    /// Tasks publish no durable streams.
    Off,
    /// Opened by the first event, for its task.
    Ready(TaskStreams),
    Open(TaskStreams, StreamWriter),
    /// Closed with the task's terminal status: nothing follows.
    Closed,
    /// An append failed, and may or may not have applied. The stream is closed in its place, so
    /// no writer, this one or a continuation's, appends after the gap, and a reader ends at it
    /// with the task's stored status. Its observer still gets every event, without a cursor.
    Failed,
}

impl Publisher {
    pub fn new(
        request_id: JsonRpcId,
        context: String,
        continuing: Option<String>,
        sender: Option<Sender>,
        streams: Option<TaskStreams>,
    ) -> Self {
        let publication = Publication::new(shortuuid("art_"));
        let stream = match streams {
            Some(streams) => TaskStream::Ready(streams),
            None => TaskStream::Off,
        };
        Self {
            request_id,
            context,
            continuing,
            state: Mutex::new((publication, sender)),
            stream: Mutex::new(stream),
        }
    }

    /// Appends `events` of `task_id` to its stream, closing it after them with `close`: the
    /// cursor of each, `None` for an event not kept.
    async fn persist(
        &self,
        stream: &mut TaskStream,
        events: &[StreamResponse],
        task_id: &str,
        close: bool,
    ) -> Vec<Option<String>> {
        let kept_none = vec![None; events.len()];
        if let TaskStream::Ready(streams) = stream {
            let writer = streams.writer(task_id, &self.context, shortuuid("prd_"));
            *stream = TaskStream::Open(streams.clone(), writer);
        }
        let TaskStream::Open(streams, writer) = stream else { return kept_none };
        if writer.task_id() != task_id {
            return kept_none;
        }
        let records: Result<Vec<_>, _> = events.iter().map(serde_json::to_value).collect();
        let appended = match records {
            Ok(records) => writer.append(&records, close).await,
            Err(error) => Err(lk_agents_storage::StorageError::NotSerializable(
                "A2A event".into(),
                error.to_string(),
            )),
        };
        match appended {
            Ok(cursors) => {
                if close {
                    *stream = TaskStream::Closed;
                }
                cursors.into_iter().map(Some).collect()
            }
            Err(error) => {
                log::warn!(target: lk_agents_abi::LOG_TARGET, taskId = task_id, error:% = error; "A2A task stream write failed; its later events are not kept");
                // A new producer: the failed one's sequence may or may not have advanced.
                let mut closer = streams.writer(task_id, &self.context, shortuuid("prd_"));
                if let Err(error) = closer.append(&[], true).await {
                    log::warn!(target: lk_agents_abi::LOG_TARGET, taskId = task_id, error:% = error; "A2A task stream not closed after a failed write");
                }
                *stream = TaskStream::Failed;
                kept_none
            }
        }
    }

    async fn emit(
        &self,
        stream: &mut TaskStream,
        events: Vec<StreamResponse>,
        task_id: &str,
        close: bool,
    ) {
        let cursors = self.persist(stream, &events, task_id, close).await;
        let mut state = self.state.lock().await;
        for (event, cursor) in events.into_iter().zip(cursors) {
            let frame = wire::success(self.request_id.clone(), event, cursor.as_deref());
            let Some(sender) = state.1.as_ref() else { continue };
            let attached = match wire::deliver(self.request_id.clone(), frame, sender.capacity()) {
                Delivery::Send(frame) => sender.try_send(Ok(frame)),
                Delivery::Detach(failure) => {
                    let sent = sender.try_send(Ok(failure));
                    debug_assert!(sent, "the last slot is kept for the detaching error");
                    log::warn!(target: lk_agents_abi::LOG_TARGET, taskId = task_id; "detached a slow A2A observer");
                    false
                }
            };
            if !attached {
                state.1 = None;
            }
        }
    }

    /// The turn's answer and final status; a terminal one closes the task's stream.
    pub async fn finish(&self, result: &TurnResult) {
        let mut stream = self.stream.lock().await;
        let events = self.state.lock().await.0.finish(result, &self.context, unix_now_ms());
        let close = result.task.status.is_terminal();
        self.emit(&mut stream, events, &result.task.task_id, close).await;
    }

    /// The message's task is durable, before admission waits or application work.
    pub async fn accepted(&self, task: &TaskRow) {
        let task_id = self.continuing.as_deref().unwrap_or(&task.task_id);
        let mut stream = self.stream.lock().await;
        let announced = self.state.lock().await.0.announce(task_id, &self.context, unix_now_ms());
        self.emit(&mut stream, announced.into_iter().collect(), task_id, false).await;
    }

    /// A source-owned exact output. Success means this local A2A observer boundary accepted
    /// the frame, not that a frontend spoke it. Missing or detached observers are failures.
    pub async fn exact(
        &self,
        task_id: &str,
        message: &lk_agents_abi::ChatMessage,
    ) -> Result<(), lk_agents_abi::errors::HostError> {
        let event =
            TurnEvent::Exact { task_id: task_id.into(), message: Box::new(message.clone()) };
        let mut stream = self.stream.lock().await;
        let published = self
            .state
            .lock()
            .await
            .0
            .event(&event, &self.context, shortuuid("msg_"), unix_now_ms())
            .ok_or_else(|| {
                lk_agents_abi::errors::HostError::new(
                    "the exact A2A output is not admitted for this task",
                )
            })?;
        let cursor = self
            .persist(&mut stream, std::slice::from_ref(&published), task_id, false)
            .await
            .pop()
            .flatten();
        let mut state = self.state.lock().await;
        let frame = wire::success(self.request_id.clone(), published, cursor.as_deref());
        let Some(sender) = state.1.as_ref() else {
            return Err(lk_agents_abi::errors::HostError::new(
                "the exact A2A output has no live observer",
            ));
        };
        let delivered = match wire::deliver(self.request_id.clone(), frame, sender.capacity()) {
            Delivery::Send(frame) => sender.try_handoff(Ok(frame)),
            Delivery::Detach(failure) => {
                let sent = sender.try_send(Ok(failure));
                debug_assert!(sent, "the last slot is kept for the detaching error");
                false
            }
        };
        if delivered {
            Ok(())
        } else {
            state.1 = None;
            Err(lk_agents_abi::errors::HostError::new(
                "the exact A2A output observer detached before handoff",
            ))
        }
    }

    /// A handler's progress or answer token.
    pub async fn event(&self, event: &TurnEvent) {
        let (TurnEvent::Progress { task_id, .. }
        | TurnEvent::Exact { task_id, .. }
        | TurnEvent::Token { task_id, .. }) = event;
        let mut stream = self.stream.lock().await;
        let published =
            self.state.lock().await.0.event(event, &self.context, shortuuid("msg_"), unix_now_ms());
        self.emit(&mut stream, published.into_iter().collect(), task_id, false).await;
    }
}

#[cfg(test)]
#[path = "stream_tests.rs"]
mod tests;
