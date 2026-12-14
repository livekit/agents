use a2a::{JsonRpcId, StreamResponse};
use lk_agents_abi::a2a::door::{DoorError, DoorFrame};
use lk_agents_abi::a2a::turn::TurnEvent;
use lk_agents_core::a2a::TurnResult;
use lk_agents_core::a2a::wire::{self, Delivery, Publication};
use lk_agents_storage::thread::schema::TaskRow;
use tokio::sync::Mutex;

use lk_agents_net::clock::unix_now_ms;
use lk_agents_storage::shortuuid;

/// A response's frames; a client that stopped reading needs none of them.
pub type Sender = lk_agents_net::outbox::Outbox<Result<DoorFrame, DoorError>>;

pub struct Publisher {
    request_id: JsonRpcId,
    context: String,
    channel: Option<String>,
    /// The task a continuation names, announced in place of its receipt.
    continuing: Option<String>,
    state: Mutex<(Publication, Option<Sender>)>,
}

impl Publisher {
    pub fn new(
        request_id: JsonRpcId,
        context: String,
        channel: Option<String>,
        continuing: Option<String>,
        sender: Option<Sender>,
    ) -> Self {
        let publication = Publication::new(shortuuid("art_"));
        Self { request_id, context, channel, continuing, state: Mutex::new((publication, sender)) }
    }

    async fn emit(&self, events: Vec<StreamResponse>, task_id: &str) {
        let identity = crate::telemetry::Cx::NONE
            .with_thread(Some(self.context.as_str()))
            .with_channel(self.channel.as_deref())
            .attribution();
        crate::telemetry::logs::scope(identity, self.deliver(events, task_id)).await;
    }

    async fn deliver(&self, events: Vec<StreamResponse>, task_id: &str) {
        for event in events {
            let frame = wire::success(self.request_id.clone(), event, None);
            let mut state = self.state.lock().await;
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

    /// The turn's answer and final status.
    pub async fn finish(&self, result: &TurnResult) {
        let events = self.state.lock().await.0.finish(result, &self.context, unix_now_ms());
        self.emit(events, &result.task.task_id).await;
    }

    /// The message's task is durable, before admission waits or application work.
    pub async fn accepted(&self, task: &TaskRow) {
        let task_id = self.continuing.as_deref().unwrap_or(&task.task_id);
        let announced = self.state.lock().await.0.announce(task_id, &self.context, unix_now_ms());
        self.emit(announced.into_iter().collect(), task_id).await;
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
        let mut state = self.state.lock().await;
        let published = state
            .0
            .event(&event, &self.context, shortuuid("msg_"), unix_now_ms())
            .ok_or_else(|| {
                lk_agents_abi::errors::HostError::new(
                    "the exact A2A output is not admitted for this task",
                )
            })?;
        let frame = wire::success(self.request_id.clone(), published, None);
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
        let published =
            self.state.lock().await.0.event(event, &self.context, shortuuid("msg_"), unix_now_ms());
        self.emit(published.into_iter().collect(), task_id).await;
    }
}

#[cfg(test)]
#[path = "stream_tests.rs"]
mod tests;
