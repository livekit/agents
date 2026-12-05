use a2a::{JsonRpcId, StreamResponse};
use lk_agents_abi::a2a::door::{DoorError, DoorFrame};
use lk_agents_abi::a2a::turn::TurnEvent;
use lk_agents_core::a2a::rpc::{self, TaskRef};
use lk_agents_core::a2a::wire::{self, Delivery, Publication};
use lk_agents_core::a2a::{Refusal, TurnResult};
use lk_agents_storage::thread::schema::TaskRow;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use lk_agents_net::clock::unix_now_ms;
use lk_agents_storage::shortuuid;

/// A response's frames; a client that stopped reading needs none of them.
pub type Sender = lk_agents_net::outbox::Outbox<Result<DoorFrame, DoorError>>;

/// What a response has said and the observer it still says it to.
type State = (Publication, Option<Sender>);

/// The task a message names, as its response follows it.
pub enum Named {
    /// Its admission took it: announced in place of the receipt.
    Continuing(String),
    /// Its turn decides: announced when the turn takes it; its receipt rejected is the turn's
    /// refusal.
    Deferred(String),
}

pub struct Publisher {
    request_id: JsonRpcId,
    context: String,
    named: Option<Named>,
    state: Mutex<State>,
    /// Ends the response once its frames are drained: cancelled when the observer is let go.
    end: CancellationToken,
}

impl Publisher {
    pub fn new(
        request_id: JsonRpcId,
        context: String,
        named: Option<Named>,
        sender: Option<Sender>,
        end: CancellationToken,
    ) -> Self {
        let publication = Publication::new(shortuuid("art_"));
        Self { request_id, context, named, state: Mutex::new((publication, sender)), end }
    }

    pub fn context(&self) -> &str {
        &self.context
    }

    /// The task this response follows: the one its message continues, else `own`.
    pub fn follows<'a>(&'a self, own: &'a str) -> &'a str {
        match &self.named {
            Some(Named::Continuing(task_id)) => task_id,
            _ => own,
        }
    }

    /// The task the message names and the receipt's reason, when `result` is its own receipt its
    /// turn refused instead.
    fn refused<'a>(&'a self, result: &'a TurnResult) -> Option<(&'a Named, &'a str)> {
        let named = self.named.as_ref()?;
        let (Named::Continuing(task_id) | Named::Deferred(task_id)) = named;
        let task = &result.task;
        if *task_id == task.task_id || task.status != lk_agents_storage::TaskState::Rejected {
            return None;
        }
        let message = task.data.status_message.as_ref();
        let parts = message.map(|message| message.parts.as_slice()).unwrap_or_default();
        Some((named, parts.iter().find_map(a2a::Part::as_text).unwrap_or_default()))
    }

    /// The error a result answers with when its turn refused the task the message names.
    pub fn refusal(&self, result: &TurnResult) -> Option<DoorFrame> {
        let (Named::Deferred(task_id), reason) = self.refused(result)? else { return None };
        Some(self.refused_frame(task_id, reason))
    }

    fn refused_frame(&self, task_id: &str, reason: &str) -> DoorFrame {
        let task = TaskRef { id: task_id.to_owned(), context_id: self.context.clone() };
        let refusal = Refusal::of_reason(reason).unwrap_or(Refusal::Ended);
        rpc::refused(self.request_id.clone(), &task, refusal)
    }

    /// Whether the response, already following the task its message names, stays on that task
    /// after its turn refused the message.
    pub fn follows_on(&self, result: &TurnResult) -> bool {
        matches!(self.refused(result), Some((Named::Continuing(_), _)))
    }

    /// Until the response ends: its task asked or ended, or its observer let go.
    pub async fn ended(&self) {
        self.end.cancelled().await;
    }

    /// Lets go of the observer: the response ends after what it already holds.
    fn detach(&self, state: &mut State) {
        if state.1.take().is_some() {
            self.end.cancel();
        }
    }

    /// Hands `events` to the observer without waiting on it: a full one is detached.
    fn emit(&self, state: &mut State, events: Vec<StreamResponse>, task_id: &str) {
        for event in events {
            let frame = wire::success(self.request_id.clone(), event, None);
            let Some(sender) = state.1.as_ref() else { return };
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
                self.detach(state);
            }
        }
    }

    /// The task's answer and final status, once: the response then ends. A message refused under
    /// the task it was announced as is told why and stays on that task.
    pub async fn finish(&self, result: &TurnResult) {
        let mut state = self.state.lock().await;
        let Some(sender) = state.1.as_ref() else { return };
        match self.refused(result) {
            Some((Named::Deferred(task_id), reason)) => {
                // the response's first frame: its queue has room
                sender.try_send(Ok(self.refused_frame(task_id, reason)));
            }
            Some((Named::Continuing(task_id), reason)) => {
                // announced as that task: it hears which message was not taken and why, then
                // follows the task to its end
                let said = result.task.data.history.last().map(|message| {
                    message
                        .parts
                        .iter()
                        .filter_map(a2a::Part::as_text)
                        .collect::<Vec<_>>()
                        .join(" ")
                });
                let text = match said.filter(|said| !said.is_empty()) {
                    Some(said) => {
                        let mut quoted: String = said.chars().take(80).collect();
                        if quoted.len() < said.len() {
                            quoted.push('…');
                        }
                        format!("The message \"{quoted}\" was not taken: {reason}")
                    }
                    None => format!("This message was not taken: {reason}"),
                };
                let event =
                    TurnEvent::Progress { task_id: task_id.clone(), text, reply_required: true };
                let told = state.0.event(&event, &self.context, shortuuid("msg_"), unix_now_ms());
                self.emit(&mut state, told.into_iter().collect(), task_id);
                return;
            }
            None => {
                let events = state.0.finish(result, &self.context, unix_now_ms());
                self.emit(&mut state, events, &result.task.task_id);
            }
        }
        self.detach(&mut state);
    }

    /// The message's task is durable, before admission waits or application work.
    pub async fn accepted(&self, task: &TaskRow) {
        self.announce(self.follows(&task.task_id)).await;
    }

    /// The response's task, once.
    pub async fn announce(&self, task_id: &str) {
        let mut state = self.state.lock().await;
        let announced = state.0.announce(task_id, &self.context, unix_now_ms());
        self.emit(&mut state, announced.into_iter().collect(), task_id);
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
        let announced = state.0.announce(task_id, &self.context, unix_now_ms());
        self.emit(&mut state, announced.into_iter().collect(), task_id);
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
            self.detach(&mut state);
            Err(lk_agents_abi::errors::HostError::new(
                "the exact A2A output observer detached before handoff",
            ))
        }
    }

    /// A handler's progress or answer token; the first event of the task announces it.
    pub async fn event(&self, event: &TurnEvent) {
        let task_id = event_task(event);
        let mut state = self.state.lock().await;
        let mut events: Vec<_> =
            state.0.announce(task_id, &self.context, unix_now_ms()).into_iter().collect();
        events.extend(state.0.event(event, &self.context, shortuuid("msg_"), unix_now_ms()));
        self.emit(&mut state, events, task_id);
    }
}

/// The task an event of a handler belongs to.
pub fn event_task(event: &TurnEvent) -> &str {
    let (TurnEvent::Progress { task_id, .. }
    | TurnEvent::Exact { task_id, .. }
    | TurnEvent::Token { task_id, .. }) = event;
    task_id
}

#[cfg(test)]
#[path = "stream_tests.rs"]
mod tests;
