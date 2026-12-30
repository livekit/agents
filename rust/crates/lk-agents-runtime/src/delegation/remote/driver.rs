//! Live task messages have one consumer: the original delegation's native driver.

use std::collections::BTreeMap;
use std::sync::{Arc, Weak};

use futures_util::TryFutureExt as _;
use lk_agents_abi::BoxFuture;
use lk_agents_abi::a2a::client::AgentClientError;
use lk_agents_abi::a2a::remote::{
    DelegationInput, RemoteInputFailure, RemoteResponseClaim, RemoteTaskDriver,
};
use lk_agents_abi::session::ToolCallRef;
use lk_agents_abi::session::control::RemoteCancellation;
use lk_agents_net::owned::Background;
use lk_agents_net::signal;
use parking_lot::Mutex;
use tokio::sync::mpsc;

pub(super) struct Driver {
    output_id: String,
    sender: mpsc::Sender<Command>,
    call_id: String,
    pub configuration: super::configuration::Configuration,
    /// The task that a refusal of the peer says has ended, whatever a read of it shows.
    pub refused: Mutex<Option<String>>,
    enqueues: Background,
    cancellations: Mutex<
        BTreeMap<lk_agents_abi::delegation::remote::RemoteTaskRef, Weak<dyn RemoteCancellation>>,
    >,
}

pub(super) struct Command {
    pub message: Message,
    /// The call whose message this is; a control, a read or a session's forward has none.
    pub call_id: Option<String>,
    pub origin: Option<ToolCallRef>,
    pub done: Completion,
    pub response_claim: Option<Arc<RemoteResponseClaim>>,
}

pub(super) enum Message {
    Input {
        /// The task the message was admitted for; the driver may follow another one since.
        task: lk_agents_abi::delegation::remote::RemoteTaskRef,
        input: DelegationInput,
    },
    Cancel {
        task: lk_agents_abi::delegation::remote::RemoteTaskRef,
        retry_after: Option<String>,
    },
    Reconcile,
    Resume {
        request_id: String,
        request: Box<lk_agents_abi::a2a::protocol::SendMessageRequest>,
        streaming: bool,
        input_request: Option<lk_agents_abi::session::InputRequestRef>,
    },
}

type Outcome = Arc<Mutex<Option<Result<(), RemoteInputFailure>>>>;

/// Its producer moves with the command. Dropping the driver or an in-flight command ends
/// the wait, including when the frontend that submitted the message has already gone away.
pub(super) enum Completion {
    Submission {
        outcome: Outcome,
        done: signal::Producer<Option<()>>,
    },
    Cancellation {
        done: signal::Producer<Option<Result<(), AgentClientError>>>,
        _receipt: Arc<dyn RemoteCancellation>,
    },
}

impl Completion {
    pub fn resolve(self, outcome: Result<(), AgentClientError>) {
        match self {
            Self::Submission { outcome: stored, done } => {
                *stored.lock() = Some(outcome.map_err(|error| RemoteInputFailure {
                    error,
                    not_taken: false,
                    ended: false,
                }));
                done.resolve(());
            }
            Self::Cancellation { done, .. } => done.resolve(outcome),
        }
    }

    /// The peer never took the message; `ended` when it said that the task has ended.
    pub fn not_taken(self, error: AgentClientError, ended: bool) {
        match self {
            Self::Submission { outcome, done } => {
                *outcome.lock() = Some(Err(RemoteInputFailure { error, not_taken: true, ended }));
                done.resolve(());
            }
            Self::Cancellation { done, .. } => done.resolve(Err(error)),
        }
    }
}

impl Driver {
    pub fn channel(
        background: &Background,
        call_id: String,
        output_id: String,
        configuration: super::configuration::Configuration,
    ) -> (Arc<Self>, mpsc::Receiver<Command>) {
        let (sender, receiver) = mpsc::channel(16);
        let enqueues =
            Background::new(Arc::default(), background.spawner.clone(), background.clock.clone());
        (
            Arc::new(Self {
                output_id,
                sender,
                call_id,
                configuration,
                refused: Mutex::default(),
                enqueues,
                cancellations: Mutex::default(),
            }),
            receiver,
        )
    }

    pub async fn close(&self) {
        self.enqueues.tasks.close();
        let late = self.enqueues.tasks.drain(&*self.enqueues.clock, self.enqueues.deadline()).await;
        if !late.is_empty() {
            log::warn!(target: lk_agents_abi::LOG_TARGET,
                "remote task control enqueue cleanup incomplete: {late:?}");
        }
    }

    /// Why a message that never left this driver failed.
    pub fn unsent(&self, message: &Message) -> RemoteInputFailure {
        let refused = matches!(message, Message::Input { task, .. }
            if self.refused.lock().as_ref() == Some(&task.task_id));
        let error = if refused {
            AgentClientError::InvalidInput(lk_agents_core::session::remote::TASK_ENDED.into())
        } else {
            ended()
        };
        RemoteInputFailure { error, not_taken: true, ended: refused }
    }

    async fn submit(
        &self,
        message: Message,
        call_id: Option<&str>,
        response_claim: Option<Arc<RemoteResponseClaim>>,
        origin: Option<ToolCallRef>,
    ) -> Result<(), RemoteInputFailure> {
        let outcome = Arc::new(Mutex::new(None));
        let (done, receipt) = signal::once();
        self.sender
            .send(Command {
                message,
                call_id: call_id.map(str::to_owned),
                origin,
                done: Completion::Submission { outcome: outcome.clone(), done },
                response_claim,
            })
            .await
            .map_err(|unsent| self.unsent(&unsent.0.message))?;
        receipt.wait().await.map_err(|_| RemoteInputFailure {
            error: ended(),
            not_taken: false,
            ended: false,
        })?;
        outcome.lock().take().expect("only the submitting waiter takes a settled outcome")
    }
}

impl RemoteTaskDriver for Driver {
    fn output_id(&self) -> Option<&str> {
        Some(&self.output_id)
    }

    fn same_configuration(&self, other: &dyn RemoteTaskDriver) -> bool {
        (other as &dyn std::any::Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self.configuration == other.configuration)
    }

    fn call_id(&self) -> &str {
        &self.call_id
    }

    fn is_live(&self) -> bool {
        !self.sender.is_closed()
    }

    fn input<'a>(
        &'a self,
        call_id: Option<&'a str>,
        task: lk_agents_abi::delegation::remote::RemoteTaskRef,
        input: DelegationInput,
        response_claim: Option<Arc<RemoteResponseClaim>>,
        origin: Option<ToolCallRef>,
    ) -> BoxFuture<'a, Result<(), RemoteInputFailure>> {
        Box::pin(self.submit(Message::Input { task, input }, call_id, response_claim, origin))
    }

    fn resume<'a>(
        &'a self,
        call_id: &'a str,
        request_id: String,
        request: Box<lk_agents_abi::a2a::protocol::SendMessageRequest>,
        streaming: bool,
        input_request: Option<lk_agents_abi::session::InputRequestRef>,
        origin: Option<ToolCallRef>,
    ) -> BoxFuture<'a, Result<(), AgentClientError>> {
        let message = Message::Resume { request_id, request, streaming, input_request };
        let sent = self.submit(message, Some(call_id), None, origin);
        Box::pin(sent.map_err(|failure| failure.error))
    }

    fn cancellation(
        &self,
        task: lk_agents_abi::delegation::remote::RemoteTaskRef,
        retry_after: Option<String>,
    ) -> Arc<dyn RemoteCancellation> {
        let (done, candidate) = super::control::Receipt::pair();
        {
            let mut inspected = Vec::new();
            let mut pending = self.cancellations.lock();
            pending.retain(|_, receipt| {
                receipt.upgrade().is_some_and(|receipt| {
                    let active = receipt.pending();
                    inspected.push(receipt);
                    active
                })
            });
            if let Some(previous) = pending.get(&task).and_then(Weak::upgrade) {
                return previous;
            }
            pending.insert(task.clone(), Arc::downgrade(&candidate));
            drop(pending);
            drop(inspected);
        }
        let sender = self.sender.clone();
        // Admission owns enqueue progress before it releases its receipt. A lost waiter
        // cannot retract the intent, and closing the consumer settles a capacity wait.
        let queued_receipt = candidate.clone();
        self.enqueues.spawn("remote task cancellation enqueue", async move {
            let command = Command {
                message: Message::Cancel { task, retry_after },
                call_id: None,
                origin: None,
                done: Completion::Cancellation { done, _receipt: queued_receipt },
                response_claim: None,
            };
            if let Err(error) = sender.send(command).await {
                error.0.done.resolve(Err(ended()));
            }
        });
        candidate
    }

    fn reconcile(&self) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            // This command observes work already admitted by a duplicate exchange. Its
            // failure belongs to the original call, never a retry of that accepted work.
            match self.submit(Message::Reconcile, None, None, None).await {
                Ok(()) | Err(_) => {}
            }
        })
    }
}

fn ended() -> AgentClientError {
    AgentClientError::InvalidInput(
        "the remote task's live observer ended before this command settled; inspect its saved task before continuing".into(),
    )
}

#[cfg(test)]
#[path = "driver_tests.rs"]
mod tests;
