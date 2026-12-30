use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use lk_agents_abi::BoxFuture;
use lk_agents_abi::a2a_protocol as a2a;
use lk_agents_abi::delegation::remote::*;
use lk_agents_abi::session::{SessionCommands, ToolCallRef};
use lk_agents_core::a2a::client::{ClientError, Request, append_artifact};
use lk_agents_net::a2a_client::observer::RequestObserver;
use parking_lot::Mutex;

/// Each transport exchange reports into the conversation's serialized command port.
pub struct Journal {
    owner: Arc<dyn SessionCommands>,
    endpoint: String,
    remote_id: String,
    request_id: String,
    origin: Option<ToolCallRef>,
    input_request: Option<InputRequestRef>,
    observed_input: Mutex<Option<InputRequestRef>>,
    /// The ids in the task's history as the peer last sent it here.
    observed_messages: Mutex<Vec<String>>,
    /// The request may have reached the peer.
    sent: AtomicBool,
    /// An event of this exchange is saved, so recovery knows which task to read.
    task_saved: AtomicBool,
    /// Streamed answer chunks received since the last checkpoint, merged into one update.
    chunks: Mutex<Option<a2a::TaskArtifactUpdateEvent>>,
    control_scope: Option<RemoteControlScope>,
}

impl Journal {
    pub fn new(
        owner: Arc<dyn SessionCommands>,
        endpoint: String,
        remote_id: String,
        request_id: String,
        origin: Option<ToolCallRef>,
        input_request: Option<InputRequestRef>,
    ) -> Self {
        Self {
            owner,
            endpoint,
            remote_id,
            request_id,
            origin,
            input_request,
            observed_input: Mutex::new(None),
            observed_messages: Mutex::default(),
            sent: AtomicBool::new(false),
            task_saved: AtomicBool::new(false),
            chunks: Mutex::new(None),
            control_scope: None,
        }
    }

    pub(super) fn with_control_scope(mut self, scope: Option<RemoteControlScope>) -> Self {
        self.control_scope = scope;
        self
    }

    /// Only this exchange's acknowledged observation can be attached to its presentation.
    pub fn observed_input(&self) -> Option<InputRequestRef> {
        self.observed_input.lock().clone()
    }

    /// The peer's own history shows that it took this message.
    pub fn observed_message(&self, message_id: &str) -> bool {
        self.observed_messages.lock().iter().any(|id| id == message_id)
    }

    /// Whether the peer may have this request: false proves that nothing left.
    pub(super) fn may_have_arrived(&self) -> bool {
        self.sent.load(Ordering::Acquire)
    }

    /// A partial answer proves no outcome, so its chunks wait for the next checkpoint: one write
    /// per chunk would hold the result back for as long as the answer is long.
    async fn hold(&self, chunk: a2a::TaskArtifactUpdateEvent) -> Result<(), ClientError> {
        let other = {
            let mut held = self.chunks.lock();
            match held.as_mut() {
                Some(held) if continues(held, &chunk) => {
                    append_artifact(&mut held.artifact, chunk.artifact);
                    None
                }
                _ => held.replace(chunk),
            }
        };
        self.record_chunks(other).await
    }

    async fn record_chunks(
        &self,
        chunks: Option<a2a::TaskArtifactUpdateEvent>,
    ) -> Result<(), ClientError> {
        let Some(chunks) = chunks else { return Ok(()) };
        self.apply(RemoteInput::Response {
            request_id: self.request_id.clone(),
            response: Box::new(A2AResponse::Stream(a2a::StreamResponse::ArtifactUpdate(chunks))),
        })
        .await
        .map(|_| ())
    }

    async fn apply(&self, input: RemoteInput) -> Result<Option<InputRequestRef>, ClientError> {
        self.owner
            .remote(RemoteCommand {
                remote_id: self.remote_id.clone(),
                endpoint: self.endpoint.clone(),
                input,
            })
            .await
            .map_err(|error| ClientError::Protocol(error.to_string()))
    }
}

impl RequestObserver for Journal {
    fn prepared<'a>(&'a self, request: &'a Request) -> BoxFuture<'a, Result<(), ClientError>> {
        Box::pin(async move {
            let rpc: a2a::JsonRpcRequest =
                serde_json::from_slice(&request.body).map_err(ClientError::invalid_response)?;
            let params = rpc.params.ok_or_else(|| {
                ClientError::InvalidInput(
                    "an observed operation needs SDK request parameters".into(),
                )
            })?;
            use a2a::jsonrpc::methods;
            let body = match rpc.method.as_str() {
                methods::SEND_MESSAGE | methods::SEND_STREAMING_MESSAGE => A2ARequest::Send(
                    serde_json::from_value(params).map_err(ClientError::invalid_response)?,
                ),
                methods::GET_TASK => A2ARequest::Get(
                    serde_json::from_value(params).map_err(ClientError::invalid_response)?,
                ),
                methods::LIST_TASKS => A2ARequest::List(
                    serde_json::from_value(params).map_err(ClientError::invalid_response)?,
                ),
                methods::CANCEL_TASK => A2ARequest::Cancel(
                    serde_json::from_value(params).map_err(ClientError::invalid_response)?,
                ),
                methods::SUBSCRIBE_TO_TASK => A2ARequest::Subscribe(
                    serde_json::from_value(params).map_err(ClientError::invalid_response)?,
                ),
                _ => {
                    return Err(ClientError::InvalidInput(
                        "the client operation has no journal codec".into(),
                    ));
                }
            };
            let input_request =
                matches!(body, A2ARequest::Send(_)).then(|| self.input_request.clone()).flatten();
            let control_scope =
                matches!(body, A2ARequest::Send(_)).then(|| self.control_scope.clone()).flatten();
            self.apply(RemoteInput::Prepare {
                request_id: self.request_id.clone(),
                request: body,
                streaming: request.streaming,
                origin: self.origin.clone(),
                input_request,
                control_scope: control_scope.map(Box::new),
            })
            .await
            .map(|_| ())
        })
    }

    fn dispatch_started(&self) -> BoxFuture<'_, Result<(), ClientError>> {
        Box::pin(async {
            self.apply(RemoteInput::DispatchStarted { request_id: self.request_id.clone() })
                .await
                .map(|_| ())
        })
    }

    fn sent(&self) {
        self.sent.store(true, Ordering::Release);
    }

    fn response<'a>(
        &'a self,
        request: &'a Request,
        response: a2a::StreamResponse,
    ) -> BoxFuture<'a, Result<a2a::StreamResponse, ClientError>> {
        Box::pin(async move {
            if request.streaming
                && self.task_saved.load(Ordering::Acquire)
                && let a2a::StreamResponse::ArtifactUpdate(chunk) = &response
                && chunk.last_chunk != Some(true)
            {
                self.hold(chunk.clone()).await?;
                *self.observed_input.lock() = None;
                return Ok(response);
            }
            let held = self.chunks.lock().take();
            self.record_chunks(held).await?;
            let raw = response.clone();
            if let a2a::StreamResponse::Task(task) = &raw {
                *self.observed_messages.lock() =
                    task.history.iter().flatten().map(|sent| sent.message_id.clone()).collect();
            }
            let response = if request.task_response {
                match response {
                    a2a::StreamResponse::Task(task) => A2AResponse::Task(task),
                    other => A2AResponse::Stream(other),
                }
            } else if request.streaming {
                A2AResponse::Stream(response)
            } else {
                match response {
                    a2a::StreamResponse::Task(task) => {
                        A2AResponse::Send(a2a::SendMessageResponse::Task(task))
                    }
                    a2a::StreamResponse::Message(message) => {
                        A2AResponse::Send(a2a::SendMessageResponse::Message(message))
                    }
                    // Preserve typed peer content even when it belongs to the wrong SDK
                    // operation. Core journals that evidence before refusing its projection.
                    other => A2AResponse::Stream(other),
                }
            };
            let input = self
                .apply(RemoteInput::Response {
                    request_id: self.request_id.clone(),
                    response: Box::new(response),
                })
                .await?;
            *self.observed_input.lock() = input;
            let target = match &raw {
                a2a::StreamResponse::Task(task) => Some(RemoteTaskRef {
                    task_id: task.id.clone(),
                    context_id: task.context_id.clone(),
                }),
                a2a::StreamResponse::StatusUpdate(update) => Some(RemoteTaskRef {
                    task_id: update.task_id.clone(),
                    context_id: update.context_id.clone(),
                }),
                a2a::StreamResponse::ArtifactUpdate(update) => Some(RemoteTaskRef {
                    task_id: update.task_id.clone(),
                    context_id: update.context_id.clone(),
                }),
                // A direct message remains a message, never a synthetic task result.
                a2a::StreamResponse::Message(_) => None,
            };
            let Some(target) = target else { return Ok(raw) };
            self.task_saved.store(true, Ordering::Release);
            let accepted = self
                .owner
                .recover(
                    &self.remote_id,
                    &self.endpoint,
                    &lk_agents_abi::session::SessionRecovery::Observation(target),
                )
                .await
                .map_err(|error| ClientError::Protocol(error.to_string()))?;
            match accepted {
                None => Ok(raw),
                Some(RemoteRecovery::Observed(response)) => {
                    let a2a::SendMessageResponse::Task(task) = *response else {
                        return Err(ClientError::Protocol(
                            "task observation recovery returned a direct message".into(),
                        ));
                    };
                    // A late input-required poll cannot bind or present a retired question.
                    *self.observed_input.lock() = None;
                    Ok(a2a::StreamResponse::Task(task))
                }
                Some(_) => Err(ClientError::Protocol(
                    "task observation recovery returned a transport operation".into(),
                )),
            }
        })
    }

    fn ended(&self, error: Option<ClientError>) -> BoxFuture<'_, Result<(), ClientError>> {
        Box::pin(async move {
            let held = self.chunks.lock().take();
            let recorded = self.record_chunks(held).await;
            let input = match error {
                Some(ClientError::Rpc { code, message, data }) => RemoteInput::Error {
                    request_id: self.request_id.clone(),
                    error: RemoteFailure::Rpc { error: a2a::JsonRpcError { code, message, data } },
                },
                Some(ClientError::Transport(error)) => RemoteInput::Error {
                    request_id: self.request_id.clone(),
                    error: RemoteFailure::Transport {
                        kind: error.error_kind,
                        message: error.message,
                        status_code: error.status_code,
                    },
                },
                Some(error) => RemoteInput::Error {
                    request_id: self.request_id.clone(),
                    error: RemoteFailure::Protocol { message: error.to_string() },
                },
                None => RemoteInput::Ended { request_id: self.request_id.clone() },
            };
            self.apply(input).await?;
            recorded
        })
    }
}

/// `next` only adds parts to the artifact that `held` carries.
fn continues(held: &a2a::TaskArtifactUpdateEvent, next: &a2a::TaskArtifactUpdateEvent) -> bool {
    next.append == Some(true)
        && next.metadata.is_none()
        && held.task_id == next.task_id
        && held.context_id == next.context_id
        && held.artifact.artifact_id == next.artifact.artifact_id
}
