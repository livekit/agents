//! Execute the configured detector and submit its verdict to the serialized conversation owner.

use super::VoiceRuntime;
use crate::session::CommandPort;
use lk_agents_abi::a2a::client::AgentClientError;
use lk_agents_abi::a2a::remote::DelegationInput;
use lk_agents_abi::delegation::routing::CallAdmission;
use lk_agents_abi::session::{InputAdmission, InputRequestRef, SessionCommands as _};
use lk_agents_abi::storage::StorageError;
use lk_agents_abi::text_session::SessionSnapshot;
use lk_agents_abi::{BoxFuture, ChatMessage};
use lk_agents_core::session::input;
use lk_agents_voice::agent_session::VoiceEvent;
use lk_agents_voice::agent_session::machine::activity::scheduling::SpeechId;

impl VoiceRuntime {
    /// Use the original live driver and the same response claim as an explicit tool call.
    /// The driver checkpoints Prepare before I/O. A speech interruption cannot cancel the send.
    pub(super) fn forward_remote_response(
        &self,
        request: InputRequestRef,
        mut message: ChatMessage,
    ) {
        let (port, sink) = (self.conversation_port.clone(), self.session_sink.clone());
        let mut submitted = self
            .conversation_snapshot()
            .and_then(|state| Self::submit_response(&port, &state, &request, &mut message));
        let reports = self.reports.clone();
        self.spawn("forward remote response", async move {
            let error = loop {
                let error = match submitted {
                    Ok(None) => return,
                    Ok(Some(sending)) => match sending.await {
                        // The task's own call reports how it ended.
                        Ok(()) | Err(AgentClientError::Ended(_)) => return,
                        Err(error) => error.to_string(),
                    },
                    Err(error) => break error.to_string(),
                };
                // Still held: nothing was sent. A correction that replaced the words since then
                // refused the send, so send the new ones.
                let state = sink.as_ref().and_then(|sink| sink.restore().ok().flatten());
                let Some(state) = state.filter(|state| {
                    input::response(state, &request).is_ok_and(|held| {
                        held.id == message.id && !input::same_human_version(&held, &message)
                    })
                }) else {
                    break error;
                };
                submitted = Self::submit_response(&port, &state, &request, &mut message);
            };
            log::warn!(target: lk_agents_abi::LOG_TARGET, "remote response failed: {error}");
            let message = Box::new(message);
            let _ = reports.send(VoiceEvent::RemoteResponseFailed { request, message });
        });
    }

    /// The claimed send of `message`, with the words the record has for it now. `None` when it needs
    /// none: an answer was already sent, or another message replaced this one.
    fn submit_response(
        port: &CommandPort,
        state: &SessionSnapshot,
        request: &InputRequestRef,
        message: &mut ChatMessage,
    ) -> Result<Option<BoxFuture<'static, Result<(), AgentClientError>>>, StorageError> {
        let (remote_id, task, occurrence) =
            request.remote().expect("only remote responses are forwarded");
        let remote = state
            .remote_agents
            .get(remote_id)
            .ok_or_else(|| StorageError::Invalid("unknown remote".into()))?;
        let endpoint = &remote.endpoint;
        if lk_agents_core::session::remote::task(remote, &task.task_id)? != *task {
            return Err(StorageError::Invalid("the task changed".into()));
        }
        let asked = &remote.tasks[&task.task_id].input_requests;
        if asked.get(occurrence).is_some_and(|input| input.response_message_id.is_some()) {
            return Ok(None);
        }
        let held = input::response(state, request)?;
        if held.id != message.id {
            return Ok(None);
        }
        *message = held;
        let driver = port
            .drivers
            .get(state, remote_id, endpoint, task)?
            .ok_or_else(|| StorageError::Invalid("the live remote task ended".into()))?;
        let admission =
            CallAdmission::Respond { request: request.clone(), message: Box::new(message.clone()) };
        let admitted = port.drivers.admit(
            state,
            remote_id,
            endpoint,
            admission,
            std::sync::Arc::downgrade(&driver),
        )?;
        let CallAdmission::Respond { request, message } = admitted.admission else {
            return Ok(None);
        };
        let input = DelegationInput {
            arguments: serde_json::json!({"request": message.raw_text_content().unwrap_or_default()}),
            structured: false,
            input_request: Some(request),
        };
        Ok(Some(Box::pin(async move { driver.input(input, admitted.response_claim, None).await })))
    }

    pub(super) fn route_input(
        &mut self,
        speech: SpeechId,
        request_id: String,
        message: ChatMessage,
    ) {
        let routing = self.conversation_snapshot().map(|state| {
            let offered = self.driver.input_routing_candidates(
                lk_agents_core::delegation::remote::routing::offered_to(&state, &message),
            );
            let prompts = if self.delegation.as_ref().is_some_and(|o| o.routing_model.is_some()) {
                self.driver.remote_prompt_candidates()
            } else {
                Vec::new()
            };
            let request = input::routing_request(&state, request_id.clone(), message, prompts)
                .and_then(|mut request| {
                    request.candidates = self.driver.input_routing_candidates(request.candidates);
                    (!request.candidates.is_empty()).then_some(request)
                });
            (request, offered)
        });
        let options = self.delegation.clone();
        let commands = self.conversation_port.clone();
        let shared = self.shared.clone();
        let reports = self.reports.clone();
        let lost = reports.clone();
        let lost_request = request_id.clone();
        self.speeches.callback_feeding(
            speech,
            super::HostCallbackId::InputRouting(request_id.clone()),
            "voice response routing",
            move || {
                let _ = lost.send(VoiceEvent::InputRouted {
                    speech,
                    request_id: lost_request,
                    result: None,
                    usage: Default::default(),
                });
            },
            async move {
                let mut usage = Default::default();
                let result = async {
                    let (request, offered) = routing?;
                    let Some(request) = request else {
                        return Ok(InputAdmission { offered, ..Default::default() });
                    };
                    let verdict = match options.and_then(|options| options.routing_model) {
                        Some(model) => {
                            let (verdict, consumed) =
                                lk_agents_inference::delegation::input::classify(
                                    model,
                                    &shared.background(),
                                    &shared.trace,
                                    request.clone(),
                                    shared.conn.llm.unwrap_or_default(),
                                )
                                .await;
                            usage = consumed;
                            Some(verdict)
                        }
                        None => Some(Ok(lk_agents_abi::session::InputRoute::Unrouted)),
                    };
                    commands.admit_input(request, verdict).await
                }
                .await;
                let _ = reports.send(VoiceEvent::InputRouted {
                    speech,
                    request_id,
                    result: Some(result),
                    usage,
                });
            },
        );
    }
}
