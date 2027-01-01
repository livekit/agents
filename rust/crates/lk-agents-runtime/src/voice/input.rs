//! Execute the configured detector and submit its verdict to the serialized conversation owner.

use super::VoiceRuntime;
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

#[cfg(test)]
#[path = "input_tests.rs"]
mod tests;

impl VoiceRuntime {
    /// Use the original live driver and the same response claim as an explicit tool call.
    /// The driver checkpoints Prepare before I/O. A speech interruption cannot cancel the send.
    /// The voice machine hears of a failure and decides what follows it.
    pub(super) fn forward_remote_response(&self, request: InputRequestRef, message: ChatMessage) {
        let submitted = self
            .conversation_snapshot()
            .and_then(|state| self.submit_response(&state, &request, &message));
        let reports = self.reports.clone();
        let sink = self.session_sink.clone();
        self.spawn("forward remote response", async move {
            let error = match submitted {
                Ok(None) => return,
                Ok(Some(sending)) => match sending.await {
                    // The task's own call reports how it ended.
                    Ok(()) | Err(AgentClientError::Ended(_)) => return,
                    Err(error) => error.to_string(),
                },
                Err(error) => error.to_string(),
            };
            // The person can say more before this answer is prepared. Those words take its place,
            // and their own send reports how it went.
            let state = sink.and_then(|sink| sink.restore().ok().flatten());
            let current = state.as_ref().and_then(|state| input::human_response(state, &request));
            if current.is_some_and(|id| id != message.id) {
                return;
            }
            let message = Box::new(message);
            let _ = reports.send(VoiceEvent::RemoteResponseFailed { request, message, error });
        });
    }

    /// The claimed send of `message`. `None` when it needs none: an answer was already sent, or
    /// another message replaced this one.
    fn submit_response(
        &self,
        state: &SessionSnapshot,
        request: &InputRequestRef,
        message: &ChatMessage,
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
        if input::response(state, request)?.id != message.id {
            return Ok(None);
        }
        let drivers = &self.conversation_port.drivers;
        let driver = drivers
            .get(state, remote_id, endpoint, task)?
            .ok_or_else(|| StorageError::Invalid("the live remote task ended".into()))?;
        let admission =
            CallAdmission::Respond { request: request.clone(), message: Box::new(message.clone()) };
        let admitted = drivers.admit(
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
        let task = task.clone();
        Ok(Some(Box::pin(async move {
            let sent = driver.input(None, task, input, admitted.response_claim, None);
            sent.await.map_err(|failure| failure.error)
        })))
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
