use super::{Phase, Session};
use crate::session::{InputCandidate, input};
use lk_agents_abi::session::{InputObservation, SessionInputCommand};
use lk_agents_abi::storage::StorageError;
use lk_agents_abi::{ChatMessage, Role};

impl Session {
    pub(super) fn route_input(
        &mut self,
        message: ChatMessage,
        now: lk_agents_abi::Ts,
        effects: &mut Vec<super::SessionEffect>,
    ) {
        let human = self.freeze_input(message, &self.state.execution_id, self.delegated);
        self.route_frozen_input(human, now, effects);
    }

    /// The questions a turn on `execution` can answer. A delegating caller names the task it
    /// answers, so its turn is offered only the questions asked on that task, and never one that
    /// no task was asked. `message` is the turn's own when it may not be recorded yet.
    pub(super) fn offered(
        &self,
        message: Option<&ChatMessage>,
        execution: &str,
        delegated: bool,
    ) -> Vec<InputCandidate> {
        use crate::delegation::remote::routing;
        let mut offered = match message {
            Some(message) => routing::offered_to(&self.state, message),
            None => routing::offered(&self.state),
        };
        offered.retain(|asked| {
            !delegated || input::asked_by(&self.state, &asked.reference).contains(execution)
        });
        offered
    }

    /// The questions a message can answer as it arrives, and the dialogue to judge it in: a
    /// delegated message is judged in its own execution's dialogue.
    pub(super) fn freeze_input(
        &self,
        message: ChatMessage,
        execution: &str,
        delegated: bool,
    ) -> crate::session::live::FrozenHuman {
        let offered = self.offered(Some(&message), execution, delegated);
        let (candidates, others): (Vec<_>, Vec<_>) = self
            .input_candidates()
            .into_iter()
            .partition(|asked| offered.iter().any(|kept| kept.reference == asked.reference));
        let mut history = self.state.chat_history.clone();
        if delegated && !candidates.is_empty() {
            let presents = |asked: &[InputCandidate], said: &ChatMessage| {
                asked.iter().any(|asked| asked.presentation.id == said.id)
            };
            history.retain(|said| {
                presents(&candidates, said)
                    || !presents(&others, said)
                        && input::execution_of(&self.state, &said.id)
                            .is_none_or(|on| on == execution)
            });
        }
        crate::session::live::FrozenHuman { message, candidates, offered, history, delegated }
    }

    /// Input received behind a live body keeps the occurrences the person could actually
    /// answer then. A question presented while it waited cannot become a new answer target.
    pub(super) fn route_frozen_input(
        &mut self,
        human: crate::session::live::FrozenHuman,
        now: lk_agents_abi::Ts,
        effects: &mut Vec<super::SessionEffect>,
    ) {
        let crate::session::live::FrozenHuman { message, candidates, offered, history, .. } = human;
        if candidates.is_empty() || message.raw_text_content().unwrap_or_default().trim().is_empty()
        {
            self.invoke_offered(Some(message), Some(offered), Vec::new(), now, effects);
        } else {
            let request_id = self.mint("input_route");
            effects.push(super::SessionEffect::RouteInput(crate::session::InputRoutingRequest {
                request_id: request_id.clone(),
                message: message.clone(),
                history,
                candidates: candidates.clone(),
            }));
            self.phase = Phase::Routing { request_id, message, candidates, offered };
        }
    }

    pub(super) fn input_routed(
        &mut self,
        request_id: String,
        result: Option<Result<super::InputRoute, lk_agents_abi::errors::ProviderError>>,
        usage: lk_agents_abi::usage::Usage,
        now: lk_agents_abi::Ts,
        effects: &mut Vec<super::SessionEffect>,
    ) {
        let Phase::Routing { request_id: current, message, candidates, offered } = &self.phase
        else {
            return;
        };
        if *current != request_id {
            return;
        }
        let message = message.clone();
        let offered = offered.clone();
        self.usage.add(&usage);
        let admission = match input::route(&mut self.state, &message, candidates, result) {
            Ok(admission) => admission,
            Err(error) => {
                let Some(current) = self
                    .state
                    .chat_history
                    .iter()
                    .find(|current| current.id == message.id && current.role == Role::User)
                    .cloned()
                else {
                    self.finish(
                        Err(super::TextSessionError::Routing(super::RoutingError::InvalidState(
                            error.0,
                        ))),
                        effects,
                    );
                    return;
                };
                // Transcript revisions keep their identity. Earlier words cannot authorize
                // the revision, even when the old verdict selected the same occurrence.
                self.route_input(current, now, effects);
                return;
            }
        };
        let asked_by_task = admission.requests.iter().any(|question| {
            question.remote().is_none() && !input::asked_by(&self.state, question).is_empty()
        });
        if self.recording && asked_by_task {
            effects.push(super::SessionEffect::SaveInput(Box::new(self.state.clone())));
            self.phase = Phase::Admitted { message, admission, offered };
        } else {
            self.invoke_admitted(message, admission, &offered, now, effects);
        }
    }

    pub(super) fn input_saved(
        &mut self,
        saved: &super::SessionSnapshot,
        now: lk_agents_abi::Ts,
        effects: &mut Vec<super::SessionEffect>,
    ) {
        let Phase::Admitted { message, admission, offered } = &self.phase else { return };
        let (message, offered) = (message.clone(), offered.clone());
        let mut admission = admission.clone();
        let withdrawn = input::take_withdrawn(&mut admission, saved);
        input::withdraw(&mut self.state, &withdrawn);
        self.invoke_admitted(message, admission, &offered, now, effects);
    }

    fn invoke_admitted(
        &mut self,
        message: ChatMessage,
        admission: super::InputAdmission,
        offered: &[InputCandidate],
        now: lk_agents_abi::Ts,
        effects: &mut Vec<super::SessionEffect>,
    ) {
        // The current agent receives the same human message exactly once and a private
        // framework observation. It does not lose the conversational floor to the detector.
        let note = match admission.observation {
            InputObservation::Note(note) | InputObservation::Unclear(note) => note,
            InputObservation::None => String::new(),
            InputObservation::Unrouted => {
                let frame = &self.state.frames[&self.state.active_frame_id];
                let tools = &self.config.agents[&frame.agent_name].definition.tools;
                input::unrouted(&admission.offered, tools.iter(), |_| false)
            }
        };
        if !note.is_empty() {
            let id = self.mint("input_route");
            let observation = ChatMessage::text(id, Role::System, note, self.stamp(now));
            self.active_frame_mut().history.push(observation.into());
        }
        self.phase = Phase::NotStarted;
        let offered = crate::delegation::remote::routing::refresh_offered(&self.state, offered);
        self.invoke_offered(Some(message), Some(offered), Vec::new(), now, effects);
    }

    pub fn input(&mut self, command: SessionInputCommand) -> Result<(), StorageError> {
        if matches!(self.phase, Phase::Done) {
            return Err(StorageError::Invalid("the conversation owner has ended".into()));
        }
        if (self.closing || self.persistence_failure.is_some())
            && !matches!(command, SessionInputCommand::Presented { .. })
        {
            return Err(StorageError::Invalid("the conversation owner is closing".into()));
        }
        input::apply(&mut self.state, vec![command])
    }

    pub fn admit_input(
        &mut self,
        request: super::InputRoutingRequest,
        verdict: Option<Result<super::InputRoute, lk_agents_abi::errors::ProviderError>>,
    ) -> Result<super::InputAdmission, StorageError> {
        if self.closing || self.persistence_failure.is_some() || matches!(self.phase, Phase::Done) {
            return Err(StorageError::Invalid("the conversation owner is closing or ended".into()));
        }
        input::route(&mut self.state, &request.message, &request.candidates, verdict)
            .map_err(|error| StorageError::Invalid(error.0))
    }
    pub fn input_candidates(&self) -> Vec<InputCandidate> {
        input::candidates(&self.state)
    }
}
