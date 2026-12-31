//! Execute shared conversation commands under a fresh scope while audio keeps running.

use std::sync::Arc;

use super::{Now, VoiceEvent, VoiceRuntime};
use crate::session::{Receipt, SessionCommand};
use lk_agents_abi::errors::ProviderError;
use lk_agents_abi::session::{
    InputAdmission, InputRequestRef, InputRoute, InputRoutingRequest, SessionCheckpoint,
    SessionInputCommand, snapshot::SessionSnapshot,
};
use lk_agents_abi::storage::{StorageError, Unapplied};
use lk_agents_core::session::{input, remote};
use lk_agents_net::{signal, task::ScopedTask};
use lk_agents_voice::agent_session::VoiceHostEvent;
use lk_agents_voice::events::SessionEvent;
use serde_json::Value;

/// The owner keeps the caller's receipt until the admitted write settles. Acquiring a scope
/// precedes every read or mutation, including when the previous speech released its lease.
pub(super) enum Work {
    Opening {
        command: SessionCommand,
        local: Vec<lk_agents_voice::agent_session::LocalInputDelivery>,
        read: Vec<lk_agents_abi::ChatItem>,
        _task: ScopedTask,
        result: signal::Cell<Option<Result<Arc<dyn SessionCheckpoint>, StorageError>>>,
    },
    Writing {
        write: ConversationWrite,
        local: Vec<lk_agents_voice::agent_session::LocalInputDelivery>,
        _task: ScopedTask,
        result: signal::Cell<Option<Result<Value, StorageError>>>,
    },
    /// The caller has ended; the admitted write and its scope still join session cleanup.
    Closing { _task: ScopedTask },
}

/// Each write retains its original command and correctly typed caller until the receipt.
pub(super) enum ConversationWrite {
    Flush {
        done: Receipt<Value>,
    },
    Input {
        command: SessionInputCommand,
        done: Receipt<()>,
        outcome: Result<(), StorageError>,
    },
    Remote {
        command: Box<lk_agents_abi::delegation::remote::RemoteCommand>,
        done: Receipt<Option<InputRequestRef>>,
        outcome: Result<Option<InputRequestRef>, StorageError>,
        retired: Option<InputRequestRef>,
    },
    Admission {
        request: Box<InputRoutingRequest>,
        verdict: Option<Result<InputRoute, ProviderError>>,
        done: Receipt<InputAdmission>,
        outcome: Result<InputAdmission, StorageError>,
    },
}

impl ConversationWrite {
    fn into_command(self) -> SessionCommand {
        match self {
            Self::Flush { done } => SessionCommand::Flush { done },
            Self::Input { command, done, .. } => SessionCommand::Input { command, done },
            Self::Remote { command, done, .. } => SessionCommand::Apply { command, done },
            Self::Admission { request, verdict, done, .. } => {
                SessionCommand::AdmitInput { request, verdict, done }
            }
        }
    }

    fn resolve(self, saved: Result<Value, StorageError>) {
        match self {
            Self::Flush { done } => done.resolve(saved),
            Self::Input { done, outcome, .. } => done.resolve(saved.and(outcome)),
            Self::Remote { done, outcome, .. } => done.resolve(saved.and(outcome)),
            Self::Admission { done, outcome, .. } => done.resolve(saved.and(outcome)),
        }
    }
}

pub(super) enum Advance {
    Opened(Result<Arc<dyn SessionCheckpoint>, StorageError>),
    Written(Result<Value, StorageError>),
}

pub(super) async fn checkpointed(work: &Option<Work>) -> Advance {
    match work {
        Some(Work::Opening { result, .. }) => {
            Advance::Opened(result.wait().await.unwrap_or_else(|_| {
                Err(StorageError::Unavailable(Unapplied::local(
                    "the checkpoint acquisition task ended",
                )))
            }))
        }
        Some(Work::Writing { result, .. }) => {
            Advance::Written(result.wait().await.unwrap_or_else(|_| {
                Err(StorageError::Unavailable(Unapplied::local(
                    "the conversation checkpoint task ended",
                )))
            }))
        }
        None | Some(Work::Closing { .. }) => std::future::pending().await,
    }
}

/// Input requests a message presented, recorded once the host holds every event up to the one
/// that told it of them: nothing reads them presented before the message is in its history.
pub(super) struct Presentation {
    /// Ends once the host's drain has taken the event.
    handed: signal::Cell<bool>,
    requests: Vec<InputRequestRef>,
    message_id: String,
}

/// The oldest presentation's event taken by the host; never while none waits.
pub(super) async fn handed(presentations: &std::collections::VecDeque<Presentation>) {
    match presentations.front() {
        Some(presentation) => presentation.handed.until(|_| false).await,
        None => std::future::pending().await,
    }
}

impl VoiceRuntime {
    /// The writer `event`'s delivery ends once the host has taken it, when it presents input
    /// requests.
    pub(super) fn presenting(&mut self, event: &VoiceHostEvent) -> Option<signal::Producer<bool>> {
        let (requests, message_id) = match event {
            VoiceHostEvent::Session(SessionEvent::ConversationItemAdded {
                item, presents, ..
            }) if !presents.is_empty() => (presents.clone(), item.id().to_owned()),
            VoiceHostEvent::Session(SessionEvent::InputPresented { requests, message_id }) => {
                (requests.clone(), message_id.clone())
            }
            _ => return None,
        };
        let (writer, handed) = signal::signal(false);
        self.presentations.push_back(Presentation { handed, requests, message_id });
        Some(writer)
    }

    /// Saves the oldest presentation, whose event the host has taken, as a conversation write.
    pub(super) fn present_handed(&mut self) {
        let presentation = self.presentations.pop_front().expect("a presentation was handed");
        let (done, _saved) = signal::once();
        self.conversation_command(SessionCommand::Input {
            command: lk_agents_abi::session::SessionInputCommand::Presented {
                requests: presentation.requests,
                message_id: presentation.message_id,
            },
            done,
        });
    }

    /// At close, once the host has taken the events or the teardown bound passed: the owner's
    /// last write, so a question heard as the call ends keeps its receipt.
    pub(super) async fn present_pending(&mut self) {
        let time = self.shared.time.clone();
        let deadline = time.now().saturating_add(lk_agents_abi::HOST_TEARDOWN_TIMEOUT);
        tokio::select! {
            biased;
            () = async {
                for presentation in &self.presentations {
                    presentation.handed.until(|_| false).await;
                }
            } => {}
            () = time.wait_until(deadline) => {}
        }
        let Some(sink) = self.session_sink.clone() else { return };
        if self.presentations.is_empty() {
            return;
        }
        let saved = async {
            let checkpoint = sink.checkpoint_voice(self.driver.checkpoint_history()).await?;
            // The owner's own last write, so it lands while the conversation closes.
            let mut state = self.staged_conversation()?;
            let presented =
                std::mem::take(&mut self.presentations).into_iter().map(|presentation| {
                    lk_agents_abi::session::SessionInputCommand::Presented {
                        requests: presentation.requests,
                        message_id: presentation.message_id,
                    }
                });
            input::apply(&mut state, presented.collect())?;
            sink.stage_voice(state)?;
            checkpoint.commit().await
        };
        if let Err(error) = saved.await {
            log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error;
                "the presentations heard as the session closed were not saved");
        }
    }

    pub(super) fn conversation_snapshot(&self) -> Result<SessionSnapshot, StorageError> {
        self.driver.admit_conversation()?;
        self.staged_conversation()
    }

    fn staged_conversation(&self) -> Result<SessionSnapshot, StorageError> {
        let state = self
            .session_sink
            .as_ref()
            .ok_or_else(|| StorageError::Invalid("the voice conversation has no binding".into()))?
            .restore()?
            .ok_or_else(|| StorageError::Invalid("the voice conversation has not opened".into()))?;
        self.driver.validate_conversation(&state)?;
        Ok(state)
    }

    pub(super) fn conversation_command(&mut self, command: SessionCommand) {
        if let Err(error) = self.driver.admit_conversation() {
            command.fail(error);
            return;
        }
        let Some(sink) = self.session_sink.clone() else {
            command.fail(StorageError::Invalid("the voice conversation has no binding".into()));
            return;
        };
        let history = self.driver.checkpoint_history();
        let read = history.items.clone();
        let (complete, result) = signal::once();
        let task = self.shared.tasks.scoped(
            &*self.shared.spawner,
            "acquire voice conversation checkpoint",
            async move {
                complete.resolve(sink.checkpoint_voice(history).await);
            },
        );
        self.conversation_work =
            Some(Work::Opening { command, local: Vec::new(), read, _task: task, result });
    }

    pub(super) fn conversation_advanced(&mut self, advance: Advance, now: Now) {
        let work = self.conversation_work.take().expect("a receipt has an owning operation");
        match (work, advance) {
            (Work::Opening { command, local, read, .. }, Advance::Opened(opened)) => {
                let scope = match opened {
                    Ok(scope) => scope,
                    Err(error) => {
                        command.fail(error.clone());
                        self.handle(VoiceEvent::ConversationStateFailed(error).into(), now);
                        return;
                    }
                };
                // Refuse a text-local continuation before projecting live voice history over it.
                if let Err(error) = self.conversation_snapshot() {
                    command.fail(error.clone());
                    self.handle(VoiceEvent::ConversationStateFailed(error).into(), now);
                    return;
                }
                if let Some(history) = scope.history() {
                    self.handle(VoiceEvent::StorageReloaded { read, history }.into(), now);
                }
                if let Err(error) = self.driver.admit_conversation() {
                    command.fail(error);
                    return;
                }
                // A lease reload can replace the binding even when the core's chat revision
                // stays equal. Re-publish the accepted words against that fresh native state.
                let effect = self.driver.conversation_history();
                self.perform_voice(vec![effect]);
                self.apply_conversation_command(command, scope, local);
            }
            (Work::Writing { mut write, mut local, .. }, Advance::Written(saved)) => {
                if let Err(error) = &saved
                    && self.driver.retry_conversation_checkpoint(error)
                {
                    self.conversation_command(write.into_command());
                    if let Some(Work::Opening { local: retained, .. }) = &mut self.conversation_work
                    {
                        *retained = local;
                    }
                    return;
                }
                let mut failed = saved.as_ref().err().cloned();
                if let Ok(saved) = &saved
                    && let ConversationWrite::Admission { outcome: Ok(admission), .. } = &mut write
                    && let Some(saved) = crate::persistence::session_state::conversation(saved)
                {
                    let withdrawn = input::take_withdrawn(admission, &saved);
                    if !withdrawn.is_empty() {
                        local.retain(|delivery| !withdrawn.contains(delivery.request()));
                        // the live view keeps the answer when it changed during the write
                        let staged = self.conversation_snapshot().and_then(|mut state| {
                            input::withdraw(&mut state, &withdrawn);
                            let sink = self.session_sink.as_ref();
                            sink.expect("a snapshot has a binding").stage_voice(state)
                        });
                        failed = staged.err();
                        self.publish_local_input_candidates();
                    }
                }
                if saved.is_ok() {
                    for delivery in local {
                        self.handle(
                            VoiceEvent::LocalInputDelivered(Box::new(delivery)).into(),
                            now,
                        );
                    }
                }
                if saved.is_ok()
                    && let ConversationWrite::Admission { request, outcome: Ok(admission), .. } =
                        &write
                {
                    self.handle(
                        VoiceEvent::InputReserved {
                            message: request.message.clone(),
                            admission: admission.clone(),
                        }
                        .into(),
                        now,
                    );
                }
                if saved.is_ok()
                    && let ConversationWrite::Remote {
                        retired: Some(request), outcome: Ok(_), ..
                    } = &write
                {
                    self.handle(
                        VoiceEvent::RemoteInputRetired { request: request.clone() }.into(),
                        now,
                    );
                }
                write.resolve(saved);
                if let Some(error) = failed {
                    self.handle(VoiceEvent::ConversationStateFailed(error).into(), now);
                }
            }
            _ => unreachable!("each receipt matches its owner's phase"),
        }
    }

    pub(super) fn apply_conversation_command(
        &mut self,
        command: SessionCommand,
        scope: Arc<dyn SessionCheckpoint>,
        local: Vec<lk_agents_voice::agent_session::LocalInputDelivery>,
    ) {
        let mut state = match self.conversation_snapshot() {
            Ok(state) => state,
            Err(error) => {
                command.fail(error.clone());
                let _ = self.reports.send(VoiceEvent::ConversationStateFailed(error));
                return;
            }
        };
        let write = match command {
            SessionCommand::LiveInput(input) => {
                SessionCommand::LiveInput(input)
                    .fail(StorageError::Invalid("this owner is not a live text endpoint".into()));
                return;
            }
            SessionCommand::RoutingContext {
                remote_id,
                endpoint,
                proposed,
                selected_task,
                offered,
                done,
            } => {
                done.resolve(lk_agents_core::delegation::remote::routing::request(
                    &state,
                    &remote_id,
                    &endpoint,
                    proposed,
                    selected_task.as_deref(),
                    &offered,
                ));
                return;
            }
            SessionCommand::AdmitCall { request, verdict, usage, candidate, drivers, done } => {
                self.driver.routing_usage(&usage);
                let admitted =
                    lk_agents_core::delegation::remote::routing::admit(&state, &request, verdict)
                        .and_then(|admission| {
                            drivers.admit(
                                &state,
                                &request.remote_id,
                                &request.endpoint,
                                admission,
                                candidate.clone(),
                            )
                        });
                if let Ok(receipt) = &admitted
                    && let Some(caller) = candidate.upgrade()
                    && let Some(output) = caller.output_id()
                {
                    // New work owns its output. A continuation belongs to the original call.
                    let target = receipt.driver.as_ref().and_then(|driver| driver.output_id());
                    self.driver.remote_call_admitted(output, target.unwrap_or(output));
                }
                done.resolve(admitted);
                return;
            }
            SessionCommand::RemoteDriver { remote_id, endpoint, task, claimant, drivers, done } => {
                let owner = drivers.get(&state, &remote_id, &endpoint, &task);
                // The peer can merge new work into a live task. Record the actual destination
                // before the tool returns and the reply plans its next model request.
                if let Ok(Some(driver)) = &owner
                    && let Some(caller) = claimant.and_then(|weak| weak.upgrade())
                    && !Arc::ptr_eq(driver, &caller)
                    && driver.same_configuration(caller.as_ref())
                    && let (Some(output), Some(target)) = (caller.output_id(), driver.output_id())
                {
                    self.driver.remote_call_admitted(output, target);
                }
                done.resolve(owner);
                return;
            }
            SessionCommand::CancelRemote {
                target,
                scope,
                candidate,
                retry_after,
                drivers,
                done,
            } => {
                done.resolve(crate::session::admit_cancellation(
                    &state,
                    &drivers,
                    target,
                    scope.as_ref(),
                    candidate,
                    retry_after.as_deref(),
                ));
                return;
            }
            SessionCommand::CancelTask {
                remote_id,
                endpoint,
                task_id,
                scope,
                candidate,
                drivers,
                done,
            } => {
                done.resolve(crate::session::admit_task_cancellation(
                    &state,
                    &drivers,
                    remote_id,
                    endpoint,
                    &task_id,
                    scope.as_ref(),
                    candidate,
                ));
                return;
            }
            SessionCommand::CancelOutcome { target, done } => {
                done.resolve(crate::session::cancel_outcome(&state, &target));
                return;
            }
            SessionCommand::SendContext { remote_id, endpoint, task_id, answer, done } => {
                let result = remote::state(&state, &remote_id, &endpoint).map(|remote| {
                    lk_agents_core::delegation::remote::transcript::context(
                        &state,
                        &remote_id,
                        remote,
                        task_id.as_deref(),
                        answer.as_ref(),
                    )
                });
                done.resolve(result);
                return;
            }
            SessionCommand::Recover { remote_id, endpoint, target, done } => {
                let result = remote::state(&state, &remote_id, &endpoint).and_then(|remote| {
                    remote
                        .map(|remote| remote::recover(remote, &target))
                        .transpose()
                        .map(Option::flatten)
                });
                done.resolve(result);
                return;
            }
            SessionCommand::Input { command, done } => {
                let outcome = input::apply(&mut state, vec![command.clone()]);
                ConversationWrite::Input { command, done, outcome }
            }
            SessionCommand::Apply { command, done } => {
                let previous = remote::open_question(&state, &command);
                let outcome = self
                    .driver
                    .admit_remote(&command.input)
                    .and_then(|()| remote::apply(&mut state, *command.clone()));
                let retired = match &command.input {
                    lk_agents_abi::delegation::remote::RemoteInput::Prepare {
                        input_request,
                        ..
                    } => input_request.clone(),
                    _ => previous.filter(|question| {
                        remote::open_question(&state, &command).as_ref() != Some(question)
                    }),
                };
                ConversationWrite::Remote { command, done, outcome, retired }
            }
            SessionCommand::AdmitInput { request, verdict, done } => {
                let outcome = input::route(
                    &mut state,
                    &request.message,
                    &request.candidates,
                    verdict.clone(),
                )
                .map_err(|error| StorageError::Invalid(error.0));
                ConversationWrite::Admission { request, verdict, done, outcome }
            }
            SessionCommand::Flush { done } => ConversationWrite::Flush { done },
        };
        let local = match self.driver.readmit_local_responses(&mut state, local) {
            Ok(local) => local,
            Err(error) => {
                write.into_command().fail(error.clone());
                let _ = self.reports.send(VoiceEvent::ConversationStateFailed(error));
                return;
            }
        };
        // A refused projection can retain valid protocol evidence. Persist that evidence
        // before acknowledging either outcome, as the text owner does.
        if let Err(error) =
            self.session_sink.as_ref().expect("snapshot has a binding").stage_voice(state)
        {
            write.into_command().fail(error.clone());
            let _ = self.reports.send(VoiceEvent::ConversationStateFailed(error));
            return;
        }
        // A presented question can now take the person's answer.
        if matches!(write, ConversationWrite::Input { .. }) {
            self.publish_local_input_candidates();
        }
        let (complete, result) = signal::once();
        let task = self.shared.tasks.scoped(
            &*self.shared.spawner,
            "voice conversation command checkpoint",
            async move {
                complete.resolve(scope.commit().await);
            },
        );
        self.conversation_work = Some(Work::Writing { write, local, _task: task, result });
    }

    pub(super) fn close_conversation(&mut self) {
        self.conversation.close();
        while let Ok(command) = self.conversation.try_recv() {
            command.fail(StorageError::Cancelled("the voice conversation ended".into()));
        }
        match self.conversation_work.take() {
            Some(Work::Writing { write, _task, .. }) => {
                write.into_command().fail(StorageError::Cancelled(
                    "the voice conversation ended during its write".into(),
                ));
                self.conversation_work = Some(Work::Closing { _task });
            }
            Some(Work::Opening { command, .. }) => command.fail(StorageError::Cancelled(
                "the voice conversation ended before its checkpoint".into(),
            )),
            None | Some(Work::Closing { .. }) => {}
        }
    }
}
