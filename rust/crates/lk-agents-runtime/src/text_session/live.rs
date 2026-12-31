use super::*;
use lk_agents_abi::errors::Invalid;
use lk_agents_abi::storage::{StorageError, Unapplied};
use lk_agents_abi::text_session::{LiveTurnOrigin, LiveTurnReport};
use lk_agents_core::a2a::task::machine::TaskEnding;
use lk_agents_net::task::ScopedTask;

pub(super) struct CommitWork {
    turn: u64,
    pub origin: LiveTurnOrigin,
    /// The task's outcome; `None` while the task has other open work.
    pub outcome: Option<TextSessionUpdate>,
    _task: ScopedTask,
    result: signal::Cell<Option<Result<(), StorageError>>>,
}

pub(super) async fn committed(work: &Option<CommitWork>) -> Result<(), StorageError> {
    let Some(work) = work else {
        return std::future::pending().await;
    };
    work.result.wait().await.unwrap_or_else(|_| {
        Err(StorageError::Invalid("the managed commit task ended without its receipt".into()))
    })
}

pub(crate) enum OwnerCommand {
    PrepareDialogue {
        source: String,
        messages: Vec<lk_agents_abi::ChatMessage>,
        done: crate::session::Receipt<lk_agents_abi::session::snapshot::SessionSnapshot>,
    },
    CommitDialogue {
        source: String,
        done: crate::session::Receipt<()>,
    },
    Close {
        done: crate::session::Receipt<()>,
    },
    /// Cancels the tasks of these sources, each with its task; the receipt names the sources
    /// whose handlers the conversation does not stop.
    CancelTasks {
        sources: Vec<(String, String)>,
        done: crate::session::Receipt<Vec<String>>,
    },
    /// Gives a task's saved ending to the requests that wait for it; the receipt names them.
    EndTask {
        ending: TaskEnding,
        done: crate::session::Receipt<Vec<String>>,
    },
}

pub(super) enum OwnerClose {
    Open,
    Requested(crate::session::Receipt<()>),
    Closed,
}

pub(crate) struct LiveControl {
    pub owner: mpsc::Sender<OwnerCommand>,
    pub cancel: CancellationToken,
    pub release: mpsc::Sender<Release>,
    pub progress: crate::agent_run::Progress,
    pub usage: signal::Cell<Usage>,
}

pub(crate) struct LiveInput {
    recording: Option<Arc<dyn RunRecording>>,
    pub output: Option<crate::agent_run::output::Target>,
    /// The turn's own context: its runs' thread and channel, not the session's first turn's.
    pub cx: telemetry::Cx,
    pub request: TextSessionRequest,
    pub agents: BTreeMap<String, TextSessionAgent>,
    pub updates: lk_agents_net::outbox::Outbox<TextSessionUpdate>,
}

pub(super) struct LiveRequest {
    pub recording: Option<Arc<dyn RunRecording>>,
    pub output: Option<crate::agent_run::output::Target>,
    pub cx: telemetry::Cx,
    pub request: TextSessionRequest,
    pub agents: BTreeMap<String, TextSessionAgent>,
    pub updates: lk_agents_net::outbox::Outbox<TextSessionUpdate>,
    pub task_id: String,
    /// How the task ended while a turn or a tool of this request still ran.
    pub ended: Option<TextSessionUpdate>,
}

impl Driver {
    pub(super) async fn owner_command(
        &mut self,
        command: OwnerCommand,
        effects: &mut VecDeque<SessionEffect>,
    ) {
        match command {
            OwnerCommand::CancelTasks { sources, done } => {
                if self.session.live_dialogue_pending() {
                    done.resolve(Err(StorageError::Unavailable(Unapplied::local(
                        "an opaque write is pending",
                    ))));
                } else {
                    let tasks: Vec<_> = sources.iter().map(|(_, task)| task.clone()).collect();
                    let ended = self.session.unowned_live_tasks(&tasks);
                    effects.extend(self.session.cancel_live_tasks(&tasks, self.clock.now()));
                    // a handler that has not called `agent.run` has no request here to cancel
                    let unowned = sources
                        .into_iter()
                        .filter(|(source, task)| {
                            ended.contains(task) || !self.live_requests.contains_key(source)
                        })
                        .map(|(source, _)| source)
                        .collect();
                    done.resolve(Ok(unowned));
                }
            }
            OwnerCommand::EndTask { ending, done } => done.resolve(Ok(self.end_task(ending).await)),
            OwnerCommand::Close { done } => match &self.owner_close {
                OwnerClose::Open => self.owner_close = OwnerClose::Requested(done),
                OwnerClose::Requested(_) | OwnerClose::Closed => done.resolve(Err(
                    StorageError::Invalid("the endpoint owner already requested close".into()),
                )),
            },
            OwnerCommand::PrepareDialogue { source, messages, done } => {
                done.resolve(self.session.prepare_live_dialogue(source, messages));
            }
            OwnerCommand::CommitDialogue { source, done } => {
                match self.session.commit_live_dialogue(&source, self.clock.now()) {
                    Ok(next) => {
                        effects.extend(next);
                        done.resolve(Ok(()));
                    }
                    Err(error) => done.resolve(Err(error)),
                }
            }
        }
    }

    pub(super) async fn admit_live(
        &mut self,
        input: LiveInput,
        effects: &mut VecDeque<SessionEffect>,
    ) {
        let LiveInput { request, agents, updates, output, cx, recording } = input;
        let result = (|| {
            let sink = request.session_sink.as_ref().ok_or_else(|| {
                StorageError::Invalid("a live turn requires its explicit session binding".into())
            })?;
            let origin = sink.live_origin().ok_or_else(|| {
                StorageError::Invalid("a live turn has no admitted endpoint identity".into())
            })?;
            let lk_agents_abi::ChatItem::Message(message) = &request.message else {
                return Err(StorageError::Invalid("a live turn requires a human message".into()));
            };
            // New handlers may lend fresh host context, but may not silently substitute a
            // different configured agent for an already running conversation.
            if agents.len() != self.agents.len()
                || agents.iter().any(|(name, agent)| {
                    self.agents
                        .get(name)
                        .is_none_or(|existing| existing.definition != agent.definition)
                })
            {
                return Err(StorageError::Invalid(
                    "the active live agent configuration differs".into(),
                ));
            }
            let next = self.session.admit_live(
                origin.clone(),
                message.clone(),
                request.delegated,
                self.clock.now(),
            )?;
            Ok((origin, next))
        })();
        match result {
            Ok((origin, next)) => {
                let task_id = origin.execution_id.clone();
                let request = LiveRequest {
                    request,
                    agents,
                    updates,
                    output,
                    cx,
                    recording,
                    task_id,
                    ended: None,
                };
                self.live_requests.insert(origin.request_id, request);
                effects.extend(next);
            }
            Err(error) => {
                updates
                    .send(TextSessionUpdate::Failed {
                        error: match error {
                            StorageError::Cancelled(_) => TextSessionError::Run(
                                lk_agents_abi::agent::run::RunError::Cancelled,
                            ),
                            error => TextSessionError::Storage(error),
                        },
                        input_requirements: Vec::new(),
                        provider_error: None,
                    })
                    .await;
            }
        }
    }

    pub(super) async fn send_invocation(&mut self, invocation: &str, update: TextSessionUpdate) {
        let updates = self
            .invocation_requests
            .get(invocation)
            .and_then(|request| self.live_requests.get(request))
            .map_or(&self.updates, |request| &request.updates);
        updates.send(update).await;
    }

    pub(super) async fn live_finished(
        &mut self,
        turn: u64,
        origin: LiveTurnOrigin,
        result: Box<Result<TextSessionTurn, TextSessionError>>,
        working: bool,
    ) -> Vec<SessionEffect> {
        // The failed invocation keeps its provider's original error, as outside live. A request
        // served by several invocations takes the one that kept a failure.
        let invocation = self
            .invocation_requests
            .iter()
            .filter(|(_, request)| **request == origin.request_id)
            .map(|(invocation, _)| invocation)
            .find(|invocation| self.work.get(*invocation).is_some_and(|w| w.failure.is_some()))
            .cloned();
        let provider_error = match result.as_ref() {
            Err(error) => self.provider_failure(invocation.as_deref(), error),
            Ok(_) => None,
        };
        let Some(request) = self.live_requests.get_mut(&origin.request_id) else {
            return self.session.handle(
                SessionEvent::PersistenceFailed(StorageError::Invalid(
                    "a live result lost its admitted request owner".into(),
                )),
                self.clock.now(),
            );
        };
        let sink =
            request.request.session_sink.clone().expect("admitted live request has a binding");
        if let Ok(turn) = result.as_ref()
            && let Err(error) = sink.stage_voice(turn.state.clone())
        {
            return self.session.handle(SessionEvent::PersistenceFailed(error), self.clock.now());
        }
        if working && let (Some(recording), Ok(turn)) = (&request.recording, result.as_ref()) {
            recording.progress(&turn.result);
        }
        let update = if !working {
            let output = self.output.take();
            Some(match (&request.ended, result.as_ref()) {
                (Some(TextSessionUpdate::Finished(ended)), own) => {
                    let mut settled = ended.clone();
                    // the outcome is the task's, the history and the usage are this request's own
                    let own = own
                        .clone()
                        .unwrap_or_else(|_| self.session.turn_without_output(Usage::default()));
                    settled.turn.state = own.state;
                    settled.turn.result.new_messages = own.result.new_messages;
                    settled.turn.result.all_messages = own.result.all_messages;
                    settled.turn.result.usage = own.result.usage;
                    TextSessionUpdate::Finished(settled)
                }
                (Some(ended), _) => ended.clone(),
                (None, Ok(turn)) => TextSessionUpdate::Finished(Box::new(TextSessionSettled {
                    turn: turn.clone(),
                    output,
                })),
                (None, Err(error)) => TextSessionUpdate::Failed {
                    error: error.clone(),
                    input_requirements: Vec::new(),
                    provider_error,
                },
            })
        } else {
            drop(self.output.take());
            None
        };
        let source = origin.clone();
        // Admission captures this source's authority and queues its native report before the
        // handler can observe Finished, close its binding, or return an older state snapshot.
        let committed = match sink
            .live_turn(&self.cx, LiveTurnReport { turn, origin, result, working })
            .await
        {
            Ok(committed) => committed,
            Err(error) => {
                return self
                    .session
                    .handle(SessionEvent::PersistenceFailed(error), self.clock.now());
            }
        };
        if let Some(update) = &update {
            if let (Some(recording), TextSessionUpdate::Finished(settled)) =
                (request.recording.take(), update)
            {
                recording.finish_run(&settled.turn.result);
            }
            request.updates.send(update.clone()).await;
        }
        let (done, receipt) = signal::once();
        let task = self.routing_background.tasks.scoped(
            &*self.spawner,
            "managed turn commit",
            async move { done.resolve(committed.await) },
        );
        self.live_commit = Some(CommitWork {
            turn,
            origin: source,
            outcome: update,
            _task: task,
            result: receipt,
        });
        Vec::new()
    }

    pub(super) fn live_committed(
        &mut self,
        result: Result<(), StorageError>,
    ) -> Option<SessionEvent> {
        let CommitWork { turn, origin, outcome, .. } = self.live_commit.take()?;
        if outcome.is_some() {
            self.live_requests.remove(&origin.request_id);
        }
        Some(SessionEvent::LiveTurnCommitted { turn, result })
    }

    /// Ends the task's requests that wait, and names them. One with a turn or a tool of its own
    /// still to end gets the ending after that.
    async fn end_task(&mut self, ending: TaskEnding) -> Vec<String> {
        let TaskEnding { task_id, open, result } = ending;
        let saved = self.live_commit.as_ref().and_then(|commit| {
            commit.outcome.clone().map(|outcome| (commit.origin.request_id.as_str(), outcome))
        });
        let answered = saved.as_ref().map(|(request, _)| *request);
        // another handler's question or `Working` beside work of the task is not its end
        if open
            && result.is_some()
            && self.session.unowned_live_tasks(std::slice::from_ref(&task_id)).is_empty()
        {
            return Vec::new();
        }
        let mut update = match result {
            Some(Ok(outcome)) => {
                let mut turn = self.session.turn_without_output(Usage::default());
                turn.result.outcome = outcome;
                TextSessionUpdate::Finished(Box::new(TextSessionSettled { turn, output: None }))
            }
            Some(Err(error)) => TextSessionUpdate::Failed {
                error: TextSessionError::Run(error),
                input_requirements: Vec::new(),
                provider_error: None,
            },
            None => match &saved {
                Some((_, outcome)) => outcome.clone(),
                None => return Vec::new(),
            },
        };
        // the usage counts once, for the request whose turn made the outcome
        if let TextSessionUpdate::Finished(settled) = &mut update {
            settled.turn.result.usage = Usage::default();
        }
        let mut released = Vec::new();
        for (id, request) in &mut self.live_requests {
            if request.task_id != task_id || Some(id.as_str()) == answered {
                continue;
            }
            if !self.session.owns_live_request(id) {
                // A waiting request already recorded its own progress. The final turn belongs
                // to the request that ended the task.
                if let (Some(recording), TextSessionUpdate::Finished(_)) =
                    (request.recording.take(), &update)
                {
                    recording
                        .finish_run(&self.session.turn_without_output(Usage::default()).result);
                }
                request.updates.send(update.clone()).await;
                released.push(id.clone());
            } else {
                request.ended.get_or_insert_with(|| update.clone());
            }
        }
        self.live_requests.retain(|id, _| !released.contains(id));
        released
    }
}

pub(super) fn attach(
    port: &CommandPort,
    request: TextSessionRequest,
    agents: BTreeMap<String, TextSessionAgent>,
    clock: Arc<dyn Clock>,
    output: Option<crate::agent_run::output::Target>,
    cx: telemetry::Cx,
    recording: Option<Arc<dyn RunRecording>>,
) -> Result<(runner::Updates, runner::Control), Invalid> {
    let live = port.live.as_ref().ok_or_else(|| {
        Invalid("this active conversation does not accept live endpoint turns".into())
    })?;
    let (updates, receiver) = lk_agents_net::outbox::outbox(UPDATE_QUEUE);
    port.enqueue_live(LiveInput { request, agents, updates, output, cx, recording })
        .map_err(|error| Invalid(error.to_string()))?;
    Ok((
        runner::Updates {
            cancel: CancellationToken::new(),
            receiver,
            clock,
            _driver: None,
            cancel_on_drop: false,
        },
        runner::Control {
            release: live.release.clone(),
            progress: live.progress.clone(),
            usage: live.usage.clone(),
            commands: port.clone(),
        },
    ))
}
