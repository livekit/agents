//! A task driver serializes exchange replacement, native continuations and reconciliation.

use super::*;
use lk_agents_core::a2a::client::ClientError;
use lk_agents_core::delegation::remote::ObservationLoss;

/// How long an outcome waits for the read that shows which change the task took last.
const LAST_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(1500);

/// Whether the peer refused a message because its task has ended: only the state in the error's
/// data says so.
fn refused_ended_task(error: &ClientError) -> bool {
    matches!(error, ClientError::Rpc { code, data: Some(data), .. }
        if *code == a2a::error_code::UNSUPPORTED_OPERATION
            && data
                .get("taskState")
                .and_then(|state| serde_json::from_value::<a2a::TaskState>(state.clone()).ok())
                .is_some_and(|state| state.is_terminal()))
}

impl Delegation {
    fn check_configuration(&self, existing: &dyn RemoteTaskDriver) -> Result<(), AgentClientError> {
        if !existing.same_configuration(self.driver.as_ref()) {
            return Err(AgentClientError::InvalidInput(
                "this remote id has a different live configuration; use distinct remote ids".into(),
            ));
        }
        Ok(())
    }

    pub(super) async fn send_prepared(
        &mut self,
        arguments: Value,
        structured: bool,
    ) -> Result<Result<Reply, ClientError>, AgentClientError> {
        let identity = self.interaction.0.lock().policy.snapshot();
        let input = identity.input_request;
        let mut context =
            self.send_context(identity.pending_task_id.as_deref(), input.as_ref()).await?;
        let message = self.interaction.message(
            arguments,
            structured,
            self.client.offers_extension(),
            &[],
            self.request.shared.clone(),
            context.default_context.take(),
        )?;
        Ok(self.send(message, None, input, context).await)
    }

    async fn send_context(
        &mut self,
        task: Option<&str>,
        answer: Option<&lk_agents_abi::session::InputRequestRef>,
    ) -> Result<lk_agents_abi::session::RemoteSendContext, AgentClientError> {
        if let Some(owner) = &self.request.owner {
            let id = self.interaction.0.lock().policy.snapshot().id;
            return owner
                .send_context(&id.remote_id, &id.endpoint, task, answer)
                .await
                .map_err(input_error);
        }
        let mut context = lk_agents_abi::session::RemoteSendContext::default();
        if let Some(history) = &self.request.history {
            context.transcript = lk_agents_core::delegation::remote::transcript::initial(history);
        }
        Ok(context)
    }

    pub(super) async fn send(
        &mut self,
        message: Message,
        origin: Option<lk_agents_abi::session::ToolCallRef>,
        input_request: Option<lk_agents_abi::session::InputRequestRef>,
        context: lk_agents_abi::session::RemoteSendContext,
    ) -> Result<Reply, ClientError> {
        let observer = self.observer_for_input(
            lk_agents_net::strings::shortuuid("request_"),
            origin,
            input_request,
        );
        let message = MessageInput::Message(Box::new(message));
        let mut message = lk_agents_net::a2a_client::host::message_to_wire(message)
            .map_err(|error| ClientError::InvalidInput(error.to_string()))?;
        if self.request.history.is_some()
            && self.client.offers_extension()
            && !context.transcript.is_empty()
        {
            let part = CallerHistory::delegation_part(&context)
                .map_err(|error| ClientError::Protocol(error.to_string()))?;
            message.parts.push(part);
        }
        self.client.send_observed(message, None, None, None, &self.request.cx, observer).await
    }

    /// `None` means the peer admitted work onto an already-owned task. Its duplicate local
    /// stream has closed; the existing driver retains progress and result ownership.
    /// `call_id` is the call whose message the peer just took, none for a subscription. Its
    /// owner learns that before anything reads this reply, so before the outcome it brings.
    pub(super) async fn claim_reply(
        &mut self,
        reply: Reply,
        call_id: Option<&str>,
    ) -> Result<Option<Owned<Reply>>, AgentClientError> {
        let reply = self.own_reply(reply);
        let elsewhere = if reply.task_id.is_empty() {
            None
        } else {
            let task = lk_agents_abi::delegation::remote::RemoteTaskRef {
                task_id: reply.task_id.clone(),
                context_id: reply.thread_id.clone(),
            };
            self.driver_elsewhere(&task).await?
        };
        if call_id.is_some() {
            self.unconfirmed.clear();
        }
        self.call_forwarded(
            call_id,
            elsewhere.as_ref().map_or(self.driver.call_id(), |d| d.call_id()),
        );
        let Some(driver) = elsewhere else { return Ok(Some(reply)) };
        close_observation(reply).await?;
        driver.reconcile().await;
        Ok(None)
    }

    fn call_forwarded(&self, call_id: Option<&str>, first_call_id: &str) {
        if let (Some(owner), Some(call_id)) = (&self.request.owner, call_id)
            && call_id != first_call_id
        {
            owner.call_forwarded(call_id, first_call_id);
        }
    }

    pub(super) async fn driver_elsewhere(
        &mut self,
        task: &lk_agents_abi::delegation::remote::RemoteTaskRef,
    ) -> Result<Option<Arc<dyn RemoteTaskDriver>>, AgentClientError> {
        if let Some(owner) = &self.request.owner {
            let identity = self.interaction.0.lock().policy.snapshot().id;
            let ours: Arc<dyn RemoteTaskDriver> = self.driver.clone();
            if let Some(existing) = owner
                .remote_driver(
                    &identity.remote_id,
                    &identity.endpoint,
                    task,
                    Some(Arc::downgrade(&ours)),
                )
                .await
                .map_err(input_error)?
            {
                self.check_configuration(existing.as_ref())?;
                if !Arc::ptr_eq(&existing, &ours) {
                    return Ok(Some(existing));
                }
            }
        }
        Ok(None)
    }

    pub(super) async fn message_command(
        &mut self,
        command: driver::Command,
        reply: &mut Option<Owned<Reply>>,
    ) -> Result<Option<RemoteEvent>, AgentClientError> {
        if let driver::Message::Cancel { task, retry_after } = &command.message {
            return self
                .cancel_command(task.clone(), retry_after.clone(), command.done, reply)
                .await;
        }
        let response_claim = command.response_claim;
        let message = match &command.message {
            driver::Message::Input { task, input } => {
                let followed = self.interaction.0.lock().policy.snapshot().pending_task_id;
                if followed.is_some_and(|id| id != task.task_id) {
                    // its task was merged into the one now followed, which it never named
                    drop(response_claim);
                    let error = lk_agents_core::session::remote::TASK_ENDED.into();
                    command.done.not_taken(AgentClientError::InvalidInput(error), false);
                    return Ok(None);
                }
                match self.interaction.task_message(input) {
                    Ok(message) => Some(message),
                    Err(error) => {
                        drop(response_claim);
                        command.done.resolve(Err(error));
                        return Ok(None);
                    }
                }
            }
            driver::Message::Reconcile if reply.is_some() => {
                // the open stream brings what a read would, and the peer may refuse a new one
                command.done.resolve(Ok(()));
                return Ok(None);
            }
            driver::Message::Resume { .. } | driver::Message::Reconcile => None,
            driver::Message::Cancel { .. } => {
                unreachable!("task controls are handled before messages")
            }
        };
        let message_id = match &command.message {
            driver::Message::Resume { request, .. } => Some(request.message.message_id.clone()),
            _ => message.as_ref().and_then(|message| message.message_id.clone()),
        };
        // The old source is fully closed before another exchange starts, so an artifact delta
        // can never be observed by two local response streams for this task.
        if let Some(previous) = reply.take() {
            close_observation(previous).await?;
        }
        let answers = matches!(&command.message,
            driver::Message::Input { input, .. } if input.input_request.is_some());
        let sent = match command.message {
            driver::Message::Input { input, .. } => {
                let message = message.expect("the message was built before closing the old reply");
                match self
                    .send_context(message.task_id.as_deref(), input.input_request.as_ref())
                    .await
                {
                    Ok(context) => {
                        Ok(self.send(message, command.origin, input.input_request, context).await)
                    }
                    Err(error) => Err(error),
                }
            }
            driver::Message::Resume { request_id, request, streaming, input_request } => {
                let observer =
                    self.observer_for_input(request_id, command.origin, input_request)
                        .ok_or_else(|| protocol("a recovered send needs its native owner"))?;
                Ok(self.client.resume_send(*request, streaming, &self.request.cx, observer).await)
            }
            driver::Message::Reconcile => {
                drop(response_claim);
                let event = self.reconcile_task().await;
                // The read belongs to this original call. The duplicate operation that
                // requested observation was already admitted and must not become a retry.
                command.done.resolve(Ok(()));
                return event.map(Some);
            }
            driver::Message::Cancel { .. } => {
                unreachable!("task controls are handled before messages")
            }
        };
        let refused = matches!(&sent, Ok(Err(error)) if refused_ended_task(error));
        let arrived = self.journal.as_ref().is_some_and(|sent| sent.may_have_arrived());
        // an error reply, a rejection or an unavailable server says that nothing was taken
        let lost = match &sent {
            Ok(Err(ClientError::Protocol(_))) => arrived,
            Ok(Err(ClientError::Transport(error))) => {
                error.status_code.map_or(arrived, |status| !matches!(status, 400..=499 | 503))
            }
            _ => false,
        };
        let sent = match sent {
            Ok(Ok(reply)) => self.claim_reply(reply, command.call_id.as_deref()).await,
            Ok(Err(error)) => Err(error.into()),
            Err(error) => Err(error),
        };
        drop(response_claim);
        match sent {
            Ok(Some(sent)) => {
                *reply = Some(sent);
                command.done.resolve(Ok(()));
                Ok(None)
            }
            Ok(None) => {
                command.done.resolve(Ok(()));
                Ok(Some(settled(facts::FORWARDED)))
            }
            Err(mut error) => {
                let change = message_id.clone().zip(command.call_id.clone()).filter(|_| lost);
                if !refused && !self.commands.is_empty() {
                    // A failed input does not discard a different, already-admitted message.
                    let error = change.as_ref().map_or(error, |_| AgentClientError::Unconfirmed);
                    self.unconfirmed.extend(change);
                    command.done.resolve(Err(error));
                    return Ok(None);
                }
                // A send may have committed before losing its acknowledgement, or the task may
                // have ended while the old stream closed. Read it before the sender hears of
                // the failure, and never send to it again.
                let asked = self.interaction.0.lock().policy.snapshot();
                if refused {
                    *self.driver.refused.lock() = asked.pending_task_id.clone();
                }
                let event = self.reconcile_task().await;
                // only the message's own id in the task's history proves that the peer took it
                let taken = !refused
                    && message_id.as_ref().is_some_and(|id| {
                        self.journal.as_ref().is_some_and(|read| read.observed_message(id))
                    });
                let ended = matches!(event, Ok(RemoteEvent::Outcome { .. }));
                if refused {
                    error = AgentClientError::InvalidInput(
                        lk_agents_core::session::remote::TASK_ENDED.into(),
                    );
                }
                // An answer belongs to the task that asked. A follow-up keeps its own error.
                if answers && ended {
                    error = AgentClientError::Ended(Box::new(error));
                }
                if taken {
                    self.unconfirmed.clear();
                    self.call_forwarded(command.call_id.as_deref(), self.driver.call_id());
                    command.done.resolve(Ok(()));
                } else if let Some(change) = change
                    && matches!(event, Ok(RemoteEvent::Follow { .. }))
                {
                    // a peer can take a message before its task shows it
                    self.unconfirmed.push(change);
                    command.done.resolve(Err(AgentClientError::Unconfirmed));
                } else if refused {
                    command.done.not_taken(error, true);
                } else {
                    command.done.resolve(Err(error));
                }
                // The task still waits on the question the session already has: so does its call.
                if self.request.live
                    && matches!(event, Ok(RemoteEvent::InputRequired { .. }))
                    && self.journal.as_ref().is_some_and(|read| read.observed_input().is_none())
                {
                    self.interaction
                        .0
                        .lock()
                        .policy
                        .retain_input_request(asked.input_request)
                        .map_err(protocol)?;
                    return Ok(None);
                }
                let merged = matches!(&event, Ok(RemoteEvent::Follow { task_id, .. })
                    if asked.pending_task_id.as_ref() != Some(task_id));
                if !taken && !merged && !(refused && ended) && !self.commands.is_empty() {
                    return Ok(None);
                }
                event.map(Some)
            }
        }
    }

    /// Retrying a local wait never creates a second observation of an already-owned task.
    /// An undispatched operation keeps its exact saved message and journal identity. Returns what
    /// the call reads when another call's driver observes the task.
    pub(super) async fn recover_live(
        &mut self,
        recovery: &RemoteRecovery,
    ) -> Result<Option<&'static str>, AgentClientError> {
        let task = match recovery {
            RemoteRecovery::GetTask(task) => task.clone(),
            RemoteRecovery::Dispatch { request, .. } => match request.as_ref() {
                A2ARequest::Send(send) => match (&send.message.task_id, &send.message.context_id) {
                    (Some(task_id), Some(context_id)) => {
                        lk_agents_abi::delegation::remote::RemoteTaskRef {
                            task_id: task_id.clone(),
                            context_id: context_id.clone(),
                        }
                    }
                    _ => return Ok(None),
                },
                _ => return Ok(None),
            },
            RemoteRecovery::Observed(_) | RemoteRecovery::Uncertain => return Ok(None),
        };
        let Some(owner) = &self.request.owner else { return Ok(None) };
        let identity = self.interaction.0.lock().policy.snapshot().id;
        let Some(driver) = owner
            .remote_driver(&identity.remote_id, &identity.endpoint, &task, None)
            .await
            .map_err(input_error)?
        else {
            return Ok(None);
        };
        self.check_configuration(driver.as_ref())?;
        Ok(match recovery {
            RemoteRecovery::Dispatch { request_id, request, streaming, input_request } => {
                let A2ARequest::Send(send) = request.as_ref() else {
                    return Err(protocol("a recovered task message needs its saved send"));
                };
                let resumed = driver
                    .resume(
                        self.driver.call_id(),
                        request_id.clone(),
                        send.clone(),
                        *streaming,
                        input_request.clone(),
                        self.request.origin.clone(),
                    )
                    .await;
                match resumed {
                    Err(AgentClientError::Unconfirmed) => Some(facts::UNCONFIRMED),
                    resumed => resumed.map(|()| Some(facts::FORWARDED))?,
                }
            }
            RemoteRecovery::GetTask(_) => {
                driver.reconcile().await;
                Some(facts::TRACKED)
            }
            RemoteRecovery::Observed(_) | RemoteRecovery::Uncertain => None,
        })
    }

    /// The observation stream ended or failed before an outcome. A known task is followed on
    /// a fresh stream, or read once; the operation that created it is never sent again. `None`
    /// continues with the recovered observation.
    pub(super) async fn observation_lost(
        &mut self,
        reply: &mut Option<Owned<Reply>>,
        error: AgentClientError,
    ) -> Result<Option<RemoteEvent>, AgentClientError> {
        if let Some(lost) = reply.take() {
            close_observation(lost).await?;
        }
        let streaming = self.client.offers_streaming();
        let max_retry = self.request.conn_options.max_retry;
        let loss = self.interaction.0.lock().policy.observation_lost(streaming, max_retry);
        self.observe(loss, reply, Err(error)).await
    }

    /// Goes on with the open task that has this call's work. `None` continues with its stream.
    pub(super) async fn follow(
        &mut self,
        task_id: String,
        context_id: String,
        reply: &mut Option<Owned<Reply>>,
    ) -> Result<Option<RemoteEvent>, AgentClientError> {
        if let Some(done) = reply.take() {
            close_observation(done).await?;
        }
        if self.followed.last() != Some(&task_id) {
            if self.followed.contains(&task_id) {
                return Err(protocol("the remote tasks were merged into each other"));
            }
            self.followed.push(task_id.clone());
        }
        let task = lk_agents_abi::delegation::remote::RemoteTaskRef { task_id, context_id };
        if let Some(driver) = self.driver_elsewhere(&task).await? {
            driver.reconcile().await;
            return Ok(Some(settled(facts::TRACKED)));
        }
        let task =
            lk_agents_core::a2a::rpc::TaskRef { id: task.task_id, context_id: task.context_id };
        let next = if self.client.offers_streaming() {
            ObservationLoss::Resubscribe(task)
        } else {
            ObservationLoss::Snapshot(task)
        };
        self.observe(next, reply, Ok(settled(facts::UNWATCHED))).await
    }

    /// Follows a known task on a fresh stream, or reads it once when the peer cannot stream it.
    /// `unwatched` is what the call ends with when the task still works after that read.
    async fn observe(
        &mut self,
        mut next: ObservationLoss,
        reply: &mut Option<Owned<Reply>>,
        unwatched: Result<RemoteEvent, AgentClientError>,
    ) -> Result<Option<RemoteEvent>, AgentClientError> {
        if let ObservationLoss::Resubscribe(task) = next {
            let observer = self.observer();
            match self
                .client
                .subscribe_observed(task.clone(), None, &self.request.cx, observer)
                .await
            {
                Ok(followed) => {
                    *reply = self.claim_reply(followed, None).await?;
                    return Ok(reply.is_none().then(|| settled(facts::TRACKED)));
                }
                Err(failure) => match ObservationLoss::resubscribe_failed(task, &failure) {
                    ObservationLoss::Unknown => return unwatched.and(Err(failure.into())),
                    read => next = read,
                },
            }
        }
        let ObservationLoss::Snapshot(task) = next else { return unwatched.map(Some) };
        let observer = self.observer();
        let task = self.client.get_task(task, &self.request.cx, observer).await?;
        match self.interaction.reconciled_lost(a2a::StreamResponse::Task(task))? {
            None => unwatched.map(Some),
            event => Ok(event),
        }
    }

    /// Reads and saves how a task ended unseen, when the peer refused a message for that reason.
    /// Each message that waits for the task returns to its own call.
    pub(super) async fn refused_as_ended(
        &mut self,
        error: &ClientError,
    ) -> Option<Result<RemoteEvent, AgentClientError>> {
        // a refused message that named no task was already new work: it is never sent again
        let named = self.interaction.0.lock().policy.snapshot().pending_task_id;
        if self.request.owner.is_none() || named.is_none() || !refused_ended_task(error) {
            return None;
        }
        *self.driver.refused.lock() = named;
        let event = self.reconcile_task().await;
        self.end_commands().await;
        Some(event)
    }

    /// Ends this driver: no message that waits for it, or comes later, was taken.
    pub(super) async fn end_commands(&mut self) {
        self.commands.close();
        while let Some(command) = self.commands.recv().await {
            let failure = self.driver.unsent(&command.message);
            command.done.not_taken(failure.error, failure.ended);
        }
        self.driver.close().await;
    }

    /// The ended task's history shows which unconfirmed change it took last: the outcome is that
    /// call's. A failed or slow read proves nothing, and the outcome does not wait for it.
    pub(super) async fn credit_taken_change(&mut self) {
        // a change sent from here on meets an ended task, not a driver that will never read it
        self.commands.close();
        let state = self.interaction.0.lock().policy.snapshot();
        let (Some(id), Some(context_id)) = (state.pending_task_id, state.context_id) else {
            return;
        };
        let task = lk_agents_core::a2a::rpc::TaskRef { id, context_id };
        let observer = self.observer();
        let read = self.client.get_task(task, &self.request.cx, observer);
        let clock = &*self.background.clock;
        if !matches!(lk_agents_abi::timeout(clock, LAST_READ_TIMEOUT, read).await, Ok(Ok(_))) {
            return;
        }
        // the session keeps the outcome it already has, so only the read itself has the history
        let Some(read) = &self.journal else { return };
        let unconfirmed = std::mem::take(&mut self.unconfirmed);
        if let Some((_, call_id)) = unconfirmed.iter().rfind(|(id, _)| read.observed_message(id)) {
            self.call_forwarded(Some(call_id), self.driver.call_id());
        }
    }

    async fn reconcile_task(&mut self) -> Result<RemoteEvent, AgentClientError> {
        let state = self.interaction.0.lock().policy.snapshot();
        let task = lk_agents_core::a2a::rpc::TaskRef {
            id: state.pending_task_id.ok_or_else(|| protocol("the live task lost its id"))?,
            context_id: state
                .context_id
                .ok_or_else(|| protocol("the live task lost its context"))?,
        };
        let observer = self.observer();
        let task = self.client.get_task(task, &self.request.cx, observer).await?;
        self.interaction.reconciled(a2a::StreamResponse::Task(task))
    }

    pub(super) fn observer(
        &mut self,
    ) -> Option<Arc<dyn lk_agents_net::a2a_client::observer::RequestObserver>> {
        self.observer_for(lk_agents_net::strings::shortuuid("request_"))
    }

    pub(super) fn observer_for(
        &mut self,
        request_id: String,
    ) -> Option<Arc<dyn lk_agents_net::a2a_client::observer::RequestObserver>> {
        let input = self.interaction.0.lock().policy.snapshot().input_request;
        self.observer_for_input(request_id, None, input)
    }

    pub(super) fn observer_for_input(
        &mut self,
        request_id: String,
        origin: Option<lk_agents_abi::session::ToolCallRef>,
        input_request: Option<lk_agents_abi::session::InputRequestRef>,
    ) -> Option<Arc<dyn lk_agents_net::a2a_client::observer::RequestObserver>> {
        self.journal_for(request_id, origin.or_else(|| self.request.origin.clone()), input_request)
    }

    pub(super) fn observer_for_control(
        &mut self,
        request_id: String,
    ) -> Option<Arc<dyn lk_agents_net::a2a_client::observer::RequestObserver>> {
        // An application task control has no business-call origin. Omitting it also retains
        // the original provenance when reopening an undispatched saved control request.
        self.journal_for(request_id, None, None)
    }

    fn journal_for(
        &mut self,
        request_id: String,
        origin: Option<lk_agents_abi::session::ToolCallRef>,
        input_request: Option<lk_agents_abi::session::InputRequestRef>,
    ) -> Option<Arc<dyn lk_agents_net::a2a_client::observer::RequestObserver>> {
        let owner = self.request.owner.clone()?;
        let state = self.interaction.0.lock().policy.snapshot();
        let identity = state.id;
        let driver: Arc<dyn RemoteTaskDriver> = self.driver.clone();
        owner.register_remote_driver(
            &identity.remote_id,
            &identity.endpoint,
            &request_id,
            Arc::downgrade(&driver),
        );
        let control_scope = self.interaction.0.lock().control_scope.clone();
        let journal = Arc::new(
            journal::Journal::new(
                owner,
                identity.endpoint,
                identity.remote_id,
                request_id,
                origin,
                input_request,
            )
            .with_control_scope(control_scope),
        );
        self.journal = Some(journal.clone());
        Some(journal)
    }

    pub(super) fn own_reply(&self, reply: Reply) -> Owned<Reply> {
        Owned::new(
            &self.background,
            reply,
            Box::new(|reply, deadline| Box::pin(async move { reply.aclose(deadline).await })),
        )
    }
}
