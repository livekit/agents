//! A task driver serializes exchange replacement, native continuations and reconciliation.

use super::*;
use lk_agents_core::a2a::client::ClientError;

impl Delegation {
    fn check_configuration(&self, existing: &dyn RemoteTaskDriver) -> Result<(), AgentClientError> {
        if !existing.same_configuration(self.driver.as_ref()) {
            return Err(AgentClientError::InvalidInput(
                "this remote id has a different live configuration; use distinct remote ids".into(),
            ));
        }
        Ok(())
    }

    /// The peer's acknowledgement; an error is the client's own, before any frame arrived.
    pub(super) async fn send(
        &mut self,
        message: Message,
        origin: Option<lk_agents_abi::session::ToolCallRef>,
        input_request: Option<lk_agents_abi::session::InputRequestRef>,
    ) -> Result<Reply, ClientError> {
        let message = MessageInput::Message(Box::new(message));
        let message = lk_agents_net::a2a_client::host::message_to_wire(message)
            .map_err(|error| ClientError::InvalidInput(error.to_string()))?;
        let observer = self.observer_for_input(
            lk_agents_net::strings::shortuuid("request_"),
            origin,
            input_request,
        );
        self.client.send_observed(message, None, None, None, &self.request.cx, observer).await
    }

    /// `None` means the peer admitted work onto an already-owned task. Its duplicate local
    /// stream has closed; the existing driver retains progress and result ownership.
    pub(super) async fn claim_reply(
        &mut self,
        reply: Reply,
    ) -> Result<Option<Owned<Reply>>, AgentClientError> {
        let reply = self.own_reply(reply);
        if !reply.task_id.is_empty() {
            let task = lk_agents_abi::delegation::remote::RemoteTaskRef {
                task_id: reply.task_id.clone(),
                context_id: reply.thread_id.clone(),
            };
            if let Some(driver) = self.driver_elsewhere(&task).await? {
                close_observation(reply).await?;
                driver.reconcile().await;
                return Ok(None);
            }
        }
        Ok(Some(reply))
    }

    pub(super) async fn driver_elsewhere(
        &mut self,
        task: &lk_agents_abi::delegation::remote::RemoteTaskRef,
    ) -> Result<Option<Arc<dyn RemoteTaskDriver>>, AgentClientError> {
        if let Some(owner) = &self.request.owner {
            let identity = self.interaction.0.lock().policy.snapshot().id;
            if let Some(existing) = owner
                .remote_driver(&identity.remote_id, &identity.endpoint, task)
                .await
                .map_err(input_error)?
            {
                self.check_configuration(existing.as_ref())?;
                let ours: Arc<dyn RemoteTaskDriver> = self.driver.clone();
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
            driver::Message::Input(input) => match self.interaction.task_message(input) {
                Ok(message) => Some(message),
                Err(error) => {
                    drop(response_claim);
                    command.done.resolve(Err(error));
                    return Ok(None);
                }
            },
            driver::Message::Resume { .. } | driver::Message::Reconcile => None,
            driver::Message::Cancel { .. } => {
                unreachable!("task controls are handled before messages")
            }
        };
        // the old source closes, unread, only once the peer acknowledges the new one
        let previous = reply.take();
        let sent = match command.message {
            driver::Message::Input(input) => {
                self.send(
                    message.expect("an ordinary task message was built before it is sent"),
                    command.origin,
                    input.input_request,
                )
                .await
            }
            driver::Message::Resume { request_id, request, streaming, input_request } => match self
                .observer_for_input(request_id, command.origin, input_request)
            {
                Some(observer) => {
                    self.client.resume_send(*request, streaming, &self.request.cx, observer).await
                }
                None => {
                    Err(ClientError::Protocol("a recovered send needs its native owner".into()))
                }
            },
            driver::Message::Reconcile => {
                drop(response_claim);
                let event = self.read_task().await;
                // The read belongs to this original call. The duplicate operation that
                // requested observation was already admitted and must not become a retry.
                command.done.resolve(Ok(()));
                // an open stream keeps observing a task that still works
                match (&event, previous) {
                    (Ok(Some(_)), Some(previous)) => {
                        if close_observation(previous).await.is_err() {
                            log::warn!(target: lk_agents_abi::LOG_TARGET, "a reconciled remote observation did not finish cleanup");
                        }
                    }
                    (_, previous) => *reply = previous,
                }
                return event;
            }
            driver::Message::Cancel { .. } => {
                unreachable!("task controls are handled before messages")
            }
        };
        let sent = match sent {
            Ok(reply) => self.claim_reply(reply).await,
            // only a refusal before any frame is definite: the task never took the message
            Err(ClientError::Rpc { code, message, .. })
                if lk_agents_core::a2a::rpc::NOT_TAKEN.contains(&code) =>
            {
                Err(AgentClientError::InvalidInput(
                    lk_agents_core::delegation::remote::facts::not_taken(&message),
                ))
            }
            Err(error) => Err(error.into()),
        };
        drop(response_claim);
        match sent {
            Ok(sent) => {
                command.done.resolve(Ok(()));
                let event = match sent {
                    Some(sent) => {
                        *reply = Some(sent);
                        None
                    }
                    None => Some(forwarded()),
                };
                // the message was taken: an old source that does not close never ends the new one
                if let Some(previous) = previous
                    && close_observation(previous).await.is_err()
                {
                    log::warn!(target: lk_agents_abi::LOG_TARGET, "a replaced remote observation did not finish cleanup");
                }
                Ok(event)
            }
            Err(error) => {
                command.done.resolve(Err(error));
                if previous.is_some() {
                    // a refused or unacknowledged follow-up leaves the task observed as it was
                    *reply = previous;
                    return Ok(None);
                }
                if !self.commands.is_empty() {
                    // A failed input does not discard a different, already-admitted message.
                    return Ok(None);
                }
                // A send may have committed before losing its acknowledgement, or the task
                // may have ended while the old stream closed. Reconcile; never resend it.
                self.read_task().await
            }
        }
    }

    /// Retrying a local wait never creates a second observation of an already-owned task.
    /// An undispatched operation keeps its exact saved message and journal identity.
    pub(super) async fn recover_live(
        &mut self,
        recovery: &RemoteRecovery,
    ) -> Result<bool, AgentClientError> {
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
                    _ => return Ok(false),
                },
                _ => return Ok(false),
            },
            RemoteRecovery::Observed(_) | RemoteRecovery::Uncertain => return Ok(false),
        };
        let Some(owner) = &self.request.owner else { return Ok(false) };
        let identity = self.interaction.0.lock().policy.snapshot().id;
        let Some(driver) = owner
            .remote_driver(&identity.remote_id, &identity.endpoint, &task)
            .await
            .map_err(input_error)?
        else {
            return Ok(false);
        };
        self.check_configuration(driver.as_ref())?;
        match recovery {
            RemoteRecovery::Dispatch { request_id, request, streaming, input_request } => {
                let A2ARequest::Send(send) = request.as_ref() else {
                    return Err(protocol("a recovered task message needs its saved send"));
                };
                driver
                    .resume(
                        request_id.clone(),
                        send.clone(),
                        *streaming,
                        input_request.clone(),
                        self.request.origin.clone(),
                    )
                    .await?;
            }
            RemoteRecovery::GetTask(_) => driver.reconcile().await,
            RemoteRecovery::Observed(_) | RemoteRecovery::Uncertain => {}
        }
        Ok(true)
    }

    /// The observation stream ended or failed before an outcome. A known task is followed on
    /// a fresh stream, or read until it asks or ends; the operation that created it is never
    /// sent again. `None` continues with the recovered observation.
    pub(super) async fn observation_lost(
        &mut self,
        reply: &mut Option<Owned<Reply>>,
        error: AgentClientError,
    ) -> Result<Option<RemoteEvent>, AgentClientError> {
        use lk_agents_core::delegation::remote::ObservationLoss;
        if let Some(lost) = reply.take() {
            close_observation(lost).await?;
        }
        let streaming = self.client.offers_streaming();
        let max_retry = self.request.conn_options.max_retry;
        let loss = self.interaction.0.lock().policy.observation_lost(streaming, max_retry);
        match loss {
            ObservationLoss::Unknown => Err(error),
            ObservationLoss::Snapshot(_) => self.read_task().await,
            ObservationLoss::Resubscribe(task) => {
                let observer = self.observer();
                match self.client.subscribe_observed(task, None, &self.request.cx, observer).await {
                    Ok(followed) => {
                        *reply = self.claim_reply(followed).await?;
                        Ok(reply.is_none().then(forwarded))
                    }
                    // a refused or failed resubscription reads the task instead
                    Err(_) => self.read_task().await,
                }
            }
        }
    }

    /// Reads the task once: its event once it asks or ends, else `None` with the next read
    /// scheduled. A refusal from the peer ends the call at once; only failures to reach it may
    /// continue for `UNREACHABLE` after the last read it answered.
    pub(super) async fn read_task(&mut self) -> Result<Option<RemoteEvent>, AgentClientError> {
        let state = self.interaction.0.lock().policy.snapshot();
        let task = lk_agents_core::a2a::rpc::TaskRef {
            id: state.pending_task_id.ok_or_else(|| protocol("the live task lost its id"))?,
            context_id: state
                .context_id
                .ok_or_else(|| protocol("the live task lost its context"))?,
        };
        let clock = self.background.clock.clone();
        let again = self.reading.is_some();
        let mut reading = self.reading.take().unwrap_or(Reading {
            at: clock.now(),
            delay: READ_DELAY,
            answered_at: clock.now(),
            journaled: None,
        });
        // after the first read, only an answer that differs from the last journaled one is written
        let unchanged = if again {
            match self.client.get_task(task.clone(), &self.request.cx, None).await {
                Ok(answer) => Ok(reading.journaled.as_ref() == Some(&answer)),
                Err(error) => Err(error),
            }
        } else {
            Ok(false)
        };
        let read = match unchanged {
            Ok(true) => Ok(None),
            Ok(false) => {
                let observer = self.observer();
                self.client.get_task(task, &self.request.cx, observer).await.map(Some)
            }
            Err(error) => Err(error),
        };
        match read {
            Ok(Some(answer)) => {
                let response = a2a::StreamResponse::Task(answer.clone());
                if let Some(event) = self.interaction.reconciled_lost(response)? {
                    return Ok(Some(event));
                }
                reading.journaled = Some(answer);
                reading.answered_at = clock.now();
            }
            Ok(None) => reading.answered_at = clock.now(),
            Err(error) => {
                // a refusal is the peer's answer; only a failure to reach it is read again
                let unreachable = match &error {
                    ClientError::Transport(failure) => failure.error_kind.retryable(),
                    ClientError::Rpc { code, .. } => *code == a2a::error_code::INTERNAL_ERROR,
                    ClientError::Protocol(_) | ClientError::InvalidInput(_) => false,
                };
                if !unreachable || clock.now() >= reading.answered_at.saturating_add(UNREACHABLE) {
                    return Err(error.into());
                }
            }
        }
        reading.at = clock.now().saturating_add(reading.delay);
        reading.delay = (reading.delay * 2).min(READ_DELAY_CAP);
        self.reading = Some(reading);
        Ok(None)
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
