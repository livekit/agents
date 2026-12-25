//! A call finds its destination, and frees running work it replaces, before anything is sent.

use super::*;

pub(super) enum Prepared {
    /// The call ends with this event; nothing more is sent for it.
    Settled(RemoteEvent),
    Message {
        arguments: Value,
        structured: bool,
        /// The task whose request this one changes.
        changes: Option<String>,
    },
}

impl Delegation {
    /// Resolve addressing before connecting a second transport. An active task always keeps
    /// its original observer and result owner, including while it is waiting for input.
    pub(super) async fn prepare(&mut self) -> Result<Option<Prepared>, AgentClientError> {
        let mut arguments = self.request.arguments.clone();
        let task_id = lk_agents_core::a2a::client::take_task_id(&mut arguments)
            .map_err(AgentClientError::from)?;
        let Some(owner) = self.request.owner.clone() else {
            if task_id.is_some() {
                return Err(AgentClientError::InvalidInput(
                    "task_id needs an active conversation with saved remote tasks".into(),
                ));
            }
            return Ok(Some(Prepared::Message {
                arguments,
                structured: self.request.structured,
                changes: None,
            }));
        };
        let identity = self.interaction.0.lock().policy.snapshot().id;
        let offered = {
            let state = self.interaction.0.lock();
            lk_agents_core::delegation::remote::routing::captured_offers(&state.call)
                .map_err(input_error)?
        };
        let routing = owner
            .routing_context(
                &identity.remote_id,
                &identity.endpoint,
                arguments.clone(),
                task_id.as_deref(),
                &offered,
            )
            .await
            .map_err(input_error)?;
        let (verdict, usage) = match owner.routing_model() {
            Some(model) if !routing.candidates.is_empty() => {
                let (verdict, usage) = lk_agents_inference::delegation::call::classify(
                    model,
                    &self.background,
                    &self.request.cx,
                    routing.clone(),
                    self.request.conn_options,
                )
                .await;
                (Some(verdict), usage)
            }
            _ => (
                Some(Ok(lk_agents_core::delegation::remote::routing::without_classifier(&routing))),
                Default::default(),
            ),
        };
        use lk_agents_abi::delegation::routing::CallAdmission;
        let candidate: Arc<dyn RemoteTaskDriver> = self.driver.clone();
        let admitted = owner
            .admit_call(&routing, verdict, usage, Arc::downgrade(&candidate))
            .await
            .map_err(input_error)?;
        let mut changes = None;
        let (task, selected, structured) = match admitted.admission {
            CallAdmission::New => (None, None, self.request.structured),
            CallAdmission::Replace(old) => {
                // a malformed call must not cost the running task
                let request =
                    (!self.request.structured).then(|| request_text(&arguments)).transpose()?;
                let (project, thread) = (
                    self.interaction.0.lock().project.clone(),
                    self.request.shared.as_ref().map(|(thread, _)| thread.clone()),
                );
                let replaced = old.task.task_id.clone();
                let outcome = match control::cancel_for_model(
                    &self.env,
                    owner.clone(),
                    &identity.remote_id,
                    &identity.endpoint,
                    &replaced,
                    &project,
                    thread,
                )
                .await
                {
                    // the cancel was not admitted: the saved state says whether the task ended
                    Err(AgentClientError::InvalidInput(_)) => owner
                        .cancel_outcome(&lk_agents_abi::session::control::RemoteControlRef {
                            remote_id: identity.remote_id.clone(),
                            endpoint: identity.endpoint.clone(),
                            task: old.task,
                        })
                        .await
                        .map_err(input_error)?,
                    outcome => outcome?,
                };
                match outcome {
                    RemoteCancelOutcome::Cancelled => self.canceled = Some(replaced.clone()),
                    RemoteCancelOutcome::Ended => {}
                    RemoteCancelOutcome::Refused | RemoteCancelOutcome::Unconfirmed => {
                        return Err(AgentClientError::InvalidInput(facts::NOT_REPLACED.into()));
                    }
                }
                if let Some(request) = request {
                    let earlier = facts::changes(&old.messages);
                    arguments = serde_json::json!({"request": format!("{request}\n\n{earlier}")});
                }
                changes = Some(replaced);
                (None, None, self.request.structured)
            }
            CallAdmission::Continue(task) => (Some(task), None, self.request.structured),
            CallAdmission::Respond { request, message } => {
                let (_, target, _) = request
                    .remote()
                    .ok_or_else(|| protocol("a remote response needs its captured task"))?;
                let target = target.clone();
                // The admitted canonical human words, never the frontend model's rewrite.
                arguments =
                    serde_json::json!({"request": message.raw_text_content().unwrap_or_default()});
                (Some(target), Some(request), false)
            }
            CallAdmission::AlreadyForwarded { .. } => {
                return Ok(Some(Prepared::Settled(forwarded())));
            }
            CallAdmission::Nothing(task) => {
                let text = facts::covered(&task.messages);
                return Ok(Some(Prepared::Settled(settled_with(text))));
            }
        };
        if let Some(driver) = admitted.driver
            && !Arc::ptr_eq(&driver, &candidate)
        {
            driver
                .input(
                    DelegationInput { arguments, structured, input_request: selected },
                    admitted.response_claim,
                    self.request.origin.clone(),
                )
                .await?;
            return Ok(Some(Prepared::Settled(forwarded())));
        }
        self.response_claim = admitted.response_claim;
        let mut state = self.interaction.0.lock();
        if let Some(reference) = selected {
            state.policy.respond_to(reference).map_err(protocol)?;
        } else if let Some(task) = task {
            state.policy.target_task(task).map_err(protocol)?;
        }
        Ok(Some(Prepared::Message { arguments, structured, changes }))
    }
}
