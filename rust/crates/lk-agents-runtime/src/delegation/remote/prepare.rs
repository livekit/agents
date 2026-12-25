//! A call finds its destination before anything is sent.

use super::*;

pub(super) enum Prepared {
    Forwarded,
    Message { arguments: Value, structured: bool },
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
            return Ok(Some(Prepared::Message { arguments, structured: self.request.structured }));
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
        let (task, selected, structured) = match admitted.admission {
            CallAdmission::New | CallAdmission::Replace(_) => (None, None, self.request.structured),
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
            CallAdmission::AlreadyForwarded { .. } | CallAdmission::Nothing(_) => {
                return Ok(Some(Prepared::Forwarded));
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
            return Ok(Some(Prepared::Forwarded));
        }
        self.response_claim = admitted.response_claim;
        let mut state = self.interaction.0.lock();
        if let Some(reference) = selected {
            state.policy.respond_to(reference).map_err(protocol)?;
        } else if let Some(task) = task {
            state.policy.target_task(task).map_err(protocol)?;
        }
        Ok(Some(Prepared::Message { arguments, structured }))
    }
}
