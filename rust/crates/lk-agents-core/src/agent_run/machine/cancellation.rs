use lk_agents_abi::Ts;
use lk_agents_abi::agent::run::RunError;
use lk_agents_abi::llm::chat_context::ordering;
use std::collections::BTreeSet;

use super::{
    Acting, AgentRun, AgentRunEffect, AgentRunEvent, CallId, CheckpointId, Phase, RenderId,
    RequestId,
};
use super::{ValidationId, end_text};

/// Cancelled work whose settlement is still owed.
#[derive(Default)]
pub(super) struct Owed {
    checkpoint: Option<CheckpointId>,
    request: Option<RequestId>,
    render: Option<RenderId>,
    calls: BTreeSet<CallId>,
    validations: BTreeSet<ValidationId>,
}

impl Owed {
    fn is_empty(&self) -> bool {
        self.checkpoint.is_none()
            && self.request.is_none()
            && self.render.is_none()
            && self.calls.is_empty()
            && self.validations.is_empty()
    }

    fn describe(&self) -> Vec<String> {
        let mut out = Vec::new();
        out.extend(self.checkpoint.map(|c| format!("managed checkpoint {}", c.0)));
        out.extend(self.request.map(|r| format!("llm request {}", r.0)));
        out.extend(self.render.map(|r| format!("instructions render {}", r.0)));
        out.extend(self.calls.iter().map(|c| format!("tool call {}", c.0)));
        out.extend(self.validations.iter().map(|v| format!("output validation {}", v.0)));
        out
    }
}

impl Acting {
    /// Cancels every call and validation still in flight; their settlement is owed.
    pub(super) fn cancel(
        mut self,
        invocation_id: &str,
        input_requirements: &mut Vec<lk_agents_abi::agent::run::RunInputRequirement>,
        owed: &mut Owed,
        fx: &mut Vec<AgentRunEffect>,
    ) {
        owed.calls.extend(self.calls.cancel(fx));
        // A sibling or the provider can fail after a question reported but before its whole
        // step settled. Retain it from the canonical call table before dropping that table.
        for recorded in self.calls.finish() {
            if let Some(requirement) = super::step_outcome::input_requirement(
                invocation_id,
                &recorded.item,
                &recorded.settled,
            ) {
                input_requirements.push(requirement);
            }
        }
        for validation in self.finals.into_keys() {
            fx.push(AgentRunEffect::OutputValidateCancel { validation });
            owed.validations.insert(validation);
        }
    }
}

impl AgentRun {
    /// Cancels everything in flight; settles once it all reported back, or at the deadline.
    pub(super) fn abort(&mut self, error: RunError, now: Ts, fx: &mut Vec<AgentRunEffect>) {
        let mut owed = Owed::default();
        // The step will not settle, but its finished calls did their work: they stay in the
        // history, and so does the call of a question that is retained below.
        let (mode, at) = (self.input.mode, self.stamp(now));
        let finished = self.phase.acting().map(|acting| acting.calls.settled_items(mode, at));
        for item in finished.into_iter().flatten() {
            if self.reconciliation.is_some() {
                ordering::commit_by_instant(&mut self.history, item);
            } else {
                self.history.push(item);
            }
        }
        match std::mem::replace(&mut self.phase, Phase::Idle) {
            Phase::Idle => {}
            Phase::Checkpoint(pending) => {
                fx.push(AgentRunEffect::HostCheckpointCancel { checkpoint: pending.id });
                owed.checkpoint = Some(pending.id);
            }
            Phase::Done => {
                self.phase = Phase::Done;
                return;
            }
            phase @ Phase::Aborting { .. } => {
                self.phase = phase;
                return;
            }
            Phase::Rendering(render) => {
                fx.push(AgentRunEffect::InstructionsCancel { render });
                owed.render = Some(render);
            }
            Phase::Requesting(step, acting) => {
                end_text(&step, true, fx);
                fx.push(AgentRunEffect::LlmRequestCancel { request: step.request });
                owed.request = Some(step.request);
                acting.cancel(
                    &self.input.invocation_id,
                    &mut self.input_requirements,
                    &mut owed,
                    fx,
                );
            }
            Phase::Acting(acting) => acting.cancel(
                &self.input.invocation_id,
                &mut self.input_requirements,
                &mut owed,
                fx,
            ),
            Phase::ValidatingText { validation, .. } => {
                fx.push(AgentRunEffect::OutputValidateCancel { validation });
                owed.validations.insert(validation);
            }
            Phase::Settling { .. } => {}
        }
        if owed.is_empty() {
            return self.finish(Err(error), fx);
        }
        let deadline = now.saturating_add(self.input.cleanup_timeout);
        self.phase = Phase::Aborting { error, deadline, owed };
    }

    /// An event for work cancelled (or finished) earlier: it settles what is owed, and a resource
    /// it returns is released rather than adopted.
    pub(super) fn settle_owed(&mut self, event: AgentRunEvent, fx: &mut Vec<AgentRunEffect>) {
        if let AgentRunEvent::ToolPrepared { prepared, .. } = &event {
            fx.push(AgentRunEffect::ToolArgumentsRelease { prepared: *prepared });
        }
        let Phase::Aborting { owed, .. } = &mut self.phase else { return };
        match event {
            AgentRunEvent::HostCheckpointDone { checkpoint, .. }
                if owed.checkpoint == Some(checkpoint) =>
            {
                owed.checkpoint = None;
            }
            AgentRunEvent::InstructionsRendered { render, .. } if owed.render == Some(render) => {
                owed.render = None
            }
            AgentRunEvent::LlmChunk { request, chunk } if owed.request == Some(request) => {
                if let Some(usage) = chunk.usage.as_deref() {
                    self.ledger.report(request.0, usage.into());
                }
            }
            AgentRunEvent::LlmEnded { request } if owed.request == Some(request) => {
                owed.request = None;
                self.ledger.finish(request.0, true);
            }
            AgentRunEvent::LlmFailed { request, .. } if owed.request == Some(request) => {
                owed.request = None;
                self.ledger.finish(request.0, false);
            }
            AgentRunEvent::ToolPrepared { call, .. }
            | AgentRunEvent::ToolPrepareFailed { call, .. }
            | AgentRunEvent::ReadBackRendered { call, .. }
            | AgentRunEvent::ToolHandlingTemplateRendered { call, .. }
            | AgentRunEvent::ToolSettled { call, .. }
            | AgentRunEvent::ToolLaunchFailed { call, .. }
            | AgentRunEvent::CallLost { call, .. } => {
                owed.calls.remove(&call);
            }
            AgentRunEvent::OutputValidated { validation, .. } => {
                owed.validations.remove(&validation);
            }
            _ => {}
        }
        if owed.is_empty() {
            let Phase::Aborting { error, .. } = std::mem::replace(&mut self.phase, Phase::Idle)
            else {
                unreachable!()
            };
            self.finish(Err(error), fx);
        }
    }

    pub(super) fn wake(&mut self, now: Ts, fx: &mut Vec<AgentRunEffect>) {
        let due = matches!(&self.phase, Phase::Aborting { deadline, .. } if *deadline <= now);
        if !due {
            return;
        }
        let Phase::Aborting { error, owed, .. } = std::mem::replace(&mut self.phase, Phase::Idle)
        else {
            unreachable!()
        };
        fx.push(AgentRunEffect::IncompleteCleanup { pending: owed.describe() });
        // Its cleanup is still outstanding: the usage stays unsettled.
        fx.push(AgentRunEffect::Finished {
            result: Box::new(Err(error)),
            input_requirements: self.input_requirements.clone(),
        });
        self.phase = Phase::Done;
    }
}

#[cfg(test)]
#[path = "cancellation_tests.rs"]
mod tests;
