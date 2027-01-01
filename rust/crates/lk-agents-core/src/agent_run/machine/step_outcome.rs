use lk_agents_abi::agent::OutputSpec;
use lk_agents_abi::agent::run::{Output, RunError};
use lk_agents_abi::llm::tool_executor::ToolOutcome;
use lk_agents_abi::{ChatItem, FunctionCall, FunctionCallOutput, Ts};

use super::{AgentRun, AgentRunEffect, Phase, StepId, ValidationId};
use crate::tool_calls::{Recorded, Settled};
use crate::tool_outcome::{self, Mode};
use lk_agents_abi::agent::run::RunQuestion;
use std::time::SystemTime;

impl AgentRun {
    /// Once every call of the step settled: record the calls and outputs in model order, then
    /// continue, ask, or settle.
    pub(super) fn step_settled(&mut self, now: Ts, fx: &mut Vec<AgentRunEffect>) {
        let settled =
            matches!(&self.phase, Phase::Acting(a) if a.finals.is_empty() && a.calls.all_settled());
        if !settled {
            return;
        }
        let Phase::Acting(acting) = std::mem::replace(&mut self.phase, Phase::Idle) else {
            unreachable!()
        };
        let recorded = acting.calls.finish();
        // Retry budgets: consecutive failures per tool, any success resets.
        let structured = matches!(self.agent.output, OutputSpec::Structured { .. });
        let is_final = |r: &&Recorded| structured && r.item.name == crate::agent::FINAL_RESULT_TOOL;
        let output_rejected = (recorded.iter().filter(is_final))
            .any(|r| matches!(r.settled.outcome, ToolOutcome::ToolError(_)));
        let tools = recorded.iter().filter(|r| !is_final(r));
        let mut exceeded = self.tool_retries.step(
            tools.map(|r| (r.item.name.as_str(), r.settled.retry)),
            &self.agent.tools,
            self.agent.retries.tools,
        );
        let accepted = acting.accepted.first_key_value().map(|(c, v)| (*c, *v));
        if output_rejected && accepted.is_none() {
            self.output_retries += 1;
            if self.output_retries > self.agent.retries.output {
                exceeded.get_or_insert(RunError::OutputRetriesExceeded {
                    retries: self.agent.retries.output,
                });
            }
        }
        // The run's single question is the first in model order; every input requirement is
        // retained independently. No unselected question is answered.
        let mut terminal: Option<Terminal> = None;
        let mut terminal_call = None;
        let mut input_requirements = Vec::new();
        let mut replies = false;
        // Results the person has not heard: a question ending the step must not drop them.
        let mut results = false;
        for Recorded { id, item, settled } in &recorded {
            let id = *id;
            let outcome = &settled.outcome;
            let reply_required = tool_outcome::shape(outcome, self.input.mode).reply_required;
            if let Some(said) = tool_outcome::verbatim(outcome) {
                self.verbatim.push(said.to_owned());
            }
            let this = match outcome {
                _ if accepted.is_some_and(|(call, _)| call == id) => Some(Terminal::Output),
                ToolOutcome::InputRequired { question, verbatim } => {
                    let requirement = input_requirement(&self.input.invocation_id, item, settled)
                        .expect("an InputRequired outcome retains its call identity");
                    if terminal.is_none() {
                        self.pending_call = Some(requirement.call.clone());
                    }
                    input_requirements.push(requirement);
                    Some(Terminal::Ask(RunQuestion {
                        question: question.clone(),
                        verbatim: *verbatim,
                    }))
                }
                ToolOutcome::StopResponse => Some(Terminal::Stop),
                _ if tool_outcome::verbatim(outcome).is_some() && !reply_required => {
                    Some(Terminal::Stop)
                }
                _ => None,
            };
            results |= this.is_none() && reply_required;
            if terminal.is_none() {
                if this.is_some() {
                    terminal_call = Some(item.call_id.clone());
                }
                terminal = this;
            }
            replies |= reply_required;
        }
        self.input_requirements.extend(input_requirements.iter().cloned());
        let finished = recorded.iter().map(|r| (&r.item, &r.settled));
        let items = history_items(finished, self.input.mode, self.stamp(now));
        let editable_continuation = exceeded.is_none() && terminal.is_none();
        let next = match (exceeded, terminal) {
            (Some(error), _) => Next::Fail(error),
            (None, Some(Terminal::Output)) => {
                let (_, validation) = accepted.expect("an accepted candidate is the terminal");
                Next::Output(validation)
            }
            (None, Some(Terminal::Ask(ask))) => Next::Ask { ask, results },
            (None, Some(Terminal::Stop)) => Next::Stop,
            // A step whose every output asks for no reply ends the turn there.
            (None, None) if !replies => Next::Stop,
            (None, None) => Next::Continue,
        };
        if self.reconciliation.is_some() || !self.input.opening.coordinated() {
            self.record_step(items);
            return self.proceed(next, now, fx);
        }
        let step = StepId(self.mint());
        let continues = matches!(next, Next::Continue);
        if matches!(next, Next::Fail(_)) {
            terminal_call = None;
        }
        fx.push(AgentRunEffect::HandleToolResults {
            step,
            input_requirements,
            items: items.clone(),
            continues,
            terminal_call,
        });
        self.history.extend(items);
        self.phase = Phase::Settling { step, next, calls: recorded, editable_continuation };
    }

    /// Adds a step's calls and outputs to the history.
    pub(super) fn record_step(&mut self, items: Vec<ChatItem>) {
        if self.reconciliation.is_none() {
            return self.history.extend(items);
        }
        for item in items {
            lk_agents_abi::llm::chat_context::ordering::commit_by_instant(&mut self.history, item);
        }
    }

    pub(super) fn proceed(&mut self, next: Next, now: Ts, fx: &mut Vec<AgentRunEffect>) {
        match next {
            Next::Fail(error) => self.finish(Err(error), fx),
            Next::Output(validation) => self.complete(Output::Validated(validation), fx),
            Next::Ask { ask, results } => self.ask_from_tool(ask, results, now, fx),
            Next::Stop => self.end_without_output(fx),
            Next::Continue if self.reconciliation.is_some() => self.end_without_output(fx),
            Next::Continue => self.next_step(now, fx),
        }
    }
}

/// Finished calls as the model reads them, whether their step settles or is aborted. Outputs are
/// never stamped before their call (hosts may stamp calls finer than our clock); all calls, then
/// all outputs, each in model order, stays chronological.
pub(super) fn history_items<'a>(
    finished: impl Iterator<Item = (&'a FunctionCall, &'a Settled)>,
    mode: Mode,
    at: SystemTime,
) -> Vec<ChatItem> {
    let (mut items, mut outputs) = (Vec::new(), Vec::new());
    for (item, settled) in finished {
        let outcome = &settled.outcome;
        let shape = tool_outcome::shape(outcome, mode);
        let mut text = tool_outcome::exact_output_note(outcome).unwrap_or(shape.text);
        // A remote question names its task, so a later turn can answer or correct it.
        if let (ToolOutcome::InputRequired { .. }, Some((_, task, _))) =
            (outcome, settled.input_request.as_ref().and_then(|r| r.remote()))
        {
            text.push_str(&crate::delegation::remote::facts::asked_by(&task.task_id));
        }
        let mut output = FunctionCallOutput::new(
            item.output_id(),
            item.call_id.clone(),
            text,
            shape.is_error,
            at.max(item.created_at),
        );
        output.name = item.name.clone();
        output.reply_required = shape.reply_required;
        items.push(ChatItem::FunctionCall(item.clone()));
        outputs.push(ChatItem::FunctionCallOutput(output));
    }
    items.extend(outputs);
    items
}

/// One reported question, whether its step settles normally or is aborted with siblings live.
/// This is metadata only: neither collection nor cleanup chooses its presentation order.
pub(super) fn input_requirement(
    invocation_id: &str,
    item: &FunctionCall,
    settled: &Settled,
) -> Option<lk_agents_abi::agent::run::RunInputRequirement> {
    settled.input_requirement(invocation_id, item)
}

/// What a settled step leads to.
pub(super) enum Next {
    Fail(RunError),
    Output(ValidationId),
    /// `results`: the step also settled results that the person has not heard yet.
    Ask {
        ask: RunQuestion,
        results: bool,
    },
    Stop,
    Continue,
}

/// What a step ends the invocation with.
enum Terminal {
    Output,
    Ask(RunQuestion),
    Stop,
}

#[cfg(test)]
#[path = "step_outcome_tests.rs"]
mod tests;
