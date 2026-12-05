#[cfg(test)]
#[path = "machine_tests.rs"]
mod tests;

mod recovery;

use super::effects::ToolCallEffect;
use std::collections::BTreeSet;

use crate::llm::tool_arguments;
use lk_agents_abi::errors::HostError;
use lk_agents_abi::llm::provider_format::tools::{DuplicateMode, DuplicateScope};
use lk_agents_abi::llm::tool_executor::{Approval, RemoteReport, ToolOutcome};
use lk_agents_abi::resources::ResourceId;
use lk_agents_abi::{ChatItem, FunctionCall, ToolSpec};
use serde_json::{Map, Value};

use crate::agent::{self, FINAL_RESULT_TOOL, WRAPPED_RESULT_KEY};
use crate::agent_run::CallId;
use crate::approval;
use crate::delegation::remote::facts::ALREADY_TRACKED;
use crate::tool_outcome;
use lk_agents_abi::agent::run::{StreamEvent, ToolResultStatus};
use lk_agents_abi::agent::{AgentDefinition, FunctionToolInfo, OutputSpec, ReadBack};
use lk_agents_abi::agent::{ArgumentIdentity, ReadBackAnswer, ToolTemplate};

// The coordinator assembles results in model order; waiting on one call never holds back
// another's lifecycle.

/// The parameter the model sets to re-assert a call of an `on_duplicate="confirm"` tool.
use lk_agents_abi::llm::provider_format::tools::CONFIRM_DUPLICATE_PARAM;

/// The template of a call refused because the same tool is still running.
fn duplicate_template(tool: &str, running: &[&FunctionCall], confirm: bool) -> ToolTemplate {
    let fnc_calls_json: Vec<String> = running
        .iter()
        .map(|c| format!("{{\"call_id\": {:?}, \"arguments\": {:?}}}", c.call_id, c.arguments))
        .collect();
    let function_name = tool.to_owned();
    let fnc_calls_text = fnc_calls_json.join("\n");
    if confirm {
        ToolTemplate::DuplicateConfirm { function_name, fnc_calls_json, fnc_calls_text }
    } else {
        ToolTemplate::DuplicateReject { function_name, fnc_calls_json, fnc_calls_text }
    }
}

/// A `tool_handling` template as the host rendered it: `None` keeps the framework's text, and so
/// does a template that raised, which is logged: the call's outcome stands, only its wording
/// falls back.
pub fn rendered_template(rendered: Result<Option<String>, HostError>) -> Option<String> {
    rendered.unwrap_or_else(|e| {
        log::error!(target: lk_agents_abi::LOG_TARGET, "a tool_handling template failed: {e}");
        None
    })
}

/// The refused call's output when no template overrides it.
fn duplicate_text(template: &ToolTemplate) -> String {
    let (function_name, fnc_calls_text, next) = match template {
        ToolTemplate::DuplicateConfirm { function_name, fnc_calls_text, .. } => (
            function_name,
            fnc_calls_text,
            format!(
                "Call it again with `{CONFIRM_DUPLICATE_PARAM}` set to true to run a duplicate, \
                 only when the user explicitly asks for it."
            ),
        ),
        ToolTemplate::DuplicateReject { function_name, fnc_calls_text, .. } => (
            function_name,
            fnc_calls_text,
            "Do not call it again until it has finished.".to_owned(),
        ),
        ToolTemplate::ReplyAtTail { .. } | ToolTemplate::ReplyMaybeCovered { .. } => {
            unreachable!("a call is refused with a duplicate template")
        }
    };
    format!("Same tool `{function_name}` is already running:\n{fnc_calls_text}\n{next}")
}

#[derive(Debug)]
pub struct ToolCalls {
    calls: Vec<Call>,
    /// The pending calls the invocation's incoming message answered: only these read-backs can
    /// grant a repeat.
    approval_answers: BTreeSet<String>,
}

/// A body the surrounding session still owns outside this step's running calls.
///
/// The coordinator supplies these facts at admission; this machine keeps no second live-task
/// registry. `execution` is the owner's stable operation ID, not the model's reusable call ID.
/// The identity comes from host argument preparation, including validation and defaults.
/// Omit executions still represented by this step's `Running` entries; include detached bodies
/// whose first update already settled that entry and bodies belonging to other invocations.
#[derive(Debug, Clone)]
pub struct RunningToolExecution {
    pub execution: u64,
    pub call: FunctionCall,
    pub identity: ArgumentIdentity,
}

#[derive(Debug)]
struct Call {
    id: CallId,
    item: FunctionCall,
    phase: Phase,
    cancellation_requested: bool,
    reports_remote: bool,
}

#[derive(Debug)]
enum Phase {
    /// The host binds and validates the arguments.
    Preparing {
        confirmed: bool,
    },
    /// The native conversation already admitted this exact remote operation. Preparation
    /// validates the current callable; its existing journal decides dispatch/reconciliation.
    Recovering,
    /// Prepared; waits until every earlier call of the same tool is decided.
    Admitting {
        prepared: ResourceId,
        identity: ArgumentIdentity,
        confirmed: bool,
    },
    /// The application's read-back function runs.
    ReadingBack {
        prepared: ResourceId,
        identity: ArgumentIdentity,
    },
    Running {
        identity: String,
    },
    /// Refused as a duplicate; the host renders the refusal.
    Refusing {
        template: ToolTemplate,
    },
    /// A `final_result` candidate the parent validates.
    Validating,
    Settled(Settled),
}

/// A call's recorded end.
#[derive(Debug, Clone, PartialEq)]
pub struct Settled {
    pub outcome: ToolOutcome,
    /// The body's native occurrence, retained even when a sibling fails before step assembly.
    pub input_request: Option<lk_agents_abi::session::InputRequestRef>,
    /// Feedback that counts against the tool's retry budget: invalid or unknown arguments,
    /// `ModelRetry`.
    pub retry: bool,
}

/// A final-output call candidate left for the parent to validate.
pub(crate) struct FinalCandidate {
    pub(crate) call: CallId,
    pub(crate) value: Result<Value, lk_agents_abi::agent::ToolArgumentError>,
}

/// One settled call, in model order.
pub struct Recorded {
    pub id: CallId,
    /// The call as recorded: its approval marks included.
    pub item: FunctionCall,
    pub settled: Settled,
}

impl ToolCalls {
    pub(crate) fn input_answers(&self) -> &BTreeSet<String> {
        &self.approval_answers
    }

    /// Starts one call of an `AgentRun` step as the model makes it. A call that cannot run
    /// settles at once; a `final_result` call is returned as a candidate for the parent's output
    /// acceptance.
    pub(crate) fn add_step_call<E: From<ToolCallEffect>>(
        &mut self,
        id: CallId,
        mut item: FunctionCall,
        agent: &AgentDefinition,
        offered: Option<&[lk_agents_abi::session::InputCandidate]>,
        fx: &mut Vec<E>,
    ) -> Option<FinalCandidate> {
        if item.name == FINAL_RESULT_TOOL && matches!(agent.output, OutputSpec::Structured { .. }) {
            item.extra.remove(crate::delegation::remote::routing::INPUT_OFFERS_KEY);
            item.extra.remove(lk_agents_abi::llm::tool_executor::LIVE_LOCAL_PENDING_KEY);
            item.extra.remove(lk_agents_abi::llm::tool_executor::REMOTE_REPORT_KEY);
            let candidate = FinalCandidate { call: id, value: final_value(agent, &item.arguments) };
            let phase = Phase::Validating;
            self.calls.push(Call {
                id,
                item,
                phase,
                cancellation_requested: false,
                reports_remote: false,
            });
            return Some(candidate);
        }
        self.add_with_offers(id, item, &agent.tools, offered, fx);
        None
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.calls.is_empty()
    }

    /// A step whose calls may consume the read-backs answered by `approval_answers`.
    pub fn new(approval_answers: BTreeSet<String>) -> Self {
        ToolCalls { calls: Vec::new(), approval_answers }
    }

    /// The read-backs the step's later calls can consume, as the person's latest message left them.
    pub(crate) fn answered(&mut self, approval_answers: BTreeSet<String>) {
        self.approval_answers = approval_answers;
    }

    /// Starts one call as the model makes it, against the tools its request offered: an unknown
    /// tool or arguments that are not a JSON object settle at once as feedback.
    pub fn add<E: From<ToolCallEffect>>(
        &mut self,
        id: CallId,
        item: FunctionCall,
        tools: &[FunctionToolInfo],
        fx: &mut Vec<E>,
    ) {
        self.add_with_offers(id, item, tools, Some(&[]), fx);
    }

    fn add_with_offers<E: From<ToolCallEffect>>(
        &mut self,
        id: CallId,
        mut item: FunctionCall,
        tools: &[FunctionToolInfo],
        offered: Option<&[lk_agents_abi::session::InputCandidate]>,
        fx: &mut Vec<E>,
    ) {
        use crate::delegation::remote::routing;
        item.extra.remove(routing::INPUT_OFFERS_KEY);
        item.extra.remove(lk_agents_abi::llm::tool_executor::LIVE_LOCAL_PENDING_KEY);
        item.extra.remove(lk_agents_abi::llm::tool_executor::REMOTE_REPORT_KEY);
        let tool = find(tools, &item.name);
        let remote = tool.is_some_and(|tool| tool.remote.is_some() && tool.local_agent.is_none());
        let arguments = serde_json::from_str::<Value>(&item.arguments).ok();
        // with a response offered to this remote, routing tells identical calls apart
        let remote_id = tool.and_then(|tool| tool.remote.as_deref());
        let answers_offered = offered.is_none_or(|offered| {
            offered.iter().any(|candidate| {
                candidate.response.is_some()
                    && candidate
                        .reference
                        .remote()
                        .is_some_and(|(owner, ..)| Some(owner) == remote_id)
            })
        });
        // repetition within one step is not another request when an earlier call carries the work
        let repeated = remote
            && !answers_offered
            && arguments.is_some()
            && self.calls.iter().any(|earlier| {
                let carries = match &earlier.phase {
                    Phase::Preparing { .. }
                    | Phase::Recovering
                    | Phase::Admitting { .. }
                    | Phase::ReadingBack { .. }
                    | Phase::Running { .. } => true,
                    Phase::Settled(_) => crate::tool_calls::remote_report(&earlier.item)
                        .is_some_and(|report| report != RemoteReport::Failed),
                    Phase::Refusing { .. } | Phase::Validating => false,
                };
                carries
                    && earlier.item.name == item.name
                    && serde_json::from_str::<Value>(&earlier.item.arguments).ok() == arguments
            });
        let phase = if repeated {
            let outcome = ToolOutcome::Value {
                text: ALREADY_TRACKED.into(),
                reply_required: true,
                verbatim: false,
                more: None,
            };
            fx.push(result_event(&item, &outcome).into());
            Phase::Settled(Settled { outcome, input_request: None, retry: false })
        } else {
            if tool.is_some_and(|tool| tool.remote.is_some()) {
                match offered {
                    Some(offered) => routing::capture_offers(&mut item, offered),
                    None => {
                        item.extra.insert(routing::INPUT_OFFERS_KEY.into(), Value::Null);
                    }
                }
            }
            prepare(id, &item, tools, fx)
        };
        self.calls.push(Call {
            id,
            item,
            phase,
            cancellation_requested: false,
            reports_remote: remote,
        });
    }

    /// The host prepared the call's arguments; `history` is what approval reads, the calls
    /// decided before this step with their outputs. `false` when the call was not preparing.
    pub fn prepared<'h, E: From<ToolCallEffect>>(
        &mut self,
        id: CallId,
        (prepared, identity): (ResourceId, ArgumentIdentity),
        tools: &[FunctionToolInfo],
        history: impl Iterator<Item = &'h ChatItem> + Clone,
        running: &[RunningToolExecution],
        fx: &mut Vec<E>,
    ) -> bool {
        let Some(call) = self.call_mut(id) else {
            return false;
        };
        if matches!(call.phase, Phase::Recovering) {
            fx.push(
                ToolCallEffect::Execute {
                    call: id,
                    prepared,
                    function_call: call.item.clone(),
                    approval: approval::mark(&call.item),
                }
                .into(),
            );
            call.phase = Phase::Running { identity: approval::canonical(&identity) };
            return true;
        }
        let Phase::Preparing { confirmed } = call.phase else {
            return false;
        };
        call.phase = Phase::Admitting { prepared, identity, confirmed };
        self.admit(tools, history, running, fx);
        true
    }

    /// Binding or validation failed: the error is the model's feedback and counts as a retry.
    pub fn prepare_failed<'h, E: From<ToolCallEffect>>(
        &mut self,
        id: CallId,
        failure: PrepareFailure,
        tools: &[FunctionToolInfo],
        history: impl Iterator<Item = &'h ChatItem> + Clone,
        running: &[RunningToolExecution],
        fx: &mut Vec<E>,
    ) {
        let Some(call) = self.call_mut(id) else {
            return;
        };
        if !matches!(call.phase, Phase::Preparing { .. } | Phase::Recovering) {
            return;
        }
        let outcome = match failure {
            PrepareFailure::Refused(feedback) => ToolOutcome::ToolError(feedback),
            PrepareFailure::Internal => ToolOutcome::Internal,
            PrepareFailure::Host(error) => {
                log::error!(target: lk_agents_abi::LOG_TARGET, "preparing a tool call failed: {error}");
                ToolOutcome::Internal
            }
        };
        settle(call, outcome, true, fx);
        self.admit(tools, history, running, fx);
    }

    /// The call's task ended without reporting: a call preparing or reading back settles as an
    /// internal failure. `true` when its body runs: the caller settles it on the executor's
    /// answer.
    pub fn lost<'h, E: From<ToolCallEffect>>(
        &mut self,
        id: CallId,
        tools: &[FunctionToolInfo],
        history: impl Iterator<Item = &'h ChatItem> + Clone,
        running: &[RunningToolExecution],
        fx: &mut Vec<E>,
    ) -> bool {
        let Some(call) = self.call_mut(id) else {
            return false;
        };
        match call.phase {
            Phase::Preparing { .. } | Phase::Recovering => {
                self.prepare_failed(id, PrepareFailure::Internal, tools, history, running, fx)
            }
            Phase::ReadingBack { .. } => {
                self.read_back_settled(id, None, tools, history, running, fx)
            }
            Phase::Running { .. } => return true,
            _ => {}
        }
        false
    }

    pub fn read_back<'h, E: From<ToolCallEffect>>(
        &mut self,
        id: CallId,
        answer: Result<ReadBackAnswer, HostError>,
        tools: &[FunctionToolInfo],
        history: impl Iterator<Item = &'h ChatItem> + Clone,
        running: &[RunningToolExecution],
        fx: &mut Vec<E>,
    ) {
        self.read_back_settled(id, answer.ok(), tools, history, running, fx);
    }

    /// The read-back's answer; `None` when it failed.
    fn read_back_settled<'h, E: From<ToolCallEffect>>(
        &mut self,
        id: CallId,
        answer: Option<ReadBackAnswer>,
        tools: &[FunctionToolInfo],
        history: impl Iterator<Item = &'h ChatItem> + Clone,
        running: &[RunningToolExecution],
        fx: &mut Vec<E>,
    ) {
        let Some(call) = self.call_mut(id) else {
            return;
        };
        let Phase::ReadingBack { prepared, ref identity } = call.phase else {
            return;
        };
        let canonical = approval::canonical(identity);
        fx.push(ToolCallEffect::ReleaseArguments { prepared }.into());
        let outcome = match answer {
            Some(ReadBackAnswer::Question(question)) => {
                approval::set_mark(&mut call.item, Approval::Asked, &canonical);
                ToolOutcome::InputRequired { question, verbatim: true }
            }
            // Something is missing before there is anything to approve: not a read-back.
            Some(ReadBackAnswer::InputRequired { question, verbatim }) => {
                ToolOutcome::InputRequired { question, verbatim }
            }
            None => ToolOutcome::Internal,
        };
        settle(call, outcome, false, fx);
        self.admit(tools, history, running, fx);
    }

    /// The host rendered a refused call's template: its output, the framework's text when
    /// `None` or when the template raised.
    pub fn template_rendered<E: From<ToolCallEffect>>(
        &mut self,
        id: CallId,
        rendered: Result<Option<String>, HostError>,
        fx: &mut Vec<E>,
    ) {
        let Some(call) = self.call_mut(id) else {
            return;
        };
        let Phase::Refusing { template } = &call.phase else {
            return;
        };
        let text = rendered_template(rendered).unwrap_or_else(|| duplicate_text(template));
        settle(call, ToolOutcome::ToolError(text), false, fx);
    }

    pub fn progress<E: From<ToolCallEffect>>(
        &mut self,
        id: CallId,
        message: String,
        silent: bool,
        fx: &mut Vec<E>,
    ) {
        if let Some(call) = self.call_mut(id).filter(|c| matches!(c.phase, Phase::Running { .. })) {
            fx.push(
                ToolCallEffect::Emit(StreamEvent::Progress {
                    call_id: call.item.call_id.clone(),
                    tool_name: call.item.name.clone(),
                    message,
                    silent,
                })
                .into(),
            );
        }
    }

    pub fn update_extra(&mut self, id: CallId, mut extra: Map<String, Value>) {
        extra.remove(lk_agents_abi::llm::tool_executor::REMOTE_REPORT_KEY);
        let Some(call) = self.call_mut(id) else {
            return;
        };
        if matches!(call.phase, Phase::Running { .. }) {
            call.item.extra.extend(extra);
        }
    }

    /// Another session reply intentionally replaces this admitted body's execution; a
    /// subsequent cancelled result is expected for this call only.
    pub(crate) fn request_cancellation(&mut self, id: CallId) {
        if let Some(call) =
            self.call_mut(id).filter(|call| matches!(call.phase, Phase::Running { .. }))
        {
            call.cancellation_requested = true;
        }
    }

    /// The body's outcome; `true` when it reports a cancellation nobody asked for. An update
    /// is progress: the tool runs on.
    pub fn body_settled<E: From<ToolCallEffect>>(
        &mut self,
        id: CallId,
        report: lk_agents_abi::llm::tool_executor::ToolReport,
        fx: &mut Vec<E>,
    ) -> bool {
        let lk_agents_abi::llm::tool_executor::ToolReport { outcome, input_request, .. } = report;
        if let ToolOutcome::Update { raw, reply_required, .. } = outcome {
            self.progress(id, raw, !reply_required, fx);
            return false;
        }
        let Some(call) = self.call_mut(id) else {
            return false;
        };
        if !matches!(call.phase, Phase::Running { .. }) {
            return false;
        }
        if call.reports_remote {
            crate::tool_calls::record_remote_report(&mut call.item, &outcome);
        }
        let cancelled = matches!(outcome, ToolOutcome::Cancelled) && !call.cancellation_requested;
        let retry = matches!(outcome, ToolOutcome::ModelRetry(_));
        settle_reported(call, outcome, input_request.map(|reference| *reference), retry, fx);
        cancelled
    }

    /// A body that released its step with its first update (`ctx.update()` on a call): the
    /// update answers the call, and the body runs on outside the step.
    pub fn detached<E: From<ToolCallEffect>>(
        &mut self,
        id: CallId,
        update: ToolOutcome,
        fx: &mut Vec<E>,
    ) {
        let Some(call) = self.call_mut(id) else {
            return;
        };
        if matches!(call.phase, Phase::Running { .. }) {
            settle(call, update, false, fx);
        }
    }

    /// The parent's verdict on a `final_result` candidate: `None` accepted.
    pub(crate) fn final_settled<E: From<ToolCallEffect>>(
        &mut self,
        id: CallId,
        rejection: Option<String>,
        fx: &mut Vec<E>,
    ) {
        let Some(call) = self.call_mut(id) else {
            return;
        };
        if !matches!(call.phase, Phase::Validating) {
            return;
        }
        let outcome = match rejection {
            None => value_outcome("final result recorded"),
            Some(reason) => {
                ToolOutcome::ToolError(format!("invalid {FINAL_RESULT_TOOL}: {reason}"))
            }
        };
        settle(call, outcome, false, fx);
    }

    /// Cancels every call still in flight and returns the ones whose settlement is still owed.
    pub fn cancel<E: From<ToolCallEffect>>(&mut self, fx: &mut Vec<E>) -> Vec<CallId> {
        let mut owed = Vec::new();
        for call in &mut self.calls {
            match call.phase {
                Phase::Preparing { .. }
                | Phase::Recovering
                | Phase::ReadingBack { .. }
                | Phase::Running { .. }
                | Phase::Refusing { .. } => {
                    fx.push(ToolCallEffect::Cancel { call: call.id }.into());
                    owed.push(call.id);
                }
                Phase::Admitting { prepared, .. } => {
                    fx.push(ToolCallEffect::ReleaseArguments { prepared }.into());
                    settle(call, ToolOutcome::Cancelled, false, fx);
                }
                Phase::Validating | Phase::Settled(_) => {}
            }
        }
        owed
    }

    /// The latest call the model made as `call_id`.
    pub fn find(&self, call_id: &str) -> Option<CallId> {
        self.calls.iter().rev().find(|c| c.item.call_id == call_id).map(|c| c.id)
    }

    /// The call as recorded so far, its approval marks included.
    pub(crate) fn running_call(&self, id: CallId) -> Option<&FunctionCall> {
        self.calls
            .iter()
            .find(|call| call.id == id && matches!(call.phase, Phase::Running { .. }))
            .map(|call| &call.item)
    }

    pub fn item(&self, id: CallId) -> Option<&FunctionCall> {
        self.calls.iter().find(|c| c.id == id).map(|c| &c.item)
    }

    /// The call's settlement, once it has one.
    pub fn settled(&self, id: CallId) -> Option<&Settled> {
        match &self.calls.iter().find(|c| c.id == id)?.phase {
            Phase::Settled(settled) => Some(settled),
            _ => None,
        }
    }

    pub fn all_settled(&self) -> bool {
        self.calls.iter().all(|c| matches!(c.phase, Phase::Settled(_)))
    }

    /// Only admitted calls may have an external effect. Preserve running calls without
    /// inventing a result, so recovery can refuse to replay an unknown outcome.
    pub(crate) fn checkpoint_items(
        &self,
        mode: tool_outcome::Mode,
        created_at: std::time::SystemTime,
    ) -> Vec<ChatItem> {
        let mut items = Vec::new();
        for call in &self.calls {
            if !matches!(call.phase, Phase::Running { .. } | Phase::Settled(_)) {
                continue;
            }
            items.push(ChatItem::FunctionCall(call.item.clone()));
            if let Phase::Settled(settled) = &call.phase {
                let shape = tool_outcome::shape(&settled.outcome, mode);
                let mut output = lk_agents_abi::FunctionCallOutput::new(
                    call.item.output_id(),
                    &call.item.call_id,
                    shape.text,
                    shape.is_error,
                    created_at,
                );
                output.name = call.item.name.clone();
                output.reply_required = shape.reply_required;
                items.push(ChatItem::FunctionCallOutput(output));
            }
        }
        items
    }

    pub(crate) fn has_terminal_outcome(&self) -> bool {
        self.calls.iter().any(|call| {
            matches!(&call.phase,
            Phase::Settled(settled) if matches!(settled.outcome,
                ToolOutcome::InputRequired { .. } | ToolOutcome::StopResponse)
                || tool_outcome::verbatim(&settled.outcome).is_some())
        })
    }

    pub(crate) fn delegation_checkpoint(
        &self,
        delegated: &[CallId],
        mode: tool_outcome::Mode,
        created_at: std::time::SystemTime,
    ) -> Option<Vec<ChatItem>> {
        // A sibling with a terminal outcome still belongs to AgentRun's terminal arbitration.
        // The session must not discard it in order to start a child.
        if delegated.iter().any(|id| !self.calls.iter().any(|c| c.id == *id)) {
            return None;
        }
        let mut items = Vec::new();
        for call in &self.calls {
            items.push(ChatItem::FunctionCall(call.item.clone()));
            match &call.phase {
                Phase::Running { .. } if delegated.contains(&call.id) => {}
                Phase::Settled(settled) => {
                    let outcome = &settled.outcome;
                    let shape = tool_outcome::shape(outcome, mode);
                    let mut output = lk_agents_abi::FunctionCallOutput::new(
                        call.item.output_id(),
                        &call.item.call_id,
                        shape.text,
                        shape.is_error,
                        created_at,
                    );
                    output.name = call.item.name.clone();
                    output.reply_required = shape.reply_required;
                    items.push(ChatItem::FunctionCallOutput(output));
                }
                _ => return None,
            }
        }
        Some(items)
    }

    /// The settled calls in model order.
    pub fn finish(self) -> Vec<Recorded> {
        self.calls
            .into_iter()
            .filter_map(|c| match c.phase {
                Phase::Settled(settled) => Some(Recorded { id: c.id, item: c.item, settled }),
                _ => None,
            })
            .collect()
    }

    fn call_mut(&mut self, id: CallId) -> Option<&mut Call> {
        self.calls.iter_mut().find(|c| c.id == id)
    }

    /// Decides every prepared call whose earlier calls of the same tool are decided, in model
    /// order: approval binds the validated identity, and a grant is consumed by the first repeat.
    fn admit<'h, E: From<ToolCallEffect>>(
        &mut self,
        tools: &[FunctionToolInfo],
        history: impl Iterator<Item = &'h ChatItem> + Clone,
        running: &[RunningToolExecution],
        fx: &mut Vec<E>,
    ) {
        for index in 0..self.calls.len() {
            if !matches!(self.calls[index].phase, Phase::Admitting { .. }) {
                continue;
            }
            let name = self.calls[index].item.name.clone();
            let undecided = self.calls[..index].iter().any(|c| {
                c.item.name == name
                    && matches!(
                        c.phase,
                        Phase::Preparing { .. }
                            | Phase::Admitting { .. }
                            | Phase::ReadingBack { .. }
                    )
            });
            if undecided {
                continue;
            }
            self.decide(index, tools, history.clone(), running, fx);
        }
    }

    fn decide<'h, E: From<ToolCallEffect>>(
        &mut self,
        index: usize,
        tools: &[FunctionToolInfo],
        history: impl Iterator<Item = &'h ChatItem> + Clone,
        external: &[RunningToolExecution],
        fx: &mut Vec<E>,
    ) {
        let Some(tool) = find(tools, &self.calls[index].item.name) else {
            return;
        };
        let Phase::Admitting { prepared, ref identity, confirmed } = self.calls[index].phase else {
            return;
        };
        let identity = identity.clone();
        let canonical = approval::canonical(&identity);
        if let Some(read_back) = tool.needs_approval {
            // The history and this step's earlier decisions, the read-backs' answers included.
            let earlier: Vec<ChatItem> = (self.calls[..index].iter())
                .map(|c| ChatItem::FunctionCall(c.item.clone()))
                .collect();
            let call = &mut self.calls[index];
            // Shorten history references to the lifetime of this step's local decisions.
            let decided = history.map(|item| -> &ChatItem { item }).chain(&earlier);
            if let Some(source) =
                approval::granted(decided, &self.approval_answers, &call.item.name, &canonical)
            {
                approval::set_grant(&mut call.item, &canonical, source);
            } else if read_back == ReadBack::Function {
                fx.push(
                    ToolCallEffect::ReadBack {
                        call: call.id,
                        tool: call.item.name.clone(),
                        prepared,
                    }
                    .into(),
                );
                call.phase = Phase::ReadingBack { prepared, identity };
                return;
            } else {
                approval::set_mark(&mut call.item, Approval::Asked, &canonical);
                fx.push(ToolCallEffect::ReleaseArguments { prepared }.into());
                let question = approval::read_back(&tool.spec.description, &identity);
                let outcome = ToolOutcome::InputRequired { question, verbatim: true };
                return settle(call, outcome, false, fx);
            }
        }
        let key = match tool.duplicate_scope {
            DuplicateScope::Name => None,
            DuplicateScope::NameAndArgs => Some(canonical.clone()),
        };
        let running: Vec<usize> = (0..self.calls.len())
            .filter(|&i| i != index && self.calls[i].item.name == tool.spec.name)
            .filter(|&i| match &self.calls[i].phase {
                Phase::Running { identity } => key.as_ref().is_none_or(|k| k == identity),
                _ => false,
            })
            .collect();
        let outside: Vec<&RunningToolExecution> = external
            .iter()
            .filter(|r| r.call.name == tool.spec.name)
            .filter(|r| key.as_ref().is_none_or(|k| *k == approval::canonical(&r.identity)))
            .collect();
        let refusal = match tool.on_duplicate {
            _ if running.is_empty() && outside.is_empty() => None,
            DuplicateMode::Allow => None,
            DuplicateMode::Reject => Some(false),
            DuplicateMode::Confirm if !confirmed => Some(true),
            DuplicateMode::Confirm => None,
            DuplicateMode::Replace => {
                for &i in &running {
                    self.calls[i].cancellation_requested = true;
                    fx.push(ToolCallEffect::Cancel { call: self.calls[i].id }.into());
                }
                for body in &outside {
                    fx.push(ToolCallEffect::CancelExecution { execution: body.execution }.into());
                }
                None
            }
        };
        if let Some(confirm) = refusal {
            let shown: Vec<&FunctionCall> = running
                .iter()
                .map(|&i| &self.calls[i].item)
                .chain(outside.iter().map(|r| &r.call))
                .collect();
            let template = duplicate_template(&tool.spec.name, &shown, confirm);
            let call = &mut self.calls[index];
            fx.push(ToolCallEffect::ReleaseArguments { prepared }.into());
            fx.push(
                ToolCallEffect::RenderToolHandlingTemplate {
                    call: call.id,
                    template: template.clone(),
                }
                .into(),
            );
            call.phase = Phase::Refusing { template };
            return;
        }
        let call = &mut self.calls[index];
        let arguments = match identity {
            ArgumentIdentity::Json(value) => value,
            ArgumentIdentity::Fingerprint(_) => Value::Null,
        };
        fx.push(
            ToolCallEffect::Emit(StreamEvent::ToolCall {
                call_id: call.item.call_id.clone(),
                tool_name: call.item.name.clone(),
                arguments,
            })
            .into(),
        );
        fx.push(
            ToolCallEffect::Execute {
                call: call.id,
                prepared,
                function_call: call.item.clone(),
                approval: approval::mark(&call.item),
            }
            .into(),
        );
        call.phase = Phase::Running { identity: canonical };
    }
}

/// How a step takes a call the model made, before the tool machine sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    /// An offered tool: the machine decides the call.
    Offered,
    /// A name the request did not offer: answered as unknown, never run.
    Unoffered,
    /// The step forbade tools (`tool_choice="none"`): recorded as made, never run.
    Forbidden { offered: bool },
}

impl Admission {
    /// The request offered the tool.
    pub fn offered(self) -> bool {
        matches!(self, Admission::Offered | Admission::Forbidden { offered: true })
    }
}

/// The model's call as a streaming step takes it: arguments a model template leaked into are
/// repaired in place, preserving the repaired form in provider-compatible history.
pub fn admit(call: &mut FunctionCall, offered: &[ToolSpec], forbidden: bool) -> Admission {
    // Recorded as JSON: repaired when malformed, `{}` when streamed empty.
    if serde_json::from_str::<Value>(&call.arguments).is_err()
        && let Ok(parsed) = tool_arguments::parse(&call.arguments)
    {
        call.arguments = Value::Object(parsed.arguments).to_string();
    }
    let spec = offered.iter().find(|t| t.name == call.name);
    match (forbidden, spec) {
        (true, spec) => Admission::Forbidden { offered: spec.is_some() },
        (false, Some(_)) => Admission::Offered,
        (false, None) => Admission::Unoffered,
    }
}

/// Why the host did not prepare a call's arguments. Either way the call spends a retry.
#[derive(Debug, Clone, PartialEq)]
pub enum PrepareFailure {
    /// The arguments did not bind or validate: the message is the model's feedback.
    Refused(String),
    /// The call was lost before the host answered; the model is told nothing about it.
    Internal,
    /// The host failed preparing it: logged here, and the model is told nothing about it.
    Host(lk_agents_abi::errors::HostError),
}

// Host binding is shared by fresh calls and journal-authorized original-call recovery.
// Only fresh calls capture offers and remove provider-supplied native provenance above.
fn prepare<E: From<ToolCallEffect>>(
    id: CallId,
    item: &FunctionCall,
    tools: &[FunctionToolInfo],
    fx: &mut Vec<E>,
) -> Phase {
    let tool = find(tools, &item.name);
    let failed = |text: String, fx: &mut Vec<E>| {
        let outcome = ToolOutcome::ToolError(text);
        fx.push(result_event(item, &outcome).into());
        Phase::Settled(Settled { outcome, input_request: None, retry: true })
    };
    let Some(tool) = tool else {
        return failed(format!("unknown tool `{}`", item.name), fx);
    };
    let parsed = match tool_arguments::parse(&item.arguments) {
        Ok(parsed) => parsed,
        Err(error) => return failed(error.message, fx),
    };
    if let Some(repair) = parsed.repair {
        fx.push(
            ToolCallEffect::ArgumentsRepaired {
                call_id: item.call_id.clone(),
                error: repair.error,
                repaired: repair.repaired,
            }
            .into(),
        );
    }
    let mut arguments = parsed.arguments;
    let confirmed = match tool.on_duplicate {
        DuplicateMode::Confirm => arguments
            .remove(CONFIRM_DUPLICATE_PARAM)
            .is_some_and(|v| crate::llm::provider_format::is_truthy(&v)),
        _ => false,
    };
    if !tool.raw_schema {
        arguments = with_defaults(arguments, &tool.spec.json_schema);
    }
    fx.push(ToolCallEffect::Prepare { call: id, arguments, function_call: item.clone() }.into());
    Phase::Preparing { confirmed }
}

fn find<'a>(tools: &'a [FunctionToolInfo], name: &str) -> Option<&'a FunctionToolInfo> {
    tools.iter().find(|t| t.spec.name == name)
}

/// The schema's defaults for omitted parameters: the framework's, applied before the host
/// validates, so a call that omits a default and one that spells it are the same call.
fn with_defaults(arguments: Map<String, Value>, schema: &Value) -> Map<String, Value> {
    let value = Value::Object(arguments);
    match crate::llm::schema::inject_schema_defaults(&value, schema, schema) {
        Ok(Value::Object(filled)) => filled,
        _ => match value {
            Value::Object(arguments) => arguments,
            _ => Map::new(),
        },
    }
}

/// A `final_result` call's value: its arguments, unwrapped when the schema was wrapped.
fn final_value(
    agent: &AgentDefinition,
    raw: &str,
) -> Result<Value, lk_agents_abi::agent::ToolArgumentError> {
    let arguments = tool_arguments::parse(raw)?.arguments;
    if !agent::output_wrapped(agent) {
        return Ok(Value::Object(arguments));
    }
    let mut arguments = arguments;
    arguments
        .remove(WRAPPED_RESULT_KEY)
        .ok_or_else(|| format!("missing required argument `{WRAPPED_RESULT_KEY}`").into())
}

fn value_outcome(text: &str) -> ToolOutcome {
    ToolOutcome::Value { text: text.to_owned(), reply_required: true, verbatim: false, more: None }
}

fn settle<E: From<ToolCallEffect>>(
    call: &mut Call,
    outcome: ToolOutcome,
    retry: bool,
    fx: &mut Vec<E>,
) {
    settle_reported(call, outcome, None, retry, fx);
}

fn settle_reported<E: From<ToolCallEffect>>(
    call: &mut Call,
    outcome: ToolOutcome,
    input_request: Option<lk_agents_abi::session::InputRequestRef>,
    retry: bool,
    fx: &mut Vec<E>,
) {
    let input_request =
        matches!(outcome, ToolOutcome::InputRequired { .. }).then_some(input_request).flatten();
    fx.push(result_event(&call.item, &outcome).into());
    call.phase = Phase::Settled(Settled { outcome, input_request, retry });
}

/// The call's result as it is recognised, before any model-order assembly.
fn result_event(item: &FunctionCall, outcome: &ToolOutcome) -> ToolCallEffect {
    // The text and error flag: the same in every mode.
    let shape = tool_outcome::shape(outcome, tool_outcome::Mode::Text);
    let status = match outcome {
        ToolOutcome::Cancelled => ToolResultStatus::Cancelled,
        _ if shape.is_error => ToolResultStatus::Failed,
        _ => ToolResultStatus::Completed,
    };
    ToolCallEffect::Emit(StreamEvent::ToolResult {
        call_id: item.call_id.clone(),
        tool_name: item.name.clone(),
        status,
        output: shape.text,
    })
}

#[cfg(test)]
mod admit_tests {
    use super::*;

    fn repaired(raw: &str) -> String {
        let mut call = FunctionCall {
            id: "c".into(),
            call_id: "c".into(),
            arguments: raw.into(),
            name: "lookup".into(),
            created_at: std::time::SystemTime::UNIX_EPOCH,
            extra: Default::default(),
            group_id: None,
        };
        admit(&mut call, &[], false);
        call.arguments
    }

    // Catches: a repaired call's arguments left malformed in history, valid ones rewritten, or a
    // zero-argument call streamed empty sent back as `""`, which providers refuse.
    #[test]
    fn malformed_arguments_are_kept_repaired() {
        let raw = r#"{"order_id": ["<|\"|\"O_WAAB70<|\"|\"]}"#;
        assert!(serde_json::from_str::<Value>(&repaired(raw)).is_ok(), "{}", repaired(raw));
        assert_eq!(repaired(r#"{"label":"human<|im_end|>"#), r#"{"label":"human"}"#);
        assert_eq!(repaired(r#"{"a": 1}"#), r#"{"a": 1}"#);
        assert_eq!(repaired(""), "{}");
    }
}
