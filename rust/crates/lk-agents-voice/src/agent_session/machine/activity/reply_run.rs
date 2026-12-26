use crate::agent::Source;
use crate::agent_session::effects::VoiceEffect;
use crate::agent_session::machine::activity::scheduling::SpeechId;
use crate::agent_session::{Answer, RequestId, VoiceDriver};
use crate::events::RunOutcome as VoiceRunOutcome;
use crate::generation::{PlanSpec, PlannedReply};
use crate::tool_executor::{
    APPROVAL_KEY, AgentFrame, CallId, HostedTool, NextReply, Rendering, StepEnd, StepNext, ToolGo,
    ToolOutcome, Toolset,
};
use crate::trace::{GenerationStep, ToolStep as TraceToolStep};
use lk_agents_abi::agent::run::{Output, RunError, RunOutcome, RunResult, ValidationId};
use lk_agents_abi::agent::{AgentDefinition, FunctionToolInfo, OutputSpec, Retries};
use lk_agents_abi::{
    ChatItem, ChoiceDelta, FunctionCall, HostRef, LlmChunk, MetricsReport, Role, ToolChoice,
    ToolSpec,
};
use lk_agents_core::agent_run::{
    AgentRun, AgentRunContinuation, AgentRunEffect, AgentRunEvent, Opening, OutputVerdict,
    RunInput, StepId,
};
use std::collections::BTreeMap;
use std::sync::Arc;

// The run decides each step (admission, approval, retries, output acceptance); the floor decides
// when calls start and what an interruption or step limit leaves of a step.

/// A model reply's run, and what the floor and the reply task wait on from it.
pub struct ReplyRun {
    pub(super) run: AgentRun,
    pub(super) input_gate: super::input::ReplyInputGate,
    pub(super) input_scope: super::input::ReplyInputScope,
    deferred_spoken: Option<Option<String>>,
    /// The agent hosting the reply's callbacks.
    pub(super) agent: Option<Arc<dyn AgentFrame>>,
    /// What the reply's next steps are planned with.
    pub(super) plan: PlanSpec,
    /// A realtime reply: its server plans each step.
    pub(super) realtime: bool,
    /// The model request of the step in flight, until its words are in.
    request: Option<lk_agents_core::agent_run::RequestId>,
    /// The step's calls whose task still awaits a move.
    calls: BTreeMap<CallId, ReplyCall>,
    /// The step made calls the run admitted.
    acting: bool,
    /// Where the step's tool results stand.
    pub(super) results: StepResults,
    /// The reply task waiting for its next step.
    waiter: Option<RequestId>,
    /// The reply's next step, waiting for the task to ask.
    next: Option<StepNext>,
    previous_user_metrics: Option<MetricsReport>,
    /// The values the agent accepted, by validation.
    accepted: BTreeMap<ValidationId, HostRef>,
}

impl std::fmt::Debug for ReplyRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReplyRun")
            .field("request", &self.request)
            .field("results", &self.results)
            .finish_non_exhaustive()
    }
}

impl ReplyRun {
    pub(super) fn forwarding_remote(&mut self, remote_id: &str) -> Vec<String> {
        self.run.forwarding_remote(remote_id)
    }

    pub(crate) fn input_offers(&mut self, offered: Vec<lk_agents_abi::session::InputCandidate>) {
        self.run.set_input_offers(offered);
    }

    pub(super) fn new(
        run: AgentRun,
        agent: Option<Arc<dyn AgentFrame>>,
        plan: PlanSpec,
        realtime: bool,
        request: Option<lk_agents_core::agent_run::RequestId>,
    ) -> Self {
        let input_scope =
            super::input::ReplyInputScope::capture(plan.new_message.as_ref(), run.input_answers());
        ReplyRun {
            run,
            input_gate: super::input::ReplyInputGate::Ready,
            input_scope,
            deferred_spoken: None,
            agent,
            plan,
            realtime,
            request,
            calls: BTreeMap::new(),
            acting: false,
            results: StepResults::Open,
            waiter: None,
            next: None,
            previous_user_metrics: None,
            accepted: BTreeMap::new(),
        }
    }

    /// The finished run's output, taken from the values the agent accepted, and whether the
    /// person cut it.
    fn take_output(
        &mut self,
        result: Result<RunResult, RunError>,
    ) -> (Option<VoiceRunOutcome>, bool) {
        let RunResult { outcome, interrupted, .. } = match result {
            Ok(result) => result,
            Err(
                error @ (RunError::ToolRetriesExceeded { .. }
                | RunError::OutputRetriesExceeded { .. }
                | RunError::Host(_)),
            ) => return (Some(VoiceRunOutcome::Failed(error)), false),
            // The session reports a model's failure on the speech; a cancelled run is the
            // person's cut.
            Err(_) => return (None, false),
        };
        let output = match outcome {
            RunOutcome::Completed { output: Output::Validated(validation) } => self
                .accepted
                .remove(&validation)
                .map(|final_output| VoiceRunOutcome::Completed { validation, final_output }),
            // A validated text: the agent's accepted value, the last validation's.
            RunOutcome::Completed { output: Output::Text(_) } => {
                self.accepted.pop_last().map(|(validation, final_output)| {
                    VoiceRunOutcome::Completed { validation, final_output }
                })
            }
            RunOutcome::NoOutput => None,
            RunOutcome::InputRequired(ask) => Some(VoiceRunOutcome::InputRequired(ask)),
        };
        (output, interrupted)
    }
}

/// What the run settled a step with.
#[derive(Debug)]
pub(super) struct Settled {
    pub(super) step: StepId,
    pub(super) items: Vec<ChatItem>,
    pub(super) terminal_call: Option<String>,
}

/// The executor's end of a step.
#[derive(Debug)]
pub(super) struct Ended {
    /// The executor's step number.
    pub(super) step: u32,
    pub(super) end: Box<StepEnd>,
}

/// Where a step's tool results stand. The run's settlement and the executor's end each arrive
/// once, in either order; the second hands both on, and the floor's verdict returns to the step
/// the run settled.
#[derive(Debug, Default)]
pub(super) enum StepResults {
    #[default]
    Open,
    /// The run settled the step; the executor has not ended it.
    Settled(Settled),
    /// The executor ended the step; the run has not settled it.
    Ended(Ended),
    /// Both arrived: the results are being handled, then the floor's verdict goes to `StepId`.
    Handling(StepId),
}

impl StepResults {
    /// The run settled the step: both halves once the executor ended it too.
    fn settled(&mut self, settled: Settled) -> Option<(Settled, Ended)> {
        match std::mem::take(self) {
            StepResults::Ended(ended) => Some(self.handling(settled, ended)),
            _ => {
                *self = StepResults::Settled(settled);
                None
            }
        }
    }

    /// The executor ended the step: both halves once the run settled it too.
    pub(super) fn ended(&mut self, ended: Ended) -> Option<(Settled, Ended)> {
        match std::mem::take(self) {
            StepResults::Settled(settled) => Some(self.handling(settled, ended)),
            _ => {
                *self = StepResults::Ended(ended);
                None
            }
        }
    }

    fn handling(&mut self, settled: Settled, ended: Ended) -> (Settled, Ended) {
        *self = StepResults::Handling(settled.step);
        (settled, ended)
    }

    /// The floor's verdict: the step it answers, when one is being handled.
    fn verdict(&mut self) -> Option<StepId> {
        match std::mem::take(self) {
            StepResults::Handling(step) => Some(step),
            other => {
                *self = other;
                None
            }
        }
    }
}

/// One call of the step, from its admission until its task heard its last move.
#[derive(Default)]
struct ReplyCall {
    /// Its task runs.
    started: bool,
    /// The move the run decided, not yet told to the task.
    next: Option<ToolGo>,
    /// The task awaiting its next move.
    waiting: Option<RequestId>,
}

/// A move after which the call's task asks nothing more.
fn last(go: &ToolGo) -> bool {
    matches!(go, ToolGo::Execute { .. } | ToolGo::Settled { .. } | ToolGo::Gone)
}

impl VoiceDriver {
    /// The run of a model reply about to start as `speech`, over the tools `toolset` offers and
    /// the budgets `retries`. `task`: a `VoiceTask`'s agent holds the floor. Returns the first
    /// step's assistant message id and tools, or `None` when the definition cannot run.
    pub(crate) fn open_reply_run(
        &mut self,
        speech: SpeechId,
        invocation_id: String,
        toolset: &Toolset,
        retries: Retries,
        plan: &PlanSpec,
        (realtime, task): (bool, bool),
    ) -> Option<(String, Vec<ToolSpec>)> {
        let definition = match self.activity.reply_definition(toolset, retries, task) {
            Ok(definition) => definition,
            Err(message) => {
                self.record_trace(crate::trace::CoreStep::PortFailure(message));
                return None;
            }
        };
        // Approval reads every agent's calls; the person's latest answers reach the run as they
        // come (the message this reply answers is committed once the speech is scheduled).
        let history: Vec<ChatItem> = self.session.chat_ctx.items().cloned().collect();
        let approval_answers = self.local_approval_answers(&definition.name);
        let input = RunInput {
            invocation_id,
            id_seed: self.session.ids.run_seed(),
            opening: Opening::Coordinated { approval_answers },
            history,
            delegated: false,
            mode: lk_agents_core::tool_outcome::Mode::Voice,
            llm: None,
            wall: self.step.anchor(),
            cleanup_timeout: lk_agents_abi::HOST_TEARDOWN_TIMEOUT,
        };
        let mut run = match AgentRun::new(definition, input) {
            Ok(run) => run,
            // The host validated the agent: an invalid one only reaches here from a handwritten
            // frame. The reply speaks, and makes no call.
            Err(_) => {
                self.record_trace(crate::trace::CoreStep::PortFailure(
                    "the reply's agent definition is invalid: its calls are not run",
                ));
                return None;
            }
        };
        let mut startup = run.handle(AgentRunEvent::Start, self.step.now);
        // Only the initial plan is taken here; every other effect waits for the reply record.
        let first = startup
            .iter()
            .position(|effect| matches!(effect, AgentRunEffect::PlanRequest { .. }))
            .map(|at| startup.remove(at));
        let (request, message_id, tools) = match first {
            Some(AgentRunEffect::PlanRequest { request, message_id, tools, .. }) => {
                (Some(request), Some(message_id), tools)
            }
            None => (None, None, Vec::new()),
            Some(_) => unreachable!("selected a planning effect"),
        };
        // The request offers the reply's tools (provider tools too) and what the run adds.
        let mut offered = plan.tools.clone();
        let added: Vec<ToolSpec> =
            tools.into_iter().filter(|t| offered.iter().all(|o| o.name != t.name)).collect();
        offered.extend(added);
        let input_scope =
            super::input::ReplyInputScope::capture(plan.new_message.as_ref(), run.input_answers());
        let mut plan = plan.clone();
        plan.tools = offered.clone();
        plan.record = None;
        plan.new_message = None;
        // Keep pending presentations through a tool preamble and its follow-up.
        if plan.pending_outputs.is_empty() {
            plan.turn_instructions = None;
        }
        plan.on_enter = false;
        plan.running_tool_calls = Vec::new();
        let mut reply = ReplyRun::new(run, toolset.agent.clone(), plan, realtime, request);
        reply.input_scope = input_scope;
        if let Some(request) = request {
            reply.input_gate = super::input::ReplyInputGate::Capturing {
                request,
                after: super::input::AfterCapture::Ready,
            };
            let human = match &reply.input_scope {
                super::input::ReplyInputScope::Human(message) => Some(message.clone()),
                _ => None,
            };
            self.record_effect(VoiceEffect::CaptureInputOffers { speech, request, human });
        }
        self.activity.tools.replies.insert(speech, reply);
        self.reply_effects(speech, startup);
        message_id.map(|message_id| (message_id, offered))
    }

    /// A live reply may learn delayed matching for its own human input. A newer human turn
    /// can revoke its authority, but cannot authorize an earlier proposal.
    pub(crate) fn replies_answered(&mut self) {
        let owners: Vec<_> = self
            .activity
            .tools
            .replies
            .iter()
            .map(|(speech, reply)| {
                let agent = reply
                    .agent
                    .as_ref()
                    .map(|agent| agent.definition().name.clone())
                    .or_else(|| self.activity.speech_agent(*speech).map(str::to_owned))
                    .unwrap_or_else(|| self.activity.agent.clone());
                (*speech, agent, reply.input_scope.clone())
            })
            .collect();
        for (speech, agent, scope) in owners {
            let approval_answers = self.scoped_local_approval_answers(&agent, &scope);
            self.reply_event(speech, AgentRunEvent::Answered { approval_answers });
        }
    }

    pub(crate) fn reply_input_answers(
        &self,
        speech: SpeechId,
        scope: &super::input::ReplyInputScope,
    ) -> std::collections::BTreeSet<String> {
        let Some(reply) = self.activity.tools.replies.get(&speech) else {
            return Default::default();
        };
        let agent = reply
            .agent
            .as_ref()
            .map(|agent| agent.definition().name.as_str())
            .or_else(|| self.activity.speech_agent(speech))
            .unwrap_or(&self.activity.agent);
        self.scoped_local_approval_answers(agent, scope)
    }

    /// A call another speech records (a read-back put, a grant spent) is what every other live
    /// reply's approval reads next.
    pub(crate) fn reply_recorded(&mut self, item: &ChatItem, source: &Source) {
        let ChatItem::FunctionCall(call) = item else { return };
        if !call.extra.contains_key(APPROVAL_KEY) {
            return;
        }
        let from = source.speech();
        let speeches: Vec<SpeechId> =
            self.activity.tools.replies.keys().copied().filter(|s| Some(*s) != from).collect();
        for speech in speeches {
            self.reply_event(speech, AgentRunEvent::Recorded { item: Box::new(item.clone()) });
        }
    }

    /// One event for `speech`'s run, and what it decides.
    pub(crate) fn reply_event(&mut self, speech: SpeechId, event: AgentRunEvent) {
        let running = self.activity.running_tool_executions(speech);
        let Some(reply) = self.activity.tools.replies.get_mut(&speech) else { return };
        let fx = reply.run.handle_with_running_tools(event, self.step.now, &running);
        self.reply_effects(speech, fx);
    }

    /// New items from each reply, including a run outliving its cut speech.
    pub(crate) fn checkpoint_reply_items(
        &self,
    ) -> impl Iterator<Item = (SpeechId, Vec<ChatItem>)> + '_ {
        (self.activity.tools.replies.iter())
            .map(|(speech, reply)| (*speech, reply.run.progress_new_items()))
    }

    fn reply_effects(&mut self, speech: SpeechId, fx: Vec<AgentRunEffect>) {
        for effect in fx {
            if self.session.storage.enabled
                && matches!(
                    effect,
                    AgentRunEffect::PlanRequest { .. } | AgentRunEffect::ToolExecute { .. }
                )
            {
                self.checkpoint_reply_effect(speech, effect);
            } else {
                self.reply_effects_ready(speech, vec![effect]);
            }
        }
    }

    pub(crate) fn reply_effects_ready(&mut self, speech: SpeechId, fx: Vec<AgentRunEffect>) {
        for effect in fx {
            match effect {
                AgentRunEffect::PlanRequest {
                    request,
                    message_id,
                    pending,
                    tools,
                    tools_forbidden,
                } => {
                    self.reply_planned(speech, request, message_id, pending, tools, tools_forbidden)
                }
                AgentRunEffect::HandleToolResults {
                    step,
                    items,
                    terminal_call,
                    input_requirements,
                    ..
                } => {
                    self.retain_local_requirements(speech, &input_requirements);
                    if self.run_contains_speech(speech) {
                        self.session.runs.retain_input_requirements(&input_requirements);
                    }
                    let settled = Settled { step, items, terminal_call };
                    let reply = self.activity.tools.replies.get_mut(&speech);
                    if let Some(both) = reply.and_then(|reply| reply.results.settled(settled)) {
                        self.handle_reply_tool_results(speech, both);
                    }
                }
                AgentRunEffect::CancelToolExecution { execution } => {
                    self.cancel_tool_execution(execution)
                }
                AgentRunEffect::ValidateOutput { validation, candidate } => {
                    self.validate_reply_output(speech, validation, candidate)
                }
                AgentRunEffect::OutputValidateCancel { validation } => {
                    self.record_effect(VoiceEffect::CancelOutputValidation { speech, validation });
                }
                AgentRunEffect::LlmRequestCancel { request } => {
                    // Keep the producer's explicit stream-close path. An unresponsive source
                    // is bounded by the existing speech interruption watchdog.
                    let request = request.0;
                    self.record_trace(GenerationStep::RequestCancelled { speech, request });
                    let cause = crate::trace::InterruptCause::RunCancelled;
                    self.force_interrupt_speech(self.step.now, speech, cause);
                }
                AgentRunEffect::ToolPrepare { call, arguments, .. } => {
                    self.activity.reply_move(speech, call, ToolGo::Prepare { call, arguments })
                }
                AgentRunEffect::ReadBackRender { call, .. } => {
                    self.activity.reply_move(speech, call, ToolGo::ReadBack { call })
                }
                AgentRunEffect::RenderToolHandlingTemplate { call, template } => {
                    self.render_refusal(speech, call, template)
                }
                AgentRunEffect::ToolExecute { call, function_call, .. } => {
                    self.session.usage.tool_started();
                    if self.run_contains_speech(speech)
                        && let Some(usage) = self.session.runs.usage()
                    {
                        usage.tool_started();
                    }
                    self.reply_executes(speech, call, &function_call);
                    let item = Box::new(function_call);
                    self.activity.reply_move(speech, call, ToolGo::Execute { item });
                }
                AgentRunEffect::ToolCancel { call } => {
                    self.record_effect(VoiceEffect::CancelToolRefusal { speech, call });
                    if let Some(effect) = self.activity.reply_cancels(speech, call) {
                        self.record_effect(effect);
                    }
                }
                AgentRunEffect::Finished { result, input_requirements } => {
                    if self.run_contains_speech(speech) {
                        self.session.runs.retain_input_requirements(&input_requirements);
                    }
                    self.reply_finished(speech, *result);
                }
                // As a text run reports it: the work is still owned and named, the reply goes on.
                AgentRunEffect::IncompleteCleanup { pending } => log::error!(
                    target: lk_agents_abi::LOG_TARGET,
                    "a reply's cleanup missed its deadline: {}",
                    pending.join(", ")
                ),
                // Handled elsewhere in the voice lifecycle.
                AgentRunEffect::DeliverToolOutput { .. }
                | AgentRunEffect::ToolOutputSettled { .. }
                | AgentRunEffect::ToolArgumentsRelease { .. }
                | AgentRunEffect::Emit(_)
                | AgentRunEffect::ArgumentsRepaired { .. }
                | AgentRunEffect::HostCheckpoint { .. }
                | AgentRunEffect::HostCheckpointCancel { .. }
                | AgentRunEffect::RenderInstructions { .. }
                | AgentRunEffect::InstructionsCancel { .. }
                | AgentRunEffect::LlmRequestStart { .. } => {}
            }
        }
        self.reply_settled_calls(speech);
        self.answer_reply_waiter(speech);
    }

    /// The run cancels a running tool: an attached call's reply hears it was asked to stop,
    /// then the host cancels the execution.
    fn cancel_tool_execution(&mut self, execution: u64) {
        let tools = &self.activity.tools;
        let Some(running) =
            tools.running.iter().find(|r| r.hosted.invocation.operation == execution).cloned()
        else {
            return;
        };
        if !running.detached()
            && let Some(call) = running.run_call
            && let Some(reply) = self.activity.tools.replies.get_mut(&running.speech)
        {
            reply.run.tool_cancellation_requested(call);
        }
        let (call_id, hosted) = (running.call.call_id, running.hosted);
        self.record_effect(VoiceEffect::CancelTool { call_id, hosted });
    }

    /// A call of the reply's step is authorized to start: the run admits it as the floor
    /// stamped it, with the person's answers as they stand. Its id in the run, or `None` when the
    /// speech has no run to take it.
    pub(crate) fn reply_call_made(
        &mut self,
        speech: SpeechId,
        call: FunctionCall,
    ) -> Option<CallId> {
        let running = self.activity.running_tool_executions(speech);
        let reply = self.activity.tools.replies.get_mut(&speech)?;
        let request = reply.request?;
        let call_id = call.call_id.clone();
        reply.acting = true;
        if let Some(agent) = &reply.agent
            && agent
                .definition()
                .tools
                .iter()
                .any(|t| t.spec.name == call.name && t.remote.is_some())
        {
            reply.plan.unsent = false;
        }
        let fx = reply.run.handle_with_running_tools(
            AgentRunEvent::CallMade { request, call },
            self.step.now,
            &running,
        );
        let id = reply.run.step_call_id(&call_id);
        if let Some(id) = id {
            reply.calls.entry(id).or_default();
        }
        self.reply_effects(speech, fx);
        id
    }

    /// The call's task reports `event` and awaits its next move (`go`).
    pub(crate) fn reply_call_asks(
        &mut self,
        speech: SpeechId,
        call: CallId,
        go: RequestId,
        event: AgentRunEvent,
    ) {
        let entry = (self.activity.tools.replies.get_mut(&speech))
            .and_then(|reply| reply.calls.get_mut(&call));
        let Some(entry) = entry else {
            return self.answer(Some(go), Answer::ToolGo(ToolGo::Gone));
        };
        entry.waiting = Some(go);
        self.reply_event(speech, event);
    }

    /// The run admitted a call's body: a cut call is committed as it ran, its grant spent, and
    /// the run, told the call as it started, is told it again with its approval marks.
    fn reply_executes(&mut self, speech: SpeechId, id: CallId, call: &FunctionCall) {
        let mut running = self.activity.tools.running.iter_mut();
        if let Some(r) = running.find(|r| r.speech == speech && r.run_call == Some(id)) {
            let created_at = r.call.created_at;
            r.call = FunctionCall { created_at, ..call.clone() };
            r.executing = true;
        }
        let call_id = call.call_id.clone();
        let identity =
            call.extra.get(lk_agents_core::approval::APPROVAL_IDENTITY_KEY).map(|identity| {
                match identity {
                    serde_json::Value::String(identity) => identity.clone(),
                    identity => lk_agents_core::approval::canonical_json(identity),
                }
            });
        let source = call
            .extra
            .get(lk_agents_core::approval::APPROVAL_SOURCE_KEY)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        self.record_trace(TraceToolStep::CallAdmitted {
            speech,
            call_id,
            item_id: call.id.clone(),
            identity,
            source,
        });
        self.reply_marked(speech, call);
    }

    fn reply_marked(&mut self, speech: SpeechId, call: &FunctionCall) {
        if !call.extra.contains_key(APPROVAL_KEY) {
            return;
        }
        if self.run_contains_speech(speech) {
            self.session.runs.record(&ChatItem::FunctionCall(call.clone()));
        }
    }

    /// Each call the run settled without its body is told so; every decided move reaches the
    /// started task awaiting it.
    fn reply_settled_calls(&mut self, speech: SpeechId) {
        let Some(reply) = self.activity.tools.replies.get_mut(&speech) else { return };
        let mut marked = Vec::new();
        let mut told = Vec::new();
        for (id, entry) in &mut reply.calls {
            if entry.next.is_none()
                && let Some((item, Some(settled))) = reply.run.step_call(*id)
            {
                marked.push(item.clone());
                let (item, outcome) = (Box::new(item.clone()), settled.outcome.clone());
                entry.next = Some(ToolGo::Settled { item, outcome });
            }
            let (true, Some(go)) = (entry.started, entry.waiting) else { continue };
            let Some(next) = entry.next.take() else { continue };
            entry.waiting = None;
            told.push((*id, go, next));
        }
        for (id, _, next) in &told {
            if last(next) {
                reply.calls.remove(id);
            }
        }
        for (_, go, next) in told {
            self.answer(Some(go), Answer::ToolGo(next));
        }
        for call in marked {
            self.reply_marked(speech, &call);
        }
    }

    /// The words of `speech`'s step are in: the run reads them as the model's response.
    pub(crate) fn reply_spoken(&mut self, speech: SpeechId, text: Option<String>) {
        if self
            .activity
            .tools
            .deferred
            .iter()
            .any(|call| call.speech == speech && call.id.is_none())
        {
            if let Some(reply) = self.activity.tools.replies.get_mut(&speech)
                && (reply.deferred_spoken.is_none() || text.is_some())
            {
                reply.deferred_spoken = Some(text);
            }
            return;
        }
        let Some(request) =
            self.activity.tools.replies.get_mut(&speech).and_then(|r| r.request.take())
        else {
            return;
        };
        if let Some(text) = text.filter(|t| !t.is_empty()) {
            let delta = ChoiceDelta {
                role: Some(Role::Assistant),
                content: Some(text),
                tool_calls: Vec::new(),
                extra: None,
            };
            let chunk = LlmChunk {
                id: String::new(),
                delta: Some(delta),
                usage: None,
                flush: false,
                node_text: false,
            };
            self.reply_event(speech, AgentRunEvent::LlmChunk { request, chunk });
        }
        self.reply_event(speech, AgentRunEvent::LlmEnded { request });
    }

    pub(crate) fn settle_input_blocked_replies(&mut self) {
        let ready: Vec<_> = self
            .activity
            .tools
            .replies
            .iter_mut()
            .filter_map(|(speech, reply)| {
                if self
                    .activity
                    .tools
                    .deferred
                    .iter()
                    .any(|call| call.speech == *speech && call.id.is_none())
                {
                    return None;
                }
                reply.deferred_spoken.take().map(|text| (*speech, text))
            })
            .collect();
        for (speech, text) in ready {
            self.reply_spoken(speech, text);
        }
    }

    pub(crate) fn remote_inputs_ready(&self, speech: SpeechId, name: &str) -> bool {
        let Some(reply) = self.activity.tools.replies.get(&speech) else { return true };
        let remote = reply.agent.as_ref().is_some_and(|agent| {
            agent.definition().tools.iter().any(|tool| {
                tool.spec.name == name
                    && (tool.remote.is_some()
                        || tool.local_agent.is_some()
                        || tool.needs_approval.is_some())
            })
        });
        !remote || matches!(reply.input_gate, super::input::ReplyInputGate::Ready)
    }

    /// The reply task reports its step's calls over and, with `answer`, waits for its next
    /// step. `true` when the step made calls the floor decides on.
    pub(crate) fn reply_step_ended(&mut self, speech: SpeechId, answer: Option<RequestId>) -> bool {
        if !self.activity.tools.replies.contains_key(&speech) {
            if answer.is_some() {
                self.answer(answer, Answer::ToolStep(StepNext::Done));
            }
            return false;
        }
        // A step that never spoke (cut before its words, or failed) is over for the run too.
        self.reply_spoken(speech, None);
        let Some(reply) = self.activity.tools.replies.get_mut(&speech) else { return false };
        reply.waiter = answer;
        let acting = reply.acting;
        self.answer_reply_waiter(speech);
        acting
    }

    /// Voice constrains the shared outcome after canonical results and host edits are handled.
    pub(crate) fn reply_tool_results_handled(
        &mut self,
        speech: SpeechId,
        continuation: AgentRunContinuation,
        reply_required: BTreeMap<String, bool>,
        previous_user_metrics: Option<MetricsReport>,
    ) {
        let Some(reply) = self.activity.tools.replies.get_mut(&speech) else { return };
        reply.previous_user_metrics = previous_user_metrics;
        if let Some(step) = reply.results.verdict() {
            let event = AgentRunEvent::ToolResultsHandled { step, continuation, reply_required };
            self.reply_event(speech, event);
        }
        self.answer_reply_waiter(speech);
    }

    /// A call's task ended without reporting back (it died): the run settles the call in
    /// whatever phase it waits, so no step waits on a call nobody reports.
    pub(crate) fn reply_call_lost(
        &mut self,
        speech: SpeechId,
        call_id: &str,
        outcome: ToolOutcome,
    ) {
        let reply = self.activity.tools.replies.get(&speech);
        let Some(call) = reply.and_then(|reply| reply.run.step_call_id(call_id)) else { return };
        self.reply_event(speech, AgentRunEvent::CallLost { call, outcome });
    }

    /// The run's next step, planned: on the session's record as published, with what the run
    /// recorded since its last step (an output's feedback) for this request only.
    fn reply_planned(
        &mut self,
        speech: SpeechId,
        request: lk_agents_core::agent_run::RequestId,
        message_id: String,
        pending: Vec<ChatItem>,
        tools: Vec<ToolSpec>,
        tools_forbidden: bool,
    ) {
        let cut = (self.activity.speech_scheduler.speech(speech))
            .is_none_or(|s| s.interrupted() || s.done());
        let record = self.session.chat_ctx.agent_chat_ctx();
        let Some(reply) = self.activity.tools.replies.get_mut(&speech) else { return };
        reply.request = Some(request);
        reply.acting = false;
        reply.calls.clear();
        if cut {
            reply.next = Some(StepNext::Interrupted);
            return;
        }
        let tool_choice = if tools_forbidden { ToolChoice::Forbidden } else { ToolChoice::Auto };
        // A realtime server holds its own replies and the outputs pushed with the commit; what
        // else the run recorded since is pushed before the server is asked.
        let unknown: Vec<ChatItem> = (pending.iter())
            .filter(|i| !record.items.iter().any(|r| r.id() == i.id()))
            .filter(|i| !matches!(i, ChatItem::Message(m) if m.role == Role::Assistant))
            .cloned()
            .collect();
        let (mut plan, realtime) = (reply.plan.clone(), reply.realtime);
        if !plan.pending_outputs.is_empty()
            && let Some(presentation) = self.session.experts.follow_up_presentation(speech)
        {
            plan.pending_outputs = presentation.output_ids();
            plan.turn_instructions = self.presentation_instructions(&presentation, realtime);
        }
        let added: Vec<ToolSpec> =
            tools.into_iter().filter(|t| plan.tools.iter().all(|o| o.name != t.name)).collect();
        plan.tools.extend(added);
        let request = self.plan_reply(&plan, Some(&tool_choice), &pending);
        let Some(reply) = self.activity.tools.replies.get_mut(&speech) else { return };
        let next = NextReply {
            planned: PlannedReply { request, tool_choice: Some(tool_choice) },
            message_id,
            previous_user_metrics: reply.previous_user_metrics.take(),
        };
        reply.next = Some(StepNext::Reply(Box::new(next)));
        if reply.realtime && self.activity.realtime_activity().is_some_and(|rt| !rt.state.ended()) {
            for item in unknown {
                let push = lk_agents_abi::llm::realtime::PushItem {
                    item: Box::new(item),
                    reply_required: false,
                };
                if let Some(session) = self.activity.realtime().map(|session| session.id) {
                    self.record_effect(VoiceEffect::Realtime {
                        session,
                        command: lk_agents_abi::RealtimeCommand::PushItem(push),
                    });
                }
            }
        }
    }

    /// The run settled: what it accepted, asked or failed with is the output of a session run
    /// ending on the speech, and the reply task's step is its last.
    fn reply_finished(&mut self, speech: SpeechId, result: Result<RunResult, RunError>) {
        if self.run_contains_speech(speech)
            && let Ok(result) = &result
        {
            self.session.runs.retain_input_requirements(&result.input_requirements);
        }
        let Some(reply) = self.activity.tools.replies.get_mut(&speech) else { return };
        let (output, interrupted) = reply.take_output(result);
        reply.next = Some(if interrupted { StepNext::Interrupted } else { StepNext::Done });
        // Every call still waiting is over with the run.
        let waiting: Vec<_> =
            reply.calls.values_mut().filter_map(|entry| entry.waiting.take()).collect();
        reply.calls.clear();
        for go in waiting {
            self.answer(Some(go), Answer::ToolGo(ToolGo::Gone));
        }
        match output {
            Some(VoiceRunOutcome::Failed(error)) => self.run_failed(speech, error),
            Some(output) => {
                self.session.runs.outputs.insert(speech, output);
            }
            None => {}
        }
    }

    /// An output candidate, validated by the reply's agent.
    fn validate_reply_output(
        &mut self,
        speech: SpeechId,
        validation: ValidationId,
        candidate: lk_agents_abi::agent::OutputCandidate,
    ) {
        let agent = self.activity.tools.replies.get(&speech).and_then(|r| r.agent.clone());
        let held = self.activity.speech_scheduler.contains(speech);
        let Some(agent) = agent.filter(|_| held) else {
            // No agent to validate it: refused as the host would refuse it.
            let verdict =
                OutputVerdict::Failed("the reply has no agent to validate its output".into());
            return self
                .reply_event(speech, AgentRunEvent::OutputValidated { validation, verdict });
        };
        let operation = self.activity.tools.mint_operation();
        let hosted = HostedTool::of(&agent, self.session.ids.session(), speech, operation, None);
        let turn = self.speech_turn(speech);
        self.record_effect(VoiceEffect::ValidateOutput {
            speech,
            validation,
            candidate,
            hosted,
            turn,
        });
    }

    /// The reply's agent answered an output candidate.
    pub(crate) fn on_output_validated(
        &mut self,
        speech: SpeechId,
        validation: ValidationId,
        verdict: OutputVerdict,
        value: Option<HostRef>,
    ) {
        if let (OutputVerdict::Accepted { .. }, Some(value), Some(reply)) =
            (&verdict, value, self.activity.tools.replies.get_mut(&speech))
        {
            reply.accepted.insert(validation, value);
        }
        self.reply_event(speech, AgentRunEvent::OutputValidated { validation, verdict });
    }

    /// A duplicate call's refusal, rendered by the reply's agent with the call's templates.
    fn render_refusal(
        &mut self,
        speech: SpeechId,
        call: CallId,
        template: lk_agents_abi::agent::ToolTemplate,
    ) {
        let reply = self.activity.tools.replies.get(&speech);
        let agent = reply.and_then(|r| r.agent.clone());
        let item = reply.and_then(|r| r.run.step_call(call)).map(|(item, _)| item.clone());
        let held = self.activity.speech_scheduler.contains(speech);
        let Some(agent) = agent.filter(|_| held) else {
            return self.reply_event(
                speech,
                AgentRunEvent::ToolHandlingTemplateRendered { call, text: Ok(None) },
            );
        };
        let operation = self.activity.tools.mint_operation();
        let session = self.session.ids.session();
        let hosted = HostedTool::of(&agent, session, speech, operation, item.as_ref());
        let rendering = Rendering::Refusal { speech, call };
        let turn = self.speech_turn(speech);
        self.record_effect(VoiceEffect::RenderToolHandlingTemplate {
            rendering,
            template,
            hosted,
            turn,
        });
    }

    /// The host rendered a template: a refusal answers its call, the deferred reply's
    /// instructions schedule it.
    pub(crate) fn on_template_rendered(
        &mut self,
        now: lk_agents_abi::Ts,
        rendering: Rendering,
        text: Result<Option<String>, lk_agents_abi::errors::HostError>,
    ) {
        match rendering {
            Rendering::Refusal { speech, call } => {
                self.reply_event(speech, AgentRunEvent::ToolHandlingTemplateRendered { call, text })
            }
            Rendering::ToolReply { render } => {
                let text = lk_agents_core::tool_calls::rendered_template(text);
                self.tool_reply_rendered(now, render, text)
            }
        }
    }
}

impl super::AgentActivity {
    /// Facts from existing live bodies, including detached bodies and concurrent replies.
    /// This reply's blocking calls already belong to AgentRun's current call table.
    fn running_tool_executions(
        &self,
        speech: SpeechId,
    ) -> Vec<lk_agents_core::tool_calls::RunningToolExecution> {
        self.tools
            .running
            .iter()
            .filter(|running| running.executing && (running.speech != speech || running.detached()))
            .filter_map(|running| {
                Some(lk_agents_core::tool_calls::RunningToolExecution {
                    execution: running.hosted.invocation.operation,
                    call: running.call.clone(),
                    identity: running.identity.clone()?,
                })
            })
            .collect()
    }
    /// The reply's agent as its run reads it: each offered function tool with its policies. A
    /// `VoiceTask`'s agent completes through its tools' validated `Completed`: its replies are
    /// conversation, with no output to accept.
    fn reply_definition(
        &self,
        toolset: &Toolset,
        retries: Retries,
        task: bool,
    ) -> Result<AgentDefinition, &'static str> {
        let frame = toolset.agent.as_ref().map(|agent| agent.definition());
        let tools = offered_tool_infos(&toolset.specs, frame.map_or(&[], |frame| &frame.tools))?;
        Ok(AgentDefinition {
            name: frame.map_or_else(|| self.agent.clone(), |d| d.name.clone()),
            // The session plans each request: the run renders no instructions.
            instructions: String::new(),
            dynamic_instructions: false,
            tools,
            output: match frame {
                Some(d) if !task => d.output.clone(),
                Some(_) | None => OutputSpec::Text { validated: false },
            },
            retries,
        })
    }

    /// The run decided the first move of a call waiting to start.
    pub(crate) fn reply_first_ready(&self, speech: SpeechId, call: CallId) -> bool {
        let reply = self.tools.replies.get(&speech);
        reply.and_then(|r| r.calls.get(&call)).is_some_and(|c| c.next.is_some())
    }

    /// The call's task starts: its first move.
    pub(crate) fn reply_call_start(&mut self, speech: SpeechId, call: CallId) -> ToolGo {
        let Some(reply) = self.tools.replies.get_mut(&speech) else { return ToolGo::Gone };
        let Some(entry) = reply.calls.get_mut(&call) else { return ToolGo::Gone };
        let first = entry.next.take().unwrap_or(ToolGo::Gone);
        entry.started = true;
        if last(&first) {
            reply.calls.remove(&call);
        }
        first
    }

    fn reply_move(&mut self, speech: SpeechId, call: CallId, go: ToolGo) {
        let Some(reply) = self.tools.replies.get_mut(&speech) else { return };
        if let Some(entry) = reply.calls.get_mut(&call) {
            entry.next = Some(go);
        }
    }

    /// Cancel the admitted call's preparation, read-back or body. Cleanup has already replaced
    /// AgentRun's acting phase, so resolve the owner from the live execution's captured link.
    fn reply_cancels(&mut self, speech: SpeechId, call: CallId) -> Option<VoiceEffect> {
        let running =
            self.tools.running.iter().find(|r| r.speech == speech && r.run_call == Some(call))?;
        Some(VoiceEffect::CancelTool {
            call_id: running.call.call_id.clone(),
            hosted: running.hosted.clone(),
        })
    }

    /// Take a ready reply-task answer; the driver publishes it after the owner borrow ends.
    fn reply_answer(&mut self, speech: SpeechId) -> Option<(RequestId, Answer)> {
        let reply = self.tools.replies.get_mut(&speech)?;
        if reply.waiter.is_none() || reply.next.is_none() {
            return None;
        }
        Some((reply.waiter.take()?, Answer::ToolStep(reply.next.take()?)))
    }

    /// Removing the reply is the terminal boundary for every task still waiting on it.
    #[must_use = "waiting reply tasks must receive their terminal answers"]
    pub(crate) fn reply_released(&mut self, speech: SpeechId) -> Vec<(RequestId, Answer)> {
        let Some(reply) = self.tools.replies.remove(&speech) else { return Vec::new() };
        let mut answers: Vec<_> = reply
            .calls
            .into_values()
            .filter_map(|call| call.waiting)
            .map(|go| (go, Answer::ToolGo(ToolGo::Gone)))
            .collect();
        if let Some(waiter) = reply.waiter {
            answers.push((waiter, Answer::ToolStep(StepNext::Done)));
        }
        answers
    }
}

impl VoiceDriver {
    fn answer_reply_waiter(&mut self, speech: SpeechId) {
        if let Some((request, answer)) = self.activity.reply_answer(speech) {
            self.answer(Some(request), answer);
        }
    }

    /// The earliest cleanup deadline any reply's `AgentRun` owns.
    pub(crate) fn reply_wake_at(&self) -> Option<lk_agents_abi::Ts> {
        self.activity.tools.replies.values().filter_map(|reply| reply.run.wake_at()).min()
    }

    pub(crate) fn wake_reply_runs(&mut self, now: lk_agents_abi::Ts) {
        let due: Vec<SpeechId> = self
            .activity
            .tools
            .replies
            .iter()
            .filter(|(_, reply)| reply.run.wake_at().is_some_and(|at| at <= now))
            .map(|(speech, _)| *speech)
            .collect();
        for speech in due {
            self.reply_event(speech, AgentRunEvent::Wake);
        }
    }
}

/// Offered schemas can differ from setup, but policy metadata must come from the installed
/// agent definition. Missing metadata is not permission to disable approvals or duplicates.
fn offered_tool_infos(
    offered: &[ToolSpec],
    known: &[FunctionToolInfo],
) -> Result<Vec<FunctionToolInfo>, &'static str> {
    offered
        .iter()
        .filter(|spec| spec.provider_tool.is_none())
        .map(|spec| {
            let info = known
                .iter()
                .find(|info| info.spec.name == spec.name)
                .ok_or("an advertised function tool has no installed policy metadata")?;
            Ok(FunctionToolInfo { spec: spec.clone(), ..info.clone() })
        })
        .collect()
}

#[cfg(test)]
#[path = "reply_run_tests.rs"]
mod tests;
