use crate::agent::{Source, Visibility};
use crate::agent_session::closing::SESSION_CLOSING;
use crate::agent_session::effects::{Timer, VoiceEffect};
use crate::agent_session::machine::activity::experts::JSON_IS_DATA;
use crate::agent_session::machine::activity::realtime::{RealtimeReplyRole, Request};
use crate::agent_session::machine::activity::scheduling::{
    SpeechId, SpeechKind, VoiceRunParticipation,
};
use crate::agent_session::machine::activity::speech::SpeechSpec;
use crate::agent_session::{Answer, RequestId, VoiceCommandOrigin};
use crate::agent_session::{FillerSource, FillerStart, HookCall, HookId, ToolUpdate, VoiceDriver};
use crate::events::{DiagnosticEvent, SessionEvent, ToolEndStatus, ToolLifecycle, ToolReplyStatus};
use crate::experts::Floor;
use crate::filler_scheduler::{FillerAction, FillerId, FillerScheduler};
use crate::generation::ReplySource;
use crate::tool_executor::{
    Batch, CallId, Deferred, Delivery, FillerRun, HostedTool, MadeCall, Pending, Rendering,
    Running, ToolExecution, ToolGo, ToolOutcome, ToolReply, answer, default_reply_instructions,
    pair_for, tool_ended,
};
use crate::trace::{FillerEnd, GenerationStep, ToolStep as TraceToolStep};
use lk_agents_abi::agent::{ArgumentIdentity, ReadBackAnswer, ToolTemplate};
use lk_agents_abi::resources::ResourceId;
use lk_agents_abi::voice::session::VoiceTaskEnded;
use lk_agents_abi::{ChatItem, FunctionCall, Ts};
use lk_agents_core::agent_run::AgentRunEvent;
use lk_agents_core::tool_calls::{Admission, admit};
use serde_json::json;
use std::collections::BTreeSet;

const FILLER_STOPPED: &str =
    "filler stopped on an error, no further filler will play for this tool call";

/// Some providers strip tool history when the model cannot call tools. Mark the calls
/// this reply needs on the request copy only, so those providers can send the outputs as text.
pub(super) fn mark_reply_outputs(ctx: &mut lk_agents_abi::ChatContext, calls: &BTreeSet<String>) {
    for item in &mut ctx.items {
        if let ChatItem::FunctionCall(call) = item
            && calls.contains(&call.id)
        {
            call.extra.insert("lk.reply_output_id".into(), call.output_id().into());
        }
    }
}

impl VoiceDriver {
    /// The model made a call. One `tool_choice="none"` forbade is recorded as made and never runs.
    /// Any other waits for its step's authorization, then joins its reply's run and starts with
    /// the first move the run decides; hosted by the reply's agent unless it names a tool the
    /// request did not offer.
    pub(crate) fn on_tool_made(
        &mut self,
        now: Ts,
        (speech, step): (SpeechId, u32),
        made: MadeCall,
        go: RequestId,
    ) {
        let MadeCall { mut call, spec, forbidden, agent } = made;
        let admission = admit(&mut call, spec.as_slice(), forbidden);
        let advertised = admission.offered();
        let input_scope = self
            .activity
            .tools
            .replies
            .get(&speech)
            .map(|reply| reply.input_scope.clone())
            .unwrap_or_else(|| super::input::ReplyInputScope::Snapshot(Default::default()));
        if matches!(admission, Admission::Forbidden { .. })
            || self.activity.speech_scheduler.speech(speech).is_none()
        {
            self.trace_tool_proposal(speech, step, &call);
        }
        let Some(state) = self.activity.speech_scheduler.speech_mut(speech) else {
            return self.answer(Some(go), Answer::ToolGo(ToolGo::Gone));
        };
        if let Admission::Forbidden { .. } = admission {
            if advertised {
                state.item_added(&ChatItem::FunctionCall(call.clone()));
            }
            if state.scheduled() {
                self.on_tool_started(now, (speech, step), call.clone(), None, None);
            }
            self.activity.tools.dropped.entry((speech, step)).or_default().push(call.name.clone());
            return self.answer(Some(go), Answer::ToolGo(ToolGo::Gone));
        }
        let agent = agent.filter(|_| admission == Admission::Offered);
        let call = Deferred { speech, step, input_scope, id: None, call, advertised, agent, go };
        self.activity.tools.deferred.push(call);
        self.settle_deferred_calls();
    }

    /// Starts each waiting call whose step is authorized, in the model's order, once its run
    /// decided its first move, and drops unrun those whose speech was interrupted or done before
    /// the authorization. `true` when one was.
    pub(crate) fn settle_deferred_calls(&mut self) -> bool {
        let mut settled = false;
        let mut waiting = Vec::new();
        let now = self.step.now;
        for d in std::mem::take(&mut self.activity.tools.deferred) {
            // Behind an earlier call of the same speech still waiting: started in order.
            if waiting.iter().any(|w: &Deferred| w.speech == d.speech) {
                waiting.push(d);
                continue;
            }
            match self.try_start_deferred(now, d) {
                Some(d) => waiting.push(d),
                None => settled = true,
            }
        }
        self.activity.tools.deferred = waiting;
        self.settle_input_blocked_replies();
        settled
    }

    /// One waiting call, started or dropped unrun; returned when it keeps waiting.
    ///
    /// A discarded preemptive generation, or a speech interrupted while queued, drops the call
    /// unrun. A start already authorized runs, interrupted or not, unless it still waits on the
    /// admission of the person's words: a realtime model proposes its call before that routing
    /// ends, and an interrupted reply drops it as a pipeline reply drops its unplanned step.
    fn try_start_deferred(&mut self, now: Ts, d: Deferred) -> Option<Deferred> {
        let state = self.activity.speech_scheduler.speech(d.speech);
        match state.map(|s| (s.step_authorized(d.step), s.interrupted() || s.done())) {
            Some((true, ended)) if !ended || self.remote_inputs_ready(d.speech, &d.call.name) => {
                return self.start_authorized(now, d);
            }
            Some((false, false)) => return Some(d),
            Some(_) | None => {
                self.trace_tool_proposal(d.speech, d.step, &d.call);
                self.answer(Some(d.go), Answer::ToolGo(ToolGo::Gone));
            }
        }
        None
    }

    /// An authorized call starts once its run decided its first move.
    fn start_authorized(&mut self, now: Ts, mut d: Deferred) -> Option<Deferred> {
        if !self.remote_inputs_ready(d.speech, &d.call.name) {
            return Some(d);
        }
        // Stamped with its start: history is ordered by `created_at`, and it was made before the
        // step was authorized.
        if d.id.is_none() {
            // A realtime proposal can precede its own transcript and classifier receipt.
            // Once bound, its immutable human version never follows a later user turn.
            if matches!(d.input_scope, super::input::ReplyInputScope::AwaitingTranscript)
                && let Some(reply) = self.activity.tools.replies.get(&d.speech)
                && matches!(reply.input_scope, super::input::ReplyInputScope::Human(_))
            {
                d.input_scope = reply.input_scope.clone();
            }
            let approval_answers = self.reply_input_answers(d.speech, &d.input_scope);
            let changed = self
                .activity
                .tools
                .replies
                .get(&d.speech)
                .is_some_and(|reply| reply.run.input_answers() != &approval_answers);
            if changed {
                self.reply_event(d.speech, AgentRunEvent::Answered { approval_answers });
            }
            self.trace_tool_proposal(d.speech, d.step, &d.call);
            d.call.created_at = self.step.wall();
            d.id = self.reply_call_made(d.speech, d.call.clone());
        }
        match d.id {
            Some(id) if !self.activity.reply_first_ready(d.speech, id) => return Some(d),
            Some(id) => self.start_call(now, d, id),
            None => self.answer(Some(d.go), Answer::ToolGo(ToolGo::Gone)),
        }
        None
    }

    fn trace_tool_proposal(&mut self, speech: SpeechId, step: u32, call: &FunctionCall) {
        let input_answers = self
            .activity
            .tools
            .replies
            .get(&speech)
            .map(|reply| reply.run.input_answers().clone())
            .unwrap_or_default();
        self.record_trace(TraceToolStep::Calls {
            speech,
            step,
            item_id: call.id.clone(),
            names: vec![call.name.clone()],
            input_answers,
        });
    }

    /// The call is told to the speech and started with its first move.
    fn start_call(&mut self, now: Ts, d: Deferred, id: CallId) {
        let Deferred { speech, step, call, advertised, agent, go, .. } = d;
        if advertised && let Some(state) = self.activity.speech_scheduler.speech_mut(speech) {
            state.item_added(&ChatItem::FunctionCall(call.clone()));
        }
        let first = Box::new(self.activity.reply_call_start(speech, id));
        let host =
            self.on_tool_started(now, (speech, step), call.clone(), agent.as_ref(), Some(id));
        let start =
            ToolGo::Start { call: id, item: Box::new(call), host: host.map(Box::new), first };
        self.answer(Some(go), Answer::ToolGo(start));
    }

    /// A started call is the run's; a hosted one enters the running set and is announced, and the
    /// away window is held off. The invocation its callbacks run in, when hosted.
    pub(crate) fn on_tool_started(
        &mut self,
        now: Ts,
        (speech, step): (SpeechId, u32),
        call: FunctionCall,
        agent: Option<&std::sync::Arc<dyn crate::tool_executor::AgentFrame>>,
        run_call: Option<CallId>,
    ) -> Option<HostedTool> {
        let held = self.activity.speech_scheduler.contains(speech);
        let hosted = agent.filter(|_| held).map(|agent| {
            let operation = self.activity.tools.mint_operation();
            HostedTool::of(agent, self.session.ids.session(), speech, operation, Some(&call))
        });
        self.record_trace(TraceToolStep::CallStarted {
            speech,
            call_id: call.call_id.clone(),
            name: call.name.clone(),
            hosted: hosted.is_some(),
        });
        if let Some(turn) = self.agent_turn(speech) {
            turn.function_call(&call);
        }
        // The call is the run's once it starts, whichever run is open when it is committed: one
        // answered without running (an unknown tool) too, as its output is.
        if self.run_contains_speech(speech) {
            self.session.runs.record(&lk_agents_abi::ChatItem::FunctionCall(call.clone()));
        }
        let running = hosted.clone()?;
        let closing = self.session.closing_past_edge();
        {
            let updates = self.session.states.on_tool_call_started(now, closing);
            self.apply_user_state_updates(updates);
        };
        let output_id = call.output_id();
        let call_id = call.call_id.as_str();
        if let Some(turn) = self.agent_turn(speech) {
            turn.tool_started(call_id);
        }
        self.publish_event(SessionEvent::ToolExecutionUpdated(ToolLifecycle::Started {
            call: call.clone(),
        }));
        self.activity.tools.running.push(Running {
            call,
            run_call,
            output_id,
            identity: None,
            executing: false,
            speech,
            step,
            updates: 0,
            early: Vec::new(),
            hosted: running,
        });
        if self.clear_deadline_if_set(Timer::InterruptionTimeout(speech)) {
            self.record_trace(crate::trace::SpeechStep::WatchdogCleared { speech });
        }
        hosted
    }

    /// The host prepared a call's arguments, or refused them: the reply's run admits the call
    /// (approval on the validated identity, the tool's duplicate policy) or records the refusal.
    pub(crate) fn on_tool_prepared(
        &mut self,
        speech: SpeechId,
        call: CallId,
        identity: Result<ArgumentIdentity, lk_agents_core::tool_calls::PrepareFailure>,
        go: RequestId,
    ) {
        if let Ok(identity) = &identity
            && let Some(running) = self
                .activity
                .tools
                .running
                .iter_mut()
                .find(|running| running.speech == speech && running.run_call == Some(call))
        {
            running.identity = Some(identity.clone());
        }
        let event = match identity {
            // The call's task holds the prepared arguments: the resource is the call's.
            Ok(identity) => {
                AgentRunEvent::ToolPrepared { call, prepared: ResourceId(call.0), identity }
            }
            Err(failure) => AgentRunEvent::ToolPrepareFailed { call, failure },
        };
        self.reply_call_asks(speech, call, go, event);
    }

    /// A call's read-back answered: the reply's run settles the call on it.
    pub(crate) fn on_read_back(
        &mut self,
        speech: SpeechId,
        call: CallId,
        result: Result<ReadBackAnswer, lk_agents_abi::errors::HostError>,
        go: RequestId,
    ) {
        let event = AgentRunEvent::ReadBackRendered { call, result };
        self.reply_call_asks(speech, call, go, event);
    }

    /// A blocking call leaves the running set; a detached one stays until its `ToolUpdate::Final`.
    pub(crate) fn on_tool_ended(
        &mut self,
        now: Ts,
        (speech, call): (SpeechId, Option<CallId>),
        call_id: String,
        end: Option<ToolEndStatus>,
        message: Option<String>,
        outcome: ToolOutcome,
    ) {
        // The reply's run sees the body's answer as it arrives: a later duplicate is admitted
        // against what still runs. A call answered for a task that never did (aborted, or
        // stopped by the close) is not the run's to settle.
        match call {
            Some(call) => self
                .reply_event(speech, AgentRunEvent::ToolSettled { call, report: outcome.into() }),
            None => self.reply_call_lost(speech, &call_id, outcome),
        }
        self.record_trace(TraceToolStep::CallEnded { speech, call_id: call_id.clone(), end });
        // Ending the wrong call leaves one the close would answer twice.
        let Some(item_id) = self.activity.tools.end(speech, call, end.is_none()) else {
            return;
        };
        let status = match end {
            Some(status) => status,
            None => {
                self.open_expert(speech, call, &call_id);
                self.fillers_reset_dwell(now, &call_id);
                self.publish_event(SessionEvent::ToolExecutionUpdated(ToolLifecycle::Updated {
                    id: item_id,
                    call_id: call_id.clone(),
                    message: message.unwrap_or_default(),
                }));
                let early = self
                    .activity
                    .tools
                    .running
                    .iter_mut()
                    .find(|running| {
                        running.speech == speech
                            && running.run_call == call
                            && running.call.call_id == call_id
                    })
                    .map(|running| {
                        (
                            running.hosted.invocation.invocation_id.clone(),
                            running.hosted.invocation.operation,
                            std::mem::take(&mut running.early),
                        )
                    });
                if let Some((invocation_id, operation, early)) = early {
                    for update in early {
                        self.on_tool_update(
                            now,
                            invocation_id.clone(),
                            operation,
                            call_id.clone(),
                            update,
                        );
                    }
                }
                return;
            }
        };
        self.publish_tool_end(now, item_id, call_id, message, status);
        let interrupted = self.activity.outliving_tools.contains(&speech)
            || self
                .activity
                .speech_scheduler
                .speech(speech)
                .is_some_and(|state| state.interrupted());
        if interrupted {
            self.arm_generation_cleanup(now, speech);
        }
    }

    /// The shared final lifecycle projection, after the exact live owner has been removed.
    /// Force-stopping a reply uses it without pretending that its host body reported back.
    pub(super) fn publish_tool_end(
        &mut self,
        now: Ts,
        id: String,
        call_id: String,
        message: Option<String>,
        status: ToolEndStatus,
    ) {
        // The last tool to land under two listening participants restarts the away window.
        let closing = self.session.closing_past_edge();
        {
            let updates = self.session.states.on_tool_call_ended(now, closing);
            self.apply_user_state_updates(updates);
        };
        self.agent_turn_tool_ended(&call_id);
        self.publish_event(SessionEvent::ToolExecutionUpdated(ToolLifecycle::Ended {
            id,
            call_id,
            message,
            status,
        }));
    }

    /// Settle blocking calls whose reply task was forcefully stopped (closing or the watchdog),
    /// each end before its pair, in start order. Their bodies are cancelled too: one may have
    /// detached at the host before the driver heard its answer, and would outlive its told end.
    pub(crate) fn end_live_tools(&mut self, now: Ts, speech: SpeechId) {
        let live: Vec<Running> = self.activity.tools.live(speech).cloned().collect();
        if live.is_empty() {
            return;
        }
        let wall = self.step.wall();
        let mut pairs = Vec::with_capacity(live.len());
        for r in live {
            let (call_id, hosted) = (r.call.call_id.clone(), r.hosted.clone());
            self.record_effect(VoiceEffect::CancelTool { call_id, hosted });
            let (outcome, status) = if self.session.closing.is_some() {
                (ToolOutcome::ToolError(SESSION_CLOSING.to_owned()), ToolEndStatus::Error)
            } else {
                (ToolOutcome::Cancelled, ToolEndStatus::Cancelled)
            };
            let execution = answer(&r.call, outcome.clone().into(), wall);
            self.record_trace(TraceToolStep::CallEnded {
                speech,
                call_id: r.call.call_id.clone(),
                end: execution.end,
            });
            if self
                .activity
                .tools
                .take_update_owner(
                    &r.hosted.invocation.invocation_id,
                    r.hosted.invocation.operation,
                    &r.call.call_id,
                )
                .is_some()
            {
                self.publish_tool_end(
                    now,
                    r.call.id.clone(),
                    r.call.call_id.clone(),
                    (!execution.output.output.is_empty()).then(|| execution.output.output.clone()),
                    status,
                );
            }
            pairs.push((r.step, execution.call, execution.output));
        }
        for (step, call, output) in pairs {
            self.commit_item(
                ChatItem::FunctionCall(call),
                Source::ToolCall { speech, step },
                Visibility::Both,
            );
            self.commit_item(
                ChatItem::FunctionCallOutput(output),
                Source::ToolOutput { speech, step },
                Visibility::Both,
            );
        }
    }

    /// Every body still running at the host is cancelled and its end told as its own cancellation
    /// would tell it.
    pub(crate) fn cancel_running_tools(&mut self, now: Ts) {
        let running = std::mem::take(&mut self.activity.tools.running);
        if running.is_empty() {
            return;
        }
        for r in running {
            self.close_body_inputs(&r.output_id);
            let call_id = r.call.call_id.clone();
            let id = if r.detached() { format!("{}_final", r.call.id) } else { r.call.id.clone() };
            self.record_effect(VoiceEffect::CancelTool {
                call_id: call_id.clone(),
                hosted: r.hosted,
            });
            let closing = self.session.closing_past_edge();
            {
                let updates = self.session.states.on_tool_call_ended(now, closing);
                self.apply_user_state_updates(updates);
            };
            self.publish_event(tool_ended(id, call_id, None, ToolEndStatus::Cancelled));
        }
    }

    pub(crate) fn on_tool_update(
        &mut self,
        now: Ts,
        invocation_id: String,
        operation: u64,
        call_id: String,
        update: ToolUpdate,
    ) {
        // Runtime delivery may be queued while this call settles and its ID is reused.
        // Resolve the authoritative owner once; no call-ID-only fallback is allowed.
        let Some(running) = self.activity.tools.update_owner(&invocation_id, operation, &call_id)
        else {
            self.record_trace(TraceToolStep::UpdateRefused { call_id });
            if let ToolUpdate::Exact { call, .. } = update {
                self.fail_waiter(
                    call,
                    SpeechKind::Say,
                    "the exact output's originating tool is no longer live",
                );
            }
            return;
        };
        if !running.detached() {
            running.early.push(update);
            return;
        }
        if self.on_expert_update(now, &invocation_id, operation, &call_id, &update) {
            return;
        }
        let wall = self.step.wall();
        // Restart a pending filler dwell so it can't race the update.
        self.fillers_reset_dwell(now, &call_id);
        match update {
            ToolUpdate::Progress { message, raw, reply_required } => {
                let r = self
                    .activity
                    .tools
                    .update_owner(&invocation_id, operation, &call_id)
                    .expect("exact owner checked above");
                let id = format!("{}_update_{}", r.call.id, r.updates);
                r.updates += 1;
                let running = r.clone();
                let progress = ToolOutcome::Value {
                    text: message,
                    reply_required,
                    verbatim: false,
                    more: None,
                };
                let mut pair = pair_for(&running, &id, progress.into(), wall, || {
                    self.session.ids.mint("item")
                });
                pair.end = None;
                self.record_trace(TraceToolStep::Updated {
                    call_id: call_id.clone(),
                    id: id.clone(),
                    is_final: false,
                });
                self.publish_event(SessionEvent::ToolExecutionUpdated(ToolLifecycle::Updated {
                    id: id.clone(),
                    call_id,
                    message: raw,
                }));
                self.commit_pair(&running, id, pair);
            }
            ToolUpdate::Exact { text, call } => {
                self.say_exact(now, text, call);
            }
            ToolUpdate::Final { report } => {
                let running = self
                    .activity
                    .tools
                    .take_update_owner(&invocation_id, operation, &call_id)
                    .expect("exact owner checked above");
                let id = format!("{}_final", running.call.id);
                // The end is journalled before the away window moves.
                self.record_trace(TraceToolStep::Updated {
                    call_id: call_id.clone(),
                    id: id.clone(),
                    is_final: true,
                });
                let closing = self.session.closing_past_edge();
                {
                    let updates = self.session.states.on_tool_call_ended(now, closing);
                    self.apply_user_state_updates(updates);
                };
                // A silent return (`None` or `StopResponse`) voices nothing.
                let silent = match report.outcome {
                    ToolOutcome::Cancelled => Some(ToolEndStatus::Cancelled),
                    ToolOutcome::Nothing | ToolOutcome::StopResponse => Some(ToolEndStatus::Done),
                    _ => None,
                };
                if let Some(status) = silent {
                    self.withdraw_tool_progress(&running.output_id, false);
                    self.publish_event(tool_ended(id, call_id, None, status));
                    return self.try_deliver_tool_reply();
                }
                let pair = pair_for(&running, &id, report, wall, || self.session.ids.mint("item"));
                self.withdraw_tool_progress(&running.output_id, pair.output.reply_required);
                let status = match pair.end {
                    Some(ToolEndStatus::Error) => ToolEndStatus::Error,
                    Some(ToolEndStatus::Done | ToolEndStatus::Cancelled) | None => {
                        ToolEndStatus::Done
                    }
                };
                self.publish_event(tool_ended(
                    id.clone(),
                    call_id,
                    Some(pair.output.output.clone()),
                    status,
                ));
                // Past the close's hard edge the result is told, never recorded or spoken.
                if closing {
                    return;
                }
                self.commit_pair(&running, id, pair);
            }
        }
        self.try_deliver_tool_reply();
    }

    /// A finished call has no progress left to announce, even when its result is silent.
    fn withdraw_tool_progress(&mut self, output_id: &str, reply_required: bool) {
        let tools = &mut self.activity.tools;
        let stale = |p: &Pending| p.progress && p.output_id == output_id;
        // The template already names the old calls. Invalidate its render and put the
        // other updates back ahead of any that arrived while it was rendering.
        let affected = |reply: &mut ToolReply| match reply {
            ToolReply::Rendering { batch, .. } => batch.0.iter().any(stale),
            ToolReply::Speaking { .. } => false,
        };
        if let Some(ToolReply::Rendering { batch, .. }) = tools.reply.take_if(affected) {
            tools.pending.splice(0..0, batch.0);
        }
        tools.pending.retain_mut(|pending| {
            if !stale(pending) {
                return true;
            }
            // A final reply covers these update IDs in the host's lifecycle events.
            // Only the final result should be named in the model's instructions.
            pending.items.clear();
            reply_required
        });
    }

    /// Commit the pair to the record at once, so an earlier reply still sees it, deliver what it
    /// owes the person, and batch it for the deferred reply when it asks for one.
    pub(super) fn commit_pair(&mut self, running: &Running, id: String, pair: ToolExecution) {
        let ToolExecution { call, output, delivery, end, .. } = pair;
        let reply_required = output.reply_required;
        // progress is no result, and no reply tells a result said as written
        if end.is_some() && !matches!(delivery, Some(Delivery::Say(_))) {
            self.must_hear(&output);
        }
        let source = Source::ToolUpdate { speech: running.speech, step: running.step };
        let items = vec![ChatItem::FunctionCall(call), ChatItem::FunctionCallOutput(output)];
        for item in &items {
            self.commit_item(item.clone(), source.clone(), Visibility::Both);
        }
        if let Some(delivery) = delivery {
            self.deliver_outcome(self.step.now, running.speech, delivery);
        }
        if reply_required {
            let mut hosted = running.hosted.clone();
            hosted.invocation.operation = self.activity.tools.mint_operation();
            let output_id = running.output_id.clone();
            let tail = items.last().map(|item| item.id().to_owned());
            let progress = end.is_none();
            let pending = Pending { output_id, items, tail, update_id: id, progress, hosted };
            self.activity.tools.pending.push(pending);
        }
    }

    /// What a call's outcome owes the person: a verbatim result said as written, or an
    /// `InputRequired` asked, its call answered by the person's next message.
    pub(crate) fn deliver_outcome(&mut self, now: Ts, speech: SpeechId, delivery: Delivery) {
        // What the call's speech says or asks is part of a run only when the call's speech is.
        let voice_run = if self.run_contains_speech(speech) {
            VoiceRunParticipation::Joins
        } else {
            VoiceRunParticipation::Outside
        };
        match delivery {
            Delivery::Say(text) => {
                self.say_tool_text(now, text, voice_run);
            }
            Delivery::Complete(value) => self.end_voice_task(now, speech, Ok(value)),
            Delivery::Fail(reason) => {
                self.end_voice_task(now, speech, Err(VoiceTaskEnded::Failed(reason)))
            }
            Delivery::Ask { question: ask, call_id } => {
                self.retain_local_question(speech, &call_id, &ask.question);
                let output = crate::events::RunOutcome::InputRequired(ask.clone());
                self.session.runs.outputs.insert(speech, output.clone());
                let asking = if ask.verbatim {
                    self.say_tool_text(now, ask.question.clone(), voice_run)
                } else {
                    let instructions = format!(
                        "{}{}",
                        lk_agents_abi::llm::tool_executor::ASK_IN_OWN_WORDS,
                        ask.question
                    );
                    self.reply_with_instructions(now, instructions, None, voice_run, true)
                };
                if let Some(asking) = asking {
                    self.presenting_local_input(asking, call_id);
                    self.session.runs.outputs.insert(asking, output);
                }
            }
        }
    }

    /// `say(text)` from inside the driver: the realtime model's when it says and there is no
    /// TTS, else a pipeline say. `None` when nothing was scheduled (no voice to speak it).
    pub(crate) fn say_text(
        &mut self,
        now: Ts,
        text: String,
        voice_run: VoiceRunParticipation,
    ) -> Option<SpeechId> {
        let realtime = self.realtime_says();
        if self.session.tts.is_none() && self.session.outputs.plays_audio() && !realtime {
            self.record_trace(crate::trace::SpeechStep::SayRefused {
                why: crate::trace::SayRefusal::NoVoice,
            });
            return None;
        }
        if realtime {
            let request = Request::Say { text, add_to_chat_ctx: true };
            return self.realtime_request(now, request, None, None, voice_run);
        }
        let interruptible = self.session.config.effective.turn.interruption.enabled();
        let spec = SpeechSpec {
            voice_run,
            ..SpeechSpec::new(SpeechKind::Say, ReplySource::Text(text), interruptible)
        };
        Some(self.start_speech(now, spec))
    }

    /// `generate_reply(instructions=, tool_choice="none")` from inside the driver, on `chat_ctx`
    /// when given; a realtime model answers on its own socket.
    pub(crate) fn reply_with_instructions(
        &mut self,
        now: Ts,
        text: String,
        chat_ctx: Option<lk_agents_abi::ChatContext>,
        voice_run: VoiceRunParticipation,
        presents: bool,
    ) -> Option<SpeechId> {
        if self.activity.realtime().is_some() {
            let tool_choice = Some(lk_agents_abi::ToolChoice::Forbidden);
            let role = match voice_run {
                VoiceRunParticipation::Joins => RealtimeReplyRole::VoiceRun,
                VoiceRunParticipation::Outside => RealtimeReplyRole::Internal,
            };
            return self.realtime_reply(now, None, Some(text), None, tool_choice, None, role);
        }
        let speech = self.start_speech(
            now,
            SpeechSpec {
                voice_run,
                turn_instructions: Some(text),
                tool_choice: Some(lk_agents_abi::ToolChoice::Forbidden),
                chat_ctx,
                presents,
                ..SpeechSpec::new(
                    SpeechKind::GenerateReply,
                    ReplySource::Llm,
                    self.session.config.effective.turn.interruption.enabled(),
                )
            },
        );
        Some(speech)
    }

    /// A pending update can be told: a delegation's by an agent that has its tool.
    fn offers(&self, pending: &Pending) -> bool {
        let tools = self.activity.expert_tools();
        let floor = Floor { tools: &tools, free: true, task: self.activity.voice_tasks.running() };
        self.session.experts.offers(&pending.output_id, floor)
    }

    /// A deferred reply may start. A turn still in its tools goes first: until its request has a
    /// result, a model told to report another one says that the request is done too.
    fn may_reply_to_tools(&self) -> bool {
        !self.session.closing_past_edge()
            && !self.session.idle.held()
            && self.is_idle()
            && self.speeches_in_tools().next().is_none()
    }

    /// One reply for every pending update, at the first idle instant with no current speech. Runs
    /// before idle waiters are answered, so a `foreground()` waits behind it.
    pub(crate) fn try_deliver_tool_reply(&mut self) {
        let tools = &self.activity.tools;
        if tools.pending.is_empty() || tools.reply.is_some() {
            return;
        }
        if !self.may_reply_to_tools() {
            return;
        }
        let (ready, waiting) = std::mem::take(&mut self.activity.tools.pending)
            .into_iter()
            .partition(|pending| self.offers(pending));
        self.activity.tools.pending = waiting;
        let batch = Batch(ready);
        // An update still at the tail means the agent hasn't spoken since.
        let last_pending = batch.0.last().and_then(|pending| pending.tail.clone());
        let last_record = self.session.chat_ctx.last_agent_item_id().map(str::to_owned);
        let at_tail = last_pending.is_some() && last_pending == last_record;
        // The instructions are the templates of the latest update's call.
        let Some(mut hosted) = batch.0.last().map(|p| p.hosted.clone()) else {
            return;
        };
        let render = self.activity.tools.mint_operation();
        hosted.invocation.operation = render;
        let call_ids = batch.call_ids();
        let template = if at_tail {
            ToolTemplate::ReplyAtTail { call_ids }
        } else {
            ToolTemplate::ReplyMaybeCovered { call_ids }
        };
        self.activity.tools.reply = Some(ToolReply::Rendering { render, batch, at_tail });
        let rendering = Rendering::ToolReply { render };
        let turn = self.speech_turn(hosted.speech);
        self.record_effect(VoiceEffect::RenderToolHandlingTemplate {
            rendering,
            template,
            hosted,
            turn,
        });
    }

    /// The deferred reply's instructions are rendered: it is scheduled, unless the floor stopped
    /// being free meanwhile, when its updates wait for the next idle instant.
    pub(crate) fn tool_reply_rendered(&mut self, now: Ts, render: u64, text: Option<String>) {
        let rendering =
            |r: &mut ToolReply| matches!(r, ToolReply::Rendering { render: n, .. } if *n == render);
        let Some(ToolReply::Rendering { batch, at_tail, .. }) =
            self.activity.tools.reply.take_if(rendering)
        else {
            return;
        };
        if !self.may_reply_to_tools() || !batch.0.iter().all(|pending| self.offers(pending)) {
            self.activity.tools.pending.splice(0..0, batch.0);
            return;
        }
        let text = text.unwrap_or_else(|| default_reply_instructions(&batch.call_ids(), at_tail));
        self.schedule_tool_reply(now, batch, at_tail, text);
    }

    fn schedule_tool_reply(&mut self, now: Ts, mut batch: Batch, at_tail: bool, mut text: String) {
        let update_ids = batch.update_ids();
        let presents = batch.0.iter().all(|pending| pending.progress);
        let record = &self.session.chat_ctx;
        // The application can have edited an item since it arrived.
        for item in batch.0.iter_mut().flat_map(|pending| &mut pending.items) {
            if let Some(entry) = record.entry(item.id()) {
                *item = entry.item.clone();
            }
        }
        let held = |item: &ChatItem| {
            record
                .entry(item.id())
                .is_some_and(|e| e.agent == record.agent() && e.visibility.model())
        };
        // A realtime server may not hold a result, or may keep the output its call first had. Any
        // model can miss a result that has newer items after it, and answer from those instead.
        // Progress is not repeated, since it can be out of date.
        let realtime = self.activity.realtime().is_some();
        let told: Vec<&str> =
            batch.0.iter().flat_map(|pending| &pending.items).map(ChatItem::id).collect();
        let overtaken = |pending: &Pending| {
            !pending.progress
                && pending.items.iter().all(held)
                && record.agent_items_after(pending.tail.as_deref()).any(|id| !told.contains(&id))
        };
        let mut results = Vec::new();
        let mut deferred = BTreeSet::new();
        for pending in &batch.0 {
            let [ChatItem::FunctionCall(call), ChatItem::FunctionCallOutput(o)] =
                pending.items.as_slice()
            else {
                continue;
            };
            if !realtime && !overtaken(pending) {
                // Providers that strip tool history need the updates absent from the instructions.
                deferred.insert(call.id.clone());
                continue;
            }
            let mut result = json!({
                "tool": o.name, "call_id": o.call_id, "is_error": o.is_error, "output": o.output,
            });
            if realtime {
                result["arguments"] = call.arguments.as_str().into();
            }
            results.push(result);
        }
        if !results.is_empty() {
            text = format!("{text}\n{JSON_IS_DATA}{}", json!(results));
        }
        // What the active agent's context lacks, as after a hand-off, is added for this request.
        let items = batch.0.into_iter().flat_map(|pending| pending.items);
        let missing: Vec<ChatItem> = items.filter(|item| !held(item)).collect();
        let chat_ctx = (!missing.is_empty() || !deferred.is_empty()).then(|| {
            let mut ctx = record.agent_chat_ctx();
            ctx.items.extend(missing);
            mark_reply_outputs(&mut ctx, &deferred);
            ctx
        });
        // The summary must not start another round of tool calls.
        let instructions = text.clone();
        let outside = VoiceRunParticipation::Outside;
        let Some(speech) = self.reply_with_instructions(now, text, chat_ctx, outside, presents)
        else {
            return;
        };
        self.tool_reply_scheduled(speech, update_ids, at_tail, instructions);
    }

    /// A speech ended: if it was the deferred reply, its fate is reported and the next batch may go.
    pub(crate) fn tool_reply_done(&mut self, speech: SpeechId) {
        let speaking =
            |r: &mut ToolReply| matches!(r, ToolReply::Speaking { speech: s, .. } if *s == speech);
        let Some(ToolReply::Speaking { update_ids, .. }) =
            self.activity.tools.reply.take_if(speaking)
        else {
            return;
        };
        let status = match self.activity.speech_scheduler.speech(speech) {
            Some(s) if s.interrupted() => ToolReplyStatus::Interrupted,
            // The instruction permits an empty response when the agent already covered the result.
            Some(s) if s.item_ids().is_empty() => ToolReplyStatus::Skipped,
            Some(_) | None => ToolReplyStatus::Completed,
        };
        self.record_trace(TraceToolStep::ReplyDone { speech, status });
        self.publish_event(SessionEvent::ToolExecutionUpdated(ToolLifecycle::Reply {
            update_ids,
            status,
            speech,
        }));
        self.try_deliver_tool_reply();
    }

    /// The filler scope opened. The dwell begins at the first idle instant.
    pub(crate) fn on_filler_start(&mut self, now: Ts, start: FillerStart) {
        let FillerStart { id, call_id, speech, delay, interval, max_steps, source } = start;
        let fresh = !self.activity.tools.fillers.contains_key(&id)
            && self.activity.speech_scheduler.contains(speech);
        let sched = fresh.then(|| {
            FillerScheduler::new(delay.as_secs_f64(), interval.map(|d| d.as_secs_f64()), max_steps)
        });
        let Some(Ok(sched)) = sched else {
            self.record_trace(GenerationStep::FillerStopped {
                filler: id,
                cause: FillerEnd::Refused,
            });
            return;
        };
        self.record_trace(GenerationStep::FillerStarted { filler: id, speech });
        let run =
            FillerRun { sched, call_id, speech, source, asking: None, armed: None, fired_at: None };
        self.activity.tools.fillers.insert(id, run);
        self.pump_fillers(now);
    }

    pub(crate) fn end_filler(&mut self, id: FillerId, cause: FillerEnd) {
        let Some(run) = self.activity.tools.fillers.remove(&id) else {
            return;
        };
        if run.armed.is_some() {
            self.clear_deadline(Timer::Filler(id));
        }
        if let Some(hook) = run.asking {
            self.abandon_hook(hook);
        }
        self.record_trace(GenerationStep::FillerStopped { filler: id, cause });
    }

    /// A speech ended or was interrupted: its tools' fillers go with it.
    pub(crate) fn fillers_speech_ended(&mut self, speech: SpeechId) {
        for id in self.activity.tools.fillers_of(|r| r.speech == speech) {
            self.end_filler(id, FillerEnd::SpeechEnded);
        }
    }

    /// `ctx.update()` on `call_id`: a dwell in flight restarts.
    fn fillers_reset_dwell(&mut self, now: Ts, call_id: &str) {
        for id in self.activity.tools.fillers_of(|r| r.call_id == call_id) {
            if let Some(run) = self.activity.tools.fillers.get_mut(&id) {
                let action = run.sched.on_busy(now);
                self.perform_filler(now, id, action);
            }
        }
    }

    /// The dwell waits for idle and restarts when the agent or user starts speaking. Once per
    /// wake.
    pub(crate) fn pump_fillers(&mut self, now: Ts) {
        if self.activity.tools.fillers.is_empty() {
            return;
        }
        let idle = self.is_idle();
        let busy = self.session.states.someone_speaking();
        for id in self.activity.tools.fillers_of(|_| true) {
            if let Some(action) = self.activity.tools.filler_wake(id, idle, busy, now) {
                self.perform_filler(now, id, action);
            }
        }
    }

    /// The dwell or cooldown is over. A deadline in the same wake as a speaking edge counts as busy.
    pub(crate) fn on_filler_timer(&mut self, now: Ts, id: FillerId) {
        let busy = self.session.states.someone_speaking();
        let Some(action) = self.activity.tools.filler_timer(id, busy, now) else {
            return;
        };
        self.perform_filler(now, id, action);
    }

    pub(crate) fn on_filler_source(
        &mut self,
        now: Ts,
        hook: HookId,
        answered: Option<lk_agents_abi::voice::session_effects::FillerReply>,
    ) {
        let Some((id, step)) = self.activity.tools.filler_answered(hook) else {
            return;
        };
        // The callable raised: the filler ends.
        let Some(reply) = answered else {
            self.end_filler(id, FillerEnd::Refused);
            return;
        };
        use lk_agents_abi::voice::session_effects::FillerReply;
        let (text, spoke) = match reply {
            FillerReply::Text(text) => (Some(text), false),
            FillerReply::Spoke => (None, true),
            FillerReply::Declined => (None, false),
        };
        self.fire_filler(now, id, step, text, spoke);
    }

    fn fire_filler(&mut self, now: Ts, id: FillerId, step: u32, text: Option<String>, spoke: bool) {
        let realtime = self.realtime_says();
        // No voice to speak the text while audio plays: the filler ends.
        if text.is_some()
            && self.session.tts.is_none()
            && self.session.outputs.plays_audio()
            && !realtime
        {
            self.publish_event(SessionEvent::Diagnostic(
                DiagnosticEvent::error(FILLER_STOPPED).with(
                    "error",
                    crate::agent_session::machine::activity::speech::SAY_WITHOUT_TTS_REFUSED,
                ),
            ));
            self.end_filler(id, FillerEnd::Refused);
            return;
        }
        let in_run = (self.activity.tools.fillers.get(&id))
            .is_some_and(|filler| self.run_contains_speech(filler.speech));
        let voice_run =
            if in_run { VoiceRunParticipation::Joins } else { VoiceRunParticipation::Outside };
        let (speech, interrupted) = match text {
            // Spoken by the model when it says and there is no TTS, as the host's `say()`.
            Some(text) if realtime => {
                let request = Request::Say { text, add_to_chat_ctx: true };
                (self.realtime_request(now, request, None, None, voice_run), false)
            }
            Some(text) => {
                let speech = self.start_speech(
                    now,
                    SpeechSpec {
                        voice_run,
                        ..SpeechSpec::new(
                            SpeechKind::Say,
                            ReplySource::Text(text),
                            self.session.config.effective.turn.interruption.enabled(),
                        )
                    },
                );
                // Released at birth (refused) reads as interrupted: it will never play.
                let state = self.activity.speech_scheduler.speech(speech);
                (Some(speech), state.is_none_or(|s| s.interrupted()))
            }
            None => (None, false),
        };
        let produced = spoke || speech.is_some();
        self.record_trace(GenerationStep::FillerFired {
            filler: id,
            step,
            spoke: produced,
            speech,
        });
        // A say refused while scheduling drains leaves the session idle, so the next fire would
        // come in the same instant: the filler ends.
        if interrupted {
            self.end_filler(id, FillerEnd::Refused);
            return;
        }
        let Some(run) = self.activity.tools.fillers.get_mut(&id) else {
            return;
        };
        let action = run.sched.fired(now, produced);
        self.perform_filler(now, id, action);
    }

    /// Perform one machine action: a wait is a timer, a fire a say or hook, done the end.
    fn perform_filler(&mut self, now: Ts, id: FillerId, action: FillerAction) {
        if !self.activity.tools.fillers.contains_key(&id) {
            return;
        }
        match action {
            FillerAction::WaitForIdle => self.arm_filler_timer(id, None),
            FillerAction::Dwell(at) | FillerAction::CoolDown(at) => {
                self.arm_filler_timer(id, Some(at))
            }
            FillerAction::Fire { step } => self.fire_filler_step(now, id, step),
            FillerAction::Done => self.end_filler(id, FillerEnd::Done),
        }
    }

    /// A wait: until idle (`None`) or until `until`.
    fn arm_filler_timer(&mut self, id: FillerId, until: Option<Ts>) {
        let Some(timer) = self.activity.tools.filler_wait(id, until) else {
            return;
        };
        if timer.cancel {
            self.clear_deadline(Timer::Filler(id));
        }
        if let Some(at) = timer.arm {
            self.set_deadline(Timer::Filler(id), at);
        }
    }

    fn fire_filler_step(&mut self, now: Ts, id: FillerId, step: u32) {
        // A second fire in the instant of the last would loop forever with `interval=0` and no
        // dwell: the filler ends.
        let Some(run) = self.activity.tools.fillers.get_mut(&id) else {
            return;
        };
        if run.fired_at.replace(now) == Some(now) {
            self.end_filler(id, FillerEnd::Refused);
            return;
        }
        // A fixed text: nothing was spoken by a host callable.
        let spoke = false;
        match self.activity.tools.fillers.get(&id).map(|r| r.source.clone()) {
            Some(FillerSource::Text(text)) => self.fire_filler(now, id, step, Some(text), spoke),
            Some(FillerSource::Callable(source)) => {
                self.ask_filler_source(now, id, step, Some(source))
            }
            Some(FillerSource::None) => self.ask_filler_source(now, id, step, None),
            None => {}
        }
    }

    /// The host's callable gives the fire's text, through the `filler_source` hook.
    fn ask_filler_source(
        &mut self,
        now: Ts,
        id: FillerId,
        step: u32,
        source: Option<lk_agents_abi::HostRef>,
    ) {
        let hook = self.activity.hooks.mint();
        let wait = self.activity.hook_wait();
        let call = HookCall::FillerSource { id: hook, filler: id, step, source };
        // A callable no host can run never produces: like one that raises, it ends
        // the filler. Taken as a decline, the next fire could come in this instant.
        if let Some(run) = self.activity.tools.fillers.get_mut(&id) {
            run.asking = Some(hook);
        }
        self.issue_hook(now, call, Some(wait));
    }
}

impl super::AgentActivity {
    /// An interrupted step can clear its in-flight flag while a blocking tool is still running.
    pub(super) fn has_running_tools(&self, speech: SpeechId) -> bool {
        self.tools_in_flight.contains(&speech) || self.tools.live(speech).next().is_some()
    }

    /// The tool step is on the record; it no longer holds the activity in `thinking`.
    pub(super) fn tool_step_committed(&mut self, speech: SpeechId) {
        self.speech_history.commit_tools(speech);
        self.tools_in_flight.remove(&speech);
    }
}

impl VoiceDriver {
    /// The live speeches in their tools. One awaiting a VoiceTask waits on the person, through
    /// the task: the agent listens, not thinks.
    fn speeches_in_tools(&self) -> impl Iterator<Item = SpeechId> + '_ {
        let scheduling = &self.activity.speech_scheduler;
        let tasks = &self.activity.voice_tasks;
        let in_flight = self.activity.tools_in_flight.iter().copied();
        in_flight.filter(|id| scheduling.contains(*id) && !tasks.awaits(*id))
    }

    pub(crate) fn tools_running_elsewhere(&self, speech: SpeechId) -> bool {
        self.speeches_in_tools().any(|id| id != speech)
    }

    /// The speech whose tool sent the command (`VoiceCommandOrigin::Tool`).
    pub(crate) fn tool_speech(&self, origin: &VoiceCommandOrigin) -> Option<SpeechId> {
        match origin {
            VoiceCommandOrigin::Tool { invocation_id, operation, call_id } => {
                self.activity.tools.speech_of(invocation_id, *operation, call_id)
            }
            VoiceCommandOrigin::Host
            | VoiceCommandOrigin::Hook { .. }
            | VoiceCommandOrigin::Amd
            | VoiceCommandOrigin::Ivr => None,
        }
    }
}

impl VoiceDriver {
    fn tool_reply_scheduled(
        &mut self,
        speech: SpeechId,
        update_ids: Vec<String>,
        at_tail: bool,
        instructions: String,
    ) {
        self.record_trace(TraceToolStep::ReplyScheduled {
            speech,
            update_ids: update_ids.clone(),
            at_tail,
            instructions,
        });
        self.publish_event(SessionEvent::ToolExecutionUpdated(ToolLifecycle::Reply {
            update_ids: update_ids.clone(),
            status: ToolReplyStatus::Scheduled,
            speech,
        }));
        self.activity.tools.reply = Some(ToolReply::Speaking { speech, update_ids });
    }
}

#[cfg(test)]
#[path = "tools_tests.rs"]
pub(super) mod tests;
