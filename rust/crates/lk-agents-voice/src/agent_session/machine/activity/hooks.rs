use crate::agent::TurnEdit;
use crate::agent_session::effects::Timer;
use crate::agent_session::machine::activity::recognition::PendingTurn;
use crate::agent_session::machine::coordination::VoiceCallback;
use crate::agent_session::{HookCall, HookId, HookKind, HookOutcome, VoiceDriver, VoiceHostEvent};
use crate::events::RunId;
use crate::telemetry;
use crate::trace::{CoreStep, HandoffStep, HookEnd, TurnStep};
use lk_agents_abi::HOST_TEARDOWN_TIMEOUT;
use lk_agents_abi::voice::events::AgentState;
use lk_agents_abi::voice::session_effects::GuardrailAction;
use lk_agents_abi::{ChatItem, Ts};
use std::collections::BTreeMap;
use std::time::Duration;

/// Callback identity stays live until its accepted completion has been dispatched. An exit's
/// continuation is deferred so its caller can install dependent close/handoff state first.
#[derive(Default)]
pub(crate) struct Hooks {
    pending: BTreeMap<HookId, HookRecord>,
    // Hook IDs preserve the order in which inputs arrived, regardless of check completion.
    realtime_checks: BTreeMap<HookId, RealtimeCheck>,
    next: u64,
}

struct RealtimeCheck {
    scope: u64,
    run: Option<RunId>,
    input: super::realtime::GuardedInput,
    verdict: Option<RealtimeVerdict>,
}

enum RealtimeVerdict {
    Stop,
    Resume(Option<Box<GuardrailAction>>),
}

#[derive(Debug)]
struct HookRecord {
    kind: HookKind,
    hosted: bool,
    run: Option<RunId>,
    completion: Option<(HookEnd, HookOutcome)>,
    /// `on_enter`'s or `on_exit`'s span and its activity's, while the host runs it.
    span: Option<telemetry::HookSpan>,
}

impl Hooks {
    pub(crate) fn has_run_work(&self, run: RunId) -> bool {
        self.pending.values().any(|record| record.run == Some(run))
            || self.realtime_checks.values().any(|check| check.run == Some(run))
    }

    pub(super) fn has_realtime_checks(&self) -> bool {
        !self.realtime_checks.is_empty()
    }

    pub(crate) fn mint(&mut self) -> HookId {
        self.next += 1;
        HookId(self.next)
    }

    fn wait_for(&mut self, hook: HookId, kind: HookKind, hosted: bool) {
        let record = HookRecord { kind, hosted, run: None, completion: None, span: None };
        self.pending.insert(hook, record);
    }

    /// First accepted result wins. The record remains live while its continuation is queued.
    fn accept(&mut self, hook: HookId, how: HookEnd, outcome: HookOutcome) -> Option<HookKind> {
        let record = self.pending.get_mut(&hook)?;
        if record.completion.is_some() {
            return None;
        }
        record.completion = Some((how, outcome));
        Some(record.kind)
    }

    fn take_finished(&mut self, hook: HookId) -> Option<HookRecord> {
        self.pending.get(&hook)?.completion.as_ref()?;
        self.pending.remove(&hook)
    }

    fn abandon(&mut self, hook: HookId) -> Option<HookRecord> {
        self.pending.remove(&hook)
    }

    /// A callback's activity still runs under `under`.
    pub(crate) fn running_under(&self, under: telemetry::Under) -> bool {
        self.pending.values().any(|r| r.span.as_ref().is_some_and(|s| s.under() == under))
    }

    /// Every callback's span, taken for the close: the records stay, with nothing to end.
    pub(crate) fn take_spans(&mut self) -> Vec<telemetry::HookSpan> {
        self.pending.values_mut().filter_map(|r| r.span.take()).collect()
    }

    /// Invalidate every callback before any abandonment fallback can admit more work.
    fn take_all(&mut self) -> Vec<(HookId, HookRecord)> {
        std::mem::take(&mut self.pending).into_iter().collect()
    }
}

impl VoiceDriver {
    /// Issue through the common lifecycle. Local outcomes need no host call or timeout; exit
    /// continuation is deferred until its caller has installed the state that waits for it.
    pub(crate) fn issue_hook(&mut self, now: Ts, mut call: HookCall, wait: Option<Duration>) {
        let id = call.id();
        let kind = call.kind();
        let (agent, speech, turn) = match &call {
            HookCall::OnEnter { agent, .. }
            | HookCall::OnExit { agent, .. }
            | HookCall::OnUserTurnExceeded { agent, .. } => (Some(agent.clone()), None, None),
            HookCall::OnUserTurnCompleted { turn, .. } => (None, None, *turn),
            HookCall::FillerSource { .. } => (None, None, None),
            HookCall::FunctionToolsExecuted { speech, .. } => (None, Some(*speech), None),
        };
        self.record_trace(HandoffStep::HookIssued { hook: id, kind, agent, speech, turn });
        let hosted = self.activity.hook_bound.is_some();
        self.activity.hooks.wait_for(id, kind, hosted);
        if kind == HookKind::OnEnter
            && let Some(run) = self.session.runs.current()
        {
            self.activity.hooks.pending.get_mut(&id).expect("hook just admitted").run =
                Some(run.id);
            self.session.runs.participated();
        }
        if !hosted {
            // A missing filler callable is a refusal, not a decline that can reschedule now.
            let outcome = if kind == HookKind::FillerSource {
                HookOutcome::Failed
            } else {
                HookOutcome::Returned
            };
            self.accept_hook_completion(now, id, HookEnd::NoHost, outcome);
            return;
        }
        let span = match kind {
            HookKind::OnUserTurnCompleted => (self.activity.pending_turn.as_mut())
                .filter(|p| p.hook == id)
                .and_then(|p| p.span.hook_issued(&mut self.telemetry, &self.activity.agent)),
            HookKind::OnEnter | HookKind::OnExit => {
                let arriving = self.activity.handoff.arriving().map(str::to_owned);
                let span = self.hook_span(kind, arriving.as_deref());
                let context = span.as_ref().and_then(|s| s.context(&self.telemetry));
                if let Some(record) = self.activity.hooks.pending.get_mut(&id) {
                    record.span = span;
                }
                context
            }
            HookKind::OnUserTurnExceeded
            | HookKind::FillerSource
            | HookKind::FunctionToolsExecuted => None,
        };
        call.set_span(span);
        self.record_effect(crate::agent_session::effects::VoiceEffect::Host(VoiceHostEvent::Hook(
            call,
        )));
        if let Some(wait) = wait {
            self.set_deadline(Timer::Hook(id), now.saturating_add(wait));
        }
    }

    /// Issue enter without blocking activation; an open voice run still tracks its completion.
    pub(crate) fn issue_on_enter(&mut self, now: Ts) {
        let id = self.activity.hooks.mint();
        let agent = self.activity.agent.clone();
        let scope = self.activity.scope();
        self.issue_hook(now, HookCall::OnEnter { id, agent, scope, span: None }, None);
    }

    /// The turn parks on it until answered, however long that takes.
    pub(crate) fn issue_turn_hook(
        &mut self,
        now: Ts,
        mut info: crate::audio_recognition::EndOfTurnInfo,
        span: telemetry::UserTurnSpan,
        settled: Option<crate::amd::ReplyDecision>,
    ) {
        // what the hook adds follows the user's words
        info.stamped_at = Some(self.step.wall());
        let id = self.activity.hooks.mint();
        let pending = PendingTurn {
            info,
            span,
            issued_at: now,
            hook: id,
            corrected: false,
            recheck_guardrail: false,
            edits: Vec::new(),
            previous_outputs: BTreeMap::new(),
            settled,
        };
        self.park_turn(now, pending, false);
    }

    pub(super) fn recheck_turn_guardrail(
        &mut self,
        now: Ts,
        info: crate::audio_recognition::EndOfTurnInfo,
        mut edits: Vec<TurnEdit>,
        settled: Option<crate::amd::ReplyDecision>,
    ) {
        edits.retain(|edit| !matches!(edit, TurnEdit::Guardrail(_)));
        let pending = PendingTurn {
            info,
            span: telemetry::UserTurnSpan::none(),
            issued_at: now,
            hook: self.activity.hooks.mint(),
            corrected: false,
            recheck_guardrail: false,
            edits,
            previous_outputs: BTreeMap::new(),
            settled,
        };
        self.park_turn(now, pending, true);
    }

    fn park_turn(&mut self, now: Ts, mut pending: PendingTurn, guardrail_only: bool) {
        let mut chat_ctx = pending
            .edits
            .iter()
            .rev()
            .find_map(|e| match e {
                TurnEdit::ReplaceItems(items) => Some(items.clone()),
                _ => None,
            })
            .unwrap_or_else(|| self.session.chat_ctx.agent_chat_ctx().items);
        self.refresh_turn_outputs(&pending, &mut chat_ctx);
        let transcript = pending
            .edits
            .iter()
            .rev()
            .find_map(|edit| match edit {
                TurnEdit::UpdateUserMessage(text) => Some(text),
                _ => None,
            })
            .unwrap_or(&pending.info.new_transcript);
        let call = HookCall::OnUserTurnCompleted {
            id: pending.hook,
            agent: self.activity.agent.clone(),
            scope: self.activity.scope(),
            chat_ctx,
            // A correction or handoff rechecks the guardrail without repeating the user's hook.
            turn: (!guardrail_only).then_some(pending.info.turn_id),
            new_transcript: transcript.clone(),
            transcript_confidence: pending.info.transcript_confidence,
            span: None,
        };
        pending.corrected = false;
        pending.recheck_guardrail = false;
        self.activity.pending_turn = Some(pending);
        self.issue_hook(now, call, None);
    }

    /// Refresh retained outputs without undoing a hook's redactions or removals.
    fn refresh_turn_outputs(&self, pending: &PendingTurn, items: &mut [ChatItem]) {
        if pending.previous_outputs.is_empty() {
            return;
        }
        for item in items {
            if let ChatItem::FunctionCallOutput(output) = item
                && pending.previous_outputs.get(&output.id) == Some(&output.output)
                && let Some(entry) = self.session.chat_ctx.entry(&output.id)
            {
                *item = entry.item.clone();
            }
        }
    }

    /// Realtime can answer as soon as it sees a typed item or a commit, so await the
    /// decision before issuing either command. These checks have no recognition turn.
    pub(super) fn interrupt_realtime_checks(
        &mut self,
        now: Ts,
        speech: Option<super::scheduling::SpeechId>,
        cause: crate::trace::InterruptCause,
    ) {
        use super::realtime::{GuardedInput, Settled};
        let checks = self.activity.hooks.realtime_checks.extract_if(.., |_, check| {
            speech.is_none() || matches!(&check.input, GuardedInput::Typed { call: Some(c), .. } if Some(c.speech) == speech)
        }).collect::<Vec<_>>();
        for (id, check) in checks {
            self.abandon_hook(id);
            if let GuardedInput::Typed { call, .. } = check.input {
                self.answer_waiter(
                    call,
                    super::scheduling::SpeechKind::GenerateReply,
                    Settled::Interrupted(cause),
                );
            }
        }
        self.release_realtime_checks(now);
    }

    pub(super) fn guard_realtime_input(
        &mut self,
        now: Ts,
        text: String,
        input: super::realtime::GuardedInput,
    ) {
        let id = self.activity.hooks.mint();
        let scope = self.activity.scope();
        let call = HookCall::OnUserTurnCompleted {
            id,
            agent: self.activity.agent.clone(),
            scope,
            chat_ctx: self.session.chat_ctx.agent_chat_ctx().items,
            turn: None,
            new_transcript: text,
            transcript_confidence: 0.0,
            span: None,
        };
        if let super::realtime::GuardedInput::Typed { call: Some(call), .. } = &input {
            self.record_effect(crate::agent_session::effects::VoiceEffect::Speech(
                call.speech,
                crate::speech_handle::SpeechUpdate::CheckingInput,
            ));
        }
        let run = self
            .session
            .runs
            .current()
            .filter(|_| self.activity.hook_bound.is_some())
            .map(|run| run.id);
        if run.is_some() {
            self.session.runs.participated();
        }
        self.activity
            .hooks
            .realtime_checks
            .insert(id, RealtimeCheck { scope, run, input, verdict: None });
        self.issue_hook(now, call, self.activity.hook_bound);
    }

    fn release_realtime_checks(&mut self, now: Ts) {
        let scope = self.activity.scope();
        while let Some(mut front) = self.activity.hooks.realtime_checks.first_entry() {
            if front.get().scope != scope {
                let (id, check) = front.remove_entry();
                self.abandon_hook(id);
                self.abandon_realtime_input(check.input);
                continue;
            }
            let Some(verdict) = front.get_mut().verdict.take() else { break };
            let input = front.remove().input;
            match verdict {
                RealtimeVerdict::Stop => self.abandon_realtime_input(input),
                RealtimeVerdict::Resume(action) => {
                    self.resume_realtime_input(now, input, action.map(|a| *a));
                }
            }
        }
    }

    pub(crate) fn on_hook_done(&mut self, now: Ts, id: HookId, outcome: HookOutcome) {
        let how = match &outcome {
            HookOutcome::Failed | HookOutcome::Raised(_) => HookEnd::Failed,
            HookOutcome::Turn(edits) => HookEnd::Returned { edits: edits.len() },
            HookOutcome::Returned
            | HookOutcome::Filler(_)
            | HookOutcome::FunctionToolsExecuted { .. } => HookEnd::Returned { edits: 0 },
        };
        self.accept_hook_completion(now, id, how, outcome);
    }

    fn accept_hook_completion(&mut self, now: Ts, id: HookId, how: HookEnd, outcome: HookOutcome) {
        let Some(kind) = self.activity.hooks.accept(id, how, outcome) else { return };
        self.clear_deadline_if_set(Timer::Hook(id));
        if kind == HookKind::OnExit {
            self.defer_callback(VoiceCallback::HookFinished(id));
        } else {
            // Dispatched now, ahead of earlier queued cross-component callbacks.
            self.dispatch_hook_completion(now, id);
        }
    }

    /// One terminal record, one observation/release, then kind-specific continuation. A queued
    /// completion whose owner was abandoned is absent and cannot revive the old activity.
    pub(crate) fn dispatch_hook_completion(&mut self, now: Ts, id: HookId) {
        let Some(mut record) = self.activity.hooks.take_finished(id) else { return };
        let (how, outcome) = record.completion.take().expect("finished record has an outcome");
        self.account_hook_completion(id, &mut record, how, Some(&outcome));
        self.hook_ended(now, record.kind, id, outcome, how == HookEnd::NoHost);
    }

    fn account_hook_completion(
        &mut self,
        id: HookId,
        record: &mut HookRecord,
        how: HookEnd,
        outcome: Option<&HookOutcome>,
    ) {
        if record.hosted {
            let failure = match (how, outcome) {
                (_, Some(HookOutcome::Raised(error))) => {
                    Some(telemetry::HookFailure::Raised(error))
                }
                (HookEnd::TimedOut, _) => Some(telemetry::HookFailure::TimedOut),
                (HookEnd::Failed, _) => Some(telemetry::HookFailure::Failed),
                _ => None,
            };
            let stop = matches!(outcome, Some(HookOutcome::Turn(edits))
                if edits.iter().any(|e| matches!(e, TurnEdit::StopResponse)));
            match record.kind {
                HookKind::OnUserTurnCompleted => {
                    let failure = failure.as_ref().map(|f| f as &dyn telemetry::SpanError);
                    if let Some(pending) =
                        self.activity.pending_turn.as_mut().filter(|p| p.hook == id)
                    {
                        pending.span.hook_finished(&mut self.telemetry, failure, stop);
                    }
                }
                _ => {
                    if let Some(span) = record.span.take() {
                        let failure = failure.as_ref().map(|f| f as &dyn telemetry::SpanError);
                        self.hook_span_ended(span, failure);
                    }
                }
            }
        }
        self.clear_deadline_if_set(Timer::Hook(id));
        self.record_trace(HandoffStep::HookFinished { hook: id, kind: record.kind, how });
    }

    /// Suppress continuation without overwriting a result already accepted for this hook.
    pub(crate) fn abandon_hook(&mut self, id: HookId) {
        let Some(record) = self.activity.hooks.abandon(id) else { return };
        self.account_abandoned_hook(id, record);
    }

    fn account_abandoned_hook(&mut self, id: HookId, mut record: HookRecord) {
        let how = record.completion.as_ref().map_or(HookEnd::Abandoned, |(how, _)| *how);
        let completion = record.completion.take();
        let outcome = completion.as_ref().map(|(_, outcome)| outcome);
        self.account_hook_completion(id, &mut record, how, outcome);
    }

    /// All records are invalidated before releasing participation or running the one required
    /// tools-executed fallback. Accepted terminal provenance is retained even when abandoned.
    pub(crate) fn abandon_hooks(&mut self) {
        for (_, check) in std::mem::take(&mut self.activity.hooks.realtime_checks) {
            self.abandon_realtime_input(check.input);
        }
        let mut records = self.activity.hooks.take_all();
        for (id, record) in &mut records {
            let how = record.completion.as_ref().map_or(HookEnd::Abandoned, |(how, _)| *how);
            let completion = record.completion.take();
            let outcome = completion.as_ref().map(|(_, outcome)| outcome);
            self.account_hook_completion(*id, record, how, outcome);
            record.completion = completion;
        }
        for (id, record) in records {
            if record.kind == HookKind::FunctionToolsExecuted {
                self.on_tools_executed_handled(id, None);
            }
        }
    }

    /// What waited on the callback goes on. `Failed` is also one that will not be answered (its
    /// bound passed): an exit proceeds, a render or a filler source falls back to its default. A
    /// turn callback's bound is `pending_turn`'s. A mismatched answer counts as unanswered.
    fn hook_ended(
        &mut self,
        now: Ts,
        kind: HookKind,
        id: HookId,
        outcome: HookOutcome,
        local: bool,
    ) {
        use HookOutcome::{Failed, Filler, FunctionToolsExecuted, Raised, Returned, Turn};
        let fits = matches!(
            (kind, &outcome),
            (
                HookKind::OnExit | HookKind::OnEnter | HookKind::OnUserTurnExceeded,
                Returned | Failed | Raised(_)
            ) | (HookKind::OnUserTurnCompleted, Turn(_) | Returned | Failed | Raised(_))
                | (HookKind::FillerSource, Filler(_) | Returned | Failed | Raised(_))
                | (
                    HookKind::FunctionToolsExecuted,
                    FunctionToolsExecuted { .. } | Returned | Failed | Raised(_)
                )
        );
        // The sequence must not hang on a malformed answer: it goes on as if unanswered.
        if !fits {
            self.record_trace(CoreStep::PortFailure(
                "hook outcome does not match the call it answers",
            ));
        }
        match kind {
            HookKind::OnExit => {
                self.activity.exit_ended(id);
                if let Some(callback) = self.activity.handoff_exit_finished(id) {
                    self.defer_callback(callback);
                }
                self.issue_claimed_exits();
                let outcomes =
                    self.activity.drain_exit_finished(id, self.session.closing.is_some());
                self.record_drain_outcomes(outcomes);
                self.issue_claimed_exits();
                self.close_exit_done(now, id);
            }
            HookKind::OnEnter => {}
            HookKind::OnUserTurnExceeded => {
                if self.activity.turn_limit == TurnLimit::Running(id) {
                    self.activity.turn_limit = TurnLimit::Idle;
                }
            }
            // A failed `on_user_turn_completed` stops the reply.
            HookKind::OnUserTurnCompleted => {
                let mut edits = match outcome {
                    Turn(edits) => edits,
                    Failed | Raised(_) => vec![TurnEdit::StopResponse],
                    Returned | Filler(_) | FunctionToolsExecuted { .. } => Vec::new(),
                };
                if let Some(check) = self.activity.hooks.realtime_checks.get_mut(&id) {
                    let verdict = if edits.contains(&TurnEdit::StopResponse) {
                        RealtimeVerdict::Stop
                    } else {
                        RealtimeVerdict::Resume(edits.into_iter().find_map(|edit| match edit {
                            TurnEdit::Guardrail(action) => Some(action),
                            _ => None,
                        }))
                    };
                    check.verdict = Some(verdict);
                    self.release_realtime_checks(now);
                    return;
                }
                // Matched to its parked turn; a late answer is dropped.
                if let Some(mut pending) = self.activity.pending_turn.take_if(|p| p.hook == id) {
                    if pending.corrected
                        && self.activity.checks_user_turn
                        && self.activity.waiting_turns.is_empty()
                        && !edits.iter().any(|e| {
                            matches!(e, TurnEdit::StopResponse | TurnEdit::UpdateUserMessage(_))
                        })
                    {
                        // Application edits still apply. The verdict only covered the interim.
                        edits.retain(|e| !matches!(e, TurnEdit::Guardrail(_)));
                        pending.edits.extend(edits);
                        pending.hook = self.activity.hooks.mint();
                        return self.park_turn(now, pending, true);
                    }
                    edits.append(&mut pending.edits);
                    for edit in &mut edits {
                        if let TurnEdit::ReplaceItems(items) = edit {
                            self.refresh_turn_outputs(&pending, items);
                        }
                    }
                    let recheck = pending.recheck_guardrail;
                    let settled = pending.settled.take();
                    let info = if local { pending.info } else { pending.finished(now) };
                    self.finish_turn(now, info, edits, recheck, settled);
                    if !local {
                        self.deliver_held_turn(now);
                    }
                }
            }
            HookKind::FillerSource => {
                let answered = match outcome {
                    Filler(reply) => Some(reply),
                    Failed | Raised(_) => None,
                    Returned | Turn(_) | FunctionToolsExecuted { .. } => {
                        Some(lk_agents_abi::voice::session_effects::FillerReply::Declined)
                    }
                };
                self.on_filler_source(now, id, answered)
            }
            HookKind::FunctionToolsExecuted => {
                let left = match outcome {
                    FunctionToolsExecuted { reply_required } => Some(reply_required),
                    Failed | Raised(_) | Returned | Turn(_) | Filler(_) => None,
                };
                self.on_tools_executed_handled(id, left)
            }
        }
    }

    /// The bound passed: an unreturned `on_exit` lets the drain go on.
    pub(crate) fn hook_timed_out(&mut self, now: Ts, id: HookId) {
        self.accept_hook_completion(now, id, HookEnd::TimedOut, HookOutcome::Failed);
    }
}

/// The driving agent's `on_exit`, and the ones claimed but not yet asked of the host.
#[derive(Default)]
pub(crate) struct OnExit {
    current: State,
    /// Claimed and not yet asked of the host, with the agent each is for.
    claimed: Vec<(HookId, String, u64)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum State {
    #[default]
    Running,
    Exiting(HookId),
    /// The close stopped waiting for it.
    Abandoned(HookId),
    Exited,
}

/// The `on_exit` a leaving agent owes: issued now, already running, or none (it ran).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Exit {
    Issue(HookId),
    Wait(HookId),
    Done,
}

impl Exit {
    pub(crate) fn hook(self) -> Option<HookId> {
        match self {
            Exit::Issue(hook) | Exit::Wait(hook) => Some(hook),
            Exit::Done => None,
        }
    }
}

impl OnExit {
    /// The driving agent's `on_exit` running now.
    pub(crate) fn exiting(&self) -> Option<HookId> {
        match self.current {
            State::Exiting(hook) | State::Abandoned(hook) => Some(hook),
            State::Running | State::Exited => None,
        }
    }

    pub(crate) fn take_claimed(&mut self) -> Vec<(HookId, String, u64)> {
        std::mem::take(&mut self.claimed)
    }

    pub(crate) fn ended(&mut self, hook: HookId) {
        if self.current == State::Exiting(hook) {
            self.current = State::Exited;
        }
    }

    /// The close: an exit still running is no longer waited on.
    pub(crate) fn abandon(&mut self) {
        if let State::Exiting(hook) = self.current {
            self.current = State::Abandoned(hook);
        }
    }

    /// The swap: the arriving agent owes its own `on_exit`.
    pub(crate) fn swapped(&mut self) {
        self.current = State::Running;
    }
}

/// The driving agent being left: its `on_exit`, claimed by the first to leave it.
pub(crate) struct Leave<'a> {
    pub(crate) on_exit: &'a mut OnExit,
    pub(crate) hooks: &'a mut Hooks,
    pub(crate) agent: &'a str,
    pub(crate) scope: u64,
}

impl Leave<'_> {
    /// The exit owed, running from now on when it is issued here: asked of the host as soon as
    /// the claimant returns, before anything it raised.
    pub(crate) fn claim(&mut self) -> Exit {
        match self.on_exit.current {
            State::Running => {
                let hook = self.hooks.mint();
                self.on_exit.current = State::Exiting(hook);
                self.on_exit.claimed.push((hook, self.agent.to_owned(), self.scope));
                Exit::Issue(hook)
            }
            State::Exiting(hook) => Exit::Wait(hook),
            State::Abandoned(_) | State::Exited => Exit::Done,
        }
    }
}

/// `on_user_turn_exceeded`: waiting for the reply the end of turn may bring, or the callback
/// running.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) enum TurnLimit {
    #[default]
    Idle,
    Waiting(lk_agents_abi::voice::events::UserTurnExceededEvent),
    Running(HookId),
}

/// Why a user turn past its limit gets no `on_user_turn_exceeded`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, lk_agents_abi::Vocabulary)]
pub enum TurnLimitSkip {
    /// Scheduling is paused, a handoff blocks new turns, or the session closes.
    Paused,
    /// An AMD run is attached: it owns replies.
    AmdAttached,
    /// The callback is still running.
    Busy,
    /// The agent started speaking: the end of turn replied.
    AgentSpeaking,
    /// A user turn was open: the limit ended it as a release would.
    UserTurnEnded,
}

impl VoiceDriver {
    /// `on_user_turn_exceeded`: a new crossing replaces the wait still running.
    pub(crate) fn on_user_turn_exceeded(
        &mut self,
        ev: &lk_agents_abi::voice::events::UserTurnExceededEvent,
    ) {
        // An open user turn ends as a release would, whatever the callback is doing.
        let user_turn = self.user_turn_limit_reached(self.step.now);
        // AMD owns replies while it runs, and a voicemail greeting runs long.
        let skip = if self.activity.amd_attached() {
            Some(TurnLimitSkip::AmdAttached)
        } else if self.turn_limit_blocked() {
            Some(TurnLimitSkip::Paused)
        } else if matches!(self.activity.turn_limit, TurnLimit::Running(_)) {
            return self.record_trace(TurnStep::TurnLimitSkipped(TurnLimitSkip::Busy));
        } else if user_turn {
            Some(TurnLimitSkip::UserTurnEnded)
        } else if self.session.states.agent_state() == AgentState::Speaking {
            Some(TurnLimitSkip::AgentSpeaking)
        } else {
            None
        };
        self.activity.turn_limit = match skip {
            Some(skip) => {
                self.record_trace(TurnStep::TurnLimitSkipped(skip));
                TurnLimit::Idle
            }
            None => TurnLimit::Waiting(ev.clone()),
        };
    }

    /// The wait ends once no reply is decided, queued or speaking: the callback runs, unless a
    /// handoff or a pause began meanwhile.
    pub(crate) fn settle_turn_limit(&mut self, now: Ts) {
        if !matches!(self.activity.turn_limit, TurnLimit::Waiting(_)) {
            return;
        }
        if self.turn_limit_blocked() {
            self.activity.turn_limit = TurnLimit::Idle;
            return self.record_trace(TurnStep::TurnLimitSkipped(TurnLimitSkip::Paused));
        }
        if !self.activity.is_idle() {
            return;
        }
        let TurnLimit::Waiting(event) = std::mem::take(&mut self.activity.turn_limit) else {
            return;
        };
        let id = self.activity.hooks.mint();
        let agent = self.activity.agent.clone();
        self.activity.turn_limit = TurnLimit::Running(id);
        self.issue_hook(
            now,
            HookCall::OnUserTurnExceeded { id, agent, event, scope: self.activity.scope() },
            None,
        );
    }

    fn turn_limit_blocked(&self) -> bool {
        self.activity.speech_scheduler.is_paused()
            || self.activity.in_window()
            || self.session.closing.is_some()
    }
}

impl super::AgentActivity {
    pub(crate) fn hook_wait(&self) -> Duration {
        self.hook_bound.unwrap_or(HOST_TEARDOWN_TIMEOUT)
    }

    /// The agent started speaking: the wait ends with no callback.
    pub(crate) fn turn_limit_agent_speaking(&mut self) -> Option<TurnLimitSkip> {
        if matches!(self.turn_limit, TurnLimit::Waiting(_)) {
            self.turn_limit = TurnLimit::Idle;
            return Some(TurnLimitSkip::AgentSpeaking);
        }
        None
    }

    /// The activity ends (a swap or the close): the wait is refused.
    pub(crate) fn refuse_turn_limit(&mut self) -> Option<TurnLimitSkip> {
        if matches!(std::mem::take(&mut self.turn_limit), TurnLimit::Waiting(_)) {
            return Some(TurnLimitSkip::Paused);
        }
        None
    }
}

#[cfg(test)]
#[path = "hooks_tests.rs"]
mod tests;
