use crate::agent_session::VoiceDriver;
use crate::agent_session::effects::Timer;
use crate::agent_session::machine::coordination::{PauseResult, VoiceCallback};
use crate::events::SessionEvent;
use crate::speech_handle::{SpeechState, SpeechUpdate};
use crate::telemetry;
use crate::trace::{
    CloseAct, CloseStep, InterruptCause, InterruptStep, PauseRefusal, SpeechStep, TurnStep,
};
use indexmap::IndexMap;
use lk_agents_abi::Ts;
use lk_agents_abi::voice::events::{AgentState, SpeechSource};
use std::collections::VecDeque;
use std::time::Duration;

use speech_scheduler::{NextSpeech, Requeue, SchedulingPass};
pub use speech_scheduler::{SpeechScheduler, Status};

mod speech_scheduler {
    use super::*;

    /// New speech refused (tool replies excepted), queued speech still plays, every caller
    /// answered when nothing is outstanding.
    #[derive(Debug)]
    struct Pause {
        closing: bool,
        /// Every cause asked for it, answered together.
        callers: Vec<PauseCause>,
    }

    /// Where the scheduling loop is: idle, sleeping out `min_consecutive_speech_delay`, or with a
    /// current speech.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum SchedulingStep {
        Idle,
        /// `min_consecutive_speech_delay` still owed, until [`Timer::ConsecutiveSpeechDelay`]
        /// fires. `next` is `None` once that candidate finished early; the gap still stands.
        Delaying {
            next: Option<SpeechId>,
        },
        /// Chosen next, but an AMD gate holds authorization: it counts as current for the commit
        /// interrupt, preemptive refusal and detach cancellation, and is authorized once the hold
        /// lets it go.
        Held(SpeechId),
        /// Authorized: playing, or inside a tool.
        Current(SpeechId),
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Status {
        /// On the queue, or popped as the next speech.
        Queued,
        /// A live preemptive generation: asking the model, not on the queue, waiting for its turn
        /// to commit.
        Preemptive,
        Current,
        /// An unheard correction needs the preceding direct tools, which may ask for the floor.
        WaitingForTools(SpeechId),
        /// Step spoken, tools running: neither current nor queued until requeued or finished.
        Working,
        /// Rejected or discarded: the driver interrupted it and it is winding down to its end.
        Discarded,
    }

    #[derive(Debug)]
    struct Entry {
        /// The speech's state, from scheduling until release: the queue is where the loop holds
        /// it.
        state: SpeechState,
        /// What it was created as. Provenance: an adopted preemptive generation stays a `Preemptive`
        /// here.
        kind: SpeechKind,
        add_to_chat_ctx: bool,
        status: Status,
        run: Option<crate::events::RunId>,
        /// The speech's `agent_turn`, from its first generation to its release; a handover moves
        /// it to the speech answering the same user turn.
        span: Option<telemetry::AgentTurnSpan>,
    }

    /// The speech queue, the current speech, the pauses, the preemptive generation, and every
    /// live speech's state.
    #[derive(Debug)]
    pub struct SpeechScheduler {
        /// In the order they were created: a speech's id says nothing of when.
        speeches: IndexMap<SpeechId, Entry>,
        /// Every speech has the same priority, so this is a plain queue.
        speech_q: VecDeque<SpeechId>,
        step: SchedulingStep,
        /// `None` until a speech has played out. Not `Ts::ZERO`, which would delay the first
        /// speech.
        last_playout: Option<Ts>,
        paused: Option<Pause>,
        /// At most one live preemptive generation, with the transcript the model was asked about.
        preemptive_generation: Option<(SpeechId, String)>,
        /// The preflight a preemptive generation is started for, consumed by the `schedule_speech`
        /// that creates it.
        pub(crate) preflight: Option<String>,
        preemptive_generation_count: u32,
        /// What released speeches published last, then their release, until taken.
        released: Vec<(SpeechId, SpeechUpdate)>,
        /// Released speeches something may still name (a run's verdict, a tool still running).
        retiring: std::collections::BTreeSet<SpeechId>,
        /// A preemptive generation discarded for the speech that answers instead: that speech
        /// continues its turn, until the next session event goes out.
        handover: Option<SpeechId>,
    }

    impl Default for SpeechScheduler {
        fn default() -> Self {
            Self::new()
        }
    }

    impl SpeechScheduler {
        pub fn new() -> Self {
            SpeechScheduler {
                speeches: IndexMap::new(),
                speech_q: VecDeque::new(),
                step: SchedulingStep::Idle,
                last_playout: None,
                paused: None,
                preemptive_generation: None,
                preflight: None,
                preemptive_generation_count: 0,
                released: Vec::new(),
                retiring: Default::default(),
                handover: None,
            }
        }

        pub fn current_speech(&self) -> Option<SpeechId> {
            match self.step {
                SchedulingStep::Current(speech) => Some(speech),
                SchedulingStep::Idle
                | SchedulingStep::Delaying { .. }
                | SchedulingStep::Held(_) => None,
            }
        }

        /// The head the gate holds: chosen, not authorized.
        pub fn held_speech(&self) -> Option<SpeechId> {
            match self.step {
                SchedulingStep::Held(speech) => Some(speech),
                SchedulingStep::Idle
                | SchedulingStep::Delaying { .. }
                | SchedulingStep::Current(_) => None,
            }
        }

        fn entry(&self, speech: SpeechId) -> Option<&Entry> {
            self.speeches.get(&speech)
        }

        /// What a speech the queue holds was created as (an adopted preemptive generation stays a
        /// `Preemptive`).
        pub fn kind(&self, speech: SpeechId) -> Option<SpeechKind> {
            self.entry(speech).map(|e| e.kind)
        }

        /// Where a speech the queue holds is in its life.
        pub fn status(&self, speech: SpeechId) -> Option<Status> {
            self.entry(speech).map(|e| e.status)
        }

        /// Each pending correction and the speech whose direct tools it needs.
        pub(crate) fn waiting_for_tools(&self) -> impl Iterator<Item = (SpeechId, SpeechId)> {
            self.speeches.iter().filter_map(|(&id, entry)| match entry.status {
                Status::WaitingForTools(previous) => Some((id, previous)),
                _ => None,
            })
        }

        /// The state of a speech the queue holds (from scheduling until its release).
        pub fn speech(&self, speech: SpeechId) -> Option<&SpeechState> {
            self.speeches.get(&speech).map(|e| &e.state)
        }

        pub fn speech_mut(&mut self, speech: SpeechId) -> Option<&mut SpeechState> {
            self.speeches.get_mut(&speech).map(|e| &mut e.state)
        }

        /// A speech the loop never queued, ended as it was created: it retires like a released one.
        pub fn retire_later(&mut self, speech: SpeechId) {
            self.retiring.insert(speech);
        }

        /// The released speeches `named` no longer names: nothing will refer to them again.
        pub fn take_retired(&mut self, named: impl Fn(SpeechId) -> bool) -> Vec<SpeechId> {
            let mut retired = Vec::new();
            self.retiring.retain(|speech| named(*speech) || (retired.push(*speech), false).1);
            retired
        }

        /// What every speech published since the last call, released ones first.
        pub fn take_updates(&mut self) -> Vec<(SpeechId, SpeechUpdate)> {
            let mut updates = std::mem::take(&mut self.released);
            for (id, entry) in &mut self.speeches {
                updates.extend(entry.state.take_updates().into_iter().map(|u| (*id, u)));
            }
            updates
        }

        /// Attribution is stored with the speech, before rejection or interruption can finish it.
        pub(crate) fn attribute_run(&mut self, speech: SpeechId, run: crate::events::RunId) {
            if let Some(entry) = self.speeches.get_mut(&speech) {
                entry.run = Some(run);
            }
        }

        pub(crate) fn belongs_to_run(&self, speech: SpeechId, run: crate::events::RunId) -> bool {
            self.speeches.get(&speech).is_some_and(|entry| entry.run == Some(run))
        }

        pub(crate) fn has_run_work(&self, run: crate::events::RunId) -> bool {
            self.speeches.values().any(|entry| entry.run == Some(run))
        }

        pub fn contains(&self, speech: SpeechId) -> bool {
            self.speeches.contains_key(&speech)
        }

        /// No speech is held, live or winding down.
        pub fn is_empty(&self) -> bool {
            self.speeches.is_empty()
        }

        /// Every speech held, oldest first.
        pub fn speech_ids(&self) -> impl DoubleEndedIterator<Item = SpeechId> + '_ {
            self.speeches.keys().copied()
        }

        /// Every speech held with its state, oldest first.
        pub fn speeches(&self) -> impl DoubleEndedIterator<Item = (SpeechId, &SpeechState)> {
            self.speeches.iter().map(|(id, e)| (*id, &e.state))
        }

        pub fn preemptive_generation(&self) -> Option<SpeechId> {
            self.preemptive_generation.as_ref().map(|(speech, _)| *speech)
        }

        /// `say(add_to_chat_ctx=..)` for a speech still held; `true` for one already released.
        pub fn add_to_chat_ctx(&self, speech: SpeechId) -> bool {
            self.speeches.get(&speech).is_none_or(|e| e.add_to_chat_ctx)
        }

        /// What is left of `min_delay` (`Duration::ZERO` disables the gap) since the last playout.
        fn consecutive_speech_delay(&self, now: Ts, min_delay: Duration) -> Option<Duration> {
            if min_delay.is_zero() {
                return None;
            }
            let elapsed = now.saturating_duration_since(self.last_playout?);
            min_delay.checked_sub(elapsed).filter(|d| !d.is_zero())
        }

        pub fn is_paused(&self) -> bool {
            self.paused.is_some()
        }

        pub fn preemptive_generation_count(&self) -> u32 {
            self.preemptive_generation_count
        }

        /// The current speech has not been interrupted.
        pub fn current_speech_uninterrupted(&self) -> bool {
            let current = self.current_speech().and_then(|c| self.entry(c));
            current.is_some_and(|e| !e.state.interrupted())
        }

        /// No current speech and none chosen next: at most the gap is owed.
        pub fn no_current_speech(&self) -> bool {
            match self.step {
                SchedulingStep::Idle | SchedulingStep::Delaying { next: None, .. } => true,
                SchedulingStep::Delaying { next: Some(_), .. }
                | SchedulingStep::Held(_)
                | SchedulingStep::Current(_) => false,
            }
        }

        /// The next speech, chosen but not yet current (the consecutive-speech gap, or held by the
        /// AMD gate).
        pub fn next_speech(&self) -> Option<SpeechId> {
            match self.step {
                SchedulingStep::Delaying { next: Some(next), .. } | SchedulingStep::Held(next) => {
                    Some(next)
                }
                SchedulingStep::Idle
                | SchedulingStep::Delaying { next: None, .. }
                | SchedulingStep::Current(_) => None,
            }
        }

        /// The queue in pop order.
        pub fn speech_q(&self) -> &VecDeque<SpeechId> {
            &self.speech_q
        }

        /// The speech's entry, holding its state from here to its release.
        pub(super) fn admit(
            &mut self,
            speech: SpeechId,
            state: SpeechState,
            kind: SpeechKind,
            add_to_chat_ctx: bool,
            status: Status,
        ) {
            let entry = Entry { state, kind, add_to_chat_ctx, status, run: None, span: None };
            self.speeches.insert(speech, entry);
        }

        pub(super) fn hold_preemptive_generation(&mut self, speech: SpeechId, preflight: String) {
            self.preemptive_generation = Some((speech, preflight));
            self.preemptive_generation_count += 1;
        }

        pub(super) fn enqueue(&mut self, speech: SpeechId) {
            self.speech_q.push_back(speech);
        }

        pub(crate) fn resume_after_tools(&mut self, speech: SpeechId) {
            if let Some(Status::WaitingForTools(_)) = self.status(speech) {
                self.set_status(speech, Status::Queued);
                self.enqueue(speech);
            }
        }

        /// The owed gap expires where it is read, and the head is authorized, armed behind the
        /// gap, or held while `may_authorize` refuses it.
        /// `min_delay` is the effective `min_consecutive_speech_delay` (the driving agent's, else
        /// the session's), read at each pass.
        pub(super) fn scheduling_pass(
            &mut self,
            now: Ts,
            gap_elapsed: bool,
            min_delay: Duration,
            may_authorize: impl Fn(SpeechId) -> bool,
        ) -> SchedulingPass {
            let mut released = false;
            let candidate = loop {
                let candidate = match self.step {
                    SchedulingStep::Current(_) => {
                        return SchedulingPass { released, next: NextSpeech::Stay };
                    }
                    SchedulingStep::Delaying { .. } if !gap_elapsed => {
                        return SchedulingPass { released, next: NextSpeech::Stay };
                    }
                    // A candidate that finished during the gap: the queue is looked at.
                    SchedulingStep::Delaying { next: None, .. } => {
                        released = true;
                        self.step = SchedulingStep::Idle;
                        continue;
                    }
                    SchedulingStep::Delaying { next: Some(next), .. } => {
                        released = true;
                        next
                    }
                    SchedulingStep::Held(held) => held,
                    SchedulingStep::Idle => match self.speech_q.pop_front() {
                        Some(speech) => speech,
                        None => return SchedulingPass { released, next: NextSpeech::Stay },
                    },
                };
                let live = self.speeches.get(&candidate);
                if live.is_some_and(|e| !e.state.interrupted() && e.status == Status::Queued) {
                    break candidate;
                }
                // Gone, interrupted or discarded while it waited: forget it and look again.
                self.step = SchedulingStep::Idle;
            };
            if let Some(delay) = self.consecutive_speech_delay(now, min_delay) {
                let until = now.saturating_add(delay);
                self.step = SchedulingStep::Delaying { next: Some(candidate) };
                return SchedulingPass { released, next: NextSpeech::Delayed { until } };
            }
            if !may_authorize(candidate) {
                let held = std::mem::replace(&mut self.step, SchedulingStep::Held(candidate));
                let next = match held {
                    SchedulingStep::Held(previous) if previous == candidate => NextSpeech::Stay,
                    _ => NextSpeech::Held(candidate),
                };
                return SchedulingPass { released, next };
            }
            self.step = SchedulingStep::Current(candidate);
            self.set_status(candidate, Status::Current);
            SchedulingPass { released, next: NextSpeech::Authorized(candidate) }
        }

        /// A `Working` speech's next step: back on the queue; refused while closing.
        pub(super) fn requeue(&mut self, speech: SpeechId, closing: bool) -> Requeue {
            let Some(entry) =
                self.speeches.get_mut(&speech).filter(|e| e.status == Status::Working)
            else {
                return Requeue::NotWorking;
            };
            if closing {
                entry.status = Status::Discarded;
                return Requeue::Refused;
            }
            entry.status = Status::Queued;
            self.speech_q.push_back(speech);
            Requeue::Requeued
        }

        /// The speech is over: its entry (and state) go, the current speech and its gap move.
        /// `Some((quiet, turn))`: no current speech and nothing in its tools but what `listens`
        /// exempts (`listening`), and the speech's agent turn, for the caller to end or hand to
        /// its running tools.
        pub(super) fn finish(
            &mut self,
            speech: SpeechId,
            now: Ts,
            listens: impl Fn(SpeechId) -> bool,
        ) -> Option<(bool, Option<telemetry::AgentTurnSpan>)> {
            let mut entry = self.speeches.shift_remove(&speech)?;
            let last = entry.state.take_updates().into_iter().chain([SpeechUpdate::Released]);
            self.released.extend(last.map(|u| (speech, u)));
            self.retiring.insert(speech);
            // A preemptive generation that wound down on its own before the turn committed.
            if self.preemptive_generation.as_ref().is_some_and(|(held, _)| *held == speech) {
                self.preemptive_generation = None;
            }
            self.step = match self.step {
                // The gap measures *end of playout* to start of the next.
                SchedulingStep::Current(current) if current == speech => {
                    self.last_playout = Some(now);
                    SchedulingStep::Idle
                }
                // The gap owed to a finished speech stands for whoever is behind.
                SchedulingStep::Delaying { next: Some(next) } if next == speech => {
                    SchedulingStep::Delaying { next: None }
                }
                SchedulingStep::Held(held) if held == speech => SchedulingStep::Idle,
                step => step,
            };
            let working =
                self.speeches.iter().any(|(id, e)| e.status == Status::Working && !listens(*id));
            let quiet = !working
                && matches!(
                    self.step,
                    SchedulingStep::Idle | SchedulingStep::Delaying { next: None, .. }
                );
            Some((quiet, entry.span))
        }

        /// The agent turn of a speech the queue holds.
        pub(crate) fn agent_turn(
            &mut self,
            speech: SpeechId,
        ) -> Option<&mut telemetry::AgentTurnSpan> {
            self.speeches.get_mut(&speech)?.span.as_mut()
        }

        /// Every agent turn the queue holds.
        pub(crate) fn agent_turns(
            &mut self,
        ) -> impl Iterator<Item = &mut telemetry::AgentTurnSpan> {
            self.speeches.values_mut().filter_map(|e| e.span.as_mut())
        }

        /// The agent turn speech `speech`'s first generation opened, or adopted. Returns it when
        /// the queue no longer holds the speech, for the caller to end.
        pub(crate) fn begin_agent_turn(
            &mut self,
            speech: SpeechId,
            turn: telemetry::AgentTurnSpan,
        ) -> Option<telemetry::AgentTurnSpan> {
            match self.speeches.get_mut(&speech) {
                Some(entry) => entry.span.replace(turn),
                None => Some(turn),
            }
        }

        /// Every agent turn the queue holds, taken for the close.
        pub(crate) fn take_agent_turns(&mut self) -> Vec<telemetry::AgentTurnSpan> {
            self.speeches.values_mut().filter_map(|e| e.span.take()).collect()
        }

        /// A preemptive generation was discarded for a speech this step starts: it continues the
        /// discarded one's turn.
        pub(crate) fn hand_over(&mut self, speech: SpeechId) {
            if self.speeches.get(&speech).is_some_and(|e| e.span.is_some()) {
                self.handover = Some(speech);
            }
        }

        /// The discarded generation's turn, for the speech that answers instead.
        pub(crate) fn take_handover(&mut self) -> Option<telemetry::AgentTurnSpan> {
            let speech = self.handover.take()?;
            self.speeches.get_mut(&speech)?.span.take()
        }

        /// A session event went out: an unclaimed handover lapses, the turn stays the discarded
        /// generation's.
        pub(crate) fn lapse_handover(&mut self) {
            self.handover = None;
        }

        /// One more promise; the close's drain outranks the pause it joins.
        pub(super) fn pause(&mut self, cause: PauseCause) {
            match &mut self.paused {
                Some(pause) => pause.callers.push(cause),
                None => self.paused = Some(Pause { closing: false, callers: vec![cause] }),
            }
        }

        /// Closing owns its drain directly. It has no scheduling-result callback or
        /// resumable caller; the coordinator checks the close phase against live speech.
        pub(super) fn pause_for_close(&mut self) {
            match &mut self.paused {
                Some(pause) => pause.closing = true,
                None => self.paused = Some(Pause { closing: true, callers: Vec::new() }),
            }
        }

        pub(super) fn resume_activity_pause(&mut self) -> Option<Vec<PauseCause>> {
            self.paused.take_if(|pause| !pause.closing).map(|pause| pause.callers)
        }

        pub(super) fn take_pause(&mut self) -> Option<Vec<PauseCause>> {
            self.paused.take().map(|p| p.callers)
        }

        /// The close: an owed next speech freed (`true` when an owed gap was released).
        pub(super) fn close(&mut self) -> bool {
            match self.step {
                SchedulingStep::Delaying { .. } => {
                    self.step = SchedulingStep::Idle;
                    true
                }
                // Nothing is authorized past the close's edge: the held head is let go.
                SchedulingStep::Held(_) => {
                    self.step = SchedulingStep::Idle;
                    false
                }
                SchedulingStep::Idle | SchedulingStep::Current(_) => false,
            }
        }

        /// The pause's callers, once no speech is held.
        pub(super) fn settle_pause(&mut self) -> Vec<PauseCause> {
            let Some(pause) = &mut self.paused else { return Vec::new() };
            if !self.speeches.is_empty() {
                return Vec::new();
            }
            std::mem::take(&mut pause.callers)
        }

        /// The preflight goes; the live preemptive generation, if it still has an entry, is
        /// discarded and returned for its interruption.
        pub(super) fn cancel_preemptive_generation(&mut self) -> Option<SpeechId> {
            self.preflight = None;
            let (speech, _) = self.preemptive_generation.take()?;
            self.entry(speech)?;
            self.set_status(speech, Status::Discarded);
            Some(speech)
        }

        /// The turn committed `committed`: the preemptive generation asked about those words is
        /// queued as its reply, any other discarded. The per-turn retry count starts over.
        pub(super) fn adopt_preemptive_generation(
            &mut self,
            committed: &str,
        ) -> Option<(SpeechId, PreemptiveVerdict)> {
            (self.preemptive_generation_count, self.preflight) = (0, None);
            let (speech, preflight) = self.preemptive_generation.take()?;
            let interrupted = self.entry(speech)?.state.interrupted();
            let verdict = reconcile_preemptive_generation(&preflight, committed, interrupted);
            match verdict {
                PreemptiveVerdict::Reuse => {
                    self.set_status(speech, Status::Queued);
                    self.speech_q.push_back(speech);
                }
                PreemptiveVerdict::Discard(_) => self.set_status(speech, Status::Discarded),
            }
            Some((speech, verdict))
        }

        /// The step was spoken: the current speech is released and becomes `Working` (requeueing
        /// is the way back). No `listening`: tools may still run.
        pub(in crate::agent_session::machine::activity) fn spoken(
            &mut self,
            speech: SpeechId,
            now: Ts,
        ) {
            if self.step != SchedulingStep::Current(speech) {
                return;
            }
            self.step = SchedulingStep::Idle;
            self.last_playout = Some(now);
            self.set_status(speech, Status::Working);
        }

        fn set_status(&mut self, speech: SpeechId, status: Status) {
            if let Some(entry) = self.speeches.get_mut(&speech) {
                entry.status = status;
            }
        }

        /// Debug builds only, at the end of each pass: the state is consistent between wakes.
        pub fn check_invariants(&self, closing: bool) {
            let status = |id: &SpeechId| self.speeches.get(id).map(|e| e.status);
            let preemptive = self.speeches.iter().filter(|(_, e)| e.status == Status::Preemptive);
            debug_assert!(
                preemptive.map(|(id, _)| *id).eq(self.preemptive_generation()),
                "the preemptive generation slot and the Preemptive entries disagree"
            );
            match self.step {
                SchedulingStep::Current(speech) => debug_assert_eq!(
                    status(&speech),
                    Some(Status::Current),
                    "the current speech is not current"
                ),
                SchedulingStep::Delaying { next: Some(next), .. } => debug_assert_eq!(
                    status(&next),
                    Some(Status::Queued),
                    "the next speech {next:?} was released or is not queued"
                ),
                SchedulingStep::Held(held) => debug_assert!(
                    status(&held).is_none_or(|s| s == Status::Queued),
                    "the held speech {held:?} is not queued"
                ),
                SchedulingStep::Delaying { next: None, .. } | SchedulingStep::Idle => {}
            }
            let current = self.speeches.values().filter(|e| e.status == Status::Current).count();
            debug_assert!(current <= 1, "two speeches are current");
            // The queue holds queued speeches (and stale ids of released ones).
            for id in &self.speech_q {
                let s = status(id);
                debug_assert!(s.is_none_or(|s| s == Status::Queued), "{id:?} is queued as {s:?}");
            }
            if closing {
                debug_assert!(
                    self.preemptive_generation.is_none(),
                    "a preemptive generation outlived Closing"
                );
                debug_assert!(self.paused.is_none(), "a pause outlived Closing");
            }
            if self.paused.is_some() {
                debug_assert!(
                    self.preemptive_generation.is_none(),
                    "a preemptive generation outlived a pause"
                );
            }
        }
    }

    /// What a scheduling pass did: an owed gap expired (`FloorReleased`), then what the next
    /// speech is.
    pub(super) struct SchedulingPass {
        pub(super) released: bool,
        pub(super) next: NextSpeech,
    }

    pub(super) enum NextSpeech {
        /// A current speech, a gap owed, or nothing queued: nothing to authorize.
        Stay,
        /// The gap is owed until `until`.
        Delayed {
            until: Ts,
        },
        /// The gate holds this head; it stays chosen.
        Held(SpeechId),
        Authorized(SpeechId),
    }

    pub(super) enum Requeue {
        NotWorking,
        /// Closing: discarded, to be refused.
        Refused,
        Requeued,
    }
}

/// 48 bits, `speech_<12 hex>` on the wire as in v1 (`types::ids`), so two sessions
/// writing one thread never mint the same speech. Not ordered by creation: what needs creation
/// order keeps its own sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpeechId(pub u64);

impl SpeechId {
    /// The session's `n`th speech under `seed`, the random value its runtime drew (the core draws
    /// none). An odd step makes `n -> id` one-to-one over 48 bits: a session's ids never repeat.
    pub fn nth(seed: u64, n: u64) -> SpeechId {
        SpeechId(lk_agents_abi::types::ids::nth(seed, n))
    }
}

/// Priority and `user_initiated` derive from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, lk_agents_abi::Vocabulary)]
pub enum SpeechKind {
    TurnReply,
    Say,
    GenerateReply,
    /// A speculative reply on a preflight transcript, **not queued** until the turn adopts it.
    Preemptive,
    Realtime,
}

impl SpeechKind {
    /// `SpeechCreatedEvent.source`: only `say()` is `say`; everything else is `generate_reply`.
    pub const fn source(self) -> SpeechSource {
        match self {
            SpeechKind::Say => SpeechSource::Say,
            SpeechKind::TurnReply
            | SpeechKind::GenerateReply
            | SpeechKind::Preemptive
            | SpeechKind::Realtime => SpeechSource::GenerateReply,
        }
    }

    /// The host asked for this one by name (`say`, `generate_reply`), so an open run owns it.
    pub const fn voice_run(self) -> VoiceRunParticipation {
        match self {
            SpeechKind::Say | SpeechKind::GenerateReply => VoiceRunParticipation::Joins,
            SpeechKind::TurnReply | SpeechKind::Preemptive | SpeechKind::Realtime => {
                VoiceRunParticipation::Outside
            }
        }
    }

    /// A preemptive generation must not be authorised before the turn commits.
    pub const fn scheduled(self) -> bool {
        match self {
            SpeechKind::Preemptive => false,
            SpeechKind::TurnReply
            | SpeechKind::Say
            | SpeechKind::GenerateReply
            | SpeechKind::Realtime => true,
        }
    }
}

/// Whether a speech extends the explicit voice run open when it starts. Internal expert and
/// filler presentation stays outside unless its parent speech belongs to that run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceRunParticipation {
    Joins,
    Outside,
}

/// Either way the speech is force-interrupted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error, lk_agents_abi::Vocabulary)]
pub enum Rejected {
    /// Scheduling is paused (draining).
    #[error(
        "cannot schedule new speech, the speech scheduling is draining/pausing, the speech will be cancelled"
    )]
    Draining,
    /// The session is closing: logged, not raised.
    #[error(
        "attempting to schedule a new SpeechHandle, but the speech_scheduler is not running, the speech will be cancelled"
    )]
    Stopped,
}

/// A handoff lifts only its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseCause {
    Handoff,
    /// The host's `drain()`: nothing new is scheduled, lifted by the agent that replaces it.
    Drain,
}

/// Why no preemptive generation is started, so a trace names the guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, lk_agents_abi::Vocabulary)]
pub enum PreemptiveRefusal {
    Disabled,
    Realtime,
    SchedulingPaused,
    AgentSpeaking,
    RetriesExhausted,
    TooLong,
    ManualTurn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, lk_agents_abi::Vocabulary)]
pub enum PreemptiveDiscard {
    /// The committed words are not the words the model was asked about.
    WordDelta,
    Interrupted,
    /// A newer preflight asked again; the older preemptive generation is not raced, it is replaced.
    Superseded,
    /// The turn the preemptive generation was for went away without a reply, or the preemptive
    /// generation's request failed.
    TurnAbandoned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreemptiveVerdict {
    /// The model was asked the question the turn ended up committing: queue the parked reply.
    Reuse,
    Discard(PreemptiveDiscard),
}

/// Word-level equivalence: case folded, punctuation ignored, whitespace normalised.
pub fn same_words(a: &str, b: &str) -> bool {
    words(a).eq(words(b))
}

fn words(s: &str) -> impl Iterator<Item = String> + '_ {
    s.split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(char::to_lowercase)
                .collect::<String>()
        })
        .filter(|w| !w.is_empty())
}

/// Interrupted wins over the words.
pub fn reconcile_preemptive_generation(
    preflight: &str,
    committed: &str,
    interrupted: bool,
) -> PreemptiveVerdict {
    if interrupted {
        return PreemptiveVerdict::Discard(PreemptiveDiscard::Interrupted);
    }
    if !same_words(preflight, committed) {
        return PreemptiveVerdict::Discard(PreemptiveDiscard::WordDelta);
    }
    PreemptiveVerdict::Reuse
}

impl VoiceDriver {
    /// Every speech is born here: announced, recorded, then queued, held as the preemptive
    /// generation, or refused (journalled, force-interrupted, `false`).
    #[allow(
        clippy::too_many_arguments,
        reason = "Keep the operation’s existing explicit arguments"
    )]
    pub(crate) fn schedule_speech(
        &mut self,
        now: Ts,
        speech: SpeechId,
        state: SpeechState,
        kind: SpeechKind,
        add_to_chat_ctx: bool,
        host_asked: bool,
        voice_run: VoiceRunParticipation,
        pending_tools: Option<SpeechId>,
    ) -> bool {
        // Only a generation the realtime server started on its own is not user-initiated.
        let user_initiated = kind != SpeechKind::Realtime || host_asked;
        self.publish_event(SessionEvent::SpeechCreated { speech, kind, user_initiated });
        self.record_trace(SpeechStep::ReplyCreated { speech });
        // A preemptive generation's preflight is taken before the previous preemptive generation is
        // discarded, which clears it.
        let preflight = if kind == SpeechKind::Preemptive {
            self.activity.speech_scheduler.preflight.take()
        } else {
            None
        };
        // Closing first, so a forced request into a closing session is still `Stopped`. `Closing`
        // and a pause discard the preemptive generation, so a preemptive generation behind them is
        // refused too.
        let rejected =
            match (self.session.closing_past_edge(), self.activity.speech_scheduler.is_paused()) {
                (true, _) => Some(Rejected::Stopped),
                (false, true) => Some(Rejected::Draining),
                (false, false) => None,
            };
        let status = match (rejected, kind) {
            (Some(_), _) => Status::Discarded,
            (None, SpeechKind::Preemptive) => Status::Preemptive,
            (None, _) => pending_tools.map_or(Status::Queued, Status::WaitingForTools),
        };
        if status == Status::Preemptive {
            // Asking again supersedes the previous preemptive generation rather than racing it.
            self.cancel_preemptive_generation(now, PreemptiveDiscard::Superseded);
        }
        let created =
            crate::amd::SpeechObservation::Created { kind, add_to_chat_ctx, playing: false };
        self.observe_speech(speech, created);
        let s = &mut self.activity.speech_scheduler;
        s.admit(speech, state, kind, add_to_chat_ctx, status);
        if voice_run == VoiceRunParticipation::Joins
            && let Some(run) = self.session.runs.current()
        {
            s.attribute_run(speech, run.id);
            self.session.runs.participated();
        }
        match rejected {
            Some(reason) => self.reject_speech(now, speech, reason),
            None if status == Status::Preemptive => {
                s.hold_preemptive_generation(speech, preflight.unwrap_or_default())
            }
            None if status == Status::Queued => s.enqueue(speech),
            None => {}
        }
        rejected.is_none()
    }

    /// A refused speech is still interrupted (forced), or its eager task parks in
    /// `wait_for_authorization` forever: `Closing` past the close, else `ScheduleRejected`.
    fn reject_speech(&mut self, now: Ts, speech: SpeechId, reason: Rejected) {
        self.record_trace(SpeechStep::ScheduleRejected { speech, reason });
        let cause = match reason {
            Rejected::Stopped => InterruptCause::Closing,
            Rejected::Draining => InterruptCause::ScheduleRejected,
        };
        self.force_interrupt_speech(now, speech, cause);
        // The server keeps generating a cancelled realtime turn until told.
        if self.activity.realtime().is_some() {
            self.realtime_interrupt(cause);
        }
        // Born past the close's edge: released here, since the loop may stop first.
        if reason == Rejected::Stopped {
            self.record_trace(CloseStep::Performed(CloseAct::Released { speech }));
            self.release_speech(now, speech);
        }
    }

    /// One scheduling pass per cycle, so `Authorized` lands next to the steps that led to it;
    /// then the turn machine's `PreemptiveGeneration` asks.
    pub(crate) fn advance_scheduling(&mut self, now: Ts) {
        self.run_scheduling_pass(now);
        self.activity.speech_scheduler.check_invariants(self.session.closing_past_edge());
    }

    /// Due interruption watchdogs, then the current speech. A watchdog due in the instant another
    /// timer fires goes off in that timer's pass.
    fn run_scheduling_pass(&mut self, now: Ts) {
        let watchdog = |t| matches!(t, Timer::InterruptionTimeout(_));
        while let Some(Timer::InterruptionTimeout(speech)) = self.pop_due(now, watchdog) {
            self.record_trace(SpeechStep::WatchdogCleared { speech });
            // `SpeechHandle._cancel`: cancel, mark done and release, since the aborted task will
            // never report `Done`.
            if let Some(state) = self.activity.speech_scheduler.speech_mut(speech)
                && state.take_interruption_timeout()
            {
                state.mark_done(None);
                self.record_effect(crate::agent_session::effects::VoiceEffect::CancelSpeech(
                    speech,
                ));
                self.record_trace(InterruptStep::InterruptionTimedOut { speech });
                if self.session.closing.is_none() {
                    self.end_live_tools(now, speech);
                }
                self.release_speech(now, speech);
            } else if self.activity.outliving_tools.contains(&speech) {
                // Released at its interruption, its tools still running: cancelled as above.
                self.record_effect(crate::agent_session::effects::VoiceEffect::CancelSpeech(
                    speech,
                ));
                self.record_trace(InterruptStep::InterruptionTimedOut { speech });
                self.end_live_tools(now, speech);
                self.outliving_reply_ended(speech);
                // Its tasks are cancelled: a turn they never report releases the partition.
                self.storage_speech_released(now, speech);
            }
        }
        if self.session.closing_past_edge() {
            return;
        }
        let gap_elapsed = self.pop_due(now, |t| t == Timer::ConsecutiveSpeechDelay).is_some();
        let min_delay = self.session.config.effective.speech.min_consecutive_speech_delay();
        let gate = &self.activity.gate;
        let may_authorize = |speech| gate.as_ref().is_none_or(|gate| gate.authorizes(speech));
        let SchedulingPass { released, next } = self.activity.speech_scheduler.scheduling_pass(
            now,
            gap_elapsed,
            min_delay,
            may_authorize,
        );
        if released {
            self.record_trace(SpeechStep::FloorReleased);
        }
        let candidate = match next {
            NextSpeech::Stay => return,
            NextSpeech::Delayed { until } => {
                self.set_deadline(Timer::ConsecutiveSpeechDelay, until);
                return self.record_trace(SpeechStep::FloorArmed { until });
            }
            NextSpeech::Held(speech) => return self.record_trace(SpeechStep::HeadHeld { speech }),
            NextSpeech::Authorized(candidate) => candidate,
        };
        let Some(state) = self.activity.speech_scheduler.speech_mut(candidate) else {
            return;
        };
        state.authorize_generation();
        if let Some(turn) = self.activity.speech_scheduler.agent_turn(candidate) {
            turn.authorized(now);
        }
        // Whoever was paused has lost the floor to this speech, or is this speech: either way the
        // sink plays again. A pause left on a speech that ended under it would hold every later
        // speech's audio until the close.
        if let Some(paused) = self.activity.paused_speech.paused_handle() {
            self.release_paused_speech(paused);
        }
        self.record_trace(SpeechStep::Authorized { speech: candidate });
        self.activity.launching.insert(candidate);
        self.realtime_authorized(now, candidate);
    }

    /// The reply's tools are done and it has a next step: a `Working` speech goes back on the
    /// queue behind whatever was queued since (any other is left alone); closing refuses it.
    pub(super) fn requeue_speech(&mut self, now: Ts, speech: SpeechId) {
        let closing = self.session.closing_past_edge();
        match self.activity.speech_scheduler.requeue(speech, closing) {
            Requeue::NotWorking => {}
            Requeue::Refused => self.reject_speech(now, speech, Rejected::Stopped),
            // The step boundary ends the interruption's watchdog too.
            Requeue::Requeued => {
                if self.clear_deadline_if_set(Timer::InterruptionTimeout(speech)) {
                    self.record_trace(SpeechStep::WatchdogCleared { speech });
                }
            }
        }
    }

    /// The speech is over (`Done`, `Failed` or the watchdog): the current speech and its gap, then
    /// `listening` when nothing speaks and nothing is in its tools. A speech awaiting a VoiceTask
    /// waits on the person, through the task: it does not hold the agent in `thinking`, as in
    /// [`Self::tools_running_elsewhere`].
    pub(super) fn speech_finished(&mut self, now: Ts, speech: SpeechId) {
        let tasks = &self.activity.voice_tasks;
        let Some((quiet, turn)) =
            self.activity.speech_scheduler.finish(speech, now, |id| tasks.awaits(id))
        else {
            return;
        };
        if let Some(turn) = turn {
            self.agent_turn_released(turn);
        }
        if self.clear_deadline_if_set(Timer::InterruptionTimeout(speech)) {
            self.record_trace(SpeechStep::WatchdogCleared { speech });
        }
        // A self-replying realtime model is still composing the reply its tools asked for: the
        // agent stays `thinking`.
        if quiet
            && !self.activity.realtime_activity().is_some_and(|rt| rt.state.auto_reply_expected())
        {
            self.set_agent_state(now, AgentState::Listening);
        }
        self.settle_scheduling_pause();
        if self.activity.speech_scheduler.is_empty() {
            self.defer_callback(VoiceCallback::SpeechesSettled);
        }
    }

    /// New speech is refused (tool replies excepted) and queued speech still plays; the caller is
    /// answered once nothing outstanding remains. A closing session refuses it.
    pub(crate) fn pause_scheduling(&mut self, now: Ts, cause: PauseCause) {
        self.record_trace(SpeechStep::SchedulingPaused);
        if self.session.closing_past_edge() {
            return self.refuse_scheduling_pause(vec![cause], PauseRefusal::Closing);
        }
        self.activity.speech_scheduler.pause(cause);
        self.cancel_preemptive_generation(now, PreemptiveDiscard::TurnAbandoned);
        self.settle_scheduling_pause();
    }

    pub(crate) fn pause_scheduling_for_close(&mut self, now: Ts) {
        self.record_trace(SpeechStep::SchedulingPaused);
        self.activity.speech_scheduler.pause_for_close();
        self.cancel_preemptive_generation(now, PreemptiveDiscard::TurnAbandoned);
    }

    /// At the handoff's swap: a preemptive generation for the old agent is discarded, and only
    /// the pause the handoff (or the host's drain) caused is lifted.
    pub(crate) fn resume_scheduling(&mut self, now: Ts) {
        self.cancel_preemptive_generation(now, PreemptiveDiscard::TurnAbandoned);
        if let Some(callers) = self.activity.speech_scheduler.resume_activity_pause() {
            self.refuse_scheduling_pause(callers, PauseRefusal::Handoff);
        }
    }

    /// The close: watchdogs go with their speeches, the current speech is released, a pending
    /// preemptive generation discarded, a drain-waiting pause refused, and nothing is authorized
    /// again.
    pub(crate) fn close_scheduling(&mut self, now: Ts) {
        let speeches: Vec<SpeechId> = self.activity.speech_scheduler.speech_ids().collect();
        for speech in speeches {
            if self.clear_deadline_if_set(Timer::InterruptionTimeout(speech)) {
                self.record_trace(SpeechStep::WatchdogCleared { speech });
            }
        }
        if self.activity.speech_scheduler.close() {
            self.clear_deadline_if_set(Timer::ConsecutiveSpeechDelay);
            self.record_trace(SpeechStep::FloorReleased);
        }
        self.cancel_preemptive_generation(now, PreemptiveDiscard::TurnAbandoned);
        if let Some(callers) = self.activity.speech_scheduler.take_pause() {
            self.refuse_scheduling_pause(callers, PauseRefusal::Closing);
        }
    }

    pub(crate) fn cancel_preemptive_generation(&mut self, now: Ts, reason: PreemptiveDiscard) {
        if let Some(speech) = self.activity.speech_scheduler.cancel_preemptive_generation() {
            self.discard_preemptive_generation(now, speech, reason);
        }
    }

    /// The turn committed: a preemptive generation asked about the committed words is its reply and
    /// is queued; any other is discarded. The per-turn retry count starts over.
    pub(super) fn adopt_preemptive_generation(
        &mut self,
        now: Ts,
        committed: &str,
    ) -> Option<SpeechId> {
        let (speech, verdict) =
            self.activity.speech_scheduler.adopt_preemptive_generation(committed)?;
        match verdict {
            // Adopted by construction: a pause and `Closing` discard the preemptive generation
            // first.
            PreemptiveVerdict::Reuse => {
                if let Some(state) = self.activity.speech_scheduler.speech_mut(speech) {
                    state.mark_scheduled();
                }
                if let Some(turn) = self.activity.speech_scheduler.agent_turn(speech) {
                    turn.scheduled(now);
                }
                self.record_trace(TurnStep::PreemptiveReconciled { speech, verdict });
                Some(speech)
            }
            PreemptiveVerdict::Discard(reason) => {
                self.discard_preemptive_generation(now, speech, reason);
                None
            }
        }
    }

    /// A superseded preemptive generation must be interrupted, or it parks forever holding its LLM
    /// stream.
    fn discard_preemptive_generation(
        &mut self,
        now: Ts,
        speech: SpeechId,
        reason: PreemptiveDiscard,
    ) {
        let verdict = PreemptiveVerdict::Discard(reason);
        self.record_trace(TurnStep::PreemptiveReconciled { speech, verdict });
        // Discarded for the speech that answers instead (a newer attempt, the turn's reply):
        // that speech continues its turn.
        if reason != PreemptiveDiscard::TurnAbandoned {
            self.activity.speech_scheduler.hand_over(speech);
        }
        self.force_interrupt_speech(now, speech, InterruptCause::Superseded);
    }
}

/// A pause that can no longer complete truthfully: its callers are refused and the journal has
/// the reason.
impl VoiceDriver {
    fn refuse_scheduling_pause(&mut self, callers: Vec<PauseCause>, cause: PauseRefusal) {
        for caller in callers {
            self.defer_callback(VoiceCallback::SchedulingDrainFinished(
                caller,
                PauseResult::Refused,
            ));
            self.record_trace(SpeechStep::SchedulingPauseRefused { cause });
        }
    }

    pub(crate) fn settle_scheduling_pause(&mut self) {
        for cause in self.activity.speech_scheduler.settle_pause() {
            self.defer_callback(VoiceCallback::SchedulingDrainFinished(
                cause,
                PauseResult::Settled,
            ));
            self.record_trace(SpeechStep::SchedulingPauseSettled);
        }
    }
}

impl super::AgentActivity {
    pub(crate) fn current_speech(&self) -> Option<(SpeechId, &SpeechState)> {
        let scheduling = &self.speech_scheduler;
        scheduling.current_speech().and_then(|id| Some((id, scheduling.speech(id)?)))
    }

    pub(crate) fn is_realtime_speech(&self, speech: SpeechId) -> bool {
        self.speech_scheduler.kind(speech) == Some(SpeechKind::Realtime)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Catches: speeches held by id, so "the newest reply" a late final makes again was the one
    /// with the largest id, and a correction cut an older turn's reply still waiting on its tool.
    #[test]
    fn speeches_are_held_oldest_first_whatever_their_ids() {
        let mut scheduler = SpeechScheduler::new();
        for id in [9, 3, 7] {
            let state = SpeechState::new(true);
            scheduler.admit(SpeechId(id), state, SpeechKind::TurnReply, true, Status::Queued);
        }
        let held: Vec<u64> = scheduler.speeches().map(|(id, _)| id.0).collect();
        assert_eq!(held, [9, 3, 7]);
    }
}
