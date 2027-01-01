//! Coordinates persistence receipts for the session's conversation.
//!
//! Receives speech starts, delivered prefixes, step/turn outcomes and typed storage answers.
//! Produces acquire/checkpoint/commit/abort effects; performs no database I/O. The storage
//! layer acquires and reconciles the partition before the next model read is released.
//! A save carries concrete conversation items, not an instruction to infer a user turn.
//! Stable item IDs identify revisions; speech IDs correlate requests, while the store owns
//! database runs and may bind overlapping speeches to one run.
//!
//! A turn's durable points are its acquire, each tool's intent and result, the speech the person
//! heard and its commit. A tool's checkpoint precedes the step it protects: its execution, or the
//! model call that reads its result. Heard speech is saved once its oldest unsaved part is
//! [`HEARD_SPEECH_SAVE_WINDOW`] old; its final delivery and an interruption's cut ride the
//! commit. A commit waits for outstanding checkpoints; only its receipt marks the included edits
//! saved. Floor release may precede tools and persistence: those outcomes still belong to their
//! original speech. Close and task death must resolve outstanding operations rather than leave
//! an orphaned waiter.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use lk_agents_abi::errors::ProviderError;
use lk_agents_abi::storage::StorageError;
use lk_agents_abi::voice::store::VoiceHistory;
use lk_agents_abi::{ChatItem, Ts};
use lk_agents_core::agent_run::AgentRunEffect;

use super::VoiceDriver;
use super::effects::{Timer, VoiceEffect};
use super::machine::StorageRequest;
use crate::agent_session::machine::activity::scheduling::SpeechId;
use crate::generation::TurnOutcome;

mod progress;

// Storage receipts precede model reads and reply settlement.

/// How long a speech that ended without reporting its turn (its tasks aborted by the
/// interruption watchdog or `cancel_tasks`) may still report it before its partition is released.
pub(crate) const PARTITION_RELEASE_BOUND: Duration = Duration::from_secs(30);

/// Heard speech is durable within this long of being heard: a crash mid-reply loses at most
/// this much of what the person heard.
pub(crate) const HEARD_SPEECH_SAVE_WINDOW: Duration = Duration::from_secs(5);

/// A started speech's turn in the thread. A speech waits on its storage only through its
/// [`Save`], whose every request is answered exactly once (success, failure, or the death of
/// the task that carried it): no answer, and no failure, can leave the speech waiting.
struct Turn {
    speech: SpeechId,
    save: Save,
}

/// Checkpoints in flight, each with the reply's next step when it waits on that receipt.
type Checkpoints = BTreeMap<u64, Option<AgentRunEffect>>;

/// Where a turn's save stands. The reply's report of how its turn ends and the store's answers
/// may arrive in either order; this one state holds both.
enum Save {
    /// The partition is being taken: the words heard so far and the reply's next steps wait for
    /// it, as nothing can be saved before.
    Taking { held: Vec<AgentRunEffect> },
    /// The reply runs; its checkpoints are in flight.
    Running { checkpoints: Checkpoints },
    /// The reply reported how its turn ends; the save is asked once its checkpoints are answered.
    Reported { end: TurnEnd, checkpoints: Checkpoints },
    /// The commit or abort is asked, carrying the record's edits up to `edits`: its answer ends
    /// the turn.
    Asked { end: TurnEnd, edits: u64 },
}

/// How a turn ends in the thread, and what its answer tells the speech.
enum TurnEnd {
    /// Committed, then the speech ends with its reply's outcome.
    Commit { outcome: Box<TurnOutcome>, interrupted: bool },
    /// The reply failed: what was accepted before it (the person's words) is committed all the
    /// same, then the speech ends with the failure.
    Abort { error: Box<ProviderError> },
    /// Abandoned; the speech already ended without reporting its turn.
    AbortEnded,
}

/// Which save a turn asks.
enum TurnSave {
    Commit,
    Abort,
}

impl Save {
    /// A reported turn whose checkpoints are all answered asks its save, carrying `edits`.
    fn ask(self, edits: u64) -> (Save, Option<TurnSave>) {
        match self {
            Save::Reported { end, checkpoints } if checkpoints.is_empty() => {
                let save = match end {
                    TurnEnd::Commit { .. } | TurnEnd::Abort { .. } => TurnSave::Commit,
                    TurnEnd::AbortEnded => TurnSave::Abort,
                };
                (Save::Asked { end, edits }, Some(save))
            }
            save => (save, None),
        }
    }
}

impl TurnEnd {
    /// The speech has had its end: the save's answer only frees the partition.
    fn told(&self) -> bool {
        matches!(self, TurnEnd::AbortEnded)
    }
}

#[derive(Default)]
pub(crate) struct StorageTurns {
    pub enabled: bool,
    stored: Vec<ChatItem>,
    revision: (i64, u64),
    /// Identity from the native storage receipt, used when reporting a late edit conflict.
    partition_key: Option<String>,
    /// Rows still equal to this store's acknowledged writes, not a general overwrite grant.
    own_writes: BTreeSet<String>,
    next_checkpoint: u64,
    next_turn: u64,
    /// Each started speech's turn until its save is answered, numbered in the order the speeches
    /// started: their order in the thread.
    turns: BTreeMap<u64, Turn>,
    /// Each turn's message heard so far.
    progress: BTreeMap<u64, lk_agents_abi::ChatMessage>,
    /// When each speech's oldest heard but unsaved words were heard.
    progress_unsaved: BTreeMap<SpeechId, Ts>,
    conversation: progress::ConversationSaves,
}

impl StorageTurns {
    pub(super) fn new(enabled: bool, stored: Vec<ChatItem>) -> Self {
        Self { enabled, stored, ..Default::default() }
    }

    pub(crate) fn capture(&self, items: Vec<ChatItem>) -> VoiceHistory {
        VoiceHistory {
            items,
            stored: self.stored.clone(),
            revision: self.revision,
            partition_key: self.partition_key.clone(),
            own_writes: self.own_writes.clone(),
        }
    }

    fn turn_of(&self, speech: SpeechId) -> Option<u64> {
        self.turns.iter().find(|(_, turn)| turn.speech == speech).map(|(n, _)| *n)
    }

    /// Progress and terminal snapshots share one session-wide submission order.
    fn next_sequence(&mut self) -> u64 {
        let sequence = self.next_checkpoint;
        self.next_checkpoint = sequence.checked_add(1).expect("save sequences fit u64");
        sequence
    }

    /// The speech has not reported how its turn ends.
    fn unreported(&self, speech: SpeechId) -> bool {
        self.turn_of(speech).is_some_and(|n| {
            matches!(self.turns[&n].save, Save::Taking { .. } | Save::Running { .. })
        })
    }

    fn running(&mut self, speech: SpeechId) -> Option<&mut Checkpoints> {
        let n = self.turn_of(speech)?;
        match &mut self.turns.get_mut(&n)?.save {
            Save::Running { checkpoints } => Some(checkpoints),
            _ => None,
        }
    }

    /// The turn's save was answered or failed: it is forgotten with what is keyed by it.
    fn remove(&mut self, n: u64) -> Option<Turn> {
        let turn = self.turns.remove(&n)?;
        self.progress.remove(&n);
        self.progress_unsaved.remove(&turn.speech);
        Some(turn)
    }
}

impl VoiceDriver {
    pub(crate) fn checkpoint_reply_effect(&mut self, speech: SpeechId, effect: AgentRunEffect) {
        self.checkpoint_speech(speech, Some(effect));
    }

    /// The person heard more of `speech`: saved once the oldest unsaved words are
    /// [`HEARD_SPEECH_SAVE_WINDOW`] old, or sooner with another checkpoint.
    pub(crate) fn storage_progress(&mut self, speech: SpeechId, item: lk_agents_abi::ChatMessage) {
        let now = self.step.now;
        let storage = &mut self.session.storage;
        if let Some(n) = storage.turn_of(speech)
            && storage.unreported(speech)
        {
            storage.progress.insert(n, item);
            if let std::collections::btree_map::Entry::Vacant(unsaved) =
                storage.progress_unsaved.entry(speech)
            {
                unsaved.insert(now);
                let due = now.saturating_add(HEARD_SPEECH_SAVE_WINDOW);
                self.set_deadline(Timer::HeardSpeechDue(speech), due);
            }
            self.flush_progress(speech);
        }
    }

    /// The heard words' window passed.
    pub(crate) fn heard_speech_due(&mut self, speech: SpeechId) {
        self.flush_progress(speech);
    }

    /// One progress checkpoint at a time, once the heard words are due: the latest words go
    /// once the last checkpoint is answered.
    fn flush_progress(&mut self, speech: SpeechId) {
        let now = self.step.now;
        let storage = &mut self.session.storage;
        let due = storage
            .progress_unsaved
            .get(&speech)
            .is_some_and(|heard| now >= heard.saturating_add(HEARD_SPEECH_SAVE_WINDOW));
        if due && storage.running(speech).is_some_and(|checkpoints| checkpoints.is_empty()) {
            self.checkpoint_speech(speech, None);
        }
    }

    /// The heard words' window passes for `speech`, as its timer fires.
    #[cfg(test)]
    pub(crate) fn heard_speech_window_passes(&mut self, speech: SpeechId) {
        self.step.now = self.step.now.saturating_add(HEARD_SPEECH_SAVE_WINDOW);
        self.heard_speech_due(speech);
    }

    /// Nothing heard is left unsaved for `speech`.
    fn progress_saved(&mut self, speech: SpeechId) {
        if self.session.storage.progress_unsaved.remove(&speech).is_some() {
            self.clear_deadline_if_set(Timer::HeardSpeechDue(speech));
        }
    }

    pub(crate) fn storage_step_spoken(&mut self, speech: SpeechId) {
        let storage = &mut self.session.storage;
        if let Some(n) = storage.turn_of(speech) {
            storage.progress.remove(&n);
        }
        self.progress_saved(speech);
    }

    /// Saves the conversation so far for a running turn; `effect`, the reply's next step, runs
    /// once the checkpoint is answered. A turn still taking the partition holds the step until
    /// it is taken; one that has nothing left to save hands it on at once, as does a model call
    /// with no tool result to protect.
    fn checkpoint_speech(&mut self, speech: SpeechId, effect: Option<AgentRunEffect>) {
        let storage = &mut self.session.storage;
        if let Some(n) = storage.turn_of(speech)
            && let Save::Taking { held } = &mut storage.turns.get_mut(&n).expect("held").save
        {
            held.extend(effect);
            return;
        }
        if storage.running(speech).is_none()
            || effect.as_ref().is_some_and(|effect| !self.protects_tool_steps(speech, effect))
        {
            return self.hand_on(speech, effect.into_iter().collect());
        }
        self.progress_saved(speech);
        let storage = &mut self.session.storage;
        let checkpoint = storage.next_sequence();
        let checkpoints = storage.running(speech).expect("the save is running");
        checkpoints.insert(checkpoint, effect);
        let history = self.checkpoint_history();
        self.record_effect(VoiceEffect::StorageCheckpoint {
            checkpoint,
            speech,
            agent: self.activity.agent_name().to_owned(),
            history,
        });
    }

    /// A tool's execution needs its intent saved, and a model call the tool results it reads;
    /// a turn's first model call reads none.
    fn protects_tool_steps(&self, speech: SpeechId, effect: &AgentRunEffect) -> bool {
        match effect {
            AgentRunEffect::PlanRequest { .. } => self
                .checkpoint_reply_items()
                .filter(|(reply, _)| *reply == speech)
                .flat_map(|(_, items)| items)
                .any(|item| matches!(item, ChatItem::FunctionCallOutput(_))),
            _ => true,
        }
    }

    /// The conversation as the session will hold it with what the turns have in flight: the
    /// words heard so far and the replies' tool records, each where a commit puts it.
    pub fn checkpoint_history(&self) -> VoiceHistory {
        let storage = &self.session.storage;
        let progress = (storage.progress.iter())
            .map(|(n, m)| (ChatItem::Message(m.clone()), storage.turns.get(n).map(|t| t.speech)));
        // Speech text comes from the delivery ledger: AgentRun may already hold generated text
        // that has not been heard; only tool records may lead delivery.
        let replies: Vec<(SpeechId, Vec<ChatItem>)> = self
            .checkpoint_reply_items()
            .map(|(speech, items)| {
                (speech, items.into_iter().filter(|i| i.as_message().is_none()).collect())
            })
            .collect();
        let calls = replies.iter().flat_map(|(speech, items)| {
            (items.iter())
                .filter(|item| !matches!(item, ChatItem::FunctionCallOutput(_)))
                .map(|item| (item.clone(), Some(*speech)))
        });
        let outputs = replies.iter().flat_map(|(speech, items)| {
            items
                .iter()
                .filter(|item| matches!(item, ChatItem::FunctionCallOutput(_)))
                .map(|item| (item.clone(), Some(*speech)))
        });
        // Already committed records retain their canonical revisions. Raw execution results
        // only project items the conversation has not accepted yet.
        let history = self.session.chat_ctx.projected(progress.chain(calls).chain(outputs));
        storage.capture(history)
    }

    /// The store answered one of a turn's requests. A failure ends the turn, and its speech with
    /// the storage error unless it already ended, then closes the call: a bound call does not go
    /// on without its thread.
    pub(crate) fn storage_answered(
        &mut self,
        now: Ts,
        speech: SpeechId,
        request: StorageRequest,
        result: Result<(), StorageError>,
    ) {
        let Some(n) = self.session.storage.turn_of(speech) else { return };
        if let Err(StorageError::Cancelled(_)) = &result
            && request == StorageRequest::Acquire
        {
            // The speech was cut before it took the partition: nothing was taken, nothing is
            // saved, and its reply goes on without its thread.
            // A turn that already reported keeps waiting on its save's answer.
            if matches!(self.session.storage.turns[&n].save, Save::Taking { .. })
                && let Some(Turn { save: Save::Taking { held }, .. }) =
                    self.session.storage.remove(n)
            {
                self.hand_on(speech, held);
            }
            return;
        }
        if let Err(error) = result {
            // A turn whose save is asked ends with that save's answer, which still comes; any
            // other failure ends the turn now.
            let asked = matches!(self.session.storage.turns[&n].save, Save::Asked { .. });
            if asked && !matches!(request, StorageRequest::Commit | StorageRequest::Abort) {
                return self.storage_failed(now, speech, error);
            }
            return self.turn_failed(now, n, error);
        }
        match request {
            StorageRequest::Acquire => {
                let turn = self.session.storage.turns.get_mut(&n).expect("the turn is held");
                if let Save::Taking { held } = &mut turn.save {
                    let held = std::mem::take(held);
                    turn.save = Save::Running { checkpoints: Checkpoints::new() };
                    self.flush_progress(speech);
                    for effect in held {
                        self.checkpoint_speech(speech, Some(effect));
                    }
                }
            }
            StorageRequest::Checkpoint(checkpoint) => {
                let turn = self.session.storage.turns.get_mut(&n).expect("the turn is held");
                let (Save::Running { checkpoints } | Save::Reported { checkpoints, .. }) =
                    &mut turn.save
                else {
                    return;
                };
                let step = checkpoints.remove(&checkpoint).flatten();
                self.hand_on(speech, step.into_iter().collect());
                self.flush_progress(speech);
            }
            StorageRequest::Commit | StorageRequest::Abort => {
                let turn = self.session.storage.remove(n).expect("the turn is held");
                if let Save::Asked { end, edits } = turn.save {
                    // The thread holds what the commit carried.
                    if request == StorageRequest::Commit {
                        self.session.chat_ctx.saved(edits);
                    }
                    self.speech_end_saved(now, speech, end);
                }
            }
        }
        self.ask_saves();
    }

    /// The reply's next steps go to the reply, which knows whether its speech was cut: dropped,
    /// the reply would wait on them forever. A closing call starts nothing new; the close ends
    /// its speeches at its bound.
    fn hand_on(&mut self, speech: SpeechId, steps: Vec<AgentRunEffect>) {
        if self.session.closing.is_none() && !steps.is_empty() {
            self.reply_effects_ready(speech, steps);
        }
    }

    /// The speech ends as its turn's save tells it.
    fn speech_end_saved(&mut self, now: Ts, speech: SpeechId, end: TurnEnd) {
        match end {
            TurnEnd::Commit { outcome, interrupted } => {
                self.activity.tools_in_flight.remove(&speech);
                self.finish_reply(now, speech, *outcome, interrupted);
            }
            TurnEnd::Abort { error } => self.generation_failed(now, speech, error),
            TurnEnd::AbortEnded => {}
        }
    }

    fn turn_failed(&mut self, now: Ts, n: u64, error: StorageError) {
        let turn = self.session.storage.remove(n).expect("the turn is held");
        let told = match &turn.save {
            Save::Reported { end, .. } | Save::Asked { end, .. } => end.told(),
            Save::Taking { .. } | Save::Running { .. } => false,
        };
        if !told {
            let failure = ProviderError::Local(error.clone().into());
            self.generation_failed(now, turn.speech, Box::new(failure));
        }
        self.storage_failed(now, turn.speech, error);
        self.ask_saves();
    }

    /// Asks each reported turn's save whose checkpoints are answered.
    fn ask_saves(&mut self) {
        let numbers: Vec<u64> = self.session.storage.turns.keys().copied().collect();
        for n in numbers {
            let turns = &mut self.session.storage.turns;
            let Some(Turn { speech, save }) = turns.remove(&n) else { continue };
            let (save, asked) = save.ask(self.session.chat_ctx.saving());
            turns.insert(n, Turn { speech, save });
            match asked {
                Some(TurnSave::Commit) => {
                    let sequence = self.session.storage.next_sequence();
                    let history = self
                        .session
                        .storage
                        .capture(self.session.chat_ctx.items().cloned().collect());
                    self.record_effect(VoiceEffect::StorageCommit { speech, sequence, history });
                }
                Some(TurnSave::Abort) => self.record_effect(VoiceEffect::StorageAbort(speech)),
                None => {}
            }
        }
    }

    /// The reply reported how its turn ends. A speech with no turn held (its save already failed,
    /// or storage is off) ends at once.
    fn turn_ends(&mut self, now: Ts, speech: SpeechId, end: TurnEnd) {
        let storage = &mut self.session.storage;
        let Some(n) = storage.turn_of(speech) else {
            return self.speech_end_saved(now, speech, end);
        };
        let turn = storage.turns.get_mut(&n).expect("the turn is held");
        // A turn already ended (abandoned at its partition's bound) keeps that end.
        match &mut turn.save {
            Save::Running { checkpoints } => {
                let checkpoints = std::mem::take(checkpoints);
                turn.save = Save::Reported { end, checkpoints };
            }
            // The reply ended before the partition was taken: its held steps go with it.
            Save::Taking { .. } => {
                turn.save = Save::Reported { end, checkpoints: Checkpoints::new() };
            }
            Save::Reported { .. } | Save::Asked { .. } => {}
        }
        self.turn_reported(speech);
        self.storage_step_spoken(speech);
        self.ask_saves();
    }

    pub(crate) fn storage_settle(
        &mut self,
        now: Ts,
        speech: SpeechId,
        outcome: TurnOutcome,
        interrupted: bool,
    ) {
        self.turn_ends(now, speech, TurnEnd::Commit { outcome: Box::new(outcome), interrupted });
    }

    pub(crate) fn storage_abandon(&mut self, now: Ts, speech: SpeechId, error: Box<ProviderError>) {
        self.turn_ends(now, speech, TurnEnd::Abort { error });
    }

    pub(crate) fn storage_reloaded(&mut self, read: Vec<ChatItem>, history: VoiceHistory) {
        if history.revision < self.session.storage.revision {
            return;
        }
        let read_rows: BTreeMap<_, _> = read.iter().map(|item| (item.id(), item)).collect();
        let stored: BTreeMap<_, _> = history.stored.iter().map(|item| (item.id(), item)).collect();
        let same = |left: &ChatItem, right: &ChatItem| {
            use lk_agents_abi::llm::chat_context::protocol::encode_chat_item;
            encode_chat_item(left) == encode_chat_item(right)
        };
        let recovered: BTreeSet<String> = read_rows
            .iter()
            .filter(|&(id, before)| {
                !history.own_writes.contains(*id)
                    && !stored.get(*id).is_some_and(|row| same(before, row))
            })
            .map(|(id, _)| (*id).to_owned())
            .chain(
                stored
                    .iter()
                    .filter(|&(id, row)| {
                        !history.own_writes.contains(*id)
                            && !read_rows.get(*id).is_some_and(|before| same(before, row))
                    })
                    .map(|(id, _)| (*id).to_owned()),
            )
            .collect();
        let changed = match self.session.chat_ctx.reload_transport(
            &read,
            history.items,
            &history.stored,
            &history.own_writes,
            self.activity.agent_name(),
        ) {
            Ok(changed) => changed,
            Err(conflict) => {
                self.publish_event(crate::events::SessionEvent::Diagnostic(
                    crate::events::DiagnosticEvent::warning(
                        crate::events::diagnostics::HISTORY_CONFLICT,
                    )
                    .with("item_ids", conflict.items.join(","))
                    .with("base_revision", self.session.storage.revision.0.to_string())
                    .with("observed_revision", history.revision.0.to_string()),
                ));
                let error = StorageError::VersionConflict {
                    partition_key: history
                        .partition_key
                        .or_else(|| self.session.storage.partition_key.clone())
                        .unwrap_or_default(),
                    expected: self.session.storage.revision.0,
                };
                // Keep both the local intent and its original base. No later capture can
                // relabel that edit as one accepted after the unread foreign revision.
                self.conversation_state_failed(self.step.now, error);
                return;
            }
        };
        self.session.storage.revision = history.revision;
        self.session.storage.stored = history.stored;
        self.session.storage.partition_key = history.partition_key;
        self.session.storage.own_writes = history.own_writes;
        if !recovered.is_empty() {
            self.publish_event(crate::events::SessionEvent::Diagnostic(
                crate::events::DiagnosticEvent::info(crate::events::diagnostics::HISTORY_REBASED)
                    .with("item_ids", recovered.into_iter().collect::<Vec<_>>().join(","))
                    .with("revision", history.revision.0.to_string()),
            ));
        }
        if changed {
            let agent = self.activity.agent_name().to_owned();
            self.local_history_observed(&agent);
            self.publish_history();
        }
    }

    /// A started speech takes the partition: it holds it until its turn's save is answered.
    pub(crate) fn storage_started(&mut self, speech: SpeechId) {
        let storage = &mut self.session.storage;
        if storage.enabled && storage.turn_of(speech).is_none() {
            storage.next_turn += 1;
            let save = Save::Taking { held: Vec::new() };
            storage.turns.insert(storage.next_turn, Turn { speech, save });
        }
    }

    /// The speech's tasks reported its turn, its save unanswered: only that answer ends it, so no
    /// interruption watchdog is armed for it.
    pub(crate) fn storage_awaits_save(&self, speech: SpeechId) -> bool {
        let storage = &self.session.storage;
        storage.turn_of(speech).is_some() && !storage.unreported(speech)
    }

    /// The speech's tasks reported its turn: the interruption watchdog, there for tasks that never
    /// report, no longer ends it: its save's answer does.
    fn turn_reported(&mut self, speech: SpeechId) {
        self.clear_deadline_if_set(Timer::PartitionRelease(speech));
        if self.clear_deadline_if_set(Timer::InterruptionTimeout(speech)) {
            self.record_trace(crate::trace::SpeechStep::WatchdogCleared { speech });
        }
    }

    /// The speech left the loop: one that never reported its turn releases the partition within
    /// [`PARTITION_RELEASE_BOUND`]. Not while its tools still run: they report it.
    pub(crate) fn storage_speech_released(&mut self, now: Ts, speech: SpeechId) {
        if self.session.storage.unreported(speech)
            && !self.activity.outliving_tools.contains(&speech)
        {
            self.set_deadline(
                Timer::PartitionRelease(speech),
                now.saturating_add(PARTITION_RELEASE_BOUND),
            );
        }
    }

    /// The bound passed with the turn still unreported: it is abandoned.
    pub(crate) fn partition_release_due(&mut self, speech: SpeechId) {
        let storage = &mut self.session.storage;
        let Some(n) = storage.turn_of(speech) else { return };
        let turn = storage.turns.get_mut(&n).expect("the turn is held");
        let checkpoints = match &mut turn.save {
            Save::Taking { .. } => Checkpoints::new(),
            Save::Running { checkpoints } => std::mem::take(checkpoints),
            Save::Reported { .. } | Save::Asked { .. } => return,
        };
        turn.save = Save::Reported { end: TurnEnd::AbortEnded, checkpoints };
        self.ask_saves();
    }

    /// A bound call cannot continue making effects after it loses durable ownership.
    pub(crate) fn storage_lost(&mut self, now: Ts, speech: SpeechId) {
        if self.session.storage.enabled {
            self.record_trace(crate::trace::SpeechStep::PartitionLost { speech });
            let lost = StorageError::LeaseLost("the voice partition lease was lost".into());
            self.storage_failed(now, speech, lost);
        }
    }

    /// The bound call closes with the storage error. Each turn still waits only on answers its
    /// store owes it, which still come.
    fn storage_failed(&mut self, now: Ts, speech: SpeechId, error: StorageError) {
        let event = crate::events::ErrorEvent::provider(
            lk_agents_abi::voice::events::ErrorSource::Storage,
            false,
            ProviderError::Local(error.into()),
            Some(speech),
        );
        self.begin_closing(
            now,
            super::commands::Close {
                reason: lk_agents_abi::voice::events::CloseReason::Error,
                drain: false,
                error: Some(event),
            },
        );
    }
}

#[cfg(test)]
#[path = "storage_tests.rs"]
mod tests;
