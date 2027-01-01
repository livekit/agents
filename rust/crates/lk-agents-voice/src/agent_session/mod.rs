use crate::agent_session::effects::VoiceEffect;
use crate::agent_session::machine::activity::DriverConfig;
use crate::agent_session::machine::activity::scheduling::SpeechId;
use lk_agents_abi::resources::{AudioOutputRef, ResourceId, TranscriptionOutputRef};
use lk_agents_abi::voice::events::AgentState;
use lk_agents_abi::voice::io::AudioOutputCapabilities;
use lk_agents_abi::{Maybe, Ts};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

pub(crate) mod agent_user_state;
pub(crate) mod closing;
pub mod commands;
pub mod effects;
pub mod host_events;
pub mod lifecycle;
pub mod machine;
pub mod options;
mod report;
pub mod room;
mod spans;
pub(crate) mod storage;
pub mod time;
pub mod video_sampler;

// The paths the activity files, the fuzz harness and the napi binding name the session's items by.
pub(crate) use agent_user_state::AgentUserState;
pub(crate) use closing::{ClosePhase, Closing};
pub use commands::*;
pub use host_events::*;
pub use machine::activity::local_input::LocalInputDelivery;
pub use machine::driver::*;
pub use spans::failed_start;
pub use time::*;

/// State retained across agent changes. The `VoiceDriver` orchestrates it together with the
/// [`AgentActivity`](crate::agent_session::machine::activity::AgentActivity).
pub(crate) struct VoiceSessionState {
    /// `session.usage`: provider metrics records and tool bodies started, published with the
    /// view.
    pub(crate) usage: lk_agents_core::usage::Ledger,
    /// The model and synthesis requests each speech started and the ledger still holds
    /// unmeasured, oldest first: a metrics record of the speech measures the oldest of its kind;
    /// the speech's release leaves the rest unmeasured.
    pub(crate) requests: std::collections::BTreeMap<
        (SpeechId, lk_agents_core::usage::ModelKind),
        std::collections::VecDeque<u64>,
    >,
    /// The realtime responses created and not yet measured, by response id.
    pub(crate) realtime_requests: std::collections::BTreeMap<String, u64>,
    /// The request of each recognition stream opened and not yet ended, by stream.
    pub(crate) stt_requests: std::collections::BTreeMap<lk_agents_abi::resources::ResourceId, u64>,
    /// The last recognition stream that ended, whose late reports still add to its request.
    pub(crate) ended_stt: Option<(lk_agents_abi::resources::ResourceId, u64)>,
    pub(crate) next_request: u64,
    pub(crate) states: AgentUserState,
    pub(crate) aec: AecWarmup,
    /// Guard 1. Cleared when the adaptive detector takes interruption over.
    pub(crate) by_audio_activity: bool,
    pub(crate) errors: ErrorCounts,
    pub(crate) ids: IdMint,
    /// `_opts`, the layers and the leg facts they resolve against.
    pub(crate) config: DriverConfig,
    /// `_chat_ctx`: the one record of the session's items, each agent's view of them.
    pub(crate) chat_ctx: crate::agent::SessionChatCtx,
    /// The configured root stays fixed while live speaking roles change.
    pub(crate) root_agent: String,
    /// Snapshotted into every reply at creation.
    pub(crate) llm: Option<lk_agents_abi::resources::LlmRef>,
    pub(crate) tts: Option<lk_agents_abi::resources::TtsRef>,
    pub(crate) stt: Option<lk_agents_abi::resources::SttRef>,
    pub(crate) vad: Option<lk_agents_abi::resources::VadRef>,
    /// `session.output` as the core decides with it.
    pub(crate) outputs: Outputs,
    pub(crate) output_bindings: machine::output::OutputBindings,
    /// `AgentSession._tools`, and the hosts that run them.
    pub(crate) tools: crate::tool_executor::Toolset,
    pub(crate) tool_hosts: Vec<lk_agents_abi::HostRef>,
    pub(crate) keyterms: Option<crate::keyterm_detection::KeytermSlot>,
    /// `stt_context_options["forward_chat_context"]` (default on).
    pub(crate) forward_chat_context: bool,
    /// `start(record=..)`, attached by the opening.
    pub(crate) recorder: crate::agent_session::RecorderIo,
    pub(crate) room: crate::agent_session::room::RoomLink,
    /// `_closing_task`: `_aclose_impl` in flight.
    pub(crate) closing: Option<Closing>,
    /// `_global_run_state`.
    pub(crate) runs: crate::run_result::Runs,
    pub(crate) idle: IdleHolds,
    /// The providers held at the end of the last step, and those handed over since.
    pub(crate) providers: std::collections::BTreeSet<lk_agents_abi::resources::ResourceId>,
    /// `expressive=`, the session's and the active agent's.
    pub(crate) expressive: crate::generation::ExpressiveLayers,
    /// `session._amd._on_end_of_turn(info)` would answer `True`: the AMD's (`SkipReplies`).
    pub(crate) amd_skips_replies: bool,
    /// The session's span (`agent_session`), from `start()` to the end of the close.
    pub(crate) span: Option<crate::telemetry::ManualSpan<crate::telemetry::AgentSession>>,
    /// The opening's `session_start`, until it and the first agent's activity are done.
    pub(crate) starting: Option<crate::telemetry::Holding<crate::telemetry::SessionStart>>,
    /// The close's `session_close`, from its request to the close. It opens before `closing`
    /// exists: the exits the request issues run under it.
    pub(crate) closing_span: Option<crate::telemetry::ManualSpan<crate::telemetry::SessionClose>>,
    /// The answering-machine detection, from the detector's attach to its verdict.
    pub(crate) amd: Option<crate::telemetry::AmdDetection>,
    /// The event-loop stalls, which `agent_session` ends with.
    pub(crate) blocking: crate::telemetry::Blocking,
    /// Telephony join keys survive unlink until the session span ends.
    pub(crate) sip: std::collections::BTreeMap<String, String>,
    /// The turn span of each chat item, for the session report.
    pub(crate) item_turns: crate::telemetry::ItemTurns,
    pub(crate) storage: storage::StorageTurns,
    /// The frontend expert event queue, kept across agent replacements.
    pub(crate) experts: crate::experts::Experts,
    pub(crate) local_inputs: machine::activity::local_input::LocalInputs,
    /// `start_user_turn()`'s turn; it outlives a handoff.
    pub(crate) user_turns: machine::activity::user_turn::UserTurns,
}

/// What the builder hands the session besides its options: the providers, the opening agent and
/// what `start()` asked for.
#[derive(Default)]
pub struct SessionParts {
    pub llm: Option<lk_agents_abi::resources::LlmRef>,
    pub tts: Option<lk_agents_abi::resources::TtsRef>,
    pub stt: Option<lk_agents_abi::resources::SttRef>,
    pub vad: Option<lk_agents_abi::resources::VadRef>,
    pub outputs: Outputs,
    pub max_unrecoverable_errors: u32,
    pub start_recorder: Option<ResourceId>,
    pub room_link: Option<crate::agent_session::room::RoomLinkConfig>,
    /// The opening agent, whose view the constructor context becomes (not announced: the host
    /// has it).
    pub agent: String,
    pub chat_ctx: Option<Vec<lk_agents_abi::ChatItem>>,
    /// Partition rows already observed in storage at startup; establishes the reconciliation
    /// baseline before the first turn acquires the partition.
    pub stored_history: Vec<lk_agents_abi::ChatItem>,
    pub session_id: String,
    /// The random value the runtime drew for this session's ids (`types::ids`).
    pub id_seed: u64,
    pub storage_enabled: bool,
    /// The job's trace the session's spans join.
    pub telemetry: crate::telemetry::SessionTelemetry,
}

impl VoiceSessionState {
    pub(crate) fn new(config: DriverConfig, parts: SessionParts, next_id: NextId) -> Self {
        let SessionParts {
            llm,
            tts,
            stt,
            vad,
            outputs,
            max_unrecoverable_errors,
            start_recorder,
            room_link,
            agent,
            chat_ctx: opening_items,
            stored_history,
            session_id,
            id_seed,
            storage_enabled,
            telemetry: _,
        } = parts;
        let mut chat_ctx = crate::agent::SessionChatCtx::new(&agent);
        if let Some(items) = opening_items {
            chat_ctx.open_history(items, &stored_history, &agent);
        }
        let cfg = config.effective();
        VoiceSessionState {
            usage: Default::default(),
            requests: Default::default(),
            realtime_requests: Default::default(),
            stt_requests: Default::default(),
            ended_stt: None,
            next_request: 0,
            states: AgentUserState::new(cfg.timers.user_away()),
            aec: AecWarmup::new(cfg.timers.aec_warmup()),
            by_audio_activity: cfg.turn.interruption.by_audio_activity(),
            errors: ErrorCounts { max: max_unrecoverable_errors, ..Default::default() },
            ids: IdMint { session: session_id, id_seed, next: next_id, user_segment: None },
            config,
            chat_ctx,
            root_agent: agent,
            llm,
            tts,
            stt,
            vad,
            outputs,
            output_bindings: Default::default(),
            tools: Default::default(),
            tool_hosts: Vec::new(),
            keyterms: None,
            forward_chat_context: true,
            recorder: crate::agent_session::RecorderIo::new(start_recorder),
            room: crate::agent_session::room::RoomLink::new(room_link),
            closing: None,
            runs: Default::default(),
            idle: IdleHolds::default(),
            providers: Default::default(),
            expressive: Default::default(),
            amd_skips_replies: false,
            span: None,
            starting: None,
            closing_span: None,
            amd: None,
            blocking: Default::default(),
            sip: Default::default(),
            item_turns: Default::default(),
            storage: storage::StorageTurns::new(storage_enabled, stored_history),
            experts: Default::default(),
            local_inputs: Default::default(),
            user_turns: Default::default(),
        }
    }

    /// A provider request started; returns its ledger id.
    pub(crate) fn start_request(
        &mut self,
        kind: lk_agents_core::usage::ModelKind,
        provider: &str,
        model: &str,
    ) -> u64 {
        self.next_request += 1;
        self.usage.start(self.next_request, kind, provider, model);
        self.next_request
    }

    /// The expressive layers a reply's requests render their guide from, `None` when off or
    /// without a TTS to speak it.
    pub(crate) fn expressive_layers(&self) -> Option<Box<crate::generation::ExpressiveLayers>> {
        (self.tts.is_some() && self.expressive.on()).then(|| Box::new(self.expressive.clone()))
    }

    /// The previous state when it changed. A speaking edge means the pipeline produced audio, so
    /// the LLM and TTS recovered, and the first one with an audio output arms the AEC warmup.
    pub(crate) fn update_agent_state(
        &mut self,
        now: Ts,
        next: AgentState,
        audio_output_ready: bool,
    ) -> (Option<AgentState>, Option<Ts>) {
        let old = self.states.set_agent_state(next);
        let mut deadline = None;
        if old.is_some() && next == AgentState::Speaking {
            self.errors.on_speaking();
            deadline = self.aec.on_speaking(now, audio_output_ready);
        }
        (old, deadline)
    }

    /// The close's hard edge was performed (`closing_past_edge` holds from here on).
    pub(crate) fn on_close_edge(&mut self) {
        self.states.on_close_edge();
        // "always clear aec warmup when closing the session" (`AgentSession._aclose_impl`).
        self.aec.expire(true);
    }

    pub(crate) fn close_phase(&self) -> Option<ClosePhase> {
        self.closing.as_ref().map(|c| c.phase)
    }

    /// The close drains or went past: no reply plans a follow-up.
    pub(crate) fn closing_drained(&self) -> bool {
        let before =
            |p: ClosePhase| matches!(p, ClosePhase::Requested | ClosePhase::Exiting { .. });
        self.close_phase().is_some_and(|p| !before(p))
    }

    /// Past the hard edge no command may take effect any more.
    pub(crate) fn closing_past_edge(&self) -> bool {
        self.close_phase().is_some_and(ClosePhase::past_edge)
    }

    /// `AgentSession._tools.extend(tools)`: new names join every request from this command on (no
    /// `AgentConfigUpdate`, as in the reference). The names added.
    pub(crate) fn extend_tools(&mut self, tools: crate::tool_executor::Toolset) -> Vec<String> {
        let mut added = Vec::new();
        for spec in tools.specs {
            if !self.tools.specs.iter().any(|o| o.name == spec.name) {
                added.push(spec.name.clone());
                self.tools.specs.push(spec);
            }
        }
        if !added.is_empty() {
            self.tool_hosts.extend(tools.host);
        }
        added
    }

    /// `NotGiven` keeps the provider; `Given(None)` clears it. A new one is prewarmed; in-flight
    /// replies keep their snapshot.
    pub(crate) fn apply_providers(
        &mut self,
        llm: Maybe<Option<lk_agents_abi::resources::LlmRef>>,
        tts: Maybe<Option<lk_agents_abi::resources::TtsRef>>,
    ) -> Vec<VoiceEffect> {
        let mut effects = Vec::new();
        if let Maybe::Given(llm) = llm {
            if let Some(l) = &llm {
                effects.push(VoiceEffect::ProviderPrewarm(l.id));
            }
            self.llm = llm;
        }
        if let Maybe::Given(tts) = tts {
            if let Some(t) = &tts {
                effects.push(VoiceEffect::ProviderPrewarm(t.id));
            }
            self.tts = tts;
        }
        effects
    }
}

/// `_aec_warmup_remaining`: interruptions stay off for a window armed once, on the first speaking
/// edge with an audio output, so the agent's own echo cannot cut it.
pub(crate) struct AecWarmup {
    remaining: Duration,
    armed: bool,
}

impl AecWarmup {
    fn new(duration: Option<Duration>) -> Self {
        AecWarmup { remaining: duration.unwrap_or(Duration::ZERO), armed: false }
    }

    pub(crate) fn remaining(&self) -> Duration {
        self.remaining
    }

    pub(crate) fn armed(&self) -> bool {
        self.armed
    }

    /// `_aec_warmup_timer` is `None` until the first `speaking` edge, so warmup cannot mute STT
    /// before the agent has said anything.
    fn on_speaking(&mut self, now: Ts, audio_output_ready: bool) -> Option<Ts> {
        if !self.remaining.is_zero() && !self.armed && audio_output_ready {
            self.armed = true;
            return Some(now.saturating_add(self.remaining));
        }
        None
    }

    /// `_on_aec_warmup_expired`. Idempotent. Whether interruptions were re-enabled by this call.
    /// The timer itself is the loop's to cancel.
    pub(crate) fn expire(&mut self, closing: bool) -> bool {
        let re_enabled = !self.remaining.is_zero() && !closing;
        self.remaining = Duration::ZERO;
        self.armed = false;
        if re_enabled {
            log::debug!(target: lk_agents_abi::LOG_TARGET, "aec warmup expired, re-enabling interruptions");
        }
        re_enabled
    }

    /// A new `aec_warmup_duration` reached the running driver; a running window is disarmed when
    /// warmup is switched off.
    /// Returns whether the driver must clear an already installed warmup deadline.
    pub(crate) fn set(&mut self, duration: Option<Duration>) -> bool {
        self.remaining = duration.unwrap_or(Duration::ZERO);
        if duration.is_none() && self.armed {
            self.armed = false;
            return true;
        }
        false
    }
}

/// Consecutive unrecoverable errors per leg. STT resets on a non-empty transcript, LLM and TTS on
/// the edge into `speaking`.
#[derive(Default)]
pub(crate) struct ErrorCounts {
    stt: u32,
    llm: u32,
    tts: u32,
    max: u32,
}

impl ErrorCounts {
    /// `AgentSession._on_error`, for an error the attempt loop gave up on: whether it closes the
    /// session. `<= max`: with `max_unrecoverable_errors = 3` the fourth closes. Realtime closes
    /// at once.
    pub(crate) fn exhausted_by(&mut self, source: crate::events::ErrorSource) -> bool {
        use crate::events::ErrorSource as S;
        let count = match source {
            S::Stt => &mut self.stt,
            S::Llm => &mut self.llm,
            S::Tts => &mut self.tts,
            S::Realtime | S::Storage => return true,
            S::AudioProcessing | S::Avatar | S::AudioOutput => return false,
        };
        *count += 1;
        *count > self.max
    }

    /// Any non-empty transcript, interim or final, means the STT recovered.
    pub(crate) fn on_transcript(&mut self, text: &str) {
        if !text.is_empty() {
            self.stt = 0;
        }
    }

    fn on_speaking(&mut self) {
        self.llm = 0;
        self.tts = 0;
    }
}

/// The session's id sequence: the runtime owns it (the host's `say()` / `generate_reply()` take
/// their speech's id from it as they return the handle) and supplies the core its next value.
pub type NextId = Box<dyn FnMut() -> u64 + Send>;

/// The session's own ids, v1's `<prefix>_<12 hex>`: speeches, items and reply runs share one
/// sequence under the session's seed.
pub struct IdMint {
    session: String,
    id_seed: u64,
    next: NextId,
    /// The user transcript segment an interim opened, reused until its final.
    user_segment: Option<String>,
}

impl IdMint {
    pub(crate) fn session(&self) -> &str {
        &self.session
    }

    pub(crate) fn mint(&mut self, prefix: &str) -> String {
        lk_agents_abi::types::ids::short(prefix, self.id_seed, (self.next)())
    }

    /// The seed of a reply run's own id stream, forked from the session's.
    pub(crate) fn run_seed(&mut self) -> u64 {
        lk_agents_abi::types::ids::splitmix64(self.id_seed, (self.next)())
    }

    pub(crate) fn next_speech_id(&mut self) -> SpeechId {
        SpeechId::nth(self.id_seed, (self.next)())
    }

    pub(crate) fn user_transcript_segment(&mut self, is_final: bool) -> String {
        let id = match self.user_segment.take() {
            Some(id) => id,
            None => self.mint("SG"),
        };
        if !is_final {
            self.user_segment = Some(id.clone());
        }
        id
    }
}

/// Runtime-published values accepted by the session's decision core.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionView {
    pub launch_holds: std::collections::BTreeSet<SpeechId>,
    /// The speech whose output the session holds paused.
    pub paused: Option<SpeechId>,
    pub config: DriverConfig,
    pub agent: String,
    pub agent_scope: u64,
    pub vad: Option<lk_agents_abi::resources::VadRef>,
    /// `session.usage`'s latest snapshot, and the ledger revision it was taken at.
    pub usage: lk_agents_abi::usage::Usage,
    pub usage_revision: u64,
}

/// `session.output`: the outputs by id and their switches, decided by the core alone and published
/// to the data plane, which reads its sinks from the core's word.
#[derive(Debug, Clone, PartialEq)]
pub struct Outputs {
    pub audio: Option<AudioOutputRef>,
    /// `output.audio_enabled`: the switch, which a speech freezes at its voice leg.
    pub audio_enabled: bool,
    pub transcription: Option<TranscriptionOutputRef>,
    /// `output.transcription_enabled`.
    pub transcription_enabled: bool,
}

/// No output, both switches on.
impl Default for Outputs {
    fn default() -> Self {
        Outputs::new(None, None)
    }
}

impl Outputs {
    pub fn new(
        audio: Option<AudioOutputRef>,
        transcription: Option<TranscriptionOutputRef>,
    ) -> Self {
        Outputs { audio, audio_enabled: true, transcription, transcription_enabled: true }
    }

    /// Audio plays: a sink, switched on.
    pub(crate) fn plays_audio(&self) -> bool {
        self.audio.is_some() && self.audio_enabled
    }

    /// Transcription shows: a sink, switched on.
    pub(crate) fn shows_transcription(&self) -> bool {
        self.transcription.is_some() && self.transcription_enabled
    }

    /// The resources the selection names.
    pub(crate) fn ids(&self) -> impl Iterator<Item = ResourceId> + use<> {
        [self.audio.as_ref().map(|r| r.id), self.transcription.as_ref().map(|r| r.id)]
            .into_iter()
            .flatten()
    }

    /// The pause facts: what the sink can do, and whether audio plays.
    pub(crate) fn pause_facts(&self) -> (AudioOutputCapabilities, bool) {
        let capabilities = self.audio.as_ref().map(|a| a.capabilities).unwrap_or_default();
        (capabilities, self.plays_audio())
    }
}

impl VoiceDriver {
    /// The one write of `session.output`, published to the data plane at once. What audio failed
    /// to present can be tried again on other audio, or as text once no audio plays.
    pub(crate) fn set_outputs<R>(&mut self, f: impl FnOnce(&mut Outputs) -> R) -> R {
        let playing = |o: &Outputs| o.audio.clone().filter(|_| o.audio_enabled);
        let before = playing(&self.session.outputs);
        let r = f(&mut self.session.outputs);
        if playing(&self.session.outputs) != before {
            self.session.experts.output_replaced();
        }
        self.record_effect(VoiceEffect::Outputs(self.session.outputs.clone()));
        r
    }
}

/// The providers the core holds by id: received in commands, kept by the session or a switch. One
/// no longer held anywhere at the end of a step is released.
impl VoiceDriver {
    /// What the core holds now.
    pub(crate) fn providers_held(&self) -> BTreeSet<ResourceId> {
        let s = &self.session;
        let slots = [
            s.llm.as_ref().map(|r| r.id),
            s.tts.as_ref().map(|r| r.id),
            s.stt.as_ref().map(|r| r.id),
            s.vad.as_ref().map(|r| r.id),
            s.keyterms.as_ref().and_then(crate::keyterm_detection::KeytermSlot::resource),
            self.input.video_instance.map(|input| input.id),
            s.recorder.resource(),
            s.outputs.audio.as_ref().map(|r| r.id),
            s.outputs.transcription.as_ref().map(|r| r.id),
        ];
        slots
            .into_iter()
            .flatten()
            .chain(s.output_bindings.held())
            .chain(self.activity.retained_resources())
            .collect()
    }

    /// Every provider the core held or was handed since the last step and holds no more.
    pub(crate) fn release_providers(&mut self) {
        let held = self.providers_held();
        for id in self.session.providers.difference(&held).copied().collect::<Vec<_>>() {
            self.record_effect(VoiceEffect::ProviderRelease(id));
        }
        self.session.providers = held;
    }

    /// The loop ended: nothing is held.
    pub fn release_all_providers(&mut self) {
        for id in std::mem::take(&mut self.session.providers) {
            self.record_effect(VoiceEffect::ProviderRelease(id));
        }
    }
}

/// A `wait_for_idle()` or `wait_for_idle_and_hold()` ask, waiting for an idle instant.
pub(crate) struct IdleWaiter {
    pub(crate) run: Option<crate::events::RunId>,
    /// The hold the caller is inside, which it may pass through.
    pub(crate) hold: Option<HoldId>,
    /// The speech whose tool asked; its interruption withdraws the ask. `None` for the host.
    pub(crate) speech: Option<SpeechId>,
    /// `wait_for_idle_and_hold()`'s hold: minted at the ask, granted when idle answers it.
    pub(crate) grant: Option<HoldId>,
    pub(crate) call: Option<RequestId>,
}

impl IdleWaiter {
    pub(crate) fn answer(&self, result: Result<(), IdleRefused>) -> Answer {
        match self.grant {
            None => Answer::Idle(result),
            Some(id) => Answer::Hold(result.map(|()| id)),
        }
    }
}

/// The idle asks and the floor holds that only their own asks pass (`_idle_holds`).
#[derive(Default)]
pub(crate) struct IdleHolds {
    waiters: Vec<IdleWaiter>,
    /// While non-empty, only a waiter naming one of them passes.
    holds: BTreeMap<HoldId, Option<crate::events::RunId>>,
    next_hold: u64,
}

impl IdleHolds {
    pub(crate) fn has_run_work(&self, run: crate::events::RunId) -> bool {
        self.holds.values().any(|member| *member == Some(run))
            || self.waiters.iter().any(|waiter| waiter.grant.is_some() && waiter.run == Some(run))
    }

    /// A floor hold's id, minted at the ask.
    pub(crate) fn mint_hold(&mut self) -> HoldId {
        self.next_hold += 1;
        HoldId(self.next_hold)
    }

    /// Answered at the first idle instant the ask passes.
    pub(crate) fn ask(&mut self, waiter: IdleWaiter) {
        self.waiters.push(waiter);
    }

    pub(crate) fn has_waiters(&self) -> bool {
        !self.waiters.is_empty()
    }

    /// `_idle_holds > 0`.
    pub(crate) fn held(&self) -> bool {
        !self.holds.is_empty()
    }

    /// The asks the holds let through, in ask order, their holds granted as they pass: a hold
    /// granted holds off the asks after it. While a hold is held only an ask inside it passes
    /// (`_idle_holds > 0 and not _IdleHoldContextVar.get()`). A pending correction reserves
    /// the next idle instant for the tools it depends on, even if a host asked first.
    pub(crate) fn admit(&mut self, predecessors: &[SpeechId]) -> Vec<IdleWaiter> {
        let mut admitted = Vec::new();
        for waiter in std::mem::take(&mut self.waiters) {
            let allowed = if self.holds.is_empty() {
                predecessors.is_empty()
                    || waiter.speech.is_some_and(|id| predecessors.contains(&id))
            } else {
                waiter.hold.is_some_and(|h| self.holds.contains_key(&h))
            };
            if !allowed {
                self.waiters.push(waiter);
                continue;
            }
            if let Some(hold) = waiter.grant {
                self.holds.insert(hold, waiter.run);
            }
            admitted.push(waiter);
        }
        admitted
    }

    /// The asks `speech`'s tools made, withdrawn with it.
    pub(crate) fn withdraw(&mut self, speech: SpeechId) -> Vec<IdleWaiter> {
        let (gone, kept) =
            std::mem::take(&mut self.waiters).into_iter().partition(|w| w.speech == Some(speech));
        self.waiters = kept;
        gone
    }

    /// Every ask still waiting.
    pub(crate) fn take_waiters(&mut self) -> Vec<IdleWaiter> {
        std::mem::take(&mut self.waiters)
    }

    /// `release_idle_hold(hold)`: whether it was held.
    pub(crate) fn release(&mut self, hold: HoldId) -> bool {
        self.holds.remove(&hold).is_some()
    }

    /// Every hold still held.
    pub(crate) fn take_holds(&mut self) -> BTreeSet<HoldId> {
        std::mem::take(&mut self.holds).into_keys().collect()
    }
}

#[cfg(test)]
mod idle_tests {
    use super::*;

    fn ask(gate: &mut IdleHolds, hold: Option<HoldId>, grant: Option<HoldId>) {
        gate.ask(IdleWaiter { hold, speech: None, grant, call: None, run: None });
    }

    #[test]
    fn a_correction_only_lets_its_predecessor_take_the_floor() {
        let mut gate = IdleHolds::default();
        let previous = SpeechId(1);
        let other = SpeechId(2);
        ask(&mut gate, None, None);
        for speech in [other, previous] {
            let grant = Some(gate.mint_hold());
            gate.ask(IdleWaiter { speech: Some(speech), grant, hold: None, call: None, run: None });
        }

        let admitted = gate.admit(&[previous]);
        assert_eq!(admitted.len(), 1);
        assert_eq!(admitted[0].speech, Some(previous));
        assert!(gate.release(admitted[0].grant.unwrap()));
        assert!(gate.admit(&[previous]).is_empty());

        let remaining: Vec<_> = gate.admit(&[]).iter().map(|w| w.speech).collect();
        assert_eq!(remaining, [None, Some(other)]);
    }

    // Catches: holds checked against the state before the pass, so a wait asked after a
    // `wait_for_idle_and_hold()` slips past the hold granted in the same idle instant.
    #[test]
    fn a_hold_granted_in_a_pass_holds_off_the_asks_after_it() {
        let mut gate = IdleHolds::default();
        let floor = gate.mint_hold();
        ask(&mut gate, None, Some(floor));
        ask(&mut gate, None, None);
        ask(&mut gate, Some(floor), None);
        let admitted: Vec<_> = gate.admit(&[]).iter().map(|w| (w.hold, w.grant)).collect();
        assert_eq!(admitted, [(None, Some(floor)), (Some(floor), None)]);
        assert!(gate.held() && gate.has_waiters());
        assert!(gate.release(floor));
        assert_eq!(gate.admit(&[]).len(), 1, "released, the outside ask passes");
    }
}

#[cfg(test)]
mod label_tests {
    use super::*;

    fn state(aec: Option<Duration>) -> VoiceSessionState {
        let legs = crate::agent_session::options::SessionLegs::none();
        let mut config = DriverConfig::new(Default::default(), legs);
        config.edit(|options, _| options.timers.aec_warmup = lk_agents_abi::Maybe::Given(aec));
        VoiceSessionState::new(config, SessionParts::default(), Box::new(|| 1))
    }

    #[test]
    fn the_warmup_arms_once_and_only_with_an_audio_output() {
        let mut s = state(Some(Duration::from_secs(3)));
        let t0 = Ts::from_nanos(1_000_000_000);
        let (old, deadline) = s.update_agent_state(t0, AgentState::Speaking, false);
        assert_eq!(old, Some(AgentState::Initializing));
        assert_eq!(deadline, None, "set with no audio output");
        assert!(!s.aec.armed());

        let _ = s.update_agent_state(t0, AgentState::Listening, true);
        let t1 = Ts::from_nanos(2_000_000_000);
        let (_, deadline) = s.update_agent_state(t1, AgentState::Speaking, true);
        assert_eq!(deadline, Some(t1.saturating_add(Duration::from_secs(3))));
        assert!(s.aec.armed());

        let (_, deadline) = s.update_agent_state(t1, AgentState::Listening, true);
        assert_eq!(deadline, None);
        assert_eq!(
            s.update_agent_state(t1, AgentState::Speaking, true).1,
            None,
            "set a second time"
        );
    }

    #[test]
    fn switching_warmup_off_disarms_the_window_and_arms_no_other() {
        let mut s = state(Some(Duration::from_secs(3)));
        let t0 = Ts::from_nanos(1_000_000_000);
        let _ = s.update_agent_state(t0, AgentState::Speaking, true);
        assert!(s.aec.armed());
        assert!(s.aec.set(None), "clear the installed deadline");
        assert!(!s.aec.armed());
        assert_eq!(s.aec.remaining(), Duration::ZERO);
        assert!(!s.aec.set(None), "already cleared");

        let mut s = state(Some(Duration::from_secs(3)));
        assert!(!s.aec.set(None), "there was no deadline to clear");
        assert_eq!(s.update_agent_state(t0, AgentState::Speaking, true).1, None);
        assert!(!s.aec.armed());
    }
}

#[cfg(test)]
#[path = "agent_session_tests.rs"]
pub(crate) mod tests;

/// The nodes an agent overrides on the way out, opened at each use from the agent a reply was
/// created under: `transcription_node` per spoken segment over the transcription output.
#[derive(Default, Clone)]
pub struct OutputNodes {
    pub transcription: Option<ResourceId>,
}

pub(crate) const RECORDER_FLUSH: std::time::Duration = std::time::Duration::from_millis(2500);

pub(crate) struct RecorderIo {
    initial: Option<ResourceId>,
    attached: Option<ResourceId>,
}

impl RecorderIo {
    pub fn new(initial: Option<ResourceId>) -> Self {
        Self { initial, attached: None }
    }
    pub fn take_initial(&mut self) -> Option<ResourceId> {
        self.initial.take()
    }
    pub fn resource(&self) -> Option<ResourceId> {
        self.attached.or(self.initial)
    }
    pub fn attach(&mut self, recorder: ResourceId) {
        self.attached = Some(recorder);
    }
    #[must_use = "a detached recorder must be released by the runtime"]
    pub fn detach(&mut self) -> bool {
        self.attached.take().is_some()
    }
    pub fn is_attached(&self) -> bool {
        self.attached.is_some()
    }
}
