use crate::agent_session::machine::activity::scheduling::SpeechId;
use crate::agent_session::{Answer, RequestId, VoiceHostEvent};
use crate::audio_recognition::InterruptionSignal;
use crate::events::SessionEvent;
use crate::trace::Step;
use lk_agents_abi::resources::ResourceId;
pub use lk_agents_abi::turn::detector::FlushReason;
use lk_agents_abi::turn::detector::ReqId;
use lk_agents_abi::voice::events::Leg;
use std::sync::Arc;

/// Where a starting speech's history lives.
#[derive(Debug, Clone, PartialEq)]
pub enum SpeechHistory {
    /// The speech takes the partition using conversation items, never its private model prompt.
    /// The core replans from the reconciled record before the model reads it.
    VoicePartition {
        history: lk_agents_abi::voice::store::VoiceHistory,
        /// Immutable configured root; transient speaking roles cannot select a saved child.
        root_agent: String,
    },
    /// The session's history in memory, with no store.
    InMemory,
}

/// What a step asks the runtime to do, in one ordered list: order within and across kinds is
/// significant. Driver-owned deadlines and deferred callbacks never cross this boundary.
#[derive(Debug)]
pub enum VoiceEffect {
    /// Retain a local occurrence on the native root before scheduling its presentation.
    RetainLocalInput {
        request_id: String,
        call_id: String,
        source: lk_agents_abi::ChatMessage,
    },
    /// A transient body or task ended; only its own exact occurrences close.
    CloseLocalInputs {
        requests: Vec<lk_agents_abi::session::InputRequestRef>,
    },
    /// An eligible local owner can consume a held response under the serialized checkpoint.
    CheckpointLocalInputs,
    /// A checkpointed answer for an eligible live remote task.
    ForwardRemoteResponse {
        request: lk_agents_abi::session::InputRequestRef,
        message: lk_agents_abi::ChatMessage,
    },
    /// Classify committed human input before planning its frontend reply.
    RouteInput {
        speech: SpeechId,
        request_id: String,
        message: lk_agents_abi::ChatMessage,
    },
    /// Freeze native occurrences before the frontend model turn can admit a remote call.
    /// `human` is the turn's own words, which a preemptive reply plans before they are committed.
    CaptureInputOffers {
        speech: SpeechId,
        request: lk_agents_core::agent_run::RequestId,
        human: Option<Box<lk_agents_abi::ChatMessage>>,
    },
    /// Comes back as `VoiceEvent::StreamOpened{open}`: the loop never awaits `stream()`.
    OpenSttStream {
        open: u64,
        stt: ResourceId,
        /// The activity the stream runs under; an `stt_node`'s own spans open there.
        span: Option<lk_agents_abi::telemetry::record::SpanContext>,
        /// Since the call's first audio: the stream's timestamps continue that timeline.
        start_offset: std::time::Duration,
    },
    OpenVadStream {
        open: u64,
        vad: ResourceId,
    },
    /// `prewarm()`: open the provider's connection pool early.
    ProviderPrewarm(ResourceId),
    /// The core holds the provider no more.
    ProviderRelease(ResourceId),
    /// The realtime session's `aclose()`, off the loop; comes back as `RealtimeWake::Closed`.
    CloseRealtimeSession(ResourceId),
    /// A switch's realtime model opens its session with the session's turn-detection choice;
    /// comes back as `VoiceEvent::RealtimeOpened{open}`: the loop never awaits `session()`.
    OpenRealtime {
        open: u64,
        model: ResourceId,
        turn_detection_disabled: bool,
        /// The activity the session runs under.
        span: Option<lk_agents_abi::telemetry::record::SpanContext>,
    },
    /// Keep speculative checks in the same order as recognition, even without a host hook.
    GuardrailTranscript {
        text: String,
        server_turns: bool,
    },
    EndGuardrailTurn(Option<crate::audio_recognition::TurnId>),
    DiscardGuardrailTurn(crate::audio_recognition::TurnId),
    Emit(SessionEvent),
    Journal(Box<Step>),
    Answer(RequestId, Answer),
    Host(VoiceHostEvent),
    ChatContext(Arc<lk_agents_abi::ChatContext>),
    ConversationHistory {
        session_id: String,
        root_agent: String,
        history: Vec<lk_agents_abi::ChatItem>,
    },
    StorageCheckpoint {
        checkpoint: u64,
        speech: SpeechId,
        agent: String,
        history: lk_agents_abi::voice::store::VoiceHistory,
    },
    StorageAbort(SpeechId),
    StorageCommit {
        speech: SpeechId,
        /// Shares the checkpoint sequence: a late older snapshot cannot replace this one.
        sequence: u64,
        history: lk_agents_abi::voice::store::VoiceHistory,
    },
    /// Recognition checkpoints and accepted conversation without a corresponding speech.
    SaveConversation(Box<lk_agents_abi::voice::store::VoiceConversationProgress>),
    Outputs(crate::agent_session::Outputs),
    SessionView(Arc<crate::agent_session::SessionView>),
    Closing,
    SttConversationItem {
        stt: ResourceId,
        role: String,
        text: String,
    },
    StartSpeech {
        speech: SpeechId,
        context: Box<crate::generation::ReplyContext>,
        llm: Option<ResourceId>,
        tts: Option<ResourceId>,
        history: SpeechHistory,
        /// `agent_turn`: the parent of the speech's nodes, realtime inference and tool calls.
        span: Option<lk_agents_abi::telemetry::record::SpanContext>,
    },
    /// Per-frame `PushAudio` never comes this way.
    Realtime {
        session: ResourceId,
        command: lk_agents_abi::RealtimeCommand,
    },
    FlushStream(ResourceId),
    InterruptionSignal {
        overlap: Option<ReqId>,
        signal: InterruptionSignal,
    },
    Audio(AudioOp),
    /// The answer carries `req` back.
    EotPredict {
        req: ReqId,
        timeout: Option<std::time::Duration>,
    },
    /// `cancel_inference(timed_out=..)`: `true` only from the prediction timeout.
    EotCancel {
        req: ReqId,
        timed_out: bool,
    },
    /// `AudioRecognition._clear_user_turn`, `._bounce_eou_task`.
    EotFlush(FlushReason),
    /// A prediction still in flight answers a turn nobody will decide.
    EotClose,
    RealtimePlayer {
        speech: SpeechId,
        event: Box<lk_agents_abi::llm::realtime::Event>,
    },
    CloseRealtimePlayer(SpeechId),
    CloseRealtimePlayers,
    CancelSpeech(SpeechId),
    /// What the core published about a speech, for its live handle.
    Speech(SpeechId, crate::speech_handle::SpeechUpdate),
    AttachRecorder {
        recorder: crate::agent_session::commands::RecorderHandle,
        output: Option<ResourceId>,
    },
    DetachRecorder(Option<ResourceId>),
    FlushRecorder(f64),
    PushKeyterms {
        stt: Option<ResourceId>,
        terms: Vec<String>,
        warn_unsupported: bool,
    },
    RequestKeyterms {
        llm: ResourceId,
        req: u64,
        request: Box<lk_agents_abi::ChatRequest>,
        /// `keyterm_detection`, the request's parent.
        span: Option<lk_agents_abi::telemetry::record::SpanContext>,
    },
    CancelKeyterms(u64),
    AdoptOpenedInput {
        channel: crate::audio::AudioChannel,
        sink: ResourceId,
    },
    DiscardOpenedInput(ResourceId),
    /// Sent to the data plane through the queue.
    UpdateAudioInputRouting(crate::data_plane::AudioInputRouterCommand),
    /// The body running under `call_id` is cancelled; the driver has told its end.
    CancelTool {
        call_id: String,
        hosted: crate::tool_executor::HostedTool,
    },
    /// The person's reply, forwarded to the delegated call's body for its expert.
    AnswerExpert {
        hosted: crate::tool_executor::HostedTool,
        answer: lk_agents_abi::a2a::remote::DelegationInput,
    },
    /// The reply's agent validates an output candidate of `speech`'s run, reported as
    /// [`GenEvent::OutputValidated`](crate::generation::GenEvent::OutputValidated).
    ValidateOutput {
        speech: crate::agent_session::machine::activity::scheduling::SpeechId,
        validation: lk_agents_abi::agent::run::ValidationId,
        candidate: lk_agents_abi::agent::OutputCandidate,
        hosted: crate::tool_executor::HostedTool,
        /// The speech's turn, which the callback runs under.
        turn: Option<crate::telemetry::SpanContext>,
    },
    /// Cancel one output validator, leaving unrelated callbacks and background tools running.
    CancelOutputValidation {
        speech: crate::agent_session::machine::activity::scheduling::SpeechId,
        validation: lk_agents_abi::agent::run::ValidationId,
    },
    /// Ask the host to format tool-handling prompt text (duplicate handling or a deferred
    /// tool reply), not to generate speech or render a UI. Reported as
    /// [`GenEvent::ToolHandlingTemplateRendered`](crate::generation::GenEvent::ToolHandlingTemplateRendered).
    RenderToolHandlingTemplate {
        rendering: crate::tool_executor::Rendering,
        template: lk_agents_abi::agent::ToolTemplate,
        hosted: crate::tool_executor::HostedTool,
        /// The speech's turn, which the rendering runs under; `None` once it ended.
        turn: Option<crate::telemetry::SpanContext>,
    },
    /// What the reply gate tells the attached AMD run, in the order it happened. Executed by the
    /// AMD executor; dropped when none runs.
    Amd {
        run: crate::amd::AmdRunId,
        observation: crate::amd::AmdObservation,
    },
    /// Cancel only this call's refusal renderer. Deferred tool-reply rendering and other
    /// calls keep their independent lifetimes. Idempotent when no renderer is pending.
    CancelToolRefusal {
        speech: crate::agent_session::machine::activity::scheduling::SpeechId,
        call: lk_agents_core::agent_run::CallId,
    },
}

/// Every deadline of the session, fired by the driver's one [`TimerSet`](lk_agents_abi::TimerSet).
/// `arm` on an armed timer replaces it. Deadlines due at one instant fire in declaration order: the close's bound,
/// a waiting commit, the parked turn, the callbacks, then the rest. The scheduler's two, last,
/// fire in the scheduling pass, wherever it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Timer {
    /// The current close phase's bound.
    Close,
    /// `commit_user_turn`'s `transcript_timeout`: the commit promotes a held interim.
    Commit,
    /// A released user turn's STT stream has not delivered every final yet.
    UserTurnEnd,
    /// A released user turn's tail heard no audio for long: its input ends.
    UserTurnTail,
    /// The session's recogniser gave up: a fresh stream opens.
    SttReopen,
    /// A callback the driver waits on: past it, the callback counts as failed.
    Hook(crate::agent_session::HookId),
    /// `audio_recognition._bounce_eou_task`.
    EotPredictionTimeout,
    /// `audio_recognition._bounce_eou_task`.
    EndpointingDelay,
    /// `_arm_transcription_timeout`.
    TranscriptionTimeout,
    /// An STT provider ended but still owes its utterance's final transcript.
    FinalTranscriptTimeout,
    /// `_backchannel_boundary_timer`: after agent speech onset, a backchannel verdict is ignored.
    BackchannelBoundary,
    /// `_false_interruption_timer`.
    FalseInterruption,
    /// InterruptByAudioActivity-in refused, STT hears silence.
    AecWarmup,
    /// Armed while both sides listen and no tool runs.
    UserAway,
    /// From the first speech onset since the agent last spoke; fires `UserTurnExceeded` once per
    /// crossing.
    UserTurnDuration,
    /// `RecorderIO._write_task`'s 2.5 s.
    RecorderFlush,
    /// `keyterm_detection.timeout`.
    KeytermTimeout,
    /// No `GenerationCreated` (or failure) back yet; on firing it fails with a timeout.
    RealtimeRequest(crate::agent_session::machine::activity::realtime::RequestKey),
    /// `RunContext.with_filler`.
    Filler(crate::filler_scheduler::FillerId),
    /// Re-armed by every digit, cancelled while either side speaks.
    DtmfDebounce,
    /// An ended call's realtime reply to the tool result has not started yet.
    EndCallReply,
    /// The AMD gate's silence hold: the participant has been silent long enough for the held
    /// reply. Only the deadline the gate armed opens it.
    AmdSilence,
    /// A cut segment's sink has not reported playback finished: past it, the binding is released.
    OutputSettlement(crate::agent_session::RequestId),
    /// An interrupted speech that never reported its end is released (`SpeechHandle._cancel`).
    InterruptionTimeout(SpeechId),
    /// `min_consecutive_speech_delay` ran out.
    ConsecutiveSpeechDelay,
    /// A speech that ended without reporting its turn: past it, its partition is released.
    PartitionRelease(SpeechId),
    /// A speech's oldest heard but unsaved words reached the save window: they are checkpointed.
    HeardSpeechDue(SpeechId),
    /// An answered expert task sent nothing yet: past it, other tasks' questions go ahead.
    ExpertFollowUp,
}

/// The journal's record of a call on a provider (`InputStep::ProviderCalled`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderCall {
    FlushVad,
    FlushStt,
    /// Comes back as `VoiceEvent::StreamOpened{open}`: the loop never awaits `stream()`.
    OpenLeg {
        leg: StreamKind,
        open: u64,
        resource: ResourceId,
    },
    /// `prewarm()`: open the provider's connection pool early.
    Prewarm(ResourceId),
    /// The core holds the provider no more.
    Release(ResourceId),
    /// The realtime session's `aclose()`, off the loop; comes back as `RealtimeWake::Closed`.
    CloseRealtime(ResourceId),
    /// Comes back as `VoiceEvent::RealtimeOpened{open}`.
    OpenRealtime {
        open: u64,
        model: ResourceId,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum StreamKind {
    Stt,
    Vad,
}

/// The journal's record of a call on a detector (`InputStep::DetectorCalled`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectorCall {
    /// `req` is the id the answer carries back.
    RequestEot { req: ReqId },
    /// `cancel_inference(timed_out=..)`: `true` only from the prediction timeout.
    CancelEot { req: ReqId, timed_out: bool },
    /// `AudioRecognition._clear_user_turn`, `._bounce_eou_task`.
    Flush(FlushReason),
    /// `_interruption_ch`.
    Signal(InterruptionSignal),
    /// A prediction still in flight answers a turn nobody will decide.
    Close,
}

/// The outputs are named by id, as the core decided them when it raised the op: the data plane
/// keeps no record of its own.
#[derive(Debug)]
pub enum AudioOp {
    /// Pushed only when a sink exists, so the journal's `PlayoutGate` is exactly the sink's
    /// history.
    Gate {
        speech: SpeechId,
        op: GateOp,
        cause: GateCause,
        output: ResourceId,
    },
    SetVideoInput(Option<lk_agents_abi::resources::ResourceId>),
    SetAudioInput(Option<crate::agent_session::commands::AudioInputHandle>),
    /// `AgentOutput.audio`'s setter (`io.py`): `previous` is detached, `next` attached or detached
    /// as the switch says. A reply in flight keeps the sink it started with.
    SetAudioOutput {
        previous: Option<ResourceId>,
        next: Option<ResourceId>,
        enabled: bool,
    },
    SetTranscriptionOutput {
        previous: Option<ResourceId>,
        next: Option<ResourceId>,
        enabled: bool,
    },
    /// The sink never reported this cut segment: it is settled interrupted where the sink last
    /// reported it played, at every link of the output's chain.
    SettleUnreported {
        output: ResourceId,
        segment: lk_agents_abi::voice::io::PlaybackSegment,
    },
    /// The output stays installed; its chain is told.
    SetOutputEnabled {
        output: crate::trace::OutputKind,
        sink: Option<ResourceId>,
        enabled: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateOp {
    Pause,
    Resume,
    /// `clear_buffer()`, after a flush that closes the segment; answered with where playback
    /// stopped.
    ClearBuffer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateCause {
    /// The launch hold: `Pause` before the first frame, `Resume` when the user stopped.
    Launch,
    ByAudioActivity,
    FalseInterruptionResolved,
    Interrupted,
    /// A hold that no longer applies: the parked speech became uninterruptible.
    Cancelled,
    /// Released a sink pause the facts no longer permit (sink swap, audio off).
    Released,
}

/// Guard 1 of `decide_interrupt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioInterruptGuard {
    /// `false` while the detector classifies an overlap.
    Set(bool),
    /// The session's configured default: the option, not `true`.
    Restore,
}

impl StreamKind {
    pub fn leg(self) -> Leg {
        match self {
            StreamKind::Stt => Leg::Stt,
            StreamKind::Vad => Leg::Vad,
        }
    }
}
