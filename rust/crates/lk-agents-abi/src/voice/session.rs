//! `_core.VoiceSession`, the session `voice/agent_session.py`'s `AgentSession` drives, and
//! `_core.SessionOptions`, its options before it runs. Implemented by `lk-agents-runtime`; the
//! decisions behind each command are `lk-agents-voice`'s.

use crate::errors::HostError;
use crate::voice::io::{AudioInput, AudioOutput, TranscriptionOutput, VideoInput};
use crate::voice::session_options::{
    Expressive, ResolvedSessionOptions, SessionConnOptions, SessionKwargs, SessionLegs,
    TurnHandlingKwargs, UpdateKwargs,
};
use crate::{BoxFuture, ChatItem, HostRef, Llm, Maybe, Stt, ToolSpec, Tts, Vad};
use std::sync::Arc;

/// The captured caller of a voice command. Tool call IDs may be reused, so attribution
/// always includes the invocation and operation that actually issued the command.
#[crate::host(record(module = "voice_session", extract, emit))]
#[derive(Debug, Clone, PartialEq, Eq, crate::Vocabulary)]
pub enum VoiceCommandOrigin {
    Host,
    Tool {
        invocation_id: String,
        operation: u64,
        call_id: String,
    },
    /// One of the agent's lifecycle hooks, by its name (`on_enter`, `on_exit`, ..).
    Hook {
        hook: String,
    },
    Amd,
    Ivr,
}

/// A command on a session that cannot take it. Each `Display` is the message a host raises.
#[crate::host(error(kind = "RuntimeError"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SessionRefused {
    #[error("the session has not been started")]
    NotStarted,
    #[error("the session is closed")]
    #[host(kind = "livekit.agents._core.SessionClosing")]
    Closed,
    /// The loop dropped its receiver: the command went nowhere.
    #[error("the session loop has ended")]
    #[host(kind = "livekit.agents._core.SessionClosing")]
    LoopEnded,
}

/// An agent whose model the running session cannot switch to. The model's kind, and the
/// realtime capabilities that decide who ends the turn and how the agent is heard, shape the
/// session's audio pipeline when it starts, so every agent's model keeps them.
#[crate::host(error(kind = "ValueError"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ModelSwapRefused {
    #[error(
        "the session runs a realtime model and this agent's model is a pipeline LLM (or the \
         reverse): an agent switch keeps the kind of model the session started with"
    )]
    KindChanged,
    #[error(
        "this agent's realtime model differs from the session's on `audio_output`, \
         `turn_detection` or `can_disable_turn_detection`, which an agent switch keeps"
    )]
    PipelineChanged,
}

/// `update_agent(agent)` refused before it was sent: by the session, or for the agent's model.
#[crate::host(error(kind = "ValueError"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AgentRefused {
    #[error(transparent)]
    #[host(delegate)]
    Session(#[from] SessionRefused),
    #[error(transparent)]
    #[host(delegate)]
    Model(#[from] ModelSwapRefused),
}

/// `start()` on a session that is not waiting to be started.
#[crate::host(error(kind = "RuntimeError"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum OpenRefused {
    #[error("this AgentSession is already started")]
    AlreadyStarted,
    #[error("this AgentSession is closed")]
    Closed,
}

/// A command refused before it was sent: its arguments (`ValueError`) or the session
/// (`RuntimeError`).
#[crate::host(error(kind = "ValueError"))]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CommandRefused {
    #[error(transparent)]
    #[host(kind = "RuntimeError")]
    Session(#[from] SessionRefused),
    #[error("{0}")]
    Invalid(String),
}

/// `interrupt()` refused by the current speech (`allow_interruptions=False`, no `force`).
#[crate::host(error(kind = "RuntimeError"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("This generation handle does not allow interruptions")]
pub struct NotInterruptible;

/// `start()`'s awaited half failed: the loop, the call's thread (its partition did not load, raised
/// as its storage error: `ThreadNotFound`, `StorageUnavailable`, ...), or what the host does
/// beside it (the room's connection, the remote session's transport), which raises as itself.
#[crate::host(error(kind = "RuntimeError"))]
#[derive(Debug, Clone, thiserror::Error)]
pub enum StartFailed {
    #[error("the session failed to start: {0}")]
    Driver(String),
    #[error(transparent)]
    #[host(delegate)]
    Storage(#[from] crate::storage::StorageError),
    #[error(transparent)]
    #[host(delegate)]
    Host(#[from] HostError),
    /// The session's recording did not open.
    #[error(transparent)]
    #[host(delegate)]
    Recording(#[from] crate::recorder::RecordingFailure),
}

/// `aclose(reason=..)` with a reason that is no `CloseReason`.
#[crate::host(error(kind = "ValueError"))]
#[derive(Debug, Clone, thiserror::Error)]
#[error("unknown CloseReason {0:?}")]
pub struct UnknownCloseReason(pub String);

/// `push_video(..)` handed a part that is not an image.
#[crate::host(error(kind = "ValueError"))]
#[derive(Debug, Clone, thiserror::Error)]
#[error(
    "push_video takes an image content part -- `ChatContent.image_frame(..)`, which is what \
     `llm.ImageContent(image=frame)` becomes."
)]
pub struct NotAnImage;

/// What a filler says at each fire: its text, or the host's callable asked with the step count
/// (text, a handle it spoke itself, or `None` to skip the fire); `None`, every fire declined.
#[crate::host(record(
    module = "voice_session",
    path = "livekit.agents.voice.events",
    transparent,
    extract
))]
#[derive(Debug, Clone, PartialEq)]
pub enum FillerSource {
    Text(String),
    #[host(
        host_type = "collections.abc.Callable",
        annotation = "collections.abc.Callable[[int], livekit.agents.voice.io.SpeechHandle | str | None]"
    )]
    Callable(HostRef),
    None,
}

#[crate::host(record(module = "voice_session", emit, transparent))]
#[derive(Debug, Clone, PartialEq)]
pub enum VoiceTaskValue {
    Value(HostRef),
    Digits(String),
}

#[crate::host(record(module = "voice_session", extract))]
#[derive(Clone)]
pub struct DtmfTaskOptions {
    pub num_digits: usize,
    pub ask_for_confirmation: bool,
    pub timeout: f64,
    pub stop_event: crate::voice::workflows::dtmf::DtmfEvent,
}

/// Why `VoiceTask.run()` returned no value. A task ended under its awaiter cancels the await, as
/// the close cancels a tool's body; a task one of its tools failed raises its reason.
#[crate::host(error(kind = "RuntimeError"))]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, crate::Vocabulary)]
pub enum VoiceTaskEnded {
    #[error(transparent)]
    #[host(delegate)]
    Setup(HostError),
    #[error(
        "VoiceTask.run() must be awaited inside a tool of the agent holding the floor of a live \
         VoiceSession"
    )]
    NotInTool,
    #[error("VoiceTask.run() cannot start while the session's agent is changing or draining")]
    AgentChanging,
    /// The task's agent runs another realtime model: a task borrows the floor of the agent it
    /// interrupts, connection included.
    #[error(
        "VoiceTask.run() runs on the realtime model of the agent it interrupts; switch agents \
         with update_agent to change the model"
    )]
    ModelChanged,
    #[error("the session closed before the VoiceTask completed")]
    #[host(kind = "asyncio.CancelledError")]
    Closing,
    #[error("the VoiceTask was cancelled before it completed")]
    #[host(kind = "asyncio.CancelledError")]
    Cancelled,
    /// A tool of the task's agent returned `Failed(reason)` (voice-tasks.md).
    #[error("{0}")]
    #[host(kind = "livekit.agents.voice.agent_session.VoiceTaskFailed")]
    Failed(String),
}

/// `wait_for_idle()`/`wait_for_idle_and_hold()` refused: the session is closing.
#[crate::host(error(kind = "SessionClosing", declare = "RuntimeError"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error, crate::Vocabulary)]
pub enum IdleRefused {
    /// The session closed (or its loop ended) first: the reference's `ActivityClosedError`.
    #[error("session is closing")]
    Closing,
}

/// `start_user_turn()` refused.
#[crate::host(error(kind = "RuntimeError"))]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UserTurnRefused {
    #[error("a user turn is already open")]
    AlreadyOpen,
    #[error(transparent)]
    #[host(delegate)]
    Session(#[from] SessionRefused),
}

/// Why a user turn's `end()` has no result.
#[crate::host(error(kind = "RuntimeError"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error, crate::Vocabulary)]
pub enum UserTurnFailed {
    /// `cancel()`, or a second `end()`, came first.
    #[error("the user turn already ended")]
    Ended,
    #[error("the session closed before the user turn ended")]
    #[host(kind = "livekit.agents._core.SessionClosing")]
    Closed,
}

/// An open user turn, as `start_user_turn()` hands it out.
#[crate::host(class(name = "UserTurn", module = "livekit.agents.voice"))]
pub trait UserTurn: Send + Sync + Sized + 'static {
    #[host(getter)]
    fn id(&self) -> u64;

    /// Release the turn: it hears a little more audio, every final transcript arrives, then the
    /// message is added and, unless `reply=False`, answered. Resolves once the message is in the
    /// chat history, before the reply.
    #[host(await)]
    fn end(
        &self,
        #[host(kw, default = true)] reply: bool,
    ) -> Result<
        BoxFuture<'static, Result<crate::voice::events::UserTurnResult, UserTurnFailed>>,
        SessionRefused,
    >;

    /// Drop the turn: its audio is never transcribed. A no-op once the turn ended.
    #[host(call)]
    fn cancel(&self);
}

/// A `commit_user_turn()` superseded by a newer one; the host's future is cancelled.
#[crate::host(error(kind = "asyncio.CancelledError"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("superseded by a newer commit_user_turn()")]
pub struct CommitSuperseded;

/// The agent a host `Agent` describes (`AgentActivity._frame_kwargs`), as `update_agent` and
/// `run_voice_task` install it. Each provider is three-state: absent keeps the leg, `None` removes
/// it, an object replaces it. `realtime` is the realtime model the agent runs on, on a session
/// opened on one; `None` on a pipeline session. `chat_ctx` replaces when present. The tools are
/// one toolset, replaced together because the runner is per-agent. `turn_handling` is the agent
/// layer.
/// `llm_node`, `tts_node` and `stt_node` are the agent's overrides, each over the leg given beside
/// it: a leg kept from the previous agent keeps that agent's node. `transcription_node`
/// replaces the previous agent's.
#[crate::host(record(module = "voice_session", extract))]
#[derive(Clone)]
pub struct UpdateAgentArgs {
    pub instructions: String,
    #[host(default = None)]
    pub dynamic_instructions: Option<Arc<dyn crate::agent::HostInstructions>>,
    /// The new agent's id.
    pub agent: String,
    /// The new agent's `Agent`, handed back by the events that name it.
    #[host(default = None)]
    pub agent_host: Option<HostRef>,
    #[host(default = None)]
    pub tools: Option<Vec<ToolSpec>>,
    #[host(default = None)]
    pub tools_host: Option<HostRef>,
    /// The agent as its tools are hosted: its definition (retry budgets) and its callbacks.
    pub voice_agent: Arc<dyn crate::agent::AgentFrame>,
    #[host(default = None)]
    pub chat_ctx: Option<Vec<ChatItem>>,
    pub llm: Maybe<Option<Arc<dyn Llm>>>,
    #[host(default = None)]
    pub realtime: Option<crate::llm::fallback::RealtimeLeg>,
    pub tts: Maybe<Option<Arc<dyn Tts>>>,
    pub stt: Maybe<Option<Arc<dyn Stt>>>,
    pub vad: Maybe<Option<Arc<dyn Vad>>>,
    #[host(default = None)]
    pub turn_handling: Option<TurnHandlingKwargs>,
    /// The agent's `min_consecutive_speech_delay` in seconds; `None` defers to the session's.
    #[host(default = None)]
    pub min_consecutive_speech_delay: Option<f64>,
    /// The agent's `expressive`; `NOT_GIVEN` defers to the session's.
    pub expressive: Maybe<Expressive>,
    #[host(default = None)]
    pub llm_node: Option<Arc<dyn crate::voice::nodes::NodeFactory>>,
    #[host(default = None)]
    pub tts_node: Option<Arc<dyn crate::voice::nodes::NodeFactory>>,
    #[host(default = None)]
    pub stt_node: Option<Arc<dyn crate::voice::nodes::NodeFactory>>,
    #[host(default = None)]
    pub transcription_node: Option<Arc<dyn crate::voice::nodes::NodeFactory>>,
}

/// Sample the camera at ``speaking_fps`` while the user speaks, ``silent_fps`` otherwise.
#[crate::host(record(
    module = "video_sampler",
    path = "livekit.agents.voice.agent_session",
    dataclass,
    kw_only,
    extract
))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceActivityVideoSampler {
    #[host(default = 1.0)]
    pub speaking_fps: f64,
    #[host(default = 0.3)]
    pub silent_fps: f64,
}

/// What `_core.VoiceSession` is assembled from: the session's legs, hooks, nodes and options as
/// `VoiceSession(...)` and `start()` hand them over.
#[crate::host(record(module = "voice_session", extract, default))]
#[derive(Clone)]
pub struct VoiceSessionArgs {
    #[host(default = None)]
    pub server_record: Option<crate::telemetry::report::RecordingRequest>,
    #[host(default = None)]
    pub record: Option<crate::telemetry::report::RecordingRequest>,
    #[host(default = None)]
    pub instructions: Option<String>,
    #[host(default = None)]
    pub dynamic_instructions: Option<Arc<dyn crate::agent::HostInstructions>>,
    #[host(default = "")]
    pub agent: String,
    #[host(default = None)]
    pub agent_host: Option<HostRef>,
    #[host(default = None)]
    pub chat_ctx: Option<Vec<ChatItem>>,
    #[host(default = None)]
    pub storage: Option<Arc<dyn crate::voice::store::VoiceStorage>>,
    /// The bound conversation view; execution resources never enter its snapshot.
    #[host(default = None)]
    pub session_sink: Option<Arc<dyn crate::text_session::SessionStateSink>>,
    /// Conversation-wide policy, independent of the current agent's model and tools.
    #[host(default = None)]
    pub delegation: Option<crate::delegation::DelegationOptions>,
    #[host(default = None)]
    pub stt: Option<Arc<dyn Stt>>,
    #[host(default = None)]
    pub vad: Option<Arc<dyn Vad>>,
    #[host(default = None)]
    pub llm: Option<Arc<dyn Llm>>,
    #[host(default = None)]
    pub realtime: Option<crate::llm::fallback::RealtimeLeg>,
    /// The host callable answering the current agent's tools, which a host realtime provider's
    /// session offers.
    #[host(default = None)]
    pub realtime_tools: Option<HostRef>,
    #[host(default = None)]
    pub guardrail: Option<Arc<dyn crate::voice::session_effects::Guardrail>>,
    #[host(default = None)]
    pub tts: Option<Arc<dyn Tts>>,
    /// Receives each session event, on the calling loop.
    #[host(default = None)]
    pub on_event: Option<Arc<dyn crate::voice::session_effects::SessionEvents>>,
    #[host(default = None)]
    pub hooks: Option<Arc<dyn crate::voice::session_effects::SessionHooks>>,
    /// The first agent's own `turn_handling` and `min_consecutive_speech_delay` in seconds: the
    /// agent layer of the stack.
    #[host(default = None)]
    pub agent_turn_handling: Option<TurnHandlingKwargs>,
    #[host(default = None)]
    pub agent_min_consecutive_speech_delay: Option<f64>,
    /// The turn detector over the user's audio (`turn_detection`).
    #[host(default = None)]
    pub turn_detector: Option<Arc<dyn crate::EotDetector>>,
    /// The adaptive-interruption detector: an object means the host's gate said yes.
    #[host(default = None)]
    pub interruption_detector: Option<Arc<dyn crate::turn::interruption::InterruptionSource>>,
    /// `RoomOptions._to_core()`, resolved per leg.
    #[host(required)]
    pub room_io_config: crate::voice::room_io::RoomIoConfig,
    /// Session roots are acquired before the first agent's roots and remain until shutdown.
    #[host(default = None)]
    pub session_toolsets: Option<Vec<Arc<dyn crate::llm::toolsets::ToolsetHooks>>>,
    /// Every tool of the first agent and the session, after native resource acquisition.
    #[host(default = None)]
    pub tools: Option<Vec<crate::agent::FunctionToolInfo>>,
    #[host(default = None)]
    pub tools_host: Option<HostRef>,
    /// The first agent as its tools are hosted: its definition and its `AgentCallbacks`.
    #[host(default = None)]
    pub voice_agent: Option<Arc<dyn crate::agent::AgentFrame>>,
    #[host(default = None)]
    pub transcription_node: Option<Arc<dyn crate::voice::nodes::NodeFactory>>,
    #[host(default = None)]
    pub llm_node: Option<Arc<dyn crate::voice::nodes::NodeFactory>>,
    #[host(default = None)]
    pub tts_node: Option<Arc<dyn crate::voice::nodes::NodeFactory>>,
    #[host(default = None)]
    pub stt_node: Option<Arc<dyn crate::voice::nodes::NodeFactory>>,
    /// The host's own io legs, replacing the room's.
    #[host(default = None)]
    pub host_audio_input: Option<Arc<dyn AudioInput>>,
    #[host(default = None)]
    pub host_audio_output: Option<Arc<dyn AudioOutput>>,
    #[host(default = None)]
    pub host_video_input: Option<Arc<dyn VideoInput>>,
    /// How often camera frames reach the model; `None`: every frame.
    #[host(default = None)]
    pub video_sampler: Option<VoiceActivityVideoSampler>,
    /// A custom `video_sampler` callable: the host pumps and gates; the session reads no camera.
    #[host(default = false)]
    pub host_video_sampler: bool,
    #[host(default = None)]
    pub host_transcription_output: Option<Arc<dyn TranscriptionOutput>>,
    #[host(default = false)]
    pub using_default_vad: bool,
    /// The end-of-turn hook's bound, in seconds; `None` is no hook and no wait.
    #[host(default = None)]
    pub hook_bound: Option<f64>,
    #[host(default = 3)]
    pub max_unrecoverable_errors: u32,
    #[host(default = None)]
    pub stt_context: Option<crate::turn::keyterms::SttContextConfig>,
    #[host(default = None)]
    pub keyterm_llm: Option<Arc<dyn Llm>>,
    #[host(default = None)]
    pub keyterm_tools: Option<HostRef>,
    /// The first agent's own `expressive`; `NOT_GIVEN` defers to the session's.
    pub agent_expressive: Maybe<Expressive>,
    /// Prefixes the ids the session mints for chat items; `None` mints a random one.
    #[host(default = None)]
    pub session_id: Option<String>,
    /// What the session's ids (speeches, chat items) are drawn from; `None` draws a random one.
    #[host(default = None)]
    pub id_seed: Option<u64>,
    /// Serve the remote session protocol (`lk agent simulate`, the dashboard, `lk agent
    /// console`) on the room's byte streams, or on `console`.
    #[host(default = None)]
    pub remote_session: Option<Arc<dyn crate::worker::remote_session::SessionPort>>,
    /// `lk agent console`'s socket: the session's audio input and output, and the remote
    /// session's transport.
    #[host(default = None)]
    pub console: Option<Arc<dyn crate::voice::console::ConsolePort>>,
    /// The job whose room this is: `start()` connects it beside the opening.
    #[host(default = None)]
    pub job: Option<Arc<dyn crate::worker::job::SessionJob>>,
    /// The job's run, when this is the job's primary session: the job ends once it closes.
    #[host(default = None)]
    pub job_run: Option<Arc<dyn crate::worker::ipc_host::JobExecution>>,
}

/// `VoiceSession(**kwargs)`'s options before the session holds them: the raw kwargs, read once,
/// and the session layer they became (plus every `update_options` so far).
#[crate::host(class(name = "SessionOptions"))]
pub trait SessionOptions: Clone + Send + Sync + Sized + 'static {
    #[host(new)]
    fn new(kwargs: SessionKwargs, conn_options: SessionConnOptions) -> Self;

    /// `update_options(..)` before the session runs, on the same `merge` the driver uses.
    #[host(call)]
    fn update(&self, update: UpdateKwargs);

    /// `override_options(..)` before the session runs: a layer over the base, named by the id
    /// returned. The session started over these options holds it until its release.
    #[host(call)]
    fn override_options(&self, update: UpdateKwargs) -> u64;

    /// The `override_options` block ended before the session ran.
    #[host(call)]
    fn release_override(&self, layer: u64);

    /// Update base provider references; returns only providers whose effective value changed.
    /// The runtime retains the host objects; the voice core resolves their resource identities.
    #[host(call)]
    fn update_providers(
        &self,
        providers: std::collections::BTreeMap<String, Option<HostRef>>,
    ) -> std::collections::BTreeMap<String, Option<HostRef>>;

    /// Attach providers to the same override id used by turn settings, before or after start.
    #[host(call)]
    fn override_providers(
        &self,
        layer: u64,
        providers: std::collections::BTreeMap<String, Option<HostRef>>,
    ) -> std::collections::BTreeMap<String, Option<HostRef>>;

    /// Release provider references and return the providers to restore. Idempotent.
    #[host(call)]
    fn release_providers(&self, layer: u64) -> std::collections::BTreeMap<String, Option<HostRef>>;

    /// The STT the session listens with now: the topmost held override's, else the base's;
    /// `None` when there is none or it was removed.
    #[host(getter)]
    fn stt(&self) -> Option<HostRef>;
    /// The TTS the session speaks with now, resolved as `stt` is.
    #[host(getter)]
    fn tts(&self) -> Option<HostRef>;
    /// The VAD the session runs now, resolved as `stt` is.
    #[host(getter)]
    fn vad(&self) -> Option<HostRef>;

    /// The resolved configuration over the host-supplied legs, as the dict `session.options` reads
    /// before `start()`.
    #[host(call)]
    fn resolved(&self, legs: SessionLegs) -> ResolvedSessionOptions;

    /// The turn detection mode the session's own settings name (the constructor's and every
    /// `update_options` before `start()`); `None` when automatic or a detector object.
    #[host(getter)]
    fn turn_detection(&self) -> Option<crate::voice::session_options::TurnDetection>;

    /// The interruption mode `VoiceSession(turn_handling=)` set; `None` when the session picks.
    #[host(getter)]
    fn interruption_mode(&self) -> Option<crate::voice::session_options::InterruptionMode>;
}

/// A built-in model slot of the session's provider layers.
#[crate::host(wire_strs)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModelSlot {
    Llm,
    Stt,
    Tts,
    Vad,
}

/// The io leg the host switches on or off. Video input is handled at the source.
#[crate::host(wire_enum)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub enum IoKind {
    AudioInput,
    AudioOutput,
    Transcription,
}

/// Why `drain()` was refused.
#[crate::host(wire_enum)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, crate::Vocabulary)]
pub enum DrainRefused {
    /// The loop ended with no close to answer the drain.
    Closing,
    /// Scheduling was resumed under the drain's pause: the agent runs again.
    ActivityChanging,
    /// A `VoiceTask` holds the floor; its parent waits on it.
    #[host(rename = "voice_task_running")]
    TaskRunning,
}

/// The public `VoiceSession`: assembled at construction, started at `start()`,
/// closed at `aclose()`; every other method is one command to its loop.
#[crate::host(class(name = "VoiceSession", native = crate::session::SessionCommands))]
pub trait VoiceSession: Send + Sync + Sized + 'static {
    /// What the hosting process lends the class.
    #[host(env)]
    type Env;

    #[host(class(name = "SessionOptions"))]
    type Options: SessionOptions;

    /// The room's microphone and video legs.
    #[host(class(name = "RoomAudioInput"))]
    type MicLeg;
    #[host(class(name = "RoomVideoInput"))]
    type CameraLeg;
    /// A speech `say()` / `generate_reply()` answers: the host's `_core.SpeechHandle`.
    #[host(class(name = "SpeechHandle"))]
    type Speech: Send + Sync + 'static;
    /// What `start_user_turn()` answers.
    #[host(class(name = "UserTurn"))]
    type UserTurn: Send + Sync + 'static;

    /// Assemble a session; the loop begins at `start()`. `room` supplies runtime room I/O, or no
    /// RTC attachment; `options` is the session layer `SessionOptions(kwargs)` built (none is an
    /// empty session layer).
    #[host(new)]
    fn new(
        env: &Self::Env,
        room: std::sync::Arc<dyn crate::voice::room_owner::SessionRoom>,
        args: VoiceSessionArgs,
        #[host(default = None)] options: Option<Self::Options>,
    ) -> Result<Self, crate::voice::rtc::RtcError>;

    /// Open the providers and run the loop beside the host event drain. Resolves once the host
    /// has handled the opening events.
    #[host(await)]
    fn start(&self) -> Result<BoxFuture<'static, Result<(), StartFailed>>, OpenRefused>;

    /// `session.usage`: the latest snapshot of the session's usage, settled once it closed.
    #[host(getter)]
    fn usage(&self) -> crate::usage::Usage;

    /// The session's part of its report (history and usage), read from the core now, or as its
    /// loop closed.
    #[host(await)]
    fn report(
        &self,
    ) -> Result<BoxFuture<'static, crate::telemetry::report::SessionReport>, SessionRefused>;

    /// `session.current_agent`: the host's agent the loop installed last, the task's while a
    /// `VoiceTask` holds the floor.
    #[host(getter)]
    fn current_agent(&self) -> Option<HostRef>;

    /// The room's microphone leg, unless `RoomIoConfig(audio_input=False)`, else `None`. A fresh
    /// handle each call over the same leg; safe before or after `start()`.
    #[host(getter)]
    fn audio_input(&self) -> Option<Self::MicLeg>;

    /// The room's video leg, when `RoomIoConfig(video_input=True)` asked for one, else `None`.
    #[host(getter)]
    fn video_input(&self) -> Option<Self::CameraLeg>;

    /// Record the session into `recorder`; `None` detaches. Safe before or after `start()`; the
    /// file's `finish` stays the host's.
    #[host(call)]
    fn attach_recorder(&self, recorder: Option<Arc<dyn crate::recorder::AudioRecorder>>);

    /// `Agent.update_options(stt=.., vad=.., llm=.., tts=..)` on a running agent: an in-place
    /// provider swap, not a handoff. Each leg is three-state; a given one goes under the agent's
    /// node when it overrides one.
    #[host(call)]
    #[allow(clippy::too_many_arguments, reason = "mirrors the Python method's keyword arguments")]
    fn update_models(
        &self,
        #[host(kw)] llm: Maybe<Option<Arc<dyn Llm>>>,
        tts: Maybe<Option<Arc<dyn Tts>>>,
        stt: Maybe<Option<Arc<dyn Stt>>>,
        vad: Maybe<Option<Arc<dyn Vad>>>,
        #[host(default = None)] llm_node: Option<Arc<dyn crate::voice::nodes::NodeFactory>>,
        #[host(default = None)] tts_node: Option<Arc<dyn crate::voice::nodes::NodeFactory>>,
        #[host(default = None)] stt_node: Option<Arc<dyn crate::voice::nodes::NodeFactory>>,
    ) -> Result<(), SessionRefused>;

    /// The handoff: replace the agent, keep the session. Resolves `True` once the agent is
    /// installed (`on_enter` issued, not returned), `False` when it was refused (closing).
    #[host(await)]
    fn update_agent(
        &self,
        frame: UpdateAgentArgs,
    ) -> Result<BoxFuture<'static, bool>, AgentRefused>;

    /// `VoiceTask.run()`: the task's agent, sent from inside a tool (`origin` is its
    /// captured tool identity). The agent holds the floor until one of its tools completes with a
    /// value the host validated, which this resolves to; the parent comes back without its hooks.
    /// A cancelled await ends the task, and every task it started, and puts the parent back.
    #[host(await)]
    fn run_voice_task(
        &self,
        frame: UpdateAgentArgs,
        #[host(kw, default = None)] origin: Option<VoiceCommandOrigin>,
        #[host(default = false)] opens_with_reply: bool,
        #[host(default = None)] dtmf: Option<DtmfTaskOptions>,
    ) -> Result<BoxFuture<'static, Result<VoiceTaskValue, VoiceTaskEnded>>, CommandRefused>;

    /// `GetDtmfTask`'s keypad half: the keys the linked participant presses, collected until
    /// `num_digits` arrived and a `timeout` (seconds) passed without a key, or `stop_event` was
    /// pressed. Resolves to the digits, space-separated; raises `VoiceTaskFailed` when the
    /// timeout fired short, and is cancelled when the session closes or another collection
    /// starts. With `ask_for_confirmation` the digits are read back instead and the task's
    /// `confirm_inputs` tool completes it. A cancelled await stops the collection.
    #[host(await)]
    fn collect_dtmf(
        &self,
        num_digits: usize,
        ask_for_confirmation: bool,
        timeout: f64,
        stop_event: crate::voice::workflows::dtmf::DtmfEvent,
    ) -> Result<BoxFuture<'static, Result<String, VoiceTaskEnded>>, CommandRefused>;

    /// An `AvatarSession`'s own measurements (its join and playback latency), recorded with the
    /// session's metrics.
    #[host(call)]
    fn report_avatar_metrics(
        &self,
        metrics: crate::metrics::base::AvatarMetrics,
    ) -> Result<(), SessionRefused>;

    /// `session.input.audio = ..` after `start()`; `None` detaches.
    #[host(call)]
    fn set_audio_input(&self, source: Option<Arc<dyn AudioInput>>) -> Result<(), SessionRefused>;

    /// `session.input.video = ..` after `start()`: the video pump reads the new source, or stops
    /// on `None`.
    #[host(call)]
    fn set_video_input(&self, source: Option<Arc<dyn VideoInput>>) -> Result<(), SessionRefused>;

    /// Select the destination for subsequent output segments. Current work retains its admitted
    /// binding, including when the same endpoint object is selected again.
    #[host(call)]
    fn set_audio_output(&self, sink: Option<Arc<dyn AudioOutput>>) -> Result<(), SessionRefused>;

    /// `session.output.transcription = ..` after `start()`: the next reply forwards into the new
    /// leg; one in flight keeps the leg it started with.
    #[host(call)]
    fn set_transcription_output(
        &self,
        sink: Option<Arc<dyn TranscriptionOutput>>,
    ) -> Result<(), SessionRefused>;

    /// `Agent.update_tools()` on a running agent. All three parts go together: the agent hosts
    /// its tools.
    #[host(call)]
    fn update_tools(
        &self,
        tools: Option<Vec<ToolSpec>>,
        #[host(kw)] tools_host: Option<HostRef>,
        voice_agent: Option<Arc<dyn crate::agent::AgentFrame>>,
    ) -> Result<(), SessionRefused>;

    /// `VoiceSession.update_options(..)` on a running session: merged into its session layer and
    /// re-resolved; `expressive` reaches the next reply, `keyterms` replace the user's list. A turn
    /// detector object is refused: swapping the detector of a running session is not ported.
    #[host(call)]
    fn update_turn_options(&self, update: UpdateKwargs) -> Result<(), CommandRefused>;

    /// `override_options(..)` on a running session: a layer over the base until
    /// `release_override` names the id returned. Refused as `update_turn_options` refuses.
    #[host(call)]
    fn override_options(&self, update: UpdateKwargs) -> Result<u64, CommandRefused>;

    /// The `override_options` block ended, however it ended. A closed session has nothing left
    /// to restore.
    #[host(call)]
    fn release_override(&self, layer: u64);

    /// The core's accepted configuration; `None` for a session built without options.
    #[host(call)]
    fn resolved_options(&self) -> Option<ResolvedSessionOptions>;

    /// `AgentActivity.push_video(frame)`: one sampled frame, on its way to the model. `False`
    /// when the loop did not take it (not started or closed); a non-image part raises.
    #[host(call)]
    fn push_video(&self, content: crate::ChatContent) -> Result<bool, NotAnImage>;

    /// `generate_reply()`: reply now, with no end of turn behind it. The overrides apply to this
    /// reply only; `tools` narrows the driving agent's tools to these names (its provider-owned
    /// tools stay), refused on a realtime model as `chat_ctx` is. Sent from the agent's
    /// `on_enter`, it is that hook's reply.
    #[host(call)]
    #[allow(clippy::too_many_arguments, reason = "mirrors the Python method's keyword arguments")]
    fn generate_reply(
        &self,
        #[host(kw, default = None)] user_input: Option<String>,
        #[host(default = None)] instructions: Option<String>,
        #[host(default = None)] tool_choice: Option<crate::ToolChoice>,
        #[host(default = None)] tools: Option<Vec<String>>,
        #[host(default = None)] allow_interruptions: Option<bool>,
        #[host(default = None)] chat_ctx: Option<Vec<ChatItem>>,
        #[host(default = None)] origin: Option<VoiceCommandOrigin>,
    ) -> Result<std::sync::Arc<Self::Speech>, CommandRefused>;

    /// `IVRActivity.start()`: `max_silence` is `max_silence_duration` in seconds; `tools` is
    /// `IVRActivity.tools`. A second start is journalled, not run.
    #[host(call)]
    fn ivr_start(
        &self,
        #[host(default = 5.0)] max_silence: f64,
        #[host(default = None)] tools: Option<Vec<ToolSpec>>,
        #[host(kw, default = None)] tools_host: Option<HostRef>,
    ) -> Result<(), CommandRefused>;

    /// `AMD._run`: the answering-machine detector over its config, classifier LLM, tools and
    /// optional STT. It listens once the callee answers in the session's room; the verdict comes
    /// back as `amd_result`. Returns false if another detector is already attached; the host
    /// must not publish a rejected detector as the session's owner.
    #[host(call)]
    fn attach_amd(
        &self,
        cfg: crate::voice::amd::AmdConfigKwargs,
        llm: Arc<dyn Llm>,
        tools: Option<HostRef>,
        stt: Option<Arc<dyn Stt>>,
        participant_identity: Option<String>,
    ) -> Result<bool, CommandRefused>;

    /// `_aclose_impl`: the hooks' `closing`, the close itself, the turn-detector stream, the
    /// remote session host, the room io, then the session's toolsets. Idempotent: a second call
    /// waits for the first.
    #[host(await)]
    fn aclose(
        &self,
        #[host(kw, default = "user_initiated")] reason: String,
        #[host(default = false)] drain: bool,
    ) -> Result<BoxFuture<'static, ()>, UnknownCloseReason>;

    /// `VoiceSession.shutdown(drain=)`: `aclose` without waiting for it.
    #[host(call)]
    fn shutdown(&self, #[host(kw, default = true)] drain: bool);

    /// `RoomIO.set_participant(identity)`: point the audio input and the user transcript at
    /// someone else. `None` unlinks.
    #[host(await)]
    fn set_participant(
        &self,
        identity: Option<String>,
    ) -> BoxFuture<'static, crate::voice::io::Result<()>>;

    /// `RunContext.with_filler(..)` entered for tool `call_id` of `speech_id`: after `delay` s
    /// idle say or ask `source`, then repeat every `interval`. Returns the scope's number.
    #[host(call)]
    #[allow(clippy::too_many_arguments, reason = "mirrors the Python method's keyword arguments")]
    fn filler_start(
        &self,
        call_id: String,
        speech_id: String,
        source: FillerSource,
        #[host(kw)] delay: f64,
        #[host(default = None)] interval: Option<f64>,
        #[host(default = None)] max_steps: Option<u32>,
        #[host(default = None)] origin: Option<VoiceCommandOrigin>,
    ) -> Result<u64, CommandRefused>;

    /// `with_filler`'s exit; a no-op once the session closed.
    #[host(call)]
    fn filler_stop(&self, id: u64);

    /// Attach or detach a decision guardrail for subsequent turns.
    #[host(call)]
    fn set_guardrail(&self, guardrail: Option<Arc<dyn crate::voice::session_effects::Guardrail>>);

    /// Internal turn reset: drop the open turn and everything accumulated for it.
    #[host(call)]
    fn clear_user_turn(&self) -> Result<(), SessionRefused>;

    /// `start_user_turn()`: open a user turn now. It interrupts the agent, and only its `end()`
    /// or `cancel()` closes it. Refused while another is open.
    #[host(call)]
    fn start_user_turn(&self) -> Result<std::sync::Arc<Self::UserTurn>, UserTurnRefused>;

    /// `Agent.update_instructions()` on the agent that is already driving.
    #[host(call)]
    fn update_instructions(&self, instructions: String) -> Result<(), SessionRefused>;

    /// `input.set_audio_enabled` / `output.set_audio_enabled` /
    /// `output.set_transcription_enabled`.
    #[host(call)]
    fn set_io_enabled(&self, leg: IoKind, enabled: bool) -> Result<(), CommandRefused>;

    /// `RunContext.update()` after the first (an `update` outcome), or a detached tool's end.
    #[host(call)]
    fn tool_update(
        &self,
        invocation_id: String,
        operation: u64,
        call_id: String,
        report: crate::llm::tool_executor::ToolReport,
    ) -> Result<(), CommandRefused>;

    #[host(await)]
    fn tool_progress(
        &self,
        invocation_id: String,
        operation: u64,
        call_id: String,
        report: crate::llm::tool_executor::ToolReport,
    ) -> Result<BoxFuture<'static, Result<(), crate::errors::ProviderError>>, CommandRefused>;

    /// Enqueue an exact output under the originating tool's native identity. The returned
    /// awaitable only watches the independent say speech for its outcome; dropping it never
    /// cancels that speech.
    #[host(await)]
    fn tool_say(
        &self,
        invocation_id: String,
        operation: u64,
        call_id: String,
        text: String,
    ) -> Result<BoxFuture<'static, crate::agent::run::SayOutcome>, CommandRefused>;

    /// `Agent.update_chat_ctx()` on a running agent: replace the context.
    #[host(call)]
    fn update_chat_ctx(&self, items: Vec<ChatItem>) -> Result<(), SessionRefused>;

    /// `VoiceSession.interrupt(force=)`: the current and queued speeches up to the first
    /// uninterruptible; answers when they are done, or with the refusal.
    #[host(await)]
    fn interrupt(
        &self,
        #[host(kw, default = false)] force: bool,
    ) -> Result<BoxFuture<'static, Result<(), NotInterruptible>>, SessionRefused>;

    /// `VoiceSession.drain()`: the driving agent's `on_exit`, then scheduling paused until no
    /// speech is left. Answers `None`, or why it was refused.
    #[host(await)]
    fn drain(&self) -> Result<BoxFuture<'static, Option<DrainRefused>>, SessionRefused>;

    /// `VoiceSession.wait_for_idle()`: answers when the session is idle (no hold but `hold`).
    #[host(await)]
    fn wait_for_idle(
        &self,
        #[host(kw, default = None)] hold: Option<u64>,
        #[host(kw, default = None)] origin: Option<VoiceCommandOrigin>,
    ) -> Result<BoxFuture<'static, Result<(), IdleRefused>>, SessionRefused>;

    /// `RunContext.foreground()`: wait for idle, then hold the floor until `release_idle_hold`.
    /// Answers the hold's id.
    #[host(await)]
    fn wait_for_idle_and_hold(
        &self,
        #[host(kw, default = None)] origin: Option<VoiceCommandOrigin>,
    ) -> Result<BoxFuture<'static, Result<u64, IdleRefused>>, CommandRefused>;

    /// `_wait_for_idle_and_hold`'s exit. A hold the loop no longer has is a no-op.
    #[host(call)]
    fn release_idle_hold(&self, hold: u64);

    /// `VoiceSession._claim_user_turn()`'s enter: pins the user state to `speaking` and holds
    /// `wait_for_idle` open. Reentrant.
    #[host(call)]
    fn claim_user_turn(&self) -> Result<(), SessionRefused>;

    /// `_claim_user_turn()`'s exit: the last release re-derives the user state.
    #[host(call)]
    fn release_user_turn(&self);

    /// `VoiceSession._run(user_input=)`, answered on the stream: every run event carries `host`,
    /// the host's run recorder.
    #[host(call)]
    fn run(
        &self,
        #[host(kw, default = None)] user_input: Option<String>,
        #[host(default = None)] origin: Option<VoiceCommandOrigin>,
        #[host(default = None)] host: Option<HostRef>,
    ) -> Result<(), CommandRefused>;

    /// `say()`: speak `text` without the LLM, the words given or a stream of them read to its
    /// end. With `audio`, those frames play instead of the TTS and `text`, a `str`, is still
    /// committed. The handle is the promise the session fulfils.
    #[host(call)]
    fn say(
        &self,
        text: crate::OneOrStream<String>,
        #[host(kw, default = None)] audio: Option<Box<dyn crate::StreamOutput<crate::AudioFrame>>>,
        #[host(default = None)] allow_interruptions: Option<bool>,
        #[host(default = true)] add_to_chat_ctx: bool,
        #[host(default = None)] origin: Option<VoiceCommandOrigin>,
    ) -> Result<std::sync::Arc<Self::Speech>, CommandRefused>;

    /// `_start_ivr_detection(transcript)`: a final the navigator counts as if heard.
    #[host(call)]
    fn ivr_final(&self, text: String) -> Result<(), SessionRefused>;

    /// `AMD.started`: the detector listens (the callee answered, no verdict out yet).
    #[host(call)]
    fn amd_listening(&self) -> bool;

    /// `AMD.execute()`'s interrupt and `_resume_authorization()`, after its IVR hand-off.
    #[host(await)]
    fn amd_execute(&self) -> Result<BoxFuture<'static, ()>, SessionRefused>;

    /// `AMD.aclose()`. Idempotent.
    #[host(await)]
    fn amd_close(&self) -> Result<BoxFuture<'static, ()>, SessionRefused>;

    /// `session.keyterms`: the list the recogniser was last handed; `None` before any push.
    #[host(call)]
    fn keyterms(&self) -> Option<Vec<String>>;

    /// `Agent.chat_ctx` of the driving agent; empty before `start()`.
    #[host(call)]
    fn agent_chat_ctx(&self) -> Vec<ChatItem>;

    /// Internal turn commit: flush, wait for the final, commit, answer with the
    /// transcript. Runs whether or not awaited; a newer commit supersedes it.
    #[host(await)]
    fn commit_user_turn(
        &self,
        #[host(kw, default = 2.0)] transcript_timeout: f64,
        #[host(default = 2.0)] stt_flush_duration: f64,
        #[host(default = false)] skip_reply: bool,
    ) -> Result<BoxFuture<'static, Result<String, CommitSuperseded>>, SessionRefused>;
}

#[crate::host(exceptions(
    module = "voice_task_errors",
    path = "livekit.agents.voice.agent_session",
    classes(VoiceTaskFailed(
        base = "livekit.agents.llm.tool_context.ToolError",
        doc = "The live task failed; its reason is the model-visible tool error message."
    ))
))]
const _: () = ();

/// `RunContext`'s hold of the call's floor.
#[crate::host(facade(
    path = "livekit.agents.voice.events",
    name = "RunContext",
    extended,
    generic = "Context_T"
))]
pub trait RunContextFacade {
    /// The call's session, read at each use; refused outside a call.
    #[host(delegate = "_call()._core")]
    type Call: VoiceSession;

    /// Wait for idle, then hold the floor while interactive work runs (a `say`), so no other
    /// speech or deferred tool reply lands in between.
    #[host(
        via = Call,
        native = wait_for_idle_and_hold,
        exit = release_idle_hold,
        bind(origin = "_origin"),
        yields = "_call()",
        annotation(ret = "..voice.agent_session.VoiceSession[Context_T]")
    )]
    async fn foreground(&self) -> Result<(), IdleRefused>;

    /// Schedule filler speech while a long-running step blocks the tool.
    ///
    /// After `delay` seconds of continuous idle, `source` is spoken (a string) or asked (a
    /// callable taking the step count, returning text, a handle it spoke itself, or `None` to
    /// skip this fire); with `interval` set it repeats, up to `max_steps`.
    #[host(
        via = Call,
        native = filler_start,
        exit = filler_stop,
        bind(
            call_id = "function_call.call_id",
            speech_id = "speech_handle.id",
            origin = "_origin"
        )
    )]
    async fn with_filler(
        &self,
        source: FillerSource,
        #[host(kw, default = 0.0)] delay: f64,
        #[host(default = None)] interval: Option<f64>,
        #[host(default = None)] max_steps: Option<u32>,
    ) -> Result<(), CommandRefused>;
}
