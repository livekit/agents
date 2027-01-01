use lk_agents_abi::voice::events::{AgentState, DiagnosticLevel, UserState};
// The host records that are these events' payloads as they are.
pub use lk_agents_abi::voice::events::{
    AgentBackchannelOpportunityEvent, EndOfSpeechEvent, ErrorSource, OverlapInterruptionEvent,
    PreemptiveGenerationEvent, RunRefusal, SpeechOutcome, StartOfSpeechEvent, UserTurnEndedEvent,
    UserTurnExceededEvent, UserTurnResult, UserTurnStartedEvent,
};
use lk_agents_abi::{SpeechEvent, Ts};
use std::sync::Arc;
use std::time::Duration;

/// Which leg failed, whether the attempt loop goes on (`recoverable`),
/// and the error itself (a `ProviderError::Host` is moved, never stringified).
#[derive(Debug, Clone, PartialEq)]
pub struct ErrorEvent {
    pub source: ErrorSource,
    pub recoverable: bool,
    pub error: lk_agents_abi::errors::ProviderError,
    /// The speech whose request failed; `None` for the STT leg and the realtime socket.
    pub speech: Option<crate::agent_session::machine::activity::scheduling::SpeechId>,
    /// The input processor that failed, for [`ErrorSource::AudioProcessing`].
    pub processor_failure: Option<lk_agents_abi::voice::rtc::ProcessorFailure>,
}

impl ErrorEvent {
    /// A provider leg's failure.
    pub fn provider(
        source: ErrorSource,
        recoverable: bool,
        error: lk_agents_abi::errors::ProviderError,
        speech: Option<crate::agent_session::machine::activity::scheduling::SpeechId>,
    ) -> Self {
        ErrorEvent { source, recoverable, error, speech, processor_failure: None }
    }

    /// Without the processor's host objects, which the journal would pin.
    fn journal_form(&self) -> ErrorEvent {
        ErrorEvent { error: journal_error(&self.error), processor_failure: None, ..self.clone() }
    }
}

impl SessionEvent {
    /// The event as the journal keeps it: a `ProviderError::Host` replaced by a `Local` copy, so
    /// the journal never pins a host exception.
    pub fn journal_form(&self) -> SessionEvent {
        match self {
            SessionEvent::Error(e) => SessionEvent::Error(Box::new(e.journal_form())),
            SessionEvent::Close { reason, error } => SessionEvent::Close {
                reason: *reason,
                error: error.as_ref().map(ErrorEvent::journal_form),
            },
            other => other.clone(),
        }
    }
}

fn journal_error(
    error: &lk_agents_abi::errors::ProviderError,
) -> lk_agents_abi::errors::ProviderError {
    use lk_agents_abi::errors::{ApiError, ApiErrorKind, ErrorKind, ProviderError};
    match error {
        ProviderError::Host { error, api_kind, error_kind, retryable, status_code, said } => {
            ProviderError::Local(ApiError {
                kind: api_kind.unwrap_or(ApiErrorKind::Api),
                error_kind: error_kind.unwrap_or(ErrorKind::Server),
                message: error.to_string(),
                retryable: *retryable,
                status_code: *status_code,
                body: None,
                request_id: None,
                timeout: None,
                cause: None,
                said: said.clone(),
            })
        }
        ProviderError::Local(api) => ProviderError::Local(api.clone()),
    }
}

/// `EotPredictionEvent`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EotPredictionEvent {
    pub probability: f64,
    pub threshold: f64,
    /// Server-side inference time in seconds; `0.0` when the detector reports none.
    pub inference_duration: f64,
    pub delay: std::time::Duration,
}

/// One transcript reaching the session (becomes `user_input_transcribed`). Boxed in
/// [`SessionEvent`]: [`SpeechEvent`] is large.
#[derive(Debug, Clone, PartialEq)]
pub struct UserTranscriptEvent {
    /// Whether the realtime provider supplied a turn start timestamp.
    pub has_onset: bool,
    pub ev: SpeechEvent,
    /// `is_final` on the wire. Preflight transcripts are not final; a manual commit re-emits a held
    /// interim as final.
    pub is_final: bool,
    /// `None` when the session has no trusted VAD.
    pub speaking: Option<bool>,
    /// Shared by every segment; `None` from the turn machine,
    /// stamped by the driver.
    pub item_id: Option<String>,
    /// The room transcription segment it shows in: empty from the turn machine, named by the
    /// driver.
    pub segment: String,
}

/// The end-of-turn info, as much of it as the host needs.
#[derive(Debug, Clone, PartialEq)]
pub struct UserTurnCompletedEvent {
    /// The turn that ended. A `TurnCommand::HookDone` answers for this turn and no other.
    pub turn: crate::audio_recognition::TurnId,
    pub new_transcript: String,
    pub transcript_confidence: f64,
}

/// VAD heard speech and no transcript arrived.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TranscriptionTimeoutEvent {
    /// Total VAD speech this turn that produced no transcript, summed across segments.
    pub speech_duration: Duration,
    pub turn_start: Ts,
}

/// A sentence the core decided and only the host can say: a core crate has no logger. `message` is
/// stable (users grep for it); `fields` are its log extras, `lk.pii.*` included.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticEvent {
    pub level: DiagnosticLevel,
    pub message: &'static str,
    pub fields: Vec<(&'static str, String)>,
}

impl DiagnosticEvent {
    pub fn wire(&self) -> lk_agents_abi::voice::events::DiagnosticWire {
        lk_agents_abi::voice::events::DiagnosticWire {
            level: self.level,
            message: self.message.to_owned(),
            fields: self.fields.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect(),
        }
    }

    pub fn warning(message: &'static str) -> Self {
        DiagnosticEvent { level: DiagnosticLevel::Warning, message, fields: Vec::new() }
    }

    pub fn info(message: &'static str) -> Self {
        DiagnosticEvent { level: DiagnosticLevel::Info, message, fields: Vec::new() }
    }

    pub fn error(message: &'static str) -> Self {
        DiagnosticEvent { level: DiagnosticLevel::Error, message, fields: Vec::new() }
    }

    pub fn with(mut self, key: &'static str, value: impl Into<String>) -> Self {
        self.fields.push((key, value.into()));
        self
    }
}

/// The sentences the core says; `tools/check-diagnostics.py` checks them verbatim.
pub mod diagnostics {
    pub const OUTPUT_UNSETTLED: &str =
        "output cleanup is incomplete; retaining its playback binding";

    pub const USER_TURN_END_TIMEOUT: &str =
        "the released user turn's STT did not deliver every final in time; committing what arrived";

    pub const SCHEDULING_PAUSED: &str = "skipping reply to user input, speech scheduling is paused";

    /// The turn is dropped, the speech plays on.
    pub const UNINTERRUPTIBLE_SPEECH: &str =
        "skipping reply to user input, current speech generation cannot be interrupted";

    /// Error level: a call answering `tool_choice="none"` is dropped, so the budget's forced
    /// `"none"` ends the turn.
    pub const TOOL_CHOICE_NONE: &str =
        "received a tool call with tool_choice set to 'none', ignoring";

    pub const MAX_TOOL_STEPS: &str = "maximum number of function calls steps reached, generating final response with tool_choice='none'";

    /// A tool kept raising `ModelRetry` past its budget (`Retries.tools`): the reply ends.
    pub const TOOL_RETRIES_EXCEEDED: &str = "tool exceeded its max retries count, ending the reply";

    pub const HISTORY_CONFLICT: &str = "voice history conflicts with storage";
    pub const HISTORY_REBASED: &str = "voice history rebased from storage";
}

/// One session run, numbered by the driver; tags what the run owns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RunId(pub u64);

/// A run as its events name it: the driver's number and the host's own object for it (`None` when
/// the host passed none).
#[derive(Debug, Clone, PartialEq)]
pub struct RunRef {
    pub id: RunId,
    pub host: Option<lk_agents_abi::HostRef>,
}

/// What a speech's reply settles the open run with, when the run ends on that speech.
#[derive(Debug, Clone, PartialEq)]
pub enum RunOutcome {
    /// The agent accepted `final_output`, validated as `validation`.
    Completed {
        validation: lk_agents_abi::agent::run::ValidationId,
        final_output: lk_agents_abi::HostRef,
    },
    /// The run ends on a question for the person (`InputRequired`).
    InputRequired(lk_agents_abi::agent::run::RunQuestion),
    /// The reply ended on a framework outcome, as `agent.run()` raises it.
    Failed(lk_agents_abi::agent::run::RunError),
}

/// Why a run settled without a result, as a text run's `Failed` update reads.
#[derive(Debug, Clone, PartialEq)]
pub struct RunFailure {
    pub error: lk_agents_abi::agent::run::RunError,
    /// The provider failure the run's last speech ended on.
    pub provider_error: Option<lk_agents_abi::errors::ProviderError>,
    pub input_requirements: Vec<lk_agents_abi::agent::run::RunInputRequirement>,
}

/// One entry of a tool call's lifecycle (`ToolExecutionUpdatedEvent.update`).
#[derive(Debug, Clone, PartialEq)]
pub enum ToolLifecycle {
    Started {
        call: lk_agents_abi::FunctionCall,
    },
    /// `ctx.update(message)`: `id` is the unique call item ID first, then `{item_id}_update_N`.
    /// `call_id` retains the provider's ID, which may be reused by a later invocation.
    Updated {
        id: String,
        call_id: String,
        message: String,
    },
    /// The call's single terminal entry (`{item_id}_final` once detached); `message` is `None`
    /// when there is nothing to voice.
    Ended {
        id: String,
        call_id: String,
        message: Option<String>,
        status: ToolEndStatus,
    },
    /// The deferred reply covering `update_ids`: `Scheduled`, then one of the three ends.
    Reply {
        update_ids: Vec<String>,
        status: ToolReplyStatus,
        speech: crate::agent_session::machine::activity::scheduling::SpeechId,
    },
}

impl ToolLifecycle {
    pub fn wire(&self) -> lk_agents_abi::voice::events::ToolUpdate {
        use lk_agents_abi::voice::events as w;
        match self {
            ToolLifecycle::Started { call } => {
                w::ToolUpdate::Started(w::ToolCallStarted { function_call: call.clone() })
            }
            ToolLifecycle::Updated { id, call_id, message } => {
                w::ToolUpdate::Updated(w::ToolCallUpdated {
                    id: id.clone(),
                    call_id: call_id.clone(),
                    message: message.clone(),
                })
            }
            ToolLifecycle::Ended { id, call_id, message, status } => {
                w::ToolUpdate::Ended(w::ToolCallEnded {
                    id: id.clone(),
                    call_id: call_id.clone(),
                    message: message.clone(),
                    status: *status,
                })
            }
            ToolLifecycle::Reply { update_ids, status, speech } => {
                w::ToolUpdate::Reply(w::ToolReplyUpdated {
                    update_ids: update_ids.clone(),
                    status: *status,
                    speech_id: speech.to_string(),
                })
            }
        }
    }
}

pub use lk_agents_abi::voice::events::{ToolEndStatus, ToolReplyStatus};

/// Machines hold no wall clock; the driver stamps.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[derive(lk_agents_abi::Vocabulary)]
pub enum SessionEvent {
    HistoryReloaded {
        items: Vec<lk_agents_abi::ChatItem>,
    },
    Diagnostic(DiagnosticEvent),
    EotPrediction(EotPredictionEvent),
    AgentBackchannelOpportunity(AgentBackchannelOpportunityEvent),
    UserInputTranscribed(Box<UserTranscriptEvent>),
    /// The final of words a turn committed as an interim came: `segment`, the room segment that
    /// showed them, now reads `text`, and so do they in the user message `item_id`, when the turn
    /// made one.
    UserInputCorrected {
        segment: String,
        item_id: Option<String>,
        text: String,
    },
    StartOfSpeech(StartOfSpeechEvent),
    EndOfSpeech(EndOfSpeechEvent),
    PreemptiveGeneration(PreemptiveGenerationEvent),
    UserTurnExceeded(UserTurnExceededEvent),
    UserTurnStarted(UserTurnStartedEvent),
    UserTurnEnded(UserTurnEndedEvent),
    UserTranscriptionTimeout(TranscriptionTimeoutEvent),
    /// `on_backchannel_confirmed`: the driver clears the realtime model's buffered audio.
    BackchannelConfirmed,
    /// `on_interruption`: the overlap was a real interruption.
    OverlapInterruption(OverlapInterruptionEvent),
    /// `AgentFalseInterruptionEvent`; `resumed` is `false` when resolved without resuming.
    AgentFalseInterruption {
        resumed: bool,
    },
    /// The user's turn ended, emitted before the commit verdict (`on_end_of_turn`) so AMD's release
    /// gate hears it. It cannot veto the reply.
    UserTurnCompleted(UserTurnCompletedEvent),
    /// A speech was created, for every kind: the host's `speech_created` and
    /// `session.current_speech` for speeches it did not start itself.
    SpeechCreated {
        speech: crate::agent_session::machine::activity::scheduling::SpeechId,
        kind: crate::agent_session::machine::activity::scheduling::SpeechKind,
        /// The host asked for this one (`say()`, `generate_reply()`).
        user_initiated: bool,
    },
    /// Decided here, applied by the host.
    AgentStateChanged {
        old: AgentState,
        new: AgentState,
    },
    /// The spans and measurements that ended this step (`telemetry`), for the exporter; never
    /// the host's.
    Telemetry(Arc<Vec<lk_agents_abi::telemetry::record::Record>>),
    /// The user state moved (the driver is the one writer). `at` is the edge's own
    /// back-dated instant, or the away timer's deadline.
    UserStateChanged {
        old: UserState,
        new: UserState,
        at: Ts,
    },
    /// `function_tools_executed`: one batch of tool calls, with their outputs.
    FunctionToolsExecuted(Box<crate::tool_executor::ToolsExecutedEvent>),
    /// `tool_execution_updated`: one call's start, updates, terminal entry and deferred reply.
    ToolExecutionUpdated(ToolLifecycle),
    /// A speech ended, for every kind and cause, after every `ItemAdded` it produced; the handle is
    /// already `done()`.
    SpeechDone {
        speech: crate::agent_session::machine::activity::scheduling::SpeechId,
        outcome: SpeechOutcome,
    },
    /// The floor changed hands (`None`: free); once per cycle, after the cycle's other effects.
    FloorChanged {
        holder: Option<crate::agent_session::machine::activity::scheduling::SpeechId>,
    },
    /// The AMD machine released its verdict, once per machine.
    AmdResult {
        verdict: lk_agents_abi::voice::amd::AmdPrediction,
    },
    /// One provider metrics record (`metrics_collected`), computed by the driver or handed in by the
    /// host (`Command::HostMetrics`). `speech` is the speech it belongs to.
    MetricsCollected {
        metrics: Box<lk_agents_abi::metrics::base::AgentMetrics>,
        speech: Option<crate::agent_session::machine::activity::scheduling::SpeechId>,
        /// Already in the session's usage: a recognition stream's report, added to its request
        /// where it was built.
        counted: bool,
    },
    /// A provider failed (`AgentActivity._on_error`), one per failed attempt, before the close policy.
    Error(Box<ErrorEvent>),
    /// `overlapping_speech`: the interruption detector's verdict, as it reported it.
    OverlappingSpeech(Arc<lk_agents_abi::voice::events::OverlappingSpeechEvent>),
    /// The session closed: the last event. `error` is set for a `CloseReason::Error` close.
    Close {
        reason: lk_agents_abi::voice::events::CloseReason,
        error: Option<ErrorEvent>,
    },
    ConversationItemAdded {
        item: Box<lk_agents_abi::ChatItem>,
        /// Which agent produced it, as the host's opaque id. Stamped here because only the loop
        /// orders a handoff turn's items before the swap.
        agent: String,
        source: crate::agent::Source,
        /// Which of the host's two projections take it; the host decides nothing by item kind.
        visibility: crate::agent::Visibility,
        /// The input requests this message presented to the person: recorded once the host
        /// holds the item, so nothing reads them presented before the message is in history.
        presents: Vec<lk_agents_abi::session::InputRequestRef>,
    },
    /// `requests` were presented by `message_id`, an item the host was already told of: recorded
    /// once the host holds every event before this one.
    InputPresented {
        requests: Vec<lk_agents_abi::session::InputRequestRef>,
        message_id: String,
    },
    /// The arriving agent took over the leaving agent's conversation. `items` were already
    /// announced under `from`; no new `ItemAdded`.
    ContextCarried {
        from: String,
        to: String,
        items: Vec<String>,
    },
    /// `Command::Run` opened a run; everything asked for until `RunSettled` is the run's.
    RunStarted {
        run: RunRef,
    },
    /// `Command::Run` opened nothing; the host raises the error for the cause.
    RunRefused {
        cause: RunRefusal,
        host: Option<lk_agents_abi::HostRef>,
    },
    /// The run is over: settled as a text run settles, or failed.
    RunSettled {
        run: RunRef,
        result: Result<Box<lk_agents_abi::agent::run::RunSettled>, RunFailure>,
    },
}
