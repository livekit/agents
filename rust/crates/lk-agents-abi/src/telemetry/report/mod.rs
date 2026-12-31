use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::decl::SpanValue;
use serde_json::Value;

use crate::ChatItem;
use crate::usage::Usage;
use crate::voice::events::CloseReason;

pub mod records;

/// Capture settings supplied by the server or an individual session.
#[crate::host(record(module = "telemetry", extract, emit))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RecordingRequest {
    #[host(default = None)]
    pub audio: Option<bool>,
    #[host(default = None)]
    pub traces: Option<bool>,
    #[host(default = None)]
    pub logs: Option<bool>,
    #[host(default = None)]
    pub transcript: Option<bool>,
    #[host(default = None)]
    pub redaction: Option<bool>,
}

/// What the session records to LiveKit Cloud. Every part is on unless the session turns it off.
///
/// `redaction = False` never disables project-level redaction; it only declines to ask for it.
#[crate::host(record(module = "telemetry", extract, emit))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RecordingOptions {
    #[host(default = true)]
    pub audio: bool,
    #[host(default = true)]
    pub traces: bool,
    #[host(default = true)]
    pub logs: bool,
    #[host(default = true)]
    pub transcript: bool,
    /// Not a recorded part: `recording_enabled` ignores it.
    #[host(default = false)]
    pub redaction: bool,
}

impl Default for RecordingOptions {
    fn default() -> Self {
        RecordingOptions {
            audio: true,
            traces: true,
            logs: true,
            transcript: true,
            redaction: false,
        }
    }
}

impl RecordingOptions {
    /// Redaction alone does not enable recording.
    pub fn recording_enabled(&self) -> bool {
        self.audio || self.traces || self.logs || self.transcript
    }
}

/// One judge's judgment of the session.
#[crate::host(record(module = "telemetry", extract, emit))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EvaluationRecord {
    pub name: String,
    pub tag: String,
    pub verdict: crate::evals::JudgeVerdict,
    pub reasoning: String,
    pub instructions: String,
}

/// The session outcome. `"fail"` bumps the outcome record's severity.
#[crate::host(record(module = "telemetry", extract, emit))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, SpanValue, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Success,
    Fail,
}

/// Public because the outcome is derived from tag *presence*.
pub const TAG_SUCCESS: &str = "lk.success";
pub const TAG_FAIL: &str = "lk.fail";

/// One tag of the session, with its optional structured metadata and when it was added.
#[crate::host(record(module = "telemetry", extract, emit))]
#[derive(Debug, Clone, PartialEq)]
pub struct ReportTag {
    pub name: String,
    pub metadata: Option<Value>,
    /// Unix seconds.
    pub timestamp: f64,
}

/// The session's outcome and the reason given with it.
#[crate::host(record(module = "telemetry", extract, emit))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReportOutcome {
    pub outcome: Outcome,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl From<CloseReason> for livekit_protocol::agent::CloseReason {
    fn from(reason: CloseReason) -> Self {
        match reason {
            CloseReason::Error => Self::CrError,
            CloseReason::JobShutdown => Self::CrJobShutdown,
            CloseReason::ParticipantDisconnected => Self::CrParticipantDisconnected,
            CloseReason::UserInitiated => Self::CrUserInitiated,
            CloseReason::TaskCompleted => Self::CrCompleted,
        }
    }
}

/// A tag with metadata; the tag log's `tag`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TagMetadata {
    pub name: String,
    /// The application's metadata, as it gave it.
    pub metadata: Value,
}

/// The session events a report keeps; any other is refused.
#[crate::host(wire_strs(msg = format!("unknown report event {s:?}")))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReportEventKind {
    UserStateChanged,
    AgentStateChanged,
    UserTranscriptionTimeout,
    Error,
    Close,
    UserInputTranscribed,
    ConversationItemAdded,
    FunctionToolsExecuted,
    ToolExecutionUpdated,
    AgentFalseInterruption,
}

/// The summary of one voice session: its transcript, usage, options, events, tags and
/// evaluations, and its audio recording. One snapshot every reader shares: `on_session_end`
/// (through `JobContext.make_session_report()`), the Cloud records and the recording upload.
#[crate::host(record(module = "telemetry", extract, emit))]
#[derive(Debug, Clone, Default)]
pub struct SessionReport {
    pub job_id: String,
    pub room_id: String,
    pub room: String,
    /// The name the agent was dispatched with.
    #[host(default = "")]
    pub agent_name: String,
    /// The resolved session options, its recording options under `recording_options`.
    pub options: Value,
    /// The session's events, as dictionaries.
    #[host(default_factory = "list")]
    pub events: Vec<Value>,
    pub chat_history: Vec<ChatItem>,
    /// The span of the turn each chat item belongs to, by item id.
    #[host(default_factory = "dict")]
    pub turns: std::collections::BTreeMap<String, super::record::SpanContext>,
    pub usage: Usage,
    #[host(default_factory = "list")]
    pub tags: Vec<ReportTag>,
    #[host(default_factory = "list")]
    pub evaluations: Vec<EvaluationRecord>,
    #[host(default = None)]
    pub outcome: Option<ReportOutcome>,
    /// When the session started, in unix seconds.
    #[host(default = None)]
    pub started_at: Option<f64>,
    /// When the report was made, in unix seconds.
    pub timestamp: f64,
    /// The audio recording's length, in seconds.
    #[host(default = None)]
    pub duration: Option<f64>,
    #[host(default = None)]
    pub audio_recording_path: Option<String>,
    /// When the audio recording started, in unix seconds.
    #[host(default = None)]
    pub audio_recording_started_at: Option<f64>,
    pub sdk_version: String,
    /// Set for an A2A session, whose job and room IDs are empty.
    #[host(skip)]
    pub text_run: Option<TextRun>,
}

/// What identifies an A2A session to Cloud.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextRun {
    pub thread_id: String,
    pub run_id: String,
    pub channel: String,
}

/// The job a session report is made for, and the SDK that made it.
#[crate::host(record(module = "telemetry", extract))]
#[derive(Debug, Clone, Default)]
pub struct ReportJob {
    pub job_id: String,
    pub room_id: String,
    pub room: String,
    pub agent_name: String,
    pub sdk_version: String,
}

/// The session report as files read it.
#[crate::host(functions)]
pub trait SessionReportFunctions {
    /// The console's ``session_report.json``: the report's identity, events, options, timestamp,
    /// audio recording, chat history (with timestamps) and usage (without absent fields), as
    /// Python's ``json.dumps`` writes it.
    #[host(function)]
    fn session_report_json(report: SessionReport) -> Result<String, crate::ToDictError>;
}

/// The recording upload's `MetricsRecordingHeader`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordingHeader {
    pub room_id: String,
    pub job_id: String,
    /// The audio recording's start, in unix milliseconds.
    pub start_time_millis: i64,
    pub duration_millis: u64,
    pub simulated: bool,
    pub redaction_enabled: bool,
    /// [`SessionSummary`] as JSON, at most [`SESSION_SUMMARY_BYTES`].
    pub session_summary: String,
    pub text_run: Option<TextRun>,
}

/// The process's LiveKit Cloud identity: the agent and its deployment, `None` when self-hosted.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CloudAgent {
    pub id: Option<String>,
    pub deployment_id: Option<String>,
}

/// The header's `session_summary` bound.
pub const SESSION_SUMMARY_BYTES: usize = 16 * 1024;

/// The session facts agent evaluations read (`evalschema/session-summary.schema.json`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SessionSummary {
    pub job_id: String,
    pub room_id: String,
    pub room: String,
    pub audio_recording_path: Option<String>,
    pub audio_recording_started_at: Option<f64>,
    pub options: Option<SummaryOptions>,
    pub timestamp: f64,
    /// The `Usage` model's entries, absent fields omitted, as the summary record carries them.
    pub usage: Option<Vec<Value>>,
    pub sdk_version: String,
    pub agent_name: String,
    /// The agent's LiveKit Cloud identity, as its spans carry it (`lk.cloud_agent_id`,
    /// `lk.deployment_id`); absent when self-hosted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cloud_agent_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deployment_id: Option<String>,
    pub tags: Vec<String>,
    pub duration_ms: Option<i64>,
    pub user_turns: u64,
    pub errors: ErrorCounts,
    /// From the last close event.
    pub close_reason: Option<livekit_protocol::agent::CloseReason>,
    /// Chat items left out of the uploaded transcript to keep it within its bounds.
    #[serde(skip_serializing_if = "is_zero")]
    pub omitted_chat_items: u64,
}

/// 1.8.10's summary options: the interruption, endpointing, tool-step and recording settings,
/// read from the report's resolved options. A setting the options lack, or hold in another
/// shape, is `null`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(from = "ResolvedOptions")]
pub struct SummaryOptions {
    pub allow_interruptions: Value,
    pub discard_audio_if_uninterruptible: Value,
    pub min_interruption_duration: Value,
    pub min_interruption_words: Value,
    pub min_endpointing_delay: Value,
    pub max_endpointing_delay: Value,
    pub max_tool_steps: Value,
    pub user_away_timeout: Value,
    pub min_consecutive_speech_delay: Value,
    pub preemptive_generation: Value,
    pub recording_options: Value,
}

/// The part of [`SessionReport::options`] the summary reads.
#[derive(Default, Deserialize)]
#[serde(default)]
struct ResolvedOptions {
    interruption: InterruptionOptions,
    endpointing: EndpointingOptions,
    max_tool_steps: Value,
    user_away_timeout: Value,
    min_consecutive_speech_delay: Value,
    preemptive_generation: Value,
    recording_options: Value,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct InterruptionOptions {
    enabled: Value,
    discard_audio_if_uninterruptible: Value,
    min_duration: Value,
    min_words: Value,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct EndpointingOptions {
    min_delay: Value,
    max_delay: Value,
}

impl From<ResolvedOptions> for SummaryOptions {
    fn from(o: ResolvedOptions) -> Self {
        SummaryOptions {
            allow_interruptions: o.interruption.enabled,
            discard_audio_if_uninterruptible: o.interruption.discard_audio_if_uninterruptible,
            min_interruption_duration: o.interruption.min_duration,
            min_interruption_words: o.interruption.min_words,
            min_endpointing_delay: o.endpointing.min_delay,
            max_endpointing_delay: o.endpointing.max_delay,
            max_tool_steps: o.max_tool_steps,
            user_away_timeout: o.user_away_timeout,
            min_consecutive_speech_delay: o.min_consecutive_speech_delay,
            preemptive_generation: o.preemptive_generation,
            recording_options: o.recording_options,
        }
    }
}

impl SummaryOptions {
    /// The summary of `options`; options that are not an object summarize to all `null`.
    pub fn of(options: &Value) -> Self {
        SummaryOptions::deserialize(options).unwrap_or_default()
    }
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// Error events by source; every key is always present.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct ErrorCounts {
    pub llm: u64,
    pub stt: u64,
    pub tts: u64,
    pub realtime: u64,
    pub interruption: u64,
}

/// Tag sessions with metadata for observability.
///
/// The Tagger allows adding string tags (key:value format) with optional
/// structured metadata to sessions. Tags and metadata are uploaded to
/// LiveKit Cloud at session end.
///
/// Example:
/// ```python
/// # Mark session as successful
/// ctx.tagger.success(reason="Task completed successfully")
///
/// # Mark session as failed
/// ctx.tagger.fail(reason="User hung up before completing booking")
///
/// # Add custom tags
/// ctx.tagger.add("voicemail:true")
/// ctx.tagger.add("language:es")
///
/// # Add tags with structured metadata
/// ctx.tagger.add(
///     "appointment:booked",
///     metadata={"slot_id": "abc123", "calendar": "cal.com"},
/// )
///
/// # Remove a tag
/// ctx.tagger.remove("voicemail:true")
/// ```
#[crate::host(class(name = "Tagger"))]
pub trait Tagger: Send + Sized + 'static {
    /// What the hosting process lends the class: its clock stamps the tags.
    #[host(env)]
    type Env;

    #[host(new)]
    fn new(env: &Self::Env) -> Self;

    /// Mark the session as successful; ``reason`` is kept apart from the tag.
    #[host(call)]
    fn success(&mut self, #[host(default = None)] reason: Option<String>);

    /// Mark the session as failed; ``reason`` is kept apart from the tag.
    #[host(call)]
    fn fail(&mut self, #[host(default = None)] reason: Option<String>);

    /// Add a ``key:value`` tag, with optional structured metadata.
    #[host(call)]
    fn add(&mut self, tag: String, #[host(kw, default = None)] metadata: Option<Value>);

    /// Remove a tag; removing an absent one does nothing.
    #[host(call)]
    fn remove(&mut self, tag: String);

    /// The session's tags.
    #[host(getter)]
    fn tags(&self) -> BTreeSet<String>;

    /// The tags in insertion order, with their metadata and when they were added.
    #[host(call)]
    fn entries(&self) -> Vec<ReportTag>;

    /// The judgments recorded by judge groups.
    #[host(getter)]
    fn evaluations(&self) -> Vec<EvaluationRecord>;

    /// ``"success"``, ``"fail"`` or ``None``.
    #[host(getter)]
    fn outcome(&self) -> Option<Outcome>;

    /// The reason given with the outcome.
    #[host(getter)]
    fn outcome_reason(&self) -> Option<String>;

    /// One judgment of a judge group's result: its ``lk.judge.<name>:<verdict>`` tag and record.
    #[host(call)]
    fn _core_record_judgment(
        &mut self,
        name: String,
        verdict: crate::evals::JudgeVerdict,
        reasoning: String,
        instructions: String,
    );

    /// ``report`` with the session's tags, evaluations and outcome as of now.
    #[host(call)]
    fn _core_stamp(&self, report: SessionReport) -> SessionReport;
}

// Public data contracts. Python behavior remains in its adapters.

/// Recording settings. Omitted keys inherit the server defaults.
#[crate::host(record(
    module = "recording_options",
    path = "livekit.agents.voice.agent_session",
    typed_dict,
    name = "RecordingOptions"
))]
pub struct RecordingOptionsPatch {
    #[host(annotation = "bool")]
    pub audio: crate::Maybe<bool>,
    #[host(annotation = "bool")]
    pub traces: crate::Maybe<bool>,
    #[host(annotation = "bool")]
    pub logs: crate::Maybe<bool>,
    #[host(annotation = "bool")]
    pub transcript: crate::Maybe<bool>,
    #[host(annotation = "bool")]
    pub redaction: crate::Maybe<bool>,
}
