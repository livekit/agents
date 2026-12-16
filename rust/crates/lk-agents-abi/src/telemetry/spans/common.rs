use crate::telemetry::decl::{Attrs, Content, SpanValue, event};
use crate::telemetry::errors::ErrorType;
use crate::telemetry::semconv::{otel, protocol};
use crate::types::attributes;
use crate::voice::rtc;

/// The session's identity, stamped by the exporter on every span, log record and Cloud measurement
/// of its job (and, without the room name, on the Cloud resource). Never set by a declaration.
#[derive(Attrs)]
pub struct SessionIdentity {
    #[attr(protocol::LK_ROOM_ID)]
    pub lk_room_id: Option<String>,
    /// The room session id: Cloud's ingest, session view and Agent Insights find a job by it.
    #[attr(log_keys::ROOM_ID)]
    pub room_id: Option<String>,
    #[attr(protocol::LK_JOB_ID)]
    pub lk_job_id: Option<String>,
    /// The job id: Cloud's consumers find a job's records by it.
    #[attr(log_keys::JOB_ID)]
    pub job_id: Option<String>,
    #[attr(protocol::LK_PII_ROOM_NAME)]
    pub room_name: Option<Content<String>>,
    #[attr(protocol::LK_AGENT_NAME)]
    pub agent_name: Option<String>,
    /// LiveKit Cloud agent id.
    #[attr("lk.cloud_agent_id")]
    pub cloud_agent_id: Option<String>,
    /// LiveKit Cloud deployment id.
    #[attr(log_keys::DEPLOYMENT_ID)]
    pub deployment_id: Option<String>,
}

/// The channel of a dispatched call or a local voice session.
pub const VOICE_CHANNEL: &str = "voice";

/// The channel belongs to the current request. A thread can span multiple channels.
#[derive(Attrs)]
pub struct ConversationAttributes {
    /// The conversation thread ID, when the call or text run has a thread.
    #[attr(log_keys::THREAD_ID)]
    pub lk_thread_id: Option<String>,
    /// The thread the dispatch requested, when it differs from `lk.thread_id`. Set after the
    /// dispatch's thread lookup, also when storage refused it or no thread resolved.
    #[attr(log_keys::REQUESTED_THREAD_ID)]
    pub lk_requested_thread_id: Option<String>,
    /// The resolved A2A message channel, `voice` for a call, or `text` for a standalone text run.
    #[attr(log_keys::CHANNEL)]
    pub channel: Option<String>,
}

impl ConversationAttributes {
    /// SDK-owned fields shared by structured logs and OTLP.
    pub const KEYS: &'static [&'static str] =
        &[log_keys::THREAD_ID, log_keys::REQUESTED_THREAD_ID, log_keys::CHANNEL];

    pub fn is_key(key: &str) -> bool {
        // Only OTLP reserves the bare spelling. Stdout uses it for the OS thread.
        key == "thread_id" || Self::KEYS.contains(&key)
    }

    pub fn new(thread: Option<&str>, channel: Option<&str>) -> Self {
        Self {
            lk_thread_id: thread.map(str::to_owned),
            lk_requested_thread_id: None,
            channel: channel.map(str::to_owned),
        }
    }

    /// The dispatch's `requested` thread, reported only when it differs from `thread`.
    pub fn requested_thread<'a>(
        requested: Option<&'a str>,
        thread: Option<&str>,
    ) -> Option<&'a str> {
        requested.filter(|id| !id.is_empty() && Some(*id) != thread)
    }

    pub fn with_requested(mut self, requested: Option<&str>) -> Self {
        self.lk_requested_thread_id =
            Self::requested_thread(requested, self.lk_thread_id.as_deref()).map(str::to_owned);
        self
    }

    pub fn voice(thread: Option<&str>) -> Self {
        Self::new(thread, Some(VOICE_CHANNEL))
    }
}

/// The session's recording flags, stamped by the Cloud destination next to the job's identity on
/// every span and log record: Cloud's ingest decides redaction per record from them.
#[derive(Attrs)]
pub struct SessionFlags {
    /// PII redaction is on for the session; a native boolean on every record.
    #[attr(attributes::ATTRIBUTE_REDACTION_ENABLED)]
    pub redaction: bool,
    /// The session is a simulation; a native boolean on every record.
    #[attr(attributes::ATTRIBUTE_SIMULATION_ENABLED)]
    pub simulation: bool,
    /// Simulation run the session belongs to.
    #[attr(attributes::ATTRIBUTE_SIMULATION_RUN_ID)]
    pub simulation_run_id: Option<String>,
    /// Simulation run job (one scenario) behind the session.
    #[attr(attributes::ATTRIBUTE_SIMULATION_JOB_ID)]
    pub simulation_job_id: Option<String>,
}

/// The SDK that produced the telemetry, on the resource.
#[derive(Attrs)]
pub struct SdkResource {
    #[attr(protocol::LK_SDK_NAME)]
    pub name: String,
    #[attr(protocol::LK_SDK_VERSION)]
    pub version: String,
}

/// Keys every span carries, written by the span handles rather than a declaration.
#[derive(Attrs)]
pub struct EverySpan {
    /// The conversation's thread id (`AT_...`); for a call without a thread, the room session id.
    #[attr(otel::GEN_AI_CONVERSATION_ID)]
    pub conversation_id: Option<String>,
    #[attrs]
    pub conversation: ConversationAttributes,
    /// On a recorded failure.
    #[attr(otel::ERROR_TYPE)]
    pub error_type: Option<ErrorType>,
    /// The span was dropped without `end`.
    #[attr("lk.cancelled")]
    pub cancelled: Option<bool>,
}

/// A recorded failure, as the OpenTelemetry API's `record_exception` writes it, on any span.
#[event(name = "exception")]
#[derive(Attrs)]
pub struct Exception {
    #[attr(otel::EXCEPTION_TYPE)]
    pub kind: String,
    #[attr(otel::EXCEPTION_MESSAGE)]
    pub message: String,
    #[attr(otel::EXCEPTION_STACKTRACE)]
    pub stacktrace: Option<String>,
}

/// The participant a span is about.
#[derive(Attrs)]
pub struct ParticipantAttrs {
    /// Omitted when the room has not described the participant.
    #[attr(protocol::LK_PARTICIPANT_ID)]
    pub id: Option<String>,
    #[attr(protocol::LK_PII_PARTICIPANT_IDENTITY)]
    pub identity: Content<String>,
    /// Kind of the participant; omitted when the room has not described the participant.
    #[attr("lk.participant_kind")]
    pub kind: Option<ParticipantKind>,
}

/// A participant's kind, as the protocol enum names it.
#[derive(SpanValue, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticipantKind {
    #[wire = "PARTICIPANT_KIND_STANDARD"]
    Standard,
    #[wire = "PARTICIPANT_KIND_INGRESS"]
    Ingress,
    #[wire = "PARTICIPANT_KIND_EGRESS"]
    Egress,
    #[wire = "PARTICIPANT_KIND_SIP"]
    Sip,
    #[wire = "PARTICIPANT_KIND_AGENT"]
    Agent,
    #[wire = "PARTICIPANT_KIND_CONNECTOR"]
    Connector,
    #[wire = "PARTICIPANT_KIND_BRIDGE"]
    Bridge,
}

impl From<rtc::ParticipantKind> for ParticipantKind {
    fn from(kind: rtc::ParticipantKind) -> Self {
        match kind {
            rtc::ParticipantKind::Standard => Self::Standard,
            rtc::ParticipantKind::Ingress => Self::Ingress,
            rtc::ParticipantKind::Egress => Self::Egress,
            rtc::ParticipantKind::Sip => Self::Sip,
            rtc::ParticipantKind::Agent => Self::Agent,
            rtc::ParticipantKind::Connector => Self::Connector,
            rtc::ParticipantKind::Bridge => Self::Bridge,
        }
    }
}

/// `gen_ai.output.type`: what a model request produces.
#[derive(SpanValue, Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputType {
    Text,
    Speech,
}

/// `gen_ai.tool.type`.
#[derive(SpanValue, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolType {
    Function,
}

/// The GenAI operation a span performs.
#[derive(SpanValue, Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenAiOperation {
    Chat,
    GenerateContent,
    ExecuteTool,
    InvokeAgent,
    InvokeWorkflow,
    CreateAgent,
}

/// Every key declared `GenAiContent`, at any depth of a record (`lk-agents-codegen --check`
/// rejects a list that differs). Cloud's ingest does not recognize them, so the Cloud destination
/// removes them itself for a redacted session.
pub const GENAI_CONTENT: &[&str] = &[
    otel::GEN_AI_INPUT_MESSAGES,
    otel::GEN_AI_OUTPUT_MESSAGES,
    otel::GEN_AI_SYSTEM_INSTRUCTIONS,
    otel::GEN_AI_TOOL_DEFINITIONS,
    otel::GEN_AI_TOOL_CALL_ARGUMENTS,
    otel::GEN_AI_TOOL_CALL_RESULT,
    otel::GEN_AI_TOOL_DESCRIPTION,
    otel::GEN_AI_EVALUATION_EXPLANATION,
];

/// Keys of process log lines and session diagnostics. Logs never reach OTLP; the hosted log
/// sidecar redacts content keys by their `lk.pii.` prefix.
pub mod log_keys {
    pub const DEPLOYMENT_ID: &str = "lk.deployment_id";
    pub const AGENT_VERSION: &str = "lk.agent_version";
    pub const REGION: &str = "region";
    pub const ROOM_ID: &str = "room_id";
    pub const JOB_ID: &str = "job_id";
    pub const CHANNEL: &str = "lk.channel";
    pub const THREAD_ID: &str = "lk.thread_id";
    pub const REQUESTED_THREAD_ID: &str = "lk.requested_thread_id";
    pub const USER_INPUT: &str = "lk.pii.user_input";
    pub const RAW_ARGUMENTS: &str = "lk.pii.raw_arguments";
    pub const REPAIRED: &str = "lk.pii.repaired";
    pub const ERROR: &str = "lk.pii.error";
    /// A provider's own message for a failure (`APIError.detail`).
    pub const PROVIDER_DETAIL: &str = "lk.pii.provider_detail";
    /// What a retried request is to: a provider's label, a transport, a background renewal.
    pub const RETRY_SUBJECT: &str = "lk.retry.subject";
    /// The failed attempt a retry follows, counted from 1.
    pub const RETRY_ATTEMPT: &str = "lk.retry.attempt";
    /// The seconds until the retry.
    pub const RETRY_DELAY: &str = "lk.retry.delay";
    /// The agent-db database a storage connection serves.
    pub const AGENTDB_DATABASE_ID: &str = "lk.agentdb.database_id";
    /// The connection an agent-db error answer names, as agent-db's own log lines carry it.
    pub const AGENTDB_CONN_REF: &str = "lk.agentdb.conn_ref";
    /// The request's id on its agent-db connection, as agent-db's own log lines carry it.
    pub const AGENTDB_REQUEST_ID: &str = "lk.agentdb.request_id";
    /// An agent-db error answer's code, by name.
    pub const AGENTDB_CODE: &str = "lk.agentdb.code";
}
