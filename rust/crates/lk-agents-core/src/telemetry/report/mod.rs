mod json;
mod upload;

use lk_agents_abi::ChatItem;
use lk_agents_abi::evals::JudgeVerdict;
use lk_agents_abi::llm::chat_context::protocol::encode_chat_item;
use lk_agents_abi::telemetry::decl::{Attrs, JsonObject, KvList, RecordDecl, Value};
use lk_agents_abi::telemetry::record::{JobKey, Key, LogRecord};
use lk_agents_abi::telemetry::report::records::{
    self, ChatItemLog, EvaluationLog, OutcomeLog, SessionReportLog, TagLog,
};
use lk_agents_abi::telemetry::report::{
    RecordingOptions, RecordingRequest, ReportEventKind, ReportOutcome, SessionReport, TagMetadata,
};
use lk_agents_abi::telemetry::spans::common;
use serde_json::Value as Json;

pub use json::{console_json, options};
pub use upload::{RecordingUpload, TRANSCRIPT_BYTES, TRANSCRIPT_ITEMS, upload};

/// Merge successive overrides without filling in the server defaults.
pub fn overlay_recording(base: RecordingRequest, patch: RecordingRequest) -> RecordingRequest {
    RecordingRequest {
        audio: patch.audio.or(base.audio),
        traces: patch.traces.or(base.traces),
        logs: patch.logs.or(base.logs),
        transcript: patch.transcript.or(base.transcript),
        redaction: patch.redaction.or(base.redaction),
    }
}

/// A sparse session setting inherits each omitted key from the server.
pub fn recording_options(
    server: Option<RecordingRequest>,
    session: Option<RecordingRequest>,
) -> RecordingOptions {
    let mut options = RecordingOptions::default();
    for request in [server, session].into_iter().flatten() {
        options = update_recording(options, request);
    }
    options
}

pub fn update_recording(
    mut options: RecordingOptions,
    request: RecordingRequest,
) -> RecordingOptions {
    options.audio = request.audio.unwrap_or(options.audio);
    options.traces = request.traces.unwrap_or(options.traces);
    options.logs = request.logs.unwrap_or(options.logs);
    options.transcript = request.transcript.unwrap_or(options.transcript);
    options.redaction = request.redaction.unwrap_or(options.redaction);
    options
}

// The Cloud records (OTLP logs) must match what 1.8.10's `_upload_session_report` emitted.

/// Whether the session's event retention may keep an event of `kind`: every report event, but
/// the content-bearing ones only for a session that is not redacted.
pub fn event_allowed(kind: ReportEventKind, redaction: bool) -> bool {
    use ReportEventKind as K;
    match kind {
        // The summary's error counts and close reason read these; they carry no content.
        K::UserStateChanged
        | K::AgentStateChanged
        | K::UserTranscriptionTimeout
        | K::Error
        | K::Close => true,
        K::UserInputTranscribed
        | K::ConversationItemAdded
        | K::FunctionToolsExecuted
        | K::ToolExecutionUpdated
        | K::AgentFalseInterruption => !redaction,
    }
}

/// OTel's `SeverityNumber.ERROR`.
const SEVERITY_ERROR: i32 = 17;

/// The report's records, in 1.8.10's order. The recording options decide which exist: the
/// summary while anything is recorded, the chat items with the transcript; evaluations, tags with
/// metadata and the outcome always.
pub fn records(
    report: &SessionReport,
    options: &RecordingOptions,
    conversation: common::ConversationAttributes,
) -> Vec<LogRecord> {
    let job = JobKey(report.job_id.clone());
    let mut out = Vec::new();
    let mut push = |decl: &dyn Decl, at: u64, error: bool| {
        let mut record = decl.log(at, error, &job);
        conversation.write(&mut record.attributes);
        out.push(record);
    };

    if options.recording_enabled() {
        let mut tags: Vec<String> = report.tags.iter().map(|t| t.name.clone()).collect();
        tags.sort();
        let usage = &report.usage.models;
        let summary = SessionReportLog {
            options: KvList(session_options(&report.options)),
            report_timestamp: report.timestamp,
            tags: (!tags.is_empty()).then_some(tags),
            agent_name: report.agent_name.clone(),
            sdk_version: report.sdk_version.clone(),
            usage: (!usage.is_empty()).then(|| usage.iter().cloned().map(KvList).collect()),
        };
        // A `started_at` of exactly zero is unknown.
        let at = report.started_at.filter(|s| *s != 0.0).unwrap_or(report.timestamp);
        push(&summary, nanos(at), false);
    }

    if options.transcript {
        for item in &report.chat_history {
            let turn = report.turns.get(item.id()).and_then(|span| span.valid());
            let record = ChatItemLog { item: KvList(encode_chat_item(item)), turn };
            let error = matches!(item, ChatItem::FunctionCallOutput(o) if o.is_error);
            let at = item.created_at().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
            push(&record, at.as_nanos() as u64, error);
        }
    }

    for e in &report.evaluations {
        let fail = e.verdict == JudgeVerdict::Fail;
        push(&EvaluationLog { evaluation: KvList(e.clone()) }, nanos(report.timestamp), fail);
    }

    for tag in &report.tags {
        let Some(metadata) = tag.metadata.as_ref().filter(|m| truthy(m)) else { continue };
        let tag_log = TagLog {
            tag: KvList(TagMetadata { name: tag.name.clone(), metadata: metadata.clone() }),
        };
        push(&tag_log, nanos(tag.timestamp), false);
    }

    if let Some(outcome) = &report.outcome {
        let outcome = ReportOutcome {
            outcome: outcome.outcome,
            reason: outcome.reason.clone().filter(|r| !r.is_empty()),
        };
        let fail = outcome.outcome == lk_agents_abi::Outcome::Fail;
        push(&OutcomeLog { outcome: KvList(outcome) }, nanos(report.timestamp), fail);
    }
    out
}

/// A record declaration, written as a log of its job.
trait Decl {
    fn log(&self, at: u64, error: bool, job: &JobKey) -> LogRecord;
}

impl<R: RecordDecl> Decl for R {
    fn log(&self, at: u64, error: bool, job: &JobKey) -> LogRecord {
        let mut attributes = Vec::new();
        self.write(&mut attributes);
        let (severity_number, severity_text) =
            if error { (SEVERITY_ERROR, "error") } else { (0, "unspecified") };
        LogRecord {
            scope: Key::Borrowed(R::SCOPE),
            body: Value::String(R::BODY.to_owned()),
            time_unix_nanos: at,
            severity_number,
            severity_text: Key::Borrowed(severity_text),
            attributes,
            span: self.span(),
            job: Some(job.clone()),
        }
    }
}

/// Unix seconds as nanoseconds.
fn nanos(secs: f64) -> u64 {
    (secs.max(0.0) * 1e9) as u64
}

/// Python truthiness: an empty or zero value is no metadata.
fn truthy(v: &Json) -> bool {
    match v {
        Json::Null => false,
        Json::Bool(b) => *b,
        Json::Number(n) => n.as_f64() != Some(0.0),
        Json::String(s) => !s.is_empty(),
        Json::Array(a) => !a.is_empty(),
        Json::Object(o) => !o.is_empty(),
    }
}

/// The resolved options as the summary record carries them: `instructions` (customer prompt text)
/// omitted and `keyterms` keyed `lk.pii.keyterms`, at any depth.
pub(super) fn session_options(options: &Json) -> JsonObject {
    fn walk(v: &Json) -> Json {
        match v {
            Json::Object(o) => Json::Object(
                o.iter()
                    .filter(|(k, _)| k.as_str() != "instructions")
                    .map(|(k, v)| {
                        let key = if k == "keyterms" { records::KEYTERMS } else { k.as_str() };
                        (key.to_owned(), walk(v))
                    })
                    .collect(),
            ),
            Json::Array(a) => Json::Array(a.iter().map(walk).collect()),
            v => v.clone(),
        }
    }
    match walk(options) {
        Json::Object(o) => o,
        _ => JsonObject::new(),
    }
}

#[cfg(test)]
#[path = "report_tests.rs"]
mod tests;
