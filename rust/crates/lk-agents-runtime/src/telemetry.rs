#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use lk_agents_abi::FunctionCall;
use lk_agents_abi::llm::tool_executor::ToolOutcome;
use lk_agents_abi::metrics::base::AgentMetrics;
pub use lk_agents_abi::telemetry::Attribution;
use lk_agents_abi::telemetry::decl::{BoolString, GenAiContent, Label, json};
use lk_agents_abi::telemetry::host::{EndedSpan, TelemetryConfigError};
use lk_agents_abi::telemetry::instruments::{
    ConnectionAcquireTime, ExecuteToolDuration, InterruptionNumRequests, LlmInputAudioTokens,
    LlmInputCachedTokens, LlmInputTextTokens, LlmInputTokens, LlmOutputAudioTokens,
    LlmOutputTextTokens, LlmOutputTokens, LlmSessionDuration, ModelLabels, SttAudioDuration,
    TtsAudioDuration, TtsCharacters,
};
use lk_agents_abi::telemetry::record::Key;
use lk_agents_abi::telemetry::spans::agent_turn::FunctionToolEnd;
pub use lk_agents_abi::telemetry::{host, policy, record};
use lk_agents_net::export::ExporterSlot;
use lk_agents_net::export::otlp::{AppConfig, Exporter, Limits, ProcessIdentity, SdkName};
use lk_agents_net::export::productstats::{self, ProductStats};
pub use lk_agents_net::export::profile;
pub use lk_agents_net::export::stall::stall_message;
pub(crate) use lk_agents_net::export::stall::{Blocked, event_loop_blocked};
pub use lk_agents_net::task::logs;
use parking_lot::Mutex;
use serde_json::Value as JsonValue;

pub(crate) use lk_agents_abi::telemetry::decl::SpanDecl;
pub(crate) use lk_agents_abi::telemetry::decl::{Content, Json, Measured, Seconds};
pub(crate) use lk_agents_abi::telemetry::health::{TeardownOverrun, TeardownStage};
pub(crate) use lk_agents_abi::telemetry::instruments::{AudioConsumer, TurnLlmTtft, TurnTtsTtfb};
pub(crate) use lk_agents_abi::telemetry::record::JobKey;
#[cfg(test)]
pub(crate) use lk_agents_abi::telemetry::record::{Record, RecordSink, Value};
pub(crate) use lk_agents_abi::telemetry::report::SessionReport;
pub(crate) use lk_agents_abi::telemetry::spans::agent_turn::{
    AgentTurn, FunctionTool, LlmNode, LlmNodeEnd, RealtimeInference, RealtimeMetrics, TtsNode,
    TtsNodeEnd,
};
pub(crate) use lk_agents_abi::telemetry::spans::common::{GenAiOperation, OutputType, ToolType};
pub(crate) use lk_agents_abi::telemetry::spans::inference::{
    RealtimeResponse, RealtimeUsage, RequestSpan, TtsRequestRun, UtcInstant,
};
pub(crate) use lk_agents_abi::telemetry::spans::job::{
    FirstFrame, PreConnectAudio, PublishAudioOutput, PublishAudioOutputEnd, TrackSubscribed,
    WaitForAudioTrack, WaitForAudioTrackEnd, WaitForParticipant,
};
pub(crate) use lk_agents_abi::telemetry::spans::session::{
    AgentSession, Amd, KeytermDetection, RpcCall, RpcEnd, RpcHandler, SessionStart, SetupToolsets,
    StartAgentActivity, UpdateAgent,
};
pub(crate) use lk_agents_abi::telemetry::spans::text::{
    A2aRequest, AgentRun, AgentRunEnd, RunStatus,
};
pub(crate) use lk_agents_core::telemetry::{gen_ai, log_keys};
pub(crate) use lk_agents_inference::telemetry::{
    LlmEnd, LlmTrace, TtsTrace, model_labels, provider_name,
};
pub(crate) use lk_agents_telemetry::span::seeded_ids;
pub(crate) use lk_agents_telemetry::{
    Cx, ErrorType, Failed, Failure, ScopedSpan, SpanContext, SpanEnd, Tracer, end, event, measure,
    random_seed, reserve, start,
};
pub(crate) use lk_agents_voice::telemetry::{
    Activation, JobIds, Opening, SessionTelemetry, participant_attrs,
};

/// How long the process-exit flush may take.
pub const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

struct Process {
    slot: Arc<ExporterSlot>,
    tracer: Tracer,
    /// `configure()`'s application endpoint, applied at installation when it comes first.
    app: Mutex<Option<AppConfig>>,
    /// The rate limit on the process's `event_loop_blocked` spans.
    blocked: Blocked,
    /// The voice sessions running, which a stall of their job's loop is folded into.
    sessions: Mutex<BTreeMap<u64, Stalled>>,
}

struct Stalled {
    session: Cx,
    notify: Arc<dyn Fn(Duration) + Send + Sync>,
}

/// A session's registration for its job's stalls, withdrawn when dropped.
pub(crate) struct StallWatch(u64);

impl Drop for StallWatch {
    fn drop(&mut self) {
        PROCESS.sessions.lock().remove(&self.0);
    }
}

/// Notify this session of stalls on its job's loop until the watch drops.
pub(crate) fn watch_stalls(session: Cx, notify: Arc<dyn Fn(Duration) + Send + Sync>) -> StallWatch {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    PROCESS.sessions.lock().insert(id, Stalled { session, notify });
    StallWatch(id)
}

static PROCESS: LazyLock<Process> = LazyLock::new(|| {
    let slot = ExporterSlot::process();
    let tracer = Tracer::new(slot.clone(), crate::process::host_clock(), seed());
    if let Some(capture) = capture_from_env() {
        tracer.set_capture_content(capture);
    }
    Process {
        slot,
        tracer,
        app: Mutex::new(None),
        blocked: Blocked::default(),
        sessions: Mutex::new(BTreeMap::new()),
    }
});

fn seed() -> u64 {
    lk_agents_telemetry::random_seed()
}

/// The process tracer.
pub fn tracer() -> Tracer {
    PROCESS.tracer.clone()
}

/// A forked child abandons its parent's exporter and draws its own ids.
pub(crate) fn reinit() {
    PROCESS.slot.forget();
    productstats::forget();
    PROCESS.tracer.reseed(seed());
}

/// The process-exit flush, bounded by [`SHUTDOWN_TIMEOUT`]. The exporter leaves the slot, so a
/// server started again in this process installs a new one instead of a closed one.
pub async fn shutdown() {
    if let Some(exporter) = PROCESS.slot.take() {
        exporter.shutdown(SHUTDOWN_TIMEOUT).await;
    }
    if let Some(stats) = productstats::take() {
        stats.shutdown(PRODUCT_STATS_SHUTDOWN_TIMEOUT).await;
    }
}

/// How long the process-exit flush of product statistics may take.
const PRODUCT_STATS_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(2);

fn allow_pii_from_env() -> bool {
    std::env::var("LIVEKIT_TELEMETRY_ALLOW_PII").is_ok_and(|v| {
        !matches!(v.trim().to_lowercase().as_str(), "" | "0" | "false" | "no" | "off")
    })
}

fn capture_from_env() -> Option<bool> {
    let v = std::env::var("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT").ok()?;
    Some(!matches!(v.trim().to_lowercase().as_str(), "0" | "false" | "no" | "off"))
}

fn env_app() -> Option<AppConfig> {
    AppConfig::from_env().map(|config| AppConfig { allow_pii: allow_pii_from_env(), ..config })
}

pub struct Telemetry;

impl lk_agents_abi::telemetry::host::Telemetry for Telemetry {
    type Attribution = lk_agents_net::export::host::HostAttribution;

    fn _core_conversation_keys() -> Vec<String> {
        lk_agents_abi::telemetry::spans::common::ConversationAttributes::KEYS
            .iter()
            .map(|key| (*key).to_owned())
            .collect()
    }

    fn _core_genai_content(key: String) -> bool {
        lk_agents_abi::telemetry::spans::common::genai_content(&key)
    }

    fn _core_process_fields(sdk_version: String) -> host::ProcessFields {
        use lk_agents_abi::telemetry::semconv::protocol;
        let env = |name| std::env::var(name).ok().filter(|v| !v.is_empty());
        let deployment_id = env("LIVEKIT_AGENT_DEPLOYMENT");
        let mut log_fields =
            BTreeMap::from([(protocol::LK_SDK_VERSION.into(), sdk_version.clone())]);
        for (key, value) in [
            (log_keys::REGION, env("LIVEKIT_REGION_NAME")),
            (
                log_keys::AGENT_VERSION,
                env("LIVEKIT_DEPLOYED_AGENT_VERSION").or_else(|| env("LIVEKIT_AGENT_VERSION")),
            ),
            (log_keys::DEPLOYMENT_ID, deployment_id.clone()),
        ] {
            if let Some(value) = value {
                log_fields.insert(key.into(), value);
            }
        }
        host::ProcessFields {
            sdk_version,
            cloud_agent_id: env("LIVEKIT_AGENT_ID"),
            deployment_id,
            log_fields,
        }
    }

    fn _core_telemetry_install(
        sdk_version: String,
        cloud_agent_id: Option<String>,
        deployment_id: Option<String>,
        python_version: Option<String>,
    ) {
        let process = &*PROCESS;
        if process.slot.get().is_some() {
            return;
        }
        let spawner = match crate::process::host_spawner() {
            Ok(spawner) => spawner,
            Err(lk_agents_net::env::ProcessError::Inherited) => {
                return log::warn!(target: lk_agents_abi::LOG_TARGET, "telemetry not started because the Rust core was inherited across a fork");
            }
            Err(error) => {
                return log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "telemetry not started");
            }
        };
        productstats::install(|| {
            let resource = productstats::resource(&sdk_version, python_version.as_deref());
            ProductStats::start(&*spawner, crate::process::host_clock(), resource)
        });
        let exporter = process.slot.install(|| {
            let identity = ProcessIdentity {
                sdk_name: SdkName::Python,
                sdk_version,
                cloud_agent_id,
                deployment_id,
            };
            Exporter::start(&*spawner, crate::process::host_clock(), identity, Limits::default())
        });
        exporter.configure_app(process.app.lock().clone().or_else(env_app));
    }

    fn _core_telemetry_configure(
        endpoint: Option<String>,
        headers: Option<BTreeMap<String, String>>,
        metadata: Option<BTreeMap<String, JsonValue>>,
        allow_pii: Option<bool>,
    ) -> Result<(), TelemetryConfigError> {
        let mut config = env_app().unwrap_or_else(|| AppConfig {
            allow_pii: allow_pii_from_env(),
            ..AppConfig::default()
        });
        if let Some(endpoint) = endpoint {
            config.set_endpoint(&endpoint);
            if config.resource.is_empty() {
                config.resource = lk_agents_net::export::otlp::framework_resource();
            }
        }
        if let Some(headers) = headers {
            config.set_headers(&headers.into_iter().collect::<Vec<_>>());
        }
        if let Some(metadata) = metadata {
            config.metadata = metadata
                .iter()
                .filter_map(|(k, v)| Some((Key::Owned(k.clone()), json(v)?)))
                .collect();
        }
        if let Some(allow_pii) = allow_pii {
            config.allow_pii = allow_pii;
        }
        // Metadata alone still stamps Cloud's copy of the spans.
        let config = (config.traces.is_some()
            || config.metrics.is_some()
            || config.logs.is_some()
            || !config.metadata.is_empty())
        .then_some(config);
        *PROCESS.app.lock() = config.clone();
        if let Some(exporter) = PROCESS.slot.get() {
            exporter.configure_app(config);
        }
        Ok(())
    }

    fn _core_telemetry_export(span: EndedSpan, attribution: Option<Arc<Self::Attribution>>) {
        lk_agents_net::export::host::record_ended(PROCESS.tracer.clone(), span, attribution);
    }

    fn _core_set_capture_content(enabled: bool) {
        PROCESS.tracer.set_capture_content(enabled);
    }

    async fn _core_telemetry_shutdown() {
        shutdown().await;
    }
}

/// One stall of a watched host event loop (`lk-agents-py`'s detector), recorded once.
pub struct LoopStall {
    pub duration: Duration,
    /// The span current when the loop's watch opened.
    pub parent: Option<SpanContext>,
    pub attribution: Attribution,
    /// The loop thread's deepest frames, where they could be read.
    pub stack: Option<Vec<lk_agents_abi::telemetry::record::StackFrame>>,
    /// The file being imported during the stall.
    pub import: Option<String>,
    /// Still stuck: reported while it lasts, exempt from the rate limit.
    pub state: lk_agents_abi::telemetry::record::StallState,
}

/// Records `stall`: the job's sessions count it, and its span goes under the first one's
/// `agent_session`, else under the watch's parent.
pub fn loop_stalled(stall: LoopStall) {
    let job = stall.attribution.job.as_deref();
    let sessions: Vec<_> = (PROCESS.sessions.lock().values())
        .filter(|s| s.session.job() == job)
        .map(|s| (s.session.clone(), s.notify.clone()))
        .collect();
    let cx = match sessions.first() {
        Some((session, _)) => session.clone(),
        None => PROCESS
            .tracer
            .root()
            .continuing(stall.parent)
            .with_job(job.cloned())
            .with_attribution(stall.attribution),
    };
    for (_, notify) in &sessions {
        notify(stall.duration);
    }
    logs::with(cx.attribution(), || {
        event_loop_blocked(
            &cx,
            &PROCESS.blocked,
            stall.duration,
            stall.stack,
            stall.import,
            stall.state,
        );
    });
}

/// One tool call's span, opened under `cx` (its `agent_turn` or `agent_run`).
pub(crate) fn function_tool(
    cx: &Cx,
    call: &FunctionCall,
    agent: &str,
    description: Option<&str>,
) -> ScopedSpan<FunctionTool> {
    let capture = cx.capture_content();
    lk_agents_telemetry::start(
        cx,
        FunctionTool {
            id: call.id.clone(),
            name: call.name.clone(),
            arguments: Content(call.arguments.clone()),
            operation: GenAiOperation::ExecuteTool,
            tool_name: call.name.clone(),
            tool_type: ToolType::Function,
            call_id: call.call_id.clone(),
            agent_name: agent.to_owned(),
            description: description.filter(|_| capture).map(|d| GenAiContent(d.to_owned())),
            call_arguments: capture.then(|| GenAiContent(call.arguments.clone())),
        },
    )
}

/// Ends a tool call's span with what the body came to, and records its duration.
pub(crate) fn end_function_tool(
    span: ScopedSpan<FunctionTool>,
    call: &FunctionCall,
    started: u64,
    outcome: &ToolOutcome,
) {
    let (output, error) = match outcome {
        ToolOutcome::Value { text, .. } | ToolOutcome::Completed { text, .. } => {
            (text.clone(), false)
        }
        ToolOutcome::ToolError(message) | ToolOutcome::ModelRetry(message) => {
            (message.clone(), true)
        }
        ToolOutcome::Failed(message) | ToolOutcome::Rejected(message) => (message.clone(), true),
        ToolOutcome::InputRequired { question, .. } => (question.clone(), false),
        ToolOutcome::Internal | ToolOutcome::Invalid => (String::new(), true),
        _ => (String::new(), false),
    };
    let cx = span.cx();
    let error_type = error.then_some(ErrorType::ToolError);
    let seconds = cx.now_nanos().saturating_sub(started) as f64 / 1e9;
    lk_agents_telemetry::measure(
        cx,
        &ExecuteToolDuration {
            operation: GenAiOperation::ExecuteTool,
            tool: Label(call.name.clone()),
            error_type,
        },
        seconds,
    );
    let capture = cx.capture_content();
    let result = capture.then(|| GenAiContent(output.clone()));
    let failure = error.then(|| Failure { kind: ErrorType::ToolError, message: output.clone() });
    let end = FunctionToolEnd { output: Content(output), is_error: error, result };
    match &failure {
        Some(error) => {
            lk_agents_telemetry::end(span, Failed { end, error });
        }
        None => {
            lk_agents_telemetry::end(span, end);
        }
    }
}

/// The `lk.agents.usage.*` counters and connection time one metrics record carries: a zero
/// records nothing; the labels are the record's model, unknowns omitted.
pub(crate) fn record_usage(cx: &Cx, metrics: &AgentMetrics) {
    let md = metrics.metadata();
    let model = || {
        ModelLabels::of(
            md.and_then(|m| m.model_provider.as_deref()),
            md.and_then(|m| m.model_name.as_deref()),
        )
    };
    let count = |n: Option<u64>| n.filter(|n| *n != 0);
    let secs = |s: Option<f64>| s.filter(|s| *s != 0.0);
    macro_rules! add {
        ($instrument:ident, $value:expr) => {
            if let Some(v) = $value {
                lk_agents_telemetry::measure(&cx, &$instrument { model: model() }, v);
            }
        };
    }
    let connection = match metrics {
        AgentMetrics::Llm(m) => {
            add!(LlmInputTokens, count(Some(m.tokens.input_tokens)));
            add!(LlmInputCachedTokens, count(m.tokens.cache_read_tokens));
            add!(LlmOutputTokens, count(Some(m.tokens.output_tokens)));
            None
        }
        AgentMetrics::RealtimeModel(m) => {
            let t = &m.tokens;
            add!(LlmInputTokens, count(Some(t.input_tokens)));
            add!(LlmInputCachedTokens, count(t.cache_read_tokens));
            add!(LlmOutputTokens, count(Some(t.output_tokens)));
            add!(LlmInputAudioTokens, count(t.input_audio_tokens));
            add!(LlmInputTextTokens, count(t.input_text_tokens));
            add!(LlmOutputAudioTokens, count(t.output_audio_tokens));
            add!(LlmOutputTextTokens, count(t.output_text_tokens));
            add!(LlmSessionDuration, secs(m.connection_duration));
            Some((m.acquire_time, m.connection_reused))
        }
        AgentMetrics::Tts(m) => {
            add!(TtsCharacters, count(Some(m.characters_count.into())));
            add!(TtsAudioDuration, secs(Some(m.audio_duration)));
            Some((m.acquire_time, m.connection_reused))
        }
        AgentMetrics::Stt(m) => {
            add!(SttAudioDuration, secs(m.audio_duration));
            Some((m.acquire_time, m.connection_reused))
        }
        AgentMetrics::Interruption(m) => {
            add!(InterruptionNumRequests, count(Some(m.num_requests.into())));
            None
        }
        _ => None,
    };
    if let Some((Some(acquire), reused)) = connection
        && acquire > 0.0
    {
        lk_agents_telemetry::measure(
            cx,
            &ConnectionAcquireTime { model: model(), reused: BoolString(reused) },
            acquire,
        );
    }
}

#[cfg(test)]
#[path = "telemetry_tests.rs"]
pub(crate) mod tests;
