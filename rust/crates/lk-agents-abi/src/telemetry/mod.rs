#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

/// Telemetry limits; the decisions are `lk_agents_core::telemetry::policy`'s.
pub mod policy {
    pub const BLOCKED_WARNING: std::time::Duration = std::time::Duration::from_millis(100);
    pub const BLOCKED_ERROR: std::time::Duration = std::time::Duration::from_millis(500);

    /// The bound on a job's final telemetry flush.
    pub const SHUTDOWN_TIMEOUT_SECONDS: f64 = 10.0;

    pub const UPLOAD_TIMEOUT_SECONDS: u64 = 900;

    /// What a redacted destination sees in place of an exception message or error status.
    pub const REDACTED_EXCEPTION: &str = "exception details redacted";
}

pub mod decl;
pub mod errors;
pub mod health;
pub mod host;
pub mod instruments;
pub mod record;
pub mod report;
pub mod runner;
pub mod storage;

/// Keys and names owned by the registries the agents registry depends on. A declaration names
/// these constants; it never redeclares their keys as literals (`lk-agents-codegen --check`).
///
/// Hand-maintained mirror of the pinned registries (the pins are in `lk-agents-codegen`'s
/// telemetry module). Once livekit/protocol publishes `otel/model/shared` with generated Rust
/// constants, `protocol` becomes that generated file, and `otel` a weaver template over the
/// pinned OpenTelemetry and GenAI registries; the declarations do not change.
pub mod semconv {
    /// livekit/protocol `otel/model/shared`: correlation keys shared with the client SDKs.
    pub mod protocol {
        pub const LK_ROOM_ID: &str = "lk.room_id";
        pub const LK_JOB_ID: &str = "lk.job_id";
        pub const LK_PARTICIPANT_ID: &str = "lk.participant_id";
        pub const LK_TRACK_ID: &str = "lk.track_id";
        pub const LK_PII_ROOM_NAME: &str = "lk.pii.room_name";
        pub const LK_PII_PARTICIPANT_IDENTITY: &str = "lk.pii.participant_identity";
        pub const LK_SDK_NAME: &str = "lk.sdk.name";
        pub const LK_SDK_VERSION: &str = "lk.sdk.version";
        pub const LK_TRACK_SOURCE: &str = "lk.track_source";
        pub const LK_DISCONNECT_REASON: &str = "lk.disconnect_reason";
        pub const LK_AGENT_NAME: &str = "lk.agent_name";
    }

    /// OpenTelemetry semantic conventions v1.44.0 and the GenAI registry.
    pub mod otel {
        pub const ERROR_TYPE: &str = "error.type";
        pub const SERVICE_NAME: &str = "service.name";
        pub const EXCEPTION_TYPE: &str = "exception.type";
        pub const EXCEPTION_MESSAGE: &str = "exception.message";
        pub const EXCEPTION_STACKTRACE: &str = "exception.stacktrace";
        pub const RPC_METHOD: &str = "rpc.method";
        pub const HTTP_REQUEST_METHOD: &str = "http.request.method";
        pub const HTTP_ROUTE: &str = "http.route";
        pub const HTTP_RESPONSE_STATUS_CODE: &str = "http.response.status_code";

        pub const GEN_AI_AGENT_NAME: &str = "gen_ai.agent.name";
        pub const GEN_AI_CONVERSATION_ID: &str = "gen_ai.conversation.id";
        pub const GEN_AI_EVALUATION_EXPLANATION: &str = "gen_ai.evaluation.explanation";
        pub const GEN_AI_EVALUATION_NAME: &str = "gen_ai.evaluation.name";
        pub const GEN_AI_EVALUATION_SCORE_LABEL: &str = "gen_ai.evaluation.score.label";
        pub const GEN_AI_INPUT_MESSAGES: &str = "gen_ai.input.messages";
        pub const GEN_AI_OPERATION_NAME: &str = "gen_ai.operation.name";
        pub const GEN_AI_OUTPUT_MESSAGES: &str = "gen_ai.output.messages";
        pub const GEN_AI_OUTPUT_TYPE: &str = "gen_ai.output.type";
        pub const GEN_AI_PROVIDER_NAME: &str = "gen_ai.provider.name";
        pub const GEN_AI_REQUEST_MODEL: &str = "gen_ai.request.model";
        pub const GEN_AI_REQUEST_STREAM: &str = "gen_ai.request.stream";
        pub const GEN_AI_RESPONSE_FINISH_REASONS: &str = "gen_ai.response.finish_reasons";
        pub const GEN_AI_RESPONSE_ID: &str = "gen_ai.response.id";
        pub const GEN_AI_RESPONSE_MODEL: &str = "gen_ai.response.model";
        pub const GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK: &str = "gen_ai.response.time_to_first_chunk";
        pub const GEN_AI_SYSTEM_INSTRUCTIONS: &str = "gen_ai.system_instructions";
        pub const GEN_AI_TOOL_CALL_ARGUMENTS: &str = "gen_ai.tool.call.arguments";
        pub const GEN_AI_TOOL_CALL_ID: &str = "gen_ai.tool.call.id";
        pub const GEN_AI_TOOL_CALL_RESULT: &str = "gen_ai.tool.call.result";
        pub const GEN_AI_TOOL_DEFINITIONS: &str = "gen_ai.tool.definitions";
        pub const GEN_AI_TOOL_DESCRIPTION: &str = "gen_ai.tool.description";
        pub const GEN_AI_TOOL_NAME: &str = "gen_ai.tool.name";
        pub const GEN_AI_TOOL_TYPE: &str = "gen_ai.tool.type";
        pub const GEN_AI_USAGE_INPUT_TOKENS: &str = "gen_ai.usage.input_tokens";
        pub const GEN_AI_USAGE_OUTPUT_TOKENS: &str = "gen_ai.usage.output_tokens";
        pub const GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: &str =
            "gen_ai.usage.cache_read.input_tokens";
        pub const GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS: &str =
            "gen_ai.usage.cache_write.input_tokens";
        pub const GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: &str =
            "gen_ai.usage.reasoning.output_tokens";
        pub const GEN_AI_USAGE_TEXT_INPUT_TOKENS: &str = "gen_ai.usage.text.input_tokens";
        pub const GEN_AI_USAGE_AUDIO_INPUT_TOKENS: &str = "gen_ai.usage.audio.input_tokens";
        pub const GEN_AI_USAGE_IMAGE_INPUT_TOKENS: &str = "gen_ai.usage.image.input_tokens";
        pub const GEN_AI_USAGE_TEXT_OUTPUT_TOKENS: &str = "gen_ai.usage.text.output_tokens";
        pub const GEN_AI_USAGE_AUDIO_OUTPUT_TOKENS: &str = "gen_ai.usage.audio.output_tokens";
        pub const GEN_AI_USAGE_TEXT_CACHE_READ_INPUT_TOKENS: &str =
            "gen_ai.usage.text.cache_read.input_tokens";
        pub const GEN_AI_USAGE_AUDIO_CACHE_READ_INPUT_TOKENS: &str =
            "gen_ai.usage.audio.cache_read.input_tokens";
        pub const GEN_AI_USAGE_IMAGE_CACHE_READ_INPUT_TOKENS: &str =
            "gen_ai.usage.image.cache_read.input_tokens";
        pub const GEN_AI_WORKFLOW_NAME: &str = "gen_ai.workflow.name";
        pub const GEN_AI_TOKEN_MODALITY: &str = "gen_ai.token.modality";

        /// Metrics imported from the GenAI registry.
        pub const GEN_AI_EXECUTE_TOOL_DURATION: &str = "gen_ai.execute_tool.duration";
        pub const GEN_AI_INVOKE_AGENT_DURATION: &str = "gen_ai.invoke_agent.duration";
        pub const GEN_AI_CLIENT_INFERENCE_USAGE_INPUT_TOKENS: &str =
            "gen_ai.client.inference.usage.input_tokens";
        pub const GEN_AI_CLIENT_INFERENCE_USAGE_OUTPUT_TOKENS: &str =
            "gen_ai.client.inference.usage.output_tokens";
    }
}

pub mod spans;

use std::sync::Arc;

use decl::{Observability, SpanDecl};
use record::{JobKey, Record, SpanContext};

/// What records a context's spans: the process tracer (`lk_agents_telemetry::Tracer`), or
/// the DST's.
pub trait Recorder: Send + Sync {
    fn record(&self, record: Record);
    /// Wall-clock unix nanoseconds from the injected clock.
    fn now_nanos(&self) -> u64;
    /// A new span or trace id half, never zero.
    fn next_id(&self) -> u64;
    /// GenAI message capture: whether request and response messages are recorded on spans.
    fn capture_content(&self) -> bool;
}

/// The span work runs under, explicitly passed (`telemetry.md`, "Context across boundaries"):
/// nothing is entered into a thread-local, so the context stays correct across `.await` and
/// concurrent tasks. Every host call takes one; [`Cx::NONE`] records nothing and makes a call run
/// under no span.
#[derive(Clone)]
pub struct Cx {
    recorder: Option<Arc<dyn Recorder>>,
    current: Option<Current>,
    conversation: Option<Arc<str>>,
    attribution: Attribution,
    // Only the active job routes inference and owns recorded spans and measurements.
    active_job: Option<Arc<JobKey>>,
}

#[derive(Clone, Copy)]
struct Current {
    span: SpanContext,
    /// The declared span's name; `None` for a span from outside the framework (an application
    /// span, a `traceparent`).
    name: Option<&'static str>,
}

/// Spans and tasks share the same snapshot without retaining the recorder.
#[derive(Clone, Default)]
pub struct Attribution {
    pub job: Option<Arc<JobKey>>,
    pub thread: Option<Arc<str>>,
    /// The dispatch's thread, known once its lookup finished; reported only when it differs from
    /// `thread`.
    pub requested_thread: Option<Arc<str>>,
    pub channel: Option<Arc<str>>,
}

impl Attribution {
    const EMPTY: Self = Self { job: None, thread: None, requested_thread: None, channel: None };

    pub fn conversation(&self) -> spans::common::ConversationAttributes {
        spans::common::ConversationAttributes::new(self.thread.as_deref(), self.channel.as_deref())
            .with_requested(self.requested_thread.as_deref())
    }

    pub fn log_fields(&self, mut add: impl FnMut(&'static str, &str)) {
        if let Some(job) = &self.job {
            add(spans::common::log_keys::JOB_ID, &job.0);
        }
        if let Some(thread) = &self.thread {
            add(spans::common::log_keys::THREAD_ID, thread);
        }
        let requested = spans::common::ConversationAttributes::requested_thread(
            self.requested_thread.as_deref(),
            self.thread.as_deref(),
        );
        if let Some(requested) = requested {
            add(spans::common::log_keys::REQUESTED_THREAD_ID, requested);
        }
        if let Some(channel) = &self.channel {
            add(spans::common::log_keys::CHANNEL, channel);
        }
    }
}

impl Cx {
    pub fn conversation_attributes(&self) -> spans::common::ConversationAttributes {
        self.attribution.conversation()
    }

    pub fn attribution(&self) -> Attribution {
        let mut fields = self.attribution.clone();
        if let Some(job) = &self.active_job {
            fields.job = Some(job.clone());
        }
        fields
    }

    /// Inherit log and conversation fields without changing the active job.
    pub fn with_attribution(mut self, context: Attribution) -> Self {
        self.attribution = context;
        self
    }

    /// No span: a host call made under it runs with no current span, and spans opened under it
    /// record nothing.
    pub const NONE: Cx = Cx {
        recorder: None,
        current: None,
        conversation: None,
        attribution: Attribution::EMPTY,
        active_job: None,
    };

    /// A context with no current span, outside any job, recording to `recorder`.
    pub fn root(recorder: Arc<dyn Recorder>) -> Cx {
        Cx { recorder: Some(recorder), ..Cx::NONE }
    }

    /// What records this context's spans; `None` for [`Cx::NONE`].
    pub fn recorder(&self) -> Option<&Arc<dyn Recorder>> {
        self.recorder.as_ref()
    }

    /// The same parent, job and conversation, recording through an owning operation's adapter.
    pub fn with_recorder(mut self, recorder: Arc<dyn Recorder>) -> Cx {
        self.recorder = Some(recorder);
        self
    }

    /// Wall-clock unix nanoseconds; 0 for a context that records nothing.
    pub fn now_nanos(&self) -> u64 {
        self.recorder.as_ref().map_or(0, |r| r.now_nanos())
    }

    /// Whether GenAI message content is recorded.
    pub fn capture_content(&self) -> bool {
        self.recorder.as_ref().is_some_and(|r| r.capture_content())
    }

    /// The current span, what a host call activates and a `traceparent` carries.
    pub fn span(&self) -> Option<SpanContext> {
        self.current.map(|c| c.span)
    }

    /// The current span's declared name, for the parent check; `None` for no span or one from
    /// outside the framework.
    pub fn current_name(&self) -> Option<&'static str> {
        self.current.and_then(|c| c.name)
    }

    pub fn job(&self) -> Option<&JobKey> {
        self.active_job.as_deref()
    }

    pub fn conversation(&self) -> Option<&str> {
        self.thread().or(self.conversation.as_deref())
    }

    pub fn channel(&self) -> Option<&str> {
        self.attribution.channel.as_deref()
    }

    pub fn with_channel(mut self, channel: Option<&str>) -> Cx {
        self.attribution.channel = channel.map(Arc::from);
        self
    }

    pub fn thread(&self) -> Option<&str> {
        self.attribution.thread.as_deref()
    }

    /// The resolved thread takes precedence over a room or session fallback.
    pub fn with_thread(mut self, thread: Option<&str>) -> Cx {
        self.attribution.thread = thread.filter(|id| !id.is_empty()).map(Arc::from);
        self
    }

    /// The dispatch's thread, once its lookup finished. Empty requests none.
    pub fn with_requested_thread(mut self, requested: Option<&str>) -> Cx {
        self.attribution.requested_thread = requested.filter(|id| !id.is_empty()).map(Arc::from);
        self
    }

    /// The same context, recording for `job`.
    pub fn with_job(mut self, job: Option<JobKey>) -> Cx {
        self.active_job = job.map(Arc::new);
        self
    }

    /// The same context, its spans carrying `gen_ai.conversation.id`.
    pub fn with_conversation(mut self, conversation: Option<&str>) -> Cx {
        self.conversation = conversation.map(Arc::from);
        self
    }

    /// The same context under `span`, a framework span of type `P` recorded elsewhere (a voice
    /// effect's `SpanContext`).
    pub fn under<P: SpanDecl<Audience = Observability>>(mut self, span: SpanContext) -> Cx {
        self.current = Some(Current { span, name: Some(P::NAME) });
        self
    }

    /// The same context under a span from outside the framework: an application span captured
    /// at a host entry, or a `traceparent`. `None` starts new traces.
    pub fn continuing(mut self, span: Option<SpanContext>) -> Cx {
        self.current = span.map(|span| Current { span, name: None });
        self
    }

    /// A new span's context under the current span: its trace, or a new one.
    pub fn child_context(&self) -> SpanContext {
        let next = || self.recorder.as_ref().map_or(1, |r| r.next_id());
        let trace_id = match self.current {
            Some(c) => c.span.trace_id,
            None => (u128::from(next()) << 64) | u128::from(next()),
        };
        SpanContext {
            trace_id,
            span_id: next(),
            sampled: self.current.is_none_or(|c| c.span.sampled),
        }
    }
}
