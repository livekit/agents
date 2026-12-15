use std::collections::BTreeMap;

use serde_json::Value;

use super::record::{SpanContext, SpanKind};

/// Process fields captured before either logging or the exporter starts.
#[crate::host(record(module = "telemetry", emit))]
#[derive(Debug, Clone)]
pub struct ProcessFields {
    pub sdk_version: String,
    pub cloud_agent_id: Option<String>,
    pub deployment_id: Option<String>,
    pub log_fields: BTreeMap<String, String>,
}

/// Immutable attribution for host callbacks. The active native job controls routing.
#[crate::host(class(name = "_core_Attribution", pid = false))]
pub trait HostAttribution: Send + Sync + Sized + 'static {
    #[host(new)]
    fn new() -> Self;

    /// Forward a log emitted inside a native callback to its active recording.
    #[host(call)]
    fn record_log(&self, record: crate::cli::LogRecord, span: Option<SpanContext>);

    #[host(call)]
    fn for_job(&self, job: crate::worker::job::Job, sdk_version: String) -> Self;

    #[host(call)]
    fn with_thread(&self, thread: Option<String>) -> Self;

    #[host(call)]
    fn with_job_from(&self, parent: &Self) -> Self;

    /// Compare dispatches by ownership, even when a job ID is reused.
    #[host(call)]
    fn same_job(&self, parent: &Self) -> bool;

    #[host(getter)]
    fn report_job(&self) -> Option<super::report::ReportJob>;

    #[host(getter)]
    fn thread(&self) -> Option<String>;

    #[host(getter)]
    fn log_fields(&self) -> BTreeMap<String, String>;

    #[host(call)]
    fn for_call(&self) -> Self;

    #[host(call)]
    fn for_text_run(&self) -> Self;

    #[host(call)]
    fn for_request(&self, channel: Option<String>) -> Self;

    #[host(getter)]
    fn channel(&self) -> Option<String>;
}

/// A span started through the host's OpenTelemetry API (an application span, or a framework span
/// around host-only code). Ended once; recorded by the process's exporter.
#[crate::host(class(name = "TelemetrySpan"))]
pub trait HostSpan: Send + Sync + Sized + 'static {
    /// What the hosting process lends the class: its tracer.
    #[host(env)]
    type Env;
    #[host(class(name = "_core_Attribution"))]
    type Attribution: HostAttribution;

    /// A missing parent starts a trace. The SDK bridge supplies IDs for an existing span.
    #[host(new)]
    #[allow(clippy::too_many_arguments, reason = "Preserve the public Python signature")]
    fn new(
        env: &Self::Env,
        name: String,
        scope: String,
        #[host(kw, default = None)] parent: Option<SpanContext>,
        #[host(kw, default = None)] kind: Option<SpanKind>,
        #[host(kw, default = None)] start_time: Option<u64>,
        #[host(kw, default = None)] ids: Option<SpanContext>,
        #[host(kw, default = None)] attribution: Option<std::sync::Arc<Self::Attribution>>,
    ) -> Self;

    #[host(getter)]
    fn context(&self) -> SpanContext;

    /// Whether the span has not ended.
    #[host(call)]
    fn is_recording(&self) -> bool;

    /// `None` removes nothing and is ignored.
    #[host(call)]
    fn set_attribute(&self, key: String, value: AttributeValue);

    /// Each attribute, as `set_attribute` sets it.
    #[host(call)]
    fn set_attributes(&self, attributes: Attributes);

    #[host(call)]
    fn add_event(
        &self,
        name: String,
        #[host(default = None)] attributes: Option<Attributes>,
        #[host(default = None)] timestamp: Option<u64>,
    );

    /// `description` is kept only with `Error`; `Ok` is final.
    #[host(call)]
    fn set_status(&self, code: StatusCode, #[host(default = None)] description: Option<String>);

    #[host(call)]
    fn update_name(&self, name: String);

    /// Ends the span; later calls do nothing.
    #[host(call)]
    fn end(&self, #[host(default = None)] end_time: Option<u64>);
}

/// `telemetry._Span`: the host's OpenTelemetry span over a native one.
#[crate::host(facade(
    path = "livekit.agents.telemetry",
    name = "_Span",
    base = "opentelemetry.trace.Span",
    foreign,
    native = HostSpan,
    from_native,
    extended
))]
pub trait SpanFacade {
    #[host(native = context)]
    fn get_span_context(&self) -> SpanContext;
    fn end(&self, #[host(default = None)] end_time: Option<u64>);
    fn set_attributes(&self, attributes: Attributes);
    fn set_attribute(&self, key: String, value: AttributeValue);
    fn add_event(
        &self,
        name: String,
        #[host(default = None)] attributes: Option<Attributes>,
        #[host(default = None)] timestamp: Option<u64>,
    );
    fn update_name(&self, name: String);
    fn is_recording(&self) -> bool;
}

/// The process's telemetry: the application endpoint, message capture and the export counters.
#[crate::host(functions(pid = false))]
pub trait Telemetry {
    #[host(class(name = "_core_Attribution"))]
    type Attribution: HostAttribution;

    #[host(function)]
    fn _core_conversation_keys() -> Vec<String>;

    /// Whether a GenAI attribute carries content in a hosted log.
    #[host(function)]
    fn _core_genai_content(key: String) -> bool;

    #[host(function)]
    fn _core_process_fields(sdk_version: String) -> ProcessFields;

    /// Starts the process's exporter, stamping `sdk_version`, with the application endpoint from
    /// the `OTEL_EXPORTER_OTLP_*` environment, and the process's product statistics unless they
    /// are opted out of. Later calls do nothing.
    #[host(function)]
    fn _core_telemetry_install(
        sdk_version: String,
        #[host(kw, default = None)] cloud_agent_id: Option<String>,
        #[host(kw, default = None)] deployment_id: Option<String>,
        #[host(kw, default = None)] python_version: Option<String>,
    );

    /// Send the process's spans and metrics to an OTLP/HTTP protobuf endpoint; arguments override
    /// the `OTEL_EXPORTER_OTLP_*` environment.
    #[host(function, name = "configure", path = "livekit.agents.telemetry")]
    fn _core_telemetry_configure(
        #[host(kw, default = None)] endpoint: Option<String>,
        #[host(kw, default = None)] headers: Option<BTreeMap<String, String>>,
        #[host(kw, default = None)] metadata: Option<BTreeMap<String, Value>>,
        #[host(kw, default = None)] allow_pii: Option<bool>,
    ) -> Result<(), TelemetryConfigError>;

    /// Records a span the application's OpenTelemetry SDK ended (the bridge of an SDK provider),
    /// using the context captured when the span started.
    #[host(function)]
    fn _core_telemetry_export(
        span: EndedSpan,
        #[host(kw, default = None)] attribution: Option<std::sync::Arc<Self::Attribution>>,
    );

    /// Whether model request and response messages and judge explanations are recorded.
    #[host(function, name = "set_capture_content", path = "livekit.agents.telemetry")]
    fn _core_set_capture_content(enabled: bool);

    /// The process-exit flush: every destination's queue, bounded.
    #[host(function)]
    async fn _core_telemetry_shutdown();
}

/// One asyncio loop's stall watch: the loop's
/// own timer beats it every 20 ms; the process's detector records a beat 100 ms old as a stall,
/// with the loop thread's stack where it can be read. Beats take no lock.
#[crate::host(class(name = "_core_LoopWatch"))]
pub trait LoopWatch: Send + Sync + Sized + 'static {
    #[host(class(name = "_core_Attribution"))]
    type Attribution: HostAttribution;

    /// Watches the loop running on OS thread `os_thread` (`threading.get_native_id()`); its
    /// stalls go under `parent` and count on `job`'s sessions. `whole_process`: the process runs
    /// this job alone (the process executor), so its other running Python threads join the job's
    /// profile; otherwise the profile holds the loop thread alone.
    #[host(new)]
    fn new(
        os_thread: u64,
        #[host(kw, default = None)] parent: Option<SpanContext>,
        #[host(kw, default = None)] job: Option<std::sync::Arc<Self::Attribution>>,
        #[host(kw, default = false)] whole_process: bool,
    ) -> Self;

    /// The loop ran.
    #[host(call)]
    fn beat(&self);

    /// The loop is done; a stall in progress is recorded.
    #[host(call)]
    fn close(&self);
}

/// An OpenTelemetry attribute value: a scalar, or a sequence of scalars (a tuple too).
#[crate::host(codec(
    extract,
    host = "opentelemetry.util.types.AttributeValue",
    py = "py_values::attribute_value"
))]
pub type AttributeValue = Value;

/// OpenTelemetry attributes: any mapping of keys to attribute values.
#[crate::host(codec(
    extract,
    host = "collections.abc.Mapping[str, opentelemetry.util.types.AttributeValue]",
    py = "py_values::attributes"
))]
pub type Attributes = BTreeMap<String, Value>;

/// A span an application's OpenTelemetry SDK ended.
#[crate::host(record(
    module = "telemetry",
    host_type = "opentelemetry.sdk.trace.ReadableSpan",
    boundary,
    extract
))]
#[derive(Debug, Clone)]
pub struct EndedSpan {
    pub name: String,
    #[host(path = "instrumentation_scope.name", missing_default)]
    pub scope: String,
    #[host(call = "get_span_context")]
    pub context: Option<SpanContext>,
    pub parent: Option<SpanContext>,
    pub kind: SpanKind,
    pub start_time: Option<u64>,
    pub end_time: Option<u64>,
    #[host(missing_default)]
    pub attributes: Attributes,
    pub events: Vec<EndedSpanEvent>,
    #[host(path = "status.status_code")]
    pub status: StatusCode,
    #[host(path = "status.description")]
    pub description: Option<String>,
}

/// An event of an [`EndedSpan`].
#[crate::host(record(
    module = "telemetry",
    host_type = "opentelemetry.sdk.trace.Event",
    boundary,
    extract
))]
#[derive(Debug, Clone)]
pub struct EndedSpanEvent {
    pub name: String,
    #[host(missing_default)]
    pub attributes: Attributes,
    pub timestamp: u64,
}

/// OpenTelemetry's `StatusCode`.
#[crate::host(native_enum(name = "StatusCode", host_type = "opentelemetry.trace.StatusCode"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusCode {
    Unset,
    Ok,
    Error,
}

/// A `configure` argument out of its domain.
#[crate::host(error(kind = "ValueError"))]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct TelemetryConfigError(pub String);
