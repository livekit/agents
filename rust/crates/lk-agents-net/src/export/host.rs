use std::collections::BTreeMap;
use std::sync::Arc;

use lk_agents_abi::telemetry;
use lk_agents_abi::telemetry::decl::{Attrs, json};
use lk_agents_abi::telemetry::host::{EndedSpan, HostSpan as _, StatusCode};
use lk_agents_abi::telemetry::record::{
    EventRecord, JobKey, Key, KeyValues, Record, SpanContext, SpanKind, SpanRecord, Status,
};
use lk_agents_abi::telemetry::semconv::protocol;
use lk_agents_abi::telemetry::spans::common;
use parking_lot::Mutex;
use serde_json::Value;

use crate::env::ProcessEnv;
use lk_agents_telemetry::Tracer;

/// Normalize the host record once. Each destination filters its own copy at export.
pub fn process_log(
    job: &JobKey,
    mut record: lk_agents_abi::cli::LogRecord,
    span: Option<SpanContext>,
) -> lk_agents_abi::telemetry::record::LogRecord {
    use lk_agents_abi::telemetry::{record::LogRecord, semconv::otel};
    let severity_number = match record.level.as_str() {
        "TRACE" => 1,
        "DEBUG" => 5,
        "INFO" => 9,
        "WARNING" | "WARN" => 13,
        "ERROR" => 17,
        "CRITICAL" | "FATAL" => 21,
        _ => 0,
    };
    if let Some(trace) = record.exception {
        record.fields.insert(otel::EXCEPTION_STACKTRACE.into(), trace.into());
    }
    if let Some(pid) = record.process_id {
        record.fields.insert("process.pid".into(), pid.into());
    }
    LogRecord {
        scope: record.logger.into(),
        body: record.message.into(),
        time_unix_nanos: (record.timestamp * 1e9) as u64,
        severity_number,
        severity_text: record.level.into(),
        attributes: record
            .fields
            .into_iter()
            .filter_map(|(k, v)| Some((k.into(), json(&v)?)))
            .collect(),
        span: span.and_then(SpanContext::valid),
        job: Some(job.clone()),
    }
}

#[derive(Clone, Default)]
pub struct HostAttribution {
    pub context: telemetry::Attribution,
    report: Option<Arc<telemetry::report::ReportJob>>,
}

impl HostAttribution {
    pub fn from_callback(cx: &telemetry::Cx) -> Option<Self> {
        cx.job()?;
        Some(Self { context: cx.attribution(), report: None })
    }
}

impl telemetry::host::HostAttribution for HostAttribution {
    fn record_log(&self, record: lk_agents_abi::cli::LogRecord, span: Option<SpanContext>) {
        use telemetry::record::RecordSink as _;
        if let (Some(exporter), Some(job)) = (super::exporter(), &self.context.job) {
            exporter.record(Record::ProcessLog(process_log(job, record, span)));
        }
    }

    fn new() -> Self {
        Self::default()
    }

    fn for_job(&self, job: lk_agents_abi::worker::job::Job, sdk_version: String) -> Self {
        let room = job.room.unwrap_or_default();
        let mut next = self.clone();
        next.context.job = Some(Arc::new(JobKey(job.id.clone())));
        next.report = Some(Arc::new(telemetry::report::ReportJob {
            job_id: job.id,
            room_id: room.sid,
            room: room.name,
            agent_name: job.agent_name,
            sdk_version,
        }));
        next
    }

    // An absent or empty storage ID keeps the inherited thread. Cx::with_thread can clear it.
    fn with_thread(&self, thread: Option<String>) -> Self {
        let mut next = self.clone();
        if let Some(id) = thread.filter(|id| !id.is_empty()) {
            next.context.thread = Some(id.into());
        }
        next
    }

    fn with_job_from(&self, parent: &Self) -> Self {
        let mut next = self.clone();
        next.context.job.clone_from(&parent.context.job);
        next.report.clone_from(&parent.report);
        next
    }

    fn same_job(&self, parent: &Self) -> bool {
        match (&self.report, &parent.report) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }

    fn report_job(&self) -> Option<telemetry::report::ReportJob> {
        self.report.as_deref().cloned()
    }

    fn thread(&self) -> Option<String> {
        self.context.thread.as_deref().map(str::to_owned)
    }

    fn log_fields(&self) -> BTreeMap<String, String> {
        let mut fields = BTreeMap::new();
        self.context.log_fields(|key, value| {
            fields.insert(key.into(), value.into());
        });
        if let Some(job) = &self.report {
            if !job.room_id.is_empty() {
                fields.insert(common::log_keys::ROOM_ID.into(), job.room_id.clone());
            }
            if !job.room.is_empty() {
                fields.insert(protocol::LK_PII_ROOM_NAME.into(), job.room.clone());
            }
        }
        fields
    }

    fn for_call(&self) -> Self {
        self.for_request(Some(common::VOICE_CHANNEL.into()))
    }

    fn for_text_run(&self) -> Self {
        if self.context.channel.is_some() {
            self.clone()
        } else {
            self.for_request(Some("text".into()))
        }
    }

    fn for_request(&self, channel: Option<String>) -> Self {
        let mut next = self.clone();
        next.context.channel = channel.map(Arc::from);
        next
    }

    fn channel(&self) -> Option<String> {
        self.context.channel.as_deref().map(str::to_owned)
    }
}

pub struct HostSpan {
    tracer: Tracer,
    context: SpanContext,
    job: Option<JobKey>,
    open: Mutex<Option<Open>>,
}

struct Open {
    name: String,
    scope: String,
    kind: SpanKind,
    parent: Option<u64>,
    start: u64,
    attributes: KeyValues,
    events: Vec<EventRecord>,
    status: Status,
}

fn attributes(values: BTreeMap<String, Value>) -> KeyValues {
    values.into_iter().filter_map(|(k, v)| Some((Key::Owned(k), json(&v)?))).collect()
}

impl HostSpan {
    #[allow(clippy::too_many_arguments, reason = "The host span's constructor arguments")]
    fn open(
        tracer: Tracer,
        name: String,
        scope: String,
        parent: Option<SpanContext>,
        kind: Option<SpanKind>,
        start_time: Option<u64>,
        ids: Option<SpanContext>,
        attribution: Option<Arc<HostAttribution>>,
    ) -> Self {
        let parent = parent.and_then(SpanContext::valid);
        let context = match ids.and_then(SpanContext::valid) {
            Some(ids) => ids,
            None => tracer.root().continuing(parent).child_context(),
        };
        let mut attributes = KeyValues::new();
        let conversation = attribution.as_ref().map(|a| &a.context);
        let job = conversation.and_then(|a| a.job.as_deref()).cloned();
        common::ConversationAttributes::new(
            conversation.and_then(|a| a.thread.as_deref()),
            conversation.and_then(|a| a.channel.as_deref()),
        )
        .write(&mut attributes);
        let open = Open {
            name,
            scope,
            kind: kind.unwrap_or_default(),
            parent: parent.map(|p| p.span_id),
            start: start_time.unwrap_or_else(|| tracer.now_nanos()),
            attributes,
            events: Vec::new(),
            status: Status::Unset,
        };
        HostSpan { tracer, context, job, open: Mutex::new(Some(open)) }
    }
}

/// Records a span the application's OpenTelemetry SDK ended, as its host span would have.
pub fn record_ended(tracer: Tracer, span: EndedSpan, attribution: Option<Arc<HostAttribution>>) {
    let Some(ids) = span.context else { return };
    let host = HostSpan::open(
        tracer,
        span.name,
        span.scope,
        span.parent,
        Some(span.kind),
        span.start_time,
        Some(ids),
        attribution,
    );
    for (key, value) in span.attributes {
        host.set_attribute(key, value);
    }
    for event in span.events {
        host.add_event(event.name, Some(event.attributes), Some(event.timestamp));
    }
    host.set_status(span.status, span.description);
    host.end(span.end_time);
}

impl lk_agents_abi::telemetry::host::HostSpan for HostSpan {
    type Env = ProcessEnv;
    type Attribution = HostAttribution;

    fn new(
        env: &ProcessEnv,
        name: String,
        scope: String,
        parent: Option<SpanContext>,
        kind: Option<SpanKind>,
        start_time: Option<u64>,
        ids: Option<SpanContext>,
        attribution: Option<Arc<HostAttribution>>,
    ) -> Self {
        HostSpan::open(env.tracer.clone(), name, scope, parent, kind, start_time, ids, attribution)
    }

    fn context(&self) -> SpanContext {
        self.context
    }

    fn is_recording(&self) -> bool {
        self.open.lock().is_some()
    }

    fn set_attribute(&self, key: String, value: Value) {
        if common::ConversationAttributes::is_key(&key) {
            return;
        }
        let Some(value) = json(&value) else { return };
        if let Some(open) = self.open.lock().as_mut() {
            match open.attributes.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = value,
                None => open.attributes.push((Key::Owned(key), value)),
            }
        }
    }

    fn set_attributes(&self, attributes: BTreeMap<String, Value>) {
        for (key, value) in attributes {
            self.set_attribute(key, value);
        }
    }

    fn add_event(
        &self,
        name: String,
        attributes: Option<BTreeMap<String, Value>>,
        timestamp: Option<u64>,
    ) {
        let time = timestamp.unwrap_or_else(|| self.tracer.now_nanos());
        let attributes = self::attributes(attributes.unwrap_or_default());
        if let Some(open) = self.open.lock().as_mut() {
            open.events.push(EventRecord {
                name: Key::Owned(name),
                time_unix_nanos: time,
                attributes,
            });
        }
    }

    fn set_status(&self, code: StatusCode, description: Option<String>) {
        let mut open = self.open.lock();
        let Some(open) = open.as_mut().filter(|o| o.status != Status::Ok) else { return };
        open.status = match code {
            StatusCode::Ok => Status::Ok,
            StatusCode::Error => Status::Error(description.unwrap_or_default()),
            StatusCode::Unset => Status::Unset,
        };
    }

    fn update_name(&self, name: String) {
        if let Some(open) = self.open.lock().as_mut() {
            open.name = name;
        }
    }

    fn end(&self, end_time: Option<u64>) {
        let Some(open) = self.open.lock().take() else { return };
        let end = end_time.unwrap_or_else(|| self.tracer.now_nanos()).max(open.start);
        self.tracer.record(Record::Span(SpanRecord {
            context: self.context,
            parent: open.parent,
            name: Key::Owned(open.name),
            kind: open.kind,
            start_unix_nanos: open.start,
            end_unix_nanos: end,
            attributes: open.attributes,
            events: open.events,
            links: Vec::new(),
            status: open.status,
            scope: Key::Owned(open.scope),
            job: self.job.clone(),
        }));
    }
}
