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

#[derive(Clone, Default)]
pub struct HostAttribution {
    pub context: telemetry::Attribution,
    report: Option<Arc<telemetry::report::ReportJob>>,
    /// The channel of the job's calls, decided as the job starts; `voice` outside a job.
    call_channel: Option<Arc<str>>,
}

impl telemetry::host::HostAttribution for HostAttribution {
    fn new() -> Self {
        Self::default()
    }

    fn for_job(&self, job: lk_agents_abi::worker::job::Job, sdk_version: String) -> Self {
        let channel: Arc<str> = lk_agents_abi::worker::job::job_channel(&job).into();
        let room = job.room.unwrap_or_default();
        let mut next = self.clone();
        next.context.job = Some(Arc::new(JobKey(job.id.clone())));
        next.context.channel = Some(channel.clone());
        next.call_channel = Some(channel);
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
        next.call_channel.clone_from(&parent.call_channel);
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
        let mut next = self.clone();
        next.context.channel =
            Some(self.call_channel.clone().unwrap_or_else(|| common::VOICE_CHANNEL.into()));
        next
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

#[cfg(test)]
mod tests {
    use super::*;
    use livekit_protocol::ThreadSessionChannel as Channel;
    use lk_agents_abi::telemetry::host::HostAttribution as _;

    fn job(channel: i32) -> lk_agents_abi::worker::job::Job {
        livekit_protocol::Job {
            id: "AJ_1".into(),
            thread_session_channel: channel,
            ..Default::default()
        }
    }

    // Catches: a job's logs and application spans, or the calls it starts, on `voice` when its
    // dispatch names a channel, and a job of a dispatch that names none on anything else.
    #[test]
    fn a_job_and_its_calls_use_the_dispatch_channel_else_voice() {
        let process = HostAttribution::new().for_call();
        assert_eq!(process.channel().as_deref(), Some("voice"));
        for (dispatched, channel) in [
            (Channel::TscPhone as i32, "phone"),
            (Channel::TscUnspecified as i32, "voice"),
            (99, "voice"),
        ] {
            let job = process.for_job(job(dispatched), "2.0.0".into());
            assert_eq!(job.channel().as_deref(), Some(channel));
            assert_eq!(job.log_fields().get("lk.channel").map(String::as_str), Some(channel));
            // A request inside the job keeps its own channel; a call it starts is the job's.
            let request = job.for_request(Some("a2a".into()));
            assert_eq!(request.for_call().channel().as_deref(), Some(channel));
            let nested = HostAttribution::new().with_job_from(&job);
            assert_eq!(nested.for_call().channel().as_deref(), Some(channel));
        }
    }
}
