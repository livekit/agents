use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use super::proto::metrics::v1::Metric;
use lk_agents_abi::telemetry::record::{JobKey, KeyValues, LogRecord, Record, SpanRecord};

use lk_agents_abi::telemetry::spans::common;

use super::config::{AppConfig, CloudEndpoint, CloudRecording, ProcessIdentity, SessionIdentity};
use super::metrics::Aggregator;

/// Spans one undecided job holds in the exporter before its recording decision.
pub(super) const HELD_SPANS: usize = 1024;

/// What the Cloud destination does with one of a job's records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Export,
    /// Kept until the job's recording decision.
    Hold,
    Drop,
    /// Dropped: the job's hold is full.
    Capacity,
    /// Dropped: the project disabled the job's recording.
    Disabled,
}

/// Records one request carries.
pub(crate) const BATCH_RECORDS: usize = 512;

/// Per-destination queue bounds. Sized for a session's end-of-session report burst.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub records: usize,
    pub bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { records: 8192, bytes: 16 * 1024 * 1024 }
    }
}

/// A queue's retained records and bytes against its destination's bound.
#[derive(Default)]
struct Usage {
    records: usize,
    bytes: usize,
}

impl Usage {
    fn admit(&mut self, limits: &Limits, bytes: usize) -> bool {
        if self.records >= limits.records || self.bytes.saturating_add(bytes) > limits.bytes {
            return false;
        }
        self.records += 1;
        self.bytes += bytes;
        true
    }

    fn release(&mut self, bytes: usize) {
        self.records = self.records.saturating_sub(1);
        self.bytes = self.bytes.saturating_sub(bytes);
    }
}

enum Decision {
    Undecided,
    Recording(CloudRecording),
    /// The project disabled recording; nothing more is sent for this job.
    Disabled,
}

struct Job {
    identity: Arc<SessionIdentity>,
    decision: Decision,
    held: Vec<(SpanRecord, usize)>,
    spans: VecDeque<(SpanRecord, usize)>,
    logs: VecDeque<(LogRecord, usize)>,
    metrics: Aggregator,
}

pub(crate) struct AppDestination {
    pub config: Arc<AppConfig>,
    spans: VecDeque<(AppSpan, usize)>,
    logs: VecDeque<(LogRecord, usize)>,
    usage: Usage,
    metrics: Aggregator,
}

/// A span for the application endpoint, which mixes jobs: each span carries its job's identity.
pub(crate) struct AppSpan {
    pub span: SpanRecord,
    pub job: Option<Arc<SessionIdentity>>,
}

/// One request's worth of records, taken from the queues; encoded outside the lock.
pub(crate) enum Batch {
    Cloud {
        job: JobKey,
        identity: Arc<SessionIdentity>,
        recording: CloudRecording,
        /// The application's `configure(metadata=)`, stamped on Cloud's spans too.
        metadata: KeyValues,
        payload: Cloud,
    },
    App {
        config: Arc<AppConfig>,
        payload: App,
    },
}

/// A Cloud request: one job's spans, report records or metrics.
pub(crate) enum Cloud {
    Spans(Vec<SpanRecord>),
    Logs(Vec<LogRecord>),
    Metrics(Vec<Metric>),
}

/// An application request: spans or metrics, never report records.
pub(crate) enum App {
    Spans(Vec<AppSpan>),
    Logs(Vec<LogRecord>),
    Metrics(Vec<Metric>),
}

/// Which records a take selects.
#[derive(Clone, Copy)]
pub(crate) struct Take<'a> {
    /// Only this job's Cloud records, and no application records.
    pub job: Option<&'a JobKey>,
    pub metrics: bool,
    /// Everything queued, not only full batches.
    pub all: bool,
}

pub(crate) struct State {
    pub process: ProcessIdentity,
    pub limits: Limits,
    pub cloud: Option<CloudEndpoint>,
    jobs: BTreeMap<JobKey, Job>,
    cloud_usage: Usage,
    pub app: Option<AppDestination>,
    /// Replaced application destinations, exported once more and then dropped.
    retired: Vec<AppDestination>,
    pub closed: bool,
}

impl State {
    pub fn new(process: ProcessIdentity, limits: Limits) -> Self {
        State {
            process,
            limits,
            cloud: None,
            jobs: BTreeMap::new(),
            cloud_usage: Usage::default(),
            app: None,
            retired: Vec::new(),
            closed: false,
        }
    }

    /// Does nothing when the job is already open.
    pub fn open_job(&mut self, key: JobKey, identity: SessionIdentity, now: u64) {
        if self.jobs.contains_key(&key) {
            return;
        }
        let metrics = Aggregator::new(super::config::Temporality::Delta, now);
        self.jobs.insert(
            key,
            Job {
                identity: Arc::new(identity),
                decision: Decision::Undecided,
                held: Vec::new(),
                spans: VecDeque::new(),
                logs: VecDeque::new(),
                metrics,
            },
        );
    }

    /// Releases the held spans when the job records traces, else drops them. Does nothing when
    /// the job is not open or already decided.
    pub fn register_job(&mut self, key: &JobKey, recording: CloudRecording, now: u64) {
        let Some(job) = self.jobs.get_mut(key) else { return };
        if !matches!(job.decision, Decision::Undecided) {
            return;
        }
        let held = std::mem::take(&mut job.held);
        if self.cloud.is_some() && recording.traces {
            job.spans.extend(held);
        } else {
            held.iter().for_each(|(_, bytes)| self.cloud_usage.release(*bytes));
        }
        // Before registration only process logs can be queued. take skips undecided jobs.
        if self.cloud.is_none() || !recording.process_logs {
            job.logs.drain(..).for_each(|(_, bytes)| self.cloud_usage.release(bytes));
        }
        if self.cloud.is_none() || !recording.metrics {
            job.metrics = Aggregator::new(super::config::Temporality::Delta, now);
        }
        job.decision = Decision::Recording(recording);
    }

    /// Disabling a signal discards unsent data. A project refusal remains final.
    pub fn update_job(
        &mut self,
        key: &JobKey,
        options: &lk_agents_abi::telemetry::report::RecordingOptions,
        hosted: bool,
        now: u64,
    ) {
        let Some(job) = self.jobs.get_mut(key) else { return };
        let Decision::Recording(recording) = &mut job.decision else { return };
        recording.traces = options.traces;
        recording.logs = options.recording_enabled();
        recording.process_logs = options.logs && !hosted;
        recording.metrics = options.recording_enabled();
        if !recording.traces {
            for (_, bytes) in job.spans.drain(..) {
                self.cloud_usage.release(bytes);
            }
        }
        if !recording.process_logs {
            for (_, bytes) in job.logs.drain(..) {
                self.cloud_usage.release(bytes);
            }
        }
        if !recording.metrics {
            job.metrics = Aggregator::new(super::config::Temporality::Delta, now);
        }
    }

    /// Stops a job's Cloud export after the project refused it.
    pub fn disable_job(&mut self, key: &JobKey) {
        if let Some(job) = self.jobs.get_mut(key) {
            job.decision = Decision::Disabled;
            Self::clear(job, &mut self.cloud_usage);
        }
    }

    /// Whether the job's project refused recording.
    pub fn job_disabled(&self, key: &JobKey) -> bool {
        self.jobs.get(key).is_some_and(|job| matches!(job.decision, Decision::Disabled))
    }

    /// Removes a job and what it still had queued.
    pub fn remove_job(&mut self, key: &JobKey) {
        if let Some(mut job) = self.jobs.remove(key) {
            Self::clear(&mut job, &mut self.cloud_usage);
        }
    }

    fn clear(job: &mut Job, usage: &mut Usage) {
        job.held.drain(..).for_each(|(_, bytes)| usage.release(bytes));
        job.spans.drain(..).for_each(|(_, bytes)| usage.release(bytes));
        job.logs.drain(..).for_each(|(_, bytes)| usage.release(bytes));
        job.metrics = Aggregator::new(super::config::Temporality::Delta, 0);
    }

    /// Replaces the application destination for subsequent records; the old one is exported once
    /// more by the next take.
    pub fn configure_app(&mut self, mut config: Option<AppConfig>, now: u64) {
        // Process metadata cannot supply conversation fields for either destination.
        if let Some(app) = &mut config {
            app.metadata.retain(|(key, _)| !common::ConversationAttributes::is_key(key.as_ref()));
        }
        let next = config.map(|config| AppDestination {
            metrics: Aggregator::new(config.temporality, now),
            config: Arc::new(config),
            spans: VecDeque::new(),
            logs: VecDeque::new(),
            usage: Usage::default(),
        });
        if let Some(old) = std::mem::replace(&mut self.app, next) {
            self.retired.push(old);
        }
    }

    /// Queues a record on each destination that admits it; a full queue drops it. True when a
    /// queue reached a full batch.
    pub fn record(&mut self, record: Record, bytes: usize) -> bool {
        if self.closed {
            return false;
        }
        let job = match &record {
            Record::Span(s) => s.job.as_ref(),
            Record::Log(l) | Record::ProcessLog(l) => l.job.as_ref(),
            Record::Measurement(m) => m.job.as_ref(),
        };
        let cloud = self.cloud_action(job, &record);
        let identity = job.and_then(|k| self.jobs.get(k)).map(|j| j.identity.clone());
        let mut batch_ready = self.record_app(&record, identity, bytes);
        let (Some(action), Some(key)) = (cloud, job) else { return batch_ready };
        let Some(job) = self.jobs.get_mut(key) else { return batch_ready };
        match (action, record) {
            (Action::Export, Record::Span(span)) => {
                if self.cloud_usage.admit(&self.limits, bytes) {
                    job.spans.push_back((span, bytes));
                    batch_ready |= job.spans.len() >= BATCH_RECORDS;
                }
            }
            (Action::Export, Record::Log(log))
            | (Action::Export | Action::Hold, Record::ProcessLog(log)) => {
                if self.cloud_usage.admit(&self.limits, bytes) {
                    job.logs.push_back((log, bytes));
                    batch_ready |= action == Action::Export && job.logs.len() >= BATCH_RECORDS;
                }
            }
            (Action::Export | Action::Hold, Record::Measurement(m)) => {
                job.metrics.record(&m);
            }
            (Action::Hold, Record::Span(span)) if self.cloud_usage.admit(&self.limits, bytes) => {
                job.held.push((span, bytes));
            }
            _ => {}
        }
        batch_ready
    }

    /// True when the application's span queue reached a full batch.
    fn record_app(
        &mut self,
        record: &Record,
        identity: Option<Arc<SessionIdentity>>,
        bytes: usize,
    ) -> bool {
        let Some(app) = &mut self.app else { return false };
        match record {
            Record::Span(span) if app.config.traces.is_some() => {
                if app.usage.admit(&self.limits, bytes) {
                    app.spans.push_back((AppSpan { span: span.clone(), job: identity }, bytes));
                }
                app.spans.len() >= BATCH_RECORDS
            }
            Record::ProcessLog(log) if app.config.logs.is_some() => {
                if app.usage.admit(&self.limits, bytes) {
                    let mut log = log.clone();
                    if let Some(job) = identity {
                        super::encode::stamp(
                            &mut log.attributes,
                            &super::encode::job_stamp(&self.process, &job),
                        );
                    }
                    app.logs.push_back((log, bytes));
                }
                app.logs.len() >= BATCH_RECORDS
            }
            Record::Measurement(m) if app.config.metrics.is_some() => {
                app.metrics.record(m);
                false
            }
            _ => false,
        }
    }

    /// The Cloud admission of a record: `None` when Cloud never sees it. An undecided job's
    /// spans are held, up to [`HELD_SPANS`]; nothing of it is exported.
    fn cloud_action(&self, key: Option<&JobKey>, record: &Record) -> Option<Action> {
        self.cloud.as_ref()?;
        let job = self.jobs.get(key?)?;
        let (registered, enabled) = match (&job.decision, record) {
            (Decision::Undecided, _) => (false, false),
            (Decision::Recording(r), Record::Span(_)) => (true, r.traces),
            (Decision::Recording(r), Record::ProcessLog(_)) => (true, r.process_logs),
            (Decision::Recording(r), Record::Log(_)) => (true, r.logs),
            (Decision::Recording(r), Record::Measurement(_)) => (true, r.metrics),
            (Decision::Disabled, _) => return Some(Action::Disabled),
        };
        let held = match record {
            Record::Span(_) => job.held.len(),
            Record::ProcessLog(_) => job.logs.len(),
            _ => 0,
        };
        Some(if registered {
            if enabled { Action::Export } else { Action::Drop }
        } else if matches!(record, Record::Log(_)) {
            // Report logs are never held: report records are produced after the decision.
            Action::Drop
        } else if held < HELD_SPANS {
            Action::Hold
        } else {
            Action::Capacity
        })
    }

    /// Batches to export now: full batches, or everything with `take.all`; metrics with
    /// `take.metrics`.
    pub fn take(&mut self, take: Take<'_>, now: u64) -> Vec<Batch> {
        let mut batches = Vec::new();
        let due = |n: usize| take.all && n > 0 || n >= BATCH_RECORDS;
        if self.cloud.is_some() {
            let metadata = self.app.as_ref().map(|app| app.config.metadata.clone());
            for (key, job) in &mut self.jobs {
                if take.job.is_some_and(|k| k != key) {
                    continue;
                }
                let Decision::Recording(recording) = &job.decision else { continue };
                let batch = |payload| Batch::Cloud {
                    job: key.clone(),
                    identity: job.identity.clone(),
                    recording: recording.clone(),
                    metadata: metadata.clone().unwrap_or_default(),
                    payload,
                };
                while due(job.spans.len()) {
                    batches.push(batch(Cloud::Spans(drain(&mut job.spans, &mut self.cloud_usage))));
                }
                while due(job.logs.len()) {
                    batches.push(batch(Cloud::Logs(drain(&mut job.logs, &mut self.cloud_usage))));
                }
                if take.metrics && !job.metrics.is_empty() {
                    let stamp = super::encode::cloud_stamp(&self.process, &job.identity, recording);
                    batches.push(batch(Cloud::Metrics(job.metrics.collect(now, &stamp))));
                }
            }
        }
        if take.job.is_some() {
            return batches;
        }
        let retired = std::mem::take(&mut self.retired);
        if let Some(app) = &mut self.app {
            app.take(take.all, take.metrics, now, &mut batches);
        }
        for mut app in retired {
            app.take(true, true, now, &mut batches);
        }
        batches
    }
}

impl AppDestination {
    fn take(&mut self, all: bool, metrics: bool, now: u64, batches: &mut Vec<Batch>) {
        while all && !self.spans.is_empty() || self.spans.len() >= BATCH_RECORDS {
            let spans = drain(&mut self.spans, &mut self.usage);
            batches.push(Batch::App { config: self.config.clone(), payload: App::Spans(spans) });
        }
        while all && !self.logs.is_empty() || self.logs.len() >= BATCH_RECORDS {
            let logs = drain(&mut self.logs, &mut self.usage);
            batches.push(Batch::App { config: self.config.clone(), payload: App::Logs(logs) });
        }
        if metrics && !self.metrics.is_empty() {
            let metrics = self.metrics.collect(now, &Vec::new());
            batches
                .push(Batch::App { config: self.config.clone(), payload: App::Metrics(metrics) });
        }
    }
}

/// Up to one batch from the front of `queue`, releasing its retained bytes.
fn drain<T>(queue: &mut VecDeque<(T, usize)>, usage: &mut Usage) -> Vec<T> {
    let n = queue.len().min(BATCH_RECORDS);
    queue
        .drain(..n)
        .map(|(record, bytes)| {
            usage.release(bytes);
            record
        })
        .collect()
}
