//! Each A2A text run owns a Cloud export. A direct reply uses the handler's turn instead.
use parking_lot::Mutex;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use crate::telemetry::{Cx, JobKey, SessionReport, SpanContext};
use lk_agents_abi::a2a::turn::RunRecording;
use lk_agents_abi::a2a::turn::{HandlerOutput, TurnContext};
use lk_agents_abi::telemetry::policy::{SHUTDOWN_TIMEOUT_SECONDS, UPLOAD_TIMEOUT_SECONDS};
use lk_agents_abi::telemetry::report::{RecordingOptions, RecordingRequest};
use lk_agents_abi::telemetry::spans::common::ConversationAttributes;
use lk_agents_abi::{ChatItem, ChatMessage, Clock, Role, Spawner, unix_secs};
use lk_agents_net::export::otlp::{CloudEndpoint, CloudRecording, Exporter, SessionIdentity};
use lk_agents_net::export::session_report::{self, ReportOutputs};
use lk_agents_net::strings::shortuuid;
use lk_agents_net::task::TaskSet;

pub(super) struct Target {
    pub cloud: CloudEndpoint,
    pub version: String,
    pub defaults: Option<RecordingRequest>,
    pub tasks: Arc<TaskSet>,
    pub clock: Arc<dyn Clock>,
    pub spawner: Arc<dyn Spawner>,
}

impl Target {
    pub(super) async fn drain(&self) {
        // A report can enqueue its exporter close as it finishes.
        let budget = Duration::from_secs(UPLOAD_TIMEOUT_SECONDS)
            + Duration::from_secs_f64(SHUTDOWN_TIMEOUT_SECONDS);
        let deadline = self.clock.now().saturating_add(budget);
        if !self.tasks.wait_empty(&*self.clock, Some(deadline)).await {
            log::warn!(target: lk_agents_abi::LOG_TARGET, "A2A recording shutdown timed out");
        }
    }
}

pub(crate) struct HandlerRecording {
    target: Arc<Target>,
    prior_ids: Arc<HashSet<String>>,
    endpoint: String,
    parent: Option<SpanContext>,
    first: Mutex<Option<Arc<Recording>>>,
    exporter: Arc<Exporter>,
    thread: String,
    channel: Option<String>,
}

impl HandlerRecording {
    pub(super) fn new(
        target: Arc<Target>,
        endpoint: String,
        parent: Option<SpanContext>,
        ctx: &TurnContext,
    ) -> Option<Self> {
        let exporter = lk_agents_net::export::exporter()?;
        if !exporter.configure_cloud(target.cloud.clone()) {
            log::warn!(target: lk_agents_abi::LOG_TARGET, "A2A recording skipped because the process uses another Cloud endpoint");
            return None;
        }
        let mut handler = Self {
            target,
            endpoint,
            parent,
            exporter,
            first: Mutex::new(None),
            prior_ids: Arc::new(
                ctx.history.iter().map(|row| row.payload.id().to_owned()).collect(),
            ),
            thread: ctx.thread_id.clone(),
            channel: ctx.channel.clone(),
        };
        *handler.first.get_mut() = Some(handler.open());
        Some(handler)
    }

    // The exporter holds early handler logs until the first run chooses its settings.
    pub(super) fn handler_context(&self, cx: Cx) -> Cx {
        cx.with_job(self.first.lock().as_ref().map(|r| r.key.clone()))
    }

    pub(super) fn start(&self, request: Option<RecordingRequest>) -> Option<Arc<dyn RunRecording>> {
        let recording = self.first.lock().take().unwrap_or_else(|| self.open());
        recording.register(request);
        Some(recording)
    }

    pub(super) fn finish_handler(&self, ctx: &TurnContext, output: &HandlerOutput) {
        // A disabled session must never be recaptured through the handler's aggregate result.
        let Some(recording) = self.first.lock().take() else { return };
        recording.register(None);
        let mut items = output.new_items.clone();
        if !items.iter().any(|item| item.id() == ctx.message.id()) {
            items.insert(0, ctx.message.clone());
        }
        if output.new_items.is_empty()
            && let Some(text) = lk_agents_core::a2a::outcome::direct_reply(
                output.output.as_ref(),
                output.error.is_some(),
                output.status.is_some(),
                output.interrupted,
            )
        {
            items.push(
                ChatMessage::text(
                    shortuuid("item_"),
                    Role::Assistant,
                    text,
                    self.target.clock.wall(),
                )
                .into(),
            );
        }
        recording.finish(items, lk_agents_core::usage::combined(&output.usage));
    }

    fn open(&self) -> Arc<Recording> {
        let target = &self.target;
        let key = JobKey(shortuuid("AJ_"));
        self.exporter.open_job(
            key.clone(),
            SessionIdentity {
                job_id: Some(key.0.clone()),
                agent_name: Some(self.endpoint.clone()),
                thread: Some(self.thread.clone()),
                ..Default::default()
            },
        );
        Arc::new(Recording {
            target: target.clone(),
            prior_ids: self.prior_ids.clone(),
            exporter: self.exporter.clone(),
            key,
            conversation: ConversationAttributes::new(Some(&self.thread), self.channel.as_deref()),
            options: Mutex::new(None),
            pending: Default::default(),
            started_at: unix_secs(target.clock.wall()),
            endpoint: self.endpoint.clone(),
            parent: self.parent,
        })
    }
}

#[derive(Default)]
struct Pending {
    items: Vec<ChatItem>,
    usage: lk_agents_core::usage::Ledger,
}

struct Recording {
    pending: Mutex<Option<Pending>>,
    target: Arc<Target>,
    prior_ids: Arc<HashSet<String>>,
    exporter: Arc<Exporter>,
    key: JobKey,
    conversation: ConversationAttributes,
    options: Mutex<Option<RecordingOptions>>,
    started_at: f64,
    endpoint: String,
    parent: Option<SpanContext>,
}

impl RunRecording for Recording {
    fn update(&self, request: RecordingRequest) {
        let mut state = self.options.lock();
        let Some(options) = state.as_mut() else { return };
        let request = RecordingRequest { audio: None, redaction: None, ..request };
        *options = lk_agents_core::telemetry::report::update_recording(*options, request);
        self.exporter.update_job(&self.key, options, false);
    }

    fn context(&self, root: Cx) -> Cx {
        let parent = root.span().or(self.parent);
        root.continuing(parent)
            .with_job(Some(self.key.clone()))
            .with_thread(self.conversation.lk_thread_id.as_deref())
            .with_channel(self.conversation.channel.as_deref())
    }

    fn progress(&self, result: &lk_agents_abi::agent::run::RunResult) {
        let mut pending = self.pending.lock();
        let pending = pending.get_or_insert_default();
        pending.items.extend_from_slice(&result.new_messages);
        pending.usage.add(&result.usage);
    }

    fn finish_run(self: Arc<Self>, result: &lk_agents_abi::agent::run::RunResult) {
        let pending = self.pending.lock().take();
        if let Some(mut pending) = pending {
            pending.items.extend_from_slice(&result.new_messages);
            pending.usage.add(&result.usage);
            self.finish(pending.items, pending.usage.snapshot());
        } else {
            self.finish(result.new_messages.clone(), result.usage.clone());
        }
    }
}

impl Recording {
    fn register(&self, request: Option<RecordingRequest>) {
        let mut options =
            lk_agents_core::telemetry::report::recording_options(self.target.defaults, request);
        options.audio = false;
        self.exporter.register_job(
            &self.key,
            CloudRecording {
                traces: options.traces,
                logs: options.recording_enabled(),
                process_logs: options.logs,
                metrics: options.recording_enabled(),
                redaction: options.redaction,
                simulation: None,
            },
        );
        *self.options.lock() = Some(options);
    }

    fn finish(self: Arc<Self>, mut items: Vec<ChatItem>, usage: lk_agents_abi::usage::Usage) {
        let Some(options) = self.options.lock().take().filter(|o| o.recording_enabled()) else {
            return;
        };
        // A handler can pass a saved message back as input. It then appears in new_messages.
        items.retain(|item| !self.prior_ids.contains(item.id()));
        let timestamp = unix_secs(self.target.clock.wall());
        let report = SessionReport {
            job_id: self.key.0.clone(),
            agent_name: self.endpoint.clone(),
            started_at: Some(self.started_at),
            timestamp,
            duration: Some((timestamp - self.started_at).max(0.0)),
            sdk_version: self.target.version.clone(),
            options: serde_json::json!({"recording_options": options}),
            chat_history: if options.transcript { items } else { Vec::new() },
            usage,
            ..Default::default()
        };
        let target = self.target.clone();
        target.tasks.spawn(&*target.spawner, "A2A session report", async move {
            let outputs = ReportOutputs {
                conversation: ConversationAttributes::new(
                    self.conversation.lk_thread_id.as_deref(),
                    self.conversation.channel.as_deref(),
                ),
                exporter: Some(&self.exporter),
                cloud: Some(&self.target.cloud),
                clock: &*self.target.clock,
            };
            let limit = Duration::from_secs(UPLOAD_TIMEOUT_SECONDS);
            if let Err(error) =
                session_report::export(outputs, &self.key, &report, &options, false, limit).await
            {
                log::warn!(target: lk_agents_abi::LOG_TARGET, "A2A session report failed: {error}");
            }
            drop(self);
        });
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let exporter = self.exporter.clone();
        let key = self.key.clone();
        self.target.tasks.spawn(&*self.target.spawner, "close A2A recording", async move {
            exporter.close_job(&key, Duration::from_secs_f64(SHUTDOWN_TIMEOUT_SECONDS)).await;
        });
    }
}
