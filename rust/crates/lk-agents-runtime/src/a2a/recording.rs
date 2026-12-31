//! Each A2A session, one handler call, owns one Cloud export and uploads one report.
use parking_lot::Mutex;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use crate::telemetry::{Cx, JobKey, SessionReport, SpanContext};
use lk_agents_abi::a2a::turn::{HandlerOutput, SessionRecording, TurnContext};
use lk_agents_abi::telemetry::policy::{SHUTDOWN_TIMEOUT_SECONDS, UPLOAD_TIMEOUT_SECONDS};
use lk_agents_abi::telemetry::report::{RecordingOptions, TextRun};
use lk_agents_abi::{ChatItem, ChatMessage, Clock, Role, Spawner, unix_secs};
use lk_agents_net::export::otlp::{CloudEndpoint, CloudRecording, Exporter, SessionIdentity};
use lk_agents_net::export::session_report::{self, ReportOutputs};
use lk_agents_net::strings::shortuuid;
use lk_agents_net::task::TaskSet;

pub(super) struct Target {
    pub cloud: CloudEndpoint,
    pub version: String,
    /// The endpoint's, fixed for each of its sessions.
    pub options: RecordingOptions,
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

pub(super) struct Recording {
    target: Arc<Target>,
    exporter: Arc<Exporter>,
    /// The exporter's key for the session, which is also its run ID.
    key: JobKey,
    options: RecordingOptions,
    prior_ids: HashSet<String>,
    endpoint: String,
    thread: String,
    channel: String,
    parent: Option<SpanContext>,
    started_at: f64,
    runs: Mutex<Runs>,
}

/// What the session's runs reported so far.
#[derive(Default)]
struct Runs {
    items: Vec<ChatItem>,
    usage: lk_agents_core::usage::Ledger,
}

impl Recording {
    pub(super) fn open(
        target: Arc<Target>,
        endpoint: String,
        cx: &Cx,
        ctx: &TurnContext,
    ) -> Option<Arc<Self>> {
        let options = RecordingOptions { audio: false, ..target.options };
        if !options.recording_enabled() {
            return None;
        }
        let exporter = lk_agents_net::export::exporter()?;
        if !exporter.configure_cloud(target.cloud.clone()) {
            log::warn!(target: lk_agents_abi::LOG_TARGET, "A2A recording skipped because the process uses another Cloud endpoint");
            return None;
        }
        let key = JobKey(shortuuid("run_"));
        let channel = cx.channel().unwrap_or_default().to_owned();
        exporter.open_job(
            key.clone(),
            SessionIdentity {
                run_id: Some(key.0.clone()),
                agent_name: Some(endpoint.clone()),
                thread_id: Some(ctx.thread_id.clone()),
                channel: Some(channel.clone()),
                ..Default::default()
            },
        );
        exporter.register_job(
            &key,
            CloudRecording {
                traces: options.traces,
                logs: true,
                process_logs: options.logs,
                metrics: true,
                redaction: options.redaction,
                simulation: None,
            },
        );
        Some(Arc::new(Self {
            started_at: unix_secs(target.clock.wall()),
            target,
            exporter,
            key,
            options,
            prior_ids: ctx.history.iter().map(|row| row.payload.id().to_owned()).collect(),
            endpoint,
            thread: ctx.thread_id.clone(),
            channel,
            parent: cx.span(),
            runs: Mutex::default(),
        }))
    }

    pub(super) fn key(&self) -> &JobKey {
        &self.key
    }

    /// Uploads the session: its message, then what its runs reported, or the handler's own reply
    /// when none did.
    pub(super) fn finish(self: &Arc<Self>, ctx: &TurnContext, output: &HandlerOutput) {
        let Runs { mut items, usage } = std::mem::take(&mut *self.runs.lock());
        if items.is_empty()
            && let Some(text) = lk_agents_core::a2a::outcome::direct_reply(
                output.output.as_ref(),
                output.error.is_some(),
                output.status.is_some(),
                output.interrupted,
            )
        {
            let now = self.target.clock.wall();
            items.push(ChatMessage::text(shortuuid("item_"), Role::Assistant, text, now).into());
        }
        if !items.iter().any(|item| item.id() == ctx.message.id()) {
            items.insert(0, ctx.message.clone());
        }
        // Runs can share an input, and a handler can pass a saved message back as one.
        let mut seen = HashSet::new();
        items.retain(|item| {
            !self.prior_ids.contains(item.id()) && seen.insert(item.id().to_owned())
        });
        let timestamp = unix_secs(self.target.clock.wall());
        let options = self.options;
        let report = SessionReport {
            agent_name: self.endpoint.clone(),
            started_at: Some(self.started_at),
            timestamp,
            duration: Some((timestamp - self.started_at).max(0.0)),
            sdk_version: self.target.version.clone(),
            options: serde_json::json!({"recording_options": options}),
            chat_history: if options.transcript { items } else { Vec::new() },
            usage: usage.snapshot(),
            text_run: Some(TextRun {
                thread_id: self.thread.clone(),
                run_id: self.key.0.clone(),
                channel: self.channel.clone(),
            }),
            ..Default::default()
        };
        let recording = self.clone();
        self.target.tasks.spawn(&*self.target.spawner, "A2A session report", async move {
            let outputs = ReportOutputs {
                exporter: Some(&recording.exporter),
                cloud: Some(&recording.target.cloud),
                clock: &*recording.target.clock,
            };
            let limit = Duration::from_secs(UPLOAD_TIMEOUT_SECONDS);
            if let Err(error) =
                session_report::export(outputs, &recording.key, &report, &options, false, limit)
                    .await
            {
                log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "A2A session report failed");
            }
        });
    }
}

impl SessionRecording for Recording {
    fn context(&self, run: Cx) -> Cx {
        let parent = run.span().or(self.parent);
        // The session's own thread and channel win: a run's store can be bound to another thread.
        let turn = run.clone().with_thread(Some(&self.thread));
        turn.with_channel(Some(&self.channel))
            .in_request(&run)
            .continuing(parent)
            .with_job(Some(self.key.clone()))
    }

    fn add(&self, result: &lk_agents_abi::agent::run::RunResult) {
        let mut runs = self.runs.lock();
        runs.items.extend_from_slice(&result.new_messages);
        runs.usage.add(&result.usage);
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
