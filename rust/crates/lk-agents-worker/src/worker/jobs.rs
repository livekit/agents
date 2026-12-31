use livekit_protocol as pb;
use lk_agents_abi::ATTRIBUTE_AGENT_NAME;
use std::collections::BTreeMap;
use std::time::Duration;

use super::decision::Decision;
use lk_agents_abi::Ts;

use super::{Completion, Outbox, Worker, WorkerNotification};
use crate::config::{ASSIGNMENT_TIMEOUT, UPDATE_LOAD_INTERVAL, UPDATE_STATUS_INTERVAL};
use crate::load::{LoadInputs, WorkerStatus};
use crate::{AcceptArguments, HostError, JobDecision, JobId, JobRequest, RunningJobInfo};
use livekit_protocol::{
    AvailabilityRequest, Job, JobAssignment, JobStatus, RegisterWorkerResponse, ServerMessage,
    WorkerMessage,
};
use lk_agents_abi::errors::{ApiError, ErrorKind};
use lk_agents_abi::worker::job::{ResolvedThread, session_channel};
use lk_agents_abi::worker::types::{DrainOutcome, RegisteredInfo};
use lk_agents_net::job_token::JobToken;
use lk_agents_net::strings::{is_valid_id, shortuuid};
use lk_agents_net::token::token_mode;
use tokio::sync::oneshot;

/// How long a job token request waits for the server's answer.
pub const JOB_TOKEN_TIMEOUT: Duration = Duration::from_secs(5);

/// The lowest `ServerInfo.agent_protocol` that answers `CreateJobTokenRequest`. An older server
/// closes the connection of a worker that sends one.
pub const JOB_TOKEN_AGENT_PROTOCOL: i32 = 2;

/// One offered job's place while it is decided, assigned and launched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Slot(pub u32);

/// `Assignment` is the only per-job timer, bounded by the reserved slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum WorkerTimer {
    /// `UPDATE_LOAD_INTERVAL`, 0.5 s. Lives for the whole worker, connected or not.
    LoadSample,
    /// `UPDATE_STATUS_INTERVAL`, 2.5 s. Per-connection: armed at register, cancelled on disconnect.
    StatusUpdate,
    DrainDeadline,
    /// `ASSIGNMENT_TIMEOUT`, 7.5 s, one per accepted-but-unassigned job.
    Assignment(Slot),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ConnState {
    Disconnected,
    /// Registration is pending; periodic status messages are suppressed.
    Connecting,
    Registered,
}

#[derive(Debug)]
pub(super) enum PendingState {
    /// Waiting for a fresh load sample before checking capacity.
    AwaitingLoad,
    AwaitingUser(Decision),
    /// Accepted; waiting for `JobAssignment` under the 7.5 s timer.
    AwaitingAssignment {
        args: AcceptArguments,
        accepted_at: Ts,
    },
    Launching(PendingLaunch),
    /// Failure was sent. Keep the slot until the host confirms cleanup.
    Cancelling,
}

#[derive(Debug)]
pub(super) struct Pending {
    pub(super) slot: Slot,
    pub(super) generation: u64,
    /// The job from the **`AvailabilityRequest`**. See [`Worker::on_assignment`].
    pub(super) job: Job,
    pub(super) resuming: bool,
    pub(super) state: PendingState,
    /// When the request arrived. Acceptance time belongs to the accepted state.
    pub(super) received: Ts,
}

/// Status may precede the launch receipt; only a launch in flight can retain it.
pub(super) struct PendingLaunch {
    info: Box<RunningJobInfo>,
    early_status: Option<JobStatus>,
    /// The thread the job resolved before its launch receipt.
    early_thread: Option<ResolvedThread>,
    result: lk_agents_abi::BoxFuture<'static, Result<JobId, HostError>>,
}

impl std::fmt::Debug for PendingLaunch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingLaunch")
            .field("job_id", &self.info.job.id)
            .field("early_status", &self.early_status)
            .finish_non_exhaustive()
    }
}

impl PendingLaunch {
    // Completion is final even when child status races the launch receipt.
    fn finished(&self) -> bool {
        matches!(self.early_status, Some(JobStatus::JsSuccess | JobStatus::JsFailed))
    }

    fn record_status(&mut self, status: JobStatus) {
        if !self.finished() {
            self.early_status = Some(status);
        }
    }

    fn new(host: std::sync::Arc<dyn super::WorkerHost>, info: RunningJobInfo) -> Self {
        let retained = Box::new(info.clone());
        let result = Box::pin(async move {
            let job_id = info.job.id.clone();
            match super::host_outcome("job launch", async { host.launch_job(info).await }).await {
                Ok(result) => result,
                Err(error) => {
                    // The host may have created the child before losing its launch receipt.
                    // Settle that child before reporting the assignment as failed.
                    let cleanup = super::host_outcome("job launch cleanup", async {
                        host.terminate_job(job_id.clone()).await
                    })
                    .await
                    .and_then(std::convert::identity);
                    if let Err(cleanup) = cleanup {
                        log::error!(target: lk_agents_abi::LOG_TARGET, job_id = job_id.as_str(); "failed to clean up a lost job launch: {cleanup}");
                    }
                    Err(error)
                }
            }
        });
        Self { info: retained, early_status: None, early_thread: None, result }
    }
}

/// Each in-flight operation is polled from the state that owns it. Its future stays pinned
/// there while the worker races other inputs, and removing the state drops the operation.
pub(super) async fn next(pending: &mut [Pending]) -> Completion {
    std::future::poll_fn(|cx| {
        for pending in pending.iter_mut() {
            let ready = match &mut pending.state {
                PendingState::AwaitingUser(decision) => {
                    decision.poll(cx).map(|decision| Completion::Decision {
                        generation: pending.generation,
                        slot: pending.slot,
                        decision,
                    })
                }
                PendingState::Launching(launch) => {
                    launch.result.as_mut().poll(cx).map(|result| Completion::Launched {
                        generation: pending.generation,
                        slot: pending.slot,
                        result,
                    })
                }
                PendingState::Cancelling
                | PendingState::AwaitingLoad
                | PendingState::AwaitingAssignment { .. } => std::task::Poll::Pending,
            };
            if ready.is_ready() {
                return ready;
            }
        }
        std::task::Poll::Pending
    })
    .await
}

// Provisional worker-wide admission/history bound; calibrated by the shared budget manifest.
pub(super) const DEFAULT_ASSIGNMENT_CAPACITY: usize = 4096;

/// Linear backoff with an immediate first retry, capped at ten seconds.
pub fn retry_delay(retry_count: u32) -> Duration {
    Duration::from_secs((u64::from(retry_count) * 2).min(10))
}

impl Worker {
    pub(super) fn load_inputs(&self) -> LoadInputs {
        LoadInputs {
            worker_load: self.worker_load,
            active_jobs: self.active.len(),
            starting_jobs: self.starting_jobs.len(),
            job_load: crate::config::DEFAULT_JOB_LOAD,
            unavailable: !self.load_available || !self.load_health.fresh(self.clock.now()),
            reserved_slots: self.reserved_slots(),
            load_threshold: self.cfg.load_threshold.get(self.cfg.devmode),
            num_idle_processes: self.cfg.num_idle_processes.get(self.cfg.devmode),
            draining: self.draining,
        }
    }

    /// Requests waiting for a load sample do not reserve capacity.
    pub(super) fn reserved_slots(&self) -> usize {
        self.pending.iter().filter(|p| !matches!(p.state, PendingState::AwaitingLoad)).count()
    }

    /// Idempotent; `None` or zero disables the deadline.
    pub(super) fn drain(&mut self, timeout: Option<Duration>, outbox: &mut Outbox) {
        if self.draining {
            return;
        }
        self.draining = true;
        log::info!(target: lk_agents_abi::LOG_TARGET, worker_id = self.worker_id.as_str(), timeout:? = timeout, agent_name = self.cfg.agent_name.as_str(); "draining worker");
        // The draining status goes out immediately, before the wait.
        self.queue(update_worker_draining(self.active.len() as u32), outbox);
        if let Some(d) = timeout.filter(|d| !d.is_zero()) {
            self.timers
                .set_deadline(WorkerTimer::DrainDeadline, self.clock.now().saturating_add(d));
        }
        self.settle();
    }

    /// What is due now.
    pub(super) fn tick(&mut self, outbox: &mut Outbox) {
        let now = self.clock.now();
        while let Some(t) = self.timers.pop_due(now) {
            match t {
                WorkerTimer::LoadSample => {
                    self.timers.set_deadline(
                        WorkerTimer::LoadSample,
                        now.saturating_add(UPDATE_LOAD_INTERVAL),
                    );
                    self.sample_load();
                }
                WorkerTimer::StatusUpdate => {
                    self.timers.set_deadline(
                        WorkerTimer::StatusUpdate,
                        now.saturating_add(UPDATE_STATUS_INTERVAL),
                    );
                    self.send_worker_status(outbox);
                }
                WorkerTimer::DrainDeadline => {
                    self.drain_reported = true;
                    self.drained(DrainOutcome::TimedOut);
                }
                WorkerTimer::Assignment(slot) => self.on_assignment_timeout(slot),
            }
        }
        self.refresh_capacity();
        // A stalled sampler must not leave offers parked indefinitely, including at startup.
        let expired: Vec<(Slot, String)> = self
            .pending
            .iter()
            .filter(|p| {
                matches!(p.state, PendingState::AwaitingLoad)
                    && now.saturating_duration_since(p.received) >= crate::load::STALE_AFTER
            })
            .map(|p| (p.slot, p.job.id.clone()))
            .collect();
        for (slot, job_id) in expired {
            self.drop_pending(slot);
            // The sampler has not answered this offer within its freshness budget.
            self.queue(availability_reject(&job_id), outbox);
        }
        self.check_rollover();
    }

    /// After each event: a drain that has nothing left finishes, a full history rolls over.
    pub(super) fn settle(&mut self) {
        if self.draining
            && !self.drain_reported
            && self.pending.is_empty()
            && self.active.is_empty()
        {
            self.drain_reported = true;
            self.timers.clear_deadline(WorkerTimer::DrainDeadline);
            self.drained(if self.outstanding_reaps.iter().any(|receipt| !receipt.get()) {
                DrainOutcome::TimedOut
            } else {
                DrainOutcome::Finished
            });
        }
        self.check_rollover();
    }

    fn drained(&mut self, outcome: DrainOutcome) {
        self.shared().drain_outcome = Some(outcome);
        self.notify(WorkerNotification::Drained(outcome));
    }

    /// A new connection: registration goes out first.
    pub(super) fn on_connecting(&mut self, outbox: &mut Outbox) {
        self.generation += 1;
        self.dispositions.clear();
        self.rolling_over = false;
        self.conn = ConnState::Connecting;
        let msg = register(
            &self.cfg.agent_name,
            &self.cfg.deployment,
            &self.cfg.version,
            &self.cfg.endpoints,
            &self.cfg.instance_id,
        );
        // Sent directly, not queued: `register` must bypass the connecting-state drop.
        self.send(msg, None, outbox);
    }

    pub(super) fn on_registered(&mut self, resp: RegisterWorkerResponse, outbox: &mut Outbox) {
        if self.conn != ConnState::Connecting {
            return;
        }
        self.worker_id = resp.worker_id.clone();
        self.conn = ConnState::Registered;
        self.registered_once = true;
        let (region, protocol, cloud) = resp.server_info.map_or((String::new(), 0, false), |s| {
            let cloud = s.edition == pb::server_info::Edition::Cloud as i32;
            (s.region, s.protocol, cloud)
        });
        log::info!(target: lk_agents_abi::LOG_TARGET, worker_id = resp.worker_id.as_str(), deployment = self.cfg.deployment.as_str(), url = self.cfg.ws_url.as_str(), transport = self.transport.kind().as_str(), region = region.as_str(), protocol = protocol, agent_name = self.cfg.agent_name.as_str(); "registered worker");
        // Publish the snapshot before the notification. Then a waiter that wakes on another
        // thread already sees `registered == true`.
        self.publish();
        self.notify(WorkerNotification::Registered(RegisteredInfo {
            worker_id: resp.worker_id,
            region,
            protocol,
            deployment: self.cfg.deployment.clone(),
            agent_name: self.cfg.agent_name.clone(),
            cloud,
        }));
        self.timers.set_deadline(
            WorkerTimer::StatusUpdate,
            self.clock.now().saturating_add(UPDATE_STATUS_INTERVAL),
        );
        // Report running jobs after registration so the server can migrate their ownership.
        if !self.active.is_empty() {
            self.queue(migrate_jobs(&self.active), outbox);
        }
        self.update_idle_target();
        self.send_worker_status(outbox);
    }

    pub(super) fn on_server(&mut self, msg: ServerMessage, outbox: &mut Outbox) {
        use livekit_protocol::server_message::Message as M;
        if self.conn != ConnState::Registered {
            return;
        }
        match msg.message {
            Some(M::Availability(req)) => self.on_availability(req, outbox),
            Some(M::Assignment(a)) => self.on_assignment(a, outbox),
            Some(M::Termination(t)) => {
                // "safe to ignore" when we do not hold the job.
                if self.active.iter().any(|j| j.job.id == t.job_id) {
                    self.terminate_job(t.job_id, None);
                } else if let Some(pending) = self.pending.iter_mut().find(|p| {
                    p.job.id == t.job_id
                        && matches!(&p.state, PendingState::Launching(launch) if !launch.finished())
                }) {
                    // Drop the reservation before looking up the child. Drain still owns the slot.
                    pending.state = PendingState::Cancelling;
                    let slot = pending.slot;
                    self.queue(update_job(&t.job_id, JobStatus::JsFailed), outbox);
                    self.terminate_job(t.job_id, Some(slot));
                } else if let Some(terminated) = self.migrating.get_mut(&t.job_id) {
                    // A kept job of a reload that has not launched yet.
                    *terminated = true;
                }
            }
            Some(M::Register(_)) => {}
            // The server is draining; reconnecting is the transport's job, so nothing to decide.
            Some(M::GoAway(_)) => {}
            Some(M::Pong(_)) | None => {}
            Some(M::CreateJobToken(response)) => self.on_job_token(response),
        }
    }

    /// The connection is gone. Per-connection timers stop; assignment timers keep running.
    pub(super) fn on_disconnected(&mut self) {
        if std::mem::replace(&mut self.conn, ConnState::Disconnected) == ConnState::Registered {
            self.notify(WorkerNotification::Disconnected);
        }
        // Their answers could come only on the lost connection.
        self.job_token_requests.clear();
        self.timers.clear_deadline(WorkerTimer::StatusUpdate);
        // Decisions and assignments belong to the lost connection. Launches already handed to
        // the host must finish launching or cancelling.
        let stale: Vec<_> = self
            .pending
            .iter()
            .filter(|p| !matches!(p.state, PendingState::Launching(_) | PendingState::Cancelling))
            .map(|p| p.slot)
            .collect();
        for slot in stale {
            self.drop_pending(slot);
        }
    }

    /// Parked until a fresh load sample ([`Self::on_load`]), so a burst is not judged on stale
    /// load.
    fn on_availability(&mut self, req: AvailabilityRequest, outbox: &mut Outbox) {
        let Some(job) = req.job else { return };
        if self.pending.iter().any(|pending| pending.job.id == job.id)
            || self.active.iter().any(|active| active.job.id == job.id)
            || self.dispositions.contains_key(&job.id)
        {
            return;
        }
        if self.rolling_over || self.assignment_usage() >= self.assignment_capacity {
            self.queue(availability_reject(&job.id), outbox);
            return;
        }
        let slot = Slot(self.next_slot);
        self.next_slot = self.next_slot.wrapping_add(1);
        let now = self.clock.now();
        self.pending.push(Pending {
            slot,
            generation: self.generation,
            job,
            resuming: req.resuming,
            state: PendingState::AwaitingLoad,
            received: now,
        });
        if self.cfg.load_threshold.get(self.cfg.devmode).is_infinite() {
            self.resume_availability(slot, outbox);
        } else {
            self.awaiting_load.push_back(slot);
            self.sample_load();
        }
    }

    fn update_idle_target(&mut self) {
        if let Some(target) = self.load_inputs().target_idle_processes() {
            self.shared().target_idle_processes = Some(target);
        }
    }

    pub(super) fn finish_load(&mut self, outbox: &mut Outbox) {
        self.refresh_capacity();
        self.update_idle_target();
        let parked: Vec<Slot> = self.awaiting_load.drain(..).collect();
        for slot in parked {
            self.resume_availability(slot, outbox);
        }
    }

    fn resume_availability(&mut self, slot: Slot, outbox: &mut Outbox) {
        // This request is still `AwaitingLoad`, so it does not count itself.
        self.refresh_capacity();
        let available = self.load_inputs().is_available();
        let Some(p) = self.pending.iter_mut().find(|p| p.slot == slot) else { return };
        if !available {
            let job_id = p.job.id.clone();
            self.drop_pending(slot);
            // Rejected on load: `terminate` stays false.
            self.queue(availability_reject(&job_id), outbox);
            return;
        }
        let request = JobRequest { job: p.job.clone(), resuming: p.resuming };
        log::info!(target: lk_agents_abi::LOG_TARGET, job_id = request.job.id.as_str(), dispatch_id = request.job.dispatch_id.as_str(), (lk_agents_abi::telemetry::semconv::protocol::LK_PII_ROOM_NAME) = request.room_name(), resuming = request.resuming, agent_name = self.cfg.agent_name.as_str(); "received job request");
        p.state = PendingState::AwaitingUser(Decision::spawn(
            self.host.clone(),
            &*self.spawner,
            &self.decision_tasks,
            request,
        ));
    }

    pub(super) fn on_decision(
        &mut self,
        generation: u64,
        slot: Slot,
        decision: JobDecision,
        outbox: &mut Outbox,
    ) {
        if generation != self.generation {
            return;
        }
        let Some(p) = self.pending.iter().find(|p| p.slot == slot) else { return };
        if !matches!(p.state, PendingState::AwaitingUser(_)) {
            return;
        }
        let job_id = p.job.id.clone();
        match decision {
            JobDecision::Accept(args) => {
                let arguments = accept_arguments(&self.cfg.agent_name, args.clone());
                let now = self.clock.now();
                if let Some(p) = self.pending.iter_mut().find(|p| p.slot == slot) {
                    p.state = PendingState::AwaitingAssignment { args, accepted_at: now };
                }
                self.send(super::availability_message(&job_id, arguments), Some(job_id), outbox);
            }
            JobDecision::Reject => {
                self.drop_pending(slot);
                self.queue(availability_reject(&job_id), outbox);
            }
        }
    }

    /// The transport finished writing an acceptance; its assignment is waited for from now.
    pub(super) fn on_availability_sent(&mut self, job_id: JobId) {
        if let Some(p) = self.pending.iter().find(|p| {
            p.job.id == job_id && matches!(p.state, PendingState::AwaitingAssignment { .. })
        }) {
            self.timers.set_deadline(
                WorkerTimer::Assignment(p.slot),
                self.clock.now().saturating_add(ASSIGNMENT_TIMEOUT),
            );
        }
    }

    /// An unset or empty assignment URL falls back to the worker URL.
    fn on_assignment(&mut self, a: JobAssignment, outbox: &mut Outbox) {
        let job_id = a.job.as_ref().map_or(String::new(), |j| j.id.clone());
        if let Some(status) = self.dispositions.get(&job_id).copied() {
            self.queue(update_job(&job_id, status), outbox);
            return;
        }
        let found = self.pending.iter().position(|p| {
            p.job.id == job_id && matches!(p.state, PendingState::AwaitingAssignment { .. })
        });
        let Some(idx) = found else {
            if self
                .pending
                .iter()
                .any(|p| p.job.id == job_id && matches!(p.state, PendingState::Launching(_)))
                || self.active.iter().any(|active| active.job.id == job_id)
            {
                return;
            }
            if let Some(pending) = self.pending.iter().find(|p| p.job.id == job_id) {
                if matches!(pending.state, PendingState::Cancelling) {
                    self.queue(update_job(&job_id, JobStatus::JsFailed), outbox);
                    return;
                }
                self.drop_pending(pending.slot);
            }
            if self.assignment_usage() < self.assignment_capacity {
                self.dispositions.insert(job_id.clone(), JobStatus::JsFailed);
            }
            self.queue(update_job(&job_id, JobStatus::JsFailed), outbox);
            log::warn!(target: lk_agents_abi::LOG_TARGET, job_id = job_id.as_str(), agent_name = self.cfg.agent_name.as_str(); "received assignment for an unknown job");
            return;
        };
        let slot = self.pending[idx].slot;
        self.timers.clear_deadline(WorkerTimer::Assignment(slot));
        let PendingState::AwaitingAssignment { args, accepted_at } = &self.pending[idx].state
        else {
            unreachable!("checked above")
        };
        let args = args.clone();
        let accepted_at = *accepted_at;
        let url = match a.url {
            Some(u) if !u.is_empty() => u,
            _ => self.cfg.ws_url.clone(),
        };
        let unix = |ts: Ts| self.wall.wall(ts);
        let p = &self.pending[idx];
        let info = RunningJobInfo {
            accept_arguments: args,
            job: p.job.clone(),
            url,
            token: a.token,
            worker_id: self.worker_id.clone(),
            fake_job: false,
            received_at: Some(unix(p.received)),
            accepted_at: Some(unix(accepted_at)),
            assigned_at: Some(unix(self.clock.now())),
            launched_at: 0.0,
        };
        self.pending[idx].state =
            PendingState::Launching(PendingLaunch::new(self.host.clone(), info));
    }

    /// Drops the pending job and warns; nothing is sent to the server.
    fn on_assignment_timeout(&mut self, slot: Slot) {
        let Some(p) = self.pending.iter().find(|p| p.slot == slot) else { return };
        let job_id = p.job.id.clone();
        self.drop_pending(slot);
        log::warn!(target: lk_agents_abi::LOG_TARGET, job_id = job_id.as_str(), agent_name = self.cfg.agent_name.as_str(); "job assignment timed out");
    }

    pub(super) fn on_launched(
        &mut self,
        generation: u64,
        slot: Slot,
        result: Result<JobId, HostError>,
        outbox: &mut Outbox,
    ) {
        let Some(idx) =
            self.pending.iter().position(|p| p.slot == slot && p.generation == generation)
        else {
            return;
        };
        let p = self.pending.remove(idx);
        self.timers.clear_deadline(WorkerTimer::Assignment(slot));
        match result {
            Ok(_) => {
                self.dispositions.insert(p.job.id.clone(), JobStatus::JsRunning);
                if let PendingState::Launching(launch) = p.state {
                    let info = launch.info;
                    let job_id = info.job.id.clone();
                    if info.worker_id != self.worker_id && self.conn == ConnState::Registered {
                        self.queue(migrate_jobs([&*info]), outbox);
                    }
                    self.starting_jobs.insert(job_id.clone(), self.clock.now());
                    self.active.push(*info);
                    if let Some(thread) = launch.early_thread {
                        self.on_resolved_thread(job_id.clone(), thread, outbox);
                    }
                    if let Some(status) = launch.early_status {
                        self.on_job_status(job_id, status, outbox);
                    }
                }
            }
            Err(e) => {
                self.dispositions.insert(p.job.id.clone(), JobStatus::JsFailed);
                self.queue(update_job(&p.job.id, JobStatus::JsFailed), outbox);
                log::error!(target: lk_agents_abi::LOG_TARGET, job_id = p.job.id.as_str(), agent_name = self.cfg.agent_name.as_str(), (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = e; "failed to launch job");
            }
        }
    }

    /// A launched job changed state; completed jobs leave active bookkeeping.
    pub(super) fn on_job_status(&mut self, job_id: JobId, status: JobStatus, outbox: &mut Outbox) {
        if let Some(pending) = self
            .pending
            .iter_mut()
            .find(|p| p.job.id == job_id && matches!(p.state, PendingState::Launching(_)))
        {
            if let PendingState::Launching(launch) = &mut pending.state {
                launch.record_status(status);
            }
            return;
        }
        if !self.active.iter().any(|j| j.job.id == job_id) {
            log::warn!(target: lk_agents_abi::LOG_TARGET, job_id = job_id.as_str(), agent_name = self.cfg.agent_name.as_str(); "job status for a job this worker does not have");
            return;
        }
        self.queue(update_job(&job_id, status), outbox);
        if matches!(status, JobStatus::JsSuccess | JobStatus::JsFailed) {
            self.dispositions.insert(job_id.clone(), status);
            self.active.retain(|j| j.job.id != job_id);
            self.starting_jobs.remove(&job_id);
        }
    }

    /// A job resolved its thread: the server hears it on an update of its own, which repeats the
    /// job's running status because every update sets the status. An ended job has no server job
    /// left to record it on, and an ID the server would refuse is not sent.
    pub(super) fn on_resolved_thread(
        &mut self,
        job_id: JobId,
        thread: ResolvedThread,
        outbox: &mut Outbox,
    ) {
        if !is_valid_id("AT_", &thread.thread_id) {
            log::debug!(target: lk_agents_abi::LOG_TARGET, job_id = job_id.as_str(); "the job's thread is not a thread ID, the server does not hear it");
            return;
        }
        if let Some(pending) = self.pending.iter_mut().find(|p| p.job.id == job_id)
            && let PendingState::Launching(launch) = &mut pending.state
        {
            launch.early_thread = Some(thread);
            return;
        }
        if self.active.iter().any(|j| j.job.id == job_id) {
            self.queue(update_resolved_thread(&job_id, &thread), outbox);
        }
    }

    fn terminate_job(&mut self, id: JobId, launch: Option<Slot>) {
        let host = self.host.clone();
        self.operations.push(Box::pin(async move {
            let result = super::host_outcome("job termination", async {
                if let Some(slot) = launch {
                    let outcome = host.cancel_launch(id.clone()).await?;
                    return Ok(Completion::LaunchCancelled(slot, outcome));
                }
                host.terminate_job(id.clone()).await?;
                Ok(Completion::Done)
            }).await.and_then(std::convert::identity);
            result.unwrap_or_else(|error| {
                log::error!(target: lk_agents_abi::LOG_TARGET, job_id = id.as_str(), (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "failed to terminate job");
                // A failed callback cannot confirm cleanup. Leave drain subject to its deadline.
                Completion::Done
            })
        }));
    }

    pub(super) fn send_worker_status(&mut self, outbox: &mut Outbox) {
        let job_cnt = self.active.len() as u32;
        if self.draining {
            self.queue(update_worker_draining(job_cnt), outbox);
            return;
        }
        self.refresh_capacity();
        let inputs = self.load_inputs();
        let status = inputs.worker_status();
        // Only a change is news: a worker starts available.
        if let Some(previous) = self.previous_status.replace(status)
            && previous != status
        {
            let full = status == WorkerStatus::Full;
            let message = if full {
                "worker is at full capacity, marking as unavailable"
            } else {
                "worker is below capacity, marking as available"
            };
            log::info!(target: lk_agents_abi::LOG_TARGET, load = inputs.effective_load(), threshold = inputs.load_threshold, agent_name = self.cfg.agent_name.as_str(); "{message}");
        }
        self.queue(update_worker(status, self.worker_load, job_cnt), outbox);
    }

    pub(super) fn drop_pending(&mut self, slot: Slot) {
        if let Some(pending) = self.pending.iter().find(|pending| pending.slot == slot) {
            self.dispositions.entry(pending.job.id.clone()).or_insert(JobStatus::JsFailed);
        }
        self.pending.retain(|p| p.slot != slot);
        self.awaiting_load.retain(|s| *s != slot);
        self.timers.clear_deadline(WorkerTimer::Assignment(slot));
    }

    fn assignment_usage(&self) -> usize {
        self.dispositions.len()
            + self.pending.len()
            + self
                .active
                .iter()
                .filter(|active| !self.dispositions.contains_key(&active.job.id))
                .count()
    }

    /// A full assignment history is cleared by reconnecting once nothing is pending.
    fn check_rollover(&mut self) {
        if !self.draining
            && !self.rolling_over
            && self.conn == ConnState::Registered
            && self.pending.is_empty()
            && !self.dispositions.is_empty()
            && self.assignment_usage() >= self.assignment_capacity
        {
            self.rolling_over = true;
            self.rollover_requested = true;
        }
    }

    /// Periodic status and pings are suppressed until registration completes.
    pub(super) fn queue(&mut self, msg: WorkerMessage, outbox: &mut Outbox) {
        use livekit_protocol::worker_message::Message as M;
        if self.conn == ConnState::Connecting
            && matches!(msg.message, Some(M::UpdateWorker(_)) | Some(M::Ping(_)))
        {
            return;
        }
        self.send(msg, None, outbox);
    }

    fn send(&mut self, msg: WorkerMessage, accepted: Option<JobId>, outbox: &mut Outbox) {
        if let Err(error) = outbox.push(msg, accepted) {
            self.send_failure = Some(error);
        }
    }
}

/// The agent's participant may publish, subscribe, send data and update its metadata. `agent:
/// true` marks it as an agent (deprecated in the proto, still read by the server).
fn permissions_proto() -> pb::ParticipantPermission {
    #[allow(deprecated, reason = "the server still reads the deprecated `agent`")]
    pb::ParticipantPermission {
        can_subscribe: true,
        can_publish: true,
        can_publish_data: true,
        can_update_metadata: true,
        agent: true,
        ..Default::default()
    }
}
fn wrap(m: pb::worker_message::Message) -> WorkerMessage {
    WorkerMessage { message: Some(m) }
}

/// One WebTransport session, one stream per exchange. Declared only with routes, since it is what
/// requests the data plane.
const ENDPOINT_PROTOCOL: u32 = 1;

/// A worker takes one job per room.
pub(super) fn register(
    agent_name: &str,
    deployment: &str,
    version: &str,
    endpoints: &[pb::agent_http::AgentEndpoint],
    instance_id: &str,
) -> WorkerMessage {
    wrap(pb::worker_message::Message::Register(pb::RegisterWorkerRequest {
        r#type: pb::JobType::JtRoom as i32,
        agent_name: agent_name.to_string(),
        version: version.to_string(),
        deployment: deployment.to_string(),
        allowed_permissions: Some(permissions_proto()),
        endpoints: endpoints.to_vec(),
        endpoint_protocol: if endpoints.is_empty() { 0 } else { ENDPOINT_PROTOCOL },
        instance_id: instance_id.to_string(),
        ..Default::default()
    }))
}

/// A rejected job stays the server's to offer another worker (`terminate` false).
pub(super) fn availability_reject(job_id: &str) -> WorkerMessage {
    wrap(pb::worker_message::Message::Availability(pb::AvailabilityResponse {
        job_id: job_id.to_string(),
        available: false,
        ..Default::default()
    }))
}

/// `lk.agent.name` is written first and user attributes merged over it, so the user's wins.
pub(super) fn accept_arguments(agent_name: &str, mut args: AcceptArguments) -> AcceptArguments {
    let mut attributes = BTreeMap::from([(ATTRIBUTE_AGENT_NAME.to_string(), agent_name.into())]);
    attributes.append(&mut args.attributes);
    args.attributes = attributes;
    args
}

/// Full, with zero load and the active job count.
pub(super) fn update_worker_draining(job_count: u32) -> WorkerMessage {
    wrap(pb::worker_message::Message::UpdateWorker(pb::UpdateWorkerStatus {
        status: Some(pb::WorkerStatus::WsFull as i32),
        load: 0.0,
        job_count,
        draining: true,
        ..Default::default()
    }))
}

/// `load` is the raw load, not the effective one, which already counts reserved slots.
pub(super) fn update_worker(
    status: crate::WorkerStatus,
    load: f32,
    job_count: u32,
) -> WorkerMessage {
    let s = match status {
        crate::WorkerStatus::Available => pb::WorkerStatus::WsAvailable,
        crate::WorkerStatus::Full => pb::WorkerStatus::WsFull,
    };
    wrap(pb::worker_message::Message::UpdateWorker(pb::UpdateWorkerStatus {
        status: Some(s as i32),
        load,
        job_count,
        ..Default::default()
    }))
}

pub(super) fn update_job(job_id: &str, status: JobStatus) -> WorkerMessage {
    wrap(pb::worker_message::Message::UpdateJob(pb::UpdateJobStatus {
        job_id: job_id.to_string(),
        status: status as i32,
        error: String::new(),
        ..Default::default()
    }))
}

/// A running job's update that tells the server the thread the job resolved.
fn update_resolved_thread(job_id: &str, thread: &ResolvedThread) -> WorkerMessage {
    wrap(pb::worker_message::Message::UpdateJob(pb::UpdateJobStatus {
        job_id: job_id.to_string(),
        status: JobStatus::JsRunning as i32,
        thread_id: thread.thread_id.clone(),
        thread_session_channel: session_channel(thread.channel.as_deref()) as i32,
        ..Default::default()
    }))
}

impl Worker {
    /// Token mode needs a server that issues job tokens: an older one is a configuration error,
    /// which no retry fixes. Key mode needs no job tokens.
    pub(super) fn check_token_mode_server(
        &self,
        response: &RegisterWorkerResponse,
    ) -> Result<(), super::RuntimeError> {
        let config = &self.runtime_cfg;
        let token = config.token.lock().clone();
        let token_mode = token_mode(&config.api_key, &config.api_secret, &token);
        let agent_protocol = response.server_info.as_ref().map_or(0, |info| info.agent_protocol);
        if token_mode && agent_protocol < JOB_TOKEN_AGENT_PROTOCOL {
            return Err(super::RuntimeError::Configuration(format!(
                "the LiveKit server does not support token mode (LIVEKIT_TOKEN): it reports agent \
                 protocol {agent_protocol}, token mode needs {JOB_TOKEN_AGENT_PROTOCOL}. Upgrade \
                 the server, or set LIVEKIT_API_KEY and LIVEKIT_API_SECRET in place of \
                 LIVEKIT_TOKEN"
            )));
        }
        Ok(())
    }

    /// Sends a job token request, or fails it at once when the worker is not registered.
    pub(super) fn request_job_token(
        &mut self,
        job_id: JobId,
        claims: String,
        reply: oneshot::Sender<Result<JobToken, ApiError>>,
        outbox: &mut Outbox,
    ) {
        if self.conn != ConnState::Registered {
            let error = "cannot request a job token: the worker is not connected to the LiveKit \
                         server";
            // The asker may have stopped waiting.
            let _ = reply.send(Err(ApiError::new(ErrorKind::Connection, error)));
            return;
        }
        // Forget the requests whose askers stopped waiting.
        self.job_token_requests.retain(|_, (_, reply)| !reply.is_closed());
        let request_id = shortuuid("JT_");
        self.job_token_requests.insert(request_id.clone(), (job_id.clone(), reply));
        let request = pb::CreateJobTokenRequest { request_id, job_id, claims };
        self.queue(wrap(pb::worker_message::Message::CreateJobToken(request)), outbox);
    }

    /// A kept job was launched: it becomes active, and the server learns it runs here (now, or
    /// at the next registration).
    pub(super) fn adopt_job(&mut self, info: RunningJobInfo, outbox: &mut Outbox) {
        if self.active.iter().any(|active| active.job.id == info.job.id) {
            return;
        }
        if self.conn == ConnState::Registered {
            self.queue(migrate_jobs([&info]), outbox);
        }
        self.dispositions.insert(info.job.id.clone(), JobStatus::JsRunning);
        let terminated = self.migrating.remove(&info.job.id) == Some(true);
        let id = info.job.id.clone();
        self.active.push(info);
        if terminated {
            self.terminate_job(id, None);
        }
    }

    /// The server's answer to a job token request.
    fn on_job_token(&mut self, response: pb::CreateJobTokenResponse) {
        let Some((job_id, reply)) = self.job_token_requests.remove(&response.request_id) else {
            return;
        };
        // A kept job that the server terminated while it waited for this token must not launch.
        let terminated = self.migrating.get(&job_id) == Some(&true);
        if terminated || !response.error.is_empty() {
            // The job is not adopted, so forget it here.
            self.migrating.remove(&job_id);
        }
        let result = if terminated {
            Err(ApiError::new(ErrorKind::Auth, "the LiveKit server terminated the job"))
        } else if response.error.is_empty() {
            Ok(JobToken { token: response.token, expires_at: response.expires_at })
        } else {
            let error = format!("the LiveKit server refused the job token: {}", response.error);
            Err(ApiError::new(ErrorKind::Auth, error))
        };
        // The asker may have stopped waiting.
        let _ = reply.send(result);
    }
}

/// Sent once after registration: the jobs this worker already holds, as they were assigned and
/// with the identity each was accepted under, so the server tracks them again.
pub(super) fn migrate_jobs<'a>(
    running: impl IntoIterator<Item = &'a crate::RunningJobInfo>,
) -> WorkerMessage {
    let jobs: Vec<pb::Job> = running
        .into_iter()
        .map(|info| {
            let mut job = info.job.clone();
            job.state.get_or_insert_with(Default::default).participant_identity =
                info.accept_arguments.identity.clone();
            job
        })
        .collect();
    let job_ids = jobs.iter().map(|job| job.id.clone()).collect();
    wrap(pb::worker_message::Message::MigrateJob(pb::MigrateJobRequest { job_ids, jobs }))
}

#[cfg(test)]
#[path = "jobs_tests.rs"]
mod tests;
