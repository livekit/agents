use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use futures_util::FutureExt;
use lk_agents_abi::{OwnedTask, SpawnerExt, Ts};
use lk_agents_net::owned::Background;
use lk_agents_net::signal;

use crate::LaunchCleanup;
use crate::ipc::telemetry;
use lk_agents_abi::errors::HostError;
use lk_agents_abi::worker::job::RunningJobInfo;

use super::process_pool::Executor;

// Every change happens under one lock; a host step runs as a task the pool owns and only reports
// back into it.

pub const MAX_ACQUIRE_ATTEMPTS: u32 = 3;
pub const MAX_LAUNCH_ATTEMPTS: u32 = 3;
/// How often the pool tops the warm processes up, and how long it waits before retrying a failed
/// spawn, join or exit observation.
pub const REFILL_INTERVAL: Duration = Duration::from_millis(100);
const CONCURRENT_INITIALIZATIONS: usize = 4;
const PENDING_JOBS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ProcessId(pub u64);

/// A process's step in the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProcessEvent {
    Created,
    Started,
    Ready,
    Closed,
    JobLaunched,
    CleanupIncomplete,
    JoinFailed,
    ExitFailed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ReservationId(u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolAdmissionError {
    NotStarted,
    Draining,
    Closed,
    Full,
    DuplicateJob,
}

impl std::fmt::Display for PoolAdmissionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NotStarted => "process pool has not started",
            Self::Draining => "process pool is draining",
            Self::Closed => "process pool is closed",
            Self::Full => "process pool pending job limit reached",
            Self::DuplicateJob => "job is already admitted to the process pool",
        })
    }
}

/// The processes still owned when the close deadline passed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolCleanupObservation {
    pub processes: Vec<ProcessId>,
}

/// The pool's steps on its executors: the host's in production, a fake in tests.
#[async_trait::async_trait]
pub trait Executors: Send + Sync + 'static {
    type Process: Send + Sync + 'static;
    async fn create(&self) -> Result<Executor<Self::Process>, HostError>;
    async fn start(&self, proc: &Executor<Self::Process>) -> Result<(), HostError>;
    async fn initialize(&self, proc: &Executor<Self::Process>) -> Result<(), HostError>;
    /// Hands `job` to `proc`, continuing the span `cx`.
    async fn launch(
        &self,
        proc: &Executor<Self::Process>,
        job: &RunningJobInfo,
        cx: &telemetry::Cx,
    ) -> Result<(), HostError>;
    async fn close(&self, proc: &Executor<Self::Process>) -> Result<(), HostError>;
    /// A step that failed on `proc`, as the host's diagnostic `message`.
    fn failed(&self, proc: &Executor<Self::Process>, message: &'static str, error: HostError);
    fn cleanup_incomplete(&self, observation: PoolCleanupObservation) {
        log::error!(target: lk_agents_abi::LOG_TARGET, observation:? = observation; "process pool cleanup incomplete");
    }
    async fn wait_exit(&self, proc: &Executor<Self::Process>) -> Result<(), HostError>;
    /// Returns once the process is reaped, or was never launched.
    async fn join(&self, proc: &Executor<Self::Process>) -> Result<(), HostError>;
    fn emit(&self, event: ProcessEvent, proc: &Executor<Self::Process>);
}

#[derive(Clone, Copy, Debug)]
pub struct PoolOptions {
    pub num_idle_processes: usize,
    pub initialize_timeout: Duration,
    pub close_timeout: Duration,
    /// Where the pool records the worker's jobs and warm processes.
    pub instruments: &'static telemetry::process::Instruments,
}

/// Why a job found no process to run on.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LaunchError {
    #[error("{0}")]
    Admission(PoolAdmissionError),
    #[error("no process became available after {attempts} attempts")]
    AcquireExhausted { attempts: u32 },
    #[error("no process launched the job after {MAX_LAUNCH_ATTEMPTS} attempts")]
    LaunchExhausted,
    /// The last launch failure, once launching ran out of attempts.
    #[error(transparent)]
    Launch(HostError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolStartError {
    Closed,
    WarmupTimedOut { ready: usize, required: usize },
}

impl std::fmt::Display for PoolStartError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Closed => f.write_str("process pool closed before becoming ready"),
            Self::WarmupTimedOut { ready, required } => {
                write!(f, "process pool warmup timed out: {ready} of {required} processes ready")
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Creating,
    Initializing,
    Ready,
    Reserved,
    Running,
    Retiring,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ReservationState {
    Waiting,
    Reserved(ProcessId),
    Failed(LaunchError),
}

enum CloseState {
    Pending,
    Closed,
    Incomplete(signal::Producer<bool>),
}

struct Process<P> {
    executor: Option<Executor<P>>,
    phase: Phase,
    spawned: Ts,
    /// The reservation this process is created, initialized or reserved for.
    request: Option<ReservationId>,
    /// The assigned job and reservation. A process retired while reserved keeps both until reaped.
    job: Option<(String, ReservationId)>,
    /// Close may report incomplete cleanup while the pool still owns the join.
    close: CloseState,
    /// A join returned the reaping receipt.
    receipt: bool,
    /// A join is running or scheduled.
    joining: bool,
}

struct Reservation {
    job_id: String,
    state: ReservationState,
    acquire_attempts: u32,
    launch_attempts: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Readiness {
    Pending,
    Ready,
    Closed,
}

/// Everything the pool decides on and owns, changed under one lock.
struct State<P> {
    target_idle: usize,
    started: bool,
    draining: bool,
    closed: bool,
    next_process: u64,
    next_request: u64,
    processes: BTreeMap<ProcessId, Process<P>>,
    initializing: BTreeSet<ProcessId>,
    ready: VecDeque<ProcessId>,
    pending: VecDeque<ReservationId>,
    requests: BTreeMap<ReservationId, Reservation>,
    jobs: BTreeMap<String, ReservationId>,
    /// A spawn failed: no warm process is added before this.
    refill_paused_until: Option<Ts>,
    tasks: Vec<OwnedTask>,
    /// The close's join of `tasks`, started by the first close.
    cleanup: Option<OwnedTask>,
    /// Set by the first close: true once the closers may go, ended once the cleanup is over.
    close_ready: Option<signal::Cell<bool>>,
    /// Whether the warm processes came up once, or the pool closed.
    readiness: Readiness,
    /// The processes to report closed once the lock is released: a host call takes the host's
    /// own lock (Python's GIL), which a host thread reading the pool holds while it waits on
    /// this one.
    released: Vec<Executor<P>>,
}

impl<P> State<P> {
    /// The jobs running, the warm processes ready and the target, as the worker's gauges.
    fn record(&self, instruments: &telemetry::process::Instruments) {
        let jobs = self.processes.values().filter(|p| p.phase == Phase::Running).count();
        instruments.set::<telemetry::WorkerJobs>(jobs as f64);
        instruments.set::<telemetry::WorkerIdleProcesses>(self.ready.len() as f64);
        instruments.set::<telemetry::WorkerIdleProcessesTarget>(self.target_idle as f64);
    }

    fn reservation(&self, id: ReservationId) -> Option<ReservationState> {
        self.requests.get(&id).map(|request| request.state.clone())
    }

    fn executor(&self, id: ProcessId) -> Option<Executor<P>> {
        self.processes.get(&id).and_then(|process| process.executor.clone())
    }

    fn has_jobs(&self) -> bool {
        !self.pending.is_empty()
            || self.processes.values().any(|p| matches!(p.phase, Phase::Reserved | Phase::Running))
    }

    fn release_job(&mut self, job: &str, request: ReservationId) {
        if self.jobs.get(job) == Some(&request) {
            self.jobs.remove(job);
        }
    }

    /// The job's reservation, queued for a process, unless the pool refuses it.
    fn admit(&mut self, job_id: &str) -> Result<ReservationId, PoolAdmissionError> {
        let request = ReservationId(self.next_request);
        self.next_request += 1;
        if self.closed {
            return Err(PoolAdmissionError::Closed);
        }
        if self.draining {
            return Err(PoolAdmissionError::Draining);
        }
        if !self.started {
            return Err(PoolAdmissionError::NotStarted);
        }
        if self.jobs.contains_key(job_id) {
            return Err(PoolAdmissionError::DuplicateJob);
        }
        if self.requests.len() >= PENDING_JOBS {
            return Err(PoolAdmissionError::Full);
        }
        self.jobs.insert(job_id.to_owned(), request);
        let reservation = Reservation {
            job_id: job_id.to_owned(),
            state: ReservationState::Waiting,
            acquire_attempts: 0,
            launch_attempts: 0,
        };
        self.requests.insert(request, reservation);
        self.pending.push_back(request);
        Ok(request)
    }

    /// The reservation's process once it has one, or why it never will; `None` while it waits.
    fn acquired(
        &self,
        request: ReservationId,
    ) -> Option<Result<(ProcessId, Executor<P>), LaunchError>> {
        match self.reservation(request) {
            Some(ReservationState::Reserved(id)) => {
                self.executor(id).map(|executor| Ok((id, executor)))
            }
            Some(ReservationState::Failed(failure)) => Some(Err(failure)),
            None => Some(Err(LaunchError::Admission(PoolAdmissionError::Closed))),
            Some(ReservationState::Waiting) => None,
        }
    }

    /// The job runs on its reserved process, unless the reservation lost it meanwhile.
    fn job_started(&mut self, request: ReservationId, id: ProcessId) -> bool {
        if self.reservation(request) != Some(ReservationState::Reserved(id)) {
            return false;
        }
        self.requests.remove(&request);
        let entry = self.processes.get_mut(&id).expect("a reserved process stays in the table");
        entry.phase = Phase::Running;
        entry.request = None;
        true
    }
}

struct Inner<P> {
    host: Arc<dyn Executors<Process = P>>,
    opts: PoolOptions,
    cleanup_timeout: Duration,
    state: signal::Shared<State<P>>,
    closed: tokio_util::sync::CancellationToken,
    /// Where the pool's steps run, and the clock its waits are read on.
    rt: Background,
}

pub struct ProcPool<P = super::owner::JobSupervisor>(Arc<Inner<P>>);

impl<P> Clone for ProcPool<P> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

/// A launch's reservation, cancelled when the launch is dropped before it completed.
struct Waiting<P: Send + Sync + 'static> {
    pool: ProcPool<P>,
    request: ReservationId,
}

impl<P: Send + Sync + 'static> Drop for Waiting<P> {
    fn drop(&mut self) {
        self.pool.update(|pool, st| pool.cancel(st, self.request));
    }
}

impl<P: Send + Sync + 'static> ProcPool<P> {
    pub fn new(host: Arc<dyn Executors<Process = P>>, opts: PoolOptions, rt: Background) -> Self {
        // CPU discovery is runtime configuration; constructing a pool performs no filesystem I/O.
        Self(Arc::new(Inner {
            host,
            opts,
            cleanup_timeout: opts.close_timeout * 3,
            state: signal::Shared::new(State {
                target_idle: opts.num_idle_processes,
                started: false,
                draining: false,
                closed: false,
                next_process: 0,
                next_request: 0,
                processes: BTreeMap::new(),
                initializing: BTreeSet::new(),
                ready: VecDeque::new(),
                pending: VecDeque::new(),
                requests: BTreeMap::new(),
                jobs: BTreeMap::new(),
                refill_paused_until: None,
                tasks: Vec::new(),
                cleanup: None,
                close_ready: None,
                readiness: Readiness::Pending,
                released: Vec::new(),
            }),
            closed: tokio_util::sync::CancellationToken::new(),
            rt,
        }))
    }

    pub fn processes(&self) -> Vec<Executor<P>> {
        self.0.state.with(|st| st.processes.values().filter_map(|p| p.executor.clone()).collect())
    }

    pub fn jobs_waiting(&self) -> usize {
        self.0.state.with(|st| st.pending.len())
    }

    pub fn target_idle(&self) -> usize {
        self.0.state.with(|st| st.target_idle)
    }

    pub fn set_target_idle(&self, n: usize) {
        let idle = self.0.opts.num_idle_processes;
        self.update(|_, st| st.target_idle = n.min(idle));
    }

    /// Changes the state, then allocates, publishes readiness, tells the host what was released
    /// and wakes the waiters. No host call is made under the lock.
    fn update<R>(&self, f: impl FnOnce(&Self, &mut State<P>) -> R) -> R {
        let (result, released) = self.0.state.with(|st| {
            if st.refill_paused_until.is_some_and(|until| self.now() >= until) {
                st.refill_paused_until = None;
            }
            let result = f(self, st);
            self.allocate(st);
            st.record(self.0.opts.instruments);
            if st.closed {
                self.0.closed.cancel();
                st.readiness = Readiness::Closed;
            } else if st.ready.len() >= self.0.opts.num_idle_processes {
                st.readiness = Readiness::Ready;
            }
            (result, std::mem::take(&mut st.released))
        });
        for executor in released {
            self.0.host.emit(ProcessEvent::Closed, &executor);
        }
        self.0.state.modify(|_| ());
        result
    }

    fn now(&self) -> Ts {
        self.0.rt.clock.now()
    }

    async fn sleep(&self, duration: Duration) {
        let clock = &self.0.rt.clock;
        clock.wait_until(clock.now().saturating_add(duration)).await;
    }

    /// Runs `step` as a task the pool owns until its close joined it.
    fn own(&self, st: &mut State<P>, step: impl Future<Output = ()> + Send + 'static) {
        let (finished, active) = std::mem::take(&mut st.tasks)
            .into_iter()
            .partition::<Vec<_>, _>(|task| task.is_finished());
        st.tasks = active;
        st.tasks.push(self.0.rt.spawner.spawn(step));
        for task in finished {
            if let Some(Err(error)) = task.now_or_never() {
                log::error!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "process pool task failed");
            }
        }
    }

    pub async fn start(&self) -> Result<(), PoolStartError> {
        let (closed, first) = self.0.state.with(|st| (st.closed, !st.started));
        if closed {
            return Err(PoolStartError::Closed);
        }
        self.update(|_, st| st.started = true);
        if first {
            let pool = self.clone();
            self.update(|this, st| this.own(st, async move { pool.refill().await }));
        }
        let wait = self.0.opts.initialize_timeout + Duration::from_secs(2);
        let settled = self.0.state.wait_until(|st| match st.readiness {
            Readiness::Pending => None,
            readiness => Some(readiness),
        });
        match lk_agents_abi::timeout(&*self.0.rt.clock, wait, settled).await {
            Ok(Readiness::Ready) => Ok(()),
            Ok(_) => Err(PoolStartError::Closed),
            Err(_) => Err(PoolStartError::WarmupTimedOut {
                ready: self.0.state.with(|st| st.ready.len()),
                required: self.0.opts.num_idle_processes,
            }),
        }
    }

    /// Tops the warm processes up until the pool closed and released every process.
    async fn refill(&self) {
        loop {
            if self.0.state.with(|st| st.closed && st.processes.is_empty()) {
                break;
            }
            self.update(|_, _| {});
            self.sleep(REFILL_INTERVAL).await;
        }
    }

    /// Hands ready processes to waiting reservations in order, creates processes for those still
    /// waiting, then tops the warm ones up to the target.
    fn allocate(&self, st: &mut State<P>) {
        if !st.started || st.closed {
            return;
        }
        let requests = &st.requests;
        st.pending.retain(|id| {
            requests.get(id).is_some_and(|request| request.state == ReservationState::Waiting)
        });
        while let (Some(&request_id), Some(&process_id)) = (st.pending.front(), st.ready.front()) {
            if st
                .processes
                .values()
                .any(|p| p.request == Some(request_id) && p.phase == Phase::Retiring)
            {
                // The head reservation must finish cleanup before any replacement is assigned.
                // Spawning for later requests here would repeatedly replace their ready processes
                // while the head remains blocked, starving the runtime and growing the pool.
                return;
            }
            st.pending.pop_front();
            let Some(request) = st.requests.get_mut(&request_id) else { continue };
            st.ready.pop_front();
            request.state = ReservationState::Reserved(process_id);
            request.acquire_attempts = 0;
            let job = (request.job_id.clone(), request_id);
            for (other, process) in &mut st.processes {
                if *other == process_id {
                    process.phase = Phase::Reserved;
                    process.request = Some(request_id);
                    process.job = Some(job.clone());
                } else if process.request == Some(request_id) {
                    process.request = None;
                }
            }
        }
        for request_id in st.pending.iter().copied().collect::<Vec<_>>() {
            if st.processes.values().any(|p| p.request == Some(request_id)) {
                continue;
            }
            let initializing = st.processes.iter_mut().find(|(id, p)| {
                st.initializing.contains(*id) && p.request.is_none() && p.phase != Phase::Retiring
            });
            match initializing {
                Some((_, process)) => process.request = Some(request_id),
                None if st.initializing.len() < CONCURRENT_INITIALIZATIONS => {
                    self.create(st, Some(request_id));
                }
                None => break,
            }
            if let Some(request) = st.requests.get_mut(&request_id) {
                request.acquire_attempts += 1;
            }
        }
        if !st.draining && st.refill_paused_until.is_none() {
            let unassigned = st
                .processes
                .values()
                .filter(|p| {
                    p.request.is_none()
                        && matches!(p.phase, Phase::Creating | Phase::Initializing | Phase::Ready)
                })
                .count();
            for _ in unassigned..st.target_idle {
                if st.initializing.len() >= CONCURRENT_INITIALIZATIONS {
                    break;
                }
                self.create(st, None);
            }
        }
    }

    /// A new process, assigned to `request` when one waits on it.
    fn create(&self, st: &mut State<P>, request: Option<ReservationId>) {
        let id = ProcessId(st.next_process);
        st.next_process += 1;
        st.processes.insert(
            id,
            Process {
                executor: None,
                phase: Phase::Creating,
                spawned: self.now(),
                request,
                job: None,
                close: CloseState::Pending,
                receipt: false,
                joining: false,
            },
        );
        st.initializing.insert(id);
        let pool = self.clone();
        self.own(st, async move { pool.spawn_process(id).await });
    }

    async fn spawn_process(&self, id: ProcessId) {
        let process = match self.0.host.create().await {
            Ok(process) => process,
            Err(error) => {
                log::error!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "error creating process");
                self.update(|pool, st| {
                    pool.spawn_failed(st, id);
                    // Never created: nothing to close or join.
                    st.initializing.remove(&id);
                    st.processes.remove(&id);
                });
                return;
            }
        };
        let initializing = self.update(|pool, st| {
            let Some(entry) = st.processes.get_mut(&id) else { return false };
            entry.executor = Some(process.clone());
            match entry.phase {
                Phase::Creating => {
                    entry.phase = Phase::Initializing;
                    true
                }
                Phase::Retiring => {
                    pool.close_process(st, id);
                    false
                }
                _ => false,
            }
        });
        if !initializing {
            return;
        }
        let closed = self.0.closed.clone();
        self.0.host.emit(ProcessEvent::Created, &process);
        let steps = async {
            self.0.host.start(&process).await?;
            self.0.host.emit(ProcessEvent::Started, &process);
            self.0.host.initialize(&process).await?;
            Ok::<_, HostError>(())
        };
        let initialized = tokio::select! {
            biased;
            () = closed.cancelled() => false,
            result = steps => match result {
                Ok(()) => true,
                Err(error) => {
                    self.0.host.failed(&process, "error initializing process", error);
                    false
                }
            },
        };
        if !initialized {
            self.update(|pool, st| pool.spawn_failed(st, id));
            return;
        }
        self.0.host.emit(ProcessEvent::Ready, &process);
        self.update(|pool, st| {
            let Some(entry) = st.processes.get_mut(&id) else { return };
            if entry.phase != Phase::Initializing {
                return;
            }
            entry.phase = Phase::Ready;
            entry.request = None;
            entry.joining = true;
            let ready = pool.now().saturating_duration_since(entry.spawned).as_secs_f64();
            pool.0.opts.instruments.observe::<telemetry::WorkerProcessReadyDuration>(ready);
            st.initializing.remove(&id);
            st.ready.push_back(id);
            pool.join(st, id, Duration::ZERO);
            pool.watch_exit(st, id, Duration::ZERO);
        });
    }

    fn spawn_failed(&self, st: &mut State<P>, id: ProcessId) {
        st.refill_paused_until = Some(self.now().saturating_add(REFILL_INTERVAL));
        self.retire(st, id);
    }

    /// Takes the process out of service and closes it; its reservation waits for another one
    /// unless its attempts are spent.
    fn retire(&self, st: &mut State<P>, id: ProcessId) {
        let Some(process) = st.processes.get_mut(&id) else { return };
        if process.phase == Phase::Retiring {
            return;
        }
        let reserved = process.phase == Phase::Reserved;
        process.phase = Phase::Retiring;
        let request_id = process.request;
        st.ready.retain(|ready| *ready != id);
        let waiting = request_id.and_then(|request_id| {
            let request = st.requests.get_mut(&request_id)?;
            let live = request.state == ReservationState::Waiting
                || request.state == ReservationState::Reserved(id);
            live.then_some((request_id, request))
        });
        if let Some((request_id, request)) = waiting {
            if reserved {
                request.launch_attempts += 1;
            }
            let failure = if request.launch_attempts >= MAX_LAUNCH_ATTEMPTS {
                Some(LaunchError::LaunchExhausted)
            } else if request.acquire_attempts >= MAX_ACQUIRE_ATTEMPTS {
                Some(LaunchError::AcquireExhausted { attempts: request.acquire_attempts })
            } else {
                None
            };
            match failure {
                Some(failure) => {
                    request.state = ReservationState::Failed(failure);
                    let job_id = request.job_id.clone();
                    st.release_job(&job_id, request_id);
                }
                None => {
                    request.state = ReservationState::Waiting;
                    if !st.pending.contains(&request_id) {
                        st.pending.push_back(request_id);
                    }
                }
            }
        } else if !reserved
            && let Some((job_id, request_id)) =
                st.processes.get_mut(&id).and_then(|process| process.job.take())
        {
            st.release_job(&job_id, request_id);
        }
        self.close_process(st, id);
    }

    /// The host's close of a created process; then its reaping receipt releases it.
    fn close_process(&self, st: &mut State<P>, id: ProcessId) {
        let Some(executor) = st.executor(id) else { return };
        let pool = self.clone();
        self.own(st, async move {
            let result = if let Err(error) = pool.0.host.close(&executor).await {
                pool.0.host.emit(ProcessEvent::CleanupIncomplete, &executor);
                pool.0.host.failed(&executor, "error closing process", error);
                CloseState::Incomplete(signal::signal(false).0)
            } else {
                CloseState::Closed
            };
            pool.update(|pool, st| {
                let Some(process) = st.processes.get_mut(&id) else { return };
                process.close = result;
                if process.receipt {
                    pool.release(st, id);
                } else if !process.joining {
                    process.joining = true;
                    pool.join(st, id, Duration::ZERO);
                }
            });
        });
    }

    /// Waits for the process's reaping receipt, `after` a delay; a failed join is retried.
    fn join(&self, st: &mut State<P>, id: ProcessId, after: Duration) {
        let Some(executor) = st.executor(id) else { return };
        let pool = self.clone();
        self.own(st, async move {
            pool.sleep(after).await;
            match pool.0.host.join(&executor).await {
                Ok(()) => pool.update(|pool, st| pool.joined(st, id)),
                Err(error) => pool.join_failed(&executor, id, error),
            }
        });
    }

    /// The process's reaping receipt takes it out of service; a closed one is released.
    fn joined(&self, st: &mut State<P>, id: ProcessId) {
        let Some(process) = st.processes.get_mut(&id) else { return };
        process.joining = false;
        process.receipt = true;
        self.retire(st, id);
        if st
            .processes
            .get(&id)
            .is_some_and(|process| !matches!(process.close, CloseState::Pending))
        {
            self.release(st, id);
        }
    }

    /// A failed join is reported, then retried while the process is still known.
    fn join_failed(&self, executor: &Executor<P>, id: ProcessId, error: HostError) {
        self.0.host.emit(ProcessEvent::JoinFailed, executor);
        self.0.host.failed(executor, "error joining process", error);
        self.update(|pool, st| {
            if st.processes.contains_key(&id) {
                pool.retire(st, id);
                pool.join(st, id, REFILL_INTERVAL);
            }
        });
    }

    /// The process's OS exit, `after` a delay, takes it out of service; a failed observation is
    /// retried.
    fn watch_exit(&self, st: &mut State<P>, id: ProcessId, after: Duration) {
        let Some(executor) = st.executor(id) else { return };
        let pool = self.clone();
        self.own(st, async move {
            pool.sleep(after).await;
            match pool.0.host.wait_exit(&executor).await {
                Ok(()) => pool.update(|pool, st| pool.retire(st, id)),
                Err(error) => pool.exit_watch_failed(&executor, id, error),
            }
        });
    }

    /// A failed exit observation is reported, then retried while the process is still known.
    fn exit_watch_failed(&self, executor: &Executor<P>, id: ProcessId, error: HostError) {
        self.0.host.emit(ProcessEvent::ExitFailed, executor);
        self.0.host.failed(executor, "error observing process exit", error);
        self.update(|pool, st| {
            if st.processes.contains_key(&id) {
                pool.retire(st, id);
                pool.watch_exit(st, id, REFILL_INTERVAL);
            }
        });
    }

    fn release(&self, st: &mut State<P>, id: ProcessId) {
        st.initializing.remove(&id);
        st.ready.retain(|ready| *ready != id);
        if let Some(process) = st.processes.remove(&id)
            && let Some(executor) = process.executor
        {
            if let CloseState::Incomplete(reaped) = process.close {
                reaped.finish(true);
            }
            st.released.push(executor);
        }
    }

    fn cancel(&self, st: &mut State<P>, id: ReservationId) {
        let Some(request) = st.requests.remove(&id) else { return };
        st.pending.retain(|pending| *pending != id);
        if let ReservationState::Reserved(process) = request.state {
            self.retire(st, process);
        }
        st.release_job(&request.job_id, id);
        for process in st.processes.values_mut() {
            if process.request == Some(id) {
                process.request = None;
            }
        }
    }

    async fn acquire(
        &self,
        request: ReservationId,
    ) -> Result<(ProcessId, Executor<P>), LaunchError> {
        self.0.state.wait_until(|st| st.acquired(request)).await
    }

    pub async fn launch_job(
        &self,
        job: RunningJobInfo,
        cx: telemetry::Cx,
    ) -> Result<(), LaunchError> {
        let admitted = self.update(|_, st| st.admit(&job.job.id));
        let request = admitted.map_err(LaunchError::Admission)?;
        let _waiting = Waiting { pool: self.clone(), request };
        let mut last_error = None;
        loop {
            let (id, process) =
                self.acquire(request).await.map_err(|error| match (error, last_error.take()) {
                    (LaunchError::LaunchExhausted, Some(last)) => LaunchError::Launch(last),
                    (error, _) => error,
                })?;
            if let Err(error) = self.0.host.launch(&process, &job, &cx).await {
                last_error = Some(error);
                self.update(|pool, st| pool.launch_failed(st, request, id));
                continue;
            }
            if self.update(|_, st| st.job_started(request, id)) {
                self.0.host.emit(ProcessEvent::JobLaunched, &process);
                return Ok(());
            }
        }
    }

    /// A launch on the reserved process failed: it is taken out of service.
    fn launch_failed(&self, st: &mut State<P>, request: ReservationId, id: ProcessId) {
        if st.reservation(request) == Some(ReservationState::Reserved(id)) {
            self.retire(st, id);
        }
    }

    /// A cancelled launch can retire its process before the child reports a running job.
    pub(super) async fn wait_for_retiring_job(&self, job_id: &str) -> Option<LaunchCleanup> {
        let id = self.0.state.with(|st| {
            st.processes.iter().find_map(|(&id, process)| {
                (process.phase == Phase::Retiring
                    && process.job.as_ref().is_some_and(|(job, _)| job == job_id))
                .then_some(id)
            })
        })?;
        // A successful close still needs the join receipt. A timeout ends only this wait.
        let outcome = self
            .0
            .state
            .wait_until(|st| match st.processes.get(&id) {
                None => Some(LaunchCleanup::Finished),
                Some(Process { close: CloseState::Incomplete(reaped), .. }) => {
                    Some(LaunchCleanup::TimedOut { reaped: reaped.cell() })
                }
                Some(_) => None,
            })
            .await;
        Some(outcome)
    }

    pub async fn join_jobs(&self) {
        self.update(|_, st| {
            st.draining = true;
            st.refill_paused_until = None;
        });
        self.0.state.wait_until(|st| (!st.has_jobs()).then_some(())).await;
    }

    pub async fn aclose(&self) {
        let close_ready = self.update(|pool, st| {
            if pool.close_all(st) {
                let (ready, cell) = signal::signal(false);
                let closing = pool.clone();
                // A caller's cancellation cannot discard the join obligations: the pool owns them.
                let cleanup = async move { closing.finish_close(ready).await };
                st.cleanup = Some(pool.0.rt.spawner.spawn(cleanup));
                st.close_ready = Some(cell);
            }
            st.close_ready.clone()
        });
        if let Some(ready) = close_ready {
            // Released at the deadline, or the cleanup is over or died.
            ready.until(|ready| *ready).await;
        }
    }

    /// Fails every reservation and retires every process; whether this was the first close.
    fn close_all(&self, st: &mut State<P>) -> bool {
        let first = !st.closed;
        st.closed = true;
        st.refill_paused_until = None;
        st.pending.clear();
        let mut released = Vec::new();
        for (id, request) in &mut st.requests {
            request.state =
                ReservationState::Failed(LaunchError::Admission(PoolAdmissionError::Closed));
            released.push((request.job_id.clone(), *id));
        }
        for (job_id, id) in released {
            st.release_job(&job_id, id);
        }
        let processes: Vec<_> = st.processes.keys().copied().collect();
        for id in processes {
            self.retire(st, id);
        }
        first
    }

    /// Joins the pool's tasks; past the cleanup deadline it reports the processes left and lets
    /// the closers go, then keeps joining.
    async fn finish_close(&self, ready: signal::Producer<bool>) {
        let cleanup = self.join_owned_tasks();
        tokio::pin!(cleanup);
        let clock = &*self.0.rt.clock;
        if lk_agents_abi::timeout(clock, self.0.cleanup_timeout, &mut cleanup).await.is_err() {
            let processes = self.0.state.with(|st| st.processes.keys().copied().collect());
            self.0.host.cleanup_incomplete(PoolCleanupObservation { processes });
            ready.set(true);
            cleanup.await;
        }
    }

    /// The pool's tasks, and those they start, until no process is left.
    async fn join_owned_tasks(&self) {
        loop {
            let tasks = self.0.state.wait_until(|st| {
                let tasks = std::mem::take(&mut st.tasks);
                (!tasks.is_empty() || st.processes.is_empty()).then_some(tasks)
            });
            let tasks = tasks.await;
            if tasks.is_empty() {
                return;
            }
            for task in tasks {
                if let Err(error) = task.await {
                    log::error!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "process pool task failed");
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "pool_tests.rs"]
pub(super) mod tests;
