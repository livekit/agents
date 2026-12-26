use crate::ipc::telemetry;
use lk_agents_net::task::{TaskSet, TokioSpawner};
use parking_lot::Mutex;
use std::sync::Arc;

use lk_agents_abi::BoxFuture;
use lk_agents_abi::errors::{ApiError, ErrorKind, HostError};
use lk_agents_abi::invoke::CallContext;
use lk_agents_abi::worker::ipc::{JobCompletion, JobRunnerOptions, JobStatus};
use lk_agents_abi::worker::ipc_host::{
    self, JobLauncher, LaunchReport, SupervisedJob, WorkerError,
};
use lk_agents_abi::worker::job::{ResolvedThread, RunningJobInfo, StartJob};
use lk_agents_net::job_token::JobToken;
use lk_agents_net::signal;

use super::executor::{RunnerExecutor, ThreadExecutor};
use super::process::{ProcessExecutor, ProcessReceipt};
use super::process_pool::{JobObserver, JobReport, JobTokenIssuer};
use super::{
    HEALTH_CHECK_GRACE, Hello, InitError, RunnerFields, RunnerSupervisor, SupervisorCallbacks, secs,
};
use lk_agents_net::env::ProcessEnv;

// Supervision continues whether or not anyone still awaits it.

/// What the runner's supervision has established, read by the getters and stamped on its logs.
#[derive(Default)]
pub(crate) struct RunnerState {
    closing: bool,
    pub(crate) pid: Option<u32>,
    running_job: Option<RunningJobInfo>,
    /// The job being started: its runner reports for it (a thread resolved at its start)
    /// before the start is accepted.
    starting_job: Option<RunningJobInfo>,
    /// Set once the supervision is over, before the launcher hears of it.
    completion: Option<JobCompletion>,
    initialize_time: Option<f64>,
}

pub struct JobSupervisor {
    id: String,
    options: JobRunnerOptions,
    launcher: Arc<dyn JobLauncher>,
    context: CallContext,
    logger: JobLogger,
    spawner: TokioSpawner,
    /// Where the runner's channel and supervision run, and the clock their deadlines are read on.
    rt: lk_agents_net::owned::Background,
    state: Arc<Mutex<RunnerState>>,
    /// Set by `start()`.
    sup: Mutex<Option<RunnerSupervisor>>,
    /// Whether the runner initialized, once that settled (answered, failed, timed out, killed).
    initialized: Mutex<Settlement>,
    /// Set by `start()`: whether a runner ran, once its supervision is over and the launcher
    /// heard of it.
    ran: Mutex<Option<signal::Cell<Option<bool>>>>,
    /// The completion report; it ends with the runner, and dropping this object does not cancel
    /// it.
    tasks: Arc<TaskSet>,
}

impl SupervisedJob for JobSupervisor {}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Settlement {
    Pending,
    Succeeded,
    Failed,
}

impl JobSupervisor {
    fn sup(&self) -> Option<RunnerSupervisor> {
        self.sup.lock().clone()
    }

    fn settle(&self, initialized: bool) {
        let mut state = self.initialized.lock();
        if *state == Settlement::Pending {
            *state = if initialized { Settlement::Succeeded } else { Settlement::Failed };
        }
    }

    pub(crate) fn logger(&self) -> &JobLogger {
        &self.logger
    }

    /// Token mode: the job's token requests go to `issuer`.
    pub(crate) fn with_job_tokens(mut self, issuer: Option<JobTokenIssuer>) -> Self {
        self.logger.job_tokens = issuer;
        self
    }

    /// The thread the job resolves goes to `observer`.
    pub(crate) fn with_observer(mut self, observer: Option<JobObserver>) -> Self {
        self.logger.observer = observer;
        self
    }

    /// Whether a launched runner ended; an error when none was started.
    pub(crate) async fn wait_exit(&self) -> Result<bool, HostError> {
        let sup = self.sup().ok_or_else(|| HostError::new("process not started"))?;
        Ok(self.spawner.run(async move { sup.wait_exit().await }).await)
    }
}

impl ipc_host::JobSupervisor for JobSupervisor {
    type Env = ProcessEnv;

    fn new(
        env: &ProcessEnv,
        launcher: Arc<dyn JobLauncher>,
        mut options: JobRunnerOptions,
        context: CallContext,
    ) -> Result<Self, WorkerError> {
        if options.thread {
            // A thread cannot be stopped: it is never late nor too large.
            options.ping_timeout = 0.0;
            options.memory_warn_mb = 0.0;
            options.memory_limit_mb = 0.0;
        }
        let state = Arc::new(Mutex::new(RunnerState::default()));
        let logger = JobLogger { state: state.clone(), job_tokens: None, observer: None };
        let failed =
            |error: lk_agents_net::env::ProcessError| WorkerError::Failed(error.to_string());
        Ok(Self {
            id: lk_agents_net::strings::shortuuid(if options.thread {
                "THEXEC_"
            } else {
                "PCEXEC_"
            }),
            options,
            launcher,
            context,
            logger,
            spawner: TokioSpawner::new((env.runtime)().map_err(failed)?),
            rt: env.background().map_err(failed)?,
            state,
            sup: Mutex::new(None),
            initialized: Mutex::new(Settlement::Pending),
            ran: Mutex::new(None),
            tasks: Arc::new(TaskSet::default()),
        })
    }

    fn id(&self) -> String {
        self.id.clone()
    }

    fn thread(&self) -> bool {
        self.options.thread
    }

    fn started(&self) -> bool {
        self.sup.lock().is_some()
    }

    fn initialized(&self) -> bool {
        *self.initialized.lock() == Settlement::Succeeded
    }

    fn closing(&self) -> bool {
        self.state.lock().closing
    }

    fn killed(&self) -> bool {
        self.sup().is_some_and(|sup| sup.killed())
    }

    fn pid(&self) -> Option<u32> {
        self.state.lock().pid
    }

    fn exitcode(&self) -> Option<i32> {
        self.state.lock().completion.as_ref().and_then(|completion| completion.exit_code)
    }

    fn status(&self) -> Option<JobStatus> {
        let state = self.state.lock();
        state.running_job.as_ref()?;
        Some(match &state.completion {
            None => JobStatus::Running,
            Some(JobCompletion { exit_code: Some(0), failure: None }) => JobStatus::Success,
            Some(_) => JobStatus::Failed,
        })
    }

    fn running_job(&self) -> Option<RunningJobInfo> {
        self.state.lock().running_job.clone()
    }

    fn initialize_time(&self) -> Option<f64> {
        self.state.lock().initialize_time
    }

    async fn start(&self) -> Result<(), WorkerError> {
        let (sup, ran) = {
            let mut slot = self.sup.lock();
            if self.state.lock().closing {
                return Err(WorkerError::Failed("process is closed".into()));
            }
            if slot.is_some() {
                return Err(WorkerError::Failed("process already started".into()));
            }
            let (launcher, context) = (self.launcher.clone(), self.context.clone());
            let _runtime = self.spawner.handle().enter();
            let rt = self.rt.clone();
            let executor: Arc<dyn RunnerExecutor> = if self.options.thread {
                Arc::new(ThreadExecutor::new(launcher, context, rt))
            } else {
                Arc::new(ProcessExecutor::new(launcher, context, self.logger.clone(), rt))
            };
            let sup = RunnerSupervisor::new(
                executor,
                self.logger.clone(),
                self.options.clone(),
                lk_agents_net::blocking_io::blocking_io(),
                &self.rt,
            );
            *slot = Some(sup.clone());
            let (ran, cell) = signal::once();
            *self.ran.lock() = Some(cell);
            (sup, ran)
        };
        let (supervised, state) = (sup.clone(), self.state.clone());
        let (launcher, context) = (self.launcher.clone(), self.context.clone());
        let name = "job runner completion";
        self.tasks.spawn_settling(&self.spawner, name, ran, async move {
            let launched = supervised.wait_cleaned().await;
            if launched {
                let completion = supervised.completion();
                state.lock().completion = Some(completion.clone());
                if let Err(error) =
                    launcher.completed(&telemetry::Cx::NONE, &context, completion).await
                {
                    log::error!(target: lk_agents_abi::LOG_TARGET, "the job launcher's completion callback raised: {error}");
                }
            }
            launched
        });
        // The launcher's own failure is raised as it was.
        self.spawner.run(async move { sup.launched().await }).await.map_err(WorkerError::Host)
    }

    async fn initialize(&self) -> Result<f64, WorkerError> {
        let sup = self.sup().ok_or_else(|| WorkerError::Failed("process not started".into()))?;
        let opts = &self.options;
        // The child calls itself orphaned when the parent goes quiet past its pong deadline
        // (+10 s); without a pong deadline it has none.
        let health_timeout_ms = (opts.ping_interval > 0.0 && opts.ping_timeout > 0.0)
            .then(|| secs(opts.ping_timeout + HEALTH_CHECK_GRACE).as_millis() as u64);
        let hello = Hello {
            asyncio_debug: opts.asyncio_debug,
            http_proxy: opts.http_proxy.clone().filter(|p| !p.is_empty()),
            health_timeout_ms,
            launch: lk_agents_net::env::launch(),
        };
        let outcome = self
            .spawner
            .run(async move {
                let outcome = sup.initialize(hello).await;
                sup.supervise().await;
                outcome
            })
            .await;
        self.settle(outcome.is_ok());
        match outcome {
            Ok(elapsed) => {
                let elapsed = elapsed.as_secs_f64();
                self.state.lock().initialize_time = Some(elapsed);
                Ok(elapsed)
            }
            Err(error @ InitError::TimedOut) => Err(WorkerError::TimedOut(error.to_string())),
            Err(InitError::Closed) => Err(WorkerError::Closed),
            Err(error) => Err(WorkerError::Failed(error.to_string())),
        }
    }

    async fn launch_job(
        &self,
        info: RunningJobInfo,
        _context: CallContext,
        cx: telemetry::Cx,
    ) -> Result<(), WorkerError> {
        let sup =
            self.sup().ok_or_else(|| WorkerError::Failed("process not initialized".into()))?;
        // The dispatch timeline: a ready process is now handling the job.
        let info = RunningJobInfo { launched_at: lk_agents_net::clock::unix_now(), ..info };
        let job = StartJob {
            info: info.clone(),
            traceparent: cx.span().map(telemetry::SpanContext::traceparent),
        };
        // The runner's own guard refuses a second job and a runner that is not ready.
        self.state.lock().starting_job = Some(info.clone());
        let started = self.spawner.run(async move { sup.start_job(job).await }).await;
        let mut state = self.state.lock();
        // A refused or failed start leaves no job to report for.
        state.starting_job = None;
        started.map_err(|error| WorkerError::Failed(error.to_string()))?;
        state.running_job = Some(info);
        Ok(())
    }

    async fn aclose(&self) {
        self.state.lock().closing = true;
        let Some(sup) = self.sup() else { return };
        let initialized = self.initialized();
        self.settle(false);
        self.spawner
            .run(async move {
                if initialized {
                    sup.shutdown().await;
                } else {
                    sup.kill().await;
                }
            })
            .await;
    }

    async fn kill(&self) {
        self.state.lock().closing = true;
        let Some(sup) = self.sup() else { return };
        self.settle(false);
        self.spawner.run(async move { sup.kill().await }).await;
    }

    async fn join(&self) -> bool {
        let Some(ran) = self.ran.lock().clone() else { return false };
        // Ended: the completion report died before the launcher heard of the run.
        ran.wait().await.unwrap_or(false)
    }
}

/// The receipt of a process launch.
pub struct ProcessLaunch(pub(crate) ProcessReceipt);

impl LaunchReport for ProcessLaunch {}

impl ipc_host::ProcessLaunch for ProcessLaunch {
    fn process_started(
        &self,
        pid: u32,
        sentinel: i64,
        method: String,
        owned: Vec<i64>,
    ) -> Result<(), WorkerError> {
        self.0
            .report(pid, sentinel, &method, owned)
            .map_err(|error| WorkerError::Failed(error.to_string()))
    }
}

/// The return of a thread launch.
pub struct ThreadLaunch(pub(crate) signal::Producer<bool>);

impl LaunchReport for ThreadLaunch {}

impl ipc_host::ThreadLaunch for ThreadLaunch {
    fn thread_exited(&self) {
        self.0.set(true);
    }
}

/// What the runner's diagnostics name: its process and its job. Also where the thread the job
/// resolves goes and, in token mode, its token requests.
#[derive(Clone, Default)]
pub(crate) struct JobLogger {
    pub(crate) state: Arc<Mutex<RunnerState>>,
    pub(crate) job_tokens: Option<JobTokenIssuer>,
    pub(crate) observer: Option<JobObserver>,
}

impl SupervisorCallbacks for JobLogger {
    fn runner(&self) -> RunnerFields {
        let state = self.state.lock();
        let job = state.running_job.as_ref().map(|info| &info.job);
        let room = job.and_then(|job| job.room.as_ref());
        RunnerFields {
            pid: state.pid,
            job_id: job.map(|job| job.id.clone()),
            room: room.map(|room| room.name.clone()),
            // empty until the job joins the room
            room_id: room.map(|room| room.sid.clone()).filter(|sid| !sid.is_empty()),
        }
    }

    fn create_job_token(
        &self,
        job_id: String,
        claims: String,
    ) -> BoxFuture<'static, Result<JobToken, ApiError>> {
        match &self.job_tokens {
            Some(issuer) => issuer(job_id, claims),
            None => {
                let refused = ApiError::new(ErrorKind::Auth, "the worker is not in token mode");
                Box::pin(std::future::ready(Err(refused)))
            }
        }
    }

    fn resolved_thread(&self, thread: ResolvedThread) {
        let job = {
            let state = self.state.lock();
            state.running_job.clone().or_else(|| state.starting_job.clone())
        };
        if let (Some(observer), Some(job)) = (&self.observer, job) {
            observer(&job, JobReport::Thread(thread));
        }
    }
}

#[cfg(test)]
#[path = "owner_tests.rs"]
mod tests;
