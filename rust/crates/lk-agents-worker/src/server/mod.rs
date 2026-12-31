/// A server lifecycle failure, raised to the host as its message (`RuntimeError`): nothing
/// branches on it.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct ServerError(String);

impl From<&str> for ServerError {
    fn from(message: &str) -> Self {
        Self(message.to_owned())
    }
}
impl From<String> for ServerError {
    fn from(message: String) -> Self {
        Self(message)
    }
}
impl From<HostError> for ServerError {
    fn from(error: HostError) -> Self {
        Self(error.to_string())
    }
}
impl From<WorkerError> for ServerError {
    fn from(error: WorkerError) -> Self {
        Self(error.to_string())
    }
}
impl From<TaskError> for ServerError {
    fn from(error: TaskError) -> Self {
        Self(error.to_string())
    }
}
impl From<std::io::Error> for ServerError {
    fn from(error: std::io::Error) -> Self {
        Self(error.to_string())
    }
}

/// The most idle job processes a production server keeps when the count comes from its CPUs.
const MAX_DISCOVERED_IDLE_PROCESSES: u32 = 4;

pub mod host;
use crate::ipc::process_pool::JobTokenIssuer;
use crate::ipc::telemetry;
use crate::{DrainError, Worker, WorkerClient, WorkerCommand, WorkerHost, WorkerNotification};
use futures_util::{FutureExt, StreamExt, future::BoxFuture, stream::FuturesUnordered};
use host::ServerCallbacks;
use lk_agents_abi::errors::{ApiError, ErrorKind, HostError};
use lk_agents_abi::worker::ipc_host::WorkerError;
use lk_agents_abi::{OwnedTask, SpawnerExt, TaskError};
use lk_agents_net::owned::Background;
use lk_agents_net::signal;
use parking_lot::Mutex;
use std::future::Future;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Duration;
use tokio::sync::broadcast::error::RecvError;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
mod health;
mod http;
mod public;
pub use health::{HealthProbe, ServerStatus, serve_health, serve_metrics};
pub use http::{TcpListener, bind_listener};
pub use public::{PublicRoutes, serve_public};
mod settings;
pub use settings::{
    Bind, DEFAULT_LOAD_THRESHOLD, Environment, ServerSettings, Serving, endpoint_url_base,
};

use livekit_protocol as proto;
use prost::Message as _;

use crate::{AcceptArguments, JobDecision, JobRequest, RunningJobInfo, WORKER_PROTOCOL_VERSION};

// The host keeps the processes' launcher and the user's callbacks.

#[derive(Default)]
pub struct SimulatedJobOptions {
    pub fake_job: bool,
    pub agent_identity: Option<String>,
    pub room_info: Option<proto::Room>,
    pub token: Option<String>,
}

/// `simulate_job`'s job: a room job under `room` for `agent_identity` (read from `token` when one
/// is given), with a join token minted from the credentials unless given, or none for a fake job
/// without credentials.
pub fn simulated_job(
    settings: &ServerSettings,
    worker_id: &str,
    room: &str,
    options: SimulatedJobOptions,
) -> Result<RunningJobInfo, WorkerError> {
    let invalid = |error: lk_agents_abi::errors::ApiError| WorkerError::Invalid(error.to_string());
    let SimulatedJobOptions { fake_job, agent_identity, room_info, token } = options;
    let token = token.filter(|t| !t.is_empty());
    let agent_identity = match (&token, agent_identity) {
        (Some(token), _) => Some(lk_agents_net::token::token_identity(token).map_err(invalid)?),
        (None, identity) => identity,
    };
    let identity = match agent_identity {
        Some(identity) => identity,
        None if fake_job => lk_agents_net::strings::shortuuid("fake-agent-"),
        None => {
            return Err(WorkerError::Invalid("a dispatched job requires an agent identity".into()));
        }
    };
    let room_info = match room_info {
        Some(info) => info,
        None if fake_job => proto::Room {
            sid: lk_agents_net::strings::shortuuid("SRM_"),
            name: room.to_owned(),
            ..Default::default()
        },
        None => {
            return Err(WorkerError::Invalid("a dispatched job requires room information".into()));
        }
    };
    let job = proto::Job {
        id: lk_agents_net::strings::shortuuid(if fake_job { "mock-job-" } else { "job-" }),
        room: Some(room_info),
        r#type: proto::JobType::JtRoom as i32,
        ..Default::default()
    };
    let token = match token {
        Some(token) => token,
        None if fake_job && (settings.api_key.is_empty() || settings.api_secret.is_empty()) => {
            String::new()
        }
        None => lk_agents_net::token::room_join_token(
            &settings.api_key,
            &settings.api_secret,
            &identity,
            room,
            lk_agents_net::token::RoomJoinOptions { agent: true, ..Default::default() },
        )
        .map_err(invalid)?,
    };
    Ok(RunningJobInfo {
        accept_arguments: AcceptArguments {
            identity,
            name: String::new(),
            metadata: String::new(),
            attributes: Default::default(),
        },
        job,
        url: settings.ws_url.clone(),
        token,
        worker_id: worker_id.to_owned(),
        fake_job,
        received_at: None,
        accepted_at: None,
        assigned_at: None,
        launched_at: 0.0,
    })
}

/// The answer to a job request: a server with no voice door rejects it (another worker may take
/// it), one with a voice door accepts it.
pub fn job_decision(req: &JobRequest, has_rtc: bool) -> JobDecision {
    if !has_rtc {
        log::warn!(target: lk_agents_abi::LOG_TARGET, job_id = req.job.id.as_str(), (lk_agents_abi::telemetry::semconv::protocol::LK_PII_ROOM_NAME) = req.room_name(); "a job reached a server with no rtc_session; rejecting it");
        return JobDecision::Reject;
    }
    JobDecision::Accept(AcceptArguments {
        identity: format!("agent-{}", req.job.id),
        ..AcceptArguments::default()
    })
}

/// A room as `simulate_job` takes it, from its protobuf bytes.
pub fn decode_room(bytes: &[u8]) -> Result<proto::Room, WorkerError> {
    proto::Room::decode(bytes).map_err(|e| WorkerError::Invalid(format!("room_info: {e}")))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServerPhase {
    Idle,
    Starting,
    Running,
    Draining,
    Closing,
    Closed,
}

/// What a running server owns and stops on close.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ServerResource {
    Setup,
    /// The job process pool.
    Processes,
    Worker,
    Load,
    Public,
    Health,
    Metrics,
}

pub struct ServerStart {
    pub settings: ServerSettings,
    pub devmode: bool,
    pub unregistered: bool,
    pub has_rtc: bool,
    pub has_text_doors: bool,
    pub has_load_fnc: bool,
    pub endpoints: Vec<proto::agent_http::AgentEndpoint>,
    pub transport: crate::TransportConfig,
    /// Where the endpoints are reached, written once the server knows.
    pub serving: Arc<parking_lot::Mutex<Serving>>,
    /// The context the job processes' host calls run in.
    pub context: lk_agents_abi::invoke::CallContext,
    /// The job runners' loops run in debug mode.
    pub asyncio_debug: bool,
    /// Token mode: the worker token each registration sends. The CLI can replace it.
    pub token: Arc<Mutex<String>>,
}

#[derive(Clone)]
pub struct ServerSnapshot {
    pub phase: ServerPhase,
    pub worker_id: String,
    pub http_port: u16,
    pub worker: Option<WorkerClient>,
    pub has_rtc: bool,
    pub incomplete_cleanup: Vec<ServerResource>,
}

/// What the callers asked of the lifecycle; a close is terminal.
#[derive(Clone, Default, PartialEq)]
struct Control {
    close: bool,
    drain: Option<Option<Duration>>,
}

type Outcome<E = ServerError> = signal::Cell<Option<Result<(), E>>>;
type Settle<E = ServerError> = signal::Producer<Option<Result<(), E>>>;

/// The lifecycle's outcomes, written only by the task `run` starts: its end, however it ends,
/// settles every waiter.
struct Settles {
    outcome: Settle,
    cleanup: Settle,
    drain: Settle<DrainError>,
}

impl Settles {
    /// The first outcome sent wins; later ones are no-ops.
    fn settle<E>(outcome: &Settle<E>, result: Result<(), E>) {
        outcome.modify(|outcome| {
            outcome.get_or_insert(result);
        });
    }
}

#[derive(Clone)]
pub struct ServerRuntime {
    host: ServerCallbacks,
    blocking_io: Option<lk_agents_net::blocking_io::BlockingIo>,
    control: Arc<signal::Shared<Control>>,
    /// Taken by the first `run`, which moves them into its lifecycle task.
    settles: Arc<parking_lot::Mutex<Option<Settles>>>,
    snapshot: Arc<signal::Shared<ServerSnapshot>>,
    outcome: Outcome,
    cleanup_outcome: Outcome,
    drain_outcome: Outcome<DrainError>,
    /// The lifecycle task `run` starts, outliving a cancelled `run` caller; `close` takes and
    /// awaits it unless a missed cleanup deadline left it holding the stragglers.
    serving: Arc<parking_lot::Mutex<Option<OwnedTask>>>,
    /// Where the server's tasks run, and the clock its deadlines are read on.
    rt: Background,
}

impl ServerRuntime {
    pub fn new(
        host: ServerCallbacks,
        blocking_io: Option<lk_agents_net::blocking_io::BlockingIo>,
        rt: Background,
    ) -> Self {
        let (outcome, outcome_cell) = signal::once();
        let (cleanup, cleanup_cell) = signal::once();
        let (drain, drain_cell) = signal::once();
        Self {
            host,
            blocking_io,
            control: Arc::new(signal::Shared::new(Control::default())),
            settles: Arc::new(parking_lot::Mutex::new(Some(Settles { outcome, cleanup, drain }))),
            snapshot: Arc::new(signal::Shared::new(ServerSnapshot {
                phase: ServerPhase::Idle,
                worker_id: "unregistered".into(),
                http_port: 0,
                worker: None,
                has_rtc: false,
                incomplete_cleanup: Vec::new(),
            })),
            outcome: outcome_cell,
            cleanup_outcome: cleanup_cell,
            drain_outcome: drain_cell,
            serving: Arc::default(),
            rt,
        }
    }

    pub fn snapshot(&self) -> ServerSnapshot {
        self.snapshot.with(|snapshot| snapshot.clone())
    }

    /// Waits until the worker connection exists. `None` when the server runs unregistered.
    pub async fn worker(&self) -> Option<WorkerClient> {
        self.snapshot
            .wait_until(|snapshot| match (&snapshot.worker, snapshot.phase) {
                (Some(worker), _) => Some(Some(worker.clone())),
                (None, ServerPhase::Idle | ServerPhase::Starting) => None,
                (None, _) => Some(None),
            })
            .await
    }

    /// Token mode: waits until the worker connection is registered. `None` when the server runs
    /// unregistered or the worker stops first.
    pub async fn registered_worker(&self) -> Option<WorkerClient> {
        let worker = self.worker().await?;
        let mut notifications = worker.subscribe();
        loop {
            let state = worker.snapshot();
            if state.registered {
                return Some(worker);
            }
            if state.finished.is_some() {
                return None;
            }
            match notifications.recv().await {
                Ok(_) | Err(RecvError::Lagged(_)) => {}
                Err(RecvError::Closed) => return None,
            }
        }
    }

    pub async fn run(&self, start: ServerStart) -> Result<(), ServerError> {
        let timeout = Duration::try_from_secs_f64(start.settings.shutdown_process_timeout)
            .map_err(|_| "shutdown timeout must be finite and nonnegative")?;
        let settles = self.settles.lock().take().ok_or("worker is already running")?;
        let process_cleanup = timeout * 3;
        let connection_cleanup =
            if start.unregistered { Duration::ZERO } else { crate::config::CONNECTION_TIMEOUT };
        // The connection closes after the job processes, see `Resources::close`.
        let cleanup_timeout = process_cleanup + connection_cleanup;
        self.snapshot.modify(|snapshot| {
            snapshot.phase = ServerPhase::Starting;
            snapshot.has_rtc = start.has_rtc;
        });
        let runtime = self.clone();
        let serving = self
            .rt
            .spawner
            .spawn(async move { runtime.serve(start, settles, cleanup_timeout).await });
        *self.serving.lock() = Some(serving);
        wait_outcome(&self.outcome).await
    }

    pub async fn simulate_job(&self, info: crate::RunningJobInfo) -> Result<(), ServerError> {
        if self.snapshot().phase != ServerPhase::Running {
            return Err("the server is not accepting jobs".into());
        }
        self.host.launch_job(info).await.map(|_| ()).map_err(ServerError::from)
    }

    pub async fn drain(&self, timeout: Option<Duration>) -> Result<(), DrainError> {
        match self.snapshot().phase {
            ServerPhase::Idle | ServerPhase::Closed => return Ok(()),
            ServerPhase::Closing => {
                return wait_outcome(&self.cleanup_outcome).await.map_err(DrainError::Cleanup);
            }
            _ => {}
        }
        self.control.modify(|control| {
            control.drain.get_or_insert(timeout);
        });
        wait_drain_outcome(&self.drain_outcome).await
    }

    pub async fn close(&self) -> Result<(), ServerError> {
        if self.snapshot().phase == ServerPhase::Idle {
            return Ok(());
        }
        self.control.modify(|control| control.close = true);
        let result = wait_outcome(&self.cleanup_outcome).await;
        if self.snapshot().incomplete_cleanup.is_empty() {
            let serving = self.serving.lock().take();
            if let Some(serving) = serving {
                serving.settled().await;
            }
        }
        result
    }

    fn set_phase(&self, phase: ServerPhase) {
        self.snapshot.modify(|snapshot| snapshot.phase = phase);
    }

    /// The next control request unlike `seen`; cancel-safe.
    async fn next_control(&self, seen: &mut Control) -> Control {
        let request =
            self.control.wait_until(|control| (*control != *seen).then(|| control.clone()));
        *seen = request.await;
        seen.clone()
    }

    async fn serve(self, start: ServerStart, settles: Settles, cleanup_timeout: Duration) {
        let stop = CancellationToken::new();
        let mut resources = Resources::default();
        let mut seen = Control::default();
        let startup = self.start(&start, &stop, &mut resources);
        let (started, drain_requested) = self.await_startup(startup, &mut seen).await;
        let mut running = RunningServer { drain_requested, ..RunningServer::default() };
        match started {
            Some(Ok(status)) => {
                running.started(&self, status, &resources);
                running.run(&self, &settles, &mut seen, &mut resources).await;
            }
            Some(Err(error)) => running.failure = Some(error),
            None => {}
        }
        let failure = running.close(&self, &settles);
        stop.cancel();
        self.close_resources(&settles, resources, failure, cleanup_timeout).await;
    }

    /// Startup's result, or `None` when a close comes first; and whether a drain was requested
    /// meanwhile.
    async fn await_startup(
        &self,
        startup: impl Future<Output = Result<Arc<ServerStatus>, ServerError>>,
        seen: &mut Control,
    ) -> (Option<Result<Arc<ServerStatus>, ServerError>>, bool) {
        tokio::pin!(startup);
        let mut drain_requested = false;
        loop {
            tokio::select! {
                biased;
                request = self.next_control(seen) => {
                    drain_requested |= request.drain.is_some();
                    if request.close { return (None, drain_requested); }
                }
                result = &mut startup => return (Some(result), drain_requested),
            }
        }
    }

    /// Stops every resource, reporting the outcome when all are closed or at the cleanup
    /// deadline, whichever comes first.
    async fn close_resources(
        &self,
        settles: &Settles,
        resources: Resources,
        mut failure: Option<ServerError>,
        cleanup_timeout: Duration,
    ) {
        let mut closing = resources.close(self.host.clone());
        let mut remaining: std::collections::BTreeSet<ServerResource> = [
            ServerResource::Processes,
            ServerResource::Setup,
            ServerResource::Worker,
            ServerResource::Load,
            ServerResource::Public,
            ServerResource::Health,
            ServerResource::Metrics,
        ]
        .into();
        let mut cleanup_failure: Option<ServerError> = None;
        let mut reported = false;
        let clock = &self.rt.clock;
        let deadline = clock.wait_until(clock.now().saturating_add(cleanup_timeout));
        tokio::pin!(deadline);
        while !remaining.is_empty() {
            tokio::select! {
                biased;
                () = &mut deadline, if !reported => {
                    // The runtime keeps the stragglers; the callers get their outcome now.
                    reported = true;
                    let resources: Vec<_> = remaining.iter().copied().collect();
                    log::error!(target: lk_agents_abi::LOG_TARGET, resources:? = resources; "server cleanup deadline missed; runtime retains ownership");
                    self.snapshot.modify(|snapshot| snapshot.incomplete_cleanup = resources);
                    Self::finish(settles, &failure, &cleanup_failure);
                }
                Some((resource, result)) = closing.next() => {
                    remaining.remove(&resource);
                    if let Err(error) = result {
                        log::error!(target: lk_agents_abi::LOG_TARGET, resource:? = resource, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "server resource cleanup failed");
                        let error = ServerError(format!("{resource:?}: {error}"));
                        cleanup_failure.get_or_insert(error.clone());
                        failure.get_or_insert(error);
                    }
                }
            }
        }
        self.set_phase(ServerPhase::Closed);
        if !reported {
            Self::finish(settles, &failure, &cleanup_failure);
        }
    }

    /// Settles every outcome: a drain still waiting (asked after the run stopped reading
    /// control) fails as closed.
    fn finish(settles: &Settles, failure: &Option<ServerError>, cleanup: &Option<ServerError>) {
        Settles::settle(&settles.drain, Err(DrainError::Closed));
        Settles::settle(&settles.cleanup, cleanup.clone().map_or(Ok(()), Err));
        Settles::settle(&settles.outcome, failure.clone().map_or(Ok(()), Err));
    }

    async fn start(
        &self,
        start: &ServerStart,
        stop: &CancellationToken,
        resources: &mut Resources,
    ) -> Result<Arc<ServerStatus>, ServerError> {
        let mut settings = start.settings.clone();
        if !start.has_rtc && !start.has_text_doors {
            return Err("No RTC session entrypoint has been registered".into());
        }
        if !start.unregistered {
            settings.check_registration()?;
        }
        lk_agents_net::export::productstats::configure(
            &settings.ws_url,
            &settings.api_key,
            &settings.api_secret,
        );
        settings.check_routes(!start.endpoints.is_empty())?;
        if settings.cloud() {
            settings.load_threshold = DEFAULT_LOAD_THRESHOLD;
        }
        let host = self.host.configured(start.has_rtc, start.has_load_fnc && !settings.cloud());
        let blocking_io =
            self.blocking_io.clone().unwrap_or_else(lk_agents_net::blocking_io::blocking_io);
        self.prepare_host(&mut settings, &blocking_io, resources).await?;
        if !start.has_rtc {
            settings.num_idle_processes = Some(crate::EnvOption::Fixed(0));
        }
        let status = Arc::new(ServerStatus::of(self.rt.clock.clone(), &settings));
        let local = start.devmode || start.unregistered;
        let probe = Arc::new(host.clone());
        resources.health = self.open_health(&settings, local, &status, probe, stop).await?;
        resources.metrics = self.open_metrics(&settings, local, &status, stop).await?;
        // Decided before the job processes start, which inherit it: they delegate too.
        let cloud_routed = !start.unregistered
            && (settings.cloud() || lk_agents_net::strings::is_cloud_url(&settings.ws_url));
        if start.endpoints.is_empty() {
            log::info!(target: lk_agents_abi::LOG_TARGET, "public listener off: no endpoints or HTTP routes");
        } else if cloud_routed {
            *start.serving.lock() = Serving::Cloud;
            log::info!(target: lk_agents_abi::LOG_TARGET, "public listener off: LiveKit Cloud routes the agent's endpoints");
        } else {
            resources.public = Some(self.open_public(&settings, start, local, stop).await?);
        }
        settings.endpoints_url = settings
            .delegation_url(&start.serving.lock(), "")
            .map(|url| url.trim_end_matches('/').to_owned())
            .unwrap_or_default();
        if settings.multiprocessing_fallback {
            log::warn!(target: lk_agents_abi::LOG_TARGET, "the forkserver is used on Linux only, job processes are spawned");
        }
        let snapshot = Arc::clone(&self.snapshot);
        let launch = host::PoolLaunch {
            context: start.context.clone(),
            asyncio_debug: start.asyncio_debug,
            observer: Arc::new(move |job_id, report| send_job_report(&snapshot, job_id, report)),
            job_tokens: settings.token_mode().then(|| job_token_issuer(Arc::clone(&self.snapshot))),
        };
        resources.server_settings = Some(lk_agents_net::env::serve_settings(settings.child_env()));
        host.start(settings.clone(), start.devmode, start.has_rtc, launch).await?;
        if start.unregistered {
            status.registered.store(true, Ordering::Release);
            status.set_connected(true);
        } else {
            let (worker, handle) = new_worker(&settings, start, host, &blocking_io, &self.rt);
            resources.worker = Some(handle.clone());
            self.snapshot.modify(|snapshot| snapshot.worker = Some(handle.clone()));
            let registration = Registration {
                notifications: handle.subscribe(),
                snapshots: Arc::clone(&self.snapshot),
                status: status.clone(),
                has_routes: !start.endpoints.is_empty(),
                cloud_routed,
            };
            resources.connection =
                Some(self.rt.spawner.spawn(run_worker_connection(worker, registration)));
        }
        let reporter = LoadReporter {
            host: self.host.clone(),
            worker: resources.worker.clone(),
            status: status.clone(),
            clock: self.rt.clock.clone(),
        };
        resources.load = Some(self.rt.spawner.spawn(reporter.run()));
        Ok(status)
    }

    /// The idle process count taken from the CPUs on the blocking pool when it is not
    /// configured.
    async fn prepare_host(
        &self,
        settings: &mut ServerSettings,
        blocking_io: &lk_agents_net::blocking_io::BlockingIo,
        resources: &mut Resources,
    ) -> Result<(), ServerError> {
        let discover_cpus = settings.num_idle_processes.is_none();
        let admission_deadline =
            Duration::try_from_secs_f64(settings.initialize_process_timeout)
                .map_err(|_| "initialization timeout must be finite and nonnegative")?;
        let admit = async {
            loop {
                match blocking_io.try_admit(()) {
                    Ok(permit) => break permit,
                    Err(_) => blocking_io.wait_for_capacity(()).await,
                }
            }
        };
        let permit = lk_agents_abi::timeout(&*self.rt.clock, admission_deadline, admit)
            .await
            .map_err(|_| "server setup capacity wait timed out".to_owned())?;
        resources.setup = Some(blocking_io.spawn_admitted(permit, move || {
            discover_cpus.then(|| crate::CpuMonitor::new().cpu_count())
        }));
        let setup = resources.setup.as_mut().expect("setup owned before awaiting").await;
        resources.setup.take();
        let cpus = setup.map_err(|error| ServerError(error.to_string()))?;
        if let Some(cpus) = cpus {
            let prod = (cpus.ceil() as u32).min(MAX_DISCOVERED_IDLE_PROCESSES);
            settings.num_idle_processes = Some(crate::EnvOption::Split { dev: 0, prod });
        }
        Ok(())
    }

    /// The health listener, off when simulation runs share a host.
    async fn open_health(
        &self,
        settings: &ServerSettings,
        local: bool,
        status: &Arc<ServerStatus>,
        probe: Arc<ServerCallbacks>,
        stop: &CancellationToken,
    ) -> Result<Option<OwnedTask<Result<(), ServerError>>>, ServerError> {
        if settings.simulation {
            log::info!(target: lk_agents_abi::LOG_TARGET, "health listener off: simulation runs share a host");
            return Ok(None);
        }
        let (listener, url) = bind(&Bind::health(&settings.listeners, local)).await?;
        self.snapshot
            .modify(|snapshot| snapshot.http_port = listener.local_addr().map_or(0, |a| a.port()));
        log::info!(target: lk_agents_abi::LOG_TARGET, url:% = url, paths = "/,/ready,/worker"; "health listener");
        Ok(Some(self.rt.spawner.spawn(serve_health(
            listener,
            self.rt.clone(),
            Arc::new(settings.clone()),
            status.clone(),
            probe,
            stop.clone(),
        ))))
    }

    /// The Prometheus listener, when one is configured.
    async fn open_metrics(
        &self,
        settings: &ServerSettings,
        local: bool,
        status: &ServerStatus,
        stop: &CancellationToken,
    ) -> Result<Option<OwnedTask<Result<(), ServerError>>>, ServerError> {
        let Some(address) = Bind::prometheus(&settings.listeners, local) else {
            log::debug!(target: lk_agents_abi::LOG_TARGET, "prometheus listener off: not configured");
            return Ok(None);
        };
        let (listener, url) = bind(&address).await?;
        log::info!(target: lk_agents_abi::LOG_TARGET, url:% = format_args!("{url}/metrics"); "prometheus listener");
        Ok(Some(self.rt.spawner.spawn(serve_metrics(
            listener,
            self.rt.clone(),
            status.instruments,
            stop.clone(),
        ))))
    }

    /// The worker's own endpoints: the console's, unauthenticated and on loopback only, or a
    /// self-hosted server's, where the endpoint reads each caller's token without verifying it.
    async fn open_public(
        &self,
        settings: &ServerSettings,
        start: &ServerStart,
        local: bool,
        stop: &CancellationToken,
    ) -> Result<OwnedTask<Result<(), ServerError>>, ServerError> {
        let handler =
            self.host.mounted.get().cloned().ok_or("the endpoint server is not mounted")?;
        let unauthenticated = start.unregistered;
        let mut address = Bind::public(&settings.listeners, local);
        if unauthenticated {
            address.host = "127.0.0.1".into();
        }
        let (listener, url) = bind(&address).await?;
        let prefix = settings.endpoint_prefix();
        *start.serving.lock() = Serving::Local { base: format!("{url}{prefix}") };
        if unauthenticated {
            // The console's own: loopback only, and nothing the developer must act on.
            log::debug!(target: lk_agents_abi::LOG_TARGET, url:% = format_args!("{url}{prefix}"); "public listener is UNAUTHENTICATED: anything on this machine can call the agent's endpoints (console only, loopback)");
        } else {
            log::warn!(target: lk_agents_abi::LOG_TARGET, url:% = format_args!("{url}{prefix}"); "public listener is in INSECURE mode: callers' tokens are read but their signatures are not verified; reach the agent through a LiveKit server to authenticate them");
        }
        let routes = Arc::new(PublicRoutes {
            prefix,
            routes: start.endpoints.clone(),
            unauthenticated,
            proxy_headers: settings.listeners.public.as_ref().is_some_and(|p| p.proxy_headers),
        });
        let serving = serve_public(listener, self.rt.clone(), routes, handler, stop.clone());
        Ok(self.rt.spawner.spawn(serving))
    }

    fn drain_resources(
        &self,
        resources: &Resources,
        timeout: Option<Duration>,
    ) -> BoxFuture<'static, Result<(), DrainError>> {
        let worker = resources.worker.clone();
        let local = resources.public.is_some();
        let host = self.host.clone();
        let clock = self.rt.clock.clone();
        async move {
            let jobs = async {
                match worker {
                    Some(worker) => worker.drain(timeout).await,
                    None => {
                        host.join_jobs().await;
                        Ok(())
                    }
                }
            };
            let drain = drain_jobs_and_endpoints(local, jobs, host.drain_endpoints());
            match timeout {
                Some(timeout) => lk_agents_abi::timeout(&*clock, timeout, drain)
                    .await
                    .map_err(|_| DrainError::TimedOut)?,
                None => drain.await,
            }
        }
        .boxed()
    }
}

async fn drain_jobs_and_endpoints(
    local: bool,
    jobs: impl Future<Output = Result<(), DrainError>>,
    endpoints: impl Future<Output = ()>,
) -> Result<(), DrainError> {
    if local {
        // Console and self-hosted jobs delegate back to this listener until they exit.
        jobs.await?;
        endpoints.await;
        Ok(())
    } else {
        futures_util::future::join(endpoints, jobs).await.1
    }
}

/// The host's `started` call in flight, with the status it marks started.
type StartedNotification<'a> = (BoxFuture<'a, Result<(), HostError>>, Arc<ServerStatus>);

/// The started server's state until it closes: the drain in flight and the host's `started`
/// notification, with its health status.
#[derive(Default)]
struct RunningServer<'a> {
    failure: Option<ServerError>,
    drain_requested: bool,
    drained: bool,
    drain: Option<BoxFuture<'static, Result<(), DrainError>>>,
    started_notification: Option<StartedNotification<'a>>,
    health: Option<Arc<ServerStatus>>,
}

impl<'a> RunningServer<'a> {
    fn started(
        &mut self,
        server: &'a ServerRuntime,
        status: Arc<ServerStatus>,
        resources: &Resources,
    ) {
        server.set_phase(ServerPhase::Running);
        self.health = Some(status.clone());
        if self.drain_requested {
            let timeout = server.control.with(|control| control.drain.flatten());
            self.begin_drain(server, resources, timeout);
        }
        self.started_notification = Some((server.host.proxy.started(&telemetry::Cx::NONE), status));
    }

    /// Runs until a close, a failed `started` notification or the loss of the worker
    /// connection.
    async fn run(
        &mut self,
        server: &'a ServerRuntime,
        settles: &Settles,
        seen: &mut Control,
        resources: &mut Resources,
    ) {
        loop {
            let flow = tokio::select! {
                biased;
                request = server.next_control(seen) => {
                    self.on_control(server, request, resources)
                }
                result = pending_notification(&mut self.started_notification), if self.started_notification.is_some() => {
                    self.on_started_notified(result)
                }
                result = pending_drain(&mut self.drain), if self.drain.is_some() => {
                    self.on_drained(settles, result)
                }
                result = pending_worker(&mut resources.connection), if resources.connection.is_some() => {
                    self.on_connection_lost(resources, result)
                }
            };
            if flow.is_break() {
                return;
            }
        }
    }

    fn on_control(
        &mut self,
        server: &ServerRuntime,
        request: Control,
        resources: &Resources,
    ) -> ControlFlow<()> {
        if request.close {
            return ControlFlow::Break(());
        }
        if request.drain.is_some() && !self.drain_requested {
            self.begin_drain(server, resources, request.drain.flatten());
        }
        ControlFlow::Continue(())
    }

    fn begin_drain(
        &mut self,
        server: &ServerRuntime,
        resources: &Resources,
        timeout: Option<Duration>,
    ) {
        self.drain_requested = true;
        if let Some(status) = &self.health {
            status.draining.store(true, Ordering::Release);
        }
        server.set_phase(ServerPhase::Draining);
        self.drain = Some(server.drain_resources(resources, timeout));
    }

    fn on_started_notified(&mut self, result: Result<(), HostError>) -> ControlFlow<()> {
        let (_, status) = self.started_notification.take().expect("notification pending");
        if let Err(error) = result {
            self.failure = Some(error.into());
            return ControlFlow::Break(());
        }
        status.heartbeat();
        status.started.store(true, Ordering::Release);
        ControlFlow::Continue(())
    }

    fn on_drained(&mut self, settles: &Settles, result: Result<(), DrainError>) -> ControlFlow<()> {
        self.drain = None;
        self.drained = true;
        Settles::settle(&settles.drain, result);
        ControlFlow::Continue(())
    }

    fn on_connection_lost(
        &mut self,
        resources: &mut Resources,
        result: Result<Result<(), ServerError>, TaskError>,
    ) -> ControlFlow<()> {
        // The connection is gone: nothing of it is left to stop.
        resources.connection = None;
        resources.worker = None;
        self.failure = Some(match result.unwrap_or_else(|error| Err(error.into())) {
            Ok(()) => "worker connection stopped".into(),
            Err(error) => ServerError(format!("{:?}: {error}", ServerResource::Worker)),
        });
        ControlFlow::Break(())
    }

    /// Enters Closing: an unfinished drain fails as closed, and the drain and the `started`
    /// notification are dropped. Returns the failure that ended the run.
    fn close(self, server: &ServerRuntime, settles: &Settles) -> Option<ServerError> {
        server.set_phase(ServerPhase::Closing);
        if self.drain_requested && !self.drained {
            Settles::settle(&settles.drain, Err(DrainError::Closed));
        }
        drop(self.drain);
        drop(self.started_notification);
        self.failure
    }
}

/// The worker connection over the configured transport, and its client.
fn new_worker(
    settings: &ServerSettings,
    start: &ServerStart,
    host: ServerCallbacks,
    blocking_io: &lk_agents_net::blocking_io::BlockingIo,
    rt: &Background,
) -> (Worker, WorkerClient) {
    let (config, connection) =
        settings.worker(start.devmode, start.endpoints.clone(), start.token.clone());
    let transport = match &start.transport {
        crate::TransportConfig::WebSocket { heartbeat } => {
            crate::TransportConfig::WebSocket { heartbeat: *heartbeat }
        }
        crate::TransportConfig::WebTransport { insecure } => {
            crate::TransportConfig::WebTransport { insecure: *insecure }
        }
    };
    Worker::new(config, connection, transport, Arc::new(host), blocking_io.clone(), rt.clone())
}

/// Mirrors the worker's registrations into the snapshot and the health status.
struct Registration {
    notifications: tokio::sync::broadcast::Receiver<WorkerNotification>,
    snapshots: Arc<signal::Shared<ServerSnapshot>>,
    status: Arc<ServerStatus>,
    has_routes: bool,
    cloud_routed: bool,
}

impl Registration {
    async fn forward(&mut self) {
        while let Ok(event) = self.notifications.recv().await {
            match event {
                WorkerNotification::Registered(info) => self.registered(info),
                WorkerNotification::Disconnected => self.status.set_connected(false),
                WorkerNotification::Stopped(_) => break,
                _ => {}
            }
        }
    }

    fn registered(&self, info: crate::RegisteredInfo) {
        let cloud_routed = self.cloud_routed;
        if self.has_routes && info.cloud != cloud_routed {
            log::warn!(target: lk_agents_abi::LOG_TARGET, cloud = info.cloud, routed_cloud = cloud_routed; "the server's edition differs from its URL; endpoints are routed by the URL");
        }
        self.snapshots.modify(|snapshot| snapshot.worker_id = info.worker_id);
        self.status.registered.store(true, Ordering::Release);
        self.status.set_connected(true);
    }
}

/// Runs the worker while forwarding its registrations; a failed run marks the server failed.
async fn run_worker_connection(
    mut worker: Worker,
    mut registration: Registration,
) -> Result<(), ServerError> {
    let run = worker.run();
    tokio::pin!(run);
    let result = tokio::select! {
        result = &mut run => result,
        () = registration.forward() => run.await,
    }
    .map_err(|error| ServerError(error.to_string()));
    if result.is_err() {
        registration.status.failed.store(true, Ordering::Release);
    }
    result
}

/// Reports the worker's load and idle process target to the host on every load interval.
struct LoadReporter {
    host: ServerCallbacks,
    worker: Option<WorkerClient>,
    status: Arc<ServerStatus>,
    clock: Arc<dyn lk_agents_abi::Clock>,
}

impl LoadReporter {
    async fn run(self) -> Result<(), ServerError> {
        let mut next = self.clock.now();
        loop {
            self.clock.wait_until(next).await;
            self.report_once().await?;
            // A late report is not made up for: the next one is an interval after this one.
            next = next.saturating_add(crate::UPDATE_LOAD_INTERVAL).max(self.clock.now());
        }
    }

    async fn report_once(&self) -> Result<(), ServerError> {
        let (host, status) = (&self.host, &self.status);
        if let Some(worker) = &self.worker {
            let snapshot = worker.snapshot();
            status.set_load(snapshot.worker_load);
            status.set_connected(snapshot.registered);
            if let Some(target) = snapshot.target_idle_processes {
                host.set_target_idle(target);
            }
        }
        // The host answering is its heartbeat: `/` reads it without waiting on the host.
        host.proxy.heartbeat(&telemetry::Cx::NONE).await?;
        status.heartbeat();
        Ok(())
    }
}

/// Token mode: sends the job processes' token requests on the worker connection.
fn job_token_issuer(snapshot: Arc<signal::Shared<ServerSnapshot>>) -> JobTokenIssuer {
    Arc::new(move |job_id, claims| {
        let worker = snapshot.with(|snapshot| snapshot.worker.clone());
        Box::pin(async move {
            let Some(worker) = worker else {
                let error = "the worker is not connected to the LiveKit server";
                return Err(ApiError::new(ErrorKind::Connection, error));
            };
            worker.create_job_token(&job_id, &claims).await
        })
    })
}

/// A job's status or resolved thread to the worker connection, when one is up.
fn send_job_report(
    snapshot: &signal::Shared<ServerSnapshot>,
    job_id: &str,
    report: crate::ipc::process_pool::JobReport,
) {
    use crate::ipc::process_pool::JobReport;
    use lk_agents_abi::worker::ipc::JobStatus;
    let job_id = job_id.to_owned();
    let command = match report {
        JobReport::Status(status) => {
            let status = match status {
                JobStatus::Running => proto::JobStatus::JsRunning,
                JobStatus::Failed => proto::JobStatus::JsFailed,
                JobStatus::Success => proto::JobStatus::JsSuccess,
            };
            WorkerCommand::JobStatus { job_id: job_id.clone(), status }
        }
        JobReport::Thread(thread) => {
            WorkerCommand::ResolvedThread { job_id: job_id.clone(), thread }
        }
    };
    let worker = snapshot.with(|snapshot| snapshot.worker.clone());
    if let Some(worker) = worker
        && worker.send(command).is_err()
    {
        log::error!(target: lk_agents_abi::LOG_TARGET, job_id = job_id.as_str(); "worker job report admission failed");
    }
}

/// A listener bound at `address`, and the URL it is reached at from this host.
async fn bind(address: &Bind) -> Result<(TcpListener, String), ServerError> {
    let (listener, port) = bind_listener(&address.host, address.port).await?;
    let host = match address.host.as_str() {
        "" | "0.0.0.0" => "127.0.0.1".to_owned(),
        "::" | "[::]" => "[::1]".to_owned(),
        host if host.contains(':') && !host.starts_with('[') => format!("[{host}]"),
        host => host.to_owned(),
    };
    Ok((listener, format!("http://{host}:{port}")))
}

async fn wait_outcome(outcome: &Outcome) -> Result<(), ServerError> {
    outcome.wait().await.map_err(|error| ServerError(error.to_string()))?
}

async fn wait_drain_outcome(outcome: &Outcome<DrainError>) -> Result<(), DrainError> {
    outcome.wait().await.map_err(|_| DrainError::OutcomeUnavailable)?
}

async fn pending_drain(
    drain: &mut Option<BoxFuture<'static, Result<(), DrainError>>>,
) -> Result<(), DrainError> {
    match drain {
        Some(drain) => drain.await,
        None => std::future::pending().await,
    }
}

async fn pending_notification(
    notification: &mut Option<StartedNotification<'_>>,
) -> Result<(), HostError> {
    match notification {
        Some((started, _)) => started.await,
        None => std::future::pending().await,
    }
}

async fn pending_worker(
    worker: &mut Option<OwnedTask<Result<(), ServerError>>>,
) -> Result<Result<(), ServerError>, TaskError> {
    match worker {
        Some(worker) => worker.await,
        None => std::future::pending().await,
    }
}

#[derive(Default)]
struct Resources {
    /// The CPU discovery, when the idle process count is not configured.
    setup: Option<lk_agents_net::blocking_io::Job<Option<f32>>>,
    worker: Option<WorkerClient>,
    connection: Option<OwnedTask<Result<(), ServerError>>>,
    load: Option<OwnedTask<Result<(), ServerError>>>,
    public: Option<OwnedTask<Result<(), ServerError>>>,
    health: Option<OwnedTask<Result<(), ServerError>>>,
    metrics: Option<OwnedTask<Result<(), ServerError>>>,
    /// What the job threads read as the server's settings, until the processes are closed.
    server_settings: Option<lk_agents_net::env::ServerSettings>,
}

impl Resources {
    fn close(
        self,
        host: ServerCallbacks,
    ) -> FuturesUnordered<BoxFuture<'static, (ServerResource, Result<(), ServerError>)>> {
        let closing = FuturesUnordered::new();
        let settings = self.server_settings;
        // The connection stays up until the job processes are closed: a job's shutdown can still
        // ask it for tokens (token mode). It takes no new job meanwhile.
        let (processes_closed, pool_closed) = oneshot::channel::<()>();
        if let Some(worker) = &self.worker
            && worker.send(WorkerCommand::Drain { timeout: Some(Duration::ZERO) }).is_err()
        {
            log::debug!(target: lk_agents_abi::LOG_TARGET, "the worker stopped before the server closed");
        }
        closing.push(
            async move {
                host.close_pool().await;
                drop(settings);
                // The receiver goes only with the whole close.
                let _ = processes_closed.send(());
                (ServerResource::Processes, Ok(()))
            }
            .boxed(),
        );
        closing.push(
            async move {
                let result = match self.setup {
                    Some(setup) => setup.await.map(drop).map_err(|e| ServerError(e.to_string())),
                    None => Ok(()),
                };
                (ServerResource::Setup, result)
            }
            .boxed(),
        );
        let worker = self.worker;
        let close_admission = async move {
            match pool_closed.await {
                Ok(()) | Err(_) => {}
            }
            let Some(worker) = worker else { return Ok(()) };
            worker.send(WorkerCommand::Close).map_err(|_| {
                let finished = worker.snapshot().finished;
                ServerError(finished.unwrap_or_else(|| "worker close admission failed".into()))
            })
        };
        let mut close_admission = Some(close_admission.boxed());
        for (resource, task) in [
            (ServerResource::Worker, self.connection),
            (ServerResource::Load, self.load),
            (ServerResource::Public, self.public),
            (ServerResource::Health, self.health),
            (ServerResource::Metrics, self.metrics),
        ] {
            let admission =
                if resource == ServerResource::Worker { close_admission.take() } else { None };
            if resource == ServerResource::Load
                && let Some(task) = &task
            {
                task.cancel();
            }
            closing.push(
                async move {
                    let admission = match admission {
                        Some(admission) => admission.await,
                        None => Ok(()),
                    };
                    let result = match task {
                        Some(task) => match task.await {
                            Ok(result) => result,
                            Err(TaskError::Cancelled) if resource == ServerResource::Load => Ok(()),
                            Err(error) => Err(error.into()),
                        },
                        None => Ok(()),
                    };
                    (resource, admission.and(result))
                }
                .boxed(),
            );
        }
        closing
    }
}

#[cfg(test)]
#[path = "server_tests.rs"]
mod tests;
