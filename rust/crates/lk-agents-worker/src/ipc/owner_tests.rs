use super::*;
use std::any::Any;
use std::time::Duration;

use lk_agents_abi::BoxFuture;
use lk_agents_abi::worker::ipc_host::JobSupervisor as _;

use crate::ipc::Channel;
use crate::ipc::pool::tests::job;
use crate::ipc::wire::{ToChild, ToParent};

/// How the scripted child ends.
#[derive(Clone)]
enum Child {
    /// It shuts down when asked.
    Obedient,
    /// It vanishes once it took its job, without saying it is shutting down.
    Vanishes,
    /// It shuts down when asked, but the host drops its launch without reporting the return.
    Unreported,
    /// It receives StartJob but exits without acknowledging it.
    HoldStart(Arc<signal::Producer<Option<()>>>, signal::Cell<Option<()>>),
}

/// Starts a job thread the script answers for, and records its completions.
struct Launcher {
    child: Child,
    completions: Mutex<Vec<JobCompletion>>,
    /// The host's completion handler panics.
    panics: bool,
}

impl JobLauncher for Launcher {
    fn launch<'a>(
        &'a self,
        _: &telemetry::Cx,
        _: &'a CallContext,
        endpoint: i64,
        launch: Arc<dyn LaunchReport>,
    ) -> BoxFuture<'a, Result<(), HostError>> {
        let child = self.child.clone();
        Box::pin(async move {
            tokio::spawn(serve(endpoint, launch, child));
            Ok(())
        })
    }

    fn completed<'a>(
        &'a self,
        _: &telemetry::Cx,
        _: &'a CallContext,
        completion: JobCompletion,
    ) -> BoxFuture<'a, Result<(), HostError>> {
        self.completions.lock().push(completion);
        let panics = self.panics;
        Box::pin(async move {
            assert!(!panics, "the host's completion handler panicked");
            Ok(())
        })
    }
}

async fn serve(endpoint: i64, launch: Arc<dyn LaunchReport>, child: Child) {
    let channel = Channel::<ToParent, ToChild>::from_endpoint(endpoint, &crate::test_rt()).unwrap();
    while let Ok(message) = channel.recv().await {
        let reply = match message {
            ToChild::Hello(_) => ToParent::Ready { error: None },
            ToChild::Ping { sent_ms } => ToParent::Pong { sent_ms },
            ToChild::StartJob { request_id, .. } => {
                if let Child::HoldStart(started, release) = &child {
                    started.set(Some(()));
                    release.wait().await.unwrap();
                    break;
                }
                channel.send(ToParent::JobAccepted { request_id, error: None }).await.unwrap();
                if matches!(child, Child::Vanishes) {
                    break;
                }
                continue;
            }
            ToChild::JobToken { .. } => continue,
            ToChild::Shutdown { .. } => {
                channel.send(ToParent::ShutdownAck).await.unwrap();
                channel.send(ToParent::ShuttingDown).await.unwrap();
                channel.send(ToParent::Exiting { reason: "asked".into() }).await.unwrap();
                break;
            }
        };
        channel.send(reply).await.unwrap();
    }
    channel.close().await;
    if matches!(child, Child::Unreported) {
        return;
    }
    let launch: Arc<dyn Any + Send + Sync> = launch;
    let launch = launch.downcast::<ThreadLaunch>().unwrap();
    ipc_host::ThreadLaunch::thread_exited(&*launch);
}

fn thread(child: Child) -> (JobSupervisor, Arc<Launcher>) {
    thread_with(child, false)
}

fn thread_with(child: Child, panics: bool) -> (JobSupervisor, Arc<Launcher>) {
    let launcher = Arc::new(Launcher { child, completions: Mutex::new(Vec::new()), panics });
    let options = thread_options();
    let env = ProcessEnv::current_runtime();
    let sup = JobSupervisor::new(&env, launcher.clone(), options, CallContext::default()).unwrap();
    (sup, launcher)
}

async fn within<T>(work: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(10), work).await.expect("the step did not settle")
}

// Catches: status, running job and exit code not following the job (None, then RUNNING, then
// SUCCESS once the supervision is over), a second job accepted, or the completion reported twice.
#[tokio::test(flavor = "multi_thread")]
async fn a_job_thread_reports_its_job_from_launch_to_a_clean_end() {
    let (sup, launcher) = thread(Child::Obedient);
    assert!(sup.thread() && sup.id().starts_with("THEXEC_"));
    assert!(!sup.started() && sup.status().is_none() && sup.running_job().is_none());
    within(sup.start()).await.unwrap();
    assert!(within(sup.start()).await.is_err(), "a second start launched a second runner");
    within(sup.initialize()).await.unwrap();
    assert!(sup.initialized() && sup.initialize_time().is_some());
    within(sup.launch_job(job("j1"), CallContext::default(), telemetry::Cx::NONE)).await.unwrap();
    assert_eq!(sup.status(), Some(JobStatus::Running));
    assert_eq!(sup.running_job().map(|info| info.job.id), Some("j1".into()));
    let second = within(sup.launch_job(job("j2"), CallContext::default(), telemetry::Cx::NONE));
    assert!(second.await.is_err(), "a runner took a second job");
    within(sup.aclose()).await;
    assert!(within(sup.join()).await);
    assert!(sup.closing() && !sup.killed(), "a thread is never killed");
    assert_eq!(sup.status(), Some(JobStatus::Success));
    assert_eq!(sup.exitcode(), Some(0));
    assert_eq!(sup.running_job().map(|info| info.job.id), Some("j1".into()), "kept after the end");
    assert_eq!(launcher.completions.lock().len(), 1);
}

// Catches: a runner whose control channel ended without a shutdown counted a success.
#[tokio::test(flavor = "multi_thread")]
async fn a_runner_that_vanishes_with_its_job_failed() {
    let (sup, _launcher) = thread(Child::Vanishes);
    within(sup.start()).await.unwrap();
    within(sup.initialize()).await.unwrap();
    within(sup.launch_job(job("j1"), CallContext::default(), telemetry::Cx::NONE)).await.unwrap();
    assert!(within(sup.join()).await);
    assert_eq!(sup.status(), Some(JobStatus::Failed));
}

// Catches: a closed supervisor still launching a runner, or join waiting on a runner never
// started.
#[tokio::test(flavor = "multi_thread")]
async fn a_closed_supervisor_starts_nothing() {
    let (sup, launcher) = thread(Child::Obedient);
    within(sup.aclose()).await;
    assert!(sup.closing());
    assert!(within(sup.start()).await.is_err());
    assert!(!sup.started());
    assert!(!within(sup.join()).await);
    assert!(sup.status().is_none() && sup.exitcode().is_none());
    assert!(launcher.completions.lock().is_empty());
}

// Catches: kill() returning before a thread it cannot stop returned.
#[tokio::test(flavor = "multi_thread")]
async fn killing_a_thread_waits_for_its_return() {
    let (sup, _launcher) = thread(Child::Obedient);
    within(sup.start()).await.unwrap();
    within(sup.initialize()).await.unwrap();
    within(sup.kill()).await;
    assert!(within(sup.join()).await);
    assert!(!sup.killed(), "a thread cannot be killed");
    assert!(sup.status().is_none(), "no job ran");
}

// Catches: a thread whose launch the host dropped without reporting its return leaving join
// waiting forever instead of ending the runner as failed.
#[tokio::test(flavor = "multi_thread")]
async fn a_thread_launch_dropped_unreported_ends_as_failed() {
    let (sup, launcher) = thread(Child::Unreported);
    within(sup.start()).await.unwrap();
    within(sup.initialize()).await.unwrap();
    within(sup.launch_job(job("j1"), CallContext::default(), telemetry::Cx::NONE)).await.unwrap();
    within(sup.aclose()).await;
    assert!(within(sup.join()).await);
    assert_eq!(sup.status(), Some(JobStatus::Failed));
    assert_eq!(launcher.completions.lock().len(), 1);
}

// Catches: a panic in the host's completion handler leaving join waiting on a completion
// report that can no longer come.
#[tokio::test(flavor = "multi_thread")]
async fn a_panicking_completion_handler_still_ends_join() {
    let (sup, launcher) = thread_with(Child::Obedient, true);
    within(sup.start()).await.unwrap();
    within(sup.initialize()).await.unwrap();
    within(sup.aclose()).await;
    assert!(!within(sup.join()).await, "the launcher never heard of the run");
    assert_eq!(launcher.completions.lock().len(), 1);
}

fn thread_options() -> JobRunnerOptions {
    JobRunnerOptions {
        thread: true,
        initialize_timeout: 5.0,
        close_timeout: 5.0,
        memory_warn_mb: 0.0,
        memory_limit_mb: 0.0,
        ping_interval: 2.5,
        ping_timeout: 60.0,
        high_ping_threshold: 0.5,
        http_proxy: None,
        asyncio_debug: false,
    }
}

impl ipc_host::JobLaunchers for Child {
    fn create(&self, _: &telemetry::Cx) -> BoxFuture<'_, Result<Arc<dyn JobLauncher>, HostError>> {
        Box::pin(async {
            let launcher = Launcher {
                child: self.clone(),
                completions: Mutex::new(Vec::new()),
                panics: false,
            };
            Ok(Arc::new(launcher) as Arc<dyn JobLauncher>)
        })
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn termination_waits_for_a_child_that_has_not_acknowledged_start() {
    cancel_held_start(false).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn cancellation_reports_incomplete_cleanup_while_the_pool_keeps_the_child() {
    cancel_held_start(true).await;
}

async fn cancel_held_start(miss_deadline: bool) {
    use crate::ipc::process_pool::ProcessPool;
    use crate::server::host::JobPool;

    let (started, received) = signal::once();
    let (release, released) = signal::once();
    let pool = ProcessPool::observed(
        &ProcessEnv::current_runtime(),
        Arc::new(Child::HoldStart(Arc::new(started), released)),
        0,
        JobRunnerOptions {
            close_timeout: if miss_deadline { 0.1 } else { 5.0 },
            ..thread_options()
        },
        CallContext::default(),
        None,
        None,
    )
    .unwrap();
    within(pool.start()).await.unwrap();
    let mut launch = pool.launch(job("held"));
    tokio::select! {
        result = within(received.wait()) => result.unwrap(),
        result = &mut launch => panic!("unexpected launch receipt: {result:?}"),
    }
    drop(launch);
    assert!(pool.job_process("held").is_none());
    let mut termination = pool.cancel_launch("held");
    assert!(futures_util::poll!(&mut termination).is_pending());
    if miss_deadline {
        let crate::LaunchCleanup::TimedOut { reaped } = within(termination).await else {
            panic!("cleanup finished before the child exited");
        };
        assert!(!reaped.get());
        assert_eq!(ipc_host::ProcessPool::processes(&pool).len(), 1);
        release.resolve(());
        within(reaped.wait_for(|done| *done)).await.unwrap();
    } else {
        release.resolve(());
        assert!(matches!(within(termination).await, crate::LaunchCleanup::Finished));
    }
    within(pool.close()).await;
    assert!(ipc_host::ProcessPool::processes(&pool).is_empty());
}
