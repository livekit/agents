use super::*;
use crate::ipc::pool::tests::job;
use crate::server::host::JobPool;
use lk_agents_abi::worker::ipc_host::JobLauncher;
use lk_agents_net::signal;

struct GatedLaunchers {
    creating: signal::Producer<Option<()>>,
    release: signal::Cell<Option<()>>,
}

impl JobLaunchers for GatedLaunchers {
    fn create(&self, _: &telemetry::Cx) -> BoxFuture<'_, Result<Arc<dyn JobLauncher>, HostError>> {
        Box::pin(async {
            self.creating.set(Some(()));
            self.release.wait().await.unwrap();
            Err("no process created".into())
        })
    }
}

// A launch on a separate task can still take a process after the worker drops its future.
#[tokio::test(start_paused = true)]
async fn dropping_a_server_launch_releases_its_reservation_before_the_next_poll() {
    let (creating, started) = signal::once();
    let (release, released) = signal::once();
    let pool = ProcessPool::observed(
        &ProcessEnv::current_runtime(),
        Arc::new(GatedLaunchers { creating, release: released }),
        0,
        JobRunnerOptions {
            thread: false,
            initialize_timeout: 10.0,
            close_timeout: 5.0,
            memory_warn_mb: 0.0,
            memory_limit_mb: 0.0,
            ping_interval: 2.5,
            ping_timeout: 90.0,
            high_ping_threshold: 0.5,
            http_proxy: None,
            asyncio_debug: false,
        },
        CallContext::default(),
        None,
        None,
    )
    .unwrap();
    pool.start().await.unwrap();
    let mut launch = pool.launch(job("waiting"));
    tokio::select! {
        result = started.wait() => result.unwrap(),
        result = &mut launch => panic!("launch completed before process creation: {result:?}"),
    }
    assert_eq!(pool.pool.jobs_waiting(), 1);
    drop(launch);
    assert_eq!(pool.pool.jobs_waiting(), 0);
    release.resolve(());
    pool.close().await;
}
