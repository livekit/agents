//! The text session's driver reads every report of the callbacks it owns.

use std::any::Any;

use super::*;
use lk_agents_abi::{Launch, OwnedTask, Spawner, TaskControl};
use lk_agents_runtime::net::clock::SimClock;
use lk_agents_runtime::net::task::{TokioSpawner, launch};

/// Runs a host callback only while its owner waits for its end, so it reports and ends after the
/// owner's look at the reports.
struct RunsWhenAwaited;

impl TaskControl for RunsWhenAwaited {
    fn cancel(&self) {}
    fn is_finished(&self) -> bool {
        false
    }
}

impl Spawner for RunsWhenAwaited {
    fn launch(&self, task: Launch) -> OwnedTask<Box<dyn Any + Send>> {
        if !task.site.file().ends_with("host/mod.rs") {
            return TokioSpawner::current().launch(task);
        }
        let (run, owned) = launch(task);
        let run = Mutex::new(run);
        let mut owned = Mutex::new(owned);
        let mut ran = false;
        let output = std::future::poll_fn(move |cx| {
            ran = ran || run.lock().as_mut().poll(cx).is_ready();
            std::pin::Pin::new(owned.get_mut()).poll(cx)
        });
        OwnedTask::new(Arc::new(Self), Box::pin(output))
    }
}

/// A callback that reports and ends between two looks of the driver keeps its report: the
/// session used to drop the running invocation as idle and never end.
#[tokio::test(start_paused = true)]
async fn a_callback_that_ends_unseen_keeps_its_report() {
    let mut env = environment(Arc::new(SimClock::new()), Vec::new());
    Arc::get_mut(&mut env).expect("a new environment").process.spawner =
        || Ok(Arc::new(RunsWhenAwaited));
    env.clone().session(None).await;
    let recording = env.recording.lock();
    let run = &recording.runs[0];
    assert!(run.cancelled.is_none(), "the session waited for a lost report");
    assert!(run.terminal_ms.is_some() && run.exited_ms.is_some());
}
