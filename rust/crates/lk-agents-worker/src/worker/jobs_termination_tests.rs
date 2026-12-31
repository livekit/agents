use super::*;
use lk_agents_net::signal;

// Catches a termination lost while an assigned job waits for its process.
#[tokio::test(start_paused = true)]
async fn termination_cancels_only_the_matching_launch() {
    let (mut rig, task) = running(runtime_rig(), 0);
    for id in ["stop", "keep"] {
        rig.accept(id).await;
        assert_eq!(rig.started.recv().await, Some("decision"));
        if id == "keep" {
            // Before assignment the worker does not hold this job.
            rig.peer.send(Ok(termination_message(id))).unwrap();
        }
        rig.peer.send(Ok(assignment_message(id))).unwrap();
        assert_eq!(rig.started.recv().await, Some("launch"));
    }
    rig.peer.send(Ok(termination_message("stop"))).unwrap();
    until_sent(&mut rig.sent, |m| job_status(m, "stop") == Some(JobStatus::JsFailed)).await;
    let (id, cleanup) = rig.cancellations.recv().await.unwrap();
    assert_eq!(id, "stop");
    cleanup.send(Ok(LaunchCleanup::Finished)).unwrap();
    // A replay on the same connection must not revive the cancelled launch.
    rig.peer.send(Ok(assignment_message("stop"))).unwrap();
    until_sent(&mut rig.sent, |m| job_status(m, "stop") == Some(JobStatus::JsFailed)).await;
    assert!(rig.cancellations.try_recv().is_err());
    rig.launches.add_permits(2);
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(rig.handle.snapshot().active_jobs, 1);
    assert_eq!(rig.launches.available_permits(), 1);
    close(rig, task).await;
}

// A late termination must not replace a completed child's status with launch failure.
#[tokio::test(start_paused = true)]
async fn termination_preserves_completion_before_the_launch_receipt() {
    let (mut rig, task) = running(runtime_rig(), 0);
    rig.accept("done").await;
    rig.peer.send(Ok(assignment_message("done"))).unwrap();
    assert_eq!(rig.started.recv().await, Some("decision"));
    assert_eq!(rig.started.recv().await, Some("launch"));
    rig.handle
        .send(WorkerCommand::JobStatus { job_id: "done".into(), status: JobStatus::JsSuccess })
        .unwrap();
    tokio::time::sleep(Duration::from_millis(1)).await;
    rig.peer.send(Ok(termination_message("done"))).unwrap();
    tokio::time::sleep(Duration::from_millis(1)).await;
    rig.launches.add_permits(1);
    until_sent(&mut rig.sent, |m| job_status(m, "done") == Some(JobStatus::JsSuccess)).await;
    assert!(rig.started.try_recv().is_err());
    assert!(rig.cancellations.try_recv().is_err());
    close(rig, task).await;
}

#[tokio::test(start_paused = true)]
async fn drain_waits_for_cancelled_launch_cleanup() {
    let (mut rig, task) = running(runtime_rig(), 0);
    rig.accept("last").await;
    rig.peer.send(Ok(assignment_message("last"))).unwrap();
    assert_eq!(rig.started.recv().await, Some("decision"));
    assert_eq!(rig.started.recv().await, Some("launch"));
    rig.handle.send(WorkerCommand::Drain { timeout: None }).unwrap();
    until_sent(&mut rig.sent, |m| status(m).is_some_and(|s| s.draining)).await;
    rig.peer.send(Ok(termination_message("last"))).unwrap();
    let (_, cleanup) = rig.cancellations.recv().await.unwrap();
    assert_eq!(rig.handle.snapshot().drain_outcome, None);
    until_sent(&mut rig.sent, |m| job_status(m, "last") == Some(JobStatus::JsFailed)).await;
    rig.peer.send(Ok(assignment_message("last"))).unwrap();
    until_sent(&mut rig.sent, |m| job_status(m, "last") == Some(JobStatus::JsFailed)).await;
    assert_eq!(rig.handle.snapshot().drain_outcome, None);
    cleanup.send(Ok(LaunchCleanup::Finished)).unwrap();
    rig.handle.drain(None).await.unwrap();
    close(rig, task).await;
}

#[tokio::test(start_paused = true)]
async fn failed_launch_cleanup_cannot_report_a_successful_drain() {
    let (mut rig, task) = running(runtime_rig(), 0);
    rig.accept("last").await;
    rig.peer.send(Ok(assignment_message("last"))).unwrap();
    assert_eq!(rig.started.recv().await, Some("decision"));
    assert_eq!(rig.started.recv().await, Some("launch"));
    rig.peer.send(Ok(termination_message("last"))).unwrap();
    let (_, cleanup) = rig.cancellations.recv().await.unwrap();
    cleanup.send(Err(HostError::new("termination failed"))).unwrap();
    assert_eq!(rig.handle.drain(Some(Duration::from_secs(1))).await, Err(DrainError::TimedOut));
    close(rig, task).await;
}

async fn overdue_child(rig: &mut Rig, id: &str) -> signal::Producer<bool> {
    rig.accept(id).await;
    rig.peer.send(Ok(assignment_message(id))).unwrap();
    assert_eq!(rig.started.recv().await, Some("decision"));
    assert_eq!(rig.started.recv().await, Some("launch"));
    rig.peer.send(Ok(termination_message(id))).unwrap();
    let (_, cleanup) = rig.cancellations.recv().await.unwrap();
    let (receipt, reaped) = signal::signal(false);
    cleanup.send(Ok(LaunchCleanup::TimedOut { reaped })).unwrap();
    // Wait until the worker has handled the timeout before delivering the late receipt.
    wait_for_snapshot(&rig.handle, |snapshot| snapshot.reserved_slots == 0).await;
    receipt
}

#[tokio::test(start_paused = true)]
async fn late_reaping_before_drain_clears_the_cleanup_timeout() {
    let (mut rig, task) = running(runtime_rig(), 0);
    overdue_child(&mut rig, "late").await.finish(true);
    assert_eq!(rig.handle.drain(None).await, Ok(()));
    close(rig, task).await;
}

#[tokio::test(start_paused = true)]
async fn one_late_receipt_does_not_clear_another_childs_timeout() {
    let (mut rig, task) = running(runtime_rig(), 0);
    let first = overdue_child(&mut rig, "first").await;
    let second = overdue_child(&mut rig, "second").await;
    first.finish(true);
    let result = tokio::time::timeout(Duration::from_secs(1), rig.handle.drain(None)).await;
    assert_eq!(result.unwrap(), Err(DrainError::TimedOut));
    second.finish(true);
    assert_eq!(rig.handle.drain(None).await, Err(DrainError::TimedOut));
    close(rig, task).await;
}
