use super::*;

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
    // A replay on the same connection must not revive the cancelled launch.
    rig.peer.send(Ok(assignment_message("stop"))).unwrap();
    until_sent(&mut rig.sent, |m| job_status(m, "stop") == Some(JobStatus::JsFailed)).await;
    assert_eq!(rig.started.recv().await, Some("terminate"));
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
    close(rig, task).await;
}
