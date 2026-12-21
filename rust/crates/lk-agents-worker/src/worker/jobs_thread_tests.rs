use super::*;

fn resolved(thread_id: &str, channel: Option<&str>) -> WorkerCommand {
    let thread =
        ResolvedThread { thread_id: thread_id.into(), channel: channel.map(str::to_owned) };
    WorkerCommand::ResolvedThread { job_id: "a".into(), thread }
}

/// The next update of job `a` on the wire.
async fn next_update(
    sent: &mut UnboundedReceiver<protocol::WorkerMessage>,
) -> protocol::UpdateJobStatus {
    let message =
        until_sent(sent, |m| matches!(&m.message, Some(Sent::UpdateJob(u)) if u.job_id == "a"))
            .await;
    let Some(Sent::UpdateJob(update)) = message.message else { unreachable!() };
    update
}

// The dispatch names no thread and the job resolves one, then another. Catches a thread the
// server never hears, one sent with a status other than the job's, a missing channel, and a
// thread repeated on the job's later status updates.
#[tokio::test(start_paused = true)]
async fn a_running_job_tells_the_server_each_thread_it_resolves() {
    let (mut rig, task) = running(runtime_rig(), 0);
    rig.launch("a").await;
    let (first, second) = (shortuuid("AT_"), shortuuid("AT_"));

    rig.handle.send(resolved(&first, Some("voice"))).unwrap();
    let update = next_update(&mut rig.sent).await;
    assert_eq!(update.status, protocol::JobStatus::JsRunning as i32);
    assert_eq!(update.thread_id, first);
    assert_eq!(update.thread_session_channel, protocol::ThreadSessionChannel::TscVoice as i32);
    assert_eq!(update.error, "");

    rig.handle.send(resolved(&second, None)).unwrap();
    let update = next_update(&mut rig.sent).await;
    assert_eq!(update.status, protocol::JobStatus::JsRunning as i32);
    assert_eq!(update.thread_id, second);
    assert_eq!(
        update.thread_session_channel,
        protocol::ThreadSessionChannel::TscUnspecified as i32
    );

    let status = protocol::JobStatus::JsSuccess;
    rig.handle.send(WorkerCommand::JobStatus { job_id: "a".into(), status }).unwrap();
    let update = next_update(&mut rig.sent).await;
    assert_eq!(update.status, status as i32);
    assert_eq!(update.thread_id, "");
    assert_eq!(
        update.thread_session_channel,
        protocol::ThreadSessionChannel::TscUnspecified as i32
    );
    close(rig, task).await;
}

// Catches: an ID the server would refuse (a placeholder, an empty one) sent as the job's thread,
// and a thread sent for a job that ended or that this worker never held.
#[tokio::test(start_paused = true)]
async fn only_a_thread_id_of_a_running_job_reaches_the_server() {
    let (mut rig, task) = running(runtime_rig(), 0);
    rig.launch("a").await;
    for refused in ["AT_refused", "", "unknown"] {
        rig.handle.send(resolved(refused, Some("voice"))).unwrap();
    }
    let thread = ResolvedThread { thread_id: shortuuid("AT_"), channel: Some("voice".into()) };
    rig.handle
        .send(WorkerCommand::ResolvedThread { job_id: "other".into(), thread: thread.clone() })
        .unwrap();
    let status = protocol::JobStatus::JsSuccess;
    rig.handle.send(WorkerCommand::JobStatus { job_id: "a".into(), status }).unwrap();
    let update = next_update(&mut rig.sent).await;
    assert_eq!((update.status, update.thread_id.as_str()), (status as i32, ""));

    // The ended job's thread is dropped: the next update on the wire is another job's.
    rig.handle.send(WorkerCommand::ResolvedThread { job_id: "a".into(), thread }).unwrap();
    rig.launch("b").await;
    let status = protocol::JobStatus::JsRunning;
    rig.handle.send(WorkerCommand::JobStatus { job_id: "b".into(), status }).unwrap();
    let message =
        until_sent(&mut rig.sent, |m| matches!(m.message, Some(Sent::UpdateJob(_)))).await;
    let Some(Sent::UpdateJob(update)) = message.message else { unreachable!() };
    assert_eq!((update.job_id.as_str(), update.thread_id.as_str()), ("b", ""));
    close(rig, task).await;
}

// The job resolves its thread while the worker still waits for the launch receipt. Catches the
// thread lost, or sent before the worker holds the job.
#[tokio::test(start_paused = true)]
async fn a_thread_resolved_before_the_launch_receipt_is_sent_once_the_job_is_held() {
    let (mut rig, task) = running(runtime_rig(), 0);
    rig.launch("b").await;
    rig.accept("a").await;
    rig.peer.send(Ok(assignment_message("a"))).unwrap();
    while rig.started.recv().await != Some("launch") {}
    let thread_id = shortuuid("AT_");
    rig.handle.send(resolved(&thread_id, Some("voice"))).unwrap();
    // Commands are handled in order: once another job's later update is on the wire, the worker
    // has handled the report, and no update of the launching job came before it.
    let status = protocol::JobStatus::JsRunning;
    rig.handle.send(WorkerCommand::JobStatus { job_id: "b".into(), status }).unwrap();
    let message =
        until_sent(&mut rig.sent, |m| matches!(m.message, Some(Sent::UpdateJob(_)))).await;
    let Some(Sent::UpdateJob(update)) = message.message else { unreachable!() };
    assert_eq!(update.job_id, "b", "sent before the receipt");

    rig.launches.add_permits(1);
    let update = next_update(&mut rig.sent).await;
    assert_eq!(update.status, protocol::JobStatus::JsRunning as i32);
    assert_eq!(update.thread_id, thread_id);
    assert_eq!(update.thread_session_channel, protocol::ThreadSessionChannel::TscVoice as i32);
    close(rig, task).await;
}

// The connection drops, a job resolves its thread, and the worker registers again. Catches the
// report lost with what was queued for the dropped connection.
#[tokio::test(start_paused = true)]
async fn a_thread_resolved_while_disconnected_reaches_the_server_after_the_worker_reconnects() {
    let (mut rig, task) = running(runtime_rig_with_retry(1), 0);
    rig.launch("a").await;
    let thread_id = shortuuid("AT_");

    rig.peer.send(Err(TransportError::Failed("lost".into()))).unwrap();
    rig.handle.send(resolved(&thread_id, Some("voice"))).unwrap();
    let _next = rig.next_peer();
    // Only an update after the new registration counts: one sent on the lost connection is
    // not what the server keeps hearing for.
    until_sent(&mut rig.sent, |m| matches!(m.message, Some(Sent::Register(_)))).await;

    let update = next_update(&mut rig.sent).await;
    assert_eq!(update.status, protocol::JobStatus::JsRunning as i32);
    assert_eq!(update.thread_id, thread_id);
    assert_eq!(update.thread_session_channel, protocol::ThreadSessionChannel::TscVoice as i32);
    close(rig, task).await;
}
