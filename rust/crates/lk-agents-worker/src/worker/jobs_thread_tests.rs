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
    rig.accept("a").await;
    rig.peer.send(Ok(assignment_message("a"))).unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    let thread_id = shortuuid("AT_");
    rig.handle.send(resolved(&thread_id, Some("voice"))).unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    while let Ok(message) = rig.sent.try_recv() {
        assert!(!matches!(message.message, Some(Sent::UpdateJob(_))), "sent before the receipt");
    }

    rig.launches.add_permits(1);
    let update = next_update(&mut rig.sent).await;
    assert_eq!(update.status, protocol::JobStatus::JsRunning as i32);
    assert_eq!(update.thread_id, thread_id);
    assert_eq!(update.thread_session_channel, protocol::ThreadSessionChannel::TscVoice as i32);
    close(rig, task).await;
}

// Catches: a telemetry channel sent under another protocol channel, or a name the protocol has
// no channel for sent as one.
#[test]
fn the_protocol_channel_follows_the_telemetry_channel_name() {
    use protocol::ThreadSessionChannel as Channel;
    for (name, channel) in [
        (Some("voice"), Channel::TscVoice),
        (Some("chat"), Channel::TscChat),
        (Some("phone"), Channel::TscPhone),
        (Some("sms"), Channel::TscSms),
        (Some("a2a"), Channel::TscA2a),
        (Some("whatsapp"), Channel::TscUnspecified),
        (Some("unspecified"), Channel::TscUnspecified),
        (None, Channel::TscUnspecified),
    ] {
        assert_eq!(session_channel(name), channel, "{name:?}");
    }
}
