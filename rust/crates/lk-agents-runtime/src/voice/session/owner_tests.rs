#![allow(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "tests drive tokio's sync primitives directly"
)]
use super::*;
use lk_agents_abi::AudioFrame;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::Notify;

fn owner() -> SessionOwner {
    SessionOwner::new(
        &ProcessEnv::current_runtime(),
        SessionOptions::new(crate::voice::session::tests::option_kwargs(), Default::default()),
    )
}

#[tokio::test]
async fn report_timestamp_uses_the_sessions_audio_clock() {
    let owner = owner();
    let clock = Arc::new(lk_agents_abi::VirtualClock::new());
    let room = crate::room_io::FixedRoom::new(
        None,
        super::super::Timebase::from_virtual(clock.clone()),
        None,
    );
    let session = Arc::new(super::super::tests::unobserved(room, None));
    let session_time = session.time.clone();
    assert!(owner.0.session.set(session).is_ok());
    clock.advance(std::time::Duration::from_secs(7));
    let report = owner.report(Default::default(), SessionLegs::none(), Vec::new(), Vec::new());
    let expected = lk_agents_abi::unix_secs(session_time.wall());
    assert!(
        (report.timestamp - expected).abs() < 1e-6,
        "report {} and audio clock {expected} diverged",
        report.timestamp
    );
}

#[derive(Default)]
struct Recorder {
    finishing: Notify,
    release: Notify,
    calls: AtomicUsize,
    fail: bool,
}

impl AudioRecorder for Recorder {
    fn finish(&self) -> BoxFuture<'_, Result<(), RecordingFailure>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.finishing.notify_one();
            self.release.notified().await;
            if self.fail { Err(RecordingFailure::Overflow("staging bytes")) } else { Ok(()) }
        })
    }
    fn on_input_frame(&self, _: f64, _: &AudioFrame) {}
    fn capture_frame(&self, _: f64, _: &AudioFrame) {}
    fn on_playback_started(&self, _: f64) {}
    fn on_playback_progressed(&self, _: f64, _: f64, _: f64) {}
    fn on_playback_finished(&self, _: f64, _: f64) {}
    fn flush(&self, _: f64) -> Result<(), RecordingFailure> {
        Ok(())
    }
}

#[tokio::test]
async fn cancelled_close_waiter_does_not_abandon_recording_and_late_close_joins() {
    let owner = owner();
    // A reporter probing before recording is attached must not cache an empty outcome.
    owner.finish_recording().await.unwrap();
    let recorder = Arc::new(Recorder::default());
    assert!(owner.0.recorder.set(recorder.clone()).is_ok());
    let waiting = owner.aclose(Some(CloseReason::UserInitiated), false).unwrap();
    recorder.finishing.notified().await;
    drop(waiting);
    owner.shutdown(Some(CloseReason::UserInitiated), false).unwrap();
    let mut rejoined = owner.aclose(Some(CloseReason::JobShutdown), false).unwrap();
    assert!(
        std::future::poll_fn(|cx| std::task::Poll::Ready(rejoined.as_mut().poll(cx).is_pending()))
            .await
    );
    recorder.release.notify_one();
    rejoined.await;
    assert_eq!(recorder.calls.load(Ordering::SeqCst), 1);
    owner.finish_recording().await.unwrap();
    assert_eq!(recorder.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn recording_failure_is_retained_for_reporter_without_failing_close() {
    let owner = owner();
    let recorder = Arc::new(Recorder { fail: true, ..Default::default() });
    assert!(owner.0.recorder.set(recorder.clone()).is_ok());
    let closing = owner.aclose(Some(CloseReason::UserInitiated), false).unwrap();
    recorder.finishing.notified().await;
    recorder.release.notify_one();
    closing.await;
    assert!(matches!(owner.finish_recording().await, Err(RecordingFailure::Overflow(_))));
    assert_eq!(recorder.calls.load(Ordering::SeqCst), 1);
}

#[derive(Default)]
struct FailingHost {
    preparing: Notify,
    release: Notify,
    prepared: AtomicUsize,
    closed: AtomicUsize,
}

impl SessionHost for FailingHost {
    fn session(&self) -> Result<HostRef, HostError> {
        panic!("a session that never prepared joins no job")
    }
    fn prepare(
        &self,
        _cx: &lk_agents_abi::telemetry::Cx,
    ) -> BoxFuture<'_, Result<Arc<dyn SessionBindingsPort>, HostError>> {
        Box::pin(async move {
            self.prepared.fetch_add(1, Ordering::SeqCst);
            self.preparing.notify_one();
            self.release.notified().await;
            Err(HostError::new("toolset initialization failed"))
        })
    }
    fn started(&self, _cx: &lk_agents_abi::telemetry::Cx) -> BoxFuture<'_, Result<(), HostError>> {
        Box::pin(async { panic!("failed startup must not announce success") })
    }
    fn closed(&self, _cx: &lk_agents_abi::telemetry::Cx) -> BoxFuture<'_, Result<(), HostError>> {
        Box::pin(async move {
            self.closed.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
    }
    fn bind_providers(
        &self,
        _providers: std::collections::BTreeMap<String, Option<HostRef>>,
    ) -> Result<lk_agents_abi::voice::session_owner::ProviderBindings, HostError> {
        panic!("a session that is not running binds no provider")
    }
}

// Catches: a provider update binding host legs while the session is still opening, before the
// voice loop it would install them on exists.
#[tokio::test]
async fn option_updates_while_the_session_opens_stay_on_the_options() {
    let owner = owner();
    let host = Arc::new(FailingHost::default());
    let storage = storage().await;
    let opening =
        owner.start(storage, host.clone(), None, lk_agents_abi::telemetry::Cx::NONE).unwrap();
    host.preparing.notified().await;
    use Maybe::NotGiven as N;
    owner.update_options(Maybe::Given(None), N, N, N, N, N, N).unwrap();
    let layer = owner.override_options(N, Maybe::Given(None), N, N, N).unwrap();
    owner.release_override(layer).unwrap();
    host.release.notify_one();
    assert!(opening.await.is_err());
}

#[tokio::test]
async fn cancelled_start_waiter_and_concurrent_close_settle_partial_acquisition_once() {
    let owner = owner();
    let host = Arc::new(FailingHost::default());
    let storage = storage().await;
    let waiting = owner
        .start(storage.clone(), host.clone(), None, lk_agents_abi::telemetry::Cx::NONE)
        .unwrap();
    host.preparing.notified().await;
    drop(waiting);
    let other = owner
        .start(storage.clone(), host.clone(), None, lk_agents_abi::telemetry::Cx::NONE)
        .unwrap();
    let mut closing = owner.aclose(Some(CloseReason::JobShutdown), false).unwrap();
    assert!(
        std::future::poll_fn(|cx| std::task::Poll::Ready(closing.as_mut().poll(cx).is_pending()))
            .await
    );
    host.release.notify_one();
    assert_eq!(other.await.unwrap_err().to_string(), "toolset initialization failed");
    closing.await;
    assert_eq!(host.prepared.load(Ordering::SeqCst), 1);
    assert_eq!(host.closed.load(Ordering::SeqCst), 1);
    assert!(owner.start(storage, host, None, lk_agents_abi::telemetry::Cx::NONE).is_err());
}

#[tokio::test]
async fn close_before_start_refuses_resource_acquisition() {
    let owner = owner();
    owner.aclose(Some(CloseReason::UserInitiated), false).unwrap().await;
    let host = Arc::new(FailingHost::default());
    let storage = storage().await;
    assert!(owner.start(storage, host.clone(), None, lk_agents_abi::telemetry::Cx::NONE).is_err());
    assert_eq!(host.prepared.load(Ordering::SeqCst), 0);
}

// Catches: a report missing the job's identity, the resolved and recording options, the
// caller's history or events; a session that never ran failing its final report.
#[tokio::test]
async fn the_report_is_the_jobs_with_the_sessions_options() {
    let owner = owner();
    let job = lk_agents_abi::telemetry::report::ReportJob {
        job_id: "AJ_1".into(),
        room_id: "RM_1".into(),
        room: "lobby".into(),
        agent_name: "desk".into(),
        sdk_version: "2.0.0".into(),
    };
    let said = lk_agents_abi::ChatMessage::text(
        "item_1",
        lk_agents_abi::Role::User,
        "hello",
        std::time::UNIX_EPOCH,
    );
    let history = vec![lk_agents_abi::ChatItem::Message(said)];
    let events = vec![serde_json::json!({"type": "close", "reason": "user_initiated"})];
    let legs = SessionLegs::none();
    let report = owner.report(job.clone(), legs, events.clone(), history.clone());
    assert_eq!(
        (report.job_id.as_str(), report.room_id.as_str(), report.room.as_str()),
        ("AJ_1", "RM_1", "lobby")
    );
    assert_eq!((report.agent_name.as_str(), report.sdk_version.as_str()), ("desk", "2.0.0"));
    assert_eq!((report.chat_history, report.events), (history, events.clone()));
    assert!(report.turns.is_empty() && report.duration.is_none() && report.timestamp > 0.0);
    let resolved = serde_json::to_value(owner.resolved_options(legs)).unwrap();
    let options = report.options.as_object().unwrap();
    assert_eq!(options.len(), resolved.as_object().unwrap().len() + 1);
    assert_eq!(options["recording_options"]["audio"], false);
    assert_eq!(options["endpointing"], resolved["endpointing"]);

    let closed = owner.final_report(job, legs, events).unwrap().await;
    assert!(closed.chat_history.is_empty() && closed.job_id == "AJ_1");
}

/// A recording that failed mid-call leaves a truncated Ogg: the report keeps the session and its
/// transcript for upload, and offers no audio. A healthy recording offers its file.
#[tokio::test]
async fn a_failed_recording_uploads_the_transcript_without_the_audio() {
    use lk_agents_media::pool::{MediaPool, MediaPoolLimits};
    use lk_agents_media::recorder::{OggOpusEncoder, RecordingLimits};
    struct Pcm;
    impl OggOpusEncoder for Pcm {
        fn push(&mut self, pcm: &[i16]) -> lk_agents_media::Result<Vec<u8>> {
            Ok(lk_agents_media::pcm_bytes(pcm))
        }
        fn finish(self) -> lk_agents_media::Result<Vec<u8>> {
            Ok(Vec::new())
        }
    }
    struct Disk {
        full: bool,
    }
    impl std::io::Write for Disk {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if self.full {
                return Err(std::io::Error::new(std::io::ErrorKind::StorageFull, "file too large"));
            }
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let limits = MediaPoolLimits {
        total: 3,
        decoders: 1,
        recordings: 2,
        images: 1,
        formatting: 1,
        eot_models: 1,
        vad_models: 1,
    };
    let media_pool = MediaPool::new(limits).unwrap();
    let options = RecordingOptions { audio: true, transcript: true, ..Default::default() };
    let job = lk_agents_abi::telemetry::report::ReportJob {
        job_id: "AJ_1".into(),
        room_id: "RM_1".into(),
        room: "lobby".into(),
        agent_name: "desk".into(),
        sdk_version: "2.0.0".into(),
    };
    let said = lk_agents_abi::ChatMessage::text(
        "item_1",
        lk_agents_abi::Role::User,
        "hi",
        std::time::UNIX_EPOCH,
    );
    let history = vec![lk_agents_abi::ChatItem::Message(said)];
    for full in [false, true] {
        let owner = owner();
        let recorder = SessionRecorder::open_with(
            &media_pool,
            48_000,
            Some(1000.0),
            RecordingLimits::default(),
            move || Ok((Pcm, Disk { full })),
        )
        .await
        .unwrap();
        let frame = AudioFrame::new(lk_agents_media::pcm_bytes(&[1000; 480]), 48_000, 1, 480);
        recorder.on_input_frame(1000.01, &frame);
        assert_eq!(recorder.flush(1000.01).await.is_err(), full, "the write fails mid-call");
        assert!(owner.0.audio.set(("/recordings/AJ_1/audio.ogg".into(), recorder)).is_ok());
        assert!(owner.0.recording_options.set(options).is_ok());

        let report = owner.report(job.clone(), SessionLegs::none(), Vec::new(), history.clone());
        let upload = lk_agents_core::telemetry::report::upload(
            &report,
            &options,
            false,
            &lk_agents_abi::telemetry::report::CloudAgent::default(),
        )
        .expect("the report is uploaded");
        assert!(upload.chat_history.is_some_and(|json| json.contains("hi")), "with its transcript");
        let audio = (!full).then(|| "/recordings/AJ_1/audio.ogg".to_owned());
        assert_eq!(upload.audio_path, audio, "a failed recording's file is not offered");
        assert_eq!(report.audio_recording_path, audio);
    }
}

/// A started session's report carries its elapsed duration with audio recording off. https://github.com/livekit/agents/pull/8083
#[tokio::test]
#[ignore = "https://github.com/livekit/agents/pull/8083 reproduces: report duration is derived from the recording start only"]
async fn report_duration_without_recording_tracks_session_time() {
    let owner = owner();
    let started_at = lk_agents_abi::unix_secs(owner.0.env.clock.wall()) - 30.0;
    assert!(owner.0.started_at.set(started_at).is_ok());
    let job = lk_agents_abi::telemetry::report::ReportJob {
        job_id: "AJ_1".into(),
        room_id: "RM_1".into(),
        room: "lobby".into(),
        agent_name: "desk".into(),
        sdk_version: "2.0.0".into(),
    };
    let report = owner.report(job, SessionLegs::none(), Vec::new(), Vec::new());
    assert!(report.audio_recording_started_at.is_none(), "recording is off");
    let duration = report.duration.expect("a started session's report has a duration");
    assert!((duration - (report.timestamp - started_at)).abs() < 1e-6, "{duration}");
}

/// Holds no host payloads.
struct Registry;

impl lk_agents_abi::errors::RefRegistry for Registry {
    fn release(&self, _id: u64) {}
}

/// A new thread of a local storage in its own directory.
async fn local_thread(env: &ProcessEnv) -> (Arc<lk_agents_storage::storage::Namespace>, String) {
    use lk_agents_abi::storage::Storage as _;
    let directory = std::env::temp_dir().join(lk_agents_net::strings::shortuuid("owner-threads-"));
    let local = lk_agents_abi::storage::LocalStorageOptions {
        directory: Some(directory.display().to_string()),
        project_id: "default".into(),
    };
    let namespace = lk_agents_storage::storage::Namespace::new(
        env,
        Some(local),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let thread = namespace.create_thread(None, None, 0).await.unwrap();
    (Arc::new(namespace), thread.thread_id)
}

/// A call on a new thread of a local storage in its own directory.
async fn storage() -> Arc<SessionStorage> {
    let env = ProcessEnv::current_runtime();
    let (namespace, thread_id) = local_thread(&env).await;
    let partition_key = || "frontdesk".to_owned();
    Arc::new(SessionStorage::new(
        &env,
        Some(namespace),
        Some(thread_id),
        partition_key(),
        partition_key(),
        None,
    ))
}

#[derive(Default)]
struct Records(Mutex<Vec<lk_agents_abi::telemetry::record::Record>>);

impl lk_agents_abi::telemetry::record::RecordSink for Records {
    fn record(&self, record: lk_agents_abi::telemetry::record::Record) {
        self.0.lock().push(record);
    }
}

// Catches: a call given a thread whose partition does not load continuing on a new local thread (a
// silent fork) instead of failing its start with the storage's own error, which the session's
// reserved spans end with.
#[tokio::test]
async fn a_thread_whose_partition_does_not_load_fails_the_start() {
    use lk_agents_abi::storage::{Storage as _, StorageError};
    use lk_agents_abi::telemetry::record::{Record, Status};
    let records = Arc::new(Records::default());
    let base = ProcessEnv::current_runtime();
    let tracer = lk_agents_telemetry::Tracer::new(records.clone(), base.clock.clone(), 5);
    let env = ProcessEnv { tracer, ..base };
    let (namespace, thread_id) = local_thread(&env).await;
    namespace.delete_thread(thread_id.clone()).await.unwrap();
    let partition_key = || "frontdesk".to_owned();
    let storage = SessionStorage::new(
        &env,
        Some(namespace),
        Some(thread_id),
        partition_key(),
        partition_key(),
        None,
    );
    let owner = SessionOwner::new(
        &env,
        SessionOptions::new(crate::voice::session::tests::option_kwargs(), Default::default()),
    );
    let host = Arc::new(FailingHost::default());
    let opening = owner
        .start(Arc::new(storage), host.clone(), None, lk_agents_abi::telemetry::Cx::NONE)
        .unwrap();
    let error = opening.await.unwrap_err();
    assert!(matches!(error, StartFailed::Storage(StorageError::NotFound(_))), "{error:?}");
    assert_eq!(host.prepared.load(Ordering::SeqCst), 0);
    assert_eq!(host.closed.load(Ordering::SeqCst), 1);
    let spans: Vec<_> = (records.0.lock().iter())
        .filter_map(|record| match record {
            Record::Span(span) => Some((span.name.to_string(), span.status.clone())),
            _ => None,
        })
        .collect();
    let failed = Status::Error(error.to_string());
    assert_eq!(
        spans,
        [("session_start".to_owned(), failed.clone()), ("agent_session".to_owned(), failed)]
    );
}

/// A job recording what its sessions claim, record and register, in order.
#[derive(Default)]
struct Job {
    record: bool,
    dir: String,
    calls: Arc<Mutex<Vec<String>>>,
    claimed: Mutex<Vec<u64>>,
}

impl lk_agents_abi::worker::job::SessionJob for Job {
    fn connect(&self, _cx: &lk_agents_abi::telemetry::Cx) -> BoxFuture<'_, Result<(), HostError>> {
        panic!("joining the job connects no room")
    }
    fn enable_recording(&self) -> Result<bool, HostError> {
        Ok(self.record)
    }
    fn claim_primary(&self, session: HostRef) -> Result<bool, HostError> {
        self.calls.lock().push(format!("claim {}", session.id()));
        let mut claimed = self.claimed.lock();
        claimed.push(session.id());
        Ok(claimed[0] == session.id())
    }
    fn recording_dir(&self) -> Result<String, HostError> {
        self.calls.lock().push("recording_dir".into());
        Ok(self.dir.clone())
    }
    fn init_recording(
        &self,
        options: std::collections::BTreeMap<String, bool>,
    ) -> Result<(), HostError> {
        self.calls.lock().push(format!("init_recording audio={}", options["audio"]));
        Ok(())
    }
    fn run(&self) -> Arc<dyn lk_agents_abi::worker::ipc_host::JobExecution> {
        Arc::new(Run(self.calls.clone()))
    }
    fn server_env(&self) -> Result<std::collections::BTreeMap<String, String>, HostError> {
        unreachable!("only an avatar calls the job's RoomService")
    }
    fn job_id(&self) -> Result<String, HostError> {
        unreachable!("only an avatar calls the job's RoomService")
    }
}

/// The job's run, recording the closes registered on its shutdown.
#[derive(Default)]
struct Run(Arc<Mutex<Vec<String>>>);

impl lk_agents_abi::worker::ipc_host::JobExecution for Run {
    fn session_closed(&self, _reason: String) {}
    fn add_framework_shutdown(
        &self,
        name: String,
        shutdown: lk_agents_abi::worker::ipc_host::FrameworkShutdown,
    ) {
        use lk_agents_abi::worker::ipc_host::FrameworkShutdown;
        let kind = match shutdown {
            FrameworkShutdown::Native(_) => "native",
            FrameworkShutdown::Host(_) => "host",
        };
        self.0.lock().push(format!("shutdown {name} {kind}"));
    }
}

/// The host of session `id`, already prepared.
struct JobHost(HostRef);

impl SessionHost for JobHost {
    fn session(&self) -> Result<HostRef, HostError> {
        Ok(self.0.clone())
    }
    fn prepare(
        &self,
        _cx: &lk_agents_abi::telemetry::Cx,
    ) -> BoxFuture<'_, Result<Arc<dyn SessionBindingsPort>, HostError>> {
        panic!("already prepared")
    }
    fn started(&self, _cx: &lk_agents_abi::telemetry::Cx) -> BoxFuture<'_, Result<(), HostError>> {
        panic!("not started")
    }
    fn closed(&self, _cx: &lk_agents_abi::telemetry::Cx) -> BoxFuture<'_, Result<(), HostError>> {
        panic!("not started")
    }
    fn bind_providers(
        &self,
        _providers: std::collections::BTreeMap<String, Option<HostRef>>,
    ) -> Result<lk_agents_abi::voice::session_owner::ProviderBindings, HostError> {
        panic!("not started")
    }
}

/// Session `id` joining `job` as it opens: its owner and the arguments it opens on.
fn join(
    job: &Arc<Job>,
    id: u64,
) -> (SessionOwner, Result<(), HostError>, lk_agents_abi::voice::session::VoiceSessionArgs) {
    let registry: Arc<dyn lk_agents_abi::errors::RefRegistry> = Arc::new(Registry);
    let owner = owner();
    let mut args = lk_agents_abi::voice::session::VoiceSessionArgs {
        job: Some(job.clone()),
        job_run: Some(Arc::new(Run::default())),
        ..Default::default()
    };
    let joined = owner.0.join_job(&JobHost(HostRef::new(id, &registry)), &mut args, false);
    (owner, joined, args)
}

// Catches: a second session of the job taking the job's recording or ending the job as it closes,
// or a session of the job left open at its shutdown.
#[tokio::test]
async fn the_first_session_claimed_is_the_jobs_primary_and_every_one_closes_with_the_job() {
    let job = Arc::new(Job::default());
    let (first, joined, args) = join(&job, 1);
    joined.unwrap();
    assert!(args.job_run.is_some(), "the primary session's close ends the job");
    assert!(args.job.is_some(), "the session connects the job's room");
    assert!(first.started_at().is_some());
    let (second, joined, args) = join(&job, 2);
    joined.unwrap();
    assert!(args.job_run.is_none(), "a later session does not end the job");
    assert_eq!(second.recording_options(), RECORDING_ALL_OFF);
    assert_eq!(second.recording_path(), None);
    assert_eq!(
        *job.calls.lock(),
        [
            "claim 1",
            "init_recording audio=false",
            "shutdown VoiceSession.aclose native",
            "claim 2",
            "init_recording audio=false",
            "shutdown VoiceSession.aclose native"
        ]
    );
}

// Catches: a recording job's audio recorded for a session other than its primary one, or opened
// anywhere but the job's session directory.
#[tokio::test]
async fn only_the_primary_session_records_what_the_job_records() {
    let dir = std::env::temp_dir().join(format!("owner-recording-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let job = Arc::new(Job { record: true, dir: dir.display().to_string(), ..Default::default() });
    let (first, joined, _) = join(&job, 1);
    assert!(first.recording_options().audio);
    let (second, second_joined, _) = join(&job, 2);
    second_joined.unwrap();
    assert!(!second.recording_options().audio);
    let path = dir.join("audio.ogg").display().to_string();
    #[cfg(feature = "media-ffmpeg")]
    {
        joined.unwrap();
        assert_eq!(first.recording_path(), Some(path));
        first.aclose(Some(CloseReason::UserInitiated), false).unwrap().await;
    }
    #[cfg(not(feature = "media-ffmpeg"))]
    {
        let _ = path;
        assert!(joined.is_err(), "recording needs the ffmpeg build");
    }
    let calls = job.calls.lock().clone();
    let recorded: Vec<_> = calls.iter().filter(|call| *call == "recording_dir").collect();
    assert_eq!(recorded.len(), 1, "only the primary session opens a recording: {calls:?}");
    let _ = std::fs::remove_dir_all(dir);
}

// Catches: a session's report read by a job other than the one it first started in, or a redacted
// session's report keeping the content of its events.
#[tokio::test]
async fn the_report_belongs_to_the_starting_job_and_a_redacted_one_keeps_no_content() {
    let owner = owner();
    let info = |id: &str| lk_agents_abi::voice::session_owner::SessionJobInfo {
        id: id.into(),
        dispatch_id: None,
        worker_id: None,
        agent_id: None,
    };
    let host = Arc::new(FailingHost::default());
    let opening = owner
        .start(
            storage().await,
            host.clone(),
            Some(info("owner")),
            lk_agents_abi::telemetry::Cx::NONE,
        )
        .unwrap();
    assert!(owner.allows_report("owner".into()) && !owner.allows_report("other".into()));
    host.release.notify_one();
    assert!(opening.await.is_err());

    assert!(owner.admit_event("user_input_transcribed".into()));
    assert!(!owner.accepts_event("not_an_event".into()));
    let redacted = RecordingOptions { redaction: true, ..RECORDING_ALL_OFF };
    assert!(owner.0.recording_options.set(redacted).is_ok());
    assert!(!owner.accepts_event("user_input_transcribed".into()));
    assert!(owner.accepts_event("error".into()) && owner.accepts_event("close".into()));
}

#[tokio::test]
async fn session_storage_distinguishes_restored_history_from_explicit_history() {
    use crate::persistence::context::store::ContextStore;
    use lk_agents_abi::storage::context::ContextActivation as _;
    use lk_agents_abi::voice::session_storage::SessionStorage as _;
    use lk_agents_abi::voice::store::{VoiceHistory, VoiceStorage as _};
    use lk_agents_abi::{ChatItem, ChatMessage, Role};
    use std::time::{Duration, SystemTime};

    let msg = |id: &str, role, text: &str, secs: u64| {
        ChatItem::Message(ChatMessage::text(
            id,
            role,
            text,
            SystemTime::UNIX_EPOCH + Duration::from_secs(secs),
        ))
    };
    let env = ProcessEnv::current_runtime();
    let (namespace, thread_id) = local_thread(&env).await;
    let backend = namespace.storage().await.unwrap();

    // Seed Call 1's committed conversation on the thread's partition.
    let first_call =
        vec![msg("u1", Role::User, "hello", 1), msg("a1", Role::Assistant, "First.", 2)];
    let writer = Arc::new(
        crate::voice::store::VoiceStore::bound(
            backend.clone(),
            thread_id.clone(),
            "desk".into(),
            None,
            lk_agents_abi::telemetry::Cx::NONE,
        )
        .await
        .unwrap(),
    );
    let acquired = writer.acquire(1, VoiceHistory::new(first_call.clone())).await.unwrap();
    writer.checkpoint(1, 1, "desk".into(), acquired).await.unwrap();
    let saved = writer
        .conversation(lk_agents_abi::voice::store::VoiceConversationProgress {
            sequence: 2,
            history: VoiceHistory::new(first_call.clone()),
        })
        .await
        .unwrap();
    assert_eq!(saved.items, first_call);
    lk_agents_abi::voice::store::VoiceStore::aclose(writer.as_ref()).await.unwrap();

    // 1. Bound durable thread restores both `history` and `stored_history` baseline.
    let bound = Arc::new(
        ContextStore::bound(
            backend.clone(),
            thread_id.clone(),
            "desk".into(),
            lk_agents_abi::telemetry::Cx::NONE,
        )
        .await
        .unwrap(),
    );
    let reopened = SessionStorage::new(
        &env,
        Some(Arc::clone(&namespace)),
        Some(thread_id.clone()),
        "desk".into(),
        "desk".into(),
        None,
    );
    reopened.use_activation(Arc::clone(&bound)).unwrap();
    let ready = reopened.open_ready(&lk_agents_abi::telemetry::Cx::NONE).await.unwrap();
    assert_eq!(ready.history(), Some(first_call.clone()));
    assert_eq!(ready.stored_history(), first_call);
    reopened.aclose().await;
    bound.close();

    // 2. Bound durable thread prefers fresher partition rows committed after `ContextStore::bound`.
    let stale_bound = Arc::new(
        ContextStore::bound(
            backend.clone(),
            thread_id.clone(),
            "desk".into(),
            lk_agents_abi::telemetry::Cx::NONE,
        )
        .await
        .unwrap(),
    );
    let fresher_call = vec![
        msg("u1", Role::User, "hello", 1),
        msg("a1", Role::Assistant, "First.", 2),
        msg("u2", Role::User, "foreign", 3),
    ];
    let foreign = Arc::new(
        crate::voice::store::VoiceStore::bound(
            backend.clone(),
            thread_id.clone(),
            "desk".into(),
            None,
            lk_agents_abi::telemetry::Cx::NONE,
        )
        .await
        .unwrap(),
    );
    let _ = foreign.acquire(1, VoiceHistory::new(fresher_call.clone())).await.unwrap();
    foreign
        .conversation(lk_agents_abi::voice::store::VoiceConversationProgress {
            sequence: 1,
            history: VoiceHistory::new(fresher_call.clone()),
        })
        .await
        .unwrap();
    lk_agents_abi::voice::store::VoiceStore::aclose(foreign.as_ref()).await.unwrap();

    let reopened = SessionStorage::new(
        &env,
        Some(Arc::clone(&namespace)),
        Some(thread_id.clone()),
        "desk".into(),
        "desk".into(),
        None,
    );
    reopened.use_activation(Arc::clone(&stale_bound)).unwrap();
    let ready = reopened.open_ready(&lk_agents_abi::telemetry::Cx::NONE).await.unwrap();
    assert_eq!(ready.history(), Some(fresher_call.clone()));
    assert_eq!(ready.stored_history(), fresher_call);
    reopened.aclose().await;
    stale_bound.close();

    // 3. Unbound durable thread with explicit `initial_history` keeps `history == None` and empty
    // stored baseline so the caller's explicit `chat_ctx` is preserved without overwriting DB rows.
    let explicit = vec![msg("ex", Role::User, "explicit", 1)];
    let with_explicit = SessionStorage::new(
        &env,
        Some(Arc::clone(&namespace)),
        Some(thread_id.clone()),
        "desk".into(),
        "desk".into(),
        Some(explicit),
    );
    let ready = with_explicit.open_ready(&lk_agents_abi::telemetry::Cx::NONE).await.unwrap();
    assert_eq!(ready.history(), None);
    assert!(ready.stored_history().is_empty());
    with_explicit.aclose().await;

    // 4. Bound context + explicit `initial_history` is still refused.
    let bound = Arc::new(
        ContextStore::bound(
            backend,
            thread_id.clone(),
            "desk".into(),
            lk_agents_abi::telemetry::Cx::NONE,
        )
        .await
        .unwrap(),
    );
    let conflict = SessionStorage::new(
        &env,
        Some(namespace),
        Some(thread_id),
        "desk".into(),
        "desk".into(),
        Some(vec![msg("ex", Role::User, "explicit", 1)]),
    );
    conflict.use_activation(Arc::clone(&bound)).unwrap();
    assert!(conflict.open_ready(&lk_agents_abi::telemetry::Cx::NONE).await.is_err());
    bound.close();
}
