use super::*;
use lk_agents_abi::VirtualClock;
use lk_agents_abi::errors::{ApiError, HostError};
use lk_agents_abi::telemetry::decl::Value;
use lk_agents_abi::telemetry::record::JobKey;
use lk_agents_abi::telemetry::spans::common::GenAiOperation;
use lk_agents_abi::telemetry::spans::inference::{
    Attempt, AttemptEnd, LlmRequestRun, TtsRequest, TtsTarget,
};
use lk_agents_abi::telemetry::spans::job::{
    EntrypointStarted, JobEntrypoint, JobShutdown, OnSessionEnd,
};
use lk_agents_abi::telemetry::spans::text::{
    AgentRun, AgentRunEnd, JudgeEvaluation, JudgeEvaluationEnd, RunStatus,
};
use lk_agents_abi::worker::job::ShutdownCause;

#[derive(Default)]
struct Collect(Mutex<Vec<Record>>);

impl RecordSink for Collect {
    fn record(&self, record: Record) {
        self.0.lock().push(record);
    }
}

impl Collect {
    fn spans(&self) -> Vec<SpanRecord> {
        let records = self.0.lock();
        records
            .iter()
            .filter_map(|r| if let Record::Span(s) = r { Some(s.clone()) } else { None })
            .collect()
    }
}

fn tracer() -> (Tracer, Arc<Collect>) {
    let sink = Arc::new(Collect::default());
    (Tracer::new(sink.clone(), Arc::new(VirtualClock::new()), 7), sink)
}

fn attr<'a>(span: &'a SpanRecord, key: &str) -> Option<&'a Value> {
    span.attributes.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn job() -> JobEntrypoint {
    JobEntrypoint {
        dispatch_id: None,
        worker_id: None,
        agent_id: None,
        accept_latency: None,
        assignment_latency: None,
        launch_latency: None,
        entrypoint_latency: None,
        dispatch_latency: None,
    }
}

fn run() -> AgentRun {
    AgentRun { operation: GenAiOperation::InvokeAgent, agent_name: "front".into() }
}

#[test]
fn scoped_work_keeps_its_owners_clock_and_the_process_identity_and_capture_policy() {
    let process_clock = Arc::new(VirtualClock::new());
    let session_clock = Arc::new(VirtualClock::new());
    let sink = Arc::new(Collect::default());
    let tracer = Tracer::new(sink.clone(), process_clock.clone(), 7);
    let parent = start(&tracer.root(), run());
    let cx = with_clock(parent.cx(), session_clock.clone());
    process_clock.advance(std::time::Duration::from_secs(10));
    session_clock.advance(std::time::Duration::from_secs(1));
    tracer.set_capture_content(false);
    assert!(!cx.capture_content(), "the shared process capture policy remains live");
    drop(start(&cx, JudgeEvaluation { name: "clocked".into() }));
    drop(start(parent.cx(), JudgeEvaluation { name: "process".into() }));
    let spans = sink.spans();
    let [clocked, process] = spans.as_slice() else { panic!("{spans:?}") };
    assert_eq!(clocked.parent, parent.cx().span().map(|s| s.span_id));
    assert_eq!(clocked.context.trace_id, process.context.trace_id);
    assert_ne!(clocked.context.span_id, process.context.span_id);
    assert_eq!(process.start_unix_nanos - clocked.start_unix_nanos, 9_000_000_000);
}

// Catches: a dropped span never recorded, or recorded without `lk.cancelled`, or a child not
// parented under the span whose context opened it.
#[test]
fn a_dropped_span_ends_cancelled_under_its_parent() {
    let (tracer, sink) = tracer();
    let root = tracer.root();
    {
        let span = start(&root, job());
        let child = start(span.cx(), JobShutdown::new("done".into(), ShutdownCause::SessionClosed));
        drop(child);
        event(&span, EntrypointStarted);
    }
    let spans = sink.spans();
    let [shutdown, entry] = spans.as_slice() else { panic!("{spans:?}") };
    assert_eq!(shutdown.parent, Some(entry.context.span_id));
    assert_eq!(shutdown.context.trace_id, entry.context.trace_id);
    assert_eq!(entry.parent, None);
    for span in [shutdown, entry] {
        assert_eq!(attr(span, "lk.cancelled"), Some(&Value::Bool(true)), "{span:?}");
        assert_eq!(span.status, Status::Unset);
    }
    assert_eq!(entry.events[0].name, "entrypoint_started");
}

// Catches: an `Err` end losing the error's class, message or traceback, recorded as cancelled, a
// `Failed` end dropping its attributes, or `end` attributes missing.
#[test]
fn end_records_the_exception_and_its_attributes() {
    let (tracer, sink) = tracer();
    let cx = tracer.root().with_job(Some(JobKey("J".into()))).with_conversation(Some("RM_1"));
    let mut error = HostError::new("boom").with_traceback(Some("Traceback ...".into()));
    error.class = "ValueError".into();
    let failed: Result<AgentRunEnd, HostError> = Err(error);
    end(start(&cx, run()), failed.as_ref());
    let ok: Result<AgentRunEnd, ApiError> = Ok(AgentRunEnd { status: RunStatus::Completed });
    end(start(&cx, run()), ok);
    let error = ApiError::timeout(None);
    end(
        start(&cx, run()),
        Failed { end: AgentRunEnd { status: RunStatus::Failed }, error: &error },
    );

    let spans = sink.spans();
    let [failed, ended, both] = spans.as_slice() else { panic!("{spans:?}") };
    assert_eq!(failed.status, Status::Error("boom".into()));
    assert_eq!(attr(failed, "error.type"), Some(&Value::String("ValueError".into())));
    assert_eq!(attr(failed, "lk.run.status"), None);
    assert_eq!(attr(both, "error.type"), Some(&Value::String("timeout".into())));
    assert_eq!(attr(both, "lk.run.status"), Some(&Value::String("failed".into())));
    assert_eq!(attr(failed, "lk.cancelled"), None, "an error is never a cancellation");
    let exception = &failed.events[0];
    assert_eq!(exception.name, "exception");
    assert!(
        exception
            .attributes
            .contains(&("exception.stacktrace".into(), Value::String("Traceback ...".into())))
    );
    assert_eq!(attr(ended, "lk.run.status"), Some(&Value::String("completed".into())));
    assert_eq!(attr(ended, "lk.thread_id"), None);
    assert_eq!(attr(ended, "gen_ai.conversation.id"), Some(&Value::String("RM_1".into())));
    assert_eq!(ended.job, Some(JobKey("J".into())));
    assert_eq!(attr(ended, "lk.cancelled"), None);
}

// Catches: a `Current` span refusing a foreign parent, an `External` span refusing none, or a
// span keeping a foreign parent's trace.
#[test]
fn spans_continue_foreign_contexts() {
    let (tracer, sink) = tracer();
    let foreign = SpanContext { trace_id: 42, span_id: 9, sampled: true };
    let cx = tracer.root().continuing(Some(foreign));
    drop(start(&cx, JudgeEvaluation { name: "j".into() }));
    drop(start(&cx, run()));
    drop(start(&tracer.root().continuing(None), job()));
    for span in &sink.spans()[..2] {
        assert_eq!((span.context.trace_id, span.parent), (42, Some(9)));
    }
    let under = tracer.root().under::<JobEntrypoint>(foreign);
    let shutdown = start(&under, JobShutdown::new("r".into(), ShutdownCause::Application));
    end(start(shutdown.cx(), OnSessionEnd { callback: "cb".into() }), ());
    let _ = JudgeEvaluationEnd { verdict: None, explanation: None };
}

// Catches: a span opened under an undeclared parent going unnoticed in debug builds.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "llm_request_run opened under")]
fn an_undeclared_parent_fails_the_debug_assertion() {
    let (tracer, _) = tracer();
    let attempt = Attempt { provider: "p".into(), model: "m".into(), retry_count: 0 };
    let span = start(
        &tracer.root(),
        TtsRequest {
            target: TtsTarget {
                streaming: false,
                label: "l".into(),
                provider: "p".into(),
                model: "m".into(),
            },
            recovery: None,
        },
    );
    end(start(span.cx(), LlmRequestRun { attempt }), AttemptEnd::new(vec![]));
}

// Catches: ids repeating or depending on anything but the seed (the DST replays them).
#[test]
fn ids_follow_the_seed() {
    let ids = |seed| {
        let tracer = Tracer::build(super::Sink::Discard, Arc::new(VirtualClock::new()), seed);
        let span = start(&tracer.root(), job());
        span.cx().span().unwrap()
    };
    assert_eq!(ids(3), ids(3));
    assert_ne!(ids(3).span_id, ids(4).span_id);
}

#[span(AgentRun { operation: GenAiOperation::InvokeAgent, agent_name: name.into() })]
async fn traced(cx: &Cx, name: &str, fail: bool) -> Result<AgentRunEnd, ApiError> {
    if fail {
        return Err(ApiError::timeout(None));
    }
    let inner = start(cx, JudgeEvaluation { name: name.into() });
    drop(inner);
    Ok(AgentRunEnd { status: RunStatus::Completed })
}

/// Runs a future that never waits: the span functions here await nothing.
fn ready<T>(future: impl std::future::Future<Output = T>) -> T {
    let mut future = std::pin::pin!(future);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match future.as_mut().poll(&mut context) {
        std::task::Poll::Ready(output) => output,
        std::task::Poll::Pending => panic!("the span function waited"),
    }
}

// Catches: the `#[span]` attribute not opening exactly one span, its body not running under it,
// an early `return` escaping `end`, or `Ok` not ending with its attributes.
#[test]
fn span_functions_are_one_span() {
    let (tracer, sink) = tracer();
    assert!(ready(traced(&tracer.root(), "a", false)).is_ok());
    assert!(ready(traced(&tracer.root(), "b", true)).is_err());
    let spans = sink.spans();
    let [judge, ok, failed] = spans.as_slice() else { panic!("{spans:?}") };
    assert_eq!(judge.parent, Some(ok.context.span_id));
    assert_eq!(attr(ok, "lk.run.status"), Some(&Value::String("completed".into())));
    assert_eq!(attr(failed, "error.type"), Some(&Value::String("timeout".into())));
    assert_eq!(attr(failed, "lk.cancelled"), None);
}

// Catches: GenAI message content recorded while capture is off because an emitter forgot to gate
// it: the span drops every `GENAI_CONTENT` key itself.
#[test]
fn content_leaves_only_with_capture_on() {
    use lk_agents_abi::telemetry::decl::GenAiContent;
    let (tracer, sink) = tracer();
    for capture in [false, true] {
        tracer.set_capture_content(capture);
        let explanation = Some(GenAiContent("because".to_owned()));
        let span = start(&tracer.root(), JudgeEvaluation { name: "j".into() });
        end(span, JudgeEvaluationEnd { verdict: None, explanation });
    }
    let spans = sink.spans();
    let [off, on] = spans.as_slice() else { panic!("{spans:?}") };
    assert_eq!(attr(off, "gen_ai.evaluation.explanation"), None);
    assert_eq!(attr(on, "gen_ai.evaluation.explanation"), Some(&Value::String("because".into())));
}

/// Jobs on threads of one process share its tracer, each under its own root with its job id.
/// https://github.com/livekit/agents/pull/7171
#[test]
fn threaded_jobs_get_their_own_job_root_span() {
    let (tracer, sink) = tracer();
    let jobs: Vec<_> = ["AJ_one", "AJ_two"]
        .into_iter()
        .map(|id| {
            let tracer = tracer.clone();
            std::thread::spawn(move || {
                let cx = tracer.root().with_job(Some(JobKey(id.into())));
                let entry = start(&cx, job());
                for _ in 0..50 {
                    let cause = ShutdownCause::SessionClosed;
                    let shutdown = start(entry.cx(), JobShutdown::new(id.into(), cause));
                    end(start(shutdown.cx(), OnSessionEnd { callback: id.into() }), ());
                }
            })
        })
        .collect();
    for job in jobs {
        job.join().unwrap();
    }

    let spans = sink.spans();
    let roots: Vec<_> = spans.iter().filter(|s| s.parent.is_none()).collect();
    assert_eq!(roots.len(), 2, "one job root per job: {roots:?}");
    assert_ne!(roots[0].context.trace_id, roots[1].context.trace_id);
    for root in &roots {
        let job: Vec<_> =
            spans.iter().filter(|s| s.context.trace_id == root.context.trace_id).collect();
        assert_eq!(job.len(), 101, "{:?}", root.job);
        for span in job {
            assert_eq!(span.job, root.job);
        }
    }
    let mut jobs: Vec<_> = roots.iter().map(|r| r.job.clone()).collect();
    jobs.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    assert_eq!(jobs, [Some(JobKey("AJ_one".into())), Some(JobKey("AJ_two".into()))]);
}

#[test]
fn shutdown_keeps_the_boolean_alongside_the_cause() {
    let (tracer, sink) = tracer();
    let entry = start(&tracer.root(), job());
    for cause in [ShutdownCause::Application, ShutdownCause::SessionClosed] {
        end(start(entry.cx(), JobShutdown::new("done".into(), cause)), ());
    }
    let spans = sink.spans();
    for (span, cause, initiated) in
        [(&spans[0], "application", true), (&spans[1], "session_closed", false)]
    {
        assert_eq!(attr(span, "lk.shutdown.cause"), Some(&Value::String(cause.into())));
        assert_eq!(attr(span, "lk.shutdown.user_initiated"), Some(&Value::Bool(initiated)));
    }
}

#[test]
fn legacy_attributes_follow_the_typed_value_without_extra_measurements() {
    use lk_agents_abi::telemetry::decl::Attrs;
    use lk_agents_abi::telemetry::spans::inference::{GenAiUsage, RealtimeUsage};
    use lk_agents_abi::telemetry::spans::job::{PublishAudioOutputEnd, TrackSubscribed};

    let usage = RealtimeUsage {
        input_tokens: 10,
        output_tokens: 9,
        text_input_tokens: 1,
        audio_input_tokens: 2,
        image_input_tokens: 7,
        text_output_tokens: 4,
        audio_output_tokens: 5,
        cache_read_input_tokens: 0,
        text_cache_read_input_tokens: 0,
        audio_cache_read_input_tokens: 0,
        image_cache_read_input_tokens: 0,
    };
    let mut fields = Vec::new();
    usage.write(&mut fields);
    for (key, old, n) in [
        ("text.input_tokens", "input_text_tokens", 1),
        ("audio.input_tokens", "input_audio_tokens", 2),
        ("text.output_tokens", "output_text_tokens", 4),
        ("audio.output_tokens", "output_audio_tokens", 5),
        ("cache_read.input_tokens", "input_cached_tokens", 0),
    ] {
        for suffix in [key, old] {
            let name = format!("gen_ai.usage.{suffix}");
            assert!(fields.contains(&(name.into(), Value::Int(n))));
        }
    }
    let mut measurements = Vec::new();
    usage.measure(&mut measurements);
    assert!(measurements.is_empty());
    fields.clear();
    GenAiUsage {
        input_tokens: 9,
        output_tokens: 4,
        cache_read_input_tokens: None,
        cache_write_input_tokens: None,
        reasoning_output_tokens: None,
    }
    .write(&mut fields);
    assert_eq!(fields.len(), 2);
    for track in [
        &TrackSubscribed { track_id: "TR_1".into(), source: "microphone".into() } as &dyn Attrs,
        &PublishAudioOutputEnd { track_id: "TR_1".into() },
    ] {
        fields.clear();
        track.write(&mut fields);
        for key in ["lk.track_id", "lk.track_sid"] {
            assert!(fields.contains(&(key.into(), Value::String("TR_1".into()))));
        }
    }
}
