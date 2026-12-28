#![allow(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "tests drive tokio's sync primitives directly"
)]
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use lk_agents_abi::agent::run::{RunError, RunOutcome, StreamEvent};
use lk_agents_abi::agent::{AgentDefinition, FunctionToolInfo, OutputSpec, Retries};
use lk_agents_abi::agent::{
    ArgumentIdentity, OutputCandidate, PreparedArguments, ReadBackAnswer, ToolArgumentError,
    ValidatedOutput,
};
use lk_agents_abi::errors::{HostError, ProviderError, RefRegistry};
use lk_agents_abi::llm::provider_format::tools::{DuplicateMode, DuplicateScope};
use lk_agents_abi::llm::tool_executor::ToolOutcome;
use lk_agents_abi::resources::LlmRef;
use lk_agents_abi::{
    ChatMessage, ChoiceDelta, Closed, FunctionToolCall, LlmChunk, LlmStream, ProviderId, Role,
    StreamOutput, ToolSpec, WallAnchor,
};
use lk_agents_core::tool_outcome::Mode;
use lk_agents_net::clock::RealClock;
use serde_json::{Map, Value, json};
use tokio::sync::Notify;

use super::*;

/// Counts host values released, so a test sees nothing the host handed over is kept.
#[derive(Default)]
struct Registry {
    released: AtomicUsize,
}

impl RefRegistry for Registry {
    fn release(&self, _id: u64) {
        self.released.fetch_add(1, Ordering::SeqCst);
    }
}

/// One scripted model response.
enum Reply {
    Text(&'static str),
    Fail(lk_agents_abi::errors::ApiError),
    TextThenFail(&'static str),
    Call(&'static str, Value),
    /// Never ends until closed.
    Hang,
}

struct ScriptedLlm {
    replies: Mutex<VecDeque<Reply>>,
    closed: Arc<AtomicUsize>,
}

struct Scripted {
    chunks: VecDeque<LlmChunk>,
    hang: bool,
    closed: Arc<AtomicUsize>,
    fail: bool,
}

impl StreamOutput<LlmChunk> for Scripted {
    fn next(&mut self) -> lk_agents_abi::BoxFuture<'_, Result<Option<LlmChunk>, ProviderError>> {
        Box::pin(async move {
            match self.chunks.pop_front() {
                Some(chunk) => Ok(Some(chunk)),
                None if self.fail => Err(lk_agents_abi::errors::ApiError::connection(Some(
                    "cut after output".into(),
                ))
                .into()),
                None if self.hang => std::future::pending().await,
                None => Ok(None),
            }
        })
    }

    fn close(self: Box<Self>, _deadline: Ts) -> lk_agents_abi::BoxFuture<'static, Closed> {
        Box::pin(async move {
            self.closed.fetch_add(1, Ordering::SeqCst);
            Closed::Clean
        })
    }
}

impl lk_agents_abi::utils::stream::ProviderStream<LlmChunk> for Scripted {}

impl Llm for ScriptedLlm {
    fn label(&self) -> String {
        "scripted".into()
    }

    fn chat<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _req: &'a ChatRequest,
    ) -> lk_agents_abi::BoxFuture<'a, Result<LlmStream, ProviderError>> {
        Box::pin(async move {
            let reply = self.replies.lock().pop_front().expect("a scripted reply");
            let delta = |content: Option<&str>, tool_calls| LlmChunk {
                id: "c".into(),
                delta: Some(ChoiceDelta {
                    role: Some(Role::Assistant),
                    content: content.map(Into::into),
                    tool_calls,
                    extra: None,
                }),
                usage: None,
                flush: false,
                node_text: false,
            };
            let fail = matches!(&reply, Reply::TextThenFail(_));
            let (chunks, hang) = match reply {
                Reply::Text(text) => (vec![delta(Some(text), vec![])], false),
                Reply::TextThenFail(text) => (vec![delta(Some(text), vec![])], false),
                Reply::Fail(error) => return Err(error.into()),
                Reply::Call(name, arguments) => {
                    let call = FunctionToolCall {
                        name: name.into(),
                        arguments: arguments.to_string(),
                        call_id: format!("call_{name}"),
                        extra: None,
                    };
                    (vec![delta(None, vec![call])], false)
                }
                Reply::Hang => (vec![delta(Some("Thinking"), vec![])], true),
            };
            Ok(
                Box::new(Scripted {
                    chunks: chunks.into(),
                    hang,
                    closed: self.closed.clone(),
                    fail,
                }) as LlmStream,
            )
        })
    }
}

/// How the fake host answers a tool body.
#[derive(Clone, Copy, PartialEq)]
enum Body {
    Returns,
    /// Runs until cancelled, then reports the cancellation.
    UntilCancelled,
    /// Ignores cancellation: never settles.
    Stuck,
    /// Reports progress (`ctx.update`) through the run's port, then returns.
    Reports,
}

struct FakeHost {
    registry: Arc<dyn RefRegistry>,
    next_ref: AtomicUsize,
    body: Body,
    /// Every invocation a callback ran under: (callback, operation, tool, approval).
    seen: Mutex<Vec<(&'static str, Invocation)>>,
    /// The span each callback ran under.
    under: Mutex<Vec<(&'static str, Option<lk_agents_abi::telemetry::record::SpanContext>)>>,
    /// Every operation cancelled, and whether its cancel was forced.
    cancelled: Mutex<Vec<(u64, bool)>>,
    cancel: Notify,
    /// The run's progress port, once started.
    progress: Mutex<Option<Progress>>,
}

impl FakeHost {
    fn new(body: Body, registry: Arc<dyn RefRegistry>) -> Arc<Self> {
        Arc::new(FakeHost {
            registry,
            next_ref: AtomicUsize::new(1),
            body,
            seen: Mutex::new(Vec::new()),
            under: Mutex::new(Vec::new()),
            cancelled: Mutex::new(Vec::new()),
            cancel: Notify::new(),
            progress: Mutex::new(None),
        })
    }

    fn host_ref(&self) -> HostRef {
        HostRef::new(self.next_ref.fetch_add(1, Ordering::SeqCst) as u64, &self.registry)
    }

    fn saw(
        &self,
        callback: &'static str,
        invocation: &Invocation,
        span: Option<lk_agents_abi::telemetry::record::SpanContext>,
    ) {
        self.seen.lock().push((callback, invocation.clone()));
        self.under.lock().push((callback, span));
    }
}

impl AgentCallbacks for FakeHost {
    fn list_tools<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        invocation: &'a Invocation,
    ) -> lk_agents_abi::BoxFuture<'a, Result<Vec<FunctionToolInfo>, HostError>> {
        let span = _cx.span();
        Box::pin(async move {
            self.saw("tools", invocation, span);
            Ok(vec![tool("find_slot")])
        })
    }

    fn checkpoint<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _invocation: &'a Invocation,
    ) -> lk_agents_abi::BoxFuture<'a, Result<bool, HostError>> {
        Box::pin(async { Ok(false) })
    }

    fn render_instructions<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        invocation: &'a Invocation,
    ) -> lk_agents_abi::BoxFuture<'a, Result<String, HostError>> {
        let span = _cx.span();
        Box::pin(async move {
            self.saw("instructions", invocation, span);
            Ok(String::new())
        })
    }

    fn prepare_tool<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        invocation: &'a Invocation,
        arguments: Map<String, Value>,
    ) -> lk_agents_abi::BoxFuture<'a, Result<Result<PreparedArguments, ToolArgumentError>, HostError>>
    {
        let span = _cx.span();
        Box::pin(async move {
            self.saw("prepare", invocation, span);
            Ok(Ok(PreparedArguments {
                prepared: self.host_ref(),
                identity: ArgumentIdentity::Json(Value::Object(arguments)),
            }))
        })
    }

    fn read_back<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        invocation: &'a Invocation,
        _prepared: &'a HostRef,
    ) -> lk_agents_abi::BoxFuture<'a, Result<ReadBackAnswer, HostError>> {
        let span = _cx.span();
        Box::pin(async move {
            self.saw("read_back", invocation, span);
            Ok(ReadBackAnswer::Question("Sure?".into()))
        })
    }

    fn run_tool<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        invocation: &'a Invocation,
        _prepared: &'a HostRef,
    ) -> lk_agents_abi::BoxFuture<'a, Result<lk_agents_abi::agent::ToolCompletion, HostError>> {
        let span = _cx.span();
        Box::pin(async move {
            self.saw("run", invocation, span);
            match self.body {
                Body::Returns => {}
                Body::UntilCancelled => {
                    self.cancel.notified().await;
                    return Ok(lk_agents_abi::agent::ToolCompletion {
                        report: ToolOutcome::Cancelled.into(),
                        extra: Default::default(),
                        usage: None,
                    });
                }
                Body::Stuck => std::future::pending::<()>().await,
                Body::Reports => {
                    let progress = self.progress.lock().clone().expect("the run started");
                    assert_eq!(
                        progress.report(invocation.operation, "halfway".into()).await,
                        Ok(())
                    );
                }
            }
            Ok(lk_agents_abi::agent::ToolCompletion {
                report: ToolOutcome::Value {
                    text: "9:00 is free".into(),
                    reply_required: true,
                    verbatim: false,
                    more: None,
                }
                .into(),
                extra: [("application_receipt".into(), json!("confirmed-appointment"))]
                    .into_iter()
                    .collect(),
                usage: None,
            })
        })
    }

    fn validate_output<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        invocation: &'a Invocation,
        candidate: OutputCandidate,
    ) -> lk_agents_abi::BoxFuture<'a, Result<ValidatedOutput, HostError>> {
        let span = _cx.span();
        Box::pin(async move {
            self.saw("validate", invocation, span);
            let OutputCandidate::Value(_) = candidate else {
                return Ok(ValidatedOutput::Retry("not text".into()));
            };
            Ok(ValidatedOutput::Accepted {
                text: None,
                value: Some(self.host_ref()),
                serialized: Some(lk_agents_abi::agent::SerializedOutput {
                    value: serde_json::json!({"accepted": true}),
                }),
            })
        })
    }

    fn cancel(&self, invocation: &Invocation, forced: bool) {
        self.cancelled.lock().push((invocation.operation, forced));
        self.cancel.notify_waiters();
    }
}

fn tool(name: &str) -> FunctionToolInfo {
    FunctionToolInfo {
        spec: ToolSpec {
            provider_tool: None,
            name: name.into(),
            description: "Find a slot.".into(),
            json_schema: json!({"type": "object", "properties": {"day": {"type": "string"}}}),
            flags: Default::default(),
        },
        raw_schema: false,
        needs_approval: None,
        on_duplicate: DuplicateMode::Allow,
        duplicate_scope: DuplicateScope::Name,
        retries: None,
        remote: None,
        local_agent: None,
    }
}

struct Setup {
    handle: ActiveRun,
    updates: mpsc::Receiver<RunUpdate>,
    host: Arc<FakeHost>,
    closed: Arc<AtomicUsize>,
    spans: Arc<Spans>,
}

/// The spans a run recorded.
#[derive(Default)]
struct Spans(Mutex<Vec<lk_agents_abi::telemetry::record::SpanRecord>>);

impl lk_agents_abi::telemetry::record::RecordSink for Spans {
    fn record(&self, record: lk_agents_abi::telemetry::record::Record) {
        if let lk_agents_abi::telemetry::record::Record::Span(span) = record {
            self.0.lock().push(span);
        }
    }
}

fn setup(
    replies: Vec<Reply>,
    body: Body,
    output: OutputSpec,
    registry: Arc<dyn RefRegistry>,
) -> Setup {
    setup_in(None, replies, body, output, registry)
}

/// The run of a handler, in the endpoint turn `turn`.
fn setup_in(
    turn: Option<output::Target>,
    replies: Vec<Reply>,
    body: Body,
    output: OutputSpec,
    registry: Arc<dyn RefRegistry>,
) -> Setup {
    let closed = Arc::new(AtomicUsize::new(0));
    let spans = Arc::new(Spans::default());
    let llm = Arc::new(ScriptedLlm { replies: Mutex::new(replies.into()), closed: closed.clone() });
    let host = FakeHost::new(body, registry.clone());
    let agent = AgentDefinition {
        name: "scheduler".into(),
        instructions: "Book.".into(),
        dynamic_instructions: false,
        tools: vec![tool("find_slot")],
        output,
        retries: Retries::default(),
    };
    let input = RunInput {
        invocation_id: "run_1".into(),
        id_seed: 0,
        opening: lk_agents_core::agent_run::Opening::Message(Box::new(ChatMessage::text(
            "m1",
            Role::User,
            "Monday?",
            std::time::UNIX_EPOCH,
        ))),
        history: vec![],
        delegated: false,
        mode: Mode::Text,
        llm: Some(LlmRef { id: ResourceId(1), provider: ProviderId::of_label("scripted") }),
        wall: WallAnchor { wall: 0.0, at: Ts::ZERO },
        cleanup_timeout: Duration::from_secs(5),
    };
    let entry = Invocation {
        operation: 0,
        speech: None,
        invocation_id: "run_1".into(),
        agent_name: "scheduler".into(),
        execution_id: None,
        frame_id: None,
        history: Vec::new(),
        function_call: None,
        approval: None,
        host_context: Some(HostRef::new(0, &registry)),
    };
    let setup = RunSetup {
        input_answers: Default::default(),
        tools_host: None,
        llm,
        host: host.clone(),
        clock: Arc::new(RealClock::new()),
        conn_options: Default::default(),
        entry,
    };
    let spawner: Arc<dyn Spawner> = Arc::new(lk_agents_net::task::TokioSpawner::current());
    let (handle, updates) =
        start_with_output(&spawner, agent, input, setup, run_span(&spans), 4, turn).unwrap();
    *host.progress.lock() = Some(handle.progress());
    Setup { handle, updates, host, closed, spans }
}

async fn drain(updates: &mut mpsc::Receiver<RunUpdate>) -> Vec<RunUpdate> {
    let mut all = Vec::new();
    while let Some(update) = updates.recv().await {
        all.push(update);
    }
    all
}

fn finished(updates: &[RunUpdate]) -> Result<&RunSettled, &RunError> {
    match updates.last() {
        Some(RunUpdate::Finished(settled)) => Ok(settled),
        Some(RunUpdate::Failed { error, .. }) => Err(error),
        other => panic!("the last update is not the result: {other:?}"),
    }
}

#[tokio::test(start_paused = true)]
async fn agent_run_retries_a_retryable_llm_failure() {
    let mut s = setup(
        vec![
            Reply::Fail(lk_agents_abi::errors::ApiError::connection(Some("temporary".into()))),
            Reply::Text("Recovered"),
        ],
        Body::Reports,
        OutputSpec::Text { validated: false },
        Arc::new(Registry::default()),
    );
    let updates = drain(&mut s.updates).await;
    assert!(finished(&updates).is_ok(), "{updates:?}");
    assert_eq!(s.closed.load(Ordering::SeqCst), 1);
}

#[tokio::test(start_paused = true)]
async fn agent_run_does_not_replay_delivered_output() {
    let mut s = setup(
        vec![Reply::TextThenFail("Already delivered")],
        Body::Reports,
        OutputSpec::Text { validated: false },
        Arc::new(Registry::default()),
    );
    let updates = drain(&mut s.updates).await;
    assert!(finished(&updates).is_err(), "{updates:?}");
    assert_eq!(s.closed.load(Ordering::SeqCst), 1);
}

#[tokio::test(start_paused = true)]
async fn agent_run_honors_a_gateway_retry_refusal() {
    let mut s = setup(
        vec![Reply::Fail(
            lk_agents_abi::errors::ApiError::from_http("project out of credits", 429, None)
                .into_final(),
        )],
        Body::Reports,
        OutputSpec::Text { validated: false },
        Arc::new(Registry::default()),
    );
    let updates = drain(&mut s.updates).await;
    assert!(finished(&updates).is_err(), "{updates:?}");
    assert!(format!("{updates:?}").contains("project out of credits"));
}

// Catches: a tool body's `ctx.update` that never reaches the stream, or one attributed to the
// wrong call or arriving after the call's result.
#[tokio::test(start_paused = true)]
async fn a_tool_bodys_progress_streams_before_its_result() {
    let mut s = setup(
        vec![Reply::Call("find_slot", json!({"day": "Monday"})), Reply::Text("Monday 9:00.")],
        Body::Reports,
        OutputSpec::Text { validated: false },
        Arc::new(Registry::default()),
    );
    let updates = drain(&mut s.updates).await;
    let progress = updates.iter().position(|u| {
        matches!(u, RunUpdate::Stream(StreamEvent::Progress { call_id, message, .. })
            if call_id == "call_find_slot" && message == "halfway")
    });
    let result =
        updates.iter().position(|u| matches!(u, RunUpdate::Stream(StreamEvent::ToolResult { .. })));
    assert!(progress.is_some() && progress < result, "{updates:?}");
    assert!(finished(&updates).is_ok());
}

// Catches: pressure dropping progress, or an admission waiting forever after its run ends.
#[tokio::test(start_paused = true)]
async fn progress_waits_for_capacity_and_ends_when_the_receiver_closes() {
    use futures_util::FutureExt as _;
    let (tx, mut rx) = mpsc::channel(1);
    let owner = Arc::new(TaskSet::default());
    let spawner: Arc<dyn Spawner> = Arc::new(lk_agents_net::task::TokioSpawner::current());
    let progress = Progress::new("source".into(), tx, &owner, spawner, false);
    let operation = progress.open(1, CallId(1));
    progress.report(1, "first".into()).await.unwrap();
    let mut waiting = progress.enqueue(1, "second".into(), false);
    assert!((&mut waiting).now_or_never().is_none());
    assert!(
        matches!(rx.recv().await, Some((_, execution::Report::Progress { message, .. })) if message == "first")
    );
    waiting.await.unwrap();
    let mut waiting = progress.enqueue(1, "after close".into(), false);
    assert!((&mut waiting).now_or_never().is_none());
    drop(rx);
    assert!(waiting.await.is_err());
    operation.settle().await;
    assert!(owner.wait_empty(&RealClock::new(), None).await);
}

// Catches: a callback run without its call's invocation scope (or a scope leaking into another
// callback), the operation entry not captured once, or a host value kept after the run.
#[tokio::test(start_paused = true)]
async fn each_callback_runs_under_its_own_invocation_and_everything_is_released() {
    let registry = Arc::new(Registry::default());
    let mut s = setup(
        vec![Reply::Call("find_slot", json!({"day": "Monday"})), Reply::Text("Monday 9:00.")],
        Body::Returns,
        OutputSpec::Text { validated: false },
        registry.clone(),
    );
    let updates = drain(&mut s.updates).await;
    let Ok(settled) = finished(&updates) else { panic!() };
    assert_eq!(
        settled.result.outcome,
        RunOutcome::Completed { output: Output::Text("Monday 9:00.".into()) }
    );
    assert!(updates.iter().any(|u| matches!(u, RunUpdate::Stream(StreamEvent::ToolResult { output, .. }) if output == "9:00 is free")));

    let recorded_call = settled
        .result
        .new_messages
        .iter()
        .find_map(|item| match item {
            lk_agents_abi::ChatItem::FunctionCall(call) => Some(call),
            _ => None,
        })
        .expect("the original tool call is recorded");
    assert_eq!(recorded_call.extra["application_receipt"], "confirmed-appointment");

    let seen = s.host.seen.lock().clone();
    let callbacks: Vec<_> = seen
        .iter()
        .map(|(c, i)| (*c, i.function_call.as_ref().map(|f| f.call_id.clone())))
        .collect();
    assert_eq!(
        callbacks,
        [
            ("tools", None),
            ("prepare", Some("call_find_slot".into())),
            ("run", Some("call_find_slot".into())),
            ("tools", None),
        ]
    );
    assert!(
        seen.iter().all(|(_, i)| i.invocation_id == "run_1"
            && i.host_context.as_ref().map(HostRef::id) == Some(0))
    );
    assert_ne!(seen[0].1.operation, seen[1].1.operation);
    // The run is one `agent_run`; its tool call's body runs in its `function_tool`, its model
    // requests and other callbacks in the run's span.
    let spans = s.spans.0.lock().clone();
    let named = |name: &str| spans.iter().filter(|s| s.name == name).cloned().collect::<Vec<_>>();
    let [run] = named("agent_run").try_into().unwrap();
    let [tool] = named("function_tool").try_into().unwrap();
    assert_eq!(tool.parent, Some(run.context.span_id));
    // With message capture, the tool's description.
    let description = tool.attributes.iter().find(|(k, _)| k == "gen_ai.tool.description");
    assert_eq!(
        description.map(|(_, v)| v),
        Some(&lk_agents_abi::telemetry::record::Value::String("Find a slot.".into()))
    );
    assert_eq!(named("llm_request").len(), 2);
    assert!(named("llm_request").iter().all(|r| r.parent == Some(run.context.span_id)));
    for (callback, span) in s.host.under.lock().iter() {
        let expected = if *callback == "run" { tool.context } else { run.context };
        assert_eq!(*span, Some(expected), "{callback}");
    }
    drop(seen);
    drop(s);
    // The prepared arguments, and every copy of the captured entry context, released.
    assert_eq!(registry.released.load(Ordering::SeqCst), 2);
}

// Catches: cancellation not reaching the running body through the host, or the run
// settling before the body reported back.
#[tokio::test(start_paused = true)]
async fn cancel_reaches_the_running_tool_through_the_host_and_waits_for_it() {
    let mut s = setup(
        vec![Reply::Call("find_slot", json!({"day": "Monday"}))],
        Body::UntilCancelled,
        OutputSpec::Text { validated: false },
        Arc::new(Registry::default()),
    );
    while !s.host.seen.lock().iter().any(|(c, _)| *c == "run") {
        tokio::task::yield_now().await;
    }
    s.handle.cancel();
    let updates = drain(&mut s.updates).await;
    assert!(matches!(finished(&updates), Err(RunError::Cancelled)));
    assert!(!updates.iter().any(|u| matches!(u, RunUpdate::IncompleteCleanup(_))));
    let run_operation = s.host.seen.lock().iter().find(|(c, _)| *c == "run").unwrap().1.operation;
    assert_eq!(*s.host.cancelled.lock(), [(run_operation, false)]);
}

/// A handler's turn that closes when its token is cancelled.
#[derive(Default)]
struct ClosingTurn(Arc<lk_agents_net::task::Cancellation>);

impl lk_agents_abi::a2a::turn::HandlerPort for ClosingTurn {
    fn closing(&self) -> Option<Arc<dyn lk_agents_abi::invoke::Cancellation>> {
        Some(self.0.clone())
    }
    fn checkpoint(&self) -> lk_agents_abi::BoxFuture<'_, bool> {
        Box::pin(async { false })
    }
    fn save_session(
        &self,
        state: Value,
        _: Vec<lk_agents_abi::ChatItem>,
    ) -> lk_agents_abi::BoxFuture<'_, Result<Value, lk_agents_abi::storage::StorageError>> {
        Box::pin(async { Ok(state) })
    }
    fn progress(&self, _: String) -> lk_agents_abi::BoxFuture<'_, ()> {
        Box::pin(async {})
    }
    fn token(&self, _: String) -> lk_agents_abi::BoxFuture<'_, ()> {
        Box::pin(async {})
    }
}

// Catches: a lost endpoint turn whose run only asks its tool to stop, or an earlier ask
// swallowing the turn's own cancel.
#[tokio::test(start_paused = true)]
async fn a_closing_turn_forces_its_runs_tool_cancel() {
    for asked_first in [false, true] {
        let turn = ClosingTurn::default();
        let closing = turn.0.clone();
        let s = setup_in(
            Some(output::Target::Handler(Arc::new(turn))),
            vec![Reply::Call("find_slot", json!({"day": "Monday"}))],
            Body::Stuck,
            OutputSpec::Text { validated: false },
            Arc::new(Registry::default()),
        );
        let cancelled = || s.host.cancelled.lock().iter().map(|(_, f)| *f).collect::<Vec<_>>();
        while !s.host.seen.lock().iter().any(|(c, _)| *c == "run") {
            tokio::task::yield_now().await;
        }
        if asked_first {
            s.handle.cancel();
            while cancelled().is_empty() {
                tokio::task::yield_now().await;
            }
        }
        lk_agents_net::task::Cancellation::cancel(&closing);
        s.handle.cancel();
        let forced = async {
            while cancelled().last() != Some(&true) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(1), forced).await.expect("the tool runs on");
        assert_eq!(cancelled().len(), 1 + usize::from(asked_first));
    }
}

// Catches: a body that never settles holding the run forever, or the deadline
// passing silently.
#[tokio::test(start_paused = true)]
async fn a_body_that_ignores_cancel_is_reported_incomplete_at_the_deadline() {
    let mut s = setup(
        vec![Reply::Call("find_slot", json!({"day": "Monday"}))],
        Body::Stuck,
        OutputSpec::Text { validated: false },
        Arc::new(Registry::default()),
    );
    while !s.host.seen.lock().iter().any(|(c, _)| *c == "run") {
        tokio::task::yield_now().await;
    }
    s.handle.cancel();
    let mut updates = Vec::new();
    while let Some(update) = s.updates.recv().await {
        let last = matches!(update, RunUpdate::Finished(_) | RunUpdate::Failed { .. });
        updates.push(update);
        if last {
            break;
        }
    }
    assert!(
        matches!(&updates[updates.len() - 2], RunUpdate::IncompleteCleanup(pending) if pending.len() == 1)
    );
    assert!(matches!(finished(&updates), Err(RunError::Cancelled)));
}

// Catches: a cancelled model request left streaming, or its stream dropped without its close.
#[tokio::test(start_paused = true)]
async fn cancel_closes_the_model_stream_in_flight() {
    let mut s = setup(
        vec![Reply::Hang],
        Body::Returns,
        OutputSpec::Text { validated: false },
        Arc::new(Registry::default()),
    );
    let Some(RunUpdate::Stream(StreamEvent::TextDelta { .. })) = s.updates.recv().await else {
        panic!()
    };
    s.handle.cancel();
    let updates = drain(&mut s.updates).await;
    assert!(matches!(finished(&updates), Err(RunError::Cancelled)));
    assert_eq!(s.closed.load(Ordering::SeqCst), 1);
}

// Catches: the host's runner accepting a definition the core refuses (the error surfacing only on
// the first run), or a run whose stream ends before the settled result, or whose result is not the
// model's text.
#[tokio::test]
async fn the_runner_refuses_an_invalid_definition_and_streams_a_run_to_its_result() {
    use lk_agents_abi::agent::run::{AgentRunner as _, Output, RunRequest};

    let registry: Arc<dyn RefRegistry> = Arc::new(Registry::default());
    let llm = || -> Arc<dyn Llm> {
        Arc::new(ScriptedLlm {
            replies: Mutex::new(vec![Reply::Text("Monday works.")].into()),
            closed: Arc::new(AtomicUsize::new(0)),
        })
    };
    let host = FakeHost::new(Body::Returns, registry.clone());
    let definition = |tools: Vec<FunctionToolInfo>| AgentDefinition {
        name: "scheduler".into(),
        instructions: "Book.".into(),
        dynamic_instructions: false,
        tools,
        output: OutputSpec::Text { validated: false },
        retries: Retries::default(),
    };
    let invalid = definition(vec![tool("find_slot"), tool("find_slot")]);
    let refused = super::Runner::new(
        &lk_agents_net::env::ProcessEnv::current_runtime(),
        invalid,
        llm(),
        host.clone(),
    )
    .err()
    .expect("refused");
    assert!(refused.0.contains("find_slot"), "{refused}");

    let runner = super::Runner::new(
        &lk_agents_net::env::ProcessEnv::current_runtime(),
        definition(vec![]),
        llm(),
        host,
    )
    .unwrap();
    let mut updates = runner
        .run(RunRequest {
            output: None,
            tools_host: None,
            execution_id: None,
            invocation_id: "run_1".into(),
            message: lk_agents_abi::ChatItem::Message(ChatMessage::text(
                "m1",
                Role::User,
                "Monday?",
                std::time::UNIX_EPOCH,
            )),
            history: vec![],
            delegated: false,
            conn_options: Default::default(),
            host_context: HostRef::new(0, &registry),
            parent: None,
        })
        .unwrap();
    let mut last = None;
    while let Some(update) = updates.next().await.unwrap() {
        last = Some(update);
    }
    let Some(RunUpdate::Finished(settled)) = last else { panic!("{last:?}") };
    let RunOutcome::Completed { output: Output::Text(text) } = settled.result.outcome else {
        panic!("{:?}", settled.result.outcome)
    };
    assert_eq!(text, "Monday works.");
}

/// An `agent_run` span recording to `spans`.
fn run_span(
    spans: &Arc<Spans>,
) -> lk_agents_telemetry::ScopedSpan<lk_agents_abi::telemetry::spans::text::AgentRun> {
    let tracer = lk_agents_telemetry::Tracer::new(spans.clone(), Arc::new(RealClock::new()), 9);
    telemetry::start(
        &tracer.root(),
        lk_agents_abi::telemetry::spans::text::AgentRun {
            operation: lk_agents_abi::telemetry::spans::common::GenAiOperation::InvokeAgent,
            agent_name: "scheduler".into(),
        },
    )
}
