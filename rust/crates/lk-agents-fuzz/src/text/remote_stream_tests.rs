//! A live task stream dies after the peer committed the work, or a follow-up to it is refused.
//! The original call keeps the same task (followed again, read once, or never let go) and never
//! resends the business request.

use super::bound_cancellation::invocation;
use super::*;
use futures_util::StreamExt as _;
use lk_agents_abi::a2a::client::AgentClientError;
use lk_agents_abi::a2a::remote::{RemoteEvent, RemoteInteraction as _};
use lk_agents_abi::delegation::remote::{A2AJournalPayload, A2AResponse};
use lk_agents_abi::llm::tool_executor::ToolOutcome;
use lk_agents_abi::session::remote::{RemoteAgentView as _, RemoteTaskView as _};
use lk_agents_runtime::net::http::port::ResponseBody;
use lk_agents_runtime::net::signal;

/// How the peer answers a resubscription after the first stream dropped.
#[derive(Clone, Copy, PartialEq)]
enum Resubscribe {
    /// The stream continues from the task's current snapshot.
    Streams,
    /// The peer refuses the subscription; its task is read once instead.
    Refused,
    /// The resubscribed stream dies again before any progress, every time.
    AlwaysDrops,
}

/// The production client over a peer that streams SSE and can lose a stream mid-task.
struct StreamingPeer {
    resubscribe: Resubscribe,
    sends: Mutex<u32>,
    subscriptions: Mutex<u32>,
    reads: Mutex<u32>,
}

fn sse(id: &a2a::JsonRpcId, events: &[Value]) -> Vec<Result<bytes::Bytes, AttemptFailure>> {
    events
        .iter()
        .map(|event| {
            let response = json!({"jsonrpc":"2.0","id":id,"result":event});
            Ok(bytes::Bytes::from(format!("data: {response}\n\n")))
        })
        .collect()
}

fn lost() -> Result<bytes::Bytes, AttemptFailure> {
    Err(AttemptFailure::Connection("the stream died after the booking committed".into()))
}

fn working(artifacts: Value) -> Value {
    json!({"task":{"id":"booking","contextId":"trip","status":{"state":"TASK_STATE_WORKING"},
        "artifacts":artifacts}})
}

fn first_chunk() -> Value {
    json!([{"artifactId":"receipt","parts":[{"text":"Booked "}]}])
}

impl HttpExchangePort for StreamingPeer {
    fn send<'a>(
        &'a self,
        method: Method,
        request: HttpRequest,
        _policy: ResponsePolicy,
        reporter: Reporter<(u32, Sent)>,
        attempt: u32,
    ) -> BoxFuture<'a, Result<HttpResponse, AttemptFailure>> {
        Box::pin(async move {
            reporter.report((attempt, Sent::Connected)).await;
            reporter.report((attempt, Sent::RequestWritten)).await;
            let json_body = |value: Value| vec![Ok(bytes::Bytes::from(value.to_string()))];
            let (content_type, body) = if method == Method::GET {
                (
                    "application/json",
                    json_body(json!({"name":"booking","version":"1",
                    "description":"Book a seat","defaultInputModes":["text/plain"],
                    "defaultOutputModes":["text/plain"],"skills":[],
                    "supportedInterfaces":[{"url":format!("{ENDPOINT}/rpc"),
                        "protocolBinding":"JSONRPC","protocolVersion":"1.0"}],
                    "capabilities":{"streaming":true}})),
                )
            } else {
                let rpc: a2a::JsonRpcRequest = serde_json::from_slice(&request.body).unwrap();
                match rpc.method.as_str() {
                    a2a::methods::SEND_STREAMING_MESSAGE => {
                        *self.sends.lock() += 1;
                        // The peer booked the seat, streamed its first chunk, then the socket died.
                        let mut body = sse(
                            &rpc.id,
                            &[
                                working(json!([])),
                                json!({"artifactUpdate":{"taskId":"booking","contextId":"trip",
                                "artifact":first_chunk()[0].clone()}}),
                            ],
                        );
                        body.push(lost());
                        ("text/event-stream", body)
                    }
                    a2a::methods::SUBSCRIBE_TO_TASK => {
                        *self.subscriptions.lock() += 1;
                        match self.resubscribe {
                            Resubscribe::Refused => (
                                "application/json",
                                json_body(json!({
                                "jsonrpc":"2.0","id":rpc.id,"error":{
                                    "code":a2a::error_code::UNSUPPORTED_OPERATION,
                                    "message":"subscriptions are unavailable"}})),
                            ),
                            Resubscribe::AlwaysDrops => {
                                let mut body = sse(&rpc.id, &[working(first_chunk())]);
                                body.push(lost());
                                ("text/event-stream", body)
                            }
                            Resubscribe::Streams => (
                                "text/event-stream",
                                sse(
                                    &rpc.id,
                                    &[
                                        working(first_chunk()),
                                        json!({"artifactUpdate":{"taskId":"booking","contextId":"trip",
                                    "artifact":{"artifactId":"receipt","parts":[{"text":"Friday"}]},
                                    "append":true,"lastChunk":true}}),
                                        json!({"statusUpdate":{"taskId":"booking","contextId":"trip",
                                    "status":{"state":"TASK_STATE_COMPLETED"}}}),
                                    ],
                                ),
                            ),
                        }
                    }
                    a2a::methods::GET_TASK => {
                        *self.reads.lock() += 1;
                        (
                            "application/json",
                            json_body(json!({"jsonrpc":"2.0","id":rpc.id,
                            "result":{"id":"booking","contextId":"trip",
                                "status":{"state":"TASK_STATE_COMPLETED"},
                                "artifacts":[{"artifactId":"receipt","parts":[
                                    {"text":"Booked "},{"text":"Friday"}]}]}})),
                        )
                    }
                    method => panic!("a lost stream never sends {method}"),
                }
            };
            let mut headers = HeaderMap::new();
            headers.insert("content-type", content_type.parse().unwrap());
            Ok(HttpResponse {
                status: StatusCode::OK,
                headers,
                body: Box::pin(futures_util::stream::iter(body)),
            })
        })
    }
}

#[tokio::test(start_paused = true)]
async fn a_lost_task_stream_is_resubscribed_without_resending_or_repeating_artifacts() {
    lost_stream(Resubscribe::Streams).await;
}

#[tokio::test(start_paused = true)]
async fn a_refused_resubscription_reads_the_task_once_instead_of_resending() {
    lost_stream(Resubscribe::Refused).await;
}

#[tokio::test(start_paused = true)]
async fn a_stream_that_keeps_dying_leaves_the_outcome_unknown_within_the_retry_policy() {
    lost_stream(Resubscribe::AlwaysDrops).await;
}

async fn lost_stream(resubscribe: Resubscribe) {
    let clock: Arc<dyn Clock> = Arc::new(lk_agents_runtime::net::clock::SimClock::new());
    let env = environment(clock.clone());
    let database = Store::open(173, false, clock.clone()).await;
    let store = ContextStore::bound(
        database.backend.clone(),
        database.thread_id.clone(),
        PARTITION_KEY.into(),
        env.tracer.root(),
    )
    .await
    .unwrap();
    let (owner, updates, binding, view) = owner(&env, store.clone()).await;
    let peer = Arc::new(StreamingPeer {
        resubscribe,
        sends: Mutex::new(0),
        subscriptions: Mutex::new(0),
        reads: Mutex::new(0),
    });
    let client = AgentClient::with_transport(
        ENDPOINT.into(),
        None,
        Default::default(),
        peer.clone(),
        (env.process.spawner)().unwrap(),
        clock.clone(),
    )
    .unwrap();
    let interaction = interaction();
    let (ready, _) = signal::once();
    let options = lk_agents_abi::ApiConnectOptions::default();
    let request = invocation(&env, owner.clone(), ready, options);
    let result = interaction.run_with_client(&env.process, client, request).await;
    interaction.settled().await;
    assert_eq!(*peer.sends.lock(), 1, "a lost connection never restarts the booking");
    let task =
        view.remote_agents().remove(ENDPOINT).unwrap().tasks().unwrap().remove("booking").unwrap();
    match resubscribe {
        Resubscribe::Streams | Resubscribe::Refused => {
            let Ok(RemoteEvent::Outcome { outcome: ToolOutcome::Value { text, .. } }) = result
            else {
                panic!("the recovered task delivers its result: {result:?}")
            };
            assert_eq!(text.matches("Booked").count(), 1, "{text}");
            assert!(text.contains("Booked Friday"), "{text}");
            let saved = task.task().unwrap();
            assert_eq!(saved.status.state, a2a::TaskState::Completed);
            let parts: Vec<_> = saved.artifacts.unwrap()[0]
                .parts
                .iter()
                .filter_map(|part| part.as_text().map(str::to_owned))
                .collect();
            assert_eq!(parts, ["Booked ", "Friday"], "a snapshot never appends twice");
            assert_eq!(*peer.subscriptions.lock(), 1);
            let reads = u32::from(resubscribe == Resubscribe::Refused);
            assert_eq!(*peer.reads.lock(), reads);
        }
        Resubscribe::AlwaysDrops => {
            assert!(result.is_err(), "a task that cannot be observed is not a result");
            assert_eq!(task.task().unwrap().status.state, a2a::TaskState::Working);
            assert_eq!(
                *peer.subscriptions.lock(),
                options.max_retry,
                "recovery without progress stops within the connection policy"
            );
        }
    }
    assert_eq!(
        Box::new(updates).close(clock.now().saturating_add(Duration::from_secs(15))).await,
        Closed::Clean
    );
    binding.close();
    store.finish_session(false).await.unwrap();
    assert!(!database.held(PARTITION_KEY).await);
}

/// A peer whose task stream dies after `working`: it is then unreachable for `down_for`, and
/// answers each read with the next of `answers`, repeating the last: a task state, or a refusal
/// (`not found`, `forbidden`) or an `internal error`.
struct ReadingPeer {
    clock: Arc<dyn Clock>,
    down_for: Duration,
    down_until: Mutex<Ts>,
    answers: Mutex<Vec<&'static str>>,
    sends: Mutex<u32>,
    subscriptions: Mutex<u32>,
    reads: Mutex<u32>,
    cancellations: Mutex<u32>,
}

fn read_answer(state: &str) -> Value {
    match state {
        "completed" => json!({"id":"booking","contextId":"trip",
            "status":{"state":"TASK_STATE_COMPLETED"},
            "artifacts":[{"artifactId":"receipt","parts":[{"text":"Booked Friday"}]}]}),
        "failed" => json!({"id":"booking","contextId":"trip","status":{"state":"TASK_STATE_FAILED",
            "message":{"messageId":"lost","role":"ROLE_AGENT",
                "parts":[{"text":"the worker was lost"}]}}}),
        "checking seats" => json!({"id":"booking","contextId":"trip",
            "status":{"state":"TASK_STATE_WORKING","message":{"messageId":"seats",
                "role":"ROLE_AGENT","parts":[{"text":"checking seats"}]}}}),
        state => json!({"id":"booking","contextId":"trip","status":{"state":state}}),
    }
}

impl HttpExchangePort for ReadingPeer {
    fn send<'a>(
        &'a self,
        method: Method,
        request: HttpRequest,
        _policy: ResponsePolicy,
        reporter: Reporter<(u32, Sent)>,
        attempt: u32,
    ) -> BoxFuture<'a, Result<HttpResponse, AttemptFailure>> {
        Box::pin(async move {
            let json_body = |value: Value| vec![Ok(bytes::Bytes::from(value.to_string()))];
            let (content_type, body) = if method == Method::GET {
                reporter.report((attempt, Sent::Connected)).await;
                reporter.report((attempt, Sent::RequestWritten)).await;
                (
                    "application/json",
                    json_body(json!({"name":"booking","version":"1",
                    "description":"Book a seat","defaultInputModes":["text/plain"],
                    "defaultOutputModes":["text/plain"],"skills":[],
                    "supportedInterfaces":[{"url":format!("{ENDPOINT}/rpc"),
                        "protocolBinding":"JSONRPC","protocolVersion":"1.0"}],
                    "capabilities":{"streaming":true}})),
                )
            } else {
                let rpc: a2a::JsonRpcRequest = serde_json::from_slice(&request.body).unwrap();
                if rpc.method != a2a::methods::SEND_STREAMING_MESSAGE
                    && self.clock.now() < *self.down_until.lock()
                {
                    return Err(AttemptFailure::Connection("the desk is down".into()));
                }
                reporter.report((attempt, Sent::Connected)).await;
                reporter.report((attempt, Sent::RequestWritten)).await;
                let result = |value: Value| json!({"jsonrpc":"2.0","id":rpc.id,"result":value});
                match rpc.method.as_str() {
                    a2a::methods::SEND_STREAMING_MESSAGE => {
                        *self.sends.lock() += 1;
                        *self.down_until.lock() = self.clock.now().saturating_add(self.down_for);
                        let mut body = sse(&rpc.id, &[working(json!([]))]);
                        body.push(lost());
                        ("text/event-stream", body)
                    }
                    a2a::methods::SUBSCRIBE_TO_TASK => {
                        *self.subscriptions.lock() += 1;
                        (
                            "application/json",
                            json_body(json!({"jsonrpc":"2.0","id":rpc.id,"error":{
                                "code":a2a::error_code::UNSUPPORTED_OPERATION,
                                "message":"task subscriptions are not supported"}})),
                        )
                    }
                    a2a::methods::GET_TASK => {
                        *self.reads.lock() += 1;
                        let state = if *self.cancellations.lock() > 0 {
                            "TASK_STATE_CANCELED"
                        } else {
                            let mut answers = self.answers.lock();
                            if answers.len() > 1 { answers.remove(0) } else { answers[0] }
                        };
                        let error = |code: i32, message: &str| {
                            json_body(json!({"jsonrpc":"2.0","id":rpc.id,"error":{
                                "code":code,"message":message}}))
                        };
                        match state {
                            "forbidden" => {
                                return Err(AttemptFailure::Rejected {
                                    status: 403,
                                    message: "the caller may not read this thread".into(),
                                    request_id: None,
                                    retryable: None,
                                });
                            }
                            "not found" => (
                                "application/json",
                                error(
                                    a2a::error_code::TASK_NOT_FOUND,
                                    "task booking is not in thread trip",
                                ),
                            ),
                            "internal error" => (
                                "application/json",
                                error(a2a::error_code::INTERNAL_ERROR, "storage unavailable"),
                            ),
                            state => ("application/json", json_body(result(read_answer(state)))),
                        }
                    }
                    a2a::methods::CANCEL_TASK => {
                        *self.cancellations.lock() += 1;
                        ("application/json", json_body(result(read_answer("TASK_STATE_CANCELED"))))
                    }
                    method => panic!("a task being read never sends {method}"),
                }
            };
            let mut headers = HeaderMap::new();
            headers.insert("content-type", content_type.parse().unwrap());
            Ok(HttpResponse {
                status: StatusCode::OK,
                headers,
                body: Box::pin(futures_util::stream::iter(body)),
            })
        })
    }
}

#[tokio::test(start_paused = true)]
async fn a_working_task_whose_stream_is_lost_is_read_until_it_ends() {
    let (result, peer, _, _) =
        reading(Duration::ZERO, vec!["TASK_STATE_WORKING", "TASK_STATE_WORKING", "failed"], false)
            .await;
    assert!(
        matches!(&result, Ok(RemoteEvent::Outcome { outcome: ToolOutcome::ToolError(text) })
            if text.contains("the worker was lost")),
        "the task's end reaches the original call: {result:?}"
    );
    assert_eq!(*peer.subscriptions.lock(), 1, "a refused subscription is not asked again");
}

#[tokio::test(start_paused = true)]
async fn each_changed_answer_of_a_read_task_is_journaled() {
    let answers = vec!["TASK_STATE_WORKING", "checking seats", "failed"];
    let (result, _, _, snapshots) = reading(Duration::ZERO, answers, false).await;
    assert!(result.is_ok(), "the task's end reaches the original call: {result:?}");
    assert_eq!(
        snapshots,
        [
            (a2a::TaskState::Working, None),
            (a2a::TaskState::Working, Some("seats".into())),
            (a2a::TaskState::Failed, Some("lost".into())),
        ],
        "each read's answer is journaled as it was read, once"
    );
}

#[tokio::test(start_paused = true)]
async fn a_desk_down_longer_than_the_retry_count_allows_is_read_until_it_ends() {
    let answers = vec!["TASK_STATE_WORKING", "completed"];
    let (result, _, _, _) = reading(Duration::from_secs(40), answers, false).await;
    assert!(
        matches!(&result, Ok(RemoteEvent::Outcome { outcome: ToolOutcome::Value { text, .. } })
            if text.contains("Booked Friday")),
        "the task's result reaches the original call: {result:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_desk_down_for_a_minute_ends_the_call() {
    let (result, _, waited, _) =
        reading(Duration::from_secs(3600), vec!["TASK_STATE_WORKING"], false).await;
    assert!(result.is_err(), "an unreachable desk ends the call: {result:?}");
    assert!(waited >= Duration::from_secs(60), "reads fail for a minute first: {waited:?}");
    assert!(waited < Duration::from_secs(90), "and not much longer: {waited:?}");
}

#[tokio::test(start_paused = true)]
async fn a_refusal_of_a_read_ends_the_call_at_once() {
    for (refusal, said) in [("not found", "-32001"), ("forbidden", "403")] {
        let (result, _, waited, _) = reading(Duration::ZERO, vec![refusal], false).await;
        assert!(
            matches!(&result, Err(error) if error.to_string().contains(said)),
            "the peer's refusal ends the call: {result:?}"
        );
        assert!(waited < Duration::from_secs(1), "{refusal} is not read again: {waited:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn an_internal_error_on_a_read_is_read_again() {
    let answers = vec!["internal error", "TASK_STATE_WORKING", "completed"];
    let (result, _, _, _) = reading(Duration::ZERO, answers, false).await;
    assert!(
        matches!(&result, Ok(RemoteEvent::Outcome { outcome: ToolOutcome::Value { text, .. } })
            if text.contains("Booked Friday")),
        "the task's result reaches the original call: {result:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_cancel_ends_the_wait_for_a_working_task() {
    let (result, peer, _, _) = reading(Duration::ZERO, vec!["TASK_STATE_WORKING"], true).await;
    assert!(result.is_ok(), "the canceled task ends the call: {result:?}");
    assert_eq!(*peer.cancellations.lock(), 1);
}

/// The call's result, the peer, how long the call ran, and the journaled reads: each task
/// snapshot's state and status message id.
async fn reading(
    down_for: Duration,
    answers: Vec<&'static str>,
    cancel: bool,
) -> (
    Result<RemoteEvent, AgentClientError>,
    Arc<ReadingPeer>,
    Duration,
    Vec<(a2a::TaskState, Option<String>)>,
) {
    let clock: Arc<dyn Clock> = Arc::new(lk_agents_runtime::net::clock::SimClock::new());
    let env = environment(clock.clone());
    let database = Store::open(175, false, clock.clone()).await;
    let store = ContextStore::bound(
        database.backend.clone(),
        database.thread_id.clone(),
        PARTITION_KEY.into(),
        env.tracer.root(),
    )
    .await
    .unwrap();
    let (owner, updates, binding, view) = owner(&env, store.clone()).await;
    let peer = Arc::new(ReadingPeer {
        clock: clock.clone(),
        down_for,
        down_until: Mutex::new(Ts::ZERO),
        answers: Mutex::new(answers),
        sends: Mutex::new(0),
        subscriptions: Mutex::new(0),
        reads: Mutex::new(0),
        cancellations: Mutex::new(0),
    });
    let client = AgentClient::with_transport(
        ENDPOINT.into(),
        None,
        Default::default(),
        peer.clone(),
        (env.process.spawner)().unwrap(),
        clock.clone(),
    )
    .unwrap();
    let interaction = interaction();
    let (ready, _) = signal::once();
    let request = invocation(&env, owner, ready, Default::default());
    let started = clock.now();
    let running = interaction.run_with_client(&env.process, client, request);
    tokio::pin!(running);
    if cancel {
        while *peer.reads.lock() < 2 {
            tokio::select! {
                biased;
                result = &mut running => panic!("the working task is still read: {result:?}"),
                () = tokio::time::sleep(Duration::from_millis(100)) => {}
            }
        }
        let task = view
            .remote_agents()
            .remove(ENDPOINT)
            .unwrap()
            .tasks()
            .unwrap()
            .remove("booking")
            .unwrap();
        let cancellation = task.cancel(&env.process);
        tokio::pin!(cancellation);
        tokio::select! {
            biased;
            canceled = &mut cancellation => canceled.unwrap(),
            result = &mut running => panic!("the cancel was never answered: {result:?}"),
        }
    }
    let result = running.await;
    let waited = clock.now().saturating_duration_since(started);
    interaction.settled().await;
    assert_eq!(*peer.sends.lock(), 1, "a task being read is never sent again");
    let mut snapshots = Vec::new();
    for entry in view.remote_agents().remove(ENDPOINT).unwrap().events().unwrap() {
        if let A2AJournalPayload::Response(response) = entry.payload
            && let A2AResponse::Task(task) = *response
        {
            snapshots.push((task.status.state, task.status.message.map(|m| m.message_id)));
        }
    }
    assert_eq!(
        Box::new(updates).close(clock.now().saturating_add(Duration::from_secs(15))).await,
        Closed::Clean
    );
    binding.close();
    store.finish_session(false).await.unwrap();
    assert!(!database.held(PARTITION_KEY).await);
    (result, peer, waited, snapshots)
}

/// How the peer answers a message naming its task while that task works.
#[derive(Clone, Copy, PartialEq)]
enum FollowUp {
    /// Refused before any frame; the task keeps working.
    Refused,
    /// No frame at all: the client's read timeout ends the send.
    Unanswered,
    /// The task ends first, then the message is refused as a follow-up to an ended task.
    Ended,
    /// An internal error before any frame: the peer may have stored the message.
    Internal,
    /// Taken, while the old stream's close waits on a held write past its bound.
    Accepted,
    /// No follow-up: another call asks the task's owner to read it again.
    Reconciled,
}

/// The production client over a peer whose task works until released.
struct FollowUpPeer {
    follow_up: FollowUp,
    release: Mutex<Option<signal::Producer<Option<()>>>>,
    released: signal::Cell<Option<()>>,
    follow_ups: Mutex<u32>,
    subscriptions: Mutex<u32>,
    reads: Mutex<u32>,
    database: Arc<Store>,
    held: Held,
}

/// A held write: whether it applied, and its release.
type Held = Arc<Mutex<Option<(signal::Cell<Option<()>>, signal::Producer<Option<()>>)>>>;

impl FollowUpPeer {
    fn release(&self) {
        if let Some(release) = self.release.lock().take() {
            release.resolve(());
        }
    }
}

fn booked() -> [Value; 2] {
    [
        json!({"artifactUpdate":{"taskId":"booking","contextId":"trip","lastChunk":true,
            "artifact":{"artifactId":"receipt","parts":[{"text":"Booked Friday"}]}}}),
        json!({"statusUpdate":{"taskId":"booking","contextId":"trip",
            "status":{"state":"TASK_STATE_COMPLETED"}}}),
    ]
}

impl HttpExchangePort for FollowUpPeer {
    fn send<'a>(
        &'a self,
        method: Method,
        request: HttpRequest,
        _policy: ResponsePolicy,
        reporter: Reporter<(u32, Sent)>,
        attempt: u32,
    ) -> BoxFuture<'a, Result<HttpResponse, AttemptFailure>> {
        Box::pin(async move {
            reporter.report((attempt, Sent::Connected)).await;
            reporter.report((attempt, Sent::RequestWritten)).await;
            let json_body = |value: Value| -> ResponseBody {
                Box::pin(futures_util::stream::iter(vec![Ok(bytes::Bytes::from(
                    value.to_string(),
                ))]))
            };
            let (content_type, body): (_, ResponseBody) = if method == Method::GET {
                (
                    "application/json",
                    json_body(json!({"name":"booking","version":"1",
                    "description":"Book a seat","defaultInputModes":["text/plain"],
                    "defaultOutputModes":["text/plain"],"skills":[],
                    "supportedInterfaces":[{"url":format!("{ENDPOINT}/rpc"),
                        "protocolBinding":"JSONRPC","protocolVersion":"1.0"}],
                    "capabilities":{"streaming":true}})),
                )
            } else {
                let rpc: a2a::JsonRpcRequest = serde_json::from_slice(&request.body).unwrap();
                let failed = |code: i32, message: &str| json!({"jsonrpc":"2.0","id":rpc.id,"error":{"code":code,"message":message}});
                let refused =
                    |message: &str| failed(a2a::error_code::UNSUPPORTED_OPERATION, message);
                // the task works until released, then books and completes
                let task_stream =
                    |released: signal::Cell<Option<()>>, hold: Option<(Arc<Store>, Held)>| {
                        let end = sse(&rpc.id, &booked());
                        futures_util::stream::iter(sse(&rpc.id, &[working(json!([]))])).chain(
                            futures_util::stream::once(async move {
                                if let Some((database, held)) = hold {
                                    // the client has taken the first frame; the next write is the
                                    // old stream's end
                                    *held.lock() = Some(
                                        database.hold_next_receipt("UPDATE partitions SET state ="),
                                    );
                                }
                                released.wait().await.unwrap();
                                futures_util::stream::iter(end)
                            })
                            .flatten(),
                        )
                    };
                match rpc.method.as_str() {
                    a2a::methods::SEND_STREAMING_MESSAGE
                        if rpc
                            .params
                            .as_ref()
                            .is_some_and(|params| params["message"]["taskId"].is_string()) =>
                    {
                        *self.follow_ups.lock() += 1;
                        match self.follow_up {
                            FollowUp::Refused => (
                                "application/json",
                                json_body(refused(
                                    "the task is running; send to it when it asks or ends",
                                )),
                            ),
                            FollowUp::Unanswered => {
                                ("text/event-stream", Box::pin(futures_util::stream::pending()))
                            }
                            FollowUp::Ended => {
                                self.release();
                                (
                                    "application/json",
                                    json_body(refused(
                                        "a follow-up to a terminal task must start a new task",
                                    )),
                                )
                            }
                            FollowUp::Internal => (
                                "application/json",
                                json_body(failed(
                                    a2a::error_code::INTERNAL_ERROR,
                                    "storage unavailable",
                                )),
                            ),
                            FollowUp::Accepted => {
                                let hold = (self.database.clone(), self.held.clone());
                                let body = task_stream(self.released.clone(), Some(hold));
                                ("text/event-stream", Box::pin(body))
                            }
                            FollowUp::Reconciled => panic!("a reconcile sends no follow-up"),
                        }
                    }
                    a2a::methods::SEND_STREAMING_MESSAGE => {
                        ("text/event-stream", Box::pin(task_stream(self.released.clone(), None)))
                    }
                    a2a::methods::SUBSCRIBE_TO_TASK => {
                        *self.subscriptions.lock() += 1;
                        (
                            "application/json",
                            json_body(refused(
                                "task subscriptions are not supported; use GetTask for the current task",
                            )),
                        )
                    }
                    a2a::methods::GET_TASK => {
                        *self.reads.lock() += 1;
                        let state = if self.release.lock().is_some() {
                            "TASK_STATE_WORKING"
                        } else {
                            "TASK_STATE_COMPLETED"
                        };
                        (
                            "application/json",
                            json_body(json!({"jsonrpc":"2.0","id":rpc.id,
                            "result":{"id":"booking","contextId":"trip","status":{"state":state},
                                "artifacts":[{"artifactId":"receipt","parts":[
                                    {"text":"Booked Friday"}]}]}})),
                        )
                    }
                    method => panic!("a refused follow-up never sends {method}"),
                }
            };
            let mut headers = HeaderMap::new();
            headers.insert("content-type", content_type.parse().unwrap());
            Ok(HttpResponse { status: StatusCode::OK, headers, body })
        })
    }
}

#[tokio::test(start_paused = true)]
async fn a_refused_follow_up_keeps_the_running_tasks_observation() {
    follow_up(FollowUp::Refused).await;
}

#[tokio::test(start_paused = true)]
async fn an_unacknowledged_follow_up_keeps_the_running_tasks_observation() {
    follow_up(FollowUp::Unanswered).await;
}

#[tokio::test(start_paused = true)]
async fn a_refused_follow_up_to_an_ended_task_delivers_its_outcome() {
    follow_up(FollowUp::Ended).await;
}

#[tokio::test(start_paused = true)]
async fn a_reconcile_keeps_the_open_stream_of_a_working_task() {
    follow_up(FollowUp::Reconciled).await;
}

#[tokio::test(start_paused = true)]
async fn an_internal_error_on_a_follow_up_stays_uncertain() {
    follow_up(FollowUp::Internal).await;
}

#[tokio::test(start_paused = true)]
async fn a_taken_follow_up_outlives_an_old_stream_that_does_not_close() {
    follow_up(FollowUp::Accepted).await;
}

async fn follow_up(follow_up: FollowUp) {
    let clock: Arc<dyn Clock> = Arc::new(lk_agents_runtime::net::clock::SimClock::new());
    let env = environment(clock.clone());
    let database = Arc::new(Store::open(174, false, clock.clone()).await);
    let store = ContextStore::bound(
        database.backend.clone(),
        database.thread_id.clone(),
        PARTITION_KEY.into(),
        env.tracer.root(),
    )
    .await
    .unwrap();
    let (owner, updates, binding, _) = owner(&env, store.clone()).await;
    let (release, released) = signal::once();
    let peer = Arc::new(FollowUpPeer {
        follow_up,
        release: Mutex::new(Some(release)),
        released,
        follow_ups: Mutex::new(0),
        subscriptions: Mutex::new(0),
        reads: Mutex::new(0),
        database: database.clone(),
        held: Arc::default(),
    });
    let client = AgentClient::with_transport(
        ENDPOINT.into(),
        None,
        Default::default(),
        peer.clone(),
        (env.process.spawner)().unwrap(),
        clock.clone(),
    )
    .unwrap();
    let interaction = interaction();
    let (ready, _) = signal::once();
    let request = invocation(&env, owner.clone(), ready, Default::default());
    let running = interaction.run_with_client(&env.process, client, request);
    tokio::pin!(running);
    let task = RemoteTaskRef { task_id: "booking".into(), context_id: "trip".into() };
    let driver = loop {
        tokio::select! {
            biased;
            result = &mut running => panic!("the task is still working: {result:?}"),
            () = tokio::time::sleep(Duration::from_millis(10)) => {}
        }
        if let Some(driver) = owner.remote_driver(ENDPOINT, ENDPOINT, &task).await.unwrap() {
            break driver;
        }
    };
    let input = lk_agents_abi::a2a::remote::DelegationInput {
        arguments: json!({"request":"Make it Saturday"}),
        structured: false,
        input_request: None,
    };
    let change = async {
        if follow_up == FollowUp::Reconciled {
            driver.reconcile().await;
            return Ok(());
        }
        driver.input(input, None, Some(origin())).await
    };
    tokio::pin!(change);
    let refused = tokio::select! {
        biased;
        refused = &mut change => refused,
        result = &mut running => panic!("the change was never answered: {result:?}"),
    };
    let not_taken = lk_agents_core::delegation::remote::facts::not_taken;
    match follow_up {
        FollowUp::Refused | FollowUp::Ended => {
            let reason = match follow_up {
                FollowUp::Refused => "the task is running; send to it when it asks or ends",
                _ => "a follow-up to a terminal task must start a new task",
            };
            assert!(
                matches!(&refused, Err(AgentClientError::InvalidInput(text))
                    if *text == not_taken(reason)),
                "a refusal before any frame is definite, and the model reads the peer's reason: \
                 {refused:?}"
            );
        }
        FollowUp::Unanswered => assert!(
            matches!(refused, Err(AgentClientError::Provider(_))),
            "an unacknowledged change stays uncertain: {refused:?}"
        ),
        FollowUp::Internal => assert!(
            matches!(refused, Err(AgentClientError::Protocol(_))),
            "an internal error after the message may be stored stays uncertain: {refused:?}"
        ),
        FollowUp::Reconciled => assert!(refused.is_ok()),
        FollowUp::Accepted => {
            assert!(matches!(refused, Ok(())), "the peer took the change: {refused:?}");
            let applied = peer.held.lock().as_ref().map(|(applied, _)| applied.clone());
            applied.expect("the old stream's end is held").wait().await.unwrap();
            // past the close's bound, the old stream has still not ended
            tokio::time::sleep(Duration::from_secs(10)).await;
            let (_, release) = peer.held.lock().take().unwrap();
            release.resolve(());
        }
    }
    peer.release();
    let result = running.await;
    let Ok(RemoteEvent::Outcome { outcome: ToolOutcome::Value { text, .. } }) = result else {
        panic!("the original call keeps its task's result: {result:?}")
    };
    assert_eq!(text.matches("Booked Friday").count(), 1, "{text}");
    interaction.settled().await;
    let reconciled = follow_up == FollowUp::Reconciled;
    assert_eq!(*peer.follow_ups.lock(), u32::from(!reconciled));
    assert_eq!(*peer.subscriptions.lock(), 0, "the task stayed observed");
    let reads = u32::from(reconciled);
    assert_eq!(*peer.reads.lock(), reads, "the outcome came from the kept stream, not a read");
    assert_eq!(
        Box::new(updates).close(clock.now().saturating_add(Duration::from_secs(15))).await,
        Closed::Clean
    );
    binding.close();
    store.finish_session(false).await.unwrap();
    assert!(!database.held(PARTITION_KEY).await);
}
