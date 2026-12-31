//! A change whose send fails: only one that may have left is unconfirmed, and the result never
//! waits long for the read that would show it.

use super::bound_cancellation::invocation;
use super::*;
use lk_agents_abi::a2a::client::AgentClientError;
use lk_agents_abi::a2a::remote::{DelegationInput, RemoteEvent, RemoteInteraction as _};
use lk_agents_abi::llm::tool_executor::ToolOutcome;
use lk_agents_runtime::net::signal;

/// A task that works until `ended`, then completes. Its first read shows it working and the next
/// one never gets an answer.
struct Peer {
    refuses_changes: bool,
    reads: Mutex<u32>,
    ended: signal::Cell<Option<()>>,
}

fn task(state: &str) -> Value {
    json!({"id":"booking","contextId":"trip","status":{"state":state},
        "artifacts":[{"artifactId":"receipt","parts":[{"text":"Booked Friday"}]}]})
}

impl HttpExchangePort for Peer {
    fn send<'a>(
        &'a self,
        method: Method,
        request: HttpRequest,
        _policy: ResponsePolicy,
        reporter: Reporter<(u32, Sent)>,
        attempt: u32,
    ) -> BoxFuture<'a, Result<HttpResponse, AttemptFailure>> {
        Box::pin(async move {
            let rpc: Option<a2a::JsonRpcRequest> =
                (method != Method::GET).then(|| serde_json::from_slice(&request.body).unwrap());
            let changes = rpc.as_ref().is_some_and(|rpc| {
                rpc.params.as_ref().is_some_and(|params| params["message"]["taskId"].is_string())
            });
            if changes && self.refuses_changes {
                return Err(AttemptFailure::Connection("connection refused".into()));
            }
            reporter.report((attempt, Sent::Connected)).await;
            reporter.report((attempt, Sent::RequestWritten)).await;
            if changes {
                return Err(AttemptFailure::Connection("the reply was lost".into()));
            }
            let mut headers = HeaderMap::new();
            let mut answer = |content_type: &str, body: String| {
                headers.insert("content-type", content_type.parse().unwrap());
                futures_util::stream::iter([Ok(bytes::Bytes::from(body))])
            };
            let body: lk_agents_runtime::net::http::port::ResponseBody = match rpc {
                None => Box::pin(answer(
                    "application/json",
                    json!({"name":"booking","version":"1","description":"Book a seat",
                        "defaultInputModes":["text/plain"],"defaultOutputModes":["text/plain"],
                        "skills":[],"supportedInterfaces":[{"url":format!("{ENDPOINT}/rpc"),
                            "protocolBinding":"JSONRPC","protocolVersion":"1.0"}],
                        "capabilities":{"streaming":true}})
                    .to_string(),
                )),
                Some(rpc) if rpc.method == a2a::methods::GET_TASK => {
                    *self.reads.lock() += 1;
                    if *self.reads.lock() > 1 {
                        return std::future::pending().await;
                    }
                    let working = task("TASK_STATE_WORKING");
                    let reply = json!({"jsonrpc":"2.0","id":rpc.id,"result":working});
                    Box::pin(answer("application/json", reply.to_string()))
                }
                Some(rpc) => {
                    let event = |state| {
                        let task = task(state);
                        let reply = json!({"jsonrpc":"2.0","id":rpc.id,"result":{"task":task}});
                        format!("data: {reply}\n\n")
                    };
                    let completed = event("TASK_STATE_COMPLETED");
                    let ended = self.ended.clone();
                    let last = futures_util::stream::once(async move {
                        ended.wait().await.unwrap();
                        Ok(bytes::Bytes::from(completed))
                    });
                    let first = answer("text/event-stream", event("TASK_STATE_WORKING"));
                    Box::pin(futures_util::StreamExt::chain(first, last))
                }
            };
            Ok(HttpResponse { status: StatusCode::OK, headers, body })
        })
    }
}

#[tokio::test(start_paused = true)]
async fn a_change_that_never_left_keeps_its_error() {
    let (change, reads) = change(true).await;
    assert!(matches!(change, Err(AgentClientError::Provider(_))), "{change:?}");
    assert_eq!(reads, 1, "nothing is left to find in the ended task");
}

#[tokio::test(start_paused = true)]
async fn a_last_read_that_hangs_does_not_hold_the_result() {
    let (change, reads) = change(false).await;
    assert!(matches!(change, Err(AgentClientError::Unconfirmed)), "{change:?}");
    assert_eq!(reads, 2);
}

/// Sends a change to a running task, then ends the task: how the change ended, and the reads.
async fn change(refused: bool) -> (Result<(), AgentClientError>, u32) {
    let clock: Arc<dyn Clock> = Arc::new(lk_agents_runtime::net::clock::SimClock::new());
    let env = environment(clock.clone());
    let database = Store::open(211, false, clock.clone()).await;
    let store = ContextStore::bound(
        database.backend.clone(),
        database.thread_id.clone(),
        PARTITION_KEY.into(),
        env.tracer.root(),
    )
    .await
    .unwrap();
    let (owner, updates, binding, _view) = owner(&env, store.clone()).await;
    let (end, ended) = signal::once();
    let peer = Arc::new(Peer { refuses_changes: refused, reads: Mutex::new(0), ended });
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
    let reference = RemoteTaskRef { task_id: "booking".into(), context_id: "trip".into() };
    let changing = async {
        let driver = loop {
            let live = owner.remote_driver(ENDPOINT, ENDPOINT, &reference, None).await.unwrap();
            if let Some(driver) = live {
                break driver;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        };
        let input = DelegationInput {
            arguments: json!({"request":"Actually Saturday"}),
            structured: false,
            input_request: None,
        };
        let task = reference.clone();
        let sent = driver.input(Some("change"), task, input, None, Some(origin())).await;
        let change = sent.map_err(|failure| failure.error);
        end.resolve(());
        let at = clock.now();
        while !refused && *peer.reads.lock() < 2 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert!(refused || !driver.is_live(), "a later change is not queued behind the last read");
        (change, at)
    };
    let running = interaction.run_with_client(&env.process, client, request);
    let (result, (change, ended_at)) = tokio::join!(running, changing);
    let waited = clock.now().saturating_duration_since(ended_at);
    assert!(waited <= Duration::from_secs(2), "the result came after {waited:?}");
    let Ok(RemoteEvent::Outcome { outcome: ToolOutcome::Value { text, .. } }) = result else {
        panic!("the task delivers its result: {result:?}")
    };
    assert!(text.contains("Booked Friday"), "{text}");
    interaction.settled().await;
    assert_eq!(
        Box::new(updates).close(clock.now().saturating_add(Duration::from_secs(15))).await,
        Closed::Clean
    );
    binding.close();
    store.finish_session(false).await.unwrap();
    let reads = *peer.reads.lock();
    (change, reads)
}
