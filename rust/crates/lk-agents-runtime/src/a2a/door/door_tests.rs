use super::Admission;
use super::serve::serve;
use super::{Door, MAX_PAYLOAD_BYTES};
use std::sync::Arc;
use std::time::Duration;

use a2a::{JsonRpcResponse, StreamResponse};
use lk_agents_abi::a2a::auth::Credentials;
use lk_agents_abi::a2a::auth::{AuthGrant, AuthPrincipal, PrincipalKind};
use lk_agents_abi::a2a::card::EndpointDescriptor;
use lk_agents_abi::a2a::door::{A2ADoor as _, DoorConfig, DoorError, TextServing};
use lk_agents_abi::a2a::metadata::EXTENSION_URI;
use lk_agents_abi::a2a::options::{DebounceSpec, Policy, PolicySpec, TurnOptions};
use lk_agents_abi::a2a::turn::{HandlerOutput, HandlerPort, TurnContext, TurnHost};
use lk_agents_abi::errors::ProviderError;
use lk_agents_abi::worker::http::{
    EndpointRequest, ExchangeError, ExchangeEvent, ExchangeMessage, HttpExchange, HttpScheme,
    RequestHead,
};
use lk_agents_storage::shortuuid;
use lk_agents_storage::testing::{Backend, Store};
use serde_json::{Value, json};

#[path = "routing_tests.rs"]
mod routing;

/// A scripted handler: `run` reports through the turn and returns the output.
macro_rules! host {
    ($name:ident, |$ctx:ident, $turn:ident| $body:expr) => {
        struct $name;

        impl TurnHost for $name {
            fn handle<'a>(
                &'a self,
                _cx: &lk_agents_abi::telemetry::Cx,
                $ctx: &'a TurnContext,
                $turn: Arc<dyn HandlerPort>,
                _cancel: Arc<dyn lk_agents_abi::invoke::Cancellation>,
            ) -> lk_agents_abi::BoxFuture<'a, Result<HandlerOutput, ProviderError>> {
                Box::pin(async move { Ok($body) })
            }
        }
    };
}

// After `host!`, which its tests use.
#[path = "subscription_tests.rs"]
mod subscription;

host!(Host, |_ctx, turn| {
    turn.progress("working".into()).await;
    turn.token("reply".into()).await;
    HandlerOutput { output: Some(json!("reply")), ..Default::default() }
});

host!(AskingHost, |ctx, turn| {
    let text = ctx
        .batch
        .last()
        .and_then(|message| message.parts.first())
        .and_then(|part| match part {
            lk_agents_abi::a2a::client::MessagePart::TextPart { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .unwrap_or_default();
    turn.progress("answering".into()).await;
    if text == "start" {
        HandlerOutput { input_required: Some("Your name?".into()), ..Default::default() }
    } else {
        HandlerOutput { output: Some(json!(format!("Hello {text}"))), ..Default::default() }
    }
});

host!(BurstHost, |_ctx, turn| {
    for n in 0..100 {
        turn.progress(format!("step {n}")).await;
    }
    HandlerOutput { output: Some(json!("done")), ..Default::default() }
});

fn principal(write: bool) -> AuthPrincipal {
    scoped_principal("customer:42", write)
}

fn thread_grant(scope: &str, write: bool) -> AuthGrant {
    AuthGrant { scope: scope.into(), create: true, write, read: true, ..Default::default() }
}

fn scoped_principal(scope: &str, write: bool) -> AuthPrincipal {
    AuthPrincipal {
        kind: PrincipalKind::Grant,
        grant: Some(thread_grant(scope, write)),
        identity: "caller".into(),
        claims: Default::default(),
        endpoint_call: false,
    }
}

fn door(store: &Store, host: Arc<dyn TurnHost>) -> Door {
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    Door::new(&env, store.namespace.clone(), config(), host, None).unwrap()
}

/// A streaming store and a door on a virtual clock that moves only when the test moves it.
async fn frozen(host: Arc<dyn TurnHost>) -> (Store, Door, Arc<lk_agents_abi::VirtualClock>) {
    let clock = Arc::new(lk_agents_abi::VirtualClock::new());
    let mut env = lk_agents_net::env::ProcessEnv::current_runtime();
    env.clock = clock.clone();
    let store = Backend::streaming_store_long_leased(&env).await;
    let door = Door::new(&env, store.namespace.clone(), config(), host, None).unwrap();
    (store, door, clock)
}

fn config() -> DoorConfig {
    DoorConfig {
        partition_key: "desk".into(),
        holder: "door-worker".into(),
        endpoint: EndpointDescriptor {
            name: "desk".into(),
            description: "answers".into(),
            version: "v1".into(),
            url: "http://agent/desk/v1".into(),
        },
        options: TurnOptions {
            policy: PolicySpec::All(Policy::Queue),
            debounce: DebounceSpec::All(Duration::ZERO),
            ..Default::default()
        },
    }
}

fn body(method: &str, params: Value) -> Vec<u8> {
    serde_json::to_vec(&json!({"jsonrpc": "2.0", "id": method, "method": method, "params": params}))
        .unwrap()
}

async fn create_requires_write_before_allocating_a_thread(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let door = door(&store, Arc::new(Host));
    let scope = shortuuid("customer:");
    let caller = scoped_principal(&scope, false);
    let response = door.dispatch(body("SendMessage", json!({"message": {"messageId": "m1", "role": "ROLE_USER", "parts": [{"text": "hello"}]}})), caller, None, None, None, None, None).await;
    assert!(matches!(response.next().await, Err(DoorError::Auth(_))));
    let listed = store
        .storage
        .list_threads(livekit_protocol::agent::agent_thread::ListRequest {
            scope,
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(listed.threads.is_empty());
    door.aclose().await;
    store.close().await;
}

async fn live_streams_have_no_replay_cursor_and_subscriptions_are_unsupported(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let door = door(&store, Arc::new(Host));
    let response = door.dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "m1", "role": "ROLE_USER", "parts": [{"text": "hello"}]}})), principal(true), Some("1.0".into()), None, None, None, None).await;
    let mut events = Vec::new();
    while let Some(frame) = response.next().await.unwrap() {
        assert!(!frame.sse.lines().any(|line| line.starts_with("id: ")));
        let envelope: JsonRpcResponse = serde_json::from_str(&frame.json).unwrap();
        events.push(serde_json::from_value::<StreamResponse>(envelope.result.unwrap()).unwrap());
    }
    let StreamResponse::Task(task) = &events[0] else { panic!("task first") };
    let StreamResponse::StatusUpdate(status) = events.last().unwrap() else {
        panic!("status last")
    };
    assert_eq!(status.status.state, a2a::TaskState::Completed);
    for method in ["SubscribeToTask", "tasks/resubscribe"] {
        let response = door
            .dispatch(
                body(
                    method,
                    json!({"id": task.id, "contextId": task.context_id, "offset": "old-cursor"}),
                ),
                principal(true),
                None,
                None,
                None,
                None,
                None,
            )
            .await;
        let envelope: JsonRpcResponse =
            serde_json::from_str(&response.next().await.unwrap().unwrap().json).unwrap();
        assert_eq!(envelope.error.unwrap().code, a2a::error_code::UNSUPPORTED_OPERATION);
        assert!(response.next().await.unwrap().is_none());
    }
    let response = door
        .dispatch(
            body("GetTask", json!({"id": task.id, "contextId": task.context_id})),
            principal(true),
            None,
            None,
            None,
            None,
            None,
        )
        .await;
    let envelope: JsonRpcResponse =
        serde_json::from_str(&response.next().await.unwrap().unwrap().json).unwrap();
    let current: a2a::Task = serde_json::from_value(envelope.result.unwrap()).unwrap();
    assert_eq!(current.status.state, a2a::TaskState::Completed);
    door.aclose().await;
    store.close().await;
}

async fn streaming_acceptance_precedes_the_partition_wait(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let created = store
        .storage
        .create_thread(livekit_protocol::agent::agent_thread::CreateRequest {
            scope: "customer:42".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    let thread = store.storage.open(&created.thread_id).await.unwrap();
    let mut held = thread
        .partition("desk")
        .open(
            lk_agents_storage::RunOptions::new("hold", "held-task"),
            &lk_agents_storage::Holder::new("test"),
        )
        .await
        .unwrap();
    let door = door(&store, Arc::new(Host));
    let response = Arc::new(door.dispatch(body("SendStreamingMessage", json!({"message": {"contextId": created.thread_id, "messageId": "queued", "role": "ROLE_USER", "parts": [{"text": "hello"}]}})), principal(true), None, None, None, None, None).await);
    let first = tokio::time::timeout(std::time::Duration::from_secs(1), response.next())
        .await
        .expect("durable acceptance must not wait for the active run")
        .unwrap()
        .unwrap();
    let ack: JsonRpcResponse = serde_json::from_str(&first.json).unwrap();
    let StreamResponse::Task(task) = serde_json::from_value(ack.result.unwrap()).unwrap() else {
        panic!("first frame must be a Task")
    };
    assert_eq!(task.status.state, a2a::TaskState::Submitted);
    assert!(thread.task(task.id.as_str()).await.unwrap().is_some());
    let waiting = response.clone();
    let waiting = tokio::spawn(async move { waiting.next().await });
    tokio::task::yield_now().await;
    tokio::time::timeout(std::time::Duration::from_secs(1), response.aclose())
        .await
        .expect("observer close must settle a pending read");
    assert!(waiting.await.unwrap().unwrap().is_none());
    held.abandon(lk_agents_storage::thread::run::RunOutcome::Canceled, "test-complete")
        .await
        .unwrap();
    door.aclose().await;
    assert_eq!(
        thread.task(task.id.as_str()).await.unwrap().unwrap().status,
        lk_agents_storage::thread::run::TaskState::Completed
    );
    thread.close().await;
    door.aclose().await;
    store.close().await;
}

async fn a_continuation_keeps_one_wire_identity(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let door = door(&store, Arc::new(AskingHost));
    let first = door.dispatch(body("SendMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})), principal(true), None, None, None, None, None).await;
    let envelope: JsonRpcResponse =
        serde_json::from_str(&first.next().await.unwrap().unwrap().json).unwrap();
    let a2a::SendMessageResponse::Task(task) =
        serde_json::from_value(envelope.result.unwrap()).unwrap()
    else {
        panic!("task")
    };
    assert_eq!(task.status.state, a2a::TaskState::InputRequired);
    let second = door.dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "answer", "contextId": task.context_id, "taskId": task.id, "role": "ROLE_USER", "parts": [{"text": "Ada"}]}})), principal(true), None, None, None, None, None).await;
    let mut events = Vec::new();
    while let Some(frame) = second.next().await.unwrap() {
        let envelope: JsonRpcResponse = serde_json::from_str(&frame.json).unwrap();
        events.push(serde_json::from_value::<StreamResponse>(envelope.result.unwrap()).unwrap());
    }
    let StreamResponse::Task(accepted) = &events[0] else { panic!("submitted task first") };
    assert_eq!(accepted.id, task.id);
    let statuses: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            StreamResponse::StatusUpdate(update) => Some(update),
            _ => None,
        })
        .collect();
    assert_eq!(statuses.len(), 2, "progress and final status");
    assert!(statuses.iter().all(|update| update.task_id == task.id));
    assert_eq!(statuses[1].status.state, a2a::TaskState::Completed);
    let thread = store.storage.open(&task.context_id).await.unwrap();
    let saved = thread.task(&task.id).await.unwrap().unwrap();
    assert_eq!(saved.data.history.len(), 2);
    assert!(saved.internal.is_none());
    let mut questions = thread
        .partition("desk")
        .open(
            lk_agents_storage::RunOptions::new("questions", "question-batch"),
            &lk_agents_storage::Holder::new("test"),
        )
        .await
        .unwrap();
    for id in ["AST_older", "AST_newer"] {
        questions.tasks().wait(id, "Which name?", Default::default()).await.unwrap();
    }
    questions.commit(Default::default()).await.unwrap();
    let older = door.dispatch(body("SendMessage", json!({"message": {"messageId": "older-answer", "contextId": task.context_id, "taskId": "AST_older", "role": "ROLE_USER", "parts": [{"text": "Grace"}]}})), principal(true), None, None, None, None, None).await;
    let envelope: JsonRpcResponse =
        serde_json::from_str(&older.next().await.unwrap().unwrap().json).unwrap();
    let a2a::SendMessageResponse::Task(answered) =
        serde_json::from_value(envelope.result.unwrap()).unwrap()
    else {
        panic!("task")
    };
    assert_eq!(answered.id, "AST_older");
    assert_eq!(answered.status.state, a2a::TaskState::Completed);
    assert_eq!(
        thread.task("AST_newer").await.unwrap().unwrap().status,
        lk_agents_storage::thread::run::TaskState::InputRequired
    );
    thread.close().await;
    door.aclose().await;
    store.close().await;
}

async fn a_slow_observer_detaches_without_canceling_the_task(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let door = door(&store, Arc::new(BurstHost));
    let response = door.dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "burst", "role": "ROLE_USER", "parts": [{"text": "hello"}]}})), principal(true), None, None, None, None, None).await;
    door.aclose().await;
    let mut task = None;
    let mut detached = false;
    while let Some(frame) = response.next().await.unwrap() {
        assert!(!frame.sse.lines().any(|line| line.starts_with("id: ")));
        let envelope: JsonRpcResponse = serde_json::from_str(&frame.json).unwrap();
        if let Some(error) = envelope.error {
            detached = true;
            assert!(error.message.contains("GetTask"));
        } else if let StreamResponse::Task(value) =
            serde_json::from_value(envelope.result.unwrap()).unwrap()
        {
            task = Some(value);
        }
    }
    assert!(detached);
    let task = task.unwrap();
    let thread = store.storage.open(&task.context_id).await.unwrap();
    let saved = thread.task(&task.id).await.unwrap().unwrap();
    assert_eq!(saved.status, lk_agents_storage::TaskState::Completed);
    thread.close().await;
    store.close().await;
}

// The endpoint over HTTP: the worker's exchange, faked at its binding contract.

struct Exchange {
    head: RequestHead,
    body: parking_lot::Mutex<std::collections::VecDeque<ExchangeEvent>>,
    sent: parking_lot::Mutex<Vec<ExchangeMessage>>,
}

impl HttpExchange for Exchange {
    fn head(&self) -> RequestHead {
        self.head.clone()
    }
    async fn receive(&self) -> Result<ExchangeEvent, ExchangeError> {
        Ok(self.body.lock().pop_front().unwrap_or(ExchangeEvent::Disconnected))
    }
    async fn send(&self, message: ExchangeMessage) -> Result<(), ExchangeError> {
        self.sent.lock().push(message);
        Ok(())
    }
}

/// What one exchange answered: its status, headers and whole body.
struct Answer {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    complete: bool,
}

impl Answer {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(key, _)| key == name).map(|(_, value)| value.as_str())
    }
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap()
    }
}

const KEY: &str = "APIserve";
const SECRET: &str = "serve-secret-serve-secret-serve-secret";

fn credentials() -> lk_agents_net::a2a_auth::Credentials {
    <lk_agents_net::a2a_auth::Credentials as Credentials>::new(KEY.into(), SECRET.into())
}

/// A worker reached directly.
fn serving() -> TextServing {
    TextServing {
        request: EndpointRequest { route: "/desk/{path:path}".into(), ..Default::default() },
        agent_name: "front".into(),
        ..Default::default()
    }
}

async fn exchange(
    door: &Door,
    serving: TextServing,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Vec<Vec<u8>>,
) -> Answer {
    let mut events: std::collections::VecDeque<_> =
        body.iter().map(|data| ExchangeEvent::Body { data: data.clone(), more: true }).collect();
    events.push_back(ExchangeEvent::Body { data: Vec::new(), more: false });
    let mut fields = vec![(b"host".to_vec(), b"agents.test".to_vec())];
    fields.extend(headers.iter().map(|(k, v)| (k.as_bytes().to_vec(), v.as_bytes().to_vec())));
    let (path, query) = path.split_once('?').unwrap_or((path, ""));
    let exchange = Exchange {
        head: RequestHead {
            method: method.into(),
            path: path.into(),
            raw_path: path.as_bytes().to_vec(),
            query_string: query.as_bytes().to_vec(),
            headers: fields,
            ..Default::default()
        },
        body: parking_lot::Mutex::new(events),
        sent: Default::default(),
    };
    let clock = Arc::new(lk_agents_abi::VirtualClock::new());
    let cx = lk_agents_telemetry::Tracer::disabled(clock).root();
    serve(door, &exchange, serving, cx).await.unwrap();
    let mut answer = Answer { status: 0, headers: Vec::new(), body: Vec::new(), complete: false };
    for message in exchange.sent.into_inner() {
        match message {
            ExchangeMessage::Start { status, headers } => {
                answer.status = status;
                answer.headers = headers
                    .into_iter()
                    .map(|(k, v)| (String::from_utf8(k).unwrap(), String::from_utf8(v).unwrap()))
                    .collect();
            }
            ExchangeMessage::Body { data, more } => {
                assert!(!answer.complete, "nothing follows the last body piece");
                answer.body.extend(data);
                answer.complete = !more;
            }
            other => panic!("not an HTTP message: {other:?}"),
        }
    }
    assert!(answer.complete);
    answer
}

const CARD: &str = "/desk/.well-known/agent-card.json";

// Catches: a caller admitted out of order (the console vouches for everyone; otherwise the
// claims of the node-verified token, read and never re-verified, so any project key's token
// passes), or a token read from a carrier the node does not verify.
async fn the_caller_is_authenticated_in_order(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let door = door(&store, Arc::new(Host));
    let get = |serving, path: String, headers: Vec<(&'static str, String)>| {
        let door = &door;
        async move {
            let headers: Vec<_> = headers.iter().map(|(k, v)| (*k, v.as_str())).collect();
            exchange(door, serving, "GET", &path, &headers, Vec::new()).await
        }
    };
    let card = || CARD.to_owned();
    let bearer = |token: &str| vec![("Authorization", format!("Bearer {token}"))];
    let project = credentials().project_token("caller".into(), 60).unwrap();

    let refused = get(serving(), card(), Vec::new()).await;
    assert_eq!(refused.status, 401);
    assert_eq!(refused.json(), json!({"error": "a LiveKit bearer token is required"}));
    assert_eq!(refused.header("content-type"), Some("application/json"));
    assert_eq!(get(serving(), card(), bearer(&project)).await.status, 200);
    let mixed = vec![("AUTHORIZATION", format!("Bearer {project}"))];
    assert_eq!(get(serving(), card(), mixed).await.status, 200);
    assert_eq!(
        get(serving(), format!("{CARD}?access_token={project}"), Vec::new()).await.status,
        200
    );
    let other = <lk_agents_net::a2a_auth::Credentials as Credentials>::new(
        "APIother".into(),
        SECRET.into(),
    );
    let another_key = other.project_token("caller".into(), 60).unwrap();
    assert_eq!(get(serving(), card(), bearer(&another_key)).await.status, 200);
    let grant = credentials()
        .thread_grant_token(
            AuthGrant { all: true, read: true, ..Default::default() },
            "g".into(),
            60,
        )
        .unwrap();
    let unverified_carrier = vec![("X-LiveKit-Thread-Grant", grant)];
    assert_eq!(get(serving(), card(), unverified_carrier).await.status, 401);
    assert_eq!(get(serving(), card(), bearer("not-a-token")).await.status, 401);
    let neither =
        livekit_token::AccessToken::with_api_key(KEY, SECRET).with_identity("nobody").to_jwt();
    let forbidden = get(serving(), card(), bearer(&neither.unwrap())).await;
    assert_eq!(forbidden.status, 403);
    assert!(forbidden.json()["error"].as_str().unwrap().contains("neither"));

    assert_eq!(get(node_authorized(), card(), Vec::new()).await.status, 200, "the node's verdict");
    let console = || {
        let mut serving = serving();
        serving.request.unauthenticated = true;
        serving
    };
    assert_eq!(get(console(), card(), Vec::new()).await.status, 200, "the console's listener");
    door.aclose().await;
    store.close().await;
}

async fn the_card_and_the_methods_are_the_only_routes(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let door = door(&store, Arc::new(Host));
    let open = node_authorized;
    for path in ["/desk", "/desk/content", "/desk/tasks", "/other/v1", "/deskv1"] {
        let answer = exchange(&door, open(), "GET", path, &[], Vec::new()).await;
        assert_eq!((answer.status, answer.json()), (404, json!({"error": "Not Found"})), "{path}");
    }
    let answer = exchange(&door, open(), "GET", "/desk/v1", &[], Vec::new()).await;
    assert_eq!((answer.status, answer.json()), (405, json!({"error": "Method Not Allowed"})));
    let answer = exchange(&door, open(), "POST", CARD, &[], Vec::new()).await;
    assert_eq!(answer.status, 405);
    door.aclose().await;
    store.close().await;
}

fn node_authorized() -> TextServing {
    let mut serving = serving();
    serving.request.authorized = true;
    serving
}

// Catches: a card pointing callers somewhere the request did not reach.
async fn the_card_publishes_where_the_request_reached_the_endpoint(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let door = door(&store, Arc::new(Host));
    let url = |endpoint_url: Option<&str>, scheme| {
        let mut serving = node_authorized();
        serving.endpoint_url = endpoint_url.map(str::to_owned);
        serving.request.scheme = scheme;
        let door = &door;
        async move {
            let card = exchange(door, serving, "GET", CARD, &[], Vec::new()).await.json();
            card["supportedInterfaces"][0]["url"].as_str().unwrap().to_owned()
        }
    };
    assert_eq!(url(None, HttpScheme::Http).await, "http://agents.test/desk/v1");
    assert_eq!(
        url(Some("/agents/front/_/desk"), HttpScheme::Https).await,
        "https://agents.test/agents/front/_/desk/v1"
    );
    assert_eq!(
        url(Some("https://acme.livekit.cloud/agents/front/prod/desk"), HttpScheme::Http).await,
        "https://acme.livekit.cloud/agents/front/prod/desk/v1"
    );
    let card = exchange(&door, node_authorized(), "GET", CARD, &[], Vec::new()).await.json();
    assert_eq!((card["name"].as_str(), card["version"].as_str()), (Some("desk"), Some("v1")));
    assert!(card["securityRequirements"].as_array().is_some_and(|r| !r.is_empty()));
    door.aclose().await;
    store.close().await;
}

fn thread_authorization(scope: &str) -> String {
    let grant =
        credentials().thread_grant_token(thread_grant(scope, true), "caller".into(), 60).unwrap();
    format!("Bearer {grant}")
}

// Catches: a payload over the budget buffered whole or reaching the turn.
async fn a_body_over_the_budget_is_refused_before_any_turn(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let door = door(&store, Arc::new(Host));
    let chunk = vec![b' '; MAX_PAYLOAD_BYTES / 4];
    let body = vec![chunk.clone(), chunk.clone(), chunk.clone(), chunk, vec![b' ']];
    let scope = shortuuid("customer:");
    let authorization = thread_authorization(&scope);
    let headers = [("authorization", authorization.as_str())];
    let answer = exchange(&door, node_authorized(), "POST", "/desk/v1", &headers, body).await;
    assert_eq!(answer.status, 200);
    assert_eq!(answer.json()["error"]["code"], -32602);
    let listed = store
        .storage
        .list_threads(livekit_protocol::agent::agent_thread::ListRequest {
            scope,
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(listed.threads.is_empty());
    door.aclose().await;
    store.close().await;
}

// Catches: a stream answered as one JSON body, or SSE without the headers a client relies on.
async fn a_streaming_method_answers_sse_and_echoes_the_extension(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let door = door(&store, Arc::new(Host));
    let authorization = thread_authorization("customer:42");
    let message = |method: &str, id: &str| {
        vec![body(
            method,
            json!({"message": {"messageId": id, "role": "ROLE_USER", "parts": [{"text": "hi"}]}}),
        )]
    };
    let headers = [("authorization", authorization.as_str()), ("a2a-extensions", EXTENSION_URI)];
    let sse = exchange(
        &door,
        serving(),
        "POST",
        "/desk/v1",
        &headers,
        message("SendStreamingMessage", "m1"),
    )
    .await;
    assert_eq!(sse.status, 200);
    assert_eq!(sse.header("content-type"), Some("text/event-stream"));
    assert_eq!(sse.header("cache-control"), Some("no-cache"));
    assert_eq!(sse.header("a2a-extensions"), Some(EXTENSION_URI));
    let text = String::from_utf8(sse.body).unwrap();
    let events: Vec<Value> = text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).unwrap())
        .collect();
    assert!(events.len() > 2, "{text}");
    assert!(events[0]["result"]["task"].is_object());
    assert_eq!(
        events.last().unwrap()["result"]["statusUpdate"]["status"]["state"],
        "TASK_STATE_COMPLETED"
    );

    let plain = [("authorization", authorization.as_str())];
    let json =
        exchange(&door, serving(), "POST", "/desk/v1", &plain, message("SendMessage", "m2")).await;
    assert_eq!(json.header("content-type"), Some("application/json"));
    assert_eq!(json.header("a2a-extensions"), None);
    assert_eq!(json.json()["result"]["task"]["status"]["state"], "TASK_STATE_COMPLETED");

    // the door's own refusal: a grant that may not write gets 403, not a JSON-RPC error
    let read_only = credentials()
        .thread_grant_token(
            AuthGrant { scope: "customer:42".into(), read: true, ..Default::default() },
            "reader".into(),
            60,
        )
        .unwrap();
    let read_only = format!("Bearer {read_only}");
    let refused = exchange(
        &door,
        serving(),
        "POST",
        "/desk/v1",
        &[("authorization", read_only.as_str())],
        message("SendMessage", "m3"),
    )
    .await;
    assert_eq!(refused.status, 403);
    assert!(refused.json()["error"].is_string());
    door.aclose().await;
    store.close().await;
}

// Catches: a bearer authorizing past its grant: a scope covers its own threads only, explicit
// ids cover theirs but create none, and a project credential alone reaches no thread.
async fn thread_authority_is_checked_on_every_request(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let door = door(&store, Arc::new(Host));
    let mint = |grant: AuthGrant| {
        format!("Bearer {}", credentials().thread_grant_token(grant, "caller".into(), 60).unwrap())
    };
    let scoped = |scope: &str| {
        mint(AuthGrant {
            scope: scope.into(),
            create: true,
            write: true,
            read: true,
            list: true,
            ..Default::default()
        })
    };
    let call = |authorization: String, method: &'static str, params: Value| {
        let door = &door;
        async move {
            let headers = [("authorization", authorization.as_str())];
            exchange(door, serving(), "POST", "/desk/v1", &headers, vec![body(method, params)])
                .await
        }
    };
    let message = |id: &str, context: Option<&str>| {
        let mut message = json!({"messageId": id, "role": "ROLE_USER", "parts": [{"text": "hi"}]});
        if let Some(context) = context {
            message["contextId"] = json!(context);
        }
        json!({ "message": message })
    };
    let alice = scoped("user:alice");
    let created = call(alice.clone(), "SendMessage", message("m1", None)).await;
    let context = created.json()["result"]["task"]["contextId"].as_str().unwrap().to_owned();
    let info = store.storage.get_thread(&context).await.unwrap();
    assert_eq!(info.scope, "user:alice");

    let bob = call(scoped("user:bob"), "SendMessage", message("m2", Some(&context))).await;
    assert_eq!(bob.status, 403);
    let listed = call(alice, "ListTasks", json!({"contextId": context})).await;
    assert_eq!(listed.status, 200);
    let by_id = mint(AuthGrant {
        thread_ids: vec![context.clone()],
        create: true,
        write: true,
        read: true,
        ..Default::default()
    });
    let listed = call(by_id.clone(), "ListTasks", json!({"contextId": context})).await;
    assert_eq!(listed.json()["result"]["tasks"].as_array().unwrap().len(), 1);
    assert_eq!(call(by_id, "SendMessage", message("m3", None)).await.status, 403);
    let project = format!("Bearer {}", credentials().project_token("front".into(), 60).unwrap());
    assert_eq!(call(project, "SendMessage", message("m4", Some(&context))).await.status, 403);
    door.aclose().await;
    store.close().await;
}

/// `method`'s frames until it ends: each result with its SSE cursor.
async fn frames(door: &Door, method: &str, params: Value) -> Vec<(Option<String>, Value)> {
    let response =
        door.dispatch(body(method, params), principal(true), None, None, None, None, None).await;
    let mut frames = Vec::new();
    let next = async {
        while let Some(frame) = response.next().await.unwrap() {
            // A keep-alive carries no result.
            if frame.json.is_empty() {
                continue;
            }
            let cursor =
                frame.sse.lines().find_map(|line| line.strip_prefix("id: ")).map(str::to_owned);
            let envelope: JsonRpcResponse = serde_json::from_str(&frame.json).unwrap();
            frames.push((cursor, serde_json::to_value(envelope.result.unwrap()).unwrap()));
        }
    };
    tokio::time::timeout(Duration::from_secs(60), next).await.expect("the response ends");
    frames
}

fn state(event: &Value) -> Option<&str> {
    event
        .pointer("/statusUpdate/status/state")
        .or_else(|| event.pointer("/task/status/state"))?
        .as_str()
}

/// A task canceled while it waits for input never closes its stream; its subscription ends with
/// the stored status all the same.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subscription_ends_at_a_terminal_task_whose_stream_is_open() {
    let (store, door, clock) = frozen(Arc::new(AskingHost)).await;
    let sent = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    let task = sent[0].1["task"].clone();
    let reference = json!({"id": task["id"], "contextId": task["contextId"]});
    assert_eq!(state(&sent.last().unwrap().1), Some("TASK_STATE_INPUT_REQUIRED"));
    assert!(sent.iter().all(|(cursor, _)| cursor.is_some()));
    let canceled = frames(&door, "CancelTask", reference.clone()).await;
    assert_eq!(canceled[0].1["status"]["state"], "TASK_STATE_CANCELED");
    let replay = frames_settled(&door, &clock, "SubscribeToTask", reference).await;
    let (kept, last) = replay.split_at(replay.len() - 1);
    assert_eq!(kept, &sent[..]);
    assert_eq!(last[0].0, None);
    assert_eq!(state(&last[0].1), Some("TASK_STATE_CANCELED"));
    door.aclose().await;
    store.close().await;
}

/// A reader resuming at a waiting task's question, the end of its stream, gets the stored
/// question at once: it does not wait out a long-poll first.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subscription_resuming_at_the_question_ends_at_once() {
    // On a clock that never moves, a long-poll would never end.
    let (store, door, _clock) = frozen(Arc::new(AskingHost)).await;
    let sent = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    let task = sent[0].1["task"].clone();
    let (question, at) = sent.last().unwrap();
    assert_eq!(state(at), Some("TASK_STATE_INPUT_REQUIRED"));
    let resume = json!({"id": task["id"], "contextId": task["contextId"], "offset": question.clone().unwrap()});
    let resumed = frames(&door, "SubscribeToTask", resume).await;
    assert_eq!(resumed.len(), 1);
    assert_eq!(resumed[0].0, None);
    assert_eq!(state(&resumed[0].1), Some("TASK_STATE_INPUT_REQUIRED"));
    door.aclose().await;
    store.close().await;
}

/// A stream that lost a write is closed at the gap: the continuation's events reach its own
/// observer without cursors, and a reader stops at the gap with the task's stored status.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_reader_stops_at_a_gap_and_gets_the_stored_status() {
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(AskingHost));
    let sent = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    let task = sent[0].1["task"].clone();
    let (id, context) = (task["id"].as_str().unwrap(), task["contextId"].as_str().unwrap());
    // As a publisher whose append failed closes it.
    let streams = store.namespace.task_streams().await.unwrap().unwrap();
    streams.writer(id, context, shortuuid("prd_")).append(&[], true).await.unwrap();
    let answered = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "answer", "contextId": context, "taskId": id, "role": "ROLE_USER", "parts": [{"text": "Ada"}]}})).await;
    assert!(answered.iter().all(|(cursor, _)| cursor.is_none()));
    assert_eq!(state(&answered.last().unwrap().1), Some("TASK_STATE_COMPLETED"));
    let replay = frames(&door, "SubscribeToTask", json!({"id": id, "contextId": context})).await;
    let (kept, last) = replay.split_at(replay.len() - 1);
    assert_eq!(kept, &sent[..]);
    assert_eq!(last[0].0, None);
    assert_eq!(state(&last[0].1), Some("TASK_STATE_COMPLETED"));
    door.aclose().await;
    store.close().await;
}

/// A burst of events is kept in batches, in order: every frame has the next cursor, and a replay
/// from the start reads exactly what the observer got.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_burst_is_kept_in_order_with_contiguous_cursors() {
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(BurstHost));
    let sent = frames(
        &door,
        "SendStreamingMessage",
        json!({"message": {"messageId": "go", "role": "ROLE_USER", "parts": [{"text": "go"}]}}),
    )
    .await;
    assert!(sent.len() > 100);
    for (i, (cursor, _)) in sent.iter().enumerate() {
        assert_eq!(cursor.as_deref(), Some(format!("{:016}", i + 1).as_str()));
    }
    assert_eq!(state(&sent.last().unwrap().1), Some("TASK_STATE_COMPLETED"));
    let task = &sent[0].1["task"];
    let replay =
        frames(&door, "SubscribeToTask", json!({"id": task["id"], "contextId": task["contextId"]}))
            .await;
    assert_eq!(replay, sent);
    door.aclose().await;
    store.close().await;
}

/// A question leaves the stream open for its answer: a subscription ends at it while the task
/// waits, and once answered, a replay passes it and follows the answer's turn to its end.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subscription_ends_at_a_question_and_a_replay_follows_its_answer() {
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(AskingHost));
    let asked = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    assert_eq!(state(&asked.last().unwrap().1), Some("TASK_STATE_INPUT_REQUIRED"));
    let task = asked[0].1["task"].clone();
    let reference = json!({"id": task["id"], "contextId": task["contextId"]});
    assert_eq!(frames(&door, "SubscribeToTask", reference.clone()).await, asked);
    let answered = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "answer", "contextId": task["contextId"], "taskId": task["id"], "role": "ROLE_USER", "parts": [{"text": "Ada"}]}})).await;
    assert_eq!(state(&answered.last().unwrap().1), Some("TASK_STATE_COMPLETED"));
    let replay = frames(&door, "SubscribeToTask", reference).await;
    assert_eq!(replay, [asked, answered].concat());
    door.aclose().await;
    store.close().await;
}

static ANSWER_GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(0);

host!(GatedAskingHost, |ctx, turn| {
    let start = ctx.batch.last().and_then(|message| message.parts.first()).is_some_and(|part| {
        matches!(part, lk_agents_abi::a2a::client::MessagePart::TextPart { text, .. } if text == "start")
    });
    turn.progress("answering".into()).await;
    if start {
        HandlerOutput { input_required: Some("Your name?".into()), ..Default::default() }
    } else {
        ANSWER_GATE.acquire().await.unwrap().forget();
        HandlerOutput { output: Some(json!("Hello")), ..Default::default() }
    }
});

/// A second answer to a question, arriving while the first answer's turn writes the task's
/// stream, keeps nothing there and closes nothing: a replay is the question and the first
/// answer, through its end.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_second_answer_does_not_close_the_stream_the_first_writes() {
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(GatedAskingHost));
    let asked = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    let task = asked[0].1["task"].clone();
    let answer = |id: &str| {
        body(
            "SendStreamingMessage",
            json!({"message": {"messageId": id, "contextId": task["contextId"], "taskId": task["id"], "role": "ROLE_USER", "parts": [{"text": "Ada"}]}}),
        )
    };
    let first = door.dispatch(answer("one"), principal(true), None, None, None, None, None).await;
    let mut answered = Vec::new();
    // The first answer's turn is running: its submitted snapshot and progress are kept.
    while answered.len() < 2 {
        answered.push(frame_of(&first.next().await.unwrap().unwrap()));
    }
    let second = door.dispatch(answer("two"), principal(true), None, None, None, None, None).await;
    // Its announce is sent once its stream was looked at.
    second.next().await.unwrap();
    ANSWER_GATE.add_permits(2);
    while let Some(frame) = first.next().await.unwrap() {
        answered.push(frame_of(&frame));
    }
    while second.next().await.unwrap().is_some() {}
    assert!(answered.iter().all(|(cursor, _)| cursor.is_some()), "{answered:?}");
    assert_eq!(state(&answered.last().unwrap().1), Some("TASK_STATE_COMPLETED"));
    let replay =
        frames(&door, "SubscribeToTask", json!({"id": task["id"], "contextId": task["contextId"]}))
            .await;
    assert_eq!(replay, [asked, answered].concat());
    door.aclose().await;
    store.close().await;
}

host!(AskingTwiceHost, |ctx, turn| {
    let start = ctx.batch.last().and_then(|message| message.parts.first()).is_some_and(|part| {
        matches!(part, lk_agents_abi::a2a::client::MessagePart::TextPart { text, .. } if text == "start")
    });
    turn.progress("answering".into()).await;
    let question = if start { "Your name?" } else { "Your city?" };
    HandlerOutput { input_required: Some(question.into()), ..Default::default() }
});

/// A replay that reaches an answered question, while the task waits on a later one its stream
/// does not hold yet, ends with the stored question, not the replayed one.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_replay_ending_at_an_answered_question_sends_the_stored_one() {
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(AskingTwiceHost));
    let asked = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    let task = asked[0].1["task"].clone();
    // The answer's turn runs on a worker whose storage keeps no streams: the task's row asks the
    // second question, its stream still ends at the first.
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    let local = Some(lk_agents_abi::storage::LocalStorageOptions {
        directory: Some(store.dir.as_ref().unwrap().display().to_string()),
        project_id: "default".into(),
    });
    use lk_agents_abi::storage::Storage as _;
    let plain = Arc::new(
        lk_agents_storage::storage::Namespace::new(&env, local, None, None, None, None, None, None)
            .unwrap(),
    );
    let other = Door::new(&env, plain.clone(), config(), Arc::new(AskingTwiceHost), None).unwrap();
    let answered = frames(&other, "SendStreamingMessage", json!({"message": {"messageId": "answer", "contextId": task["contextId"], "taskId": task["id"], "role": "ROLE_USER", "parts": [{"text": "Ada"}]}})).await;
    let stored = answered.last().unwrap().1.clone();
    assert_eq!(state(&stored), Some("TASK_STATE_INPUT_REQUIRED"));

    let replay =
        frames(&door, "SubscribeToTask", json!({"id": task["id"], "contextId": task["contextId"]}))
            .await;
    let (kept, last) = replay.split_at(replay.len() - 1);
    assert_eq!(kept, &asked[..]);
    assert_eq!(last[0].0, None);
    assert_eq!(
        last[0].1["statusUpdate"]["status"]["message"]["messageId"],
        stored["statusUpdate"]["status"]["message"]["messageId"]
    );
    other.aclose().await;
    plain.aclose().await;
    door.aclose().await;
    store.close().await;
}

/// An answer to a question its task's stream does not hold keeps nothing and ends the stream
/// there: the turn that asked it kept no events, and a later answer must not continue an earlier
/// question across them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_answer_to_a_question_the_stream_lacks_closes_it_at_the_gap() {
    use lk_agents_abi::storage::Storage as _;
    let (store, door, clock) = frozen(Arc::new(AskingTwiceHost)).await;
    let asked = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    let task = asked[0].1["task"].clone();
    let answer = |id: &str| json!({"message": {"messageId": id, "contextId": task["contextId"], "taskId": task["id"], "role": "ROLE_USER", "parts": [{"text": "Ada"}]}});
    // The first answer's turn, on a worker that keeps no streams, asks the second question.
    let mut env = lk_agents_net::env::ProcessEnv::current_runtime();
    env.clock = clock.clone();
    let local = Some(lk_agents_abi::storage::LocalStorageOptions {
        directory: Some(store.dir.as_ref().unwrap().display().to_string()),
        project_id: "default".into(),
    });
    let plain = Arc::new(
        lk_agents_storage::storage::Namespace::new(&env, local, None, None, None, None, None, None)
            .unwrap(),
    );
    let other = Door::new(&env, plain.clone(), config(), Arc::new(AskingTwiceHost), None).unwrap();
    frames(&other, "SendStreamingMessage", answer("first")).await;

    let second = frames_settled(&door, &clock, "SendStreamingMessage", answer("second")).await;
    assert!(second.iter().all(|(cursor, _)| cursor.is_none()), "{second:?}");
    let kept = store.namespace.task_streams().await.unwrap().unwrap();
    let id = task["id"].as_str().unwrap();
    let all = kept.read(id, lk_agents_storage::streams::START, false).await.unwrap();
    assert!(all.closed, "the stream stayed open at the gap");
    assert_eq!(all.records.len(), asked.len());
    other.aclose().await;
    plain.aclose().await;
    door.aclose().await;
    store.close().await;
}

/// A resent message is answered from its task without a turn, and its answer is not kept again:
/// the stream of a task that waits on a question, still open, holds the original's events once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_resent_message_does_not_write_its_task_stream_again() {
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(AskingHost));
    let asked = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    assert_eq!(state(&asked.last().unwrap().1), Some("TASK_STATE_INPUT_REQUIRED"));
    let task = asked[0].1["task"].clone();
    let resent = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "contextId": task["contextId"], "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    assert_eq!(resent[0].1["task"]["id"], task["id"]);
    assert!(resent.iter().all(|(cursor, _)| cursor.is_none()), "{resent:?}");
    let replay =
        frames(&door, "SubscribeToTask", json!({"id": task["id"], "contextId": task["contextId"]}))
            .await;
    assert_eq!(replay, asked);
    door.aclose().await;
    store.close().await;
}

/// A continuation keeps nothing on a stream that does not end at its question, as after a lost
/// write whose close failed too, nor closes it: another answer's turn may be writing it. A replay
/// stops at the gap, with the task's stored status.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_continuation_does_not_append_across_an_open_gap() {
    let (store, door, clock) = frozen(Arc::new(AskingHost)).await;
    let asked = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    let task = asked[0].1["task"].clone();
    let (id, context) = (task["id"].as_str().unwrap(), task["contextId"].as_str().unwrap());
    // A record after the question stands for a stream that lost the question and stayed open.
    let streams = store.namespace.task_streams().await.unwrap().unwrap();
    let stray = json!({"task": task});
    streams
        .writer(id, context, shortuuid("prd_"))
        .append(std::slice::from_ref(&stray), false)
        .await
        .unwrap();
    let answered = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "answer", "contextId": context, "taskId": id, "role": "ROLE_USER", "parts": [{"text": "Ada"}]}})).await;
    assert!(answered.iter().all(|(cursor, _)| cursor.is_none()), "{answered:?}");
    assert_eq!(state(&answered.last().unwrap().1), Some("TASK_STATE_COMPLETED"));
    let replay =
        frames_settled(&door, &clock, "SubscribeToTask", json!({"id": id, "contextId": context}))
            .await;
    let (kept, last) = replay.split_at(replay.len() - 1);
    assert_eq!(kept.len(), asked.len() + 1);
    assert_eq!(kept[..asked.len()], asked[..]);
    assert_eq!(kept[asked.len()].1, stray);
    assert_eq!(last[0].0, None);
    assert_eq!(state(&last[0].1), Some("TASK_STATE_COMPLETED"));
    door.aclose().await;
    store.close().await;
}

/// A batch kept while an append was in flight reaches an observer that reads, if slowly: it is
/// sent as the observer makes room, never detached for arriving at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_kept_batch_waits_for_a_slow_reader_instead_of_detaching_it() {
    // On a clock that never moves, the reader is slow only in turns, never for `ROOM_WAIT`.
    let (store, door, _clock) = frozen(Arc::new(BurstHost)).await;
    let response = door
        .dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "go", "role": "ROLE_USER", "parts": [{"text": "go"}]}})), principal(true), None, None, None, None, None)
        .await;
    let mut results = Vec::new();
    let read = async {
        while let Some(frame) = response.next().await.unwrap() {
            let envelope: JsonRpcResponse = serde_json::from_str(&frame.json).unwrap();
            assert!(envelope.error.is_none(), "{:?}", envelope.error);
            results.push(serde_json::to_value(envelope.result.unwrap()).unwrap());
            // Slow: the writer fills the response while the reader stands aside.
            for _ in 0..16 {
                tokio::task::yield_now().await;
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(60), read).await.expect("the response ends");
    assert!(results.len() > 100);
    assert_eq!(state(results.last().unwrap()), Some("TASK_STATE_COMPLETED"));
    door.aclose().await;
    store.close().await;
}

static LIVE_GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(0);

host!(GatedHost, |_ctx, turn| {
    turn.progress("started".into()).await;
    LIVE_GATE.acquire().await.unwrap().forget();
    HandlerOutput { output: Some(json!("done")), ..Default::default() }
});

/// [`frames`], the clock moving along while the response is waited on, for one that waits out
/// `SETTLE`. Its store's leases are long, so they are not outrun.
async fn frames_settled(
    door: &Door,
    clock: &lk_agents_abi::VirtualClock,
    method: &str,
    params: Value,
) -> Vec<(Option<String>, Value)> {
    let response = frames(door, method, params);
    tokio::pin!(response);
    loop {
        tokio::select! {
            biased;
            frames = &mut response => return frames,
            () = tokio::task::yield_now() => clock.advance(Duration::from_millis(100)),
        }
    }
}

/// A frame's cursor and result.
fn frame_of(frame: &lk_agents_abi::a2a::door::DoorFrame) -> (Option<String>, Value) {
    let cursor = frame.sse.lines().find_map(|line| line.strip_prefix("id: ")).map(str::to_owned);
    let envelope: JsonRpcResponse = serde_json::from_str(&frame.json).unwrap();
    (cursor, serde_json::to_value(envelope.result.unwrap()).unwrap())
}

/// A follow-up that joins a task another turn runs keeps nothing in that task's stream: the
/// running turn is its only writer, and a replay reads exactly what that turn's caller got.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_live_follow_up_does_not_write_the_running_tasks_stream() {
    let store = Backend::streaming_store().await;
    let mut live = config();
    live.options.policy = PolicySpec::All(Policy::Live);
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    let door = Door::new(&env, store.namespace.clone(), live, Arc::new(GatedHost), None).unwrap();
    let first = door.dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "first", "role": "ROLE_USER", "parts": [{"text": "go"}]}})), principal(true), None, None, None, None, None).await;
    let mut sent = Vec::new();
    while sent.len() < 2 {
        sent.push(frame_of(&first.next().await.unwrap().unwrap()));
    }
    let task = sent[0].1["task"].clone();
    let follow = door.dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "follow", "contextId": task["contextId"], "taskId": task["id"], "role": "ROLE_USER", "parts": [{"text": "more"}]}})), principal(true), None, None, None, None, None).await;
    // Joined: the follow-up's response has begun.
    follow.next().await.unwrap().unwrap();
    LIVE_GATE.add_permits(2);
    while let Some(frame) = first.next().await.unwrap() {
        sent.push(frame_of(&frame));
    }
    while follow.next().await.unwrap().is_some() {}
    let replay =
        frames(&door, "SubscribeToTask", json!({"id": task["id"], "contextId": task["contextId"]}))
            .await;
    assert_eq!(replay, sent);
    door.aclose().await;
    store.close().await;
}

lk_agents_storage::contract!(
    create_requires_write_before_allocating_a_thread,
    live_streams_have_no_replay_cursor_and_subscriptions_are_unsupported,
    streaming_acceptance_precedes_the_partition_wait,
    a_continuation_keeps_one_wire_identity,
    a_slow_observer_detaches_without_canceling_the_task,
    the_caller_is_authenticated_in_order,
    the_card_and_the_methods_are_the_only_routes,
    the_card_publishes_where_the_request_reached_the_endpoint,
    a_body_over_the_budget_is_refused_before_any_turn,
    a_streaming_method_answers_sse_and_echoes_the_extension,
    thread_authority_is_checked_on_every_request
);

#[test]
fn handler_and_payload_capacity_recover_when_operations_finish() {
    let admission = Admission { max_handlers: 2, max_bytes: 16, ..Admission::default() };
    let first = admission.try_exchange(9).unwrap();
    assert!(admission.try_exchange(8).is_none());
    assert!(admission.try_exchange(usize::MAX).is_none());
    let second = admission.try_exchange(7).unwrap();
    assert!(admission.try_exchange(0).is_none());
    drop(first);
    assert!(admission.try_exchange(9).is_some());
    drop(second);
    assert_eq!(admission.budget.lock().handlers, 0);
    assert_eq!(admission.budget.lock().bytes, 0);
}

static AFTER_QUESTION: tokio::sync::Notify = tokio::sync::Notify::const_new();
static ASK: tokio::sync::Notify = tokio::sync::Notify::const_new();
static COMPLETE: tokio::sync::Notify = tokio::sync::Notify::const_new();

host!(Overlapping, |ctx, turn| {
    use lk_agents_abi::agent::run::{Output, RunQuestion};
    use lk_agents_abi::agent::run::{RunOutcome, RunResult, SayOutcome};
    use lk_agents_abi::text_session::{LiveTurnReport, TextSessionTurn};
    let report = |number, working, outcome| {
        let origin = turn.live_origin().unwrap();
        let state = lk_agents_abi::session::snapshot::SessionSnapshot::new(
            "session".into(),
            ctx.task_id.clone(),
            "desk".into(),
        );
        LiveTurnReport {
            turn: number,
            origin,
            working,
            result: Box::new(Ok(TextSessionTurn {
                result: RunResult {
                    outcome,
                    interrupted: false,
                    new_messages: vec![],
                    all_messages: vec![],
                    usage: Default::default(),
                    verbatim: None,
                    pending_call: None,
                    input_requirements: vec![],
                },
                state,
            })),
        }
    };
    match ctx.batch.last().unwrap().message_id.as_deref().unwrap() {
        "start" => HandlerOutput { input_required: Some("Where?".into()), ..Default::default() },
        "answer" => {
            turn.live_turn(report(1, true, RunOutcome::NoOutput)).await.unwrap().await.unwrap();
            let text = lk_agents_abi::ChatMessage::text(
                "still-running",
                lk_agents_abi::Role::Assistant,
                "Checking.",
                std::time::UNIX_EPOCH,
            );
            assert!(matches!(turn.say(text).await, SayOutcome::Delivered));
            turn.progress("checking".into()).await;
            ASK.notified().await;
            let question = RunOutcome::InputRequired(RunQuestion {
                question: "Which room?".into(),
                verbatim: false,
            });
            turn.live_turn(report(2, true, question)).await.unwrap().await.unwrap();
            let late = lk_agents_abi::ChatMessage::text(
                "after-question",
                lk_agents_abi::Role::Assistant,
                "Late output",
                std::time::UNIX_EPOCH,
            );
            assert!(matches!(turn.say(late).await, SayOutcome::Failed));
            turn.progress("late progress".into()).await;
            AFTER_QUESTION.notify_one();

            drop(
                turn.live_turn(report(
                    3,
                    false,
                    RunOutcome::InputRequired(RunQuestion {
                        question: "When?".into(),
                        verbatim: false,
                    }),
                ))
                .await
                .unwrap(),
            );
            HandlerOutput::default()
        }
        _ => {
            turn.progress("searching".into()).await;
            let exact = lk_agents_abi::ChatMessage::text(
                "ref",
                lk_agents_abi::Role::Assistant,
                "Room 12",
                std::time::UNIX_EPOCH,
            );
            assert!(matches!(turn.say(exact).await, SayOutcome::Delivered));
            COMPLETE.notified().await;
            drop(
                turn.live_turn(report(
                    4,
                    false,
                    RunOutcome::Completed { output: Output::Text("done".into()) },
                ))
                .await
                .unwrap(),
            );
            HandlerOutput::default()
        }
    }
});

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn live_continuation_can_ask_while_a_peer_streams_on_the_same_door() {
    let store = Backend::streaming_store().await;
    let mut live = config();
    live.options.policy = PolicySpec::All(Policy::Live);
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    let door = Door::new(&env, store.namespace.clone(), live, Arc::new(Overlapping), None).unwrap();
    let send = |message| {
        door.dispatch(
            body("SendStreamingMessage", json!({"message":message})),
            principal(true),
            None,
            None,
            None,
            None,
            None,
        )
    };
    let run = async {
        let start =
            send(json!({"messageId":"start","role":"ROLE_USER","parts":[{"text":"book"}]})).await;
        let task = frame_of(&start.next().await.unwrap().unwrap()).1["task"].clone();
        while start.next().await.unwrap().is_some() {}
        let owner = send(json!({"messageId":"answer","taskId":task["id"],"contextId":task["contextId"],"role":"ROLE_USER","parts":[{"text":"Dublin"}]})).await;
        assert_eq!(frame_of(&owner.next().await.unwrap().unwrap()).1["task"]["id"], task["id"]);
        let exact = frame_of(&owner.next().await.unwrap().unwrap()).1;
        assert_eq!(exact["statusUpdate"]["status"]["message"]["messageId"], "still-running");
        assert_eq!(
            frame_of(&owner.next().await.unwrap().unwrap()).1["statusUpdate"]["taskId"],
            task["id"]
        );
        let peer = send(json!({"messageId":"peer","contextId":task["contextId"],"role":"ROLE_USER","parts":[{"text":"room"}]})).await;
        let id = frame_of(&peer.next().await.unwrap().unwrap()).1["task"]["id"].clone();
        assert_ne!(id, task["id"]);
        let progress = frame_of(&peer.next().await.unwrap().unwrap()).1;
        assert_eq!(progress["statusUpdate"]["taskId"], id);
        let exact = frame_of(&peer.next().await.unwrap().unwrap()).1;
        assert_eq!(exact["statusUpdate"]["taskId"], id);
        assert_eq!(exact["statusUpdate"]["status"]["message"]["messageId"], "ref");
        ASK.notify_one();
        let (cursor, question) = frame_of(&owner.next().await.unwrap().unwrap());
        assert_eq!(state(&question), Some("TASK_STATE_INPUT_REQUIRED"));
        assert_eq!(
            question["statusUpdate"]["status"]["message"]["parts"][0]["text"],
            "Which room?"
        );
        assert!(owner.next().await.unwrap().is_none());
        AFTER_QUESTION.notified().await;
        // The next answer must still be able to claim the question's cursor.
        let streams = store.namespace.task_streams().await.unwrap().unwrap();
        let tail =
            streams.read(task["id"].as_str().unwrap(), &cursor.unwrap(), false).await.unwrap();
        assert!(!tail.closed);
        assert!(tail.records.is_empty());
        COMPLETE.notify_one();
        let mut last = None;
        while let Some(frame) = peer.next().await.unwrap() {
            last = Some(frame_of(&frame).1);
        }
        assert_eq!(state(&last.unwrap()), Some("TASK_STATE_COMPLETED"));
    };
    tokio::time::timeout(Duration::from_secs(10), run)
        .await
        .expect("both responses finish independently");
    door.aclose().await;
    store.close().await;
}
