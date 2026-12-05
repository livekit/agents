use super::Admission;
use super::serve::serve;
use super::{Door, MAX_PAYLOAD_BYTES};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use a2a::{JsonRpcResponse, StreamResponse};
use lk_agents_abi::a2a::auth::Credentials;
use lk_agents_abi::a2a::auth::{AuthGrant, AuthPrincipal, PrincipalKind};
use lk_agents_abi::a2a::card::EndpointDescriptor;
use lk_agents_abi::a2a::door::{A2ADoor as _, DoorConfig, DoorError, TextServing};
use lk_agents_abi::a2a::metadata::EXTENSION_URI;
use lk_agents_abi::a2a::metadata::PROGRESS_KEY;
use lk_agents_abi::a2a::options::{DebounceSpec, Policy, PolicySpec, TurnOptions};
use lk_agents_abi::a2a::turn::{HandlerOutput, HandlerPort, TurnContext, TurnHost};
use lk_agents_abi::errors::ProviderError;
use lk_agents_abi::worker::http::{
    EndpointRequest, ExchangeError, ExchangeEvent, ExchangeMessage, HttpExchange, HttpScheme,
    RequestHead,
};
use lk_agents_net::signal;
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

host!(Host, |_ctx, turn| {
    turn.progress("working".into()).await;
    turn.token("reply".into()).await;
    HandlerOutput { output: Some(json!("reply")), ..Default::default() }
});

/// The text of the turn's last message.
fn text(ctx: &TurnContext) -> &str {
    ctx.batch
        .last()
        .and_then(|message| message.parts.first())
        .and_then(|part| match part {
            lk_agents_abi::a2a::client::MessagePart::TextPart { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .unwrap_or_default()
}

host!(AskingHost, |ctx, turn| {
    let text = text(ctx);
    turn.progress("answering".into()).await;
    if text == "start" {
        HandlerOutput { input_required: Some("Your name?".into()), ..Default::default() }
    } else {
        HandlerOutput { output: Some(json!(format!("Hello {text}"))), ..Default::default() }
    }
});

/// A live handler per message text: it reports, checkpoints, and once its gate opens streams
/// and returns its answer.
struct Gated {
    started: signal::Producer<HashSet<String>>,
    opened: signal::Producer<HashSet<String>>,
}

impl Default for Gated {
    fn default() -> Self {
        Self { started: signal::signal(HashSet::new()).0, opened: signal::signal(HashSet::new()).0 }
    }
}

impl Gated {
    fn open(&self, text: &str) {
        self.opened.modify(|opened| opened.insert(text.into()));
    }

    async fn started(&self, text: &str) {
        self.started.cell().until(|started| started.contains(text)).await;
    }
}

impl TurnHost for Gated {
    fn handle<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        ctx: &'a TurnContext,
        turn: Arc<dyn HandlerPort>,
        _cancel: Arc<dyn lk_agents_abi::invoke::Cancellation>,
    ) -> lk_agents_abi::BoxFuture<'a, Result<HandlerOutput, ProviderError>> {
        Box::pin(async move {
            let text = text(ctx);
            self.started.modify(|started| started.insert(text.into()));
            turn.progress(format!("{text} working")).await;
            turn.checkpoint().await;
            self.opened.cell().until(|opened| opened.contains(text)).await;
            turn.token(format!("{text} done")).await;
            Ok(HandlerOutput { output: Some(json!(format!("{text} done"))), ..Default::default() })
        })
    }
}

/// A desk whose "first" asks which day, and whose answer holds until its gate opens, then keeps
/// the task working in the background.
#[derive(Default)]
struct Rescheduling(Gated);

impl TurnHost for Rescheduling {
    fn handle<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        ctx: &'a TurnContext,
        _turn: Arc<dyn HandlerPort>,
        _cancel: Arc<dyn lk_agents_abi::invoke::Cancellation>,
    ) -> lk_agents_abi::BoxFuture<'a, Result<HandlerOutput, ProviderError>> {
        Box::pin(async move {
            let text = text(ctx);
            if text == "first" {
                let input_required = Some("Which day?".into());
                return Ok(HandlerOutput { input_required, ..Default::default() });
            }
            self.0.started.modify(|started| started.insert(text.into()));
            self.0.opened.cell().until(|opened| opened.contains(text)).await;
            let status = Some(lk_agents_storage::TaskState::Working);
            Ok(HandlerOutput { output: Some(json!("on it")), status, ..Default::default() })
        })
    }
}

host!(BurstHost, |_ctx, turn| {
    for n in 0..100 {
        turn.progress(format!("step {n}")).await;
    }
    HandlerOutput { output: Some(json!("done")), ..Default::default() }
});

fn principal(write: bool) -> AuthPrincipal {
    AuthPrincipal {
        kind: PrincipalKind::Grant,
        grant: Some(AuthGrant {
            scope: "customer:42".into(),
            create: true,
            write,
            read: true,
            ..Default::default()
        }),
        identity: "caller".into(),
        claims: Default::default(),
        endpoint_call: false,
    }
}

fn door(store: &Store, host: Arc<dyn TurnHost>) -> Door {
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    Door::new(&env, store.namespace.clone(), config(), host, None).unwrap()
}

fn live_door(store: &Store, host: Arc<dyn TurnHost>) -> Door {
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    let mut config = config();
    config.options.policy = PolicySpec::All(Policy::Live);
    Door::new(&env, store.namespace.clone(), config, host, None).unwrap()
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
    let response = door.dispatch(body("SendMessage", json!({"message": {"messageId": "m1", "role": "ROLE_USER", "parts": [{"text": "hello"}]}})), principal(false), None, None, None, None, None).await;
    assert!(matches!(response.next().await, Err(DoorError::Auth(_))));
    let listed = store
        .storage
        .list_threads(livekit_protocol::agent::agent_thread::ListRequest {
            scope: "customer:42".into(),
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

/// The next stream event, or `None` once the response ended; a stalled stream fails the test.
async fn next_event(response: &super::Response) -> Option<StreamResponse> {
    let frame = tokio::time::timeout(Duration::from_secs(5), response.next())
        .await
        .expect("the response stalled")
        .unwrap()?;
    let envelope: JsonRpcResponse = serde_json::from_str(&frame.json).unwrap();
    Some(serde_json::from_value(envelope.result.unwrap()).unwrap())
}

fn stream(text: &str, context: Option<&str>) -> Vec<u8> {
    body(
        "SendStreamingMessage",
        json!({"message": {"messageId": text, "contextId": context, "role": "ROLE_USER", "parts": [{"text": text}]}}),
    )
}

/// `first` dispatched and working: its response and its task.
async fn running_first(door: &Door) -> (super::Response, a2a::Task) {
    let first =
        door.dispatch(stream("first", None), principal(true), None, None, None, None, None).await;
    let Some(StreamResponse::Task(task)) = next_event(&first).await else { panic!("task first") };
    assert!(matches!(next_event(&first).await, Some(StreamResponse::StatusUpdate(_))));
    (first, task)
}

/// Two streaming requests on one live thread: `first` holds the lane and its owner runs the
/// second's task too.
async fn two_live_tasks(door: &Door) -> (super::Response, a2a::Task, super::Response) {
    let (first, task) = running_first(door).await;
    let second = door
        .dispatch(
            stream("second", Some(&task.context_id)),
            principal(true),
            None,
            None,
            None,
            None,
            None,
        )
        .await;
    (first, task, second)
}

fn task_of(event: &StreamResponse) -> &str {
    match event {
        StreamResponse::Task(task) => &task.id,
        StreamResponse::StatusUpdate(update) => &update.task_id,
        StreamResponse::ArtifactUpdate(update) => &update.task_id,
        StreamResponse::Message(_) => panic!("a task stream carries no message"),
    }
}

/// `first` holds the lane; a message naming its task while it works is sent: both responses.
async fn change_first(door: &Door, method: &str) -> (a2a::Task, super::Response, super::Response) {
    let (first, task) = running_first(door).await;
    let change = json!({"message": {"messageId": "change", "contextId": task.context_id, "taskId": task.id, "role": "ROLE_USER", "parts": [{"text": "change"}]}});
    let change =
        door.dispatch(body(method, change), principal(true), None, None, None, None, None).await;
    (task, first, change)
}

/// Whether `event` is `text` as its task's working status, as progress the caller reads.
fn relayed(event: &StreamResponse, text: &str) -> bool {
    let StreamResponse::StatusUpdate(update) = event else { return false };
    let Some(message) = update.status.message.as_ref() else { return false };
    let progress = message.metadata.as_ref().and_then(|m| m.get(PROGRESS_KEY));
    update.status.state == a2a::TaskState::Working
        && message.parts == [a2a::Part::text(text)]
        && progress == Some(&json!(true))
}

/// The change's handler returns and the owner relays its answer, then the first returns; the
/// change's response, to its end.
async fn joined_events(host: &Gated, change: &super::Response) -> Vec<StreamResponse> {
    tokio::time::timeout(Duration::from_secs(5), host.started("change"))
        .await
        .expect("the owner runs the change");
    host.open("change");
    let mut events = Vec::new();
    while !events.last().is_some_and(|event| relayed(event, "change done")) {
        events.push(next_event(change).await.expect("the owner settles the change"));
    }
    host.open("first");
    while let Some(event) = next_event(change).await {
        events.push(event);
    }
    events
}

async fn a_change_to_a_running_live_task_streams_that_task(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let host = Arc::new(Gated::default());
    let door = live_door(&store, host.clone());
    let (task, _first, change) = change_first(&door, "SendStreamingMessage").await;

    let events = joined_events(&host, &change).await;

    assert!(events.iter().all(|event| task_of(event) == task.id));
    let Some(StreamResponse::StatusUpdate(last)) = events.last() else { panic!("status last") };
    assert_eq!(last.status.state, a2a::TaskState::Completed);
    door.aclose().await;
    store.close().await;
}

async fn a_joined_turns_text_is_not_streamed_as_its_tasks_answer(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let host = Arc::new(Gated::default());
    let door = live_door(&store, host.clone());
    let (_, _first, change) = change_first(&door, "SendStreamingMessage").await;

    let events = joined_events(&host, &change).await;

    let streamed: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            StreamResponse::ArtifactUpdate(update) => Some(update.artifact.parts.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(!streamed.contains(&a2a::Part::text("change done")), "{streamed:?}");
    door.aclose().await;
    store.close().await;
}

/// The change's answer reaches the task's followers once, as a working status to speak.
async fn a_joined_turns_text_reaches_its_task_as_progress(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let host = Arc::new(Gated::default());
    let door = live_door(&store, host.clone());
    let (_, _first, change) = change_first(&door, "SendStreamingMessage").await;

    let events = joined_events(&host, &change).await;

    assert_eq!(events.iter().filter(|e| relayed(e, "change done")).count(), 1, "{events:?}");
    door.aclose().await;
    store.close().await;
}

/// The first returns while the change still runs: its answer is relayed, and the change, settling
/// last, ends the task with its own.
async fn a_joined_change_outlives_the_tasks_first_result(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let host = Arc::new(Gated::default());
    let door = live_door(&store, host.clone());
    let (_, _first, change) = change_first(&door, "SendStreamingMessage").await;
    tokio::time::timeout(Duration::from_secs(5), host.started("change"))
        .await
        .expect("the owner runs the change");

    host.open("first");
    let mut events = Vec::new();
    while !events.last().is_some_and(|event| relayed(event, "first done")) {
        events.push(next_event(&change).await.expect("the first's answer is relayed"));
    }
    host.open("change");
    while let Some(event) = next_event(&change).await {
        events.push(event);
    }

    let [.., StreamResponse::ArtifactUpdate(answer), StreamResponse::StatusUpdate(last)] =
        events.as_slice()
    else {
        panic!("an answer and a final status last: {events:?}")
    };
    assert_eq!(answer.artifact.parts, [a2a::Part::text("change done")]);
    assert_eq!(last.status.state, a2a::TaskState::Completed);
    door.aclose().await;
    store.close().await;
}

/// A change sent by `method` and admitted while its task runs, whose task ends before the owner
/// picks it up: its answer is the refusal, its receipt is rejected and no handler runs it.
async fn a_change_racing_the_tasks_end(backend: Backend, method: &str) {
    let store = backend.store(Default::default()).await;
    let host = Arc::new(Gated::default());
    let door = live_door(&store, host.clone());
    let (task, first, change) = change_first(&door, method).await;
    let thread = store.storage.open(&task.context_id).await.unwrap();
    let partition = thread.partition("desk");
    let receipt = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Some(row) = partition.task_for_message("change").await.unwrap() {
                return row.task_id;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the change is received");

    host.open("first");
    while next_event(&first).await.is_some() {}
    let frame = tokio::time::timeout(Duration::from_secs(5), change.next())
        .await
        .expect("the change is answered")
        .unwrap()
        .expect("a first frame");

    let envelope: JsonRpcResponse = serde_json::from_str(&frame.json).unwrap();
    assert_eq!(envelope.error.map(|e| e.code), Some(a2a::error_code::UNSUPPORTED_OPERATION));
    let row = thread.task(&receipt).await.unwrap().unwrap();
    assert_eq!(row.status, lk_agents_storage::TaskState::Rejected);
    assert!(!host.started.get().contains("change"));
    thread.close().await;
    door.aclose().await;
    store.close().await;
}

async fn a_change_racing_the_tasks_end_is_refused(backend: Backend) {
    a_change_racing_the_tasks_end(backend, "SendStreamingMessage").await;
}

/// Without a stream the JSON-RPC answer is the refusal, not the rejected receipt.
async fn a_sent_change_racing_the_tasks_end_is_refused(backend: Backend) {
    a_change_racing_the_tasks_end(backend, "SendMessage").await;
}

/// On a `queue` door a message naming a task a turn is running is refused at once.
async fn a_change_to_a_running_queued_task_is_refused(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let host = Arc::new(Gated::default());
    let door = door(&store, host.clone());
    let (task, _first, change) = change_first(&door, "SendStreamingMessage").await;

    let frame = tokio::time::timeout(Duration::from_secs(5), change.next())
        .await
        .expect("the change is answered")
        .unwrap()
        .expect("a first frame");

    let envelope: JsonRpcResponse = serde_json::from_str(&frame.json).unwrap();
    assert_eq!(envelope.error.map(|e| e.code), Some(a2a::error_code::UNSUPPORTED_OPERATION));
    let thread = store.storage.open(&task.context_id).await.unwrap();
    assert!(thread.partition("desk").task_for_message("change").await.unwrap().is_none());
    thread.close().await;
    host.open("first");
    door.aclose().await;
    store.close().await;
}

/// The task of `message_id`'s receipt, once stored.
async fn receipt(store: &Store, context: &str, message_id: &str) -> String {
    let thread = store.storage.open(context).await.unwrap();
    let partition = thread.partition("desk");
    let receipt = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Some(row) = partition.task_for_message(message_id).await.unwrap() {
                return row.task_id;
            }
            // no storage signal tells a stored receipt
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the message is received");
    thread.close().await;
    receipt
}

/// On a `queue` door "first" asks which day and "Friday" answers it, held; `method` sends
/// "Saturday" to the waiting task, which runs again once "Friday" returns: the task, Saturday's
/// response, and the responses to close.
async fn rescheduled(
    store: &Store,
    door: &Door,
    host: &Rescheduling,
    method: &str,
) -> (a2a::Task, super::Response, [super::Response; 2]) {
    let first =
        door.dispatch(stream("first", None), principal(true), None, None, None, None, None).await;
    let Some(StreamResponse::Task(task)) = next_event(&first).await else { panic!("task first") };
    while next_event(&first).await.is_some() {}
    let answer = |method: &str, text: &str| {
        let message = json!({"message": {"messageId": text, "contextId": task.context_id, "taskId": task.id, "role": "ROLE_USER", "parts": [{"text": text}]}});
        door.dispatch(body(method, message), principal(true), None, None, None, None, None)
    };
    let friday = answer("SendStreamingMessage", "Friday").await;
    tokio::time::timeout(Duration::from_secs(5), host.0.started("Friday"))
        .await
        .expect("the desk takes the first answer");
    let saturday = answer(method, "Saturday").await;
    receipt(store, &task.context_id, "Saturday").await;
    host.0.open("Friday");
    (task, saturday, [first, friday])
}

/// On `queue`, an answer admitted while its task waited but picked up once the task runs again
/// keeps following that task, told why it was not taken, never ending on its own receipt.
async fn a_queued_answer_finding_its_task_working_keeps_it_observed(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let host = Arc::new(Rescheduling::default());
    let door = door(&store, host.clone());
    let (task, saturday, _others) = rescheduled(&store, &door, &host, "SendStreamingMessage").await;

    let announced = next_event(&saturday).await.expect("the answer is announced");
    let told = next_event(&saturday).await.expect("the answer is told why");

    assert_eq!((task_of(&announced), task_of(&told)), (task.id.as_str(), task.id.as_str()));
    assert!(relayed(&told, "the task is running; send to it when it asks or ends"), "{told:?}");
    saturday.aclose().await;
    door.aclose().await;
    store.close().await;
}

/// Without a stream, that answer is the task it names as it stands, not its rejected receipt.
async fn a_sent_queued_answer_finding_its_task_working_answers_with_that_task(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let host = Arc::new(Rescheduling::default());
    let door = door(&store, host.clone());
    let (task, saturday, _others) = rescheduled(&store, &door, &host, "SendMessage").await;

    let frame = tokio::time::timeout(Duration::from_secs(5), saturday.next())
        .await
        .expect("the answer is answered")
        .unwrap()
        .expect("one frame");

    let envelope: JsonRpcResponse = serde_json::from_str(&frame.json).unwrap();
    let result = envelope.result.expect("a task, not an error");
    assert_eq!(result["task"]["id"], json!(task.id));
    assert_eq!(result["task"]["status"]["state"], json!("TASK_STATE_WORKING"));
    door.aclose().await;
    store.close().await;
}

async fn a_second_live_task_streams_its_progress_to_its_own_request(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let host = Arc::new(Gated::default());
    let door = live_door(&store, host.clone());
    let (_first, _, second) = two_live_tasks(&door).await;

    let Some(StreamResponse::Task(task)) = next_event(&second).await else { panic!("task first") };
    let Some(StreamResponse::StatusUpdate(progress)) = next_event(&second).await else {
        panic!("its progress")
    };

    assert_eq!(progress.task_id, task.id);
    assert_eq!(progress.status.message.unwrap().parts, vec![a2a::Part::text("second working")]);
    host.open("first");
    host.open("second");
    door.aclose().await;
    store.close().await;
}

async fn a_live_owners_response_ends_at_its_tasks_outcome_while_the_lane_runs_on(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let host = Arc::new(Gated::default());
    let door = live_door(&store, host.clone());
    let (first, task, _second) = two_live_tasks(&door).await;
    tokio::time::timeout(Duration::from_secs(5), host.started("second"))
        .await
        .expect("the owner runs the second task");

    host.open("first");
    let mut events = Vec::new();
    while let Some(event) = next_event(&first).await {
        events.push(event);
    }

    assert!(events.iter().all(|event| task_of(event) == task.id));
    let Some(StreamResponse::StatusUpdate(last)) = events.last() else { panic!("status last") };
    assert_eq!(last.status.state, a2a::TaskState::Completed);
    host.open("second");
    door.aclose().await;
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

// Catches: a payload over the budget buffered whole or reaching the turn.
async fn a_body_over_the_budget_is_refused_before_any_turn(backend: Backend) {
    let store = backend.store(Default::default()).await;
    let door = door(&store, Arc::new(Host));
    let chunk = vec![b' '; MAX_PAYLOAD_BYTES / 4];
    let body = vec![chunk.clone(), chunk.clone(), chunk.clone(), chunk, vec![b' ']];
    let answer = exchange(&door, node_authorized(), "POST", "/desk/v1", &[], body).await;
    assert_eq!(answer.status, 200);
    assert_eq!(answer.json()["error"]["code"], -32602);
    let listed = store
        .storage
        .list_threads(livekit_protocol::agent::agent_thread::ListRequest {
            scope: "customer:42".into(),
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
    let grant = credentials()
        .thread_grant_token(
            AuthGrant {
                scope: "customer:42".into(),
                create: true,
                write: true,
                read: true,
                ..Default::default()
            },
            "caller".into(),
            60,
        )
        .unwrap();
    let authorization = format!("Bearer {grant}");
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

lk_agents_storage::contract!(
    create_requires_write_before_allocating_a_thread,
    live_streams_have_no_replay_cursor_and_subscriptions_are_unsupported,
    streaming_acceptance_precedes_the_partition_wait,
    a_continuation_keeps_one_wire_identity,
    a_slow_observer_detaches_without_canceling_the_task,
    a_second_live_task_streams_its_progress_to_its_own_request,
    a_live_owners_response_ends_at_its_tasks_outcome_while_the_lane_runs_on,
    a_change_to_a_running_live_task_streams_that_task,
    a_joined_turns_text_is_not_streamed_as_its_tasks_answer,
    a_joined_turns_text_reaches_its_task_as_progress,
    a_joined_change_outlives_the_tasks_first_result,
    a_change_racing_the_tasks_end_is_refused,
    a_sent_change_racing_the_tasks_end_is_refused,
    a_change_to_a_running_queued_task_is_refused,
    a_queued_answer_finding_its_task_working_keeps_it_observed,
    a_sent_queued_answer_finding_its_task_working_answers_with_that_task,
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
