use super::*;
use lk_agents_abi::a2a::metadata::REASON_KEY;
use lk_agents_abi::storage::TaskState;
use lk_agents_abi::storage::thread::{LeaseAfterCommit, TaskPatch};
use lk_agents_storage::thread::LeaseTiming;
use lk_agents_storage::{CommitOptions, Holder, RunOptions};

/// A thread whose `AST_held` another holder wrote `working` and still holds, its lease renewed
/// until that run is dropped; leases here live 300 ms.
async fn held_task(backend: Backend) -> (Store, Door, lk_agents_storage::Run, String) {
    let lease = Duration::from_millis(300);
    let store = backend.store(LeaseTiming::new(lease, lease / 6).unwrap()).await;
    let door = door(&store, Arc::new(Host));
    let first =
        json!({"message": {"messageId": "m1", "role": "ROLE_USER", "parts": [{"text": "hello"}]}});
    let response = door
        .dispatch(body("SendMessage", first), principal(true), None, None, None, None, None)
        .await;
    let envelope: JsonRpcResponse =
        serde_json::from_str(&response.next().await.unwrap().unwrap().json).unwrap();
    let context = envelope.result.unwrap()["task"]["contextId"].as_str().unwrap().to_owned();
    let thread = store.storage.open(&context).await.unwrap();
    let opened = RunOptions::new("run_held", "AST_held");
    let mut run = thread.partition("desk").open(opened, &Holder::new("held")).await.unwrap();
    let asked = json!({"messageId": "m2", "contextId": context, "taskId": "AST_held", "role": "ROLE_USER", "parts": [{"text": "book it"}]});
    let history = Some(vec![serde_json::from_value(asked).unwrap()]);
    let patch = TaskPatch { message_id: Some("m2".into()), history, ..Default::default() };
    run.tasks().write("AST_held", TaskState::Working, patch).await.unwrap();
    let keep = CommitOptions { lease: LeaseAfterCommit::Keep, drained_id: None, answer_task: None };
    run.commit(keep).await.unwrap();
    // a commit stops renewal; the holder that runs on renews again
    run.lease().expect("a held run").keep_alive();
    (store, door, run, context)
}

async fn get_task(door: &Door, task_id: &str, context: &str) -> a2a::Task {
    let got = body("GetTask", json!({"id": task_id, "contextId": context}));
    let response = door.dispatch(got, principal(false), None, None, None, None, None).await;
    let envelope: JsonRpcResponse =
        serde_json::from_str(&response.next().await.unwrap().unwrap().json).unwrap();
    serde_json::from_value(envelope.result.expect("a task, not an error")).unwrap()
}

/// A task whose holder died reads failed `worker-lost` once that holder's lease lapsed.
async fn a_dead_holders_task_reads_failed_once_its_lease_lapsed(backend: Backend) {
    let (store, door, run, context) = held_task(backend).await;
    // the holder dies: its lease is neither renewed nor released
    run.lease().expect("a held run").stop();
    std::mem::forget(run);
    tokio::time::sleep(Duration::from_millis(500)).await;

    let read = get_task(&door, "AST_held", &context).await;

    assert_eq!(read.status.state, a2a::TaskState::Failed, "{read:?}");
    let reason =
        read.status.message.and_then(|m| m.metadata).and_then(|m| m.get(REASON_KEY).cloned());
    assert_eq!(reason, Some(json!("worker-lost")));
    door.aclose().await;
    store.close().await;
}

/// A task its holder still runs reads `working`, and the read leaves it so.
async fn a_live_holders_task_reads_working(backend: Backend) {
    let (store, door, run, context) = held_task(backend).await;
    tokio::time::sleep(Duration::from_millis(500)).await;

    let read = get_task(&door, "AST_held", &context).await;

    assert_eq!(read.status.state, a2a::TaskState::Working, "{read:?}");
    let thread = store.storage.open(&context).await.unwrap();
    let stored = thread.task("AST_held").await.unwrap().expect("the row");
    assert_eq!(stored.status, TaskState::Working);
    thread.close().await;
    drop(run);
    door.aclose().await;
    store.close().await;
}

lk_agents_storage::contract!(
    a_dead_holders_task_reads_failed_once_its_lease_lapsed,
    a_live_holders_task_reads_working
);
