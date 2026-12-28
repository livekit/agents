//! A subscription without a cursor begins with the task as it stands, as A2A asks: its stream up
//! to now, folded into one task, with the cursor of its last event; then what came after.

use super::*;

static SNAPSHOT_GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(0);

host!(SnapshotHost, |_ctx, turn| {
    turn.progress("started".into()).await;
    SNAPSHOT_GATE.acquire().await.unwrap().forget();
    turn.progress("resumed".into()).await;
    HandlerOutput { output: Some(json!("done")), ..Default::default() }
});

/// The events `sent` fold into one task.
fn folded(sent: &[(Option<String>, Value)]) -> Value {
    let mut task = None;
    for (_, event) in sent {
        lk_agents_core::a2a::wire::fold(&mut task, serde_json::from_value(event.clone()).unwrap());
    }
    serde_json::to_value(task.unwrap()).unwrap()
}

/// A finished task's subscription is the task as it ended, at the cursor of its last event: its
/// final status and the artifacts its events built, not its events again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subscription_to_a_finished_task_is_the_task_as_it_ended() {
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(BurstHost));
    let sent = frames(
        &door,
        "SendStreamingMessage",
        json!({"message": {"messageId": "go", "role": "ROLE_USER", "parts": [{"text": "go"}]}}),
    )
    .await;
    let task = &sent[0].1["task"];
    let replay =
        frames(&door, "SubscribeToTask", json!({"id": task["id"], "contextId": task["contextId"]}))
            .await;
    assert_eq!(replay.len(), 1, "{replay:?}");
    let (cursor, first) = &replay[0];
    assert_eq!(cursor, &sent.last().unwrap().0);
    assert_eq!(first["task"]["status"]["state"], "TASK_STATE_COMPLETED");
    assert_eq!(first["task"], folded(&sent));
    door.aclose().await;
    store.close().await;
}

/// A subscription while the task runs begins with the task as it stands, then follows it from
/// there: every later event once, with its cursor, to the end.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subscription_to_a_running_task_begins_with_it_and_follows_on() {
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(SnapshotHost));
    let response = door.dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "go", "role": "ROLE_USER", "parts": [{"text": "go"}]}})), principal(true), None, None, None, None, None).await;
    let mut sent = Vec::new();
    while !sent
        .last()
        .is_some_and(|(_, event): &(Option<String>, Value)| event.to_string().contains("started"))
    {
        let frame = response.next().await.unwrap().unwrap();
        sent.push(frame_of(&frame));
    }
    let task = sent[0].1["task"].clone();

    let subscription = door
        .dispatch(
            body("SubscribeToTask", json!({"id": task["id"], "contextId": task["contextId"]})),
            principal(true),
            None,
            None,
            None,
            None,
            None,
        )
        .await;
    let (cursor, first) = frame_of(&subscription.next().await.unwrap().unwrap());
    assert_eq!(cursor, sent.last().unwrap().0);
    assert_eq!(first["task"]["status"]["state"], "TASK_STATE_WORKING");
    assert_eq!(first["task"], folded(&sent));

    SNAPSHOT_GATE.add_permits(1);
    let mut rest = Vec::new();
    while let Some(frame) = response.next().await.unwrap() {
        rest.push(frame_of(&frame));
    }
    let mut followed = Vec::new();
    while let Some(frame) = subscription.next().await.unwrap() {
        if !frame.json.is_empty() {
            followed.push(frame_of(&frame));
        }
    }
    assert_eq!(followed, rest);
    assert_eq!(state(&followed.last().unwrap().1), Some("TASK_STATE_COMPLETED"));
    door.aclose().await;
    store.close().await;
}
