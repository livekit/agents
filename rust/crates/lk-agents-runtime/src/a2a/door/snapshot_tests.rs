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

/// A task that ended without its stream saying so begins with its stored status, not the
/// stream's: a canceled task waiting on a question is canceled, at the cursor of its last event,
/// and nothing follows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_task_canceled_while_its_stream_is_open_begins_canceled() {
    let (store, door, clock) = frozen(Arc::new(AskingHost)).await;
    let sent = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    assert_eq!(state(&sent.last().unwrap().1), Some("TASK_STATE_INPUT_REQUIRED"));
    let task = &sent[0].1["task"];
    let reference = json!({"id": task["id"], "contextId": task["contextId"]});
    frames(&door, "CancelTask", reference.clone()).await;
    let replay = frames_settled(&door, &clock, "SubscribeToTask", reference).await;
    assert_eq!(replay.len(), 1, "{replay:?}");
    let (cursor, first) = &replay[0];
    assert_eq!(cursor, &sent.last().unwrap().0);
    assert_eq!(first["task"]["status"]["state"], "TASK_STATE_CANCELED");
    door.aclose().await;
    store.close().await;
}

static STREAMING_GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(0);

host!(StreamingHost, |_ctx, turn| {
    let mut n = 0;
    while STREAMING_GATE.try_acquire().map(|permit| permit.forget()).is_err() {
        turn.progress(format!("step {n}")).await;
        n += 1;
    }
    HandlerOutput { output: Some(json!("done")), ..Default::default() }
});

/// A subscription to a task that streams without pause begins with the task as one read found
/// it, then every later event once: what it follows on with is what came after that read.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subscription_to_a_streaming_task_follows_on_from_the_task_it_begins_with() {
    let (store, door, clock) = frozen(Arc::new(StreamingHost)).await;
    let response = door.dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "go", "role": "ROLE_USER", "parts": [{"text": "go"}]}})), principal(true), None, None, None, None, None).await;
    let task = frame_of(&response.next().await.unwrap().unwrap()).1["task"].clone();
    // Its caller reads on, so the turn keeps writing.
    let sent = async {
        let mut sent = Vec::new();
        while let Some(frame) = response.next().await.unwrap() {
            sent.push(frame_of(&frame));
        }
        sent
    };
    let subscribed = async {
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
        // The stream grows as it is read: the clock moves along, so the read-on ends at an empty
        // read or at `SNAPSHOT_WAIT`, whichever comes first, without real time passing.
        let first = subscription.next();
        tokio::pin!(first);
        let first = loop {
            tokio::select! {
                biased;
                first = &mut first => break first.unwrap().unwrap(),
                () = tokio::task::yield_now() => clock.advance(Duration::from_millis(100)),
            }
        };
        let (cursor, first) = frame_of(&first);
        assert!(first.get("task").is_some(), "{first}");
        STREAMING_GATE.add_permits(1);
        let mut followed = Vec::new();
        while let Some(frame) = subscription.next().await.unwrap() {
            if !frame.json.is_empty() {
                followed.push(frame_of(&frame));
            }
        }
        (cursor.unwrap(), followed)
    };
    let (sent, (cursor, followed)) = tokio::join!(sent, subscribed);
    // Cursors are fixed-width: what came after the task it began with sorts after its cursor.
    let after: Vec<_> = sent
        .into_iter()
        .filter(|(c, _)| c.as_deref().is_some_and(|c| c > cursor.as_str()))
        .collect();
    assert_eq!(followed, after);
    assert_eq!(state(&followed.last().unwrap().1), Some("TASK_STATE_COMPLETED"));
    door.aclose().await;
    store.close().await;
}

/// A finished task whose stream was closed with nothing in it, as when its first write failed,
/// still begins with a task: the one stored, without a cursor, as the only event.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_finished_task_whose_stream_is_empty_begins_with_its_stored_task() {
    use lk_agents_abi::storage::Storage as _;
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(BurstHost));
    // Its turn runs on a worker that keeps no streams.
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    let local = Some(lk_agents_abi::storage::LocalStorageOptions {
        directory: Some(store.dir.as_ref().unwrap().display().to_string()),
        project_id: "default".into(),
    });
    let plain = Arc::new(
        lk_agents_storage::storage::Namespace::new(&env, local, None, None, None, None, None, None)
            .unwrap(),
    );
    let other = Door::new(&env, plain.clone(), config(), Arc::new(BurstHost), None).unwrap();
    let sent = frames(
        &other,
        "SendStreamingMessage",
        json!({"message": {"messageId": "go", "role": "ROLE_USER", "parts": [{"text": "go"}]}}),
    )
    .await;
    assert_eq!(state(&sent.last().unwrap().1), Some("TASK_STATE_COMPLETED"));
    let task = &sent[0].1["task"];
    let (id, context) = (task["id"].as_str().unwrap(), task["contextId"].as_str().unwrap());
    let streams = store.namespace.task_streams().await.unwrap().unwrap();
    streams.writer(id, context, "test".into()).append(&[], true).await.unwrap();

    let replay = frames(&door, "SubscribeToTask", json!({"id": id, "contextId": context})).await;
    assert_eq!(replay.len(), 1, "{replay:?}");
    assert_eq!(replay[0].0, None);
    assert_eq!(replay[0].1["task"]["status"]["state"], "TASK_STATE_COMPLETED");
    other.aclose().await;
    plain.aclose().await;
    door.aclose().await;
    store.close().await;
}

static LONG_GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(0);

host!(LongHost, |_ctx, turn| {
    for n in 0..1100 {
        turn.progress(format!("step {n}")).await;
    }
    LONG_GATE.acquire().await.unwrap().forget();
    HandlerOutput { output: Some(json!("done")), ..Default::default() }
});

/// A running task whose stream is longer than one read begins with all of it: the task as it
/// stands is the stream to its end, not to the end of the first read.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_long_running_task_begins_with_all_of_its_stream() {
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(LongHost));
    let response = door.dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "go", "role": "ROLE_USER", "parts": [{"text": "go"}]}})), principal(true), None, None, None, None, None).await;
    let mut sent = Vec::new();
    while !sent
        .last()
        .is_some_and(|(_, event): &(Option<String>, Value)| event.to_string().contains("step 1099"))
    {
        sent.push(frame_of(&response.next().await.unwrap().unwrap()));
    }
    assert!(sent.len() > 1100);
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
    assert_eq!(first["task"], folded(&sent));

    LONG_GATE.add_permits(1);
    while response.next().await.unwrap().is_some() {}
    while subscription.next().await.unwrap().is_some() {}
    door.aclose().await;
    store.close().await;
}

/// A task finished past a gap in its stream begins with its stored status and output: the
/// stream, closed at the gap, has neither.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_task_finished_past_a_gap_begins_with_its_stored_output() {
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(AskingHost));
    let sent = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    let task = sent[0].1["task"].clone();
    let (id, context) = (task["id"].as_str().unwrap(), task["contextId"].as_str().unwrap());
    // As a publisher whose append failed closes it.
    let streams = store.namespace.task_streams().await.unwrap().unwrap();
    streams.writer(id, context, shortuuid("prd_")).append(&[], true).await.unwrap();
    frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "answer", "contextId": context, "taskId": id, "role": "ROLE_USER", "parts": [{"text": "Ada"}]}})).await;
    let [(_, got)] = &frames(&door, "GetTask", json!({"id": id, "contextId": context})).await[..]
    else {
        panic!("one task");
    };
    assert!(!got["artifacts"].as_array().unwrap().is_empty(), "{got}");

    let replay = frames(&door, "SubscribeToTask", json!({"id": id, "contextId": context})).await;
    assert_eq!(replay.len(), 1, "{replay:?}");
    let (cursor, first) = &replay[0];
    assert_eq!(cursor, &sent.last().unwrap().0);
    assert_eq!(first["task"]["status"]["state"], "TASK_STATE_COMPLETED");
    assert_eq!(first["task"]["artifacts"], got["artifacts"]);
    door.aclose().await;
    store.close().await;
}

static TOKEN_GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(0);

host!(TokenHost, |_ctx, turn| {
    turn.token("Hel".into()).await;
    TOKEN_GATE.acquire().await.unwrap().forget();
    turn.token("lo".into()).await;
    HandlerOutput { output: Some(json!("Hello")), ..Default::default() }
});

/// A turn that streams its answer without progress is working, as its row says, not submitted,
/// as the last status its stream holds says.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_task_streaming_its_answer_without_progress_begins_working() {
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(TokenHost));
    let response = door.dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "go", "role": "ROLE_USER", "parts": [{"text": "go"}]}})), principal(true), None, None, None, None, None).await;
    let mut sent = Vec::new();
    while !sent
        .last()
        .is_some_and(|(_, event): &(Option<String>, Value)| event.get("artifactUpdate").is_some())
    {
        sent.push(frame_of(&response.next().await.unwrap().unwrap()));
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
    let (_, first) = frame_of(&subscription.next().await.unwrap().unwrap());
    assert_eq!(first["task"]["status"]["state"], "TASK_STATE_WORKING", "{first}");
    assert_eq!(first["task"]["artifacts"], folded(&sent)["artifacts"]);

    TOKEN_GATE.add_permits(1);
    while response.next().await.unwrap().is_some() {}
    while subscription.next().await.unwrap().is_some() {}
    door.aclose().await;
    store.close().await;
}

/// A stream closed at a gap before its question was kept begins with the stored question, and
/// that is the subscription: no second task follows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stream_closed_before_its_question_begins_with_the_stored_question() {
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(AskingHost));
    let sent = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    assert_eq!(state(&sent.last().unwrap().1), Some("TASK_STATE_INPUT_REQUIRED"));
    let task = sent[0].1["task"].clone();
    let (id, context) = (task["id"].as_str().unwrap(), task["contextId"].as_str().unwrap());
    // The stream's last record is not the question, and it is closed there, as at a gap.
    let working = json!({"statusUpdate": {"taskId": id, "contextId": context, "status": {"state": "TASK_STATE_WORKING"}}});
    let streams = store.namespace.task_streams().await.unwrap().unwrap();
    let cursors =
        streams.writer(id, context, shortuuid("prd_")).append(&[working], true).await.unwrap();

    let replay = frames(&door, "SubscribeToTask", json!({"id": id, "contextId": context})).await;
    assert_eq!(replay.len(), 1, "{replay:?}");
    let (cursor, first) = &replay[0];
    assert_eq!(cursor.as_deref(), cursors.last().map(String::as_str));
    assert_eq!(first["task"]["status"]["state"], "TASK_STATE_INPUT_REQUIRED");
    door.aclose().await;
    store.close().await;
}
