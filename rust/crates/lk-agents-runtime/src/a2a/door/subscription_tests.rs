//! A subscription while its task runs: it follows an answer's turn, and a client that left a
//! quiet one is noticed by its keep-alive's write failing.

use super::*;

// A gate each: one test's turn must not be let go by the other's.
static IDLE_GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(0);
static END_GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(0);

host!(IdleHost, |_ctx, turn| {
    turn.progress("started".into()).await;
    IDLE_GATE.acquire().await.unwrap().forget();
    HandlerOutput { output: Some(json!("done")), ..Default::default() }
});

host!(EndHost, |_ctx, turn| {
    turn.progress("started".into()).await;
    END_GATE.acquire().await.unwrap().forget();
    HandlerOutput { output: Some(json!("done")), ..Default::default() }
});

host!(WorkingHost, |ctx, turn| {
    turn.progress("checking".into()).await;
    match ctx.batch.last().unwrap().message_id.as_deref() {
        Some("start") => HandlerOutput {
            status: Some(lk_agents_abi::storage::TaskState::Working),
            ..Default::default()
        },
        Some("ask") => {
            HandlerOutput { input_required: Some("Which seat?".into()), ..Default::default() }
        }
        _ => HandlerOutput { output: Some(json!("Booked")), ..Default::default() },
    }
});

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_working_tasks_follow_up_resumes_its_stream() {
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(WorkingHost));
    let send = "SendStreamingMessage";
    for id in ["ask", "complete"] {
        let start = json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "Book"}]}});
        let first = frames(&door, send, start).await;
        let task = &first[0].1["task"];
        let (cursor, status) = first.last().unwrap();
        assert_eq!(state(status), Some("TASK_STATE_WORKING"));
        let follow = json!({"message": {"messageId": id, "taskId": task["id"],
            "contextId": task["contextId"], "role": "ROLE_USER", "parts": [{"text": "Friday"}]}});
        let sent = frames(&door, send, follow.clone()).await;
        assert!(sent.iter().all(|(cursor, _)| cursor.is_some()), "{sent:?}");
        let resent = frames(&door, send, follow).await;
        assert!(resent.iter().all(|(cursor, _)| cursor.is_none()));
        let resume = json!({"id": task["id"], "contextId": task["contextId"], "offset": cursor});
        let replay = frames(&door, "SubscribeToTask", resume).await;
        assert_eq!(replay, sent);
        if id == "ask" {
            let status = &replay.last().unwrap().1["statusUpdate"]["status"];
            assert_eq!(status["message"]["parts"][0]["text"], "Which seat?");
        } else {
            let answer = &replay[replay.len() - 2].1["artifactUpdate"]["artifact"];
            assert_eq!(answer["parts"][0]["text"], "Booked");
            assert_eq!(state(&replay.last().unwrap().1), Some("TASK_STATE_COMPLETED"));
        }
    }
    door.aclose().await;
    store.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_replay_ending_at_working_sends_the_stored_question() {
    replay_missing_question(Arc::new(WorkingHost)).await;
}

/// An exchange whose client leaves: every write after `gone` fails.
struct Leaving {
    head: RequestHead,
    body: parking_lot::Mutex<std::collections::VecDeque<ExchangeEvent>>,
    writes: std::sync::atomic::AtomicUsize,
    gone: std::sync::atomic::AtomicBool,
}

impl HttpExchange for Leaving {
    fn head(&self) -> RequestHead {
        self.head.clone()
    }
    async fn receive(&self) -> Result<ExchangeEvent, ExchangeError> {
        Ok(self.body.lock().pop_front().unwrap_or(ExchangeEvent::Disconnected))
    }
    async fn send(&self, _message: ExchangeMessage) -> Result<(), ExchangeError> {
        if self.gone.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(ExchangeError::Closed("the client left".into()));
        }
        self.writes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

/// A subscription to a task with nothing new writes a keep-alive, so a client that left is
/// noticed and its subscription ends, instead of long-polling for as long as the task is quiet.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_quiet_subscription_ends_once_its_client_left() {
    quiet_subscription_left(false).await;
}

/// The same for one resuming at the end of the stream: it has no event to start its response
/// with, so the keep-alive starts it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subscription_resuming_at_a_quiet_end_notices_its_client_left() {
    quiet_subscription_left(true).await;
}

/// A subscription to a running task with nothing new, from its start or from its last cursor,
/// whose client leaves after the replayed events, if any.
async fn quiet_subscription_left(at_end: bool) {
    let (host, gate): (Arc<dyn TurnHost>, _) =
        if at_end { (Arc::new(EndHost), &END_GATE) } else { (Arc::new(IdleHost), &IDLE_GATE) };
    let store = Backend::streaming_store().await;
    let clock = Arc::new(lk_agents_abi::VirtualClock::new());
    let mut env = lk_agents_net::env::ProcessEnv::current_runtime();
    env.clock = clock.clone();
    let door = Door::new(&env, store.namespace.clone(), config(), host, None).unwrap();
    let sent = door.dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "go", "role": "ROLE_USER", "parts": [{"text": "go"}]}})), principal(true), None, None, None, None, None).await;
    let task = frame_of(&sent.next().await.unwrap().unwrap()).1["task"].clone();
    // Started: the task's stream holds its events, and nothing follows until the gate opens.
    let cursor = loop {
        let (cursor, result) = frame_of(&sent.next().await.unwrap().unwrap());
        if result.to_string().contains("started") {
            break cursor;
        }
    };

    let authorization = thread_authorization("customer:42");
    let offset = if at_end { cursor.unwrap() } else { "-1".into() };
    let params = json!({"id": task["id"], "contextId": task["contextId"], "offset": offset});
    let subscribe = body("SubscribeToTask", params);
    let leaving = Leaving {
        head: RequestHead {
            method: "POST".into(),
            path: "/desk/v1".into(),
            raw_path: b"/desk/v1".to_vec(),
            headers: vec![
                (b"host".to_vec(), b"agents.test".to_vec()),
                (b"authorization".to_vec(), authorization.into_bytes()),
            ],
            ..Default::default()
        },
        body: parking_lot::Mutex::new(
            [ExchangeEvent::Body { data: subscribe, more: false }].into(),
        ),
        writes: Default::default(),
        gone: std::sync::atomic::AtomicBool::new(at_end),
    };
    let cx = lk_agents_telemetry::Tracer::disabled(clock.clone()).root();
    let served = serve(&door, &leaving, serving(), cx);
    let client = async {
        // From the start: the head and the replayed events, then the client leaves.
        while !at_end && leaving.writes.load(std::sync::atomic::Ordering::SeqCst) < 3 {
            tokio::task::yield_now().await;
        }
        leaving.gone.store(true, std::sync::atomic::Ordering::SeqCst);
        // Resuming at the end, the response begins at once: no time passes. Otherwise it
        // writes again only once `KEEP_ALIVE` passes with nothing to send.
        loop {
            if !at_end {
                clock.advance(Duration::from_secs(1));
            }
            tokio::task::yield_now().await;
        }
    };
    let ended = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::select! {
            ended = served => ended,
            () = client => unreachable!(),
        }
    })
    .await
    .expect("the subscription ends once its client left");
    let failed = ended.expect_err("a write after the client left fails").to_string();
    assert!(failed.contains("the client left"), "{failed}");
    gate.add_permits(1);
    while sent.next().await.unwrap().is_some() {}
    door.aclose().await;
    store.close().await;
}

static REPLY_GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(0);

host!(GatedReplyHost, |ctx, turn| {
    let start = ctx.batch.last().and_then(|message| message.parts.first()).is_some_and(|part| {
        matches!(part, lk_agents_abi::a2a::client::MessagePart::TextPart { text, .. } if text == "start")
    });
    turn.progress("answering".into()).await;
    if start {
        HandlerOutput { input_required: Some("Your name?".into()), ..Default::default() }
    } else {
        REPLY_GATE.acquire().await.unwrap().forget();
        HandlerOutput { output: Some(json!("Hello")), ..Default::default() }
    }
});

/// A subscription while an answer's turn runs follows that turn: the task's row still says it
/// waits on the question, but the stream goes on past it, so the subscription does not end at
/// the answered question.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subscription_during_an_answers_turn_follows_it() {
    let (store, door, _clock) = frozen(Arc::new(GatedReplyHost)).await;
    let asked = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    let task = asked[0].1["task"].clone();
    let answer = door.dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "answer", "contextId": task["contextId"], "taskId": task["id"], "role": "ROLE_USER", "parts": [{"text": "Ada"}]}})), principal(true), None, None, None, None, None).await;
    // The answer's turn runs, and waits: its progress is kept.
    while !frame_of(&answer.next().await.unwrap().unwrap()).1.to_string().contains("answering") {}

    let subscription = door
        .dispatch(
            body(
                "SubscribeToTask",
                json!({"id": task["id"], "contextId": task["contextId"], "offset": "-1"}),
            ),
            principal(true),
            None,
            None,
            None,
            None,
            None,
        )
        .await;
    let mut followed = Vec::new();
    // Past the question, to the answer's progress: then the turn may end.
    loop {
        let frame = subscription.next().await.unwrap().unwrap();
        if frame.json.is_empty() {
            continue;
        }
        let (cursor, result) = frame_of(&frame);
        let progress = followed.len() > asked.len() && result.to_string().contains("answering");
        followed.push((cursor, result));
        if progress {
            break;
        }
    }
    REPLY_GATE.add_permits(1);
    while let Some(frame) = subscription.next().await.unwrap() {
        if !frame.json.is_empty() {
            followed.push(frame_of(&frame));
        }
    }
    let last = &followed.last().unwrap().1;
    assert_eq!(state(last), Some("TASK_STATE_COMPLETED"), "{followed:?}");
    while answer.next().await.unwrap().is_some() {}
    door.aclose().await;
    store.close().await;
}

/// A subscription resuming at the end of a canceled task's open stream begins at once, before it
/// waits out `SETTLE` for the task's last events: a node's deadline for the head may be shorter.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subscription_settling_a_terminal_task_begins_at_once() {
    let (store, door, clock) = frozen(Arc::new(AskingHost)).await;
    let sent = frames(&door, "SendStreamingMessage", json!({"message": {"messageId": "start", "role": "ROLE_USER", "parts": [{"text": "start"}]}})).await;
    let task = sent[0].1["task"].clone();
    let reference = json!({"id": task["id"], "contextId": task["contextId"]});
    frames(&door, "CancelTask", reference.clone()).await;
    let mut resume = reference;
    resume["offset"] = json!(sent.last().unwrap().0.clone().unwrap());
    let subscription = door
        .dispatch(body("SubscribeToTask", resume), principal(true), None, None, None, None, None)
        .await;
    // The clock has not moved: nothing has been settled yet.
    let first = tokio::time::timeout(Duration::from_secs(5), subscription.next())
        .await
        .expect("the response begins before the task is settled")
        .unwrap()
        .unwrap();
    assert!(first.json.is_empty(), "a keep-alive: {}", first.json);
    let rest = async {
        let mut last = None;
        while let Some(frame) = subscription.next().await.unwrap() {
            last = Some(frame_of(&frame));
        }
        last
    };
    tokio::pin!(rest);
    let last = loop {
        tokio::select! {
            biased;
            last = &mut rest => break last.unwrap(),
            () = tokio::task::yield_now() => clock.advance(Duration::from_millis(100)),
        }
    };
    assert_eq!(last.0, None);
    assert_eq!(state(&last.1), Some("TASK_STATE_CANCELED"));
    door.aclose().await;
    store.close().await;
}

static OVERTAKEN_GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(0);

host!(OvertakenHost, |ctx, turn| {
    let friday = ctx.batch.last().and_then(|message| message.parts.first()).is_some_and(|part| {
        matches!(part, lk_agents_abi::a2a::client::MessagePart::TextPart { text, .. } if text == "Friday")
    });
    if friday {
        turn.token("Friday".into()).await;
        OVERTAKEN_GATE.acquire().await.unwrap().forget();
        HandlerOutput { input_required: Some("Which Friday?".into()), ..Default::default() }
    } else {
        turn.token("Saturday".into()).await;
        HandlerOutput { output: Some(json!("Saturday")), ..Default::default() }
    }
});

/// A subscription to a corrected task reads what its first request got: the overtaken turn's text,
/// then the outcome in its place, never the overtaken question.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subscription_to_a_corrected_task_reads_its_one_outcome() {
    let store = Backend::streaming_store().await;
    let door = door(&store, Arc::new(OvertakenHost));
    let first = door.dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "first", "role": "ROLE_USER", "parts": [{"text": "Friday"}]}})), principal(true), None, None, None, None, None).await;
    let mut sent = Vec::new();
    while sent.len() < 2 {
        sent.push(frame_of(&first.next().await.unwrap().unwrap()));
    }
    let task = sent[0].1["task"].clone();
    let correction = door.dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "correction", "contextId": task["contextId"], "taskId": task["id"], "role": "ROLE_USER", "parts": [{"text": "Saturday"}]}})), principal(true), None, None, None, None, None).await;
    // announced: the correction is saved before the turn it overtakes ends
    let announced = frame_of(&correction.next().await.unwrap().unwrap());
    assert_eq!(announced.1["task"]["id"], task["id"]);
    OVERTAKEN_GATE.add_permits(1);
    while let Some(frame) = correction.next().await.unwrap() {
        assert_eq!(frame_of(&frame).0, None);
    }
    while let Some(frame) = first.next().await.unwrap() {
        sent.push(frame_of(&frame));
    }
    let text = |event: &Value| event.pointer("/artifactUpdate/artifact/parts/0/text").cloned();
    assert_eq!(sent.len(), 4, "{sent:?}");
    assert_eq!(text(&sent[1].1), Some(json!("Friday")));
    assert_eq!(text(&sent[2].1), Some(json!("Saturday")));
    assert_eq!(state(&sent[3].1), Some("TASK_STATE_COMPLETED"));

    let mut from = json!({"id": task["id"], "contextId": task["contextId"]});
    let snapshot = frames(&door, "SubscribeToTask", from.clone()).await;
    assert_eq!(snapshot.len(), 1);
    let artifacts = snapshot[0].1["task"]["artifacts"].as_array().unwrap();
    assert_eq!(artifacts.len(), 1);
    assert_eq!(artifacts[0]["parts"][0]["text"], "Saturday");
    for (offset, rest) in [("-1", &sent[..]), (sent[1].0.as_deref().unwrap(), &sent[2..])] {
        from["offset"] = json!(offset);
        assert_eq!(frames(&door, "SubscribeToTask", from.clone()).await, rest);
    }
    door.aclose().await;
    store.close().await;
}
