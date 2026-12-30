use super::*;
use lk_agents_abi::storage::TaskState;
use lk_agents_abi::{ChatMessage, Role};
use lk_agents_net::outbox::outbox;

fn task() -> TaskRow {
    TaskRow {
        task_id: "task".into(),
        partition_key: "desk".into(),
        pos: 1,
        name: None,
        message_id: Some("input".into()),
        status: TaskState::Working,
        updated_at_ms: 1000,
        data: Default::default(),
        internal: None,
    }
}

fn exact() -> ChatMessage {
    ChatMessage::text(
        "source-owned-exact",
        Role::Assistant,
        "Reference ABC.",
        std::time::UNIX_EPOCH,
    )
}

#[tokio::test]
async fn exact_handoff_keeps_the_source_identity_and_working_state() {
    let (sender, mut receiver) = outbox(8);
    let publisher = Publisher::new(JsonRpcId::Number(1), "trip".into(), None, Some(sender), None);
    publisher.accepted(&task()).await;
    receiver.recv().await.unwrap().unwrap();
    publisher.exact("task", &exact()).await.unwrap();
    let frame = receiver.recv().await.unwrap().unwrap();
    let envelope: serde_json::Value = serde_json::from_str(&frame.json).unwrap();
    let a2a::StreamResponse::StatusUpdate(update) =
        serde_json::from_value(envelope["result"].clone()).unwrap()
    else {
        panic!("exact output must remain an SDK Working status update")
    };
    assert_eq!(update.status.state, a2a::TaskState::Working);
    let message = update.status.message.unwrap();
    assert_eq!(message.message_id, exact().id);
    assert_eq!(
        message.metadata.unwrap()[lk_agents_abi::a2a::metadata::VERBATIM_KEY],
        "Reference ABC."
    );
    assert_eq!(message.parts, vec![a2a::Part::text("Reference ABC.")]);
}

#[tokio::test]
async fn a_closed_or_slow_observer_cannot_produce_a_successful_exact_handoff() {
    for slow in [false, true] {
        let (sender, mut receiver) = outbox(2);
        let publisher =
            Publisher::new(JsonRpcId::Number(1), "trip".into(), None, Some(sender), None);
        publisher.accepted(&task()).await;
        if !slow {
            receiver.close();
        }
        let error = publisher.exact("task", &exact()).await.unwrap_err();
        assert_ne!(error.kind, lk_agents_abi::errors::HostErrorKind::Cancelled);
        assert!(
            publisher.shared.lock().observer.is_none(),
            "the failed observer remained attached"
        );
        drop(publisher);
        receiver.recv().await.unwrap().unwrap();
        if slow {
            let detached = receiver.recv().await.unwrap().unwrap();
            assert!(
                detached.is_error,
                "slow observation ended without its existing protocol error"
            );
        }
        assert!(receiver.recv().await.is_none(), "a refused exact frame was still handed off");
    }
}

/// With a stream, an exact output for a live observer is kept and succeeds; one for an observer
/// that closed fails and is not kept, so no replay says what its source will say again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_kept_exact_output_succeeds_and_a_refused_one_is_not_kept() {
    let store = lk_agents_storage::testing::Backend::streaming_store().await;
    let streams = store.namespace.task_streams().await.unwrap().unwrap();
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    let spawner = (env.spawner)().unwrap();
    let owner = store.namespace.a2a_tasks();
    for closed in [false, true] {
        let (sender, mut receiver) = outbox(8);
        let task_id = format!("AST_exact_{closed}");
        let keeping = Keeping {
            previous: None,
            message_id: "input".into(),
            streams: streams.clone(),
            spawner: &*spawner,
            owner: &owner,
            clock: env.clock.clone(),
        };
        let publisher = Publisher::new(
            JsonRpcId::Number(1),
            "AT_trip".into(),
            None,
            Some(sender),
            Some(keeping),
        );
        publisher.accepted(&TaskRow { task_id: task_id.clone(), ..task() }).await;
        receiver.recv().await.unwrap().unwrap();
        if closed {
            receiver.close();
        }
        assert_eq!(publisher.exact(&task_id, &exact()).await.is_ok(), !closed);
        publisher.flush().await;
        let kept = streams.read(&task_id, lk_agents_storage::streams::START, false).await.unwrap();
        assert_eq!(kept.records.len(), if closed { 1 } else { 2 });
    }
    store.close().await;
}

/// A resent answer replays its stored reply to its observer; the task's stream has the original.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_resent_answers_reply_is_not_kept_again() {
    let store = lk_agents_storage::testing::Backend::streaming_store().await;
    let streams = store.namespace.task_streams().await.unwrap().unwrap();
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    let spawner = (env.spawner)().unwrap();
    let task_id = "AST_resent".to_owned();
    let asked = serde_json::json!({"statusUpdate": {"taskId": task_id, "contextId": "AT_trip", "status": {
        "state": "TASK_STATE_INPUT_REQUIRED",
        "message": {"messageId": "q", "role": "ROLE_AGENT", "parts": [{"text": "Which room?"}]}}}});
    let mut writer = streams.writer(&task_id, "AT_trip", "prd_asked".into());
    let previous = serde_json::from_value(asked["statusUpdate"]["status"].clone()).unwrap();
    writer.append(&[asked], false).await.unwrap();
    let (sender, mut receiver) = outbox(8);
    let keeping = Keeping {
        previous: Some(previous),
        message_id: "answer".into(),
        streams: streams.clone(),
        spawner: &*spawner,
        owner: &store.namespace.a2a_tasks(),
        clock: env.clock.clone(),
    };
    let publisher = Publisher::new(
        JsonRpcId::Number(1),
        "AT_trip".into(),
        Some(task_id.clone()),
        Some(sender),
        Some(keeping),
    );
    publisher.reply(&task_id, "The double it is.".into()).await;
    publisher.flush().await;
    for expected in ["TASK_STATE_SUBMITTED", "The double it is."] {
        let frame = receiver.recv().await.unwrap().unwrap();
        assert!(frame.json.contains(expected), "{}", frame.json);
    }
    let kept = streams.read(&task_id, lk_agents_storage::streams::START, false).await.unwrap();
    assert_eq!(kept.records.len(), 1);
    store.close().await;
}

/// An observer that reads, but never catches up, is detached once it has been behind for
/// `ROOM_WAIT` in all: one frame read every 4 seconds does not pace the stream's writer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_observer_that_stays_behind_is_detached_after_room_wait_in_all() {
    let store = lk_agents_storage::testing::Backend::streaming_store().await;
    let streams = store.namespace.task_streams().await.unwrap().unwrap();
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    let spawner = (env.spawner)().unwrap();
    let owner = store.namespace.a2a_tasks();
    let clock = Arc::new(lk_agents_abi::VirtualClock::new());
    let (sender, mut receiver) = outbox(8);
    let keeping = Keeping {
        previous: None,
        message_id: "input".into(),
        streams: streams.clone(),
        spawner: &*spawner,
        owner: &owner,
        clock: clock.clone(),
    };
    let publisher =
        Publisher::new(JsonRpcId::Number(1), "AT_trip".into(), None, Some(sender), Some(keeping));
    let task_id = "AST_behind".to_owned();
    publisher.accepted(&TaskRow { task_id: task_id.clone(), ..task() }).await;
    receiver.recv().await.unwrap().unwrap();
    for i in 0..20 {
        let text = i.to_string();
        let progress =
            TurnEvent::Progress { task_id: task_id.clone(), text, reply_required: false };
        publisher.event(&progress).await;
    }
    drop(publisher);

    let (mut read, mut detached) = (0, false);
    loop {
        // Each frame is read only once the writer has filled the outbox and waits on its room,
        // or is done: the reader is slow, not just on the clock.
        while receiver.len() < 7 && !receiver.is_closed() {
            tokio::task::yield_now().await;
        }
        let Some(frame) = receiver.recv().await else { break };
        let frame = frame.unwrap();
        if frame.is_error {
            detached = true;
        } else {
            read += 1;
        }
        clock.advance(Duration::from_secs(4));
    }
    assert!(detached, "a reader behind for {:?} in all stayed attached", ROOM_WAIT);
    assert!(read < 20, "the writer went at the slow reader's pace: {read} read");
    store.close().await;
}

/// A continuation that waits for its question finds it when it arrives, at once: it does not wait
/// out `SETTLE` and close the stream as if the question never came.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_question_kept_while_its_answer_waits_is_found() {
    let store = lk_agents_storage::testing::Backend::streaming_store().await;
    let streams = store.namespace.task_streams().await.unwrap().unwrap();
    let mut writer = streams.writer("AST_late", "AT_trip", "prd_asker".into());
    let status = |state: &str, message: &str| {
        serde_json::json!({"statusUpdate": {"taskId": "AST_late", "contextId": "AT_trip", "status": {
            "state": state,
            "message": {"messageId": message, "role": "ROLE_AGENT", "parts": [{"text": message}]},
        }}})
    };
    writer.append(&[status("TASK_STATE_WORKING", "started")], false).await.unwrap();
    // On a clock that never moves, a question missed would never settle: the test would time out.
    let clock = Watched::default();
    let asked = status("TASK_STATE_INPUT_REQUIRED", "q1");
    let expected = serde_json::from_value(asked["statusUpdate"]["status"].clone()).unwrap();
    let waiting = continuation(&streams, "AST_late", &expected, &clock);
    tokio::pin!(waiting);
    // Until the continuation read to the end without its question and waits for what follows.
    while clock.waits.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        tokio::select! {
            biased;
            _ = &mut waiting => panic!("the continuation settled before its question was kept"),
            () = tokio::task::yield_now() => {}
        }
    }
    let cursor = writer.append(&[asked], false).await.unwrap().remove(0);
    let found = tokio::time::timeout(Duration::from_secs(5), waiting)
        .await
        .expect("the question is found when it arrives");
    assert!(matches!(found, Continuation::At(at) if at == cursor));
    store.close().await;
}

/// A virtual clock that counts the waits parked on it.
#[derive(Default)]
struct Watched {
    clock: lk_agents_abi::VirtualClock,
    waits: std::sync::atomic::AtomicUsize,
}

impl Clock for Watched {
    fn now(&self) -> lk_agents_abi::Ts {
        self.clock.now()
    }
    fn wait_until(&self, at: lk_agents_abi::Ts) -> lk_agents_abi::BoxFuture<'_, ()> {
        self.waits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.clock.wait_until(at)
    }
    fn wall(&self) -> std::time::SystemTime {
        self.clock.wall()
    }
}

/// An answer read from the task's row may come before the asking turn created the stream: the
/// continuation polls for it, and finds the question once it is kept, instead of closing a stream
/// that turn has yet to create.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_continuation_waits_for_a_stream_not_created_yet() {
    let store = lk_agents_storage::testing::Backend::streaming_store().await;
    let streams = store.namespace.task_streams().await.unwrap().unwrap();
    let clock = Watched::default();
    let question = serde_json::json!({"statusUpdate": {"taskId": "AST_new", "contextId": "AT_trip", "status": {
        "state": "TASK_STATE_INPUT_REQUIRED",
        "message": {"messageId": "q1", "role": "ROLE_AGENT", "parts": [{"text": "q1"}]},
    }}});
    let expected = serde_json::from_value(question["statusUpdate"]["status"].clone()).unwrap();
    let waiting = continuation(&streams, "AST_new", &expected, &clock);
    tokio::pin!(waiting);
    // Until the continuation found no stream and waits to look again.
    while clock.waits.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        tokio::select! {
            biased;
            _ = &mut waiting => panic!("the continuation gave up on a stream not created yet"),
            () = tokio::task::yield_now() => {}
        }
    }
    let mut writer = streams.writer("AST_new", "AT_trip", "prd_asker".into());
    let cursor = writer.append(&[question], false).await.unwrap().remove(0);
    clock.clock.advance(super::super::CREATE_POLL);
    let found = tokio::time::timeout(Duration::from_secs(5), waiting).await.unwrap();
    assert!(matches!(found, Continuation::At(at) if at == cursor));
    store.close().await;
}

/// A writer that cannot keep up paces the turn once `BACKLOG` events wait for it: its queue
/// does not grow without bound. Here the writer waits on an observer that never reads.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_turn_waits_once_the_backlog_is_full() {
    let store = lk_agents_storage::testing::Backend::streaming_store().await;
    let streams = store.namespace.task_streams().await.unwrap().unwrap();
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    let spawner = (env.spawner)().unwrap();
    let owner = store.namespace.a2a_tasks();
    let clock = Arc::new(lk_agents_abi::VirtualClock::new());
    let (sender, receiver) = outbox(8);
    let keeping = Keeping {
        previous: None,
        message_id: "input".into(),
        streams,
        spawner: &*spawner,
        owner: &owner,
        clock: clock.clone(),
    };
    let publisher =
        Publisher::new(JsonRpcId::Number(1), "AT_trip".into(), None, Some(sender), Some(keeping));
    let task_id = "AST_backlog".to_owned();
    publisher.accepted(&TaskRow { task_id: task_id.clone(), ..task() }).await;
    {
        let total = 2 * BACKLOG + BATCH;
        let published = std::cell::Cell::new(0);
        let publishing = async {
            for i in 0..total {
                let text = i.to_string();
                let progress =
                    TurnEvent::Progress { task_id: task_id.clone(), text, reply_required: false };
                publisher.event(&progress).await;
                published.set(i + 1);
            }
        };
        tokio::pin!(publishing);
        // Until the turn waits for places: every one is taken, and it has not published all.
        while publisher.places.available_permits() > 0 || published.get() < BACKLOG {
            tokio::select! {
                biased;
                () = &mut publishing => panic!("the turn published {total} events past a stalled writer"),
                () = tokio::task::yield_now() => {}
            }
        }
        assert!(published.get() < total);
        // The observer is detached once behind for `ROOM_WAIT`: the writer catches up, and so does
        // the turn.
        let caught_up = async {
            loop {
                tokio::select! {
                    biased;
                    () = &mut publishing => return,
                    () = tokio::task::yield_now() => clock.advance(ROOM_WAIT),
                }
            }
        };
        tokio::time::timeout(Duration::from_secs(30), caught_up)
            .await
            .expect("the turn catches up");
    }
    drop((publisher, receiver));
    store.close().await;
}
