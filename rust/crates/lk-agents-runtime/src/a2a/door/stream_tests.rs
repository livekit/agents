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
            asked: None,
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
    writer.append(&[asked], false).await.unwrap();
    let (sender, mut receiver) = outbox(8);
    let keeping = Keeping {
        asked: Some("q".into()),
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
        asked: None,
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
    let waiting = question(&streams, "AST_late", Some("q1"), &clock);
    tokio::pin!(waiting);
    // Until the continuation read to the end without its question and waits for what follows.
    while clock.waits.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        tokio::select! {
            biased;
            _ = &mut waiting => panic!("the continuation settled before its question was kept"),
            () = tokio::task::yield_now() => {}
        }
    }
    let asked = status("TASK_STATE_INPUT_REQUIRED", "q1");
    let cursor = writer.append(&[asked], false).await.unwrap().remove(0);
    let found = tokio::time::timeout(Duration::from_secs(5), waiting)
        .await
        .expect("the question is found when it arrives");
    assert!(matches!(found, Question::At(at) if at == cursor));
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
    let waiting = question(&streams, "AST_new", Some("q1"), &clock);
    tokio::pin!(waiting);
    // Until the continuation found no stream and waits to look again.
    while clock.waits.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        tokio::select! {
            biased;
            _ = &mut waiting => panic!("the continuation gave up on a stream not created yet"),
            () = tokio::task::yield_now() => {}
        }
    }
    let question = serde_json::json!({"statusUpdate": {"taskId": "AST_new", "contextId": "AT_trip", "status": {
        "state": "TASK_STATE_INPUT_REQUIRED",
        "message": {"messageId": "q1", "role": "ROLE_AGENT", "parts": [{"text": "q1"}]},
    }}});
    let mut writer = streams.writer("AST_new", "AT_trip", "prd_asker".into());
    let cursor = writer.append(&[question], false).await.unwrap().remove(0);
    clock.clock.advance(super::super::CREATE_POLL);
    let found = tokio::time::timeout(Duration::from_secs(5), waiting).await.unwrap();
    assert!(matches!(found, Question::At(at) if at == cursor));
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
        asked: None,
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

#[tokio::test]
async fn live_output_only_reaches_the_registered_task_in_its_context() {
    let observers = Arc::new(Observers::default());
    let owner = Publisher::new(JsonRpcId::Number(1), "trip".into(), None, None, None).register(
        observers.clone(),
        "owner".into(),
        None,
    );
    let (sender, mut receiver) = outbox(8);
    let peer = Publisher::new(
        JsonRpcId::Number(2),
        "trip".into(),
        Some("task".into()),
        Some(sender),
        None,
    )
    .register(observers.clone(), "receipt".into(), Some("task".into()));
    let other = Publisher::new(JsonRpcId::Number(3), "other".into(), None, None, None).register(
        observers.clone(),
        "third".into(),
        None,
    );
    assert!(other.for_receipt("receipt").is_none());
    owner.for_receipt("receipt").unwrap().exact("task", &exact()).await.unwrap();
    peer.accepted(&task()).await;
    let first = receiver.recv().await.unwrap().unwrap();
    let envelope: serde_json::Value = serde_json::from_str(&first.json).unwrap();
    assert_eq!(envelope["result"]["task"]["id"], "task");
    let frame = receiver.recv().await.unwrap().unwrap();
    let envelope: serde_json::Value = serde_json::from_str(&frame.json).unwrap();
    assert_eq!(envelope["id"], 2);
    drop(peer);
    assert!(!observers.0.lock().contains_key("receipt"));
    assert!(owner.for_receipt("receipt").is_none());
    assert!(receiver.recv().await.is_none());
}

#[test]
fn the_committed_answer_closes_matching_tokens_and_replaces_a_draft() {
    for (tokens, append) in [("answer", true), ("progressanswer", false)] {
        let mut publication = Publication::new("draft".into());
        publication.announce("task", "trip", 0);
        let token = TurnEvent::Token { task_id: "task".into(), delta: tokens.into() };
        publication.event(&token, "trip", "msg".into(), 1).unwrap();
        let mut row = task();
        row.status = TaskState::Completed;
        row.data.artifacts = Some(vec![lk_agents_core::a2a::outcome::artifact(
            &serde_json::json!("answer"),
            "stored".into(),
        )]);
        let events = publication.finish_task(&row, false, "trip", 2);
        let StreamResponse::ArtifactUpdate(update) = &events[0] else { panic!("answer artifact") };
        assert_eq!(update.artifact.artifact_id, "draft");
        assert_eq!(update.append, Some(append));
        assert_eq!(update.last_chunk, Some(true));
        if !append {
            assert_eq!(update.artifact.parts, vec![a2a::Part::text("answer")]);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn routed_output_before_acceptance_and_early_finish_are_kept_once() {
    let store = lk_agents_storage::testing::Backend::streaming_store().await;
    let streams = store.namespace.task_streams().await.unwrap().unwrap();
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    let spawner = (env.spawner)().unwrap();
    let owner = store.namespace.a2a_tasks();
    let (sender, _receiver) = outbox(8);
    let task_id = "AST_routed".to_owned();
    let observers = Arc::new(Observers::default());
    let peer = Publisher::new(JsonRpcId::Number(2), "AT_trip".into(), None, None, None).register(
        observers.clone(),
        "peer".into(),
        None,
    );
    let keeping = Keeping {
        asked: None,
        message_id: "input".into(),
        streams: streams.clone(),
        spawner: &*spawner,
        owner: &owner,
        clock: env.clock.clone(),
    };
    let publisher =
        Publisher::new(JsonRpcId::Number(1), "AT_trip".into(), None, Some(sender), Some(keeping))
            .register(observers, task_id.clone(), None);
    let mut row = TaskRow { task_id: task_id.clone(), ..task() };
    peer.for_receipt(&task_id).unwrap().exact(&task_id, &exact()).await.unwrap();
    publisher.accepted(&row).await;
    row.status = TaskState::InputRequired;
    row.data.status_message =
        Some(lk_agents_abi::storage::thread::agent_message(vec![], &task_id, "question".into()));
    publisher.finish(&row, false);
    publisher.committed(&row, false).await;
    row.status = TaskState::Completed;
    row.data.status_message = None;
    publisher.committed(&row, false).await;
    publisher.finish(&row, false);
    publisher.flush().await;
    let kept = streams.read(&task_id, lk_agents_storage::streams::START, false).await.unwrap();
    assert!(kept.closed);
    assert_eq!(kept.records.len(), 4);
    assert_eq!(kept.records[0].1["task"]["id"], task_id);
    let StreamResponse::StatusUpdate(update) =
        StreamResponse::deserialize(&kept.records[1].1).unwrap()
    else {
        panic!("missing exact output");
    };
    assert_eq!(update.status.message.unwrap().message_id, exact().id);
    assert!(matches!(last_of(&kept.records[2].1), super::super::Last::Question(_)));
    assert!(matches!(last_of(&kept.records[3].1), super::super::Last::Terminal));
    drop(publisher);
    store.close().await;
}

#[tokio::test]
async fn a_running_target_is_announced_consistently_even_if_its_receipt_reports_first() {
    for accepted in [false, true] {
        let (sender, mut receiver) = outbox(8);
        let publisher =
            Publisher::new(JsonRpcId::Number(1), "trip".into(), None, Some(sender), None).register(
                Arc::default(),
                "receipt".into(),
                Some("task".into()),
            );
        if accepted {
            publisher.accepted(&task()).await;
        }
        publisher
            .event(&TurnEvent::Progress {
                task_id: "receipt".into(),
                text: "checking".into(),
                reply_required: false,
            })
            .await;
        if !accepted {
            publisher.accepted(&task()).await;
        }
        let first = receiver.recv().await.unwrap().unwrap();
        let envelope: serde_json::Value = serde_json::from_str(&first.json).unwrap();
        assert_eq!(envelope["result"]["task"]["id"], "task");
        assert!(receiver.is_empty());
        assert!(!publisher.shared.lock().kept);
    }
}

#[tokio::test]
async fn a_late_settlement_cannot_close_a_stream_claimed_by_an_answer() {
    let store = lk_agents_storage::testing::Backend::streaming_store().await;
    let streams = store.namespace.task_streams().await.unwrap().unwrap();
    let mut original = TaskStream::Ready(streams.clone(), None);
    let clock = Watched::default();
    let id = "AST_booking";
    let context = "AT_trip";
    let mut row = TaskRow { task_id: id.into(), status: TaskState::InputRequired, ..task() };
    let question = Queued::event(id, wire::final_status(&row, context), false);
    let cursors = persist(&mut original, context, &[question], false, &clock).await;
    let cursor = cursors[0].as_deref().unwrap();

    let mut answer = streams.writer(id, context, "prd_answer".into());
    let event = serde_json::to_value(wire::submitted(id, context, 1)).unwrap();
    let claimed = answer.append_after(cursor, &[event], false).await.unwrap().unwrap();

    row.status = TaskState::Completed;
    let late = Queued::event(id, wire::final_status(&row, context), true);
    assert_eq!(persist(&mut original, context, &[late], true, &clock).await, [None]);
    let tail = streams.read(id, &claimed[0], false).await.unwrap();
    assert!(tail.records.is_empty());
    assert!(!tail.closed);
    store.close().await;
}

#[tokio::test]
async fn an_answer_follows_sibling_questions_but_never_another_answer() {
    let store = lk_agents_storage::testing::Backend::streaming_store().await;
    let streams = store.namespace.task_streams().await.unwrap().unwrap();
    let clock = Watched::default();
    let context = "AT_trip";
    for raced in [false, true] {
        let id = if raced { "AST_raced" } else { "AST_already_kept" };
        let mut original = TaskStream::Ready(streams.clone(), None);
        let ask = |message: &str| {
            let mut row =
                TaskRow { task_id: id.into(), status: TaskState::InputRequired, ..task() };
            row.data.status_message =
                Some(lk_agents_abi::storage::thread::agent_message(vec![], id, message.into()));
            Queued::event(id, wire::final_status(&row, context), false)
        };
        let first = persist(&mut original, context, &[ask("q1")], false, &clock).await;
        let mut answer = if raced {
            // The writer found q1, but has not claimed it yet.
            TaskStream::Open(
                streams.clone(),
                Box::new(streams.writer(id, context, "answer".into())),
                first[0].clone(),
            )
        } else {
            TaskStream::Ready(streams.clone(), Some(Some("q1".into())))
        };
        let second = persist(&mut original, context, &[ask("q2")], false, &clock).await;
        let submit = || Queued::event(id, wire::submitted(id, context, 1), false);
        let kept = persist(&mut answer, context, &[submit(), ask("q3")], false, &clock).await;
        assert!(kept.iter().all(Option::is_some), "raced={raced}");
        let mut late = TaskStream::Ready(streams.clone(), Some(Some("q1".into())));
        assert_eq!(persist(&mut late, context, &[submit()], false, &clock).await, [None]);
        let mut competing = TaskStream::Open(
            streams.clone(),
            Box::new(streams.writer(id, context, "competing".into())),
            second[0].clone(),
        );
        assert_eq!(persist(&mut competing, context, &[submit()], false, &clock).await, [None]);
        let replay = streams.read(id, second[0].as_deref().unwrap(), false).await.unwrap();
        assert_eq!(replay.records.len(), 2);
        assert_eq!(replay.records[0].0, kept[0].clone().unwrap());
        assert_eq!(replay.records[1].0, kept[1].clone().unwrap());
        assert!(!replay.closed);
    }
    store.close().await;
}
