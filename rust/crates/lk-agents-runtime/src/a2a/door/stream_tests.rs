use super::*;
use lk_agents_abi::storage::TaskState;
use lk_agents_abi::{ChatMessage, Role};
use lk_agents_net::outbox::outbox;
use tokio_util::sync::CancellationToken;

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
    let publisher =
        Publisher::new(JsonRpcId::Number(1), "trip".into(), None, Some(sender), Default::default());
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
        let publisher = Publisher::new(
            JsonRpcId::Number(1),
            "trip".into(),
            None,
            Some(sender),
            Default::default(),
        );
        publisher.accepted(&task()).await;
        if !slow {
            receiver.close();
        }
        let error = publisher.exact("task", &exact()).await.unwrap_err();
        assert_ne!(error.kind, lk_agents_abi::errors::HostErrorKind::Cancelled);
        assert!(publisher.state.lock().await.1.is_none(), "the failed observer remained attached");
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

fn event(frame: DoorFrame) -> StreamResponse {
    let envelope: serde_json::Value = serde_json::from_str(&frame.json).unwrap();
    serde_json::from_value(envelope["result"].clone()).unwrap()
}

/// The owner can report a task before its request saw the receipt.
#[tokio::test]
async fn a_publisher_announces_its_task_on_its_first_event() {
    let (sender, mut receiver) = outbox(8);
    let publisher =
        Publisher::new(JsonRpcId::Number(1), "trip".into(), None, Some(sender), Default::default());
    let progress = TurnEvent::Progress {
        task_id: "task".into(),
        text: "working".into(),
        reply_required: false,
    };

    publisher.event(&progress).await;

    let first = receiver.try_recv().expect("the announcement").unwrap();
    assert!(matches!(event(first), StreamResponse::Task(task) if task.id == "task"));
    let second = receiver.try_recv().expect("the progress").unwrap();
    assert!(matches!(event(second), StreamResponse::StatusUpdate(_)));
}

#[tokio::test]
async fn a_publisher_ends_once() {
    let (sender, mut receiver) = outbox(8);
    let end = CancellationToken::new();
    let publisher =
        Publisher::new(JsonRpcId::Number(1), "trip".into(), None, Some(sender), end.clone());
    let done = TaskRow { status: TaskState::Completed, ..task() };
    let result = lk_agents_core::a2a::result_for(done, "trip", None);

    publisher.finish(&result).await;
    while receiver.try_recv().is_ok() {}
    publisher.finish(&result).await;

    assert!(end.is_cancelled());
    assert!(receiver.try_recv().is_err(), "a second end sent more frames");
}
