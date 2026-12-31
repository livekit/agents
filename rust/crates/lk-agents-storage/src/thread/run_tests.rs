use std::time::{Duration, Instant};

use livekit_protocol::agent::ChatRole;
use livekit_protocol::agent::chat_context::chat_item;
use lk_agents_abi::a2a::metadata::INTERRUPTED_KEY;
use lk_agents_abi::storage::journal::JournalEvent;
use serde_json::json;

use super::*;
use crate::testing::{Backend, Fixture};
use crate::thread::tests::{PARTITION_KEY, message, submitted};
use crate::{
    CommitOptions, PartitionAccess, RunOptions, StorageError, TaskPickup, Thread, WhenHeld,
};

#[test]
fn item_changes_skip_instructions_and_unchanged_items_and_list_deletions() {
    use livekit_protocol::agent::chat_message::{ChatContent, chat_content::Payload};
    use livekit_protocol::agent::{AgentConfigUpdate, ChatMessage, ChatRole, FunctionCall};
    let msg = |id: &str, role: ChatRole, text: &str| {
        ItemRow::new(chat_item::Item::Message(ChatMessage {
            id: id.into(),
            role: role as i32,
            content: vec![ChatContent { payload: Some(Payload::Text(text.into())) }],
            ..Default::default()
        }))
    };
    let call = ItemRow::new(chat_item::Item::FunctionCall(FunctionCall {
        id: "i3".into(),
        name: "f".into(),
        ..Default::default()
    }));
    let loaded: Vec<(String, ChatItem)> =
        [msg("i1", ChatRole::User, "hi"), msg("i2", ChatRole::Assistant, "hello"), call]
            .into_iter()
            .map(|i| (i.id, i.payload))
            .collect();
    let mut history = vec![
        msg("sys", ChatRole::System, "be nice"),
        msg("dev", ChatRole::Developer, "x"),
        ItemRow::new(chat_item::Item::AgentConfigUpdate(AgentConfigUpdate {
            id: "cfg".into(),
            ..Default::default()
        })),
        msg("i1", ChatRole::User, "hi"),
        // edited
        msg("i2", ChatRole::Assistant, "hey"),
        // i3 removed; i4 new
        ItemRow { message_id: Some("m4".into()), ..msg("i4", ChatRole::User, "bye") },
    ];
    let (changed, deleted) = item_changes(&history, &loaded);
    let placed = |changed: &[PlacedItem]| {
        changed
            .iter()
            .map(|w| (w.row.id.clone(), w.row.message_id.clone(), w.seq))
            .collect::<Vec<_>>()
    };
    assert_eq!(placed(&changed), vec![("i2".into(), None, 1), ("i4".into(), Some("m4".into()), 2)]);
    assert_eq!(deleted, vec!["i3".to_owned()]);
    // Catches: a row moved in the conversation kept the place it was first written at. A row is
    // rewritten when its position changes, though its content did not.
    let moved = vec![msg("i2", ChatRole::Assistant, "hello"), msg("i1", ChatRole::User, "hi")];
    let (changed, _) = item_changes(&moved, &loaded);
    assert_eq!(placed(&changed), vec![("i2".into(), None, 0), ("i1".into(), None, 1)]);
    history.clear();
    let (changed, deleted) = item_changes(&history, &loaded);
    assert!(changed.is_empty());
    assert_eq!(deleted, vec!["i1", "i2", "i3"]);
}

#[test]
fn run_summaries_follow_run_started_and_run_ended() {
    let ev = |id: i64, run_id: &str, ty: &str, payload: Value| EventRow {
        id,
        occurred_at_ms: id * 10,
        partition_key: "front-desk".into(),
        run_id: run_id.into(),
        r#type: ty.into(),
        payload,
    };
    let events = vec![
        ev(1, "r1", "run_started", json!({"task_id": "AST_1", "channel": "a2a"})),
        ev(2, "r1", "run_ended", json!({"outcome": "completed", "reason": null})),
        ev(3, "r2", "run_started", json!({"task_id": "AST_2", "channel": null})),
        ev(4, "r9", "run_ended", json!({"outcome": "failed"})),
    ];
    let runs = RunSummary::from_events(&events).unwrap();
    assert_eq!(runs.len(), 2);
    assert_eq!(runs[0].outcome, Some(RunOutcome::Completed));
    assert_eq!(runs[0].ended_at_ms, Some(20));
    assert!(!runs[0].interrupted());
    assert_eq!(runs[1].channel, None);
    assert!(runs[1].interrupted());
    // A malformed entry is refused, not skipped.
    let corrupt = [ev(5, "r3", "run_ended", json!({"outcome": "maybe"}))];
    assert!(matches!(RunSummary::from_events(&corrupt), Err(StorageError::Invalid(_))));
}

async fn the_second_partition_waits_while_the_first_holds_and_gets_it_after_the_commit(
    backend: Backend,
) {
    let fx = backend.fixture(None).await;
    let s1 = fx.thread().await;
    assert_eq!(s1.id(), fx.thread_id);

    let mut run1 = s1
        .partition(PARTITION_KEY)
        .open(RunOptions::new("r1", "AST_1"), &crate::Holder::new("test"))
        .await
        .unwrap();
    // The first acquire applies the DDL; the second handle dials once the first run exists, as a
    // worker reached later would.
    let s2 = fx.thread().await;
    assert_eq!(run1.version(), 0);
    assert!(!run1.closed() && run1.lease().is_some());
    assert!(run1.history().is_empty());
    assert_eq!(run1.state(), None);
    let journal = s1.journal(0, 100).await.unwrap();
    assert_eq!(journal.iter().map(|e| e.r#type.as_str()).collect::<Vec<_>>(), vec!["run_started"]);
    assert!(run1.lease().is_some_and(|h| !h.is_lost()));

    // A second holder: refused at once without the wait, and timed out with a short one.
    let lane2 = s2.partition(PARTITION_KEY);
    let refused = lane2
        .open(
            RunOptions {
                access: PartitionAccess::Exclusive(WhenHeld::Reject),
                ..RunOptions::new("r2", "AST_2")
            },
            &crate::Holder::new("test"),
        )
        .await
        .err()
        .expect("lease");
    assert!(matches!(refused, StorageError::Rejected { .. }), "{refused}");
    let started = Instant::now();
    let timed_out = lane2
        .open(
            RunOptions {
                wait_timeout: Duration::from_millis(250),
                ..RunOptions::new("r2", "AST_2")
            },
            &crate::Holder::new("test"),
        )
        .await
        .err()
        .expect("lease");
    assert!(matches!(timed_out, StorageError::Rejected { .. }), "{timed_out}");
    assert!(started.elapsed() >= Duration::from_millis(250));

    // The queued request waits until the owner commits.
    let holder2 = crate::Holder::new("w2");
    let waiting = tokio::spawn(async move {
        let run = lane2
            .open(
                RunOptions {
                    access: PartitionAccess::Exclusive(WhenHeld::Wait),
                    channel: Some("a2a".into()),
                    wait_timeout: Duration::from_secs(10),
                    ..RunOptions::new("r2", "AST_2")
                },
                &holder2,
            )
            .await
            .unwrap();
        (run, Instant::now())
    });
    tokio::time::sleep(Duration::from_millis(400)).await;

    // The first run writes everything a run writes, and releases.
    run1.history_mut().push(message("i1", ChatRole::User, "hi"));
    run1.history_mut().last_mut().unwrap().message_id = Some("m1".into());
    run1.history_mut().push(message("i2", ChatRole::Assistant, "hello"));
    run1.history_mut().push(message("sys", ChatRole::System, "be nice"));
    run1.set_state(json!({"patient": "Ann"}));
    run1.events().append(JournalEvent::Error { error: "boom".into() });
    let mut usage =
        lk_agents_abi::usage::Usage { requests: 1, ..lk_agents_abi::usage::Usage::default() };
    usage.tokens.input_tokens = 10;
    run1.set_usage(usage);
    let request = run1.writes(CommitOptions::default()).unwrap();
    assert_eq!(request.items.len(), 2, "instructions are not stored");
    assert_eq!(request.items[0].row.message_id.as_deref(), Some("m1"));
    assert_eq!(
        request.events.iter().map(|e| e.r#type.as_str()).collect::<Vec<_>>(),
        vec!["conversation_item_added", "conversation_item_added", "error", "usage"]
    );
    assert_eq!(request.events[3].payload["tokens"]["input_tokens"], 10);
    assert_eq!(request.state, Some(json!({"patient": "Ann"})));
    assert_eq!(request.run_ended.payload, json!({"outcome": "completed", "reason": null}));
    let released_at = Instant::now();
    assert_eq!(run1.commit(CommitOptions::default()).await.unwrap().version, 1);
    assert!(matches!(run1.commit(CommitOptions::default()).await, Err(StorageError::Invalid(_))));

    // The waiter acquires within a poll, at the committed version, with everything loaded.
    let (mut run2, acquired_at) = waiting.await.unwrap();
    assert!(acquired_at >= released_at);
    assert!(acquired_at - released_at < Duration::from_millis(1500), "a poll interval at most");
    assert_eq!(run2.version(), 1);
    assert_eq!(run2.history().iter().map(|i| i.id.as_str()).collect::<Vec<_>>(), vec!["i1", "i2"]);
    let first = ItemRow { message_id: Some("m1".into()), ..message("i1", ChatRole::User, "hi") };
    assert_eq!(run2.history()[0], first);
    assert_eq!(run2.state(), Some(&json!({"patient": "Ann"})));
    assert!(s2.journal(0, 100).await.unwrap().iter().any(|e| e.r#type == "usage"));

    // An unchanged history writes no item; a changed state is written.
    assert!(run2.writes(CommitOptions::default()).unwrap().items.is_empty());
    let unchanged = run2.writes(CommitOptions::default()).unwrap().state;
    assert_eq!(unchanged, None, "unchanged state is not rewritten");
    run2.history_mut().retain(|i| i.id != "i2");
    run2.set_state(json!({"patient": "Ann", "seen": true}));
    let request = run2.writes(CommitOptions::default()).unwrap();
    assert_eq!(request.delete_items, vec!["i2".to_owned()]);
    assert_eq!(run2.commit(CommitOptions::default()).await.unwrap().version, 2);

    // The reads outside a run.
    let partition_key = s1.partition(PARTITION_KEY);
    assert_eq!(partition_key.history().await.unwrap().len(), 1);
    let runs = partition_key.runs(10).await.unwrap();
    assert_eq!(
        runs.iter().map(|r| (r.run_id.as_str(), r.outcome)).collect::<Vec<_>>(),
        vec![("r2", Some(RunOutcome::Completed)), ("r1", Some(RunOutcome::Completed))]
    );
    assert_eq!(runs[0].channel.as_deref(), Some("a2a"));
    assert_eq!(runs[0].task_id.as_deref(), Some("AST_2"));
    assert_eq!(partition_key.runs(1).await.unwrap().len(), 1);
    let info = partition_key.info().await.unwrap().expect("a partition_key row");
    assert_eq!((info.version, info.drained_id, info.lease_expires_at_ms), (2, 0, 0));
    assert_eq!(s2.partitions().await.unwrap().len(), 1);
    assert!(s2.journal(0, 100).await.unwrap().len() >= 5);
    assert!(partition_key.inbox(true).await.unwrap().is_empty());
    fx.cleanup(&[&s1, &s2]).await;
}

async fn a_run_that_aborts_writes_run_ended_and_nothing_else(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    let partition_key = s.partition(PARTITION_KEY);
    let mut run = partition_key
        .open(RunOptions::new("r1", "AST_1"), &crate::Holder::new("test"))
        .await
        .unwrap();
    run.history_mut().push(message("i1", ChatRole::User, "hi"));
    run.set_state(json!({"x": 1}));
    run.events().append(JournalEvent::Error { error: "boom".into() });
    run.tasks()
        .write(
            "AST_t",
            TaskState::Submitted,
            TaskPatch { name: Some("Followup".into()), ..TaskPatch::default() },
        )
        .await
        .unwrap();
    run.abandon(RunOutcome::Failed, "RuntimeError: boom").await.unwrap();

    assert!(partition_key.history().await.unwrap().is_empty());
    assert!(partition_key.tasks(None, 50).await.unwrap().is_empty());
    let info = partition_key.info().await.unwrap().unwrap();
    assert_eq!((info.version, info.lease_expires_at_ms), (0, 0), "released, not bumped");
    let events = s.journal(0, 100).await.unwrap();
    assert_eq!(
        events.iter().map(|e| e.r#type.as_str()).collect::<Vec<_>>(),
        vec!["run_started", "run_ended"]
    );
    assert_eq!(events[1].payload, json!({"outcome": "failed", "reason": "RuntimeError: boom"}));
    let runs = partition_key.runs(10).await.unwrap();
    assert_eq!(runs[0].reason.as_deref(), Some("RuntimeError: boom"));

    // The partition is free at once, and the next run sees a clean partition.
    let next = partition_key
        .open(
            RunOptions {
                access: PartitionAccess::Exclusive(WhenHeld::Reject),
                ..RunOptions::new("r2", "AST_2")
            },
            &crate::Holder::new("test"),
        )
        .await
        .unwrap();
    assert!(next.history().is_empty() && next.state().is_none());
    assert_eq!(next.version(), 0);
    drop(next);
    fx.cleanup(&[&s]).await;
}

async fn a_committed_run_id_yields_a_closed_run(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    let partition_key = s.partition(PARTITION_KEY);
    let mut run = partition_key
        .open(RunOptions::new("r1", "AST_1"), &crate::Holder::new("test"))
        .await
        .unwrap();
    run.history_mut().push(message("i1", ChatRole::User, "hi"));
    run.commit(CommitOptions::default()).await.unwrap();

    let mut again = partition_key
        .open(RunOptions::new("r1", "AST_1"), &crate::Holder::new("test"))
        .await
        .unwrap();
    assert!(again.closed());
    assert_eq!(again.version(), 1);
    assert_eq!(again.history().len(), 1, "loaded, so a retry can answer from it");
    again.history_mut().push(message("i2", ChatRole::Assistant, "hello"));
    let committed = again.commit(CommitOptions::default()).await.unwrap();
    assert_eq!(committed.version, 1, "no bump");
    assert_eq!(partition_key.info().await.unwrap().unwrap().version, 1);
    assert_eq!(partition_key.history().await.unwrap().len(), 1, "a closed run writes nothing");
    let events = s.journal(0, 100).await.unwrap();
    assert_eq!(events.iter().filter(|e| e.r#type == "run_started").count(), 1, "not again");
    assert_eq!(events.iter().filter(|e| e.r#type == "run_ended").count(), 1);
    // Released: a third open takes the partition without waiting.
    let free = partition_key
        .open(
            RunOptions {
                access: PartitionAccess::Exclusive(WhenHeld::Reject),
                ..RunOptions::new("r2", "AST_2")
            },
            &crate::Holder::new("test"),
        )
        .await
        .unwrap();
    assert!(!free.closed());
    drop(free);
    fx.cleanup(&[&s]).await;
}

async fn a_stale_commit_is_a_version_conflict(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s1 = fx.thread().await;
    let mut stale = s1
        .partition(PARTITION_KEY)
        .open(RunOptions::new("r1", "AST_1"), &crate::Holder::new("test"))
        .await
        .unwrap();
    let s2 = fx.thread().await;
    // The lease lapses under the stalled worker (here: released by hand), and another run moves
    // the partition on.
    stale.lease().unwrap().release(None).await.unwrap();
    assert_eq!(s1.partition(PARTITION_KEY).info().await.unwrap().unwrap().lease_expires_at_ms, 0);
    let mut fresh = s2
        .partition(PARTITION_KEY)
        .open(
            RunOptions {
                access: PartitionAccess::Exclusive(WhenHeld::Reject),
                ..RunOptions::new("r2", "AST_2")
            },
            &crate::Holder::new("test"),
        )
        .await
        .unwrap();
    fresh.history_mut().push(message("i1", ChatRole::User, "hi"));
    assert_eq!(fresh.commit(CommitOptions::default()).await.unwrap().version, 1);

    stale.history_mut().push(message("i9", ChatRole::Assistant, "late"));
    let err = stale.commit(CommitOptions::default()).await.expect_err("fenced out");
    assert!(matches!(err, StorageError::VersionConflict { expected: 0, .. }), "{err}");
    assert_eq!(
        s1.partition(PARTITION_KEY).history().await.unwrap().len(),
        1,
        "the loser wrote nothing"
    );
    fx.cleanup(&[&s1, &s2]).await;
}

async fn concurrent_runs_take_no_lease_and_append(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s1 = fx.thread().await;
    // The schema and the partition row come from a first exclusive run; the concurrent runs then share
    // a partition at version 1 and never move it.
    let mut first = s1
        .partition(PARTITION_KEY)
        .open(RunOptions::new("r0", "AST_0"), &crate::Holder::new("test"))
        .await
        .unwrap();
    first.commit(CommitOptions::default()).await.unwrap();
    let s2 = fx.thread().await;
    let open = |s: &Thread, run_id: &str, task_id: &str| {
        let partition_key = s.partition(PARTITION_KEY);
        let opts = RunOptions {
            access: PartitionAccess::Concurrent,
            channel: Some("a2a".into()),
            ..RunOptions::new(run_id, task_id)
        };
        async move { partition_key.open(opts, &crate::Holder::new("test")).await.unwrap() }
    };
    let mut a = open(&s1, "r1", "AST_1").await;
    let mut b = open(&s2, "r2", "AST_2").await;
    assert!(a.lease().is_none());
    a.history_mut().push(message("a1", ChatRole::User, "one"));
    a.set_state(json!({"ignored": true}));
    b.history_mut().push(message("b1", ChatRole::User, "two"));
    let drained = CommitOptions { drained_id: Some(3), ..CommitOptions::default() };
    let request = a.writes(drained.clone()).unwrap();
    assert_eq!(request.state, None);
    assert_eq!(request.drained_id, None);
    assert_eq!(request.events[0].r#type, "run_started");
    assert_eq!(
        request.events[0].payload,
        json!({"task_id": "AST_1", "stream_id": "AST_1", "channel": "a2a", "exclusive": false})
    );
    let b_version = b.commit(CommitOptions::default()).await.unwrap().version;
    let a_version = a.commit(drained).await.unwrap().version;
    assert_eq!((a_version, b_version), (1, 1));

    let partition_key = s1.partition(PARTITION_KEY);
    assert_eq!(
        partition_key.history().await.unwrap().iter().map(|i| i.id.as_str()).collect::<Vec<_>>(),
        vec!["b1", "a1"]
    );
    let info = partition_key.info().await.unwrap().unwrap();
    assert_eq!((info.version, info.lease_expires_at_ms, info.drained_id), (1, 0, 0));
    let runs = partition_key.runs(10).await.unwrap();
    assert_eq!(runs.len(), 3);
    assert!(runs.iter().all(|r| r.outcome == Some(RunOutcome::Completed)));
    // A concurrent run has nothing to abandon.
    let mut c = open(&s1, "r3", "AST_3").await;
    c.abandon(RunOutcome::Canceled, "CancelledError").await.unwrap();
    assert_eq!(s1.journal(0, 100).await.unwrap().len(), 8, "two items entered the history");
    fx.cleanup(&[&s1, &s2]).await;
}

fn metadata(key: &str) -> serde_json::Map<String, serde_json::Value> {
    json!({ key: true }).as_object().cloned().unwrap()
}

/// A terminal row is immutable. A cancel arriving after the commit leaves the completed
/// task as it was.
async fn a_cancel_never_overwrites_a_terminal_task(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    let partition_key = s.partition(PARTITION_KEY);
    let mut run = partition_key
        .open(RunOptions::new("r1", "AST_1"), &crate::Holder::new("test"))
        .await
        .unwrap();
    run.tasks().write("AST_1", TaskState::Completed, TaskPatch::default()).await.unwrap();
    run.commit(CommitOptions::default()).await.unwrap();

    let after =
        partition_key.cancel_task("AST_1", metadata("late")).await.unwrap().expect("the row");
    assert_eq!(after.status, TaskState::Completed);
    assert!(after.data.metadata.is_empty(), "nothing merged into a terminal row");
    assert_eq!(partition_key.task("AST_1").await.unwrap().unwrap().status, TaskState::Completed);
    fx.cleanup(&[&s]).await;
}

/// A cancel keeps only the replies of what the framework stored, whatever else is there.
async fn a_cancel_keeps_only_the_replies(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    let partition_key = s.partition(PARTITION_KEY);
    let reply = json!({"message_id": "m2", "text": "Noted."});
    for (task_id, internal, kept) in [
        ("AST_1", json!({"answered": true, "other": 1, "replies": [reply]}), Some("Noted.")),
        ("AST_2", json!({"answered": true, "other": 1}), None),
    ] {
        partition_key.submit(&submitted(task_id)).await.unwrap();
        let sql =
            format!("UPDATE tasks SET internal = jsonb('{internal}') WHERE task_id = '{task_id}'");
        s.conn().batch(vec![crate::sql::Statement::raw(sql)]).await.unwrap();
        let canceled = partition_key.cancel_task(task_id, Default::default()).await.unwrap();
        let left = canceled.unwrap().internal.map(|i| (i.answered, i.replies[0].text.clone()));
        assert_eq!(left, kept.map(|text| (false, text.to_owned())));
    }
    fx.cleanup(&[&s]).await;
}

/// A task that ends without a message of its own does not show an earlier turn's reply.
async fn a_task_that_ends_drops_its_earlier_status_message(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    let partition_key = s.partition(PARTITION_KEY);
    for (task_id, cancel) in [("AST_1", false), ("AST_2", true)] {
        let reply = crate::thread::run::agent_message(Vec::new(), task_id, "msg_reply".into());
        let progress = TaskPatch { status_message: Some(reply), ..TaskPatch::default() };
        let ends = [(TaskState::Working, progress), (TaskState::Completed, TaskPatch::default())];
        for (status, patch) in ends.into_iter().take(if cancel { 1 } else { 2 }) {
            let options = RunOptions::new(format!("{task_id}_{}", status.as_str()), task_id);
            let mut run = partition_key.open(options, &crate::Holder::new("test")).await.unwrap();
            run.tasks().write(task_id, status, patch).await.unwrap();
            run.commit(CommitOptions::default()).await.unwrap();
        }
        if cancel {
            partition_key.cancel_task(task_id, Default::default()).await.unwrap();
        }

        let row = partition_key.task(task_id).await.unwrap().unwrap();
        assert!(row.terminal());
        assert_eq!(row.data.status_message, None, "{:?}", row.status);
    }
    fx.cleanup(&[&s]).await;
}

/// The answer, question or failure of a turn does not end a task whose change waits for its turn.
async fn a_commit_keeps_a_changing_task_open(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    let partition_key = s.partition(PARTITION_KEY);
    let ask = Some(lk_agents_abi::storage::Ask::default());
    let interrupted = Some([(INTERRUPTED_KEY.to_owned(), true.into())].into_iter().collect());
    for (n, status, patch) in [
        (1, TaskState::Completed, TaskPatch::default()),
        (2, TaskState::Failed, TaskPatch::default()),
        (3, TaskState::InputRequired, TaskPatch { ask, ..TaskPatch::default() }),
        (4, TaskState::Rejected, TaskPatch::default()),
        (5, TaskState::Canceled, TaskPatch { metadata: interrupted, ..TaskPatch::default() }),
        (6, TaskState::Working, TaskPatch { answered: true, ..TaskPatch::default() }),
    ] {
        let (task_id, run_id) = (format!("AST_{n}"), format!("r{n}"));
        let mut run = partition_key
            .open(RunOptions::new(&run_id, &task_id), &crate::Holder::new("test"))
            .await
            .unwrap();
        run.tasks().write(&task_id, status, patch).await.unwrap();
        let changing = vec![task_id.clone()];
        run.commit(CommitOptions { changing, ..CommitOptions::default() }).await.unwrap();

        let row = partition_key.task(&task_id).await.unwrap().unwrap();
        assert_eq!(row.status, TaskState::Working, "{status:?}");
        assert!(row.internal.is_none_or(|i| i.ask.is_none() && !i.answered));
        assert!(row.data.metadata.is_empty(), "{:?}", row.data.metadata);
    }
    fx.cleanup(&[&s]).await;
}

/// A client's cancel during the run wins: the run's commit lands its history but cannot
/// move the canceled row, in either race order.
async fn a_commit_never_overwrites_a_canceled_task(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s1 = fx.thread().await;
    let s2 = fx.thread().await;
    let partition_key = s1.partition(PARTITION_KEY);
    partition_key.submit(&submitted("AST_1")).await.unwrap();
    let mut run = partition_key
        .open(RunOptions::new("r1", "AST_1"), &crate::Holder::new("test"))
        .await
        .unwrap();
    let canceled =
        s2.partition(PARTITION_KEY).cancel_task("AST_1", metadata("client")).await.unwrap();
    assert_eq!(canceled.unwrap().status, TaskState::Canceled);

    run.history_mut().push(message("i1", ChatRole::User, "hi"));
    run.tasks().write("AST_1", TaskState::Completed, TaskPatch::default()).await.unwrap();
    let committed = run
        .commit(CommitOptions { answer_task: Some("AST_1".into()), ..CommitOptions::default() })
        .await
        .unwrap();
    let row = committed.task.expect("read back");
    assert_eq!(row.status, TaskState::Canceled);
    assert_eq!(row.data.metadata.get("client"), Some(&json!(true)));
    assert_eq!(partition_key.history().await.unwrap().len(), 1, "the rest of the commit landed");
    fx.cleanup(&[&s1, &s2]).await;
}

/// A row a turn answered `working` (its handler's `Working` outcome) is no run's: a pickup and a
/// failure leave it as the turn answered it.
async fn a_pickup_leaves_a_row_answered_working(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    let partition_key = s.partition(PARTITION_KEY);
    partition_key.submit(&submitted("AST_1")).await.unwrap();
    let mut run = partition_key
        .open(RunOptions::new("r1", "AST_1"), &crate::Holder::new("test"))
        .await
        .unwrap();
    let answered = TaskPatch { answered: true, ..TaskPatch::default() };
    run.tasks().write("AST_1", TaskState::Working, answered).await.unwrap();
    run.commit(CommitOptions::default()).await.unwrap();

    assert_eq!(partition_key.pickup("AST_1").await.unwrap(), None, "no dead holder's row");
    let failed = crate::thread::run::agent_message(Vec::new(), "AST_1", "msg_failed".into());
    let lost = lk_agents_abi::storage::thread::TaskReason::WorkerLost;
    assert!(!partition_key.fail_orphan("AST_1", lost, &failed).await.unwrap());
    let row = partition_key.task("AST_1").await.unwrap().unwrap();
    assert_eq!(row.status, TaskState::Working);
    assert!(row.internal.is_some_and(|i| i.answered));
    fx.cleanup(&[&s]).await;
}

/// A row whose history another message's turn extended had its turn: no pickup runs it again,
/// whether that turn left it `submitted` or `working`.
async fn a_pickup_leaves_a_row_another_turn_extended(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    let partition_key = s.partition(PARTITION_KEY);
    for (id, status) in [("AST_1", TaskState::Working), ("AST_2", TaskState::Submitted)] {
        partition_key.submit(&submitted(id)).await.unwrap();
        let mut run = partition_key
            .open(RunOptions::new(format!("r_{id}"), id), &crate::Holder::new("test"))
            .await
            .unwrap();
        let message = a2a::Message::new(a2a::Role::User, vec![a2a::Part::text("hi")]);
        let history = Some(vec![message.clone(), message]);
        let extended = TaskPatch { history, ..TaskPatch::default() };
        run.tasks().write(id, status, extended).await.unwrap();
        run.commit(CommitOptions::default()).await.unwrap();

        assert_eq!(partition_key.pickup(id).await.unwrap(), None);
        let claim = RunOptions {
            pickup: TaskPickup::Claim,
            ..RunOptions::new("claim_".to_owned() + id, id)
        };
        let mut run = partition_key.open(claim, &crate::Holder::new("test")).await.unwrap();
        assert!(!run.picked_up());
        run.abandon(RunOutcome::Failed, "unused").await.unwrap();
        assert_eq!(partition_key.task(id).await.unwrap().unwrap().status, status);
    }
    fx.cleanup(&[&s]).await;
}

/// A question keeps the caller's private lines for the turn that continues the task. The stored
/// status decides when they go, so a write that ends the task still carries them.
async fn a_task_stored_as_ended_loses_its_caller_transcript(backend: Backend) {
    let lines = vec![lk_agents_abi::storage::CallerLine {
        id: "u1".into(),
        text: "Do not charge the card".into(),
        from_frontend: false,
        interrupted: false,
    }];
    for access in [RunOptions::new("", "").access, PartitionAccess::Concurrent] {
        let fx = backend.fixture(None).await;
        let s = fx.thread().await;
        let partition_key = s.partition(PARTITION_KEY);
        for (run_id, status) in [("r1", TaskState::InputRequired), ("r2", TaskState::Completed)] {
            let opts = RunOptions { access, ..RunOptions::new(run_id, "AST_1") };
            let mut run = partition_key.open(opts, &crate::Holder::new("test")).await.unwrap();
            let patch = TaskPatch { caller_transcript: Some(lines.clone()), ..Default::default() };
            run.tasks().write("AST_1", status, patch).await.unwrap();
            run.commit(CommitOptions::default()).await.unwrap();
            let row = partition_key.task("AST_1").await.unwrap().unwrap();
            assert_eq!(row.status, status);
            let kept = row.internal.map(|internal| internal.caller_transcript);
            assert_eq!(kept, (!status.is_terminal()).then(|| lines.clone()));
        }
        fx.cleanup(&[&s]).await;
    }
}

/// A concurrent run reads its rows live, so a client's cancel mid-turn is the base of its write.
/// The write keeps the client's row, as the commit would, instead of refusing the whole turn.
async fn a_concurrent_write_keeps_a_row_canceled_mid_turn(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s1 = fx.thread().await;
    let s2 = fx.thread().await;
    let partition_key = s1.partition(PARTITION_KEY);
    partition_key
        .open(RunOptions::new("r0", "AST_0"), &crate::Holder::new("test"))
        .await
        .unwrap()
        .commit(Default::default())
        .await
        .unwrap();
    partition_key.submit(&submitted("AST_1")).await.unwrap();
    let opts = RunOptions {
        access: PartitionAccess::Concurrent,
        pickup: TaskPickup::Claim,
        ..RunOptions::new("r1", "AST_1")
    };
    let mut run = partition_key.open(opts, &crate::Holder::new("test")).await.unwrap();
    assert!(run.picked_up());
    s2.partition(PARTITION_KEY).cancel_task("AST_1", metadata("client")).await.unwrap();

    run.history_mut().push(message("i1", ChatRole::User, "hi"));
    run.tasks().write("AST_1", TaskState::Completed, TaskPatch::default()).await.unwrap();
    let committed = run
        .commit(CommitOptions { answer_task: Some("AST_1".into()), ..CommitOptions::default() })
        .await
        .unwrap();
    assert_eq!(committed.task.expect("read back").status, TaskState::Canceled);
    assert_eq!(partition_key.history().await.unwrap().len(), 1, "the rest of the turn landed");
    fx.cleanup(&[&s1, &s2]).await;
}

async fn an_item_id_of_another_partition_fails_the_commit_without_mutation(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    let mut a = s
        .partition("partition_key-a")
        .open(RunOptions::new("ra", "AST_a"), &crate::Holder::new("test"))
        .await
        .unwrap();
    a.history_mut().push(message("shared", ChatRole::User, "a's"));
    a.commit(CommitOptions::default()).await.unwrap();

    let mut b = s
        .partition("partition_key-b")
        .open(RunOptions::new("rb", "AST_b"), &crate::Holder::new("test"))
        .await
        .unwrap();
    b.history_mut().push(message("b1", ChatRole::User, "b's own"));
    b.history_mut().push(message("shared", ChatRole::User, "b's"));
    assert!(b.commit(CommitOptions::default()).await.is_err());
    let a_items = s.partition("partition_key-a").history().await.unwrap();
    assert_eq!(a_items, vec![message("shared", ChatRole::User, "a's")]);
    assert!(
        s.partition("partition_key-b").history().await.unwrap().is_empty(),
        "atomic: nothing of b landed"
    );
    fx.cleanup(&[&s]).await;
}

/// A `concurrent` run appends only: editing or deleting a loaded item is refused and
/// nothing is written.
async fn a_concurrent_run_refuses_to_edit_or_delete_loaded_history(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    let partition_key = s.partition(PARTITION_KEY);
    let mut first = partition_key
        .open(RunOptions::new("r0", "AST_0"), &crate::Holder::new("test"))
        .await
        .unwrap();
    first.history_mut().push(message("i1", ChatRole::User, "hi"));
    first.commit(CommitOptions::default()).await.unwrap();
    let concurrent = |run_id: &str| RunOptions {
        access: PartitionAccess::Concurrent,
        ..RunOptions::new(run_id, "AST_1")
    };

    let mut deleting =
        partition_key.open(concurrent("r1"), &crate::Holder::new("test")).await.unwrap();
    deleting.history_mut().clear();
    deleting.history_mut().push(message("i2", ChatRole::User, "new"));
    assert!(matches!(
        deleting.commit(CommitOptions::default()).await,
        Err(StorageError::Invalid(_))
    ));
    let mut editing =
        partition_key.open(concurrent("r2"), &crate::Holder::new("test")).await.unwrap();
    editing.history_mut()[0] = message("i1", ChatRole::User, "rewritten");
    assert!(matches!(
        editing.commit(CommitOptions::default()).await,
        Err(StorageError::Invalid(_))
    ));
    assert_eq!(partition_key.history().await.unwrap(), vec![message("i1", ChatRole::User, "hi")]);
    fx.cleanup(&[&s]).await;
}

/// The acquire loads the whole history in the lease's own batch, past any page size.
async fn a_run_loads_its_whole_history_in_its_acquire(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    let partition_key = s.partition(PARTITION_KEY);
    let mut run = partition_key
        .open(RunOptions::new("r1", "AST_1"), &crate::Holder::new("test"))
        .await
        .unwrap();
    for i in 0..600 {
        run.history_mut().push(message(&format!("i{i}"), ChatRole::User, "hi"));
    }
    run.commit(CommitOptions::default()).await.unwrap();
    let again = partition_key
        .open(RunOptions::new("r2", "AST_2"), &crate::Holder::new("test"))
        .await
        .unwrap();
    assert_eq!(again.history().len(), 600);
    assert_eq!(again.history().last().map(|i| i.id.as_str()), Some("i599"));
    drop(again);
    fx.cleanup(&[&s]).await;
}

/// Catches: a lost commit whose read-back failed sent again. The read-back is tried once: one
/// that cannot read leaves the commit `Uncertain`, and a waiting holder takes the partition
/// without it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lost_commit_whose_read_back_fails_is_uncertain() {
    use crate::testing::WriteFault;
    let fx =
        Backend::Sqlite.fixture(Some((Duration::from_secs(1), Duration::from_millis(200)))).await;
    let (thread, faulty) = fx.faulty_thread().await;
    let partition_key = thread.partition(PARTITION_KEY);
    let owner = crate::Holder::new("voice");
    let mut run = partition_key.open(RunOptions::new("r1", ""), &owner).await.unwrap();
    run.history_mut().push(message("i1", ChatRole::User, "hi"));
    faulty.fail_next_commit(WriteFault::LoseAckBefore);
    faulty.probes_unavailable_for(Duration::from_secs(3));
    let committed = run.commit(CommitOptions::default()).await;
    assert!(matches!(committed, Err(StorageError::Uncertain(_))), "{committed:?}");
    drop(run);
    let rival = fx.thread().await;
    let opts = RunOptions { wait_timeout: Duration::from_secs(20), ..RunOptions::new("r2", "") };
    let mut taken = rival.partition(PARTITION_KEY).open(opts, &crate::Holder::new("other")).await;
    let taken = taken.as_mut().unwrap();
    assert_eq!(taken.history().len(), 0, "the lost commit was never sent again");
    taken.commit(CommitOptions::default()).await.unwrap();
    fx.cleanup(&[&thread, &rival]).await;
}

crate::contract!(
    a_run_loads_its_whole_history_in_its_acquire,
    a_concurrent_run_refuses_to_edit_or_delete_loaded_history,
    an_item_id_of_another_partition_fails_the_commit_without_mutation,
    a_cancel_never_overwrites_a_terminal_task,
    a_cancel_keeps_only_the_replies,
    a_task_that_ends_drops_its_earlier_status_message,
    a_commit_keeps_a_changing_task_open,
    a_pickup_leaves_a_row_answered_working,
    a_pickup_leaves_a_row_another_turn_extended,
    a_task_stored_as_ended_loses_its_caller_transcript,
    a_commit_never_overwrites_a_canceled_task,
    a_concurrent_write_keeps_a_row_canceled_mid_turn,
    the_second_partition_waits_while_the_first_holds_and_gets_it_after_the_commit,
    a_run_that_aborts_writes_run_ended_and_nothing_else,
    a_committed_run_id_yields_a_closed_run,
    a_stale_commit_is_a_version_conflict,
    concurrent_runs_take_no_lease_and_append,
);

/// A commit without a lease sent twice (a resend after a lost acknowledgment while the first
/// was still in flight) writes its items, tasks and journal once.
#[tokio::test]
async fn an_unfenced_commit_applied_twice_writes_once() {
    let fx = Backend::Sqlite.fixture(None).await;
    let s = fx.thread().await;
    s.partition(PARTITION_KEY).submit(&crate::thread::tests::submitted("AST_1")).await.unwrap();
    let opts = RunOptions { access: PartitionAccess::Concurrent, ..RunOptions::new("r1", "AST_1") };
    let mut run = s.partition(PARTITION_KEY).open(opts, &crate::Holder::new("test")).await.unwrap();
    run.history_mut().push(message("i1", ChatRole::User, "hi"));
    run.tasks().write("AST_1", TaskState::Completed, TaskPatch::default()).await.unwrap();
    let commit = run.writes(CommitOptions::default()).unwrap();
    db::commit(&**s.conn(), PARTITION_KEY, &commit, None).await.unwrap();
    let journal = s.journal(0, 100).await.unwrap().len();
    db::commit(&**s.conn(), PARTITION_KEY, &commit, None).await.unwrap();
    assert_eq!(s.journal(0, 100).await.unwrap().len(), journal, "no event written twice");
    assert_eq!(run_ended_count(&s).await, 1);
    assert_eq!(s.partition(PARTITION_KEY).history().await.unwrap().len(), 1);
    fx.cleanup(&[&s]).await;
}

// A lost commit acknowledgment resolves to the original run (SQLite, injected faults).

/// A run that writes one item and completes `AST_1`, committed over a faulty connection.
async fn commit_through(
    fault: crate::testing::WriteFault,
) -> (Fixture, Thread, Result<i64, StorageError>) {
    let fx = Backend::Sqlite.fixture(None).await;
    let (s, faults) = fx.faulty_thread().await;
    let partition_key = s.partition(PARTITION_KEY);
    let mut run = partition_key
        .open(RunOptions::new("r1", "AST_1"), &crate::Holder::new("test"))
        .await
        .unwrap();
    run.history_mut().push(message("i1", ChatRole::User, "hi"));
    run.tasks().write("AST_1", TaskState::Completed, TaskPatch::default()).await.unwrap();
    faults.fail_next_commit(fault);
    let committed = run.commit(CommitOptions::default()).await.map(|c| c.version);
    (fx, s, committed)
}

async fn run_ended_count(s: &Thread) -> usize {
    s.journal(0, 100).await.unwrap().iter().filter(|e| e.r#type == "run_ended").count()
}

#[tokio::test]
async fn a_commit_whose_ack_was_lost_after_it_applied_resolves_to_that_commit() {
    let (fx, s, committed) = commit_through(crate::testing::WriteFault::LoseAckAfter).await;
    assert_eq!(committed.unwrap(), 1, "the original run's commit, not a failure");
    assert_eq!(s.partition(PARTITION_KEY).history().await.unwrap().len(), 1);
    assert_eq!(
        s.partition(PARTITION_KEY).task("AST_1").await.unwrap().unwrap().status,
        TaskState::Completed
    );
    assert_eq!(run_ended_count(&s).await, 1, "written once");
    fx.cleanup(&[&s]).await;
}

/// Catches: a lost commit the read-back did not find sent again, which a first send still in
/// flight could apply after: the commit is `Uncertain`, and nothing of it is written.
#[tokio::test]
async fn a_commit_whose_ack_was_lost_before_it_applied_is_uncertain_not_sent_again() {
    let (fx, s, committed) = commit_through(crate::testing::WriteFault::LoseAckBefore).await;
    assert!(matches!(committed, Err(StorageError::Uncertain(_))), "{committed:?}");
    assert_eq!(s.partition(PARTITION_KEY).history().await.unwrap().len(), 0, "never sent again");
    fx.cleanup(&[&s]).await;
}

/// Catches: a commit whose resends and whose resolution each waited a budget of their own. A
/// commit refused unapplied while a whole resend still fits its deadline, then answered with its
/// acknowledgment lost, is `Uncertain` at the caller's one deadline, not a fresh wait later.
#[tokio::test(start_paused = true)]
async fn a_commit_and_its_resolution_share_the_callers_deadline() {
    use crate::deadline::REQUEST_WAIT;
    // Paused time jumps to the next lease timer while SQLite answers on its own thread: a 10 s
    // lease keeps those jumps inside the deadline this case measures.
    let lease = (std::time::Duration::from_secs(10), std::time::Duration::from_secs(3));
    let fx = Backend::Sqlite.fixture(Some(lease)).await;
    let (s, faults) = fx.faulty_thread().await;
    let mut run = s
        .partition(PARTITION_KEY)
        .open(RunOptions::new("r1", "AST_1"), &crate::Holder::new("test"))
        .await
        .unwrap();
    run.history_mut().push(message("i1", ChatRole::User, "hi"));
    // the fifth resend, the first past this, lands within 1.55 s to 3.1 s whatever its jitter:
    // early enough for a whole request before the deadline
    faults.unreachable_for(std::time::Duration::from_millis(1500));
    faults.fail_next_commit(crate::testing::WriteFault::LoseAckAfter);
    faults.unreachable_after_commit_for(REQUEST_WAIT * 6);
    let started = tokio::time::Instant::now();
    let committed = run.commit(CommitOptions::default()).await;
    assert!(matches!(committed, Err(StorageError::Uncertain(_))), "{committed:?}");
    assert!(started.elapsed() <= REQUEST_WAIT, "answered after {:?}", started.elapsed());
    drop(run);
    tokio::time::sleep(REQUEST_WAIT * 6).await;
    assert_eq!(run_ended_count(&s).await, 1, "the commit applied once; nothing guessed");
    fx.cleanup(&[&s]).await;
}

#[tokio::test]
async fn a_lost_ack_after_the_partition_moved_on_is_a_rejection_with_nothing_written() {
    let fx = Backend::Sqlite.fixture(None).await;
    let (s1, faults) = fx.faulty_thread().await;
    let s2 = fx.thread().await;
    let mut stale = s1
        .partition(PARTITION_KEY)
        .open(RunOptions::new("r1", "AST_1"), &crate::Holder::new("test"))
        .await
        .unwrap();
    stale.lease().unwrap().release(None).await.unwrap();
    let mut fresh = s2
        .partition(PARTITION_KEY)
        .open(RunOptions::new("r2", "AST_2"), &crate::Holder::new("test"))
        .await
        .unwrap();
    fresh.commit(CommitOptions::default()).await.unwrap();

    stale.history_mut().push(message("i9", ChatRole::Assistant, "late"));
    faults.fail_next_commit(crate::testing::WriteFault::LoseAckBefore);
    let err = stale.commit(CommitOptions::default()).await.expect_err("rejected");
    assert!(matches!(err, StorageError::VersionConflict { .. }), "{err}");
    assert!(s1.partition(PARTITION_KEY).history().await.unwrap().is_empty());
    fx.cleanup(&[&s1, &s2]).await;
}

#[tokio::test]
async fn session_checkpoints_keep_ownership_and_do_not_commit_application_saves() {
    let fixture = Backend::Sqlite.fixture(None).await;
    let thread = fixture.thread().await;
    let owner = crate::Holder::new("checkpoint-owner");
    let mut run = thread
        .partition(PARTITION_KEY)
        .open(RunOptions::new("checkpoint-run", ""), &owner)
        .await
        .unwrap();
    let mut scope = lk_agents_abi::storage::context::ContextScope {
        scope_id: "application".into(),
        revision: 1,
        ..Default::default()
    };
    scope.fields.insert("count".into(), json!(42));
    run.stage_scopes(vec![lk_agents_abi::storage::context::ContextScopeWrite {
        expected_revision: 0,
        scope,
    }]);
    run.tasks().write("remote-response", TaskState::Working, TaskPatch::default()).await.unwrap();
    run.events().append(JournalEvent::ToolExecutionUpdated(
        lk_agents_abi::storage::journal::ToolExecution {
            phase: lk_agents_abi::storage::journal::ToolPhase::Update,
            call_id: Some("remote-call".into()),
            name: Some("booking".into()),
            is_error: None,
            text: Some("Checking availability".into()),
        },
    ));
    let item = message("partial", ChatRole::Assistant, "delivered").payload;
    // A float whose shortest text parses to a neighbouring value without correct rounding.
    let kept = json!({"kept": true, "at": 1_797_227_123.580_332_3_f64});
    run.stage_values(vec![("step/0".into(), kept.clone())]);
    run.checkpoint(json!({"step": 1}), vec![item.clone()]).await.unwrap();
    assert_eq!(thread.partition(PARTITION_KEY).history().await.unwrap().len(), 1);
    let keys = ["step/0".to_owned(), "missing".to_owned()].into();
    assert_eq!(
        thread.partition(PARTITION_KEY).values(&keys).await.unwrap(),
        [("step/0".to_owned(), kept)].into(),
        "a staged value is written with the checkpoint and reads back exactly; a key never \
         written is absent"
    );
    assert_eq!(
        thread.partition(PARTITION_KEY).info().await.unwrap().unwrap().state,
        Some(json!({"step": 1}))
    );
    assert!(thread.context_scopes(PARTITION_KEY).await.unwrap().is_empty());
    assert_eq!(
        thread.partition(PARTITION_KEY).task("remote-response").await.unwrap().unwrap().status,
        TaskState::Working
    );
    assert!(!run.closed() && run.lease().unwrap().check().is_ok());
    assert!(thread.journal(0, 100).await.unwrap().iter().all(|event| event.r#type != "run_ended"));
    let other = thread
        .partition(PARTITION_KEY)
        .open(
            RunOptions {
                access: PartitionAccess::Exclusive(WhenHeld::Reject),
                ..RunOptions::new("other", "")
            },
            &crate::Holder::new("other"),
        )
        .await;
    assert!(matches!(other, Err(StorageError::Rejected { .. })));
    run.checkpoint(json!({"step": 2}), vec![item]).await.unwrap();
    assert_eq!(thread.partition(PARTITION_KEY).history().await.unwrap().len(), 1);
    run.commit(CommitOptions::default()).await.unwrap();
    assert_eq!(
        thread
            .journal(0, 100)
            .await
            .unwrap()
            .iter()
            .filter(|event| event.r#type == "tool_execution_updated")
            .count(),
        1,
        "checkpointed communication is not published again by a later checkpoint or final commit"
    );
    assert_eq!(thread.context_scopes(PARTITION_KEY).await.unwrap()[0].fields["count"], json!(42));
    thread.close().await;
}

#[tokio::test]
async fn a_checkpoint_with_a_lost_ack_recovers_state_and_task_and_journal_together() {
    use crate::testing::WriteFault;

    for fault in [WriteFault::LoseAckAfter, WriteFault::LoseAckBefore] {
        let fixture = Backend::Sqlite.fixture(None).await;
        let (thread, faults) = fixture.faulty_thread().await;
        let partition = thread.partition(PARTITION_KEY);
        let mut run = partition
            .open(RunOptions::new("response", ""), &crate::Holder::new("owner"))
            .await
            .unwrap();
        run.tasks()
            .write("remote-task", TaskState::InputRequired, TaskPatch::default())
            .await
            .unwrap();
        run.events().append(JournalEvent::Error { error: "observation lost".into() });
        faults.fail_next_commit(fault);
        let outcome = run.checkpoint(json!({"remote": "input_required"}), vec![]).await;
        let task = partition.task("remote-task").await.unwrap();
        let state = partition.info().await.unwrap().unwrap().state;
        let events = thread.journal(0, 100).await.unwrap();
        let errors = events.iter().filter(|event| event.r#type == "error").count();
        match fault {
            WriteFault::LoseAckAfter => {
                outcome.unwrap();
                assert_eq!(task.unwrap().status, TaskState::InputRequired);
                assert_eq!(state, Some(json!({"remote": "input_required"})));
                assert_eq!(errors, 1);
                run.commit(CommitOptions::default()).await.unwrap();
                assert_eq!(
                    thread
                        .journal(0, 100)
                        .await
                        .unwrap()
                        .iter()
                        .filter(|event| event.r#type == "error")
                        .count(),
                    1
                );
            }
            WriteFault::LoseAckBefore => {
                assert!(matches!(outcome, Err(StorageError::Uncertain(_))));
                assert!(task.is_none() && state.is_none());
                assert_eq!(errors, 0, "a checkpoint never persists only half its framework state");
            }
            _ => unreachable!("only the two acknowledgement-loss faults are used"),
        }
        drop(run);
        fixture.cleanup(&[&thread]).await;
    }
}
