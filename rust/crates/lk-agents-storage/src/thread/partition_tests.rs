use std::sync::Arc;
use std::time::Duration;

use lk_agents_abi::a2a::metadata::VERBATIM_KEY;

use crate::testing::{Faulty, TempDatabase, WriteFault, background};
use crate::thread::db::ReceiveInput;
use crate::thread::run::TaskPatch;
use crate::thread::schema::TaskData;
use crate::thread::tests::PARTITION_KEY;
use crate::thread::{LeaseTiming, SchemaCell};
use crate::{CommitOptions, Holder, PartitionAccess, RunOptions, RunOutcome, StorageError, Thread};
use crate::{TaskState, WhenHeld};

// One database file on paused time: its workers are tasks, so a wait is virtual.

fn reject(run_id: &str) -> RunOptions {
    RunOptions {
        access: PartitionAccess::Exclusive(WhenHeld::Reject),
        ..RunOptions::new(run_id, "")
    }
}

fn database() -> TempDatabase {
    TempDatabase::new()
}

/// One worker's handle on the database.
async fn handle(db: &TempDatabase) -> Thread {
    let timing = LeaseTiming::default();
    let (conn, schema) = (Arc::new(db.connect().await), SchemaCell::default());
    Thread::new(conn, "AT_lane", timing, schema, crate::testing::background()).await.unwrap()
}

/// A faulty handle on a database whose schema exists, so a fault never meets the bootstrap.
async fn faulty(db: &TempDatabase, owner: &Holder) -> (Thread, Arc<Faulty>) {
    let faulty = Arc::new(Faulty::new(Box::new(db.connect().await)));
    let timing = LeaseTiming::default();
    let thread =
        Thread::new(faulty.clone(), "AT_lane", timing, SchemaCell::default(), background())
            .await
            .unwrap();
    let mut run =
        thread.partition(PARTITION_KEY).open(RunOptions::new("r0", ""), owner).await.unwrap();
    run.commit(CommitOptions::default()).await.unwrap();
    (thread, faulty)
}

async fn outcome(thread: &Thread, run_id: &str) -> Option<RunOutcome> {
    let runs = thread.partition(PARTITION_KEY).runs(100).await.unwrap();
    runs.into_iter().find(|r| r.run_id == run_id).and_then(|r| r.outcome)
}

/// Polls `check` every 50 ms, up to two seconds, until it answers: what a detached cleanup
/// leaves shows up shortly.
async fn eventually<T, F: Future<Output = Option<T>>>(mut check: impl FnMut() -> F) -> Option<T> {
    for _ in 0..40 {
        if let Some(found) = check().await {
            return Some(found);
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    None
}

/// An acquire whose future is dropped after its batch committed releases the lease and ends
/// its run `canceled`.
#[tokio::test(start_paused = true)]
async fn an_acquire_dropped_after_its_write_releases_and_ends_its_run() {
    let db = database();
    let owner = Holder::new("voice");
    let (thread, faulty) = faulty(&db, &owner).await;
    let partition_key = thread.partition(PARTITION_KEY);
    faulty.fail_next_lease_take(WriteFault::StallAfter);
    let open = partition_key.open(RunOptions::new("r1", ""), &owner);
    assert!(tokio::time::timeout(Duration::from_millis(200), open).await.is_err());
    let ended = eventually(|| outcome(&thread, "r1")).await;
    assert_eq!(ended, Some(RunOutcome::Canceled));
    let other = handle(&db).await;
    let mut next =
        other.partition(PARTITION_KEY).open(reject("r2"), &Holder::new("other")).await.unwrap();
    next.commit(CommitOptions::default()).await.unwrap();
}

/// When the dropped acquire's cleanup cannot reach the database, the orphaned lease still
/// belongs to its owner: the owner re-enters it at once, from another handle too, while another
/// holder is refused.
#[tokio::test(start_paused = true)]
async fn an_orphaned_lease_is_reentered_by_its_owner_and_fenced_from_others() {
    let db = database();
    let owner = Holder::new("voice");
    let (thread, faulty) = faulty(&db, &owner).await;
    faulty.fail_next_lease_take(WriteFault::StallAfter);
    faulty.unreachable_after_commit_for(Duration::from_secs(20));
    let partition_key = thread.partition(PARTITION_KEY);
    let open = partition_key.open(RunOptions::new("r1", ""), &owner);
    assert!(tokio::time::timeout(Duration::from_millis(100), open).await.is_err());
    tokio::time::sleep(Duration::from_millis(300)).await;
    let other = handle(&db).await;
    let refused = other.partition(PARTITION_KEY).open(reject("r2"), &Holder::new("other")).await;
    assert!(matches!(refused, Err(StorageError::Rejected { .. })), "fenced");
    let reopened = handle(&db).await;
    let mut next =
        reopened.partition(PARTITION_KEY).open(reject("r3"), &owner).await.expect("re-entered");
    next.commit(CommitOptions::default()).await.unwrap();
}

/// A run dropped without commit or abandon releases its lease: no holder waits for the TTL.
#[tokio::test(start_paused = true)]
async fn a_dropped_run_releases_its_lease() {
    let db = database();
    let thread = handle(&db).await;
    let (owner, partition_key) = (Holder::new("voice"), thread.partition(PARTITION_KEY));
    drop(partition_key.open(RunOptions::new("r1", ""), &owner).await.unwrap());
    let mut again =
        partition_key.open(reject("r2"), &owner).await.expect("the owner takes it at once");
    again.commit(CommitOptions::default()).await.unwrap();
    drop(partition_key.open(RunOptions::new("r3", ""), &owner).await.unwrap());
    let (other, other_owner) = (handle(&db).await.partition(PARTITION_KEY), Holder::new("other"));
    let (other, other_owner) = (&other, &other_owner);
    let taken = eventually(|| async move {
        match other.open(reject("r4"), other_owner).await {
            Ok(run) => Some(run),
            Err(StorageError::Rejected { .. }) => None,
            Err(error) => panic!("{error}"),
        }
    });
    let mut taken = taken.await.expect("the dropped run's lease was released");
    taken.commit(CommitOptions::default()).await.unwrap();
    // r1's end is fenced out: its owner took the partition again before the release ran
    assert_eq!(outcome(&thread, "r3").await, Some(RunOutcome::Canceled), "the dropped run ended");
}

/// A held partition is polled after 100 ms, then 200 ms. The second pause crosses the
/// 250 ms deadline. Only a transport failure during a poll before that deadline matters.
#[tokio::test(start_paused = true)]
async fn a_waiter_stops_polling_a_held_partition_at_its_deadline() {
    for outage_ms in [50, 150] {
        let db = database();
        let owner = Holder::new("a");
        let (thread, faults) = faulty(&db, &owner).await;
        let holder = handle(&db).await;
        let mut held = holder.partition(PARTITION_KEY).open(reject("r1"), &owner).await.unwrap();
        let lane = thread.partition(PARTITION_KEY);
        let waiter = Holder::new("b");
        let timeout = Duration::from_millis(250);
        let opts = RunOptions { wait_timeout: timeout, ..RunOptions::new("r2", "") };
        let started = tokio::time::Instant::now();
        let (result, ()) = tokio::join!(lane.open(opts, &waiter), async {
            tokio::time::sleep(Duration::from_millis(outage_ms)).await;
            faults.unreachable_for(Duration::from_secs(1));
        });
        let error = result.err().expect("the partition is held");
        if outage_ms == 50 {
            assert!(matches!(error, StorageError::Unavailable(_)), "{error}");
        } else {
            assert!(matches!(error, StorageError::Rejected { .. }), "{error}");
            assert_eq!(started.elapsed(), timeout);
        }
        held.commit(CommitOptions::default()).await.unwrap();
    }
}

/// A waiting acquire notices another worker's release, over another connection, within one
/// poll pause.
#[tokio::test(start_paused = true)]
async fn a_waiting_acquire_takes_a_partition_another_worker_released_within_a_poll() {
    let db = database();
    let (holder, waiter) = (handle(&db).await, handle(&db).await);
    let mut held = holder
        .partition(PARTITION_KEY)
        .open(RunOptions::new("r1", ""), &Holder::new("a"))
        .await
        .unwrap();
    let partition_key = waiter.partition(PARTITION_KEY);
    let owner = Holder::new("b");
    let waiting = tokio::spawn(async move {
        let run = partition_key.open(RunOptions::new("r2", ""), &owner).await;
        (run.map(drop), tokio::time::Instant::now())
    });
    tokio::time::sleep(Duration::from_secs(4)).await;
    held.commit(CommitOptions::default()).await.unwrap();
    let released = tokio::time::Instant::now();
    let (taken, at) = waiting.await.unwrap();
    taken.expect("the waiter takes the partition_key");
    assert!(at - released <= Duration::from_millis(1_100), "taken {:?} after", at - released);
}

/// Catches: an acquire whose acknowledgment was lost sent again, which could take the partition
/// twice. Applied or not, it is `Uncertain`; its dropped take releases by its token, so the next
/// holder takes the partition.
#[tokio::test(start_paused = true)]
async fn an_uncertain_acquire_is_not_sent_again() {
    for fault in [WriteFault::LoseAckBefore, WriteFault::LoseAckAfter] {
        let db = database();
        let owner = Holder::new("voice");
        let (thread, faulty) = faulty(&db, &owner).await;
        faulty.fail_next_lease_take(fault);
        let lost = thread.partition(PARTITION_KEY).open(reject("r1"), &owner).await;
        assert!(matches!(lost, Err(StorageError::Uncertain(_))), "{fault:?}: {:?}", lost.map(drop));
        let other = handle(&db).await;
        let mut next = other
            .partition(PARTITION_KEY)
            .open(RunOptions::new("r2", ""), &Holder::new("other"))
            .await
            .unwrap();
        next.commit(CommitOptions::default()).await.unwrap();
    }
}

/// Another holder's dropped acquire never releases the lease the owner holds.
#[tokio::test(start_paused = true)]
async fn another_holders_dropped_acquire_leaves_the_owners_lease() {
    let db = database();
    let thread = handle(&db).await;
    let mut held = thread
        .partition(PARTITION_KEY)
        .open(RunOptions::new("r1", ""), &Holder::new("voice"))
        .await
        .unwrap();
    let other = handle(&db).await;
    let other_owner = Holder::new("other");
    let other_lane = other.partition(PARTITION_KEY);
    let waiting = other_lane.open(RunOptions::new("r2", ""), &other_owner);
    assert!(tokio::time::timeout(Duration::from_millis(300), waiting).await.is_err());
    tokio::time::sleep(Duration::from_millis(200)).await;
    held.commit(CommitOptions::default()).await.expect("the owner kept its lease");
}

/// The initial target lookup can race the previous turn's commit. Neither admission
/// path may leave a receipt for a handler that can no longer continue the task.
#[tokio::test(start_paused = true)]
async fn a_target_that_ended_before_admission_leaves_no_receipt() {
    let db = database();
    let thread = handle(&db).await;
    let partition = thread.partition(PARTITION_KEY);
    let owner = Holder::new("request");
    let mut run = partition.open(RunOptions::new("first", "book"), &owner).await.unwrap();
    run.tasks().write("book", TaskState::Completed, Default::default()).await.unwrap();
    run.commit(CommitOptions::default()).await.unwrap();

    let message: a2a::Message = serde_json::from_value(serde_json::json!({
        "messageId": "m_change", "role": "ROLE_USER", "taskId": "book",
        "parts": [{"text": "Actually Saturday"}]
    }))
    .unwrap();
    let mut receipt = crate::thread::tests::submitted("change");
    receipt.data.history.push(message.clone());
    assert!(!partition.submit(&receipt).await.unwrap());
    let input =
        ReceiveInput { task_id: "change", message: &message, data: &receipt.data, internal: None };
    assert!(matches!(partition.receive(&owner, input).await, Err(StorageError::Invalid(_))));
    assert!(partition.task("change").await.unwrap().is_none());
    assert!(partition.inbox(false).await.unwrap().is_empty());
}

/// A question, a failure or a `Working` committed while a follow-up waits is that follow-up's to
/// replace.
#[tokio::test(start_paused = true)]
async fn a_question_failure_or_working_written_while_a_follow_up_waits_stays_unanswered() {
    for status in [TaskState::InputRequired, TaskState::Failed, TaskState::Working] {
        let db = database();
        let thread = handle(&db).await;
        let partition = thread.partition(PARTITION_KEY);
        let owner = Holder::new("request");
        let mut run = partition.open(RunOptions::new("first", "book"), &owner).await.unwrap();
        let mut receipt = crate::thread::tests::submitted("change");
        receipt.data.history.push(
            serde_json::from_value(serde_json::json!({
                "messageId": "m_change", "role": "ROLE_USER", "taskId": "book",
                "parts": [{"text": "Actually Saturday"}]
            }))
            .unwrap(),
        );
        assert!(partition.submit(&receipt).await.unwrap());

        let status_message = serde_json::from_value(serde_json::json!({
            "messageId": "m_outcome", "role": "ROLE_AGENT", "parts": [{"text": "Window or aisle?"}]
        }))
        .unwrap();
        let ask = lk_agents_abi::storage::Ask {
            question: "Window or aisle?".into(),
            ..Default::default()
        };
        let patch = TaskPatch {
            status_message: Some(status_message),
            ask: Some(ask),
            answered: status == TaskState::Working,
            ..Default::default()
        };
        run.tasks().write("book", status, patch).await.unwrap();
        run.commit(CommitOptions::default()).await.unwrap();

        let row = partition.task("book").await.unwrap().unwrap();
        assert_eq!(row.status, TaskState::Working, "{status:?}");
        assert!(row.data.status_message.is_none(), "{status:?}");
        let internal = row.internal.unwrap_or_default();
        assert!(internal.ask.is_none() && !internal.answered, "{status:?}");
    }
}

/// A newer message leaves the outcome undelivered, and each published one clears what was missed.
#[tokio::test(start_paused = true)]
async fn an_overtaken_outcome_is_kept_until_the_task_publishes_one() {
    let db = database();
    let thread = handle(&db).await;
    let partition = thread.partition(PARTITION_KEY);
    let owner = Holder::new("request");
    let missed = |text: &str| lk_agents_abi::storage::UndeliveredOutcome {
        status: TaskState::InputRequired,
        text: text.into(),
        questions: Vec::new(),
    };
    for (task, published) in [
        ("asks", TaskState::InputRequired),
        ("works", TaskState::Working),
        ("ends", TaskState::Completed),
    ] {
        let change = format!("{task}_change");
        let turns = [(task, TaskState::InputRequired), (change.as_str(), published)];
        for (opened, status) in turns {
            let opts = RunOptions::new(format!("run_{opened}"), opened);
            let mut run = partition.open(opts, &owner).await.unwrap();
            if opened == task {
                let mut receipt = crate::thread::tests::submitted(&change);
                receipt.data.history.push(
                    serde_json::from_value(serde_json::json!({
                        "messageId": format!("m_{task}"), "role": "ROLE_USER", "taskId": task,
                        "parts": [{"text": "Actually Saturday"}]
                    }))
                    .unwrap(),
                );
                assert!(partition.submit(&receipt).await.unwrap());
            } else {
                let done = TaskPatch::default();
                run.tasks().write(&change, TaskState::Completed, done).await.unwrap();
            }
            let patch = TaskPatch {
                answered: status == TaskState::Working,
                undelivered: Some(missed(opened)),
                ..Default::default()
            };
            run.tasks().write(task, status, patch).await.unwrap();
            run.commit(CommitOptions::default()).await.unwrap();
            let row = partition.task(task).await.unwrap().unwrap();
            let kept = row.internal.map_or_else(Vec::new, |internal| internal.undelivered);
            let expected = if opened == task { vec![missed(task)] } else { Vec::new() };
            assert_eq!(kept, expected, "{opened}");
        }
    }
}

/// The stored status decides when the caller's lines go, not the status that a turn wrote.
#[tokio::test(start_paused = true)]
async fn a_superseded_completion_keeps_the_caller_transcript_until_the_task_ends() {
    let db = database();
    let thread = handle(&db).await;
    let partition = thread.partition(PARTITION_KEY);
    let owner = Holder::new("request");
    let lines = vec![lk_agents_abi::storage::CallerLine {
        id: "u1".into(),
        text: "From Newark".into(),
        from_frontend: false,
        interrupted: false,
    }];
    let done = || TaskPatch {
        artifacts: Some(Vec::new()),
        caller_transcript: Some(lines.clone()),
        ..Default::default()
    };
    let mut run = partition.open(RunOptions::new("first", "book"), &owner).await.unwrap();
    let mut receipt = crate::thread::tests::submitted("change");
    receipt.data.history.push(
        serde_json::from_value(serde_json::json!({
            "messageId": "m_change", "role": "ROLE_USER", "taskId": "book",
            "parts": [{"text": "Actually Saturday"}]
        }))
        .unwrap(),
    );
    assert!(partition.submit(&receipt).await.unwrap());
    run.tasks().write("book", TaskState::Completed, done()).await.unwrap();
    run.commit(CommitOptions::default()).await.unwrap();
    let row = partition.task("book").await.unwrap().unwrap();
    assert_eq!(row.status, TaskState::Working);
    assert_eq!(row.internal.unwrap().caller_transcript, lines);

    let mut run = partition.open(RunOptions::new("next", "change"), &owner).await.unwrap();
    run.tasks().write("change", TaskState::Completed, TaskPatch::default()).await.unwrap();
    run.commit(CommitOptions::default()).await.unwrap();
    let mut run = partition.open(RunOptions::new("last", "book"), &owner).await.unwrap();
    run.tasks().write("book", TaskState::Completed, done()).await.unwrap();
    run.commit(CommitOptions::default()).await.unwrap();
    let row = partition.task("book").await.unwrap().unwrap();
    assert_eq!(row.status, TaskState::Completed);
    assert!(row.internal.is_none_or(|internal| internal.caller_transcript.is_empty()));
}

/// The sweep ends a task as a turn does: its replies stay and the caller's lines go.
#[tokio::test(start_paused = true)]
async fn a_task_failed_by_the_sweep_keeps_only_its_replies() {
    let db = database();
    let thread = handle(&db).await;
    let partition = thread.partition(PARTITION_KEY);
    let owner = Holder::new("request");
    let replies = vec![lk_agents_abi::storage::TaskReply {
        message_id: "m_change".into(),
        text: "Saturday it is".into(),
    }];
    let line = lk_agents_abi::storage::CallerLine {
        id: "u1".into(),
        text: "From Newark".into(),
        from_frontend: false,
        interrupted: false,
    };
    let patch = TaskPatch {
        replies: replies.clone(),
        caller_transcript: Some(vec![line]),
        ..Default::default()
    };
    let mut run = partition.open(RunOptions::new("first", "book"), &owner).await.unwrap();
    run.tasks().write("book", TaskState::Working, patch).await.unwrap();
    run.commit(CommitOptions::default()).await.unwrap();

    let failed = crate::thread::run::agent_message(Vec::new(), "book", "msg_failed".into());
    let lost = lk_agents_abi::storage::thread::TaskReason::WorkerLost;
    assert!(partition.fail_orphan("book", lost, &failed).await.unwrap());
    let kept = partition.task("book").await.unwrap().unwrap().internal.unwrap();
    assert_eq!(kept, lk_agents_abi::storage::TaskInternal { replies, ..Default::default() });
}

/// The exact wording of a question or a held-back answer never describes the outcome after it.
#[tokio::test(start_paused = true)]
async fn exact_wording_goes_with_the_outcome_it_belongs_to() {
    let db = database();
    let thread = handle(&db).await;
    let partition = thread.partition(PARTITION_KEY);
    let owner = Holder::new("request");
    let outcome = |text: &str, exact: bool| TaskPatch {
        status_message: Some(
            serde_json::from_value(serde_json::json!({
                "messageId": "m", "role": "ROLE_AGENT", "parts": [{"text": text}]
            }))
            .unwrap(),
        ),
        metadata: exact.then(|| [(VERBATIM_KEY.to_owned(), text.into())].into_iter().collect()),
        artifacts: Some(Vec::new()),
        ..Default::default()
    };

    let mut run = partition.open(RunOptions::new("ask", "book"), &owner).await.unwrap();
    let question = outcome("Which day?", true);
    run.tasks().write("book", TaskState::InputRequired, question).await.unwrap();
    run.commit(CommitOptions::default()).await.unwrap();
    let mut run = partition.open(RunOptions::new("answer", "book"), &owner).await.unwrap();
    run.tasks().write("book", TaskState::Completed, outcome("Booked.", false)).await.unwrap();
    run.commit(CommitOptions::default()).await.unwrap();
    assert!(partition.task("book").await.unwrap().unwrap().data.metadata.is_empty());

    let mut run = partition.open(RunOptions::new("first", "trip"), &owner).await.unwrap();
    let mut receipt = crate::thread::tests::submitted("change");
    receipt.data.history.push(
        serde_json::from_value(serde_json::json!({
            "messageId": "m_change", "role": "ROLE_USER", "taskId": "trip",
            "parts": [{"text": "Actually Saturday"}]
        }))
        .unwrap(),
    );
    assert!(partition.submit(&receipt).await.unwrap());
    let overtaken = outcome("Booked for Friday.", true);
    run.tasks().write("trip", TaskState::Completed, overtaken).await.unwrap();
    run.commit(CommitOptions::default()).await.unwrap();
    let held = partition.task("trip").await.unwrap().unwrap();
    assert_eq!(held.status, TaskState::Working);
    assert!(held.data.metadata.is_empty());
}

/// Catches: an inbox receive whose acknowledgment was lost sent again. Applied or not, it is
/// `Uncertain`; its dropped take releases by its token, so the next holder takes the partition.
#[tokio::test(start_paused = true)]
async fn an_uncertain_receive_is_not_sent_again() {
    for fault in [WriteFault::LoseAckBefore, WriteFault::LoseAckAfter] {
        let db = database();
        let owner = Holder::new("request");
        let (thread, faulty) = faulty(&db, &owner).await;
        let message: a2a::Message = serde_json::from_value(serde_json::json!({
            "messageId": "m1", "role": "ROLE_USER", "parts": [{"text": "hello"}]
        }))
        .unwrap();
        let data = TaskData { history: vec![message.clone()], ..Default::default() };
        let input =
            ReceiveInput { task_id: "AST_1", message: &message, data: &data, internal: None };
        faulty.fail_next_lease_take(fault);
        let lost = thread.partition(PARTITION_KEY).receive(&owner, input).await;
        assert!(matches!(lost, Err(StorageError::Uncertain(_))), "{fault:?}: {:?}", lost.map(drop));
        let other = handle(&db).await;
        let mut next = other
            .partition(PARTITION_KEY)
            .open(RunOptions::new("r2", ""), &Holder::new("other"))
            .await
            .unwrap();
        next.commit(CommitOptions::default()).await.unwrap();
    }
}

/// Each partition write whose acknowledgment is lost after it applied is read back once under its
/// key and answers as applied, never sent again, never `Uncertain` and never "already there".
#[tokio::test(start_paused = true)]
async fn partition_writes_whose_answer_was_lost_answer_as_applied() {
    let db = database();
    let owner = Holder::new("voice");
    let (thread, faulty) = faulty(&db, &owner).await;
    let partition_key = thread.partition(PARTITION_KEY);

    faulty.fail_next_write("INSERT OR IGNORE INTO tasks", WriteFault::LoseAckAfter);
    let submitted = partition_key.submit(&crate::thread::tests::submitted("AST_1")).await;
    assert!(submitted.unwrap(), "the row the first send inserted is this submit's");
    partition_key.pickup("AST_1").await.unwrap();

    let failed = crate::thread::run::agent_message(Vec::new(), "AST_1", "msg_failed".into());
    faulty.fail_next_write("SET status = 'failed'", WriteFault::LoseAckAfter);
    let lost = lk_agents_abi::storage::thread::TaskReason::WorkerLost;
    let by_this_write = partition_key.fail_orphan("AST_1", lost, &failed).await;
    assert!(by_this_write.unwrap(), "failed by this write");

    let held = partition_key.open(RunOptions::new("r1", ""), &owner).await.unwrap();

    faulty.fail_next_write("lease_expires_at_ms = 0", WriteFault::LoseAckAfter);
    held.lease().unwrap().release(None).await.expect("a lost release is read back");
}

/// Catches: a pickup refused before it applied failing its turn. It is sent again, and takes
/// the row to `working`.
#[tokio::test(start_paused = true)]
async fn a_pickup_refused_unapplied_is_sent_again() {
    let db = database();
    let owner = Holder::new("voice");
    let (thread, faulty) = faulty(&db, &owner).await;
    let partition_key = thread.partition(PARTITION_KEY);
    partition_key.submit(&crate::thread::tests::submitted("AST_1")).await.unwrap();
    faulty.fail_next_write("SET status = 'working'", WriteFault::EvictIdle);
    let picked = partition_key.pickup("AST_1").await.expect("sent again");
    assert_eq!(picked, Some(TaskState::Submitted));
    let row = partition_key.task("AST_1").await.unwrap().unwrap();
    assert_eq!(row.status, TaskState::Working);
}

#[tokio::test(start_paused = true)]
async fn checkpoint_lost_ack_retries_once_and_abort_keeps_the_committed_prefix() {
    use livekit_protocol::agent::ChatRole;
    use serde_json::json;
    let db = database();
    let owner = Holder::new("checkpoint");
    let (thread, fault) = faulty(&db, &owner).await;
    let mut run = thread
        .partition(PARTITION_KEY)
        .open(RunOptions::new("checkpoint", ""), &owner)
        .await
        .unwrap();
    let item =
        crate::thread::tests::message("partial", ChatRole::Assistant, "accepted prefix").payload;
    fault.fail_next_commit(WriteFault::LoseAckAfter);
    run.checkpoint(json!({"accepted": 1}), vec![item]).await.unwrap();
    assert_eq!(thread.partition(PARTITION_KEY).history().await.unwrap().len(), 1);
    assert_eq!(
        thread
            .journal(0, 100)
            .await
            .unwrap()
            .iter()
            .filter(|event| event.r#type == "conversation_item_added")
            .count(),
        1
    );
    run.abandon(RunOutcome::Canceled, "caller canceled").await.unwrap();
    let next = handle(&db).await;
    let mut restored =
        next.partition(PARTITION_KEY).open(reject("restore"), &Holder::new("next")).await.unwrap();
    assert_eq!(restored.state(), Some(&json!({"accepted": 1})));
    assert_eq!(restored.history().len(), 1);
    restored.commit(CommitOptions::default()).await.unwrap();
}
