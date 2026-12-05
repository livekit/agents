use std::sync::Arc;
use std::time::Duration;

use crate::testing::{Faulty, TempDatabase, WriteFault, background};
use crate::thread::db::ReceiveInput;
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
    assert!(
        partition_key.fail_orphan("AST_1", &failed, None).await.unwrap(),
        "failed by this write"
    );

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

/// A failed run fails only what still works: a task that already ended stays as it is.
#[tokio::test(start_paused = true)]
async fn an_ended_task_is_never_failed_as_an_orphan() {
    let db = database();
    let partition_key = handle(&db).await.partition(PARTITION_KEY);
    partition_key.submit(&crate::thread::tests::submitted("AST_1")).await.unwrap();
    partition_key.cancel_task("AST_1", Default::default()).await.unwrap();
    let failed = crate::thread::run::agent_message(Vec::new(), "AST_1", "msg_failed".into());

    assert!(!partition_key.fail_orphan("AST_1", &failed, None).await.unwrap());
    let row = partition_key.task("AST_1").await.unwrap().unwrap();
    assert_eq!(row.status, TaskState::Canceled);
}

/// A working row its run's fence fails, as a run that cannot go on leaves it.
async fn working_under_a_run(db: &TempDatabase) -> (crate::Partition, crate::Run) {
    let partition_key = handle(db).await.partition(PARTITION_KEY);
    partition_key.submit(&crate::thread::tests::submitted("AST_1")).await.unwrap();
    partition_key.pickup("AST_1").await.unwrap();
    let run = partition_key.open(RunOptions::new("r1", ""), &Holder::new("old")).await.unwrap();
    (partition_key, run)
}

/// The holder that took the partition owns its rows: the run that lost it fails none of them.
#[tokio::test(start_paused = true)]
async fn an_orphan_failure_on_a_taken_partition_writes_nothing() {
    let db = database();
    let (partition_key, stale) = working_under_a_run(&db).await;
    let fence = stale.lease().unwrap().fence().clone();
    stale.lease().unwrap().release(None).await.unwrap();
    let taken = handle(&db).await.partition(PARTITION_KEY);
    let _next = taken.open(reject("r2"), &Holder::new("new")).await.unwrap();
    let failed = crate::thread::run::agent_message(Vec::new(), "AST_1", "msg_failed".into());

    let refused = partition_key.fail_orphan("AST_1", &failed, Some(&fence)).await;

    assert!(matches!(refused, Err(StorageError::VersionConflict { .. })), "{refused:?}");
    let row = partition_key.task("AST_1").await.unwrap().unwrap();
    assert_eq!(row.status, TaskState::Working);
}

/// A lease that lapsed with nobody taking the partition still fences its run's failure.
#[tokio::test(start_paused = true)]
async fn an_orphan_failure_on_a_lapsed_untaken_lease_fails_the_row() {
    let db = database();
    let (partition_key, run) = working_under_a_run(&db).await;
    let lease = run.lease().unwrap();
    lease.stop();
    tokio::time::sleep(LeaseTiming::default().ttl + Duration::from_secs(1)).await;
    assert!(lease.check().is_err(), "the lease lapsed");
    let failed = crate::thread::run::agent_message(Vec::new(), "AST_1", "msg_failed".into());

    assert!(partition_key.fail_orphan("AST_1", &failed, Some(lease.fence())).await.unwrap());
    let row = partition_key.task("AST_1").await.unwrap().unwrap();
    assert_eq!(row.status, TaskState::Failed);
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
    run.checkpoint_session(json!({"accepted": 1}), vec![item]).await.unwrap();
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
